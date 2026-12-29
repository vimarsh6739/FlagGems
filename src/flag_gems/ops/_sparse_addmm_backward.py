# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Differentiate the CSR addmm primal on its fixed sparse support."""

import torch
import triton
import triton.language as tl
import vtc

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.reduction_helpers import accumulation_dtype, contiguous_cast


@triton.jit
def _csr_values_in_csc_order(crow, col, ccol, row, src, dst, BLOCK: tl.constexpr):
    # A layout conversion only. For each stored CSC coordinate look
    # up its position in the corresponding sorted CSR row.
    k = tl.program_id(0)
    start = tl.load(ccol + k)
    end = tl.load(ccol + k + 1)
    for base in range(start, end, BLOCK):
        pos = base + tl.arange(0, BLOCK)
        mask = pos < end
        m = tl.load(row + pos, mask, other=0)
        lo = tl.load(crow + m, mask, other=0)
        hi = tl.load(crow + m + 1, mask, other=0)
        while tl.sum((lo < hi).to(tl.int32), axis=0) > 0:
            mid = lo + (hi - lo) // 2
            active = lo < hi
            c = tl.load(col + mid, active, other=0)
            lo = tl.where(active & (c < k), mid + 1, lo)
            hi = tl.where(active & (c >= k), mid, hi)
        tl.store(dst + pos, tl.load(src + lo, mask, other=0.0), mask)


def _restore_values(mat, csr, values):
    if mat.layout == torch.sparse_coo:
        return torch.sparse_coo_tensor(  # allow-torch-compute: container constructor
            mat.coalesce().indices(), values, size=mat.shape, is_coalesced=True
        )
    if mat.layout == torch.sparse_csc:
        ordered = torch.empty_like(values)
        if values.numel():
            _csr_values_in_csc_order[(mat.shape[1],)](
                csr.crow_indices(),
                csr.col_indices(),
                mat.ccol_indices().contiguous(),
                mat.row_indices().contiguous(),
                values,
                ordered,
                BLOCK=128,
            )
        return torch.sparse_csc_tensor(  # allow-torch-compute: container constructor
            mat.ccol_indices(), mat.row_indices(), ordered, size=mat.shape
        )
    return torch.sparse_csr_tensor(  # allow-torch-compute: container constructor
        mat.crow_indices(), mat.col_indices(), values, size=mat.shape
    )


def _addmm_vjp(grad, bias, crow, col, values, weight, beta, alpha, needs):
    from flag_gems.ops._sparse_addmm import _bias_strides, _sparse_addmm_kernel

    rows, cols = grad.shape
    k = weight.shape[0]
    nnz = values.numel()
    sparse = bool(alpha != 0.0 and nnz and k)
    add = bool(beta != 0.0)
    acc = accumulation_dtype(grad.dtype)
    # Repack each point and shadow with matching strides. Use the
    # original arithmetic type for accumulation into shared addresses.
    inputs = (bias, values, weight)
    needed = needs[:3]
    active = tuple(
        use and enabled for use, enabled in zip(needed, (add, sparse, sparse))
    )
    buffers = [
        torch.zeros(x.shape, device=x.device, dtype=acc) if use else None
        for x, use in zip(inputs, needed)
    ]
    if rows and cols and any(active):
        points = [contiguous_cast(x.resolve_neg(), acc) for x in inputs]
        seed = contiguous_cast(grad.resolve_neg(), acc)
        # No pointers to empty storage in a disabled branch. Keep
        # the output seed disjoint even if the incoming gradient aliases a point.
        if any(
            seed.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
            for x in points
        ):
            seed = seed.clone()
        args = [
            vtc.Duplicated(x, shadow) if use else vtc.Const(x)
            for x, shadow, use in zip(points, buffers, active)
        ]
        names = tuple(
            name
            for name, use in zip(("self_ptr", "val_ptr", "mat2_ptr"), active)
            if use
        )
        bias_strides = _bias_strides(points[0], rows, cols) if add else (0, 0)
        width = min(triton.next_power_of_2(cols), 256)
        reverse = vtc.autodiff(
            _sparse_addmm_kernel.jit_function, fast_math=True, zeroed_grad_args=names
        )
        with torch_device_fn.device(weight.device):
            reverse[(rows, triton.cdiv(cols, width))](
                vtc.Const(crow.contiguous()) if sparse else None,
                vtc.Const(col.contiguous()) if sparse else None,
                args[1] if sparse else None,
                args[2] if sparse else None,
                args[0] if add else None,
                vtc.DuplicatedNoNeed.from_seed(seed),
                alpha,
                beta,
                rows,
                cols,
                *points[2].stride(),
                *bias_strides,
                *seed.stride(),
                HAS_SPARSE=sparse,
                HAS_BIAS=add,
                IS_FP64=acc == torch.float64,
                BLOCK_N=width,
                BOUND=min(nnz, k),
                num_warps=4,
            )
    return tuple(
        contiguous_cast(d, x.dtype) if d is not None else None
        for d, x in zip(buffers, inputs)
    )


def sparse_addmm_backward(
    grad_output, self, mat1, mat2, *, beta=1.0, alpha=1.0, needs_input_grad=None
):
    """Return the requested bias, sparse and dense gradients in argument order."""
    from flag_gems.ops._sparse_addmm import _to_csr

    if needs_input_grad is None:
        needs_input_grad = (True, True, True)
    if mat1.layout not in (torch.sparse_csr, torch.sparse_csc, torch.sparse_coo):
        raise RuntimeError(
            f"_sparse_addmm_backward: mat1 must be CSR, CSC or COO, "
            f"but got {mat1.layout}"
        )

    csr = _to_csr(mat1)
    db, dv, dw = _addmm_vjp(
        grad_output,
        self,
        csr.crow_indices(),
        csr.col_indices(),
        csr.values(),
        mat2,
        beta,
        alpha,
        needs_input_grad,
    )
    return db, _restore_values(mat1, csr, dv) if dv is not None else None, dw


class _SparseAddmmFunction(torch.autograd.Function):
    """Autograd bridge for ``_sparse_addmm``'s engine-derived gradient.

    ATen owns the ``SparseAddmmBackward0`` formula and FlagGems only serves the
    device key, so the native sparse CUDA backward would run even when the
    forward kernel is FlagGems'.  Pairing this wrapper with an Autograd
    fallthrough for ``aten::_sparse_addmm`` (the ``clone`` /
    ``adaptive_avg_pool3d`` precedent) routes the differentiable path through
    the Triton kernels while inference keeps the forward-only entry.
    """

    @staticmethod
    def forward(ctx, self, mat1, mat2, beta, alpha):
        ctx.save_for_backward(self, mat1, mat2)
        ctx.beta = beta
        ctx.alpha = alpha
        from flag_gems.ops._sparse_addmm import _sparse_addmm_impl

        return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha)

    @staticmethod
    def backward(ctx, grad_output):
        self, mat1, mat2 = ctx.saved_tensors
        grad_self, grad_mat1, grad_mat2 = sparse_addmm_backward(
            grad_output,
            self,
            mat1,
            mat2,
            beta=ctx.beta,
            alpha=ctx.alpha,
            needs_input_grad=ctx.needs_input_grad,
        )
        return grad_self, grad_mat1, grad_mat2, None, None
