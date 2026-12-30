# Copyright 2026 FlagOS Contributors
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

import torch
import triton
import triton.language as tl

from flag_gems.utils.vtc_experimental import layout_vjp


@triton.jit
def permute_kernel(
    x_ptr,  # *Pointer* to input tensor
    y_ptr,  # *Pointer* to output tensor
    n_elements,  # total number of elements
    ndim,  # number of dimensions
    in_strides_perm_ptr,  # int64[ndim]: input strides permuted by dims
    out_shape_ptr,  # int64[ndim]: output shape
    out_postfix_ptr,  # int64[ndim]: product of sizes after each axis in output
    BLOCK_SIZE: tl.constexpr,
    MAX_DIMS: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    offs64 = offs.to(tl.int64)
    in_index = tl.zeros([BLOCK_SIZE], dtype=tl.int64)

    for k in range(MAX_DIMS):
        cond = k < ndim
        step_k = tl.load(out_postfix_ptr + k, mask=cond, other=1).to(tl.int64)
        size_k = tl.load(out_shape_ptr + k, mask=cond, other=1).to(tl.int64)
        stride_k = tl.load(in_strides_perm_ptr + k, mask=cond, other=0).to(tl.int64)
        coord_k = (offs64 // step_k) % size_k
        in_index += coord_k * stride_k

    vals = tl.load(x_ptr + in_index, mask=mask)
    tl.store(y_ptr + offs64, vals, mask=mask)


def permute(*args, **kwargs):
    # Parse arguments to support common PyTorch calling patterns
    if len(args) == 0:
        raise TypeError("permute() missing required argument: 'input'")

    x = args[0]
    if not isinstance(x, torch.Tensor):
        raise TypeError("First argument to permute must be a torch.Tensor")

    # Determine dims from args/kwargs
    dims = kwargs.get("dims", None)
    if dims is None:
        # If two args and second is sequence, treat as dims
        if len(args) == 2 and isinstance(args[1], (list, tuple)):
            dims = args[1]
        else:
            # Treat remaining positional args as dims varargs
            dims = args[1:]
    dims = tuple(int(d) for d in dims)

    ndim = x.dim()
    if len(dims) != ndim:
        raise ValueError(
            f"permute(): dims length {len(dims)} does not match tensor ndim {ndim}"
        )

    # Normalize negative dims and validate permutation
    dims = tuple([d % ndim for d in dims])
    if len(set(dims)) != ndim:
        raise ValueError(
            "permute(): dims must be a permutation of [0..ndim-1] with no repeats"
        )

    if not x.is_cuda:
        raise AssertionError("Input tensor must be on CUDA device")

    return _materialize(x, dims)


def _materialize(x, dims, *, out=None, entry=permute_kernel):
    ndim = x.dim()
    device = x.device
    dtype = x.dtype

    in_shape = tuple(x.shape)
    out_shape = tuple(in_shape[d] for d in dims)

    # Prepare strides in elements
    in_strides = tuple(x.stride())
    in_strides_perm = tuple(in_strides[d] for d in dims)

    # Compute postfix products for output shape: prod(out_shape[k+1:])
    out_postfix = []
    p = 1
    for size in reversed(out_shape):
        out_postfix.append(p)
        p *= int(size)
    out_postfix = list(reversed(out_postfix))

    # Create output tensor (contiguous layout)
    if out is None:
        out = torch.empty(out_shape, dtype=dtype, device=device)

    n_elements = out.numel()
    if n_elements == 0:
        return out

    # Move metadata to device (int64)
    in_strides_perm_t = torch.tensor(in_strides_perm, dtype=torch.int64, device=device)
    out_shape_t = torch.tensor(out_shape, dtype=torch.int64, device=device)
    out_postfix_t = torch.tensor(out_postfix, dtype=torch.int64, device=device)

    block = 1024
    axes = 16
    launch = {}
    if entry is not permute_kernel:
        # Each padded axis still costs a dynamic i64 division and remainder.
        # The VJP already knows the rank, and needs fewer live indices.
        axes = max(1, ndim)
        if triton.cdiv(n_elements, 64) <= 2**31 - 1:
            block = 32 if n_elements <= 8192 else 64
            launch = dict(num_warps=1)

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    entry[grid](
        x,
        out,
        n_elements,
        ndim,
        in_strides_perm_t,
        out_shape_t,
        out_postfix_t,
        BLOCK_SIZE=block,
        MAX_DIMS=axes,
        **launch,
    )
    return out


def primal_vjp(grad, x, dims):
    """Use the same logical permutation and metadata tensors in reverse."""
    if x.ndim > 16:
        raise ValueError("The forward unrolls at most 16 axes")
    dims = tuple(int(d) % x.ndim for d in dims)
    if sorted(dims) != list(range(x.ndim)) or grad.shape != x.permute(dims).shape:
        raise ValueError("Invalid permutation or cotangent shape")

    def launch(entry, a, g):
        _materialize(a, dims, out=g, entry=entry)

    return layout_vjp(permute_kernel, grad, x, launch)
