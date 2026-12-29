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

import builtins
import logging
import math
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_max
from flag_gems.utils.vtc_extrema import (
    flat_extremum,
    flat_vjp,
    full_vjp,
    global_storage,
)
from flag_gems.utils.vtc_selection import merge_launch, select_launch, selection_vjp

logger = logging.getLogger(__name__)

MinResult = namedtuple("min", ["values", "indices"])


@libentry()
@triton.jit
def min_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
    multiplicity=None,
    peaks=None,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M
    max_value = get_dtype_max(inp.type.element_ty)
    inp_val = tl.load(inp_ptrs, mask=mask, other=max_value)
    if (
        inp.type.element_ty.is_floating()
        and inp.type.element_ty.primitive_bitwidth >= 16
    ):
        min_val, count, total, peak = flat_extremum(
            inp_val, mask, None, None, offset, False
        )
        if multiplicity is not None:
            tl.store(multiplicity + pid, count)
            tl.store(peaks + pid, peak)
            min_val = total
    else:
        min_val = tl.min(inp_val)
    mid_ptr = mid + pid
    tl.store(mid_ptr, min_val)


@libentry()
@triton.jit
def min_kernel_2(mid, out, mid_size, BLOCK_MID: tl.constexpr, multiplicity, peaks):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < mid_size
    max_value = get_dtype_max(mid.type.element_ty)
    mid_val = tl.load(mid_ptrs, mask=mask, other=max_value)
    if (
        mid.type.element_ty.is_floating()
        and mid.type.element_ty.primitive_bitwidth >= 16
    ):
        peak = tl.load(peaks + offset, mask, other=max_value)
        min_val, _, _, _ = flat_extremum(
            peak, mask, mid_val, multiplicity, offset, False
        )
    else:
        min_val = tl.min(mid_val)
    tl.store(out, min_val)


def heur_block_n(args):
    return triton.next_power_of_2(args["N"])


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("naive_reduction"),
    key=["M", "N"],
)
@triton.jit
def min_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REUSE_INDEX: tl.constexpr = False,
):
    # set offset
    pid_m = ext.program_id(0)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    # you just cannot create a function that return a tl.dtype in triton lang
    acc_type = tl.float32 if dtype is tl.bfloat16 else dtype
    max_value = get_dtype_max(dtype)
    min_values = tl.full([BLOCK_M], dtype=acc_type, value=max_value)
    argmin_values = tl.full([BLOCK_M], dtype=tl.int64, value=0)
    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N + n_offset[None, :]
        mask = m_offset[:, None] < M and n_offset[None, :] < N
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value)
        local_min, local_argmin = tl.min(inp_vals, 1, return_indices=True)
        # if return indices is not supported, call a tl.argmax in addition
        # local_argmin = tl.argmin(inp_vals, 1)
        update = local_min < min_values
        min_values = tl.where(update, local_min, min_values)
        argmin_values = tl.where(update, start_n + local_argmin, argmin_values)

    offset_index = m_offset
    out_value_ptrs = out_value + offset_index
    out_index_ptrs = out_index + offset_index
    mask1 = m_offset < M
    if REUSE_INDEX:
        argmin_values = tl.load(out_index_ptrs, mask1, other=0)
    else:
        tl.store(out_index_ptrs, argmin_values, mask=mask1)
    if dtype.is_floating():
        selected = tl.load(inp + m_offset * N + argmin_values, mask1, other=0.0)
        # The original generic loop can leave its neutral initial value
        # for an unordered row. Preserve that behavior on the full route.
        if not REUSE_INDEX:
            selected = tl.where(selected != selected, min_values, selected)
        tl.store(out_value_ptrs, selected, mask=mask1)
    else:
        tl.store(out_value_ptrs, min_values, mask=mask1)


def min(inp):
    if torch.is_grad_enabled() and inp.requires_grad and inp.is_floating_point():
        return MinFunction.apply(inp)
    logger.debug("GEMS MIN")
    inp = inp.contiguous()
    M = inp.numel()
    if M == 0:
        raise RuntimeError("min(): expected a non-empty input")
    if runtime.device.vendor_name == "nvidia" and M <= 4096:
        out = torch.empty([], dtype=inp.dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            min_kernel_1[(1,)](inp, out, M, triton.next_power_of_2(M), None, None)
        return out
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
    mid_size = triton.cdiv(M, block_size)
    block_mid = triton.next_power_of_2(mid_size)

    dtype = inp.dtype
    (mid,), (counts, peaks) = global_storage(inp, mid_size, 1)
    out = torch.empty([], dtype=dtype, device=inp.device)

    with torch_device_fn.device(inp.device):
        min_kernel_1[(mid_size, 1, 1)](inp, mid, M, block_size, counts, peaks)
        min_kernel_2[(1, 1, 1)](mid, out, mid_size, block_mid, counts, peaks)
    return out


@triton.jit
def _select_extreme(value, index, other, other_index):
    earlier = index < other_index
    choose = (value < other) | ((value == other) & earlier)
    if value.dtype.is_floating():
        a_nan = value != value
        b_nan = other != other
        choose = (choose & ~b_nan) | (a_nan & (~b_nan | earlier))
    return tl.where(choose, value, other), tl.where(choose, index, other_index)


@triton.jit
def _dense_extreme(
    X,
    Values,
    Indices,
    N: tl.constexpr,
    INNER: tl.constexpr,
    TILES: tl.constexpr,
    BI: tl.constexpr,
    BR: tl.constexpr,
    WIDE: tl.constexpr,
    CHUNK: tl.constexpr,
    REUSE_INDEX: tl.constexpr = False,
):
    pid = tl.program_id(0)
    outer = pid // TILES
    col = (pid % TILES) * BI + tl.arange(0, BI)
    if WIDE:
        outer = outer.to(tl.int64)
    part = tl.program_id(1)
    r = tl.arange(0, BR)
    sentinel = get_dtype_max(X.dtype.element_ty)
    dtype: tl.constexpr = X.dtype.element_ty
    acc: tl.constexpr = (
        tl.float32 if dtype == tl.bfloat16 or dtype == tl.float16 else dtype
    )
    best = tl.full((BR, BI), sentinel, acc)
    arg = tl.full((BR, BI), N, tl.int32)
    for start in range(part * CHUNK, tl.minimum(N, (part + 1) * CHUNK), BR):
        idx = start + r
        mask = (idx[:, None] < N) & (col[None, :] < INNER)
        val = tl.load(
            X + (outer * N + idx[:, None]) * INNER + col[None, :], mask, sentinel
        ).to(acc)
        best, arg = _select_extreme(
            best, arg, val, tl.broadcast_to(idx[:, None], (BR, BI))
        )
    value, index = tl.reduce((best, arg), 0, _select_extreme)
    dst = (outer * tl.num_programs(1) + part) * INNER + col
    if REUSE_INDEX:
        index = tl.load(Indices + dst, col < INNER, other=0)
    if X.dtype.element_ty.is_floating():
        value = tl.load(X + (outer * N + index) * INNER + col, col < INNER, other=0.0)
    tl.store(Values + dst, value, col < INNER)
    if not REUSE_INDEX:
        tl.store(Indices + dst, index, col < INNER)


@triton.jit
def _merge_extremes(
    PartValues,
    PartIndices,
    Values,
    Indices,
    PARTS: tl.constexpr,
    INNER: tl.constexpr,
    TILES: tl.constexpr,
    BI: tl.constexpr,
    BP: tl.constexpr,
    CHUNK: tl.constexpr,
    REUSE_INDEX: tl.constexpr = False,
):
    pid = tl.program_id(0)
    outer = (pid // TILES).to(tl.int64)
    col = (pid % TILES) * BI + tl.arange(0, BI)
    parts = tl.arange(0, BP)
    src = (outer * PARTS + parts[:, None]) * INNER + col[None, :]
    mask = (col[None, :] < INNER) & (parts[:, None] < PARTS)
    v = tl.load(PartValues + src, mask, get_dtype_max(PartValues.dtype.element_ty))
    if v.dtype == tl.float16 or v.dtype == tl.bfloat16:
        v = v.to(tl.float32)
    i = tl.load(PartIndices + src, mask, 2147483647)
    value, index = tl.reduce((v, i), 0, _select_extreme)
    if REUSE_INDEX:
        index = tl.load(Indices + outer * INNER + col, col < INNER, other=0)
    if PartValues.dtype.element_ty.is_floating():
        winner = index // CHUNK
        value = tl.load(
            PartValues + (outer * PARTS + winner) * INNER + col, col < INNER, other=0.0
        )
    tl.store(Values + outer * INNER + col, value, col < INNER)
    if not REUSE_INDEX:
        tl.store(Indices + outer * INNER + col, index, col < INNER)


@triton.jit
def _dense_extreme_rows(
    X,
    Values,
    Indices,
    M,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WIDE: tl.constexpr,
    REUSE_INDEX: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    row = pid * BM + tl.arange(0, BM)
    col = tl.arange(0, BN)
    sentinel = get_dtype_max(X.dtype.element_ty)
    values = tl.load(
        X + row[:, None] * N + col[None, :],
        (row[:, None] < M) & (col[None, :] < N),
        sentinel,
    )
    if values.dtype == tl.float16 or values.dtype == tl.bfloat16:
        values = values.to(tl.float32)
    reduced, index = tl.reduce(
        (values, tl.broadcast_to(col[None, :], (BM, BN))), 1, _select_extreme
    )
    # Use the selected input as the primal value. The discrete joint
    # reduction determines its address, including first-index ties.
    if REUSE_INDEX:
        index = tl.load(Indices + row, row < M, other=0)
    if X.dtype.element_ty.is_floating():
        reduced = tl.load(X + row * N + index, row < M, other=0.0)
    tl.store(Values + row, reduced, row < M)
    if not REUSE_INDEX:
        tl.store(Indices + row, index, row < M)


def min_dim(inp, dim=None, keepdim=False, *, _ctx=None):
    if torch.is_grad_enabled() and inp.requires_grad and inp.is_floating_point():
        values, indices = MinDimFunction.apply(inp, dim, keepdim)
        return MinResult(values, indices)
    logger.debug("GEMS MIN_DIM")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    shape = list(inp.shape)
    dim = dim % inp.ndim
    if (
        runtime.device.vendor_name == "nvidia"
        and inp.is_contiguous()
        and not inp.is_neg()
        and not inp.is_complex()
        and 0 < shape[dim] < 2**31
    ):
        n = shape[dim]
        inner = math.prod(shape[dim + 1 :])
        outer = math.prod(shape[:dim])
        shape[dim] = 1
        values = torch.empty(shape, dtype=inp.dtype, device=inp.device)
        indices = torch.empty(shape, dtype=torch.int64, device=inp.device)
        if values.numel():
            wide = inp.numel() >= 2**31
            with torch_device_fn.device(inp.device):
                if inner == 1 and n <= 8192:
                    bn = triton.next_power_of_2(n)
                    bm = builtins.max(1, builtins.min(32, 1024 // bn))
                    select_launch(
                        _ctx,
                        _dense_extreme_rows,
                        (triton.cdiv(outer, bm),),
                        inp,
                        values,
                        indices,
                        outer,
                        n,
                        bm,
                        bn,
                        wide,
                        num_warps=4,
                    )
                else:
                    bi = builtins.min(64, triton.next_power_of_2(inner))
                    tiles = triton.cdiv(inner, bi)
                    chunk = triton.next_power_of_2(n)
                    if n >= 1024 and (inner > 1 or outer * tiles < 256):
                        target = builtins.max(1, triton.cdiv(512, outer * tiles))
                        chunk = triton.next_power_of_2(
                            builtins.max(128, triton.cdiv(n, target))
                        )
                    parts = triton.cdiv(n, chunk)
                    br = builtins.min(chunk, builtins.max(32, 4096 // bi))
                    part_values, part_indices = values, indices
                    if parts > 1:
                        part_values = torch.empty(
                            (outer, parts, inner), dtype=inp.dtype, device=inp.device
                        )
                        part_indices = torch.empty(
                            (outer, parts, inner), dtype=torch.int32, device=inp.device
                        )
                    select_launch(
                        _ctx,
                        _dense_extreme,
                        (outer * tiles, parts),
                        inp,
                        part_values,
                        part_indices,
                        n,
                        inner,
                        tiles,
                        bi,
                        br,
                        wide,
                        chunk,
                        num_warps=4,
                    )
                    if parts > 1:
                        merge_launch(
                            _ctx,
                            _merge_extremes,
                            (outer * tiles,),
                            part_values,
                            part_indices,
                            values,
                            indices,
                            parts,
                            inner,
                            tiles,
                            bi,
                            triton.next_power_of_2(parts),
                            chunk,
                            num_warps=4,
                        )
        if not keepdim:
            values, indices = values.squeeze(dim), indices.squeeze(dim)
        return MinResult(values, indices)
    inp = dim_compress(inp, dim)
    N = shape[dim]
    shape[dim] = 1
    M = inp.numel() // N

    out_value = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    out_index = torch.empty(shape, dtype=torch.int64, device=inp.device)

    if not keepdim:
        out_value = torch.squeeze(out_value, dim)
        out_index = torch.squeeze(out_index, dim)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(inp.device):
        _, meta = min_kernel[grid](inp, out_value, out_index, M, N)
        if _ctx is not None:
            _ctx.selection = (min_kernel.jit_function, grid(meta), (M, N), meta)
    Min_out = namedtuple("min", ["values", "indices"])
    out = Min_out(values=out_value, indices=out_index)
    return out


# ---------------------------------------------------------------------------
# Backward
#
# Neither `aten::min(Tensor)` nor `aten::min.dim` has an independently
# registered backward kernel: both adjoints come from the autograd engine
# (`evenly_distribute_backward` and `value_selecting_reduction_backward`
# respectively).  We therefore attach the adjoint with `torch.autograd.Function`
# and run it with Triton:
#
#   * global `min(x)` splits `grad_output` evenly between every entry that is
#     equal to the minimum, so the tie count is a global reduction that has to
#     run inside the backward;
#   * `min(x, dim)` scatters `grad_output` onto the single saved argmin index
#     (`indices` is a non-differentiable `int64` tensor), so the adjoint only
#     needs the reduced layout.
# ---------------------------------------------------------------------------


def _min_backward_global(grad_output, inp, result):
    if runtime.device.vendor_name == "nvidia" and inp.numel() <= 4096:
        return flat_vjp(min_kernel_1, inp, result, grad_output)
    return full_vjp(
        min_kernel_1,
        min_kernel_2,
        inp,
        (result,),
        (grad_output,),
        storage=global_storage,
    )


def _min_backward_dim(grad_output, inp, indices, dim, *, _ctx=None):
    if dim < -inp.ndim or dim >= inp.ndim:
        raise IndexError("Dimension out of range")
    return selection_vjp(_ctx, inp, None, indices, grad_output, dim, min_kernel)


class MinFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        result = min(inp)
        ctx.save_for_backward(inp, result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None
        inp, result = ctx.saved_tensors
        return _min_backward_global(grad_output, inp, result)


class MinDimFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        values, indices = min_dim(inp, dim, keepdim, _ctx=ctx)
        ctx.save_for_backward(inp, indices)
        ctx.dim = dim
        ctx.mark_non_differentiable(indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        if grad_values is None:
            return None, None, None
        inp, indices = ctx.saved_tensors
        return (
            _min_backward_dim(grad_values, inp, indices, ctx.dim, _ctx=ctx),
            None,
            None,
        )


def min_backward(grad_output, inp, result, indices=None, dim=None):
    """Return the min gradient; the dim overload requires its saved indices."""
    if dim is None:
        return _min_backward_global(grad_output, inp, result)
    if indices is None:
        raise ValueError("min_backward requires indices when dim is specified")
    return _min_backward_dim(grad_output, inp, indices, dim)
