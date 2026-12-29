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

import logging
import math
from typing import List, Tuple, Union

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_min
from flag_gems.utils.vtc_cumulative import selected_scan_vjp, staged_scan_vjp

Tensor = torch.Tensor

logger = logging.getLogger(__name__)


@triton.jit
def tl_cummax(input, index, axis=0):
    return tl.associative_scan(
        (input, index), axis, ext.maximum_with_index_tie_break_right
    )


@triton.jit
def part_max_with_index(inp_vals, in_indices_vals):
    """Part max and the index of its rightmost occurrence.

    The tuple reduce above is not used here: on some backends it published
    the partial max of a partially filled block taken from other blocks
    (wrong value and index), while a plain max plus an equality select is
    exact. NaNs count as the maximum (torch's cummax treats them as equal
    and greater than every number), so an all-NaN-sensitive select is used.
    """
    part_max = tl.max(inp_vals, axis=0)
    if tl.constexpr(inp_vals.dtype.is_floating()):
        nan_mask = inp_vals != inp_vals
        any_nan = tl.max(nan_mask.to(tl.int32), axis=0)
        part_max = tl.where(
            any_nan != 0, tl.full((), float("nan"), inp_vals.dtype), part_max
        )
        sel = (inp_vals == part_max) | nan_mask
    else:
        sel = inp_vals == part_max
    part_indices = tl.max(tl.where(sel, in_indices_vals, -1), axis=0)
    return part_max, part_indices


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def part_max_kernel(
    inp,
    in_indices,
    partial_max,
    partial_max_indices,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    USE_OUT_INDICES: tl.constexpr,
    REUSE_INDEX: tl.constexpr = False,
):
    """Publishes the max (and its rightmost index) of one contiguous part.

    Kept separate from the scan kernel on purpose: with the tuple scan in the
    same program, the later reduce read corrupted lanes on some backends.
    """
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    if REUSE_INDEX:
        selected = tl.load(partial_max_indices + pid)
    else:
        min_value = get_dtype_min(inp.type.element_ty)
        safe = tl.minimum(offset, n_elements - 1)
        inp_vals = tl.load(inp + safe)
        if tl.constexpr(inp_vals.dtype.is_floating()):
            inp_vals = tl.where(mask, inp_vals, float("-inf"))
        else:
            inp_vals = tl.where(mask, inp_vals, min_value)
        if (
            tl.constexpr(inp_vals.dtype.is_int64())
            or tl.constexpr(inp_vals.dtype.is_uint64())
        ) or tl.constexpr(inp_vals.dtype.is_fp64()):
            inp_vals = inp_vals
        elif tl.constexpr(inp_vals.dtype.is_int()):
            inp_vals = inp_vals.to(tl.int32)
        else:
            inp_vals = inp_vals.to(tl.float32)
        if tl.constexpr(USE_OUT_INDICES):
            in_indices_vals = tl.load(in_indices + safe)
            in_indices_vals = tl.where(mask, in_indices_vals, -1)
        else:
            in_indices_vals = tl.where(mask, offset, -1)

        part_max_via_max, part_max_indices_via_max = part_max_with_index(
            inp_vals, in_indices_vals
        )
        selected = part_max_indices_via_max
        tl.store(partial_max_indices + pid, selected)
    if REUSE_INDEX or not USE_OUT_INDICES:
        value = tl.load(inp + (selected))
        tl.store(partial_max + pid, value)
    else:
        tl.store(partial_max + pid, part_max_via_max)


@libentry()
@triton.jit(do_not_specialize=["part_num"])
def part_max_abc_kernel(
    inp,
    in_indices,
    partial_max,
    partial_max_indices,
    B,
    C,
    part_num,
    BLOCK_SIZE: tl.constexpr,
    USE_OUT_INDICES: tl.constexpr,
    REUSE_INDEX: tl.constexpr = False,
):
    """The ABC-layout counterpart of part_max_kernel (scan along dim B)."""
    a_idx = ext.program_id(0)
    pid_b = ext.program_id(1)
    c_idx = ext.program_id(2)

    b_idx = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = b_idx < B

    part_offset = a_idx * part_num * C + c_idx + pid_b * C
    if REUSE_INDEX:
        selected = tl.load(partial_max_indices + part_offset)
    else:
        min_value = get_dtype_min(inp.type.element_ty)
        safe_off = a_idx * B * C + tl.minimum(b_idx, B - 1) * C + c_idx
        inp_vals = tl.load(inp + safe_off)
        if tl.constexpr(inp_vals.dtype.is_floating()):
            inp_vals = tl.where(mask, inp_vals, float("-inf"))
        else:
            inp_vals = tl.where(mask, inp_vals, min_value)
        if (
            tl.constexpr(inp_vals.dtype.is_int64())
            or tl.constexpr(inp_vals.dtype.is_uint64())
        ) or tl.constexpr(inp_vals.dtype.is_fp64()):
            inp_vals = inp_vals
        elif tl.constexpr(inp_vals.dtype.is_int()):
            inp_vals = inp_vals.to(tl.int32)
        else:
            inp_vals = inp_vals.to(tl.float32)
        if tl.constexpr(USE_OUT_INDICES):
            in_indices_vals = tl.load(in_indices + safe_off)
            in_indices_vals = tl.where(mask, in_indices_vals, -1)
        else:
            in_indices_vals = tl.where(mask, b_idx, -1)

        part_max_via_max, part_max_indices_via_max = part_max_with_index(
            inp_vals, in_indices_vals
        )
        selected = part_max_indices_via_max
        tl.store(partial_max_indices + part_offset, selected)
    if REUSE_INDEX or not USE_OUT_INDICES:
        value = tl.load(inp + (a_idx * B * C + selected * C + c_idx))
        tl.store(partial_max + part_offset, value)
    else:
        tl.store(partial_max + part_offset, part_max_via_max)


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def add_base_max_kernel(
    out,
    out_indices,
    partial_max,
    partial_max_indices,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    REUSE_POSITIONS: tl.constexpr = False,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    out_ptrs = out + offset
    out_indices_ptrs = out_indices + offset
    out_vals = tl.load(out_ptrs, mask=mask)
    out_indices = tl.load(out_indices_ptrs, mask=mask)

    if pid > 0:
        partial_max_ptrs = partial_max + pid - 1
        last_part_max_via_max = tl.load(partial_max_ptrs)
        partial_max_indices_ptrs = partial_max_indices + pid - 1
        last_part_max_index_via_max = tl.load(partial_max_indices_ptrs)

        if REUSE_POSITIONS:
            take_out = out_indices >= pid * BLOCK_SIZE
        elif tl.constexpr(out_vals.dtype.is_floating()):
            # The local (rightmost) sample wins a tie, including
            # when both inputs are NaN. Use that same predicate
            # for the selected value and the index.
            out_nan = out_vals != out_vals
            last_nan = last_part_max_via_max != last_part_max_via_max
            take_out = tl.where(
                last_nan, out_nan, out_nan | (out_vals >= last_part_max_via_max)
            )
        else:
            take_out = out_vals >= last_part_max_via_max
        final_vals = tl.where(take_out, out_vals, last_part_max_via_max)
        tl.store(out_ptrs, final_vals.to(out_vals.dtype), mask=mask)
        if not REUSE_POSITIONS:
            final_indices = tl.where(take_out, out_indices, last_part_max_index_via_max)
            tl.store(out_indices_ptrs, final_indices, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "part_base"])
def scan_part_max_kernel(
    inp,
    out,
    in_indices,
    out_indices,
    n_elements,
    part_base,
    BLOCK_SIZE: tl.constexpr,
    USE_OUT_INDICES: tl.constexpr,
    REUSE_INDEX: tl.constexpr = False,
    INDEX_STRIDE: tl.constexpr = 1,
):
    pid = part_base + ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    if REUSE_INDEX:
        loc = tl.load(out_indices + offset, mask, other=0) // INDEX_STRIDE
    else:
        min_value = get_dtype_min(inp.type.element_ty)
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=min_value)
        if (
            tl.constexpr(inp_vals.dtype.is_int64())
            or tl.constexpr(inp_vals.dtype.is_uint64())
        ) or tl.constexpr(inp_vals.dtype.is_fp64()):
            inp_vals = inp_vals
        elif tl.constexpr(inp_vals.dtype.is_int()):
            inp_vals = inp_vals.to(tl.int32)
        else:
            inp_vals = inp_vals.to(tl.float32)
        if tl.constexpr(USE_OUT_INDICES):
            in_indices_ptrs = in_indices + offset
            in_indices_vals = tl.load(in_indices_ptrs, mask=mask)
        else:
            in_indices_vals = offset
        result, cummax_indices = tl_cummax(inp_vals, in_indices_vals, axis=0)

        loc = cummax_indices
        tl.store(out_indices + offset, loc, mask)
    if REUSE_INDEX or not USE_OUT_INDICES:
        # The local scan chooses the rightmost winner. Its global
        # location is the only input needed to replay the value load.
        value = tl.load(inp + (loc), mask, other=0.0)
        tl.store(out + offset, value, mask)
    else:
        # The recursive scan stores absolute positions, not offsets
        # into this shorter array of between-tile extrema.
        tl.store(out + offset, result, mask)


def scan_then_fan_col(inp, out, out_indices, n_ele, dtype, use_out_indices=False):
    # TODO(all): tune on target board
    BLOCK_SIZE = 1024
    if n_ele <= 1024:
        # Blocks wider than 1024 lanes fail to lower on some backends, so
        # larger inputs are split into several 1024-wide parts.
        BLOCK_SIZE = triton.next_power_of_2(n_ele)
    part_num = math.ceil(n_ele / BLOCK_SIZE)
    need_partial = True if part_num >= 2 else False
    if need_partial:
        partial_max = torch.empty(part_num, dtype=dtype, device=inp.device)
        partial_max_indices = torch.empty(
            part_num, dtype=torch.int64, device=inp.device
        )
    else:
        partial_max = None
        partial_max_indices = None

    grid = (part_num,)
    full_parts = n_ele // BLOCK_SIZE
    with torch_device_fn.device(inp.device):
        # Published before the scan for the same reason as in scan_then_fan.
        if need_partial:
            part_max_kernel[grid](
                inp,
                out_indices,
                partial_max,
                partial_max_indices,
                n_ele,
                BLOCK_SIZE,
                use_out_indices,
            )
        # The tail part's partially-active masked store corrupts other blocks
        # when it shares a launch with them, so it runs in its own launch.
        if full_parts:
            scan_part_max_kernel[(full_parts,)](
                inp,
                out,
                out_indices,
                out_indices,
                n_ele,
                0,
                BLOCK_SIZE,
                use_out_indices,
            )
        if n_ele % BLOCK_SIZE:
            scan_part_max_kernel[(1,)](
                inp,
                out,
                out_indices,
                out_indices,
                n_ele,
                full_parts,
                BLOCK_SIZE,
                use_out_indices,
            )

    if part_num >= 2:
        scan_then_fan_col(
            partial_max,
            partial_max,
            partial_max_indices,
            part_num,
            dtype,
            use_out_indices=True,
        )
        with torch_device_fn.device(inp.device):
            add_base_max_kernel[grid](
                out, out_indices, partial_max, partial_max_indices, n_ele, BLOCK_SIZE
            )


@libentry()
@triton.jit(do_not_specialize=["part_num", "part_base"])
def scan_part_max_abc_kernel(
    inp,
    out,
    in_indices,
    out_indices,
    B,
    C,
    part_num,
    part_base,
    BLOCK_SIZE: tl.constexpr,
    USE_OUT_INDICES: tl.constexpr,
    REUSE_INDEX: tl.constexpr = False,
    INDEX_STRIDE: tl.constexpr = 1,
):
    pid_a = ext.program_id(0)
    pid_b = part_base + ext.program_id(1)
    pid_c = ext.program_id(2)

    a_idx = pid_a
    b_idx = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    c_idx = pid_c

    offset = a_idx * B * C + b_idx * C + c_idx

    mask = b_idx < B
    if REUSE_INDEX:
        loc = tl.load(out_indices + offset, mask, other=0) // INDEX_STRIDE
    else:
        min_value = get_dtype_min(inp.type.element_ty)
        # Clamped load + select instead of a masked strided load: the masked form
        # is miscompiled by some backends, which then read other blocks' data
        # (visible as a wrong partial max for the last, partially-filled block).
        safe_off = a_idx * B * C + tl.minimum(b_idx, B - 1) * C + c_idx
        inp_vals = tl.load(inp + safe_off)
        inp_vals = tl.where(mask, inp_vals, min_value)
        if (
            tl.constexpr(inp_vals.dtype.is_int64())
            or tl.constexpr(inp_vals.dtype.is_uint64())
        ) or tl.constexpr(inp_vals.dtype.is_fp64()):
            inp_vals = inp_vals
        elif tl.constexpr(inp_vals.dtype.is_int()):
            inp_vals = inp_vals.to(tl.int32)
        else:
            inp_vals = inp_vals.to(tl.float32)
        if tl.constexpr(USE_OUT_INDICES):
            in_indices_vals = tl.load(out_indices + safe_off)
            in_indices_vals = tl.where(mask, in_indices_vals, -1)
        else:
            in_indices_vals = b_idx
        result, cummax_indices = tl_cummax(inp_vals, in_indices_vals, axis=0)

        loc = cummax_indices
        tl.store(out_indices + offset, loc, mask)
    if REUSE_INDEX or not USE_OUT_INDICES:
        # The local scan chooses the rightmost winner. Its global
        # location is the only input needed to replay the value load.
        value = tl.load(inp + (a_idx * B * C + loc * C + c_idx), mask, other=0.0)
        tl.store(out + offset, value, mask)
    else:
        # The recursive scan stores absolute positions, not offsets
        # into this shorter array of between-tile extrema.
        tl.store(out + offset, result, mask)


@libentry()
@triton.jit(do_not_specialize=["part_num"])
def add_base_max_abc_kernel(
    out,
    out_indices,
    partial_max,
    partial_max_indices,
    B,
    C,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid_a = ext.program_id(0)
    pid_b = ext.program_id(1)
    pid_c = ext.program_id(2)

    a_idx = pid_a
    b_idx = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    c_idx = pid_c

    base_offset = a_idx * B * C + c_idx
    offset = base_offset + b_idx * C
    base_part_offset = a_idx * part_num * C + c_idx
    last_part_offset = base_part_offset + (pid_b - 1) * C

    mask = b_idx < B
    out_ptrs = out + offset
    out_vals = tl.load(out_ptrs, mask=mask)
    out_indices_ptrs = out_indices + offset
    out_indices = tl.load(out_indices_ptrs, mask=mask)

    if pid_b > 0:
        partial_max_ptrs = partial_max + last_part_offset
        last_part_max_via_max = tl.load(partial_max_ptrs)
        partial_max_index_ptrs = partial_max_indices + last_part_offset
        last_part_max_index_via_max = tl.load(partial_max_index_ptrs)

        if tl.constexpr(out_vals.dtype.is_floating()):
            # NaN is the maximum in torch's cummax, and tl.maximum drops it
            # on some backends, so handle it explicitly: any NaN wins, and
            # the local (later) index wins when both sides are NaN.
            out_nan = out_vals != out_vals
            last_nan = last_part_max_via_max != last_part_max_via_max
            # Nested selects, not `~scalar_bool`: the backend miscompiles a
            # negated 0-d boolean (it broadcasts as true).
            take_out = tl.where(
                last_nan, out_nan, out_nan | (out_vals >= last_part_max_via_max)
            )
            nan_value = tl.full((), float("nan"), out_vals.dtype)
            final_vals = tl.where(
                out_nan,
                nan_value,
                tl.where(
                    last_nan,
                    nan_value,
                    tl.maximum(out_vals, last_part_max_via_max),
                ),
            )
        else:
            take_out = out_vals >= last_part_max_via_max
            final_vals = tl.maximum(out_vals, last_part_max_via_max)
        final_indices = tl.where(take_out, out_indices, last_part_max_index_via_max)
        tl.store(out_ptrs, final_vals.to(out_vals.dtype), mask=mask)
        tl.store(out_indices_ptrs, final_indices, mask=mask)


def scan_then_fan(inp, out, out_indices, A, B, C, dtype, use_out_indices=False):
    # TODO(all): tune on target board
    # 1024-lane blocks fail to lower for fp32 inputs on some backends; 512
    # compiles and stays exact (the parts are merged by the fan pass).
    BLOCK_SIZE = 512
    if B <= 512:
        BLOCK_SIZE = triton.next_power_of_2(B)
    part_num = math.ceil(B / BLOCK_SIZE)
    need_partial = True if part_num >= 2 else False
    if need_partial:
        partial_max = torch.empty(A, part_num, C, dtype=dtype, device=inp.device)
        partial_max_indices = torch.empty(
            A, part_num, C, dtype=torch.int64, device=inp.device
        )
    else:
        partial_max = None
        partial_max_indices = None

    grid = (A, part_num, C)
    full_parts = B // BLOCK_SIZE
    with torch_device_fn.device(inp.device):
        # The partials are published before the scan: a recursive call scans
        # its own index array in place, so the per-part index must be read
        # from the pre-scan values.
        if need_partial:
            part_max_abc_kernel[grid](
                inp,
                out_indices,
                partial_max,
                partial_max_indices,
                B,
                C,
                part_num,
                BLOCK_SIZE,
                use_out_indices,
            )
        # See scan_then_fan_col: the partially-filled tail part runs alone so
        # its masked store cannot corrupt the full blocks.
        if full_parts:
            scan_part_max_abc_kernel[(A, full_parts, C)](
                inp,
                out,
                out_indices,
                out_indices,
                B,
                C,
                part_num,
                0,
                BLOCK_SIZE,
                use_out_indices,
            )
        if B % BLOCK_SIZE:
            scan_part_max_abc_kernel[(A, 1, C)](
                inp,
                out,
                out_indices,
                out_indices,
                B,
                C,
                part_num,
                full_parts,
                BLOCK_SIZE,
                use_out_indices,
            )

    if part_num >= 2:
        scan_then_fan(
            partial_max,
            partial_max,
            partial_max_indices,
            A,
            part_num,
            C,
            dtype,
            use_out_indices=True,
        )
        with torch_device_fn.device(inp.device):
            add_base_max_abc_kernel[grid](
                out,
                out_indices,
                partial_max,
                partial_max_indices,
                B,
                C,
                part_num,
                BLOCK_SIZE,
            )


def scan_then_fan_loop(inp, out, out_indices, A, B, C, dtype):
    # The serial variant carried its running max through a reduction inside a
    # runtime loop, which some backends miscompile (the carry went stale and
    # corrupted later parts). Reuse the parallel scan-then-fan path, which is
    # exact on every part.
    scan_then_fan(inp, out, out_indices, A, B, C, dtype)


def cummax(
    input: Tensor,
    dim: int,
    *,
    out: Union[Tensor, Tuple[Tensor, ...], List[Tensor], None] = None,
) -> torch.return_types.cummax:
    logger.debug("GEMS CUMMAX")
    assert dim >= -input.ndim and dim < input.ndim, "Invalid dim"
    shape = input.shape
    dim = dim % input.ndim
    M = 1
    N = shape[dim]
    for i in range(dim):
        M *= shape[i]
    input = input.contiguous()
    K = input.numel() // M // N

    dtype = input.dtype
    if dtype is torch.bool:
        dtype = torch.int64
    out = torch.empty_like(input, dtype=dtype)
    out_indices = torch.empty_like(input, dtype=torch.int64)

    compute_dtype = out.dtype
    if input.dtype == torch.float16 or input.dtype == torch.bfloat16:
        compute_dtype = torch.float32

    if M == 1 and K == 1:
        scan_then_fan_col(input, out, out_indices, N, compute_dtype)
    elif M * K <= 16:
        scan_then_fan(input, out, out_indices, M, N, K, compute_dtype)
    else:
        scan_then_fan_loop(input, out, out_indices, M, N, K, compute_dtype)
    return out, out_indices


def cummaxmin_backward(
    grad_output: Tensor, input: Tensor, indices: Tensor, dim: int
) -> Tensor:
    """Backward pass for cummax/cummin operations.

    Implements the scatter-add semantic ``grad_input.scatter_add_(dim, indices,
    grad_output)``: each output-position gradient flows back to the input element
    that produced it (given by ``indices`` from the forward pass). Repeated indices
    accumulate. Accumulation is performed in float32 for numerical stability and
    cast back to the input dtype.

    Args:
        grad_output: Gradient w.r.t. the output values (same shape as input)
        input: Original input tensor (used only for shape/dtype/device)
        indices: Indices from cummax/cummin forward pass (int64)
        dim: Dimension along which cummax/cummin was computed

    Returns:
        grad_input: Gradient w.r.t. the input (same shape and dtype as input)
    """
    logger.debug("GEMS CUMMAXMIN_BACKWARD")

    return selected_scan_vjp(
        grad_output, indices, dim, scan_part_max_kernel, scan_part_max_abc_kernel
    )


def cummax_staged_backward_vtc(grad_output, input, indices, dim):
    dim %= input.ndim
    if input.numel() == input.shape[dim]:
        entries = (part_max_kernel, scan_part_max_kernel, add_base_max_kernel)
    else:
        raise NotImplementedError("Expected a single contiguous scan")
    return staged_scan_vjp(grad_output, input, indices, dim, entries)
