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

import torch
import triton
import triton.language as tl
import vtc

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.vtc_linear import linear_vjp

logger = logging.getLogger(__name__)

# On AMD, bool tiles lower to wide i1 vectors whose compile time explodes (the
# 8x512 rows tile never finishes); uint8 has identical bytes, so use it instead.
_BOOL_AS_UINT8 = runtime.device.vendor_name == "amd"

# Ascend's 2-D strided in-place tile overflows the 192 KiB unified buffer at
# 16x64 and miscompiles stride-0/duplicate-address layouts (expanded and
# overlapping as_strided views); the 1-D logical-order kernel avoids both.
_STRIDED_INPLACE_FLAT = runtime.device.vendor_name == "ascend"


@triton.jit
def _tril_tile_kernel(
    in_ptr,
    out_ptr,
    diag: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    mask = (offs_m < M) & (offs_n < N)

    base = pid_b * (M * N)
    idxs = base + offs_m * N + offs_n

    row_start = pid_m * BLOCK_M
    row_end = row_start + BLOCK_M - 1
    col_start = pid_n * BLOCK_N
    col_end = col_start + BLOCK_N - 1

    if col_start > row_end + diag:
        tl.store(out_ptr + idxs, 0.0, mask=mask)
        return

    if col_end <= row_start + diag:
        x = tl.load(in_ptr + idxs, mask=mask, other=0.0)
        tl.store(out_ptr + idxs, x, mask=mask)
        return

    keep = offs_n <= (offs_m + diag)
    x = tl.load(in_ptr + idxs, mask=mask & keep, other=0.0)
    tl.store(out_ptr + idxs, x, mask=mask)


@triton.jit
def _tril_rows_kernel(
    in_ptr,
    out_ptr,
    diag,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    row_mask = offs_m < M
    base = pid_b * (M * N)
    row_base = base + offs_m * N
    row_start = pid_m * BLOCK_M
    row_end = row_start + BLOCK_M - 1

    for col_start in range(0, N, BLOCK_N):
        offs_n = col_start + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask & (offs_n < N)
        idxs = row_base + offs_n

        col_end = col_start + BLOCK_N - 1
        if col_start > row_end + diag:
            tl.store(out_ptr + idxs, 0.0, mask=mask)
        elif col_end <= row_start + diag:
            x = tl.load(in_ptr + idxs, mask=mask, other=0.0)
            tl.store(out_ptr + idxs, x, mask=mask)
        else:
            keep = offs_n <= (offs_m + diag)
            x = tl.load(in_ptr + idxs, mask=mask & keep, other=0.0)
            tl.store(out_ptr + idxs, x, mask=mask)


@triton.jit
def _tril_flat_kernel(
    in_ptr,
    out_ptr,
    total,
    diag,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total

    matrix_offsets = offsets % (M * N)
    rows = matrix_offsets // N
    cols = matrix_offsets - rows * N
    keep = cols <= rows + diag

    x = tl.load(in_ptr + offsets, mask=mask & keep, other=0.0)
    tl.store(out_ptr + offsets, x, mask=mask)


@triton.jit
def _tril_exact_row_kernel(
    in_ptr,
    out_ptr,
    diag,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_n = tl.arange(0, BLOCK_N)
    idxs = pid_b * (M * N) + pid_m * N + offs_n
    keep = offs_n <= pid_m + diag
    x = tl.load(in_ptr + idxs, mask=keep, other=0.0)
    tl.store(out_ptr + idxs, x)


@triton.jit
def _tril_exact_diag0_tile_kernel(
    in_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    idxs = pid_b * (M * N) + offs_m * N + offs_n

    row_start = pid_m * BLOCK_M
    row_end = row_start + BLOCK_M - 1
    col_start = pid_n * BLOCK_N
    col_end = col_start + BLOCK_N - 1

    if col_start > row_end:
        tl.store(out_ptr + idxs, 0.0)
        return

    if col_end <= row_start:
        x = tl.load(in_ptr + idxs)
        tl.store(out_ptr + idxs, x)
        return

    keep = offs_n <= offs_m
    x = tl.load(in_ptr + idxs, mask=keep, other=0.0)
    tl.store(out_ptr + idxs, x)


@triton.jit
def _tril_inplace_zero_tile_kernel(
    ptr,
    diag: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    mask = (offs_m < M) & (offs_n < N)
    idxs = pid_b * (M * N) + offs_m * N + offs_n

    row_start = pid_m * BLOCK_M
    col_end = pid_n * BLOCK_N + BLOCK_N - 1
    if col_end <= row_start + diag:
        return

    row_end = row_start + BLOCK_M - 1
    col_start = pid_n * BLOCK_N
    if col_start > row_end + diag:
        tl.store(ptr + idxs, 0.0, mask=mask)
        return

    zero = offs_n > offs_m + diag
    tl.store(ptr + idxs, 0.0, mask=mask & zero)


@triton.jit
def _tril_inplace_zero_strided_tile_kernel(
    ptr,
    diag: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
    B4: tl.constexpr,
    B5: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    STRIDE_M: tl.constexpr,
    STRIDE_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    b = pid_b
    i5 = b % B5
    b = b // B5
    i4 = b % B4
    b = b // B4
    i3 = b % B3
    b = b // B3
    i2 = b % B2
    b = b // B2
    i1 = b % B1
    i0 = b // B1
    batch_offset = i0 * S0 + i1 * S1 + i2 * S2 + i3 * S3 + i4 * S4 + i5 * S5

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    mask = (offs_m < M) & (offs_n < N)
    idxs = batch_offset + offs_m * STRIDE_M + offs_n * STRIDE_N

    row_start = pid_m * BLOCK_M
    col_end = pid_n * BLOCK_N + BLOCK_N - 1
    if col_end <= row_start + diag:
        return

    row_end = row_start + BLOCK_M - 1
    col_start = pid_n * BLOCK_N
    if col_start > row_end + diag:
        tl.store(ptr + idxs, 0.0, mask=mask)
        return

    zero = offs_n > offs_m + diag
    tl.store(ptr + idxs, 0.0, mask=mask & zero)


@triton.jit
def _tril_inplace_zero_strided_flat_kernel(
    ptr,
    total,
    diag: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
    B4: tl.constexpr,
    B5: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    STRIDE_M: tl.constexpr,
    STRIDE_N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    matrix_offsets = offs % (M * N)
    row = matrix_offsets // N
    col = matrix_offsets - row * N

    b = offs // (M * N)
    i5 = b % B5
    b = b // B5
    i4 = b % B4
    b = b // B4
    i3 = b % B3
    b = b // B3
    i2 = b % B2
    b = b // B2
    i1 = b % B1
    i0 = b // B1
    batch_offset = i0 * S0 + i1 * S1 + i2 * S2 + i3 * S3 + i4 * S4 + i5 * S5

    idxs = batch_offset + row * STRIDE_M + col * STRIDE_N
    zero = col > row + diag
    tl.store(ptr + idxs, 0.0, mask=mask & zero)


@triton.jit
def _tril_strided_out_tile_kernel(
    in_ptr,
    out_ptr,
    diag,
    M: tl.constexpr,
    N: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
    B4: tl.constexpr,
    B5: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    STRIDE_M: tl.constexpr,
    STRIDE_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    b = pid_b
    i5 = b % B5
    b = b // B5
    i4 = b % B4
    b = b // B4
    i3 = b % B3
    b = b // B3
    i2 = b % B2
    b = b // B2
    i1 = b % B1
    i0 = b // B1
    out_batch_offset = i0 * S0 + i1 * S1 + i2 * S2 + i3 * S3 + i4 * S4 + i5 * S5

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    mask = (offs_m < M) & (offs_n < N)
    in_idxs = pid_b * (M * N) + offs_m * N + offs_n
    out_idxs = out_batch_offset + offs_m * STRIDE_M + offs_n * STRIDE_N

    row_start = pid_m * BLOCK_M
    row_end = row_start + BLOCK_M - 1
    col_start = pid_n * BLOCK_N
    col_end = col_start + BLOCK_N - 1

    if col_start > row_end + diag:
        tl.store(out_ptr + out_idxs, 0.0, mask=mask)
        return

    if col_end <= row_start + diag:
        x = tl.load(in_ptr + in_idxs, mask=mask, other=0.0)
        tl.store(out_ptr + out_idxs, x, mask=mask)
        return

    keep = offs_n <= (offs_m + diag)
    x = tl.load(in_ptr + in_idxs, mask=mask & keep, other=0.0)
    tl.store(out_ptr + out_idxs, x, mask=mask)


def _check_input(input: torch.Tensor):
    if input.dim() < 2:
        raise RuntimeError("tril: input tensor must have at least 2 dimensions")


def _empty_contiguous_like(input: torch.Tensor):
    if input.is_contiguous():
        return torch.empty_like(input)
    return torch.empty_like(input, memory_format=torch.contiguous_format)


def _zero_out(out: torch.Tensor):
    if out.numel() == 0:
        return out
    if out.is_contiguous():
        return out.zero_()
    return out.fill_(0)


def _is_power_of_2(value: int):
    return value > 0 and (value & (value - 1)) == 0


def _has_internal_overlap_from_strides(tensor: torch.Tensor):
    span = 1
    strides_and_sizes = sorted(
        (stride, size)
        for size, stride in zip(tensor.shape, tensor.stride())
        if size > 1
    )
    for stride, size in strides_and_sizes:
        if stride < span:
            return True
        span += stride * (size - 1)
    return False


def _tensors_overlap(left: torch.Tensor, right: torch.Tensor):
    try:
        return torch._C._overlaps(left, right)
    except AttributeError:
        return True


def _can_use_strided_out_kernel(input: torch.Tensor, out: torch.Tensor):
    if out.is_contiguous() or out.numel() == 0:
        return False
    if out.dim() - 2 > 6:
        return False
    if _has_internal_overlap_from_strides(out):
        return False
    if input.is_contiguous() and _tensors_overlap(input, out):
        return False
    return True


_WIDE_EXACT_ROW_MIN_N = 2048
_WIDE_EXACT_ROW_MAX_N = 8192
_WIDE_EXACT_ROW_MIN_ROWS = 256
_WIDE_EXACT_ROW_ALWAYS_ROW_M = 512
_TINY_BATCHED_TILE_MIN_BATCH = 128


def _use_wide_exact_row(M: int, N: int, batch: int):
    # One exact-row program covers one matrix row with BLOCK_N == N.  Use it for
    # wide power-of-two rows where it avoids the flat kernel's div/mod indexing,
    # but require enough row programs to keep occupancy reasonable.
    if N < _WIDE_EXACT_ROW_MIN_N or N > _WIDE_EXACT_ROW_MAX_N or not _is_power_of_2(N):
        return False

    rows = M * batch
    if M >= _WIDE_EXACT_ROW_ALWAYS_ROW_M:
        return True
    return N <= 4096 and rows >= _WIDE_EXACT_ROW_MIN_ROWS


def _use_tiny_batched_tile(M: int, N: int, batch: int):
    return batch >= _TINY_BATCHED_TILE_MIN_BATCH and M <= 32 and N <= 32


def _wide_exact_row_warps(N: int):
    if N <= 4096:
        return 2
    return 4


def _apply_tril(ctx, kernel, grid, point, out, *sizes, **opts):
    kernel[grid](point, out, *sizes, **opts)
    if ctx is not None:
        # The linear map depends only on the selected launch geometry.
        ctx.plan = (kernel, grid, sizes, opts)


def _launch_tile(
    input: torch.Tensor,
    out: torch.Tensor,
    diagonal: int,
    block_m: int = 32,
    block_n: int = 32,
    num_warps: int = 4,
    num_stages: int = 2,
    *,
    ctx=None,
):
    M, N = input.shape[-2:]
    total = input.numel()
    if total == 0:
        return out

    batch = total // (M * N)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), batch)
    with torch_device_fn.device(input.device):
        _apply_tril(
            ctx,
            _tril_tile_kernel,
            grid,
            input,
            out,
            int(diagonal),
            M,
            N,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def _launch_flat(
    input: torch.Tensor,
    out: torch.Tensor,
    diagonal: int,
    block_size: int = 1024,
    num_warps: int = 4,
    num_stages: int = 2,
    *,
    ctx=None,
):
    M, N = input.shape[-2:]
    total = input.numel()
    if total == 0:
        return out

    grid = (triton.cdiv(total, block_size),)
    with torch_device_fn.device(input.device):
        _apply_tril(
            ctx,
            _tril_flat_kernel,
            grid,
            input,
            out,
            total,
            int(diagonal),
            M,
            N,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def _launch_rows(
    input: torch.Tensor,
    out: torch.Tensor,
    diagonal: int,
    block_m: int = 32,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
    *,
    ctx=None,
):
    M, N = input.shape[-2:]
    total = input.numel()
    if total == 0:
        return out

    batch = total // (M * N)
    grid = (triton.cdiv(M, block_m), batch)
    with torch_device_fn.device(input.device):
        _apply_tril(
            ctx,
            _tril_rows_kernel,
            grid,
            input,
            out,
            int(diagonal),
            M,
            N,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def _launch_exact_row(
    input: torch.Tensor,
    out: torch.Tensor,
    diagonal: int,
    num_warps: int = 4,
    num_stages: int = 2,
    *,
    ctx=None,
):
    M, N = input.shape[-2:]
    total = input.numel()
    if total == 0:
        return out

    batch = total // (M * N)
    grid = (M, batch)
    with torch_device_fn.device(input.device):
        _apply_tril(
            ctx,
            _tril_exact_row_kernel,
            grid,
            input,
            out,
            int(diagonal),
            M,
            N,
            BLOCK_N=N,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def _launch_exact_diag0_tile(
    input: torch.Tensor,
    out: torch.Tensor,
    block_m: int,
    block_n: int,
    num_warps: int = 4,
    num_stages: int = 2,
    *,
    ctx=None,
):
    M, N = input.shape[-2:]
    total = input.numel()
    if total == 0:
        return out

    batch = total // (M * N)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), batch)
    with torch_device_fn.device(input.device):
        _apply_tril(
            ctx,
            _tril_exact_diag0_tile_kernel,
            grid,
            input,
            out,
            M,
            N,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def _inplace_entry(kernel, grid, point, seed, *dims, **opts):
    if seed is None:
        kernel[grid](point, *dims, **opts)
    else:
        # Overwriting a strict subset of a seeded buffer. The untouched
        # entries of the shadow carry the identity through the update.
        reverse = vtc.autodiff(kernel, fast_math=True)
        reverse[grid](vtc.Duplicated(point, seed), *dims, **opts)


def _launch_tril_inplace_contiguous(
    input: torch.Tensor,
    diagonal: int,
    block_m: int = 16,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
    *,
    seed=None,
):
    M, N = input.shape[-2:]
    if input.numel() == 0:
        return input

    active_rows = min(M, max(0, N - 1 - diagonal))
    if active_rows == 0:
        return input

    batch = input.numel() // (M * N)
    grid = (triton.cdiv(active_rows, block_m), triton.cdiv(N, block_n), batch)
    with torch_device_fn.device(input.device):
        _inplace_entry(
            _tril_inplace_zero_tile_kernel,
            grid,
            input,
            seed,
            int(diagonal),
            M,
            N,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return input


def _launch_tril_inplace_strided(
    input: torch.Tensor,
    diagonal: int,
    block_m: int = 16,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
    *,
    seed=None,
    flat=_STRIDED_INPLACE_FLAT,
):
    M, N = input.shape[-2:]
    if input.numel() == 0:
        return input

    active_rows = min(M, max(0, N - 1 - diagonal))
    if active_rows == 0:
        return input

    batch_shape = list(input.shape[:-2])
    batch_strides = list(input.stride()[:-2])
    batch = 1
    for size in batch_shape:
        batch *= size

    if len(batch_shape) > 6:
        tmp = _empty_contiguous_like(input)
        _launch_tril(input, tmp, diagonal)
        input.copy_(tmp)
        return input

    batch_shape.extend([1] * (6 - len(batch_shape)))
    batch_strides.extend([0] * (6 - len(batch_strides)))
    stride_m, stride_n = input.stride()[-2:]

    if flat:
        total = input.numel()
        block_size = 256
        grid = (triton.cdiv(total, block_size),)
        with torch_device_fn.device(input.device):
            _inplace_entry(
                _tril_inplace_zero_strided_flat_kernel,
                grid,
                input,
                seed,
                total,
                int(diagonal),
                M,
                N,
                B0=batch_shape[0],
                B1=batch_shape[1],
                B2=batch_shape[2],
                B3=batch_shape[3],
                B4=batch_shape[4],
                B5=batch_shape[5],
                S0=batch_strides[0],
                S1=batch_strides[1],
                S2=batch_strides[2],
                S3=batch_strides[3],
                S4=batch_strides[4],
                S5=batch_strides[5],
                STRIDE_M=stride_m,
                STRIDE_N=stride_n,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return input

    grid = (triton.cdiv(active_rows, block_m), triton.cdiv(N, block_n), batch)
    with torch_device_fn.device(input.device):
        _inplace_entry(
            _tril_inplace_zero_strided_tile_kernel,
            grid,
            input,
            seed,
            int(diagonal),
            M,
            N,
            B0=batch_shape[0],
            B1=batch_shape[1],
            B2=batch_shape[2],
            B3=batch_shape[3],
            B4=batch_shape[4],
            B5=batch_shape[5],
            S0=batch_strides[0],
            S1=batch_strides[1],
            S2=batch_strides[2],
            S3=batch_strides[3],
            S4=batch_strides[4],
            S5=batch_strides[5],
            STRIDE_M=stride_m,
            STRIDE_N=stride_n,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return input


def _launch_tril_strided_out(
    input: torch.Tensor,
    out: torch.Tensor,
    diagonal: int,
    block_m: int = 32,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
    *,
    reverse=False,
):
    M, N = input.shape[-2:]
    if input.numel() == 0:
        return out

    input_to_use = input if input.is_contiguous() else input.contiguous()
    batch_shape = list(out.shape[:-2])
    batch_strides = list(out.stride()[:-2])
    batch = 1
    for size in batch_shape:
        batch *= size

    batch_shape.extend([1] * (6 - len(batch_shape)))
    batch_strides.extend([0] * (6 - len(batch_strides)))
    stride_m, stride_n = out.stride()[-2:]

    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), batch)
    with torch_device_fn.device(input.device):
        opts = dict(
            B0=batch_shape[0],
            B1=batch_shape[1],
            B2=batch_shape[2],
            B3=batch_shape[3],
            B4=batch_shape[4],
            B5=batch_shape[5],
            S0=batch_strides[0],
            S1=batch_strides[1],
            S2=batch_strides[2],
            S3=batch_strides[3],
            S4=batch_strides[4],
            S5=batch_strides[5],
            STRIDE_M=stride_m,
            STRIDE_N=stride_n,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        if reverse:
            # The transposed view maps this contiguous backing tensor
            # to exactly the storage offsets used by the forward stores.
            return linear_vjp(
                _tril_strided_out_tile_kernel,
                grid,
                out.transpose(-1, -2),
                input_to_use,
                int(diagonal),
                M,
                N,
                **opts,
            )
        _tril_strided_out_tile_kernel[grid](
            input_to_use, out, int(diagonal), M, N, **opts
        )
    return out


def _launch_tril(input: torch.Tensor, out: torch.Tensor, diagonal: int, *, ctx=None):
    if _BOOL_AS_UINT8 and input.dtype == torch.bool:
        _launch_tril(input.view(torch.uint8), out.view(torch.uint8), diagonal)
        return out

    M, N = input.shape[-2:]
    if input.numel() == 0:
        return out

    if diagonal <= -M:
        return _zero_out(out)
    if diagonal >= N - 1:
        out.copy_(input)
        return out

    input_to_use = input if input.is_contiguous() else input.contiguous()
    batch = input_to_use.numel() // (M * N)
    if _use_wide_exact_row(M, N, batch):
        return _launch_exact_row(
            input_to_use,
            out,
            diagonal,
            num_warps=_wide_exact_row_warps(N),
            ctx=ctx,
        )
    if batch == 1 and M == 1024 and N == 1024 and diagonal == 0:
        return _launch_exact_diag0_tile(
            input_to_use,
            out,
            block_m=32,
            block_n=64,
            num_warps=4,
            ctx=ctx,
        )
    if batch >= 1 and M == 512 and N == 512 and diagonal == 0:
        return _launch_exact_diag0_tile(
            input_to_use,
            out,
            block_m=16,
            block_n=128,
            num_warps=4,
            ctx=ctx,
        )
    if _use_tiny_batched_tile(M, N, batch):
        return _launch_tile(
            input_to_use,
            out,
            diagonal,
            block_m=16,
            block_n=64,
            num_warps=2,
            ctx=ctx,
        )
    if M <= 64 and N <= 64:
        return _launch_rows(
            input_to_use,
            out,
            diagonal,
            block_m=2,
            block_n=64,
            num_warps=1,
            ctx=ctx,
        )
    if N >= 2048:
        return _launch_flat(
            input_to_use,
            out,
            diagonal,
            block_size=4096,
            num_warps=4,
            ctx=ctx,
        )
    if batch > 1:
        if M >= 256 and N >= 256:
            return _launch_tile(
                input_to_use,
                out,
                diagonal,
                block_m=16,
                block_n=64,
                num_warps=4,
                ctx=ctx,
            )
        return _launch_rows(
            input_to_use,
            out,
            diagonal,
            block_m=8,
            block_n=512,
            num_warps=1,
            ctx=ctx,
        )
    if N >= 512:
        return _launch_tile(
            input_to_use,
            out,
            diagonal,
            block_m=64,
            block_n=64,
            num_warps=4,
            ctx=ctx,
        )
    if M == 256 and N == 256:
        return _launch_rows(
            input_to_use,
            out,
            diagonal,
            block_m=8,
            block_n=256,
            num_warps=2,
            ctx=ctx,
        )
    return _launch_rows(
        input_to_use,
        out,
        diagonal,
        block_m=8,
        block_n=512,
        num_warps=1,
        ctx=ctx,
    )


class TrilFunction(torch.autograd.Function):
    """Autograd node for ``tril``.

    ``aten::tril`` has no standalone ``tril_backward`` schema, so the gradient
    cannot be registered as its own dispatcher entry. The FlagGems backward is
    reached by owning the differentiable path here: the ``_FULL_CONFIG`` entry
    for ``tril`` also installs an Autograd fallthrough, so this wrapper runs
    instead of ATen's ``TrilBackward0``. Use the matching primal launch
    in reverse. Keep the standalone strided backward API independent.
    """

    @staticmethod
    def forward(ctx, input, diagonal):
        ctx.diagonal = diagonal
        ctx.plan = None
        return _launch_tril(input, _empty_contiguous_like(input), diagonal, ctx=ctx)

    @staticmethod
    def backward(ctx, grad_output):
        point = grad_output.new_zeros(grad_output.shape)
        if ctx.plan is not None:
            kernel, grid, sizes, opts = ctx.plan
            return linear_vjp(kernel, grid, grad_output, point, *sizes, **opts), None
        # For empty inputs and extreme diagonals the forward only
        # initializes or copies. The flat primal also represents both maps.
        m, n = grad_output.shape[-2:]
        total = grad_output.numel()
        return (
            linear_vjp(
                _tril_flat_kernel,
                (triton.cdiv(total, 1024),),
                grad_output,
                point,
                total,
                max(-m, min(ctx.diagonal, n)),
                m,
                n,
                BLOCK_SIZE=1024,
            ),
            None,
        )


def _tril_impl(input: torch.Tensor, diagonal: int):
    _check_input(input)
    out = _empty_contiguous_like(input)
    return _launch_tril(input, out, int(diagonal))


def tril(input: torch.Tensor, diagonal: int = 0):
    logger.debug("GEMS TRIL")
    _check_input(input)

    if torch.is_grad_enabled() and input.requires_grad:
        return TrilFunction.apply(input, int(diagonal))
    return _tril_impl(input, diagonal)


tril.attaches_autograd = True


def tril_(input: torch.Tensor, diagonal: int = 0):
    logger.debug("GEMS TRIL_")
    _check_input(input)

    diagonal = int(diagonal)
    if input.numel() == 0:
        return input

    M, N = input.shape[-2:]
    if diagonal >= N - 1:
        return input
    if diagonal <= -M:
        return _zero_out(input)

    if input.is_contiguous():
        return _launch_tril_inplace_contiguous(input, diagonal)

    return _launch_tril_inplace_strided(input, diagonal)


def tril_out(input: torch.Tensor, diagonal: int = 0, *, out: torch.Tensor = None):
    logger.debug("GEMS TRIL.OUT")

    if out is None:
        return tril(input, diagonal)

    _check_input(input)
    if out.dtype != input.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {input.dtype}, but got {out.dtype} instead"
        )
    if out.device != input.device:
        raise RuntimeError(
            f"Expected out tensor to be on device {input.device}, but got {out.device} instead"
        )
    if out.shape != input.shape:
        out.resize_(input.shape)

    if out.is_contiguous():
        return _launch_tril(input, out, int(diagonal))

    if input.numel() == 0:
        return out
    M, N = input.shape[-2:]
    if diagonal <= -M:
        return _zero_out(out)
    if diagonal >= N - 1:
        out.copy_(input)
        return out

    if _can_use_strided_out_kernel(input, out):
        batch = input.numel() // (M * N)
        if M <= 64 and N <= 64:
            return _launch_tril_strided_out(
                input,
                out,
                int(diagonal),
                block_m=16,
                block_n=64,
                num_warps=2,
            )
        if batch > 1 and M >= 256 and N >= 256:
            return _launch_tril_strided_out(
                input,
                out,
                int(diagonal),
                block_m=16,
                block_n=64,
                num_warps=4,
            )
        return _launch_tril_strided_out(
            input,
            out,
            int(diagonal),
            block_m=32,
            block_n=64,
            num_warps=4,
        )

    tmp = _empty_contiguous_like(input)
    _launch_tril(input, tmp, int(diagonal))
    out.copy_(tmp)
    return out


def tril_transposed_out_vjp(seed, diagonal=0):
    """VJP for a non-overlapping transpose output. The out API owns no autograd node."""
    _check_input(seed)
    if seed.ndim > 8:
        raise ValueError("The strided out kernel supports up to six batch axes")
    if not seed.numel():
        return torch.empty_like(seed)
    dy = seed.resolve_neg().transpose(-1, -2).contiguous().transpose(-1, -2)
    return _launch_tril_strided_out(
        seed.new_zeros(seed.shape), dy, diagonal, reverse=True
    )


def inplace_vjp(grad, point, diagonal=0, *, layout="tile"):
    """Reverse a partial zeroing launch without mutating the input or seed."""
    if (
        grad.shape != point.shape
        or grad.device != point.device
        or grad.dtype != point.dtype
    ):
        raise ValueError("Expected a cotangent matching the input")
    if (
        not point.is_floating_point()
        or point.ndim < 2
        or not torch.ops.aten.is_non_overlapping_and_dense(point)
    ):
        raise ValueError("Expected a non-overlapping dense floating matrix or batch")
    if layout not in ("tile", "strided_tile", "strided_flat"):
        raise ValueError("Unsupported in-place tril specialization")
    # The primal only stores constants. Reconstruct its exact address
    # map on private storage without reading or saving any primal values.
    scratch = torch.empty_like(point)
    seed = torch.empty_like(scratch).copy_(grad)
    if layout == "tile":
        if not point.is_contiguous():
            raise ValueError("Expected a contiguous point")
        _launch_tril_inplace_contiguous(scratch, int(diagonal), seed=seed)

    else:
        if point.ndim > 8:
            raise ValueError("At most six batch dimensions are supported")
        _launch_tril_inplace_strided(
            scratch, int(diagonal), seed=seed, flat=layout == "strided_flat"
        )
    return seed
