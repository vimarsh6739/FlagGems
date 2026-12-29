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


"""Compose generated scan kernels in reverse order without retaining partials."""

import math

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn


def block_vjp(
    kernel, grad, x, tile, tiles_per_cta=1, *, accumulate=None, programs=None
):
    rows, n = x.shape
    if tile < 1 or tile & (tile - 1) or tiles_per_cta < 1:
        raise ValueError("Expected a power-of-two tile and positive number of steps")
    if grad.dtype != x.dtype or x.dtype != torch.float32:
        raise TypeError("Expected FP32 blocks and seeds")
    if programs is None:
        programs = triton.cdiv(n, tile * tiles_per_cta)
    if grad.shape != (rows, programs) or grad.device != x.device:
        raise ValueError("Expected one block cotangent per program")
    point = x.contiguous()
    dx = torch.zeros_like(point) if accumulate is None else accumulate
    if x.numel():
        # The three-stage scan reaches x along two paths. Only an
        # isolated reduction starts this particular VJP at zero.
        reverse = vtc.autodiff(
            kernel,
            fast_math=True,
            zeroed_grad_args=("in_ptr",) if accumulate is None else (),
        )
        with torch_device_fn.device(x.device):
            reverse[(rows, programs, 1)](
                vtc.Duplicated(point, dx),
                vtc.DuplicatedNoNeed.from_seed(grad.resolve_neg().contiguous()),
                n,
                tiles_per_cta,
                tile,
                num_warps=8 if tile > 2048 else 4,
            )
    return dx


def rows_vjp(grad, x, y, reduce, scan, final, sms, tile, *, product):
    """Differentiate the reduction, prefix and row scan with a shared input."""
    n = x.shape[-1]
    if (
        n <= 16384
        or x.shape != grad.shape
        or x.shape != y.shape
        or x.dtype != torch.float32
    ):
        raise ValueError("Expected matching wide FP32 rows")
    if (
        x.device != y.device
        or x.device != grad.device
        or x.dtype != grad.dtype
        or y.dtype != x.dtype
    ):
        raise ValueError(
            "Expected product and seed on the input device with matching dtype"
        )
    rows = x.numel() // n
    ntiles = triton.cdiv(n, tile)
    programs = min(ntiles, 4 * sms)
    steps = triton.cdiv(ntiles, programs)
    warps = 8 if tile > 2048 else 4
    p = x.contiguous().view(rows, n)
    dx = torch.zeros_like(p)
    if not rows:
        return dx.view(x.shape)
    grid = (rows, programs, 1)
    roots = (rows, 1, 1)
    width = triton.next_power_of_2(programs)
    totals = x.new_zeros((rows, programs))
    prefix = torch.zeros_like(totals)
    dp = torch.zeros_like(prefix)
    db = torch.zeros_like(totals)
    with torch_device_fn.device(x.device):
        # The additive chain is linear and needs no replay.
        if product:
            reduce[grid](p, totals, n, steps, tile, num_warps=warps)
            scan[roots](totals, prefix, programs, width, num_warps=warps)
        tail = vtc.autodiff(
            final,
            fast_math=True,
            zeroed_grad_args=("in_ptr", final.arg_names[1]),
            saved_output_args=("out_ptr",) if product else (),
        )
        seed = grad.resolve_neg().contiguous()
        out = (
            vtc.Duplicated(y.contiguous(), seed)
            if product
            else vtc.DuplicatedNoNeed.from_seed(seed)
        )
        tail[grid](
            vtc.Duplicated(p, dx),
            vtc.Duplicated(prefix, dp),
            out,
            n,
            programs,
            steps,
            tile,
            num_warps=warps,
        )
        root = vtc.autodiff(
            scan,
            fast_math=True,
            zeroed_grad_args=("in_ptr",),
            saved_output_args=("out_ptr",) if product else (),
        )
        result = (
            vtc.Duplicated(prefix, dp)
            if product
            else vtc.DuplicatedNoNeed.from_seed(dp)
        )
        root[roots](
            vtc.Duplicated(totals, db), result, programs, width, num_warps=warps
        )
        block_vjp(reduce, db, p, tile, steps, accumulate=dx, programs=programs)
    return dx.view(x.shape)


def carry_vjp(grad, x, scan, update, dim, *, product):
    """Use the flat or ABC grid for the two levels of scan_then_fan."""
    if (
        grad.shape != x.shape
        or grad.dtype != x.dtype
        or x.dtype != torch.float32
        or x.device != grad.device
    ):
        raise ValueError("Expected a matching FP32 scan seed")
    flat = dim is None
    if flat:
        a, b, c = 1, x.numel(), 1
    else:
        if not -x.ndim <= dim < x.ndim:
            raise IndexError("Dimension out of range")
        dim %= x.ndim
        a, b, c = math.prod(x.shape[:dim]), x.shape[dim], math.prod(x.shape[dim + 1 :])
    tile = 1024
    count = triton.cdiv(b, tile)
    if b <= 4096 or count > 4096:
        raise ValueError("Expected exactly two scan levels")
    root_tile = triton.next_power_of_2(count)

    def grid(n):
        return (a, n, c) if product and not flat else (a * c * n,)

    meta = (b, count, tile) if flat else (b, c, count, tile)
    root_meta = (count, 1, root_tile) if flat else (count, c, 1, root_tile)
    point = x.contiguous()
    dx = torch.zeros_like(point)
    if not x.numel():
        return dx
    local = torch.zeros_like(point)
    sums = x.new_zeros((a, count, c))
    prefix = torch.zeros_like(sums)
    tmp = x.new_empty((a, 1, c)) if product else None
    dsum = torch.zeros_like(sums)
    dp = torch.zeros_like(prefix)
    dl = grad.resolve_neg().clone(memory_format=torch.contiguous_format)
    with torch_device_fn.device(x.device):
        if product:
            scan[grid(count)](point, local, sums, *meta)
            scan[grid(1)](sums, prefix, tmp, *root_meta)
        # The carry leaves the first tile untouched. An already
        # populated shadow is essential for that identity path.
        patch = vtc.autodiff(
            update, fast_math=True, zeroed_grad_args=(update.arg_names[1],)
        )
        patch[grid(count)](vtc.Duplicated(local, dl), vtc.Duplicated(prefix, dp), *meta)
        root = vtc.autodiff(
            scan,
            fast_math=True,
            zeroed_grad_args=("inp",),
            saved_output_args=("out",) if product else (),
        )
        result = (
            vtc.Duplicated(prefix, dp)
            if product
            else vtc.DuplicatedNoNeed.from_seed(dp)
        )
        root[grid(1)](
            vtc.Duplicated(sums, dsum),
            result,
            vtc.Const(tmp) if product else None,
            *root_meta,
        )
        base = vtc.autodiff(scan, fast_math=True, zeroed_grad_args=("inp",))
        base[grid(count)](
            vtc.Duplicated(point, dx),
            vtc.DuplicatedNoNeed.from_seed(dl),
            vtc.DuplicatedNoNeed.from_seed(dsum),
            *meta,
        )
    return dx
