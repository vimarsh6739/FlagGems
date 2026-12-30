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

"""Bind a convolution primal to a forward or combined reverse launch."""

import math

import torch
import triton
import vtc

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils.reduction_helpers import accumulation_dtype, contiguous_cast


def conv_operand(x, dtype):
    """Use dense operands and floating accumulation for shared addresses."""
    if x is not None:
        return contiguous_cast(x.resolve_neg(), accumulation_dtype(dtype))


def fma_vjp_tile(needs, channels, forward_cols, pixels=None):
    """Distribute FP64 products with short row and column reductions."""
    if needs[0] and needs[1]:
        rows, cols = 8, 4
    elif needs[0]:
        rows, cols = 16, 2
    else:
        rows, cols = 2, 16
    # A small weight VJP can run out of independent programs. Shorten
    # the row reduction without changing the channel partition.
    if (
        pixels is not None
        and pixels <= 4096
        and needs[1]
        and device.vendor_name == "nvidia"
    ):
        rows = 2 if needs[0] else 1
    # A narrower tile must still fit the original CUDA grid.y limit.
    if triton.cdiv(channels, cols) > 65535:
        cols = forward_cols
    return rows, cols


def conv_launch(
    fn, grid, needs, x, w, b, out, *args, output_slot=3, serial_tiles=False, **meta
):
    if needs is None:
        values = [x, w, b]
        values.insert(output_slot, out)
        fn[grid](*values, *args, **meta)
        return out
    # The caller has already packed the points in the layout expected
    # by the kernel. A permuted dense weight gets the same strides.
    primal = getattr(fn, "jit_function", fn)
    # A disabled bias commonly points to x in the forward launch.
    # That unused alias prevents replay of loads from the channel loop.
    # Omit it entirely when the compile-time flag disables its load.
    if not meta.get("HAS_BIAS", True):
        b = None
    if x.untyped_storage().data_ptr() == w.untyped_storage().data_ptr():
        w = w.clone()
    if b is not None and any(
        b.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in (x, w)
    ):
        b = b.clone()
    points = (x, w, b)
    shadows = tuple(
        torch.zeros_like(t) if use else None for t, use in zip(points, needs)
    )
    if out.numel() and any(needs):
        names = list(primal.arg_names[:4])
        del names[output_slot]
        active = tuple(name for name, use in zip(names, needs) if use)
        bound = [
            vtc.Duplicated(t, dt) if use else (vtc.Const(t) if t is not None else None)
            for t, dt, use in zip(points, shadows, needs)
        ]
        if any(
            t is not None
            and out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in points
        ):
            out = out.clone()
        reverse = vtc.autodiff(
            primal, fast_math=True, zeroed_grad_args=() if serial_tiles else active
        )
        bound.insert(output_slot, vtc.DuplicatedNoNeed.from_seed(out))
        with torch_device_fn.device(out.device):
            if serial_tiles:
                # An individual pullback sees a slice of the logical
                # grid. Earlier calls may have populated the shadows.
                for index in range(grid[0] * grid[1] * grid[2]):
                    reverse[(1,)](*bound, *args, tile_start=index, **meta)
            else:
                reverse[grid](*bound, *args, **meta)
    return shadows


def conv_results(grads, dtype):
    return tuple(contiguous_cast(t, dtype) if t is not None else None for t in grads)


def volume_vjp_tile(tile, needs, channels):
    """Split the autotuned volume tile along independent output axes."""
    if not any(needs[:2]):
        return tile
    # A 3D joint reverse holds both dot products across the depth loop.
    # Keep the selected contraction tile and fit a small output per CTA.
    cols = 16 if triton.cdiv(channels, 16) <= 65535 else tile["BLOCK_CO"]
    return dict(
        tile,
        BLOCK_NI_DO_HO_WO=16,
        BLOCK_CO=cols,
        num_warps=2,
        num_stages=1,
    )


def im2col_vjp(
    fn,
    seed,
    x,
    w,
    b,
    stride,
    padding,
    dilation,
    groups,
    needs,
    *,
    output_slot=2,
    **meta,
):
    """Reverse im2col over the original unpadded channel domain.

    A reduction tile always has at least 16 lanes. Loading zero outside
    weight_c has the same effect as padding each group in the caller,
    and the resulting dense shadows already have the requested shapes.
    """
    n = x.shape[0]
    co, ci = w.shape[:2]
    m_key = "BLOCK_NI_HO_WO" if x.ndim == 4 else "BLOCK_NI_DO_HO_WO"
    if seed.shape[:2] != (n, co) or x.shape[1] != groups * ci or co % groups:
        raise ValueError("inconsistent convolution batch or channels")
    dtype = x.dtype
    x, w, b, g = (conv_operand(t, dtype) for t in (x, w, b, seed))
    if b is None:
        b = x.new_zeros(co)
    if x.ndim == 4 and any(needs[:2]):
        # Keep the selected channel reduction and use independent
        # spatial tiles for the two live dot adjoints.
        meta[m_key] = 16
        if triton.cdiv(co // groups, 16) <= 65535:
            meta["BLOCK_CO"] = 16
        meta.update(num_warps=8, num_stages=1)
    grid = (
        triton.cdiv(n * math.prod(seed.shape[2:]), meta[m_key]),
        triton.cdiv(co // groups, meta["BLOCK_CO"]),
        groups,
    )
    grads = conv_launch(
        fn,
        grid,
        needs,
        x,
        w,
        b,
        g,
        n,
        *x.shape[2:],
        co,
        *seed.shape[2:],
        *x.stride(),
        *w.stride(),
        *g.stride(),
        ci,
        *w.shape[2:],
        *stride,
        *padding,
        *dilation,
        groups=groups,
        output_slot=output_slot,
        **meta,
    )
    return conv_results(grads, dtype)
