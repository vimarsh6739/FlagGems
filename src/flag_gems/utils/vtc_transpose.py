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

"""Differentiate the selected transposed-convolution dot product."""

import math

import torch
import triton

from flag_gems.runtime import device
from flag_gems.utils.vtc_conv import conv_launch, conv_operand, conv_results


def transpose_vjp(seed, x, w, b, needs, fn, tile, stride, pad, dilation, groups):
    dtype = x.dtype
    x, w, b, g = (conv_operand(t, dtype) for t in (x, w, b, seed))
    n, ci = x.shape[:2]
    co = w.shape[1] * groups
    if b is None:
        b = x.new_zeros(co)
    line = x.ndim == 3
    if line and any(needs[:2]):
        # One-dimensional tap loops benefit from distributing the
        # remaining live dots across the warps of a small spatial tile.
        tile = dict(tile, BLOCK_N_OW=16, num_warps=8, num_stages=1)
        if triton.cdiv(co // groups, 16) <= 65535:
            tile["BLOCK_OC"] = 16
    if (
        not line
        and any(needs[:2])
        and device.vendor_name == "nvidia"
        and ci // groups <= 16
        and triton.cdiv(co // groups, 16) <= 65535
    ):
        # The entire input group fits in one contraction tile. A weight-only
        # reverse can sum over more spatial positions before its atomic adds.
        tile = dict(
            tile,
            BLOCK_N_ODHW=16 if needs[0] else 32,
            BLOCK_IC=16,
            BLOCK_OC=16,
            num_warps=4,
            num_stages=1,
        )
    elif not line and needs[0]:
        # Bound the input adjoint carried through the kernel-volume loop.
        # Keep the original grid for a weight-only or bias-only pullback.
        tile = dict(tile, BLOCK_N_ODHW=16, num_warps=2, num_stages=1)
        if triton.cdiv(co // groups, 16) <= 65535:
            tile["BLOCK_OC"] = 16
    size = tile["BLOCK_N_OW" if line else "BLOCK_N_ODHW"]
    grid = (
        triton.cdiv(n * math.prod(g.shape[2:]), size),
        triton.cdiv(co // groups, tile["BLOCK_OC"]),
        groups,
    )
    # In the 1D ABI the input width is a runtime parameter. The
    # 3D ABI places all three extents after the strides as constants.
    extents = (n, x.shape[2], co, g.shape[2]) if line else (n, co, *g.shape[2:])
    fixed = () if line else x.shape[2:]
    grads = conv_launch(
        fn,
        grid,
        needs,
        x,
        w,
        b,
        g,
        *extents,
        *x.stride(),
        *w.stride(),
        *g.stride(),
        *fixed,
        ci // groups,
        *w.shape[2:],
        *stride,
        *pad,
        *dilation,
        groups=groups,
        output_slot=2,
        **tile,
    )
    return conv_results(grads, dtype)


class _Transpose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, fn, st, pad, extra, groups, dl):
        ctx.save_for_backward(x, w, b)
        return fn(x, w, b, st, pad, extra, groups, dl, ctx=ctx)

    @staticmethod
    def backward(ctx, g):
        dx, dw, db = transpose_vjp(
            g, *ctx.saved_tensors, ctx.needs_input_grad[:3], *ctx.params
        )
        return dx, dw, db, None, None, None, None, None, None


def transpose_apply(fn, x, w, b, st, pad, extra, groups, dl):
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, w, b)
    ):
        return _Transpose.apply(x, w, b, fn, st, pad, extra, groups, dl)
    return fn(x, w, b, st, pad, extra, groups, dl)
