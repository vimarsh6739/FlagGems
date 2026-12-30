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

"""Reuse ConvTranspose2d dispatch and differentiate the selected launch."""

import torch
import vtc

from flag_gems.utils.reduction_helpers import accumulation_dtype
from flag_gems.utils.vtc_conv import conv_operand, conv_results


def deconv_launch(plan, fn, grid, *args, native_points=False, **opts):
    if plan is None:
        fn[grid](*args, **opts)
        return
    # The pointer arguments always end in output_pointer. Retain only
    # scalar arguments, grid and compiler settings during this backward.
    kernel = fn.jit_function
    end = kernel.arg_names.index("output_pointer") + 1
    plan.append((kernel, grid, args[end:], opts, native_points))


def deconv_vjp(dispatch, seed, x, w, b, needs, *params):
    plan = []
    # Re-run just the host's path selection with the original types.
    # No additional forward launches or saved intermediates are needed.
    dispatch(x, w, b, *params, plan=plan)
    # Residue dot products can load the original low-precision operands.
    # VTC infers FP32 updates from the shadow dtype. All launches sharing
    # those buffers must agree on the layout and precision.
    native = bool(plan) and all(step[-1] for step in plan)

    def pack(t):
        if native:
            return None if t is None else t.resolve_neg().contiguous()
        return conv_operand(t, x.dtype)

    points = [pack(t) for t in (x, w, b)]
    addresses = set()
    for i, t in enumerate(points):
        if t is None:
            continue
        if t.untyped_storage().data_ptr() in addresses:
            points[i] = t.clone()
        addresses.add(points[i].untyped_storage().data_ptr())
    g = pack(seed)
    if g.untyped_storage().data_ptr() in addresses:
        g = g.clone()
    acc = accumulation_dtype(x.dtype)
    grad = tuple(
        torch.zeros_like(t, dtype=acc) if a else None for t, a in zip(points, needs)
    )
    args = {
        name: (
            vtc.Duplicated(t, dt)
            if dt is not None
            else vtc.Const(t) if t is not None else None
        )
        for name, t, dt in zip(
            ("input_pointer", "weight_pointer", "bias_pointer"), points, grad
        )
    }
    # Residue subgrids write disjoint outputs but accumulate into
    # shared input shadows. Only the first reverse sees fresh zeros.
    # With a biased sparse scatter the first launch initializes the
    # whole result, and the second overwrites a subset. An ordinary
    # Duplicated output consumes the seed at each store, so the init
    # pullback sees only the positions that were never overwritten.
    scatter = len(plan) == 2 and plan[0][0].arg_names[0] == "bias_pointer" and needs[2]
    if scatter:
        g = g.clone()
    fresh = True
    for fn, grid, scalars, opts, _ in reversed(plan):
        names = fn.arg_names[: fn.arg_names.index("output_pointer")]
        active = tuple(n for n in names if isinstance(args[n], vtc.Duplicated))
        if not active or not g.numel():
            continue
        if scatter and fresh:
            output = vtc.Duplicated(torch.empty_like(g), g)
        else:
            output = vtc.DuplicatedNoNeed.from_seed(g)
        vtc.autodiff(fn, fast_math=True, zeroed_grad_args=active if fresh else ())[
            grid
        ](*(args[n] for n in names), output, *scalars, **opts)
        fresh = False
    return conv_results(grad, x.dtype)


class _Transpose2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, dispatch, params):
        ctx.save_for_backward(x, w, b)
        ctx.dispatch = dispatch
        ctx.params = params
        return dispatch(x, w, b, *params)

    @staticmethod
    def backward(ctx, g):
        grads = deconv_vjp(
            ctx.dispatch, g, *ctx.saved_tensors, ctx.needs_input_grad[:3], *ctx.params
        )
        return *grads, None, None


def deconv_apply(dispatch, x, w, b, *params):
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, w, b)
    ):
        return _Transpose2d.apply(x, w, b, dispatch, params)
    return dispatch(x, w, b, *params)
