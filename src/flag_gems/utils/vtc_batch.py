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
"""Pull back a channel-wise batch normalization using its selected tile."""

import torch
import vtc

from flag_gems.runtime import torch_device_fn


class BatchNormVTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, primal, kernel, x, w, b, rm, rv, momentum, eps):
        ctx.kernel = kernel.jit_function
        ctx.meta = {}
        ctx.eps = eps
        ctx.bias_dtype = b.dtype if b is not None else None
        out = primal(x, w, b, rm, rv, momentum, eps, _vtc=ctx)
        ctx.save_for_backward(x, w, rm, rv)
        ctx.mark_non_differentiable(
            *(t for t in out[1:] if isinstance(t, torch.Tensor))
        )
        return out

    @staticmethod
    def backward(ctx, grad, *_):
        x, w, rm, rv = ctx.saved_tensors
        need = ctx.needs_input_grad[2:5]
        # Bias contributes additively. Its value is immaterial in the
        # pullback so no tensor is retained for it during the forward.
        b = (
            None
            if ctx.bias_dtype is None
            else torch.zeros(x.shape[1], device=x.device, dtype=ctx.bias_dtype)
        )
        values = (x, w, b)

        def wide(t):
            if t is None:
                return None
            t = t.contiguous()
            return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t

        def bind(a, g):
            if a is None:
                return None
            return vtc.Duplicated(a, g) if g is not None else vtc.Const(a)

        points = tuple(map(wide, values))
        grads = tuple(
            torch.zeros_like(t) if active else None for t, active in zip(points, need)
        )
        if x.numel():
            n, c = x.shape[:2]
            point = points[0].view(n, c, -1)
            seed = wide(grad).view_as(point)
            strides = (*point.stride(), *seed.stride())
            active_names = tuple(
                name for name, active in zip(ctx.kernel.arg_names[:3], need) if active
            )
            meta = ctx.meta
            extra = ()
            reverse = vtc.autodiff(
                ctx.kernel, fast_math=True, zeroed_grad_args=active_names
            )
            with torch_device_fn.device(x.device):
                reverse[(c,)](
                    *(bind(a, g) for a, g in zip(points, grads)),
                    vtc.DuplicatedNoNeed.from_seed(seed),
                    bind(rm, None),
                    bind(rv, None),
                    n,
                    point.shape[2],
                    *strides,
                    *extra,
                    ctx.eps,
                    **meta,
                )
        result = tuple(
            g.to(t.dtype) if g is not None else None for g, t in zip(grads, values)
        )
        return None, None, *result, None, None, None, None
