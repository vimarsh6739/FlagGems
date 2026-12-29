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

"""Shared input, scale and bias activities for normalization kernels."""

import torch
import vtc

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.normalization_helpers import dense_norm_operand


def affine_vjp(
    fn,
    grid,
    sizes,
    meta,
    grad,
    x,
    weight,
    bias,
    mean,
    rstd,
    needs,
    *,
    placeholders=False,
    running=(),
):
    """Use the existing statistics only for a matching input specialization."""
    values = (x, weight, bias)
    if not x.numel():
        return tuple(
            torch.zeros_like(a) if active else None for a, active in zip(values, needs)
        )

    def operand(a):
        if a is None:
            return None
        a = dense_norm_operand(a)
        # Shared affine parameters receive contributions from many rows.
        # Keep the accumulator in opmath precision.
        return a.float() if a.dtype in (torch.float16, torch.bfloat16) else a

    points = tuple(operand(a) for a in values)
    dx, dw, db = grads = tuple(
        torch.zeros_like(a) if active else None for a, active in zip(points, needs)
    )

    def bind(a, gradient):
        if gradient is not None:
            return vtc.Duplicated(a, gradient)
        if a is None:
            return vtc.Const(points[0]) if placeholders else None
        return vtc.Const(a)

    names = fn.arg_names
    active_names = tuple(names[i] for i, active in zip((0, 2, 3), needs) if active)
    reuse = all(a is None or a.dtype == p.dtype for a, p in zip(values, points))
    stats = (mean, rstd)
    if not reuse:
        stats = tuple(torch.empty_like(t, dtype=points[0].dtype) for t in stats)
    reverse = vtc.autodiff(
        fn,
        fast_math=True,
        zeroed_grad_args=active_names,
        saved_output_args=(
            tuple(names[4 + len(running) : 6 + len(running)]) if reuse else ()
        ),
    )
    with torch_device_fn.device(x.device):
        reverse[grid](
            bind(points[0], dx),
            vtc.DuplicatedNoNeed.from_seed(operand(grad)),
            bind(points[1], dw),
            bind(points[2], db),
            *(vtc.Const(a) for a in running),
            vtc.Const(stats[0]),
            vtc.Const(stats[1]),
            *sizes,
            **meta,
        )
    return tuple(
        g.to(a.dtype) if g is not None else None for a, g in zip(values, grads)
    )
