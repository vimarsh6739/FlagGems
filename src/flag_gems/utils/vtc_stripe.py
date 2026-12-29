# Copyright 2026, The FlagOS Contributors.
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

"""Pull back a storage copy followed by a strided assignment."""

import torch
import triton
import vtc

from flag_gems.utils.vtc_linear import linear_vjp


def reverse_stripe(assign, copy, layout, spec, source, grad, needs):
    # The second kernel overwrites a view of the first. Seed its output
    # in that view of a private shadow with the original storage geometry.
    n, stride, base = layout
    dim, start, step = spec
    storage = grad.new_zeros(n)
    shadow = storage.as_strided(grad.shape, stride, base)
    shadow.copy_(grad)
    strides = list(stride)
    if step is None:
        strides.pop(dim)
    else:
        strides[dim] *= step
    target = (
        shadow.as_strided(source.shape, strides, base + start * stride[dim])
        if source.numel()
        else None
    )
    dx = None
    ds = torch.zeros_like(source) if needs[1] else None
    if source.numel():
        src = vtc.Duplicated(source, ds) if needs[1] else vtc.Const(source)
        out = torch.zeros_like(storage).as_strided(
            target.shape, target.stride(), target.storage_offset()
        )
        destination = (
            vtc.Duplicated(out, target)
            if needs[0]
            else vtc.DuplicatedNoNeed(out, target)
        )
        active = (assign.arg_names[0],) if needs[1] else ()
        reverse = vtc.autodiff(assign, fast_math=True, zeroed_grad_args=active)
        grid = (triton.cdiv(source.numel(), 256),)
        reverse[grid](
            src,
            destination,
            source.numel(),
            tuple(source.shape),
            source.stride(),
            target.stride(),
            256,
        )
    if needs[0]:
        point = grad.new_zeros(n)
        grid = (triton.cdiv(n, 256),)
        if copy is None:
            dx = linear_vjp(
                assign, grid, storage, point, n, tuple(grad.shape), stride, stride, 256
            )
        else:
            # Replay the storage copy at its allocation base.
            dx = linear_vjp(copy, grid, storage, point, n, 0, 256)
        dx = dx.as_strided(grad.shape, stride, base)
    return dx, ds
