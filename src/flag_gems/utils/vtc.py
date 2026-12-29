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

"""Differentiate the tensor kernels emitted by pointwise_dynamic."""

from functools import lru_cache

import torch
import vtc


class _BoundEntry:
    """Reuse the generated wrapper's partition, strides and launch options."""

    def __init__(self, kernel, bindings):
        self.kernel = kernel
        self.bindings = bindings

    def __getitem__(self, grid):
        def launch(*args, **meta):
            # The remaining parameters are shape, strides and scheduling metadata.
            return self.kernel[grid](
                *self.bindings, *args[len(self.bindings) :], **meta
            )

        return launch


@lru_cache(None)
def _reverse(kernel, active, strong_zero):
    return vtc.autodiff(
        kernel,
        fast_math=True,
        strong_zero=strong_zero,
        zeroed_grad_args=tuple(kernel.arg_names[i] for i in active),
    )


def pointwise_vjp(fn, seed, *inputs, active=(0,), strong_zero=False):
    """Return unreduced, per-element gradients in active argument order.

    Use the real generated rank-one primal. Expand broadcast operands to give
    each element its own shadow. As in the handwritten pointwise rules, the
    outer autograd node handles any reduction back to the input shape.
    """
    shape = torch.broadcast_shapes(
        seed.shape, *(x.shape for x in inputs if isinstance(x, torch.Tensor))
    )

    def flat(x):
        return x.expand(shape).contiguous().view(-1)

    args = tuple(flat(x) if isinstance(x, torch.Tensor) else x for x in inputs)
    dy = flat(seed)
    grads = {i: torch.zeros_like(args[i]) for i in active}
    if dy.numel():
        primal = fn.materialize(1)
        reverse = _reverse(primal.jit_function, active, strong_zero)
        bindings = [
            vtc.Duplicated(x, grads[i]) if i in grads else vtc.Const(x)
            for i, x in enumerate(args)
        ]
        bindings.append(vtc.DuplicatedNoNeed.from_seed(dy))
        primal.wrapper(*args, out0=dy, _entry=_BoundEntry(reverse, bindings))
    return tuple(grads[i].view(shape) for i in active)
