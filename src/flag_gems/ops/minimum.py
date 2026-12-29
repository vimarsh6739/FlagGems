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

"""Elementwise minimum and its generated pullback."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.sum import sum_dim
from flag_gems.runtime import device
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.vtc import pointwise_vjp

logger = logging.getLogger(__name__)
device = device.name


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def minimum_kernel(X, Y):
    if X.dtype == tl.bfloat16:
        X = X.to(tl.float32)
        Y = Y.to(tl.float32)
    value = tl.minimum(X, Y)
    if X.dtype.is_floating() or Y.dtype.is_floating():
        # A tie is the midpoint of the equal operands. Halve first
        # so finite extrema cannot overflow. NaNs propagate from either
        # input, including when the other operand is infinite.
        midpoint = X * 0.5 + Y * 0.5
        value = tl.where(X == Y, midpoint, value)
        value = tl.where((X != X) | (Y != Y), X + Y, value)
    return value


def _sum_to(tensor, shape):
    """Sum a broadcasted gradient back down to ``shape`` (right-aligned)."""
    shape = tuple(shape)
    while tensor.dim() > len(shape):
        tensor = sum_dim(tensor, dim=[0], keepdim=False)
    for i, size in enumerate(shape):
        if size == 1 and tensor.shape[i] != 1:
            tensor = sum_dim(tensor, dim=[i], keepdim=True)
    return tensor.reshape(shape)


class _Minimum(torch.autograd.Function):
    """Autograd wrapper for ``aten::minimum``.

    ATen derives this gradient from a formula instead of a ``*_backward`` op, so
    overriding the CUDA kernel alone would leave the generated
    ``MinimumBackward0`` node (and its several elementwise kernels) in place.
    The FlagGems entry owns the whole differentiable path instead.
    """

    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return minimum_kernel(x, y)

    @staticmethod
    def backward(ctx, grad_output):
        x, y = ctx.saved_tensors
        return minimum_backward(grad_output, x, y, ctx.needs_input_grad)


def minimum(X, Y):
    logger.debug("GEMS MINIMUM")
    assert X.device.type == device and Y.device.type == device
    if torch.is_grad_enabled() and (X.requires_grad or Y.requires_grad):
        return _Minimum.apply(X, Y)
    return minimum_kernel(X, Y)


def minimum_backward(grad_output, x, y, needs_input_grad=(True, True)):
    """Return first-order gradients for the requested minimum operands."""
    active = tuple(i for i, v in enumerate(needs_input_grad) if v)
    grads = [None, None]
    if active:
        for i, g in zip(
            active, pointwise_vjp(minimum_kernel, grad_output, x, y, active=active)
        ):
            operand = (x, y)[i]
            if g.shape != operand.shape:
                if not g.numel():
                    g = torch.zeros_like(operand)
                else:
                    dtype = torch.float64 if g.dtype == torch.float64 else torch.float32
                    g = _sum_to(g.to(dtype), operand.shape)
            grads[i] = g.to(operand.dtype)
    return tuple(grads)
