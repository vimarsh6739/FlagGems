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

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.vtc import pointwise_vjp

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def logaddexp2_func(x, y):
    # Use one ordering for both the maximum and the signed shift.
    # At a tie, independent maximum and abs subgradients need not agree.
    dtype = tl.float64 if x.dtype == tl.float64 or y.dtype == tl.float64 else tl.float32
    a = x.to(dtype)
    b = y.to(dtype)
    larger = a > b
    m = tl.where(larger, a, b)
    shift = tl.where(larger, b - a, a - b)
    result = m + tl.log2(1.0 + tl.exp2(shift))
    # Equal infinities have an infinite value and undefined derivatives.
    both_inf = (a == b) & (tl.abs(a) == float("inf"))
    return tl.where(both_inf, m, result)


def _pullback(seed, x, y, needs):
    active = tuple(i for i, need in enumerate(needs) if need)
    grads = [None, None]
    dtype = torch.float64 if torch.float64 in (x.dtype, y.dtype) else torch.float32
    gradients = pointwise_vjp(
        logaddexp2_func, seed.to(dtype), x.to(dtype), y.to(dtype), active=active
    )
    for i, g in zip(active, gradients):
        arg = (x, y)[i]
        if g.numel() == 0:
            g = arg.new_zeros(arg.shape)
        elif g.shape != arg.shape:
            from flag_gems.ops.sum_to_size import sum_to_size

            g = sum_to_size(g, arg.shape)
        grads[i] = g.to(arg.dtype)
    return tuple(grads)


class Logaddexp2Function(torch.autograd.Function):
    """``logaddexp2`` with a fused Triton backward for both inputs."""

    @staticmethod
    def forward(ctx, self, other):
        ctx.save_for_backward(self, other)
        return logaddexp2_func(self, other)

    @staticmethod
    def backward(ctx, grad_output):
        return _pullback(grad_output, *ctx.saved_tensors, ctx.needs_input_grad)


def logaddexp2(self, other):
    logger.debug("GEMS LOGADDEXP2")
    if self.is_complex() or other.is_complex():
        raise NotImplementedError("FlagGems logaddexp2 does not support complex inputs")
    if torch.is_grad_enabled() and (self.requires_grad or other.requires_grad):
        return Logaddexp2Function.apply(self, other)
    return logaddexp2_func(self, other)


def logaddexp2_out(self, other, out):
    logger.debug("GEMS LOGADDEXP2_OUT")
    logaddexp2_func(self, other, out0=out)
    return out


def logaddexp2_backward(grad_output, self, other):
    """First-order gradients of ``logaddexp2(self, other)``.

    Mirrors the ATen autograd pair, including broadcasting of the inputs to the
    forward output shape followed by a reduction back to each input shape.
    """
    if grad_output.is_complex() or self.is_complex() or other.is_complex():
        raise NotImplementedError(
            "FlagGems logaddexp2 backward does not support complex tensors"
        )
    logger.debug("GEMS LOGADDEXP2_BACKWARD")
    return _pullback(grad_output, self, other, (True, True))
