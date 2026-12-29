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

from flag_gems.ops.sum_to_size import sum_to_size
from flag_gems.runtime import device
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.vtc import pack_operand, pointwise_vjp

logger = logging.getLogger(__name__)


@triton.jit
def _xlogy_compute(x, y, inactive_x, weight, REVERSE: tl.constexpr):
    dtype: tl.constexpr = (
        tl.float64 if x.dtype == tl.float64 or y.dtype == tl.float64 else tl.float32
    )
    a = x.to(dtype)
    b = y.to(dtype)
    if REVERSE:
        # Only x has strong-zero semantics, and NaN y takes
        # precedence. Use the *same* read-only x on inactive lanes.
        # Leave y active even at zero weight to preserve 0/0.
        quiet = (weight == 0.0) & (b == b)
        a = tl.where(quiet, inactive_x.to(dtype), a)
    # On the positive domain the ordinary product already gives
    # zero at x=0. Do not drop its slope there.
    zero = (a == 0.0) & (b <= 0.0)
    a = tl.where(zero, 0.0, a)
    value = a * tl.log(b)
    if not REVERSE:
        zero = zero | ((a == 0.0) & (b == float("inf")))
    return tl.where(zero, 0.0, value)


def _binary(fn):
    # Extra inputs are aliases, never saved intermediates. The
    # ordinary forward does not need either load.
    def forward(a, b, **kwargs):
        filler = a if isinstance(a, torch.Tensor) else b
        return fn(a, b, a, filler, False, **kwargs)

    forward.materialize = fn.materialize
    return forward


@_binary
@pointwise_dynamic(
    is_tensor=[True, True, True, True, False],
    dtypes=[None, None, None, None, tl.constexpr],
    promotion_methods=[(0, 1, "INT_TO_FLOAT")],
)
@triton.jit
def xlogy_func(x, y, inactive_x, weight, REVERSE: tl.constexpr):
    return _xlogy_compute(x, y, inactive_x, weight, REVERSE)


@_binary
@pointwise_dynamic(
    is_tensor=[True, False, True, True, False],
    dtypes=[None, None, None, None, tl.constexpr],
    promotion_methods=[(0, 1, "INT_TO_FLOAT")],
)
@triton.jit
def xlogy_func_tensor_scalar(x, y, inactive_x, weight, REVERSE: tl.constexpr):
    return _xlogy_compute(x, y, inactive_x, weight, REVERSE)


@_binary
@pointwise_dynamic(
    is_tensor=[False, True, False, True, False],
    dtypes=[None, None, None, None, tl.constexpr],
    promotion_methods=[(0, 1, "INT_TO_FLOAT")],
)
@triton.jit
def xlogy_func_scalar_tensor(x, y, inactive_x, weight, REVERSE: tl.constexpr):
    return _xlogy_compute(x, y, inactive_x, weight, REVERSE)


def _reverse(fn, grad, x, y, needs):
    args = (x, y)
    active = tuple(i for i, v in enumerate(needs) if v)
    wide = any(
        isinstance(v, torch.Tensor) and v.dtype == torch.float64 for v in (x, y, grad)
    )
    broadcast = any(isinstance(v, torch.Tensor) and v.shape != grad.shape for v in args)
    dtype = torch.float64 if wide else torch.float32 if broadcast else grad.dtype

    def pack(t):
        return pack_operand(t, dtype) if isinstance(t, torch.Tensor) else t

    a, b, g = pack(x), pack(y), pack(grad)
    partials = pointwise_vjp(fn, g, a, b, a, g, True, active=active)
    result = [None, None]
    for i, partial in zip(active, partials):
        operand = args[i]
        if partial.shape != operand.shape:
            if not partial.numel():
                partial = torch.zeros_like(operand)
            else:
                # Even an exactly antisymmetric row of partials
                # can leave a residual after the parallel FP32 sum.
                if (
                    partial.dtype == torch.float32
                    and operand.dtype == torch.float32
                    and device.support_fp64
                ):
                    partial = pack_operand(partial, torch.float64)
                partial = sum_to_size(partial, operand.shape)
        result[i] = pack_operand(partial, operand.dtype)
    return tuple(result)


class _Xlogy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fn, x, y):
        ctx.fn = fn
        ctx.left = None if isinstance(x, torch.Tensor) else x
        ctx.right = None if isinstance(y, torch.Tensor) else y
        ctx.save_for_backward(
            x if ctx.left is None else None, y if ctx.right is None else None
        )
        return fn(x, y)

    @staticmethod
    def backward(ctx, g):
        x, y = ctx.saved_tensors
        return (
            None,
            *_reverse(
                ctx.fn,
                g,
                x if x is not None else ctx.left,
                y if y is not None else ctx.right,
                ctx.needs_input_grad[1:],
            ),
        )


class XlogyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return xlogy_func(x, y)

    @staticmethod
    def backward(ctx, g):
        return _reverse(xlogy_func, g, *ctx.saved_tensors, ctx.needs_input_grad)


def xlogy(self, other):
    logger.debug("GEMS XLOGY")
    if torch.is_grad_enabled() and (
        (isinstance(self, torch.Tensor) and self.requires_grad)
        or (isinstance(other, torch.Tensor) and other.requires_grad)
    ):
        return XlogyFunction.apply(self, other)
    return xlogy_func(self, other)


def xlogy_out(self, other, out):
    logger.debug("GEMS XLOGY_OUT")
    xlogy_func(self, other, out0=out)
    return out


def xlogy_tensor_scalar(self, other):
    logger.debug("GEMS XLOGY_TENSOR_SCALAR")
    if torch.is_grad_enabled() and self.requires_grad:
        return _Xlogy.apply(xlogy_func_tensor_scalar, self, other)
    return xlogy_func_tensor_scalar(self, other)


def xlogy_tensor_scalar_out(self, other, out):
    logger.debug("GEMS XLOGY_TENSOR_SCALAR_OUT")
    xlogy_func_tensor_scalar(self, other, out0=out)
    return out


def xlogy_scalar_tensor(self, other):
    logger.debug("GEMS XLOGY_SCALAR_TENSOR")
    if torch.is_grad_enabled() and other.requires_grad:
        return _Xlogy.apply(xlogy_func_scalar_tensor, self, other)
    return xlogy_func_scalar_tensor(self, other)


def xlogy_scalar_tensor_out(self, other, out):
    logger.debug("GEMS XLOGY_SCALAR_TENSOR_OUT")
    xlogy_func_scalar_tensor(self, other, out0=out)
    return out
