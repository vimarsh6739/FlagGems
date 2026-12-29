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

from flag_gems.runtime import device
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.vtc import pointwise_vjp

logger = logging.getLogger(__name__)
device = device.name


@triton.jit
def _maximum_values(X, Y):
    if X.dtype == tl.bfloat16:
        X = X.to(tl.float32)
        Y = Y.to(tl.float32)
    value = tl.maximum(X, Y)
    if X.dtype.is_floating() or Y.dtype.is_floating():
        # A tie is the midpoint of the equal operands. Halve first
        # so finite extrema cannot overflow. NaNs propagate from either
        # input, including when the other operand is infinite.
        midpoint = X * 0.5 + Y * 0.5
        value = tl.where(X == Y, midpoint, value)
        value = tl.where((X != X) | (Y != Y), X + Y, value)
    return value


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def maximum_kernel(X, Y):
    return _maximum_values(X, Y)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def maximum_kernel_tensor_scalar(X, Y):
    return _maximum_values(X, Y.to(X.dtype))


def _match_operand(grad, operand):
    """Reduce a broadcast gradient and restore the operand's dtype."""
    if grad is None:
        return None
    if grad.shape != operand.shape:
        if grad.numel() == 0:
            return torch.zeros_like(operand)
        from flag_gems.ops.sum_to_size import sum_to_size

        grad = sum_to_size(grad, *operand.shape)
    if grad.dtype != operand.dtype:
        grad = grad.to(operand.dtype)
    return grad


class MaximumFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, Y):
        ctx.save_for_backward(X, Y)
        return maximum_kernel(X, Y)

    @staticmethod
    def backward(ctx, grad_output):
        X, Y = ctx.saved_tensors
        return maximum_backward(grad_output, X, Y, ctx.needs_input_grad)


def _check_backend(tensor):
    if tensor.device.type != device:
        raise RuntimeError(
            f"maximum(): expected a tensor on the {device} backend, but got "
            f"{tensor.device}"
        )


def _is_cpu_0d_tensor(tensor):
    return tensor.dim() == 0 and tensor.device.type == "cpu"


def _host_scalar(scalar, result_dtype):
    # Keep integral scalars as Python ints so int64/int32 values reach the
    # kernel without a detour through fp32.
    value = scalar.item()
    if result_dtype is torch.bool:
        return bool(value)
    if not scalar.dtype.is_floating_point:
        return int(value)
    return float(value)


def _maximum_with_cpu_scalar(scalar, tensor):
    _check_backend(tensor)
    # ATen treats a 0-dim operand as a wrapped scalar, so promotion must use
    # the original tensor, not the Python scalar.
    result_dtype = torch.result_type(scalar, tensor)
    # The scalar kernel promotes against a plain Python value, which no longer
    # carries the wrapped scalar's dtype; align the tensor with the already
    # resolved result dtype first.
    if tensor.dtype != result_dtype:
        tensor = tensor.to(result_dtype)
    # Python floats reach Triton as fp32. Materialise an fp64 scalar on the
    # device so its low mantissa bits survive.
    if scalar.dtype == torch.float64 or scalar.requires_grad:
        return maximum(tensor, scalar.to(tensor))
    value = _host_scalar(scalar, result_dtype)
    if torch.is_grad_enabled() and tensor.requires_grad:
        return _ScalarMaximum.apply(tensor, value)
    return maximum_kernel_tensor_scalar(tensor, value)


class _ScalarMaximum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, other):
        ctx.save_for_backward(x)
        ctx.other = other
        return maximum_kernel_tensor_scalar(x, other)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return pointwise_vjp(maximum_kernel_tensor_scalar, grad, x, ctx.other)[0], None


def maximum(X, Y):
    logger.debug("GEMS MAXIMUM")
    if X.device == Y.device:
        _check_backend(X)
        # The backward kernels are only defined for floating-point operands of
        # the same device; anything else (mixed int/float, wrapped CPU scalars)
        # keeps the forward-only path it had before.
        if (
            torch.is_grad_enabled()
            and (X.requires_grad or Y.requires_grad)
            and X.is_floating_point()
            and Y.is_floating_point()
        ):
            return MaximumFunction.apply(X, Y)
        return maximum_kernel(X, Y)
    if _is_cpu_0d_tensor(X):
        return _maximum_with_cpu_scalar(X, Y)
    if _is_cpu_0d_tensor(Y):
        return _maximum_with_cpu_scalar(Y, X)
    raise RuntimeError(
        "Expected all tensors to be on the same device, but found at least "
        f"two devices, {X.device} and {Y.device}!"
    )


def maximum_backward(grad_output, X, Y, needs_input_grad=(True, True)):
    """Return first-order gradients for the requested maximum operands."""
    active = tuple(i for i, need in enumerate(needs_input_grad) if need)
    result = [None, None]
    if active:
        for i, g in zip(
            active, pointwise_vjp(maximum_kernel, grad_output, X, Y, active=active)
        ):
            result[i] = _match_operand(g, (X, Y)[i])
    return tuple(result)
