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
import re
from importlib.metadata import PackageNotFoundError, version

import torch
import triton
import triton.language as tl

from flag_gems.ops.sum import sum as gems_sum
from flag_gems.ops.sum import sum_dim
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import (
    FP8_STORAGE_DTYPES,
    cast_operand,
    kernel_dtype,
    narrow_ascend_weak_fp64_tensors,
    pointwise_output,
    promoted_dtypes,
    scalar_payload,
)
from flag_gems.utils.triton_lang_extension import fmod as _fmod
from flag_gems.utils.vtc import pack_operand, pointwise_vjp

logger = logging.getLogger(__name__)


def _musa_fmod_uses_wide_scalar():
    # torch_musa 2.9.1 stopped rounding vector scalars to the storage dtype.
    try:
        release = re.match(r"(\d+)\.(\d+)\.(\d+)", version("torch-musa"))
    except PackageNotFoundError:
        return False
    return release is not None and tuple(map(int, release.groups())) >= (2, 9, 1)


_MUSA_FMOD_WIDE_SCALAR = _musa_fmod_uses_wide_scalar()


@pointwise_dynamic(
    is_tensor=[True, True, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def fmod_func(x, y, DTYPE: tl.constexpr, PORTABLE: tl.constexpr):
    # fmod converts operands to the common dtype before evaluating opmath.
    x = x.to(DTYPE)
    y = y.to(DTYPE)
    if DTYPE.is_int():
        return x % y
    elif PORTABLE:
        # The portable reduction uses the same truncated quotient
        # as the native operation. Keep storage rounding on the
        # quotient before truncation for half inputs.
        wide: tl.constexpr = tl.float64 if DTYPE == tl.float64 else tl.float32
        a = x.to(wide)
        b = y.to(wide)
        # Approximate division can put an exact multiple below
        # its truncation boundary. Keep the original storage rounding.
        if wide == tl.float32:
            q = tl.div_rn(a, b).to(DTYPE).to(wide)
        else:
            q = a / b
        whole = tl.where(q < 0.0, tl.ceil(q), tl.floor(q))
        return a - whole * b
    elif DTYPE == tl.float64:
        return _fmod(x, y)
    else:
        return _fmod(x.to(tl.float32), y.to(tl.float32))


@triton.jit
def _fmod_reduction(a, b):
    # Portable bounded-quotient specialization. Keep libdevice on the
    # public path for extreme quotients, infinities and division by zero.
    # A reciprocal approximation can turn an exact multiple into
    # a quotient just below an integer, changing the truncation bin.
    if a.dtype == tl.float32:
        ratio = tl.div_rn(a, b)
    else:
        ratio = a / b
    q = tl.where(ratio < 0.0, tl.ceil(ratio), tl.floor(ratio))
    # Restore negative zero on exact negative multiples without
    # substituting a constant at the zero of the remainder.
    r = tl.where(a < 0.0, -(q * b - a), a - q * b)
    return tl.where(a == 0.0, a, r)


@pointwise_dynamic(
    is_tensor=[True, False, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def fmod_func_tensor_scalar(
    x, y, DTYPE: tl.constexpr, Y_BITS: tl.constexpr, PORTABLE: tl.constexpr
):
    x = x.to(DTYPE)
    y = cast_operand(y, DTYPE, Y_BITS)
    if DTYPE.is_int():
        return x % y
    elif PORTABLE:
        wide: tl.constexpr = tl.float64 if DTYPE == tl.float64 else tl.float32
        return _fmod_reduction(x.to(wide), y.to(wide))
    elif DTYPE == tl.float64:
        return _fmod(x, y)
    else:
        return _fmod(x.to(tl.float32), y.to(tl.float32))


def _fmod_impl(A, B, out=None):
    tensor_rhs = isinstance(B, torch.Tensor)
    _, result = promoted_dtypes(A, B, allow_fp8_storage=tensor_rhs)
    # A mixed bool/numeric call can promote to a supported numeric dtype.
    if result == torch.bool:
        raise NotImplementedError("fmod is not implemented for Bool")
    output = pointwise_output((A, B), result, out)
    if tensor_rhs:
        if A.device.type == "npu" and (
            A.dtype == torch.float64 or B.dtype == torch.float64
        ):
            A, B = narrow_ascend_weak_fp64_tensors(A, B, result)
        # FP8 is a storage dtype. Evaluate in FP32 and use the FP8 output.
        compute = tl.float32 if result in FP8_STORAGE_DTYPES else kernel_dtype(result)
        if (
            A.device.type == "npu"
            and result == output.dtype == torch.float16
            and A.dtype != B.dtype
            and A.dtype != torch.float64
            and B.dtype != torch.float64
        ):
            from flag_gems.runtime.backend._ascend.fmod_fp32 import fmod_low_tensor

            return fmod_low_tensor(A, B, compute, out0=output)
        return fmod_func(A, B, compute, False, out0=output)
    if result == output.dtype == torch.float64 and A.device.type == "npu":
        from flag_gems.runtime.backend._ascend.fmod_fp64 import (
            SIGNED_FP64_SOURCE_DTYPES,
            scalar_forward,
        )

        if A.dtype == torch.float64 or A.dtype in SIGNED_FP64_SOURCE_DTYPES:
            return scalar_forward(A, B, output)
    scalar_dtype = result
    # Older MUSA uses a wide scalar for the singleton kernel only.
    if (
        A.device.type == "musa"
        and result in (torch.float16, torch.bfloat16)
        and (_MUSA_FMOD_WIDE_SCALAR or A.numel() == 1)
    ):
        scalar_dtype = torch.float32
    scalar, is_bits = scalar_payload(B, scalar_dtype)
    return fmod_func_tensor_scalar(
        A, scalar, kernel_dtype(scalar_dtype), is_bits, False, out0=output
    )


def _sum_to_shape(value, shape):
    # An empty broadcast can originate from a size-one input; reducing its
    # empty gradient must produce initialized zeros for that input.
    if tuple(value.shape) == tuple(shape):
        return value
    if value.numel() == 0:
        return torch.zeros(shape, dtype=value.dtype, device=value.device)
    # Match native half/bfloat16 reductions by accumulating in float32 and
    # rounding only after the complete broadcast reduction.
    original_dtype = value.dtype
    if value.dtype in (torch.float16, torch.bfloat16):
        value = value.to(torch.float32)
    # Reduce leading broadcast dimensions first, then retained singleton axes.
    while value.ndim > len(shape):
        if value.ndim == 1:
            value = gems_sum(value)
        else:
            value = sum_dim(value, dim=[0], keepdim=False)
    for axis, size in enumerate(shape):
        if size == 1 and value.shape[axis] != 1:
            value = sum_dim(value, dim=[axis], keepdim=True)
    return value.to(original_dtype)


class _FmodTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return _fmod_impl(x, y)

    @staticmethod
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        active = tuple(i for i, need in enumerate(ctx.needs_input_grad) if need)
        primals = (x, y)
        derivatives = pointwise_vjp(
            fmod_func, grad, x, y, kernel_dtype(grad.dtype), True, active=active
        )
        result = [None, None]
        for i, partial in zip(active, derivatives):
            value = _sum_to_shape(partial, primals[i].shape)
            result[i] = pack_operand(value, primals[i].dtype)
        return tuple(result)


class _FmodScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        return _fmod_impl(x, y)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def fmod_tensor(A, B):
    logger.debug("GEMS FMOD_TENSOR")
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return _FmodTensor.apply(A, B)
    return _fmod_impl(A, B)


def fmod_scalar(A, B):
    logger.debug("GEMS FMOD_SCALAR")
    if torch.is_grad_enabled() and A.requires_grad:
        return _FmodScalar.apply(A, B)
    return _fmod_impl(A, B)


def fmod_tensor_(A, B):
    logger.debug("GEMS FMOD_TENSOR_")
    return _fmod_impl(A, B, A)


def fmod_scalar_(A, B):
    logger.debug("GEMS FMOD_SCALAR_")
    return _fmod_impl(A, B, A)


def _scalar_value_vjp(fn, x, grad, *params):
    """Materialize a value and the dividend VJP from one joint call."""
    import vtc

    from flag_gems.utils.vtc import _BoundEntry, _reverse

    if (
        x.shape != grad.shape
        or x.dtype != grad.dtype
        or x.device != grad.device
        or not x.is_floating_point()
    ):
        raise ValueError("Expected a matching real point and cotangent")
    point = x.resolve_neg().contiguous().view(-1)
    dx = torch.zeros_like(point)
    out = torch.empty_like(point)
    if point.numel():
        seed = grad.resolve_neg().clone(memory_format=torch.contiguous_format).view(-1)
        primal = fn.materialize(1)
        entry = _BoundEntry(
            _reverse(primal.jit_function, (0,), False),
            [
                vtc.Duplicated(point, dx),
                *(vtc.Const(p) for p in params),
                vtc.Duplicated(out, seed),
            ],
        )
        primal.wrapper(point, *params, out0=out, _entry=entry)
    return out.view_as(x), dx.view_as(x)


def scalar_value_vjp(grad, x, other):
    """Finite dividend and nonzero scalar with a bounded quotient."""
    scalar, bits = scalar_payload(other, x.dtype)
    return _scalar_value_vjp(
        fmod_func_tensor_scalar, x, grad, scalar, kernel_dtype(x.dtype), bits, True
    )
