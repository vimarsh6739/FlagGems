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
import math

import torch
import triton
import triton.language as tl
import vtc

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import (
    accumulation_dtype,
    compress_dims,
    contiguous_cast,
    fill_scalar_,
    normalize_dims,
)
from flag_gems.utils.variance import (
    check_variance_dtype,
    variance_mean_from_shift,
    variance_shift,
    welford_combine,
)

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["correction", "M", "N"])
def var_mean_welford_kernel(
    X,
    Var,
    Mean,
    M,
    N,
    correction,
    BLOCK_N: tl.constexpr,
    STATIC_N: tl.constexpr = 0,
):
    # One row per program to avoid autotune correctness issues on some backends.
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid = ext.program_id(0)
    X = X + pid * N
    Var = Var + pid
    Mean = Mean + pid

    _sum = tl.zeros([BLOCK_N], dtype=cdtype)
    for off in range(0, STATIC_N if STATIC_N else N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + cols, mask, other=0.0).to(cdtype)
        _sum += x
    mean = tl.sum(_sum) / N

    _acc = tl.zeros([BLOCK_N], dtype=cdtype)
    for off in range(0, STATIC_N if STATIC_N else N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + cols, mask, other=0.0).to(cdtype)
        diff = tl.where(mask, x - mean, 0.0)
        _acc += diff * diff
    var = tl.sum(_acc) / tl.maximum(N - correction, 0.0)
    # Write mean / var
    tl.store(Mean, mean)
    tl.store(Var, var)


@libentry()
@triton.jit
def var_mean_kernel_1(
    X,
    Acc,
    Average,
    Direct_average,
    Count,
    N,
    BLOCK_N: tl.constexpr,
    WIDE: tl.constexpr = False,
):
    # Map the program id to the row of X it should compute.
    cdtype: tl.constexpr = (
        tl.float64 if WIDE or X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid = ext.program_id(0)
    offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)

    # In wide arithmetic a zero reference is safe even at the FP32
    # extrema. Avoid the common X[0] load whose VJP would accumulate
    # and then cancel many low-precision contributions at one address.
    if WIDE:
        shift = tl.full((), 0.0, tl.float64)
    else:
        shift = variance_shift(tl.load(X).to(cdtype))
    mask = offset < N
    x = tl.load(X + offset, mask, other=0.0).to(cdtype)
    centered = tl.where(mask, x - shift, 0.0)
    count = tl.sum(mask.to(tl.int64))
    average = tl.sum(centered) / count
    delta = centered - average
    acc = tl.sum(tl.where(mask, delta * delta, 0.0))

    tl.store(Average + pid, average)
    tl.store(Direct_average + pid, tl.sum(x) / count)
    tl.store(Acc + pid, acc)
    tl.store(Count + pid, count)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("var_mean"))
@triton.jit(do_not_specialize=["correction"])
def var_mean_kernel_2(
    X,
    Acc,
    Average,
    Direct_average,
    Count,
    Var,
    Mean,
    N,
    correction,
    BLOCK_NUM,
    BLOCK_N: tl.constexpr,
    SCALAR_MERGE: tl.constexpr = False,
):
    cdtype: tl.constexpr = (
        tl.float64 if Average.dtype.element_ty == tl.float64 else tl.float32
    )
    offset = tl.arange(0, BLOCK_N)
    mask = offset < BLOCK_NUM
    Acc = Acc + offset
    Average = Average + offset
    Count = Count + offset
    acc = tl.load(Acc, mask, other=0.0).to(cdtype)
    average = tl.load(Average, mask, other=0.0).to(cdtype)
    count = tl.load(Count, mask, other=0)

    if SCALAR_MERGE:
        # The same pooled second moment, expressed as scalar reductions.
        # Empty lanes contribute neither a deviation nor a weight.
        weight = count.to(cdtype)
        offset_mean = tl.sum(average * weight) / N
        delta = tl.where(mask, average - offset_mean, 0.0)
        nvar = tl.sum(acc + weight * delta * delta)
    else:
        offset_mean, _, nvar = tl.reduce(
            (average, count, acc), axis=0, combine_fn=welford_combine
        )
    if SCALAR_MERGE:
        mean = offset_mean
    else:
        direct_average = tl.load(Direct_average + offset, mask, other=0.0).to(cdtype)
        direct_mean = tl.sum(direct_average * (count.to(cdtype) / N))
        mean = variance_mean_from_shift(
            variance_shift(tl.load(X).to(cdtype)), offset_mean, direct_mean
        )
    var = nvar / tl.maximum(N - correction, 0.0)
    tl.store(Mean, mean)
    tl.store(Var, var)


class VarMeanFunction(torch.autograd.Function):
    """Autograd bridge for ``var_mean``.

    ``_FULL_CONFIG`` overrides the device key of ``aten::var_mean.correction``
    and lets the Autograd key fall through, so without a bridge the
    differentiable path would be lost entirely. This Function runs the selected raw forward provider
    and routes the gradient through ``flag_gems.ops.var_mean_backward``.

    ``aten::var_mean`` (``unbiased``) and ``aten::var_mean.dim`` are
    CompositeImplicitAutograd kernels that decompose into ``var_mean.correction``,
    so they reach this bridge as well.
    """

    @staticmethod
    def forward(ctx, x, dim, correction, keepdim, forward_impl):
        ctx.dim = dim
        ctx.correction = correction
        ctx.keepdim = keepdim
        ctx.save_for_backward(x)
        return forward_impl(x, dim, correction=correction, keepdim=keepdim)

    @staticmethod
    def backward(ctx, grad_var, grad_mean):
        from flag_gems.ops.var_mean_backward import var_mean_backward

        (x,) = ctx.saved_tensors
        # Autograd materializes unused gradients with the reduced output shape.
        return (
            var_mean_backward(
                grad_var, grad_mean, x, ctx.dim, ctx.correction, ctx.keepdim
            ),
            None,
            None,
            None,
            None,
        )


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR_MEAN")
    if correction is None:
        correction = 1.0
    if torch.is_grad_enabled() and x.requires_grad:
        return VarMeanFunction.apply(x, dim, correction, keepdim, _var_mean_forward)
    return _var_mean_forward(x, dim, correction=correction, keepdim=keepdim)


# Let the registrar drop the fallthrough for overrides installed after import.
var_mean.attaches_autograd = True


def _var_mean_forward(x, dim, *, correction, keepdim):
    """Compute variance and mean for FP16, BF16, FP32 or FP64.

    None or empty dims reduce all; the variance divisor is
    max(reduction size - correction, 0).
    """
    logger.debug("GEMS VAR_MEAN")
    check_variance_dtype(x.dtype, "var_mean")
    correction = 1.0 if correction is None else float(correction)
    dims = normalize_dims(x, dim)
    shape = [1 if d in dims else size for d, size in enumerate(x.shape)]
    final_shape = (
        shape if keepdim else [s for d, s in enumerate(shape) if d not in dims]
    )
    var = torch.empty(final_shape, dtype=x.dtype, device=x.device)
    mean = torch.empty_like(var)
    N = math.prod(x.shape[d] for d in dims)
    M = var.numel()
    if M == 0:
        return var, mean
    if N == 0:
        fill_scalar_(var, float("nan"))
        fill_scalar_(mean, float("nan"))
        return var, mean
    x = compress_dims(x, dims) if len(dims) < x.ndim else contiguous_cast(x)
    block = 1024
    with torch_device_fn.device(x.device):
        if len(dims) == x.ndim:
            chunks = triton.cdiv(N, block)
            dtype = accumulation_dtype(x.dtype)
            acc = torch.empty((chunks,), dtype=dtype, device=x.device)
            average = torch.empty_like(acc)
            direct_average = torch.empty_like(acc)
            count = torch.empty((chunks,), dtype=torch.int64, device=x.device)
            var_mean_kernel_1[(chunks,)](
                x, acc, average, direct_average, count, N, BLOCK_N=block
            )
            var_mean_kernel_2[(1,)](
                x, acc, average, direct_average, count, var, mean, N, correction, chunks
            )
        else:
            var_mean_welford_kernel[(M,)](x, var, mean, M, N, correction, BLOCK_N=block)
    return var, mean


def var_mean_primal_vjp(
    grad_var, grad_mean, x, dim=None, correction=1.0, keepdim=False
):
    """Differentiate the row reduction without saving its two-pass mean."""
    dims = normalize_dims(x, dim)
    n = math.prod(x.shape[d] for d in dims)
    c = 1.0 if correction is None else float(correction)
    if n <= c:
        raise NotImplementedError(
            "Degenerate degrees of freedom have a separate ATen contract"
        )
    shape = tuple(
        1 if d in dims else k for d, k in enumerate(x.shape) if keepdim or d not in dims
    )
    if grad_var.shape != shape or grad_mean.shape != shape:
        raise ValueError("Cotangent and reduction shapes must match")
    if not x.numel():
        return torch.zeros_like(x)
    if len(dims) == x.ndim:
        return _full_vjp(grad_var, grad_mean, x, c)

    order = [d for d in range(x.ndim) if d not in dims] + list(dims)
    point = x.permute(order).contiguous()
    dx = torch.zeros_like(point)
    m = x.numel() // n
    reverse = vtc.autodiff(
        var_mean_welford_kernel.jit_function, fast_math=True, zeroed_grad_args=("X",)
    )
    with torch_device_fn.device(x.device):
        reverse[(m,)](
            vtc.Duplicated(point, dx),
            vtc.DuplicatedNoNeed.from_seed(grad_var.resolve_neg()),
            vtc.DuplicatedNoNeed.from_seed(grad_mean.resolve_neg()),
            m,
            n,
            c,
            1024,
            n,
        )
    return dx.permute([order.index(d) for d in range(x.ndim)])


def _full_vjp(grad_var, grad_mean, x, correction):
    point = x.contiguous()
    n = point.numel()
    groups = triton.cdiv(n, 1024)
    dx = torch.zeros_like(point)
    dtype = torch.float64
    acc = torch.empty((groups,), device=x.device, dtype=dtype)
    avg = torch.empty_like(acc)
    direct = torch.empty_like(acc)
    count = torch.empty((groups,), device=x.device, dtype=torch.int64)
    slots = (acc, avg)
    partials = [vtc.Duplicated(a, torch.zeros_like(a)) for a in slots]
    first = vtc.autodiff(
        var_mean_kernel_1.jit_function,
        fast_math=True,
        zeroed_grad_args=("X",),
        saved_output_args=("Acc", "Average"),
    )
    last = vtc.autodiff(
        var_mean_kernel_2.jit_function,
        fast_math=True,
        zeroed_grad_args=("Acc", "Average"),
    )
    with torch_device_fn.device(x.device):
        var_mean_kernel_1[(groups,)](point, *slots, direct, count, n, 1024, True)
        fn = var_mean_kernel_2
        args = (
            point,
            *slots,
            direct,
            count,
            grad_var,
            grad_mean,
            n,
            correction,
            groups,
        )
        params = dict(zip(fn.jit_function.arg_names, args))
        for key, rule in fn.fn.values.items():
            params[key] = rule(params)
        last[(1,)](
            vtc.Const(point),
            *partials,
            vtc.Const(direct),
            vtc.Const(count),
            vtc.DuplicatedNoNeed.from_seed(grad_var.resolve_neg()),
            vtc.DuplicatedNoNeed.from_seed(grad_mean.resolve_neg()),
            n,
            correction,
            groups,
            params["BLOCK_N"],
            True,
        )
        first[(groups,)](
            vtc.Duplicated(point, dx),
            *partials,
            vtc.Const(direct),
            vtc.Const(count),
            n,
            1024,
            True,
        )
    return dx
