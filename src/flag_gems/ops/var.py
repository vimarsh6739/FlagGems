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
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import normalize_dims

logger = logging.getLogger(__name__)


@triton.jit
def welford_func(mean_x, count_x, M_x, mean_y, count_y, M_y):
    count = count_x + count_y
    _count = tl.maximum(count, 1)
    mc_x = mean_x * count_x
    mc_y = mean_y * count_y
    mean = (mc_x + mc_y) / _count
    M = M_x + mc_x * mean_x + M_y + mc_y * mean_y - count * mean * mean
    return mean, count, M


@libentry()
@triton.jit(do_not_specialize=["correction", "M", "N"])
def var_welford_kernel(
    X,
    Var,
    M,
    N,
    correction,
    BLOCK_N: tl.constexpr,
    STATIC_N: tl.constexpr = 0,
):
    # One row per program to avoid autotune correctness issues on some backends.
    pid = ext.program_id(0)
    X = X + pid * N
    Var = Var + pid

    # Two-pass approach using tl.sum to avoid tl.reduce correctss issues.
    _sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, STATIC_N if STATIC_N else N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + cols, mask, other=0.0).to(tl.float32)
        _sum += x
    mean = tl.sum(_sum) / N

    _acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, STATIC_N if STATIC_N else N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + cols, mask, other=0.0).to(tl.float32)
        diff = tl.where(mask, x - mean, 0.0)
        _acc += diff * diff
    var = tl.sum(_acc) / (N - correction)
    # Write var
    tl.store(Var, var)


@libentry()
@triton.jit
def var_kernel_1(
    X,
    Acc,
    Average,
    Count,
    N,
    BLOCK_N: tl.constexpr,
):
    # Map the program id to the row of X it should compute.
    pid = ext.program_id(0)
    offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)

    X = X + offset
    Acc = Acc + pid
    Average = Average + pid
    Count = Count + pid
    mask = offset < N

    x = tl.load(X, mask, other=0.0).to(tl.float32)

    count = tl.sum(mask.to(tl.float32))
    average = tl.sum(x) / count
    acc = tl.sum(x * x) - count * average * average

    tl.store(Average, average)
    tl.store(Acc, acc)
    tl.store(Count, count)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("var_mean"))
@triton.jit(do_not_specialize=["correction"])
def var_kernel_2(
    Acc,
    Average,
    Count,
    Var,
    N,
    correction,
    BLOCK_NUM,
    BLOCK_N: tl.constexpr,
    SCALAR_MERGE: tl.constexpr = False,
):
    offset = tl.arange(0, BLOCK_N)
    mask = offset < BLOCK_NUM
    Acc = Acc + offset
    Average = Average + offset
    Count = Count + offset
    acc = tl.load(Acc, mask, other=0.0).to(tl.float32)
    average = tl.load(Average, mask, other=0.0).to(tl.float32)
    count = tl.load(Count, mask, other=0.0).to(tl.float32)

    if SCALAR_MERGE:
        # The same pooled second moment, expressed as scalar reductions.
        # Empty lanes contribute neither a deviation nor a weight.
        weight = count
        offset_mean = tl.sum(average * (weight / N))
        delta = tl.where(mask, average - offset_mean, 0.0)
        nvar = tl.sum(acc + weight * delta * delta)
    else:
        mean, _, nvar = tl.reduce(
            (average, count, acc), axis=0, combine_fn=welford_func
        )

    var = nvar / (N - correction)
    tl.store(Var, var)


def var(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR")
    if correction is None:
        correction = 1.0

    if dim is None or len(dim) == x.ndim:
        dim = list(range(x.ndim))
        shape = [1] * x.ndim
        N = x.numel()
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        BLOCK_N = 1024
        BLOCK_NUM = triton.cdiv(N, BLOCK_N)
        acc = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)
        average = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)
        count = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)

        with torch_device_fn.device(x.device):
            var_kernel_1[(BLOCK_NUM,)](x, acc, average, count, N, BLOCK_N=BLOCK_N)
            var_kernel_2[(1,)](acc, average, count, var, N, correction, BLOCK_NUM)
    else:
        shape = list(x.shape)
        dim = [d % x.ndim for d in dim]
        x = dim_compress(x, dim)
        N = 1
        for i in dim:
            N *= shape[i]
            shape[i] = 1
        M = x.numel() // N
        var = torch.empty(shape, dtype=x.dtype, device=x.device)

        BLOCK_N = 1024
        grid = (M,)
        with torch_device_fn.device(x.device):
            var_welford_kernel[grid](x, var, M, N, correction, BLOCK_N=BLOCK_N)

    if not keepdim:
        var = var.squeeze(dim=dim)
    return var


def var_dim(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR_DIM")
    return var(x, dim=dim, correction=correction, keepdim=keepdim)


def var_correction(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR_CORRECTION")
    return var(x, dim=dim, correction=correction, keepdim=keepdim)


def var_primal_vjp(grad_var, x, dim=None, correction=1.0, keepdim=False):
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
    if grad_var.shape != shape:
        raise ValueError("Cotangent and reduction shapes must match")
    if not x.numel():
        return torch.zeros_like(x)
    if len(dims) == x.ndim:
        return _full_vjp(grad_var, x, c)
    dims = sorted(dims, key=lambda d: x.stride(d), reverse=True)
    order = [d for d in range(x.ndim) if d not in dims] + list(dims)
    point = x.permute(order).contiguous()
    dx = torch.zeros_like(point)
    m = x.numel() // n
    reverse = vtc.autodiff(
        var_welford_kernel.jit_function, fast_math=True, zeroed_grad_args=("X",)
    )
    with torch_device_fn.device(x.device):
        reverse[(m,)](
            vtc.Duplicated(point, dx),
            vtc.DuplicatedNoNeed.from_seed(grad_var.resolve_neg()),
            m,
            n,
            c,
            1024,
            n,
        )
    return dx.permute([order.index(d) for d in range(x.ndim)])


def _full_vjp(grad_var, x, correction):
    point = x.contiguous()
    n = point.numel()
    groups = triton.cdiv(n, 1024)
    dx = torch.zeros_like(point)
    dtype = x.dtype
    acc = torch.empty((groups,), device=x.device, dtype=dtype)
    avg = torch.empty_like(acc)

    count = torch.empty((groups,), device=x.device, dtype=x.dtype)
    slots = (
        acc,
        avg,
    )
    partials = [vtc.Duplicated(a, torch.zeros_like(a)) for a in slots]
    first = vtc.autodiff(
        var_kernel_1.jit_function,
        fast_math=True,
        zeroed_grad_args=("X",),
        saved_output_args=(
            "Acc",
            "Average",
        ),
    )
    last = vtc.autodiff(
        var_kernel_2.jit_function,
        fast_math=True,
        zeroed_grad_args=(
            "Acc",
            "Average",
        ),
    )
    with torch_device_fn.device(x.device):
        var_kernel_1[(groups,)](point, *slots, count, n, 1024)
        fn = var_kernel_2
        args = (*slots, count, grad_var, n, correction, groups)
        params = dict(zip(fn.jit_function.arg_names, args))
        for key, rule in fn.fn.values.items():
            params[key] = rule(params)
        last[(1,)](
            *partials,
            vtc.Const(count),
            vtc.DuplicatedNoNeed.from_seed(grad_var.resolve_neg()),
            n,
            correction,
            groups,
            params["BLOCK_N"],
            True,
        )
        # The partials have no forward lifetime beyond this call.
        first[(groups,)](
            vtc.Duplicated(point, dx), *partials, vtc.Const(count), n, 1024
        )
    return dx
