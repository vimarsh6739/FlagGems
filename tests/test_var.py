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

import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


def _assert_close(res, ref, dtype):
    if IS_KUNLUNXIN:
        res, ref = res.cpu(), ref.cpu()
    utils.gems_assert_close(res, ref, dtype)


if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIMS_LIST = [1]
    CORRECTION = [1]
    KEEP_DIM = [True]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]
    CORRECTION = [0, 1]
    KEEP_DIM = [True, False]

# Make sure every thread has same seed.
random.seed(time.time() // 100)


@pytest.mark.var
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_var(shape, correction, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if correction == 1 and inp.numel() < 2:
        # Skip the test: correction=1 requires numel >= 2 for global reduction.
        return

    ref_inp = utils.to_reference(inp)
    if IS_KUNLUNXIN:
        ref_inp = ref_inp.cpu()

    res_out = flag_gems.var(inp, correction=correction, keepdim=keepdim)

    ref_out = torch.var(ref_inp, correction=correction, keepdim=keepdim)

    _assert_close(res_out, ref_out, dtype)


@pytest.mark.var_dim
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIMS_LIST)
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_var_dim(shape, dim, correction, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    dims_to_check = [dim] if isinstance(dim, int) else list(dim)

    if any(d >= len(shape) or d < -len(shape) for d in dims_to_check):
        # Invalid input: Dimension out of range for the given shape.
        return

    if correction == 1:
        positive_dims = [d % len(shape) for d in dims_to_check]
        reduction_size = 1
        for d in positive_dims:
            reduction_size *= shape[d]
        if reduction_size < 2:
            # Skip the test: correction=1 requires reduction size of at least 2.
            return

    ref_inp = utils.to_reference(inp)
    if IS_KUNLUNXIN:
        ref_inp = ref_inp.cpu()

    # Direct GEMS call: the dispatcher lifts an int dim to IntList.
    dims = dim if isinstance(dim, (list, tuple)) or dim is None else [dim]
    res_out = flag_gems.var(inp, dim=dims, correction=correction, keepdim=keepdim)

    ref_out = torch.var(ref_inp, dim=dim, correction=correction, keepdim=keepdim)

    _assert_close(res_out, ref_out, dtype)


@pytest.mark.var_correction
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIMS_LIST + [None])
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_var_correction(shape, dim, correction, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    dims_to_check = []
    if isinstance(dim, int):
        dims_to_check = [dim]
    elif isinstance(dim, (list, tuple)):
        dims_to_check = dim

    if any(d >= len(shape) or d < -len(shape) for d in dims_to_check):
        return

    if correction == 1:
        if dim is not None:
            positive_dims = [d % len(shape) for d in dims_to_check]
            reduction_size = 1
            for d in positive_dims:
                reduction_size *= shape[d]
            if reduction_size < 2:
                return
        elif inp.numel() < 2:
            return

    ref_inp = utils.to_reference(inp)
    if IS_KUNLUNXIN:
        ref_inp = ref_inp.cpu()

    # Direct GEMS call: the dispatcher lifts an int dim to IntList.
    dims = dim if isinstance(dim, (list, tuple)) or dim is None else [dim]
    res_out = flag_gems.var(inp, dim=dims, correction=correction, keepdim=keepdim)

    ref_out = torch.var(ref_inp, dim=dim, correction=correction, keepdim=keepdim)

    _assert_close(res_out, ref_out, dtype)


@pytest.mark.parametrize(
    "dim",
    [
        1,
        (0, 2),
    ],
)
def test_vtc_var(dim):
    from flag_gems.ops.var import var, var_primal_vjp

    torch.manual_seed(1236)
    x = torch.randn((7, 73, 11), device=flag_gems.device)
    x[0] = 0.75
    before = x.clone()
    actual = var(x, ((dim,) if isinstance(dim, int) else dim), correction=0.5)
    a = x.cpu().double().requires_grad_()
    ref = torch.var(a, dim=dim, correction=0.5)
    actual = (actual,)
    ref = (ref,)
    for y, v in zip(actual, ref):
        torch.testing.assert_close(y.cpu(), v.float(), rtol=4e-6, atol=1e-6)
    gs = tuple(torch.randn_like(y) for y in actual)
    old = tuple(g.clone() for g in gs)
    zeros = tuple(torch.zeros_like(g) for g in gs)
    for seeds in (gs, zeros, gs):
        got = var_primal_vjp(*seeds, x, dim, 0.5)
        (want,) = torch.autograd.grad(
            ref, a, tuple(g.cpu().double() for g in seeds), retain_graph=True
        )
        torch.testing.assert_close(got.cpu(), want.float(), rtol=1e-5, atol=2e-6)
        assert torch.equal(x, before)
        assert all(torch.equal(g, b) for g, b in zip(gs, old))
