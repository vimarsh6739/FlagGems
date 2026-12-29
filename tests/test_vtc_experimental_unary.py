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


"""VTC tests for flat out-of-place experimental kernels."""

from importlib import import_module

import pytest
import torch
import torch.nn.functional as F

import flag_gems


def _check(name, dtype, **params):
    torch.manual_seed(51)
    module = import_module("flag_gems.experimental_ops." + name)
    x = torch.randn(3241, dtype=dtype, device=flag_gems.device)
    x[:7] = x.new_tensor([0.0, -0.0, 0.25, -0.5, 1.0, 2.0, -2.0])
    if name in ("arctanh", "erfinv"):
        x = x.tanh() * 0.875
        x[:5] = x.new_tensor([0.0, -0.0, 0.0001, -0.0001, 0.875])
    if name in ("silu", "sigmoid", "softplus"):
        x[7:13] = x.new_tensor([10.0, -10.0, 20.0, -20.0, 123.0, -123.0])
    g = torch.randn(x.numel(), 2, dtype=dtype, device=x.device)[:, 1]
    oracle = getattr(F if name in ("silu", "threshold", "softplus") else torch, name)
    a = x.cpu().double().requires_grad_()
    target = oracle(a, **params)
    before = [v.clone() for v in (x, g)]
    y = getattr(module, name)(x, **params)
    before.append(y.clone())

    def check(got, want):
        err = (got.cpu().double() - want.detach()).abs()
        l2, peak = {
            torch.float32: (3e-6, 1e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
            torch.float64: (1e-11, 1e-10),
        }[dtype]
        assert err.norm() <= l2 * want.norm()
        assert err.max() <= peak * want.abs().max()

    check(y, target)
    for seed in (g, torch.zeros_like(g), g):
        if name == "frac":
            result, dx = module.value_and_vjp(seed, x)
            check(result, target)
        elif name == "sigmoid":
            dx = module.primal_vjp(seed, x, y)
        else:
            dx = module.primal_vjp(seed, x, **params)
        (want,) = torch.autograd.grad(target, a, seed.cpu().double(), retain_graph=True)
        check(dx, want)
    assert all(torch.equal(t, b) for t, b in zip((x, g, y), before))


@pytest.mark.arctanh
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_arctanh(dtype):
    _check("arctanh", dtype)


@pytest.mark.sigmoid
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_sigmoid(dtype):
    _check("sigmoid", dtype)


@pytest.mark.silu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_silu(dtype):
    _check("silu", dtype)


@pytest.mark.softplus
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_softplus(dtype):
    _check("softplus", dtype, beta=1.5, threshold=3.0)


@pytest.mark.threshold
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_threshold(dtype):
    _check("threshold", dtype, threshold=0.25, value=-1.25)


@pytest.mark.erfinv
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_erfinv(dtype):
    _check("erfinv", dtype)


@pytest.mark.trunc
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_trunc(dtype):
    _check("trunc", dtype)


@pytest.mark.frac
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_frac(dtype):
    _check("frac", dtype)
