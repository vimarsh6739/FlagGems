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


"""Compare experimental in-place programs to real-valued CPU autograd."""

from importlib import import_module

import pytest
import torch
import torch.nn.functional as F

import flag_gems


def _check(name, dtype, *, count=3241, **params):
    torch.manual_seed(43)
    module = import_module("flag_gems.experimental_ops." + name + "_")
    forward = getattr(module, name + "_")
    x = torch.randn(count, dtype=dtype, device=flag_gems.device)
    x[:7] = x.new_tensor([0.0, -0.0, 0.25, -0.5, 1.0, 2.0, -2.0])
    if name in ("log2", "log10", "rsqrt"):
        x = x.abs() + 0.25
    if name == "erfinv":
        x = x.tanh() * 0.875
        x[:4] = x.new_tensor([0.0, -0.0, 0.0001, -0.0001])
    if name == "sinc":
        x[7:11] = x.new_tensor([0.0001, -0.0001, 0.001, -0.001])
    if name in ("silu", "sigmoid", "gelu", "erf"):
        x[7:13] = x.new_tensor([10.0, -10.0, 20.0, -20.0, 123.0, -123.0])
    g = torch.randn(x.numel(), 2, dtype=dtype, device=x.device)[:, 1]
    oracle = (
        getattr(F, name)
        if name in ("relu", "gelu", "silu", "leaky_relu", "threshold")
        else getattr(torch, name)
    )
    a = x.cpu().double().requires_grad_()
    target = oracle(a, **params)
    before = [v.clone() for v in (x, g)]
    buf = x.clone()
    y = forward(buf, **params)
    assert y.data_ptr() == buf.data_ptr()

    def check(got, want):
        err = (got.cpu().double() - want.detach()).abs()
        l2, peak = {
            torch.float32: (3e-6, 1e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[dtype]
        assert err.norm() <= l2 * want.norm()
        assert err.max() <= peak * want.abs().max()

    check(y, target)
    if name == "erfinv":
        poles = x.new_tensor([-1.0, 1.0])
        assert torch.equal(forward(poles.clone()), torch.erfinv(poles))
    for seed in (g, torch.zeros_like(g), g):
        dx = module.inplace_vjp(seed, x, **params)
        (want,) = torch.autograd.grad(target, a, seed.cpu().double(), retain_graph=True)
        check(dx, want)
    assert torch.equal(x, before[0]) and torch.equal(g, before[1])


@pytest.mark.cos
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_cos_inplace(dtype):
    _check("cos", dtype)


@pytest.mark.sin
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_sin_inplace(dtype):
    _check("sin", dtype)


@pytest.mark.cosh
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_cosh_inplace(dtype):
    _check("cosh", dtype)


@pytest.mark.neg
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_neg_inplace(dtype):
    _check("neg", dtype)


@pytest.mark.rad2deg
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_rad2deg_inplace(dtype):
    _check("rad2deg", dtype)


@pytest.mark.log2
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_log2_inplace(dtype):
    _check("log2", dtype)


@pytest.mark.log10
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_log10_inplace(dtype):
    _check("log10", dtype)


@pytest.mark.rsqrt
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_rsqrt_inplace(dtype):
    _check("rsqrt", dtype)


@pytest.mark.relu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("count", [129, 3241, 16384])
def test_vtc_relu_inplace(dtype, count):
    _check("relu", dtype, count=count)


@pytest.mark.leaky_relu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_leaky_relu_inplace(dtype):
    _check("leaky_relu", dtype, negative_slope=0.125)


@pytest.mark.threshold
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_threshold_inplace(dtype):
    _check("threshold", dtype, threshold=0.25, value=-1.25)


@pytest.mark.sigmoid
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_sigmoid_inplace(dtype):
    _check("sigmoid", dtype)


@pytest.mark.silu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_silu_inplace(dtype):
    _check("silu", dtype)


@pytest.mark.sinc
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_sinc_inplace(dtype):
    _check("sinc", dtype)


@pytest.mark.gelu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_vtc_gelu_inplace(dtype, approximate):
    _check("gelu", dtype, approximate=approximate)


@pytest.mark.erf
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_erf_inplace(dtype):
    _check("erf", dtype)


@pytest.mark.erfinv
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_erfinv_inplace(dtype):
    _check("erfinv", dtype)


@pytest.mark.exp
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_exp_inplace(dtype):
    _check("exp", dtype)
