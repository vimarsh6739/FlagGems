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


"""One VJP at an in-place program's original point, with independent checks."""

from importlib import import_module

import pytest
import torch
import torch.nn.functional as F

import flag_gems


def _check(name, dtype, *params):
    torch.manual_seed(122)
    m = import_module("flag_gems.ops." + name + ("" if name == "acosh" else "_"))
    x = torch.randn(4203, device=flag_gems.device, dtype=dtype)

    x[:9] = x.new_tensor([-4.0, -3.0, -1.0, -0.0, 0.0, 0.25, 1.0, 3.0, 4.0])
    if name in ("arctanh", "atanh"):
        x = x.tanh() * 0.875
    if name == "acosh":
        x = x.abs() + 1.25
    if name == "log":
        x = x.abs() + 0.25
    if name == "log1p":
        x = x.abs() - 0.5
    if name == "logit":
        x[:6] = x.new_tensor([0.0, 0.125, 0.25, 0.75, 0.875, 1.0])
    if name == "digamma":
        x = x.abs() + 0.375
        x[:6] = x.new_tensor([-0.25, -0.75, -1.25, 0.5, 1.0, 8.0])
    if name == "i0":
        x[:6] = x.new_tensor([0.0, -0.001, -3.75, 3.75, 6.0, -6.0])
    oracle = (
        getattr(F, name)
        if name.startswith("hard") or name == "threshold"
        else getattr(torch, name)
    )

    a = x.cpu().double().requires_grad_()
    y = oracle(a, *params)
    if name == "acosh":
        # The wrapper selects the two-output definition only with gradients.
        buf = x.clone().requires_grad_().clone()
    else:
        buf = x.clone()
    z = getattr(m, name + "_")(buf, *params)
    assert z.data_ptr() == buf.data_ptr()

    def check(actual, expected):
        err = (actual.detach().cpu().double() - expected.detach()).abs()
        tol, peak = {
            torch.float32: (3.0e-6, 1.0e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
            torch.float64: (1.0e-11, 1.0e-10),
        }[dtype]
        assert err.norm() <= tol * expected.norm(), (err.norm(), expected.norm())
        assert err.max() <= peak * expected.abs().max()

    check(z, y)
    g = torch.randn(x.numel(), 2, dtype=x.dtype, device=x.device)[:, 1]
    before = x.clone()
    for seed in (g, torch.zeros_like(g), g):
        sg = seed.clone()
        dx = m.inplace_vjp(seed, x, *params)
        (ref,) = torch.autograd.grad(y, a, seed.cpu().double(), retain_graph=True)
        check(dx, ref)
        assert torch.equal(x, before)
        assert torch.equal(seed, sg)
    if name == "asinh":
        leaf = x.clone().requires_grad_()
        out = m.asinh_(leaf.clone())
        (gx,) = torch.autograd.grad(out, leaf, g)
        check(gx, ref)


@pytest.mark.arctanh
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_arctanh_inplace(dtype):
    _check("arctanh", dtype, *())


@pytest.mark.atanh
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_atanh_inplace(dtype):
    _check("atanh", dtype, *())


@pytest.mark.asinh
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_asinh_inplace(dtype):
    _check("asinh", dtype, *())


@pytest.mark.log1p
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_log1p_inplace(dtype):
    _check("log1p", dtype, *())


@pytest.mark.log
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_log_inplace(dtype):
    _check("log", dtype, *())


@pytest.mark.logit
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_logit_inplace(dtype):
    _check("logit", dtype, *(0.125,))


@pytest.mark.hardsigmoid
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_hardsigmoid_inplace(dtype):
    _check("hardsigmoid", dtype, *())


@pytest.mark.hardswish
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_hardswish_inplace(dtype):
    _check("hardswish", dtype, *())


@pytest.mark.hardtanh
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_hardtanh_inplace(dtype):
    _check("hardtanh", dtype, *(-1.0, 1.0))


@pytest.mark.threshold
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_threshold_inplace(dtype):
    _check("threshold", dtype, *(0.25, -1.25))


@pytest.mark.digamma
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_digamma_inplace(dtype):
    _check("digamma", dtype, *())


@pytest.mark.i0
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_i0_inplace(dtype):
    _check("i0", dtype, *())


@pytest.mark.floor
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_floor_inplace(dtype):
    _check("floor", dtype, *())


@pytest.mark.sgn
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_sgn_inplace(dtype):
    _check("sgn", dtype, *())


@pytest.mark.acosh
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_acosh_inplace(dtype):
    _check("acosh", dtype, *())


@pytest.mark.log
def test_vtc_log_inplace_capped_grid(monkeypatch):
    from types import SimpleNamespace

    mod = import_module("flag_gems.ops.log_")
    monkeypatch.setattr(
        mod, "get_codegen_config", lambda: SimpleNamespace(max_grid_size=(2,))
    )
    _check("log", torch.float32)
