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


"""Finite-quotient scalar and tensor remainders at the pre-overwrite point."""

from importlib import import_module

import pytest
import torch

import flag_gems


def _check(op, dtype):
    torch.manual_seed(74)
    orig = import_module("flag_gems.ops.fmod")
    alt = import_module("flag_gems.ops.fmod_")
    x = torch.randn(2357, device=flag_gems.device, dtype=dtype)
    x[:8] = x.new_tensor([0.625, 0.0, -0.0, -1.0, -2.0, 1.0, 3.0, -0.75])
    y = torch.randn_like(x)
    y = torch.where(y < 0.0, y - 0.5, y + 0.5)
    y[:8] = y.new_tensor([0.125, -1.0, 1.0, -1.0, 1.0, 0.25, -0.75, -0.25])
    x[8:10] = x.new_tensor([1.671875, 0.578125])
    y[8:10] = y.new_tensor([0.8359375, -0.578125])
    g = torch.randn(x.numel(), 2, dtype=dtype, device=x.device)[:, 0]
    a = x.cpu().double().requires_grad_()
    b = y.cpu().double().requires_grad_()
    scalar = op in ("fmod_ts", "fmod_inplace_scalar")
    if scalar:
        ref = torch.fmod(a, -0.75)
        inp = (a,)
    elif op == "fmod_st":
        ref = torch.fmod(a.new_tensor(1.75), b)
        inp = (b,)
    else:
        ref = torch.fmod(a, b)
        inp = (a, b)

    def check(actual, gold):
        err = (actual.cpu().double() - gold.detach()).abs()
        tol, peak = {
            torch.float32: (3.0e-6, 1.0e-5),
            torch.float64: (1.0e-11, 1.0e-10),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[dtype]
        assert err.norm() <= tol * gold.norm()
        assert err.max() <= peak * gold.abs().max()

    before = [t.clone() for t in (x, y, g)]
    if op == "fmod_ts":
        value = orig.fmod_scalar(x, -0.75)
    elif op == "fmod_st":
        value = alt.fmod(1.75, y)
    else:
        value = alt.fmod_(x.clone(), -0.75 if scalar else y)
    check(value, ref)
    for seed in (g, torch.zeros_like(g), g):
        want = torch.autograd.grad(ref, inp, seed.cpu().double(), retain_graph=True)
        if scalar:
            module = orig if op == "fmod_ts" else alt
            out, dx = module.scalar_value_vjp(seed, x, -0.75)
            check(out, ref)
            check(dx, want[0])
        elif op == "fmod_st":
            check(alt.divisor_vjp(seed, 1.75, y), want[0])
        else:
            for active in ((True, False), (False, True), (True, True)):
                got = alt.tensor_vjp(seed, x, y, active)
                for value, gold, on in zip(got, want, active, strict=True):
                    if on:
                        check(value, gold)
                    else:
                        assert value is None
        assert all(torch.equal(t, v) for t, v in zip((x, y, g), before))


@pytest.mark.fmod
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_fmod_ts(dtype):
    _check("fmod_ts", dtype)


@pytest.mark.fmod
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_fmod_inplace(dtype):
    _check("fmod_inplace", dtype)


@pytest.mark.fmod
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_fmod_st(dtype):
    _check("fmod_st", dtype)


@pytest.mark.fmod
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_fmod_inplace_scalar(dtype):
    _check("fmod_inplace_scalar", dtype)
