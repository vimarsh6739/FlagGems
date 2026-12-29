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


"""Check the experimental CUDA maps with strided independent seeds."""

from importlib import import_module

import pytest
import torch

import flag_gems


def _check(name, dtype, broadcast=False):
    torch.manual_seed(55)
    inplace = name.endswith("_inplace")
    scalar = "scalar" in name
    op = name.removesuffix("_inplace").removesuffix("_scalar")
    mod = import_module("flag_gems.experimental_ops." + op + ("_" if inplace else ""))
    x = torch.randn(37, 73, dtype=dtype, device=flag_gems.device)
    x[:, ::11] = 0.0
    y = torch.randn_like(x)
    if op == "logaddexp2":
        y[::3] = x[::3]
        fn = mod.logaddexp2
        target = torch.logaddexp2
        vjp = mod.primal_vjp
    if op == "multiply":
        y = -0.625 if scalar else y
        fn = mod.multiply_Scalar if scalar else mod.multiply_Tensor
        target = torch.mul
        vjp = mod.scalar_vjp if scalar else mod.tensor_vjp
    if op == "xlogy":
        y = 1.75 if scalar else y.abs() + 0.5
        target = torch.xlogy
        if inplace:
            fn = mod.xlogy__Scalar_Other if scalar else mod.xlogy__Tensor
            vjp = mod.scalar_vjp if scalar else mod.tensor_vjp
        else:
            fn = mod.xlogy_Tensor
            vjp = mod.primal_vjp
    if op == "special_xlog1py":
        y = y.abs() - 0.5
        fn = mod.special_xlog1py
        target = torch.special.xlog1py
        vjp = mod.primal_vjp
    if broadcast:
        x = x[:, :1].contiguous()
        x[1:] = torch.randn_like(x[1:])
        y = y[:1, :].contiguous()
    g = torch.randn(73, 37, dtype=dtype, device=x.device).T
    inp = (x,) if scalar else (x, y)
    a = x.cpu().double().requires_grad_()
    b = y if scalar else y.cpu().double().requires_grad_()
    ref = target(a, b)
    before = [t.clone() for t in (*inp, g)]

    def check(got, want):
        err = (got.cpu().double() - want.detach()).abs()
        l2, peak = {
            torch.float32: (3e-6, 1e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[dtype]
        assert err.norm() <= l2 * want.norm()
        assert err.max() <= peak * want.abs().max()

    check(fn(x.clone() if inplace else x, y), ref)
    for seed in (g, torch.zeros_like(g), g):
        expected = torch.autograd.grad(
            ref, (a,) if scalar else (a, b), seed.cpu().double(), retain_graph=True
        )
        if scalar:
            check(vjp(seed, x, y), expected[0])
        else:
            for mask in ((True, True), (True, False), (False, True)):
                grads = vjp(seed, x, y, mask)
                for on, got, want in zip(mask, grads, expected):
                    if on:
                        check(got, want)
                    else:
                        assert got is None
    assert all(torch.equal(t, before[i]) for i, t in enumerate((*inp, g)))


@pytest.mark.multiply
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_multiply(dtype):
    _check("multiply", dtype)


@pytest.mark.multiply
def test_vtc_multiply_broadcast():
    _check("multiply", torch.float32, broadcast=True)


@pytest.mark.multiply
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_multiply_scalar(dtype):
    _check("multiply_scalar", dtype)


@pytest.mark.logaddexp2
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_logaddexp2(dtype):
    _check("logaddexp2", dtype)


@pytest.mark.logaddexp2
def test_vtc_logaddexp2_broadcast():
    _check("logaddexp2", torch.float32, broadcast=True)


@pytest.mark.xlogy
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_xlogy(dtype):
    _check("xlogy", dtype)


@pytest.mark.xlogy
def test_vtc_xlogy_broadcast():
    _check("xlogy", torch.float32, broadcast=True)


@pytest.mark.xlogy
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_xlogy_inplace(dtype):
    _check("xlogy_inplace", dtype)


@pytest.mark.xlogy
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_xlogy_scalar_inplace(dtype):
    _check("xlogy_scalar_inplace", dtype)


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_special_xlog1py(dtype):
    _check("special_xlog1py", dtype)


@pytest.mark.special_xlog1py
def test_vtc_special_xlog1py_broadcast():
    _check("special_xlog1py", torch.float32, broadcast=True)
