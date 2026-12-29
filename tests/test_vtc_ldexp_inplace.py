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


"""Check real and interleaved complex reverse at both component precisions."""

from importlib import import_module

import pytest
import torch

import flag_gems


def _check(fn, dtype, integer=False, nonreal=False):
    torch.manual_seed(37)
    m = import_module("flag_gems.ops.ldexp_")
    device = flag_gems.device
    x = torch.randn(239, dtype=dtype, device=device)
    x[::11] = 0.0
    x[1::11] = -0.0
    e = torch.randn(239, device=device, dtype=dtype if nonreal else x.real.dtype)
    if integer:
        e = torch.arange(239, dtype=torch.int32, device=device) % 9 - 4
    seed = torch.randn(239, 2, device=device, dtype=dtype)[:, 1]
    cx = x.is_complex()
    a = x.cpu().to(torch.complex128 if cx else torch.float64).requires_grad_()
    b = (
        e.cpu()
        .to(torch.complex128 if nonreal else torch.float64)
        .requires_grad_(not cx)
    )
    # For negative integer powers the mantissa derivative of the
    # continuous extension is nonzero. Cast before CPU autograd.
    y = torch.ldexp(a, b)
    before = [t.clone() for t in (x, e, seed)]
    out = x.clone()
    got = m.ldexp_(out, e)
    assert got.data_ptr() == out.data_ptr()

    def check(g, r):
        err = (g.cpu().to(r.dtype) - r.detach()).abs()
        tol, peak = {
            torch.float32: (3.0e-6, 1.0e-5),
            torch.float64: (1.0e-11, 1.0e-10),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[x.real.dtype]
        assert err.norm() <= tol * r.norm()
        assert err.max() <= peak * r.abs().max()

    check(got, y)
    reverse = getattr(m, fn)
    for g in (seed, torch.zeros_like(seed), seed):
        expected = torch.autograd.grad(
            y, (a,) if cx else (a, b), g.cpu().to(y.dtype), retain_graph=True
        )
        if cx:
            check(reverse(g, e), expected[0])
        else:
            for needs in ((True, True), (False, True), (True, False)):
                for d, w, on in zip(
                    reverse(g, x, e, needs), expected, needs, strict=True
                ):
                    if on:
                        check(d, w)
                    else:
                        assert d is None
        assert all(torch.equal(v, t) for v, t in zip(before, (x, e, seed)))


@pytest.mark.ldexp_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_ldexp_inplace(dtype):
    _check("real_vjp", dtype, integer=False)


@pytest.mark.ldexp_
@pytest.mark.parametrize("dtype", [torch.float64])
def test_vtc_ldexp_inplace_double(dtype):
    _check("double_vjp", dtype, integer=False)


@pytest.mark.ldexp_
@pytest.mark.parametrize("dtype", [torch.complex64])
def test_vtc_ldexp_inplace_complex(dtype):
    _check("complex_vjp", dtype, integer=False)
    _check("complex_vjp", dtype, nonreal=True)


@pytest.mark.ldexp_
@pytest.mark.parametrize("dtype", [torch.complex128])
def test_vtc_ldexp_inplace_complex_double(dtype):
    _check("complex_double_vjp", dtype, integer=False)
    _check("complex_double_vjp", dtype, nonreal=True)


@pytest.mark.ldexp_
@pytest.mark.parametrize("dtype", [torch.complex64])
def test_vtc_ldexp_inplace_integral_complex(dtype):
    _check("integral_complex_vjp", dtype, integer=True)


@pytest.mark.ldexp_
@pytest.mark.parametrize("dtype", [torch.complex128])
def test_vtc_ldexp_inplace_integral_complex_double(dtype):
    _check("integral_complex_double_vjp", dtype, integer=True)
