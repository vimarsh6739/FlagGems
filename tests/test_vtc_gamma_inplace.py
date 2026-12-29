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


"""Only the argument x has a torch pullback for the incomplete gamma functions."""

from importlib import import_module

import pytest
import torch

import flag_gems


def _check(name, dtype, broadcast):
    m = import_module("flag_gems.ops." + name + "_")
    torch.manual_seed(317)

    def rand(*shape):
        return torch.rand(*shape, device=flag_gems.device, dtype=dtype)

    a = rand(19, 73) * 3 + 0.25
    x = rand(1 if broadcast else 19, 73) * 3 + 0.2
    a[0, :6] = a.new_tensor([2.0, 3.0, 1.0, 2.5, 0.5, 1.5])
    x[0, :6] = x.new_tensor([1.0, 2.0, 2.0, 3.5, 0.8, 2.5])
    seed = torch.randn(19, 73, 2, device=a.device, dtype=dtype)[..., 1]
    old = [t.clone() for t in (a, x, seed)]
    xi = x.cpu().double().requires_grad_()
    ref = getattr(torch, name)(a.cpu().double(), xi)
    z = a.clone()
    val = getattr(m, name + "_")(z, x)
    assert val.data_ptr() == z.data_ptr()

    def check(got, want):
        assert got.shape == want.shape and got.dtype == dtype
        delta = (got.cpu().double() - want.detach()).abs()
        tol, peak = {
            torch.float32: (3.0e-6, 1.0e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[dtype]
        assert delta.norm() <= tol * want.norm()
        assert delta.max() <= peak * want.abs().max()

    check(val, ref)
    for g in (seed, torch.zeros_like(seed), seed):
        (expected,) = torch.autograd.grad(ref, xi, g.cpu().double(), retain_graph=True)
        check(m.inplace_vjp(g, a, x), expected)
        assert all(torch.equal(u, v) for u, v in zip(old, (a, x, seed)))


@pytest.mark.igamma_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("broadcast", [False, True])
def test_vtc_igamma_inplace(dtype, broadcast):
    _check("igamma", dtype, broadcast)


@pytest.mark.igammac_
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("broadcast", [False, True])
def test_vtc_igammac_inplace(dtype, broadcast):
    _check("igammac", dtype, broadcast)
