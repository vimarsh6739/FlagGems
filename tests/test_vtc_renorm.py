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


"""Renormalization and row norms, including the L1 subgradient at zero."""

from importlib import import_module

import pytest
import torch
import triton

import flag_gems


def _check(case, dtype, p, extra_shape=None):
    torch.manual_seed(439)
    row = case == "norms"
    inplace = case in ("last", "tile")
    shape, dim = {
        "last": ((19, 137), 1),
        "tile": ((3, 23, 71), 1),
        "scale": ((3, 41, 67), 1),
        "norms": ((37, 167), 0),
    }[case]
    if extra_shape is not None:
        shape = extra_shape
    m = import_module("flag_gems.ops.renorm" + ("_" if inplace else ""))
    x = torch.randn(*shape, dtype=dtype, device=flag_gems.device)
    x.select(dim, 0).zero_()
    x.select(dim, 1).mul_(0.001)
    x[..., 3] = 0
    old = x.clone()
    a = x.cpu().double().requires_grad_()
    if row:
        ref = torch.linalg.vector_norm(a, p, dim=1)
        y = torch.empty(len(x), device=x.device, dtype=torch.float32)
        m.renorm_kernel_norms[(len(x),)](
            x, y, *shape, p, BLOCK_SIZE=min(128, triton.next_power_of_2(shape[1]))
        )
    else:
        ref = torch.renorm(a, p, dim, 2.0)
        if inplace:
            z = x.clone()
            y = m.renorm_(z, p, dim, 2.0)
            assert z.data_ptr() == y.data_ptr()
        else:
            y = m.renorm(x, p, dim, 2.0)

    def check(got, want):
        assert got.shape == want.shape and got.dtype == dtype
        err = (got.cpu().double() - want.detach()).abs()
        rel, peak = {
            torch.float32: (3.0e-6, 1.0e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[dtype]
        assert err.norm() <= rel * want.norm()
        assert err.max() <= peak * want.abs().max()

    check(y, ref)
    g = torch.randn(*y.shape, 2, dtype=y.dtype, device=y.device)[..., 1]
    saved = y.clone(), g.clone()
    for seed in (g, torch.zeros_like(g), g):
        (expected,) = torch.autograd.grad(
            ref, a, seed.cpu().double(), retain_graph=True
        )
        if row:
            dx = m.row_norms_vjp(seed, x, y, p)
        elif inplace:
            dx = m.inplace_vjp(seed, x, p, dim, 2.0)
        else:
            dx = m.renorm_backward(seed, x, p, dim, 2.0)
        check(dx, expected)
        assert (
            torch.equal(x, old)
            and torch.equal(saved[0], y)
            and torch.equal(saved[1], g)
        )


@pytest.mark.renorm_backward
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 3.5])
def test_vtc_renorm_norms(dtype, p):
    _check("norms", dtype, p)


@pytest.mark.renorm_backward
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 3.5])
def test_vtc_renorm_scale(dtype, p):
    _check("scale", dtype, p)


@pytest.mark.renorm_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 3.5])
def test_vtc_renorm_last(dtype, p):
    _check("last", dtype, p)
    if dtype == torch.float32:
        _check("last", dtype, p, (32, 512))


@pytest.mark.renorm_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 3.5])
def test_vtc_renorm_tile(dtype, p):
    _check("tile", dtype, p)
    if dtype == torch.float32:
        _check("tile", dtype, p, (4, 128, 128))
