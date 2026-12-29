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


"""Partial overwrites preserve the incoming cotangent on untouched rows."""

from importlib import import_module

import pytest
import torch

import flag_gems


def _check(layout, dtype):
    m = import_module("flag_gems.ops.tril")
    torch.manual_seed(401)

    def rand(*dims):
        return torch.randn(*dims, dtype=dtype, device=flag_gems.device)

    x = rand(2, 3, 73, 129)
    if layout != "tile":
        x = x.transpose(-1, -2)
    g = rand(*x.shape, 2)[..., 1]
    old = x.clone(), g.clone()
    for d in (-3, 21, 199, -199):
        a = x.cpu().double().requires_grad_()
        ref = torch.tril(a, d)
        z = x.clone()
        if layout == "tile":
            m._launch_tril_inplace_contiguous(z, d)
        else:
            m._launch_tril_inplace_strided(z, d, flat=layout == "strided_flat")
        assert torch.equal(ref, z.cpu().double())
        for h in (g, torch.zeros_like(g), g):
            (expected,) = torch.autograd.grad(
                ref, a, h.cpu().double(), retain_graph=True
            )
            got = m.inplace_vjp(h, x, d, layout=layout)
            assert got.stride() == x.stride()
            assert torch.equal(got.cpu().double(), expected)
            assert torch.equal(x, old[0]) and torch.equal(g, old[1])


@pytest.mark.tril
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_tril_inplace_tile(dtype):
    _check("tile", dtype)


@pytest.mark.tril
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_tril_inplace_strided_tile(dtype):
    _check("strided_tile", dtype)


@pytest.mark.tril
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_tril_inplace_strided_flat(dtype):
    _check("strided_flat", dtype)
