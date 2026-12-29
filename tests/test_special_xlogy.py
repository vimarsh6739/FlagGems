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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_xlogy
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlogy(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.special.xlogy(ref_inp1, ref_inp2)
    res_out = flag_gems.special_xlogy(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.special_xlogy_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlogy_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.ops.aten.xlogy_(ref_inp1, ref_inp2)
    res_out = flag_gems.special_xlogy_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


@pytest.mark.special_xlogy
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlogy_tensor_scalar(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = 2.0
    ref_inp1 = utils.to_reference(inp1, True)
    scalar_tensor = torch.tensor(scalar, dtype=dtype, device=flag_gems.device)

    ref_out = torch.special.xlogy(ref_inp1, scalar)
    res_out = flag_gems.special_xlogy(inp1, scalar_tensor)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.special_xlogy
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlogy_scalar_tensor(shape, dtype):
    scalar = 1.0
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    scalar_tensor = torch.tensor(scalar, dtype=dtype, device=flag_gems.device)

    ref_out = torch.special.xlogy(scalar, ref_inp1)
    res_out = flag_gems.special_xlogy(scalar_tensor, inp1)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.special_xlogy
@pytest.mark.parametrize("needs", [(True, True), (True, False), (False, True)])
def test_vtc_special_xlogy(needs):
    x = torch.linspace(-1.0, 1.0, 129, device=flag_gems.device).requires_grad_(needs[0])
    y = torch.linspace(0.125, 2.0, 3, device=x.device)[:, None].requires_grad_(needs[1])
    inputs = (x, y)
    r, s = [v.detach().cpu().double().requires_grad_(v.requires_grad) for v in inputs]
    result = flag_gems.special_xlogy(x, y)
    want = torch.special.xlogy(r, s)
    torch.testing.assert_close(result.cpu(), want.float(), rtol=3e-6, atol=2e-6)
    grad = torch.cos(result.detach() * 3.0) - 0.3
    for g in (grad, torch.zeros_like(grad), -grad, grad):
        before = g.clone()
        got = torch.autograd.grad(
            result, [v for v in inputs if v.requires_grad], g, retain_graph=True
        )
        ref = torch.autograd.grad(
            want,
            [v for v in (r, s) if v.requires_grad],
            g.cpu().double(),
            retain_graph=True,
        )
        for a, b in zip(got, ref):
            torch.testing.assert_close(a.cpu(), b.float(), rtol=3e-6, atol=2e-6)
        assert torch.equal(before, g)
