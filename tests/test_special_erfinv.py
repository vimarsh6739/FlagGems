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


@pytest.mark.special_erfinv
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_erfinv(shape, dtype):
    # erfinv input must be in range (-1, 1), generate random values in that range
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.9, 0.9)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.special_erfinv(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.special_erfinv(ref_x)
    act_out = flag_gems.special_erfinv(x)
    utils.gems_assert_close(act_out, ref_out, dtype)


@pytest.mark.special_erfinv_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_erfinv_out(shape, dtype):
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.9, 0.9)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        out_ref = torch.empty_like(ref_x, dtype=torch.float32)
        ref_out = torch.ops.aten.special_erfinv.out(ref_x.float(), out=out_ref)
        out_ref = out_ref.to(dtype)
        ref_out = out_ref
    else:
        out_ref = torch.empty_like(ref_x)
        ref_out = torch.ops.aten.special_erfinv.out(ref_x, out=out_ref)
    out_act = torch.empty_like(x)
    act_out = flag_gems.special_erfinv_out(x, out_act)
    utils.gems_assert_close(act_out, ref_out, dtype)
    utils.gems_assert_close(out_act, out_ref, dtype)


@pytest.mark.special_erfinv_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_erfinv_(shape, dtype):
    # special_erfinv_ has no aten overlay, so call the flag_gems entrypoint
    # directly and compare against the out-of-place aten special_erfinv.
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.9, 0.9)
    ref_x = utils.to_reference(x.clone())
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.special_erfinv(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.special_erfinv(ref_x)

    act_x = x.clone()
    res_out = flag_gems.special_erfinv_(act_x)

    assert res_out is act_x
    utils.gems_assert_close(act_x, ref_out, dtype)


@pytest.mark.special_erfinv
@pytest.mark.parametrize("strided", [False, True])
def test_vtc_special_erfinv(strided):
    x = torch.linspace(-0.95, 0.95, 259, device=flag_gems.device).reshape(7, 37)
    if strided:
        x = x.t()
    x.requires_grad_()
    original = x.detach().clone()
    r = x.detach().cpu().double().requires_grad_()
    y = flag_gems.special_erfinv(x)
    z = torch.erfinv(r)
    torch.testing.assert_close(y.cpu(), z.float(), rtol=3e-6, atol=1e-6)
    g = torch.sin(x.detach() * 3.0) - 0.25
    for seed in (g, torch.zeros_like(g), -g, g):
        before = seed.clone()
        (got,) = torch.autograd.grad(y, x, seed, retain_graph=True)
        (want,) = torch.autograd.grad(z, r, seed.cpu().double(), retain_graph=True)
        torch.testing.assert_close(got.cpu(), want.float(), rtol=3e-6, atol=2e-6)
        assert torch.equal(seed, before)
        assert torch.equal(x, original)


@pytest.mark.special_erfinv
def test_vtc_special_erfinv_endpoints():
    x = torch.tensor(
        [-2.0, -1.0, 0.0, 1.0, 2.0, float("nan")],
        device=flag_gems.device,
        requires_grad=True,
    )
    r = x.detach().cpu().double().requires_grad_()
    y = flag_gems.special_erfinv(x)
    z = torch.erfinv(r)
    torch.testing.assert_close(y.cpu(), z.float(), equal_nan=True)
    (got,) = torch.autograd.grad(y.sum(), x)
    (want,) = torch.autograd.grad(z.sum(), r)
    torch.testing.assert_close(got.cpu(), want.float(), equal_nan=True)
