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
from . import conftest as cfg

if cfg.QUICK_MODE:
    # Minimal shape for quick smoke testing.
    SPECIAL_I0_SHAPES = [(2, 3)]
else:
    # Representative small/medium/large 2D shapes covering elementwise paths.
    SPECIAL_I0_SHAPES = [(2, 3), (128, 256), (512, 512)]


@pytest.mark.special_i0
@pytest.mark.parametrize("shape", SPECIAL_I0_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_i0(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.special_i0(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.special_i0(ref_x)
    act_out = flag_gems.special_i0(x)
    utils.gems_assert_close(act_out, ref_out, dtype)


@pytest.mark.special_i0_out
@pytest.mark.parametrize("shape", SPECIAL_I0_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_i0_out(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        out_ref = torch.empty_like(ref_x, dtype=torch.float32)
        ref_out = torch.ops.aten.special_i0.out(ref_x.float(), out=out_ref)
        out_ref = out_ref.to(dtype)
        ref_out = out_ref
    else:
        out_ref = torch.empty_like(ref_x)
        ref_out = torch.ops.aten.special_i0.out(ref_x, out=out_ref)
    out_act = torch.empty_like(x)
    act_out = flag_gems.special_i0_out(x, out=out_act)
    utils.gems_assert_close(act_out, ref_out, dtype)
    utils.gems_assert_close(out_act, out_ref, dtype)


@pytest.mark.special_i0
def test_vtc_special_i0_pullback():
    x = (
        torch.tensor(
            [-4.0, -3.75, -0.2, 0.0, 0.5, 1.0, 3.75, 5.0], device=flag_gems.device
        )
        .reshape(2, 4)
        .T.requires_grad_()
    )
    old = x.detach().clone()
    point = x.detach().cpu().double().requires_grad_()
    result = flag_gems.special_i0(x)
    ref = torch.special.i0(point)
    torch.testing.assert_close(result.cpu().double(), ref, rtol=4e-6, atol=3e-7)
    u = torch.linspace(-1.3, 0.85, x.numel(), device=x.device).reshape(x.shape)
    for seed in (u, torch.zeros_like(u), -u, u, x.detach()):
        before = seed.clone()
        (actual,) = torch.autograd.grad(result, x, seed, retain_graph=True)
        (expected,) = torch.autograd.grad(
            ref, point, seed.cpu().double(), retain_graph=True
        )
        torch.testing.assert_close(
            actual.cpu().double(), expected, rtol=1e-5, atol=2e-6
        )
        assert torch.equal(x, old)
        assert torch.equal(seed, before)
