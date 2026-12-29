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


@pytest.mark.soft_margin_loss_backward
@pytest.mark.parametrize("shape", [(2, 3), (128, 256), (512, 512)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_soft_margin_loss_backward(shape, dtype, reduction):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    # Build the {-1, +1} target on CPU: the Enflame runtime's int64 -> fp16/bf16
    # conversion is broken in this image (int64 0/1 -> a constant garbage
    # value), which corrupts the target and makes even the reference produce
    # NaN/Inf. Generating the target where the cast is well defined keeps this
    # test about the operator.
    target = ((torch.randint(0, 2, shape).to(dtype) * 2) - 1).to(flag_gems.device)
    grad_output = torch.ones(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_target = utils.to_reference(target)
    ref_grad_output = utils.to_reference(grad_output)

    ref_out = torch.ops.aten.soft_margin_loss_backward(
        ref_grad_output, ref_inp, ref_target, reduction
    )
    res_out = flag_gems.soft_margin_loss_backward(grad_output, inp, target, reduction)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.soft_margin_loss_backward
@pytest.mark.parametrize("mode", ["none"])
def test_soft_margin_loss_vjp(mode):
    x = torch.randn(13, 79, device=flag_gems.device)
    target = torch.randn_like(x)
    x[0].zero_()
    target[0, 0] = 0
    reduction = ("none", "mean", "sum").index(mode)
    xr = x.cpu().double().requires_grad_()
    oracle = torch.nn.functional.soft_margin_loss(
        xr, target.cpu().double(), reduction=mode
    )
    dy = torch.randn_like(oracle, dtype=x.dtype, device=x.device)
    for seed in (dy, torch.zeros_like(dy), dy):
        gold = torch.autograd.grad(oracle, xr, seed.cpu().double(), retain_graph=True)[
            0
        ]
        got = flag_gems.soft_margin_loss_backward(seed, x, target, reduction)
        torch.testing.assert_close(got.cpu(), gold.float(), rtol=3e-6, atol=2e-7)
