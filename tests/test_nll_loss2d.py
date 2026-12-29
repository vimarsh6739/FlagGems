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

# reduction: 0=none, 1=mean, 2=sum
_REDUCTION = {"none": 0, "mean": 1, "sum": 2}


@pytest.mark.nll_loss2d
@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
@pytest.mark.parametrize("weight", [True, False])
@pytest.mark.parametrize("shape", [(2, 4, 4, 8), (3, 6, 8, 8)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("ignore_index", [1, 200, -100])
def test_nll_loss2d(shape, dtype, ignore_index, reduction, weight):
    # torch.nn.functional.nll_loss on 4D input dispatches to aten.nll_loss2d_forward,
    # so call aten.nll_loss2d directly to exercise the FlagGems dispatch for this op.
    N, C, H, W = shape
    reduction_val = _REDUCTION[reduction]

    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_target = torch.randint(0, C, (N, H, W), device=flag_gems.device)
    if weight:
        res_weight = torch.randn(C, dtype=dtype, device=flag_gems.device)
    else:
        res_weight = None

    ref_inp = utils.to_reference(res_inp, True)
    ref_target = utils.to_reference(res_target)
    ref_weight = utils.to_reference(res_weight, True)

    ref_out = torch.ops.aten.nll_loss2d(
        ref_inp, ref_target, ref_weight, reduction_val, ignore_index
    )
    res_out = flag_gems.nll_loss2d(
        res_inp, res_target, res_weight, reduction_val, ignore_index
    )

    reduce_dim = 1 if reduction == "none" else res_target.numel()
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=reduce_dim)


@pytest.mark.nll_loss2d
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("weight", [True, False])
@pytest.mark.parametrize("shape", [(2, 4, 4, 8), (3, 6, 8, 8)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_nll_loss2d_backward(shape, dtype, reduction, weight):
    N, C, H, W = shape
    reduction_val = _REDUCTION[reduction]

    res_inp = torch.randn(
        shape, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    res_target = torch.randint(0, C, (N, H, W), device=flag_gems.device)
    res_weight = (
        torch.randn(C, dtype=dtype, device=flag_gems.device) if weight else None
    )

    ref_inp = utils.to_reference(res_inp.detach(), True).requires_grad_(True)
    ref_target = utils.to_reference(res_target)
    ref_weight = utils.to_reference(res_weight, True) if weight else None

    ref_out = torch.ops.aten.nll_loss2d(
        ref_inp, ref_target, ref_weight, reduction_val, -100
    )
    res_out = flag_gems.nll_loss2d(res_inp, res_target, res_weight, reduction_val, -100)

    if reduction == "none":
        grad_out = torch.randn_like(res_out)
    else:
        grad_out = None
    (res_in_grad,) = torch.autograd.grad(res_out, [res_inp], grad_out)
    (ref_in_grad,) = torch.autograd.grad(
        ref_out, [ref_inp], grad_out.to(ref_out.dtype) if reduction == "none" else None
    )

    reduce_dim = 1 if reduction == "none" else res_target.numel()
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=reduce_dim)


@pytest.mark.nll_loss2d
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("weighted", [True, False])
def test_spatial_nll_vtc(mode, weighted):
    x = torch.randn((5, 11, 13, 19), device=flag_gems.device, requires_grad=True)
    t = torch.randint(11, (5, 13, 19), device=x.device)
    t.view(-1)[::7] = -100
    w = torch.rand(11, device=x.device) + 0.25 if weighted else None
    y = flag_gems.nll_loss2d(x, t, w, mode, -100)
    a = x.detach().cpu().double().requires_grad_()
    ref = torch.nn.functional.nll_loss(
        a,
        t.cpu(),
        None if w is None else w.cpu().double(),
        reduction=("none", "mean", "sum")[mode],
    )
    torch.testing.assert_close(y.cpu(), ref.float(), rtol=1e-5, atol=1e-5)
    g = torch.randn_like(y)
    before = g.clone()
    for seed in (g, torch.zeros_like(g), g):
        (got,) = torch.autograd.grad(y, x, seed, retain_graph=True)
        (want,) = torch.autograd.grad(ref, a, seed.cpu().double(), retain_graph=True)
        torch.testing.assert_close(got.cpu(), want.float())
    assert torch.equal(g, before) and torch.equal(a, x.cpu().double())
