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

import random
import time

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "Ascend nll_loss forward failures are tracked in the Ascend daily "
        "blacklist (tests/test_nll_loss_forward.py)"
    ),
)

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    NLL_LOSS_ND_SHAPES = [(2, 3, 4, 5)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    NLL_LOSS_ND_SHAPES = [(2, 32), (16, 50, 128), (4, 3, 5, 5), (2, 10, 8, 16, 16)]

random.seed(time.time() // 100)


@pytest.mark.nll_loss_nd
@pytest.mark.nll_loss_nd_forward
@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
@pytest.mark.parametrize("weight", [True, False])
@pytest.mark.parametrize("shape", NLL_LOSS_ND_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("ignore_index", [1, 200, -100])
def test_nll_loss_nd_forward(shape, dtype, ignore_index, reduction, weight):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        np.random.seed(0)
        random.seed(0)

    dim = 1
    target_shape = list(shape)
    del target_shape[dim]

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    target = torch.randint(0, shape[dim], target_shape, device=flag_gems.device)

    if weight:
        weight = torch.randn(shape[dim], dtype=dtype, device=flag_gems.device)
    else:
        weight = None

    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.nll_loss(
        ref_inp, ref_target, ref_weight, reduction=reduction, ignore_index=ignore_index
    )
    res_out, _ = flag_gems.nll_loss_nd_forward(
        inp,
        target,
        weight,
        {"none": 0, "mean": 1, "sum": 2}[reduction],
        ignore_index,
    )
    reduce_dim = 1 if reduction == "none" else target.numel()
    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=reduce_dim, equal_nan=True
    )


@pytest.mark.nll_loss_nd_backward
@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
@pytest.mark.parametrize("weight", [True, False])
@pytest.mark.parametrize("shape", NLL_LOSS_ND_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("ignore_index", [1, 200, -100])
def test_nll_loss_nd_backward(shape, dtype, ignore_index, reduction, weight):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        np.random.seed(0)
        random.seed(0)

    dim = 1
    target_shape = list(shape)
    del target_shape[dim]

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    target = torch.randint(0, shape[dim], target_shape, device=flag_gems.device)

    if weight:
        weight = torch.randn(shape[dim], dtype=dtype, device=flag_gems.device)
    else:
        weight = None

    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.nll_loss(
        ref_inp, ref_target, ref_weight, reduction=reduction, ignore_index=ignore_index
    )
    res_out, total_weight = flag_gems.nll_loss_nd_forward(
        inp,
        target,
        weight,
        {"none": 0, "mean": 1, "sum": 2}[reduction],
        ignore_index,
    )

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)

    res_in_grad = flag_gems.nll_loss_nd_backward(
        out_grad,
        inp,
        target,
        weight,
        {"none": 0, "mean": 1, "sum": 2}[reduction],
        ignore_index,
        total_weight,
    )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=shape[dim])


@pytest.mark.nll_loss_nd
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_unreduced_vtc(weighted, dtype):
    from flag_gems.ops.nll_loss_nd import nll_loss_nd_forward, nll_nd_unreduced_vjp

    shape = (5, 11, 29)
    x = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    target = torch.randint(shape[1], (shape[0], *shape[2:]), device=x.device)
    target.view(-1)[::7] = -100
    w = torch.rand(shape[1], device=x.device, dtype=dtype) if weighted else None
    y, _ = nll_loss_nd_forward(x, target, w, 0, -100)
    ref = x.cpu().double().requires_grad_()
    expected = torch.nn.functional.nll_loss(
        ref, target.cpu(), w.cpu().double() if weighted else None, reduction="none"
    )
    torch.testing.assert_close(y.cpu(), expected.to(dtype))
    grad = torch.randn((*y.shape, 2), device=x.device, dtype=dtype)[..., 0]
    before = grad.clone()
    for seed in (grad, torch.zeros_like(grad), grad):
        dx = nll_nd_unreduced_vjp(seed, x, target, w, -100)
        (want,) = torch.autograd.grad(
            expected, ref, seed.cpu().double(), retain_graph=True
        )
        torch.testing.assert_close(dx.cpu(), want.to(dtype))
    assert torch.equal(grad, before) and torch.equal(x.cpu().double(), ref)
