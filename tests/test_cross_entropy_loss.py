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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    SMOOTH_IGNORE_SHAPE = [(0.1, 1, utils.REDUCTION_SHAPES[0])]
    CROSS_ENTROPY_LOSS_REDUCTION = ["mean"]
    SMOOTH_SHAPE = [(0.1, utils.REDUCTION_SHAPES[0])]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    SMOOTH_IGNORE_SHAPE = list(zip([0, 0.1, 1], [1, 200, -100], utils.REDUCTION_SHAPES))
    CROSS_ENTROPY_LOSS_REDUCTION = ["mean", "none", "sum"]
    SMOOTH_SHAPE = list(zip([1, 0.1, 0], utils.REDUCTION_SHAPES))

random.seed(time.time() // 100)


@pytest.mark.cross_entropy_loss
@pytest.mark.parametrize("label_smoothing, ignore_index, shape", SMOOTH_IGNORE_SHAPE)
@pytest.mark.parametrize("reduction", CROSS_ENTROPY_LOSS_REDUCTION)
@pytest.mark.parametrize("weight", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_cross_entropy_loss_indices(
    shape, dtype, weight, ignore_index, reduction, label_smoothing
):
    dim = 1
    up_limit = shape[dim] - 1
    target_shape = list(shape)
    del target_shape[dim]

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    target = torch.randint(0, up_limit, target_shape, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target)

    if weight:
        wgt = torch.randn(shape[dim], dtype=dtype, device=flag_gems.device)
        ref_wgt = utils.to_reference(wgt, True)
    else:
        wgt = None
        ref_wgt = None

    ref_out = torch.nn.functional.cross_entropy(
        ref_inp,
        ref_target,
        weight=ref_wgt,
        ignore_index=ignore_index,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )

    res_out = flag_gems.cross_entropy_loss(
        inp,
        target,
        weight=wgt,
        ignore_index=ignore_index,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)
    (res_in_grad,) = torch.autograd.grad(res_out, inp, out_grad)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=shape[dim])


@pytest.mark.cross_entropy_loss
@pytest.mark.parametrize("label_smoothing, shape", SMOOTH_SHAPE)
@pytest.mark.parametrize("reduction", CROSS_ENTROPY_LOSS_REDUCTION)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_cross_entropy_loss_probabilities(shape, dtype, reduction, label_smoothing):
    dim = 1
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    target = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(shape[dim], dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target, True)
    ref_weight = utils.to_reference(weight, True)
    ref_out = torch.nn.functional.cross_entropy(
        ref_inp,
        ref_target,
        weight=ref_weight,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )
    res_out = flag_gems.cross_entropy_loss(
        inp, target, weight=weight, reduction=reduction, label_smoothing=label_smoothing
    )

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)
    (res_in_grad,) = torch.autograd.grad(res_out, inp, out_grad)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=shape[dim])


@pytest.mark.cross_entropy_loss
@pytest.mark.parametrize(
    "kind,reduction",
    [
        ("probability", "none"),
        ("indices", "none"),
        ("indices_smooth", "none"),
        ("probability", "mean"),
        ("indices", "mean"),
        ("indices_smooth", "sum"),
    ],
)
@pytest.mark.parametrize(
    "weighted,classes,depth", [(False, 37, 11), (True, 37, 11), (True, 1024, 32)]
)
def test_cross_entropy_vtc(kind, reduction, weighted, classes, depth):
    x = torch.randn((3, classes, depth), device=flag_gems.device, requires_grad=True)
    weight = torch.rand(classes, device=x.device) + 0.25 if weighted else None
    if kind == "probability":
        target = torch.randn_like(x).softmax(1)
    else:
        target = torch.randint(classes, (3, depth), device=x.device)
        target[0, 0] = -100
    opts = dict(
        reduction=reduction,
        ignore_index=-100,
        label_smoothing=0.0 if kind == "indices" else 0.25,
    )
    value = flag_gems.cross_entropy_loss(x, target, weight, **opts)
    ref = x.detach().cpu().double().requires_grad_()
    tgt = target.detach().cpu()
    if tgt.is_floating_point():
        tgt = tgt.double()
    expected = torch.nn.functional.cross_entropy(
        ref, tgt, None if weight is None else weight.cpu().double(), **opts
    )
    torch.testing.assert_close(value.cpu(), expected.float())
    grad = torch.randn_like(value)
    before = grad.clone()
    for g in (grad, torch.zeros_like(grad), grad):
        (got,) = torch.autograd.grad(value, x, g, retain_graph=True)
        (want,) = torch.autograd.grad(
            expected, ref, g.cpu().double(), retain_graph=True
        )
        torch.testing.assert_close(got.cpu(), want.float())
    assert torch.equal(grad, before) and torch.equal(x.cpu().double(), ref)
