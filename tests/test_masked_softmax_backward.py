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
    # (shape, dim): one small 2-D case exercised in quick mode.
    MASKED_SOFTMAX_BACKWARD_SHAPES = [((128, 256), 1)]
else:
    # Representative shapes covering small and reduction-heavy 2-D/3-D cases
    # along both an inner (dim=-1) and a non-inner reduction axis.
    MASKED_SOFTMAX_BACKWARD_SHAPES = [
        ((1, 8), 1),
        ((128, 256), 1),
        ((512, 512), 1),
        ((8, 16, 32), 2),
        ((32, 64, 64), 1),
    ]


def _reference_masked_softmax_backward(grad_output, output, mask, dim):
    out = torch.where(mask, torch.zeros_like(output), output)
    tmp = torch.where(mask, torch.zeros_like(out), out * grad_output)
    scale = tmp.sum(dim=dim, keepdim=True)
    grad_input = out * (grad_output - scale)
    return torch.where(mask, torch.zeros_like(grad_input), grad_input)


@pytest.mark.masked_softmax_backward
@pytest.mark.parametrize("shape_dim", MASKED_SOFTMAX_BACKWARD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_masked_softmax_backward(shape_dim, dtype):
    shape, dim = shape_dim
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    # ``mask`` marks masked-out positions; build a consistent forward output so
    # masked entries are exactly zero, matching aten's contract.
    mask = torch.rand(shape, device=flag_gems.device) < 0.3
    output = torch.ops.aten._masked_softmax(inp, mask, dim, 2)
    output = torch.where(mask, torch.zeros_like(output), output)
    grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # Reference runs in fp64 (on CPU under --ref=cpu); move every operand,
    # including the boolean mask, onto the reference device to stay consistent.
    ref_grad_output = utils.to_reference(grad_output, True)
    ref_output = utils.to_reference(output, True)
    ref_mask = utils.to_reference(mask)
    ref_grad_input = _reference_masked_softmax_backward(
        ref_grad_output, ref_output, ref_mask, dim
    )

    res_grad_input = flag_gems._masked_softmax_backward(grad_output, output, mask, dim)

    assert isinstance(res_grad_input, torch.Tensor)
    assert res_grad_input.device == grad_output.device
    assert res_grad_input.dtype == grad_output.dtype
    assert res_grad_input.shape == grad_output.shape
    utils.gems_assert_close(
        res_grad_input, ref_grad_input, dtype, reduce_dim=shape[dim]
    )


@pytest.mark.masked_softmax_backward
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kind,dim", [(2, 2), (2, -1), (1, -1), (0, -1)])
def test_masked_softmax_vtc(dtype, kind, dim):
    from flag_gems.ops._masked_softmax import _masked_softmax, masked_softmax_primal_vjp

    x = torch.randn((2, 3, 11, 17), device=flag_gems.device, dtype=dtype)
    x[0, 0] = 0.0
    if kind == 1:
        mask = torch.rand((2, 17), device=x.device) > 0.6
        mask[:, 0] = False
        full = mask[:, None, None, :].expand_as(x)
    elif kind == 0:
        mask = torch.rand((11, 17), device=x.device) > 0.6
        mask[:, 0] = False
        full = mask.expand_as(x)
    else:
        mask = torch.rand(x.shape, device=x.device) > 0.6
        mask.select(dim, 0).zero_()
        full = mask
    y = _masked_softmax(x, mask, dim, kind)
    ref = x.cpu().double().requires_grad_()
    gold = torch.softmax(ref.masked_fill(full.cpu(), -torch.inf), dim)
    torch.testing.assert_close(y.cpu(), gold.to(dtype))
    old = y.clone()
    dy = torch.randn_like(x)
    before = dy.clone()
    for g in (dy, torch.zeros_like(dy), dy):
        dx = masked_softmax_primal_vjp(g, x, mask, y, dim, kind)
        (want,) = torch.autograd.grad(gold, ref, g.cpu().double(), retain_graph=True)
        torch.testing.assert_close(dx.cpu(), want.to(dtype))
    assert torch.equal(y, old) and torch.equal(before, dy)
    all_masked = torch.ones_like(mask)
    empty_row = _masked_softmax(x, all_masked, dim, kind)
    assert torch.isnan(empty_row).all()
    zero = masked_softmax_primal_vjp(dy, x, all_masked, empty_row, dim, kind)
    assert torch.count_nonzero(zero) == 0
