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


@pytest.mark.adaptive_avg_pool2d_backward
# Covers batched, global-pooling, unbatched, and non-square adaptive windows.
@pytest.mark.parametrize(
    "shape,output_size",
    [
        ((2, 3, 7, 9), (3, 4)),
        ((1, 2, 8, 8), (1, 1)),
        ((3, 5, 6), (2, 4)),
        ((1, 2, 65, 71), (2, 3)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_adaptive_avg_pool2d_backward(shape, output_size, dtype):
    inp = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    grad_output = torch.randn(
        (*shape[:-2], *output_size), device=flag_gems.device, dtype=dtype
    )
    ref_inp = utils.to_reference(inp, True)
    ref_grad_output = utils.to_reference(grad_output, True)
    expected = torch.ops.aten._adaptive_avg_pool2d_backward(ref_grad_output, ref_inp)

    actual = flag_gems._adaptive_avg_pool2d_backward(grad_output, inp)

    utils.gems_assert_close(
        actual, expected, dtype, reduce_dim=output_size[0] * output_size[1]
    )


@pytest.mark.adaptive_avg_pool2d_backward
@pytest.mark.parametrize("size", [(3, 7), (21, 31)])
def test_adaptive_avg_pool2d_vtc_windows(size):
    x = torch.randn((2, 3, 13, 15), device=flag_gems.device)
    ref = x.cpu().double().requires_grad_()
    y = flag_gems.adaptive_avg_pool2d(x, size)
    gold = torch.nn.functional.adaptive_avg_pool2d(ref, size)
    torch.testing.assert_close(y.cpu(), gold.float())
    g = torch.randn_like(y)
    before = g.clone()
    for seed in (g, torch.zeros_like(g), g):
        dx = flag_gems._adaptive_avg_pool2d_backward(seed, x)
        (expected,) = torch.autograd.grad(
            gold, ref, seed.cpu().double(), retain_graph=True
        )
        torch.testing.assert_close(dx.cpu(), expected.float())
        assert torch.equal(g, before)
