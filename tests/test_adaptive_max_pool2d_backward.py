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


@pytest.mark.adaptive_max_pool2d_backward
# Covers batched, global-pooling, unbatched, overlapping, and non-square windows.
@pytest.mark.parametrize(
    "shape,output_size",
    [
        ((2, 3, 7, 9), (3, 4)),
        ((1, 2, 8, 8), (1, 1)),
        ((3, 5, 6), (2, 4)),
        ((1, 2, 5, 7), (9, 11)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_adaptive_max_pool2d_backward(shape, output_size, dtype):
    inp = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    output, indices = torch.ops.aten.adaptive_max_pool2d(inp, output_size)
    grad_output = torch.randn_like(output)
    expected = torch.ops.aten.adaptive_max_pool2d_backward(
        utils.to_reference(grad_output, True),
        utils.to_reference(inp, True),
        utils.to_reference(indices),
    )

    actual = flag_gems.adaptive_max_pool2d_backward(grad_output, inp, indices)

    utils.gems_assert_close(
        actual, expected, dtype, reduce_dim=output_size[0] * output_size[1]
    )


@pytest.mark.adaptive_max_pool2d_backward
@pytest.mark.parametrize("shape", [(2, 3, 9, 13), (3, 9, 13)])
def test_vtc_adaptive_2d(shape):
    x = torch.rand(shape, device=flag_gems.device)
    x[..., 0, 1] = x[..., 1, 0] = float("nan")
    x[..., 4:6, 3:5] = 32.0
    point = x.detach().cpu().double().requires_grad_()
    value, index = flag_gems.adaptive_max_pool2d(x, (6, 8))
    gold, idx = torch.nn.functional.adaptive_max_pool2d(
        point, (6, 8), return_indices=True
    )
    torch.testing.assert_close(value.cpu(), gold.float(), equal_nan=True)
    assert torch.equal(index.cpu(), idx)
    seed = torch.randn_like(value)
    for g in (seed, torch.zeros_like(seed), -seed):
        dx = flag_gems.adaptive_max_pool2d_backward(g, x, index)
        (want,) = torch.autograd.grad(gold, point, g.cpu().double(), retain_graph=True)
        torch.testing.assert_close(dx.cpu(), want.float())
        assert torch.equal(index.cpu(), idx)
