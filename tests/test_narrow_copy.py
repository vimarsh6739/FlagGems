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

# Shape configurations for narrow_copy testing: 2D, 3D, and 1D tensors
NARROW_COPY_SHAPES = [(16, 32, 64), (32, 64), (64,)]


@pytest.mark.narrow_copy
@pytest.mark.parametrize("shape", NARROW_COPY_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_narrow_copy(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    # Test different dims and start positions
    for dim in range(inp.ndim):
        dim_size = inp.size(dim)
        for start in [0, dim_size // 4, dim_size // 2]:
            for length in [1, dim_size // 4, dim_size // 2]:
                if start + length <= dim_size:
                    ref_out = torch.narrow_copy(ref_inp, dim, start, length)
                    res_out = flag_gems.narrow_copy(inp, dim, start, length)
                    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.narrow_copy
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_narrow_copy_negative_start(dtype):
    # Test negative start index
    shape = (8, 16, 32)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.narrow_copy(ref_inp, 1, -8, 4)
    res_out = flag_gems.narrow_copy(inp, 1, -8, 4)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.narrow_copy
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_narrow_copy_full_slice(dtype):
    # Test when length equals the full dimension
    shape = (4, 8, 16)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.narrow_copy(ref_inp, 0, 0, 4)
    res_out = flag_gems.narrow_copy(inp, 0, 0, 4)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.narrow_copy
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_narrow_copy_1d(dtype):
    # Test 1D tensor
    inp = torch.randn(64, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.narrow_copy(ref_inp, 0, 10, 20)
    res_out = flag_gems.narrow_copy(inp, 0, 10, 20)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.narrow_copy
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_narrow_copy_linear_vjp(dtype):
    x = torch.randn((17, 57, 3), device=flag_gems.device, dtype=dtype).requires_grad_()
    ref = x.detach().cpu().double().requires_grad_()
    result = flag_gems.narrow_copy(x, 1, -17, 13)
    expected = torch.narrow_copy(ref, 1, -17, 13)
    torch.testing.assert_close(result.cpu(), expected.to(dtype), atol=0, rtol=0)
    seed = torch.randn((*result.shape, 2), device=x.device, dtype=dtype)[..., 1]
    saved = seed.clone()
    for dy in (seed, torch.zeros_like(seed), seed):
        (grad,) = torch.autograd.grad(result, x, dy, retain_graph=True)
        (gold,) = torch.autograd.grad(
            expected, ref, dy.cpu().double(), retain_graph=True
        )
        torch.testing.assert_close(grad.cpu(), gold.to(dtype), atol=0, rtol=0)
        assert torch.equal(seed, saved)
