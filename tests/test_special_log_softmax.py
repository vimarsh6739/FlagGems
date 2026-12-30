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


@pytest.mark.special_log_softmax
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log_softmax(dtype):
    # Test with dim=1, which is the most common case
    x = torch.randn(32, 64, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    ref_out = torch.special.log_softmax(ref_x, dim=1)
    res_out = flag_gems.special_log_softmax(x, dim=1)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_log_softmax
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log_softmax_large_n(dtype):
    # Test large N cases
    x = torch.randn(1, 8192, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    ref_out = torch.special.log_softmax(ref_x, dim=1)
    res_out = flag_gems.special_log_softmax(x, dim=1)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_log_softmax
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((5, 71), 1),
        ((3, 5, 7), 1),
        ((71,), 0),
        ((3, 0), 1),
        ((5, 1057), -1),
        ((2, 1031, 3), 1),
        ((1, 8192), 1),
        ((2, 4099, 3), 1),
    ],
)
def test_vtc_special_log_softmax(shape, dim):
    x = torch.randn(*shape, device=flag_gems.device)
    if x.ndim == 2:
        x = x.T.contiguous().T
    x.requires_grad_()
    before = x.clone()
    point = x.detach().cpu().double().requires_grad_()
    expected = torch.log_softmax(point, dim)
    y = flag_gems.special_log_softmax(x, dim)
    torch.testing.assert_close(y.cpu().double(), expected, rtol=4e-6, atol=1e-6)
    g = torch.randn_like(x)
    for seed in (g, torch.zeros_like(g), g, -g):
        old = seed.clone()
        (dx,) = torch.autograd.grad(y, x, seed, retain_graph=True)
        (ref,) = torch.autograd.grad(
            expected, point, seed.cpu().double(), retain_graph=True
        )
        torch.testing.assert_close(dx.cpu().double(), ref, atol=1e-5, rtol=1e-5)
        assert torch.equal(x, before)
        assert torch.equal(seed, old)


@pytest.mark.special_log_softmax
@pytest.mark.parametrize("seed", [3, 20])
def test_vtc_special_log_softmax_peak(seed):
    # Different column widths amplify cancellation on different inputs.
    g = torch.Generator(device=flag_gems.device).manual_seed(seed)
    opts = dict(generator=g, dtype=torch.float32, device=flag_gems.device)
    x = torch.randn(2, 4099, 3, **opts).requires_grad_()
    dy = torch.randn(2, 4099, 3, **opts)
    point = x.detach().cpu().double().requires_grad_()
    expected = torch.log_softmax(point, 1)
    (ref,) = torch.autograd.grad(expected, point, dy.cpu().double())
    y = flag_gems.special_log_softmax(x, dim=1)
    (actual,) = torch.autograd.grad(y, x, dy)
    torch.testing.assert_close(actual.cpu().double(), ref, atol=1e-5, rtol=1e-5)
