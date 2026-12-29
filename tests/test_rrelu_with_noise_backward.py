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


@pytest.mark.rrelu_with_noise_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rrelu_with_noise_backward(shape, dtype):
    grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    noise = torch.rand(shape, dtype=dtype, device=flag_gems.device)
    lower, upper = 0.125, 1.0 / 3.0
    ref_grad = utils.to_reference(grad_output)
    ref_inp = utils.to_reference(inp)
    ref_noise = utils.to_reference(noise)
    ref_out = torch.ops.aten.rrelu_with_noise_backward(
        ref_grad, ref_inp, ref_noise, lower, upper, True, False
    )
    res_out = flag_gems.rrelu_with_noise_backward(
        grad_output, inp, noise, lower, upper, True, False
    )
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.rrelu_with_noise_backward
def test_vtc_rrelu_eval():
    x = torch.randn((37, 29), device=flag_gems.device)
    x[:, 0] = 0.0
    g = torch.randn_like(x)
    noise = torch.randn_like(x)
    saved = noise.clone()
    val = flag_gems.rrelu_with_noise(x, noise, 0.125, 0.375, False)
    r = x.cpu().double().requires_grad_()
    ref = torch.where(r > 0, r, r * 0.25)
    assert torch.equal(val.cpu(), ref.float())
    for seed in (g, torch.zeros_like(g), -g, g):
        before = seed.clone()
        actual = flag_gems.rrelu_with_noise_backward(
            seed, x, noise, 0.125, 0.375, False, False
        )
        (expected,) = torch.autograd.grad(
            ref, r, seed.cpu().double(), retain_graph=True
        )
        assert torch.equal(actual.cpu(), expected.float())
        assert torch.equal(seed, before)
        assert torch.equal(noise, saved)


@pytest.mark.rrelu_with_noise_backward
def test_vtc_rrelu_sampled():
    from flag_gems.ops.rrelu_with_noise import _rrelu_with_noise_train
    from flag_gems.ops.rrelu_with_noise_backward import _sampled

    x = torch.randn((17, 29), device=flag_gems.device).T
    x[0] = 0.0
    g = torch.randn_like(x)
    raw = torch.rand_like(x) * 0.25 + 0.125
    val, noise = _rrelu_with_noise_train(x, raw)
    saved = noise.clone()
    r = x.cpu().double().requires_grad_()
    ref = torch.where(r <= 0, r * raw.cpu().double(), r)
    torch.testing.assert_close(val.cpu(), ref.float())
    assert torch.equal(noise, torch.where(x <= 0, raw, 1.0))
    for seed in (g, torch.zeros_like(g), -g, g):
        before = seed.clone()
        actual = _sampled(seed, noise)
        (expected,) = torch.autograd.grad(
            ref, r, seed.cpu().double(), retain_graph=True
        )
        torch.testing.assert_close(actual.cpu(), expected.float())
        assert torch.equal(seed, before)
        assert torch.equal(noise, saved)


@pytest.mark.rrelu_with_noise_backward
@pytest.mark.parametrize("n", [127, 4113])
def test_vtc_rrelu_fused(n):
    x = torch.randn((n,), device=flag_gems.device)
    x[0] = 0.0
    noise = torch.empty_like(x)
    val = flag_gems.rrelu_with_noise(x, noise, 0.125, 0.375, True)
    saved = noise.clone()
    assert torch.all(noise[x > 0] == 1)
    assert torch.all((noise[x <= 0] >= 0.125) & (noise[x <= 0] <= 0.375))
    r = x.cpu().double().requires_grad_()
    ref = torch.where(r <= 0, r * noise.cpu().double(), r)
    torch.testing.assert_close(val.cpu(), ref.float())
    g = torch.randn_like(x)
    for seed in (g, torch.zeros_like(g), -g, g):
        before = seed.clone()
        actual = flag_gems.rrelu_with_noise_backward(
            seed, x, noise, 0.125, 0.375, True, False
        )
        (expected,) = torch.autograd.grad(
            ref, r, seed.cpu().double(), retain_graph=True
        )
        torch.testing.assert_close(actual.cpu(), expected.float())
        assert torch.equal(seed, before)
        assert torch.equal(noise, saved)
