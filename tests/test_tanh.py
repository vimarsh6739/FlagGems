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


@pytest.mark.tanh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tanh(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.tanh(ref_inp)
    res_out = flag_gems.tanh(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.tanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tanh_(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp.clone(), True)

    ref_out = torch.tanh_(ref_inp)
    res_out = flag_gems.tanh_(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.tanh_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tanh_backward(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    # The reference runs at native precision: tanh's backward is bounded, but
    # an fp64-upcast reference rounds 1 - out^2 differently than the fp16/bf16
    # chain, drifting up to several percent from ATen's own fp16 CUDA result.
    ref_inp = inp.detach().cpu().requires_grad_()

    ref_out = torch.tanh(ref_inp)
    res_out = flag_gems.tanh(inp)
    torch.testing.assert_close(res_out.cpu(), ref_out)

    out_grad = torch.randn_like(res_out)
    ref_grad = out_grad.cpu()

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.tanh_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tanh_backward_non_contiguous(shape, dtype):
    # Non-contiguous (transposed) inputs must produce the same gradients as
    # their contiguous counterparts.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    inp = inp.transpose(0, -1)
    ref_inp = inp.detach().cpu().requires_grad_()

    ref_out = torch.tanh(ref_inp)
    res_out = flag_gems.tanh(inp)
    torch.testing.assert_close(res_out.cpu(), ref_out)

    out_grad = torch.randn_like(res_out)
    ref_grad = out_grad.cpu()

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.tanh_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tanh_backward_standalone_op(dtype):
    # The standalone tanh_backward(grad_output, output) kernel: compare directly
    # against the ATen op.
    res_out = torch.randn((5, 7), dtype=dtype, device=flag_gems.device)
    res_grad = torch.randn_like(res_out)

    ref_out = utils.to_reference(res_out, True)
    ref_grad = utils.to_reference(res_grad, True)

    ref_in_grad = torch.ops.aten.tanh_backward(ref_grad, ref_out)
    res_in_grad = flag_gems.tanh_backward(res_grad, res_out)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.tanh
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_tanh_primal_vjp(dtype):
    from flag_gems.ops.tanh import tanh_primal_vjp

    x = (torch.randn(23, 59, device=flag_gems.device)).to(dtype)
    seed = torch.randn(59, 23, device=x.device, dtype=dtype).T
    result = flag_gems.tanh(x)
    saved = [t.clone() for t in (x, result, seed)]
    ref_x = x.detach().cpu().double().requires_grad_()
    ref = torch.tanh(ref_x)
    for dy in (seed, torch.zeros_like(seed), seed):
        (dx,) = torch.autograd.grad(ref, ref_x, dy.cpu().double(), retain_graph=True)
        got = tanh_primal_vjp(dy, x, result)
        torch.testing.assert_close(got.cpu(), dx.to(dtype))
    for t, before in zip((x, result, seed), saved):
        torch.testing.assert_close(t, before, rtol=0, atol=0)
