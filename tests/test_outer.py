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
    MN_SHAPES = [
        (1, 32),
    ]
    FLOAT_DTYPES = [torch.float32]
else:
    MN_SHAPES = [
        (1, 32),
        (160, 1024),
        (5333, 497),
    ]
    FLOAT_DTYPES = utils.FLOAT_DTYPES


@pytest.mark.outer
@pytest.mark.parametrize(
    "M, N", MN_SHAPES + ([(32, 131072)] if flag_gems.vendor_name == "cambricon" else [])
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not cfg.TO_CPU,
    reason=(
        "enflame torch_gcu aten::outer returns tensors without grad_fn, so the "
        "device-side reference leg cannot be autograd.grad'ed; with a CPU "
        "reference (--ref cpu) forward and both input gradients are covered"
    ),
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_outer(M, N, dtype):
    inp1 = torch.randn(M, dtype=dtype, device=flag_gems.device, requires_grad=True)
    inp2 = torch.randn(N, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.outer(ref_inp1, ref_inp2)
    res_out = flag_gems.outer(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in1_grad, ref_in2_grad = torch.autograd.grad(
        ref_out, (ref_inp1, ref_inp2), ref_grad
    )
    res_in1_grad, res_in2_grad = torch.autograd.grad(res_out, (inp1, inp2), out_grad)
    utils.gems_assert_close(res_in1_grad, ref_in1_grad, dtype, reduce_dim=N)
    utils.gems_assert_close(res_in2_grad, ref_in2_grad, dtype, reduce_dim=M)


@pytest.mark.outer
@pytest.mark.parametrize("needs", [(True, True), (True, False), (False, True)])
def test_outer_vtc_strided(needs):
    xs = tuple(
        torch.randn((n, 2), device=flag_gems.device)[:, 1].requires_grad_(need)
        for n, need in zip((67, 73), needs)
    )
    refs = tuple(x.detach().cpu().double().requires_grad_(x.requires_grad) for x in xs)
    y = flag_gems.outer(*xs)
    value = torch.outer(*refs)
    torch.testing.assert_close(y.cpu(), value.float())
    g = torch.randn_like(y)
    before = g.clone()
    for seed in (g, torch.zeros_like(g), g):
        got = torch.autograd.grad(
            y, [x for x in xs if x.requires_grad], seed, retain_graph=True
        )
        expected = torch.autograd.grad(
            value,
            [x for x in refs if x.requires_grad],
            seed.cpu().double(),
            retain_graph=True,
        )
        for dx, ref in zip(got, expected):
            torch.testing.assert_close(dx.cpu(), ref.float(), rtol=1e-5, atol=1e-5)
    assert torch.equal(before, g)
