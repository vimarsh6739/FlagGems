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
    SAFE_SOFTMAX_SHAPES = [(2, 3)]
else:
    SAFE_SOFTMAX_SHAPES = [(2, 3), (128, 256), (512, 512)]


@pytest.mark.safe_softmax
@pytest.mark.parametrize("shape", SAFE_SOFTMAX_SHAPES)
@pytest.mark.parametrize("in_dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("dim", [-1, 0])
@pytest.mark.parametrize(
    "dtype_arg_sel", ["none", "same", torch.float32, torch.float16, torch.bfloat16]
)
def test_safe_softmax(shape, in_dtype, dim, dtype_arg_sel):
    x = torch.randn(shape, dtype=in_dtype, device=flag_gems.device)
    if dtype_arg_sel == "none":
        dtype_arg = None
    elif dtype_arg_sel == "same":
        dtype_arg = in_dtype
    else:
        dtype_arg = dtype_arg_sel

    ref_x = utils.to_reference(x)
    if dtype_arg in (torch.float16, torch.bfloat16):
        ref_x = ref_x.float()
        ref_out = torch.ops.aten._safe_softmax(ref_x, dim, dtype=torch.float32)
        ref_out = ref_out.to(dtype_arg)
    else:
        ref_out = torch.ops.aten._safe_softmax(ref_x, dim, dtype=dtype_arg)

    act_out = flag_gems._safe_softmax(x, dim, dtype=dtype_arg)
    expected_dtype = dtype_arg if dtype_arg is not None else in_dtype

    utils.gems_assert_close(act_out, ref_out, expected_dtype)


@pytest.mark.safe_softmax
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [0, -1])
def test_vtc_safe_softmax(dtype, dim):
    from flag_gems.ops._safe_softmax import _safe_softmax, safe_softmax_vjp

    _check_vtc_safe(_safe_softmax, safe_softmax_vjp, dtype, dim, 153)


def _check_vtc_safe(forward, vjp, dtype, dim, width):
    torch.manual_seed(441)
    x = torch.randn(15, width, device=flag_gems.device, dtype=dtype)
    x[0].fill_(-torch.inf)
    x[1, 1::4] = -torch.inf
    x[2, 0] = x[2, -1] = 7.0
    x[3, -1] = 1000.0
    if width > 4096:
        x[4, :4096] = -torch.inf
    x = x.transpose(-1, dim)
    g = torch.randn(*x.shape, 2, device=x.device, dtype=dtype)[..., 1]
    y = forward(x, dim)
    saved = [v.clone() for v in (x, y, g)]
    a = x.cpu().double().requires_grad_()
    target = torch.ops.aten._safe_softmax(a, dim)

    def check(got, want):
        err = (got.detach().cpu().double() - want.detach()).abs()
        l2, peak = {
            torch.float32: (3e-6, 1e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[dtype]
        assert err.norm() <= l2 * want.norm()
        assert err.max() <= peak * want.abs().max()

    check(y, target)
    for seed in (g, torch.zeros_like(g), g):
        (expected,) = torch.autograd.grad(
            target, a, seed.cpu().double(), retain_graph=True
        )
        check(vjp(seed, x, y, dim), expected)
    assert all(torch.equal(v, w) for v, w in zip((x, y, g), saved))


@pytest.mark.safe_softmax
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA specialization")
@pytest.mark.parametrize("width", [197, 4149])
@pytest.mark.parametrize("dim", [0, -1])
def test_vtc_turing_safe_softmax(width, dim):
    from flag_gems.runtime.backend._nvidia.turing.ops._safe_softmax import (
        _safe_softmax,
        safe_softmax_vjp,
    )

    _check_vtc_safe(_safe_softmax, safe_softmax_vjp, torch.float32, dim, width)
