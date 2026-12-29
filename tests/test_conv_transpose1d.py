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

from .accuracy_utils import gems_assert_close, to_reference
from .conftest import QUICK_MODE

# conv_transpose1d test shapes: (input_shape, weight_shape)
# input: (N, in_channels, L_in)
# weight: (in_channels, out_channels/groups, kernel_width)
if QUICK_MODE:
    SHAPE_CONV_TRANSPOSE1D = [
        ((2, 4, 8), (4, 8, 3)),
    ]
    FLOAT_DTYPES = [torch.float32]
    STRIDES = [1]
    PADDINGS = [1]
else:
    SHAPE_CONV_TRANSPOSE1D = [
        ((2, 4, 8), (4, 8, 3)),
        ((4, 8, 16), (8, 16, 3)),
        ((2, 16, 32), (16, 32, 5)),
    ]
    FLOAT_DTYPES = [torch.float32, torch.float16]
    STRIDES = [1, 2]
    PADDINGS = [0, 1]


@pytest.fixture(autouse=True)
def _full_precision_musa_convolution():
    if flag_gems.vendor_name == "mthreads":
        from torch_musa.core import mudnn

        # Compare with the CPU reference at the original FP32 accuracy.
        with mudnn.flags(allow_tf32=False):
            yield
    else:
        yield


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV_TRANSPOSE1D)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d(shape, kernel, stride, padding, dtype, monkeypatch):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = to_reference(weight, True)
    ref_out = torch.nn.functional.conv_transpose1d(
        ref_inp, ref_weight, bias=None, stride=stride, padding=padding, dilation=1
    )

    res_out = flag_gems.conv_transpose1d(
        inp, weight, bias=None, stride=stride, padding=padding, dilation=1
    )
    in_channels = kernel[0]
    out_channels = kernel[1]
    kernel_width = kernel[2]
    assert res_out.device == inp.device
    assert res_out.dtype == dtype
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_width * max(in_channels, out_channels),
    )


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV_TRANSPOSE1D)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_bias(shape, kernel, stride, padding, dtype, monkeypatch):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = to_reference(weight, True)
    out_channels = kernel[1]
    kernel_width = kernel[2]
    bias = torch.randn(out_channels, dtype=dtype, device=flag_gems.device)
    ref_bias = to_reference(bias, True)

    ref_out = torch.nn.functional.conv_transpose1d(
        ref_inp, ref_weight, bias=ref_bias, stride=stride, padding=padding, dilation=1
    )

    res_out = flag_gems.conv_transpose1d(
        inp, weight, bias=bias, stride=stride, padding=padding, dilation=1
    )
    in_channels = kernel[0]
    out_channels = kernel[1]
    assert res_out.device == inp.device
    assert res_out.dtype == dtype
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=kernel_width * max(in_channels, out_channels),
    )


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize(
    "shape, kernel, groups",
    [
        ((2, 8, 16), (8, 4, 3), 2),
        ((4, 12, 32), (12, 4, 3), 3),
    ],
)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_conv_transpose1d_groups(
    shape, kernel, groups, stride, padding, dtype, monkeypatch
):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=False)
    ref_inp = to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = to_reference(weight, True)

    ref_out = torch.nn.functional.conv_transpose1d(
        ref_inp,
        ref_weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=1,
        groups=groups,
    )

    res_out = flag_gems.conv_transpose1d(
        inp,
        weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=1,
        groups=groups,
    )
    in_channels_per_group = kernel[0] // groups
    kernel_width = kernel[2]
    assert res_out.device == inp.device
    assert res_out.dtype == dtype
    assert res_out.shape == ref_out.shape
    gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=kernel_width * in_channels_per_group
    )


@pytest.mark.conv_transpose1d
@pytest.mark.parametrize("active", [(0,), (1,), (2,), (0, 1), (0, 1, 2)])
def test_vtc_conv_transpose1d(active):
    rank = 1
    x = (
        torch.randn(2, 6, *(7, 5, 6)[:rank], device=flag_gems.device)
        .transpose(-1, -2)
        .contiguous()
        .transpose(-1, -2)
    )
    w = (
        torch.randn(6, 5, *(3, 2, 2)[:rank], device=x.device)
        .transpose(-1, -2)
        .contiguous()
        .transpose(-1, -2)
    )
    b = None if active == (0, 1) else torch.randn(20, device=x.device)[::2]
    args = (x, w, b)
    leaves = [args[i].requires_grad_() for i in active]
    points = [
        t.detach().cpu().double().requires_grad_() if t is not None else None
        for t in args
    ]
    st, pad, extra, dl = (
        (2, 1, 1)[:rank],
        (1,) * rank,
        (1, 0, 0)[:rank],
        (1, 2, 1)[:rank],
    )
    y = flag_gems.conv_transpose1d(x, w, b, st, pad, extra, 2, dl)
    ref = torch.nn.functional.conv_transpose1d(*points, st, pad, extra, 2, dl)
    torch.testing.assert_close(y.cpu().double(), ref, rtol=3e-5, atol=3e-5)
    g = torch.randn_like(y)
    for seed in (g, torch.zeros_like(g), -g, g):
        old = seed.clone()
        actual = torch.autograd.grad(y, leaves, seed, retain_graph=True)
        expect = torch.autograd.grad(
            ref, [points[i] for i in active], seed.cpu().double(), retain_graph=True
        )
        for r, e in zip(actual, expect):
            torch.testing.assert_close(r.cpu().double(), e, rtol=3e-5, atol=3e-5)
        assert torch.equal(seed, old)
        for t, point in zip(args, points):
            if t is not None:
                assert torch.equal(t.cpu().double(), point)
