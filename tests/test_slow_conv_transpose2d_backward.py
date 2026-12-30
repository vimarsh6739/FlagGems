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


def _atol(dtype):
    # fp16/bf16 accumulate in fp32 through the composed path while the
    # reference computes in the storage dtype, so the low-precision cases need
    # a looser absolute tolerance than the fp32 default (same convention as
    # test_slow_conv_transpose3d.py).
    return 4e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4


@pytest.mark.slow_conv_transpose2d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, output_padding, dilation",
    [
        ((1, 2, 4, 4), (2, 2), (2, 2), (1, 1), (1, 1), (1, 1)),
        ((1, 2, 5, 5), (3, 3), (1, 1), (1, 1), (0, 0), (1, 1)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_slow_conv_transpose2d_backward(
    shape, kernel_size, stride, padding, output_padding, dilation, dtype
):
    saved_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
        w = torch.randn(
            (shape[1], 3, *kernel_size),
            dtype=dtype,
            device=flag_gems.device,
            requires_grad=True,
        )

        out = torch.ops.aten.slow_conv_transpose2d(
            x,
            w,
            list(kernel_size),
            stride=list(stride),
            padding=list(padding),
            output_padding=list(output_padding),
            dilation=list(dilation),
        )
        out_grad = torch.randn_like(out)

        cpu_x = x.detach().cpu().double().requires_grad_(True)
        cpu_w = w.detach().cpu().double().requires_grad_(True)
        cpu_out = torch.ops.aten.slow_conv_transpose2d(
            cpu_x,
            cpu_w,
            list(kernel_size),
            stride=list(stride),
            padding=list(padding),
            output_padding=list(output_padding),
            dilation=list(dilation),
        )
        cpu_grad = out_grad.cpu().double()
        ref_grads = torch.autograd.grad(cpu_out, (cpu_x, cpu_w), cpu_grad)

        gi, gw = flag_gems.slow_conv_transpose2d_backward(
            out_grad,
            x,
            w,
            list(kernel_size),
            list(stride),
            list(padding),
            list(dilation),
        )
        utils.gems_assert_close(gi, ref_grads[0], dtype, atol=_atol(dtype))
        utils.gems_assert_close(gw, ref_grads[1], dtype, atol=_atol(dtype))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved_tf32


@pytest.mark.slow_conv_transpose2d_backward
@pytest.mark.parametrize(
    "dtype,ci,co",
    [
        (torch.float32, 3, 7),
        (torch.float64, 5, 3),
        (torch.float64, 8, 8),
        (torch.float32, 17, 19),
    ],
)
@pytest.mark.parametrize("active", [(0,), (1,), (2,), (0, 1), (0, 1, 2)])
def test_vtc_slow_transpose(dtype, ci, co, active):
    x = torch.randn(2, ci, 7, 6, dtype=dtype, device=flag_gems.device).transpose(-1, -2)
    w = torch.randn(ci, co, 2, 3, dtype=dtype, device=x.device).transpose(-1, -2)
    b = None if active == (0, 1) else torch.randn(co, dtype=dtype, device=x.device)
    args = (x, w, b)
    leaves = [args[i].requires_grad_() for i in active]
    points = [
        t.detach().cpu().double().requires_grad_() if t is not None else None
        for t in args
    ]
    k, st, pad, extra, dl = (3, 2), (2, 1), (1, 1), (1, 0), (1, 2)
    y = flag_gems.slow_conv_transpose2d(x, w, k, b, st, pad, extra, dl)
    ref = torch.nn.functional.conv_transpose2d(*points, st, pad, extra, 1, dl)
    tol = 2e-11 if dtype == torch.float64 else 2e-5
    torch.testing.assert_close(y.cpu().double(), ref, rtol=tol, atol=tol)
    g = torch.randn_like(y)
    for seed in (g, torch.zeros_like(g), -g, g):
        old = seed.clone()
        actual = torch.autograd.grad(y, leaves, seed, retain_graph=True)
        expect = torch.autograd.grad(
            ref, [points[i] for i in active], seed.cpu().double(), retain_graph=True
        )
        for r, e in zip(actual, expect):
            torch.testing.assert_close(r.cpu().double(), e, rtol=tol, atol=tol)
        assert torch.equal(seed, old)
        for val, point in zip(args, points):
            if val is not None:
                assert torch.equal(val.cpu().double(), point)

    if active == (0, 1):
        dx, dw = flag_gems.slow_conv_transpose2d_backward(
            g, x, w, k, st, pad, extra, dl
        )
        for r, e in zip((dx, dw), expect):
            torch.testing.assert_close(r.cpu().double(), e, rtol=tol, atol=tol)
