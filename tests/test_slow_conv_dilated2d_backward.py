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
    return 2e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4


@pytest.mark.slow_conv_dilated2d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding, dilation",
    [
        ((1, 3, 8, 8), (3, 3), (2, 2), (1, 1), (2, 2)),
        ((1, 3, 10, 10), (3, 3), (1, 1), (1, 1), (1, 1)),
        ((1, 3, 12, 12), (3, 3), (2, 2), (2, 2), (2, 2)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_slow_conv_dilated2d_backward(
    shape, kernel_size, stride, padding, dilation, dtype
):
    saved_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        _run(shape, kernel_size, stride, padding, dilation, dtype)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved_tf32


def _run(shape, kernel_size, stride, padding, dilation, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    w = torch.randn(
        (2, 3, *kernel_size), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    out = torch.ops.aten.slow_conv_dilated2d(
        x,
        w,
        list(kernel_size),
        stride=list(stride),
        padding=list(padding),
        dilation=list(dilation),
    )

    out_grad = torch.randn_like(out)

    # native autograd reference on CPU in fp64 (the accelerator path can hit
    # a cuDNN engine selection error for this op class)
    cpu_x = x.detach().cpu().double().requires_grad_(True)
    cpu_w = w.detach().cpu().double().requires_grad_(True)
    cpu_out = torch.ops.aten.slow_conv_dilated2d(
        cpu_x,
        cpu_w,
        list(kernel_size),
        stride=list(stride),
        padding=list(padding),
        dilation=list(dilation),
    )
    cpu_grad = out_grad.cpu().double()
    ref_grads = torch.autograd.grad(cpu_out, (cpu_x, cpu_w), cpu_grad)

    gi, gw = flag_gems.slow_conv_dilated2d_backward(
        out_grad, x, w, list(kernel_size), list(stride), list(padding), list(dilation)
    )
    # per-gradient reduce_dim, matching the repo's conv-backward tolerance
    # convention: grad_input -> kH, grad_weight -> C_out
    utils.gems_assert_close(
        gi, ref_grads[0], dtype, atol=_atol(dtype), reduce_dim=kernel_size[0]
    )
    utils.gems_assert_close(gw, ref_grads[1], dtype, atol=_atol(dtype), reduce_dim=2)


@pytest.mark.slow_conv_dilated2d_backward
@pytest.mark.parametrize(
    "dtype,kernel,stride,pad",
    [
        (torch.float32, (1, 1), (1, 1), (0, 0)),
        (torch.float32, (2, 3), (1, 2), (1, 2)),
        (torch.float64, (3, 2), (2, 1), (1, 1)),
    ],
)
@pytest.mark.parametrize("unbatched", [False, True])
@pytest.mark.parametrize("active", [(0,), (1,), (2,), (0, 1), (0, 1, 2)])
def test_vtc_dilated2d(dtype, kernel, stride, pad, unbatched, active):
    device = flag_gems.device
    x = torch.randn(2, 5, 9, 11, device=device, dtype=dtype).transpose(-1, -2)
    x = x[0] if unbatched else x
    w = torch.randn(7, 5, *kernel, device=device, dtype=dtype)
    bias = None if active == (0, 1) else torch.randn(7, device=device, dtype=dtype)
    inputs = (x, w, bias)
    leaves = [inputs[i].requires_grad_() for i in active]
    points = [
        t.detach().cpu().double().requires_grad_() if t is not None else None
        for t in inputs
    ]
    dilation = (2, 1)
    y = flag_gems.slow_conv_dilated2d(x, w, kernel, bias, stride, pad, dilation)
    ref = torch.nn.functional.conv2d(
        *points, stride=stride, padding=pad, dilation=dilation
    )
    tol = 1e-11 if dtype == torch.float64 else 1.5e-5
    torch.testing.assert_close(y.cpu().double(), ref, rtol=tol, atol=tol)
    g = torch.randn_like(y)
    for seed in (g, torch.zeros_like(g), g, -g):
        old = seed.clone()
        observed = torch.autograd.grad(y, leaves, seed, retain_graph=True)
        expected = torch.autograd.grad(
            ref, [points[i] for i in active], seed.cpu().double(), retain_graph=True
        )
        for grad, r in zip(observed, expected):
            torch.testing.assert_close(grad.cpu().double(), r, atol=tol, rtol=tol)
        assert torch.equal(seed, old)
        for t, r in zip(inputs, points):
            if t is not None:
                assert torch.equal(t.cpu().double(), r)
