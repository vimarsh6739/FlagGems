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


"""Verify reverse activity and preservation of overwritten inputs."""

from importlib import import_module

import pytest
import torch

import flag_gems


def _check(name, dtype, broadcast=False):
    torch.manual_seed(123)
    m = import_module("flag_gems.ops." + name.split("_")[0] + "_")
    rows, cols = 67, 73

    def rand(*shape):
        return torch.randn(*shape, device=flag_gems.device, dtype=dtype)

    x = rand(rows, cols)
    x[0, :5] = x.new_tensor([0.0, -0.0, -0.5, 0.25, 1.0])
    out = x.clone()
    if name == "addr":
        args = x, rand(rows, 2)[:, 1], rand(cols, 2)[:, 1]
        kw = dict(alpha=0.75, beta=-0.5)
        got = m.addr_(out, *args[1:], **kw)

        def forward(a, u, v):
            return torch.addr(a, u, v, **kw)

        def pullback(g, needs):
            return m.inplace_vjp(g, *args, needs=needs, **kw)

    elif name == "hypot":
        y = rand(1 if broadcast else rows, cols)
        y[0, :5] = y.new_tensor([-0.25, 0.75, 0.5, -0.25, 0.0])
        args = x, y
        got = m.hypot_(out, y)
        forward = torch.hypot

        def pullback(g, needs):
            return m.inplace_vjp(g, *args, got, needs=needs)

    else:
        args = (x,)
        low, high = 0.125, 0.375
        train = name.endswith("train")
        seed, offset = 24547, 1772
        n = x.numel()
        if train:
            grid = ((n + 4095) // 4096,)
            m.rrelu_train_kernel[grid](out, out, n, low, high, seed, offset, BLOCK=1024)
            got = out
            # Recover the slopes at the same launch arguments. Only CPU
            # double autograd supplies the expected input cotangent.
            draw = import_module(
                "flag_gems.ops.rrelu_with_noise"
            )._rrelu_with_noise_train_kernel.fn
            slopes = torch.empty_like(x, dtype=torch.float32)
            draw[grid](
                x.float(),
                slopes,
                torch.empty_like(slopes),
                n,
                low,
                high,
                seed,
                offset,
                BLOCK=1024,
            )
            scale = slopes.cpu().double()
        else:
            scale = 0.25
            got = m._rrelu_eval_(out, low, high)

        def forward(t):
            return torch.where(t > 0, t, t * scale)

        def pullback(g, needs):
            if train:
                return (m.train_vjp(g, x, low, high, seed, offset),)
            return (m.eval_vjp(g, x, low, high),)

    assert got.data_ptr() == out.data_ptr()
    ref = tuple(t.cpu().double().requires_grad_() for t in args)
    want = forward(*ref)

    def check(a, b):
        delta = (a.cpu().double() - b.detach()).abs()
        tol, peak = {
            torch.float32: (3.0e-6, 1.0e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[dtype]
        assert delta.norm() <= tol * b.norm()
        assert delta.max() <= peak * b.abs().max()

    check(got, want)
    g = rand(rows, cols, 2)[..., 1]
    old = [t.clone() for t in (*args, got, g)]
    for dy in (g, torch.zeros_like(g), g):
        expected = torch.autograd.grad(want, ref, dy.cpu().double(), retain_graph=True)
        for bits in range(1, 1 << len(args)):
            active = tuple(bool(bits & (1 << i)) for i in range(len(args)))
            actual = pullback(dy, active)
            for value, gold, on in zip(actual, expected, active, strict=True):
                if on:
                    check(value, gold)
                else:
                    assert value is None
        assert all(torch.equal(a, b) for a, b in zip(old, (*args, got, g)))


@pytest.mark.addr_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_addr_inplace(dtype):
    _check("addr", dtype)


@pytest.mark.hypot_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_hypot_inplace(dtype):
    _check("hypot", dtype)


@pytest.mark.hypot_
def test_vtc_hypot_inplace_broadcast():
    _check("hypot", torch.float32, True)


@pytest.mark.rrelu_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_rrelu_eval_inplace(dtype):
    _check("rrelu_eval", dtype)


@pytest.mark.rrelu_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_rrelu_train_inplace(dtype):
    _check("rrelu_train", dtype)
