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

"""Exact knees, shared parameters, signed zeros and nonuniform seeds."""

from importlib import import_module

import pytest
import torch

import flag_gems


def sample(*shape, dtype=torch.float32):
    torch.manual_seed(123)
    x = torch.randn(*shape, device=flag_gems.device, dtype=dtype)
    x.view(-1)[:9] = x.new_tensor([-4.0, -0.5, -0.0, 0.0, 0.5, 1.0, 5.0, 6.0, 7.0])
    return x


def check(xs, y, oracle, reverse):
    points = [x.detach().cpu().double().requires_grad_() for x in xs]
    expected = oracle(*points)
    g = torch.randn_like(y)
    orig = [x.clone() for x in (*xs, y, g)]
    eps = (
        2e-3
        if xs[0].dtype == torch.float16
        else (8e-3 if xs[0].dtype == torch.bfloat16 else 3e-6)
    )

    def close(got, want):
        diff = got.cpu().double() - want.detach()
        assert diff.norm() <= want.norm() * eps
        assert diff.abs().max() <= want.abs().max() * max(1.0e-5, 2.5 * eps)

    close(y, expected)
    gold = torch.autograd.grad(expected, points, g.cpu().double())
    for seed in (g, torch.zeros_like(g), g):
        actual = reverse(seed)
        actual = actual if isinstance(actual, tuple) else (actual,)
        assert len(gold) == len(actual)
        for got, want in zip(actual, gold):
            close(got, want if seed is g else torch.zeros_like(want))
        assert all(torch.equal(a, b) for a, b in zip((*xs, y, g), orig))
    return g, gold


@pytest.mark.negative
def test_vtc_negative():
    m = import_module("flag_gems.ops.negative")
    x = sample(23, 53)
    y = m.negative(x)
    check((x,), y, torch.neg, lambda g: m.primal_vjp(g, x))


@pytest.mark.absolute
def test_vtc_absolute():
    m = import_module("flag_gems.ops.absolute")
    x = sample(23, 53)
    y = m.absolute(x)
    check((x,), y, torch.abs, lambda g: m.primal_vjp(g, x))


@pytest.mark.absolute
def test_vtc_absolute_complex():
    m = import_module("flag_gems.ops.absolute")
    x = sample(13, 97, 2)
    x[1, 3] = 0.0
    z = torch.view_as_complex(x)
    y = m.absolute(z)
    check(
        (x,),
        y,
        lambda a: torch.view_as_complex(a).abs(),
        lambda g: torch.view_as_real(m.complex_vjp(g, z, y)),
    )


@pytest.mark.relu6
def test_vtc_relu6():
    m = import_module("flag_gems.ops.relu6")
    x = sample(23, 53)
    assert m.relu6(x.new_tensor([float("nan")])).item() == 0.0
    y = m.relu6(x)
    check((x,), y, torch.nn.functional.relu6, lambda g: m.primal_vjp(g, x))


@pytest.mark.relu6_
def test_vtc_relu6_inplace():
    m = import_module("flag_gems.ops.relu6_")
    x = sample(23, 53)
    assert m.relu6_(x.new_tensor([float("nan")])).item() == 0.0
    y = m.relu6_(x.clone())
    check((x,), y, torch.nn.functional.relu6, lambda g: m.primal_vjp(g, x))


@pytest.mark.selu
def test_vtc_selu():
    m = import_module("flag_gems.ops.selu")
    x = sample(23, 53)
    x[1, :2] = x.new_tensor([-102.0, 105.0])
    assert m.selu(x.new_tensor([float("nan")])).item() == 0.0
    y = m.selu(x)
    check((x,), y, torch.nn.functional.selu, lambda g: m.primal_vjp(g, x))


@pytest.mark.selu_
def test_vtc_selu_inplace():
    m = import_module("flag_gems.ops.selu_")
    x = sample(23, 53)
    x[1, :2] = x.new_tensor([-102.0, 105.0])
    y = m.selu_(x.clone())
    check((x,), y, torch.nn.functional.selu, lambda g: m.primal_vjp(g, x))


@pytest.mark.special_expit
def test_vtc_special_expit():
    m = import_module("flag_gems.ops.special_expit")
    x = sample(23, 53)
    y = m.special_expit(x)
    check((x,), y, torch.special.expit, lambda g: m.primal_vjp(g, x, y))


@pytest.mark.native_channel_shuffle
def test_vtc_native_channel_shuffle():
    m = import_module("flag_gems.ops.native_channel_shuffle")
    x = sample(3, 15, 7, 5).transpose(-2, -1)
    y = m.native_channel_shuffle(x, 3)
    check(
        (x,), y, lambda a: torch.channel_shuffle(a, 3), lambda g: m.primal_vjp(g, x, 3)
    )


@pytest.mark.fused_dropout
def test_vtc_masked_scale():
    m = import_module("flag_gems.ops._masked_scale")
    x = sample(19, 67)
    mask = x > -0.5
    y = m._masked_scale(x, mask, 1.25)
    check(
        (x,),
        y,
        lambda a: torch.where(mask.cpu(), 1.25 * a, 0.0),
        lambda g: m.primal_vjp(g, x, mask, 1.25),
    )


@pytest.mark.exp2
def test_vtc_exp2():
    m = import_module("flag_gems.ops.exp2")
    x = sample(23, 53)
    y = m.exp2(x)
    check((x,), y, torch.exp2, lambda g: m.primal_vjp(g, x, y))


@pytest.mark.square
def test_vtc_square():
    m = import_module("flag_gems.ops.square")
    x = sample(23, 53)
    y = m.square(x)
    check((x,), y, torch.square, lambda g: m.square_vjp(g, x))


@pytest.mark.square
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_vtc_square_half(dtype):
    m = import_module("flag_gems.ops.square")
    x = sample(23, 53, dtype=dtype)
    y = m.square(x)
    check((x,), y, torch.square, lambda g: m.square_half_vjp(g, x))


@pytest.mark.clip
def test_vtc_clip():
    m = import_module("flag_gems.ops.clip")
    x = sample(23, 53)
    y = m.clip(x, -0.5, 0.5)
    check(
        (x,),
        y,
        lambda a: torch.clamp(a, -0.5, 0.5),
        lambda g: m.clip_vjp(g, x, -0.5, 0.5),
    )


@pytest.mark.clip
def test_vtc_clip_min():
    m = import_module("flag_gems.ops.clip")
    x = sample(23, 53)
    y = m.clip(x, -0.5)
    check((x,), y, lambda a: torch.clamp(a, -0.5), lambda g: m.clip_min_vjp(g, x, -0.5))


@pytest.mark.clip
def test_vtc_clip_max():
    m = import_module("flag_gems.ops.clip")
    x = sample(23, 53)
    y = m.clip(x, None, 0.5)
    check(
        (x,),
        y,
        lambda a: torch.clamp(a, None, 0.5),
        lambda g: m.clip_max_vjp(g, x, 0.5),
    )


@pytest.mark.prelu
@pytest.mark.parametrize("scalar", [False, True])
def test_vtc_prelu_channels(scalar):
    m = import_module("flag_gems.ops.prelu")
    x = sample(3, 11, 5, 7)
    w = torch.randn(1 if scalar else 11, device=x.device)
    x[0, 0, 0, :2] = x.new_tensor([-0.0, 0.0])
    w[0] = -0.25
    y = m.prelu(x, w)
    assert torch.equal(y[0, 0, 0, :2].signbit(), x[0, 0, 0, :2].signbit())
    g, gold = check(
        (x, w), y, torch.nn.functional.prelu, lambda g: m.primal_vjp(g, x, w)
    )
    for needs in ((True, False), (False, True), (False, False)):
        got = m.primal_vjp(g, x, w, needs)
        for v, expected, use in zip(got, gold, needs):
            if use:
                torch.testing.assert_close(
                    v.cpu().double(), expected, atol=2.0e-5, rtol=1.0e-5
                )
            else:
                assert v is None


@pytest.mark.special_gammainc
@pytest.mark.parametrize("capped", [False, True])
def test_vtc_special_gammainc(capped, monkeypatch):
    m = import_module("flag_gems.ops.special_gammainc")
    x = sample(17, 31).abs() + 0.375
    a = torch.rand_like(x) * 3 + 0.5
    a[0, 0:3] = a.new_tensor([2.0, 3.0, 4.0])
    x[0, 0:3] = x.new_tensor([1.0, 2.0, 3.0])
    y = m.special_gammainc(a, x)
    if capped:
        # Force a larger reverse tile to stay within the grid limit.
        from dataclasses import replace

        fn = m.special_gammainc_func
        entry = replace(fn.materialize(1), max_grid_size=(8, 1, 1))
        monkeypatch.setattr(fn, "materialize", lambda rank: entry)
    check(
        (x,),
        y,
        lambda t: torch.special.gammainc(a.cpu().double(), t),
        lambda g: m.primal_vjp(g, a, x),
    )


@pytest.mark.special_gammainc
@pytest.mark.parametrize("seed", [42, 45])
def test_vtc_special_gammainc_converged_fraction(seed):
    # A single point exposes accumulated error after convergence, which
    # the relative norm of a large batch can hide.
    gen = torch.Generator().manual_seed(seed)
    x = 0.375 + 5 * torch.randn(1, generator=gen).abs().tanh()
    a = 0.5 + 3 * torch.randn(1, generator=gen).abs().tanh()
    g = torch.randn(1, generator=gen)
    point = x.double().requires_grad_()
    y = torch.special.gammainc(a.double(), point)
    (expected,) = torch.autograd.grad(y, point, g.double())
    m = import_module("flag_gems.ops.special_gammainc")
    dx = m.primal_vjp(*(v.to(flag_gems.device) for v in (g, a, x)))
    torch.testing.assert_close(dx.cpu().double(), expected, rtol=3e-6, atol=0)


@pytest.mark.special_gammainc
def test_vtc_special_gammainc_strided_seed():
    m = import_module("flag_gems.ops.special_gammainc")
    x = (sample(23, 19).abs().tanh() * 5 + 0.375).t()
    a = (sample(23, 19).abs().tanh() * 3 + 0.5).t()
    g = sample(23, 19).t()
    g[::3] = 0
    before = x.clone(), a.clone(), g.clone()
    point = x.cpu().double().requires_grad_()
    y = torch.special.gammainc(a.cpu().double(), point)
    (expected,) = torch.autograd.grad(y, point, g.cpu().double())
    dx = m.primal_vjp(g, a, x)
    torch.testing.assert_close(dx.cpu(), expected.float(), rtol=3e-6, atol=2e-6)
    assert not torch.count_nonzero(dx[::3])
    assert not torch.count_nonzero(m.primal_vjp(torch.zeros_like(g), a, x))
    for value, original in zip((x, a, g), before):
        assert torch.equal(value, original)


@pytest.mark.special_gammaln
def test_vtc_special_gammaln():
    m = import_module("flag_gems.ops.special_gammaln")
    x = sample(17, 31).abs().tanh() * 6 + 0.375
    x[::3] = -x[::3].floor() - 0.375
    x[1, :3] = x.new_tensor([1.0, 2.0, 3.0])
    y = m.special_gammaln(x)
    check((x,), y, torch.special.gammaln, lambda g: m.primal_vjp(g, x))
