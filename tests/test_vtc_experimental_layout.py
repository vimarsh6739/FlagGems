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


"""Check CUDA layout maps and their VTC transposes against CPU autograd."""

import pytest
import torch
import torch.nn.functional as F

import flag_gems


def _check(forward, oracle, reverse, *args):
    saved = [x.clone() for x in args]
    points = [x.cpu().double().requires_grad_() for x in args]
    ref = oracle(*points)
    y = forward(*args)
    dtype = args[0].dtype
    l2, peak = {
        torch.float32: (3e-6, 1e-5),
        torch.float16: (0.002, 0.005),
        torch.bfloat16: (0.008, 0.016),
    }[dtype]

    def check(got, want):
        assert got.shape == want.shape
        err = (got.cpu().double() - want.detach()).abs()
        assert err.norm() <= l2 * want.norm()
        assert err.max() <= peak * want.abs().max()

    check(y, ref)
    g = torch.randn(*y.shape, 2, dtype=y.dtype, device=y.device)[..., 1]
    before = g.clone()
    for seed in (g, torch.zeros_like(g), g):
        actual = reverse(seed, *args)
        expected = torch.autograd.grad(
            ref, points, seed.cpu().double(), retain_graph=True
        )
        for got, want in zip(actual, expected, strict=True):
            if got is not None:
                check(got, want)
    assert torch.equal(g, before)
    assert all(torch.equal(a, b) for a, b in zip(args, saved))


def _rand(dtype, *shape):
    torch.manual_seed(128)
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


@pytest.mark.im2col
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2, 9, 17, 21), (3, 4, 16, 32)])
def test_vtc_im2col(dtype, shape):
    from flag_gems.experimental_ops.im2col import im2col, primal_vjp

    x = _rand(dtype, *shape)
    params = ((3, 3), (1, 2), (1, 2), (1, 2))
    _check(
        lambda t: im2col(t, *params),
        lambda t: F.unfold(t, *params),
        lambda g, t: (primal_vjp(g, t, *params),),
        x,
    )


@pytest.mark.replication_pad2d
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_replication_pad2d(dtype):
    from flag_gems.experimental_ops.replication_pad2d import (
        primal_vjp,
        replication_pad2d,
    )

    pad = (1, 3, 2, 1)
    for shape in ((3, 11, 17), (2, 3, 11, 17)):
        x = _rand(dtype, *shape)
        _check(
            lambda t: replication_pad2d(t, pad),
            lambda t: F.pad(t, pad, "replicate"),
            lambda g, t: (primal_vjp(g, t, pad),),
            x,
        )


@pytest.mark.upsample_nearest3d
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_upsample_nearest3d(dtype):
    from flag_gems.experimental_ops.upsample_nearest3d import (
        primal_vjp,
        upsample_nearest3d,
    )

    x = _rand(dtype, 2, 3, 5, 9, 11)
    size = (11, 17, 23)
    _check(
        lambda t: upsample_nearest3d(t, size),
        lambda t: F.interpolate(t, size=size, mode="nearest"),
        lambda g, t: (primal_vjp(g, t, size),),
        x,
    )


@pytest.mark.copy_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_copy(dtype):
    from flag_gems.experimental_ops.copy_ import copy__Tensor, source_vjp

    x = _rand(dtype, 47, 93)
    target = torch.float64 if dtype == torch.float32 else torch.float32
    _check(
        lambda t: copy__Tensor(torch.empty_like(t, dtype=target), t),
        lambda t: t.clone(),
        lambda g, t: (source_vjp(g, t),),
        x,
    )


@pytest.mark.view_copy
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_unsqueeze_copy(dtype):
    from flag_gems.experimental_ops.unsqueeze_copy import primal_vjp, unsqueeze_copy

    x = _rand(dtype, 17, 21, 11).transpose(1, 2)
    _check(
        lambda t: unsqueeze_copy(t, -2),
        lambda t: t.unsqueeze(-2),
        lambda g, t: (primal_vjp(g, t, -2),),
        x,
    )


@pytest.mark.permute_copy
@pytest.mark.parametrize(
    "shape, axes",
    [((33,), (0,)), ((2, 7, 3, 5, 11, 4), (1, 4, -1, 3, 2, 0))],
)
def test_vtc_permute_uses_input_rank(shape, axes):
    from flag_gems.experimental_ops.permute import permute, primal_vjp

    _check(
        lambda t: permute(t, axes),
        lambda t: t.permute(axes),
        lambda g, t: (primal_vjp(g, t, axes),),
        _rand(torch.float32, *shape),
    )


@pytest.mark.permute_copy
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_permute(dtype):
    from flag_gems.experimental_ops.permute import permute, primal_vjp

    x = _rand(dtype, 5, 21, 11, 4).transpose(-1, -2)
    axes = (-2, 0, 3, 1)
    _check(
        lambda t: permute(t, axes),
        lambda t: t.permute(axes),
        lambda g, t: (primal_vjp(g, t, axes),),
        x,
    )


@pytest.mark.rms_norm
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_rmsnorm(dtype):
    from flag_gems.experimental_ops.rmsnorm import primal_vjp, rmsnorm

    for cols in (73, 4099):
        x = _rand(dtype, 17, cols)
        x[0].zero_()
        w = torch.randn_like(x[0])

        def backward(g, t, v):
            dx, dw = primal_vjp(g, t, v, 0.002, needs)
            assert (dx is not None, dw is not None) == needs
            return dx, dw

        for needs in ((True, True), (True, False), (False, True)):
            _check(
                lambda t, v: rmsnorm(t, v, 0.002),
                lambda t, v: F.rms_norm(t, (cols,), v, 0.002),
                backward,
                x,
                w,
            )
