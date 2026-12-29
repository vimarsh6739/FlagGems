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

"""Seeded scan VJPs, including cross-partition contributions."""

from importlib import import_module

import pytest
import torch

import flag_gems


def _check(x, y, oracle, vjp):
    tensors = (x, y)
    saved = [v.clone() for v in tensors]
    a = x.cpu().double().requires_grad_()
    expected = oracle(a)
    # A nonuniform upstream gradient with partial cancellation.
    g = torch.randn_like(y)
    copied = g.clone()
    (dx,) = torch.autograd.grad(expected, a, g.cpu().double())
    torch.testing.assert_close(y.cpu().double(), expected, atol=1e-4, rtol=8e-6)
    for seed in (g, torch.zeros_like(g), g):
        actual = vjp(seed).cpu().double()
        target = dx if seed is g else torch.zeros_like(dx)
        assert (actual - target).norm() <= target.norm() * 3e-6
        assert (actual - target).abs().max() <= target.abs().max() * 1e-5
        assert torch.equal(g, copied)
        assert all(torch.equal(u, v) for u, v in zip(saved, tensors))


@pytest.mark.cumsum
@pytest.mark.parametrize("steps", [1, 3])
def test_vtc_cumsum_blocks(steps):
    torch.manual_seed(41)
    m = import_module("flag_gems.ops.cumsum")
    x = torch.randn(7, 1559, device=flag_gems.device)
    tile = 128
    chunk = tile * steps
    count = (x.size(1) + chunk - 1) // chunk
    y = x.new_empty(len(x), count)
    m.reduce_then_scan_block_sum_kernel_row[(len(x), count, 1)](
        x, y, x.size(1), steps, tile, num_warps=4
    )

    def oracle(a):
        return torch.stack([b.sum(1) for b in a.split(chunk, 1)], dim=1)

    _check(x, y, oracle, lambda g: m.block_totals_vjp(g, x, tile, steps))


@pytest.mark.cumprod
@pytest.mark.parametrize("steps", [1, 3])
def test_vtc_cumprod_blocks(steps):
    torch.manual_seed(41)
    m = import_module("flag_gems.ops.cumprod")
    x = torch.randn(7, 1559, device=flag_gems.device)
    x = x.sign()
    x[:, ::17] *= -1
    x[0, 19] = 0
    x[1, 57:59] = 0
    tile = 128
    chunk = tile * steps
    count = (x.size(1) + chunk - 1) // chunk
    y = x.new_empty(len(x), count)
    m.reduce_then_scan_block_product_kernel_row[(len(x), count, 1)](
        x, y, x.size(1), steps, tile, num_warps=4
    )

    def oracle(a):
        return torch.stack([b.prod(1) for b in a.split(chunk, 1)], dim=1)

    _check(x, y, oracle, lambda g: m.block_totals_vjp(g, x, tile, steps))


@pytest.mark.cumsum
@pytest.mark.parametrize("narrow_grid", [False, True])
def test_vtc_cumsum_rows_long(monkeypatch, narrow_grid):
    torch.manual_seed(8)
    m = import_module("flag_gems.ops.cumsum")
    x = torch.randn((2, 16517), device=flag_gems.device)
    y = torch.empty_like(x)
    if narrow_grid:
        # Exercise multiple tiles per program without a huge input.
        monkeypatch.setattr(m, "get_num_sms", lambda index: 1)
    m.reduce_then_scan_row(x, y, *x.shape, x.dtype)
    _check(x, y, lambda a: a.cumsum(1), lambda g: m.long_rows_vjp(g, x, y))


@pytest.mark.cumprod
@pytest.mark.parametrize("narrow_grid", [False, True])
def test_vtc_cumprod_rows_long(monkeypatch, narrow_grid):
    torch.manual_seed(8)
    m = import_module("flag_gems.ops.cumprod")
    x = torch.randn((2, 16517), device=flag_gems.device)
    x = x.sign()
    x.movedim(1, -1)[..., ::254] *= 0.5
    x.movedim(1, -1)[..., 127::254] *= 2
    y = torch.empty_like(x)
    if narrow_grid:
        # Exercise multiple tiles per program without a huge input.
        monkeypatch.setattr(m, "get_num_sms", lambda index: 1)
    m.reduce_then_scan_row(x, y, *x.shape, x.dtype)
    _check(x, y, lambda a: a.cumprod(1), lambda g: m.long_rows_vjp(g, x, y))


@pytest.mark.cumsum
def test_vtc_cumsum_flat_long():
    torch.manual_seed(8)
    m = import_module("flag_gems.ops.cumsum")
    x = torch.randn((5111,), device=flag_gems.device)
    y = torch.empty_like(x)
    m.scan_then_fan_col(x, y, x.numel(), x.dtype)
    _check(x, y, lambda a: a.cumsum(0), lambda g: m.flat_with_carry_vjp(g, x))


@pytest.mark.cumprod
def test_vtc_cumprod_flat_long():
    torch.manual_seed(8)
    m = import_module("flag_gems.ops.cumprod")
    x = torch.randn((5111,), device=flag_gems.device)
    x = x.sign()
    x.movedim(0, -1)[..., ::254] *= 0.5
    x.movedim(0, -1)[..., 127::254] *= 2
    x[2221] = 0
    y = torch.empty_like(x)
    m.scan_then_fan_col(x, y, x.numel(), x.dtype)
    _check(x, y, lambda a: a.cumprod(0), lambda g: m.flat_with_carry_vjp(g, x))


@pytest.mark.cumsum
def test_vtc_cumsum_axis_long():
    torch.manual_seed(8)
    m = import_module("flag_gems.ops.cumsum")
    x = torch.randn((2, 4140, 3), device=flag_gems.device)
    y = torch.empty_like(x)
    m.scan_then_fan(x, y, *x.shape, x.dtype)
    _check(x, y, lambda a: a.cumsum(1), lambda g: m.axis_with_carry_vjp(g, x, -2))


@pytest.mark.cumprod
def test_vtc_cumprod_axis_long():
    torch.manual_seed(8)
    m = import_module("flag_gems.ops.cumprod")
    x = torch.randn((2, 4140, 3), device=flag_gems.device)
    x = x.sign()
    x.movedim(1, -1)[..., ::254] *= 0.5
    x.movedim(1, -1)[..., 127::254] *= 2
    x[0, 333, 0] = 0
    x[1, 3134:3136, 1] = 0
    y = torch.empty_like(x)
    m.scan_then_fan(x, y, *x.shape, x.dtype)
    _check(x, y, lambda a: a.cumprod(1), lambda g: m.axis_with_carry_vjp(g, x, -2))
