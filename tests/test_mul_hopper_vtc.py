# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flag_gems


@pytest.mark.mul_backward
@pytest.mark.parametrize(
    "kind,needs",
    [
        ("head", (True, True)),
        ("head", (True, False)),
        ("head", (False, True)),
        ("plane", (True, True)),
        ("plane", (True, False)),
        ("plane", (False, True)),
        ("dense", (True, True)),
        ("dense", (True, False)),
        ("dense", (False, True)),
        ("scalar", (True, False)),
        ("outer", (True, True)),
        ("outer", (True, False)),
        ("outer", (False, True)),
        ("tiled", (True, True)),
        ("tiled", (True, False)),
        ("tiled", (False, True)),
    ],
)
def test_mul_vtc_hopper(kind, needs):
    # Invoke the portable JIT bodies directly without depending on the
    # registry's model and Triton-version gate for the Hopper presets.
    from importlib import import_module

    module = import_module("flag_gems.runtime.backend._nvidia.hopper.ops.mul")

    def rand(*shape):
        return torch.randn(shape, device=flag_gems.device)

    if kind == "scalar":
        x = rand(1031)
        y = module.mul(x, -0.625)
        g = rand(*x.shape)
        a = x.cpu().double().requires_grad_()
        ref = a * (-0.625)
        torch.testing.assert_close(y.cpu(), ref.float())
        (dx,) = torch.autograd.grad(ref, a, g.cpu().double())
        torch.testing.assert_close(
            module.hopper_scalar_vjp(g, x, -0.625).cpu(), dx.float()
        )
        return
    if kind == "dense":
        x, w = rand(67, 73), rand(67, 73)
    elif kind == "outer":
        x, w = rand(257, 1), rand(1, 257)
    elif kind == "tiled":
        x, w = rand(257, 512), rand(257, 1)
    else:
        x = (
            rand(16, 1031, 64).transpose(0, 1)
            if kind == "plane"
            else rand(1031, 16, 64)
        )
        w = rand(1031, 1, 64)
    a, b = (v.cpu().double().requires_grad_() for v in (x, w))
    x.requires_grad_(needs[0])
    w.requires_grad_(needs[1])
    y = module._Heads.apply(x, w) if kind in ("head", "plane") else module.mul(x, w)
    ref = a * b
    torch.testing.assert_close(y.cpu(), ref.float())
    grad = rand(*y.shape)
    old = grad.clone()
    for g in (grad, torch.zeros_like(grad), grad):
        got = torch.autograd.grad(
            y, [v for v in (x, w) if v.requires_grad], g, retain_graph=True
        )
        gold = torch.autograd.grad(
            ref,
            [v for v, need in zip((a, b), needs) if need],
            g.cpu().double(),
            retain_graph=True,
        )
        for dx, want in zip(got, gold):
            torch.testing.assert_close(dx.cpu(), want.float(), rtol=1e-5, atol=5e-5)
    assert torch.equal(grad, old)
