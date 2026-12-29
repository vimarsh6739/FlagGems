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


"""Compare each alternate inverse-hyperbolic launch to double autograd."""

from importlib import import_module

import pytest
import torch

import flag_gems


def _check(name, dtype, shape=(67, 83)):
    torch.manual_seed(126)
    sine = name.startswith("arcsinh")
    over = name.endswith("inplace")
    stable = name == "arccosh_stable"
    filename = (
        ("arcsinh_" if over else "arcsinh")
        if sine
        else ("arccosh" if stable else "arccosh_")
    )
    m = import_module("flag_gems.ops." + filename)
    x = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    if sine:
        x[0, :7] = x.new_tensor([0.0, -0.0, 0.00001, -0.00001, -32.0, -4096.0, 4096.0])
    else:
        x = x.abs() + 1.25
        if stable and dtype == torch.float32:
            x[0, :4] = x.new_tensor([1.0000001192092896, 1.001, 1.0e20, 1.0e25])

    def layout(t):
        if name == "arccosh_strided":
            return torch.empty_strided(
                t.shape, (2 * t.shape[-1] + 5, 2), device=t.device, dtype=t.dtype
            ).copy_(t)
        return t.clone()

    x = layout(x)
    z = layout(x)
    if sine:
        actual = getattr(m, filename)(z)
        pullback = m.primal_vjp
    elif stable:
        actual = torch.empty_like(z)
        m.arccosh_stable_kernel[((z.numel() + 1023) // 1024,)](
            z, actual, z.numel(), BLOCK_SIZE=1024, TRITON_MATH=True
        )
        pullback = m.stable_vjp
    else:
        actual = m.arccosh_func(z, out0=z) if name.endswith("rank") else m.arccosh_(z)
        pullback = getattr(m, name.split("_")[-1] + "_vjp")
    if filename.endswith("_"):
        assert actual.data_ptr() == z.data_ptr()
    a = x.cpu().double().requires_grad_()
    ref = torch.asinh(a) if sine else torch.acosh(a)

    def check(actual, expected):
        err = (actual.cpu().double() - expected.detach()).abs()
        tol, peak = {
            torch.float32: (3.0e-6, 1.0e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[dtype]
        assert err.norm() <= tol * expected.norm()
        assert err.max() <= peak * expected.abs().max()

    check(actual, ref)
    if stable and dtype == torch.float32:
        torch.testing.assert_close(
            actual[0, :4].cpu(), ref[0, :4].float(), rtol=3.0e-6, atol=1.0e-9
        )
    g = torch.randn(*shape, 2, dtype=dtype, device=x.device)[..., 0]
    before = x.clone()
    for seed in (g, torch.zeros_like(g), g):
        sg = seed.clone()
        dx = pullback(seed, x)
        (expected,) = torch.autograd.grad(
            ref, a, seed.cpu().double(), retain_graph=True
        )
        check(dx, expected)
        assert torch.equal(x, before)
        assert torch.equal(seed, sg)


@pytest.mark.arcsinh
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_arcsinh(dtype):
    _check("arcsinh", dtype)


@pytest.mark.arcsinh_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_arcsinh_inplace(dtype):
    _check("arcsinh_inplace", dtype)


@pytest.mark.arccosh
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_arccosh_stable(dtype):
    _check("arccosh_stable", dtype)


@pytest.mark.arccosh_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_arccosh_rank(dtype):
    _check("arccosh_rank", dtype)


@pytest.mark.arccosh_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_arccosh_flat(dtype):
    _check("arccosh_flat", dtype)


@pytest.mark.arccosh_
def test_vtc_arccosh_flat_capped_grid(monkeypatch):
    m = import_module("flag_gems.ops.arccosh_")
    monkeypatch.setattr(m, "_MAX_GRID", 2)
    _check("arccosh_flat", torch.float32, (48, 256))
    _check("arccosh_flat", torch.float16, (49, 257))


@pytest.mark.arccosh_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_arccosh_strided(dtype):
    _check("arccosh_strided", dtype)


@pytest.mark.arccosh_
def test_vtc_arccosh_strided_capped_grid(monkeypatch):
    m = import_module("flag_gems.ops.arccosh_")
    monkeypatch.setattr(m, "_MAX_GRID", 2)
    _check("arccosh_strided", torch.float32, (48, 256))
    _check("arccosh_strided", torch.float16, (49, 257))
