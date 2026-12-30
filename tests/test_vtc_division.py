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


"""Check the generated division pullbacks against double autograd."""

from importlib import import_module

import pytest
import torch

import flag_gems


def _check(module, specialization, dtype, monkeypatch, broadcast=False):
    torch.manual_seed(17)
    m = import_module("flag_gems.ops." + module)
    # 19 out-of-place or 39 in-place reverse tiles, respectively.
    rows, cols = (65, 71) if module == "true_divide" else (67, 73)

    def rand(*shape):
        return torch.randn(*shape, device=flag_gems.device, dtype=dtype)

    x = rand(cols, rows).t() if specialization == "general" else rand(rows, cols)
    x[0, :3] = x.new_tensor([0.0, -0.0, -0.5])
    y = rand(cols, rows).t() if specialization == "generic" else rand(rows, cols)
    y = torch.where(y > 0, y + 0.75, y - 0.75)
    if broadcast:
        y = y[:1]
        if broadcast == "expanded":
            y = y.expand(rows, cols)
    if specialization == "scalar_tensor":
        y = x.new_tensor(1.25)
    elif specialization in ("ts", "scalar"):
        y = 1.25
    elif specialization == "st":
        x = 1.25
    if module != "div":
        # Force multiple waves on two programs. The last iteration of the
        # generated reverse is fully masked for one program.
        flat = module == "true_divide" and specialization == "flat"
        monkeypatch.setattr(m, "_FLAT_BLOCK" if flat else "_BLOCK", 1024)
        if flat:
            monkeypatch.setattr(m, "_FLAT_CTAS", 2)
        monkeypatch.setattr(m, "_MAX_GRID", 2)
        if module == "true_divide_":
            monkeypatch.setattr(m, "_VJP_MAX_GRID", 2)
    fn = getattr(m, specialization + "_vjp")
    args = [v for v in (x, y) if isinstance(v, torch.Tensor)]

    def launch():
        if module == "div":
            return m.true_divide(x, y)
        if module == "true_divide":
            return m.run(x, y)
        z = x.clone()
        if specialization == "generic":
            m._launch_generic(z, y, z.numel(), z.shape, z.stride(), y.shape, y.stride())
            return z
        result = m.run(z, y)
        assert result.data_ptr() == z.data_ptr()
        return z

    ref = [
        a.cpu().double().requires_grad_() if isinstance(a, torch.Tensor) else a
        for a in (x, y)
    ]
    want = torch.div(*ref)

    def check(a, b):
        assert a.shape == b.shape and a.dtype == dtype
        delta = (a.cpu().double() - b.detach()).abs()
        tol, peak = {
            torch.float32: (3.0e-6, 1.0e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
            torch.float64: (1e-11, 1e-10),
        }[dtype]
        assert delta.norm() <= tol * b.norm()
        assert delta.max() <= peak * b.abs().max()

    g = rand(rows, cols, 2)[..., 1]
    old = [t.clone() for t in (*args, g)]
    for _ in range(2):
        check(launch(), want)
    active = [t for t in ref if isinstance(t, torch.Tensor)]
    for dy in (g, torch.zeros_like(g), g):
        expected = torch.autograd.grad(
            want, active, dy.cpu().double(), retain_graph=True
        )
        for bits in range(1, 1 << len(args)):
            needs = tuple(bool(bits & (1 << i)) for i in range(len(args)))
            got = (fn(dy, x, y),) if len(args) == 1 else fn(dy, x, y, needs)
            for a, b, on in zip(got, expected, needs, strict=True):
                if on:
                    check(a, b)
                else:
                    assert a is None
        assert all(torch.equal(a, b) for a, b in zip(old, (*args, g)))


@pytest.mark.true_divide
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_true_divide_flat(dtype, monkeypatch):
    _check("true_divide", "flat", dtype, monkeypatch)


@pytest.mark.true_divide
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_true_divide_general(dtype, monkeypatch):
    _check("true_divide", "general", dtype, monkeypatch)


@pytest.mark.true_divide
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_general_broadcast(dtype, monkeypatch):
    _check("true_divide", "general", dtype, monkeypatch, True)


@pytest.mark.true_divide
def test_vtc_general_expanded(monkeypatch):
    _check("true_divide", "general", torch.float32, monkeypatch, "expanded")


@pytest.mark.true_divide_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_true_divide_iflat(dtype, monkeypatch):
    _check("true_divide_", "flat", dtype, monkeypatch)


@pytest.mark.true_divide_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_true_divide_iscalar(dtype, monkeypatch):
    _check("true_divide_", "scalar", dtype, monkeypatch)


@pytest.mark.true_divide_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_true_divide_istensor(dtype, monkeypatch):
    _check("true_divide_", "scalar_tensor", dtype, monkeypatch)


@pytest.mark.true_divide_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_true_divide_igeneric(dtype, monkeypatch):
    _check("true_divide_", "generic", dtype, monkeypatch)


@pytest.mark.true_divide_
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_igeneric_broadcast(dtype, monkeypatch):
    _check("true_divide_", "generic", dtype, monkeypatch, True)


@pytest.mark.true_divide_
def test_vtc_igeneric_expanded(monkeypatch):
    _check("true_divide_", "generic", torch.float32, monkeypatch, "expanded")


@pytest.mark.div
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_div_ts(dtype, monkeypatch):
    _check("div", "ts", dtype, monkeypatch)


@pytest.mark.div
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_div_st(dtype, monkeypatch):
    _check("div", "st", dtype, monkeypatch)


@pytest.mark.true_divide_
def test_vtc_generic_changing_strides():
    # One grid and dtype pair with different runtime strides. The
    # pre-bound CUDA launcher specializes unit strides.
    m = import_module("flag_gems.ops.true_divide_")
    x = torch.ones(67, 73, device=flag_gems.device)
    b = torch.arange(1.0, x.numel() + 1.0, device=x.device).view(73, 67).t()
    for y in (b, b[:1], b, b[:1]):
        z = x.clone()
        m._launch_generic(z, y, z.numel(), z.shape, z.stride(), y.shape, y.stride())
        torch.testing.assert_close(
            z.cpu(), (x.cpu().double() / y.cpu().double()).float()
        )
