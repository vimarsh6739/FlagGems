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


"""Seeded scatter checks on both the base and source."""

from importlib import import_module

import pytest
import torch

import flag_gems


@pytest.mark.put_
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.complex64],
)
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("layout", ["rows", "transpose", "high_rank"])
def test_vtc_put_inplace(dtype, accumulate, layout):
    m = import_module("flag_gems.ops.put_")
    torch.manual_seed(73)

    def rand(*s):
        return torch.randn(*s, device=flag_gems.device, dtype=dtype)

    if layout == "high_rank":
        x = rand(*((2,) * 10)).permute(*reversed(range(10)))
    else:
        x = rand(67, 73)
        if layout == "transpose":
            x = x.t()
    ids = torch.randperm(x.numel(), device=x.device)[:274:2]
    if accumulate:
        ids[1::2] = ids[0:136:2]
    ids[::3] -= x.numel()
    src = rand(137, 2)[:, 1]
    seed = rand(*x.shape, 2)[..., 1]
    old = [t.clone() for t in (x, ids, src, seed)]

    def cast(t):
        return t.cpu().to(torch.complex128 if dtype.is_complex else torch.float64)

    refs = [cast(t).requires_grad_() for t in (x, src)]
    y = torch.put(refs[0], ids.cpu(), refs[1], accumulate=accumulate)
    z = x.clone()
    got = m.put_(z, ids, src, accumulate=accumulate)
    assert got.data_ptr() == z.data_ptr()
    rel, peak = {
        torch.float32: (3.0e-6, 1.0e-5),
        torch.float16: (0.002, 0.005),
        torch.bfloat16: (0.008, 0.016),
        torch.float64: (1e-11, 1e-10),
        torch.complex64: (3.0e-6, 1.0e-5),
    }[dtype]
    delta = (cast(got) - y).abs()
    assert delta.norm() <= rel * y.norm() and delta.max() <= peak * y.abs().max()
    for g in (seed, torch.zeros_like(seed), seed):
        expected = torch.autograd.grad(y, refs, cast(g), retain_graph=True)
        for needs in ((True, True), (False, True), (True, False)):
            result = m.inplace_vjp(g, x, ids, src, accumulate, needs)
            for a, b, on in zip(result, expected, needs, strict=True):
                if on:
                    assert torch.equal(cast(a), b)
                else:
                    assert a is None
        assert all(torch.equal(t, u) for t, u in zip(old, (x, ids, src, seed)))
