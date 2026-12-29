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


"""The public in-place embedding bridge uses the pre-mutation point."""

import pytest
import torch

import flag_gems


@pytest.mark.embedding_renorm_backward
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 3.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_embedding_renorm(p, dtype):
    torch.manual_seed(1730)
    x = torch.randn(67, 73, dtype=dtype, device=flag_gems.device)
    x[1] = 0
    x[2] *= 0.001
    x[:, 2] = 0
    x[4] = 0
    x[4, 0] = 2
    rows = (
        torch.tensor([1, 0, 2, 3, 0, 3, 4, 5, 27, 5, 0, 66], device=x.device)
        .view(2, 6)
        .t()
    )
    g = torch.randn(73, 67, dtype=dtype, device=x.device).t()
    old = [t.clone() for t in (x, g, rows)]
    a = x.cpu().double().requires_grad_()
    sel = torch.zeros(len(x), dtype=torch.bool)
    sel[rows.cpu().flatten()] = True
    n = torch.linalg.vector_norm(a, p, dim=1)
    y = a * torch.where(sel & (n > 2), 2 / (n + 1.0e-7), 1.0)[:, None]
    w = x.clone().requires_grad_()
    val = flag_gems.embedding_renorm_(w, rows, 2.0, p)
    assert val.data_ptr() == w.data_ptr()

    def check(got, want):
        assert got.shape == want.shape and got.dtype == dtype
        delta = (got.cpu().double() - want.detach()).abs()
        tol, peak = {
            torch.float32: (3.0e-6, 1.0e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
        }[dtype]
        assert delta.norm() <= tol * want.norm()
        assert delta.max() <= peak * want.abs().max()

    check(val, y)
    for seed in (g, torch.zeros_like(g), g):
        (ref,) = torch.autograd.grad(y, a, seed.cpu().double(), retain_graph=True)
        (got,) = torch.autograd.grad(val, w, seed, retain_graph=True)
        check(got, ref)
        direct = flag_gems.embedding_renorm_backward(seed, x, rows, 2.0, p)
        check(direct, ref)
        assert all(torch.equal(r, t) for r, t in zip(old, (x, g, rows)))
