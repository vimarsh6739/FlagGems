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
"""Test each generated normalization on the same state and gradient contracts."""

from importlib import import_module

import pytest
import torch

import flag_gems


@pytest.mark.parametrize(
    "module,entry,training,has_flag",
    [
        ("_batch_norm_no_update", "_batch_norm_no_update_vtc", False, False),
        (
            "_native_batch_norm_legit_no_training",
            "_native_batch_norm_legit_no_training_vtc",
            False,
            False,
        ),
        ("batch_norm", "batch_norm_vtc", True, True),
        ("batch_norm", "batch_norm_vtc", False, True),
        ("_batch_norm_impl_index", "batch_norm_impl_index_vtc", True, True),
        ("_batch_norm_impl_index", "batch_norm_impl_index_vtc", False, True),
        (
            "_native_batch_norm_legit_functional",
            "_native_batch_norm_legit_functional_vtc",
            True,
            True,
        ),
        (
            "_native_batch_norm_legit_functional",
            "_native_batch_norm_legit_functional_vtc",
            False,
            True,
        ),
        ("_batch_norm_with_update", "_batch_norm_with_update_vtc", True, False),
    ],
)
@pytest.mark.parametrize("activities", ["all", "x", "affine", "none"])
def test_vtc_batch_norm(module, entry, training, has_flag, activities):
    fn = getattr(import_module("flag_gems.ops." + module), entry)
    torch.manual_seed(863)
    device = flag_gems.device
    x = torch.randn(3, 5, 2, 17, device=device)
    if activities == "x":
        x = x.transpose(2, 3)
    w, b, rm, rv = (torch.randn(5, device=device) for _ in range(4))
    rv = rv.abs() + 0.5
    if activities == "none":
        w = b = None
    args = x, w, b
    active_mask = (
        activities != "affine",
        activities in ("all", "affine"),
        activities in ("all", "affine"),
    )
    reference = [
        v.cpu().double().requires_grad_() if v is not None else None for v in args
    ]
    before = [v.clone() for v in args if v is not None]
    active = [v.requires_grad_() for v, a in zip(args, active_mask) if a]
    mu, var = rm.cpu().double(), rv.cpu().double()
    eps = 0.0007
    z = torch.nn.functional.batch_norm(
        reference[0], mu, var, *reference[1:], training, 0.13, eps
    )
    flags = (training, 0.13, eps) if has_flag else (0.13, eps)
    y, *extra = fn(x, w, b, rm, rv, *flags)
    torch.testing.assert_close(y.cpu(), z.float(), rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(rm.cpu(), mu.float())
    torch.testing.assert_close(rv.cpu(), var.float())
    seed = torch.randn_like(y)
    state = (rm, rv, seed, *(extra[:2] if training else ()))
    saved = tuple(v.clone() for v in state)
    gold = torch.autograd.grad(
        z, [v for v, a in zip(reference, active_mask) if a], seed.cpu().double()
    )
    for g in (seed, torch.zeros_like(seed), seed):
        actual = torch.autograd.grad(y, active, g, retain_graph=True)
        for grad, want in zip(actual, gold):
            if g is seed:
                delta = grad.cpu().double() - want
                assert delta.norm() <= 3e-6 * want.norm()
                assert delta.abs().max() <= 1e-5 * want.abs().max()
            else:
                assert not torch.count_nonzero(grad)
    assert all(torch.equal(v, z0) for v, z0 in zip(state, saved))
    assert all(torch.equal(v, z0) for v, z0 in zip(args, before))
