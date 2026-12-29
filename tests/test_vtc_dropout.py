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


"""Reverse training kernels without consuming fresh randomness or mutating masks."""

import math
from importlib import import_module

import pytest
import torch

import flag_gems


def _check(name, dtype):
    torch.manual_seed(72)
    feature = name.startswith("feature")
    fused = name.startswith("_fused")
    alpha = "alpha" in name
    over = name.endswith("_")
    p = 0.375
    keep_p = 1.0 - p
    seed = 378923
    offset = 1244
    m = import_module("flag_gems.ops." + name.removesuffix("_1d"))
    basic = import_module("flag_gems.ops.dropout")
    shape = (7, 11, 53) if feature else (4113,)
    x = torch.randn(*shape, device=flag_gems.device, dtype=dtype)
    x.flatten()[::19] = 0.0
    g = torch.randn(*shape, 2, dtype=dtype, device=x.device)[..., 1]
    n = x.numel()
    alpha_abs = 1.7580993408473766
    scale = (
        1.0 / math.sqrt((1.0 - p) * (1.0 + p * alpha_abs**2)) if alpha else 1.0 / keep_p
    )
    before = x.clone(), g.clone()
    out = torch.empty_like(x)
    if fused:
        mask = torch.empty_like(x, dtype=torch.uint8)
        one_dim = name.endswith("_1d")
        fn = m._fused_dropout_kernel_1d if one_dim else m._fused_dropout_kernel
        fn[((n + 1023) // 1024,)](
            x,
            out,
            mask,
            n,
            seed,
            offset,
            keep_p,
            (),
            (),
            (),
            True,
            BLOCK=256,
            enable_fp_fusion=False,
        )
        backward = m.saved_mask_vjp_1d if one_dim else m.saved_mask_vjp

        def vjp(dy):
            return backward(dy, x, mask, keep_p, seed, offset)

    elif feature and alpha:
        mask = torch.rand(*shape[:2], device=x.device) > 0.375
        block = 1024
        grid = ((n + block - 1) // block,)
        args = (shape[-1], scale, alpha_abs * scale * p, alpha_abs * scale * (p - 1.0))
        if over:
            out = x.clone()
            m.feature_alpha_dropout_inplace_apply_kernel[grid](
                out, mask, n, *args, BLOCK_SIZE=block
            )
        else:
            m.feature_alpha_dropout_apply_kernel[grid](
                x, mask, out, n, shape[1], *args, BLOCK_SIZE=block
            )

        def vjp(dy):
            return m.apply_vjp(dy, x, mask, p)

    elif feature:
        idx = torch.arange(shape[0] * shape[1], dtype=torch.long)
        h = ((idx ^ seed) * 0x21F0AAAD) & 0xFFFFFFFF
        h = ((h ^ (h >> 16)) * 0x735A2D97) & 0xFFFFFFFF
        threshold = int(p * (1 << 24)) + 1
        mask = ((h >> 8) >= threshold).reshape(*shape[:2]).to(x.device)
        m.feature_dropout_kernel[(1,)](
            x,
            out,
            n,
            seed,
            threshold,
            scale,
            SPATIAL=shape[-1],
            ROW_SHIFT=-1,
            BLOCK=m._BLOCK,
            EXACT=False,
            MODE=0,
            num_warps=1,
        )

        def vjp(dy):
            return m.replay_vjp(dy, x, p, seed)

    else:
        mask = torch.empty_like(x, dtype=torch.bool)
        grid = lambda meta: ((n + meta["BLOCK"] * 4 - 1) // (meta["BLOCK"] * 4),)
        basic.dropout_forward_kernel[grid](x, out, mask, n, p, seed, offset)
        if name == "dropout":

            def vjp(dy):
                return basic.dropout_backward(dy, mask, scale)

        else:
            if over:
                out = x.clone()
            if name == "dropout_":
                m.dropout_inplace_kernel[grid](out, n, p, seed, offset)
            elif over:
                m._alpha_dropout_inplace_kernel[grid](
                    out, n, p, *m._alpha_dropout_affine(p), seed, offset
                )
            else:
                m.alpha_dropout_forward_kernel[grid](
                    x, out, n, p, *m._alpha_dropout_affine(p), seed, offset
                )

            def vjp(dy):
                return m.replay_vjp(dy, x, p, seed, offset)

    keep = mask.cpu().bool()
    if feature:
        keep = keep.unsqueeze(-1)
    a = x.cpu().double().requires_grad_()
    target = torch.where(keep, a * scale, 0.0)
    if alpha:
        target = scale * torch.where(keep, a, -alpha_abs) + alpha_abs * scale * p
    saved = mask.clone()
    state = torch.cuda.get_rng_state(x.device)

    def check(actual, want):
        e = (actual.cpu().double() - want.detach()).abs()
        l2, peak = {
            torch.float32: (3e-6, 1e-5),
            torch.float16: (0.002, 0.005),
            torch.bfloat16: (0.008, 0.016),
            torch.float64: (1e-11, 1e-10),
        }[dtype]
        assert e.norm() <= l2 * want.norm()
        assert e.max() <= peak * want.abs().max()

    check(out, target)
    for dy in (g, torch.zeros_like(g), g):
        (want,) = torch.autograd.grad(target, a, dy.cpu().double(), retain_graph=True)
        check(vjp(dy), want)
        if name == "_fused_dropout":
            check(flag_gems.fused_dropout_backward(dy, mask, keep_p), want)
    assert torch.equal(mask, saved)
    assert torch.equal(x, before[0]) and torch.equal(g, before[1])
    assert torch.equal(torch.cuda.get_rng_state(x.device), state)


@pytest.mark.dropout
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_dropout(dtype):
    _check("dropout", dtype)


@pytest.mark.fused_dropout
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_fused_dropout(dtype):
    _check("_fused_dropout", dtype)


@pytest.mark.fused_dropout
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_vtc_fused_dropout_1d(dtype):
    _check("_fused_dropout_1d", dtype)


@pytest.mark.dropout
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_dropout_inplace(dtype):
    _check("dropout_", dtype)


@pytest.mark.alpha_dropout
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_alpha_dropout(dtype):
    _check("alpha_dropout", dtype)


@pytest.mark.alpha_dropout
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_alpha_dropout_inplace(dtype):
    _check("alpha_dropout_", dtype)


@pytest.mark.feature_alpha_dropout
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_feature_alpha_dropout(dtype):
    _check("feature_alpha_dropout", dtype)


@pytest.mark.feature_alpha_dropout
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_feature_alpha_dropout_inplace(dtype):
    _check("feature_alpha_dropout_", dtype)


@pytest.mark.feature_dropout
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_vtc_feature_dropout(dtype):
    _check("feature_dropout", dtype)
