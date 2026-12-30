# Copyright 2026, The FlagOS Contributors.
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

"""Differentiate matrix products with the backward's fixed tile policy."""

from functools import lru_cache

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn


@lru_cache(None)
def _reverse(fn, active):
    return vtc.autodiff(fn, fast_math=True, zeroed_grad_args=active)


def batch_vjp(fn, seed, a, b, needs, *, bias=None, alpha=1.0, beta=1.0):
    batch, m, k = a.shape
    n = b.shape[-1]
    operands = (a, b) if bias is None else (a, b, bias)
    dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
    seed = seed.resolve_neg().contiguous().to(dtype)
    points = [x.resolve_neg().contiguous().to(dtype) for x in operands]
    if bias is not None and needs[2] and bias.dtype in (torch.float16, torch.bfloat16):
        # ATen rounds each scaled contribution before summing a broadcast
        # bias. Give each output its own shadow and let autograd unbroadcast
        # after the cast, as it does for the original expanded input.
        points[2] = points[2].expand(seed.shape).contiguous()
    shadows = [
        torch.zeros_like(x) if active else None for x, active in zip(points, needs)
    ]
    if any(needs) and seed.numel() and (k or bias is not None):
        bindings = [
            vtc.Duplicated(x, g) if g is not None else vtc.Const(x)
            for x, g in zip(points, shadows)
        ]
        active = tuple(
            name for name, needed in zip(("A", "B", "bias"), needs) if needed
        )
        out = (
            vtc.DuplicatedNoNeed.from_seed(seed)
            if k
            else vtc.Duplicated(torch.empty_like(seed), seed.clone())
        )
        # Keep the two live reverse dots small. The contraction still
        # visits the original 32-wide slices, including its masked tail.
        tile = 16
        if bias is not None and triton.cdiv(n, tile) > 65535:
            tile = 64  # preserve the grid.y limit for wide outputs
        blocks = (triton.cdiv(m, tile), triton.cdiv(n, tile))
        meta = dict(
            TILE_M=tile,
            TILE_N=tile,
            TILE_K=32,
            GROUP_M=1,
            DIVISIBLE_M=m % tile == 0,
            DIVISIBLE_N=n % tile == 0,
            DIVISIBLE_K=k % 32 == 0,
            IS_FP64=dtype == torch.float64,
            num_warps=2 if tile == 16 else 4,
            num_stages=1,
        )
        with torch_device_fn.device(a.device):
            reverse = _reverse(fn, active)
            if bias is None:
                reverse[(blocks[0] * blocks[1] * batch,)](
                    *bindings,
                    out,
                    m,
                    n,
                    k,
                    *points[0].stride(),
                    *points[1].stride(),
                    *seed.stride(),
                    **meta,
                )
            else:
                # Carry broadcast through zero pointer strides, so VTC
                # reduces the shadow into the original bias shape directly.
                strides = points[2].expand(seed.shape).stride()
                reverse[(*blocks, batch)](
                    *bindings[:2],
                    out,
                    bindings[2],
                    alpha,
                    beta,
                    m,
                    n,
                    k,
                    bias_batch_stride=strides[0],
                    bias_M_stride=strides[1],
                    bias_N_stride=strides[2],
                    **meta,
                )
    return tuple(
        g.to(x.dtype) if g is not None else None for g, x in zip(shadows, operands)
    )
