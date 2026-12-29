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

import logging

import torch
import triton
import triton.language as tl
import vtc

from flag_gems.ops.masked_scatter import (
    _masked_scatter_impl,
    _masked_scatter_tile_counts,
    _tile_prefix,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry(cache_binding=True)
@triton.jit(debug=True, do_not_specialize=["n", "source_n"])
def _checked_dense(
    inp,
    out,
    mask,
    source,
    prefix,
    n,
    source_n,
    TILED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    active = i < n
    selected = tl.load(mask + i, active, 0) != 0
    if TILED:
        before = tl.load(prefix + tl.maximum(tile - 1, 0), tile > 0, 0)
        total = tl.load(prefix + tl.num_programs(0) - 1)
    else:
        before = 0
        total = tl.sum(selected.to(tl.int32), 0)
    enough = total <= source_n
    tl.device_assert(enough, "masked_scatter source has too few elements")
    idx = tl.cast(before, tl.int64) + tl.cumsum(selected.to(tl.int32), 0) - 1
    write = active & enough & selected & (idx >= 0) & (idx < source_n)
    value = tl.load(source + tl.where(write, idx, 0), write, 0)
    original = tl.load(inp + i, active & enough & ~write, 0)
    tl.store(out + i, tl.where(write, value, original), active & enough)


def _try_checked_dense(inp, out, mask, source, dense_output, needs=None):
    # Fuse the copy with the checked functional write for a tight source.
    # The destination is fresh. Retain the existing sparse path for aliases.
    if not dense_output:
        return None
    n = out.numel()
    block = triton.next_power_of_2(n) if n <= 4096 else 1024
    tiles = triton.cdiv(n, block)
    prefix = mask
    if tiles > 1:
        dtype = torch.int32 if n < 2**31 else torch.int64
        counts = torch.empty(tiles, dtype=dtype, device=out.device)
        _masked_scatter_tile_counts[(tiles,)](mask, counts, n, BLOCK=block)
        prefix = _tile_prefix(counts)
    if needs is not None:
        nx, ns = needs
        dx = torch.zeros_like(inp) if nx else None
        ds = torch.zeros_like(source) if ns else None
        active = tuple(name for name, use in zip(("inp", "source"), needs) if use)
        if active:
            vtc.autodiff(
                _checked_dense.jit_function, fast_math=True, zeroed_grad_args=active
            )[(tiles,)](
                vtc.Duplicated(inp, dx) if nx else vtc.Const(inp),
                vtc.DuplicatedNoNeed.from_seed(out),
                vtc.Const(mask),
                vtc.Duplicated(source, ds) if ns else vtc.Const(source),
                vtc.Const(prefix),
                n,
                source.numel(),
                TILED=tiles > 1,
                BLOCK=block,
            )
        return dx, ds
    _checked_dense[(tiles,)](
        inp, out, mask, source, prefix, n, source.numel(), TILED=tiles > 1, BLOCK=block
    )
    return out


def masked_scatter(inp, mask, source):
    logger.debug("GEMS_NVIDIA MASKED_SCATTER")
    return _masked_scatter_impl(inp, mask, source, _try_checked_dense)


def masked_scatter_vjp(grad, inp, mask, source, needs=(True, True)):
    """VJP of the NVIDIA checked functional launch for tight sources.

    Use the public forward for validation. The prefix depends only on
    the boolean mask and is recomputed inside the pullback.
    """
    if not (
        inp.shape == mask.shape == grad.shape
        and inp.is_contiguous()
        and mask.is_contiguous()
        and source.is_contiguous()
        and 0 < source.numel() < grad.numel()
    ):
        raise ValueError("Expected the checked dense path with a tight source")
    # The primal is linear in both data arguments. Use separate zero
    # points so aliases do not turn into overlapping active pointers.
    with torch_device_fn.device(grad.device):
        return _try_checked_dense(
            torch.zeros_like(inp),
            grad.resolve_neg().contiguous(),
            mask,
            torch.zeros_like(source),
            True,
            needs,
        )
