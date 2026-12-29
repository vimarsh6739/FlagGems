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

"""Pull back linear reductions without retaining points or partials."""

import math
from functools import lru_cache

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.reduction_helpers import accumulation_dtype, contiguous_cast


@lru_cache(None)
def _reverse(fn, active):
    return vtc.autodiff(fn, fast_math=True, zeroed_grad_args=(active,))


def full_reduction_vjp(seed, shape, dtype, first, last, *, average=False):
    """Use the forward tile sizes and the actual linear map at each stage."""
    n = math.prod(shape)
    if n == 0:
        return torch.empty(shape, device=seed.device, dtype=dtype)
    block = triton.next_power_of_2(math.ceil(math.sqrt(n)))
    groups = triton.cdiv(n, block)
    width = triton.next_power_of_2(groups)
    mid = torch.zeros(groups, device=seed.device, dtype=accumulation_dtype(seed.dtype))
    dmid = torch.zeros_like(mid)
    point = seed.new_zeros(shape)
    dx = torch.zeros_like(point)
    sizes = (n, groups, width) if average else (groups, width)
    with torch_device_fn.device(seed.device):
        _reverse(last.jit_function, "mid")[(1,)](
            vtc.Duplicated(mid, dmid), vtc.DuplicatedNoNeed.from_seed(seed), *sizes
        )
        _reverse(first.jit_function, "inp")[(groups,)](
            vtc.Duplicated(point, dx), vtc.DuplicatedNoNeed.from_seed(dmid), n, block
        )
    return contiguous_cast(dx, dtype)


def launch_reduction(ctx, kernel, grid, x, y, *sizes, **options):
    """Keep only the launch parameters chosen by the original LibEntry."""
    result = kernel[grid](x, y, *sizes, **options)
    if ctx is not None:
        _, selected = result
        meta = {**options, **selected}
        ctx.launch = (
            kernel.jit_function,
            grid(meta) if callable(grid) else grid,
            sizes,
            meta,
        )


def dim_reduction_vjp(ctx, seed):
    """Differentiate the original linear reduction at an arbitrary zero input."""
    fn, grid, sizes, meta = ctx.launch
    point = seed.new_zeros(ctx.input_shape)
    dx = torch.zeros_like(point)
    inp = vtc.Duplicated(point, dx)
    out = vtc.DuplicatedNoNeed.from_seed(contiguous_cast(seed))
    with torch_device_fn.device(seed.device):
        if fn.arg_names[0] == "inp":
            _reverse(fn, "inp")[grid](inp, out, *sizes, **meta)
            # Undo the forward's compression as a view of the contiguous shadow.
            axes = [d for d in range(dx.ndim) if d not in ctx.axes] + ctx.axes
            dx = dx.view([ctx.input_shape[d] for d in axes]).permute(
                [axes.index(d) for d in range(dx.ndim)]
            )
        else:
            _reverse(fn, "input_ptr")[grid](out, inp, *sizes, **meta)
    return contiguous_cast(dx, ctx.input_dtype)


def reduction_vjp_at(launch, seed, point):
    """Pull back a reduction whose VJP depends on the actual input."""
    from flag_gems.utils.vtc import pack_operand

    fn, grid, sizes, meta = launch
    out_first = fn.arg_names[0] == "output_ptr"
    active = fn.arg_names[int(out_first)]
    point = pack_operand(point)
    dx = torch.zeros_like(point)
    inp = vtc.Duplicated(point, dx)
    out = vtc.DuplicatedNoNeed.from_seed(pack_operand(seed))
    args = (out, inp) if out_first else (inp, out)
    with torch_device_fn.device(point.device):
        _reverse(fn, active)[grid](*args, *sizes, **meta)
    return dx


def compression_order(inp, dims):
    """Keep the dimension order of dim_compress even across saved hooks."""
    batch = [i for i in range(inp.ndim) if i not in dims]
    return batch + sorted(dims, key=inp.stride, reverse=True)


def compressed_vjp(launch, seed, x, order):
    if order is None:
        return reduction_vjp_at(launch, seed, x)
    dx = reduction_vjp_at(launch, seed, x.permute(order))
    return dx.permute([order.index(i) for i in range(x.ndim)])
