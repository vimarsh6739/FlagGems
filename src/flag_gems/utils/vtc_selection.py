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
#

"""Reverse indexed reductions without differentiating discrete outputs."""

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress


def select_launch(ctx, kernel, grid, inp, values, indices, *sizes, **options):
    # Record geometry only. No additional tensor lives across autograd calls.
    result = kernel[grid](inp, values, indices, *sizes, **options)
    if ctx is not None:
        ctx.selection = kernel, grid, sizes, options
    return result


def _bindings(fn, values, indices, seed, *, inputs=1):
    value_name = fn.arg_names[inputs]
    saved = ()
    if values is None:
        y = vtc.DuplicatedNoNeed.from_seed(seed)
    else:
        y = vtc.Duplicated(
            values.resolve_neg().contiguous(), seed.resolve_neg().contiguous()
        )
        saved += (value_name,)
    reverse = vtc.autodiff(
        fn, fast_math=True, zeroed_grad_args=(fn.arg_names[0],), saved_output_args=saved
    )
    return reverse, y, vtc.Const(indices.contiguous())


def selection_vjp(ctx, inp, values, indices, seed, dim, generic=None):
    if not inp.numel():
        return inp.new_empty(inp.shape)
    dim = dim % inp.ndim
    if ctx is None:
        # The standalone public backward carries the indices but no
        # dispatch metadata. Reuse them in the generic value selection.
        n = inp.shape[dim]
        rows = inp.numel() // n
        kernel = generic.jit_function
        grid = (triton.cdiv(rows, 32),)
        sizes = (rows, n)
        options = dict(BLOCK_M=32, BLOCK_N=32)
    else:
        kernel, grid, sizes, options = ctx.selection
    compressed = kernel.arg_names[0] == "inp"
    x = inp.resolve_neg()
    if compressed:
        x = dim_compress(x, dim)
    dx = torch.zeros_like(x)
    with torch_device_fn.device(x.device):
        if hasattr(ctx, "merge"):
            values, indices, seed = _partials(ctx, x, values, indices, seed)
        reverse, out, index = _bindings(kernel, values, indices, seed)
        reverse[grid](
            vtc.Duplicated(x, dx),
            out,
            index,
            *sizes,
            **{**options, "REUSE_INDEX": True},
        )
    if compressed:
        return dx.movedim(-1, dim).contiguous()
    return dx


def merge_launch(
    ctx, kernel, grid, parts, locations, values, indices, *sizes, **options
):
    kernel[grid](parts, locations, values, indices, *sizes, **options)
    if ctx is not None:
        ctx.merge = kernel, grid, sizes, options, tuple(parts.shape)


def _partials(ctx, x, values, indices, seed):
    kernel, grid, sizes, options = ctx.selection
    merge, fold_grid, fold_sizes, fold_options, shape = ctx.merge
    partial = x.new_empty(shape)
    locations = x.new_empty(shape, dtype=torch.int32)
    dpartial = torch.zeros_like(partial)
    kernel[grid](x, partial, locations, *sizes, **options)
    reverse, out, index = _bindings(merge, values, indices, seed, inputs=2)
    reverse[fold_grid](
        vtc.Duplicated(partial, dpartial),
        vtc.Const(locations),
        out,
        index,
        *fold_sizes,
        REUSE_INDEX=True,
        **fold_options,
    )
    return partial, locations, dpartial
