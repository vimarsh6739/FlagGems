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

"""Differentiate the tensor kernels emitted by pointwise_dynamic."""

from functools import lru_cache

import torch
import triton
import vtc


def tuned_vjp(kernel, configs, key, *, zeroed_grad_args, strong_zero=False):
    """Let VTC own the derivative buffers and preserve the Triton search."""
    from flag_gems import runtime

    # Time CUDA replay so Python dispatch cannot hide a spilling tile.
    timer = (
        triton.testing.do_bench_cudagraph
        if runtime.device.vendor_name == "nvidia"
        else None
    )
    tuner = triton.autotune(configs=configs, key=key, do_bench=timer)(kernel)
    return vtc.autodiff(
        tuner,
        fast_math=True,
        strong_zero=strong_zero,
        zeroed_grad_args=zeroed_grad_args,
    )


class _BoundEntry:
    """Keep the generated strides, optionally retile a rank-one reverse."""

    def __init__(self, kernel, bindings, partition=None):
        self.kernel = kernel
        self.bindings = bindings
        self.partition = partition

    def __getitem__(self, grid):
        def launch(*args, **meta):
            # The remaining parameters are shape, strides and scheduling metadata.
            launch_grid = grid
            if self.partition is not None:
                block, warps, ctas = self.partition
                launch_grid = (ctas, 1, 1)
                # The 1D and ND code generators name their tile differently.
                meta["tile_size0" if "tile_size0" in meta else "tile_size"] = block
                meta.update(num_warps=warps, tiles_per_cta=1, one_tile_per_cta=True)
            return self.kernel[launch_grid](
                *self.bindings, *args[len(self.bindings) :], **meta
            )

        return launch


@lru_cache(None)
def _reverse(kernel, active, strong_zero):
    return vtc.autodiff(
        kernel,
        fast_math=True,
        strong_zero=strong_zero,
        zeroed_grad_args=tuple(kernel.arg_names[i] for i in active),
    )


def pointwise_vjp(fn, seed, *inputs, active=(0,), strong_zero=False, tile=None):
    """Return unreduced, per-element gradients in active argument order.

    Use the real generated rank-one primal. Expand broadcast operands to give
    each element its own shadow. As in the handwritten pointwise rules, the
    outer autograd node handles any reduction back to the input shape.
    For long recurrences, tile=(elements, warps) limits the reverse cache.
    """
    shape = torch.broadcast_shapes(
        seed.shape, *(x.shape for x in inputs if isinstance(x, torch.Tensor))
    )

    def flat(x):
        return x.expand(shape).contiguous().view(-1)

    args = tuple(flat(x) if isinstance(x, torch.Tensor) else x for x in inputs)
    dy = flat(seed)
    grads = {i: torch.zeros_like(args[i]) for i in active}
    if dy.numel():
        primal = fn.materialize(1)
        reverse = _reverse(primal.jit_function, active, strong_zero)
        bindings = [
            vtc.Duplicated(x, grads[i]) if i in grads else vtc.Const(x)
            for i, x in enumerate(args)
        ]
        bindings.append(vtc.DuplicatedNoNeed.from_seed(dy))
        partition = None
        if tile is not None:
            # A dynamic outer loop around a recurrence has no static
            # reverse cache bound. Grow the tile at the grid limit so
            # every program still executes the single-tile primal.
            block, warps = tile
            minimum = triton.cdiv(dy.numel(), primal.max_grid_size[0])
            if block < minimum:
                block = triton.next_power_of_2(minimum)
                warps = min(block // 32, 8)
            partition = block, warps, triton.cdiv(dy.numel(), block)
        primal.wrapper(*args, out0=dy, _entry=_BoundEntry(reverse, bindings, partition))
    return tuple(grads[i].view(shape) for i in active)


class _NearestVJP:
    """Expose the original arguments and a resettable shadow to Triton."""

    def __init__(self, primal):
        self.fn = primal
        self.arg_names = ["ptr_o", "ptr_i", "dx", *primal.arg_names[2:]]
        self.reverse = vtc.autodiff(primal, fast_math=True, zeroed_grad_args=("ptr_i",))

    def run(self, seed, point, dx, *args, grid, warmup, **meta):
        return self.reverse.run(
            vtc.DuplicatedNoNeed.from_seed(seed),
            vtc.Duplicated(point, dx),
            *args,
            grid=grid,
            warmup=warmup,
            **meta,
        )


@lru_cache(None)
def _tuned_nearest(primal):
    # Reuse the existing autotuner and heuristics policies without modifying
    # the forward cache. The extra argument is a real tensor for trial reset.
    heuristic = primal.fn
    adapter = triton.heuristics(heuristic.values)(_NearestVJP(heuristic.fn))
    return triton.autotune(
        configs=primal.configs, key=primal.keys, reset_to_zero=["dx"]
    )(adapter)


def nearest_vjp(primal, dy, out, scales):
    """Pull back a linear resize at the origin without retaining input data."""
    from flag_gems.runtime import torch_device_fn

    if not out.numel():
        return out
    if not dy.numel():
        return out.zero_()
    n, c, *src = out.shape
    dst = dy.shape[2:]
    ratios = tuple(
        1.0 / s if s is not None and s > 0 else i / o
        for i, o, s in zip(src, dst, scales)
    )
    dtype = (
        torch.float64 if out.dtype in (torch.float64, torch.uint8) else torch.float32
    )
    point = torch.zeros(out.shape, device=out.device, dtype=dtype)
    dx = (
        out.zero_()
        if out.dtype == dtype
        and out.is_contiguous()
        and out.untyped_storage().data_ptr() != dy.untyped_storage().data_ptr()
        else torch.zeros_like(point)
    )
    seed = dy.contiguous().to(dtype)
    spatial = seed.numel() // (n * c)

    def launch(seed, point, dx, n, c):
        grid = lambda meta: (
            triton.cdiv(spatial, meta["BLOCK_SIZE"]),
            triton.cdiv(n * c, 4),
        )
        _tuned_nearest(primal)[grid](seed, point, dx, n, c, *dst, *src, *ratios)

    with torch_device_fn.device(out.device):
        # The standalone ATen backward also accepts shapes beyond the
        # CUDA grid-y limit of the original forward. Partition only there.
        limit = 4 * 65535
        if n * c <= limit:
            launch(seed, point, dx, n, c)
        else:
            for first in range(0, n * c, limit):
                length = min(n * c - first, limit)
                chunk = slice(first, first + length)
                launch(
                    seed.view(n * c, 1, *dst)[chunk],
                    point.view(n * c, 1, *src)[chunk],
                    dx.view(n * c, 1, *src)[chunk],
                    length,
                    1,
                )
    if dx is not out:
        out.copy_(dx)
    return out


@lru_cache(None)
def _reverse_with_result(kernel, output_index):
    return vtc.autodiff(
        kernel,
        fast_math=True,
        zeroed_grad_args=(kernel.arg_names[0],),
        saved_output_args=(kernel.arg_names[output_index],),
    )


def saved_pointwise_vjp(fn, seed, x, result, *params):
    """Use an actual matching pointwise result and an independent seed.

    The output-only ATen helper cannot promise the original input. Call
    this entry with the real x and result of fn. Only reuse a rank-one
    specialization for operands flattened by the forward. For strided
    layouts evaluate the same scalar primal under combined reverse.
    """
    if seed.shape != x.shape or result.shape != x.shape:
        raise ValueError("Expected matching input, saved output and seed shapes")
    if not x.is_contiguous() or not result.is_contiguous():
        return pointwise_vjp(fn, seed, x, *params)[0]
    dx = torch.zeros_like(x, memory_format=torch.contiguous_format)
    if not x.numel():
        return dx
    primal = fn.materialize(1)
    reverse = _reverse_with_result(primal.jit_function, 1 + len(params))
    point = x.view(-1)
    out = result.view(-1)
    bindings = (
        vtc.Duplicated(point, dx.view(-1)),
        *[vtc.Const(param) for param in params],
        vtc.Duplicated(out, seed.contiguous().view(-1)),
    )
    primal.wrapper(point, *params, out0=out, _entry=_BoundEntry(reverse, bindings))
    return dx


def pack_operand(t, dtype=None):
    """Pack strided data and perform any opmath cast in FlagGems."""
    dtype = t.dtype if dtype is None else dtype
    t = t.resolve_neg()
    if t.is_contiguous() and t.dtype == dtype:
        return t
    from flag_gems.ops.copy import copy_

    return copy_(t.new_empty(t.shape, dtype=dtype), t)


def view_copy_vjp(fn, point, seed, *, input_view=None, output_view=None):
    """Differentiate a generated copy with the original strided tensor ABI.

    Apply each forward view to its shadow as well. An explicit strided
    output binding needs a private seed because the reverse can clear it.
    """
    dx = torch.zeros_like(point)
    if not seed.numel() or not point.numel():
        return dx
    src, dsrc = (
        (point, dx) if input_view is None else (input_view(point), input_view(dx))
    )
    if output_view is None:
        out = seed.contiguous()
        result = vtc.DuplicatedNoNeed.from_seed(out)
    else:
        out = output_view(seed.new_empty(seed.shape))
        result = vtc.DuplicatedNoNeed(
            out,
            output_view(
                seed.resolve_neg().clone(memory_format=torch.contiguous_format)
            ),
        )
    primal = fn.materialize(src.ndim)
    reverse = _reverse(primal.jit_function, (0,), False)
    bindings = (vtc.Duplicated(src, dsrc), result)
    primal.wrapper(src, out0=out, _entry=_BoundEntry(reverse, bindings))
    return dx


def complex_input_vjp(fn, grad, *passive):
    """Pull back a two-output pointwise kernel in interleaved real storage.

    The first two arguments are the real and imaginary components. Preserve
    stride two for each component on both sides of the differentiated call.
    """
    dx = grad.new_zeros(grad.shape)
    if not grad.numel():
        return dx
    point = torch.zeros_like(dx)
    output = torch.empty_like(dx)
    shadow = (
        grad.resolve_conj().resolve_neg().clone(memory_format=torch.contiguous_format)
    )

    def pair(x):
        parts = torch.view_as_real(x).view(-1, 2)
        return parts[:, 0], parts[:, 1]

    x = pair(point)
    y = pair(output)
    args = (
        *x,
        *(
            t.expand(grad.shape).reshape(-1) if isinstance(t, torch.Tensor) else t
            for t in passive
        ),
    )
    primal = fn.materialize(1)
    reverse = _reverse(primal.jit_function, (0, 1), False)
    bindings = [vtc.Duplicated(a, b) for a, b in zip(x, pair(dx))]
    bindings.extend(vtc.Const(a) for a in args[2:])
    # Components share storage. Bind both outputs explicitly so the
    # generated reverse can consume their private interleaved shadows.
    bindings.extend(vtc.Duplicated(a, b) for a, b in zip(y, pair(shadow)))
    primal.wrapper(*args, out0=y[0], out1=y[1], _entry=_BoundEntry(reverse, bindings))
    return dx
