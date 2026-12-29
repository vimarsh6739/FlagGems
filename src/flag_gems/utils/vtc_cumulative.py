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

import math

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.kernel_utils import copy_tensor
from flag_gems.utils.vtc import pack_operand


def scan_reverse(entry, point, seed, locations, shape, block, *, stride=1, dx=None):
    a, b, c = shape
    parts = triton.cdiv(b, block)
    flat = "n_elements" in entry.jit_function.arg_names
    grid = (parts,) if flat else (a, parts, c)
    args = (b,) if flat else (b, c, parts)
    fresh = dx is None
    if fresh:
        dx = torch.zeros_like(point)
    reverse = vtc.autodiff(
        entry.jit_function, fast_math=True, zeroed_grad_args=("inp",) if fresh else ()
    )
    reverse[grid](
        vtc.Duplicated(point, dx),
        vtc.DuplicatedNoNeed.from_seed(seed),
        None,
        vtc.Const(locations),
        *args,
        0,
        block,
        stride != 1,
        True,
        stride,
    )
    return dx


def selected_scan_vjp(grad, indices, dim, column, batched=None):
    dim = dim % grad.ndim
    b = grad.shape[dim]
    a = math.prod(grad.shape[:dim])
    c = math.prod(grad.shape[dim + 1 :])
    if not grad.numel():
        return torch.empty_like(grad)
    flat = a == 1 and c == 1
    entry = column if flat else batched
    if entry is None:
        raise NotImplementedError("Expected a single contiguous scan")
    block = min(1024 if flat else 512, triton.next_power_of_2(b))
    with torch_device_fn.device(grad.device):
        # The frozen VJP accumulates in FP32. Use the same precision
        # for repeated selections, even with low-precision values.
        seed = pack_operand(grad)
        if seed.dtype != torch.float32 or seed.data_ptr() % 16:
            seed = copy_tensor(seed, dtype=torch.float32)
        point = torch.zeros_like(seed)
        dx = scan_reverse(entry, point, seed, pack_operand(indices), (a, b, c), block)
        return dx if dx.dtype == grad.dtype else copy_tensor(dx, dtype=grad.dtype)


def part_reverse(entry, point, seed, locations, shape, block, *, dx=None):
    """Pull back each block's rightmost extremum to its input position."""
    a, b, c = shape
    parts = triton.cdiv(b, block)
    flat = "n_elements" in entry.jit_function.arg_names
    grid = (parts,) if flat else (a, parts, c)
    args = (b,) if flat else (b, c, parts)
    fresh = dx is None
    if fresh:
        dx = torch.zeros_like(point)
    reverse = vtc.autodiff(
        entry.jit_function, fast_math=True, zeroed_grad_args=("inp",) if fresh else ()
    )
    with torch_device_fn.device(point.device):
        reverse[grid](
            vtc.Duplicated(point, dx),
            None,
            vtc.DuplicatedNoNeed.from_seed(seed),
            vtc.Const(locations),
            *args,
            block,
            False,
            True,
        )
    return dx


def staged_scan_vjp(grad, x, indices, dim, entries):
    """Replay the unretained local scans, then pull back all four entries."""
    part, scan, fan = entries
    dim %= x.ndim
    a, b, c = math.prod(x.shape[:dim]), x.shape[dim], math.prod(x.shape[dim + 1 :])
    flat = a == 1 and c == 1
    block = 1024 if flat else 512
    parts = triton.cdiv(b, block)
    if not 2 <= parts <= block:
        raise NotImplementedError("Expected two levels of the cumulative scan")

    def geometry(n, p):
        return (n,) if flat else (n, c, p)

    def grid(p):
        return (p,) if flat else (a, p, c)

    with torch_device_fn.device(grad.device):
        point = pack_operand(x)
        if point.dtype != torch.float32:
            point = copy_tensor(point, dtype=torch.float32)
        seed = copy_tensor(grad, dtype=torch.float32)
        positions = pack_operand(indices)
        local = torch.empty_like(point)
        local_pos = torch.empty_like(positions)
        tiles = point.new_empty((a, parts, c))
        tile_pos = positions.new_empty(tiles.shape)
        prefixes = torch.empty_like(tiles)
        prefix_pos = torch.empty_like(tile_pos)
        sizes = geometry(b, parts)
        part[grid(parts)](point, None, tiles, tile_pos, *sizes, block, False)
        # Keep the separate tail dispatch of the forward.
        full = b // block
        for start, n in ((0, full), (full, parts - full)):
            if n:
                scan[grid(n)](
                    point, local, None, local_pos, *sizes, start, block, False
                )
        prefix_block = triton.next_power_of_2(parts)
        scan[grid(1)](
            tiles,
            prefixes,
            tile_pos,
            prefix_pos,
            *geometry(parts, 1),
            0,
            prefix_block,
            True,
        )

        # The final positions determine which branch of the fan won.
        # Its in-place destination shadow becomes the seed of the
        # block-local scan. The other branch feeds the prefix scan.
        carry = torch.zeros_like(prefixes)
        key = fan.jit_function.arg_names[2]
        reverse = vtc.autodiff(
            fan.jit_function, fast_math=True, zeroed_grad_args=(key,)
        )
        reverse[grid(parts)](
            vtc.Duplicated(local, seed),
            vtc.Const(positions),
            vtc.Duplicated(prefixes, carry),
            vtc.Const(prefix_pos),
            *sizes,
            block,
            True,
        )
        dtiles = scan_reverse(
            scan, tiles, carry, prefix_pos, (a, parts, c), prefix_block, stride=block
        )
        dx = scan_reverse(scan, point, seed, local_pos, (a, b, c), block)
        part_reverse(part, point, dtiles, tile_pos, (a, b, c), block, dx=dx)
        return dx if dx.dtype == grad.dtype else copy_tensor(dx, dtype=grad.dtype)
