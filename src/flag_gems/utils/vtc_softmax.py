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

"""Differentiate a softmax specialization with a matching primal output."""

from functools import lru_cache

import torch
import triton
import vtc

from flag_gems.runtime import device, torch_device_fn


@lru_cache(None)
def _pullback(kernel):
    return vtc.autodiff(
        kernel,
        fast_math=True,
        strong_zero=True,
        zeroed_grad_args=("input_ptr",),
        saved_output_args=("output_ptr",),
    )


def softmax_vjp(primal, dy, x, y, dim, *, inner):
    """Take x as well as y. The output-only ATen schema lacks this input."""
    if not (-x.ndim <= dim < x.ndim) or dy.shape != x.shape or x.shape != y.shape:
        raise ValueError("Expected a valid softmax dimension and matching shapes")
    if dy.dtype != y.dtype or x.device != dy.device or x.device != y.device:
        raise ValueError("Expected a seed matching the saved output")
    if not x.numel():
        return torch.empty_like(x)
    dim %= x.ndim
    point = x.contiguous()
    # The online kernel reads each input in two different loops.
    # Sum both contributions before rounding to the storage dtype.
    log_rows = inner and not hasattr(primal.fn, "values")
    wide = log_rows and x.dtype in (torch.float16, torch.bfloat16)
    dx = torch.zeros_like(point, dtype=torch.float32 if wide else x.dtype)
    n, k = x.shape[dim], point.stride(dim)
    m = x.numel() // (n * k)
    if (k == 1) != inner:
        raise ValueError("Wrong inner or non-inner softmax specialization")
    jit = primal.jit_function
    dims = (m, n, k) if "K" in jit.arg_names else (m, n)
    with torch_device_fn.device(x.device):
        args = (y.contiguous(), point, *dims)
        if hasattr(primal.fn, "values"):
            # Evaluate the forward's heuristic functions in their original order.
            bindings = dict(zip(jit.arg_names, args))
            meta = {}
            for key, rule in primal.fn.values.items():
                bindings[key] = meta[key] = rule(bindings)
            grid = (m, triton.cdiv(k, meta.get("TILE_K", 1)), 1)
        elif device.vendor_name == "nvidia" and n <= 4096:
            # One CTA per row keeps both walks of the online normalizer
            # within a single tile, so reverse needs no per-chunk tape.
            meta = dict(BLOCK_M=1, BLOCK_N=triton.next_power_of_2(n), num_warps=4)
            grid = (m, k)
        else:
            # The log-softmax inner kernel has fixed default block sizes.
            meta = dict(BLOCK_M=8, BLOCK_N=256, num_warps=8)
            grid = (triton.cdiv(m, 8), k)
        _pullback(jit)[grid](
            vtc.Duplicated(args[0], dy.contiguous()),
            vtc.Duplicated(point, dx),
            *dims,
            **meta,
        )
    return dx.to(x.dtype)
