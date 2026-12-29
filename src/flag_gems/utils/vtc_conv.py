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

"""Bind a convolution primal to a forward or combined reverse launch."""

import torch
import vtc

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.reduction_helpers import accumulation_dtype, contiguous_cast


def conv_operand(x, dtype):
    """Use dense operands and floating accumulation for shared addresses."""
    if x is not None:
        return contiguous_cast(x.resolve_neg(), accumulation_dtype(dtype))


def conv_launch(fn, grid, needs, x, w, b, out, *args, **meta):
    if needs is None:
        fn[grid](x, w, b, out, *args, **meta)
        return out
    # The caller has already packed the points in the layout expected
    # by the kernel. A permuted dense weight gets the same strides.
    primal = getattr(fn, "jit_function", fn)
    # A disabled bias commonly points to x in the forward launch.
    # That unused alias prevents replay of loads from the channel loop.
    # Omit it entirely when the compile-time flag disables its load.
    if not meta.get("HAS_BIAS", True):
        b = None
    if x.untyped_storage().data_ptr() == w.untyped_storage().data_ptr():
        w = w.clone()
    if b is not None and any(
        b.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in (x, w)
    ):
        b = b.clone()
    points = (x, w, b)
    shadows = tuple(
        torch.zeros_like(t) if use else None for t, use in zip(points, needs)
    )
    if out.numel() and any(needs):
        active = tuple(name for name, use in zip(primal.arg_names, needs) if use)
        bound = [
            vtc.Duplicated(t, dt) if use else (vtc.Const(t) if t is not None else None)
            for t, dt, use in zip(points, shadows, needs)
        ]
        if any(
            t is not None
            and out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in points
        ):
            out = out.clone()
        reverse = vtc.autodiff(primal, fast_math=True, zeroed_grad_args=active)
        with torch_device_fn.device(out.device):
            reverse[grid](*bound, vtc.DuplicatedNoNeed.from_seed(out), *args, **meta)
    return shadows


def conv_results(grads, dtype):
    return tuple(contiguous_cast(t, dtype) if t is not None else None for t in grads)
