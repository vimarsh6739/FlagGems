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


"""Pullbacks of the contiguous CUDA launches in experimental_ops."""

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn


def overwrite_vjp(kernel, grad, x, *params, **options):
    """Reverse one vector kernel whose sole data pointer is read/write.

    Replay on a fresh copy of the input point. The shadow starts with
    the incoming gradient. Neither buffer is safe to borrow from the
    caller, and the shadow must not be declared zero-initialized.
    """
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Expected a CUDA FP16, BF16 or FP32 point")
    if grad.shape != x.shape or grad.device != x.device or grad.dtype != x.dtype:
        raise ValueError(
            "Expected a point and seed with the same shape, dtype and device"
        )
    shadow = grad.resolve_neg().clone(memory_format=torch.contiguous_format)
    if x.numel():
        point = x.resolve_neg().clone(memory_format=torch.contiguous_format)
        with torch_device_fn.device(x.device):
            vtc.autodiff(kernel, fast_math=True, strong_zero=True)[
                (triton.cdiv(x.numel(), 1024),)
            ](
                vtc.Duplicated(point, shadow),
                x.numel(),
                *(vtc.Const(v) for v in params),
                BLOCK_SIZE=1024,
                **options,
            )
    return shadow
