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
import warnings

import torch
import triton
import vtc

from flag_gems.ops.copy import copy_
from flag_gems.ops.upsample_bicubic2d import _upsample_bicubic2d_row_kernel
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils.vtc import tuned_vjp

logger = logging.getLogger(__name__)


_serial = vtc.autodiff(
    _upsample_bicubic2d_row_kernel.fn, fast_math=True, zeroed_grad_args=("in_ptr",)
)
# The reverse scatters sixteen contributions per pixel. Include narrow
# tiles to avoid launching many inactive lanes for small output widths.
_reverse_tiles = list(_upsample_bicubic2d_row_kernel.configs)
if device.vendor_name == "nvidia":
    _reverse_tiles.extend(
        triton.Config({"BLOCK_W": width}, num_warps=warps)
        for width, warps in ((8, 1), (32, 2), (64, 2))
    )
_tuned = tuned_vjp(
    _upsample_bicubic2d_row_kernel.fn,
    _reverse_tiles,
    _upsample_bicubic2d_row_kernel.keys,
    zeroed_grad_args=("in_ptr",),
)


def _upsample_bicubic2d_backward_impl(
    grad_output,
    output_size,
    input_size,
    align_corners,
    scales_h,
    scales_w,
    grad_input,
):
    if len(input_size) != 4 or len(output_size) != 2:
        raise RuntimeError("Expected input_size with 4 and output_size with 2 elements")
    n, c, ih, iw = (int(size) for size in input_size)
    oh, ow = (int(size) for size in output_size)
    if min(ih, iw, oh, ow) <= 0 or n < 0 or c < 0:
        raise RuntimeError("Input and output sizes should be greater than 0")
    if grad_output.ndim != 4 or tuple(grad_output.shape) != (n, c, oh, ow):
        raise RuntimeError("Expected grad_output to have the same 4D shape as output")
    if grad_output.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError(
            "upsample_bicubic2d_backward requires a floating point dtype"
        )
    if grad_output.dtype == torch.float64 and device.vendor_name == "iluvatar":
        raise RuntimeError(
            "upsample_bicubic2d_backward requires FP64 arithmetic unsupported on Iluvatar"
        )
    if any(scale is not None and not scale > 0.0 for scale in (scales_h, scales_w)):
        raise RuntimeError("scales_h and scales_w must be positive")
    shape = (n, c, ih, iw)
    provided = grad_input is not None
    if grad_input is None:
        grad_input = torch.empty(
            shape, dtype=grad_output.dtype, device=grad_output.device
        )
    else:
        if grad_input.device != grad_output.device:
            raise RuntimeError("Expected grad_input and grad_output on the same device")
        if grad_input.dtype != grad_output.dtype:
            raise RuntimeError(
                "Expected grad_input and grad_output to have the same dtype"
            )
        if tuple(grad_input.shape) != shape:
            if grad_input.numel():
                warnings.warn(
                    "An output with one or more elements was resized because its shape "
                    "did not match the required output shape.",
                    UserWarning,
                    stacklevel=3,
                )
            grad_input.resize_(shape)
    if grad_input.numel() == 0:
        return grad_input

    if align_corners:
        sh = (ih - 1) / (oh - 1) if oh > 1 else 1.0
        sw = (iw - 1) / (ow - 1) if ow > 1 else 1.0
    else:
        sh = 1.0 / scales_h if scales_h is not None else ih / oh
        sw = 1.0 / scales_w if scales_w is not None else iw / ow
    # The forward map is linear at fixed scales. Its zero evaluation
    # point needs no original image and no retained activations.
    dtype = torch.float64 if grad_output.dtype == torch.float64 else torch.float32
    point = grad_output.new_zeros(shape, dtype=dtype)
    seed = grad_output.contiguous().to(dtype)
    dx = torch.zeros_like(point)
    args = (
        n,
        c,
        ih,
        iw,
        oh,
        ow,
        *point.stride(),
        *seed.stride(),
        sh,
        sw,
        align_corners,
    )
    identity = (ih, iw) == (oh, ow)
    with torch_device_fn.device(grad_output.device):
        if torch.are_deterministic_algorithms_enabled() and not identity:
            _serial[(n * c,)](
                vtc.Duplicated(point, dx),
                vtc.DuplicatedNoNeed.from_seed(seed),
                *args,
                BLOCK_W=1,
                SERIAL=oh * ow,
                COPY=False,
                num_warps=1,
            )
        else:
            grid = lambda meta: (triton.cdiv(ow, meta["BLOCK_W"]) * n * c * oh,)
            _tuned[grid](
                vtc.Duplicated(point, dx),
                vtc.DuplicatedNoNeed.from_seed(seed),
                *args,
                SERIAL=1,
                COPY=identity,
            )
    return copy_(grad_input, dx) if provided else dx.to(grad_output.dtype)


def upsample_bicubic2d_backward(
    grad_output,
    output_size,
    input_size,
    align_corners,
    scales_h=None,
    scales_w=None,
):
    logger.debug("GEMS UPSAMPLE_BICUBIC2D_BACKWARD")
    return _upsample_bicubic2d_backward_impl(
        grad_output,
        output_size,
        input_size,
        align_corners,
        scales_h,
        scales_w,
        None,
    )


def upsample_bicubic2d_backward_grad_input(
    grad_output,
    output_size,
    input_size,
    align_corners,
    scales_h=None,
    scales_w=None,
    *,
    grad_input,
):
    logger.debug("GEMS UPSAMPLE_BICUBIC2D_BACKWARD.GRAD_INPUT")
    return _upsample_bicubic2d_backward_impl(
        grad_output,
        output_size,
        input_size,
        align_corners,
        scales_h,
        scales_w,
        grad_input,
    )
