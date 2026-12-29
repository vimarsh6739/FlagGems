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

from flag_gems.ops.slow_conv_dilated3d import _as_triple, _launch
from flag_gems.utils.vtc_conv import conv_operand, conv_results

logger = logging.getLogger(__name__)


def slow_conv_dilated3d_backward(
    grad_output,
    input,
    weight,
    kernel_size,
    stride,
    padding,
    dilation,
):
    """Joint input and filter pullback for the mixed 3-D convolution."""
    logger.debug("GEMS SLOW_CONV_DILATED3D_BACKWARD")
    unbatched = input.ndim == 4
    x = input.unsqueeze(0) if unbatched else input
    g = grad_output.unsqueeze(0) if unbatched else grad_output
    n, ci, d, h, w = x.shape
    co = weight.shape[0]
    kernel, stride, padding, dilation = (
        _as_triple(v, name)
        for v, name in (
            (kernel_size, "kernel_size"),
            (stride, "stride"),
            (padding, "padding"),
            (dilation, "dilation"),
        )
    )
    if tuple(weight.shape) != (co, ci, *kernel):
        raise RuntimeError("slow_conv_dilated3d_backward: weight shape mismatch")
    if min(stride + dilation + kernel) <= 0:
        raise RuntimeError("kernel, stride and dilation must be positive")
    od, oh, ow = tuple(
        (i + 2 * p - lag * (k - 1) - 1) // step + 1
        for i, p, k, lag, step in zip((d, h, w), padding, kernel, dilation, stride)
    )
    if tuple(g.shape) != (n, co, od, oh, ow):
        raise RuntimeError("slow_conv_dilated3d_backward: grad_output shape mismatch")
    if not g.numel() or not x.numel():
        return torch.zeros_like(input), torch.zeros_like(weight)
    dt = input.dtype
    dx, dw, _ = _launch(
        conv_operand(x, dt),
        conv_operand(weight, dt),
        None,
        conv_operand(g, dt),
        n,
        ci,
        d,
        h,
        w,
        co,
        kernel,
        stride,
        padding,
        dilation,
        od,
        oh,
        ow,
        od * oh * ow,
        needs=(True, True, False),
    )
    return conv_results((dx.squeeze(0) if unbatched else dx, dw), dt)
