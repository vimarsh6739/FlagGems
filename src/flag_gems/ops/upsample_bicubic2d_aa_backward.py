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

from flag_gems.ops.upsample_bicubic2d_aa import (
    _span_sizes,
    bicubic_reciprocal_scale,
    general_interpolate_bicubic2d_aa_kernel,
    upsample_bicubic2d_aa_kernel,
)
from flag_gems.utils.vtc_resize import resize_vjp

logger = logging.getLogger(__name__)


def _upsample_bicubic2d_aa_backward(
    grad_output: torch.Tensor,
    output_size,  # [H_out, W_out]
    input_size,  # [N, C, H_in, W_in]
    align_corners: bool,
    scales_h=None,
    scales_w=None,
) -> torch.Tensor:
    logger.debug("GEMS UPSAMPLE_BICUBIC2D_AA_BACKWARD")
    N, C, H_in, W_in = input_size
    H_out, W_out = output_size

    assert grad_output.shape == (N, C, H_out, W_out), (
        f"grad_output shape {grad_output.shape} != "
        f"expected ({N}, {C}, {H_out}, {W_out})"
    )

    NC = N * C
    if NC == 0 or H_in == 0 or W_in == 0 or H_out == 0 or W_out == 0:
        return grad_output.new_zeros(input_size)

    shape = (N, C, H_in, W_in)
    sh = bicubic_reciprocal_scale(H_in, H_out, align_corners, scales_h)
    sw = bicubic_reciprocal_scale(W_in, W_out, align_corners, scales_w)

    def grid(meta):
        return (
            triton.cdiv(W_out, meta["BLOCK_X"]),
            triton.cdiv(H_out, meta["BLOCK_Y"]),
        )

    # Parallelize the input planes without changing spatial tap order.
    # Keep the original loop nest for batches beyond the z grid limit.
    split = NC <= 65535
    if sh < 1.0 and sw < 1.0:
        return resize_vjp(
            upsample_bicubic2d_aa_kernel,
            (lambda meta: (*grid(meta), NC)) if split else grid,
            grad_output,
            shape,
            1 if split else N,
            1 if split else C,
            H_out,
            W_out,
            H_in,
            W_in,
            sh,
            sw,
            extra_tiles=((8, 4, 1), (16, 8, 2), (32, 4, 1)),
        )
    return resize_vjp(
        general_interpolate_bicubic2d_aa_kernel,
        (lambda meta: (*grid(meta), NC)) if split else grid,
        grad_output,
        shape,
        1 if split else N,
        1 if split else C,
        H_out,
        W_out,
        H_in,
        W_in,
        sh,
        sw,
        *_span_sizes(sh, sw),
    )
