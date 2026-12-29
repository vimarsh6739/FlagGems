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

from flag_gems.ops.upsample_linear1d import _linear_scale, upsample_linear1d_kernel
from flag_gems.utils.vtc_linear import linear_vjp

logger = logging.getLogger(__name__)


def upsample_linear1d_backward(
    grad_output: torch.Tensor,
    output_size,
    input_size,
    align_corners: bool,
    scale_factors=None,
) -> torch.Tensor:
    logger.debug("GEMS UPSAMPLE_LINEAR1D_BACKWARD")

    if len(input_size) == 3:
        n, c, in_w = input_size
    elif len(input_size) == 2:
        n, c, in_w = input_size[0], 1, input_size[1]
    elif len(input_size) == 1:
        n, c, in_w = 1, 1, input_size[0]
    else:
        raise ValueError

    if output_size is not None:
        out_w = output_size[0]
    else:
        assert scale_factors is not None
        factor = (
            scale_factors[0]
            if isinstance(scale_factors, (tuple, list))
            else scale_factors
        )
        out_w = int(in_w * factor)

    assert grad_output.shape[-1] == out_w

    point = torch.zeros((n, c, in_w), device=grad_output.device, dtype=torch.float32)
    if not grad_output.numel():
        return point.to(grad_output.dtype)
    factor = (
        scale_factors[0] if isinstance(scale_factors, (tuple, list)) else scale_factors
    )
    scale, bias = _linear_scale(in_w, out_w, align_corners, factor)
    count = n * c
    seed = grad_output.contiguous().view(n, c, out_w).float()
    dx = linear_vjp(
        upsample_linear1d_kernel,
        (count, triton.cdiv(out_w, 256)),
        seed,
        point,
        count,
        in_w,
        out_w,
        scale,
        bias,
        BLOCK_SIZE=256,
    )
    return dx.to(grad_output.dtype)
