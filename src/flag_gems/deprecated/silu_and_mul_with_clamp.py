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
import triton.language as tl

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.vtc import pointwise_vjp

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")])
@triton.jit
def silu_and_mul_with_clamp_kernel(x, y, limit):
    x_fp32 = x.to(tl.float32)
    y_fp32 = y.to(tl.float32)
    limit_fp32 = limit.to(tl.float32)

    gate = tl.minimum(x_fp32, limit_fp32)
    up = tl.minimum(tl.maximum(y_fp32, -limit_fp32), limit_fp32)
    gate_silu = tl.fdiv(gate, (1.0 + tl.exp(-gate)))

    return gate_silu * up


class SiluAndMulWithClamp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, limit):
        limit_tensor = torch.tensor(limit, device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x, y, limit_tensor)
        logger.debug("GEMS SILU_AND_MUL_WITH_CLAMP_FORWARD")
        return silu_and_mul_with_clamp_kernel(x, y, limit_tensor)

    @staticmethod
    def backward(ctx, dgrad):
        x, y, limit_tensor = ctx.saved_tensors
        logger.debug("GEMS SILU_AND_MUL_WITH_CLAMP_BACKWARD")
        dx, dy = pointwise_vjp(
            silu_and_mul_with_clamp_kernel, dgrad, x, y, limit_tensor, active=(0, 1)
        )
        return dx, dy, None


def silu_and_mul_with_clamp(x, y, limit):
    return SiluAndMulWithClamp.apply(x, y, limit)


def silu_and_mul_with_clamp_out(x, y, out, limit):
    logger.debug("GEMS SILU_AND_MUL_WITH_CLAMP_OUT")
    limit_tensor = torch.tensor(limit, device=x.device, dtype=x.dtype)
    silu_and_mul_with_clamp_kernel(x, y, limit_tensor, out0=out)
    return out
