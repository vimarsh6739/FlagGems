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

from flag_gems.utils import pointwise_dynamic, tl_extra_shim
from flag_gems.utils.vtc import pointwise_vjp

logger = logging.getLogger(__name__)
tanh = tl_extra_shim.tanh


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def gelu_none(x):
    scale: tl.constexpr = 0.7071067811  # 1 / math.sqrt(2)
    # The native operation is visible to AD. Share the widened input
    # across the two uses so their adjoints meet before the final cast.
    xf = x if x.dtype == tl.float64 else x.to(tl.float32)
    output = 0.5 * xf * (1 + tl.erf(xf * scale))
    return output


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def gelu_tanh(x):
    xf = x if x.dtype == tl.float64 else x.to(tl.float32)
    # Express the original constant square as a product.
    return (
        0.5
        * xf
        * (
            1
            + tanh(
                xf * 0.79788456 * (1 + 0.044715 * (x.to(tl.float32) * x.to(tl.float32)))
            )
        )
    )


def gelu_backward_none(x, dy):
    return pointwise_vjp(gelu_none, dy, x)[0]


def gelu_backward_tanh(x, dy):
    return pointwise_vjp(gelu_tanh, dy, x)[0]


class Gelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, approximate):
        logger.debug("GEMS_NVIDIA GELU_FORWARD")
        if approximate == "tanh":
            out = gelu_tanh(A)
        else:
            out = gelu_none(A)
        ctx.save_for_backward(A)
        ctx.approximate = approximate
        return out

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS_NVIDIA GELU_BACKWARD")
        (inp,) = ctx.saved_tensors
        approximate = ctx.approximate
        if approximate == "tanh":
            in_grad = gelu_backward_tanh(inp, out_grad)
        else:
            in_grad = gelu_backward_none(inp, out_grad)
        return in_grad, None


def gelu(A, *, approximate="none"):
    logger.debug("GEMS_NVIDIA GELU")
    print("\n.......test for mutibackend specific gelu........\n")
    return Gelu.apply(A, approximate)
