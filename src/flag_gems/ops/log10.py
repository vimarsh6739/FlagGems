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


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def log10_func(x):
    return tl.log(x.to(tl.float32)) * 0.4342944819032518


class Log10Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return log10_func(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return log10_backward(grad_output, x)


def log10(A):
    logger.debug("GEMS LOG10")
    if torch.is_grad_enabled() and A.requires_grad:
        return Log10Function.apply(A)
    return log10_func(A)


def log10_(A):
    logger.debug("GEMS LOG10_")
    return log10_func(A, out0=A)


def log10_out(A, out):
    logger.debug("GEMS LOG10_OUT")
    return log10_func(A, out0=out)


def log10_backward(grad_output, x):
    """Return the first-order gradient of log10 for real inputs."""
    if x.is_complex() or grad_output.is_complex():
        raise NotImplementedError(
            "FlagGems log10 backward does not support complex inputs"
        )
    (grad_input,) = pointwise_vjp(log10_func, grad_output, x)
    return grad_input
