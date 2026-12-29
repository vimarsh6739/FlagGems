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

from flag_gems.ops.log_sigmoid import log_sigmoid_forward
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.vtc import pointwise_vjp

logger = logging.getLogger(__name__)


def _log_sigmoid_vjp(grad_output, self, out=None):
    dtype = torch.promote_types(grad_output.dtype, self.dtype)
    (dx,) = pointwise_vjp(log_sigmoid_forward, grad_output.float(), self.float())
    return dx.to(dtype) if out is None else out.copy_(dx)


@pointwise_dynamic(is_tensor=[True, True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def log_sigmoid_backward_buffer_kernel(grad_output, self, buffer):
    self_fp32 = self.to(tl.float32)
    z = buffer.to(tl.float32)
    derivative = tl.where(self_fp32 < 0.0, 1.0, z) / (1.0 + z)
    return grad_output * derivative


def log_sigmoid_backward(grad_output, self, buffer):
    logger.debug("GEMS LOG_SIGMOID_BACKWARD")

    if (
        buffer.shape == self.shape
        and buffer.dtype == self.dtype
        and buffer.is_contiguous()
        and self.dtype != torch.float32
    ):
        return log_sigmoid_backward_buffer_kernel(grad_output, self, buffer)
    return _log_sigmoid_vjp(grad_output, self)


def log_sigmoid_backward_out(grad_output, self, buffer, *, grad_input):
    logger.debug("GEMS LOG_SIGMOID_BACKWARD_OUT")

    if (
        grad_output.shape == self.shape
        and grad_output.dtype == self.dtype
        and self.is_contiguous()
        and grad_output.is_contiguous()
        and grad_input.is_contiguous()
        and buffer.numel() == self.numel()
        and buffer.dtype == self.dtype
        and buffer.is_contiguous()
        and self.dtype != torch.float32
    ):
        # The standalone schema accepts an independent buffer. Its values
        # are not necessarily the outputs of this primal.
        return log_sigmoid_backward_buffer_kernel(
            grad_output, self, buffer.view_as(self), out0=grad_input
        )
    return _log_sigmoid_vjp(grad_output, self, grad_input)
