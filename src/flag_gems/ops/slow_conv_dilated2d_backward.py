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

from flag_gems.ops.slow_conv_dilated2d import _reverse, _validate

logger = logging.getLogger(__name__)


def slow_conv_dilated2d_backward(
    grad_output,
    input,
    weight,
    kernel_size,
    stride,
    padding,
    dilation,
):
    """Pull back the original dilated convolution for both operands."""
    logger.debug("GEMS SLOW_CONV_DILATED2D_BACKWARD")
    dims = _validate(input, weight, kernel_size, None, stride, padding, dilation, None)
    unbatched = dims[-1]
    x = input.unsqueeze(0) if unbatched else input
    g = grad_output.unsqueeze(0) if unbatched else grad_output
    if tuple(g.shape) != (x.shape[0], weight.shape[0], *dims[8:10]):
        raise RuntimeError("grad_output has an inconsistent dilated convolution shape")
    dx, dw, _ = _reverse(x, weight, None, g, dims, (True, True, False))
    return dx.squeeze(0) if unbatched else dx, dw
