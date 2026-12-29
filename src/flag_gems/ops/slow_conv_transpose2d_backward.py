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

from flag_gems.ops.slow_conv_transpose2d import _transpose_vjp

logger = logging.getLogger(__name__)


def slow_conv_transpose2d_backward(
    grad_output,
    input,
    weight,
    kernel_size,
    stride=None,
    padding=None,
    output_padding=None,
    dilation=None,
):
    """Use the VTC reverse of the selected transpose kernel."""
    logger.debug("GEMS SLOW_CONV_TRANSPOSE2D_BACKWARD")
    st = (1, 1) if stride is None else stride
    pd = (0, 0) if padding is None else padding
    dl = (1, 1) if dilation is None else dilation
    if tuple(weight.shape[-2:]) != tuple(kernel_size):
        raise RuntimeError("slow_conv_transpose2d_backward: inconsistent kernel size")
    unbatched = input.ndim == 3
    x = input.unsqueeze(0) if unbatched else input
    g = grad_output.unsqueeze(0) if unbatched else grad_output
    if (
        x.shape[0] != g.shape[0]
        or x.shape[1] != weight.shape[0]
        or g.shape[1] != weight.shape[1]
    ):
        raise RuntimeError(
            "slow_conv_transpose2d_backward: inconsistent batch or channels"
        )
    dx, dw, _ = _transpose_vjp(
        g, x, weight, st, pd, dl, *kernel_size, (True, True, False)
    )
    return dx.squeeze(0) if unbatched else dx, dw
