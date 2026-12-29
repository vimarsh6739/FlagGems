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
import vtc

from flag_gems.ops.trace import trace_kernel
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# ATen fixed the diagonal bound for tall matrices in PyTorch 2.12.
_LEGACY_TRACE_BACKWARD = tuple(map(int, torch.__version__.split(".")[:2])) < (2, 12)


_trace_reverse = vtc.autodiff(
    trace_kernel.jit_function, fast_math=True, zeroed_grad_args=("inp_ptr",)
)


def trace_backward(grad, sizes):
    logger.debug("GEMS TRACE_BACKWARD")

    if grad.dim() != 0:
        raise RuntimeError(
            f"trace_backward: expected grad to be a 0-dimensional tensor, "
            f"but got {grad.dim()} dimensions"
        )

    if len(sizes) != 2:
        raise RuntimeError(
            f"trace_backward: expected sizes to describe a 2D tensor, "
            f"but got {len(sizes)} dimensions"
        )

    N, M = int(sizes[0]), int(sizes[1])

    out = torch.zeros((N, M), dtype=grad.dtype, device=grad.device)

    numel = N * M
    if numel == 0:
        return out

    diag_stride = M + 1
    # Older ATen used arange(0, numel, diag_stride), including wrapped rows.
    num_diag = triton.cdiv(numel, diag_stride) if _LEGACY_TRACE_BACKWARD else min(N, M)

    # The ATen backward schema only carries the sizes. Trace is linear, so
    # evaluating at the origin gives the exact pullback without a saved input.
    point = torch.zeros_like(out)
    block = min(1024, triton.next_power_of_2(num_diag))
    with torch_device_fn.device(grad.device):
        _trace_reverse[(1,)](
            vtc.Duplicated(point, out),
            vtc.DuplicatedNoNeed.from_seed(grad),
            num_diag,
            M,
            1,
            BLOCK_SIZE=block,
        )
    return out
