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

"""Reverse window maxima using the positions returned by the primal."""

import math

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.vtc import pack_operand


def pool_vjp(fn, source, indices, grad, params, *, samples=()):
    # The ATen schema supplies the selected locations but no autotuner
    # state. Use the 16 by 16 tile from the original primal's search space.
    if not source.numel() or not grad.numel():
        return source.new_zeros(source.shape, dtype=grad.dtype)
    dtype = (
        torch.float32 if grad.dtype in (torch.float16, torch.bfloat16) else grad.dtype
    )
    with torch_device_fn.device(source.device):
        x = pack_operand(source, dtype)
        dx = torch.zeros_like(x)
        g = pack_operand(grad, dtype)
        positions = pack_operand(indices)
        n, c, *_ = x.shape
        h, w = grad.shape[-2:]
        tiles = math.prod(grad.shape[2:-2]) * triton.cdiv(h, 16) * triton.cdiv(w, 16)
        reverse = vtc.autodiff(
            fn.jit_function, fast_math=True, zeroed_grad_args=("input_ptr",)
        )
        reverse[(n * c, tiles)](
            vtc.Duplicated(x, dx),
            vtc.DuplicatedNoNeed.from_seed(g),
            vtc.Const(positions),
            *samples,
            *x.stride(),
            *x.shape[1:],
            *g.shape[2:],
            *params,
            BLOCK_H=16,
            BLOCK_W=16,
            REUSE_INDEX=True,
        )
        return pack_operand(dx, grad.dtype)
