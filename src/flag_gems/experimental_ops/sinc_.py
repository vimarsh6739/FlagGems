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

import torch
import triton
import triton.language as tl

from flag_gems.utils.vtc_experimental import overwrite_vjp


@triton.jit
def sinc_(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    x_f32 = x.to(tl.float32)

    pi = 3.141592653589793
    z = x_f32 * pi
    # The quotient loses its first-order information near zero.
    # The first omitted term on |z| < 1/4 is below 3e-13.
    small = tl.abs(z) < 0.25
    arg = tl.where(small, 1.0, z)
    phase = tl.where(small, z, 0.0)
    r = phase * phase
    p = 1.0 / 362880.0
    p = p * r - 1.0 / 5040.0
    p = p * r + 1.0 / 120.0
    p = p * r - 1.0 / 6.0
    y_f32 = tl.where(small, 1.0 + r * p, tl.sin(arg) / arg)

    y = y_f32.to(x.dtype)
    tl.store(x_ptr + offsets, y, mask=mask)


_sinc_kernel = sinc_


def sinc_(x: torch.Tensor):
    assert x.is_cuda, "Input tensor must be on CUDA device."
    assert x.is_contiguous(), "Input tensor must be contiguous."
    assert x.is_floating_point(), "sinc_ expects a floating point tensor."

    n_elements = x.numel()
    if n_elements == 0:
        return x

    BLOCK_SIZE = 1024
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _sinc_kernel[grid](x, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return x


def inplace_vjp(grad, x):
    """Differentiate the overwritten vector from its original point."""
    return overwrite_vjp(_sinc_kernel, grad, x)
