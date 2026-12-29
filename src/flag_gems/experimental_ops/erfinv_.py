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
def erfinv_(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Load input and compute in fp32 for better precision
    y = tl.load(x_ptr + offsets, mask=mask, other=0)
    y32 = tl.cast(y, tl.float32)

    # Constants
    a = 0.147
    inv_a = 1.0 / a
    PI = 3.14159265358979323846
    SQRT_PI = 1.77245385090551602729

    # Winitzki approximation for initial guess
    # w = ln(1 - y^2)
    w = tl.log(1.0 - y32 * y32)
    b = (2.0 / (PI * a)) + 0.5 * w
    # inner = sqrt(b^2 - w/a)
    inner = tl.sqrt(b * b - w * inv_a)
    # Rationalize the initial square root. For a tiny y, rounding
    # may erase y**2 from 1-y**2. Use the limit of -log(1-r)/r
    # there. The two original Newton steps are unchanged.
    r = y32 * y32
    tiny = (1.0 - r) == 1.0
    ratio = tl.where(tiny, 1.0, -w / tl.where(tiny, 1.0, r))
    x0 = y32 * tl.sqrt(ratio * inv_a / (inner + b))
    # Keep the original infinities at the two poles.
    x0 = tl.where(y32 == 1.0, float("inf"), x0)
    x0 = tl.where(y32 == -1.0, -float("inf"), x0)

    # Valid mask for refinement: -1 < y < 1
    valid = (y32 > -1.0) & (y32 < 1.0)

    # Newton refinement using an erf approximation (Abramowitz-Stegun 7.1.26)
    # Perform two iterations
    for _ in range(2):
        z = x0

        absz = tl.where(z >= 0.0, z, -z)
        t = 1.0 / (1.0 + 0.3275911 * absz)
        # Polynomial for approximation
        poly = (
            ((((1.061405429 * t) - 1.453152027) * t) + 1.421413741) * t - 0.284496736
        ) * t + 0.254829592
        erf_abs = 1.0 - poly * t * tl.exp(-absz * absz)
        erf_z = tl.where(z >= 0.0, erf_abs, -erf_abs)

        derivative = (2.0 / SQRT_PI) * tl.exp(-(z * z))
        step = (erf_z - y32) / derivative
        x0 = tl.where(valid, z - step, z)

    # Store result back in-place
    tl.store(x_ptr + offsets, x0, mask=mask)


_erfinv_kernel = erfinv_


def erfinv_(*args, **kwargs):
    # Expect a single tensor input
    x = args[0] if len(args) > 0 else kwargs.get("input", None)
    if x is None:
        raise ValueError("erfinv_ expects a tensor as the first argument.")
    # Fallback for unsupported cases
    if (not x.is_cuda) or (x.dtype == torch.float64) or (not x.is_contiguous()):
        x.copy_(torch.special.erfinv(x))
        return x

    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(
            "erfinv_ Triton kernel supports float16, bfloat16, and float32 tensors."
        )

    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _erfinv_kernel[grid](x, n_elements, BLOCK_SIZE=1024)
    return x


def inplace_vjp(grad, x):
    """Differentiate the overwritten vector from its original point."""
    return overwrite_vjp(_erfinv_kernel, grad, x)
