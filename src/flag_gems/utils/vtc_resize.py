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

"""A resettable derivative for output-first, autotuned resamplers."""

from functools import lru_cache

import torch
import triton
import vtc

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils.vtc import tuned_vjp


@lru_cache(None)
def _tuned(tuner, extra_tiles):
    fn = tuner.fn
    configs = list(tuner.configs)
    if device.vendor_name == "nvidia":
        configs.extend(
            triton.Config({"BLOCK_X": w, "BLOCK_Y": h}, num_warps=warps, num_stages=1)
            for w, h, warps in extra_tiles
        )
    return tuned_vjp(fn, configs, tuner.keys, zeroed_grad_args=(fn.arg_names[1],))


def resize_vjp(tuner, grid, seed, shape, *args, extra_tiles=()):
    # Pixel positions and weights are independent of the source values.
    # Match the FP32 accumulation used for the original weighted sums.
    point = seed.new_zeros(shape, dtype=torch.float32)
    dx = torch.zeros_like(point)
    if seed.numel() and dx.numel():
        with torch_device_fn.device(seed.device):
            _tuned(tuner, extra_tiles)[grid](
                vtc.DuplicatedNoNeed.from_seed(seed.contiguous().float()),
                vtc.Duplicated(point, dx),
                *args,
            )
    return dx.to(seed.dtype)
