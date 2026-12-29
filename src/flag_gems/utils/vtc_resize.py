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

from flag_gems.runtime import torch_device_fn


class _ResizeVJP:
    def __init__(self, tuner):
        self.fn = tuner.fn
        self.arg_names = ["point", "seed", "dx", *self.fn.arg_names[2:]]
        self.reverse = vtc.autodiff(
            self.fn, fast_math=True, zeroed_grad_args=(self.fn.arg_names[1],)
        )

    def run(self, point, seed, dx, *sizes, grid, warmup, **opts):
        return self.reverse.run(
            vtc.DuplicatedNoNeed.from_seed(seed),
            vtc.Duplicated(point, dx),
            *sizes,
            grid=grid,
            warmup=warmup,
            **opts,
        )


@lru_cache(None)
def _tuned(tuner):
    return triton.autotune(configs=tuner.configs, key=tuner.keys, reset_to_zero=["dx"])(
        _ResizeVJP(tuner)
    )


def resize_vjp(tuner, grid, seed, shape, *args):
    # Pixel positions and weights are independent of the source values.
    # Match the FP32 accumulation used for the original weighted sums.
    point = seed.new_zeros(shape, dtype=torch.float32)
    dx = torch.zeros_like(point)
    if seed.numel() and dx.numel():
        with torch_device_fn.device(seed.device):
            _tuned(tuner)[grid](point, seed.contiguous().float(), dx, *args)
    return dx.to(seed.dtype)
