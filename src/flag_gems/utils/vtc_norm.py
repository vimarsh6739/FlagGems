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

"""Pull back an autotuned normalization with a passive statistics output."""

from functools import lru_cache

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn


class _NormalizationVJP:
    def __init__(self, primal):
        self.fn = primal
        names = primal.arg_names
        self.arg_names = [*names[:4], "dx", "dw", *names[4:]]
        self.reverse = vtc.autodiff(
            primal, fast_math=True, zeroed_grad_args=tuple(names[2:4])
        )

    def run(self, dy, stat, x, w, dx, dw, *args, grid, warmup, **meta):
        return self.reverse.run(
            vtc.DuplicatedNoNeed.from_seed(dy),
            vtc.Const(stat),
            vtc.Duplicated(x, dx),
            vtc.Duplicated(w, dw),
            *args,
            grid=grid,
            warmup=warmup,
            **meta,
        )


@lru_cache(None)
def _tuner(primal):
    tuner = primal.fn
    return triton.autotune(
        configs=tuner.configs,
        key=tuner.keys,
        reset_to_zero=["dx", "dw"],
    )(_NormalizationVJP(primal.jit_function))


def norm_vjp(primal, grid, dy, stat, x, w, *args):
    """Run the same primal and tuning policy with separate trial state.

    Tile sizes can change the rounding of the statistic. A separate
    autotuner cannot promise a matching specialization, so use combined
    reverse and supply fresh storage for the passive primal output.
    """

    def wide(t):
        return (
            t.contiguous().float()
            if t.dtype in (torch.float16, torch.bfloat16)
            else t.contiguous()
        )

    x0, w0 = wide(x), wide(w)
    dx, dw = torch.zeros_like(x0), torch.zeros_like(w0)
    if x.numel() and w.numel():
        with torch_device_fn.device(x.device):
            _tuner(primal)[grid](
                wide(dy), torch.empty_like(stat), x0, w0, dx, dw, *args
            )
    return dx.to(x.dtype), dw.to(w.dtype)
