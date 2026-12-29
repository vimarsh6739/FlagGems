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

"""Loss pullbacks for one active prediction and one passive target."""

from functools import lru_cache

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn


@lru_cache(None)
def _reverse(kernel):
    return vtc.autodiff(kernel, fast_math=True, zeroed_grad_args=(kernel.arg_names[0],))


def loss_vjp(kernel, dy, x, target, block, *, terminal=None, **meta):
    """Differentiate element scores or their actual two-stage sum.

    A linear terminal reduction has the same Jacobian at zero. It needs
    neither a retained intermediate nor a replay of the partial kernel.
    The standalone ATen callback also accepts one seed per element even
    with reduction enabled. A one-element partial exposes each contribution
    separately in that case.
    """
    point = x.contiguous().float()
    labels = target.contiguous().float()
    dx = torch.zeros_like(point)
    n = x.numel()
    if not n:
        return dx.to(x.dtype)
    seed = dy.contiguous().float().view(-1)
    with torch_device_fn.device(x.device):
        if terminal is None:
            seed = seed.expand(n).contiguous()
        elif seed.numel() == 1:
            count = triton.cdiv(n, block)
            mid = torch.zeros(count, dtype=torch.float32, device=x.device)
            dmid = torch.zeros_like(mid)
            _reverse(terminal)[(1,)](
                vtc.Duplicated(mid, dmid),
                vtc.DuplicatedNoNeed.from_seed(seed),
                count,
                BLOCK_MID=triton.next_power_of_2(count),
            )
            seed = dmid
        else:
            block = 1
        _reverse(kernel)[(triton.cdiv(n, block),)](
            vtc.Duplicated(point, dx),
            vtc.Const(labels),
            vtc.DuplicatedNoNeed.from_seed(seed),
            n,
            BLOCK_SIZE=block,
            **meta,
        )
    return dx.to(x.dtype)
