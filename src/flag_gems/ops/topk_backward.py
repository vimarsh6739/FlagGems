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
from importlib import import_module

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.vtc import pack_operand

logger = logging.getLogger(__name__)


def topk_backward(grad, indices, input_size, dim=None, largest=True, sorted=True):
    """Backward of ``topk``.

    The k selected positions receive the output gradient; every other position
    of the input gradient is zero. The gradient is scattered by the positions
    recorded in ``indices``, so duplicate *values* in the forward input do not
    influence the result — only the positions the forward picked do.

    Args:
        grad: Gradient with respect to the ``values`` output.
        indices: Indices of the selected elements (the second topk output).
        input_size: Shape of the original input tensor.
        dim: The dimension that was reduced (defaults to the last one).
        largest / sorted: Accepted for signature compatibility; the scatter
            does not depend on them.
    """
    logger.debug("GEMS TOPK_BACKWARD")
    assert grad.dtype is not torch.bool, "topk_backward does not support bool gradients"

    if dim is None:
        dim = -1
    ndim = len(input_size)
    if ndim == 0:
        raise RuntimeError("topk_backward: input_size must describe a ranked tensor")
    dim = dim % ndim

    # Normalize grad/indices into the shape of the original input at `dim`:
    # a keepdim=False forward returns (N-1)-D outputs, so the reduced
    # dimension has to be reinserted before the scatter.
    if grad.dim() == ndim:
        grad_view = grad
        index_view = indices
    else:
        grad_view = grad.unsqueeze(dim)
        index_view = indices.unsqueeze(dim)

    return _reverse_selection(grad_view, index_view, input_size, dim, largest)


def _reverse_selection(
    grad, indices, input_size, dim, largest, *, entry=None, chunks=1, width=None
):
    # The public schema retains the selected locations but no inputs.
    # With fixed positions, the value selection is linear in the input.
    kernels = import_module("flag_gems.ops.topk")
    shape = tuple(input_size)
    dim = dim % len(shape)
    n = shape[dim]
    if not grad.numel() or not n:
        return grad.new_zeros(shape)
    with torch_device_fn.device(grad.device):
        g = pack_operand(grad.movedim(dim, -1))
        idx = pack_operand(indices.movedim(dim, -1))
        x = grad.new_zeros((*g.shape[:-1], n))
        dx = torch.zeros_like(x)
        k = g.shape[-1] // chunks
        batch = x.numel() // n
        if entry is None:
            entry = kernels._dispatch_topk_single_stage_kernel
            if n >= 4096 and kernels.runtime_device.vendor_name != "thead":
                entry = kernels.topk_stage2_kernel
        fn = entry.jit_function
        point = vtc.Duplicated(x, dx)
        out = vtc.DuplicatedNoNeed.from_seed(g)
        selected = vtc.Const(idx)
        merge = "stage2_kernel" in fn.__name__
        active = "source_ptr" if merge else "x_ptr"
        reverse = vtc.autodiff(fn, fast_math=True, zeroed_grad_args=(active,))
        if merge:
            tile = triton.next_power_of_2(k)
            chunk = max(1024, tile)
            partial_width = triton.cdiv(n, chunk) * k
            reverse[(batch,)](
                out,
                selected,
                None,
                None,
                dim,
                k,
                partial_width,
                triton.next_power_of_2(partial_width),
                largest,
                point,
                n,
                True,
            )
        elif "stage1_kernel" in fn.__name__:
            reverse[(batch, chunks)](out, selected, point, k, n, width, largest, True)
        else:
            tile = triton.next_power_of_2(k)
            reverse[(batch,)](out, selected, point, k, n, tile, largest, True)
        return pack_operand(dx.movedim(-1, dim))
