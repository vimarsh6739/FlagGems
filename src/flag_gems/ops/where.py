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
import triton.language as tl

from flag_gems.ops.sum_to_size import sum_to_size
from flag_gems.ops.where_backward import _operand_meta
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.vtc import pointwise_vjp

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, True],
    promotion_methods=[(1, 2, "NO_OPMATH")],
)
@triton.jit
def where_inner(condition, self, other):
    return tl.where(condition, self, other)


def where_self_out(condition, self, other, out=None):
    logger.debug("GEMS WHERE_SELF_OUT")
    result_type = torch.result_type(self, other)
    if out is not None:
        assert (
            out.dtype == result_type
        ), f"Expected out type to be {result_type}, but got {out.dtype}."

    c, a, b = list(
        map(
            lambda x: x if isinstance(x, torch.Tensor) else torch.tensor(x),
            (condition, self, other),
        )
    )

    if a.dtype != result_type:
        a = a.to(result_type)
    if b.dtype != result_type:
        b = b.to(result_type)

    devices = map(lambda x: x.device, (c, a, b))
    devices = list(filter(lambda k: k.type != "cpu", devices))

    assert len(devices), "CPU only. There seems a mistake to dispatch to here."

    device = devices[0]
    if c.device != device and c.ndim == 0:
        c = c.to(device)
    if a.device != device and a.ndim == 0:
        a = a.to(device)
    if b.device != device and b.ndim == 0:
        b = b.to(device)

    assert (
        len(set(devices)) == 1
    ), f"Expected all tensors to be on the same device, but found at least two devices, {devices}"
    assert (
        c.dtype == torch.bool
    ), f"where expected condition to be a boolean tensor, but got a tensor with dtype {condition.dtype}"

    if out is None:
        out_shape = torch.broadcast_shapes(c.shape, a.shape, b.shape)
        out = torch.empty(out_shape, dtype=result_type, device=device)

    ndim = max(c.ndim, a.ndim, b.ndim)
    where_inner.instantiate(ndim)
    where_inner(c, a, b, out0=out)
    return out


def where_primal_vjp(seed, condition, active):
    """Differentiate the selected data operands. Only the mask is needed."""
    if condition.ndim == 0 and condition.device != seed.device:
        condition = condition.to(seed.device)
    a = seed.new_zeros(seed.shape)
    b = seed.new_zeros(seed.shape)
    return pointwise_vjp(where_inner, seed, condition, a, b, active=active)


class WhereFunction(torch.autograd.Function):
    """Autograd node for ``torch.where(condition, self, other)``.

    ATen implements this backward as ``WhereBackward0``: both gradients are the
    upstream gradient masked by the condition and then *reduced* back to each
    operand's own shape, because all three operands broadcast. There is no
    ``aten::where_backward`` schema. The generated VJP is followed by
    a reduction over each broadcast operand. The
    ``("where.self", ..., Autograd fallthrough)`` entry in ``_FULL_CONFIG`` is
    what makes ``torch.where`` reach this node instead of ATen's.
    """

    @staticmethod
    def forward(ctx, condition, self, other):
        # Only the mask's values are needed. Data operands may change in-place.
        ctx.save_for_backward(condition)
        ctx.self_meta = _operand_meta(self)
        ctx.other_meta = _operand_meta(other)
        return where_self_out(condition, self, other)

    @staticmethod
    def backward(ctx, grad_output):
        (condition,) = ctx.saved_tensors
        active = tuple(i for i in (1, 2) if ctx.needs_input_grad[i])
        grads = [None, None]
        for i, g in zip(active, where_primal_vjp(grad_output, condition, active)):
            shape, dtype, device = (ctx.self_meta, ctx.other_meta)[i - 1]
            if g.shape != shape:
                g = sum_to_size(g, shape)
            grads[i - 1] = g.to(device=device, dtype=dtype)
        grad_self, grad_other = grads
        return None, grad_self, grad_other


def where_self(condition, self, other):
    logger.debug("GEMS WHERE_SELF")
    # Only the tensor-tensor form can carry a gradient; the scalar overloads and
    # conditions that are not boolean tensors stay on the plain path, which also
    # keeps this free of ``torch.is_grad_enabled`` overhead in inference.
    if (
        torch.is_grad_enabled()
        and isinstance(self, torch.Tensor)
        and isinstance(other, torch.Tensor)
        and isinstance(condition, torch.Tensor)
        and (self.requires_grad or other.requires_grad)
    ):
        return WhereFunction.apply(condition, self, other)
    return where_self_out(condition, self, other)


def where_scalar_self(condition, self, other):
    logger.debug("GEMS WHERE_SCALAR_SELF")
    return where_self_out(condition, self, other)


def where_scalar_other(condition, self, other):
    logger.debug("GEMS WHERE_SCALAR_OTHER")
    return where_self_out(condition, self, other)
