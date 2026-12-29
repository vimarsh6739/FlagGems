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

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.tensor_wrapper import StridedBuffer
from flag_gems.utils.vtc import _BoundEntry

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


class FlipFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, dims):
        ctx.dims = dims
        return _flip_impl(A, dims)

    @staticmethod
    def backward(ctx, grad_output):
        # The copy is a permutation. Evaluate its reverse at zero in
        # logical coordinates, including a final component axis for complex.
        seed = grad_output.resolve_neg().resolve_conj()
        dims = tuple(d % seed.ndim for d in ctx.dims)
        if seed.is_complex():
            dx = _flip_vjp(torch.view_as_real(seed), dims)
            return torch.view_as_complex(dx), None
        return _flip_vjp(seed, dims), None


def flip(A: torch.Tensor, dims) -> torch.Tensor:
    logger.debug("GEMS FLIP")
    if torch.is_grad_enabled() and A.requires_grad:
        return FlipFunction.apply(A, tuple(dims))
    return _flip_impl(A, dims)


def _flip_layout(A, dims):
    strides = list(A.stride())
    flip_dims_b = [False for _ in A.stride()]
    for dim in dims:
        assert (
            dim >= -A.dim() and dim < A.dim()
        ), "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
            -A.dim(), A.dim() - 1, dim
        )
        assert not flip_dims_b[
            dim
        ], "dim {} appears multiple times in the list of dims".format(dim)
        flip_dims_b[dim] = True
    n = 0
    offset = 0
    for i in range(len(flip_dims_b)):
        if flip_dims_b[i] and A.size(i) > 1 and A.stride(i) != 0:
            offset += strides[i] * (A.shape[i] - 1)
            strides[i] = -strides[i]
            n += 1
    return strides, offset, n


def _flip_vjp(seed, dims):
    dy = seed.contiguous()
    point = torch.zeros_like(dy)
    strides, offset, n = _flip_layout(point, dims)
    if n == 0 or dy.numel() <= 1:
        return dy.clone()
    dx = torch.zeros_like(point)
    flipped = StridedBuffer(point, strides=strides, offset=offset)
    primal = copy_func.materialize(point.ndim)
    fn = primal.jit_function
    reverse = vtc.autodiff(fn, fast_math=True, zeroed_grad_args=(fn.arg_names[0],))
    # The wrapper supplies negative strides. Match its pointer origin
    # for *both* the point and its shadow inside the full allocations.
    binding = vtc.Duplicated(point.view(-1)[offset:], dx.view(-1)[offset:])
    seed_arg = vtc.DuplicatedNoNeed.from_seed(dy)
    primal.wrapper(flipped, out0=dy, _entry=_BoundEntry(reverse, (binding, seed_arg)))
    return dx


def _flip_impl(A: torch.Tensor, dims) -> torch.Tensor:
    strides, offset, n = _flip_layout(A, dims)
    if n == 0 or A.numel() <= 1:
        return A.clone()
    out = torch.empty_like(A)
    # a flipped view of A
    flipped_A = StridedBuffer(A, strides=strides, offset=offset)

    # TODO: flip op can have a custom task simplification method, but we skip it now and just use A's rank.
    overload = copy_func.instantiate(A.ndim)
    overload(flipped_A, out0=out)
    return out
