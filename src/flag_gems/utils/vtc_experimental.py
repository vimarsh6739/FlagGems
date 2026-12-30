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


"""Pullbacks for flat CUDA kernels in experimental_ops and ops."""

import torch
import triton
import vtc

from flag_gems.runtime import torch_device_fn


def overwrite_vjp(
    kernel,
    grad,
    x,
    *params,
    grid=None,
    allow_double=False,
    fp64_tile=None,
    tile=None,
    **options,
):
    """Reverse one vector kernel whose sole data pointer is read/write.

    Replay on a fresh copy of the input point. The shadow starts with
    the incoming gradient. Neither buffer is safe to borrow from the
    caller, and the shadow must not be declared zero-initialized.
    """
    allowed = (torch.float16, torch.bfloat16, torch.float32)
    if allow_double:
        allowed += (torch.float64,)
    if not x.is_cuda or x.dtype not in allowed:
        raise TypeError(f"Expected a CUDA point of type {allowed}")
    if grad.shape != x.shape or grad.device != x.device or grad.dtype != x.dtype:
        raise ValueError(
            "Expected a point and seed with the same shape, dtype and device"
        )
    shadow = grad.resolve_neg().clone(memory_format=torch.contiguous_format)
    if x.numel():
        point = x.resolve_neg().clone(memory_format=torch.contiguous_format)
        block = 1024
        if tile is not None:
            block, options["num_warps"] = tile
        if x.dtype == torch.float64 and fp64_tile is not None:
            # The primal replay and pullback both use double precision.
            block, options["num_warps"] = fp64_tile
        with torch_device_fn.device(x.device):
            vtc.autodiff(kernel, fast_math=True, strong_zero=True)[
                grid or (triton.cdiv(x.numel(), block),)
            ](
                vtc.Duplicated(point, shadow),
                x.numel(),
                *(vtc.Const(v) for v in params),
                BLOCK_SIZE=block,
                **options,
            )
    return shadow


def unary_vjp(kernel, grad, x, *params, saved=None, return_value=False, **options):
    """Reverse a flat (point, result, count, ...) experiment.

    Keep a value only for a joint step, or accept the matching result
    from the original forward. Otherwise the result is write-only.
    """
    if return_value and saved is not None:
        raise ValueError("Cannot request a new and saved result together")
    if not x.is_cuda or not x.is_floating_point():
        raise TypeError("Expected a real CUDA point")
    for t in (grad,) if saved is None else (grad, saved):
        if t.shape != x.shape or t.dtype != x.dtype or t.device != x.device:
            raise ValueError("Expected matching shape, dtype and device")
    point = x.resolve_neg().contiguous()
    dx = torch.zeros_like(point)
    if return_value:
        result = torch.empty_like(point)
    if point.numel():
        seed = grad.resolve_neg().contiguous()
        if saved is not None:
            output = vtc.Duplicated(saved.resolve_neg().contiguous(), seed)
        elif return_value:
            output = vtc.Duplicated(result, seed.clone())
        else:
            output = vtc.DuplicatedNoNeed.from_seed(seed)
        with torch_device_fn.device(x.device):
            reverse = vtc.autodiff(
                kernel,
                fast_math=True,
                strong_zero=True,
                zeroed_grad_args=(kernel.arg_names[0],),
                saved_output_args=(kernel.arg_names[1],) if saved is not None else (),
            )
            reverse[(triton.cdiv(point.numel(), 1024),)](
                vtc.Duplicated(point, dx),
                output,
                point.numel(),
                *(vtc.Const(p) for p in params),
                BLOCK_SIZE=1024,
                **options,
            )
    return (result, dx) if return_value else dx


def binary_vjp(kernel, grad, x, y, needs, *, overwrite=False, dtype=None):
    """Reverse a flat binary map with the forward's broadcast geometry.

    A Python scalar is always passive. The first operand of an
    overwrite carries the input seed even if only dy is requested.
    Only read-only active inputs may have zeroed gradient buffers.
    """
    from flag_gems.ops.sum_to_size import sum_to_size

    scalar = not torch.is_tensor(y)
    if len(needs) != 2 or (scalar and needs[1]):
        raise ValueError("Expected one activity per operand and a passive scalar")
    shape = x.shape if scalar else torch.broadcast_shapes(x.shape, y.shape)
    if (
        not x.is_cuda
        or grad.shape != shape
        or grad.device != x.device
        or (not scalar and y.device != x.device)
    ):
        raise ValueError("Expected a CUDA cotangent matching the binary output")
    if not grad.is_floating_point():
        raise TypeError("Expected a real floating cotangent")
    if overwrite and x.shape != shape:
        raise ValueError("Cannot broadcast the destination of an overwrite")
    if not any(needs):
        return None, None

    seed = grad.resolve_neg().to(dtype or grad.dtype).contiguous()
    args = []
    shadows = []
    zeroed = []
    for i, p in enumerate((x, y)):
        if not torch.is_tensor(p):
            args.append(vtc.Const(p))
            shadows.append(None)
            continue
        point = p.resolve_neg().to(dtype or p.dtype).expand(shape).contiguous()
        if i == 0 and overwrite:
            point = point.clone()
            shadow = seed.clone()
        elif needs[i]:
            shadow = torch.zeros_like(point)
            zeroed.append(kernel.arg_names[i])
        else:
            shadow = None
        shadows.append(shadow)
        args.append(
            vtc.Const(point) if shadow is None else vtc.Duplicated(point, shadow)
        )
    if grad.numel():
        if not overwrite:
            args.append(vtc.DuplicatedNoNeed.from_seed(seed))
        with torch_device_fn.device(x.device):
            reverse = vtc.autodiff(
                kernel, fast_math=True, strong_zero=True, zeroed_grad_args=tuple(zeroed)
            )
            reverse[(triton.cdiv(grad.numel(), 1024),)](
                *args, grad.numel(), BLOCK_SIZE=1024
            )

    def finish(enabled, t, dx):
        if not enabled:
            return None
        if dx.shape != t.shape:
            dx = sum_to_size(dx, *t.shape)
        return dx.to(t.dtype)

    return tuple(finish(active, t, dx) for active, t, dx in zip(needs, (x, y), shadows))


def layout_vjp(kernel, grad, x, launch, *, scatter=False):
    """Reuse a layout wrapper's grid and all its passive arguments.

    Use logical contiguous views in reverse. For overlapping gathers,
    accumulate repeated contributions in FP32 on low precision inputs.
    """
    from flag_gems.utils.vtc_linear import _linear_reverse

    if (
        x.device != grad.device
        or not x.is_cuda
        or x.dtype != grad.dtype
        or not x.is_floating_point()
    ):
        raise ValueError("Expected a matching real CUDA point and seed")
    low = scatter and x.dtype in (torch.float16, torch.bfloat16)
    dtype = torch.float32 if low else x.dtype
    point = x.resolve_neg().to(dtype).contiguous()
    seed = grad.resolve_neg().to(dtype).contiguous()
    dx = torch.zeros_like(point)
    if seed.numel():
        bindings = (vtc.Duplicated(point, dx), vtc.DuplicatedNoNeed.from_seed(seed))
        reverse = _linear_reverse(kernel, 0)

        class LayoutEntry:
            def __getitem__(self, grid):
                def run(src, dst, *args, **options):
                    # The remaining tensor pointers contain passive
                    # integer shape and stride metadata.
                    meta = (vtc.Const(t) if torch.is_tensor(t) else t for t in args)
                    return reverse[grid](*bindings, *meta, **options)

                return run

        with torch_device_fn.device(x.device):
            launch(LayoutEntry(), point, seed)
    return dx.to(x.dtype)
