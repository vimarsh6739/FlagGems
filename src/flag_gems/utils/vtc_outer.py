# Copyright 2026, The FlagOS Contributors.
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

"""Bind either a product primal or its requested input shadows."""

import torch
import vtc


def product_launch(fn, grid, needs, a, b, seed, *sizes, **options):
    if needs is None:
        return fn[grid](a, b, seed, *sizes, **options)
    points = (a, b)
    grad = tuple(
        torch.zeros_like(x) if active else None for x, active in zip(points, needs)
    )
    if seed.numel():
        bindings = [
            vtc.Duplicated(x, dx) if dx is not None else vtc.Const(x)
            for x, dx in zip(points, grad)
        ]
        active = tuple(name for name, need in zip(fn.arg_names, needs) if need)
        reverse = vtc.autodiff(fn, fast_math=True, zeroed_grad_args=active)
        reverse[grid](
            *bindings, vtc.DuplicatedNoNeed.from_seed(seed), *sizes, **options
        )
    return grad
