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

"""Use the existing pool tile autotuner on the primal's pullback."""

import vtc


class PoolReverse:
    def __init__(self, primal):
        self.fn = primal.jit_function
        self.arg_names = ["point", "dx", "seed", *self.fn.arg_names[2:]]
        self.reverse = vtc.autodiff(
            self.fn, fast_math=True, strong_zero=True, zeroed_grad_args=("input_ptr",)
        )

    def run(self, point, dx, seed, *sizes, grid, warmup, **meta):
        return self.reverse.run(
            vtc.Duplicated(point, dx),
            vtc.DuplicatedNoNeed.from_seed(seed),
            *sizes,
            grid=grid,
            warmup=warmup,
            **meta,
        )
