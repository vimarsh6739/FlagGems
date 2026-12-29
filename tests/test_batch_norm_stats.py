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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

IS_ENFLAME = flag_gems.vendor_name == "enflame"
IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


def _batch_norm_stats_reference(inp, eps):
    """Independent per-channel reference built from raw tensor math.

    enflame GCU has no aten kernel for batch_norm_stats (not on CPU, and the
    on-device aten dispatch is the FlagGems implementation itself), so the
    reference is derived from the definition of the op instead: the per-channel
    mean and 1/sqrt(biased var + eps) accumulated in float32.
    """
    reduce_dims = (0,) + tuple(range(2, inp.dim()))
    inp_f32 = inp.to(torch.float32)
    ref_mean = inp_f32.mean(dim=reduce_dims)
    ref_var = inp_f32.var(dim=reduce_dims, unbiased=False)
    return ref_mean, 1.0 / torch.sqrt(ref_var + eps)


@pytest.mark.batch_norm_stats
@pytest.mark.parametrize(
    "shape",
    [
        (16, 3),
        (32, 32, 32),
        (8, 32, 224, 224),
        (2050, 16, 32, 32),
        (8, 16, 3, 224, 224),
        # Reduction axes that are not a multiple of a power-of-two tile:
        # (17, 3) reduces over the outer axis in 17-long runs, (2, 4, 3, 5)
        # has spatial=15 and (2, 4, 33, 33) has spatial=1089 = 1024 + 65, i.e.
        # a full tile plus a column tail.
        (17, 3),
        (2, 4, 3, 5),
        (2, 4, 33, 33),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_batch_norm_stats(shape, dtype):
    eps = 1e-5
    inp = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)

    if IS_ENFLAME:
        # Keep the enflame-specific fp32 reference: aten has no batch_norm_stats
        # kernel there and on-device aten dispatch would hit FlagGems itself.
        # The reference is built on the CPU so that the default ``--ref cpu``
        # accuracy path (which moves the result to the CPU before comparing)
        # sees a CPU reference instead of a device-resident one.
        ref_mean, ref_invstd = _batch_norm_stats_reference(inp.cpu(), eps)
    else:
        # torch.batch_norm_stats has no CPU kernel, so compute the reference
        # from the definition instead: batch norm normalises with the biased
        # (population) variance over every dim except the channel dim (dim 1).
        # Reduce in the to_reference dtype (float64 on CPU) and compare as
        # float32, the dtype the operator always returns.
        ref_inp = utils.to_reference(inp, True)
        reduce_dims = (0,) + tuple(range(2, ref_inp.dim()))
        ref_mean = ref_inp.mean(dim=reduce_dims)
        ref_var = ref_inp.var(dim=reduce_dims, correction=0)
        ref_invstd = 1.0 / torch.sqrt(ref_var + eps)

    res_mean, res_invstd = flag_gems.batch_norm_stats(inp, eps)

    # batch_norm_stats always returns float32 regardless of input dtype
    utils.gems_assert_close(res_mean, ref_mean, torch.float32)
    utils.gems_assert_close(res_invstd, ref_invstd, torch.float32)


@pytest.mark.batch_norm_stats
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_batch_norm_stats_non_contiguous(dtype):
    # A strided input cannot be reduced in place on every backend: the operator
    # must materialise it and still return the statistics of the same values.
    eps = 1e-5
    base = torch.randn((4, 8, 16, 16), dtype=dtype, device=flag_gems.device)
    inp = base.transpose(2, 3)
    assert not inp.is_contiguous()

    ref_inp = utils.to_reference(inp, True)
    reduce_dims = (0,) + tuple(range(2, ref_inp.dim()))
    ref_mean = ref_inp.mean(dim=reduce_dims)
    ref_var = ref_inp.var(dim=reduce_dims, correction=0)
    ref_invstd = 1.0 / torch.sqrt(ref_var + eps)

    res_mean, res_invstd = flag_gems.batch_norm_stats(inp, eps)

    utils.gems_assert_close(res_mean, ref_mean, torch.float32)
    utils.gems_assert_close(res_invstd, ref_invstd, torch.float32)


@pytest.mark.batch_norm_stats
@pytest.mark.skipif(
    not IS_KUNLUNXIN,
    reason=(
        "empty-reduction statistics (NaN for an empty batch, an empty channel "
        "dimension) are asserted for the kunlunxin override only; other "
        "backends do not promise that behaviour"
    ),
)
@pytest.mark.parametrize("shape", [(0, 3, 4), (2, 0, 4)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_batch_norm_stats_empty(shape, dtype):
    eps = 1e-5
    inp = torch.empty(size=shape, dtype=dtype, device=flag_gems.device)

    # Reference from the definition; on an empty reduction it is NaN (an empty
    # batch) or an empty vector (empty channel dimension).
    ref_inp = utils.to_reference(inp, True)
    reduce_dims = (0,) + tuple(range(2, ref_inp.dim()))
    ref_mean = ref_inp.mean(dim=reduce_dims)
    ref_var = ref_inp.var(dim=reduce_dims, correction=0)
    ref_invstd = 1.0 / torch.sqrt(ref_var + eps)

    res_mean, res_invstd = flag_gems.batch_norm_stats(inp, eps)

    assert res_mean.shape == (shape[1],)
    assert res_invstd.shape == (shape[1],)
    assert res_mean.dtype == torch.float32
    assert res_invstd.dtype == torch.float32
    utils.gems_assert_close(res_mean, ref_mean, torch.float32, equal_nan=True)
    utils.gems_assert_close(res_invstd, ref_invstd, torch.float32, equal_nan=True)


@pytest.mark.parametrize("channels", [7, 257])
def test_vtc_batch_norm_stats(channels):
    from flag_gems.ops.batch_norm_elemt import batch_norm_elemt_vtc
    from flag_gems.ops.batch_norm_stats import batch_norm_stats_vtc

    torch.manual_seed(898)
    x = torch.randn(3, channels, 31, device=flag_gems.device)
    w, b = (torch.randn(channels, device=x.device) for _ in range(2))
    before = [a.clone() for a in (x, w, b)]
    ref = [a.cpu().double().requires_grad_() for a in before]
    args = [a.requires_grad_() for a in (x, w, b)]
    eps = 1e-4
    m, r = batch_norm_stats_vtc(x, eps)
    y = batch_norm_elemt_vtc(x, w, b, m, r)
    z = torch.nn.functional.batch_norm(ref[0], None, None, *ref[1:], True, 0.1, eps)
    torch.testing.assert_close(y.cpu(), z.float(), rtol=1e-5, atol=2e-6)
    seed = torch.randn_like(y)
    saved = [t.clone() for t in (m, r, seed)]
    want = torch.autograd.grad(z, ref, seed.cpu().double(), retain_graph=True)
    for g in (seed, torch.zeros_like(seed), seed):
        grads = torch.autograd.grad(y, args, g, retain_graph=True)
        for v, t in zip(grads, want):
            if g is seed:
                d = v.cpu().double() - t
                assert d.norm() <= 3e-6 * t.norm()
                assert d.abs().max() <= 1e-5 * t.abs().max()
            else:
                assert not torch.count_nonzero(v)
    # Each returned statistic can also be used independently.
    target = (ref[0].mean((0, 2)), (ref[0].var((0, 2), correction=0) + eps).rsqrt())
    for out, target_out in zip((m, r), target):
        g = torch.randn_like(out)
        old = g.clone()
        (got,) = torch.autograd.grad(out, x, g, retain_graph=True)
        (gold,) = torch.autograd.grad(target_out, ref[0], g.cpu().double())
        torch.testing.assert_close(got.cpu(), gold.float(), atol=1e-6, rtol=1e-5)
        assert torch.equal(g, old)
    assert all(torch.equal(a, z0) for a, z0 in zip((m, r, seed), saved))
    assert all(torch.equal(a, z0) for a, z0 in zip(args, before))
