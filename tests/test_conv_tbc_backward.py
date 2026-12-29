import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# (time, batch, in_channels, out_channels, kernel_width, pad)
CONV_TBC_SHAPES = [
    (7, 3, 4, 5, 3, 1),
    (10, 2, 6, 3, 4, 0),
    (5, 1, 3, 2, 5, 3),
    (9, 4, 2, 7, 2, 2),
    (32, 8, 16, 32, 3, 1),
    (64, 4, 32, 16, 5, 2),
    (128, 2, 8, 8, 1, 0),
]


@pytest.mark.conv_tbc_backward
@pytest.mark.parametrize("shape", CONV_TBC_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_conv_tbc_backward(shape, dtype):
    ilen, batch, in_c, out_c, kw, pad = shape
    olen = ilen - kw + 1 + 2 * pad

    inp = torch.randn((ilen, batch, in_c), dtype=dtype, device=flag_gems.device)
    weight = torch.randn((kw, in_c, out_c), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((out_c,), dtype=dtype, device=flag_gems.device)
    grad_output = torch.randn(
        (olen, batch, out_c), dtype=dtype, device=flag_gems.device
    )

    ref_grad_output = utils.to_reference(grad_output, True)
    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)

    ref_gi, ref_gw, ref_gb = torch.ops.aten.conv_tbc_backward(
        ref_grad_output, ref_inp, ref_weight, ref_bias, pad
    )
    res_gi, res_gw, res_gb = flag_gems.conv_tbc_backward(
        grad_output, inp, weight, bias, pad
    )

    # grad_input / grad_weight accumulate over reduction dims; scale tolerance.
    utils.gems_assert_close(res_gi, ref_gi, dtype, reduce_dim=kw * out_c)
    utils.gems_assert_close(res_gw, ref_gw, dtype, reduce_dim=olen * batch)
    utils.gems_assert_close(res_gb, ref_gb, dtype, reduce_dim=olen * batch)


@pytest.mark.conv_tbc_backward
@pytest.mark.parametrize(
    "shape,needs",
    [
        ((17, 3, 7, 9, 3, 1), (True, True, True)),
        ((13, 3, 13, 7, 5, 2), (False, True, False)),
        ((66, 2, 11, 13, 3, 0), (True, True, True)),
        ((131, 2, 7, 19, 3, 1), (True, True, True)),
        ((134, 2, 9, 7, 1, 0), (True, False, True)),
    ],
)
def test_vtc_conv_tbc(shape, needs):
    from flag_gems.ops.conv_tbc import conv_tbc_vjp

    torch.manual_seed(234)
    t, b, ci, co, k, pad = shape

    def rand(*s):
        return torch.randn(*s, device=flag_gems.device) * 0.25

    args = [rand(t, b, ci), rand(k, ci, co), rand(co)]
    seed = rand(b, t + 2 * pad - k + 1, co).transpose(0, 1)
    before = [x.clone() for x in (*args, seed)]
    points = [x.cpu().double().requires_grad_() for x in args]
    reference = torch.conv_tbc(*points, pad)
    expected = torch.autograd.grad(reference, points, seed.cpu().double().contiguous())

    def check(x, ref):
        diff = (x.cpu().double() - ref.detach()).abs()
        assert diff.norm() <= 3e-6 * ref.norm()
        assert diff.max() <= 1e-5 * ref.abs().max()

    check(flag_gems.conv_tbc(*args, pad), reference)
    for dy in (seed, torch.zeros_like(seed), seed):
        actual = conv_tbc_vjp(dy, *args, pad, needs=needs)
        for use, x, y in zip(needs, actual, expected):
            if not use:
                assert x is None
            elif dy is seed:
                check(x, y)
            else:
                assert torch.count_nonzero(x) == 0
    for x, y in zip((*args, seed), before):
        assert torch.equal(x, y)
