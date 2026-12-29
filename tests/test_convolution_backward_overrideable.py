import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Restricted dtype list: the generator limits the tested precisions for numerical-stability reasons (see worktree).
FLOAT_DTYPES = [torch.float16, torch.float32]


PADDINGS = [0, 1]


# shape = (input_shape, weight_shape, groups)
SHAPE_CONV = [
    ((1, 2, 5, 5), (1, 2, 3, 3), 1),
    ((2, 3, 9, 9), (4, 3, 3, 3), 1),
    ((32, 8, 8, 8), (32, 8, 2, 2), 1),
    ((2, 4, 7, 7), (6, 2, 3, 3), 2),
]


STRIDES = [1, 2]


# output_mask selects which of (grad_input, grad_weight, grad_bias) are computed.
# Include partial masks so the False branches (a skipped gradient returns None) are
# exercised, not just the all-True case.
OUTPUT_MASKS = [
    [True, True, True],
    [True, False, False],
    [False, True, False],
    [False, False, True],
    [True, True, False],
]


def _make_inputs(shape, kernel, groups, stride, padding, dtype):
    torch.backends.cudnn.allow_tf32 = False
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    # Forward to determine grad_output shape.
    ref_out = torch.nn.functional.conv2d(
        ref_inp, ref_weight, bias=None, stride=stride, padding=padding, groups=groups
    )
    grad_out = torch.randn(ref_out.shape, dtype=dtype, device=flag_gems.device)
    ref_grad_out = utils.to_reference(grad_out, True)
    return inp, weight, grad_out, ref_inp, ref_weight, ref_grad_out


@pytest.mark.convolution_backward_overrideable
@pytest.mark.parametrize("shape, kernel, groups", SHAPE_CONV)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("output_mask", OUTPUT_MASKS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_convolution_backward_overrideable(
    shape, kernel, groups, stride, padding, output_mask, dtype
):
    inp, weight, grad_out, ref_inp, ref_weight, ref_grad_out = _make_inputs(
        shape, kernel, groups, stride, padding, dtype
    )

    stride_t = [stride, stride]
    padding_t = [padding, padding]
    dilation_t = [1, 1]
    output_padding = [0, 0]

    # Reference via the well-defined aten::convolution_backward.
    ref_gi, ref_gw, ref_gb = torch.ops.aten.convolution_backward(
        ref_grad_out,
        ref_inp,
        ref_weight,
        [weight.shape[0]],
        stride_t,
        padding_t,
        dilation_t,
        False,
        output_padding,
        groups,
        output_mask,
    )

    res_gi, res_gw, res_gb = flag_gems.convolution_backward_overrideable(
        grad_out,
        inp,
        weight,
        stride_t,
        padding_t,
        dilation_t,
        False,
        output_padding,
        groups,
        output_mask,
    )

    # A False entry in output_mask means that gradient is skipped and returned as None.
    if output_mask[0]:
        utils.gems_assert_close(res_gi, ref_gi, dtype, reduce_dim=weight.shape[2])
    else:
        assert res_gi is None
    if output_mask[1]:
        utils.gems_assert_close(res_gw, ref_gw, dtype, reduce_dim=weight.shape[0])
    else:
        assert res_gw is None
    if output_mask[2]:
        utils.gems_assert_close(res_gb, ref_gb, dtype, reduce_dim=grad_out.shape[0])
    else:
        assert res_gb is None


@pytest.mark.convolution_backward_overrideable_out
@pytest.mark.parametrize("shape, kernel, groups", SHAPE_CONV)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("output_mask", OUTPUT_MASKS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_convolution_backward_overrideable_out(
    shape, kernel, groups, stride, padding, output_mask, dtype
):
    inp, weight, grad_out, ref_inp, ref_weight, ref_grad_out = _make_inputs(
        shape, kernel, groups, stride, padding, dtype
    )

    stride_t = [stride, stride]
    padding_t = [padding, padding]
    dilation_t = [1, 1]
    output_padding = [0, 0]

    ref_gi, ref_gw, ref_gb = torch.ops.aten.convolution_backward(
        ref_grad_out,
        ref_inp,
        ref_weight,
        [weight.shape[0]],
        stride_t,
        padding_t,
        dilation_t,
        False,
        output_padding,
        groups,
        output_mask,
    )

    out0 = torch.empty_like(inp)
    out1 = torch.empty_like(weight)
    out2 = torch.empty(weight.shape[0], dtype=dtype, device=flag_gems.device)

    res_gi, res_gw, res_gb = flag_gems.convolution_backward_overrideable_out(
        grad_out,
        inp,
        weight,
        stride_t,
        padding_t,
        dilation_t,
        False,
        output_padding,
        groups,
        output_mask,
        out0=out0,
        out1=out1,
        out2=out2,
    )

    # The .out variant always returns the provided out tensors; only the gradients
    # selected by output_mask are written, so compare just those.
    if output_mask[0]:
        utils.gems_assert_close(res_gi, ref_gi, dtype, reduce_dim=weight.shape[2])
    if output_mask[1]:
        utils.gems_assert_close(res_gw, ref_gw, dtype, reduce_dim=weight.shape[0])
    if output_mask[2]:
        utils.gems_assert_close(res_gb, ref_gb, dtype, reduce_dim=grad_out.shape[0])


@pytest.mark.convolution_backward_overrideable
@pytest.mark.parametrize("ci,groups", [(3, 2), (17, 1)])
@pytest.mark.parametrize(
    "mask",
    [
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
        (False, False, False),
    ],
)
def test_vtc_overrideable(ci, groups, mask):
    x = torch.randn(2, groups * ci, 7, 9, device=flag_gems.device).transpose(-1, -2)
    w = torch.randn(6, ci, 2, 3, device=x.device).transpose(-1, -2)
    b = torch.randn(6, device=x.device)
    args = (x, w, b)
    points = [t.detach().cpu().double().requires_grad_() for t in args]
    st, pad, dl = (2, 1), (1, 1), (1, 2)
    params = (st, pad, dl, False, (0, 0), groups)
    y = flag_gems.convolution_overrideable(x, w, b, *params)
    ref = torch.nn.functional.conv2d(*points, st, pad, dl, groups)
    torch.testing.assert_close(y.cpu().double(), ref, rtol=2e-5, atol=2e-5)
    g = torch.randn_like(y)
    for seed in (g, torch.zeros_like(g), -g, g):
        old = seed.clone()
        actual = flag_gems.convolution_backward_overrideable(seed, x, w, *params, mask)
        expect = torch.autograd.grad(
            ref, points, seed.cpu().double(), retain_graph=True
        )
        for use, r, e in zip(mask, actual, expect):
            if use:
                torch.testing.assert_close(r.cpu().double(), e, rtol=2e-5, atol=2e-5)
            else:
                assert r is None
        assert torch.equal(seed, old)
        for t, point in zip(args, points):
            assert torch.equal(t.cpu().double(), point)
