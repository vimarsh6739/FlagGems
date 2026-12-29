import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

REAL_DTYPES = list(utils.FLOAT_DTYPES)

# ``torch.linalg.cross`` has no standalone ATen backward op; the gradient is
# produced by the autograd.Function attached to the FlagGems forward wrapper.
# The reference below is the plain PyTorch autograd path over an independent
# set of leaf tensors.


def _atol(dtype):
    if dtype == torch.float16:
        return 1e-2
    if dtype == torch.bfloat16:
        return 2e-2
    return 1e-4


def _tensors(input_shape, other_shape, dtype):
    input = torch.randn(input_shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    out_shape = torch.broadcast_shapes(input_shape, other_shape)
    grad = torch.randn(out_shape, dtype=dtype, device=flag_gems.device)
    return input, other, grad


def _reference_grads(ref_input, ref_other, ref_grad, dim, needs):
    leaves = []
    if needs[0]:
        ref_input = ref_input.detach().clone().requires_grad_(True)
        leaves.append(ref_input)
    if needs[1]:
        ref_other = ref_other.detach().clone().requires_grad_(True)
        leaves.append(ref_other)
    out = torch.linalg.cross(ref_input, ref_other, dim=dim)
    grads = iter(torch.autograd.grad(out, leaves, grad_outputs=ref_grad))
    grad_input = next(grads) if needs[0] else None
    grad_other = next(grads) if needs[1] else None
    return grad_input, grad_other


def _gems_grads(input, other, grad, dim, needs):
    leaves = []
    if needs[0]:
        input = input.detach().clone().requires_grad_(True)
        leaves.append(input)
    if needs[1]:
        other = other.detach().clone().requires_grad_(True)
        leaves.append(other)
    out = flag_gems.linalg_cross(input, other, dim=dim)
    grads = iter(torch.autograd.grad(out, leaves, grad_outputs=grad))
    grad_input = next(grads) if needs[0] else None
    grad_other = next(grads) if needs[1] else None
    return grad_input, grad_other


@pytest.mark.linalg_cross_backward
@pytest.mark.parametrize("dtype", REAL_DTYPES)
@pytest.mark.parametrize(
    "input_shape,other_shape,dim",
    [
        ((3, 4), (3, 4), 0),
        ((2, 3, 4), (1, 3, 4), 1),
        ((2, 4, 3), (1, 4, 3), 2),
        ((2, 3, 4), (1, 3, 4), -2),
        ((1, 3), (5, 3), -1),
        ((2, 4, 3), (2, 4, 3), -1),
        ((2, 4, 3, 5), (1, 4, 3, 5), 2),
    ],
)
def test_linalg_cross_backward(input_shape, other_shape, dim, dtype):
    input, other, grad = _tensors(input_shape, other_shape, dtype)
    upcast = flag_gems.vendor_name == "ascend" and dtype == torch.bfloat16
    ref_input = utils.to_reference(input.clone(), upcast=upcast)
    ref_other = utils.to_reference(other.clone(), upcast=upcast)
    ref_grad = grad.to(ref_input.device, ref_input.dtype)

    ref_grad_input, ref_grad_other = _reference_grads(
        ref_input, ref_other, ref_grad, dim, (True, True)
    )
    grad_input, grad_other = _gems_grads(input, other, grad, dim, (True, True))

    utils.gems_assert_close(grad_input, ref_grad_input, dtype, atol=_atol(dtype))
    utils.gems_assert_close(grad_other, ref_grad_other, dtype, atol=_atol(dtype))


@pytest.mark.linalg_cross_backward
@pytest.mark.parametrize("dtype", REAL_DTYPES)
@pytest.mark.parametrize("needs", [(True, False), (False, True)])
def test_linalg_cross_backward_partial_grad(needs, dtype):
    # A non-differentiable operand must not need a gradient, and the remaining
    # operand must still receive the exact same value as the full reference.
    input, other, grad = _tensors((2, 3, 4), (1, 3, 4), dtype)
    ref_input = utils.to_reference(input.clone())
    ref_other = utils.to_reference(other.clone())
    ref_grad = grad.to(ref_input.device, ref_input.dtype)

    ref_grad_input, ref_grad_other = _reference_grads(
        ref_input, ref_other, ref_grad, 1, needs
    )
    grad_input, grad_other = _gems_grads(input, other, grad, 1, needs)

    atol = _atol(dtype)
    if needs[0]:
        utils.gems_assert_close(grad_input, ref_grad_input, dtype, atol=atol)
        assert grad_other is None
    else:
        utils.gems_assert_close(grad_other, ref_grad_other, dtype, atol=atol)
        assert grad_input is None


@pytest.mark.linalg_cross_backward
@pytest.mark.parametrize("dtype", REAL_DTYPES)
def test_linalg_cross_backward_noncontiguous(dtype):
    input = torch.randn((2, 4, 3), dtype=dtype, device=flag_gems.device).transpose(1, 2)
    other = torch.randn((1, 4, 3), dtype=dtype, device=flag_gems.device).transpose(1, 2)
    grad = torch.randn((2, 3, 4), dtype=dtype, device=flag_gems.device)

    ref_input = utils.to_reference(input.clone())
    ref_other = utils.to_reference(other.clone())
    ref_grad = grad.to(ref_input.device, ref_input.dtype)

    ref_grad_input, ref_grad_other = _reference_grads(
        ref_input, ref_other, ref_grad, 1, (True, True)
    )
    grad_input, grad_other = _gems_grads(input, other, grad, 1, (True, True))

    atol = _atol(dtype)
    utils.gems_assert_close(grad_input, ref_grad_input, dtype, atol=atol)
    utils.gems_assert_close(grad_other, ref_grad_other, dtype, atol=atol)


@pytest.mark.linalg_cross_backward
@pytest.mark.parametrize("n", [4096, 16384])
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-4), (torch.float16, 2e-1)])
def test_linalg_cross_backward_large_reduction(n, dtype, atol):
    # Broadcasting over a long axis accumulates one rounded cross-product per
    # element, so the low-precision case needs a wider absolute tolerance.
    input_shape, other_shape, dim = (n, 3, 4), (1, 3, 4), 1
    input, other, grad = _tensors(input_shape, other_shape, dtype)
    ref_input = utils.to_reference(input.clone())
    ref_other = utils.to_reference(other.clone())
    ref_grad = grad.to(ref_input.device, ref_input.dtype)

    ref_grad_input, ref_grad_other = _reference_grads(
        ref_input, ref_other, ref_grad, dim, (True, True)
    )
    grad_input, grad_other = _gems_grads(input, other, grad, dim, (True, True))

    utils.gems_assert_close(grad_input, ref_grad_input, dtype, atol=atol)
    utils.gems_assert_close(grad_other, ref_grad_other, dtype, atol=atol)


@pytest.mark.linalg_cross_backward
def test_linalg_cross_backward_empty():
    input, other, grad = _tensors((0, 3), (1, 3), torch.float32)
    ref_input = utils.to_reference(input.clone())
    ref_other = utils.to_reference(other.clone())
    ref_grad = grad.to(ref_input.device, ref_input.dtype)

    ref_grad_input, ref_grad_other = _reference_grads(
        ref_input, ref_other, ref_grad, -1, (True, True)
    )
    grad_input, grad_other = _gems_grads(input, other, grad, -1, (True, True))

    assert grad_input.shape == input.shape
    assert grad_other.shape == other.shape
    utils.gems_assert_close(grad_input, ref_grad_input, torch.float32)
    utils.gems_assert_close(grad_other, ref_grad_other, torch.float32)


COMPLEX_DTYPES = [torch.complex64]
if flag_gems.runtime.device.support_fp64:
    COMPLEX_DTYPES.append(torch.complex128)
if not utils.complex_is_supported:
    COMPLEX_DTYPES = []


@pytest.mark.linalg_cross_backward
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize(
    "input_shape,other_shape,dim",
    [((2, 3, 4), (1, 3, 4), 1), ((2, 4, 3), (2, 4, 3), -1)],
)
def test_linalg_cross_backward_complex(input_shape, other_shape, dim, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "aten::linalg_cross device reference aborts on complex input "
            "(topsatenLinalgCross: data type not support)"
        )
    input, other, grad = _tensors(input_shape, other_shape, dtype)
    ref_input = utils.to_reference(input.clone())
    ref_other = utils.to_reference(other.clone())
    ref_grad = grad.to(ref_input.device, ref_input.dtype)

    ref_grad_input, ref_grad_other = _reference_grads(
        ref_input, ref_other, ref_grad, dim, (True, True)
    )
    grad_input, grad_other = _gems_grads(input, other, grad, dim, (True, True))

    utils.gems_assert_close(grad_input, ref_grad_input, dtype, atol=1e-4)
    utils.gems_assert_close(grad_other, ref_grad_other, dtype, atol=1e-4)


@pytest.mark.linalg_cross_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_linalg_cross_backward_reused_graph_unaligned_gradient(dtype):
    # One immutable forward graph receives two different runtime gradients;
    # the second is contiguous but its pointer is deliberately unaligned.
    shape = (17, 3)
    x = torch.randn(shape, device=flag_gems.device, dtype=dtype, requires_grad=True)
    y = torch.randn(shape, device=flag_gems.device, dtype=dtype, requires_grad=True)
    rx = utils.to_reference(x.detach().clone()).requires_grad_()
    ry = utils.to_reference(y.detach().clone()).requires_grad_()
    out = flag_gems.linalg_cross(x, y)
    ref_out = torch.linalg.cross(rx, ry)
    for offset in (0, 1):
        storage = torch.randn(x.numel() + offset, device=x.device, dtype=dtype)
        grad = storage[offset:].reshape(shape)
        actual = torch.autograd.grad(out, (x, y), grad, retain_graph=True)
        expected = torch.autograd.grad(
            ref_out, (rx, ry), utils.to_reference(grad), retain_graph=True
        )
        for got, want in zip(actual, expected):
            utils.gems_assert_close(got, want, dtype, atol=_atol(dtype))


@pytest.mark.linalg_cross_backward
@pytest.mark.parametrize(
    "shape1,shape2,dim,is_complex",
    [
        ((263, 3), (263, 3), -1, False),
        ((3, 263), (3, 263), 0, False),
        ((7, 3, 41), (7, 3, 41), 1, False),
        ((1, 3), (263, 3), 1, False),
        ((3, 263), (3, 263), 0, True),
        ((7, 3, 41), (7, 3, 41), 1, True),
        ((1, 3), (263, 3), 1, True),
        ((263, 3), (263, 3), -1, True),
    ],
)
@pytest.mark.parametrize("needs", [(True, True), (True, False), (False, True)])
def test_linalg_cross_vtc(shape1, shape2, dim, is_complex, needs):
    from flag_gems.ops.linalg_cross import linalg_cross_primal_vjp

    dtype = torch.complex64 if is_complex else torch.float32
    wide = torch.complex128 if is_complex else torch.float64
    x, y = (
        torch.randn(shape, dtype=dtype, device=flag_gems.device)
        for shape in (shape1, shape2)
    )
    a, b = (v.cpu().to(wide).requires_grad_() for v in (x, y))
    ref = torch.linalg.cross(a, b, dim=dim)
    got = flag_gems.linalg_cross(x, y, dim=dim)
    torch.testing.assert_close(got.cpu(), ref.to(dtype))
    g = torch.randn_like(got).conj()
    before = g.clone()
    for seed in (g, torch.zeros_like(g), g):
        dxs = linalg_cross_primal_vjp(seed, x, y, dim, needs)
        gold = torch.autograd.grad(ref, (a, b), seed.cpu().to(wide), retain_graph=True)
        for actual, want, need in zip(dxs, gold, needs):
            if need:
                torch.testing.assert_close(
                    actual.cpu(), want.to(dtype), rtol=1e-5, atol=1e-5
                )
            else:
                assert actual is None
    assert (
        torch.equal(before, g)
        and torch.equal(a, x.cpu().to(wide))
        and torch.equal(b, y.cpu().to(wide))
    )


@pytest.mark.linalg_cross_backward
def test_linalg_cross_vtc_unpacked():
    from flag_gems.ops.linalg_cross import (
        _linalg_cross_complex_kernel,
        linalg_cross_unpacked_vjp,
    )

    x, y, g = (
        torch.randn(263, 3, device=flag_gems.device, dtype=torch.complex64)
        for _ in range(3)
    )
    a, b = (v.cpu().to(torch.complex128).requires_grad_() for v in (x, y))
    ref = torch.linalg.cross(a, b)
    out = torch.empty_like(x)
    _linalg_cross_complex_kernel[(2,)](
        *(torch.view_as_real(t) for t in (x, y, out)), 263, 256
    )
    torch.testing.assert_close(out.cpu(), ref.to(x.dtype))
    gold = torch.autograd.grad(ref, (a, b), g.cpu().to(torch.complex128))
    for got, want in zip(linalg_cross_unpacked_vjp(g, x, y), gold):
        torch.testing.assert_close(got.cpu(), want.to(x.dtype))
