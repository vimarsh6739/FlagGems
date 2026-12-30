import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.binary_cross_entropy_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_binary_cross_entropy_backward(shape, dtype, reduction):
    # Create inputs: self is probability (in (0,1)), target is binary labels
    # Use rand to generate values in (0, 1) - required for BCE backward
    self = torch.rand(shape, dtype=dtype, device=flag_gems.device)
    # Avoid exact 0 or 1 values to prevent division by zero
    self = torch.clamp(self, 1e-4, 1 - 1e-4)
    target = torch.randint(0, 2, shape, dtype=dtype, device=flag_gems.device).to(
        dtype=dtype
    )
    grad_output = torch.ones_like(self)

    ref_self = utils.to_reference(self, True)
    ref_target = utils.to_reference(target, True)

    ref_out = torch.ops.aten.binary_cross_entropy_backward(
        torch.ones_like(ref_self),
        ref_self,
        ref_target,
        None,
        reduction,
    )
    res_out = flag_gems.binary_cross_entropy_backward(
        grad_output, self, target, None, reduction
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.binary_cross_entropy_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_binary_cross_entropy_backward_weighted(shape, dtype, reduction):
    # Test with weight tensor
    # Use rand to generate values in (0, 1) - required for BCE backward
    self = torch.rand(shape, dtype=dtype, device=flag_gems.device)
    # Avoid exact 0 or 1 values to prevent division by zero
    self = torch.clamp(self, 1e-4, 1 - 1e-4)
    target = torch.randint(0, 2, shape, dtype=dtype, device=flag_gems.device).to(
        dtype=dtype
    )
    weight = torch.rand(shape, dtype=dtype, device=flag_gems.device)
    grad_output = torch.ones_like(self)

    ref_self = utils.to_reference(self, True)
    ref_target = utils.to_reference(target, True)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.ops.aten.binary_cross_entropy_backward(
        torch.ones_like(ref_self),
        ref_self,
        ref_target,
        ref_weight,
        reduction,
    )
    res_out = flag_gems.binary_cross_entropy_backward(
        grad_output, self, target, weight, reduction
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.binary_cross_entropy_backward
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_bce_vjp(dtype):
    from flag_gems.ops.binary_cross_entropy import bce_vjp

    x = (torch.rand(37, 43, device=flag_gems.device) * 0.75 + 0.125).to(dtype)
    target = torch.rand_like(x)
    weight = None
    point = x.cpu().double().requires_grad_()
    gold = torch.nn.functional.binary_cross_entropy(
        point,
        target.cpu().double(),
        weight=None if weight is None else weight.cpu().double(),
        reduction="none",
    )
    y = flag_gems.binary_cross_entropy(x, target, weight, 0)
    torch.testing.assert_close(y.cpu(), gold.to(dtype))
    dy = torch.randn_like(y)
    for g in (dy, torch.zeros_like(y), dy):
        expected = torch.autograd.grad(
            gold, point, g.cpu().double(), retain_graph=True
        )[0]
        dx = bce_vjp(g, x, target)
        torch.testing.assert_close(dx.cpu(), expected.to(dtype))


@pytest.mark.binary_cross_entropy_backward
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_bce_weight_vjp(dtype):
    from flag_gems.ops.binary_cross_entropy import bce_weight_vjp

    x = (torch.rand(37, 43, device=flag_gems.device) * 0.75 + 0.125).to(dtype)
    target = torch.rand_like(x)
    weight = torch.rand_like(x)
    point = x.cpu().double().requires_grad_()
    gold = torch.nn.functional.binary_cross_entropy(
        point,
        target.cpu().double(),
        weight=None if weight is None else weight.cpu().double(),
        reduction="none",
    )
    y = flag_gems.binary_cross_entropy(x, target, weight, 0)
    torch.testing.assert_close(y.cpu(), gold.to(dtype))
    dy = torch.randn_like(y)
    for g in (dy, torch.zeros_like(y), dy):
        expected = torch.autograd.grad(
            gold, point, g.cpu().double(), retain_graph=True
        )[0]
        dx = bce_weight_vjp(g, x, target, weight)
        torch.testing.assert_close(dx.cpu(), expected.to(dtype))


@pytest.mark.binary_cross_entropy_backward
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_bce_sum_vjp(dtype):
    from flag_gems.ops.binary_cross_entropy import bce_sum_vjp

    x = (torch.rand(37, 43, device=flag_gems.device) * 0.75 + 0.125).to(dtype)
    target = torch.rand_like(x)
    weight = None
    point = x.cpu().double().requires_grad_()
    gold = torch.nn.functional.binary_cross_entropy(
        point,
        target.cpu().double(),
        weight=None if weight is None else weight.cpu().double(),
        reduction="sum",
    )
    y = flag_gems.binary_cross_entropy(x, target, weight, 2)
    torch.testing.assert_close(y.cpu(), gold.to(dtype))
    dy = torch.randn_like(y)
    original = dy.clone()
    for g in (dy, torch.zeros_like(y), -dy, dy):
        expected = torch.autograd.grad(
            gold, point, g.cpu().double(), retain_graph=True
        )[0]
        dx = bce_sum_vjp(g, x, target)
        assert torch.equal(dy, original)
        torch.testing.assert_close(dx.cpu(), expected.to(dtype))


@pytest.mark.binary_cross_entropy_backward
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_bce_weight_sum_vjp(dtype):
    from flag_gems.ops.binary_cross_entropy import bce_weight_sum_vjp

    x = (torch.rand(37, 43, device=flag_gems.device) * 0.75 + 0.125).to(dtype)
    target = torch.rand_like(x)
    weight = torch.rand_like(x)
    point = x.cpu().double().requires_grad_()
    gold = torch.nn.functional.binary_cross_entropy(
        point,
        target.cpu().double(),
        weight=None if weight is None else weight.cpu().double(),
        reduction="sum",
    )
    y = flag_gems.binary_cross_entropy(x, target, weight, 2)
    torch.testing.assert_close(y.cpu(), gold.to(dtype))
    dy = torch.randn_like(y)
    original = dy.clone()
    for g in (dy, torch.zeros_like(y), -dy, dy):
        expected = torch.autograd.grad(
            gold, point, g.cpu().double(), retain_graph=True
        )[0]
        dx = bce_weight_sum_vjp(g, x, target, weight)
        assert torch.equal(dy, original)
        torch.testing.assert_close(dx.cpu(), expected.to(dtype))
