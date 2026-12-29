import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.convolution import _conv_kernel, _convolution_impl
from flag_gems.ops.fill import fill_scalar_
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.vtc_conv import conv_launch, conv_operand, conv_results

logger = logging.getLogger(__name__)
_ASCEND = tl.constexpr(runtime_device.vendor_name == "ascend")
_HYGON = tl.constexpr(runtime_device.vendor_name == "hygon")
_KUNLUNXIN = tl.constexpr(runtime_device.vendor_name == "kunlunxin")


# Imported by the Ascend and MThreads configuration hooks. The generic
# entry below uses the differentiated primal for all activity masks.
_MAX_UNROLLED_REDUCTION = 32
_DIRECT_BLOCK_SIZE = 16


@triton.jit
def _spatial_offset(
    index,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    return index // (D1 * D2) * S0 + (index // D2 % D1) * S1 + (index % D2) * S2


@libentry()
@triton.jit
def _input_gradient_vector(
    GO,
    W,
    DX,
    N: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    GROUPS: tl.constexpr,
    I0: tl.constexpr,
    I1: tl.constexpr,
    I2: tl.constexpr,
    OUTPUT_SHAPE0: tl.constexpr,
    OUTPUT_SHAPE1: tl.constexpr,
    OUTPUT_SHAPE2: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    IS: tl.constexpr,
    OS: tl.constexpr,
    KS: tl.constexpr,
    STRIDE0: tl.constexpr,
    STRIDE1: tl.constexpr,
    STRIDE2: tl.constexpr,
    PAD0: tl.constexpr,
    PAD1: tl.constexpr,
    PAD2: tl.constexpr,
    DIL0: tl.constexpr,
    DIL1: tl.constexpr,
    DIL2: tl.constexpr,
    GS0: tl.constexpr,
    GS1: tl.constexpr,
    GS2: tl.constexpr,
    GS3: tl.constexpr,
    GS4: tl.constexpr,
    WS0: tl.constexpr,
    WS1: tl.constexpr,
    WS2: tl.constexpr,
    WS3: tl.constexpr,
    WS4: tl.constexpr,
    DS0: tl.constexpr,
    DS1: tl.constexpr,
    DS2: tl.constexpr,
    DS3: tl.constexpr,
    DS4: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    ACC: tl.constexpr,
    INDEX: tl.constexpr,
    BM: tl.constexpr,
    BR: tl.constexpr,
    PROGRAM0=None,
):
    m = (tl.program_id(0) if PROGRAM0 is None else PROGRAM0).to(INDEX) * BM + tl.arange(
        0, BM
    )
    spatial = m % IS
    channel = m // IS % CI
    batch = m // (IS * CI)
    group = channel // (CI // GROUPS)
    dest = (
        batch * DS0
        + channel * DS1
        + _spatial_offset(spatial, I0, I1, I2, DS2, DS3, DS4)
    )
    acc = tl.full((BM,), 0, ACC)
    for r in tl.static_range(CO // GROUPS * KS):
        oc = r // KS
        kernel = r % KS
        go_offset = batch * GS0 + (group * (CO // GROUPS) + oc) * GS1
        if TRANSPOSED:
            weight_offset = channel * WS0 + oc * WS1
        else:
            weight_offset = (group * (CO // GROUPS) + oc) * WS0 + (
                channel % (CI // GROUPS)
            ) * WS1
        valid = m < N * CI * IS
        spos = spatial
        kpos = kernel
        for axis in tl.static_range(2, -1, -1):
            size = I0 if axis == 0 else I1 if axis == 1 else I2
            ksize = K0 if axis == 0 else K1 if axis == 1 else K2
            step = STRIDE0 if axis == 0 else STRIDE1 if axis == 1 else STRIDE2
            pad = PAD0 if axis == 0 else PAD1 if axis == 1 else PAD2
            dil = DIL0 if axis == 0 else DIL1 if axis == 1 else DIL2
            osize = (
                OUTPUT_SHAPE0
                if axis == 0
                else OUTPUT_SHAPE1 if axis == 1 else OUTPUT_SHAPE2
            )
            ip = spos % size
            kp = kpos % ksize
            if TRANSPOSED:
                op = ip * step - pad + kp * dil
            else:
                raw = ip + pad - kp * dil
                valid &= raw % step == 0
                op = raw // step
            valid &= (op >= 0) & (op < osize)
            go_offset += op * (GS2 if axis == 0 else GS3 if axis == 1 else GS4)
            weight_offset += kp * (WS2 if axis == 0 else WS3 if axis == 1 else WS4)
            spos = spos // size
            kpos = kpos // ksize
        if _ASCEND and (
            (PAD0 + DIL0 > I0 + OUTPUT_SHAPE0)
            | (PAD1 + DIL1 > I1 + OUTPUT_SHAPE1)
            | (PAD2 + DIL2 > I2 + OUTPUT_SHAPE2)
        ):
            go_offset = tl.where(valid, go_offset, 0)
            weight_offset = tl.where(valid, weight_offset, 0)
        if _HYGON and TRANSPOSED and ACC == tl.float64:
            # Keep FP64 gathers in bounds and discard padded products explicitly.
            go = tl.load(GO + tl.where(valid, go_offset, 0))
            w = tl.load(W + tl.where(valid, weight_offset, 0))
            acc += tl.where(valid, go * w, 0)
        elif _KUNLUNXIN:
            go = tl.load(GO + tl.where(valid, go_offset, tl.zeros_like(go_offset))).to(
                ACC
            )
            w = tl.load(
                W + tl.where(valid, weight_offset, tl.zeros_like(weight_offset))
            ).to(ACC)
            go = tl.where(valid, go, tl.zeros_like(go))
            w = tl.where(valid, w, tl.zeros_like(w))
            acc += go * w
        else:
            go = tl.load(GO + go_offset, valid, 0).to(ACC)
            w = tl.load(W + weight_offset, valid, 0).to(ACC)
            acc += go * w
    tl.store(DX + dest, acc, m < N * CI * IS)


@libentry()
@triton.jit
def _input_gradient(
    GO,
    W,
    DX,
    N: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    GROUPS: tl.constexpr,
    I0: tl.constexpr,
    I1: tl.constexpr,
    I2: tl.constexpr,
    OUTPUT_SHAPE0: tl.constexpr,
    OUTPUT_SHAPE1: tl.constexpr,
    OUTPUT_SHAPE2: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    IS: tl.constexpr,
    OS: tl.constexpr,
    KS: tl.constexpr,
    STRIDE0: tl.constexpr,
    STRIDE1: tl.constexpr,
    STRIDE2: tl.constexpr,
    PAD0: tl.constexpr,
    PAD1: tl.constexpr,
    PAD2: tl.constexpr,
    DIL0: tl.constexpr,
    DIL1: tl.constexpr,
    DIL2: tl.constexpr,
    GS0: tl.constexpr,
    GS1: tl.constexpr,
    GS2: tl.constexpr,
    GS3: tl.constexpr,
    GS4: tl.constexpr,
    WS0: tl.constexpr,
    WS1: tl.constexpr,
    WS2: tl.constexpr,
    WS3: tl.constexpr,
    WS4: tl.constexpr,
    DS0: tl.constexpr,
    DS1: tl.constexpr,
    DS2: tl.constexpr,
    DS3: tl.constexpr,
    DS4: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    ACC: tl.constexpr,
    INDEX: tl.constexpr,
    BM: tl.constexpr,
    BR: tl.constexpr,
    PROGRAM0=None,
):
    # Each program owns its output elements; no floating-point atomics.
    m = (tl.program_id(0) if PROGRAM0 is None else PROGRAM0).to(INDEX) * BM + tl.arange(
        0, BM
    )
    spatial = m % IS
    channel = m // IS % CI
    batch = m // (IS * CI)
    group = channel // (CI // GROUPS)
    dest = batch * DS0 + channel * DS1
    dest += _spatial_offset(spatial, I0, I1, I2, DS2, DS3, DS4)
    acc = tl.full((BM, BR), 0, ACC)
    for start in range(0, CO // GROUPS * KS, BR):
        r = start + tl.arange(0, BR).to(INDEX)
        oc = r // KS
        kernel = r % KS
        go_offset = batch[:, None] * GS0
        go_offset += (group[:, None] * (CO // GROUPS) + oc[None, :]) * GS1
        if TRANSPOSED:
            weight_offset = channel[:, None] * WS0 + oc[None, :] * WS1
        else:
            weight_offset = (group[:, None] * (CO // GROUPS) + oc[None, :]) * WS0
            weight_offset += (channel[:, None] % (CI // GROUPS)) * WS1
        valid = (m[:, None] < N * CI * IS) & (r[None, :] < CO // GROUPS * KS)
        spos = spatial
        kpos = kernel
        for axis in tl.static_range(2, -1, -1):
            ip = spos % (I0 if axis == 0 else I1 if axis == 1 else I2)
            kp = kpos % (K0 if axis == 0 else K1 if axis == 1 else K2)
            if TRANSPOSED:
                op = (
                    ip[:, None]
                    * (STRIDE0 if axis == 0 else STRIDE1 if axis == 1 else STRIDE2)
                    - (PAD0 if axis == 0 else PAD1 if axis == 1 else PAD2)
                    + kp[None, :] * (DIL0 if axis == 0 else DIL1 if axis == 1 else DIL2)
                )
            else:
                raw = (
                    ip[:, None]
                    + (PAD0 if axis == 0 else PAD1 if axis == 1 else PAD2)
                    - kp[None, :] * (DIL0 if axis == 0 else DIL1 if axis == 1 else DIL2)
                )
                valid &= (
                    raw % (STRIDE0 if axis == 0 else STRIDE1 if axis == 1 else STRIDE2)
                    == 0
                )
                op = raw // (
                    STRIDE0 if axis == 0 else STRIDE1 if axis == 1 else STRIDE2
                )
            valid &= (op >= 0) & (
                op
                < (
                    OUTPUT_SHAPE0
                    if axis == 0
                    else OUTPUT_SHAPE1 if axis == 1 else OUTPUT_SHAPE2
                )
            )
            go_offset += op * (GS2 if axis == 0 else GS3 if axis == 1 else GS4)
            weight_offset += kp[None, :] * (
                WS2 if axis == 0 else WS3 if axis == 1 else WS4
            )
            spos = spos // (I0 if axis == 0 else I1 if axis == 1 else I2)
            kpos = kpos // (K0 if axis == 0 else K1 if axis == 1 else K2)
        if _ASCEND and (
            (PAD0 + DIL0 > I0 + OUTPUT_SHAPE0)
            | (PAD1 + DIL1 > I1 + OUTPUT_SHAPE1)
            | (PAD2 + DIL2 > I2 + OUTPUT_SHAPE2)
        ):
            go_offset = tl.where(valid, go_offset, 0)
            weight_offset = tl.where(valid, weight_offset, 0)
        if _KUNLUNXIN:
            go = tl.load(GO + tl.where(valid, go_offset, tl.zeros_like(go_offset))).to(
                ACC
            )
            w = tl.load(
                W + tl.where(valid, weight_offset, tl.zeros_like(weight_offset))
            ).to(ACC)
            go = tl.where(valid, go, tl.zeros_like(go))
            w = tl.where(valid, w, tl.zeros_like(w))
        else:
            go = tl.load(GO + go_offset, valid, 0).to(ACC)
            w = tl.load(W + weight_offset, valid, 0).to(ACC)
        acc += go * w
    tl.store(DX + dest, tl.sum(acc, 1), m < N * CI * IS)


def _normalize_parameter(value, dimensions, name, minimum):
    if not isinstance(value, (tuple, list)) or len(value) not in (1, dimensions):
        raise RuntimeError(f"convolution_backward: invalid {name} length")
    if any(not isinstance(v, int) or isinstance(v, bool) or v < minimum for v in value):
        raise RuntimeError(f"convolution_backward: invalid {name}")
    return tuple(value) * dimensions if len(value) == 1 else tuple(value)


def _empty_gradient(tensor):
    dimensions = tensor.ndim - 2
    if dimensions in (2, 3):
        fmt = torch.channels_last if dimensions == 2 else torch.channels_last_3d
        if tensor.is_contiguous(memory_format=fmt):
            # Allocate the physical layout explicitly: some adapters ignore
            # preserve_format in empty_like, even for a dense strided input.
            storage = torch.empty(
                (tensor.shape[0], *tensor.shape[2:], tensor.shape[1]),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            return storage.permute(0, dimensions + 1, *range(1, dimensions + 1))
    return torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)


def _bounded_input_gradient(
    kernel, grid, block, *, input_numel, input_spatial, reduction_size
):
    # Backend overrides opt in to bound compiler IR from unrolled strided gathers.
    if kernel is _input_gradient_vector and reduction_size > _MAX_UNROLLED_REDUCTION:
        kernel = _input_gradient
        block = _DIRECT_BLOCK_SIZE
        grid = (triton.cdiv(input_numel, block),)
    return kernel, grid, block


def _convolution_backward_impl(
    grad_output,
    input,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
    _outputs=None,
    _input_gradient_config=None,
):
    dimensions = input.ndim - 2
    if (
        dimensions not in (1, 2, 3)
        or weight.ndim != input.ndim
        or grad_output.ndim != input.ndim
    ):
        raise RuntimeError(
            "convolution_backward: expected matching batched 1D/2D/3D tensors"
        )
    if (
        input.layout != torch.strided
        or weight.layout != torch.strided
        or grad_output.layout != torch.strided
    ):
        raise RuntimeError("convolution_backward: expected strided tensors")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise RuntimeError("convolution_backward: expected real floating-point tensors")
    if input.dtype == torch.float64 and not runtime_device.support_fp64:
        raise RuntimeError(
            "convolution_backward: this backend does not support FP64 arithmetic"
        )
    if input.dtype != weight.dtype or input.dtype != grad_output.dtype:
        raise RuntimeError("convolution_backward: dtype mismatch")
    if input.device != weight.device or input.device != grad_output.device:
        raise RuntimeError("convolution_backward: device mismatch")
    if not isinstance(groups, int) or isinstance(groups, bool) or groups <= 0:
        raise RuntimeError("convolution_backward: groups must be positive")
    if len(output_mask) != 3 or any(type(m) is not bool for m in output_mask):
        raise RuntimeError(
            "convolution_backward: output_mask must contain three booleans"
        )
    stride = _normalize_parameter(stride, dimensions, "stride", 1)
    padding = _normalize_parameter(padding, dimensions, "padding", 0)
    dilation = _normalize_parameter(dilation, dimensions, "dilation", 1)
    output_padding = _normalize_parameter(
        output_padding, dimensions, "output_padding", 0
    )
    if any(
        s <= 0 for s in (*input.shape[2:], *weight.shape[2:], *grad_output.shape[2:])
    ):
        raise RuntimeError("convolution_backward: spatial dimensions must be positive")
    if weight.shape[0] < groups or weight.shape[0] % groups:
        raise RuntimeError("convolution_backward: invalid weight channels for groups")
    if transposed:
        channels = weight.shape[1] * groups
        if input.shape[1] != weight.shape[0]:
            raise RuntimeError("convolution_backward: input/weight channel mismatch")
        if any(
            op >= s and op >= d for op, s, d in zip(output_padding, stride, dilation)
        ):
            raise RuntimeError(
                "convolution_backward: output_padding must be smaller than stride or dilation"
            )
    else:
        channels = weight.shape[0]
        if input.shape[1] != weight.shape[1] * groups:
            raise RuntimeError("convolution_backward: input/weight channel mismatch")
        if any(output_padding):
            raise RuntimeError(
                "convolution_backward: ordinary convolution requires zero output_padding"
            )
    spatial = []
    for i, k, s, p, d, op in zip(
        input.shape[2:], weight.shape[2:], stride, padding, dilation, output_padding
    ):
        spatial.append(
            (i - 1) * s - 2 * p + d * (k - 1) + op + 1
            if transposed
            else (i + 2 * p - d * (k - 1) - 1) // s + 1
        )
    # ATen's empty-channel forward keeps the output channel dimension empty.
    if input.shape[1] == 0:
        channels = 0
    if any(s <= 0 for s in spatial) or tuple(grad_output.shape) != (
        input.shape[0],
        channels,
        *spatial,
    ):
        raise RuntimeError(
            "convolution_backward: grad_output shape does not match convolution"
        )
    bias_channels = weight.shape[1] * groups if transposed else weight.shape[0]
    if bias_sizes is not None and tuple(bias_sizes) != (bias_channels,):
        raise RuntimeError("convolution_backward: invalid bias_sizes")
    if _outputs is None:
        dx = _empty_gradient(input) if output_mask[0] else None
        dw = _empty_gradient(weight) if output_mask[1] else None
        db = (
            torch.empty((bias_channels,), dtype=input.dtype, device=input.device)
            if output_mask[2]
            else None
        )
    else:
        for out, shape in zip(_outputs, (input.shape, weight.shape, (bias_channels,))):
            if out.shape != shape:
                out.resize_(shape)
            if any(
                size > 1 and step == 0 for size, step in zip(out.shape, out.stride())
            ):
                raise RuntimeError("convolution_backward.out: overlapping output")
        dx, dw, db = _outputs
    if not any(output_mask):
        return dx, dw, db
    with torch_device_fn.device(input.device):
        if input.numel() == 0 or grad_output.numel() == 0:
            for result in (dx, dw, db):
                if result is not None and result.numel():
                    fill_scalar_(result, 0)
            return dx, dw, db

        dtype = input.dtype
        x, w, g = (conv_operand(t, dtype) for t in (input, weight, grad_output))
        bias = g.new_zeros(bias_channels) if output_mask[2] else None
        serial = torch.are_deterministic_algorithms_enabled()
        grads = None

        def make_launcher(grid):
            def launch(x, w, b, out, *args, **meta):
                nonlocal grads
                # out carries the contiguous stride convention used by g.
                if out.shape != g.shape:
                    raise RuntimeError("inconsistent derivative geometry")
                if serial:
                    meta.update(num_warps=1, SINGLE_TAP=True)
                grads = conv_launch(
                    _conv_kernel,
                    grid,
                    output_mask,
                    x,
                    w,
                    b,
                    g,
                    *args,
                    serial_tiles=serial,
                    **meta,
                )

            return launch

        _convolution_impl(
            x,
            w,
            bias,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            make_launcher=make_launcher,
        )
        result = conv_results(grads, dtype)
        # Return fresh shadows directly wherever their layout already
        # matches. Preserve channels-last and arbitrary out strides.
        values = []
        for dst, src in zip((dx, dw, db), result):
            if dst is None or (_outputs is None and dst.stride() == src.stride()):
                values.append(src)
            else:
                dst.copy_(src)
                values.append(dst)
        return tuple(values)


def convolution_backward(
    grad_output,
    input,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    logger.debug("GEMS CONVOLUTION_BACKWARD")
    return _convolution_backward_impl(
        grad_output,
        input,
        weight,
        bias_sizes,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
    )


def _convolution_backward_out_impl(
    grad_output,
    input,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
    *,
    out0,
    out1,
    out2,
    _input_gradient_config=None,
):
    if not all(output_mask):
        raise RuntimeError(
            "convolution_backward.out: a defined out tensor cannot represent an undefined masked gradient"
        )
    for out in (out0, out1, out2):
        if out.dtype != input.dtype or out.device != input.device:
            raise RuntimeError("convolution_backward.out: output dtype/device mismatch")
    outputs = (out0, out1, out2)
    inputs = (grad_output, input, weight)
    aliases = any(
        torch._C._is_alias_of(out, tensor) for out in outputs for tensor in inputs
    )
    aliases |= any(
        torch._C._is_alias_of(outputs[i], outputs[j])
        for i in range(3)
        for j in range(i)
    )
    if not aliases:
        # Write directly into independent destinations; preserve their strides.
        return _convolution_backward_impl(
            grad_output,
            input,
            weight,
            bias_sizes,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            output_mask,
            _outputs=outputs,
            _input_gradient_config=_input_gradient_config,
        )
    # Aliased outputs retain ATen's compute-first, copy-afterwards semantics.
    results = _convolution_backward_impl(
        grad_output,
        input,
        weight,
        bias_sizes,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
        _input_gradient_config=_input_gradient_config,
    )
    for out, result in zip((out0, out1, out2), results):
        if result is not None:
            if out.shape != result.shape:
                out.resize_(result.shape)
            if result.numel():
                if any(
                    size > 1 and step == 0
                    for size, step in zip(out.shape, out.stride())
                ):
                    raise RuntimeError("convolution_backward.out: overlapping output")
                out.copy_(result)
    return out0, out1, out2


def convolution_backward_out(
    grad_output,
    input,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
    *,
    out0,
    out1,
    out2,
):
    logger.debug("GEMS CONVOLUTION_BACKWARD_OUT")
    return _convolution_backward_out_impl(
        grad_output,
        input,
        weight,
        bias_sizes,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
        out0=out0,
        out1=out1,
        out2=out2,
    )
