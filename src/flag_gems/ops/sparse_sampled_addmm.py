import logging
import math

import torch
import triton
import triton.language as tl
import vtc

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import accumulation_dtype, contiguous_cast

logger = logging.getLogger(__name__)


_SAMPLED_ADDMM_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


def _broadcast_sparse_csr(input, shape):
    if input.shape == shape:
        return torch.sparse_csr_tensor(
            input.crow_indices().clone(),
            input.col_indices().clone(),
            input.values().clone(),
            size=input.shape,
            dtype=input.dtype,
            device=input.device,
        )
    if input.dim() != 2 or shape[-2:] != input.shape:
        raise RuntimeError(
            f"sparse_sampled_addmm: Cannot broadcast CSR tensor of shape "
            f"{tuple(input.shape)} to {tuple(shape)}"
        )
    M, N = input.shape
    batch_shape = shape[:-2]
    B = math.prod(batch_shape)
    nnz = input._nnz()

    crow = (
        input.crow_indices()
        .unsqueeze(0)
        .expand(B, M + 1)
        .reshape(batch_shape + (M + 1,))
        .contiguous()
    )
    col = (
        input.col_indices()
        .unsqueeze(0)
        .expand(B, nnz)
        .reshape(batch_shape + (nnz,))
        .contiguous()
    )
    val = (
        input.values()
        .unsqueeze(0)
        .expand(B, nnz)
        .reshape(batch_shape + (nnz,))
        .contiguous()
    )
    return torch.sparse_csr_tensor(
        crow, col, val, size=shape, dtype=input.dtype, device=input.device
    )


@libentry()
@triton.jit
def _csr_value_index_kernel(
    crow_ptr,
    col_ptr,
    idx_ptr,
    M,
    N,
    nnz_per_batch,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0)
    b = pid // M
    r = pid % M

    crow_base = crow_ptr + b.to(tl.int64) * (M + 1)
    row_start = tl.load(crow_base + r).to(tl.int64)
    row_end = tl.load(crow_base + r + 1).to(tl.int64)

    col_base = col_ptr + b.to(tl.int64) * nnz_per_batch
    out_base = idx_ptr + b.to(tl.int64) * M * N + r.to(tl.int64) * N

    for start in range(row_start, row_end, BLOCK):
        e = start + tl.arange(0, BLOCK)
        mask = e < row_end
        c = tl.load(col_base + e, mask=mask, other=0)
        tl.store(out_base + c, e.to(tl.int32), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def sparse_sampled_addmm_kernel(
    mat1_ptr,
    mat2_ptr,
    idx_ptr,
    val_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    nnz_per_batch,
    stride_mat1_b,
    stride_mat1_m,
    stride_mat1_k,
    stride_mat2_b,
    stride_mat2_k,
    stride_mat2_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FP64: tl.constexpr,
    MANUAL_DOT: tl.constexpr,
    DENSE_OUT=None,
    PRODUCT: tl.constexpr = True,
):
    pid = ext.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = tl.cdiv(M, BLOCK_M) * num_pid_n
    b = pid // num_tiles
    tile_id = pid % num_tiles
    pid_m = tile_id // num_pid_n
    pid_n = tile_id % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    b64 = b.to(tl.int64)
    offs_m64 = offs_m.to(tl.int64)
    offs_n64 = offs_n.to(tl.int64)
    tile_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_dtype)
    if PRODUCT:
        a_ptrs = (
            mat1_ptr
            + b64 * stride_mat1_b
            + offs_m[:, None] * stride_mat1_m
            + offs_k[None, :] * stride_mat1_k
        )
        b_ptrs = (
            mat2_ptr
            + b64 * stride_mat2_b
            + offs_k[:, None] * stride_mat2_k
            + offs_n[None, :] * stride_mat2_n
        )

        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_K),
                other=0.0,
            )
            b_val = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < K - k * BLOCK_K) & (offs_n[None, :] < N),
                other=0.0,
            )
            if IS_FP64:
                if MANUAL_DOT:
                    acc += tl.sum(a[:, :, None] * b_val[None, :, :], axis=1)
                else:
                    acc += tl.dot(a, b_val, allow_tf32=False)
            else:
                acc += tl.dot(a, b_val, out_dtype=tl.float32, allow_tf32=False)
            a_ptrs += BLOCK_K * stride_mat1_k
            b_ptrs += BLOCK_K * stride_mat2_k

        idx = tl.load(
            idx_ptr + b64 * M * N + offs_m64[:, None] * N + offs_n64[None, :],
            mask=tile_mask,
            other=-1,
        )
        sampled_mask = idx >= 0

        if DENSE_OUT is not None:
            acc = tl.where(sampled_mask, acc, 0.0)
    # The original caller stores in place on the sparse pattern.
    # ATen also accepts dense cotangents, including off-pattern entries
    # for the additive input. Express the same primal on a dense grid
    # with a masked product and a separate write-only output.
    if DENSE_OUT is not None:
        val_offs = b64 * M * N + offs_m64[:, None] * N + offs_n64[None, :]
        sampled_mask = tile_mask
    else:
        val_offs = b64 * nnz_per_batch + idx.to(tl.int64)
    old = tl.load(val_ptr + val_offs, mask=sampled_mask, other=0.0)
    new = alpha * acc + beta * old.to(acc_dtype)
    if DENSE_OUT is not None:
        tl.store(DENSE_OUT + val_offs, new.to(old.dtype), mask=sampled_mask)
    else:
        tl.store(val_ptr + val_offs, new.to(old.dtype), mask=sampled_mask)


def _dot_block(size, max_block):
    return max(16, min(triton.next_power_of_2(size), max_block))


def _sparse_sampled_addmm_impl(input, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    if input.layout != torch.sparse_csr:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected input to have sparse csr layout, "
            f"but got {input.layout}"
        )
    if mat1.layout != torch.strided:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected mat1 to have strided layout, "
            f"but got {mat1.layout}"
        )
    if mat2.layout != torch.strided:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected mat2 to have strided layout, "
            f"but got {mat2.layout}"
        )
    if out is not None and out.layout != torch.sparse_csr:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected out to have sparse csr layout, "
            f"but got {out.layout}"
        )

    if input.dtype not in _SAMPLED_ADDMM_DTYPES:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected input to be floating-point, "
            f"but got {input.dtype}"
        )
    if input.dtype != mat1.dtype or input.dtype != mat2.dtype:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected all inputs to have the same dtype, "
            f"but got input={input.dtype}, mat1={mat1.dtype}, mat2={mat2.dtype}"
        )

    if input.dense_dim() != 0:
        raise RuntimeError("sparse_sampled_addmm: Expected non-hybrid input tensor")
    if out is not None and out.dense_dim() != 0:
        raise RuntimeError("sparse_sampled_addmm: Expected non-hybrid out tensor")

    if mat1.dim() < 2 or mat2.dim() < 2:
        raise RuntimeError(
            "sparse_sampled_addmm: Expected mat1 and mat2 to be at least 2-D matrices"
        )

    batch_dims = mat1.shape[:-2]
    M, K = mat1.shape[-2:]
    N = mat2.shape[-1]

    if mat2.shape[:-2] != batch_dims:
        raise RuntimeError(
            "sparse_sampled_addmm: Expected mat1 and mat2 to have the same batch size"
        )
    if input.dim() > 2 and input.shape[:-2] != batch_dims:
        raise RuntimeError(
            "sparse_sampled_addmm: Expected input and mat1 to have the same batch size"
        )
    if input.shape[-2] != M or input.shape[-1] != N:
        raise RuntimeError(
            "sparse_sampled_addmm: input.shape[-2:] must match (M, N) of mat1 @ mat2"
        )
    if mat2.shape[-2] != K:
        raise RuntimeError(
            "sparse_sampled_addmm: mat1 and mat2 shapes cannot be multiplied"
        )

    out_shape = batch_dims + (M, N)
    B = math.prod(batch_dims) if batch_dims else 1

    nnz_per_batch = input._nnz()
    nnz = nnz_per_batch * B

    if out is None:
        out = _broadcast_sparse_csr(input, out_shape)
    else:
        if out.shape != out_shape:
            raise RuntimeError(
                f"sparse_sampled_addmm: Expected out shape {out_shape}, got {out.shape}"
            )
        if out._nnz() != nnz_per_batch:
            raise RuntimeError(
                f"sparse_sampled_addmm: Expected out nnz per batch {nnz_per_batch}, "
                f"got {out._nnz()}"
            )
        if out is not input:
            out.copy_(_broadcast_sparse_csr(input, out_shape))

    if mat1.numel() == 0 or mat2.numel() == 0 or nnz == 0 or alpha == 0.0 or K == 0:
        out.values().mul_(beta)
        return out

    mat1_f = mat1.contiguous().reshape(B, M, K)
    mat2_f = mat2.contiguous().reshape(B, K, N)
    val_f = out.values().reshape(B * nnz_per_batch)
    crow_2d = out.crow_indices().reshape(B, M + 1).contiguous()
    col_2d = out.col_indices().reshape(B, nnz_per_batch).contiguous()

    idx_map = torch.full((B, M * N), -1, dtype=torch.int32, device=input.device)

    BLOCK_M = _dot_block(M, 64)
    BLOCK_N = _dot_block(N, 64)
    BLOCK_K = _dot_block(K, 32)

    manual_dot = input.dtype == torch.float64 and runtime_device.vendor_name == "metax"
    if manual_dot:
        BLOCK_M = min(BLOCK_M, 16)
        BLOCK_N = min(BLOCK_N, 16)
        BLOCK_K = min(BLOCK_K, 16)

    grid_fill = (B * M,)
    grid = (B * triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)

    logger.debug(
        "GEMS SPARSE_SAMPLED_ADDMM, [shape info]: batch=%s, M=%s, N=%s, K=%s, "
        "nnz=%s, BLOCK_M=%s, BLOCK_N=%s, BLOCK_K=%s",
        B,
        M,
        N,
        K,
        nnz,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
    )

    with torch_device_fn.device(input.device):
        _csr_value_index_kernel[grid_fill](
            crow_2d,
            col_2d,
            idx_map,
            M,
            N,
            nnz_per_batch,
            BLOCK=256,
        )
        sparse_sampled_addmm_kernel[grid](
            mat1_f,
            mat2_f,
            idx_map,
            val_f,
            alpha,
            beta,
            M,
            N,
            K,
            nnz_per_batch,
            mat1_f.stride(0),
            mat1_f.stride(1),
            mat1_f.stride(2),
            mat2_f.stride(0),
            mat2_f.stride(1),
            mat2_f.stride(2),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            IS_FP64=input.dtype == torch.float64,
            MANUAL_DOT=manual_dot,
            num_warps=4,
        )

    return out


@triton.jit
def _csr_grad_dense_kernel(
    Crow,
    Col,
    Values,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    NNZ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) % M
    batch = tl.program_id(0) // M
    start = tl.load(Crow + batch * (M + 1) + row)
    end = tl.load(Crow + batch * (M + 1) + row + 1)
    for offset in range(start, end, BLOCK):
        entry = offset + tl.arange(0, BLOCK)
        col = tl.load(Col + batch * NNZ + entry, entry < end, other=0)
        value = tl.load(Values + batch * NNZ + entry, entry < end, other=0)
        tl.store(Out + (batch * M + row) * N + col, value, entry < end)


@triton.jit
def _pack_csr_values_kernel(
    Crow,
    Col,
    Grad,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    NNZ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) % M
    batch = tl.program_id(0) // M
    start = tl.load(Crow + batch * (M + 1) + row)
    end = tl.load(Crow + batch * (M + 1) + row + 1)
    for offset in range(start, end, BLOCK):
        entry = offset + tl.arange(0, BLOCK)
        col = tl.load(Col + batch * NNZ + entry, entry < end, other=0)
        ptr = (batch * M + row) * N + col
        value = tl.load(Grad + ptr, entry < end, other=0)
        tl.store(Out + batch * NNZ + entry, value, entry < end)


def _grad_to_dense(grad):
    if grad.layout == torch.strided:
        return grad.contiguous()
    if grad.layout != torch.sparse_csr:
        raise RuntimeError(
            "sparse_sampled_addmm backward expects dense or CSR gradients"
        )
    dense = torch.zeros(grad.shape, dtype=grad.dtype, device=grad.device)
    rows, cols = grad.shape[-2:]
    batches = math.prod(grad.shape[:-2])
    if rows and grad._nnz() and batches:
        with torch_device_fn.device(grad.device):
            _csr_grad_dense_kernel[(batches * rows,)](
                grad.crow_indices().contiguous(),
                grad.col_indices().contiguous(),
                grad.values().contiguous(),
                dense,
                rows,
                cols,
                grad._nnz(),
                BLOCK=256,
            )
    return dense


def _sampled_vjp(grad, input, mat1, mat2, beta, alpha, needs):
    from flag_gems.ops.sum import sum_dim

    rows, cols = grad.shape[-2:]
    batches = math.prod(grad.shape[:-2])
    k = mat1.shape[-1]
    nnz = input._nnz()
    product = bool(alpha != 0 and k and nnz and any(needs[1:3]))
    acc = accumulation_dtype(mat1.dtype)
    seed = contiguous_cast(_grad_to_dense(grad).resolve_neg(), acc)
    # The additive argument is affine. Zero is a valid evaluation
    # point independent of the sparse entries and the incoming seed.
    bias = torch.zeros_like(seed)
    left = contiguous_cast(mat1.resolve_neg(), acc).reshape(batches, rows, k)
    right = contiguous_cast(mat2.resolve_neg(), acc).reshape(batches, k, cols)
    points = (bias, left, right)
    active = (needs[0], product and needs[1], product and needs[2])
    shadows = [torch.zeros_like(x) if use else None for x, use in zip(points, needs)]
    if rows and cols and batches and any(active):
        if product:
            pattern = _broadcast_sparse_csr(input, grad.shape)
            idx = torch.full(
                (batches, rows * cols), -1, dtype=torch.int32, device=seed.device
            )
            _csr_value_index_kernel[(batches * rows,)](
                pattern.crow_indices().contiguous(),
                pattern.col_indices().contiguous(),
                idx,
                rows,
                cols,
                nnz,
                BLOCK=256,
            )
        names = tuple(
            n for n, use in zip(("val_ptr", "mat1_ptr", "mat2_ptr"), active) if use
        )
        args = [
            vtc.Duplicated(x, d) if use else vtc.Const(x)
            for x, d, use in zip(points, shadows, active)
        ]
        if product and any(
            x.untyped_storage().data_ptr() == seed.untyped_storage().data_ptr()
            for x in (left, right)
        ):
            seed = seed.clone()
        manual = acc == torch.float64 and runtime_device.vendor_name == "metax"
        # Bound both live dot results and the sparse scatter in a
        # product VJP. A bias-only launch does not build either dot.
        side = 16 if product else (32 if acc == torch.float64 else 64)
        bm, bn, bk = (
            _dot_block(i, 16 if manual else maximum)
            for i, maximum in ((rows, side), (cols, side), (k, 32))
        )
        grid = (batches * triton.cdiv(rows, bm) * triton.cdiv(cols, bn),)
        reverse = vtc.autodiff(
            sparse_sampled_addmm_kernel.jit_function,
            fast_math=True,
            zeroed_grad_args=names,
        )
        reverse[grid](
            args[1] if product else None,
            args[2] if product else None,
            vtc.Const(idx) if product else None,
            args[0],
            alpha if product else 0.0,
            beta,
            rows,
            cols,
            k,
            nnz,
            *left.stride(),
            *right.stride(),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            IS_FP64=acc == torch.float64,
            MANUAL_DOT=manual,
            DENSE_OUT=vtc.DuplicatedNoNeed.from_seed(seed),
            PRODUCT=product,
            num_warps=4,
            num_stages=1,
        )
    db, dl, dr = shadows
    if db is not None:
        if input.ndim == 2 and grad.ndim > 2:
            db = sum_dim(db, list(range(grad.ndim - 2)))
        elif grad.layout == torch.sparse_csr:
            # Keep the incoming support, even if it differs from input.
            values = torch.empty(
                grad.values().shape, device=db.device, dtype=input.dtype
            )
            if values.numel():
                _pack_csr_values_kernel[(batches * rows,)](
                    grad.crow_indices().contiguous(),
                    grad.col_indices().contiguous(),
                    db,
                    values,
                    rows,
                    cols,
                    grad._nnz(),
                    BLOCK=256,
                )
            db = torch.sparse_csr_tensor(
                grad.crow_indices(), grad.col_indices(), values, size=grad.shape
            )
        if db.layout == torch.strided:
            db = contiguous_cast(db, input.dtype)
    return (
        db,
        contiguous_cast(dl, mat1.dtype).reshape(mat1.shape) if dl is not None else None,
        contiguous_cast(dr, mat2.dtype).reshape(mat2.shape) if dr is not None else None,
    )


class _SparseSampledAddmm(torch.autograd.Function):
    """sparse_sampled_addmm backward matching ATen: the sparse input's values
    receive beta * grad_output.values(); the dense mat1/mat2 receive
    alpha * (grad sampled to the sparsity pattern) @ other.T products."""

    @staticmethod
    def forward(ctx, input, mat1, mat2, beta, alpha):
        ctx.save_for_backward(input, mat1, mat2)
        ctx.beta = beta
        ctx.alpha = alpha
        return _sparse_sampled_addmm_impl(input, mat1, mat2, beta=beta, alpha=alpha)

    @staticmethod
    def backward(ctx, grad_output):
        with torch_device_fn.device(grad_output.device):
            grads = _sampled_vjp(
                grad_output,
                *ctx.saved_tensors,
                ctx.beta,
                ctx.alpha,
                ctx.needs_input_grad[:3],
            )
        return (*grads, None, None)


def sparse_sampled_addmm(input, mat1, mat2, *, beta=1.0, alpha=1.0):
    logger.debug("GEMS SPARSE_SAMPLED_ADDMM")
    if torch.is_grad_enabled() and (
        (
            torch.is_tensor(input)
            and input.requires_grad
            and input.layout == torch.sparse_csr
        )
        or (torch.is_tensor(mat1) and mat1.requires_grad)
        or (torch.is_tensor(mat2) and mat2.requires_grad)
    ):
        return _SparseSampledAddmm.apply(input, mat1, mat2, beta, alpha)
    return _sparse_sampled_addmm_impl(input, mat1, mat2, beta=beta, alpha=alpha)


def sparse_sampled_addmm_out(input, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    logger.debug("GEMS SPARSE_SAMPLED_ADDMM_OUT")
    if out is None:
        raise TypeError("sparse_sampled_addmm(): out must be provided for out variant")
    return _sparse_sampled_addmm_impl(
        input, mat1, mat2, beta=beta, alpha=alpha, out=out
    )
