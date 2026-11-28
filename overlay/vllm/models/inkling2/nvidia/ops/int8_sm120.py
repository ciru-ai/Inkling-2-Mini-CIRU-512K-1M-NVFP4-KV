# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM120 per-row INT8 linear kernels (16x finer precision than FP8 at identical 1 byte/weight):
- M <= 16 (decode/verify): W8A16 Split-K + PDL Triton GEMV (2x less weight DRAM
  bandwidth, zero activation quant error, BF16 Tensor Core MMA + FP32 acc).
- M > 16 (prefill/batch): Rowwise dynamic INT8 + native SM120 INT8 Tensor Cores
  via torch._int_mm (exact INT32 accumulation, 419 TOPS = 2x BF16 TFLOPS).
"""

import os

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

MAX_GEMV_M = 16
_BN = 32
_BK = 256


@torch.no_grad()
def quantize_weight_int8_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] bf16/fp16/fp32 weight to contiguous per-row symmetric INT8."""
    w_f32 = w.float()
    amax = w_f32.abs().amax(dim=1).clamp_min(1e-8)
    scale = (amax / 127.0).contiguous()  # [N] float32
    w_i8 = torch.round(w_f32 / scale[:, None]).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return w_i8, scale


@triton.jit
def _int8_gemv_kernel(
    X,
    W,
    WScale,
    B,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w)
    w_sc = tl.load(WScale + cols, cols < N, other=0.0)
    acc = acc * w_sc[None, :]
    if HAS_BIAS:
        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _int8_gemv_splitk_kernel(
    X,
    W,
    Partials,
    M,
    N,
    K,
    SX,
    SW,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    tiles_k = tl.cdiv(K, BK)
    tiles_per_split = tl.cdiv(tiles_k, SPLIT_K)
    t_start = pid_k * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, tiles_k)
    acc = tl.zeros((MP, BN), tl.float32)
    for t in range(t_start, t_end):
        ks = t * BK + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w)
    base = pid_k.to(tl.int64) * M * N
    tl.store(
        Partials + base + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _int8_gemv_splitk_reduce_kernel(
    Partials,
    WScale,
    B,
    Y,
    M,
    N,
    SY,
    SPLIT_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    mn = tl.full((), M, tl.int64) * N
    acc = tl.load(Partials + row * N + cols, mask, other=0.0)
    for s in tl.static_range(1, SPLIT_K):
        acc += tl.load(Partials + s * mn + row * N + cols, mask, other=0.0)
    w_sc = tl.load(WScale + cols, mask, other=0.0)
    acc = acc * w_sc
    if HAS_BIAS:
        acc += tl.load(B + cols, mask, other=0).to(tl.float32)
    tl.store(Y + row * SY + cols, acc.to(Y.dtype.element_ty), mask)


@triton.jit
def _quant_act_int8_rowwise_kernel(
    X,
    XI8,
    XScale,
    K,
    SX,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    x = tl.load(X + row * SX + cols, mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-8)
    scale = amax * (1.0 / 127.0)
    q = tl.extra.cuda.libdevice.rint(x * (127.0 / amax))
    q = tl.clamp(q, -127.0, 127.0).to(tl.int8)
    tl.store(XI8 + row * K + cols, q, mask)
    tl.store(XScale + row, scale)


@triton.jit
def _dequant_i32_to_out_kernel(
    Acc,
    XScale,
    WScale,
    B,
    Out,
    M,
    N,
    SOut,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    val = tl.load(Acc + row * N + cols, mask, other=0).to(tl.float32)
    xs = tl.load(XScale + row)
    ws = tl.load(WScale + cols, mask, other=0.0)
    y = val * (xs * ws)
    if HAS_BIAS:
        y += tl.load(B + cols, mask, other=0.0).to(tl.float32)
    tl.store(Out + row * SOut + cols, y.to(Out.dtype.element_ty), mask)


def _choose_split_k(n: int, k: int) -> int:
    if k < 1024:
        return 1
    n_ctas = triton.cdiv(n, _BN)
    sms = num_compute_units()
    if n_ctas >= sms:
        return 1
    target = sms * 2
    max_tiles = triton.cdiv(k, _BK)
    for sk in (2, 4, 8):
        if n_ctas * sk >= target and sk <= max_tiles:
            return sk
    return min(8, max(1, max_tiles // 2))


def sm12x_w8a16_int8_gemv(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    assert m <= MAX_GEMV_M
    n = w_i8.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=out_dtype or x.dtype)
    if m:
        split_k = _choose_split_k(n, k)
        if split_k == 1:
            _int8_gemv_kernel[(triton.cdiv(n, _BN),)](
                x2,
                w_i8,
                w_scale,
                bias,
                out,
                m,
                n,
                k,
                x2.stride(0),
                w_i8.stride(0),
                out.stride(0),
                HAS_BIAS=bias is not None,
                BN=_BN,
                BK=_BK,
                MP=16,
                num_warps=4,
                num_stages=3,
                launch_pdl=True,
            )
        else:
            partials = torch.empty((split_k, m, n), device=x.device, dtype=torch.float32)
            _int8_gemv_splitk_kernel[(triton.cdiv(n, _BN), split_k)](
                x2,
                w_i8,
                partials,
                m,
                n,
                k,
                x2.stride(0),
                w_i8.stride(0),
                SPLIT_K=split_k,
                BN=_BN,
                BK=_BK,
                MP=16,
                num_warps=4,
                num_stages=3,
                launch_pdl=True,
            )
            _int8_gemv_splitk_reduce_kernel[(triton.cdiv(n, 256), m)](
                partials,
                w_scale,
                bias,
                out,
                m,
                n,
                out.stride(0),
                SPLIT_K=split_k,
                HAS_BIAS=bias is not None,
                BLOCK=256,
                num_warps=4,
                launch_pdl=True,
            )
    return out.view(*lead, n)


def sm12x_int8_linear(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    n = w_i8.shape[0]
    target_dtype = out_dtype or x.dtype
    if m == 0:
        if out is None:
            return torch.empty((*lead, n), device=x.device, dtype=target_dtype)
        return out.view(*lead, n)
    if m <= MAX_GEMV_M:
        return sm12x_w8a16_int8_gemv(x, w_i8, w_scale, bias=bias, out_dtype=target_dtype, out=out)

    # Large M (prefill / large batch): dynamic rowwise INT8 + torch._int_mm (419 TOPS INT8 Tensor Cores!)
    # torch._int_mm requires M > 16 and K, N multiples of 8 (K is always 2304/3072/4096/6912, N multiple of 8).
    x_i8 = torch.empty((m, k), device=x.device, dtype=torch.int8)
    x_scale = torch.empty((m,), device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(k)
    _quant_act_int8_rowwise_kernel[(m,)](
        x2,
        x_i8,
        x_scale,
        k,
        x2.stride(0),
        BLOCK=block,
        num_warps=8 if block >= 2048 else 4,
    )
    pad_n = (-n) % 8
    w_use = w_i8 if pad_n == 0 else torch.nn.functional.pad(w_i8, (0, 0, 0, pad_n))
    acc_i32 = torch._int_mm(x_i8, w_use.t())
    if pad_n:
        acc_i32 = acc_i32[:, :n].contiguous()
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=target_dtype)
    _dequant_i32_to_out_kernel[(triton.cdiv(n, 256), m)](
        acc_i32,
        x_scale,
        w_scale,
        bias if bias is not None else w_scale,
        out,
        m,
        n,
        out.stride(0),
        HAS_BIAS=bias is not None,
        BLOCK_N=256,
        num_warps=4,
    )
    return out.view(*lead, n)


class SM120INT8Linear(torch.nn.Module):
    """Drop-in per-row INT8 replacement for BF16 Linear (W8A16 decode, INT8 Tensor Core prefill)."""

    def __init__(self, orig: torch.nn.Module, *, return_bias: bool = True) -> None:
        super().__init__()
        self.return_bias = return_bias
        w_i8, w_scale = quantize_weight_int8_per_row(orig.weight.data)
        self.register_buffer("w_i8", w_i8)
        self.register_buffer("w_scale", w_scale)
        bias = getattr(orig, "bias", None)
        if bias is not None:
            self.register_buffer("bias_buf", bias.data.contiguous())
        else:
            self.bias_buf = None
        self.output_sizes = getattr(orig, "output_sizes", None)
        self.input_size = getattr(orig, "input_size", orig.weight.shape[1])
        self.output_size = getattr(orig, "output_size", orig.weight.shape[0])

    def forward(self, x: torch.Tensor):
        out = sm12x_int8_linear(x, self.w_i8, self.w_scale, bias=self.bias_buf)
        return (out, None) if self.return_bias else out
