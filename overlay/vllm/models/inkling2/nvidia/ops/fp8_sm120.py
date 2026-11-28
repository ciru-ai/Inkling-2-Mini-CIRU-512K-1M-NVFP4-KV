# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM120 per-row FP8 E4M3 linear kernels:
- M <= 16 (decode/verify): W8A16 Split-K + PDL Triton GEMV (2x less weight DRAM
  bandwidth, zero activation quantization error, native PTX e4m3x2->f16x2).
- M > 16 (prefill/batch): Rowwise dynamic FP8 + native SM120 FP8 Tensor Cores
  via torch._scaled_mm (2x BF16 TFLOPS).
"""

import os

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

MAX_GEMV_M = 16
_BN = 32
_BK = 256


@torch.no_grad()
def quantize_weight_fp8_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] bf16/fp16/fp32 weight to contiguous per-row E4M3 FP8."""
    w_f32 = w.float()
    amax = w_f32.abs().amax(dim=1).clamp_min(1e-8)
    scale = (amax / 448.0).contiguous()  # [N] float32
    w_fp8 = (w_f32 / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, scale


@triton.jit
def _load_w_fp8_as_f16(W, cols, k0, SW, N, K, BK: tl.constexpr):
    """Load [BK, BN] transposed E4M3 weight tile using uint16 pairs + PTX cvt.rn.f16x2.e4m3x2."""
    half = tl.arange(0, BK // 2)
    ks_pair = (k0 // 2) + half
    w_u16 = tl.load(
        W.to(tl.pointer_type(tl.uint16))
        + cols[:, None].to(tl.int64) * (SW // 2)
        + ks_pair[None, :],
        mask=(cols[:, None] < N) & (ks_pair[None, :] < (K // 2)),
        other=0,
        eviction_policy="evict_first",
    )
    lo, hi = tl.inline_asm_elementwise(
        "{ .reg .b32 pair; cvt.rn.f16x2.e4m3x2 pair, $2; mov.b32 {$0, $1}, pair; }",
        "=h,=h,h",
        [w_u16],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=1,
    )
    # [BN, BK] -> transpose to [BK, BN]
    return tl.trans(tl.interleave(lo, hi))


@triton.jit
def _fp8_gemv_kernel(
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
        w = _load_w_fp8_as_f16(W, cols, k0, SW, N, K, BK)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        ).to(tl.float16)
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
def _fp8_gemv_splitk_kernel(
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
        k0 = t * BK
        ks = k0 + tl.arange(0, BK)
        w = _load_w_fp8_as_f16(W, cols, k0, SW, N, K, BK)
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        ).to(tl.float16)
        acc += tl.dot(x, w)
    base = pid_k.to(tl.int64) * M * N
    tl.store(
        Partials + base + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _fp8_gemv_splitk_reduce_kernel(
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
def _quant_act_fp8_rowwise_kernel(
    X,
    XFp8,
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
    scale = amax * (1.0 / 448.0)
    q = tl.clamp(x * (448.0 / amax), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(XFp8 + row * K + cols, q, mask)
    tl.store(XScale + row, scale)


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


def sm12x_w8a16_fp8_gemv(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    assert m <= MAX_GEMV_M and k % 2 == 0
    n = w_fp8.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=out_dtype or x.dtype)
    if m:
        split_k = _choose_split_k(n, k)
        if split_k == 1:
            _fp8_gemv_kernel[(triton.cdiv(n, _BN),)](
                x2,
                w_fp8,
                w_scale,
                bias,
                out,
                m,
                n,
                k,
                x2.stride(0),
                w_fp8.stride(0),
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
            _fp8_gemv_splitk_kernel[(triton.cdiv(n, _BN), split_k)](
                x2,
                w_fp8,
                partials,
                m,
                n,
                k,
                x2.stride(0),
                w_fp8.stride(0),
                SPLIT_K=split_k,
                BN=_BN,
                BK=_BK,
                MP=16,
                num_warps=4,
                num_stages=3,
                launch_pdl=True,
            )
            _fp8_gemv_splitk_reduce_kernel[(triton.cdiv(n, 256), m)](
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


def sm12x_fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    target_dtype = out_dtype or x.dtype
    if m == 0:
        if out is None:
            return torch.empty((*lead, w_fp8.shape[0]), device=x.device, dtype=target_dtype)
        return out.view(*lead, w_fp8.shape[0])
    if m <= MAX_GEMV_M:
        return sm12x_w8a16_fp8_gemv(x, w_fp8, w_scale, bias=bias, out_dtype=target_dtype, out=out)
    if os.getenv("INKLING_SM120_FP8_W8A16_ALL", "0") == "1":
        w_bf16 = (w_fp8.to(torch.float32) * w_scale[:, None]).to(x2.dtype)
        res = torch.nn.functional.linear(x2, w_bf16, bias)
        if target_dtype != res.dtype:
            res = res.to(target_dtype)
        if out is not None:
            out.copy_(res)
            return out.view(*lead, w_fp8.shape[0])
        return res.view(*lead, w_fp8.shape[0])
    # Large M (prefill / big batch): dynamic rowwise FP8 + Blackwell sm_120 FP8 Tensor Cores
    x_fp8 = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    x_scale = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(k)
    _quant_act_fp8_rowwise_kernel[(m,)](
        x2,
        x_fp8,
        x_scale,
        k,
        x2.stride(0),
        BLOCK=block,
        num_warps=8 if block >= 2048 else 4,
    )
    # torch._scaled_mm requires N (and K) divisible by 16 and contiguous tensors
    n = w_fp8.shape[0]
    pad_n = (-n) % 16
    w_use = w_fp8
    ws_use = w_scale
    b_use = bias
    if pad_n:
        w_use = torch.nn.functional.pad(w_fp8, (0, 0, 0, pad_n))
        ws_use = torch.nn.functional.pad(w_scale, (0, pad_n), value=1.0)
        if b_use is not None:
            b_use = torch.nn.functional.pad(b_use, (0, pad_n))
    mm_dtype = torch.bfloat16 if target_dtype == torch.float32 else target_dtype
    res = torch._scaled_mm(
        x_fp8,
        w_use.t(),
        scale_a=x_scale,
        scale_b=ws_use.view(1, -1),
        bias=b_use if mm_dtype == torch.bfloat16 else None,
        out_dtype=mm_dtype,
        use_fast_accum=True,
    )
    if pad_n:
        res = res[:, :n]
    if target_dtype == torch.float32:
        res = res.float()
        if bias is not None:
            res = res + bias.float()
    if out is not None:
        out.copy_(res)
        return out.view(*lead, w_fp8.shape[0])
    return res.view(*lead, w_fp8.shape[0])


class SM120FP8Linear(torch.nn.Module):
    """Drop-in per-row FP8 E4M3 replacement for a BF16 Linear (W8A16 decode, scaled_mm prefill)."""

    def __init__(self, orig: torch.nn.Module, *, return_bias: bool = True) -> None:
        super().__init__()
        self.return_bias = return_bias
        w_fp8, w_scale = quantize_weight_fp8_per_row(orig.weight.data)
        self.register_buffer("w_fp8", w_fp8)
        self.register_buffer("w_scale", w_scale)
        bias = getattr(orig, "bias", None)
        if bias is not None:
            self.register_buffer("bias_buf", bias.data.contiguous())
        else:
            self.bias_buf = None
        # Keep non-weight metadata attributes accessible if needed
        self.output_sizes = getattr(orig, "output_sizes", None)
        self.input_size = getattr(orig, "input_size", orig.weight.shape[1])
        self.output_size = getattr(orig, "output_size", orig.weight.shape[0])

    def forward(self, x: torch.Tensor):
        out = sm12x_fp8_linear(x, self.w_fp8, self.w_scale, bias=self.bias_buf)
        return (out, None) if self.return_bias else out
