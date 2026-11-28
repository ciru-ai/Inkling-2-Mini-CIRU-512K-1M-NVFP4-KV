"""Convert Inkling-2-Mini-Unbound-v3 coda layers (L20-23) from MXFP8 to
Exhaustive E4M3-Optimal Blackwell NVFP4 (-1.91 GB VRAM, 2x coda bandwidth).

Produces a 100% native ModelOpt/Inkling2 NVFP4 checkpoint drop-in compatible
with vLLM Inkling2QuantConfig and Blackwell sm_120 FP4 Tensor Cores.
"""
import argparse
import json
import os
import shutil
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

E2M1_VALS = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
)


def dequant_mxfp8_layer(w_fp8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Exact MXFP8 (E4M3 + E8M0 block-32) dequant to float32 on GPU."""
    # Match _dequant_e4m3 in ops/moe_sm120.py
    exp = scale_u8.to(torch.int32)
    bits = torch.where(exp == 0, torch.tensor(0x00400000, device=exp.device, dtype=torch.int32), exp << 23)
    scales = bits.view(torch.float32)  # [E, N, K//32]
    w_f32 = w_fp8.to(torch.float32)
    E, N, K = w_f32.shape
    return (w_f32.view(E, N, K // 32, 32) * scales.unsqueeze(-1)).view(E, N, K)


def quantize_e2m1_rtne(x: torch.Tensor):
    """Exact round-to-nearest-even E2M1 matching PTX cvt.rn.satfinite.e2m1x2.f32.
    Returns (code_u8 [...,] in 0..15, val_f32 [...,]).
    """
    sign = (x < 0).to(torch.uint8)
    a = x.abs()
    # Exact RTNE boundaries matching ops/nvfp4.py _e2m1:
    # <=0.25 -> 0 (0.0), <0.75 -> 1 (0.5), <=1.25 -> 2 (1.0), <1.75 -> 3 (1.5),
    # <=2.5  -> 4 (2.0), <3.5  -> 5 (3.0), <=5.0  -> 6 (4.0), >5.0 -> 7 (6.0)
    code = torch.zeros_like(sign)
    code = torch.where(a > 0.25, torch.tensor(1, dtype=torch.uint8, device=x.device), code)
    code = torch.where(a >= 0.75, torch.tensor(2, dtype=torch.uint8, device=x.device), code)
    code = torch.where(a > 1.25, torch.tensor(3, dtype=torch.uint8, device=x.device), code)
    code = torch.where(a >= 1.75, torch.tensor(4, dtype=torch.uint8, device=x.device), code)
    code = torch.where(a > 2.50, torch.tensor(5, dtype=torch.uint8, device=x.device), code)
    code = torch.where(a >= 3.50, torch.tensor(6, dtype=torch.uint8, device=x.device), code)
    code = torch.where(a > 5.00, torch.tensor(7, dtype=torch.uint8, device=x.device), code)
    lut = E2M1_VALS.to(x.device)
    val = lut[code.long()]
    val = torch.where(sign != 0, -val, val)
    return code | (sign << 3), val


@torch.no_grad()
def quantize_tensor_optimal_nvfp4(w_f32: torch.Tensor, search_lo: int = -4, search_hi: int = 16):
    """Exhaustive E4M3 neighborhood search per 16-element block on GPU.

    Args:
        w_f32: [E, N, K] float32 weights on CUDA
    Returns:
        packed_u8: [E, N, K//2] uint8
        scales_fp8: [E, N, K//16] float8_e4m3fn
        w_amax: [E] float32
        denom: [1] float32 (2688.0)
        stats: dict with MSE / SNR comparison
    """
    device = w_f32.device
    E, N, K = w_f32.shape
    assert K % 16 == 0
    G = K // 16
    denom_val = 2688.0  # 6.0 * 448.0, identical to L0-19

    # Positive E4M3 lookup table: uint8 codes 0..126 -> float32 (monotonic!)
    e4m3_u8 = torch.arange(127, dtype=torch.uint8, device=device)
    e4m3_f32 = e4m3_u8.view(torch.float8_e4m3fn).to(torch.float32)

    w_amax = w_f32.abs().amax(dim=(1, 2)).clamp_min(1e-6)  # [E]
    packed_out = torch.empty((E, N, K // 2), dtype=torch.uint8, device=device)
    scales_out = torch.empty((E, N, G), dtype=torch.float8_e4m3fn, device=device)

    tot_sq = 0.0
    err_std6 = 0.0
    err_46 = 0.0
    err_opt = 0.0

    # Process 16 experts per chunk to keep peak VRAM tiny (< 2 GB)
    chunk_e = 16
    for e0 in range(0, E, chunk_e):
        e1 = min(E, e0 + chunk_e)
        we = w_f32[e0:e1]  # [Ce, N, K]
        Ce = e1 - e0
        outer = (w_amax[e0:e1] / denom_val).view(Ce, 1, 1)  # [Ce, 1, 1]
        blocks = we.view(Ce, N, G, 16)
        tot_sq += float((blocks * blocks).sum().item())

        bmax = blocks.abs().amax(dim=-1)  # [Ce, N, G]
        # Base E4M3 scale for amax / 6.0
        s6_fp8 = (bmax / (6.0 * outer)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
        c0 = s6_fp8.view(torch.uint8).to(torch.int32)  # [Ce, N, G] in 0..126

        # Baseline 1: standard amax/6
        s6_eff = (s6_fp8.to(torch.float32) * outer).unsqueeze(-1)
        inv6 = torch.where(s6_eff > 0, 1.0 / s6_eff, torch.zeros_like(s6_eff))
        _, q6 = quantize_e2m1_rtne(blocks * inv6)
        mse6 = ((blocks - q6 * s6_eff) ** 2).sum(dim=-1)
        err_std6 += float(mse6.sum().item())

        # Baseline 2: fouroversix (amax/6 vs amax/4)
        s4_fp8 = (bmax / (4.0 * outer)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
        s4_eff = (s4_fp8.to(torch.float32) * outer).unsqueeze(-1)
        inv4 = torch.where(s4_eff > 0, 1.0 / s4_eff, torch.zeros_like(s4_eff))
        _, q4 = quantize_e2m1_rtne(blocks * inv4)
        mse4 = ((blocks - q4 * s4_eff) ** 2).sum(dim=-1)
        err_46 += float(torch.minimum(mse6, mse4).sum().item())

        # Exhaustive E4M3 neighborhood search: c0 + delta for delta in [search_lo .. search_hi]
        best_mse = torch.full((Ce, N, G), float("inf"), dtype=torch.float32, device=device)
        best_c = c0.clone()
        for delta in range(search_lo, search_hi + 1):
            cand_c = (c0 + delta).clamp(0, 126)
            # Zero block stays 0
            cand_c = torch.where(bmax == 0, torch.zeros_like(cand_c), cand_c)
            s_cand = e4m3_f32[cand_c] * outer  # [Ce, N, G]
            s_eff = s_cand.unsqueeze(-1)
            inv = torch.where(s_eff > 0, 1.0 / s_eff, torch.zeros_like(s_eff))
            _, q = quantize_e2m1_rtne(blocks * inv)
            mse = ((blocks - q * s_eff) ** 2).sum(dim=-1)
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_c = torch.where(better, cand_c, best_c)

        err_opt += float(best_mse.sum().item())

        # Final quantize & pack with best_c
        best_s_u8 = best_c.to(torch.uint8)
        scales_out[e0:e1] = best_s_u8.view(torch.float8_e4m3fn)
        s_best_eff = (e4m3_f32[best_c] * outer).unsqueeze(-1)
        inv_best = torch.where(s_best_eff > 0, 1.0 / s_best_eff, torch.zeros_like(s_best_eff))
        codes, _ = quantize_e2m1_rtne(blocks * inv_best)  # [Ce, N, G, 16] uint8 (0..15)
        pairs = codes.view(Ce, N, K // 2, 2)
        packed_out[e0:e1] = pairs[..., 0] | (pairs[..., 1] << 4)

    import math
    snr6 = 10.0 * math.log10(tot_sq / max(err_std6, 1e-30))
    snr46 = 10.0 * math.log10(tot_sq / max(err_46, 1e-30))
    snropt = 10.0 * math.log10(tot_sq / max(err_opt, 1e-30))
    mse_drop = 100.0 * (1.0 - err_opt / max(err_std6, 1e-30))
    stats = {
        "snr_std6_db": snr6,
        "snr_46_db": snr46,
        "snr_opt_db": snropt,
        "mse_drop_vs_std6_pct": mse_drop,
        "mse_drop_vs_46_pct": 100.0 * (1.0 - err_opt / max(err_46, 1e-30)),
    }
    denom = torch.tensor([denom_val], dtype=torch.float32, device=device)
    return packed_out.cpu(), scales_out.cpu(), w_amax.cpu(), denom.cpu(), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/srv/ssd/intel/llm/models/Inkling-2-Mini-Unbound-v3")
    ap.add_argument("--dst", default="/srv/ssd/intel/llm/models/Inkling-2-Mini-Unbound-v3-Blackwell-NVFP4")
    ap.add_argument("--layers", default="20,21,22,23")
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",")]
    os.makedirs(args.dst, exist_ok=True)

    # Copy/symlink small metadata files
    for fname in os.listdir(args.src):
        if fname in ("model-00001-of-00001.safetensors", "hf_quant_config.json", "model.safetensors.index.json", ".cache"):
            continue
        sp = os.path.join(args.src, fname)
        dp = os.path.join(args.dst, fname)
        if os.path.exists(dp) or os.path.islink(dp):
            if os.path.isdir(dp) and not os.path.islink(dp):
                shutil.rmtree(dp)
            else:
                os.unlink(dp)
        if os.path.isdir(sp):
            shutil.copytree(sp, dp)
        else:
            shutil.copy2(sp, dp)

    src_st = os.path.join(args.src, "model-00001-of-00001.safetensors")
    t0 = time.perf_counter()
    print(f"Loading {src_st} ...", flush=True)
    tensors = {}
    with safe_open(src_st, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        keys = list(f.keys())
        skip_keys = set()
        for lid in layers:
            for proj in ("w13", "w2"):
                skip_keys.add(f"model.llm.layers.{lid}.mlp.experts.{proj}_weight")
                skip_keys.add(f"model.llm.layers.{lid}.mlp.experts.{proj}_weight_scale")

        for k in keys:
            if k not in skip_keys:
                tensors[k] = f.get_tensor(k)

        print(f"Loaded non-coda tensors in {time.perf_counter()-t0:.1f}s. Quantizing layers {layers} on CUDA...", flush=True)
        for lid in layers:
            for proj in ("w13", "w2"):
                t_start = time.perf_counter()
                wk = f"model.llm.layers.{lid}.mlp.experts.{proj}_weight"
                sk = f"model.llm.layers.{lid}.mlp.experts.{proj}_weight_scale"
                w_fp8 = f.get_tensor(wk).cuda()
                s_u8 = f.get_tensor(sk).cuda()
                w_f32 = dequant_mxfp8_layer(w_fp8, s_u8)
                del w_fp8, s_u8
                packed, scales, amax, denom, stats = quantize_tensor_optimal_nvfp4(w_f32)
                del w_f32
                torch.cuda.empty_cache()
                tensors[wk] = packed
                tensors[sk] = scales
                tensors[f"model.llm.layers.{lid}.mlp.experts.{proj}_weight_amax"] = amax
                tensors[f"model.llm.layers.{lid}.mlp.experts.{proj}_weight_outer_scale_denominator"] = denom
                print(
                    f"  L{lid}.{proj}: std6={stats['snr_std6_db']:.2f} dB | 4/6={stats['snr_46_db']:.2f} dB | "
                    f"OPT={stats['snr_opt_db']:.2f} dB (MSE {stats['mse_drop_vs_std6_pct']:-.1f}% vs std6, "
                    f"{stats['mse_drop_vs_46_pct']:-.1f}% vs 4/6) [{time.perf_counter()-t_start:.1f}s]",
                    flush=True,
                )

    dst_st = os.path.join(args.dst, "model-00001-of-00001.safetensors")
    print(f"Saving {dst_st} ({len(tensors)} tensors)...", flush=True)
    save_file(tensors, dst_st, metadata=metadata)

    # Update hf_quant_config.json: move layers 20-23 from mxfp8 to nvfp4
    qcfg = json.load(open(os.path.join(args.src, "hf_quant_config.json")))
    moved = set()
    for lid in layers:
        for proj in ("w13", "w2"):
            moved.add(f"model.llm.layers.{lid}.mlp.experts.{proj}_weight")
    nvfp4_grp = None
    new_groups = []
    for g in qcfg["model"]["parameter_groups"]:
        if g["compute_dtype"] == "nvfp4":
            nvfp4_grp = g
            new_groups.append(g)
        elif g["compute_dtype"] == "mxfp8":
            rem = [t for t in g["tensors"] if t not in moved]
            if rem:
                g["tensors"] = rem
                new_groups.append(g)
        else:
            new_groups.append(g)
    assert nvfp4_grp is not None
    for t in sorted(moved):
        if t not in nvfp4_grp["tensors"]:
            nvfp4_grp["tensors"].append(t)
    qcfg["model"]["parameter_groups"] = new_groups
    with open(os.path.join(args.dst, "hf_quant_config.json"), "w") as f:
        json.dump(qcfg, f, indent=2)

    # Update model.safetensors.index.json
    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    wm = {k: "model-00001-of-00001.safetensors" for k in tensors.keys()}
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    idx["weight_map"] = wm
    idx["metadata"]["total_size"] = total_size
    with open(os.path.join(args.dst, "model.safetensors.index.json"), "w") as f:
        json.dump(idx, f, indent=2)

    print(f"DONE! Total size: {total_size/1e9:.3f} GB (saved {(19.526 - total_size/1e9):.3f} GB) in {time.perf_counter()-t0:.1f}s")

if __name__ == "__main__":
    main()
