# Inkling 2 Mini · CIRU Blackwell Edition v3 (`sm_120` · RTX 5090 · 512K/1M)

![Inkling 2 Mini · CIRU Blackwell Edition](assets/inkling-2-mini-ciru-blackwell.jpg)

**Upgraded to CIRU Blackwell Edition v3: E4M3-optimal `L20–23` NVFP4 (`−1.911 GB`), per-row `INT8 W8A16` `lm_head`, per-row `FP8 E4M3` attention, in-graph `DFlash 2`, live Vision (`image:4`), and `512K` / `1M` context on a single NVIDIA GeForce RTX 5090 (32 GiB GDDR7).**

- **Interactive Benchmark Report & Raw JSON:** [llm.ciru.ai/research/inkling-2-mini-blackwell/](https://llm.ciru.ai/research/inkling-2-mini-blackwell/)
- **Unbound v3 (Uncensored) Blackwell Edition:** [`jcbtc/Inkling-2-Mini-Unbound-v3-CIRU-Blackwell-sm120`](https://huggingface.co/jcbtc/Inkling-2-Mini-Unbound-v3-CIRU-Blackwell-sm120)

This v3 release replaces the earlier v1 (`DSpark` / unquantized `19.53 GB` MXFP8) release in-place with pre-quantized Official [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`rev 6e7c8248`) Blackwell NVFP4 weights (`17.615 GB`, `21.78 dB SNR`) and the complete **20-file `sm_120` vLLM overlay**, `Dockerfile`, `serve.sh` presets, `quantize_coda_nvfp4.py`, `WEIGHTS.sha256`, and `MANIFEST.sha256`.

### Highlights (Back-to-Back on the Exact Same RTX 5090)
- **17.75 s HumanEval+ (164 tasks, 80× hidden tests, `152/164 = 92.68% pass@1`):** **4.97× faster** than Strata CUDA `0.1.71` (`SQv2-20 + DFlash 2`, `88.22 s`) at the **exact same `152/164` accuracy**, or **`15.28 s`** (`148/164 = 90.24%`, **5.77× faster**) at `minimal` effort.
- **5,804.9 tok/s sustained at 64 concurrent streams (`7,625.7 tok/s` sumReq, `2.82 s` wall):** **13.85× faster** than Strata `0.1.71` (`419.0 tok/s`, `39.10 s`) while keeping all 3,072 experts, DFlash 2, and all 64 slots 100% resident in 32 GiB GDDR7.
- **12.50 s for 32 concurrent 4K context bursts (`164K` unique prompt tokens, `15,900 tok/s` PP):** **7.37× faster** than Strata `0.1.71` (`92.12 s`, `2,044 tok/s` PP with host KV offload).
- **406.8 tok/s (`T=0.0`) / 400.0 tok/s (`T=0.6`) single-stream (`B=1`) real-prompt decode (peak `527.0 tok/s`):** **1.97× faster** than Strata `0.1.71` at `T=0.6` (`202.7 tok/s`) with mathematically lossless probabilistic DFlash 2 drafting.
- **Gold `BF16-KV` fidelity verified:** Isolated `L20–23` NVFP4 achieves **`KL = 0.00219` (`98.98%` Top-1)**; full Blackwell v3 stack (`−3.18 GiB` total VRAM saved) achieves **`KL = 0.01304` (`PPL = 1.8497`, `+0.18%` vs. Gold `1.8464`)** and ties Strata's `152/164` on strict HumanEval+.
- **512K Vision + DFlash 2 (`532,982` KV tokens) or Full 1M Context (`1,060,917` KV tokens):** 100% GDDR7 resident on a single 32 GiB RTX 5090.

---

## Head-to-Head Benchmarks vs. Strata CUDA `0.1.71` (RTX 5090 `sm_120`)

### 1. 164-Task HumanEval+ Speedrun (EvalPlus 80× Hidden Tests, Zero-Idle LPT Queue)

| Engine & Variant | Active Slots | Effort | Wall Clock | Sustained Decode | Throughput | Output Tokens | **EvalPlus `pass@1`** | Speedup |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Ciru Blackwell v3 · Official** | **64** | `minimal` | **`15.28 s`** | **`4,069.6 tok/s`** | **`10.74 tasks/s`** | `62,164` | **`148/164 (90.24%)`** | **5.77×** |
| **Ciru Blackwell v3 · Official** | **64** | `low` | **`17.75 s`** | **`3,702.3 tok/s`** | **`9.24 tasks/s`** | `65,710` | **`152/164 (92.68%)`** | **4.97×** |
| Ciru Blackwell v3 · Unbound v3 | 32 | `low` | `22.49 s` | `2,441.3 tok/s` | `7.29 tasks/s` | `54,906` | `150/164 (91.46%)` | 3.92× |
| **Ciru Blackwell v3 · Official** | **32** | `low` | **`23.49 s`** | **`3,047.1 tok/s`** | **`6.98 tasks/s`** | `71,590` | `147/164 (89.63%)` | **3.76×** |
| Strata `0.1.71` (`SQv2-20 + DFlash 2`) | 32 | `low` | `88.22 s` | `757.2 tok/s` | `1.86 tasks/s` | `66,797` | **`152/164 (92.68%)`** | `1.00×` |

### 2. Concurrent Decode Scaling (`C4` → `C64`, 256 output tokens/req)

| Concurrency & Sampling | **Ciru Blackwell v3 · Official** (`agg` / `sumReq` / wall) | Strata `0.1.71` `SQv2-20` (`agg` / `sumReq` / wall) | Speedup |
|---|---:|---:|---:|
| **`C4`** (`T=0.0`) | **`901.8`** / `1,064.0 tok/s` (`1.14 s`) | `483.4` / `549.5 tok/s` (`2.12 s`) | **1.87×** |
| **`C8`** (`T=0.0`) | **`1,600.7`** / `1,911.9 tok/s` (`1.28 s`) | `797.4` / `894.2 tok/s` (`2.57 s`) | **2.01×** |
| **`C16`** (`T=0.0`) | **`2,562.3`** / `3,178.3 tok/s` (`1.60 s`) | `731.6` / `847.2 tok/s` (`5.60 s`) | **3.50×** |
| **`C32`** (`T=0.0`) | **`3,951.5`** / `5,142.9 tok/s` (`2.07 s`) | `1,067.1` / `1,270.9 tok/s` (`7.68 s`) | **3.70×** |
| **`C64`** (`T=0.0`) | **`5,804.9`** / **`7,625.7 tok/s`** (`2.82 s`, peak `8,153.6`) | `419.0` / `538.2 tok/s` (`39.10 s`, host spill) | **13.85×** |
| **`C32`** (`T=0.6`) | **`3,655.2`** / `4,652.2 tok/s` (`2.24 s`) | `1,109.1` / `1,292.1 tok/s` (`7.39 s`) | **3.30×** |
| **`C64`** (`T=0.6`) | **`4,117.2`** / `7,049.3 tok/s` (`3.98 s`) | `406.9` / `516.4 tok/s` (`40.26 s`, host spill) | **10.12×** |

### 3. Concurrent 4K Context Bursts (`C4` → `C32`, Unique Prefixes, Zero Prefix Reuse)

| Streams | Total Prompt Tokens | **Ciru Blackwell v3 Wall** (`PP tok/s`) | Strata `0.1.71` Wall (`PP tok/s`) | Speedup |
|---:|---:|---:|---:|---:|
| **`C4`** | `20,504` | **`2.61 s`** (`20,295.0 tok/s`) | `11.74 s` (`2,805.7 tok/s`) | **4.50×** |
| **`C8`** | `41,008` | **`3.85 s`** (`20,181.9 tok/s`) | `23.36 s` (`2,396.3 tok/s`) | **6.07×** |
| **`C16`** | `82,016` | **`6.48 s`** (`18,988.7 tok/s`) | `46.56 s` (`2,159.4 tok/s`) | **7.19×** |
| **`C32`** | `164,032` | **`12.50 s`** (`15,899.6 tok/s`, 100% VRAM) | `92.12 s` (`2,043.6 tok/s`, host KV offload) | **7.37×** |

### 4. Single-Stream (`B=1`) Real-Prompt Decode & Prefill

| Prompt | `T=0.0` **Ciru Official** / Strata `SQv2-20` | `T=0.6` **Ciru Official** / Strata `SQv2-20` |
|---|---:|---:|
| **Short Code** | **`421.1`** / `361.9 tok/s` | **`397.2`** / `197.3 tok/s` |
| **Python Tarjan SCC** | **`397.3`** / `285.3 tok/s` | **`343.3`** / `195.7 tok/s` |
| **C++20 Lock-Free RingBuf** | **`364.9`** / `318.1 tok/s` | **`332.4`** / `159.4 tok/s` |
| **Formal Math Proof** | **`443.9`** / `357.7 tok/s` | **`527.0`** / `258.2 tok/s` |
| **4-Prompt Mean** | **`406.8`** / `330.8 tok/s` (**+23.0%**) | **`400.0`** / `202.7 tok/s` (**1.97×**) |

Cold single-stream prefill: **`19,611.6 tok/s`** at 4K (`T=0.6`) and **`19,503.4 tok/s`** at 8K (`T=0.0`).

---

## Logit Fidelity vs. Full-Precision Gold (`BF16-KV`, 1,174 Held-Out Positions)

| Arm (`thinkingmachines/Inkling-2-Mini`, `6e7c8248`) | Target VRAM | Held-Out PPL | `ΔPPL` | **Mean Top-20 KL** | Max KL | **Top-1 Match** |
|---|---:|---:|---:|---:|---:|---:|
| **Gold Reference (Unmod MXFP8 + `BF16` KV)** | `17.64 GiB` | `1.8464` | `0.00%` | `0.00000` | `0.000` | `100.00%` |
| Stock Unmod MXFP8 + `FP8` KV (default vLLM) | `17.64 GiB` | `1.8383` | `−0.44%` | `0.00953` | `0.361` | `98.21%` |
| Ciru `L20–23` Opt NVFP4 + `BF16` KV | `15.87 GiB` | `1.8532` | `+0.37%` | **`0.00219`** | **`0.287`** | **`98.98%`** |
| Ciru Full Weights (`NVFP4 + INT8 + FP8`) + `BF16` KV | **`14.83 GiB`** | **`1.8451`** | **`−0.07%`** | `0.01018` | `0.299` | `97.27%` |
| **Ciru Full Blackwell v3 Stack (`+ NVFP4 KV`)** | **`14.83 GiB`** | **`1.8497`** | **`+0.18%`** | **`0.01304`** | **`0.505`** | **`97.61%`** |

---

## Installation Guide (NVIDIA RTX 5090 · Linux + Docker)

> Full troubleshooting and custom options are also in [`INSTALL.md`](INSTALL.md).
> **Requirements:** NVIDIA GeForce RTX 5090 (32 GiB, `sm_120`, driver ≥ 570), Docker + NVIDIA Container Toolkit (`nvidia-ctk`), and ~40 GB free disk space.

### Step 1: Download This Self-Contained v3 Bundle + DFlash 2 Drafter

```bash
MODEL_DIR="$HOME/models/Inkling-2-Mini-CIRU-Blackwell-v3"
DFLASH2_DIR="$HOME/models/Inkling-2-Mini-DFlash2"

# Option A: Official Inkling 2 Mini Blackwell v3 (pre-quantized NVFP4 + runtime)
hf download jcbtc/Inkling-2-Mini-CIRU-512K-1M-NVFP4-KV \
  --local-dir "$MODEL_DIR"

# Option B: Unbound v3 (uncensored) Blackwell v3 (pre-quantized NVFP4 + runtime)
# hf download jcbtc/Inkling-2-Mini-Unbound-v3-CIRU-Blackwell-sm120 \
#   --local-dir "$MODEL_DIR"

hf download incoai/Inkling-2-Mini-DFlash2 \
  --local-dir "$DFLASH2_DIR"

# Verify weights and runtime bundle integrity
(cd "$MODEL_DIR" && sha256sum --quiet -c WEIGHTS.sha256 && sha256sum --quiet -c MANIFEST.sha256 && echo "Bundle Verified OK")
```

### Step 2: Pull the Pinned vLLM Blackwell Image & Launch

```bash
docker pull vllm/vllm-openai:inkling-2-mini
cd "$MODEL_DIR"

# Preset 1 (Recommended daily driver): 512K Context + Vision (image:4) + DFlash 2 (K=7) + Tools (p16)
./serve.sh \
  --preset vision-512k \
  --dflash2 "$DFLASH2_DIR" \
  --port 18753

# Preset 2 (Full 1M context): 1,048,576 Context + 32-slot Agent Swarm (text-only, 1,060,917 KV tokens)
./serve.sh \
  --preset context-1m \
  --port 18753

# Preset 3 (Max throughput): 64-Slot Speedrun + DFlash 2 (5,805 tok/s C64 / 17.75 s HumanEval+)
./serve.sh \
  --preset speedrun-c64 \
  --dflash2 "$DFLASH2_DIR" \
  --port 18753
```

*(Prefer a self-contained Docker image instead of runtime overlay mounts? Run `docker build -t inkling-2-mini-ciru-blackwell .` using the included [`Dockerfile`](Dockerfile).)*

### Step 3: Smoke Test

```bash
curl -s http://127.0.0.1:18753/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "main",
    "messages": [{"role": "user", "content": "Write a lock-free C++20 SPSC ring buffer using acquire/release atomics."}],
    "temperature": 0.6,
    "top_p": 1.0,
    "chat_template_kwargs": {"reasoning_effort": "low"}
  }'
```

---

## Credits & License
- **Base model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0)
- **DFlash 2 speculative drafter:** [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
- **Blackwell `sm_120` v3 kernels, E4M3-optimal NVFP4 quantizer, benchmarks & packaging:** Ciru (`ciru@ciru.ai` · Ciru Inference Lab, Apache 2.0)
