# Installation Guide — Inkling 2 Mini · CIRU Blackwell Edition (`sm_120`)

Complete setup guide for running **Inkling 2 Mini (Official or Unbound v3) · CIRU Blackwell Edition** on an **NVIDIA GeForce RTX 5090 (32 GiB GDDR7, `sm_120`)** with Docker and the pinned `vllm/vllm-openai:inkling-2-mini` container.

---

## 1. Prerequisites

- **GPU:** NVIDIA GeForce RTX 5090 (32 GiB VRAM, Blackwell `sm_120`, driver ≥ 570.x).
- **Host OS:** Linux (x86_64) with Docker and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- **Disk Space:** ~40 GB free (`~17.6 GB` quantized checkpoint + `~1 GB` DFlash 2 drafter + Docker image + Triton/FlashInfer caches).
- **Bundle Contents:**
  - `overlay/vllm/` — 20 verified `sm_120` kernel, attention, KV-cache, and DFlash 2 overlay files.
  - `scripts/quantize_coda_nvfp4.py` — E4M3-optimal `L20–23` NVFP4 quantizer (`21.78–21.79 dB SNR`, `−1.911 GB`).
  - `scripts/serve.sh` — Preset launcher (`vision-512k`, `context-1m`, `speedrun-c64`).
  - `benchmark/index.html` & `benchmark/benchmark-data.json` — Interactive benchmark report and raw JSON receipts.
  - `MANIFEST.sha256` — SHA-256 checksums for every file in this release bundle.

Verify bundle integrity before starting:

```bash
sha256sum --quiet -c MANIFEST.sha256 && echo "Release bundle verified OK"
```

---

## 2. Pull the Pinned vLLM Container & Check GPU Access

```bash
docker pull vllm/vllm-openai:inkling-2-mini

docker run --rm --gpus all vllm/vllm-openai:inkling-2-mini \
  python3 -c 'import torch; p = torch.cuda.get_device_properties(0); print(p.name, f"sm_{p.major}{p.minor}", round(p.total_memory/1024**3, 1), "GiB")'
```

Expected output: `NVIDIA GeForce RTX 5090 sm_120 31.4 GiB` (or `31.8 GiB`).

---

## 3. Download Checkpoints & DFlash 2 Drafter

Install the Hugging Face CLI (`uv tool install huggingface-hub` or `pip install -U huggingface-hub`) and download the checkpoint you want plus `incoai/Inkling-2-Mini-DFlash2`:

```bash
mkdir -p "$HOME/models"

# Option A: Official Inkling 2 Mini (rev 6e7c8248)
hf download thinkingmachines/Inkling-2-Mini --revision 6e7c8248 \
  --local-dir "$HOME/models/Inkling-2-Mini-Official"

# Option B: Unbound v3 (uncensored + Prime anti-overthinking)
hf download nokeepai/Inkling-2-Mini-Unbound \
  --local-dir "$HOME/models/Inkling-2-Mini-Unbound-v3"

# Speculative drafter (used by vision-512k and speedrun-c64 presets)
hf download incoai/Inkling-2-Mini-DFlash2 \
  --local-dir "$HOME/models/Inkling-2-Mini-DFlash2"
```

---

## 4. Quantize `L20–23` to E4M3-Optimal NVFP4

Skip this step if you downloaded pre-quantized `Inkling-2-Mini-Blackwell-NVFP4` / `Inkling-2-Mini-Unbound-v3-Blackwell-NVFP4` weights.

`scripts/quantize_coda_nvfp4.py` copies `L0–19` (native NVFP4), the vision tower, tokenizer, chat template, and config **byte-for-byte**, and re-quantizes only the 512 final-layer MXFP8 experts (`L20–23`) to hardware-native NVFP4 using exhaustive 21-candidate E4M3 scale search (~60 seconds on RTX 5090):

```bash
# Unbound v3:
docker run --rm --gpus all \
  -v "$HOME/models:/models" \
  -v "$PWD/scripts:/scripts:ro" \
  vllm/vllm-openai:inkling-2-mini \
  python3 /scripts/quantize_coda_nvfp4.py \
    --src /models/Inkling-2-Mini-Unbound-v3 \
    --dst /models/Inkling-2-Mini-Unbound-v3-Blackwell-NVFP4

# Official:
docker run --rm --gpus all \
  -v "$HOME/models:/models" \
  -v "$PWD/scripts:/scripts:ro" \
  vllm/vllm-openai:inkling-2-mini \
  python3 /scripts/quantize_coda_nvfp4.py \
    --src /models/Inkling-2-Mini-Official \
    --dst /models/Inkling-2-Mini-Blackwell-NVFP4
```

Expected output size: `17.615 GB` (`−1.911 GB` vs. `19.526 GB` upstream) with `21.78–21.79 dB` per-layer SNR.

---

## 5. Launch Presets (`scripts/serve.sh`)

`scripts/serve.sh` bind-mounts all 20 verified `overlay/vllm/` files read-only into `/usr/local/lib/python3.14/dist-packages/vllm`, enables the four Blackwell kernel flags (`INKLING_SM120_NVFP4_KV=1`, `INKLING_SM120_INT8_LM_HEAD=1`, `INKLING_SM120_FP8_ATTN=1`, `INKLING_SM120_DFLASH2_INT8=1`), and persists Triton + FlashInfer caches across restarts so warm startup takes ~25–35 seconds.

### Preset 1: `vision-512k` (Recommended Daily Driver)
- **512K context (`532,982` KV tokens)** · **Vision (`image:4`)** · **DFlash 2 (`K=7`, probabilistic `FLASH_ATTN` BF16-KV)** · **Native Tool Calling** · **`p16` concurrency** (`~16.55 GiB` loaded, `~1.76 GiB` headroom).

```bash
./scripts/serve.sh \
  --preset vision-512k \
  --model "$HOME/models/Inkling-2-Mini-Unbound-v3-Blackwell-NVFP4" \
  --dflash2 "$HOME/models/Inkling-2-Mini-DFlash2" \
  --port 18753
```

### Preset 2: `context-1m` (Full 1M Context Agent Swarm)
- **Full `1,048,576` (1M) context (`1,060,917` KV tokens)** · **32 concurrent sequences (`p32`)** · **Native Tool Calling** · text-only target (`14.83 GiB` loaded, `~1.68 GiB` headroom).

```bash
./scripts/serve.sh \
  --preset context-1m \
  --model "$HOME/models/Inkling-2-Mini-Unbound-v3-Blackwell-NVFP4" \
  --port 18753
```

### Preset 3: `speedrun-c64` (High-Concurrency Batch / Eval Speedrun)
- **64 concurrent sequences (`p64`)** · **DFlash 2 (`K=7`, CUDA graphs captured through `batch 512`)** · **`5,805 tok/s` sustained C64** · **`17.75 s` 164-task HumanEval+**.

```bash
./scripts/serve.sh \
  --preset speedrun-c64 \
  --model "$HOME/models/Inkling-2-Mini-Blackwell-NVFP4" \
  --dflash2 "$HOME/models/Inkling-2-Mini-DFlash2" \
  --port 18753
```

### Useful `serve.sh` Flags
- `--host 0.0.0.0` — Bind externally on LAN (default: `127.0.0.1`).
- `--port 18753` — Host HTTP port (default: `18753`).
- `--cache-dir "$HOME/.cache/ciru-inkling"` — Persistent Triton/FlashInfer JIT cache directory.
- `--detach` — Run container in the background (`docker logs -f <name>` to monitor).
- `--dry-run` — Print the full `docker run` invocation without executing.

---

## 6. Smoke Tests (Chat, Tools, Vision)

```bash
# Health check
curl -s http://127.0.0.1:18753/v1/models

# Chat completion (recommended sampling: T=0.6, top_p=1.0)
curl -s http://127.0.0.1:18753/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "main",
    "messages": [{"role": "user", "content": "Implement Tarjan strongly connected components in Python."}],
    "temperature": 0.6,
    "top_p": 1.0,
    "chat_template_kwargs": {"reasoning_effort": "low"}
  }'
```

---

## 7. Troubleshooting

- **First boot takes 2–3 minutes:** Expected once while Triton and FlashInfer compile `sm_120` kernels into `--cache-dir`. Subsequent launches reuse the cache and start in ~30 seconds.
- **`CUDA out of memory` on systems with a desktop compositor attached to the RTX 5090:** Free ~1 GiB of display VRAM or lower `--kv-bytes` slightly (e.g., `7200000000` for `vision-512k`, `8800000000` for `context-1m`).
- **Verify all four Blackwell optimizations are active:** Check container startup logs for `INKLING_SM120_NVFP4_KV`, `INT8 lm_head`, `FP8 E4M3 attention`, and `DFlash2 INT8` initialization lines.
