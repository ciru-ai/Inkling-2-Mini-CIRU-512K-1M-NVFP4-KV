#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OVERLAY_DIR="${BUNDLE_ROOT}/overlay/vllm"
VLLM_SITE="/usr/local/lib/python3.14/dist-packages/vllm"

IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:inkling-2-mini}"
PRESET="vision-512k"
MODEL_DIR=""
DFLASH2_DIR=""
HOST="127.0.0.1"
PORT="18753"
SERVED_NAME="main"
CACHE_DIR="${HOME}/.cache/ciru-inkling"
CONTAINER_NAME=""
DETACH=0
DRY_RUN=0
KV_BYTES_OVERRIDE=""

usage() {
  cat <<'EOF'
Usage: ./scripts/serve.sh --model <path> [options]

Presets (--preset):
  vision-512k   512K context + Vision (image:4) + DFlash 2 (K=7) + Tools, p16 [default]
  context-1m    Full 1,048,576 (1M) context + Tools, p32 (text-only, 1,060,917 KV tokens)
  speedrun-c64  64 concurrent slots + DFlash 2 (K=7, CUDA graphs to batch 512), 16K ctx

Options:
  --model <dir>       Path to quantized Inkling-2-Mini Blackwell NVFP4 directory (required)
  --dflash2 <dir>     Path to incoai/Inkling-2-Mini-DFlash2 directory (required for vision-512k, speedrun-c64)
  --preset <name>     One of: vision-512k, context-1m, speedrun-c64 (default: vision-512k)
  --host <ip>         Host bind address (default: 127.0.0.1)
  --port <port>       Host HTTP port (default: 18753)
  --served-name <id>  OpenAI served model ID (default: main)
  --cache-dir <dir>   Persistent Triton/FlashInfer cache directory (default: ~/.cache/ciru-inkling)
  --kv-bytes <bytes>  Override --kv-cache-memory-bytes
  --image <ref>       Docker image (default: vllm/vllm-openai:inkling-2-mini)
  --name <name>       Docker container name (default: ciru-inkling2-bw-<preset>)
  --detach            Run container detached (-d)
  --dry-run           Print the docker command and exit
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --model) MODEL_DIR="$2"; shift 2 ;;
    --dflash2) DFLASH2_DIR="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --served-name) SERVED_NAME="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --kv-bytes) KV_BYTES_OVERRIDE="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --name) CONTAINER_NAME="$2"; shift 2 ;;
    --detach) DETACH=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${MODEL_DIR}" ]]; then
  echo "Error: --model <path> is required." >&2
  usage >&2
  exit 2
fi

if [[ "${DRY_RUN}" -eq 0 && ! -d "${MODEL_DIR}" ]]; then
  echo "Error: model directory not found: ${MODEL_DIR}" >&2
  exit 1
fi

MODEL_DIR="$(realpath -m "${MODEL_DIR}")"
[[ -z "${CONTAINER_NAME}" ]] && CONTAINER_NAME="ciru-inkling2-bw-${PRESET}"

NEED_DFLASH2=0
case "${PRESET}" in
  vision-512k)
    NEED_DFLASH2=1
    MAX_LEN=524288
    MAX_BATCHED=2048
    MAX_SEQS=16
    KV_BYTES="${KV_BYTES_OVERRIDE:-8100000000}"
    LIMIT_MM='{"image":4}'
    CUDAGRAPH_CFG='{"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128]}'
    ;;
  context-1m)
    NEED_DFLASH2=0
    MAX_LEN=1048576
    MAX_BATCHED=512
    MAX_SEQS=32
    KV_BYTES="${KV_BYTES_OVERRIDE:-9600000000}"
    LIMIT_MM='{"image":0}'
    CUDAGRAPH_CFG='{"cudagraph_capture_sizes":[1,2,4,8,16,32]}'
    ;;
  speedrun-c64)
    NEED_DFLASH2=1
    MAX_LEN=16384
    MAX_BATCHED=8192
    MAX_SEQS=64
    KV_BYTES="${KV_BYTES_OVERRIDE:-7500000000}"
    LIMIT_MM='{"image":0}'
    CUDAGRAPH_CFG='{"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,512]}'
    ;;
  *)
    echo "Error: unknown preset '${PRESET}'. Use vision-512k, context-1m, or speedrun-c64." >&2
    exit 2
    ;;
esac

if [[ "${NEED_DFLASH2}" -eq 1 ]]; then
  if [[ -z "${DFLASH2_DIR}" ]]; then
    echo "Error: preset '${PRESET}' requires --dflash2 <path-to-Inkling-2-Mini-DFlash2>." >&2
    exit 2
  fi
  if [[ "${DRY_RUN}" -eq 0 && ! -d "${DFLASH2_DIR}" ]]; then
    echo "Error: DFlash 2 directory not found: ${DFLASH2_DIR}" >&2
    exit 1
  fi
  DFLASH2_DIR="$(realpath -m "${DFLASH2_DIR}")"
fi

OVERLAY_FILES=(
  models/inkling2/nvidia/model.py
  models/inkling2/nvidia/attention.py
  models/inkling2/nvidia/dspark.py
  models/inkling2/nvidia/loop.py
  models/inkling2/nvidia/sconv.py
  models/inkling2/nvidia/ops/gemv.py
  models/inkling2/nvidia/ops/moe_sm120.py
  models/inkling2/nvidia/ops/dspark_sm120.py
  models/inkling2/nvidia/ops/loop_sm120.py
  models/inkling2/nvidia/ops/attention_sm90.py
  models/inkling2/nvidia/ops/nvfp4_kv.py
  models/inkling2/nvidia/ops/sconv.py
  models/inkling2/nvidia/ops/int8_sm120.py
  models/inkling2/nvidia/ops/fp8_sm120.py
  model_executor/models/qwen3_dflash.py
  model_executor/models/qwen3_dflash2.py
  v1/worker/gpu/spec_decode/dflash/utils.py
  v1/worker/gpu/spec_decode/dflash/speculator.py
  v1/attention/backends/flash_attn.py
  v1/attention/backends/flashinfer.py
)

DOCKER_ARGS=(
  docker run --rm --gpus all
  --name "${CONTAINER_NAME}"
  --ipc=host
  -p "${HOST}:${PORT}:8000"
  -v "${MODEL_DIR}:/models/target:ro"
  -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer"
  -v "${CACHE_DIR}/triton:/root/.triton/cache"
  -e INKLING_SM120_NVFP4_KV=1
  -e INKLING_SM120_INT8_LM_HEAD=1
  -e INKLING_SM120_FP8_ATTN=1
  -e INKLING_SM120_DFLASH2_INT8=1
  -e HF_HUB_OFFLINE=1
  -e VLLM_NO_USAGE_STATS=1
  -e TORCH_CUDA_ARCH_LIST=12.0
)

[[ "${DETACH}" -eq 1 ]] && DOCKER_ARGS+=(-d)
[[ "${NEED_DFLASH2}" -eq 1 ]] && DOCKER_ARGS+=(-v "${DFLASH2_DIR}:/models/dflash2:ro")

for rel in "${OVERLAY_FILES[@]}"; do
  src="${OVERLAY_DIR}/${rel}"
  if [[ ! -f "${src}" ]]; then
    echo "Error: missing overlay file: ${src}" >&2
    exit 1
  fi
  DOCKER_ARGS+=(-v "${src}:${VLLM_SITE}/${rel}:ro")
done

VLLM_ARGS=(
  /models/target
  --host 0.0.0.0
  --port 8000
  --served-model-name "${SERVED_NAME}"
  --tensor-parallel-size 1
  --gpu-memory-utilization 0.84
  --max-model-len "${MAX_LEN}"
  --max-num-batched-tokens "${MAX_BATCHED}"
  --max-num-seqs "${MAX_SEQS}"
  --kv-cache-memory-bytes "${KV_BYTES}"
  --kv-cache-dtype fp8
  --limit-mm-per-prompt "${LIMIT_MM}"
  --enable-prefix-caching
  --async-scheduling
  --reasoning-parser inkling
  --enable-auto-tool-choice
  --tool-call-parser inkling
  --kernel-config '{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"],"rotary_embedding":["native"],"rotary_embedding_query_only":["native"]}}'
  --compilation-config "${CUDAGRAPH_CFG}"
)

if [[ "${NEED_DFLASH2}" -eq 1 ]]; then
  VLLM_ARGS+=(
    --speculative-config '{"method":"dflash","model":"/models/dflash2","num_speculative_tokens":7,"draft_sample_method":"probabilistic","attention_backend":"FLASH_ATTN","kv_cache_dtype":"bfloat16"}'
  )
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '%q ' "${DOCKER_ARGS[@]}" "${IMAGE}" "${VLLM_ARGS[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "${CACHE_DIR}/flashinfer" "${CACHE_DIR}/triton"
exec "${DOCKER_ARGS[@]}" "${IMAGE}" "${VLLM_ARGS[@]}"
