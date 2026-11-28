#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
has_model=0
for arg in "$@"; do
  if [[ "$arg" == "--model" || "$arg" == "-h" || "$arg" == "--help" ]]; then
    has_model=1
    break
  fi
done
if [[ "$has_model" -eq 0 && -f "${ROOT}/model-00001-of-00001.safetensors" ]]; then
  exec "${ROOT}/scripts/serve.sh" --model "${ROOT}" "$@"
fi
exec "${ROOT}/scripts/serve.sh" "$@"
