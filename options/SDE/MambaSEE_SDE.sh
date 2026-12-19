#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PROJECT_ROOT}/mamba:${PROJECT_ROOT}/causal-conv1d:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python not found: ${PYTHON_BIN}" >&2
  exit 1
fi

YAML_FILE="options/SDE/MambaSEE_SDE.yaml"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs/SDE/MambaSEE}"
PRETRAINED="${PRETRAINED:-}"
RESUME="${RESUME:-${RESUME_PATH:-}}"

if [[ -n "${PRETRAINED}" && -n "${RESUME}" ]]; then
  echo "Set only one of PRETRAINED or RESUME." >&2
  exit 1
fi
for CHECKPOINT in "${PRETRAINED}" "${RESUME}"; do
  if [[ -n "${CHECKPOINT}" && ! -f "${CHECKPOINT}" ]]; then
    echo "Checkpoint not found: ${CHECKPOINT}" >&2
    exit 1
  fi
done

TRAIN_ARGS=(
  --yaml_file="${YAML_FILE}"
  --log_dir="${LOG_DIR}"
  --alsologtostderr=True
)
if [[ -n "${PRETRAINED}" ]]; then
  echo "Warm start: load matching weights without restoring optimizer or epoch."
  TRAIN_ARGS+=(
    --RESUME_PATH="${PRETRAINED}"
    --RESUME_SET_EPOCH=False
    --RESUME_STRICT=False
  )
elif [[ -n "${RESUME}" ]]; then
  echo "Resume: restore a MambaSEE backward_then_forward checkpoint and training state."
  TRAIN_ARGS+=(
    --RESUME_PATH="${RESUME}"
    --RESUME_SET_EPOCH=True
    --RESUME_STRICT=True
  )
fi

printf 'YAML_FILE=%s\nLOG_DIR=%s\nPYTHON_BIN=%s\n' \
  "${YAML_FILE}" "${LOG_DIR}" "${PYTHON_BIN}"
"${PYTHON_BIN}" -c \
  "import torch; from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; import selective_scan_cuda; assert torch.cuda.is_available(), 'MambaSEE requires a CUDA GPU'"
exec "${PYTHON_BIN}" -m see.main "${TRAIN_ARGS[@]}" "$@"
