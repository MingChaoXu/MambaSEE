#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs/SEE/EIFT_AAAI_SEE-v1}"

exec "${PYTHON_BIN}" -m see.main \
  --yaml_file="options/SEE/EIFT_AAAI_SEE-v1.yaml" \
  --log_dir="${LOG_DIR}" \
  --alsologtostderr=True \
  "$@"
