#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <eval_root_dir> [log_dir]" >&2
  exit 1
fi

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

EVAL_ROOT="$1"
LOG_DIR="${2:-${EVAL_ROOT}}"
PYTHON_BIN="${PYTHON_BIN:-python}"

exec "${PYTHON_BIN}" tools/2-eval-for-vis-folder/SEE_eval_for_model.py \
  --root="${EVAL_ROOT}" \
  --log_dir="${LOG_DIR}" \
  --alsologtostderr=True
