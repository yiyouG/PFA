#!/usr/bin/env bash
set -euo pipefail

PFA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PFA_ROOT}/outputs}"
export PYTHONPATH="${PFA_ROOT}:${PYTHONPATH:-}"

require_var() {
  local name="$1"
  local hint="$2"
  if [[ -z "${!name:-}" ]]; then
    echo "ERROR: ${name} is not set. ${hint}" >&2
    exit 1
  fi
}

use_gpu_if_set() {
  if [[ -n "${GPU:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU}"
  fi
}
