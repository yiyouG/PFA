#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

SYNTH_OUTPUT_ROOT="${SYNTH_OUTPUT_ROOT:-${OUTPUT_ROOT}/synthesis/wildfish}"
JOBS_MANIFEST="${JOBS_MANIFEST:-${SYNTH_OUTPUT_ROOT}/metadata/generation_jobs.json}"
LAST_FRAME_ROOT="${LAST_FRAME_ROOT:-${SYNTH_OUTPUT_ROOT}/generated_last_frames}"

"${PYTHON_BIN}" "${PFA_ROOT}/synthesis/extract_last_frames.py" \
  --jobs-manifest "${JOBS_MANIFEST}" \
  --output-root "${LAST_FRAME_ROOT}" \
  --metadata-dir "${SYNTH_OUTPUT_ROOT}/metadata" \
  "$@"
