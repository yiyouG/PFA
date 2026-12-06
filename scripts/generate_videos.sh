#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

require_var WAN_ROOT "Set WAN_ROOT to the Wan2.2 project root containing generate.py."
require_var WILDFISH_ROOT "Set WILDFISH_ROOT to the WildFish dataset root."
WILDFISH_TRAIN_TXT="${WILDFISH_TRAIN_TXT:-${WILDFISH_ROOT}/annotations/open-set/train.txt}"
WILDFISH_IMAGE_ROOT="${WILDFISH_IMAGE_ROOT:-${WILDFISH_ROOT}/images}"
WAN_CKPT_DIR="${WAN_CKPT_DIR:-${WAN_ROOT}/Wan2.2-TI2V-5B}"
SYNTH_OUTPUT_ROOT="${SYNTH_OUTPUT_ROOT:-${OUTPUT_ROOT}/synthesis/wildfish}"

use_gpu_if_set
cmd=(
  "${PYTHON_BIN}" "${PFA_ROOT}/synthesis/generate_videos.py"
  --train-txt "${WILDFISH_TRAIN_TXT}"
  --real-image-root "${WILDFISH_IMAGE_ROOT}"
  --wan-root "${WAN_ROOT}"
  --wan-ckpt-dir "${WAN_CKPT_DIR}"
  --output-dir "${SYNTH_OUTPUT_ROOT}"
  --prompt-file "${PROMPT_FILE:-${PFA_ROOT}/prompts/wildfish_fewshot_prompts.txt}"
  --few "${WILDFISH_GENERATION_FEW_THRESHOLD:-23}"
  --per-image "${PER_IMAGE:-1}"
  --wan-frame-num "${WAN_FRAME_NUM:-41}"
  --gpus "${GENERATION_GPUS:-${GPU:-0}}"
)
if [[ -n "${MAX_PER_CLASS:-}" ]]; then
  cmd+=(--max-per-class "${MAX_PER_CLASS}")
fi
cmd+=("$@")
"${cmd[@]}"
