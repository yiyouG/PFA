#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

require_var WILDFISH_ROOT "Set WILDFISH_ROOT to the WildFish dataset root."
require_var WILDFISH_SYNTH_ROOT "Set WILDFISH_SYNTH_ROOT to the WildFish synthetic ImageFolder directory."
WILDFISH_TRAIN_TXT="${WILDFISH_TRAIN_TXT:-${WILDFISH_ROOT}/annotations/open-set/train.txt}"
RUN_DIR="${WILDFISH_RUN_DIR:-${OUTPUT_ROOT}/train/wildfish_fpa}"
CACHE_DIR="${WILDFISH_CACHE_DIR:-${OUTPUT_ROOT}/cache/wildfish_imagefolder}"
mkdir -p "${RUN_DIR}" "${CACHE_DIR}"

"${PYTHON_BIN}" "${PFA_ROOT}/tools/verify_shot_groups.py" \
  --dataset-name wildfish \
  --train-txt "${WILDFISH_TRAIN_TXT}" \
  --few-shot-threshold 23 \
  --many-shot-threshold 35 \
  --expect-many 227 \
  --expect-medium 221 \
  --expect-few 237

use_gpu_if_set
"${PYTHON_BIN}" "${PFA_ROOT}/adaptive_syn_dann_framework/train-FPA.py" \
  --dataset wildfish \
  --wildfish-root "${WILDFISH_ROOT}" \
  --wildfish-cache-dir "${CACHE_DIR}" \
  --synth-root "${WILDFISH_SYNTH_ROOT}" \
  --model "${WILDFISH_MODEL:-resnet50}" \
  --domain-loss nammd \
  --use-dann \
  --data-mode full \
  --syn-filter-method classifier \
  --syn-refresh-epochs 0 \
  --augmentation-mode "${WILDFISH_AUGMENTATION_MODE:-underwater}" \
  --batch-size "${WILDFISH_BATCH_SIZE:-64}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --few-shot-threshold 23 \
  --many-shot-threshold 35 \
  --eval-checkpoint "${EVAL_CHECKPOINT:-best}" \
  --output-dir "${RUN_DIR}" \
  "$@"
