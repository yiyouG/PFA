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
  --expect-few 237 \
  --write-json "${RUN_DIR}/shot_groups.json"

use_gpu_if_set
"${PYTHON_BIN}" "${PFA_ROOT}/adaptive_syn_dann_framework/train-FPA.py" \
  --dataset wildfish \
  --wildfish-root "${WILDFISH_ROOT}" \
  --wildfish-cache-dir "${CACHE_DIR}" \
  --synth-root "${WILDFISH_SYNTH_ROOT}" \
  --model "${WILDFISH_MODEL:-resnet50}" \
  --domain-loss nammd \
  --use-dann \
  --dann-lambda "${WILDFISH_DANN_LAMBDA:-1.0}" \
  --dann-loss-weight "${WILDFISH_DANN_LOSS_WEIGHT:-10.0}" \
  --dann-warmup-epochs "${WILDFISH_DANN_WARMUP_EPOCHS:-20}" \
  --dann-lambda-schedule ganin \
  --data-mode full \
  --syn-filter-method classifier \
  --syn-start-epoch "${WILDFISH_SYN_START_EPOCH:-10}" \
  --syn-refresh-epochs "${WILDFISH_SYN_REFRESH_EPOCHS:-20}" \
  --syn-target-total-per-class "${WILDFISH_SYN_TARGET_TOTAL_PER_CLASS:-34}" \
  --augmentation-mode "${WILDFISH_AUGMENTATION_MODE:-underwater}" \
  --stage1-data real \
  --stage2-data hybrid \
  --stage1-lr "${WILDFISH_STAGE1_LR:-0.01}" \
  --stage1-epochs "${WILDFISH_STAGE1_EPOCHS:-10}" \
  --stage1-lr-scheduler fixed \
  --stage2-lr "${WILDFISH_STAGE2_LR:-0.01}" \
  --stage2-epochs "${WILDFISH_STAGE2_EPOCHS:-50}" \
  --stage2-lr-scheduler cosine \
  --batch-size "${WILDFISH_BATCH_SIZE:-64}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --label-smoothing "${WILDFISH_LABEL_SMOOTHING:-0.2}" \
  --synth-confidence-power "${WILDFISH_SYNTH_CONFIDENCE_POWER:-1.0}" \
  --few-shot-threshold 23 \
  --many-shot-threshold 35 \
  --output-dir "${RUN_DIR}" \
  "$@"
