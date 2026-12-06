#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

require_var AQU_TRAIN_DIR "Set AQU_TRAIN_DIR to the AQU20 ImageFolder train directory."
require_var AQU_SYNTH_ROOT "Set AQU_SYNTH_ROOT to the AQU20 synthetic ImageFolder directory."
AQU_VAL_DIR="${AQU_VAL_DIR:-${AQU_TEST_DIR:-}}"
if [[ -z "${AQU_VAL_DIR}" ]]; then
  echo "ERROR: set AQU_VAL_DIR or AQU_TEST_DIR for validation during training." >&2
  exit 1
fi

RUN_DIR="${AQU_RUN_DIR:-${OUTPUT_ROOT}/train/aqu20_fpa}"
mkdir -p "${RUN_DIR}"

"${PYTHON_BIN}" "${PFA_ROOT}/tools/verify_shot_groups.py" \
  --dataset-name aqu20 \
  --train-dir "${AQU_TRAIN_DIR}" \
  --few-shot-threshold 50 \
  --many-shot-threshold 271 \
  --expect-many 6 \
  --expect-medium 7 \
  --expect-few 7 \
  --write-json "${RUN_DIR}/shot_groups.json"

use_gpu_if_set
AQU_CLASSES=(
  coral crab diver eel fish fishInGroups flatworm jellyfish marine_dolphin octopus
  rayfish seaAnemone seaCucumber seaSlug seaUrchin shark shrimp squid starfish turtle
)

"${PYTHON_BIN}" "${PFA_ROOT}/adaptive_syn_dann_framework/train-FPA.py" \
  --dataset aqu-main \
  --train-dir-real "${AQU_TRAIN_DIR}" \
  --test-dir "${AQU_VAL_DIR}" \
  --synth-root "${AQU_SYNTH_ROOT}" \
  --model "${AQU_MODEL:-convnext}" \
  --category-control-mode exact \
  --category-classes "${AQU_CLASSES[@]}" \
  --domain-loss nammd \
  --use-dann \
  --dann-loss-weight "${AQU_DANN_LOSS_WEIGHT:-10.0}" \
  --dann-warmup-epochs "${AQU_DANN_WARMUP_EPOCHS:-20}" \
  --syn-selection-mode mean-fill \
  --syn-filter-method classifier \
  --syn-start-epoch "${AQU_SYN_START_EPOCH:-10}" \
  --syn-refresh-epochs "${AQU_SYN_REFRESH_EPOCHS:-20}" \
  --syn-target-total-per-class "${AQU_SYN_TARGET_TOTAL_PER_CLASS:-330}" \
  --augmentation-mode "${AQU_AUGMENTATION_MODE:-underwater}" \
  --stage1-data real \
  --stage2-data hybrid \
  --stage1-lr "${AQU_STAGE1_LR:-0.001}" \
  --stage1-epochs "${AQU_STAGE1_EPOCHS:-10}" \
  --stage1-lr-scheduler fixed \
  --stage2-lr "${AQU_STAGE2_LR:-0.001}" \
  --stage2-epochs "${AQU_STAGE2_EPOCHS:-50}" \
  --stage2-lr-scheduler cosine \
  --batch-size "${AQU_BATCH_SIZE:-32}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --label-smoothing "${AQU_LABEL_SMOOTHING:-0.2}" \
  --few-shot-threshold 50 \
  --many-shot-threshold 271 \
  --output-dir "${RUN_DIR}" \
  "$@"
