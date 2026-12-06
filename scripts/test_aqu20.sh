#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

require_var AQU_TRAIN_DIR "Set AQU_TRAIN_DIR to the AQU20 ImageFolder train directory."
require_var AQU_SYNTH_ROOT "Set AQU_SYNTH_ROOT to the AQU20 synthetic ImageFolder directory."
AQU_TEST_EVAL_DIR="${AQU_TEST_EVAL_DIR:-${AQU_TEST_DIR:-${AQU_VAL_DIR:-}}}"
if [[ -z "${AQU_TEST_EVAL_DIR}" ]]; then
  echo "ERROR: set AQU_TEST_EVAL_DIR, AQU_TEST_DIR, or AQU_VAL_DIR for testing." >&2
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
  --expect-few 7

use_gpu_if_set
AQU_CLASSES=(
  coral crab diver eel fish fishInGroups flatworm jellyfish marine_dolphin octopus
  rayfish seaAnemone seaCucumber seaSlug seaUrchin shark shrimp squid starfish turtle
)

"${PYTHON_BIN}" "${PFA_ROOT}/adaptive_syn_dann_framework/train-FPA.py" \
  --dataset aqu-main \
  --train-dir-real "${AQU_TRAIN_DIR}" \
  --test-dir "${AQU_TEST_EVAL_DIR}" \
  --synth-root "${AQU_SYNTH_ROOT}" \
  --model "${AQU_MODEL:-convnext}" \
  --category-control-mode exact \
  --category-classes "${AQU_CLASSES[@]}" \
  --domain-loss nammd \
  --use-dann \
  --syn-selection-mode mean-fill \
  --syn-filter-method classifier \
  --syn-refresh-epochs 0 \
  --augmentation-mode "${AQU_AUGMENTATION_MODE:-underwater}" \
  --batch-size "${AQU_BATCH_SIZE:-32}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --few-shot-threshold 50 \
  --many-shot-threshold 271 \
  --eval-checkpoint "${EVAL_CHECKPOINT:-best}" \
  --output-dir "${RUN_DIR}" \
  "$@"
