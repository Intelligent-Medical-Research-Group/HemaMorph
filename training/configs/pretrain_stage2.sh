#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

MODEL="${1:-${MODEL:-vitb16}}"
MODEL="${MODEL//-/_}"

case "${MODEL}" in
  vitb16|vitb)
    ARCHITECTURE="vitb16"
    MODEL_DIR="dinov3-vitb16-pretrain-lvd1689m"
    PATCH_SIZE="${PATCH_SIZE:-16}"
    DEFAULT_GLOBAL_BATCH_SIZE=128
    ;;
  convnext_base|convnext_b|convnext)
    ARCHITECTURE="convnext_base"
    MODEL_DIR="dinov3-convnext-base-pretrain-lvd1689m"
    PATCH_SIZE="${PATCH_SIZE:-32}"
    DEFAULT_GLOBAL_BATCH_SIZE=96
    ;;
  *)
    echo "Unsupported MODEL='${MODEL}'. Available: vitb16/vitb, convnext_base/convnext_b/convnext." >&2
    exit 2
    ;;
esac

PRETRAINED_WEIGHTS="${DINOV3_WEIGHTS:-${REPO_ROOT}/dinov3_pretrain/${MODEL_DIR}}"
MANIFEST="${MANIFEST:-${REPO_ROOT}/data/stage2.csv}"
IMAGE_PATH_COLUMN="${IMAGE_PATH_COLUMN:-image_path}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/hemamorph_stage2_${ARCHITECTURE}}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-${DEFAULT_GLOBAL_BATCH_SIZE}}"
GLOBAL_CROP_MIN_SCALE="${GLOBAL_CROP_MIN_SCALE:-0.60}"
DINO_LOSS_WEIGHT="${DINO_LOSS_WEIGHT:-1.0}"
KOLEO_LOSS_WEIGHT="${KOLEO_LOSS_WEIGHT:-0.1}"
IBOT_LOSS_WEIGHT="${IBOT_LOSS_WEIGHT:-1.0}"
IBOT_OUT_DIM="${IBOT_OUT_DIM:-4096}"
GRAM_PEAK_WEIGHT="${GRAM_PEAK_WEIGHT:-0.5}"
GRAM_FINAL_WEIGHT="${GRAM_FINAL_WEIGHT:-0.5}"
GRAM_START_EPOCH="${GRAM_START_EPOCH:-10}"
GRAM_WARMUP_EPOCHS="${GRAM_WARMUP_EPOCHS:-20}"
GRAM_DECAY_START_EPOCH="${GRAM_DECAY_START_EPOCH:-30}"
EPOCHS="${EPOCHS:-30}"

if [[ ! -e "${PRETRAINED_WEIGHTS}" ]]; then
  echo "DINOv3 model directory not found for MODEL='${MODEL}': ${PRETRAINED_WEIGHTS}" >&2
  exit 1
fi

if [[ -n "${STAGE1_CHECKPOINT:-}" && -n "${RESUME:-}" ]] || \
   [[ -z "${STAGE1_CHECKPOINT:-}" && -z "${RESUME:-}" ]]; then
  echo "Stage 2 requires exactly one of STAGE1_CHECKPOINT or RESUME." >&2
  exit 2
fi

if [[ -n "${STAGE1_CHECKPOINT:-}" ]]; then
  if [[ ! -f "${STAGE1_CHECKPOINT}" ]]; then
    echo "Stage-1 checkpoint not found: ${STAGE1_CHECKPOINT}" >&2
    exit 1
  fi
  INITIALIZATION_ARGS=(
    --stage1_checkpoint "${STAGE1_CHECKPOINT}"
    --init_checkpoint_component "${INIT_CHECKPOINT_COMPONENT:-teacher}"
  )
else
  if [[ ! -f "${RESUME}" ]]; then
    echo "Stage-2 resume checkpoint not found: ${RESUME}" >&2
    exit 1
  fi
  INITIALIZATION_ARGS=(--resume "${RESUME}")
fi

case "${AMP:-1}" in
  1|true|TRUE|yes|YES) AMP_ARGS=(--amp) ;;
  0|false|FALSE|no|NO) AMP_ARGS=(--no_amp) ;;
  *) echo "AMP must be 1/0, true/false, or yes/no; got '${AMP}'." >&2; exit 2 ;;
esac

OPTIONAL_ARGS=()
if [[ -n "${BATCH_SIZE:-}" ]]; then
  OPTIONAL_ARGS+=(--batch_size "${BATCH_SIZE}")
fi
if [[ -n "${DATA_ROOT:-}" ]]; then
  OPTIONAL_ARGS+=(--data_root "${DATA_ROOT}")
fi

exec torchrun "--nproc_per_node=${NPROC_PER_NODE:-8}" -m training.hemamorph_stage2.pretrain \
  --architecture "${ARCHITECTURE}" \
  --manifest "${MANIFEST}" \
  --image_path_column "${IMAGE_PATH_COLUMN}" \
  --backbone_source transformers \
  --pretrained_weights "${PRETRAINED_WEIGHTS}" \
  "${INITIALIZATION_ARGS[@]}" \
  --image_size "${IMAGE_SIZE}" \
  --patch_size "${PATCH_SIZE}" \
  --global_crop_min_scale "${GLOBAL_CROP_MIN_SCALE}" \
  --local_crops_number 0 \
  --out_dim 4096 \
  --dino_loss_weight "${DINO_LOSS_WEIGHT}" \
  --koleo_loss_weight "${KOLEO_LOSS_WEIGHT}" \
  --ibot_loss_weight "${IBOT_LOSS_WEIGHT}" \
  --ibot_out_dim "${IBOT_OUT_DIM}" \
  --gram_peak_weight "${GRAM_PEAK_WEIGHT}" \
  --gram_final_weight "${GRAM_FINAL_WEIGHT}" \
  --gram_start_epoch "${GRAM_START_EPOCH}" \
  --gram_warmup_epochs "${GRAM_WARMUP_EPOCHS}" \
  --gram_decay_start_epoch "${GRAM_DECAY_START_EPOCH}" \
  --global_batch_size "${GLOBAL_BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --num_workers "${NUM_WORKERS:-8}" \
  "${AMP_ARGS[@]}" \
  --output_dir "${OUTPUT_DIR}" \
  "${OPTIONAL_ARGS[@]}"
