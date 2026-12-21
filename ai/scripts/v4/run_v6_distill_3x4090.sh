#!/usr/bin/env bash
set -euo pipefail
umask 077

# V6 Stage C Step 1 单臂多教师路由蒸馏启动脚本（强制页压缩修复 + 物理卡隔离 + UUID 核验 + 结束核空）

REPO="${V6_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
VENV="${V6_VENV:-$REPO/.venv}"
if [[ -n "${V6_BASE:-}" && ( -z "${V6_REPO:-}" || -z "${V6_VENV:-}" ) ]]; then
  echo "V6_BASE is obsolete. Unset it or set V6_REPO and V6_VENV explicitly." >&2
  exit 2
fi
STEM=riftbound_2026-11-29_standard_v136_tournament-validation
PACK="${V6_PACK:-${TCG_PACK_PATH:-${TCG_DATA_DIR:?set TCG_DATA_DIR}/packs/riftbound/$STEM.tcgpak}}"
EMB="${V6_EMB:-${TCG_EMB_PATH:-${TCG_DATA_DIR:?set TCG_DATA_DIR}/embeddings/riftbound/${STEM}_bge-m3-1024d.safetensors}}"
DECKS="${V6_DECKS:-${TCG_DECKS_DIR:-$REPO/tcg_database/games/riftbound/decks/tournament}}"
BASE_TEACHER="${V6_BASE_TEACHER:?must set V6_BASE_TEACHER to V5 50k rnad_u031000.inference.safetensors}"
KENNEN_TEACHER="${V6_KENNEN_TEACHER:?must set V6_KENNEN_TEACHER to Kennen +20k rnad_u051000.inference.safetensors}"
OUT_DIR="${V6_OUT_DIR:-$REPO/runs/tiny_route_distill}"
GPUS="${V6_GPUS:?must explicitly set idle physical V6_GPUS (e.g. 5,6,7)}"
MASTER_PORT="${V6_MASTER_PORT:-29661}"
TIER="${V6_STUDENT_TIER:-tiny}"
DECK_WEIGHT="${V6_DECK_WEIGHT:-3.0}"

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO/ai:$REPO/ai/scripts/v4"
if [ -n "${V6_EXTENSION:-}" ]; then
  export TCG_FEAT4_EXTENSION="$V6_EXTENSION"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_=268435456
export MALLOC_TRIM_THRESHOLD_=-1
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-24}"

mkdir -p "$OUT_DIR"

cleanup() {
  nvidia-smi -i "$GPUS" --query-gpu=index,uuid,memory.used,utilization.gpu,temperature.gpu --format=csv > "$OUT_DIR/release.log" 2>&1 || true
  echo "---COMPUTE_APPS---" >> "$OUT_DIR/release.log"
  nvidia-smi -i "$GPUS" --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv >> "$OUT_DIR/release.log" 2>&1 || true
}
trap cleanup EXIT

busy=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader)
if [ -n "$busy" ]; then
  echo "[V6-Distill] ERROR: target GPUs ($GPUS) are not idle: $busy" >&2
  exit 1
fi

if [ -n "${V6_EXPECTED_UUIDS:-}" ]; then
  actual_uuids=$(nvidia-smi -i "$GPUS" --query-gpu=uuid --format=csv,noheader | paste -sd',' -)
  if [ "$actual_uuids" != "$V6_EXPECTED_UUIDS" ]; then
    echo "[V6-Distill] ERROR: GPU UUID mismatch: actual=$actual_uuids expected=$V6_EXPECTED_UUIDS" >&2
    exit 1
  fi
fi

nproc=$(echo "$GPUS" | awk -F',' '{print NF}')
resume_args=()
if [ -f "$OUT_DIR/latest.pt" ]; then
  resume_args=(--resume "$OUT_DIR/latest.pt")
fi

CUDA_VISIBLE_DEVICES="$GPUS" \
  torchrun --standalone --master_port "$MASTER_PORT" --nproc_per_node="$nproc" \
  "$REPO/ai/scripts/v4/train_v4_distill.py" \
  --out-dir "$OUT_DIR" \
  --pack "$PACK" \
  --decks "$DECKS" \
  --embeddings "$EMB" \
  --base-teacher "$BASE_TEACHER" \
  --expected-base-sha256 "5d38d69a803439dbe501d5cd14ab3ef3b4690a0700b09fabb634e3e29fbdc9f9" \
  --specialist "30=$KENNEN_TEACHER" \
  --tier "$TIER" \
  --deck-weight "$DECK_WEIGHT" \
  --max-specialist-share 0.30 \
  --d1-frames "${V6_D1_FRAMES:-8000000}" \
  --total-frames "${V6_TOTAL_FRAMES:-25000000}" \
  --dagger-beta-start 0.5 \
  --dagger-beta-end 1.0 \
  --dagger-beta-ramp-frames 5000000 \
  --alpha-general 0.5 \
  --num-envs "${V6_NUM_ENVS:-256}" \
  --unroll-steps "${V6_UNROLL_STEPS:-16}" \
  --batch-size "${V6_BATCH_SIZE:-256}" \
  --min-buffer-frames "${V6_MIN_BUFFER_FRAMES:-1024}" \
  --buffer-capacity "${V6_BUFFER_CAPACITY:-65536}" \
  --max-updates-per-collect "${V6_MAX_UPDATES_PER_COLLECT:-40}" \
  --max-replay 2 \
  --eval-every-frames "${V6_EVAL_EVERY_FRAMES:-5000000}" \
  --eval-pairs "${V6_EVAL_PAIRS:-360}" \
  --early-stop-winrate 0.45 \
  --payment-version 2 \
  --suppress-basic-runes \
  --fold-equivalent-runes \
  --proposal-mode response \
  --epsilon-chain 0.03 \
  --bf16 \
  "${resume_args[@]}"
