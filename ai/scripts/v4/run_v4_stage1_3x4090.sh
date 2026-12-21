#!/usr/bin/env bash
set -euo pipefail

REPO="${V4_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
VENV="${V4_VENV:-$REPO/.venv}"
STEM=riftbound_2026-11-29_standard_v136_tournament-validation
PACK="${V4_PACK:-${TCG_PACK_PATH:-${TCG_DATA_DIR:?set TCG_DATA_DIR}/packs/riftbound/$STEM.tcgpak}}"
EMB="${V4_EMB:-${TCG_EMB_PATH:-${TCG_DATA_DIR:?set TCG_DATA_DIR}/embeddings/riftbound/${STEM}_bge-m3-1024d.safetensors}}"
DECKS="${TCG_DECKS_DIR:-$REPO/tcg_database/games/riftbound/decks/tournament}"
PERSONAS="$REPO/ai/configs/stage1_personas.yaml"

RUN_ROOT="$REPO/runs/v4_base_feat4_3x4090"
DATA_DIR="$RUN_ROOT/stage1_data_30k_soft"
GATE1_OUT="$RUN_ROOT/gate1_bc_108s_soft"
BC_OUT="$RUN_ROOT/stage1_bc_30k_soft"

POOL_GPUS="${V4_GPUS:-1,2,3}"
NUM_WORKERS="${V4_COLLECT_WORKERS:-6}"
GAMES_PER_WORKER="${V4_GAMES_PER_WORKER:-5000}"
GLOBAL_BATCH="${V4_BC_GLOBAL_BATCH:-384}"
MIN_FREE_MIB="${V4_MIN_FREE_MIB:-6500}"
SHUFFLE_SHARDS="${V4_SHUFFLE_SHARDS:-6}"
GATE1_EPOCHS="${V4_GATE1_EPOCHS:-3}"
FULL_EPOCHS="${V4_FULL_EPOCHS:-1}"

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO/ai"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_=268435456
export MALLOC_TRIM_THRESHOLD_=-1
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

cd "$REPO"
mkdir -p "$DATA_DIR" "$GATE1_OUT" "$BC_OUT"

# 仅在用户授权的 GPU 池（默认 1,2,3）内挑选空闲显存达标的卡，绝不越界占卡。
pick_pool_gpus() {
  local min_free="${1:-$MIN_FREE_MIB}"
  local max_need="${2:-3}"
  while true; do
    local chosen
    chosen=$(python - "$POOL_GPUS" "$min_free" "$max_need" <<'PY'
import subprocess
import sys

allowed = [int(x) for x in sys.argv[1].split(",") if x.strip()]
min_free = float(sys.argv[2])
max_need = int(sys.argv[3])
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
    text=True,
)
free_map = {}
for line in out.strip().splitlines():
    idx, free_mib = [p.strip() for p in line.split(",")]
    free_map[int(idx)] = float(free_mib)
ok = [(free_map.get(idx, 0.0), idx) for idx in allowed if free_map.get(idx, 0.0) >= min_free]
ok.sort(reverse=True)
picked = sorted(idx for _, idx in ok[:max_need])
if picked:
    print(",".join(str(x) for x in picked))
PY
    )
    if [ -n "$chosen" ]; then
      echo "$chosen"
      return 0
    fi
    echo "[V4-Stage1] Waiting 20s for >= ${min_free} MiB free VRAM inside GPU pool {${POOL_GPUS}}..." >&2
    sleep 20
  done
}

run_bc_stage() {
  local label="$1"
  local out_dir="$2"
  local max_shards="$3"
  local epochs="$4"
  local max_val="$5"
  local ckpt_every="$6"
  local attempts=0
  while [ ! -f "$out_dir/summary.json" ]; do
    attempts=$((attempts + 1))
    local gpus
    gpus=$(pick_pool_gpus "$MIN_FREE_MIB" 3)
    local nproc
    nproc=$(echo "$gpus" | awk -F',' '{print NF}')
    local bs=$((GLOBAL_BATCH / nproc))
    if [ "$bs" -gt 192 ]; then
      bs=192
    fi
    local resume_flag=""
    if [ -f "$out_dir/stage1_bc.pt" ]; then
      resume_flag="--resume $out_dir/stage1_bc.pt"
    fi
    local shard_flag=""
    if [ "$max_shards" -gt 0 ]; then
      shard_flag="--max-shards $max_shards"
    fi
    echo "[${label}] Launching on CUDA_VISIBLE_DEVICES=${gpus} (nproc=${nproc}, batch_size=${bs}/GPU, epochs=${epochs}, shuffle_shards=${SHUFFLE_SHARDS}, attempt=${attempts})"
    set +e
    CUDA_VISIBLE_DEVICES="$gpus" OMP_NUM_THREADS=4 \
      torchrun --standalone --nproc_per_node="$nproc" \
      ai/scripts/v4/train_v4_stage1_bc.py \
      --data-dir "$DATA_DIR" \
      --out-dir "$out_dir" \
      --pack "$PACK" \
      --decks "$DECKS" \
      --embeddings "$EMB" \
      --tier base \
      $shard_flag \
      --epochs "$epochs" \
      --shuffle-shards "$SHUFFLE_SHARDS" \
      --batch-size "$bs" \
      --lr 3e-4 --warmup-frac 0.05 --min-lr-ratio 0.1 \
      --label-smoothing 0.0 --entropy-coef 0.0 \
      --value-weight 0.25 --value-smoothing 0.04 --value-subsample 0.125 \
      --value-lr-scale 0.25 --value-weight-decay 1e-2 \
      --val-ratio 0.05 --max-val-samples "$max_val" \
      --pack-workers 4 --checkpoint-every-steps "$ckpt_every" --log-interval 20 \
      --bf16 --compile $resume_flag
    local rc=$?
    set -e
    if [ "$rc" -ne 0 ] && [ ! -f "$out_dir/summary.json" ]; then
      if [ "$attempts" -ge 8 ]; then
        echo "[${label}] ERROR: failed ${attempts} times; aborting." >&2
        exit "$rc"
      fi
      echo "[${label}] WARN: exited rc=${rc} (attempt ${attempts}/8); retrying in 20s..."
      sleep 20
    fi
  done
}

run_arena_stage() {
  local label="$1"
  local out_dir="$2"
  if [ ! -f "$out_dir/arena_400_both.json" ]; then
    local eval_gpu
    eval_gpu=$(pick_pool_gpus 3500 1)
    echo "[${label}] Running 400-game Arena vs tactical & legacy_tactical on GPU ${eval_gpu}..."
    CUDA_VISIBLE_DEVICES="$eval_gpu" RAYON_NUM_THREADS=32 OMP_NUM_THREADS=4 \
      python ai/scripts/v4/eval_v4_policy_arena.py \
      --weights "$out_dir/stage1_bc.inference.safetensors" \
      --pack "$PACK" \
      --decks "$DECKS" \
      --embeddings "$EMB" \
      --tier base \
      --opponent both \
      --num-pairs 200 \
      --num-envs 72 \
      --greedy \
      --decode-mode step_greedy \
      --bf16 \
      --out-json "$out_dir/arena_400_both.json"
  fi
}

echo "========================================================"
echo "[V4.4 Stage 1.1] Parallel 30,000-Game Multi-Persona Collection (${NUM_WORKERS} x ${GAMES_PER_WORKER})"
echo "========================================================"
if [ ! -f "$DATA_DIR/.done" ]; then
  pids=()
  for ((w=0; w<NUM_WORKERS; w++)); do
    wdir="$DATA_DIR/worker_${w}"
    if [ -f "$wdir/.done" ]; then
      echo "[Collect] worker_${w} already done, skipping."
      continue
    fi
    mkdir -p "$wdir"
    RAYON_NUM_THREADS=16 OMP_NUM_THREADS=2 python ai/scripts/v4/collect_v4_stage1.py \
      --pack "$PACK" \
      --decks "$DECKS" \
      --personas "$PERSONAS" \
      --out-dir "$wdir" \
      --num-games "$GAMES_PER_WORKER" \
      --num-envs 48 \
      --temperature 0.85 \
      --epsilon 0.10 \
      --max-teacher-paths 8 \
      --shard-size 8192 \
      --seed 20261210 \
      --worker-id "$w" \
      --log-interval 15 \
      >"$wdir/collect.log" 2>&1 &
    pids+=($!)
  done

  if [ "${#pids[@]}" -gt 0 ]; then
    echo "[Collect] Waiting for ${#pids[@]} workers (logs under $DATA_DIR/worker_*/collect.log)..."
    for pid in "${pids[@]}"; do
      wait "$pid"
    done
  fi
  touch "$DATA_DIR/.done"
  echo "[Collect] All ${NUM_WORKERS} workers finished!"
fi

echo "========================================================"
echo "[V4.4 Stage 1.2] Gate 1 Soft-Target Control (108 Shards · ${GATE1_EPOCHS} Epochs · V4-Base · Pool {${POOL_GPUS}})"
echo "========================================================"
run_bc_stage "Gate 1 (108s)" "$GATE1_OUT" 108 "$GATE1_EPOCHS" 65536 500
run_arena_stage "Gate 1 (108s)" "$GATE1_OUT"

echo "========================================================"
echo "[V4.4 Stage 1.3] Full 30,000-Game ${FULL_EPOCHS}-Epoch Soft-Target V4-Base BC (Pool {${POOL_GPUS}})"
echo "========================================================"
run_bc_stage "Full 30k BC" "$BC_OUT" 0 "$FULL_EPOCHS" 131072 1000
run_arena_stage "Full 30k BC" "$BC_OUT"

echo "========================================================"
echo "[V4.4 Stage 1] ALL COMPLETE!"
echo "========================================================"
