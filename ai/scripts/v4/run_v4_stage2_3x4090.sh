#!/usr/bin/env bash
set -euo pipefail

REPO="${V4_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
VENV="${V4_VENV:-$REPO/.venv}"
STEM=riftbound_2026-11-29_standard_v136_tournament-validation
PACK="${V4_PACK:-${TCG_PACK_PATH:-${TCG_DATA_DIR:?set TCG_DATA_DIR}/packs/riftbound/$STEM.tcgpak}}"
EMB="${V4_EMB:-${TCG_EMB_PATH:-${TCG_DATA_DIR:?set TCG_DATA_DIR}/embeddings/riftbound/${STEM}_bge-m3-1024d.safetensors}}"
DECKS="${TCG_DECKS_DIR:-$REPO/tcg_database/games/riftbound/decks/tournament}"

RUN_ROOT="$REPO/runs/v4_base_feat4_3x4090"
BC_OUT="${V4_BC_OUT:-$RUN_ROOT/stage1_bc_30k_soft}"
S2_OUT="${V4_S2_OUT:-$RUN_ROOT/stage2_rnad}"
INIT_CKPT="${V4_S2_INIT_CKPT:-$BC_OUT/stage1_bc.pt}"
RESET_PRIV_CRITIC="${V4_S2_RESET_PRIV_CRITIC:-1}"
CRITIC_WARMUP="${V4_S2_CRITIC_WARMUP:-80}"
ENABLE_WATCHER="${V4_S2_ENABLE_WATCHER:-1}"

POOL_GPUS="${V4_GPUS:-1,2,3}"
MIN_FREE_MIB="${V4_MIN_FREE_MIB:-13500}"
NUM_ENVS="${V4_S2_NUM_ENVS:-64}"
TOTAL_UPDATES="${V4_S2_TOTAL_UPDATES:-40000}"
RESERVOIR_CAPACITY="${V4_S2_RESERVOIR_CAPACITY:-8192}"
RESERVOIR_EVICTION="${V4_S2_RESERVOIR_EVICTION:-fifo}"
COMPILE_SCOPE="${V4_S2_COMPILE_SCOPE:-none}"
SNAPSHOT_GPU_CACHE="${V4_S2_SNAPSHOT_GPU_CACHE:-16}"
ACTIVE_OPP_REFRESH="${V4_S2_ACTIVE_OPP_REFRESH:-32}"
PUB_VALUE_MODE="${V4_S2_PUB_VALUE_MODE:-hybrid}"
PUB_VTRACE_WEIGHT="${V4_S2_PUB_VTRACE_WEIGHT:-0.5}"
PUB_VALUE_WEIGHT="${V4_S2_PUB_VALUE_WEIGHT:-0.25}"
PUB_VALUE_SMOOTHING="${V4_S2_PUB_VALUE_SMOOTHING:-0.03}"
PUB_VALUE_INTERVAL="${V4_S2_PUB_VALUE_INTERVAL:-4}"
EPSILON_CHAIN="${V4_S2_EPSILON_CHAIN:-0.03}"
FOLD_EQUIVALENT_RUNES="${V4_S2_FOLD_EQUIVALENT_RUNES:-0}"
PROPOSAL_MODE="${V4_S2_PROPOSAL_MODE:-uniform}"
EXPLOITER_START_UPDATE="${V4_S2_EXPLOITER_START_UPDATE:-0}"
EXPLOITER_FREEZE_TARGET="${V4_S2_EXPLOITER_FREEZE_TARGET:-0}"
CHAIN_SUPERVISION_DIR="${V4_S2_CHAIN_SUPERVISION_DIR:-}"
ALL_PASS_AUX_WEIGHT="${V4_S2_ALL_PASS_AUX_WEIGHT:-0.0}"
PROVABLY_LOST_PUB_WEIGHT="${V4_S2_PROVABLY_LOST_PUB_WEIGHT:-0.5}"
ALL_PASS_BATCH="${V4_S2_ALL_PASS_BATCH:-32}"
ALL_PASS_INTERVAL="${V4_S2_ALL_PASS_INTERVAL:-4}"
FORK_RANK_WEIGHT="${V4_S2_FORK_RANK_WEIGHT:-0.0}"
FORK_RANK_BATCH="${V4_S2_FORK_RANK_BATCH:-16}"
FORK_RANK_INTERVAL="${V4_S2_FORK_RANK_INTERVAL:-4}"

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO/ai"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_=268435456
export MALLOC_TRIM_THRESHOLD_=-1
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

cd "$REPO"
mkdir -p "$S2_OUT"

align_s2_metrics_to_ckpt() {
  local s2_dir="$1"
  if [ -f "$s2_dir/latest.pt" ] && [ -f "$s2_dir/metrics.jsonl" ]; then
    python - "$s2_dir" <<'PY'
import json
import sys
from pathlib import Path
import torch

d = Path(sys.argv[1])
ckpt = torch.load(d / "latest.pt", map_location="cpu", weights_only=False)
u = int(ckpt.get("update", 0))
mpath = d / "metrics.jsonl"
kept = []
for line in mpath.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if int(row.get("update", 0)) <= u:
        kept.append(line)
mpath.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
print(f"[V4-S2] Aligned {mpath} to checkpoint update={u} ({len(kept)} rows)")
PY
  fi
}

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
    echo "[V4-S2] Waiting 20s for >= ${min_free} MiB free VRAM inside GPU pool {${POOL_GPUS}}..." >&2
    sleep 20
  done
}

# 启动整千步自动 400 局双教师监考伴随会话（若启用且未运行）。
if [ "$ENABLE_WATCHER" = "1" ] && ! tmux has-session -t omni_v4_eval_1k 2>/dev/null; then
  tmux new-session -d -s omni_v4_eval_1k \
    "export PATH=\"$VENV/bin:\$PATH\"; export PYTHONPATH=\"$REPO/ai\"; export PYTHONUNBUFFERED=1; \
     cd \"$REPO\" && python ai/scripts/v4/watch_v4_arena_every_1000.py \
       --stage2-dir \"$S2_OUT\" --pack \"$PACK\" --decks \"$DECKS\" --embeddings \"$EMB\" \
       --tier base --every 1000 --num-pairs 200 --num-envs 72 --gpu-pool \"$POOL_GPUS\" \
       2>&1 | tee -a \"$S2_OUT/arena_watcher.log\""
  echo "[V4-S2] Started companion tmux session omni_v4_eval_1k."
fi

extra_v45_args=(
  --proposal-mode "$PROPOSAL_MODE"
  --exploiter-start-update "$EXPLOITER_START_UPDATE"
  --all-pass-aux-weight "$ALL_PASS_AUX_WEIGHT"
  --provably-lost-pub-weight "$PROVABLY_LOST_PUB_WEIGHT"
  --all-pass-batch "$ALL_PASS_BATCH"
  --all-pass-interval "$ALL_PASS_INTERVAL"
  --fork-rank-weight "$FORK_RANK_WEIGHT"
  --fork-rank-batch "$FORK_RANK_BATCH"
  --fork-rank-interval "$FORK_RANK_INTERVAL"
)
if [ "$FOLD_EQUIVALENT_RUNES" = "1" ]; then
  extra_v45_args+=(--fold-equivalent-runes)
fi
if [ "$EXPLOITER_FREEZE_TARGET" = "1" ]; then
  extra_v45_args+=(--exploiter-freeze-target)
fi
if [ -n "$CHAIN_SUPERVISION_DIR" ]; then
  extra_v45_args+=(--chain-supervision-dir "$CHAIN_SUPERVISION_DIR")
fi

echo "========================================================"
echo "[V4.4 Stage 2] V4-Base R-NaD + PFSP League + Exploiter (u${TOTAL_UPDATES}, Pool {${POOL_GPUS}})"
echo "========================================================"
attempts=0
while [ ! -f "$S2_OUT/summary.json" ]; do
  attempts=$((attempts + 1))
  align_s2_metrics_to_ckpt "$S2_OUT"
  gpus=$(pick_pool_gpus "$MIN_FREE_MIB" 3)
  nproc=$(echo "$gpus" | awk -F',' '{print NF}')
  init_args=()
  if [ -f "$S2_OUT/latest.pt" ]; then
    init_args=(--resume "$S2_OUT/latest.pt")
  else
    init_args=(--init-checkpoint "$INIT_CKPT" --critic-warmup-updates "$CRITIC_WARMUP")
    if [ "$RESET_PRIV_CRITIC" = "1" ]; then
      init_args+=(--reset-priv-critic)
    fi
  fi
  echo "[V4-S2] Launching on CUDA_VISIBLE_DEVICES=${gpus} (nproc=${nproc}, envs=${NUM_ENVS}/gpu, attempt=${attempts})"
  set +e
  CUDA_VISIBLE_DEVICES="$gpus" RAYON_NUM_THREADS=24 OMP_NUM_THREADS=4 \
    torchrun --standalone --nproc_per_node="$nproc" \
    ai/scripts/v4/train_v4_stage2_rnad.py \
    --out-dir "$S2_OUT" \
    --pack "$PACK" \
    --decks "$DECKS" \
    --embeddings "$EMB" \
    --tier base \
    "${init_args[@]}" \
    --policy-mode vtrace_pg \
    --enable-league --exploiter-update-ratio 0.10 --exploiter-reset-interval 250 \
    --active-history-opponents 2 --active-opponent-refresh-games "$ACTIVE_OPP_REFRESH" \
    --num-envs "$NUM_ENVS" --unroll-steps 16 --learner-chunk-steps 4 \
    --value-batch 128 --reservoir-capacity "$RESERVOIR_CAPACITY" --reservoir-tau 0.35 \
    --reservoir-eviction "$RESERVOIR_EVICTION" \
    --pub-value-mode "$PUB_VALUE_MODE" --pub-vtrace-weight "$PUB_VTRACE_WEIGHT" \
    --pub-value-weight "$PUB_VALUE_WEIGHT" --pub-value-smoothing "$PUB_VALUE_SMOOTHING" \
    --pub-value-interval "$PUB_VALUE_INTERVAL" \
    --compile-scope "$COMPILE_SCOPE" --snapshot-gpu-cache "$SNAPSHOT_GPU_CACHE" \
    --epsilon-chain "$EPSILON_CHAIN" \
    "${extra_v45_args[@]}" \
    --total-updates "$TOTAL_UPDATES" \
    --lr 1.5e-4 --warmup-frac 0.03 --min-lr-ratio 0.1 \
    --rnad-eta 0.20 --bc-kl-wean-frac 0.05 --bc-kl-weight 0.05 \
    --reg-update-interval 100 --snapshot-interval 250 --checkpoint-interval 250 --log-interval 20 \
    --z-loss-weight 1e-4 --logit-l2-weight 1e-4 \
    --bf16
  rc=$?
  set -e
  if [ "$rc" -ne 0 ] && [ ! -f "$S2_OUT/summary.json" ]; then
    if [ "$attempts" -ge 30 ]; then
      echo "[V4-S2] ERROR: Stage 2 failed ${attempts} times; aborting." >&2
      exit "$rc"
    fi
    echo "[V4-S2] WARN: Stage 2 exited rc=${rc} (attempt ${attempts}/30); retrying in 20s..."
    sleep 20
  fi
done
