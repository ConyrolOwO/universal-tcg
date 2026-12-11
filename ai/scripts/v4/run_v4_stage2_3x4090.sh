#!/usr/bin/env bash
set -euo pipefail

BASE="/home/h3c/sim_test"
REPO="${V4_REPO:-$BASE/omni-tcg-v4}"
VENV="${V4_VENV:-$BASE/omni-tcg/.venv}"
PACK="${V4_PACK:-$BASE/omni-tcg/assets/packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak}"
EMB="${V4_EMB:-$BASE/omni-tcg/assets/embeddings/riftbound_2026-11-29_standard_v136_tournament-validation_bge-m3-1024d.safetensors}"
DECKS="$REPO/decks/reference/tournament"

RUN_ROOT="$REPO/runs/v4_base_feat4_3x4090"
BC_OUT="${V4_BC_OUT:-$RUN_ROOT/stage1_bc_30k_soft}"
S2_OUT="$RUN_ROOT/stage2_rnad"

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

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO/ai"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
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

# 启动整千步自动 400 局双教师监考伴随会话（若未运行）。
if ! tmux has-session -t omni_v4_eval_1k 2>/dev/null; then
  tmux new-session -d -s omni_v4_eval_1k \
    "export PATH=\"$VENV/bin:\$PATH\"; export PYTHONPATH=\"$REPO/ai\"; export PYTHONUNBUFFERED=1; \
     cd \"$REPO\" && python ai/scripts/v4/watch_v4_arena_every_1000.py \
       --stage2-dir \"$S2_OUT\" --pack \"$PACK\" --decks \"$DECKS\" --embeddings \"$EMB\" \
       --tier base --every 1000 --num-pairs 200 --num-envs 72 --gpu-pool \"$POOL_GPUS\" \
       2>&1 | tee -a \"$S2_OUT/arena_watcher.log\""
  echo "[V4-S2] Started companion tmux session omni_v4_eval_1k."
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
  if [ -f "$S2_OUT/latest.pt" ]; then
    init_or_resume="--resume $S2_OUT/latest.pt"
  else
    init_or_resume="--init-checkpoint $BC_OUT/stage1_bc.pt --reset-priv-critic --critic-warmup-updates 80"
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
    $init_or_resume \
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
