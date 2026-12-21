#!/usr/bin/env bash
set -euo pipefail

# V4.5 Stage 2 生产级 3x4090 训练脚本（零 feat4 ABI 破坏，纯规则零弱老师默认配置）。
# 默认 V45_MODE=fresh：从满血 stage1_bc_30k_soft/stage1_bc.pt (u0) 干净起跑至 u40000，
# 全程开启：等价基本符文折叠 + 分层家族链探索(0.03) + 同步在线五桶纯规则 AllPass 辅助头 + 静止靶延迟 Exploiter(u2000)
# + V3 对齐四重 R-NaD 数值护栏（log_ratio/vs/adv 截断 + 熵正则 + 增强 z/l2 + reg_net 健康门控 + 周期归档断点）；
# 弱老师离线 ForkRanking 默认关闭（V45_FORK_RANK_WEIGHT=0.0），彻底零弱老师天花板、零小样本背题。
# 可选 V45_MODE=relay_u12k：从健康峰值快照 rnad_u012000.inference.safetensors 接力续训 +28000 步至等效 u40000。
# 可选 V45_MODE=fork_u10k：只读拷贝 stage2_rnad/latest.pt，在独立目录短程跑 +1000 步消融对照。
# MODE=v5_g2_relay：默认从等效 u17000 的 V4.5 relay u5000 接力，单独输出，开启在线 F 和构筑门。

REPO="${V4_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
VENV="${V4_VENV:-$REPO/.venv}"
STEM=riftbound_2026-11-29_standard_v136_tournament-validation
PACK="${V4_PACK:-${TCG_PACK_PATH:-${TCG_DATA_DIR:?set TCG_DATA_DIR}/packs/riftbound/$STEM.tcgpak}}"
EMB="${V4_EMB:-${TCG_EMB_PATH:-${TCG_DATA_DIR:?set TCG_DATA_DIR}/embeddings/riftbound/${STEM}_bge-m3-1024d.safetensors}}"
DECKS="${TCG_DECKS_DIR:-$REPO/tcg_database/games/riftbound/decks/tournament}"

RUN_ROOT="$REPO/runs/v4_base_feat4_3x4090"
BC_OUT="${V4_BC_OUT:-$RUN_ROOT/stage1_bc_30k_soft}"
SRC_S2="${V4_SRC_S2:-$RUN_ROOT/stage2_rnad}"
MODE="${V45_MODE:-${MODE:-fresh}}"

if [ "$MODE" = "fork_u10k" ]; then
  S2_OUT="${V45_OUT:-$RUN_ROOT/stage2_v45_ablation_u10k}"
elif [ "$MODE" = "relay_u12k" ]; then
  S2_OUT="${V45_OUT:-$RUN_ROOT/stage2_v45_relay_u12k}"
elif [ "$MODE" = "relay_u19k" ]; then
  S2_OUT="${V45_OUT:-$RUN_ROOT/stage2_v45_relay_u19k}"
elif [ "$MODE" = "v5_g2_relay" ]; then
  S2_OUT="${V45_OUT:-$RUN_ROOT/stage2_v5_g2_relay}"
else
  S2_OUT="${V45_OUT:-$RUN_ROOT/stage2_v45_fresh}"
fi

SUP_DIR="${V45_SUP_DIR:-}"
HOLDOUT_DIR="${V45_HOLDOUT_DIR:-$REPO/target/v45-step2-review}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
POOL_GPUS="${V4_GPUS:-1,2,3}"
MIN_FREE_MIB="${V4_MIN_FREE_MIB:-13500}"
NUM_ENVS="${V4_S2_NUM_ENVS:-64}"
TOTAL_UPDATES="${V45_TOTAL_UPDATES:-40000}"
ADD_UPDATES="${V45_ADD_UPDATES:-1000}"
EXPLOITER_START="${V45_EXPLOITER_START:-2000}"
ONLINE_ALL_PASS="${V45_ONLINE_ALL_PASS:-1}"
ONLINE_AP_CAP="${V45_ONLINE_AP_CAP:-2048}"
ALL_PASS_WEIGHT="${V45_ALL_PASS_WEIGHT:-0.25}"
FORK_RANK_WEIGHT="${V45_FORK_RANK_WEIGHT:-0.0}"
ENABLE_WATCHER="${V45_ENABLE_WATCHER:-1}"
WATCHER_TMUX="${V45_WATCHER_TMUX:-omni_v45_eval_1k}"
LOG_RATIO_CLIP="${V45_LOG_RATIO_CLIP:-5.0}"
VTRACE_VALUE_CLIP="${V45_VTRACE_VALUE_CLIP:-1.5}"
ADV_CLIP="${V45_ADV_CLIP:-2.0}"
NEG_PROB_FLOOR="${V45_NEG_PROB_FLOOR:-0.01}"
EPSILON_CHAIN="${V45_EPSILON_CHAIN:-0.03}"
ENTROPY_COEF="${V45_ENTROPY_COEF:-3e-3}"
Z_LOSS_WEIGHT="${V45_Z_LOSS_WEIGHT:-5e-4}"
LOGIT_L2_WEIGHT="${V45_LOGIT_L2_WEIGHT:-5e-4}"
REG_SYNC_MAX_KL="${V45_REG_SYNC_MAX_KL:-0.25}"
REG_SYNC_MAX_Z_LOSS="${V45_REG_SYNC_MAX_Z_LOSS:-10.0}"
ARCHIVE_CKPT_INTERVAL="${V45_ARCHIVE_CKPT_INTERVAL:-2500}"

export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$REPO/ai"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_=268435456
export MALLOC_TRIM_THRESHOLD_=-1
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

cd "$REPO"
mkdir -p "$S2_OUT/snapshots" "$S2_OUT/evals"

sup_args=()
watcher_args="--fold-equivalent-runes"
watcher_env=()
if [ "$MODE" = "v5_g2_relay" ]; then
  WATCHER_TMUX="${V45_WATCHER_TMUX:-omni_v5_g2_eval_1k}"
  watcher_args="--payment-version 1 --fold-equivalent-runes"
  # tmux 服务端可能早于本次训练启动，需要显式选择与主训相同的隔离桥接库。
  if [ -n "${TCG_FEAT4_EXTENSION:-}" ]; then
    watcher_env+=(-e "TCG_FEAT4_EXTENSION=$TCG_FEAT4_EXTENSION")
  fi
  sup_args+=(
    --payment-version 1 --use-deck-summary --deck-gate-lr-mult "${V5_DECK_GATE_LR_MULT:-5.0}"
    --online-consequence --consequence-aux-weight "${V5_CONSEQUENCE_WEIGHT:-0.20}"
    --consequence-batch "${V5_CONSEQUENCE_BATCH:-16}" --consequence-interval "${V5_CONSEQUENCE_INTERVAL:-2}"
    --consequence-capacity "${V5_CONSEQUENCE_CAPACITY:-1024}" --consequence-min-ready "${V5_CONSEQUENCE_MIN_READY:-64}"
    --consequence-sample-prob "${V5_CONSEQUENCE_SAMPLE_PROB:-0.15}"
    --consequence-max-per-step "${V5_CONSEQUENCE_MAX_PER_STEP:-8}"
    --consequence-neutral-keep "${V5_CONSEQUENCE_NEUTRAL_KEEP:-0.15}"
    --consequence-lr-mult "${V5_CONSEQUENCE_LR_MULT:-1.0}"
  )
fi
if [ "$ONLINE_ALL_PASS" = "1" ]; then
  sup_args+=(--online-all-pass --online-all-pass-capacity "$ONLINE_AP_CAP")
fi
if [ -n "$SUP_DIR" ]; then
  if [ ! -f "$SUP_DIR/manifest.json" ]; then
    echo "[V4.5-S2] ERROR: missing supervision dataset at $SUP_DIR/manifest.json" >&2
    exit 1
  fi
  sup_args+=(--chain-supervision-dir "$SUP_DIR")
fi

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
print(f"[V4.5-S2] Aligned {mpath} to checkpoint update={u} ({len(kept)} rows)")
PY
  fi
}

pick_pool_gpus() {
  if [ "${V4_SKIP_NVSMI_PICK:-0}" = "1" ]; then
    echo "$POOL_GPUS"
    return 0
  fi
  local min_free="${1:-$MIN_FREE_MIB}"
  local max_need="${2:-3}"
  while true; do
    local chosen
    chosen=$(python - "$POOL_GPUS" "$min_free" "$max_need" <<'PY'
import subprocess
import sys

allowed = [int(x) for x in sys.argv[1].split(",") if x.strip()]
if not allowed or min(allowed) < 0 or len(set(allowed)) != len(allowed):
    raise ValueError("invalid GPU pool")
min_free = float(sys.argv[2])
max_need = int(sys.argv[3])
out = subprocess.check_output(
    ["nvidia-smi", "--id=" + ",".join(map(str, allowed)), "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
    text=True,
)
free_map = {}
for line in out.strip().splitlines():
    idx, free_mib = [p.strip() for p in line.split(",")]
    free_map[int(idx)] = float(free_mib)
ok = [(free_map[idx], idx) for idx in allowed if idx in free_map and free_map[idx] >= min_free]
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
    echo "[V4.5-S2] Waiting 20s for >= ${min_free} MiB free VRAM inside GPU pool {${POOL_GPUS}}..." >&2
    sleep 20
  done
}

# fork_u10k 模式首次初始化时只读拷贝主训断点；relay_u12k 从健康峰值 safetensors 接力；fresh 从 stage1_bc.pt 起跑。
LR="${V45_LR:-1.5e-4}"
WARMUP_FRAC="${V45_WARMUP_FRAC:-0.03}"
MIN_LR_RATIO="${V45_MIN_LR_RATIO:-0.1}"
BC_KL_WEIGHT="0.05"
INIT_CKPT="$BC_OUT/stage1_bc.pt"
if [ "$MODE" = "fork_u10k" ]; then
  if [ ! -f "$S2_OUT/latest.pt" ]; then
    if [ ! -f "$SRC_S2/latest.pt" ]; then
      echo "[V4.5-S2] ERROR: missing source checkpoint $SRC_S2/latest.pt" >&2
      exit 1
    fi
    echo "[V4.5-S2] Forking $SRC_S2/latest.pt -> $S2_OUT/latest.pt"
    cp "$SRC_S2/latest.pt" "$S2_OUT/latest.pt"
  fi
  START_U=$(python - "$S2_OUT/latest.pt" <<'PY'
import sys, torch
print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=False).get("update", 0)))
PY
  )
  TOTAL_UPDATES="${V45_TOTAL_UPDATES:-$((START_U + ADD_UPDATES))}"
  EXPLOITER_START="0"
  LR="1.33e-4"
  WARMUP_FRAC="0.001"
  MIN_LR_RATIO="0.97"
  BC_KL_WEIGHT="0.0"
elif [ "$MODE" = "relay_u12k" ] || [ "$MODE" = "relay_u19k" ] || [ "$MODE" = "v5_g2_relay" ]; then
  if [ "$MODE" = "v5_g2_relay" ]; then
    INIT_CKPT="${V45_RELAY_WEIGHTS:-$RUN_ROOT/stage2_v45_relay_u12k/snapshots/rnad_u005000.inference.safetensors}"
    TOTAL_UPDATES="${V45_TOTAL_UPDATES:-23000}"
  elif [ "$MODE" = "relay_u19k" ]; then
    INIT_CKPT="${V45_RELAY_WEIGHTS:-$RUN_ROOT/stage2_v45_relay_u12k/snapshots/rnad_u007000.inference.safetensors}"
    TOTAL_UPDATES="${V45_TOTAL_UPDATES:-21000}"
  else
    INIT_CKPT="${V45_RELAY_WEIGHTS:-$RUN_ROOT/stage2_v45_fresh/snapshots/rnad_u012000.inference.safetensors}"
    TOTAL_UPDATES="${V45_TOTAL_UPDATES:-28000}"
  fi
  if [ ! -f "$S2_OUT/latest.pt" ] && [ ! -f "$INIT_CKPT" ]; then
    echo "[V4.5-S2] ERROR: missing relay weights $INIT_CKPT" >&2
    exit 1
  fi
  EXPLOITER_START="${V45_EXPLOITER_START:-250}"
  if [ "$MODE" = "relay_u19k" ]; then
    LR="${V45_LR:-1.0e-4}"
    MIN_LR_RATIO="${V45_MIN_LR_RATIO:-0.15}"
    ENTROPY_COEF="${V45_ENTROPY_COEF:-5e-3}"
    Z_LOSS_WEIGHT="${V45_Z_LOSS_WEIGHT:-1e-3}"
    LOGIT_L2_WEIGHT="${V45_LOGIT_L2_WEIGHT:-1e-3}"
    ARCHIVE_CKPT_INTERVAL="${V45_ARCHIVE_CKPT_INTERVAL:-2000}"
  else
    LR="${V45_LR:-1.25e-4}"
    MIN_LR_RATIO="${V45_MIN_LR_RATIO:-0.12}"
  fi
  WARMUP_FRAC="${V45_WARMUP_FRAC:-0.01}"
  BC_KL_WEIGHT="0.0"
fi

# 启动整千步自动 400 局双教师监考伴随会话（与旧 omni_v4_eval_1k 独立命名，互不覆盖）。
if [ "$ENABLE_WATCHER" = "1" ] && ! tmux has-session -t "$WATCHER_TMUX" 2>/dev/null; then
  tmux new-session -d -s "$WATCHER_TMUX" "${watcher_env[@]}" \
    "export PATH=\"$VENV/bin:\$PATH\"; export PYTHONPATH=\"$REPO/ai\"; export PYTHONUNBUFFERED=1; \
     cd \"$REPO\" && python ai/scripts/v4/watch_v4_arena_every_1000.py \
       --stage2-dir \"$S2_OUT\" --pack \"$PACK\" --decks \"$DECKS\" --embeddings \"$EMB\" \
       --tier base --every 1000 --num-pairs 200 --num-envs 72 --gpu-pool \"$POOL_GPUS\" $watcher_args \
       2>&1 | tee -a \"$S2_OUT/arena_watcher.log\""
  echo "[V4.5-S2] Started companion tmux session ${WATCHER_TMUX}."
fi

echo "========================================================================"
echo "[V4.5 Stage 2] mode=${MODE} target=u${TOTAL_UPDATES} Pool={${POOL_GPUS}}"
echo "  out_dir = $S2_OUT"
echo "  init_ckpt = $INIT_CKPT"
echo "  online_all_pass=${ONLINE_ALL_PASS} (cap=${ONLINE_AP_CAP}, all_pass_w=${ALL_PASS_WEIGHT}) fork_rank_w=${FORK_RANK_WEIGHT}"
echo "  fold_runes=True proposal=hierarchical eps=${EPSILON_CHAIN} exp_freeze=True exp_start=${EXPLOITER_START}"
echo "  guards: lr_clip=${LOG_RATIO_CLIP} v_clip=${VTRACE_VALUE_CLIP} adv_clip=${ADV_CLIP} neg_floor=${NEG_PROB_FLOOR} p2_drop=False ent=${ENTROPY_COEF} z=${Z_LOSS_WEIGHT} l2=${LOGIT_L2_WEIGHT} reg_gate=(kl<=${REG_SYNC_MAX_KL},z<=${REG_SYNC_MAX_Z_LOSS}) archive=${ARCHIVE_CKPT_INTERVAL}"
echo "========================================================================"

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
    init_args=(--init-checkpoint "$INIT_CKPT" --reset-priv-critic --critic-warmup-updates 80)
  fi
  echo "[V4.5-S2] Launching on CUDA_VISIBLE_DEVICES=${gpus} (nproc=${nproc}, envs=${NUM_ENVS}/gpu, attempt=${attempts})"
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
    --exploiter-start-update "$EXPLOITER_START" --exploiter-freeze-target \
    --active-history-opponents 2 --active-opponent-refresh-games 32 \
    --num-envs "$NUM_ENVS" --unroll-steps 16 --learner-chunk-steps 4 \
    --value-batch 128 --reservoir-capacity 8192 --reservoir-tau 0.35 \
    --reservoir-eviction fifo \
    --pub-value-mode hybrid --pub-vtrace-weight 0.5 \
    --pub-value-weight 0.25 --pub-value-smoothing 0.03 --pub-value-interval 4 \
    --compile-scope none --snapshot-gpu-cache 16 \
    --epsilon-chain "$EPSILON_CHAIN" --proposal-mode hierarchical \
    --fold-equivalent-runes \
    "${sup_args[@]}" \
    --all-pass-aux-weight "$ALL_PASS_WEIGHT" --all-pass-batch 32 --all-pass-interval 2 \
    --provably-lost-pub-weight 0.5 \
    --fork-rank-weight "$FORK_RANK_WEIGHT" --fork-rank-batch 16 --fork-rank-interval 2 \
    --total-updates "$TOTAL_UPDATES" \
    --lr "$LR" --warmup-frac "$WARMUP_FRAC" --min-lr-ratio "$MIN_LR_RATIO" \
    --rnad-eta 0.20 --bc-kl-wean-frac 0.05 --bc-kl-weight "$BC_KL_WEIGHT" \
    --log-ratio-clip "$LOG_RATIO_CLIP" --vtrace-value-clip "$VTRACE_VALUE_CLIP" \
    --adv-clip "$ADV_CLIP" --neg-prob-floor "$NEG_PROB_FLOOR" --entropy-coef "$ENTROPY_COEF" \
    --reg-update-interval 100 --reg-sync-max-kl "$REG_SYNC_MAX_KL" --reg-sync-max-z-loss "$REG_SYNC_MAX_Z_LOSS" \
    --snapshot-interval 250 --checkpoint-interval 250 --archive-checkpoint-interval "$ARCHIVE_CKPT_INTERVAL" \
    --log-interval 20 \
    --z-loss-weight "$Z_LOSS_WEIGHT" --logit-l2-weight "$LOGIT_L2_WEIGHT" \
    --bf16
  rc=$?
  set -e
  if [ "$rc" -ne 0 ] && [ ! -f "$S2_OUT/summary.json" ]; then
    if [ "$attempts" -ge 30 ]; then
      echo "[V4.5-S2] ERROR: failed ${attempts} times; aborting." >&2
      exit "$rc"
    fi
    echo "[V4.5-S2] WARN: exited rc=${rc} (attempt ${attempts}/30); retrying in 20s..."
    sleep 20
  fi
done

if [ "$MODE" = "v5_g2_relay" ] && [ -z "${V45_HOLDOUT_DIR:-}" ]; then
  echo "[V5-G2] Skipping legacy holdout without own_pool. Set V45_HOLDOUT_DIR to a deck-aware holdout to evaluate."
elif [ -f "$HOLDOUT_DIR/holdout_flips.json" ] && [ -f "$S2_OUT/stage2_rnad.inference.safetensors" ]; then
  FIRST_GPU="${POOL_GPUS%%,*}"
  CUDA_VISIBLE_DEVICES="$FIRST_GPU" python ai/scripts/v4/eval_v45_holdout.py \
    --weights "$S2_OUT/stage2_rnad.inference.safetensors" \
    --holdout-dir "$HOLDOUT_DIR" --pack "$PACK" --decks "$DECKS" --embeddings "$EMB" \
    --device cuda --out "$S2_OUT/evals/holdout_final_u${TOTAL_UPDATES}.json"
fi
