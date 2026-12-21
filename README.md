# universal-tcg

> 通用多游戏集换式卡牌（TCG）规则仿真内核与强化学习自博弈 / 树搜索平台。  
> A universal multi-game TCG rules engine and RL platform built with **Rust** (deterministic core, card-effect bytecode IR, zero-copy PyO3/Rayon bridge) and **PyTorch** (Graph-Biased Transformer, asymmetric R-NaD self-play, and Belief-Gumbel-IS-MCTS).

---

## 架构与目录结构

根工作区包含内核和数据库。通用实现按职责放入 `common/`，游戏宿主与资产使用相同的 `game_id`。桥和 Python 包在 Phase 3 迁移。

```text
universal-tcg/
├── Cargo.toml / Cargo.lock
├── tcg_core/
│   ├── common/{tcg-pack,tcg-core,tcg-ir}/    # 规则包契约、引擎与牌效 VM
│   └── games/{riftbound,ptcg,mtg}/           # 独立的游戏宿主
├── tcg_database/
│   ├── common/{tcg-db,schemas,tools}/        # 离线编译、Schema 与审计工具
│   └── games/<game_id>/                     # 各游戏按需提供下列目录
│       ├── catalog/                         # 冻结快照定义
│       ├── rulesets/                        # 规则字典、卡牌 YAML 与验收凭证
│       └── decks/                           # preconstructed、benchmark、tournament、tournament-ood
├── crates/tcg-ai-bridge/                    # 独立 Rust 工作区与锁文件
├── ai/                                      # Python 训练与评测
└── .github/workflows/quality.yml
```

### 核心工程红线
1. **内核零污染**：`tcg-pack` / `tcg-core` / `tcg-ir` 不包含任何单游戏特判，并保持 `wasm32-wasip1` 编译通过；`tcg-ai-bridge` 作为独立嵌套 crate 单向链接内核。
2. **隐藏信息物理隔离**：训练期 `PrivilegedCriticHead` 与推理/评测路径严格解耦；`enable_privileged=False` 在 Rust 侧硬拒绝特权观测，并配套暗区置换逐字节一致审计与 Python AST 导入门禁。
3. **零单卡 AI 外挂**：Stage 1 采用零单卡硬编码通用底层启发式（可选 `~1 µs` 1-ply `Duel::clone()` 前瞻）+ 4 套正交全局人格（`ai/configs/stage1_personas.yaml`）+ Softmax/ε 探索与轻度高熵 BC；Stage 2 通过 KL 快速退火断奶进入双人零和交替席位非对称 R-NaD 自博弈。

---

## 快速开始

### 1. Rust 核心内核与 WASI 质量门禁

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo check -p tcg-pack -p tcg-core -p tcg-ir --target wasm32-wasip1 --locked
cargo test --workspace --locked
```

### 2. 编译 Rust AI 加速桥（`tcg-ai-bridge`）与安装 Python AI 环境

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -e "./ai[dev]"
maturin develop --release -m crates/tcg-ai-bridge/Cargo.toml --features python
```

独立校验 `tcg-ai-bridge` 与 `ai/` 门禁：

```bash
cargo fmt --manifest-path crates/tcg-ai-bridge/Cargo.toml -- --check
cargo clippy --manifest-path crates/tcg-ai-bridge/Cargo.toml --all-targets --locked -- -D warnings
cargo test --manifest-path crates/tcg-ai-bridge/Cargo.toml --locked
ruff check ai && ruff format --check ai
pytest -v ai/tests
```

### 3. 外部二进制资产约定（云端 GPU 训练零 SQLite 依赖）

在当前终端设置 `TCG_DATA_DIR`。Windows 可在 PowerShell 中用 `. <数据根>/activate.ps1`，Linux 可在 Bash 中 `source` 数据根的 `activate.sh`。数据库和个人数据只保存在本机，运行输出放到 `runs/<game_id>/<run_id>/`。代码仓仅保存规则源、参考卡组和构建工具。

`manifests/riftbound/current.json` 登记训练包、评测包、向量和权重。数据文件路径相对数据根，卡组 JSON 路径相对本仓。36 套 `tournament` 用于训练，`tournament-ood` 的 94 套仅作留出评测。V136 赛事包使用冻结规则源，当前 919 份 YAML 重建 Batch10 评测包。两者禁止混用。

迁移期既有 CLI 接受显式路径或 `TCG_PACK_PATH`、`TCG_B10_PACK_PATH`、`TCG_EMB_PATH`、`TCG_DECKS_DIR`。使用默认配置前核对发行清单，Phase 3 再接入统一启动自检。卡组指纹复核需要本仓历史和 Rust 工具，IR 覆盖检查另需 PyYAML。

```bash
cargo build --locked -p tcg-db --example deck_fingerprints
python tcg_database/common/tools/audit_reference_decks.py --output target/deck-audit.json
python tcg_database/common/tools/tally_ir_effects.py --format json
# 校验沉淀表时附加 --check-doc <markdown-path>
# 从数据根核对 HEAD、只读副本及已审计卡组的字节摘要，训练机使用 --host 4090-2
python tcg_database/common/tools/verify_release.py --game riftbound --host local
```

### 4. 四脚本训练与纯公开镜像评测流水线

```bash
# Stage 1: 多风格探索轨迹分片采集（Rayon 并行 + 单槽稳态重置）
python ai/scripts/collect_stage1.py \
  --personas ai/configs/stage1_personas.yaml \
  --num-games 40000 --num-envs 144 \
  --out-dir "$TCG_DATA_DIR"/runs/riftbound/exp01/stage1_data

# Stage 1: 轻度高熵 BC 与 Belief / 双价值头预热（默认开启双缓冲后台预取下一组 6-shard；消融可用 --ablation 预设 108 片 + 每 1000 步中途存断点）
python ai/scripts/train_stage1_bc.py \
  --data-dir "$TCG_DATA_DIR"/runs/riftbound/exp01/stage1_data \
  --model-config ai/configs/model_v2_base.yaml \
  --epochs 1 --shuffle-shards 6 --ablation \
  --out-dir "$TCG_DATA_DIR"/runs/riftbound/exp01/stage1_bc

# Stage 2: 非对称 R-NaD + PFSP 自博弈（前 5% 步 KL 退火断奶，可选梯度检查点）
python ai/scripts/train_stage2_rnad.py \
  --model-config ai/configs/model_v2_base.yaml \
  --init-checkpoint "$TCG_DATA_DIR"/runs/riftbound/exp01/stage1_bc/stage1_bc.pt \
  --use-checkpoint --out-dir "$TCG_DATA_DIR"/runs/riftbound/exp01/stage2_rnad

# L1 离线固定镜像赛（严格 enable_privileged=False 纯公开零泄露）
python ai/scripts/eval_arena.py \
  --weights "$TCG_DATA_DIR"/runs/riftbound/exp01/stage2_rnad/stage2_rnad.inference.safetensors \
  --model-config ai/configs/model_v2_base.yaml \
  --opponent tactical --tactical-persona balanced_lookahead \
  --num-pairs 200 --greedy --out-json "$TCG_DATA_DIR"/runs/riftbound/exp01/arena_400.json
```

---

## 许可证

本项目采用 [MIT License](LICENSE) 开源许可。
