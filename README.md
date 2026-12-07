# omni-tcg

> 通用多游戏集换式卡牌（TCG）规则仿真内核与强化学习自博弈 / 树搜索平台。  
> A universal multi-game TCG rules engine and RL platform built with **Rust** (deterministic core, card-effect bytecode IR, zero-copy PyO3/Rayon bridge) and **PyTorch** (Graph-Biased Transformer, asymmetric R-NaD self-play, and Belief-Gumbel-IS-MCTS).

---

## 架构与目录结构

仓库采用单核心 Monorepo 组织，通过 Rust Workspace 边界与编译期零方言污染门禁保障模块解耦：

```text
omni-tcg/
├── Cargo.toml / Cargo.lock        # Rust 核心工作区（Edition 2024）
├── crates/
│   ├── tcg-pack/                  # 二进制规则包契约（.tcgpak / rkyv / DeckSpec）
│   ├── tcg-db/                    # 离线卡库构建、牌效 YAML 编译器与打包/审计 CLI
│   ├── tcg-core/                  # 通用 TCG 引擎底座（零单游戏污染，支持 wasm32-wasip1）
│   ├── tcg-ir/                    # 富表达力牌效字节码 VM 与无栈挂起协议
│   ├── tcg-riftbound/             # 符文战场（Riftbound）规则宿主与 36 套赛事对拍验证
│   ├── tcg-ptcg/                  # 宝可梦（PTCG）跨游戏通用性验证切片
│   ├── tcg-mtg/                   # 万智牌（MTG）堆叠/分层持续效果/SBA 探针切片
│   └── tcg-ai-bridge/             # 独立嵌套 PyO3 + Rayon 加速桥（VecEnv / 零拷贝编码 / 通用启发式 / MCTS）
├── ai/                            # Python / PyTorch 训练与评测层
│   ├── configs/                   # 同构模型配置（Tiny/Base/Large）与 Stage 1 四人格配置
│   ├── scripts/                   # 四阶段标准 CLI（collect_stage1 / train_stage1_bc / train_stage2_rnad / eval_arena）
│   ├── tcg_ai/                    # 图偏置策略价值信念网络、四形态动作头、R-NaD、PFSP 与纯公开推理服务
│   └── tests/                     # 隐藏信息零泄露双门禁、四形态动作头、交替席位 V-trace 与端到端测试
├── rulesets/                      # 各游戏强 Schema 牌效 YAML 真相源与差分/性能验收凭证
├── decks/reference/               # 权威参考构筑（含 36 套符文战场赛事卡组 DeckSpec JSON）
├── catalog/snapshots/             # 冻结规则快照清单
├── schemas/                       # 自动导出的 JSON Schema 校验定义
└── .github/workflows/quality.yml  # 双平台 Rust/WASI + Bridge + Python Ruff/Pytest CI 门禁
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

大体积二进制产物（`.tcgpak` 冻结规则包、外置卡文 `.safetensors` 嵌入与里程碑权重）不提交进 Git 历史，推荐通过 GitHub Releases 分发并按以下任一方式指定路径（优先级从高到低）：

1. 环境变量：`TCG_PACK_PATH`、`TCG_EMB_PATH`、`TCG_DECKS_DIR`
2. 统一资产根目录：`TCG_DATA_DIR=/path/to/assets`
3. 默认自动探测：仓库内 `./assets/`（已加入 `.gitignore`）或同级目录 `../tcg_database_v2/`

### 4. 四脚本训练与纯公开镜像评测流水线

```bash
# Stage 1: 多风格探索轨迹分片采集（Rayon 并行 + 单槽稳态重置）
python ai/scripts/collect_stage1.py \
  --personas ai/configs/stage1_personas.yaml \
  --num-games 40000 --num-envs 144 \
  --out-dir runs/exp01/stage1_data

# Stage 1: 轻度高熵 BC 与 Belief / 双价值头预热（默认开启双缓冲后台预取下一组 6-shard；消融可用 --ablation 预设 108 片 + 每 1000 步中途存断点）
python ai/scripts/train_stage1_bc.py \
  --data-dir runs/exp01/stage1_data \
  --model-config ai/configs/model_v2_base.yaml \
  --epochs 1 --shuffle-shards 6 --ablation \
  --out-dir runs/exp01/stage1_bc

# Stage 2: 非对称 R-NaD + PFSP 自博弈（前 5% 步 KL 退火断奶，可选梯度检查点）
python ai/scripts/train_stage2_rnad.py \
  --model-config ai/configs/model_v2_base.yaml \
  --init-checkpoint runs/exp01/stage1_bc/stage1_bc.pt \
  --use-checkpoint --out-dir runs/exp01/stage2_rnad

# L1 离线固定镜像赛（严格 enable_privileged=False 纯公开零泄露）
python ai/scripts/eval_arena.py \
  --weights runs/exp01/stage2_rnad/stage2_rnad.inference.safetensors \
  --model-config ai/configs/model_v2_base.yaml \
  --opponent tactical --tactical-persona balanced_lookahead \
  --num-pairs 200 --greedy --out-json runs/exp01/arena_400.json
```

---

## 许可证

本项目采用 [MIT License](LICENSE) 开源许可。
