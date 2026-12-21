# universal-tcg

> 通用多游戏集换式卡牌（TCG）规则仿真内核与强化学习自博弈 / 树搜索平台。  
> A universal multi-game TCG rules engine and RL platform built with **Rust** (deterministic core, card-effect bytecode IR, zero-copy PyO3/Rayon bridge) and **PyTorch** (Graph-Biased Transformer, asymmetric R-NaD self-play, and Belief-Gumbel-IS-MCTS).

---

## 架构与目录结构

根工作区包含内核和数据库。通用实现按职责放入 `common/`，游戏宿主与资产使用相同的 `game_id`。AI 桥与 Python 在各自的 src 下划分通用能力与游戏适配。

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
├── tcg_ai/bridge/                    # 独立 Rust 工作区与锁文件
├── tcg_ai/python/src/tcg_ai/                # common 与 games/<game_id>
└── .github/workflows/quality.yml
```

### 核心工程红线
1. **内核零污染**：`tcg-pack` / `tcg-core` / `tcg-ir` 不包含任何单游戏特判，并保持 `wasm32-wasip1` 编译通过；`tcg-ai-bridge` 作为独立嵌套 crate 单向链接内核。
2. **隐藏信息物理隔离**：训练期 `PrivilegedCriticHead` 与推理/评测路径严格解耦；`enable_privileged=False` 在 Rust 侧硬拒绝特权观测，并配套暗区置换逐字节一致审计与 Python AST 导入门禁。
3. **零单卡 AI 外挂**：Stage 1 采用零单卡硬编码通用底层启发式（可选 `~1 µs` 1-ply `Duel::clone()` 前瞻）+ 4 套正交全局人格（`tcg_ai/python/src/tcg_ai/games/riftbound/configs/stage1_personas.yaml`）+ Softmax/ε 探索与轻度高熵 BC；Stage 2 通过 KL 快速退火断奶进入双人零和交替席位非对称 R-NaD 自博弈。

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

pip install -e "./tcg_ai/python[dev]"
maturin develop --locked --release -m tcg_ai/bridge/Cargo.toml --features python
```

独立校验 `tcg-ai-bridge` 与 `tcg_ai/python/` 门禁：

```bash
cargo fmt --manifest-path tcg_ai/bridge/Cargo.toml -- --check
cargo clippy --manifest-path tcg_ai/bridge/Cargo.toml --all-targets --locked -- -D warnings
cargo test --manifest-path tcg_ai/bridge/Cargo.toml --locked
ruff check tcg_ai/python && ruff format --check tcg_ai/python
pytest -v tcg_ai/python/tests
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

### 4. AI 入口

使用本仓的独立环境，在仓库根目录通过模块名运行。`common` 包不得导入游戏层。`feat4` 和 `trans28.v1` 是跨版本读取断点所需的协议名。

```bash
python -m tcg_ai.common.cli.train --help
python -m tcg_ai.common.cli.train_exploiter --help
python -m tcg_ai.common.evaluation.arena --help
python -m tcg_ai.common.evaluation.hidden_information --help
python -m tcg_ai.common.evaluation.ood --help
```

更换工作副本时，先确认 `python -c "import tcg_ai; print(tcg_ai.__file__)"` 指向本仓 `tcg_ai/python/src/tcg_ai`。旧的多机实验脚本与散装打包器仅在 Git 历史中保留。

## 许可证

本项目采用 [MIT License](LICENSE) 开源许可。
