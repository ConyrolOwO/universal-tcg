# universal-tcg

> 通用多游戏集换式卡牌（TCG）规则仿真内核与强化学习自博弈 / 树搜索平台。  
> A universal multi-game TCG rules engine and RL platform built with **Rust** (deterministic core, card-effect bytecode IR, zero-copy PyO3/Rayon bridge) and **PyTorch** (Graph-Biased Transformer, asymmetric R-NaD self-play, and Belief-Gumbel-IS-MCTS).

---

## 架构与目录结构

根工作区包含内核、数据库与 PTCG 本机对战服务。通用实现按职责放入 `common/`，游戏宿主与资产使用相同的 `game_id`。AI 桥与 Python 在各自的 src 下划分通用能力与游戏适配。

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
├── tcg_ui/common/                          # 工作台外壳、传输和交互契约
├── tcg_ui/games/{riftbound,ptcg}/          # 每款游戏的独立前后端与测试
└── .github/workflows/quality.yml
```

### 核心工程红线
1. **内核零污染**：`tcg-pack` / `tcg-core` / `tcg-ir` 不包含任何单游戏特判，并保持 `wasm32-wasip1` 编译通过；`tcg-ai-bridge` 作为独立嵌套 crate 单向链接内核。
2. **隐藏信息物理隔离**：训练期 `PrivilegedCriticHead` 与推理/评测路径严格解耦；`enable_privileged=False` 在 Rust 侧硬拒绝特权观测，并配套暗区置换逐字节一致审计与 Python AST 导入门禁。
3. **零单卡 AI 外挂**：Stage 1 采用零单卡硬编码通用底层启发式（可选 `~1 µs` 1-ply `Duel::clone()` 前瞻）+ 4 套正交全局人格（`tcg_ai/python/src/tcg_ai/games/riftbound/configs/stage1_personas.yaml`）+ Softmax/ε 探索与轻度高熵 BC；Stage 2 通过 KL 快速退火断奶进入双人零和交替席位非对称 R-NaD 自博弈。

---

## 快速开始

[本机对战工作台](tcg_ui/README.md) 提供符文战场与 PTCG 两个游戏入口、组牌和同机交接。工作台的数据副本仅保存在本机。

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

迁移期既有 CLI 接受显式路径或 `TCG_PACK_PATH`、`TCG_B10_PACK_PATH`、`TCG_EMB_PATH`、`TCG_DECKS_DIR`。使用默认配置前核对发行清单，启动自检会核对最终选用的资产与发行摘要。卡组指纹复核需要本仓历史和 Rust 工具，IR 覆盖检查另需 PyYAML。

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

### AI 发行与验收

每个工作副本使用独立的 `.venv`。切换提交后重新构建原生桥，并核对数据发行的 Git 提交。发行方需保留冻结规则包与模型的来源摘要。运行 `check_env` 时工作树应干净，安装目录、能力、规则包、向量、36 套训练和 94 套留出卡组、各机可用模型均须通过校验。服务器仅有 CPU 验收权限时使用 CPU 版 PyTorch 并设置 `CUDA_VISIBLE_DEVICES=""`。

```bash
python -m tcg_ai.common.cli.check_env --game riftbound --require-caps feat4,trans28.v1,endgame_snapshot,exact_mcts,viewer_public_projection
python -m tcg_ai.common.cli.train --recipe main_p0_v7_pureB --dry-run
python -m tcg_ai.common.cli.train_exploiter --recipe me_lora_pmd --dry-run
python -m tcg_ai.common.cli.train_exploiter --recipe de_lora_pmd --forced-deck manila-09 --dry-run
```

配方位于 `tcg_ai/python/src/tcg_ai/games/riftbound/recipes/`，可传入文件路径。预演打印最终参数，不创建训练输出。正式任务另选独立的 `--out-dir`。命令行覆盖配方，DE 和 ME 的熵系数固定为 0.005。DE 默认取 2048 局初评，至少 350 步之后使用不重叠的评测窗口判断毕业。主训默认以公开母本热启动，成熟重排头保留训练进度，显式 `--reheat-reranker` 才重新预热。指定 `--resume` 后继承断点的联赛参数，显式覆盖或 `--reset-league` 时才修改对应配置。跨机恢复时需核实旧联赛路径，验收脚本使用隔离联赛与四个固定锚点。

以下命令从仓库根执行。每次选择新的输出路径。Windows 前向检查使用存档的 36 帧参考，Linux 先用同机 CPU、当前桥和迁移前 Git 提交生成独立真值，避免跨平台数学库差异。历史包仅在临时子进程中加载。两个完整续训断点只在登记的服务器上核验。

```bash
# Linux，独立 CPython 3.12 环境及已校验的离线 Cargo 缓存
export CUDA_VISIBLE_DEVICES="" PYO3_PYTHON="$PWD/.venv/bin/python"
export CARGO_HOME="$PWD/target/phase3/cargo-home" CARGO_TARGET_DIR="$PWD/target/phase3/rust"
maturin build --offline --locked --release --features python -m tcg_ai/bridge/Cargo.toml -i "$PYO3_PYTHON" --out "$TCG_DATA_DIR/wheels/$(git rev-parse HEAD)"
python -m pip install --no-index --no-deps --force-reinstall "$TCG_DATA_DIR/wheels/$(git rev-parse HEAD)"/*.whl
python tcg_ai/python/tests/acceptance/gen_ref.py --out target/reference.pt
python tcg_ai/python/tests/acceptance/verify_forward.py --linux-reference target/reference.pt --out target/forward.json
python tcg_ai/python/tests/acceptance/verify_resume.py --checkpoint M1_star_pureB_resume --out-dir target/resume-m1
python tcg_ai/python/tests/acceptance/verify_resume.py --checkpoint nemesis_p0_u8700 --out-dir target/resume-nemesis
```

```powershell
# Windows
python tcg_ai/python/tests/acceptance/verify_forward.py --out target/forward.json
```

```bash
# 两端，CPU 双步与换席
python tcg_ai/python/tests/acceptance/verify_e5.py --out target/e5.json
python tcg_ai/python/tests/acceptance/smoke.py --out-dir target/worker-smoke
```

更换工作副本时，先确认 `python -c "import tcg_ai; print(tcg_ai.__file__)"` 指向本仓 `tcg_ai/python/src/tcg_ai`。旧的多机实验脚本与散装打包器仅在 Git 历史中保留。

### 5. PTCG 简中标准

[快照与离线复建](tcg_database/games/ptcg/importers/README.md)说明了 2,475 个玩法定义、6,576 条印次索引与配套参数的来源。将 `TCG_DATA_DIR` 指向独立数据根，先核验发行清单与两份配对资产，再走两副 60 张示例牌组的实包对局。

```powershell
python -B -m tcg_database.games.ptcg.importers.snapshot
$env:TCG_PTCG_STANDARD_PACK = Join-Path $env:TCG_DATA_DIR 'packs/ptcg/ptcg-cn.tcgpak'
cargo test --locked -p tcg-ptcg --test standard_cn -- --include-ignored
```

### 6. RiftAtlas 复演与脱敏样本

[导入与转录](tcg_database/games/riftbound/importers/RIFTATLAS.md)负责公开源或授权离线文件。原始记录及侧证只存入独立数据根。`riftatlas-import` 读取回放、规范动作及卡包索引，`riftatlas-adapter` 将动作映射到 [Rust 符文战场宿主](tcg_core/games/riftbound)给出的合法候选。裁决、可见性与推进均由现有宿主提供。AI 侧调用同仓桥的 feat4 投影，逐条复核合法路径、校验点和导出字段。

```powershell
# 先按导入说明核对私有原档，再为当前提交选取未用过的运行名
$atlas = 'tcg_ai.games.riftbound.riftatlas'
$run = 'sample-' + (git rev-parse --short HEAD)
python -B -m $atlas --run $run --games ZYSVS7BZCLLF SBXJ8VUS8DXQ
python -B -m $atlas --run $run --games ZYSVS7BZCLLF SBXJ8VUS8DXQ --verify-only
```

- 使用发行清单中的生产包和 Git 卡组。省略 `--games` 运行全部 25 局 Track A。显式加 `--evaluation` 选择留出评估包，产出的片段仅供评估。所有运行均不自动写入训练集。
- [复演入口](tcg_ai/python/src/tcg_ai/games/riftbound/riftatlas/__main__.py)使用独立的 Cargo 工作区构建工具。回放输入位于 `replays/riftbound/raw/replays/`，证据写入 `replays/riftbound/reviews/<run>/`。只有通过交叉校验才生成 `verified.json`。复核时指定相同的游戏、卡包选项与 Git 提交。
- `whole_matches_eligible` 统计整局资格。首次差异之后，只有全部候选在同一状态重新汇合并通过后续校验的片段可独立计数。片段通过不能证明整局到达终局。含身份的原件、动作日志、详细报告及 `segments/evidence.json` 必须留在私有目录中。脱敏决策仅保留局内序号、片段序号、决策序号、当前行动者视图和合法动作路径。

## 许可证

本项目采用 [MIT License](LICENSE) 开源许可。
