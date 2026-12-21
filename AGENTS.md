# 通用 TCG 单仓协作约定

## 当前基线

迁移分支为 `refactor/monorepo-four-modules`。根工作区包含 tcg_core、tcg_database 和 tcg_ui 的 PTCG Rust 服务。独立桥放在 `tcg_ai/bridge/`。Python 统一从 `tcg_ai/python/pyproject.toml` 安装，测试按协议和能力组织。目录移动、行为变更和旧入口退役分开评审，不预建空模块或复制第二套实现。

## 四个模块的边界

| 模块 | 职责 | 依赖方向 |
| --- | --- | --- |
| `tcg_core` | 规则包格式、牌效 IR、构筑裁决、合法动作、状态推进、席位视图和回放 | 保持 `tcg-pack` 契约独立。内核不依赖数据库实现、SQLite、AI、PyTorch 或 UI |
| `tcg_database` | 卡牌与来源、快照、规则源和编译器、卡组、导入器、向量与发行清单 | 编译侧只共享 `tcg-pack` 格式。构筑合法性由内核裁决。禁止反向依赖 AI 或 UI |
| `tcg_ai` | 桥、特征、训练、推理、搜索和评测 | 经桥调用内核，按清单只读加载资产。禁止依赖 UI 或要求训练机加载完整卡库 |
| `tcg_ui` | 对战会话、交互、图鉴、组牌、分析和复盘 | 从数据库取资料，从内核取合法动作和席位投影。AI 只提供建议。双人对战应能独立于 AI 运行 |

- 模块根仅放通用入口、配置和分区。共享实现放 `common/`，游戏规则、适配、默认值、测试和示例放 `games/<game_id>/`。通用层禁止导入游戏层，游戏之间不得直接互相依赖。共享契约与消费方一起验证。
- AI 采用 `tcg_ai/bridge/` 与 `tcg_ai/python/src/tcg_ai/`。分别在桥的 `src/` 和 Python 包内按 common 与 games 分区。迁移时显式从根 Cargo workspace 排除桥，保留桥的独立锁文件。禁止用跨仓路径、联接或修改 sys.path 拼装模块。
- 训练特权数据仅供显式授权的训练入口。推理、HTTP、事件流、视频与局中导出按席位过滤。旧 Python 规则引擎不得进入新仓。保留迁移基线的实际行为，包括双流调度。新增或移除行为需要独立回归。

## 代码与资产

- Git 保存源码、构建定义和锁文件、规则 YAML、权威卡组、配方、快照定义、测试与 CI。运行包、向量、模型、训练输出、个人牌组与私人回放使用独立数据根。不要把机器绝对路径、访问令牌、个人配置或历史归档写进源码。
- 两端显式配置 `TCG_DATA_DIR`。本机管理全量库和 `userdata/`。训练机只同步 `manifests/` 选中的 `packs/`、`embeddings/` 和 `models/`，输出写入本机独立的 `runs/<game_id>/<run_id>/`。不得复制个人数据、旧虚拟环境或编译目录。
- 加载前校验游戏、赛制、包与向量 SHA-256、卡序、牌组和模型协议。固定当次发行，缺失或不匹配时明确失败。回退使用上一份已验证清单，禁止静默读取旧仓或归档。

## 工作台边界

- 共享外壳与契约只在 `tcg_ui/common/` 内实现，由游戏入口注入适配器。按 [工作台说明](tcg_ui/README.md) 分别构建并验证两个前端与各自后端。PTCG 不加载 Python 或 AI。符文战场双人局使用原生桥，无模型也能开局。
- 局中仅可下发当前授权席位的投影。普通 AI 输入、SSE、视频、摘要导出均不得含开局种子、双方牌组索引、完整历史或训练特权数据。完整复盘只在终局显式授权后导出。个人数据先建只读快照，再核对副本。不得同步至训练机。

## Git 双端同步

1. 本机在迁移分支提交，检查 `git status --short --branch` 和 `git diff --cached --name-status -M`。只暂存本次范围。提交说明包含原因、逐文件作用和实测结果。
2. 本机执行 `git push server-4090-2`。该远端指向 SSH 中转裸仓。禁止强推和散装 scp 部署。本机的 `origin` 指公开 GitHub 仓库，只有单独获得发布授权才可推送。`legacy-omni-tcg` 仅供只读参考。
3. 4090-2 工作副本的 `origin` 指向同机裸仓。在干净的迁移分支执行 `git pull --ff-only origin refactor/monorepo-four-modules`。若有未提交改动或分叉，先保全并查明原因，禁止重置覆盖。
4. 双端核对 `git rev-parse HEAD` 与 `git status --porcelain -uall`。提交相同且工作树干净才继续。各自建立独立虚拟环境和原生构建目录。代码同步不代表资产、桥或训练验收完成。

## 构建与验证

现阶段以 `.github/workflows/quality.yml` 和实际修改范围为准。在仓库根运行以下检查。

- 根工作区使用 `cargo test --workspace --locked`。独立桥使用 `cargo test --locked --manifest-path tcg_ai/bridge/Cargo.toml`。需要完整赛事夹具时显式设置 `TCG_PACK_PATH` 指向已核验的 V136 规则包。
- 当前 Python 包在独立环境执行 `python -m pip install -e "./tcg_ai/python[dev]"`。运行 `ruff check tcg_ai/python`、`ruff format --check tcg_ai/python` 和 `python -m pytest -rs tcg_ai/python/tests/test_zero_leak.py tcg_ai/python/tests/test_model_heads.py`。实包测试需当前提交构建的 Python 扩展，原生测试无法替代。记录跳过项及其原因。
- 参考卡组在 `tcg_database/games/<game_id>/decks/`，按 JSON 的 `deck.game_id` 和来源分区。迁移复核使用 README 中的 Rust 指纹工具与 IR 扫描命令。历史校验凭证保留原路径与原始摘要。只允许将已知前缀映射到新位置，禁止改写凭证或放宽字节校验。
- 后续以同一 Git SHA、配方和发行清单验收两端，核验桥的编译提交、能力和加载路径。Phase 3 一致性及隐私回归通过前暂停新训练。
