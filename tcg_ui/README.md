# 本机对战工作台

两个游戏共用工作台顶栏、请求传输层和选择契约。默认用回环地址和独立端口，切换游戏会打开新页面，原局保留在原标签页。服务只适合可信设备上的本机使用。同机交接保护的是交接过程中的可见内容，不提供远程多用户身份隔离。

| 游戏 | 页面与 API | 对局服务 | 依赖 |
| --- | --- | --- | --- |
| 符文战场 | [8782](http://127.0.0.1:8782/) | Python 会话编排、Rust 原生桥与 tcg_core，按需加载本机 M1 | 本机发行清单、中文卡表、SQLite 和规则包。双人模式可不加载模型 |
| [PTCG 简中标准](games/ptcg/frontend/README.md) | [8783](http://127.0.0.1:8783/) | 根工作区的 Rust tcg-ui 直接调用 tcg-ptcg | 成对的简中规则包与 UI 卡表。无需 Python、AI 或 SQLite |

## 从仓库根启动

先在本机设置 `TCG_DATA_DIR` 为独立数据根的绝对路径。确认对应的 `manifests/<game_id>/current.json` 已就绪。新服务不占用旧站 8781。使用与锁文件兼容的 Node.js 版本和 npm，在两个终端中分别启动。

```powershell
$front = "tcg_ui/games/ptcg/frontend"
npm --prefix $front ci
npm --prefix $front run build
cargo run --locked -p tcg-ui -- --port 8783
```

符文战场使用仓库的独立虚拟环境。在已激活的环境内按照 [根目录说明](../README.md) 安装 Python 包与同一提交的桥。程序校验桥编译版本、按席位投影能力、发行摘要及原生卡序，不从其它仓库找包。

```powershell
$front = "tcg_ui/games/riftbound/frontend"
npm --prefix $front ci
npm --prefix $front run typecheck
npm --prefix $front run build
python -B -m tcg_ui.games.riftbound.backend --port 8782
```

- 默认以 CPU 预热 M1。纯双人可加 `--no-ai`，仍要求带有 `viewer_public_projection` 的桥和对应的卡库。所有对局合法动作、构筑预检、推进、复演和分叉均由 Rust 裁决。
- 组牌工坊从已有牌组建立副本。自组牌与无法验证来源的牌组均使用闭表 M1 直选。多世界搜索仅对清单与文件指纹都核对通过的公开比赛牌组启用。不会把用户私有牌表当作公开搜索假设。对局中若同名牌表已更换，需恢复开局版本才能按原开局重建镜像和复盘。
- 符文战场的同一浏览器标签页可以刷新恢复当前局。对局存在服务进程内，重启前请先保存需要的授权终局复盘。视频工具按 `RIFTBOUND_WORKBENCH_BROWSER` 和 `RIFTBOUND_WORKBENCH_FFMPEG` 指定的可执行文件或 PATH 探测。缺少工具会显示原因并禁用 MP4。JSON 摘要依然可用。卡图可从卡库登记的图片地址加载。离线时保留文字和牌效。
- 前端开发可执行 `npm --prefix $front run dev`。开发站分别使用 5174 和 5175，代理到上述各自的后端。切换站点不会传递对局 ID、席位或本地草稿。

## 数据迁移与回退

只在本机操作。使用 旧站地址 的浏览器本地存储中 `tcg-workbench.ptcg.decks.v1` 的原始值，每个来源单独导出为 UTF-8 JSON，放入同一专用目录。每个文件对应两席卡号数组，各允许 0 至 60 张。无草稿时传空目录。工具不打开浏览器配置目录，也不会主动修改 Local Storage。

```powershell
python -B -m tcg_ui.tools.migrate_userdata --riftbound $customDecks --ptcg $draftExports --batch $batch
```

两个输入均为绝对目录，分别为原 `custom_decks` 与 PTCG 导出目录。批次名只能使用英文字母、数字、下划线或短横线。工具先在 `userdata/.migration-snapshots/<batch>/` 创建独立只读副本，检查所有输入及冲突，再逐文件创建 `userdata/default/riftbound/custom_decks/` 与 `userdata/default/ptcg/drafts/` 下的副本。`receipt.json` 按文件记录原始 SHA-256 与各席 `tcg.deck.v1` 玩法指纹。已匹配文件可反复执行，遇到冲突拒绝覆盖。原文件和快照不参与日常写入。PTCG 需在工坊点击「导入副本」并确认后才替换当前站点草稿。

本机的个人目录、发行卡表、权重、导出以及诊断样本均不进入 Git。回退时使用已验证的原提交、同提交桥和冻结的发行清单，演练使用独立的 `RIFTBOUND_WORKBENCH_DIR`。切勿用旧副本覆盖用户后续编辑。训练机只同步代码和发行元数据，不启动工作台，不复制用户数据。

## 契约和收敛方向

- `common/contracts/session.ts` 定义 `GameUiPlugin`、`SessionTransport`、`SessionProjection` 与 `ChoiceSchema`。游戏入口注入标题、赛制、区域、传输实现和切换地址。`common/frontend` 只挂载外壳。`common/backend` 提供可复用的版本与席位检查，Rust 服务在其会话内检查同等约束。
- `Option` 提交单个选项，`Set` 校验数量与合法前缀，`Ordered` 保留顺序，`Allocate` 校验分配额度。数量选择经插件映射到内核给出的可选值。插件不生成合法动作。请求携带当前版本，过期返回 409。接手前只显示遮挡，确认后才请求新席位投影。
- 符文战场的 REST 与 SSE 绑定本机对局凭据。普通 AI 的 `Position` 仅有步号、行动席位和获准的 JSON 投影副本。原生教师与 M1 的内部镜像输入只在可信进程内使用。推理及搜索复用 `tcg_ai.common.inference` 与 `tcg_ai.common.search`。客户端不得请求未授权席位。
- `GET /api/v1/matches/{id}/export` 返回席位摘要。完整复盘只允许在终局携带当前 `revision` 和 `authorize_full_replay=true` 请求 `POST`，下载包含种子、牌组和历史，应作为私有文件。64 位种子用十进制文本传输。导入检查规则包和牌表摘要，先建只读复盘，分叉才生成可操作的新局。视频只渲染获准席位。
- 下一步将会话所有权、版本、交接、投影、复演与动作提交统一交给 Rust。Python AI 服务只接收短时请求标识、版本、席位公开输入、合法选择和预算，返回候选索引、公开估值及耗时。Rust 按版本和合法集合复核建议，过期丢弃。私有镜像与搜索采样留在规则服务边界内。协议不传权威会话、暗区顺序、开局条件或完整历史。

## 验证

在本机使用独立演练目录。根工作区运行 `cargo test -p tcg-ui --locked -- --include-ignored`。两个前端均运行 `npm run typecheck`、`npm run build`、`npm test`。PTCG 还需构建 `cargo build -p tcg-ui --locked` 再在其前端执行 `npm run test:live`，浏览器由本机 Chrome 或 `CHROME_PATH` 提供。Python 使用 `ruff check tcg_ui`、`ruff format --check tcg_ui` 与 `python -B -m pytest tcg_ui`。符文战场的 M1 报告回归还需本机验证样本 `replays/riftbound/regression/m1-search/`。
