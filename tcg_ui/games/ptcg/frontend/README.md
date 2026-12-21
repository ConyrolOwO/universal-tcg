# PTCG 简中标准双人工作台

在仓库根执行下列命令。先将 `TCG_DATA_DIR` 设为本机发行数据根的绝对路径。需要 Rust、Node.js 和 npm。服务只监听回环地址，不需要 Python、AI、模型、向量或 SQLite。

```powershell
$ui = "tcg_ui/games/ptcg/frontend"
npm --prefix $ui ci
npm --prefix $ui run build
cargo run --locked -p tcg-ui
```

打开 [本机对战桌](http://127.0.0.1:8783/)。Rust 同源提供静态页面与 API。开发时可同时运行 `npm --prefix $ui run dev`，在 [Vite 开发站](http://127.0.0.1:5175/) 调试。开发站代理同一张牌桌，两站的浏览器草稿互相独立。

启动时从 `manifests/ptcg/current.json` 读取发行。服务核对游戏、赛制、地区、快照、格式和 ABI，验证规则包与 UI 卡表的字节数、SHA-256、配对关系、玩法卡顺序和印次数量。更换发行后需要重新启动。首次对局使用示例牌组和本机生成的随机种子。选择「新对局」可以指定种子用于演练。

## 同机换手和组牌

- 页面首次加载、刷新、新开局和换席时，服务只先发当前席位和版本。确认对方移开视线，再点击「查看手牌」。接手玩家只获取自己席位的投影。单人演练时可关闭顶栏的换手遮挡。
- 点击手牌或场上卡查看信息和可选动作。附能、进化或使用特性时，点选来源后再选高亮目标。支付、搜寻及领取奖赏时，按内核给出的数量选择并确认。点开弃牌区可以查阅已弃卡。
- 工坊按卡名、卡号、印刷编号、特性或招式搜索。两副牌各满 60 张后可开局，内核执行最终构筑校验。工坊为本机双人共享，编辑中的两副草稿对使用这台设备的人可见。
- 编辑会保存当前站点的 `tcg-workbench.ptcg.decks.v1` 浏览器草稿。点击「导入副本」才会读取 `userdata/default/ptcg/drafts/*.json`。每份为两个卡号数组，依次表示玩家 A 和 B，每副可有 0 到 60 张。确认载入会替换当前站点的草稿，服务不修改导入文件。
- 每个服务进程只维护一局。刷新可恢复当前版本，重启不保留对局。过期版本或重复请求会收到 HTTP 409，可点击「同步对局」恢复。席位遮挡适用于可信的同机交接，不提供远程身份认证。

## 验证

```powershell
cargo fmt -p tcg-ui -- --check
cargo clippy --locked -p tcg-ui --all-targets -- -D warnings
cargo test --locked -p tcg-ui -- --include-ignored
cargo build --locked -p tcg-ui
npm --prefix $ui run typecheck
npm --prefix $ui run build
npm --prefix $ui test
npm --prefix $ui run test:live
```

Rust 的实包用例需要同一发行的规则包与配套卡表。两组网页测试通过 Playwright 启动临时 Chrome 配置，可用 `CHROME_PATH` 指定 Chromium 可执行文件。常规测试覆盖桌面和手机布局、卡池检索、组牌和交接。实测使用独立的临时端口、发行副本和合成草稿，检查完整对局、过期提交、刷新恢复、手牌隐私与导入副本只读性。
