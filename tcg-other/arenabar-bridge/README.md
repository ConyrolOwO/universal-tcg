# arenabar-bridge

独立的 Rust 离线工具。把 ArenaBar v2 的双方完整视角导入指定的 Riftbound 规则包，只有通过构筑、合法动作、状态比对和独立重放校验的记录才写入 games。源端投降由外部终止标记表示。

## 使用范围

- 仅供已经获授权的接收方在本机使用。完整回放、牌表、快照和失败诊断均按私有数据管理。移除玩家标识后仍含隐藏牌序和行为，不能由此推定拥有训练、转交或公开发布权限。
- 归档只读。所有输出目录必须在 Git 仓库和归档外。使用独立空目录启动新批次，同一目录不要同时运行两个写入进程。source.json 固定索引与规则包的文件 SHA-256。
- 默认不接触网络、数据库、模型或工作台服务。使用根仓当前版本的三个本地 Rust 依赖。升级内核或工作台后，使用新目录重新验收。
- 在单仓根目录运行。先在当前进程设置 TCG_DATA_DIR 和 ARENABAR_ARCHIVE_DIR，后者指向包含 index.csv 和 records 的归档根。CLI 也接受 --archive-dir、--pack、--pack-sha256、--ui-catalog、--out-dir。示例固定本批经发行清单核验的 V136。

~~~powershell
$crate = 'tcg-other/arenabar-bridge'
$packs = Join-Path $env:TCG_DATA_DIR 'packs/riftbound'
$env:ARENABAR_PACK = Join-Path $packs 'riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak'
$env:ARENABAR_PACK_SHA256 = '8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3'
$env:ARENABAR_UI_CATALOG = Join-Path $packs 'riftbound_ui_catalog.zh-CN.json'
$env:ARENABAR_OUT_DIR = Join-Path $env:TCG_DATA_DIR 'replays/riftbound/arenabar_bridge_smoke'
cargo build --manifest-path "$crate/Cargo.toml" --locked --release
$exe = "$crate/target/release/arenabar-bridge.exe"
& $exe audit-cards
& $exe convert --series M00001 --out-dir "$env:ARENABAR_OUT_DIR/one"
& $exe convert --outcomes played --limit 20 --out-dir "$env:ARENABAR_OUT_DIR/final-played20"
& $exe convert --outcomes played,concession --threads 12 --export-snapshots --export-ui-replay --out-dir "$env:ARENABAR_OUT_DIR/final-v136"
& $exe inspect "$env:ARENABAR_OUT_DIR/final-v136/games"
& $exe inspect "$env:ARENABAR_OUT_DIR/final-v136/snapshots"
~~~

inspect 只需同一 SHA 的卡包和导出文件。传入单个 kernel_replay.json 可加 --step N。0 为初次发牌后，1 为先手完成调度后，2 为双方完成调度并推进到首次内核请求，后续编号表示已提交的动作数。到终点时核验分数、胜者和整份原生检查点的摘要。传目录会核验该目录下所有对应文件，任一失败时进程返回非零。只核验本轮子集时应使用独立输出目录。

## 处理和审计口径

1. archive.rs 校验索引路径及键唯一性。audit-cards 默认含 extra、重复、弃权，按初始牌表物理张数计，读取 initialSnapshot 后立即停止。convert 默认选 played、concession，跳过重复、extra、弃权、无结果和筛选外条目。--limit 按符合转换条件的条目计。逐局校验两个文件的 SHA-256、种子、版本和事件序号。按 128 行分批，Rayon 线程逐局解析，默认 6 个线程。内存取决于线程数和最大单局。
2. card_map.rs 用卡包中实际存在的 card_id 建立 CardDefId 索引。可选中文目录须同一 snapshot_id。card_map/printings.tsv 是从本仓只读发行目录生成的印刷号映射，模块开头附可复核 SQL。保留异画字母和 SP 编号，校验基础符文颜色。冲突拒绝绑定，找不到唯一结果记为 unmapped。完整牌表覆盖率与构筑合法率分别统计。
3. kernel_setup.rs 固定初始 playerOrder 为 seat_0 和 seat_1。换备核对英雄、主副牌分区及物理副本，按调度前快照构造堆顶在前的主牌与符文序列。由 PreparedOpening 原生校验两席构筑。TapeRng 保留指定牌序，按战场位置取样，在内核要求的席位顺序调度，检查起手、调度、牌堆、传奇、英雄及战场。认输发生在开局证据齐备之前时按 failed_setup 处理。禁卡按局去重，banned_games_by_card 可重叠。
4. intent.rs 按命令游标、commandId、事件序号关联支付、移动、目标、伤害分配和胜负，映射实体及衍生物。driver.rs 只提交当前内核选票允许的动作，按同一张牌的证据折叠费用或拆成多个原生请求。处理让过、强制单选、移动组、触发与战斗分配。弃牌堆施法须有同一副本从弃牌堆进入结算区的证据。分两次确认的检视以父子窗口、揭示副本和实际抽取副本相互核对，再核验有序牌库前缀。源端明确拒绝且仅关闭窗口的命令可以在状态完整吻合时折叠。仅在 played 源命令已结束、末条命令中有同胜者的 gameWon、内核达到当前胜线且胜者、比分和全部对照字段都已匹配时，允许在原生可选触发二选一选票上拒绝。每次拒绝都重新核对这些条件，并要求内核最终正常判胜。回收牌有多张时根据源序列构造有限随机字并校验内核实际牌底，未知随机结果停止。state.rs 从原子事件归并回合、行动席、分数、手牌数和按位置及控制者区分的单位多重集。源端的轮数按实际开始回合次数换算。允许连锁内部暂态，主行动、收束和终局检查不可调和的差异。精确指在这些可比字段、合法动作与内核独立复播范围内通过。未对两个系统的全部私有内部状态作等价证明。
5. exporter.rs 每局先从序列化记录用 MatchOrigin 重建独立内核，再以 submit_journaled 验证全部提交流与最终证明，成功后原子写入各文件，最后发布 kernel_replay.json。--resume 复验已成功条目，包括本轮请求的附属文件，失败局重试。manifest.json 和 report.jsonl 每次按当前筛选范围重新发布，两个清单以外的旧文件不会被删除。

## 离线禁卡豁免与诊断

`convert` 默认按 Standard 构筑。仅在处理历史人类数据时显式添加 `--allow-banned`，使用新的仓外目录。此开关只允许 `Banned`，仍拒绝 `NotLegal`、`Unreleased`、未知合法性、数量、领域、同名上限或专属限制违规。V136 的 40 张主牌包含单列的 1 张指定英雄，实际 `main` 为 39 张。工作台和赛事入口保持严格。

~~~powershell
$batch = Join-Path $env:TCG_DATA_DIR 'replays/riftbound/arenabar_phaseA_batch10/full-allow-banned'
$env:ARENABAR_PACK = Join-Path $packs 'riftbound_2026-11-29_standard_v136_cards-batch10-953.tcgpak'
$env:ARENABAR_PACK_SHA256 = 'e0c68a1d63a4d1262b54bf38b156037392967efa8746250c9f7412f74014744e'
& $exe convert --outcomes played,concession --threads 12 --allow-banned --export-snapshots --out-dir $batch
& $exe inspect "$batch/games"
& $exe inspect "$batch/snapshots"
~~~

- `source.json` 绑定索引、包和 `allow_banned`，不同策略或未记录策略的旧目录不混写。该文件与 `manifest.json` 在完成时均给出成功局数 `standard_clean` 和 `with_banned_cards`，包括经复验的续转局。清单的 `verified_steps` 同样只累加成功局。逐局 `report.jsonl` 中的失败步数仅表示已通过的前缀。
- 新版回放必须同时携带 `banlist_waived` 和 `banned_cards_present`。仅在实际命中时启用豁免，清单从双方全部注册分区按 card_id 去重排序。无禁卡局固定为 false 和空数组。旧版回放只允许严格复播。`inspect` 即使指定调度前缀也独立核验策略与禁卡清单。完整检查 `games/` 时还会沿同级 `snapshots/` 验证已声明的索引摘要、快照摘要和原生恢复。单独移出的回放仍可核验其终点证明。
- 原生 Standard 快照保留 v1 字节。含禁卡的 v2 在版本号后追加一个值为 1 的豁免字节，纳入校验和，恢复时按规则包复查实际禁卡与构筑。工作台只为无禁卡且通过原有种子和动作核验的局生成可导入牌表。含禁卡的 UI 文件为只读历史，`importable=false`，原因为 `banlist_waived`。
- `unimplemented_cards.json` 对筛选后所有局按 initialSnapshot 计入双方牌表（含备牌和开局失败），副本逐张计数，同局双方使用只记一局。仅有未实现槽的卡进入出场榜。首阻断榜只计动作或状态首处失败且命令主体的槽数大于零、全部未实现的局。另列全包统计、无牌表局和未映射局。
- `divergence_summary.json` 从动作或状态失败中排除上述首阻断，按状态、命令类型、窗口类型、完整选票 schema、差异字段集合和主体卡聚合。前 30 桶的 share 以所有保留局为分母，样例按已通过的决策前缀长度、系列、局号取前 5。`command_index` 从 0 开始。无主体或部分未实现的局仍进入统计，分桶不判定缺陷归属。
- 仅在转换已经拒绝且对应链项、费用、目标或构筑复验凭据齐全时，逐局诊断附加 `external_violation`。`known_external_violations` 按台账编号汇总，开局部分单列 `known_external_setup_games`，不从分歧分母重复扣除。`known_external_divergence_games` 加 `remaining_divergence_games` 等于原 `divergence_games`。原 `top_30` 和失败状态保留，`remaining_top_30` 按未标记分歧重新排序并计算占比。未命中只表示证据尚不足，不能直接推断可修复。

## 文件契约 v2

| 文件 | 内容 |
| --- | --- |
| games/系列_局号.kernel_replay.json | source、series、slot、source_replay_sha256、source_summary_sha256、pack_sha256、format、match_format、outcome、winner_seat、terminal_reason、desensitized。opening 保存两席 card_id 牌序、战场、先手、调度下标、成对回收顺序和后续有限磁带。 |
| decisions 数组 | 从 1 开始的 step、seat、turn、phase、window、request_id、legal_count 和工作台二元组 action。下标仅针对当时的原生选票。source_command_id 为来源命令 ID 的 SHA-256，command_index 为零基下标，source_event_seq_range 是零基闭区间。多个支付步骤可以指向同一来源。bridge_action.kind 为 decline_after_game_won 的步骤是桥接器补步，保留 game_won_sequence、victory_target 和源事件指纹。统计人类选择时应剔除补步，也要区分引擎强制动作和玩家实际命令。 |
| verification 与 concession | verified_steps、checkpoints、reached_terminal、source_score_matches、final_scores、source_scores、checkpoint_sha256 和可选快照索引摘要。bridge_terminal_decline_steps 列出终局补步编号，独立重放复核该列表、胜线、分数、胜者及选票。folded_commands 额外保留已核对的检视子命令、衍生物基地选址及无效果拒绝的命令指纹。认输时保留投降席及命令凭据，内核停在最后一个合法局面。终止检查以投降席对侧为胜者，并核对源端胜负事件与分数。 |
| snapshots/系列_局号.json 及 *_步号.rbck | 每个回合首次主行动和终止边界的 step、turn、seat、文件名和 SHA-256。二进制使用 tcg_riftbound::duel::checkpoint::save 和 restore，含完整开局、原生请求日志、世界和两席投影证明。恢复会重放前缀，耗时与步数有关。分支若需要未记录的随机数会耗尽磁带。 |
| ui/系列_局号.json、ui/decks/ | ui.rs 在有限种子内反排洗牌前牌序，核对所有区域槽位、两席投影、请求和动作。仅当 ui_compatibility.importable 为 true 时，把 required_deck_files 的两份牌表按原字节放入隔离工作台 RIFTBOUND_WORKBENCH_DIR/custom_decks/，再导入 UI 文件。否则仅有历史与原生回放引用，seed 为空。认输记录到达认输点，UI 不会凭空增加认输动作。 |
| manifest.json、report.jsonl | 分别提供总量、分类、前十原因及每条状态、核验步数、来源摘要。耗时 elapsed_seconds 与吞吐 games_per_second 只随 convert 标准输出返回，便于整批逐文件复核。bridge_terminal_declines 计本次成功写出的终局补步数，逐局报告及 UI 文件的 bridge_terminal_decline_steps 给出步号。失败诊断可含席位、回合、请求、意图、差异、实体到 card_id 的字典及最多 48 个候选。card_slots.count 及 unimplemented 标明当前命令主体在指定包中的牌效槽总数和未实现数量，只反映规则包状态。命令和回放摘要用于授权持有者离线定位。 |

转换遇到单局分歧仍继续，进程退出码 0 仅表示批处理顺利完成。当前覆盖不完整，包括部分传奇激活、替代费用、复杂触发与选择、衍生物和连锁时序。核对失败原因及分桶后再决定用途。不得直接把已转换子集视作原始人类对局的代表性样本。

## 检查

~~~powershell
cargo fmt --manifest-path tcg-other/arenabar-bridge/Cargo.toml --check
cargo clippy --manifest-path tcg-other/arenabar-bridge/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path tcg-other/arenabar-bridge/Cargo.toml
cargo test --workspace --locked
~~~

单元测试只用合成夹具。tests/real.rs 在未设置 ARENABAR_ARCHIVE_DIR 时跳过真实数据分支。设置后需提供 ARENABAR_PACK，额外设置 ARENABAR_SMOKE_SERIES 可指定一组应当存在成功记录的索引，强制检查独立重放、快照和断点续转。ARENABAR_WAIVED_SERIES 可指定一组含禁卡的成功局，检查 UI 隔离、篡改拒绝及跨策略续转拒绝。真实冒烟结果写系统临时目录并在测试后清理。

显式设置 `ARENABAR_WAVE1=1`、`ARENABAR_WAVE2=1` 时分别执行两轮真实回归。两组同时启用时提供已核验的 Wave 2 包、SHA-256、简中目录和归档路径。第一组按修正后的证据检查历史样例，第二组按指令下标检查推进、原生拒绝及归因统计。重新转换会拒绝旧版漏检的百炼有色费用、定案前响应和提前横置。独立 inspect 仍核验原包与原始投票日志。
