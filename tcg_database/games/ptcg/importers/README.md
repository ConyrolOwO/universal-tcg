# PTCG 简中标准快照

[快照定义](../catalog/standard-cn.json) 固定 `ptcg-cn-standard-2026-12-21`、简中标准构筑规则、三份原件、导入中间表与配套运行资产。读取及使用限制见 [导入记录](IMPORT.md)。[美版 Expanded](../catalog/ptcg.json) 独立维护。简中示例牌组只跟随卡表发行。

## 内容与边界

[逐卡清单](../rulesets/standard-cn/coverage.csv) 共 2,475 个玩法定义、6,576 条印次索引，覆盖 2,192 张宝可梦、96 张支援者、86 张物品、50 张宝可梦道具、29 张竞技场、14 张特殊能量、8 张基本能量。示例火、水牌组各 60 张。源表、界面索引和覆盖清单使用相同卡号与顺序。`card_ids_sha256` 对每个玩法卡号按顺序追加 LF，再对 UTF-8 字节计算 SHA-256。

[build_cn.py](build_cn.py) 汇总卡源和覆盖情况。[techniques.py](techniques.py) 解析完整招式及伤害算式，[printed_attacks.py](printed_attacks.py) 与 [energy_attacks.py](energy_attacks.py) 核验复合招式和能量操作。[abilities.py](abilities.py)、[equipment.py](equipment.py) 与构建器按印刷文本核验特性、道具、竞技场和特殊能量。[trainers.py](trainers.py) 生成物品与支援者的 PlaySpec、选择和 VM 意图。未匹配的条目不能进入可玩池。

[卡牌 YAML](../rulesets/standard-cn/cards/) 与 [战斗参数](../rulesets/standard-cn/combat.json) 分别记录执行入口和能力参数。运行规则见 [印刷参数解码](../../../../tcg_core/games/ptcg/src/printed.rs) 与 [对局宿主](../../../../tcg_core/games/ptcg/src/duel/)。350 个特性、3,350 个招式属于当前覆盖基线。战斗测试会注入招式，跳过出场、进化或费用前置。复制招式、多重替代和同时触发顺序仍须结合实战与官方裁定核对。

## 离线复建

在仓库根使用已配置 `TCG_DATA_DIR` 的 Python 3.11 以上环境，需要 PyYAML 和 Rust。原件与中间表位于 `database/sources/ptcg/`，两份运行资产位于 `packs/ptcg/`。以下命令以独立候选目录隔离 SQLite、编译和核验。每次选用新目录，避免覆盖其他候选。

~~~powershell
$work = "target/ptcg-build-$([guid]::NewGuid())"
cargo build --locked -p tcg-db
python -B -m tcg_database.games.ptcg.importers.import_cn --out "$work/standard-cn.json"
python -B -m tcg_database.games.ptcg.importers.build_cn --source "$work/standard-cn.json" --out-dir "$work/frozen" --frozen
python -B -m tcg_database.games.ptcg.importers.build_cn --source "$work/standard-cn.json" --out-dir "$work/generated"
python -B -m tcg_database.games.ptcg.importers.snapshot --candidate "$work/generated"
~~~

构建器默认调用仓库下的 `target/debug/tcg-db`，可用 `--cli` 指定其他构建。两种模式都执行 `init-catalog`、`validate-ir`、`build-pack` 和 `inspect-pack`。`--frozen` 逐字节核验规则源，输出当前冻结的 `ptcg-cn.tcgpak`、`ptcg-cn-ui.json`。普通构建在新目录内同时生成 `standard-cn/{cards/,coverage.csv,combat.json}`。候选核验比较完整配对和全部 2,477 份规则文件。补卡时手动审查生成差异，更新冻结定义与回归基线，按 IR 维护约定核对沉淀表。

## 发行核验

在数据根的 `manifests/ptcg/current.json` 登记与 Git 定义匹配的字段和发行提交 `git_sha`。验证器核对六个文件的路径、字节数和 SHA-256，检查游戏、赛制、快照、包头 ABI、卡表内嵌的规则包摘要、印次、卡牌行序、覆盖清单和示例牌组。指定候选发行时使用 `--manifest`。命令只核验清单中提交号的格式，部署时另核对实际检出提交。

~~~powershell
python -B -m tcg_database.games.ptcg.importers.snapshot
python -B -m unittest discover -s tcg_database/games/ptcg/importers -t tcg_database/games/ptcg
ruff format --check tcg_database/games/ptcg/importers
ruff check tcg_database/games/ptcg/importers
~~~

配置数据根后，测试会读取三份原件、中间表及配套运行二件。省略数据根时，纯逻辑和清单错误用例仍可运行，真实资产用例跳过。
