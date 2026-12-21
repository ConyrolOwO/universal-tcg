# 简中标准卡表导入

在仓库根目录使用 Python 3.11 及以上版本。导入器只依赖标准库。配置 `TCG_DATA_DIR` 后默认使用数据根内的 `database/sources/ptcg/`。也可用 `--cache` 显式指定独立原件目录，用 `--out` 指定中间表。已存在且字节一致的输出保持原样，内容不同则中止。

~~~powershell
python -B -m tcg_database.games.ptcg.importers.import_cn
python -B -m unittest tcg_database.games.ptcg.importers.test_import_cn
~~~

首次缺少原件时，可在确认许可后追加 `--fetch` 从[冻结来源](../catalog/standard-cn.json)下载缺少的三份 JSON、CSV 文件，先核验 SHA-256 再写入。此后可以离线运行。默认生成 `standard-cn.json`。输入和中间表只用于本地研究，不包含卡图，不加入版本库。下载前请阅读 [PTCG-CHS-Datasets 的使用限制](https://github.com/duanxr/PTCG-CHS-Datasets/blob/5b507fb0ac457efb73f653095c63586ff7124581/README.md)，数据来自官方卡牌信息，由 duanxr 整理，仅供非商业、学术或研究用途，未经许可不得再分发。

## 2026-12-21 快照

依据[简中官方标准赛制](https://www.pokemon.cn/tcg-rules-regulation)（11 月 16 日更新，11 月 6 日起生效）选取 G、H、I、J 标记和八种基本能量。官方白名单中 28 种训练家旧卡归入当前同名卡。博士的研究、老大的指令忽略人物差异。已知特典卡排期单独核实，例如 [SVP-498 庆祝开场乐](https://www.pokemon.cn/tcg/event/24951.html)在 2027 年 1 月 5 日才开始实物兑换，本次排除。系列日期不能证明每张活动特典的实际发行日。

合并闪卡、异画和同效果复刻后得到 2,475 个定义，含 2,192 张宝可梦、96 张支援者、86 张物品、50 张道具、29 张竞技场、14 张特殊能量和 8 张基本能量。各定义的 `prints` 共 6,576 条索引，其中 389 条无数字卡号的记录使用本地来源 ID（`local`）。同名卡按属性、体力、进化阶段、撤退、弱点、抗性、招式和特性等字段拆分。冻结结果由测试锁定，脚本支持范围另由牌效编译器统计。

## 复核边界

- [PokéAPI 的物种名和进化数据](https://github.com/PokeAPI/pokeapi/tree/b5b860c21d16c158c53cf5a26bc576fac17ea1e9/data/v2/csv)补充进化前名称。仅对卡面明确为进化卡的记录生效，另处理训练家、地区形态与古代化石。
- 制作快照时对照 [Cryst 卡表](https://tcg.mik.moe/) 140 系列的公开索引和本地英文 Expanded 数据。6,187 条有编号的索引均能找到对应记录。来源间有出入的数值保留核对逻辑。印次修正见 `REPRINTS`，含 CBB7C 的小霞的可达鸭。SVP-171、004、120 分别参考英文 TEF 002、SVP 027、SVP 003 补伤害、撤退或订正弱点。这些跨版本校正仍需结合官方简中实卡逐一确认。
- 厄诡椪 碧草面具的 CSVH5C-003 与 CSVNC-010、SVP-319 所录「草之神乐」的附着对象不同。保留 CSVH5C-003 作为主编号，正文采用后两印次一致的表述，允许附着于己方任意一只宝可梦。[官方英文版 DRI 026 招式说明](https://www.pokemon.com/uk/pokemon-news/preview-four-different-ogerpon-in-pokemon-tcg-scarlet-violet-destined-rivals)也支持这一判定。
- [30thP-002 小火龙](https://www.tcgcollector.com/cards/59255/charmander-30th-celebration-promos-002-30th-p)的「火花」弃置 1 个能量，数据源把「能量」误写为「能力」。[SVP-102 小磁怪](https://www.tcgcollector.com/cards/57257/magnemite-scarlet-and-violet-promos-102-sv-p)的「磁力充能」从弃牌区选基本雷能量，数据源中的属性写成「4」，另见[官方繁中同招式](https://asia.pokemon-card.com/tw/card-search/detail/8091/)。保留原始数据以核对指纹，按核对结果执行并在界面更正。
- 当前结果是冻结源的候选卡表，无法证明官网收录齐全或所有印次均已勘误。升级时应重核发行日、白名单、特典卡、字段差异和进化链，再更新来源版本、校验值和回归基线。
