# Riftbound S5 禁牌后 OOD 大赛八强参考卡组库（`tournament-ood`）

> **与主线训练池严格隔离**：主线自博弈/种群训练继续固定使用 `tcg_database/games/riftbound/decks/tournament/` 中的 **36 套基线大赛卡组**（`origin_kind: "tournament"`）。本目录专门收录 **2026-11-23 禁牌生效后**最新 12 场未进入训练池的大赛前八构筑（共 **94 套可用卡表**，`origin_kind: "tournament_ood"`），用于 OOD 泛化评测与 V136 单卡补齐回归验证。

## 目录结构与隔离约定

| 子目录 | 赛事范围 | 场次 | 可用卡表 | `origin_kind` | 用途 |
| --- | --- | ---: | ---: | --- | --- |
| `major/` | 6 场 OOD 区域/大型赛事 Top 8（注：Las Vegas RC 第 7、8 名官方未公开卡表） | 6 | 46 | `tournament_ood` | 一线大赛 OOD 泛化评测、新体系回归 |
| `city/` | 6 场中国区 100+ 人城市赛/特别场 Top 8 | 6 | 48 | `tournament_ood` | 扩展 OOD 多样性评测、中长尾体系回归 |

- **严禁**在本目录下放置非 `DeckSpec` 的 `.json` 文件（`tcg-db build-reference-decks` 会递归收集 `*.json`）。
- 每套卡组均符合 `tcg_pack::DeckSpec` 严格结构：`1 legend + 1 chosen_champion + 39 main + 12 runes + 3 battlefields + 10 sideboard`（Hexgate 源 40 张主牌已按 Legend 英雄 Tag 拆分 1 张 `chosen_champion`，并在 `metadata.attributes.chosen_champion_split_from_main` 中标记）。
- 与 `tcg_database/games/riftbound/decks/tournament/` 的 `deck_id` 零冲突；入库 `reference_decks` 表时可通过 `json_extract(metadata_json, '$.origin_kind') = 'tournament_ood'` 与主线 36 套（`'tournament'`）严格区分。

## 赛事总览与当前内核覆盖快照

- **`pack689`（当前训练运行包，663 卡 / 689 槽）**：Major Bo1 可跑 **25/46**，全部 12 场 Bo1 可跑 **50/94**。
- **`yaml701`（含 `cards-batch1` 提交 `bc7fc2c`，673 卡 / 701 槽，重编 `.tcgpak` 即生效）**：Major Bo1 可跑 **27/46**（含备牌 **23/46**），全部 12 场 Bo1 可跑 **53/94**（含备牌 **46/94**）。

| 层级 | 赛事 | 日期 | 参赛人数 | 可用卡表 | `yaml701` Bo1 可跑 | `yaml701` 全表含 SB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `major` | 青岛区域公开赛（第五赛季区域公开赛 青岛站 (Regional Open)） | 2026-12-05 | 1240 | 8/8 | 4/8 | 2/8 |
| `major` | Convergence V 线上公开赛（Convergence V (Online Open)） | 2026-12-06 | 269 | 8/8 | 7/8 | 7/8 |
| `major` | 巴尔的摩 $10K 大赛（Pro-Play Summit: Baltimore $10,000 Cash Tournament） | 2026-12-12 | 64 | 8/8 | 3/8 | 3/8 |
| `major` | 布达佩斯 Lunar Revel 挑战赛（Budapest Showdown - Lunar Revel Challenge） | 2026-11-29 | 81 | 8/8 | 5/8 | 4/8 |
| `city` | 青岛城市赛特别场A（青岛区域公开赛 城市赛特别场A） | 2026-12-06 | 121 | 8/8 | 5/8 | 5/8 |
| `city` | 青岛城市赛特别场B（青岛区域公开赛 城市赛特别场B） | 2026-12-06 | 124 | 8/8 | 3/8 | 3/8 |
| `city` | 青岛城市赛特别场C（青岛区域公开赛 城市赛特别场C） | 2026-12-06 | 104 | 8/8 | 4/8 | 3/8 |
| `city` | 上海城市挑战赛 12.12（上海城市挑战赛 12.12） | 2026-12-12 | 128 | 8/8 | 7/8 | 6/8 |
| `city` | 深圳城市挑战赛 12.12（深圳城市挑战赛 12.12） | 2026-12-12 | 128 | 8/8 | 4/8 | 4/8 |
| `city` | 广州城市挑战赛 12.12（广州城市挑战赛 12.12） | 2026-12-12 | 106 | 8/8 | 3/8 | 2/8 |
| `major` | 拉斯维加斯区域冠军赛（Las Vegas Regional Championship (NA RC)） | 2026-12-11 | 373 | 6/8 | 3/6 | 3/6 |
| `major` | Runes & Rift $9K 周年赛（Runes & Rift $9K Anniversary Tournament） | 2026-11-28 | 171 | 8/8 | 5/8 | 4/8 |

## 全部 94 套卡组索引（按 `yaml701` 缺卡标注）

| `deck_id` | 子目录 | 赛事 | 名次 | 传奇 | `yaml701` Bo1 缺卡 | `yaml701` 仅 SB 缺卡 |
| --- | --- | --- | ---: | --- | --- | --- |
| `qingdao-ro-01-kennen` | `major/` | 青岛区域公开赛 | #1 | 凯南 | ✅ 完整 | ✅ |
| `qingdao-ro-02-diana` | `major/` | 青岛区域公开赛 | #2 | 黛安娜 | `acceptable-losses` | `acceptable-losses` |
| `qingdao-ro-03-fiora` | `major/` | 青岛区域公开赛 | #3 | 菲奥娜 | ✅ 完整 | `dockside-lock-up` |
| `qingdao-ro-04-azir` | `major/` | 青岛区域公开赛 | #4 | 阿兹尔 | `arise`, `azir-sovereign`, `emperor-of-the-sands`, `guards` | ✅ |
| `qingdao-ro-05-diana` | `major/` | 青岛区域公开赛 | #5 | 黛安娜 | ✅ 完整 | `acceptable-losses` |
| `qingdao-ro-06-azir` | `major/` | 青岛区域公开赛 | #6 | 阿兹尔 | `arise`, `azir-sovereign`, `emperor-of-the-sands`, `guards` | ✅ |
| `qingdao-ro-07-lillia` | `major/` | 青岛区域公开赛 | #7 | 莉莉娅 | `the-academy` | ✅ |
| `qingdao-ro-08-lillia` | `major/` | 青岛区域公开赛 | #8 | 莉莉娅 | ✅ 完整 | ✅ |
| `convergence-v-01-fiora` | `major/` | Convergence V 线上公开赛 | #1 | 菲奥娜 | ✅ 完整 | ✅ |
| `convergence-v-02-lillia` | `major/` | Convergence V 线上公开赛 | #2 | 莉莉娅 | ✅ 完整 | ✅ |
| `convergence-v-03-nasus` | `major/` | Convergence V 线上公开赛 | #3 | 内瑟斯 | ✅ 完整 | ✅ |
| `convergence-v-04-kaisa` | `major/` | Convergence V 线上公开赛 | #4 | 卡莎 | ✅ 完整 | ✅ |
| `convergence-v-05-kaisa` | `major/` | Convergence V 线上公开赛 | #5 | 卡莎 | ✅ 完整 | ✅ |
| `convergence-v-06-nasus` | `major/` | Convergence V 线上公开赛 | #6 | 内瑟斯 | `siphoning-strike` | `turn-to-dust` |
| `convergence-v-07-irelia` | `major/` | Convergence V 线上公开赛 | #7 | 艾瑞莉娅 | ✅ 完整 | ✅ |
| `convergence-v-08-lillia` | `major/` | Convergence V 线上公开赛 | #8 | 莉莉娅 | ✅ 完整 | ✅ |
| `baltimore-10k-01-kaisa` | `major/` | 巴尔的摩 $10K 大赛 | #1 | 卡莎 | `heisho-shell-of-the-world` | ✅ |
| `baltimore-10k-02-lillia` | `major/` | 巴尔的摩 $10K 大赛 | #2 | 莉莉娅 | ✅ 完整 | ✅ |
| `baltimore-10k-03-riven` | `major/` | 巴尔的摩 $10K 大赛 | #3 | 锐雯 | ✅ 完整 | ✅ |
| `baltimore-10k-04-irelia` | `major/` | 巴尔的摩 $10K 大赛 | #4 | 艾瑞莉娅 | ✅ 完整 | ✅ |
| `baltimore-10k-05-reksai` | `major/` | 巴尔的摩 $10K 大赛 | #5 | 雷克塞 | `imperial-decree`, `lingering-animus`, `rek-sai-breacher`, `shimmering-swimmer`, `undertitan`, `void-burrower` | `facebreaker` |
| `baltimore-10k-06-reksai` | `major/` | 巴尔的摩 $10K 大赛 | #6 | 雷克塞 | `imperial-decree`, `noxian-emissary`, `rek-sai-breacher`, `rengar-pouncing`, `shimmering-swimmer`, `undertitan`, `void-burrower` | ✅ |
| `baltimore-10k-07-reksai` | `major/` | 巴尔的摩 $10K 大赛 | #7 | 雷克塞 | `imperial-decree`, `noxian-emissary`, `rek-sai-breacher`, `rengar-pouncing`, `shimmering-swimmer`, `undertitan`, `void-burrower` | `rek-sai-breacher` |
| `baltimore-10k-08-nasus` | `major/` | 巴尔的摩 $10K 大赛 | #8 | 内瑟斯 | `siphoning-strike` | ✅ |
| `budapest-lunar-01-rengar` | `major/` | 布达佩斯 Lunar Revel 挑战赛 | #1 | 雷恩加尔 | ✅ 完整 | ✅ |
| `budapest-lunar-02-irelia` | `major/` | 布达佩斯 Lunar Revel 挑战赛 | #2 | 艾瑞莉娅 | ✅ 完整 | ✅ |
| `budapest-lunar-03-nasus` | `major/` | 布达佩斯 Lunar Revel 挑战赛 | #3 | 内瑟斯 | ✅ 完整 | ✅ |
| `budapest-lunar-04-sett` | `major/` | 布达佩斯 Lunar Revel 挑战赛 | #4 | 瑟提 | ✅ 完整 | `imperial-decree` |
| `budapest-lunar-05-mordekaiser` | `major/` | 布达佩斯 Lunar Revel 挑战赛 | #5 | 莫德凯撒 | `imperial-decree`, `iron-revenant`, `mordekaiser-twice-slain`, `rek-sai-breacher`, `rengar-pouncing`, `shen-kinkou`, `spectral-matron` | `imperial-decree` |
| `budapest-lunar-06-azir` | `major/` | 布达佩斯 Lunar Revel 挑战赛 | #6 | 阿兹尔 | `arise`, `azir-sovereign`, `emperor-of-the-sands`, `guards` | ✅ |
| `budapest-lunar-07-azir` | `major/` | 布达佩斯 Lunar Revel 挑战赛 | #7 | 阿兹尔 | `arise`, `azir-sovereign`, `emperor-of-the-sands`, `guards` | ✅ |
| `budapest-lunar-08-diana` | `major/` | 布达佩斯 Lunar Revel 挑战赛 | #8 | 黛安娜 | ✅ 完整 | ✅ |
| `qingdao-sp-a-01-diana` | `city/` | 青岛城市赛特别场A | #1 | 黛安娜 | `acceptable-losses` | ✅ |
| `qingdao-sp-a-02-vex` | `city/` | 青岛城市赛特别场A | #2 | 薇古丝 | ✅ 完整 | ✅ |
| `qingdao-sp-a-03-irelia` | `city/` | 青岛城市赛特别场A | #3 | 艾瑞莉娅 | ✅ 完整 | ✅ |
| `qingdao-sp-a-04-nasus` | `city/` | 青岛城市赛特别场A | #4 | 内瑟斯 | ✅ 完整 | ✅ |
| `qingdao-sp-a-05-diana` | `city/` | 青岛城市赛特别场A | #5 | 黛安娜 | ✅ 完整 | ✅ |
| `qingdao-sp-a-06-kennen` | `city/` | 青岛城市赛特别场A | #6 | 凯南 | ✅ 完整 | ✅ |
| `qingdao-sp-a-07-kaisa` | `city/` | 青岛城市赛特别场A | #7 | 卡莎 | `heisho-shell-of-the-world` | `mel-newly-awakened` |
| `qingdao-sp-a-08-zed` | `city/` | 青岛城市赛特别场A | #8 | 劫 | `death-mark`, `gust-monk`, `illaoi-prophet-of-the-great-kraken`, `master-of-shadows`, `stargazer`, `zed-from-the-shadows` | `stargazer` |
| `qingdao-sp-b-01-lillia` | `city/` | 青岛城市赛特别场B | #1 | 莉莉娅 | ✅ 完整 | ✅ |
| `qingdao-sp-b-02-sett` | `city/` | 青岛城市赛特别场B | #2 | 瑟提 | `lucian-merciless` | `ambessa-the-wolf`, `lucian-merciless` |
| `qingdao-sp-b-03-azir` | `city/` | 青岛城市赛特别场B | #3 | 阿兹尔 | `arise`, `azir-sovereign`, `emperor-of-the-sands`, `guards` | ✅ |
| `qingdao-sp-b-04-vex` | `city/` | 青岛城市赛特别场B | #4 | 薇古丝 | `durand-memorial` | ✅ |
| `qingdao-sp-b-05-sett` | `city/` | 青岛城市赛特别场B | #5 | 瑟提 | `lucian-merciless` | `lucian-merciless` |
| `qingdao-sp-b-06-diana` | `city/` | 青岛城市赛特别场B | #6 | 黛安娜 | ✅ 完整 | ✅ |
| `qingdao-sp-b-07-kaisa` | `city/` | 青岛城市赛特别场B | #7 | 卡莎 | `piltovan-guidebot`, `rek-sai-breacher` | `ekko-revolutionary`, `kai-sa-rebel`, `mel-newly-awakened` |
| `qingdao-sp-b-08-nasus` | `city/` | 青岛城市赛特别场B | #8 | 内瑟斯 | ✅ 完整 | ✅ |
| `qingdao-sp-c-01-lillia` | `city/` | 青岛城市赛特别场C | #1 | 莉莉娅 | ✅ 完整 | ✅ |
| `qingdao-sp-c-02-master-yi` | `city/` | 青岛城市赛特别场C | #2 | 易大师 | ✅ 完整 | ✅ |
| `qingdao-sp-c-03-sett` | `city/` | 青岛城市赛特别场C | #3 | 瑟提 | `lucian-merciless` | `cannon-barrage` |
| `qingdao-sp-c-04-master-yi` | `city/` | 青岛城市赛特别场C | #4 | 易大师 | `thwonk` | ✅ |
| `qingdao-sp-c-05-lillia` | `city/` | 青岛城市赛特别场C | #5 | 莉莉娅 | ✅ 完整 | ✅ |
| `qingdao-sp-c-06-diana` | `city/` | 青岛城市赛特别场C | #6 | 黛安娜 | ✅ 完整 | `acceptable-losses` |
| `qingdao-sp-c-07-vex` | `city/` | 青岛城市赛特别场C | #7 | 薇古丝 | `fortified-position` | ✅ |
| `qingdao-sp-c-08-reksai` | `city/` | 青岛城市赛特别场C | #8 | 雷克塞 | `imperial-decree`, `noxian-emissary`, `rek-sai-breacher`, `shimmering-swimmer`, `undertitan`, `void-burrower` | `forge-of-the-future`, `imperial-decree` |
| `shanghai-1212-01-fiora` | `city/` | 上海城市挑战赛 12.12 | #1 | 菲奥娜 | `shen-kinkou` | ✅ |
| `shanghai-1212-02-irelia` | `city/` | 上海城市挑战赛 12.12 | #2 | 艾瑞莉娅 | ✅ 完整 | ✅ |
| `shanghai-1212-03-kennen` | `city/` | 上海城市挑战赛 12.12 | #3 | 凯南 | ✅ 完整 | ✅ |
| `shanghai-1212-04-lillia` | `city/` | 上海城市挑战赛 12.12 | #4 | 莉莉娅 | ✅ 完整 | ✅ |
| `shanghai-1212-05-fiora` | `city/` | 上海城市挑战赛 12.12 | #5 | 菲奥娜 | ✅ 完整 | ✅ |
| `shanghai-1212-06-sett` | `city/` | 上海城市挑战赛 12.12 | #6 | 瑟提 | ✅ 完整 | ✅ |
| `shanghai-1212-07-master-yi` | `city/` | 上海城市挑战赛 12.12 | #7 | 易大师 | ✅ 完整 | `wielder-of-water` |
| `shanghai-1212-08-nasus` | `city/` | 上海城市挑战赛 12.12 | #8 | 内瑟斯 | ✅ 完整 | ✅ |
| `shenzhen-1212-01-ezreal` | `city/` | 深圳城市挑战赛 12.12 | #1 | 伊泽瑞尔 | `bewitching-spirit`, `card-sharp`, `heisho-shell-of-the-world`, `prodigal-explorer`, `the-list` | `gust-monk`, `turn-to-dust` |
| `shenzhen-1212-02-kennen` | `city/` | 深圳城市挑战赛 12.12 | #2 | 凯南 | ✅ 完整 | ✅ |
| `shenzhen-1212-03-mordekaiser` | `city/` | 深圳城市挑战赛 12.12 | #3 | 莫德凯撒 | `iron-revenant` | `divine-judgment` |
| `shenzhen-1212-04-diana` | `city/` | 深圳城市挑战赛 12.12 | #4 | 黛安娜 | `acceptable-losses` | `acceptable-losses` |
| `shenzhen-1212-05-leblanc` | `city/` | 深圳城市挑战赛 12.12 | #5 | 乐芙兰 | ✅ 完整 | ✅ |
| `shenzhen-1212-06-fiora` | `city/` | 深圳城市挑战赛 12.12 | #6 | 菲奥娜 | ✅ 完整 | ✅ |
| `shenzhen-1212-07-nasus` | `city/` | 深圳城市挑战赛 12.12 | #7 | 内瑟斯 | ✅ 完整 | ✅ |
| `shenzhen-1212-08-vex` | `city/` | 深圳城市挑战赛 12.12 | #8 | 薇古丝 | `meditation` | ✅ |
| `guangzhou-1212-01-vex` | `city/` | 广州城市挑战赛 12.12 | #1 | 薇古丝 | `fortified-position`, `mindsplitter` | ✅ |
| `guangzhou-1212-02-nasus` | `city/` | 广州城市挑战赛 12.12 | #2 | 内瑟斯 | ✅ 完整 | ✅ |
| `guangzhou-1212-03-kennen` | `city/` | 广州城市挑战赛 12.12 | #3 | 凯南 | ✅ 完整 | ✅ |
| `guangzhou-1212-04-azir` | `city/` | 广州城市挑战赛 12.12 | #4 | 阿兹尔 | `arise`, `azir-sovereign`, `emperor-of-the-sands`, `guards` | ✅ |
| `guangzhou-1212-05-master-yi` | `city/` | 广州城市挑战赛 12.12 | #5 | 易大师 | `legion-marauder` | ✅ |
| `guangzhou-1212-06-nasus` | `city/` | 广州城市挑战赛 12.12 | #6 | 内瑟斯 | ✅ 完整 | `helm-of-suppression` |
| `guangzhou-1212-07-reksai` | `city/` | 广州城市挑战赛 12.12 | #7 | 雷克塞 | `rek-sai-breacher`, `rengar-pouncing`, `shimmering-swimmer`, `undertitan`, `void-burrower` | `imperial-decree` |
| `guangzhou-1212-08-diana` | `city/` | 广州城市挑战赛 12.12 | #8 | 黛安娜 | `acceptable-losses` | `acceptable-losses` |
| `lasvegas-rc-01-kennen` | `major/` | 拉斯维加斯区域冠军赛 | #1 | 凯南 | `illaoi-prophet-of-the-great-kraken` | ✅ |
| `lasvegas-rc-02-sett` | `major/` | 拉斯维加斯区域冠军赛 | #2 | 瑟提 | ✅ 完整 | ✅ |
| `lasvegas-rc-03-reksai` | `major/` | 拉斯维加斯区域冠军赛 | #3 | 雷克塞 | `imperial-decree`, `lingering-animus`, `rek-sai-breacher`, `undertitan`, `void-burrower` | `imperial-decree` |
| `lasvegas-rc-04-azir` | `major/` | 拉斯维加斯区域冠军赛 | #4 | 阿兹尔 | `arise`, `azir-sovereign`, `emperor-of-the-sands`, `guards` | ✅ |
| `lasvegas-rc-05-kennen` | `major/` | 拉斯维加斯区域冠军赛 | #5 | 凯南 | ✅ 完整 | ✅ |
| `lasvegas-rc-06-nasus` | `major/` | 拉斯维加斯区域冠军赛 | #6 | 内瑟斯 | ✅ 完整 | ✅ |
| `runesrift-9k-01-azir` | `major/` | Runes & Rift $9K 周年赛 | #1 | 阿兹尔 | `arise`, `azir-sovereign`, `emperor-of-the-sands`, `guards` | ✅ |
| `runesrift-9k-02-fiora` | `major/` | Runes & Rift $9K 周年赛 | #2 | 菲奥娜 | `forgotten-library` | ✅ |
| `runesrift-9k-03-master-yi` | `major/` | Runes & Rift $9K 周年赛 | #3 | 易大师 | ✅ 完整 | ✅ |
| `runesrift-9k-04-irelia` | `major/` | Runes & Rift $9K 周年赛 | #4 | 艾瑞莉娅 | ✅ 完整 | ✅ |
| `runesrift-9k-05-irelia` | `major/` | Runes & Rift $9K 周年赛 | #5 | 艾瑞莉娅 | ✅ 完整 | ✅ |
| `runesrift-9k-06-fiora` | `major/` | Runes & Rift $9K 周年赛 | #6 | 菲奥娜 | ✅ 完整 | ✅ |
| `runesrift-9k-07-azir` | `major/` | Runes & Rift $9K 周年赛 | #7 | 阿兹尔 | `arise`, `azir-sovereign`, `emperor-of-the-sands`, `guards` | ✅ |
| `runesrift-9k-08-sett` | `major/` | Runes & Rift $9K 周年赛 | #8 | 瑟提 | ✅ 完整 | `dockside-lock-up` |
