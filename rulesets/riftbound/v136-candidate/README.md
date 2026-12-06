# Riftbound V136 牌效源码

维护 `cards/` 中的 Git YAML。正式打包和候选包复现直接读取这些文件与上一级 `schema-dict.yaml`。审阅牌效变更时，以实际归档声明、冻结 V136 回放和原生行为测试为验收依据。

`tcg-db migrate-v136` 用于从冻结旧库提取建议到独立输出目录。批量提取后的 YAML 可按机制核对并合入。旧版导入代码保留给历史候选复现。

`coverage.json` 记录 564 槽基线的来源与覆盖证据。在 `5ccc522` 的干净 Git 导出中运行 `audit-v136-yaml`，可结合从该导出编译的实包复核。命令的最后两个参数是从先前验证结果独立取得的覆盖报告与卡包摘要。审计会复核冻结来源修订、编译后的槽位归属与覆盖分母，退出码 3 表示复核通过且覆盖尚未达到发布要求。

```text
tcg-db audit-v136-yaml <legacy.sqlite3> <legacy-release-id> <catalog.sqlite3> <snapshot-id> rulesets/riftbound/schema-dict.yaml rulesets/riftbound/v136-candidate/cards rulesets/riftbound/v136-candidate/coverage.json <attested-coverage-sha256> <attested-pack-sha256>
```

当前基线覆盖报告的 SHA-256 为 `570e64df7be418b28907700dda212e245460fddfb178a12cb59c002a3384bbff`，实包 SHA-256 为 `90bfdaf468c3262a44ea9303895c619e92e89728fdb502492c59314456f615b9`。

后续按机制批量提交 YAML 和相应的冻结回放证据。单游戏无栈扩展由 `tcg-riftbound` 实现，正式覆盖统计要求至少 80% 纯通用可执行槽并遵守 40 个算子的上限。

## 审阅后半程牌效

1. 将按机制核对的牌效放进 `cards/`，用 `describe-v136-yaml` 从本次实包编译结果取得每张牌的归档声明与 AST 摘要。历史覆盖证据可用 `export-v136-yaml-ledger` 导出，审阅时独立核对账本摘要。
2. 将本批审阅清单置于 `cards/` 的同级目录。记录冻结来源槽、修订、程序摘要、归档声明摘要，以及冻结 V1 和 Rust 实包回放的证据文件、摘要和用例标识。
3. 用 `audit-v136-editorial` 核对完整卡池的来源集合、归档声明归属与覆盖。审计使用已审阅提交的清单摘要和有据可查的账本摘要。引用文件的摘要用于校验审阅证据，回放结果仍由 CI 实跑验收。

```yaml
version: 1
source_release: <frozen-legacy-release>
snapshot: <frozen-snapshot>
schema_sha256: <compiled-dictionary-sha256>
claims:
  - card: <card-id>
    slot: <legacy-source-slot>
    revision: <legacy-revision>
    program_sha256: <legacy-program-sha256>
    declarations:
      - slot: <compiled-component-name>
        ast_sha256: <canonical-ast-sha256>
    witnesses:
      legacy: {path: <relative-fixture-path>, sha256: <file-sha256>, case: <replay-id>}
      native: {path: <relative-fixture-path>, sha256: <file-sha256>, case: <replay-id>}
```

## 独立核验原生 DialectOp

使用原生算子的来源槽在审阅清单中声明 `kind: dialect_ir`。在 `audit-v136-editorial` 命令末尾传入 `--dialect-capabilities <native-capabilities.yaml> <attested-capabilities-sha256>`。原生能力清单使用独立审阅的摘要，记录冻结发行、快照、字典摘要和原生回放测试过的实包摘要。每个算子记录其归档名称、数字 ID、参数顺序、原生绑定证据和冻结 V1 与原生回放证据。

审计逐个核对归档签名。经子程序触达原生算子的来源槽计入 DialectOp 槽，用到的数字 ID 去重后限制为 40 个。纯通用覆盖率继续只计 `generic_ir` 来源槽。

```yaml
version: 1
source_release: <frozen-legacy-release>
snapshot: <frozen-snapshot>
schema_sha256: <compiled-dictionary-sha256>
native_tested_pack_sha256: <pack-sha256-used-for-native-replays>
capabilities:
  - name: <archived-dialect-name>
    id: <archived-numeric-id>
    args: [bool, card]
    native_binding: {path: <native-source-file>, sha256: <file-sha256>, case: <binding-id>}
    witnesses:
      legacy: {path: <relative-fixture-path>, sha256: <file-sha256>, case: <replay-id>}
      native: {path: <relative-fixture-path>, sha256: <file-sha256>, case: <replay-id>}
```

继承旧账本时，在原生能力清单的 `historical_compatibility` 中记录旧字典摘要 `previous_schema_sha256` 及新增的字典项。当前支持 `added_traits`、`added_keywords`、`added_events`、`added_counters`、`added_layers`、`added_actions`、`added_metrics`、`added_stats` 和按单卡登记的 `added_keyword_exclusion_cards`。审计逐项核对并移除新增项及算子注册，再复算旧字典摘要。

## 566 槽验证包

[覆盖凭证](evidence/566/coverage.json) 记录本次审核。经冻结回放与原生回放核对的两个槽位共用一个方言算子。

以 Git 导出目录作为 `witness-root`，保留原生测试和分发源码的字节。先在 `5ccc522` 的导出目录运行历史审计示例，将 `audit-v136-yaml` 换成 `export-v136-yaml-ledger` 并将标准输出以 UTF-8 写入 `ledger.json`。核对以下摘要后，再在当前导出目录运行 `audit-v136-editorial`。

| 输入 | SHA-256 |
| --- | --- |
| `ledger.json` | `45316365b22fd28e7489067cf55057788287d010d9bd140ddc503e72af3ec555` |
| [审阅清单](evidence/566/reviewed.yaml) | `9694f7ccd26c36ae78332cf17fcbe3b3840953cce2256b62eb743ae8497ba8a0` |
| [原生能力清单](evidence/566/native-capabilities.yaml) | `b0136f9a9466003e423169605683f67f650b74a7cbc13fe279effced87eb5c44` |
| 实包 | `7cdb11f05ae68416ea3ecef6cb71e2a76e59a51e28bc4eb830c10c7665714f55` |

## 567 槽验证包

当前基线增加 Hostile Takeover。手牌与盖伏路线使用同一临时换控算子，实包验证响应造成的目标失效、真正的交锋和原控制者基地回召。继续使用上述 564 槽历史账本。

| 输入 | SHA-256 |
| --- | --- |
| [567 槽审阅清单](evidence/567/reviewed.yaml) | `f61cdc06e881918686f0068dfffd85a4f517fa377337564c4c1a10a63f95a23d` |
| [567 槽原生能力清单](evidence/567/native-capabilities.yaml) | `03e22eab4b918b34d8d152c8d469a8a3ca83737ca7a948094524817f21f53e2c` |
| 实包 | `5e34100868aa8871f65930c4685c0faf5084434d033cdc77c56fde5846b44338` |

[覆盖凭证](evidence/567/coverage.json) 核定 567/1,140 个来源槽。三个槽使用两个原生算子，纯通用 IR 为 532/1,122 个可执行槽。

## 571 槽阶段二验证包

新增 Atakhan、Cursed Sarcophagus、Baron Nashor 及衍生战场 Baron Pit 的覆盖凭证。Death From Below 沿用历史覆盖，新补冻结 V136 与原生重打回放。[覆盖报告](evidence/571/coverage.json) 核定 549 张牌、571/1,140 个来源槽、534/1,122 个纯通用 IR 槽和 5 个无栈算子。

继续使用上述 564 槽历史账本，按同一参数顺序运行 `audit-v136-yaml --reviewed`。冻结回放凭证见 [Atakhan](evidence/stage2-atakhan/frozen-replay.json)、[Baron Nashor](evidence/stage2-baron/frozen-replay.json) 和 [放逐关联与死亡重打](evidence/stage2-linked-banish/frozen-replay.json)。

| 输入 | SHA-256 |
| --- | --- |
| [571 槽审阅清单](evidence/571/reviewed.yaml) | `ad9ce9fa2f0c741ebd9c5cada2d2f0a9ec89896cb9806f5e7ca59566ebbe8820` |
| [571 槽原生能力清单](evidence/571/native-capabilities.yaml) | `4598b8179f3dbd58948b412e1263d4c30bcf4ea3731c478c34ae20ee20fdf498` |
| 实包 | `718e08cc37eff3a8831653e42daa41f9769ef61d80f519ad3325529e09778f0d` |

## 588 槽首批赛事验证包

新增 17 张赛事上场卡，覆盖战场观察者、移动与交锋、条件关键字、符文抉择和结束步骤。[覆盖报告](evidence/588/coverage.json) 核定 566 张牌、588/1,140 个来源槽、549/1,122 个纯通用 IR 槽和 7 个无栈算子。

继续使用 564 槽历史账本运行 `audit-v136-yaml --reviewed`。可一次向 `describe-v136-yaml` 传入多个卡牌 ID，顺次输出其归档声明，无需逐张重编译。冻结回放凭证见 [战场观察者](evidence/tournament-sites/frozen-replay.json)、[移动](evidence/tournament-movement/frozen-replay.json)、[符文和结束步骤](evidence/tournament-rune/frozen-replay.json) 和 [交锋与条件牌效](evidence/tournament-combat/frozen-replay.json)。

| 输入 | SHA-256 |
| --- | --- |
| [588 槽审阅清单](evidence/588/reviewed.yaml) | `da87c95d107f54b1a5281a0c25e41b26f220e6981b8b064c61609e43953bc86c` |
| [588 槽原生能力清单](evidence/588/native-capabilities.yaml) | `77fb5babcc10e0d06ed08aaf512f9bfed5f608a6f0bb1133a6b38a572f7cf9b9` |
| 实包 | `7d91b1aa193c0db4a55134b4c07c2876cd3394e1d5b731647705888611da136a` |

## 610 槽第二批赛事验证包

[覆盖报告](evidence/610/coverage.json) 核定 588 张牌、610/1,140 个来源槽、567/1,122 个纯通用 IR 槽和 11 个无栈算子。新增 22 张赛事上场卡。冻结回放凭证覆盖[交锋](evidence/tournament-combat-context/frozen-replay.json)、[落位与费用](evidence/tournament-placement/frozen-replay.json)、[动作观察者](evidence/tournament-action-observers/frozen-replay.json)和[伤害](evidence/tournament-damage/frozen-replay.json)。两次独立打包逐字节一致。

| 输入 | SHA-256 |
| --- | --- |
| [610 槽审阅清单](evidence/610/reviewed.yaml) | `0c52b8ff8700260fd4c28a08541ba3e184f41c809addc3d06677e3f5c1dffcfc` |
| [610 槽原生能力清单](evidence/610/native-capabilities.yaml) | `1cff537ce91cd6113691c79d06302c8fe69621374efb1acf19cde55b9c547c2f` |
| 实包 | `87e8268f7c536b3e14eee519461ebfde321c1842280849a28a5f5b05812cdb51` |
