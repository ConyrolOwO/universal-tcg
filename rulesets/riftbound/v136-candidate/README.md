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

继承旧账本时，可在原生能力清单中附加 `historical_compatibility: {previous_schema_sha256: <old-dictionary-sha256>, added_traits: [<new-trait>]}`。审计移除新增的算子注册及列出的特征后，复算旧字典摘要以核对历史证据的适用范围。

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
