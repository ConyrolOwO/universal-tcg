# Riftbound V136 牌效源码

维护 `cards/` 中的 Git YAML。正式打包和候选包复现直接读取这些文件与上一级 `schema-dict.yaml`。审阅牌效变更时，以实际归档声明、冻结 V136 回放和原生行为测试为验收依据。

`tcg-db migrate-v136` 用于从冻结旧库提取建议到独立输出目录。批量提取后的 YAML 可按机制核对并合入。旧版导入代码保留给历史候选复现。

`coverage.json` 记录 564 槽基线的来源与覆盖证据。该报告可通过 `audit-v136-yaml` 与同一 Git 树编译出的实包复核。命令的最后两个参数是从先前验证结果独立取得的覆盖报告与卡包摘要。审计会复核冻结来源修订、编译后的槽位归属与覆盖分母，退出码 3 表示复核通过且覆盖尚未达到发布要求。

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
