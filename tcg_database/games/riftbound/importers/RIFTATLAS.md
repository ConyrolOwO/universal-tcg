# RiftAtlas 回放导入

在仓库根使用 Node.js 22 或更新版本。以下示例假设已将 `TCG_DATA_DIR` 设置为仓外私有数据根。

```powershell
$tool = 'tcg_database/games/riftbound/importers/atlas.mjs'
node --test tcg_database/games/riftbound/importers/atlas.test.mjs
node $tool verify --raw "$env:TCG_DATA_DIR/replays/riftbound/raw"
node $tool import --file $authorizedReplay --id $publicId --run $newRun
node $tool fetch --id $publicId --run $otherNewRun
```

- `verify` 只读配对的 `replays/*.replay.json` 与 `actions/*.ndjson`。在内存中展开 v2 DAG，按日志 ID 保留首次出现，按帧号和时间稳定排序，再逐文件核对字节。集合摘要采用 Phase 0 约定。终端仅输出局数、帧数、操作数和摘要。
- `import` 处理已获授权的本地原件。`fetch` 只向固定服务请求一个明确指定的公开 ID，不跟随重定向。若服务不接受匿名请求，请使用有读取权限的离线文件。网络路径只做模拟响应测试。
- 两种导入都先校验格式，随后在 `TCG_DATA_DIR/replays/riftbound/evidence/<run>/` 独占新建证据目录，保存原始字节与动作转录。重复运行名会失败。原件和转录包含玩家标识、文本及可能的隐藏信息，仅供私有复演核查。不要提交、公开或用作训练样本。
