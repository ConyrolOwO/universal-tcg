"""仅限 CPU 的 G1 后果采集复测。冻结历史只用于构造起点，绝不选择后续动作。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.assets import optional_default
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths

P0 = local.ROOT / "target/v5-p0-feasibility"
OUT = local.ROOT / "target/v5-g0-g1-bundle"
MANIFEST = optional_default("frame_manifest.json")
PASS = [[0, 1, 0, 0], [0, 0, 0, 0]]
REPEATS = 3


def _read(path):
    return path.read_text(encoding="utf8")


def _digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _pool(ext, path=None):
    return ext.Feat4EnvPool(
        str(local.DEFAULT_PACK_PATH),
        str(path or local.DEFAULT_DECKS_DIR),
        1,
        known_to_viewer=True,
        enable_privileged=True,
    )


def _submit(pool, paths):
    for path in paths:
        assert pool.step([(0, path)]) == [None]


def _prepare(pool, case, req=None):
    pool.reset([tuple(case["setup"])], first_seat=case.get("first", 0))
    _submit(pool, case["history"])
    if req is not None:
        _submit(pool, [r["targets"][0] for r in case["trace"] if r["req"] < req])
        assert int(pool.observe()["frames"][0, 1]) == req


def _check_unchanged(pool, original):
    current = pool.observe()
    assert current.keys() == original.keys()
    assert all(np.array_equal(v, current[k]) for k, v in original.items())


def _summary(rows, times):
    # 与 P0 一样按完整结算的根数计，不把部分战力真值累加入分母。
    elapsed = sum(times) * 1e-9
    valid = sum(r["mask"]["score"] for r in rows)
    return {
        "n": len(rows),
        "valid": valid,
        "reasons": dict(Counter(r["reason"] for r in rows)),
        "valid_ratio": valid / len(rows),
        "fields": {
            "score": valid,
            "alive": [sum(r["mask"]["alive"][i] for r in rows) for i in range(2)],
            "control": sum(r["mask"]["control"] for r in rows),
            "combat": sum(r["mask"]["combat"] for r in rows),
        },
        "elapsed_s": elapsed,
        "attempts_per_s": len(rows) / elapsed,
        "valid_per_s": valid / elapsed,
    }


def _remeasure(pool, wire, times, **targets):
    # 相同根预热一次，三次重复仅取中位耗时。返回值含跨语言转换，排除重放和断言。
    result = pool.collect_consequence(0, wire, **targets)
    ns = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        check = pool.collect_consequence(0, wire, **targets)
        ns.append(perf_counter_ns() - start)
        assert result == check
    times.append(median(ns))
    return dict(result, elapsed_ns=ns)


def _seat_change(pool, row):
    # 旧实验只比较当前行动席的已知牌位。复放旧拒绝而本轮接纳的请求，核对
    # 当前视角何时切换。双方各自的知识是否改变另由 Rust 逐席逐步判定。
    history = []
    for _ in range(row["steps"] + 1):
        obs = pool.observe()
        history.append(
            dict(
                actor=int(obs["frames"][0, 0]),
                request=int(obs["frames"][0, 1]),
                known=len(obs["known_deck_positions"]),
                revealed=len(obs["revealed_faces"]),
            )
        )
        if len(history) > row["steps"]:
            break
        seq = pool.legal_sequences(0, 4096)
        assert seq["exhaustive"]
        actions = [p.tolist() for p in split_paths(seq)]
        assert PASS in actions or len(actions) == 1
        if pool.step([(0, PASS if PASS in actions else actions[0])]) != [None]:
            break
    assert any(r["actor"] != history[0]["actor"] and r["known"] != history[0]["known"] for r in history)
    assert not any(row["events"].values())
    return history


def _chains(ext, previous):
    pool = _pool(ext)
    frames = {f["id"]: f for f in json.loads(_read(MANIFEST))}
    baseline = json.loads(_read(P0 / "task3_chains.json"))
    assert len(baseline) == len({r["frame"] for r in baseline}) == 147
    times, rows, snapshots = [], [], {}
    matrix = defaultdict(Counter)
    for old in baseline:
        frame = frames[old["frame"]]
        _prepare(pool, frame)
        origin = pool.observe()
        assert origin["global"][0, 6] > 0 and origin["frames"][0, 1] == frame["request"]
        assert any(p.tolist() == PASS for p in split_paths(pool.legal_sequences(0, 4096)))
        r = _remeasure(pool, PASS, times)
        assert r["before"] == old["start"] and r["actor"] == old["viewer"]
        if r["mask"]["score"]:
            assert r["reason"] in {"quiet", "terminal"} and not any(r["events"].values())
            if old["valid"]:
                assert r["scores"] == old["scores"] and r["winner"] == old["winner"]
        if r["reason"] == "quiet":
            assert not (r["chain"] or r["pending_triggers"]) and r["showdown"] is None
        if r["reason"] == "terminal":
            full = pool.collect_consequence(0, PASS, snapshot=True)
            assert full["snapshot"]["scores"] == r["scores"]
            assert full["pre_terminal"]["scores"] == r["before_last"]
            snapshots[frame["id"]] = _snapshot_hashes(full)
        _check_unchanged(pool, origin)
        if not old["valid"] and r["mask"]["score"]:
            r["knowledge_comparison"] = _seat_change(pool, r)
        matrix[old["status"]][r["reason"]] += 1
        rows.append(dict(frame=old["frame"], old_valid=old["valid"], old_reason=old["status"], **r))
    summary = _summary(rows, times)
    prior = previous["frames_per_second"]["chain"] * sum(r["valid"] for r in baseline) / len(baseline)
    summary.update(
        baseline_valid_per_s=prior,
        speedup=summary["valid_per_s"] / prior,
        transitions=matrix,
        changed=[r["frame"] for r in rows if r["old_valid"] != r["mask"]["score"]],
        event_counts={k: sum(r["events"][k] for r in rows) for k in rows[0]["events"]},
        partial_combat=sum(r["mask"]["combat"] and not r["mask"]["score"] for r in rows),
        terminal_with_events=sum(r["reason"] == "terminal" and any(r["events"].values()) for r in rows),
    )
    return dict(summary=summary, rows=rows, terminal_digests=snapshots)


def _snapshot_hashes(row):
    # 完整快照含私有世界与随机态，落盘只写证明摘要。
    result = {}
    for key in ("pre_terminal", "snapshot"):
        snap = row[key]
        assert bytes(snap["world"]).startswith(b"TCGWLD") and len(snap["rng"]) == 32
        assert len(snap["seats"]) == 2 and all(snap["seats"])
        result[key] = {
            "scores": snap["scores"],
            "world_bytes": len(snap["world"]),
            "sha256": hashlib.sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest(),
        }
    return result


def _relay(ext):
    pools, rows, times = {}, [], []
    for case in json.loads(_read(P0 / "relay_cases.json")):
        name = case["variant"]
        if name not in pools:
            pools[name] = _pool(ext, None if name == "base" else P0 / "decks" / name)
        pool = pools[name]
        _prepare(pool, case, 15)
        obs = pool.observe()
        wire = case["trace"][8]["targets"][0]
        enemy, field = [s[1] for s in wire if s[0] == 1]
        hdr = obs["token_header"]
        rel = obs["rel_bitmask_u16"].reshape(len(hdr), len(hdr))
        units = (hdr[:, 0] == 10) & (hdr[:, 1] == 0) & (obs["entity_dyn"][:, 8] == 1)
        (friendly,) = np.flatnonzero(units & (rel[:, field] & 1 != 0)).tolist()
        r = _remeasure(pool, wire, times, entities=[friendly, enemy], battlefield=field)
        assert r["reason"] == "quiet" and r["scores"] == case["score"]
        assert all(r["mask"]["alive"]) and all(r["mask"].values())
        waste = name != "base"
        assert r["battle"]["might"] == [4 if waste else 6, 5]
        assert r["labels"] == {
            "score": [0, int(waste)],
            "alive": [int(not waste), int(waste)],
            "control": 2 if waste else 1,
            "combat": 1 if waste else 3,
        }
        assert len({u["id"] for u in r["tracked"]}) == 2
        _check_unchanged(pool, obs)
        rows.append(dict(seed=case["seed"], variant=name, **r))
    assert len(rows) == 58
    return dict(summary=_summary(rows, times), rows=rows)


def _recast(ext):
    rows = []
    pool = _pool(ext)
    for case in json.loads(_read(P0 / "task3_star.json")):
        _prepare(pool, case)
        path = case["branches"]["breach"]["wire_paths"]
        _submit(pool, path[:1])
        unit = next(s[1] for s in path[1] if s[0] == 1)
        out = pool.collect_consequence(0, path[1], entities=[unit, None])
        record = dict(id=case["id"], selected=out)
        if path[4][0][1] == 5:
            interim = pool.collect_consequence(0, path[1], entities=[unit, None], max_steps=3)
            assert interim["reason"] == "step_limit"
            _submit(pool, path[1:4])
            token = next(s[1] for s in path[4] if s[0] == 1)
            again = pool.collect_consequence(0, path[4], entities=[token, None])
            a = out["tracked"][0]
            b = again["tracked"][0]
            assert a["id"] == b["id"] == interim["tracked"][0]["id"]
            assert a["incarnation"] < b["incarnation"] == interim["tracked"][0]["end_incarnation"]
            assert b["incarnation"] < b["end_incarnation"] == a["end_incarnation"]
            record["intermediate"] = interim["tracked"][0]
            record["recast"] = again
        rows.append(record)
    return rows


def _report(result):
    core = result["chain"]["summary"]
    relay = result["relay"]["summary"]
    dll = result["sha256"]["dll"][:12]
    no_combat = sum(r["mask"]["score"] and not r["labels"]["combat"] for r in result["chain"]["rows"])
    return f"""# G1 确定性后果采集器

**混合链完整得分标签 {core["valid"]}/147 条（{core["valid_ratio"]:.2%}）。**
另有 {core["partial_combat"]} 条仅战力可监督。CPU 每秒 {core["valid_per_s"]:.2f} 个有效得分标签，
对比首轮 {core["baseline_valid_per_s"]:.2f} 个约为 {core["speedup"]:.2f} 倍。
对 58 个已选定落点的战斗，双方存活、战场、战力和比分均与原生对照一致。

[逐帧结果与散列](consequence.json) · [原生实现](../../tcg_ai/bridge/src/riftbound/feat4/consequence.rs)
· [独立测试](../../ai/tests/v4/test_v5_g1_consequence.py) · [首轮口径](../v5-p0-feasibility/task3.md)

## 同一组起点的排查

| 指标 | Python 原型 | Rust |
| --- | ---: | ---: |
| 混合链起点 | 147 | 147 |
| 结清返回主阶段 | 33 | {core["reasons"]["quiet"]} |
| 终局总数 | 10 | {core["reasons"]["terminal"]} |
| 终局同一步有信息事件，得分标签屏蔽 | 未检测 | {core["terminal_with_events"]} |
| 非唯一选择 | 29 | {core["reasons"]["choice"]} |
| 非终局随机、揭示或牌库变化 | 75 | {core["reasons"]["random_reveal"]} |
| 完整得分标签 | 43 | {core["valid"]} |
| 首次战力差或无战斗可监督 | 未分列 | {core["fields"]["combat"]} |
| 尝试数/秒 | 184.62 | {core["attempts_per_s"]:.2f} |
| 有效得分标签/秒 | 54.01 | {core["valid_per_s"]:.2f} |
| 58 个落点的尝试数/秒 | 125.23 | {relay["attempts_per_s"]:.2f} |

完整标签总数相同，成员改变了 6 条。种子 4512031、4512046、4512076 的胜局在最后一步同时改变牌库，
保留真实比分和胜者，屏蔽未确定的结算目标。另有 4512000、4512015、4512025 的 3 条原本遭到拒绝，
实际只是换行动席时所见已知牌位数量不同。Rust 分别追踪两席自己的事件与位置，未发现新增信息。
逐步对照见 JSON 的 knowledge_comparison。11 条非唯一选择在分叉前已冻结战斗名单，仍可监督战力。
混合链统一以根 Pass 起步，不额外指定实体和战场，不统计存活或场权。完整结算中 {no_combat} 条为无战斗类。

S156 在一次原生提交后从 7∶7 到 7∶8，席 1 获胜，根席位的得分变化是 [0,1]，无战斗。
33 条普通场均为己方 6 对敌方 5，己方守军在场，席 0 控场。25 条荒原是 4 对 5，席 1 存活并控场。
这验证了动作参数确定后的条件结算，不能将该条件推到尚有两个落点的施法请求或直接用来改变公开价值目标。

## 离线接口与边界

```python
pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, enable_privileged=True)
# 在恢复真实请求后，wire 为当前帧的完整原生动作，参数都使用当前帧局部索引
row = pool.collect_consequence(
    0, wire, entities=[friendly, enemy], battlefield=site, max_steps=64, snapshot=True
)
```

- 默认权限关闭。根选票沿用池的支付版本和折叠设置，沿原始索引反查当前视角可见的单位、战场。
  仅克隆 Session，提交一个完整动作。之后无条件选择合法 Pass，无 Pass 时仅推进已穷举且唯一的合法选择。
  不调用搜索、教师或网络，不把推演状态写回原池。显式的两个单位按根帧控制方排序，允许其中一栏为 None。
- reason 取 quiet、terminal、choice、random_reveal 或 step_limit。quiet 同时要求普通优先权选择、主窗口、
  链和待处理触发为空、无对决。步数含根动作，零上限不提交。终局先检查事件再读胜者，terminal 可与事件并存。
  events 包括 RNG、主牌库动作与顺序、双方信息日志、预测日志及已知牌位的变化。任一命中则保守停止，
  即使部分牌库操作实际可预测也会屏蔽。混合链实测没有 RNG 状态变化，不能据此声称随机分支全部覆盖。
- mask 和 labels 均按根行动席在前。score 是双方各自得分变化，alive 是两张选定物理单位仍在基地或战场的
  0/1 标签，control 的 0、1、2 为中立、己方、对手，combat 的 0、1、2、3 为无战斗、劣势、持平、优势。
  每个失效字段均填零，读取时必须使用对应掩码。未传场地时按首次双边战斗计算，指定场地时仅取该场首次战斗。
- 战力取引擎在伤害分配前冻结的真实名单，按控制方合计能贡献伤害的有效战力，不用伤害后剩余值。
  同一步同时有事件时保守屏蔽。只要名单已在无事件的完整推进中冻结，之后遇到非唯一选择仍可独立保留战力标签。
  在 own_top_4512007_59 中，3 对双守 2+0，req 62 仍需选分配，此时仅战力有效。
- tracked 使用 EntityId 与 incarnation，同时校验分配世代，防止已回收的槽位被当作原卡。重打时按同一物理副本
  判在场，旧游戏对象的引用已失效。星落的 4 条重打线从代次 3 变成 5 再到 6，三条学徒线仍在场；
  seed 277 留在放逐区，存活为 0。4612005 在触发次序分叉处停下，存活无监督。
- before、before_last、scores、winner 使用绝对座位。snapshot=True 时返回停止状态及终局提交前状态，
  包含绑定签名包与 ABI 的 WorldState 二进制快照、两席的规范观察、比分和 RNG 状态字。与引擎检查点边界证明同口径。
  若要从中断处恢复可执行的会话，还需原生历史，不能单靠世界字节恢复挂起的脚本与决策。
  全量快照含私有信息，仅限授权的离线诊断。结果 JSON 仅留终局快照摘要。物理 ID、代次、追踪表与快照均不得进入公开网络。

## 测量范围和复现

本机 CPU，V136，支付 V0，原生未折叠，开表，隔离 DLL 前缀 {dll}。从首轮历史恢复起点后，
每根预热一次，再重复 {result["repeats"]} 次检查结果一致。逐根中位耗时之和为 {core["elapsed_s"] * 1000:.3f} ms。
包含克隆、判定、原生推进、标签和 Python 跨语言转换，排除起点回放、可选完整快照、文件写入与一致性断言。
原型包含镜像推进，未做同批预热和重复，对比反映整条替代流程，不能归为单个 Rust 算子的加速。
测量与同机其他任务未完全隔离。旧样本清单、赛点和战场对照保持只读。

```powershell
# 在源码仓库根目录运行
$env:CARGO_TARGET_DIR = Join-Path $PWD 'tcg_ai/bridge/target-l1'
$env:TCG_FEAT4_EXTENSION = Join-Path $env:CARGO_TARGET_DIR 'release/_tcg_ai_bridge.dll'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:RAYON_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$py = Join-Path $PWD '.venv/Scripts/python.exe'
& $py -B -m tcg_ai.games.riftbound.evaluation.diagnostics.g1_consequence
& $py -B -m pytest -p no:cacheprovider -q ai/tests/v4/test_v5_g1_consequence.py
```
"""


def main():
    """在原生 V136 起点复测固定 147 帧、58 个落点和重打反例。"""
    ext = local.local_bridge()
    OUT.mkdir(exist_ok=True, parents=True)
    previous = json.loads(_read(P0 / "task3_timing.json"))
    sha = {
        name: _digest(path)
        for name, path in {
            "pack": local.DEFAULT_PACK_PATH,
            "dll": ext.__file__,
            "manifest": MANIFEST,
            "relay": P0 / "relay_cases.json",
            "star": P0 / "task3_star.json",
            "p0": P0 / "task3_chains.json",
        }.items()
    }
    assert all(sha[k] == previous["sha256"][k] for k in ("pack", "manifest"))
    result = dict(sha256=sha, repeats=REPEATS, payment_version=0, known_to_viewer=True)
    for key, job in (("relay", lambda: _relay(ext)), ("chain", lambda: _chains(ext, previous))):
        result[key] = job()
        print(key, result[key]["summary"], flush=True)
    result["recast"] = _recast(ext)
    (OUT / "consequence.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    (OUT / "consequence.md").write_text(_report(result), encoding="utf8")


if __name__ == "__main__":
    main()
