"""G0 冻结线路的事后反制复核。仅原发牌，分歧后两席按新观察贪心推进。"""

from __future__ import annotations

import json
import math
from collections import Counter

import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.inference.policy import enumerate_actions
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, score_frame, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures import is_solved
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_replies import (
    FIXTURES,
    MODEL,
    RULES,
    _assess,
    _reset,
    _root_hash,
    _score,
    _sha,
)
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import load_model

SOURCE = local.ROOT / "target/v5-g0-impl/replies.json"
OUT = local.ROOT / "target/v5-g0-g1-bundle"
CAP = 160
CLASSES = {
    "planned": "按原计划无偏离达标",
    "adapted": "遇反制应变后仍达标",
    "interrupted": "被反制打断",
    "truncated": "截断",
}


def _classify(divergence, first_hit, stop):
    if stop in {"limit", "enumeration_limit"}:
        return "truncated"
    if divergence is None:
        if first_hit is None:
            raise ValueError("冻结路线无分歧却未复现目标")
        return "planned"
    if first_hit is not None and first_hit < divergence:
        raise ValueError("目标早于分歧，需复查冻结路径的终点")
    return "adapted" if first_hit is not None else "interrupted"


def _continue(pool, fixture, wire, root_hash, model, *, cap=CAP):
    if _reset(pool, fixture) != root_hash:
        raise ValueError("起点观察与冻结帧不符")
    actor = fixture["actor"]
    obs = pool.observe()
    played = []
    first_hit = divergence = winner = None
    stop = "limit"
    for index in range(cap):
        seat, req = obs["frames"][0, :2].tolist()
        try:
            seqs, _, masks = enumerate_actions(pool, obs)
        except ValueError as exc:
            if "action enumeration exceeded" not in str(exc):
                raise
            stop = "enumeration_limit"
            break
        paths = [p.tolist() for p in split_paths(seqs)]
        names = action_names(obs, seqs, pool.card_ids)
        # 分歧后的任何一步都不再读取原计划的后缀或候选编号。
        fixed = divergence is None
        expected = paths.index(wire[index]) if fixed else None
        challenge = fixed and seat != actor and names[expected] == "Pass"
        if challenge or not fixed:
            logp, _ = score_frame(model, obs, seqs, masks)
            chosen = int(logp.argmax())
            probability = math.exp(float(logp[chosen]))
            pass_p = math.exp(float(logp[expected])) if challenge else None
            if challenge and chosen != expected:
                divergence = index
        else:
            chosen = expected
            probability = pass_p = None
        row = dict(
            index=index,
            request=req,
            seat=seat,
            view=_root_hash(obs),
            width=len(paths),
            policy="challenge" if challenge else "fixed" if fixed else "greedy",
            wire=paths[chosen],
            action=names[chosen],
            probability=probability,
            pass_p=pass_p,
            score=_score(obs, actor),
        )
        (winner,) = pool.step([(0, paths[chosen])])
        obs = None if winner is not None else pool.observe()
        # 目标判定只用于事后计分，分歧后即使曾达标也继续至该回合结束。
        row["solved"] = is_solved(fixture, obs, winner=winner)
        played.append(row)
        if row["solved"] and first_hit is None:
            first_hit = index
        if winner is not None:
            stop = "terminal"
            break
        if int(obs["global"][0, 0]) != fixture["turn"]:
            stop = "turn_changed"
            break
        if divergence is None and index + 1 == len(wire):
            stop = "plan_finished"
            break
    return {
        "result": _classify(divergence, first_hit, stop),
        "stop": stop,
        "winner": winner,
        "first_hit": first_hit,
        "divergence": divergence,
        "played": played,
        "next_score": _score(obs, actor) if obs is not None else None,
    }


def _run(pool, model, previous, fixtures):
    records = {}
    for source in previous["sources"]:
        key = source["trace"]
        if key in records:
            records[key]["groups"].append(source["group"])
            continue
        frozen = previous["traces"][key]
        f = fixtures[source["id"]]
        wire, root_hash = frozen["wire"], frozen["root_hash"]
        assert frozen["id"] == f["id"]
        if source["group"] == "reference":
            assert wire == f["solution"]
        control = _assess(pool, f, wire, root_hash)
        assert control["status"] == "solved" and control["played"] == frozen["control"]["played"]
        outcome = _continue(pool, f, wire, root_hash, model)
        old = frozen["greedy"].get("first_divergence")
        i = outcome["divergence"]
        if old:
            assert i == old["index"] and outcome["played"][i]["wire"] == old["top1_wire"]
            assert outcome["played"][i]["request"] == old["request"]
        else:
            assert i is None
        records[key] = dict(id=f["id"], groups=[source["group"]], root_hash=root_hash, control=control, **outcome)
    return records


def _counts(rows):
    count = Counter(row["result"] for row in rows)
    return {name: count[name] for name in CLASSES}


def _report(result):
    rows = list(result["traces"].values())
    lines = [
        "# G0 原发牌对手响应与应变续演",
        "",
        "按原始种子重放上轮六条主解与两条去重后的搜索见证。Full 和 Full+L1 对应相同见证，共用一条记录。"
        "全 Pass 对照保留冻结的己方线路及原生必要选参，逐步重新提交。对手原计划 Pass 的请求按其真实行动席"
        "视角重算完整动作的联合概率。出现首个非 Pass 时实际提交该动作，从下一条请求开始双方都用各自的新观察"
        "和冻结 relay u2000 贪心续演，直至换回合、终局或达到上限。",
        "",
        "| 来源 | 条数 | 对照达标 | 按原计划无偏离达标 | 遇反制应变后仍达标 | 被反制打断 | 截断 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, title in (("reference", "原主解"), ("witness", "上轮见证")):
        counts = result["summary"][key]
        total = sum(counts.values())
        fields = " | ".join(str(counts[name]) for name in CLASSES)
        lines.append(f"| {title} | {total} | {total} | {fields} |")
    lines.extend(
        [
            "",
            "| 题 | 来源 | 首次分歧 | Pass 概率 | 实际响应 | 分歧后请求数 | 首次达标 | 停止原因 | 结果 |",
            "| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |",
        ]
    )
    for record in rows:
        i = record["divergence"]
        played = record["played"]
        source = "原主解" if "reference" in record["groups"] else "见证"
        hit = record["first_hit"]
        solved = f"req {played[hit]['request']} 后" if hit is not None else "—"
        req = pass_p = reply = "—"
        n = 0
        if i is not None:
            d = played[i]
            req = f"req {d['request']}"
            pass_p = f"{d['pass_p']:.2%}"
            reply = d["action"].replace("riftbound:", "")
            n = len(played) - i - 1
        lines.append(
            f"| {record['id']} | {source} | {req} | {pass_p} | {reply} | {n} | {solved} | "
            f"{record['stop']} | {CLASSES[record['result']]} |"
        )
    lines.extend(
        [
            "",
            "每次原生提交后用冻结的 is_solved 检查同回合已结清的公开目标或本方终局胜利。"
            "应变达标表示在后续至少一次达到目标。被打断仅表示该贪心续演在本回合内未达标，仍可能存在其他解。"
            f"每线最多 {CAP} 次提交，单帧枚举上限 4,096，截断另列。",
            "",
            "采用 V136、V0、统一折叠、开表、CPU FP32。两席各自可见的手牌来自原发牌，"
            "搜索见证来自抽样世界。主解和见证共享同一起点，不能合并成独立样本。"
            "这是分歧后的原生执行审计，不计入搜索计时，也不能据此估计多世界反制率或对战胜率。"
            "逐请求散列、候选、得分与原生提交见 [replies.json](replies.json)。",
            "",
            "## 复现",
            "",
            "从仓库根目录执行。",
            "",
            "```powershell",
            "$env:CARGO_TARGET_DIR = Join-Path $PWD 'tcg_ai/bridge/target-l1'",
            "$env:TCG_FEAT4_EXTENSION = Join-Path $env:CARGO_TARGET_DIR 'release/_tcg_ai_bridge.dll'",
            "$env:CUDA_VISIBLE_DEVICES = '-1'",
            "$env:RAYON_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'",
            "& ./.venv/Scripts/python.exe -B -m tcg_ai.games.riftbound.evaluation.diagnostics.g1_replies",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def main():
    """校验原始散列，完整重放对照并续演首个对手非 Pass 之后的新请求。"""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    previous = json.loads(SOURCE.read_text(encoding="utf8"))
    fixtures = {f["id"]: f for f in json.loads(FIXTURES.read_text(encoding="utf8"))}
    ext = local.local_bridge()
    assets = {
        "model_sha": _sha(MODEL),
        "pack_sha": _sha(local.DEFAULT_PACK_PATH),
        "embedding_sha": _sha(local.DEFAULT_EMB_PATH),
        "fixtures_sha": _sha(FIXTURES),
    }
    if not all(v == previous["assets"][k] for k, v in assets.items()) or RULES.metadata() != previous["action_rules"]:
        raise ValueError("冻结资产或动作配置发生变化")
    assets.update(dll_sha=_sha(ext.__file__), previous_sha=_sha(SOURCE))
    pool = ext.Feat4EnvPool(
        str(local.DEFAULT_PACK_PATH), str(local.DEFAULT_DECKS_DIR), 1, known_to_viewer=True, **RULES.pool_kwargs()
    )
    model = load_model(ext, device="cpu")
    assert not model.training and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
    records = _run(pool, model, previous, fixtures)
    reference = [r for r in records.values() if "reference" in r["groups"]]
    witness = [r for r in records.values() if "reference" not in r["groups"]]
    assert len(reference) == len(fixtures) == 6 and len(witness) == previous["summary"]["distinct_lines"]
    result = dict(
        method="original_deal_argmax_both_after_first_non_pass",
        assets=assets,
        action_rules=RULES.metadata(),
        cap=CAP,
        summary=dict(reference=_counts(reference), witness=_counts(witness)),
        sources=previous["sources"],
        traces=records,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "replies.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    (OUT / "replies.md").write_text(_report(result), encoding="utf8")
    print(result["summary"])


if __name__ == "__main__":
    main()
