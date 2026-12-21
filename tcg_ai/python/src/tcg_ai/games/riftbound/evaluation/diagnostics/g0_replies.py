"""G0 冻结路径的事后对手响应复核，仅读取已结束的搜索日志"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.assets import optional_default
from tcg_ai.common.features.rules import Feat4Rules, replay_native
from tcg_ai.common.inference.policy import enumerate_actions
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, score_frame, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures import is_solved
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import load_model

OUT = local.ROOT / "target/v5-g0-impl"
FIXTURES = local.ROOT / "target/v5-p0-feasibility/fixtures.json"
MODEL = optional_default("relay_probe")
RULES = Feat4Rules(fold_equivalent_runes=True, skip_forced=True, payment_version=0)


def _sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _root_hash(obs):
    h = hashlib.sha256()
    for name, value in sorted(obs.items()):
        h.update(name.encode())
        h.update(value.tobytes() if isinstance(value, np.ndarray) else str(value).encode())
    return h.hexdigest()


def _input():
    fixtures = {f["id"]: f for f in json.loads(FIXTURES.read_text(encoding="utf8"))}
    meta = json.loads((OUT / "taskC_meta.json").read_text(encoding="utf8"))
    rows = []
    for raw in (OUT / "taskC_runs.jsonl").read_bytes().splitlines(keepends=True):
        if not raw.endswith(b"\n"):
            continue
        row = json.loads(raw)
        if row.get("track") == "clock" and row.get("kind") == "fixture":
            rows.append(row)
    pairs = {(r["id"], r["group"]) for r in rows}
    if len(rows) != len(pairs) or len(rows) != 36 or {r["id"] for r in rows} != set(fixtures):
        raise ValueError("需要 6 题 × 6 组已完成的计时记录")
    if meta["payment_version"] != RULES.payment_version:
        raise ValueError("支付版本不一致")
    return fixtures, rows, meta


def _score(obs, actor):
    current = int(obs["frames"][0, 0])
    scores = obs["global_player"][:, 1].tolist()
    own, other = scores if current == actor else scores[::-1]
    return {"root": own, "opponent": other, "delta": own - other}


def _reset(pool, fixture):
    record = {**fixture, "action_rules": RULES.metadata()}
    replay_native(pool, record)
    obs = pool.observe()
    assert int(obs["frames"][0, 0]) == fixture["actor"] and not is_solved(fixture, obs)
    return _root_hash(obs)


def _assess(pool, fixture, wire, root_hash, model=None):
    # 首遍不看策略，逐步锁定原生线。第二遍仅在对手应 Pass 的请求使用其实际私有视角。
    if _reset(pool, fixture) != root_hash:
        raise ValueError(f"{fixture['id']} 起点回放未恢复原观察")
    actor = fixture["actor"]
    replies = []
    played = []
    winner = None
    for i, expected in enumerate(wire):
        obs = pool.observe()
        seat, req = obs["frames"][0, :2].tolist()
        seqs, _, masks = enumerate_actions(pool, obs)
        paths = [p.tolist() for p in split_paths(seqs)]
        names = action_names(obs, seqs, pool.card_ids)
        if expected not in paths:
            return {"status": "wire_unavailable", "request": req, "index": i, "seat": seat, "played": played}
        idx = paths.index(expected)
        chosen = idx
        if model is not None and seat != actor and names[idx] == "Pass":
            lp, _ = score_frame(model, obs, seqs, masks)
            chosen = int(lp.argmax())
            replies.append(
                {
                    "request": req,
                    "index": i,
                    "actor": seat,
                    "width": len(paths),
                    "pass_p": math.exp(float(lp[idx])),
                    "top1": names[chosen],
                    "top1_p": math.exp(float(lp[chosen])),
                    "top1_wire": paths[chosen],
                    "score": _score(obs, actor),
                }
            )
        played.append({"request": req, "seat": seat, "move": names[chosen]})
        (winner,) = pool.step([(0, paths[chosen])])
        if chosen != idx:
            # 分歧后指针、优先权、请求号等都可能改变，实际提交后即停。
            return {
                "status": "diverged",
                "first_divergence": replies[-1],
                "replies": replies,
                "played": played,
                "winner": winner,
                "next_score": _score(pool.observe(), actor) if winner is None else None,
            }
        if winner is not None:
            assert i == len(wire) - 1
            break
    final = pool.observe() if winner is None else None
    solved = is_solved(fixture, final, winner)
    return {
        "status": "solved" if solved else "unresolved",
        "winner": winner,
        "score": _score(final, actor) if final is not None else None,
        "replies": replies,
        "played": played,
    }


def _run(pool, model, fixtures, rows):
    traces = {}
    sources = []

    def replay(fixture, wire, root_hash):
        key = hashlib.sha256(json.dumps([fixture["id"], wire]).encode()).hexdigest()
        if key not in traces:
            control = _assess(pool, fixture, wire, root_hash)
            greedy = _assess(pool, fixture, wire, root_hash, model) if control["status"] == "solved" else None
            if greedy is not None and greedy["status"] == "solved":
                assert greedy["played"] == control["played"]
            traces[key] = {
                "id": fixture["id"],
                "root_hash": root_hash,
                "wire": wire,
                "control": control,
                "greedy": greedy,
            }
        return key

    for fixture in fixtures.values():
        relevant = [r for r in rows if r["id"] == fixture["id"]]
        root_hash = _reset(pool, fixture)
        assert all(r["root_hash"] == root_hash for r in relevant)
        reference = replay(fixture, fixture["solution"], root_hash)
        assert traces[reference]["control"]["status"] == "solved"
        sources.append({"id": fixture["id"], "group": "reference", "trace": reference})
        for row in relevant:
            if not row["solved_any"]:
                continue
            w = row["witness"]
            trace = replay(fixture, w["wire"], root_hash)
            sources.append(
                {
                    "id": row["id"],
                    "group": row["group"],
                    "trace": trace,
                    "reference_match": trace == reference,
                    "world": w["world"],
                    "chosen": w["chosen"],
                    "needs_conditional": w["needs_conditional"],
                    "opponent_non_pass": w["opponent_non_pass"],
                    "over_2s": row["wall_over_2s"],
                }
            )
    return sources, traces


def _summarize(sources, traces):
    witnesses = [s for s in sources if s["group"] != "reference"]
    unique = {s["trace"] for s in witnesses}
    return {
        "clock_witness_rows": len(witnesses),
        "distinct_lines": len(unique),
        "distinct_tasks": len({s["id"] for s in witnesses}),
        "distinct_lines_greedy_solved": sum((traces[k]["greedy"] or {}).get("status") == "solved" for k in unique),
        "pass_control_reproduced": sum(traces[s["trace"]]["control"]["status"] == "solved" for s in witnesses),
        "greedy_still_solved": sum((traces[s["trace"]]["greedy"] or {}).get("status") == "solved" for s in witnesses),
        "chosen_first": sum(s["chosen"] for s in witnesses),
    }


def _table(sources, traces):
    lines = [
        "| 题目 | 来源 | 固定线 | 贪心复核 | 已查窗数 | 首次分歧 | Pass 概率 | 实际提交及其概率 | 当时比分 |",
        "| --- | --- | --- | --- | ---: | --- | ---: | --- | --- |",
    ]
    for source in sources:
        trace = traces[source["trace"]]
        control = trace["control"]["status"]
        greedy = trace["greedy"] or {}
        passed = "达标" if control == "solved" else control
        result = {"solved": "达标", "diverged": "分歧后停"}.get(greedy.get("status"), "未核验")
        diff = greedy.get("first_divergence")
        count = len(greedy.get("replies", []))
        req = prob = actual = points = "—"
        if diff:
            req = f"req {diff['request']}"
            prob = f"{diff['pass_p']:.4%}"
            name = diff["top1"].replace("riftbound:", "")
            actual = f"{name} ({diff['top1_p']:.4%})"
            points = f"{diff['score']['root']}∶{diff['score']['opponent']}"
        elif count:
            prob = f"最低 {min(r['pass_p'] for r in greedy['replies']):.4%}"
        group = source["group"] if "world" in source else "原主解"
        lines.append(
            f"| {source['id']} | {group} | {passed} | {result} | {count} | {req} | {prob} | {actual} | {points} |"
        )
    return lines


def _report(result):
    stats = result["summary"]
    sources, traces = result["sources"], result["traces"]
    lines = [
        "# 冻结原生线路的事后对手响应复核",
        "",
        f"计时档有 {stats['distinct_tasks']}/6 道题出现达标见证。"
        f"{stats['clock_witness_rows']} 条组别记录对应 {stats['distinct_lines']} 条不同路径。"
        f"原样重放有 {stats['pass_control_reproduced']} 条达标，"
        f"对手改用贪心策略后有 {stats['greedy_still_solved']} 条沿原线走到目标，"
        f"去重后为 {stats['distinct_lines_greedy_solved']}/{stats['distinct_lines']}。"
        f"根投票选中对应见证首步的记录有 {stats['chosen_first']} 条。",
        "",
        "## 搜索完成后导出的达标见证",
        "",
        *_table([s for s in sources if s["group"] != "reference"], traces),
        "",
        "## 另列六题原主解作为对照",
        "",
        *_table([s for s in sources if s["group"] == "reference"], traces),
        "",
        "## 观察限制",
        "",
        "采用 V136、V0、统一符文折叠，保持原历史、先手和每条己方请求。"
        "先验证根观察散列和原生见证的合法性，再仅在对手原定 Pass 的窗口，"
        "用该行动席自己的完整观察与全部合法动作，按冻结 relay u2000 的 CPU FP32 联合概率取最大值。"
        "比分始终为题目方在前。Pass 概率取首次分歧的窗口，无分歧则报所查窗口的最低值。"
        "首个非 Pass 实际提交后即停止，未把分歧判为必败，也未推断后续应变结果。",
        "",
        "实盘使用原始种子发出的对手手牌，树中见证来自抽样世界。"
        "根观察相同无法证明二者的隐藏手牌相同。这是事后单份实际发牌的响应核验，"
        "不评估抽样世界的反制率或终局胜率。重复路径不独立计样，参考解不增加搜索达标题数。"
        "全部逐请求轨迹、相同路径索引、资产散列和公开分差见 [replies.json](replies.json)。",
        "",
        "## 复现",
        "",
        "```powershell",
        '$env:TCG_FEAT4_EXTENSION = "$PWD\\tcg_ai\\bridge\\target-l1\\release\\_tcg_ai_bridge.dll"',
        "$env:RAYON_NUM_THREADS = '1'",
        "$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'",
        "$env:CUDA_VISIBLE_DEVICES = '-1'",
        "& .\\.venv\\Scripts\\python.exe -B -m tcg_ai.games.riftbound.evaluation.diagnostics.g0_replies",
        "```",
    ]
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def _main():
    if os.environ.get("RAYON_NUM_THREADS") != "1":
        raise ValueError("请将 RAYON_NUM_THREADS 设为 1")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fixtures, rows, meta = _input()
    ext = local.local_bridge()
    assets = {
        "model_sha": _sha(MODEL),
        "pack_sha": _sha(local.DEFAULT_PACK_PATH),
        "embedding_sha": _sha(local.DEFAULT_EMB_PATH),
        "fixtures_sha": _sha(FIXTURES),
        "dll_sha": _sha(ext.__file__),
    }
    for key, value in assets.items():
        if meta[key] != value:
            raise ValueError(f"资产与计时记录不一致 {key} {value} != {meta[key]}")
    pool = ext.Feat4EnvPool(
        str(local.DEFAULT_PACK_PATH), str(local.DEFAULT_DECKS_DIR), 1, known_to_viewer=True, **RULES.pool_kwargs()
    )
    model = load_model(ext, device="cpu")
    assert not model.training and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
    sources, traces = _run(pool, model, fixtures, rows)
    result = {
        "method": "post_hoc_original_deal_CPU_FP32_joint_argmax_stop_at_first_deviation",
        "track": "clock",
        "assets": assets,
        "action_rules": RULES.metadata(),
        "fixture_rows_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "summary": _summarize(sources, traces),
        "sources": sources,
        "traces": traces,
    }
    (OUT / "replies.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    (OUT / "replies.md").write_text(_report(result), encoding="utf8")
    print(result["summary"])


if __name__ == "__main__":
    _main()
