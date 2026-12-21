"""G0 冻结 58 条主线的事后真实发牌响应复核"""

from __future__ import annotations

import json
import math
import os
from collections import Counter

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.inference.policy import enumerate_actions
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, score_frame, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import PREVIOUS, environment
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_replies import MODEL, OUT, RULES, _root_hash, _score, _sha
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import load_model

CASES = PREVIOUS / "relay_cases.json"
WINDOWS = (10, 12, 17, 18)


def _line(pool, case, model=None):
    RULES.check_pool(pool)
    pool.reset([tuple(case["setup"])], first_seat=0)
    for move in case["history"]:
        (winner,) = pool.step([(0, move)])
        assert winner is None
    root = pool.observe()
    assert root["frames"][0, :2].tolist() == [0, 7] and root["global"][0, 0] == 5
    result = {"root_hash": _root_hash(root), "windows": [], "first_divergence": None, "score20": None}
    for req, step in zip(range(7, 20), case["trace"], strict=True):
        obs = pool.observe()
        seat, request = obs["frames"][0, :2].tolist()
        assert request == step["req"] == req
        seqs, _, masks = enumerate_actions(pool, obs)
        paths = [p.tolist() for p in split_paths(seqs)]
        expected = step["targets"][0]
        idx = paths.index(expected)
        chosen = idx
        if seat != 0 and len(paths) > 1:
            names = action_names(obs, seqs, pool.card_ids)
            assert names[idx] == "Pass"
            row = {"request": req, "width": len(paths), "score": _score(obs, 0)}
            if model is not None:
                lp, _ = score_frame(model, obs, seqs, masks)
                chosen = int(lp.argmax())
                row.update(
                    top1=names[chosen],
                    top1_wire=paths[chosen],
                    top1_p=math.exp(float(lp[chosen])),
                    pass_p=math.exp(float(lp[idx])),
                    legal=names,
                    probabilities=np.exp(lp.astype(np.float64)).tolist(),
                )
            result["windows"].append(row)
        (winner,) = pool.step([(0, paths[chosen])])
        if chosen != idx:
            result["first_divergence"] = req
            result["score_after"] = _score(pool.observe(), 0) if winner is None else None
            result["winner"] = winner
            return result
        assert winner is None
    after = pool.observe()
    assert after["frames"][0, :2].tolist() == [0, 20]
    result["score20"] = after["global_player"][:, 1].tolist()
    assert result["score20"] == case["score"] == [1, int(case["variant"] != "base")]
    assert tuple(row["request"] for row in result["windows"]) == WINDOWS
    return result


def _summary(rows):
    divergence = Counter(row["greedy"]["first_divergence"] for row in rows)
    moves = Counter(
        row["greedy"]["windows"][-1]["top1"].split()[0] for row in rows if row["greedy"]["first_divergence"] is not None
    )
    reached = [r["greedy"]["score20"] for r in rows if r["greedy"]["score20"] is not None]
    scores = Counter(f"{a}∶{b}" for a, b in reached)
    choices = Counter()
    legal_verbs = set()
    for row in rows:
        for w in row["greedy"]["windows"]:
            verbs = Counter(name.split()[0] for name in w["legal"])
            legal_verbs.update(verbs)
            choices[" + ".join(f"{n} {verb}" for verb, n in sorted(verbs.items()))] += 1
    per_window = {}
    for req in WINDOWS:
        checked = [w for row in rows for w in row["greedy"]["windows"] if w["request"] == req]
        probs = [w["pass_p"] for w in checked]
        per_window[str(req)] = {
            "checked": len(checked),
            "diverged": divergence[req],
            "min_pass_p": min(probs, default=None),
            "mean_pass_p": sum(probs) / len(probs) if probs else None,
        }
    return {
        "n": len(rows),
        "unchanged": divergence[None],
        "score20": dict(scores),
        "window_profiles": dict(choices),
        "legal_verbs": sorted(legal_verbs),
        "first_divergence_verbs": dict(moves),
        "window": per_window,
    }


def _compare(rows):
    normal = {r["seed"]: r for r in rows if r["variant"] == "base"}
    waste = {r["seed"]: r for r in rows if r["variant"] != "base"}
    paired = {k: r for k, r in normal.items() if r["paired"]}
    assert len(normal) == 33 and len(waste) == 25 and paired.keys() == waste.keys()
    outcomes = Counter()
    pairs = []
    for seed, a in paired.items():
        b = waste[seed]
        assert b["variant"] == a["field"] and b["paired"]
        first_a, first_b = (x["greedy"]["first_divergence"] for x in (a, b))
        outcome = f"{first_a or '通过'}/{first_b or '通过'}"
        outcomes[outcome] += 1
        pairs.append({"seed": seed, "base_first": first_a, "waste_first": first_b})
    return {
        "all": _summary(rows),
        "normal": _summary(list(normal.values())),
        "paired_normal": _summary(list(paired.values())),
        "paired_waste": _summary(list(waste.values())),
        "unpaired_normal": _summary([r for r in normal.values() if not r["paired"]]),
        "paired_first_divergence": dict(outcomes),
        "pairs": pairs,
    }


def _report(summary):
    groups = (
        ("全部", "all"),
        ("全部普通场", "normal"),
        ("25 对中的普通场", "paired_normal"),
        ("25 对中的荒原", "paired_waste"),
        ("其余普通场", "unpaired_normal"),
    )
    kept = summary["all"]["unchanged"]
    lines = [
        "# 58 条冻结主线的实盘发牌响应复核",
        "",
        f"原线 58/58 在 req 20 复原预期比分。对手改用 relay u2000 贪心策略后，"
        f"{kept}/58 沿原线达到并核对 req 20，{58 - kept} 条在首次偏离后停止。",
        "",
        "| 分组 | 条数 | req 10 首偏 | req 12 首偏 | req 17 首偏 | req 18 首偏 | 未偏离 | req 20 比分与条数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for title, key in groups:
        s = summary[key]
        counts = " | ".join(str(s["window"][str(req)]["diverged"]) for req in WINDOWS)
        score = "，".join(f"{k} × {v}" for k, v in s["score20"].items()) or "—"
        lines.append(f"| {title} | {s['n']} | {counts} | {s['unchanged']} | {score} |")
    paired = "，".join(f"{k} 为 {n} 对" for k, n in summary["paired_first_divergence"].items())
    lines.extend(
        [
            "",
            f"按同种子普通场／荒原列出首次分歧请求，{paired}。通过表示未偏离。",
            "",
            "| 对手窗口 | 实际核验数 | 首偏次数 | 最低 Pass 概率 | 平均 Pass 概率 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for req, row in summary["all"]["window"].items():
        low = f"{row['min_pass_p']:.4%}" if row["checked"] else "—"
        avg = f"{row['mean_pass_p']:.4%}" if row["checked"] else "—"
        lines.append(f"| req {req} | {row['checked']} | {row['diverged']} | {low} | {avg} |")
    moves = summary["all"]["first_divergence_verbs"]
    profiles = summary["all"]["window_profiles"]
    lines.extend(
        [
            "",
            "实际对手选票为 " + "，".join(f"{profile}（{n} 窗）" for profile, n in profiles.items()) + "。",
        ]
    )
    if profiles and set(summary["all"]["legal_verbs"]) <= {"Pass", "ResourceRecycle"}:
        lines.append("这些窗口没有直接打牌反制的选项，回收仍能改变资源与优先权。不能据此推断有反制牌时也会过。")
    if moves:
        lines.append("")
        lines.append("首次偏离实际提交的动作为 " + "，".join(f"{k} × {v}" for k, v in moves.items()) + "。")
    lines.extend(
        [
            "",
            "## 口径",
            "",
            "固定 V136、V0 和统一折叠，使用原始牌组、先手及种子。先原样执行 req 7 至 19 作为对照，"
            "再从相同起点保持己方每条原生请求，仅在对手非唯一窗口使用其自身完整可见观察和全部合法动作。"
            "按冻结模型 CPU 单线程 FP32 的联合概率贪心选择，首个非 Pass 实际提交后停止。"
            "比分均以题目方在前，未偏离只说明当前发牌下的原线可执行。",
            "",
            "348 次重开检查覆盖两种折叠设置下 req 10、12、17 的回收后 Pass，验证原生优先权。"
            "本次使用单一折叠设置，另含 req 18，只核验沿线实际到达的对手请求。"
            "这批实盘发牌与 MCTS 隐藏采样世界不能等同。结果不代表树内访问率、投票命中、"
            "全局无反制或终局胜率。未读取运行中的搜索输出。逐窗选票、概率、分差与配对见 [数据](relay_replies.json)。",
            "",
            "## 复现",
            "",
            "```powershell",
            '$env:TCG_FEAT4_EXTENSION = "$PWD\\tcg_ai\\bridge\\target-l1\\release\\_tcg_ai_bridge.dll"',
            "$env:RAYON_NUM_THREADS = '1'",
            "$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'",
            "$env:CUDA_VISIBLE_DEVICES = '-1'",
            "& .\\.venv\\Scripts\\python.exe -B -m tcg_ai.games.riftbound.evaluation.diagnostics.g0_relay_replies",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def _main():
    if os.environ.get("RAYON_NUM_THREADS") != "1":
        raise ValueError("请将 RAYON_NUM_THREADS 设为 1")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ext = local.local_bridge()
    assets = {
        "model_sha": _sha(MODEL),
        "pack_sha": _sha(local.DEFAULT_PACK_PATH),
        "embedding_sha": _sha(local.DEFAULT_EMB_PATH),
        "duels_sha": _sha(CASES),
        "dll_sha": _sha(ext.__file__),
    }
    meta = json.loads((OUT / "taskC_meta.json").read_text(encoding="utf8"))
    for key, value in assets.items():
        if meta[key] != value:
            raise ValueError(f"资产与计时记录不一致 {key}")
    model = load_model(ext, device="cpu")
    assert not model.training and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
    cases = json.loads(CASES.read_text(encoding="utf8"))
    pools = {}
    rows = []
    for case in cases:
        variant = case["variant"]
        if variant not in pools:
            pools[variant] = environment(ext, case, fold=True)
        pool = pools[variant]
        control = _line(pool, case)
        greedy = _line(pool, case, model)
        assert control["root_hash"] == greedy["root_hash"]
        rows.append(
            dict(
                seed=case["seed"],
                variant=variant,
                field=case["field"],
                paired=bool(case["primary"]),
                control=control,
                greedy=greedy,
            )
        )
    assert len(rows) == 58
    summary = _compare(rows)
    result = {
        "method": "post_hoc_original_deal_CPU_FP32_joint_argmax_stop_at_first_deviation",
        "assets": assets,
        "action_rules": RULES.metadata(),
        "summary": summary,
        "records": rows,
    }
    (OUT / "relay_replies.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    (OUT / "relay_replies.md").write_text(_report(summary), encoding="utf8")


if __name__ == "__main__":
    _main()
