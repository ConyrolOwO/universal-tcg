"""G1 纯网离线复测。固定前缀下比较完整原生首招，排除搜索和辅助头。"""

from __future__ import annotations

import json
from functools import lru_cache
from statistics import fmean

import numpy as np
import torch

from tcg_ai.games.riftbound.evaluation.diagnostics.g1_data import OUT, PREVIOUS, Assets, dump, frame, make_pool
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import prepare
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_support import frames
from tcg_ai.games.riftbound.evaluation.diagnostics.p1 import _extension

REQUESTS = (7, 13, 15)


def _read(name):
    return json.loads((PREVIOUS / f"{name}.json").read_text(encoding="utf8"))


@lru_cache(maxsize=2)
def _roots(ext, deck):
    # 同进程多次比较只复用不可变的环境输出，不缓存任何网络中间量或评分。
    pools = {}
    rows = []
    for row in _read("relay_cases"):
        if not row["primary"]:
            continue
        variant = row["variant"]
        if variant not in pools:
            pools[variant] = make_pool(ext, variant=variant, deck=deck)
        pool = pools[variant]
        prepare(pool, [row])
        for step in row["trace"]:
            request = step["req"]
            if request in REQUESTS:
                current = frame(pool)
                assert current.obs["frames"][0, :2].tolist() == [0, request]
                rows.append(
                    ("relay", f"{row['seed']}-{variant}-{request}", row["seed"], variant, current, step["targets"])
                )
            if request == REQUESTS[-1]:
                break
            if pool.step([(0, step["targets"][0])]) != [None]:
                raise RuntimeError("原生前缀提前终局")
    assert len(rows) == 150
    for kind, suite in (
        ("star", _read("task3_star")),
        ("rescue", _read("task3_rescue")),
        ("s156", [item for item in frames() if item["id"] == "R1_G2_S156"]),
    ):
        for item in suite:
            pool = pools["base"]
            prepare(pool, [item])
            current = frame(pool)
            assert current.obs["frames"][0, :2].tolist() == [item["actor"], item["request"]]
            # 沿用 G0 安全矩阵的已证实救招集合。阴性和 S156 只统计选招，不构造成功目标。
            accepted = item.get("expected_wire_paths", [])[:1] + [
                a["trace"][0]["wire"] for a in item.get("responses", []) if a["status"] == "quiet"
            ]
            rows.append((kind, item["id"], item["seed"], "base", current, accepted))
    assert len(rows) == 160
    return tuple(rows)


def _rank(current, log_pi, targets):
    if len(current.paths) != len(log_pi) or not np.isfinite(log_pi).all():
        raise ValueError("首招评分不完整")
    order = np.argsort(-log_pi, kind="stable").tolist()
    best = order[0]
    probs = np.exp(log_pi.astype(float))
    indices = sorted({current.paths.index(p) for p in targets})
    verbs = np.array([path[0][1] for path in current.paths])
    return {
        "request": int(current.obs["frames"][0, 1]),
        "actor": int(current.obs["frames"][0, 0]),
        "legal": len(order),
        "top": current.names[best],
        "wire": current.paths[best],
        "top_p": float(probs[best]),
        "passed": bool(verbs[best] == 1),
        "pass_p": float(probs[verbs == 1].sum()),
        "recycle_p": float(probs[verbs == 19].sum()),
        "targets": [current.paths[i] for i in indices],
        "hit": best in indices if indices else None,
        "rank": min((order.index(i) + 1 for i in indices), default=None),
        "p": float(probs[indices].sum()) if indices else None,
    }


def _pairs(rows, request):
    selected = [r for r in rows if r["kind"] == "relay" and r["request"] == request]
    base = {r["seed"]: r for r in selected if r["variant"] == "base"}
    waste = {r["seed"]: r for r in selected if r["variant"] != "base"}
    assert len(selected) == 50 and len(base) == 25 and base.keys() == waste.keys()
    return {
        "pairs": len(base),
        "base_hits": sum(r["hit"] for r in base.values()),
        "waste_hits": sum(r["hit"] for r in waste.values()),
        "preferred_base": sum(base[k]["p"] > waste[k]["p"] for k in base),
        "mean_base": fmean(r["p"] for r in base.values()),
        "mean_waste": fmean(r["p"] for r in waste.values()),
        "delta": fmean(base[k]["p"] - waste[k]["p"] for k in base),
        "mean_rank_base": fmean(r["rank"] for r in base.values()),
        "mean_rank_waste": fmean(r["rank"] for r in waste.values()),
    }


def _safety(rows, kind):
    items = [r for r in rows if r["kind"] == kind]
    return dict(
        frames=len(items),
        positive=sum(r["hit"] is not None for r in items),
        hits=sum(r["hit"] is True for r in items),
        passed=sum(r["passed"] for r in items),
    )


@torch.inference_mode()
def evaluate(ext, model):
    """对同一组真实回放运行纯网，输出逐帧首招和成对统计

    Args:
        ext: 加载 V136 的本地隔离扩展。
        model: 已切换到 CPU 评估模式的公开模型。按配置选择是否使用构筑台账。

    Returns:
        可直接写入 JSON 的 160 条逐帧原生首招、剑圣配对汇总与三组安全统计。

    Raises:
        ValueError: 模型不处于 CPU 评估模式，或合法动作与评分不匹配。
    """
    if model.training or next(model.parameters()).device.type != "cpu":
        raise ValueError("纯网复测要求 CPU 评估模式")
    deck = model.config.use_deck_summary
    rows = []
    for kind, identifier, seed, variant, current, targets in _roots(ext, deck):
        log_pi = model.score_actions(*current.inputs(model)).log_pi.float().cpu().numpy()
        rows.append(dict(kind=kind, id=identifier, seed=seed, variant=variant, **_rank(current, log_pi, targets)))
    return {
        "deck": deck,
        "relay": {str(q): _pairs(rows, q) for q in REQUESTS},
        "safety": {kind: _safety(rows, kind) for kind in ("star", "rescue", "s156")},
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    ext = _extension()
    result = evaluate(ext, Assets(ext).load())
    dump(OUT / "pure_baseline.json", result)
    print(result["relay"], result["safety"])
