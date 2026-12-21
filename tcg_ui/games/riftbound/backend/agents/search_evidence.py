"""将搜索树中的证据归属到当前可见动作，不向客户端传递推演状态或后继动作。"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from tcg_ui.games.riftbound.backend.engine.actions import Action, action_text, action_to_json
from tcg_ui.games.riftbound.backend.projection import RESOURCE_KINDS, candidate_label_zh

# feat4 原生 Verb。仅依据声明类别识别自己的后续主动招，排除付费、选参和换牌。
_END_TURN = 2
_DECLARATIONS = frozenset({5, 6, 7, 8, 9, 10, 15, 16, 17})


def _verb(wire):
    return int(wire[0][1]) if wire and int(wire[0][0]) == 0 else None


def _empty_evidence():
    return dict(
        followup_worlds=set(),
        conditional_passes=0,
        verified_kept=0,
        verified_broken=0,
        response_kept=0,
        response_broken=0,
        response_pending=0,
    )


def _attribute(nodes, conditional, verified, responses):
    """逐世界回溯父边，复核按被检验的目标节点归因，即使实际分支已偏离。"""
    evidence = defaultdict(_empty_evidence)
    parent = {}
    actors = {}
    for w, node, actor, actions, edges, _auto in nodes:
        if node == 0:
            actors[w] = actor
        for j, child, _, _ in edges:
            if child >= 0:
                parent[w, child] = node, j, _verb(actions[j])

    def root(w, node, edge=None):
        if node == 0:
            return edge
        while (w, node) in parent:
            node, j, verb = parent[w, node]
            if node == 0:
                return j
        return None

    for w, node, actor, actions, edges, auto in nodes:
        if not node or auto or actor != actors[w] or not any(_verb(a) == _END_TURN for a in actions):
            continue
        if not any(count and _verb(actions[j]) in _DECLARATIONS for j, _, _, count in edges):
            continue
        cursor = node
        while (w, cursor) in parent:
            cursor, j, verb = parent[w, cursor]
            if verb == _END_TURN:
                break
            if cursor == 0:
                evidence[j]["followup_worlds"].add(w)
                break
    for w, node, j, count in conditional:
        idx = root(w, node, j)
        if idx is not None:
            evidence[idx]["conditional_passes"] += count

    # Rust 同一次验证结束时按相同顺序写入 verified 与 response_reviews。
    # 非响应导致的偏离单列为未确认，不能把每个不同结算都称为对手反制成功。
    for n, (w, end, same) in enumerate(verified):
        response = responses[n] if n < len(responses) else None
        match = response is not None and response[0] == w and response[1][1] == end
        idx = root(w, response[1][0]) if match else root(w, end)
        if idx is None:
            continue
        item = evidence[idx]
        item["verified_kept" if same else "verified_broken"] += 1
        if not match:
            item["response_pending"] += 1
        elif same:
            item["response_kept"] += 1
        elif response[1][2] is not None:
            item["response_broken"] += 1
        else:
            item["response_pending"] += 1
    return evidence


def _as_json(action: Action) -> dict:
    kind, payload = action_to_json(action)
    return {"kind": kind, "payload": payload}


def _sig(action):
    kind, values = action
    if isinstance(values, list):
        values = tuple(sorted(values) if kind in ("set", "allocate") else values)
    return kind, values


def _combine_evidence(evidence, indices):
    result = _empty_evidence()
    if evidence:
        for i in indices:
            for key, value in evidence.get(i, {}).items():
                if key == "followup_worlds":
                    result[key].update(value)
                else:
                    result[key] += value
    result["followup_worlds"] = len(result["followup_worlds"])
    return result


def _matrix(row, key, n, dtype):
    data = np.asarray(row.get(key, []), dtype=dtype)
    if not data.size:
        return np.zeros((0, n), dtype=dtype)
    if data.ndim != 2 or data.shape[1] != n:
        raise ValueError(f"搜索根动作数与 {key} 不一致")
    return data


def _q_and_std(indices, counts, row):
    if not counts.sum() or not len(row.get("q_means", [])):
        return None, None
    means = (np.asarray(row["q_means"])[indices].astype(float) + 1) / 2
    stds = np.asarray(row["q_stds"])[indices].astype(float) / 2
    q = float(np.average(means, weights=counts))
    std = math.sqrt(float(np.average(stds**2 + (means - q) ** 2, weights=counts)))
    return round(q, 6), round(std, 6)


def _review_q(indices, pair, scores, worlds):
    # 仅比较真实配对复核样本。None 代表该世界未比较，不能补成普通 Q 或 50%。
    result = [None] * worlds
    if scores.shape == pair.shape and len(pair):
        counts = pair[:, indices]
        q = scores[:, indices]
        for w in range(min(worlds, len(pair))):
            keep = (counts[w] > 0) & np.isfinite(q[w])
            if keep.any():
                value = float(np.average(q[w, keep], weights=counts[w, keep]))
                result[w] = round((1 + value) / 2, 6)
    covered = [x for x in result if x is not None]
    return result, round(sum(covered) / len(covered), 6) if covered else None


def _root_candidates(
    actions: list[Action],
    row: dict,
    chosen: Action,
    original: Action | None,
    desc: dict,
    viewer: int,
    name_of: Any,
    top_k: int,
    evidence=None,
):
    """合并相同规范动作，按普通访问分配排序，始终将实际决策置顶。"""
    n = len(actions)
    groups = defaultdict(list)
    for i, action in enumerate(actions):
        groups[_sig(action)].append(i)
    if _sig(chosen) not in groups:
        raise ValueError("最终推荐缺少可见的根动作")
    raw = desc.get("candidates") or []
    prior = np.asarray(row["prior"], dtype=float)
    improved = np.asarray(row.get("improved_policy", []), dtype=float)
    play = _matrix(row, "per_world_visits", n, np.int64)
    probe = _matrix(row, "per_world_probe_visits", n, np.int64)
    pair = _matrix(row, "per_world_review_visits", n, np.int64)
    pair_scores = _matrix(row, "per_world_review_q", n, float)
    worlds = int(row.get("worlds_validated", 0))
    meta = dict(visits=int(play.sum()), probe_visits=int(probe.sum()), review_visits=int(pair.sum()))

    def label(cand):
        return candidate_label_zh(cand, name_of, viewer)

    candidates = []
    synthetic = -1
    for sig, indices in groups.items():
        is_best = sig == _sig(chosen)
        action = chosen if is_best else actions[indices[0]]
        resource = False
        if action[0] == "option":
            idx = int(action[1])
            resource = 0 <= idx < len(raw) and raw[idx].get("action_kind") in RESOURCE_KINDS
        else:
            idx = synthetic
            synthetic -= 1
        counts = play[:, indices]
        visits = int(counts.sum())
        q, std = _q_and_std(indices, counts.sum(0), row)
        cells, paired = _review_q(indices, pair, pair_scores, worlds)
        candidates.append(
            dict(
                candidate_index=idx,
                action=_as_json(action),
                label_zh=action_text(action, raw, label) if raw else f"{action[0]} {action[1]}",
                is_best=is_best,
                is_original=original is not None and sig == _sig(original),
                is_resource=resource,
                prior=round(float(prior[indices].sum()), 7),
                improved_policy=round(float(improved[indices].sum()), 7) if len(improved) == n else None,
                visits=visits,
                visit_share=round(visits / meta["visits"], 7) if meta["visits"] else 0.0,
                worlds_visited=int((counts.sum(1) > 0).sum()),
                probe_visits=int(probe[:, indices].sum()),
                review_visits=int(pair[:, indices].sum()),
                q_mean=q,
                q_std=std,
                risk=round(max(0.0, q - 0.05 * std), 6) if q is not None else None,
                review_q=paired,
                review_world_q=cells,
                evidence=_combine_evidence(evidence, indices),
            )
        )
    resources = [c for c in candidates if c["is_resource"]]
    meta.update(
        candidate_count=len(candidates),
        resource_count=len(resources),
        resource_prior=round(sum(x["prior"] for x in resources), 6),
        resource_visit_share=round(sum(x["visits"] for x in resources) / max(1, meta["visits"]), 6),
    )
    candidates.sort(key=lambda x: (-x["is_best"], -x["visits"], -x["prior"]))
    # 复核改选后保留投票原首选，避免对比项恰好被 Top-K 截掉。
    if 1 < top_k < len(candidates) and not any(x["is_original"] for x in candidates[:top_k]):
        old = next((x for x in candidates if x["is_original"]), None)
        if old is not None:
            candidates[top_k - 1] = old
    return candidates[: max(1, top_k)], meta
