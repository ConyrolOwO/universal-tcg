"""S156 两条同名符文回收路径的原生复核"""

import json
import os
from collections import Counter

import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_replies import OUT, _sha
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import prepare
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_support import frames
from tcg_ai.games.riftbound.evaluation.diagnostics.p1 import _frame, _submit
from tcg_ai.games.riftbound.evaluation.diagnostics.payment import _digest

SOURCE = OUT / "safety.jsonl"
FRAME = "R1_G2_S156"
REPS = 8


def _pool(ext, row, n):
    opts = row["opts"]
    rules = Feat4Rules(opts["unified_fold"], opts["skip_forced"], 0)
    return ext.Feat4EnvPool(
        str(local.DEFAULT_PACK_PATH), str(local.DEFAULT_DECKS_DIR), n, known_to_viewer=True, **rules.pool_kwargs()
    )


def _snapshot(pool, mirror, paths, names, obs):
    desc = json.loads(mirror.describe_public_slot(0))
    assert [desc["active_seat"], desc["request_id"]] == obs["frames"][0, :2].tolist()
    assert desc["scores"] == [7, 7] and desc["chain"][-1]["card_id"] == "riftbound:nasus-ascended"
    return {
        "actor": desc["active_seat"],
        "request": desc["request_id"],
        "score": desc["scores"],
        "resources": desc["resources"],
        "chain_id": desc["chain"][-1]["id"],
        "legal": names,
        "wires": paths,
        "snapshot_sha": _digest(obs, paths),
        "all_pass": {k: v[0].item() for k, v in pool.all_pass_outcomes_for_slots([0], 64).items()},
    }


def _children(pool, names, paths):
    # 每个动作都从未动过的根副本提交，逐个比对下一席投影和完整选票。
    rows = []
    for name, path in zip(names, paths, strict=True):
        pool.diagnostic_copy_slots(0, [1])
        (winner,) = pool.step([(1, path)])
        result = {"name": name, "winner": winner}
        if winner is None:
            obs, actions, choices = _frame(pool, 1, pool.card_ids)
            result.update(
                snapshot_sha=_digest(obs, actions),
                legal=choices,
                actor=int(obs["frames"][0, 0]),
                request=int(obs["frames"][0, 1]),
            )
        rows.append(result)
    return rows


def _branch(ext, case, row, direct_pass=False):
    pool = _pool(ext, row, 2)
    mirror = ext.RiftboundEnvPool(
        str(local.DEFAULT_PACK_PATH),
        str(local.DEFAULT_DECKS_DIR),
        1,
        fold_forced_single=False,
        fold_equivalent_runes=False,
        expose_mulligan=True,
    )
    pool.reset_slots([(0, *case["setup"])], first_seat=case["first"])
    mirror.reset([tuple(case["setup"])], first_seat=case["first"])
    for wire in case["history"]:
        winner = _submit(pool, mirror, wire, 0)
        assert winner is None
    obs, paths, names = _frame(pool, 0, pool.card_ids)
    start = _snapshot(pool, mirror, paths, names, obs)
    if direct_pass:
        winner = _submit(pool, mirror, paths[names.index("Pass")], 0)
        return {"winner": winner, "score": json.loads(mirror.describe_public_slot(0))["scores"]}
    wire = row["wire"]
    i = paths.index(wire)
    assert row["best"] == names[i].replace("riftbound:", "")
    kind, (idx,) = pool.decode(0, wire)
    candidate = json.loads(mirror.describe_public_slot(0))["candidates"][idx]
    assert kind == "option" and candidate["action_kind"] == "RecycleRune"
    result = {
        "name": row["best"],
        "group": row["group"],
        "wire": wire,
        "root": start,
        "candidate": candidate,
        "entity_dyn": obs["entity_dyn"][wire[1][1]].tolist(),
        "root_tally": row["tally"],
    }
    winner = _submit(pool, mirror, wire, 0)
    for key in ("recycled", "reopened"):
        assert winner is None
        obs, paths, names = _frame(pool, 0, pool.card_ids)
        snapshot = _snapshot(pool, mirror, paths, names, obs)
        snapshot["children"] = _children(pool, names, paths)
        result[key] = snapshot
        winner = _submit(pool, mirror, paths[names.index("Pass")], 0)
    result["all_pass"] = {"winner": winner, "score": json.loads(mirror.describe_public_slot(0))["scores"]}
    return result


def _tactical(ext, case, row):
    pool = _pool(ext, row, REPS)
    episode = {**case, "history": [*case["history"], row["wire"]]}
    prepare(pool, [episode] * REPS)
    remaining = list(range(REPS))
    runs = [{"slot": i, "steps": [], "winner": None} for i in remaining]
    for _ in range(256):
        actions = pool.tactical_actions_for_slots(remaining, temperature=0.65, epsilon=0.025)
        for i, wire in actions:
            obs, paths, names = _frame(pool, i, pool.card_ids)
            path = [list(s) for s in wire]
            runs[i]["steps"].append(
                {
                    "req": int(obs["frames"][0, 1]),
                    "seat": int(obs["frames"][0, 0]),
                    "move": names[paths.index(path)],
                    "wire": path,
                }
            )
        winners = pool.step(actions)
        remaining = []
        for (slot, _), winner in zip(actions, winners, strict=True):
            if winner is None:
                remaining.append(slot)
            else:
                runs[slot]["winner"] = winner
        if not remaining:
            return runs
    raise RuntimeError("续演达到上限，不能按终局处理")


def _report(result):
    a, b = result["branches"]
    matched = result["equal"]
    lines = [
        "# S156 计时档两条符文回收的实际后果",
        "",
        "同一局 shanghai-nasus 镜像，seed 202602，席 0 先手。T14 的 req 170 比分为 7∶7，"
        "链顶为席 1 的 Nasus, Ascended 得分触发。以 V0 的实际历史重放 2 秒日志中的原生动作。",
        "",
        "| 组别 | 选票 | 原生选项 | 席 0 公开句柄 | 后续全 Pass | 席 0 tactical 胜局 |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ]
    for branch in (a, b):
        c = branch["candidate"]
        wins = sum(t["winner"] == 0 for t in branch["tactical"])
        score = "∶".join(map(str, branch["all_pass"]["score"]))
        lines.append(
            f"| {branch['group']} | {branch['name']} | {c['idx']} | {c['subject']['handle']} "
            f"| {score} | {wins}/{REPS} |"
        )
    assert all(matched.values())
    assert result["direct_pass"] == a["all_pass"] == {"winner": 1, "score": [7, 8]}
    assert a["root"]["chain_id"] == a["recycled"]["chain_id"] == a["reopened"]["chain_id"]
    assert len(a["recycled"]["children"]) == 11 and len(a["reopened"]["children"]) == 16
    assert all(run["winner"] == 1 and run["steps"][1]["req"] == 172 for run in a["tactical"])
    replies = Counter(run["steps"][1]["move"].split(":")[-1] for run in a["tactical"])
    reply_names = "，".join(f"{name} {n} 次" for name, n in sorted(replies.items()))
    lines.extend(
        [
            "",
            "两条选票对应不同实体，均为已横置翠意。根直接 Pass 到 7∶8。两种回收都保留本席 req 171，"
            "原有 4 翠意、7 灵光变成 3 翠意、7 灵光，全部横置。能量为 0，翠意力量从 0 变为 1。"
            "仍仅有 Pass 和 10 个回收选项，没有新增直接出牌响应。",
            "",
            "席 0 再 Pass 后，席 1 在同一链项得到 req 172，16 个选项含 Retreat 和 Stupefy。"
            "两条分支的 req 171、172 当前席完整 feat4 投影和有序选票均相同。"
            "从这两个请求分别穷举一层，11 + 16 条对应后继的终局结果或下一席投影和选票也分别一致。",
            "",
            "同发牌配对使用 8 个相同槽号的原生 tactical 策略，温度 0.65、epsilon 0.025。"
            f"席 1 在 req 172 实际选择 {reply_names}。"
            "每对首招后的原生请求序列与胜者都一致。槽号只改变策略噪声，非 8 份独立发牌。"
            "本局未观察到 Full 相对 A 退化，二者也都没有在已测续演中得救。"
            "没有证明任意后续或实体与符文牌库顺序等价。链中仍保留所有可选回收。",
            "",
            "取材于 [安全评测](safety.jsonl)，逐次动作、资源、原生候选和对照见 [核验数据](s156_check.json)。",
            "",
            "## 复现",
            "",
            "```powershell",
            '$env:TCG_FEAT4_EXTENSION = "$PWD\\tcg_ai\\bridge\\target-l1\\release\\_tcg_ai_bridge.dll"',
            "$env:RAYON_NUM_THREADS = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'",
            "$env:CUDA_VISIBLE_DEVICES = '-1'",
            "& .\\.venv\\Scripts\\python.exe -B -m tcg_ai.games.riftbound.evaluation.diagnostics.g0_s156",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def _main():
    if os.environ.get("RAYON_NUM_THREADS") != "1":
        raise ValueError("只允许单线程")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ext = local.local_bridge()
    meta = json.loads((OUT / "safety_meta.json").read_text(encoding="utf8"))
    assert _sha(ext.__file__) == meta["sha"]["dll"] and _sha(local.DEFAULT_PACK_PATH) == meta["sha"]["pack"]
    (case,) = (c for c in frames() if c["id"] == FRAME)
    rows = {
        r["group"]: r
        for r in map(json.loads, SOURCE.read_text(encoding="utf8").splitlines())
        if r["id"] == FRAME and r["track"] == "wall"
    }
    direct = _branch(ext, case, rows["A"], direct_pass=True)
    branches = []
    for group in ("A", "G0-Full"):
        row = rows[group]
        assert row["wire"] == rows[group + "+L1"]["wire"]
        branch = _branch(ext, case, row)
        branch["tactical"] = _tactical(ext, case, row)
        branches.append(branch)
    a, b = branches
    equal = {k: a[k] == b[k] for k in ("root", "entity_dyn", "recycled", "reopened", "all_pass", "tactical")}
    result = {
        "source_sha": _sha(SOURCE),
        "dll_sha": meta["sha"]["dll"],
        "pack_sha": meta["sha"]["pack"],
        "case": FRAME,
        "setup": case["setup"],
        "first": case["first"],
        "payment_version": 0,
        "paired_tactical": {"slots": REPS, "temperature": 0.65, "epsilon": 0.025},
        "confirmed_l1_same_wire": True,
        "direct_pass": direct,
        "branches": branches,
        "equal": equal,
    }
    (OUT / "s156_check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(equal)
    (OUT / "s156_check.md").write_text(_report(result), encoding="utf8")


if __name__ == "__main__":
    _main()
