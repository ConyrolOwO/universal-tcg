"""仅依赖 V136 与赛事构筑的 G0 动作配置、原生路径和响应窗口回归"""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_PACK, bridge
from tcg_ai.common.features.rules import Feat4Rules, replay_native
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.payment import DLL, OUT, _read, audit_payment

# 冻结首轮 33 条普通场与其中 25 条单变量配对。仅用于重建测试输入。
_FIELDS = {
    "forge-of-the-fluft": (1, 6, 14, 25, 29, 30, 33, 42, 46, 48, 51, 59, 64, 65),
    "rakelstake": (2, 7, 18, 19, 21, 24, 32, 37, 43, 61, 70),
    "hunters-circle": (4, 9, 16, 38, 55, 56, 63, 72),
}
_FOLDED = Feat4Rules(fold_equivalent_runes=True, skip_forced=True)


def _hash(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def _pool(ext, pack, decks, rules):
    pool = ext.Feat4EnvPool(str(pack), str(decks), 1, known_to_viewer=True, **rules.pool_kwargs())
    rules.check_pool(pool)
    return pool


def _send(pool, path):
    result = pool.step([(0, path)])
    assert result == [None]


def _first_child(ext, pool, root, path):
    # 单世界测试给指定原生边近 1 的测试先验，检查下一个实际送评的请求。
    search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=1, seed=100, options={"sims_per_world": 2})
    wave = search.observe_leaves()
    assert [p.tolist() for p in split_paths(wave["sequences"])] == root
    slot, leaf, kind, width, _, _ = wave["rows"][0]
    assert kind == "enumerate"
    logits = [math.log(1e-8)] * width
    logits[root.index(path)] = math.log(1 - (width - 1) * 1e-8)
    search.apply_leaf_evaluations([(slot, leaf, 0.0, logits, [])])
    wave = search.observe_leaves()
    return [p.tolist() for p in split_paths(wave["sequences"])]


def audit_split(ext, pack, decks):
    """还原 seed 6001 的原生选票并检验折叠前后根与子节点的完整符号

    Args:
        ext: 已校验的 feat4 扩展。
        pack: V136 实包路径。
        decks: 赛事构筑目录。

    Returns:
        原生回放和各阶段的候选数。
    """
    raw, folded = (_pool(ext, pack, decks, r) for r in (Feat4Rules(), _FOLDED))
    record = dict(decks=["budapest-06", "budapest-04"], seed=6001, first_seat=0, history=[])
    replay_native(raw, record)
    for _ in range(40):
        actions = raw.tactical_actions(0.65, 0.05)
        record["history"].append(np.asarray(actions[0][1]).tolist())
        raw.step(actions)
    assert _hash(record["history"]) == "6f78b9fed49d4430f1d311fdcb4567598073c2c9cada648dab263ecd61015f5c"
    record["action_rules"] = _FOLDED.metadata()
    replay_native(folded, record)
    _, _, native = _read(raw)
    obs, names, canonical = _read(folded)
    assert int(obs["frames"][0, 1]) == 39
    assert [len(native), len(canonical)] == [11, 7]
    # 旧低层接口允许显式分裂作为负控。正式入口始终从同一动作配置派生两端。
    widths = []
    for options in ({"unified_fold": False}, _FOLDED.search_options(), {}):
        search = ext.Feat4MctsBatchSearch(folded, [0], num_worlds=1, seed=100, options=options)
        wave = search.observe_leaves()
        paths = [p.tolist() for p in split_paths(wave["sequences"])]
        assert paths == (native if not widths else canonical)
        widths.append(len(paths))
    assert widths == [11, 7, 7]
    path = canonical[next(i for i, n in enumerate(names) if n.startswith("ResourceTap "))]
    child = _first_child(ext, folded, canonical, path)
    for pool in (raw, folded):
        _send(pool, path)
    assert child == _read(folded)[2]
    assert len(child) < len(_read(raw)[2])
    return {
        "replay": record,
        "native": len(native),
        "folded": len(canonical),
        "search_legacy": widths[0],
        "search_explicit": widths[1],
        "search_inherited": widths[2],
        "child_native": len(_read(raw)[2]),
        "child_folded": len(child),
    }


def _make_decks(decks, field):
    dest = OUT / "a_decks" / field
    dest.mkdir(parents=True, exist_ok=True)
    for f in Path(decks).glob("*.json"):
        content = f.read_text(encoding="utf8")
        if f.name == "manila-riven.json":
            assert content.count(f"riftbound:{field}") == 1
            content = content.replace(f"riftbound:{field}", "riftbound:forbidding-waste")
        (dest / f.name).write_text(content, encoding="utf8")
    return dest


def _select(req, field, names):
    if len(names) == 1:
        return 0
    if req == 7:
        return next(i for i, name in enumerate(names) if name.startswith("Move ") and field in name)
    if req == 13:
        return next(i for i, name in enumerate(names) if name.startswith("Play ") and "riftbound:charm" in name)
    if req == 15:
        return next(i for i, name in enumerate(names) if field in name)
    return names.index("Pass")


def _window(pool, record, req):
    replay_native(pool, record)
    before, names, actions = _read(pool)
    assert before["frames"][0, :2].tolist() == [1, req] and "Pass" in names
    recycle = next(i for i, n in enumerate(names) if n.startswith("ResourceRecycle "))
    _send(pool, actions[recycle])
    current, names, actions = _read(pool)
    assert current["frames"][0, :2].tolist() == [1, req + 1]
    _send(pool, actions[names.index("Pass")])
    after, resumed, legal = _read(pool)
    assert after["frames"][0, :2].tolist() == [0, req + 2] and "Pass" in resumed
    # 阶段、窗口、链长和链窗口标志必须保持。跨席不比较视角相反的字段。
    assert np.array_equal(before["global"][0, [4, 5, 6, 18]], after["global"][0, [4, 5, 6, 18]])
    response = next((i for i, n in enumerate(resumed) if "riftbound:discipline" in n), None)
    if response is not None:
        _send(pool, legal[response])
    return response is not None


def _prefloat(ext, pack, decks, history):
    # 零能量且有力量费用时，固定回收集合内的优化不替玩家多横一枚。
    rules = Feat4Rules(True, True, 1)
    pool = _pool(ext, pack, decks, rules)
    record = {
        "decks": ["budapest-master-yi", "manila-riven"],
        "seed": 6,
        "first_seat": 0,
        "action_rules": rules.metadata(),
        "history": history,
    }
    paths = []
    for tap in (False, True):
        replay_native(pool, record)
        commands = ["HideOrSet"]
        if tap:
            commands.insert(0, "ResourceTap #11 riftbound:calm-rune")
        submitted = []
        for command in commands:
            _, names, actions = _read(pool)
            i = next(i for i, name in enumerate(names) if name.startswith(command))
            _send(pool, actions[i])
            submitted.append(names[i])
        obs, names, legal = _read(pool)
        ready = sorted(
            pool.card_ids[int(t[4])]
            for t, e in zip(obs["token_header"], obs["entity_dyn"], strict=True)
            if e[8] and e[9] and not e[10]
        )
        matches = [i for i, name in enumerate(names) if name.startswith("Play ") and "riftbound:ruin-runner" in name]
        assert len(matches) == (2 if tap else 0)
        if matches:
            _send(pool, legal[matches[0]])
            submitted.append(names[matches[0]])
        paths.append(dict(ready=ready, available=int(obs["global_player"][0, 7]), submitted=submitted))
    assert paths[0]["ready"] == paths[1]["ready"] and len(paths[0]["ready"]) == 5
    assert [p["available"] for p in paths] == [5, 6]
    return {"record": record, "paths": paths}


def _line(ext, pools, seed, field, variant):
    raw, folded = pools
    record = dict(seed=seed, first_seat=0, decks=["budapest-master-yi", "manila-riven"], history=[])
    replay_native(raw, record)
    for _ in range(8):
        _, names, actions = _read(raw)
        idx = next(
            (
                i
                for i, n in enumerate(names)
                if n.startswith("Play") and ("master-yi-tempered" in n or "riven-deserter" in n)
            ),
            0,
        )
        record["history"].append(actions[idx])
        _send(raw, actions[idx])
    replay_native(folded, {**record, "action_rules": _FOLDED.metadata()})
    forced = []
    for req in range(7, 20):
        a, names, native = _read(raw)
        b, _, legal = _read(folded)
        assert a["frames"][0, 1] == req
        assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
        path = native[_select(req, field, names)]
        assert path in legal
        if len(legal) == 1:
            forced.append(req)
        if seed == 1 and variant == "base" and req in (7, 13):
            inferred = _first_child(ext, folded, legal, path)
            _send(folded, path)
            _, _, unique = _read(folded)
            assert len(unique) == 1
            _send(folded, unique[0])
            assert inferred == _read(folded)[2]
            replay_native(folded, {**record, "action_rules": _FOLDED.metadata()})
        for pool in pools:
            _send(pool, path)
        record["history"].append(path)
    assert forced == [8, 14]
    final = raw.observe()
    assert np.array_equal(final["global_player"], folded.observe()["global_player"])
    assert final["global_player"][:, 1].tolist() == [1, int(variant != "base")]
    windows = []
    for req in (10, 12, 17):
        for pool, rules in zip(pools, (Feat4Rules(), _FOLDED), strict=True):
            prefix = {**record, "action_rules": rules.metadata(), "history": record["history"][: req + 1]}
            responded = _window(pool, prefix, req)
            windows.append(dict(req=req, folded=rules.fold_equivalent_runes, discipline_submitted=responded))
    return record, windows


def audit_lines(ext, pack, decks):
    """重建并锁定 58 条首轮路径，逐帧验证相同观察与重开响应语义

    Args:
        ext: 已校验的 feat4 扩展。
        pack: V136 实包路径。
        decks: 赛事构筑目录。

    Returns:
        已核验的观察数、响应表和预浮能量反例。
    """
    lines = []
    rows = []
    prefloat = None
    for field, seeds in _FIELDS.items():
        variants = ["base"] if field == "hunters-circle" else ["base", field]
        for variant in variants:
            directory = decks if variant == "base" else _make_decks(decks, field)
            pools = [_pool(ext, pack, directory, rules) for rules in (Feat4Rules(), _FOLDED)]
            for seed in seeds:
                site = field if variant == "base" else "forbidding-waste"
                record, windows = _line(ext, pools, seed, site, variant)
                if seed == 6 and variant == "base":
                    prefloat = _prefloat(ext, pack, decks, record["history"][:14])
                lines.append((seed, variant, record["history"]))
                rows.extend(dict(seed=seed, variant=variant, **row) for row in windows)
    digest = _hash(sorted(lines))
    assert digest == "6b3766dd3249efd357dd73328bcb9ffb1973e70b935f3fb657d1960f50441961"
    count = sum(len(history) - 8 for _, _, history in lines)
    replies = sum(row["discipline_submitted"] for row in rows)
    assert (len(lines), count, len(rows), replies) == (58, 754, 348, 156)
    assert prefloat is not None
    return dict(
        prefloat=prefloat,
        lines=len(lines),
        observations=count,
        replay_sha256=digest,
        reopened=len(rows),
        replies=replies,
        rows=rows,
    )


def _main():
    if Path(os.environ["TCG_FEAT4_EXTENSION"]).resolve(strict=True) != DLL.resolve(strict=True):
        raise ValueError("仅允许 target-l1 实验扩展")
    ext = bridge(training=False)
    OUT.mkdir(parents=True, exist_ok=True)
    args = ext, DEFAULT_PACK, DEFAULT_DECKS
    split = audit_split(*args)
    lines = audit_lines(*args)
    windows = lines.pop("rows")
    payment = audit_payment(*args, out=OUT)
    result = {
        "dll_sha256": hashlib.sha256(DLL.read_bytes()).hexdigest(),
        "pack_sha256": payment["pack_sha256"],
        "split": split,
        "lines": lines,
        "action_rules": [Feat4Rules().metadata(), _FOLDED.metadata()],
        "payment": payment,
    }
    for name, data in (("a_windows", windows), ("a_config", result)):
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(
        {k: v for k, v in split.items() if k != "replay"},
        {k: v for k, v in lines.items() if k != "prefloat"},
        payment["search_ready"],
    )


if __name__ == "__main__":
    _main()
