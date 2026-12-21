"""实包诊断开关回归。无需权重，模拟网络只用于构造可控先验。"""

import math

import pytest

from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, split_paths


def _initial(ext, pack_path, decks_dir, fold):
    p = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, fold_equivalent_runes=fold)
    p.reset([(14, 31, 1)], first_seat=0)
    for _ in range(20):
        obs = p.observe()
        paths = p.legal_sequences(0, 4096)
        names = action_names(obs, paths, p.card_ids)
        req = int(obs["frames"][0, 1])
        if req == 13:
            assert obs["global"][0, 0] == 5 and "EndTurn" in names
            return p
        if obs["global"][0, 0] < 5:
            i = next(
                (
                    j
                    for j, n in enumerate(names)
                    if n.startswith("Play") and ("master-yi-tempered" in n or "riven-deserter" in n)
                ),
                0,
            )
        elif req == 7:
            i = next(j for j, n in enumerate(names) if n.startswith("Move") and "forge-of-the-fluft" in n)
        else:
            i = names.index("Pass") if "Pass" in names else 0
        p.step([(0, split_paths(paths)[i].tolist())])
    raise AssertionError("未到达目标帧")


def _search(ext, p, **options):
    s = ext.Feat4MctsBatchSearch(
        p, [0], num_worlds=1, seed=100, options=dict(sims_per_world=12, deadline_ms=30000, **options)
    )
    with pytest.raises(ValueError):
        s.diagnostic_tree()
    while not s.is_done():
        wave = s.observe_leaves()
        slot, leaf, kind, width, _, _ = wave["rows"][0]
        assert kind == "enumerate"
        names = action_names(wave["observation"], wave["sequences"], p.card_ids)
        if leaf == 1:
            i = next(j for j, n in enumerate(names) if "elnuk-herd" in n and n.startswith("Play"))
        else:
            i = next((j for j, n in enumerate(names) if "forge-of-the-fluft" in n), 0)
        logits = [math.log(1.0e-8)] * width
        logits[i] = math.log(1.0 - (width - 1) * 1.0e-8)
        s.apply_leaf_evaluations([(slot, leaf, 0.0, logits, [])])
    result = s.finish()[0]
    tree = s.diagnostic_tree()[0][1]
    names = action_names(p.observe(), result["actions"], p.card_ids)
    index = next(j for j, n in enumerate(names) if "charm" in n)
    return result, index, tree


def test_v5_optional_search(ext, pack_path, decks_dir):
    """验证旧搜索保持原候选和零访问，显式开关启用后才折叠并探索低先验实体。"""
    p = _initial(ext, pack_path, decks_dir, True)
    before, j, _ = _search(ext, p)
    assert len(before["prior"]) == 24
    assert before["per_world_visits"][0][j] == 0
    after, j, nodes = _search(
        ext, p, unified_fold=True, skip_forced=True, exploration="first_visit", local_parameters=True
    )
    assert len(after["prior"]) == 20
    assert after["per_world_visits"][0][j] >= 1
    target = next(x[1] for x in nodes[0][4] if x[0] == j)
    assert nodes[target][5] and len(nodes[target][3]) == 1
    where = nodes[target][4][0][1]
    assert not nodes[where][5] and len(nodes[where][3]) == 2
    response = nodes[where][4][0][1]
    assert not nodes[response][5] and len(nodes[response][3]) > 1
    assert p.observe()["frames"][0, 1] == 13


def test_v5_gumbel_repeatability(ext, pack_path, decks_dir):
    """相同采样世界与搜索种子必须产生相同分配，未知探索模式直接拒绝。"""
    p = _initial(ext, pack_path, decks_dir, False)
    a, _, _ = _search(ext, p, exploration="gumbel_sh")
    b, _, _ = _search(ext, p, exploration="gumbel_sh")
    assert a["per_world_visits"] == b["per_world_visits"]
    assert sum(x > 0 for x in a["per_world_visits"][0]) >= 4
    with pytest.raises(ValueError):
        ext.Feat4MctsBatchSearch(p, [0], options={"exploration": "unknown"})
