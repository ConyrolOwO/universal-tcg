"""四世界准入测试。仅用指定隔离库和无摘要推理快照，不访问训练接口。"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/v4"))

import v5_lookahead as look


@pytest.fixture(scope="module")
def frozen_weights() -> Path:
    """使用显式提供的无摘要权重和独立桥，不寻找生产默认模型"""
    if not (snapshot := os.environ.get("TCG_V5_TEST_WEIGHTS")):
        pytest.skip("真实四世界复核需设置 TCG_V5_TEST_WEIGHTS 和 TCG_FEAT4_EXTENSION")
    if not os.environ.get("TCG_FEAT4_EXTENSION"):
        pytest.fail("已指定权重，须同时指定隔离桥 TCG_FEAT4_EXTENSION")
    return Path(snapshot).resolve(strict=True)


def test_fusion_and_pass_safety():
    """平值退化为联合解码，保护门拒绝反例世界，整根失败退回逐符号"""
    prior = np.log(np.array([0.55, 0.45], np.float32))
    r = look._Root(0, 1, 8, "chain", [[[0, 1, 0, 0]], [[0, 5, 0, 0]]], prior, 0)
    assert all(r.select(m) == 0 for m in "ABCD")
    for q in [np.full((4, 2), 0.9, np.float32), np.zeros((4, 2), np.float32)]:
        np.testing.assert_allclose(look._fusion(prior, q, 0.05), np.exp(prior), atol=1e-7)
    r.values = np.array([[0.25, 0.7]] * 3 + [[0.6, 0.5]], np.float32)
    assert r.select("D", guard=False) == 1 and r.select("D") == 0
    assert r.select("D", np.inf, False) == r.select("B")
    r.values[-1, 1] = 0.8
    assert r.select("D") == 1
    with pytest.raises(ValueError):
        look._fusion(prior, r.values[:3], 0.05)


def _audit(pool, slot, model, dev):
    forced, roots = look._policy(pool, [slot], model, dev)
    assert not forced and len(roots) == 1
    r = roots[0]
    h = hashlib.sha256()
    look._look(pool, [r], [74126381], model, dev, audit_digest=h)
    assert not r.reason and len(set(r.fingerprints)) == 4
    return (
        r.paths,
        r.logp.tobytes(),
        r.fingerprints,
        h.hexdigest(),
        r.values.tobytes(),
        [look._fusion(r.logp, r.values, t).tobytes() for t in look.TAUS],
        [r.select(m, t, g) for m in "ABCD" for t in look.TAUS for g in (False, True)],
    )


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@torch.inference_mode()
def test_real_closed_observation(backend, frozen_weights):
    """两席均以独立暗区底局复查冻结网络输入、完整合法路径、四世界、后继特征与分数"""
    if backend == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() == 0):
        pytest.skip("无本地 CUDA")
    dev = torch.device(backend)
    ext, model = look._load(frozen_weights, dev)
    pool = look._pool(ext, 4)
    pool.reset([(i, i + 5, 1552000 + i) for i in range(4)])
    _, offsets, _, errors = pool.restricted_forks([0], [9124], [1])
    assert offsets == [0, 0] and errors[0]
    visited = set()
    for _ in range(80):
        slots = pool.active_actors()["slot_ids"].tolist()
        forced, roots = look._policy(pool, slots, model, dev)
        for r in roots:
            if r.reason or r.kind == "other" or (r.seat, r.kind) in visited:
                continue
            other, offsets, hashes, errors = pool.restricted_forks([r.slot], [9876543], [1])
            assert not errors[0] and offsets == [0, 4] and len(set(hashes)) == 4
            reference = _audit(pool, r.slot, model, dev)
            for j in range(4):
                assert _audit(other, j, model, dev) == reference
            assert _audit(pool, r.slot, model, dev) == reference
            visited.add((r.seat, r.kind))
        if len(visited) == 6:
            break
        forced.update((r.slot, r.paths[r.a]) for r in roots)
        _, errors, _ = pool.step_resilient_and_fold_forced(list(forced.items()))
        assert not any(errors)
    print(backend, sorted(visited))
    assert visited == {(seat, kind) for seat in (0, 1) for kind in ("choice", "chain", "battle")}


@torch.inference_mode()
def test_changed_deck(tmp_path, frozen_weights):
    """两席各替换真实构筑一张并再次置换暗区，校验公开教师逐位结果

    Args:
        tmp_path: 仅包含对照构筑的临时目录。
        frozen_weights: 显式配置的冻结推理快照。
    """
    device = torch.device("cpu")
    ext, model = look._load(frozen_weights, device)
    base = json.loads((look.DEFAULT_DECKS / "budapest-04.json").read_text(encoding="utf8"))
    (tmp_path / "a.json").write_text(json.dumps(base), encoding="utf8")
    base["deck_id"] = "independent-test-template"
    main = {row["card_id"]: row for row in base["deck"]["sections"]["main"]}
    main["riftbound:orianna-exquisite"]["count"] -= 1
    main["riftbound:reckless-innovator"]["count"] += 1
    (tmp_path / "b.json").write_text(json.dumps(base), encoding="utf8")
    pool = ext.Feat4EnvPool(str(look.DEFAULT_PACK), str(tmp_path), 2, known_to_viewer=False, **look.RULES.pool_kwargs())
    assert len(set(pool.deck_ids)) == 2
    for actor in (0, 1):
        for seed in range(136, 236):
            pool.reset([(0, 0, seed), (0, 1, seed) if actor == 0 else (1, 0, seed)], first_seat=actor)
            for _ in range(2):
                pool.step([(i, pool.encode(i, "set", [])) for i in (0, 1)])
            if len(pool.legal_sequences(0, 128)["offsets"]) > 2:
                break
        assert pool.active_actors()["actors"].tolist() == [actor, actor]
        print("deck swap", actor, seed)
        ref = _audit(pool, 0, model, device)
        assert ref == _audit(pool, 1, model, device)
        forks, offsets, _, errors = pool.restricted_forks([1], [86353], [1])
        assert not errors[0] and offsets == [0, 4]
        for j in range(4):
            assert ref == _audit(forks, j, model, device)
