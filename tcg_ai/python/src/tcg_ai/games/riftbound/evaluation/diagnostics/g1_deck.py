"""G1 构筑台账的开关、热启动、闭表换席与确定化回归。"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace

import numpy as np
import torch
from safetensors import safe_open

from tcg_ai.common.checkpoint.weights import load_v4_inference_safetensors
from tcg_ai.common.feat4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.training.rollout.trajectory import merge_observations
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.p1 import EMB, PACK, ROOT, SOURCE, WEIGHT, _capture, _extension

OUT = ROOT / "target/v5-g0-g1-bundle"
OWN = "budapest-06"
# 对手传奇、英雄、战场和符文配比均固定，保证第五回合也没有公开资源差异。
OPP = ("budapest-05", "manila-12")
PRIOR = "manila-12"


def _env(ext, public, enabled):
    pool = ext.Feat4EnvPool(str(PACK), str(SOURCE), 1, known_to_viewer=public, use_deck_summary=enabled)
    assert pool.use_deck_summary == enabled
    return pool


def _models(pool):
    with safe_open(str(WEIGHT), framework="pt") as file:
        raw = json.loads(file.metadata()["model_config_json"])
        keys = set(file.keys())
    raw["buckets"] = tuple(raw["buckets"])
    cfg = V4ModelConfig(**raw)
    assert not cfg.use_deck_summary
    table = load_aligned_card_features(pool.card_ids, EMB, struct_features=pool.card_struct_features())
    digests = dict(card_ids_sha256=compute_card_ids_sha256(pool.card_ids), embedding_sha256=table.embedding_sha256)
    models = []
    for enabled in (False, True):
        model = V4Model(replace(cfg, use_deck_summary=enabled), table)
        assert set(dict(model.named_parameters())) == keys | ({"encoder.deck_gate"} if enabled else set())
        if enabled:
            assert model.encoder.deck_gate.item() == 0
            with torch.no_grad():
                model.encoder.deck_gate.fill_(1.0)
        load_v4_inference_safetensors(WEIGHT, model, **digests)
        if enabled:
            assert model.encoder.deck_gate.item() == 0
        models.append(model.requires_grad_(False).eval())
    return (*models, digests)


def _compare(a, b, omit=()):
    for left, right in zip(a, b, strict=True):
        assert set(left).difference(omit) == set(right).difference(omit)
        for name in set(left).difference(omit):
            if not np.array_equal(left[name], right[name]):
                raise ValueError(f"对照出现额外输入差异 {name}")


def _end(frame):
    (path,) = [p for p in split_paths(frame[1]) if p[0, 1] == 2]
    return path.tolist()


def _world(ext, pool, seed):
    search = ext.Feat4MctsBatchSearch(
        pool,
        [0],
        num_worlds=1,
        seed=seed,
        hypotheses=[[pool.deck_ids.index(PRIOR)]],
        options={"sims_per_world": 2},
    )
    root = search.observe_leaves()
    slot, leaf, kind, width, _, _ = root["rows"][0]
    assert kind == "enumerate"
    paths = [p.tolist() for p in split_paths(root["sequences"])]
    (target,) = [p for p in paths if p[0][1] == 2]
    logits = [math.log(1e-8)] * width
    logits[paths.index(target)] = math.log(1 - (width - 1) * 1e-8)
    search.apply_leaf_evaluations([(slot, leaf, 0.0, logits, [])])
    wave = search.observe_leaves()
    assert (
        wave["rows"][0][2] == "enumerate" and wave["observation"]["frames"][0, 0] != root["observation"]["frames"][0, 0]
    )
    return wave["observation"], wave["sequences"], wave["masks"]


def _frames(ext, pool, opponent, seat, seed, worlds):
    decks = [OWN, opponent]
    if seat:
        decks.reverse()
    pool.reset([(pool.deck_ids.index(decks[0]), pool.deck_ids.index(decks[1]), seed)], first_seat=seat)
    opening = _capture(pool)
    assert opening[0]["frames"][0, 0] == seat
    for _ in range(2):
        keep = split_paths(_capture(pool)[1])[0]
        assert len(keep) == 2
        assert pool.step([(0, keep.tolist())]) == [None]
    for _ in range(4):
        assert pool.step([(0, _end(_capture(pool)))]) == [None]
    main = _capture(pool)
    assert main[0]["frames"][0, 0] == seat and main[0]["global"][0, 0] >= 5
    result = {"opening": opening, "turn5": main}
    for i in range(worlds):
        result[f"world_{i}"] = _world(ext, pool, seed + 4100 + i)
    return result


@torch.inference_mode()
def _score(model, frame):
    obs, seqs, masks = frame
    batch = adapt_batch(obs, device="cpu", config=model.config)
    world = model.encode(batch)
    offsets = np.array([0, len(seqs["offsets"]) - 1])
    score = model.decoder.score_sequences(world, seqs, offsets, masks)
    values = torch.cat((world.v_pub_logit, score.log_pi)).numpy()
    assert np.isfinite(values).all()
    return values


def _diff(a, b):
    return {
        "value_logit": float(abs(a[0] - b[0])),
        "log_pi": float(np.max(np.abs(a[1:] - b[1:]))),
        "tv": float(0.5 * np.abs(np.exp(a[1:].astype(float)) - np.exp(b[1:].astype(float))).sum()),
    }


def _check_batch(model, observations):
    merged = merge_observations(observations)
    inp = adapt_batch(merged, config=model.config)
    with torch.no_grad():
        aggregate = model.encoder.deck_summary(inp)
        expected = torch.cat([model.encoder.deck_summary(adapt_batch(o, config=model.config)) for o in observations])
        torch.testing.assert_close(aggregate, expected, atol=1e-5, rtol=1e-5)
    model.encoder.deck_gate.requires_grad_(True)
    model.encoder.deck_gate.grad = None
    model.encode(inp).v_pub_logit.sum().backward()
    grad = model.encoder.deck_gate.grad.item()
    assert math.isfinite(grad) and grad != 0
    model.encoder.deck_gate.requires_grad_(False)
    return grad


def audit_decks(ext, seeds=(100,), worlds=2):
    """使用真实 relay 权重对比每一条完整动作，包含换席后的搜索叶

    Args:
        ext: 隔离编译的实包扩展。
        seeds: 固定对局种子。
        worlds: 每个闭表根的独立确定化数量。

    Returns:
        各帧的价值、策略差和双侧台账计数。
    """
    old, model, _ = _models(_env(ext, False, False))
    observations = []
    rows = []
    for public in (False, True):
        legacy = _env(ext, public, False)
        enabled = _env(ext, public, True)
        for seat in (0, 1):
            for seed in seeds:
                n = 0 if public else worlds
                base = _frames(ext, legacy, OPP[0], seat, seed, n)
                left, right = [_frames(ext, enabled, op, seat, seed, n) for op in OPP]
                for key, frame in left.items():
                    obs = frame[0]
                    assert "own_pool" not in base[key][0]
                    assert int(obs["own_pool"][:, 2].sum()) == int(obs["global_player"][0, 10])
                    _compare(base[key], frame, {"own_pool"})
                    _compare(frame, right[key], {"opp_pool"} if public else ())
                    if public:
                        assert not np.array_equal(obs["opp_pool"], right[key][0]["opp_pool"])
                    else:
                        assert len(obs["opp_pool"]) == 0
                    model.encoder.deck_gate.fill_(0)
                    hot = _diff(_score(old, base[key]), _score(model, frame))
                    assert max(hot.values()) == 0
                    model.encoder.deck_gate.fill_(1)
                    change = _diff(_score(model, frame), _score(model, right[key]))
                    if public:
                        assert min(change.values()) > 0
                    else:
                        assert max(change.values()) == 0
                    observations.append(obs)
                    rows.append(
                        dict(
                            public=public,
                            seat=seat,
                            seed=seed,
                            frame=key,
                            actor=int(obs["frames"][0, 0]),
                            legal=len(frame[1]["offsets"]) - 1,
                            own=int(obs["own_pool"][:, 2].sum()),
                            other=int(obs["opp_pool"][:, 2].sum()),
                            hot=hot,
                            swap=change,
                        )
                    )
    model.encoder.deck_gate.fill_(0)
    gradient = _check_batch(model, observations[:6])
    return dict(game=[OWN, *OPP], prior=PRIOR, gate_gradient=gradient, rows=rows)


def _main():
    torch.set_num_threads(1)
    ext = _extension()
    result = audit_decks(ext, seeds=(100, 101, 102, 103))
    result["dll_sha256"] = hashlib.sha256(
        (ROOT / "tcg_ai/bridge/target-l1/release/_tcg_ai_bridge.dll").read_bytes()
    ).hexdigest()
    result["model_sha256"] = hashlib.sha256(WEIGHT.read_bytes()).hexdigest()
    (OUT / "deck.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print("frames", len(result["rows"]), "gradient", result["gate_gradient"])


if __name__ == "__main__":
    _main()
