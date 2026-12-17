"""V7 B0 在原生桥上验证暗区隔离、热启动、联合分布与增量导出。"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import PrivilegedCritic, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.v4.checkpoint import (
    build_v4_model_from_safetensors,
    save_v4_inference_safetensors,
    warm_start_with_new_modules,
)
from tcg_ai.v4.diagnostics.chain_frames import action_names, split_paths
from tcg_ai.v4.reranker import TransitionReranker, segment_log_softmax
from tcg_ai.v4.training import v6_adapter as va
from tcg_ai.v4.training.exploration import ChainDiagnostics
from tcg_ai.v4.training.runtime import ROOT
from tcg_ai.v4.training.stage2_runner import RolloutBatch, run_chunked_rnad_update

CASES = json.loads((Path(__file__).parent / "fixtures/v7_transitions.json").read_text(encoding="utf8"))


def _batch(pool, slots=(0,), limit=4096):
    b = pool.observe_and_legal_batch(list(slots), limit=limit)
    assert not b["errors"]
    feat = b["transition_feat"]
    assert feat.shape == (int(b["frame_offsets"][-1]), 28) and feat.dtype == np.float32
    assert b["trans_valid"].dtype == np.bool_ and b["trans_valid"].shape == b["model_slots"].shape
    assert np.isfinite(feat).all() and np.abs(feat).max(initial=0) <= 1
    assert not feat[~np.repeat(b["trans_valid"], np.diff(b["frame_offsets"]).astype(int))].any()
    return b


def _play(pool, verb):
    b = _batch(pool)
    names = action_names(b["observation"], b["sequences"], pool.card_ids)
    i = next(i for i, name in enumerate(names) if name.startswith(verb))
    assert pool.step([(0, split_paths(b["sequences"])[i].tolist())]) == [None]


def _assert_private_invariance(batch):
    assert batch["trans_valid"].all() and len(batch["trans_valid"]) > 1
    features = np.split(batch["transition_feat"], batch["frame_offsets"][1:-1].astype(int))
    assert features[0].any()
    for other in features[1:]:
        assert np.max(np.abs(other - features[0])) == 0
    paths = batch["sequences"]
    symbols = np.split(paths["symbols"], paths["offsets"][batch["frame_offsets"][1:-1]].astype(int))
    for other in symbols[1:]:
        np.testing.assert_array_equal(other, symbols[0])


def test_hidden_permutations(ext, pack_path, decks_dir, tmp_path):
    """实际改变手牌、盖伏、两副牌库顺序与随机源，检查同一公开请求的全部特征"""
    # 原构筑只有一种可盖伏牌，需第二种才会真的交换暗置身份。
    for name in ("budapest-master-yi", "manila-riven"):
        source = Path(decks_dir) / f"{name}.json"
        raw = source.read_text(encoding="utf8").replace("riftbound:first-mate", "riftbound:block")
        (tmp_path / source.name).write_text(raw, encoding="utf8")
    pool = ext.Feat4EnvPool(
        pack_path, str(tmp_path), 17, known_to_viewer=True, enable_privileged=True, enable_transition=True
    )
    pool.reset_slots([(0, 0, 1, 1)], first_seat=0)
    for wire in CASES["yi"]["history"]:
        assert pool.step([(0, wire)]) == [None]
    _play(pool, "HideOrSet")
    _play(pool, "EndTurn")
    pool.diagnostic_worlds(0, list(range(16)))
    slots = list(range(17))
    priv = pool.observe_privileged_for_slots(slots, 50)
    worlds = np.split(priv["cards"], priv["offsets"][1:-1].astype(int))
    for kind, own in ((0, 0), (1, 0), (2, 0), (2, 1)):
        variants = {w[(w[:, 1] == kind) & (w[:, 2] == own), 0].tobytes() for w in worlds}
        assert len(variants) > 1, (kind, own)
    _assert_private_invariance(_batch(pool, slots))


def test_closed_deck_swap(ext, pack_path, decks_dir, tmp_path):
    """闭表在对手未公开过牌的同种子主阶段改变注册副本"""
    base = json.loads((Path(decks_dir) / "budapest-04.json").read_text(encoding="utf8"))
    variant = copy.deepcopy(base)
    variant["deck_id"] = "closed-swap"
    for card in variant["deck"]["sections"]["main"]:
        card["count"] += {"riftbound:orianna-exquisite": -1, "riftbound:reckless-innovator": 1}.get(card["card_id"], 0)
    assert variant["deck"] != base["deck"]
    for record in (base, variant):
        (tmp_path / (record["deck_id"] + ".json")).write_text(json.dumps(record), encoding="utf8")
    pool = ext.Feat4EnvPool(pack_path, str(tmp_path), 2, known_to_viewer=False, enable_transition=True)
    pool.reset([(0, 0, 311), (0, 1, 311)], first_seat=0)
    for _ in range(2):
        pool.step([(i, pool.encode(i, "set", [])) for i in range(2)])
    b = _batch(pool, [0, 1])
    assert not b["observation"]["opp_pool"].size
    _assert_private_invariance(b)


def _score(net, b):
    world = net.encode(adapt_batch(b["observation"], config=net.config))
    args = world, b["sequences"], b["frame_offsets"], b["masks"]
    kwargs = {k: b[k] for k in ("transition_feat", "trans_valid")} if net.config.transition_dim else {}
    logp = net.decoder.score_log_probs(*args, **kwargs)
    joint = net.score_actions(adapt_batch(b["observation"], config=net.config), *args[1:], **kwargs).log_pi
    return logp, joint, world.v_pub_logit


@torch.no_grad()
def test_armb_exact_warm_start_36(ext, pack_path, decks_dir):
    """对比锁定真权重在 36 套换牌帧及主阶段可重排帧上的两个评分入口和公开价值"""
    lock = json.loads((ROOT / "ai/configs/v7_stage0_lock.json").read_text(encoding="utf8"))
    parent = Path(os.getenv("TCG_V7_ARMB", ROOT / lock["armB_15gpuh"]["path"]))
    emb = Path(os.getenv("TCG_EMB_PATH", ROOT / lock["embeddings"]["path"]))
    for path, name in ((parent, "armB_15gpuh"), (emb, "embeddings"), (Path(pack_path), "main_pack")):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == lock[name]["sha256"]
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 36, known_to_viewer=True, enable_transition=True)
    assert len(pool.deck_ids) == 36
    table = load_aligned_card_features(pool.card_ids, emb, struct_features=pool.card_struct_features())
    slots = list(range(36))
    pool.reset([(i, (i + 1) % 36, 99000 + i) for i in slots], first_seat=0)
    opening = _batch(pool, slots)
    assert len(opening["model_slots"]) == 36 and not opening["trans_valid"].any()
    for _ in range(2):
        pool.step([(i, pool.encode(i, "set", [])) for i in slots])
    active = _batch(pool, slots)
    assert active["trans_valid"].any()
    assert not _batch(pool, slots, limit=1)["trans_valid"].any()

    def parity(old, new):
        assert old.decoder.reranker is None
        for b in (opening, active):
            for a, z in zip(_score(old, b), _score(new, b), strict=True):
                assert (a - z).abs().max() == 0
                assert torch.equal(a.contiguous().view(torch.uint8), z.contiguous().view(torch.uint8))

    child = warm_start_with_new_modules(
        parent, V4ModelConfig.tiny(transition_dim=28), table, strict_zero_parity_fn=parity
    )
    assert not child.decoder.reranker.out.weight.count_nonzero()
    assert child.decoder.reranker.mlp_trans[0].weight.norm() > 0
    print(
        "B0 armB",
        [(len(b["model_slots"]), len(b["transition_feat"]), int(b["trans_valid"].sum())) for b in (opening, active)],
    )


def test_frame_attention_detach_and_normalization():
    """检查帧隔离、零残差导数、无效帧恒等和预热后重排支路梯度"""
    torch.manual_seed(104)
    head = TransitionReranker(32)
    offsets = np.array([0, 2, 5, 7, 8])
    frames = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3])
    valid = torch.tensor([True, True, False, False])
    z = torch.randn(8, 32, requires_grad=True)
    feat = torch.randn(8, 28)
    base = torch.tensor([0.2, 0.8, 0.1, 0.4, 0.5, 0.6, 0.4, 0.1]).log()
    delta = head(z, feat, offsets, valid, detach_z=True)
    logp = segment_log_softmax(base, delta, offsets, frames, valid)
    assert torch.equal(logp, base)
    grad = torch.autograd.grad(logp[0], delta)[0]
    torch.testing.assert_close(grad[:2], torch.tensor([0.8, -0.8]))
    torch.nn.init.normal_(head.out.weight, std=0.1)
    delta = head(z, feat, offsets, valid, detach_z=True)
    assert delta.abs().max() <= 8 and not delta[5:].any()
    assert torch.autograd.grad(delta[0], z, allow_unused=True)[0] is None
    final = segment_log_softmax(base, delta, offsets, frames, valid)
    for a, b in ((0, 2), (2, 5)):
        torch.testing.assert_close(final[a:b], (base[a:b] + delta[a:b]).log_softmax(0))
    assert torch.equal(final[5:], base[5:])
    feat[2:] *= -100
    changed = head(z, feat, offsets, valid)
    assert torch.equal(changed[:2], delta[:2])
    dz = torch.autograd.grad(changed[0], z)[0]
    assert dz[0].norm() > 0 and dz[1].norm() > 0 and not dz[2:].any()


def _gradient(module):
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)
    return sum(float(g.norm()) for g in grads)


def test_real_three_updates(ext, pack_path, decks_dir, monkeypatch):
    """实桥采样完整路径与掩码，验证三步 R-NaD、预热、精确联合熵和 Beam 退路"""
    monkeypatch.syspath_prepend(str(ROOT / "ai/scripts/v4"))
    train = import_module("train_v4_stage2_rnad")
    torch.manual_seed(913)
    env = ext.Feat4EnvPool(
        pack_path, decks_dir, 2, known_to_viewer=True, enable_transition=True, enable_privileged=True
    )
    env.reset([(14, 31, seed) for seed in (1, 2)], first_seat=0)
    for wire in CASES["yi"]["history"]:
        assert env.step([(0, wire), (1, wire)]) == [None, None]
    batch = _batch(env, [0, 1])
    assert batch["trans_valid"].all()
    cfg = V4ModelConfig.tiny(transition_dim=28, d_model=32, d_ff=64, nhead=4, encoder_layers=1, decoder_layers=1)
    model = V4Model(cfg, torch.randn(len(env.card_ids) + 2, 16)).eval()
    reference = copy.deepcopy(model).requires_grad_(False)
    critic = PrivilegedCritic(cfg)
    opt = torch.optim.AdamW([*model.parameters(), *critic.parameters()], lr=1e-3)
    generator = torch.Generator().manual_seed(928)
    head = model.decoder.reranker

    def sample(limit):
        choices, errors = train._select_group_actions(
            env,
            model,
            [0, 1],
            is_learner_group=True,
            temperature=1.0,
            epsilon_chain=0.0,
            limit=limit,
            beam_width=4,
            device=torch.device("cpu"),
            use_bf16=False,
            diagnostics=ChainDiagnostics(),
            torch_rng=generator,
        )
        assert not errors
        return [choices[i] for i in (0, 1)]

    for record, *_ in sample(1):
        assert record.transition_feat is None and record.path_lengths is None and not record.trans_valid
    priv = env.observe_privileged_for_slots([0, 1], 4)
    private = np.split(priv["cards"], priv["offsets"][1:-1].astype(int))
    for update in range(1, 4):
        model.eval()
        with torch.no_grad():
            logp = _score(model, batch)[0]
        decisions = sample(4096)
        records = [choice[0] for choice in decisions]
        expected_entropy = 0
        for i, rec in enumerate(records):
            a, b = map(int, batch["frame_offsets"][i : i + 2])
            assert rec.trans_valid and rec.transition_feat.dtype == np.float16 and len(rec.path_lengths) == b - a
            np.testing.assert_array_equal(rec.transition_feat, batch["transition_feat"][a:b].astype(np.float16))
            selected = a + rec.selected_path_index
            np.testing.assert_array_equal(rec.step_path, split_paths(batch["sequences"])[selected])
            assert decisions[i][1] == pytest.approx(logp[selected].item(), abs=1e-5)
            expected_entropy += float(-(logp[a:b].exp() * logp[a:b]).sum()) / 2
        rollout = RolloutBatch(
            steps=[records],
            privileged=[private],
            behavior_logp=np.array([[d[1] for d in decisions]], np.float32),
            rewards=np.array([[1, -1]], np.float32),
            done=np.ones((1, 2), bool),
            actors=np.zeros((1, 2), np.int64),
            policy_mask=np.ones((1, 2), bool),
            valid_mask=np.ones((1, 2), bool),
            next_records=[None, None],
            next_privileged=[None, None],
            next_actors=np.zeros(2, np.int64),
            next_valid=np.zeros(2, bool),
        )
        metrics = run_chunked_rnad_update(
            model,
            reference,
            critic,
            opt,
            rollout,
            device=torch.device("cpu"),
            chunk_steps=1,
            update=update,
            keep_k_chunks=0 if update == 1 else -1,
            entropy_coef=0.005,
            detach_z=update <= 2,
        )
        assert metrics["entropy"] == pytest.approx(expected_entropy, abs=2e-4)
        assert _gradient(model.encoder) > 0 and _gradient(model.decoder.layers) > 0 and _gradient(head.out) > 0
        if update > 1:
            assert _gradient(head.attn) > 0 and _gradient(head.mlp_trans) > 0
    assert not reference.decoder.reranker.out.weight.count_nonzero()


def test_specialist_reranker_roundtrip(ext, pack_path, decks_dir, tmp_path):
    """非零重排头与 LoRA 一起专精，增量重载和公开合并权重前向逐位一致"""
    torch.manual_seed(883)
    env = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_transition=True)
    env.reset([tuple(CASES["yi"]["setup"])], first_seat=0)
    for wire in CASES["yi"]["history"]:
        env.step([(0, wire)])
    b = _batch(env)
    table = torch.randn(len(env.card_ids) + 2, 16)
    base = V4Model(V4ModelConfig.tiny(transition_dim=28), table).eval()
    specialist = va.inject(copy.deepcopy(base), rank=8, seed=103)
    opt = torch.optim.AdamW(va.trainable_parameters(specialist), lr=1e-3)
    assert all(p.requires_grad for p in specialist.decoder.reranker.parameters())
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        world = specialist.encode(adapt_batch(b["observation"], config=specialist.config))
        scores = specialist.decoder.score_sequences(
            world,
            b["sequences"],
            b["frame_offsets"],
            b["masks"],
            transition_feat=b["transition_feat"],
            trans_valid=b["trans_valid"],
        )
        (-scores.log_pi[1]).backward()
        va.assert_isolated(specialist, opt)
        opt.step()
    assert _gradient(specialist.decoder.reranker.attn) > 0
    delta = tmp_path / "delta.safetensors"
    meta = {"base_sha256": "aa" * 32, "deck_id": "budapest-master-yi"}
    va.save_adapter(delta, specialist, **meta)
    restored = va.inject(copy.deepcopy(base), rank=8, seed=99)
    va.load_adapter(delta, restored, **meta)
    plain = copy.deepcopy(base)
    va.merge_into_plain(restored, plain)
    weights = tmp_path / "merged.inference.safetensors"
    hashes = {"card_ids_sha256": "bb" * 32, "embedding_sha256": "cc" * 32}
    save_v4_inference_safetensors(weights, plain, **hashes)
    exported = build_v4_model_from_safetensors(weights, table, **hashes)
    with torch.no_grad():
        expected = _score(specialist, b)
        for candidate in (restored, plain, exported):
            for a, z in zip(expected, _score(candidate, b), strict=True):
                assert torch.equal(a, z)


def test_b1_paired_measurement(tmp_path, monkeypatch):
    """只解析双臂命令与合成日志，验证稳态窗口、继承计数扣除及 GPU 门禁边界"""
    import sys

    from scripts.v7 import bench_v7_b1 as bench

    monkeypatch.syspath_prepend(str(ROOT / "ai/scripts/v4"))
    train = import_module("train_v4_stage2_rnad")
    for enabled in (False, True):
        cmd = bench._args("pack", "embedding", "parent.pt", 200)
        monkeypatch.setattr(
            sys, "argv", [*cmd[1:], "--out-dir", str(tmp_path), *(["--enable-transition"] if enabled else [])]
        )
        settings = train.parse_args()
        assert settings.enable_transition is enabled and settings.profile_timing
        assert (settings.num_envs, settings.learner_chunk_steps, settings.unroll_steps) == (512, 1, 16)
        assert settings.reset_league and not settings.async_dual_stream

    rows, profiles = [], []
    for i in range(1, bench._STEPS + 1):
        rows.append(
            dict(
                phase="rnad",
                update=50 + i,
                world_size=1,
                async_dual_stream=False,
                samples_per_sec=819.2 if bench._WARM < i < bench._STEPS else 1,
                completed_games=1000 + 50 * i,
                error_games=3,
                cap_games=4,
            )
        )
        profiles.append(
            dict(
                update=50 + i,
                update_ms=10000,
                learner_decoder_ms=1500,
                rollout_rust=2300,
                peak_vram_mib=8192,
            )
        )
    for name, data in (("metrics", rows), ("profile-timing", profiles)):
        (tmp_path / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf8")
    off = bench._report(tmp_path, 50, {"error_games": 3, "cap_games": 4})
    assert off["games_per_gpuh"] == 18000 and off["learner_decoder_pct"] == 15
    on = dict(off, games_per_gpuh=13500)
    result = bench._compare(off, on)
    assert result["passed"] and not result["evaluate_d2"]
    assert not bench._compare(off, dict(on, error_games=1))["passed"]
    assert not bench._compare(off, dict(on, cap_games=1))["passed"]
    result = bench._compare(off, dict(on, games_per_gpuh=13499, learner_decoder_pct=15.1))
    assert not result["passed"] and result["evaluate_d2"]


def test_frozen_opponent_skips_transition_with_exact_parity(ext, pack_path, decks_dir, tmp_path, monkeypatch):
    """验证旧冻结对手与零重排快照可跳过 BFS，且与开启 BFS 采样逐位一致"""
    from tcg_ai.v4.training.stage2_runner import CompiledSnapshotCache

    monkeypatch.syspath_prepend(str(ROOT / "ai/scripts/v4"))
    train = import_module("train_v4_stage2_rnad")
    torch.manual_seed(777)
    env = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True, enable_transition=True)
    env.reset([(14, 31, seed) for seed in (1, 2)], first_seat=0)
    for wire in CASES["yi"]["history"]:
        assert env.step([(0, wire), (1, wire)]) == [None, None]

    with_t = env.observe_and_legal_batch([0, 1], limit=4096)
    without_t = env.observe_and_legal_batch([0, 1], limit=4096, compute_transition=False)
    assert "transition_feat" in with_t and "transition_feat" not in without_t
    assert "trans_valid" in with_t and "trans_valid" not in without_t
    np.testing.assert_array_equal(with_t["sequences"]["symbols"], without_t["sequences"]["symbols"])
    np.testing.assert_array_equal(with_t["frame_offsets"], without_t["frame_offsets"])

    table = torch.randn(len(env.card_ids) + 2, 16)
    cfg0 = V4ModelConfig.tiny(transition_dim=0, d_model=32, d_ff=64, nhead=4, encoder_layers=1, decoder_layers=1)
    cfg28 = V4ModelConfig.tiny(transition_dim=28, d_model=32, d_ff=64, nhead=4, encoder_layers=1, decoder_layers=1)
    model_zero = V4Model(cfg28, table).eval()
    assert not train._model_has_active_reranker(model_zero)

    def run_opp(compute_transition):
        gen = torch.Generator().manual_seed(1234)
        choices, errs = train._select_group_actions(
            env,
            model_zero,
            [0, 1],
            is_learner_group=False,
            temperature=1.0,
            epsilon_chain=0.0,
            limit=4096,
            beam_width=4,
            device=torch.device("cpu"),
            use_bf16=False,
            diagnostics=ChainDiagnostics(),
            torch_rng=gen,
            compute_transition=compute_transition,
        )
        assert not errs
        return choices

    c_on = run_opp(True)
    c_off = run_opp(False)
    for slot in (0, 1):
        rec_on, lp_on, vp_on, crit_on = c_on[slot]
        rec_off, lp_off, vp_off, crit_off = c_off[slot]
        assert rec_on.transition_feat is None and rec_on.path_lengths is None and not rec_on.trans_valid
        assert rec_off.transition_feat is None and rec_off.path_lengths is None and not rec_off.trans_valid
        np.testing.assert_array_equal(rec_on.path_symbols, rec_off.path_symbols)
        assert lp_on == lp_off and vp_on == vp_off and crit_on == crit_off

    hashes = {"card_ids_sha256": "aa" * 32, "embedding_sha256": "bb" * 32}
    legacy_path = tmp_path / "legacy.safetensors"
    zero_path = tmp_path / "zero.safetensors"
    active_path = tmp_path / "active.safetensors"
    save_v4_inference_safetensors(legacy_path, V4Model(cfg0, table).eval(), **hashes)
    save_v4_inference_safetensors(zero_path, model_zero, **hashes)
    model_active = copy.deepcopy(model_zero)
    with torch.no_grad():
        model_active.decoder.reranker.out.weight.fill_(0.1)
    assert train._model_has_active_reranker(model_active)
    save_v4_inference_safetensors(active_path, model_active, **hashes)

    cache = CompiledSnapshotCache(cfg28, table, torch.device("cpu"), metadata=hashes)
    assert not cache.snapshot_uses_reranker("legacy", legacy_path)
    assert not cache.snapshot_uses_reranker("zero", zero_path)
    assert cache.snapshot_uses_reranker("active", active_path)
