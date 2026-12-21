"""历史 feat4.1 模型离线隐私、零漂移、专精和评测门禁。"""

from __future__ import annotations

import copy
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tcg_ai.contracts import compute_card_ids_sha256, compute_file_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.v4.checkpoint import (
    build_v4_model_from_safetensors,
    save_v4_inference_safetensors,
    warm_start_with_new_modules,
)
from tcg_ai.v4.diagnostics.chain_frames import action_names, split_paths
from tcg_ai.v4.training import v6_adapter as va
from tcg_ai.v4.training.runtime import ROOT, bridge

CASES = json.loads((Path(__file__).parent / "fixtures/v7_transitions.json").read_text(encoding="utf-8"))
DEFAULT_SIDECAR = ROOT / "target/v7-1a/riftbound_v136_tournament-validation.synergy.bin"
NOW_BIT = 1 << 10


def _sidecar_path() -> Path:
    path = Path(os.getenv("TCG_V7_SIDECAR", DEFAULT_SIDECAR))
    assert path.is_file(), f"missing V6 synergy sidecar: {path}"
    return path


def _observe_synergy_batch(pool: Any, slots: list[int] | tuple[int, ...] = (0,), limit: int = 4096) -> dict[str, Any]:
    batch = pool.observe_and_legal_batch(list(slots), limit=limit)
    assert not batch["errors"], batch["errors"]
    obs = batch["observation"]
    assert "syn_bitmask_u16" in obs and "syn_entity_scalars" in obs
    syn_bits = obs["syn_bitmask_u16"]
    syn_sc = obs["syn_entity_scalars"]
    assert syn_bits.dtype == np.uint16 and syn_bits.shape == obs["rel_bitmask_u16"].shape
    assert syn_sc.dtype == np.float32 and syn_sc.shape == (len(obs["token_header"]), 5)
    assert np.isfinite(syn_sc).all()
    assert np.all(syn_sc >= 0.0)
    return batch


def _play_verb_prefix(pool: Any, verb_prefix: str) -> None:
    batch = pool.observe_and_legal_batch([0], limit=4096)
    assert not batch["errors"]
    names = action_names(batch["observation"], batch["sequences"], pool.card_ids)
    idx = next(i for i, name in enumerate(names) if name.startswith(verb_prefix))
    assert pool.step([(0, split_paths(batch["sequences"])[idx].tolist())]) == [None]


def _split_frame_synergy(obs: dict[str, np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    frames = obs["frames"]
    bit_slices: list[np.ndarray] = []
    scalar_slices: list[np.ndarray] = []
    bit_cursor = 0
    for row in frames:
        tok_start = int(row[3])
        tok_len = int(row[4])
        sq = tok_len * tok_len
        bit_slices.append(obs["syn_bitmask_u16"][bit_cursor : bit_cursor + sq])
        scalar_slices.append(obs["syn_entity_scalars"][tok_start : tok_start + tok_len])
        bit_cursor += sq
    assert bit_cursor == len(obs["syn_bitmask_u16"])
    return bit_slices, scalar_slices


def _score_model(
    net: V4Model,
    batch: dict[str, Any],
    *,
    bf16_autocast: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    world_in = adapt_batch(batch["observation"], config=net.config)
    kwargs = {k: batch[k] for k in ("transition_feat", "trans_valid")} if net.config.transition_dim else {}
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=bf16_autocast):
        world = net.encode(world_in)
        args = (world, batch["sequences"], batch["frame_offsets"], batch["masks"])
        logp = net.decoder.score_log_probs(*args, **kwargs)
        joint = net.score_actions(world_in, *args[1:], **kwargs).log_pi
    return logp, joint, world.v_pub_logit


def _run_cpu_gate(monkeypatch, gate, *args):
    # CUDA 一旦初始化就不能再通过环境变量可靠地屏蔽。只在新进程执行纯 CPU 门禁。
    with monkeypatch.context() as env:
        env.setenv("CUDA_VISIBLE_DEVICES", "-1")
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
            executor.submit(gate, *args).result()


def test_f0_hidden_world_permutations_and_closed_deck_swap(pack_path, decks_dir, tmp_path, monkeypatch):
    """在独立 CPU 进程核对 17 个暗区世界及闭表换牌的特征和模型输出逐位一致"""
    _run_cpu_gate(monkeypatch, _check_f0, pack_path, decks_dir, tmp_path)


@torch.no_grad()
def _check_f0(pack_path, decks_dir, tmp_path):
    ext = bridge(training=True)
    assert not torch.cuda.is_available()
    sidecar = _sidecar_path()

    # 1) 17 个暗区世界（同时改变手牌、暗置盖牌、己方与对手牌库顺序）。
    for name in ("budapest-master-yi", "manila-riven"):
        source = Path(decks_dir) / f"{name}.json"
        raw = source.read_text(encoding="utf-8").replace("riftbound:first-mate", "riftbound:block")
        (tmp_path / source.name).write_text(raw, encoding="utf-8")

    pool = ext.Feat4EnvPool(
        pack_path,
        str(tmp_path),
        17,
        known_to_viewer=True,
        enable_privileged=True,
        enable_synergy=True,
        synergy_sidecar=str(sidecar),
        enable_transition=True,
    )
    pool.reset_slots([(0, 0, 1, 1)], first_seat=0)
    for wire in CASES["yi"]["history"]:
        assert pool.step([(0, wire)]) == [None]
    _play_verb_prefix(pool, "HideOrSet")
    _play_verb_prefix(pool, "EndTurn")
    pool.diagnostic_worlds(0, list(range(16)))
    slots = list(range(17))
    priv = pool.observe_privileged_for_slots(slots, 50)
    worlds = np.split(priv["cards"], priv["offsets"][1:-1].astype(int))
    for kind, own in ((0, 0), (1, 0), (2, 0), (2, 1)):
        variants = {w[(w[:, 1] == kind) & (w[:, 2] == own), 0].tobytes() for w in worlds}
        assert len(variants) > 1, f"expected distinct hidden variants for {(kind, own)}"

    batch_17 = _observe_synergy_batch(pool, slots)
    bit_17, sc_17 = _split_frame_synergy(batch_17["observation"])
    assert int(np.count_nonzero(bit_17[0])) > 0
    assert float(np.abs(sc_17[0]).max()) > 0.0
    for idx in range(1, 17):
        assert int(np.max(np.abs(bit_17[idx].astype(np.int32) - bit_17[0].astype(np.int32)))) == 0
        assert float(np.max(np.abs(sc_17[idx] - sc_17[0]))) == 0.0

    # 使用非零 syn_bias 与 syn_film（外加 trans28.v1）逐世界独立前向确认输出逐位零差异。
    torch.manual_seed(20261218)
    cfg_ab = V4ModelConfig.tiny(
        num_syn_bits=16,
        syn_entity_scalars=5,
        transition_dim=28,
        d_model=64,
        nhead=4,
        d_ff=128,
        encoder_layers=2,
        decoder_layers=1,
    )
    table = torch.randn(len(pool.card_ids) + 2, 32)
    active_model = V4Model(cfg_ab, table).eval()
    for layer in active_model.encoder.layers:
        torch.nn.init.normal_(layer.syn_bias.weight, std=0.15)
    torch.nn.init.normal_(active_model.encoder.tokens.syn_film.weight, std=0.15)
    torch.nn.init.normal_(active_model.decoder.reranker.out.weight, std=0.15)

    single_0 = _observe_synergy_batch(pool, [0])
    base_lp, base_joint, base_vp = _score_model(active_model, single_0)
    for idx in range(1, 17):
        single_i = _observe_synergy_batch(pool, [idx])
        cur_lp, cur_joint, cur_vp = _score_model(active_model, single_i)
        assert float((cur_lp - base_lp).abs().max().item()) == 0.0
        assert float((cur_joint - base_joint).abs().max().item()) == 0.0
        assert float((cur_vp - base_vp).abs().max().item()) == 0.0
        assert torch.equal(cur_lp, base_lp) and torch.equal(cur_vp, base_vp)

    # 2) 闭表模式（known_to_viewer=False）更换对手未公开主牌表：exposure 及全部输出逐位 0 差，开表下严格可区分。
    closed_dir = tmp_path / "closed_swap"
    closed_dir.mkdir()
    base_deck = json.loads((Path(decks_dir) / "budapest-04.json").read_text(encoding="utf-8"))
    alt_deck = copy.deepcopy(base_deck)
    alt_deck["deck_id"] = "budapest-04-closed-alt"
    # 将主牌表中的 2 张河蟹替换为同构筑已有的魅惑解场法术（保持传奇色组与 40 张上限合法）。
    for entry in alt_deck["deck"]["sections"]["main"]:
        entry["count"] += {"riftbound:scuttle-crab": -2, "riftbound:charm": 2}.get(entry["card_id"], 0)
    assert alt_deck["deck"] != base_deck["deck"]
    for rec in (base_deck, alt_deck):
        (closed_dir / f"{rec['deck_id']}.json").write_text(json.dumps(rec), encoding="utf-8")

    closed_pool = ext.Feat4EnvPool(
        pack_path,
        str(closed_dir),
        2,
        known_to_viewer=False,
        enable_synergy=True,
        synergy_sidecar=str(sidecar),
        enable_transition=True,
    )
    closed_pool.reset([(0, 0, 311), (0, 1, 311)], first_seat=0)
    for _ in range(2):
        closed_pool.step([(i, closed_pool.encode(i, "set", [])) for i in range(2)])
    b_closed = _observe_synergy_batch(closed_pool, [0, 1])
    assert b_closed["observation"]["opp_pool"].size == 0
    c_bits, c_sc = _split_frame_synergy(b_closed["observation"])
    assert int(np.max(np.abs(c_bits[1].astype(np.int32) - c_bits[0].astype(np.int32)))) == 0
    assert float(np.max(np.abs(c_sc[1] - c_sc[0]))) == 0.0

    lp_c0, joint_c0, vp_c0 = _score_model(active_model, _observe_synergy_batch(closed_pool, [0]))
    lp_c1, joint_c1, vp_c1 = _score_model(active_model, _observe_synergy_batch(closed_pool, [1]))
    assert float((lp_c1 - lp_c0).abs().max().item()) == 0.0
    assert float((joint_c1 - joint_c0).abs().max().item()) == 0.0
    assert float((vp_c1 - vp_c0).abs().max().item()) == 0.0
    assert torch.equal(lp_c1, lp_c0) and torch.equal(vp_c1, vp_c0)

    # 对照：开表模式（known_to_viewer=True）下同一对手换表使 exposure（第 2 列）出现正差异。
    open_pool = ext.Feat4EnvPool(
        pack_path,
        str(closed_dir),
        2,
        known_to_viewer=True,
        enable_synergy=True,
        synergy_sidecar=str(sidecar),
    )
    open_pool.reset([(0, 0, 311), (0, 1, 311)], first_seat=0)
    for _ in range(2):
        open_pool.step([(i, open_pool.encode(i, "set", [])) for i in range(2)])
    b_open = _observe_synergy_batch(open_pool, [0, 1])
    assert b_open["observation"]["opp_pool"].size > 0
    _, o_sc = _split_frame_synergy(b_open["observation"])
    assert float(np.max(np.abs(o_sc[1][:, 2] - o_sc[0][:, 2]))) > 0.0


@torch.no_grad()
def test_f1_armb_zero_drift_single_a_and_stacked_ab(ext, pack_path, decks_dir, packed_world, tmp_path):
    """F1 零漂移热启动：armB_15gpuh 升级单 A 与 A+B 叠加态在 36 套开局/主阶段（FP32/BF16）及跨页帧上逐位 0 差"""
    lock = json.loads((ROOT / "ai/configs/v7_stage0_lock.json").read_text(encoding="utf-8"))
    armb_path = Path(os.getenv("TCG_V7_ARMB", ROOT / lock["armB_15gpuh"]["path"]))
    emb_path = Path(os.getenv("TCG_EMB_PATH", ROOT / lock["embeddings"]["path"]))
    sidecar = _sidecar_path()
    for path, key in ((armb_path, "armB_15gpuh"), (emb_path, "embeddings"), (Path(pack_path), "main_pack")):
        assert compute_file_sha256(path) == lock[key]["sha256"]

    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        36,
        known_to_viewer=True,
        enable_synergy=True,
        synergy_sidecar=str(sidecar),
        enable_transition=True,
    )
    assert len(pool.deck_ids) == 36
    table = load_aligned_card_features(pool.card_ids, emb_path, struct_features=pool.card_struct_features())
    hashes = {
        "card_ids_sha256": compute_card_ids_sha256(pool.card_ids),
        "embedding_sha256": table.embedding_sha256,
    }

    slots = list(range(36))
    pool.reset([(i, (i + 1) % 36, 99000 + i) for i in slots], first_seat=0)
    opening = _observe_synergy_batch(pool, slots)
    assert len(opening["model_slots"]) == 36
    for _ in range(2):
        pool.step([(i, pool.encode(i, "set", [])) for i in slots])
    active = _observe_synergy_batch(pool, slots)
    assert len(active["model_slots"]) == 36 and active["trans_valid"].any()
    assert int(np.count_nonzero(active["observation"]["syn_bitmask_u16"])) > 0
    assert float(np.max(active["observation"]["syn_entity_scalars"])) > 0.0

    def assert_bitwise_parity(old_net: V4Model, new_net: V4Model) -> None:
        for batch in (opening, active):
            for bf16 in (False, True):
                for a, z in zip(
                    _score_model(old_net, batch, bf16_autocast=bf16),
                    _score_model(new_net, batch, bf16_autocast=bf16),
                    strict=True,
                ):
                    assert float((a - z).abs().max().item()) == 0.0
                    assert torch.equal(a.contiguous().view(torch.uint8), z.contiguous().view(torch.uint8))

    # 1) 单开轨 A：armB_15gpuh (feat4) -> feat4 + feat4.1
    cfg_a = V4ModelConfig.tiny(num_syn_bits=16, syn_entity_scalars=5)
    child_a = warm_start_with_new_modules(armb_path, cfg_a, table, strict_zero_parity_fn=assert_bitwise_parity)
    syn_bias_scalars = sum(layer.syn_bias.weight.numel() for layer in child_a.encoder.layers)
    assert syn_bias_scalars == 4 * 16 * 8 == 512
    assert all(
        layer.syn_bias.bias is None and layer.syn_bias.weight.count_nonzero() == 0 for layer in child_a.encoder.layers
    )
    assert child_a.encoder.tokens.syn_film.bias is None
    assert child_a.encoder.tokens.syn_film.weight.shape == (2 * cfg_a.d_model, 5)
    assert child_a.encoder.tokens.syn_film.weight.count_nonzero() == 0

    # 2) A+B 叠加态：构造非零重排头的 feat4 + trans28.v1 母网 -> 升级至 feat4 + feat4.1 + trans28.v1
    cfg_b = V4ModelConfig.tiny(transition_dim=28)
    parent_b = warm_start_with_new_modules(armb_path, cfg_b, table)
    torch.manual_seed(301)
    torch.nn.init.normal_(parent_b.decoder.reranker.out.weight, std=0.08)
    parent_b_path = tmp_path / "parent_b_trans28.inference.safetensors"
    save_v4_inference_safetensors(parent_b_path, parent_b, card_ids=list(pool.card_ids), **hashes)

    cfg_ab = V4ModelConfig.tiny(num_syn_bits=16, syn_entity_scalars=5, transition_dim=28)
    child_ab = warm_start_with_new_modules(parent_b_path, cfg_ab, table, strict_zero_parity_fn=assert_bitwise_parity)
    assert torch.equal(child_ab.decoder.reranker.out.weight, parent_b.decoder.reranker.out.weight)
    assert all(layer.syn_bias.weight.count_nonzero() == 0 for layer in child_ab.encoder.layers)
    assert child_ab.encoder.tokens.syn_film.weight.count_nonzero() == 0

    # 3) 超 256 节点跨页帧零漂移验证（含跨页非零 syn_bitmask_u16 边）。
    overflow_obs = packed_world(n=272)
    rng = np.random.default_rng(20261218)
    syn_mat = rng.integers(0, 1 << 16, size=(272, 272), dtype=np.uint16)
    np.fill_diagonal(syn_mat, 0)
    syn_mat[:3, :] = 0
    syn_mat[:, :3] = 0
    # 强制跨页双向有向边同时落在 rel_bitmask_u16 与 syn_bitmask_u16 上以覆盖 _GraphLayer.cross_page。
    rel_mat = overflow_obs["rel_bitmask_u16"].reshape(272, 272).copy()
    rel_mat[10, 265] = 3
    rel_mat[265, 10] = 5
    syn_mat[10, 265] = 0b101_0000_0001
    syn_mat[265, 10] = 0b010_0000_0100
    overflow_obs["rel_bitmask_u16"] = rel_mat.reshape(-1)
    overflow_obs["syn_bitmask_u16"] = syn_mat.reshape(-1)
    overflow_obs["syn_entity_scalars"] = rng.uniform(0.0, 2.0, size=(272, 5)).astype(np.float32)
    overflow_obs["syn_entity_scalars"][:3] = 0.0

    armb_plain = build_v4_model_from_safetensors(armb_path, table, **hashes)
    w_plain = adapt_batch(overflow_obs, config=armb_plain.config)
    w_syn = adapt_batch(overflow_obs, config=child_a.config)
    assert len(w_syn.cross_relations) > 0 and w_syn.cross_syn_relations is not None
    assert len(w_syn.cross_syn_relations) == len(w_syn.cross_relations)
    enc_plain = armb_plain.encode(w_plain)
    enc_syn = child_a.encode(w_syn)
    assert torch.equal(enc_plain.h, enc_syn.h)
    assert torch.equal(enc_plain.v_pub_logit, enc_syn.v_pub_logit)


@pytest.mark.parametrize("with_transition", [False, True])
def test_v6_adapter_specialist_roundtrip_a_and_ab(ext, pack_path, decks_dir, tmp_path, with_transition):
    """v6_adapter 专精闭环：单 A 与 A+B 下 LoRA + syn_bias + syn_film 联合训练、增量存取与原位合并逐位一致"""
    sidecar = _sidecar_path()
    torch.manual_seed(883 + int(with_transition))
    env = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        1,
        known_to_viewer=True,
        enable_synergy=True,
        synergy_sidecar=str(sidecar),
        enable_transition=with_transition,
    )
    env.reset([tuple(CASES["yi"]["setup"])], first_seat=0)
    for wire in CASES["yi"]["history"]:
        env.step([(0, wire)])
    batch = _observe_synergy_batch(env, [0])

    table = torch.randn(len(env.card_ids) + 2, 16)
    cfg = V4ModelConfig.tiny(
        num_syn_bits=16,
        syn_entity_scalars=5,
        transition_dim=28 if with_transition else 0,
    )
    base = V4Model(cfg, table).eval()
    specialist = va.inject(copy.deepcopy(base), rank=8, seed=103)
    opt = torch.optim.AdamW(va.trainable_parameters(specialist), lr=1e-3)

    assert specialist.encoder.tokens.syn_film.weight.requires_grad
    assert all(layer.syn_bias.weight.requires_grad for layer in specialist.encoder.layers)
    if with_transition:
        assert all(p.requires_grad for p in specialist.decoder.reranker.parameters())

    score_kwargs = (
        {"transition_feat": batch["transition_feat"], "trans_valid": batch["trans_valid"]} if with_transition else {}
    )
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        world = specialist.encode(adapt_batch(batch["observation"], config=specialist.config))
        scores = specialist.decoder.score_sequences(
            world,
            batch["sequences"],
            batch["frame_offsets"],
            batch["masks"],
            **score_kwargs,
        )
        loss = -scores.log_pi[1] + 0.1 * world.v_pub_logit.square().sum()
        loss.backward()
        va.assert_isolated(specialist, opt)
        opt.step()

    move = va.adapter_movement_metrics(specialist, base.state_dict())
    assert move["encoder_rel_fro_pct"] > 0.0 and move["public_rel_fro_pct"] > 0.0
    ad_state = va.adapter_state_dict(specialist)
    syn_keys = [f"encoder.layers.{i}.syn_bias.weight" for i in range(4)] + ["encoder.tokens.syn_film.weight"]
    assert all(k in ad_state and ad_state[k].count_nonzero() > 0 for k in syn_keys)

    delta_path = tmp_path / "adapter_delta.safetensors"
    meta = {"base_sha256": "aa" * 32, "deck_id": "budapest-master-yi"}
    va.save_adapter(delta_path, specialist, **meta)

    restored = va.inject(copy.deepcopy(base), rank=8, seed=99)
    va.load_adapter(delta_path, restored, **meta)
    plain = copy.deepcopy(base)
    va.merge_into_plain(restored, plain)
    weights_path = tmp_path / "merged.inference.safetensors"
    hashes = {"card_ids_sha256": "bb" * 32, "embedding_sha256": "cc" * 32}
    save_v4_inference_safetensors(weights_path, plain, **hashes)
    exported = build_v4_model_from_safetensors(weights_path, table, **hashes)

    with torch.no_grad():
        expected = _score_model(specialist, batch)
        for candidate in (restored, plain, exported):
            for a, z in zip(expected, _score_model(candidate, batch), strict=True):
                assert torch.equal(a, z)


def test_bridge_synergy_switch_and_permutation(ext, pack_path, decks_dir):
    """验证离线评测可控制协同通道，排列种子只改变协同边"""
    sidecar = _sidecar_path()

    env = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        2,
        known_to_viewer=True,
        enable_synergy=True,
        synergy_sidecar=str(sidecar),
    )
    env.reset([(14, 31, 1), (14, 31, 2)], first_seat=0)
    for wire in CASES["yi"]["history"]:
        assert env.step([(0, wire), (1, wire)]) == [None, None]

    with_syn = env.observe_and_legal_batch([0, 1], limit=4096)
    without_syn = env.observe_and_legal_batch([0, 1], limit=4096, compute_synergy=False)
    assert "syn_bitmask_u16" in with_syn["observation"]
    assert "syn_bitmask_u16" not in without_syn["observation"]
    assert "syn_entity_scalars" not in without_syn["observation"]
    np.testing.assert_array_equal(with_syn["sequences"]["symbols"], without_syn["sequences"]["symbols"])

    # E3 synergy_permute_seed：同种逐位一致，异种与原版协同边显著不同但原生观测与合法动作逐位不变。
    def _perm_batch(seed_val: int | None):
        kw: dict[str, Any] = {"enable_synergy": True, "synergy_sidecar": str(sidecar)}
        if seed_val is not None:
            kw["synergy_permute_seed"] = seed_val
        p = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, **kw)
        p.reset([tuple(CASES["yi"]["setup"])], first_seat=0)
        for wire in CASES["yi"]["history"]:
            p.step([(0, wire)])
        return _observe_synergy_batch(p, [0])

    b_real = _perm_batch(None)
    b_p1 = _perm_batch(20261218)
    b_p1_dup = _perm_batch(20261218)
    b_p2 = _perm_batch(20261219)
    np.testing.assert_array_equal(b_p1["observation"]["syn_bitmask_u16"], b_p1_dup["observation"]["syn_bitmask_u16"])
    np.testing.assert_array_equal(
        b_p1["observation"]["syn_entity_scalars"], b_p1_dup["observation"]["syn_entity_scalars"]
    )
    np.testing.assert_array_equal(b_real["observation"]["rel_bitmask_u16"], b_p1["observation"]["rel_bitmask_u16"])
    np.testing.assert_array_equal(b_real["sequences"]["symbols"], b_p1["sequences"]["symbols"])
    assert not np.array_equal(b_real["observation"]["syn_bitmask_u16"], b_p1["observation"]["syn_bitmask_u16"])
    assert not np.array_equal(b_p1["observation"]["syn_bitmask_u16"], b_p2["observation"]["syn_bitmask_u16"])


def test_eval_v6_e5_gate_supports_a_and_ab(ext, pack_path, decks_dir, monkeypatch):
    """验证 eval_v6_e5_gate 与 eval_v45_holdout 原生支持非零权重的 feat4.1 及 feat4.1 + trans28.v1 模型"""
    monkeypatch.syspath_prepend(str(ROOT / "ai/scripts/v4"))
    e5_mod = import_module("eval_v6_e5_gate")
    holdout_mod = import_module("eval_v45_holdout")
    sidecar = _sidecar_path()

    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        1,
        known_to_viewer=True,
        enable_synergy=True,
        synergy_sidecar=str(sidecar),
    )
    torch.manual_seed(605)
    table = load_aligned_card_features(
        pool.card_ids,
        struct_features=pool.card_struct_features(),
        fallback_emb_dim=1024,
    )
    cfg_ab = V4ModelConfig.tiny(
        num_syn_bits=16,
        syn_entity_scalars=5,
        transition_dim=28,
        d_model=64,
        nhead=4,
        d_ff=128,
        encoder_layers=1,
        decoder_layers=1,
    )
    model = V4Model(cfg_ab, table).eval()
    with torch.no_grad():
        for layer in model.encoder.layers:
            torch.nn.init.normal_(layer.syn_bias.weight, std=0.1)
        torch.nn.init.normal_(model.encoder.tokens.syn_film.weight, std=0.1)
        torch.nn.init.normal_(model.decoder.reranker.out.weight, std=0.1)

    leakage = e5_mod.check_hidden_zone_zero_leakage(
        ext,
        Path(pack_path),
        Path(decks_dir),
        model,
        torch.device("cpu"),
        synergy_sidecar=sidecar,
    )
    assert leakage["passed"] and leakage["checked_forks"] >= 3

    holdout_dir = ROOT / "target/v45-step2-review"
    if (holdout_dir / "holdout_flips.json").is_file():
        res = holdout_mod.evaluate_holdout(model, holdout_dir, torch.device("cpu"), synergy_pool=pool)
        assert res["summary"]["total_certified_pairs"] >= 40


def test_cpu_interleaved_4_mode_benchmark_smoke(pack_path, decks_dir, monkeypatch):
    """验证 4 模式（off / A_only / B_only / A_plus_B）交错吞吐测绘脚本锁步一致性与占比折算逻辑"""
    _run_cpu_gate(monkeypatch, _check_interleaved_benchmark, pack_path, decks_dir)


def _check_interleaved_benchmark(pack_path, decks_dir):
    from scripts.v7 import bench_v7_3a_cpu as bench

    report = bench.run_interleaved_benchmark(
        Path(pack_path),
        Path(decks_dir),
        _sidecar_path(),
        slots_count=8,
        warmup=1,
        repeats=2,
        mainline_dll=None,
    )
    assert set(report["modes"]) == {"off", "A_only", "B_only", "A_plus_B"}
    assert report["workload"]["model_frames"] > 0
    assert report["synergy_density"]["nonzero_cells"] > 0
    est_ok = bench._estimate_rust_share_delta_pp(1.0, 12)
    assert est_ok["gate_passed"] and est_ok["vs_off_rust_share_delta_pp"] < 5.0
    est_fail = bench._estimate_rust_share_delta_pp(80.0, 12)
    assert not est_fail["gate_passed"]


def generate_f0_f1_report(out_path: Path) -> dict[str, Any]:
    """运行历史协同模型 F0 隐私与 F1 零漂移门禁并记录数值摘要

    Args:
        out_path: 输出 `f0_f1_report.json` 路径。

    Returns:
        已落盘的完整验收报告字典。
    """
    ext = bridge(training=True)
    lock = json.loads((ROOT / "ai/configs/v7_stage0_lock.json").read_text(encoding="utf-8"))
    pack_path = ROOT / lock["main_pack"]["path"]
    emb_path = ROOT / lock["embeddings"]["path"]
    armb_path = ROOT / lock["armB_15gpuh"]["path"]
    decks_dir = ROOT / "decks/reference/tournament"
    sidecar = _sidecar_path()

    # 1) F0 17-world & closed-deck swap exact metrics
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v7-3a-f0-") as tmp_str:
        tmp = Path(tmp_str)
        for name in ("budapest-master-yi", "manila-riven"):
            src = decks_dir / f"{name}.json"
            (tmp / src.name).write_text(
                src.read_text(encoding="utf-8").replace("riftbound:first-mate", "riftbound:block"),
                encoding="utf-8",
            )
        pool17 = ext.Feat4EnvPool(
            str(pack_path),
            str(tmp),
            17,
            known_to_viewer=True,
            enable_privileged=True,
            enable_synergy=True,
            synergy_sidecar=str(sidecar),
            enable_transition=True,
        )
        pool17.reset_slots([(0, 0, 1, 1)], first_seat=0)
        for wire in CASES["yi"]["history"]:
            pool17.step([(0, wire)])
        _play_verb_prefix(pool17, "HideOrSet")
        _play_verb_prefix(pool17, "EndTurn")
        pool17.diagnostic_worlds(0, list(range(16)))
        b17 = _observe_synergy_batch(pool17, list(range(17)))
        bits17, sc17 = _split_frame_synergy(b17["observation"])

        table = load_aligned_card_features(pool17.card_ids, emb_path, struct_features=pool17.card_struct_features())
        hashes = {
            "card_ids_sha256": compute_card_ids_sha256(pool17.card_ids),
            "embedding_sha256": table.embedding_sha256,
        }
        torch.manual_seed(20261218)
        perturbed = warm_start_with_new_modules(
            armb_path,
            V4ModelConfig.tiny(num_syn_bits=16, syn_entity_scalars=5, transition_dim=28),
            table,
        )
        with torch.no_grad():
            for layer in perturbed.encoder.layers:
                torch.nn.init.normal_(layer.syn_bias.weight, std=0.15)
            torch.nn.init.normal_(perturbed.encoder.tokens.syn_film.weight, std=0.15)
            torch.nn.init.normal_(perturbed.decoder.reranker.out.weight, std=0.15)
            lp17_0, _, vp17_0 = _score_model(perturbed, _observe_synergy_batch(pool17, [0]))
            lp17_list = []
            vp17_list = []
            for i in range(1, 17):
                lp_i, _, vp_i = _score_model(perturbed, _observe_synergy_batch(pool17, [i]))
                lp17_list.append(float((lp_i - lp17_0).abs().max().item()))
                vp17_list.append(float((vp_i - vp17_0).abs().max().item()))
        f0_17_bit_max_diff = max(
            int(np.max(np.abs(bits17[i].astype(np.int32) - bits17[0].astype(np.int32)))) for i in range(1, 17)
        )
        f0_17_scalar_max_diff = max(float(np.max(np.abs(sc17[i] - sc17[0]))) for i in range(1, 17))
        f0_17_logpi_max_diff = max(lp17_list)
        f0_17_vpub_max_diff = max(vp17_list)

        # Closed deck swap
        c_dir = tmp / "closed"
        c_dir.mkdir()
        base_d = json.loads((decks_dir / "budapest-04.json").read_text(encoding="utf-8"))
        alt_d = copy.deepcopy(base_d)
        alt_d["deck_id"] = "budapest-04-closed-alt"
        for entry in alt_d["deck"]["sections"]["main"]:
            entry["count"] += {"riftbound:scuttle-crab": -2, "riftbound:charm": 2}.get(entry["card_id"], 0)
        for rec in (base_d, alt_d):
            (c_dir / f"{rec['deck_id']}.json").write_text(json.dumps(rec), encoding="utf-8")

        cpool = ext.Feat4EnvPool(
            str(pack_path),
            str(c_dir),
            2,
            known_to_viewer=False,
            enable_synergy=True,
            synergy_sidecar=str(sidecar),
            enable_transition=True,
        )
        cpool.reset([(0, 0, 311), (0, 1, 311)], first_seat=0)
        for _ in range(2):
            cpool.step([(i, cpool.encode(i, "set", [])) for i in range(2)])
        bc = _observe_synergy_batch(cpool, [0, 1])
        cbits, csc = _split_frame_synergy(bc["observation"])
        with torch.no_grad():
            lpc0, _, vpc0 = _score_model(perturbed, _observe_synergy_batch(cpool, [0]))
            lpc1, _, vpc1 = _score_model(perturbed, _observe_synergy_batch(cpool, [1]))
        closed_bit_diff = int(np.max(np.abs(cbits[1].astype(np.int32) - cbits[0].astype(np.int32))))
        closed_exposure_diff = float(np.max(np.abs(csc[1][:, 2] - csc[0][:, 2])))
        closed_scalar_diff = float(np.max(np.abs(csc[1] - csc[0])))
        closed_logpi_diff = float((lpc1 - lpc0).abs().max().item())
        closed_vpub_diff = float((vpc1 - vpc0).abs().max().item())

        opool = ext.Feat4EnvPool(
            str(pack_path),
            str(c_dir),
            2,
            known_to_viewer=True,
            enable_synergy=True,
            synergy_sidecar=str(sidecar),
        )
        opool.reset([(0, 0, 311), (0, 1, 311)], first_seat=0)
        for _ in range(2):
            opool.step([(i, opool.encode(i, "set", [])) for i in range(2)])
        bo = _observe_synergy_batch(opool, [0, 1])
        _, osc = _split_frame_synergy(bo["observation"])
        open_exposure_diff = float(np.max(np.abs(osc[1][:, 2] - osc[0][:, 2])))

        # 2) F1 36-deck opening & active zero-drift (Single A & Stacked A+B)
        pool36 = ext.Feat4EnvPool(
            str(pack_path),
            str(decks_dir),
            36,
            known_to_viewer=True,
            enable_synergy=True,
            synergy_sidecar=str(sidecar),
            enable_transition=True,
        )
        slots36 = list(range(36))
        pool36.reset([(i, (i + 1) % 36, 99000 + i) for i in slots36], first_seat=0)
        b_open36 = _observe_synergy_batch(pool36, slots36)
        for _ in range(2):
            pool36.step([(i, pool36.encode(i, "set", [])) for i in slots36])
        b_act36 = _observe_synergy_batch(pool36, slots36)

        armb_base = build_v4_model_from_safetensors(armb_path, table, **hashes)
        child_a = warm_start_with_new_modules(
            armb_path,
            V4ModelConfig.tiny(num_syn_bits=16, syn_entity_scalars=5),
            table,
        )
        parent_b = warm_start_with_new_modules(armb_path, V4ModelConfig.tiny(transition_dim=28), table)
        with torch.no_grad():
            torch.manual_seed(301)
            torch.nn.init.normal_(parent_b.decoder.reranker.out.weight, std=0.08)
        pb_path = tmp / "parent_b.inference.safetensors"
        save_v4_inference_safetensors(pb_path, parent_b, card_ids=list(pool36.card_ids), **hashes)
        child_ab = warm_start_with_new_modules(
            pb_path,
            V4ModelConfig.tiny(num_syn_bits=16, syn_entity_scalars=5, transition_dim=28),
            table,
        )

        def _max_diffs(m_old: V4Model, m_new: V4Model, bf16: bool) -> dict[str, float]:
            lp_diffs = []
            vp_diffs = []
            for b in (b_open36, b_act36):
                lp0, j0, vp0 = _score_model(m_old, b, bf16_autocast=bf16)
                lp1, j1, vp1 = _score_model(m_new, b, bf16_autocast=bf16)
                lp_diffs.append(max(float((lp0 - lp1).abs().max().item()), float((j0 - j1).abs().max().item())))
                vp_diffs.append(float((vp0 - vp1).abs().max().item()))
            return {"log_pi_max_abs_diff": max(lp_diffs), "v_pub_logit_max_abs_diff": max(vp_diffs)}

        with torch.no_grad():
            f1_a_fp32 = _max_diffs(armb_base, child_a, False)
            f1_a_bf16 = _max_diffs(armb_base, child_a, True)
            f1_ab_fp32 = _max_diffs(parent_b, child_ab, False)
            f1_ab_bf16 = _max_diffs(parent_b, child_ab, True)

    report = {
        "schema": "v7-stage3a-f0-f1-gate/1",
        "cuda_available": torch.cuda.is_available(),
        "assets": {
            "main_pack_sha256": compute_file_sha256(pack_path),
            "embeddings_sha256": compute_file_sha256(emb_path),
            "armB_15gpuh_sha256": compute_file_sha256(armb_path),
            "synergy_sidecar_sha256": compute_file_sha256(sidecar),
            "bridge_dll": str(Path(ext.__file__).resolve()),
            "bridge_sha256": compute_file_sha256(Path(ext.__file__)),
        },
        "new_parameters": {
            "syn_bias_keys": [f"encoder.layers.{i}.syn_bias.weight" for i in range(4)],
            "syn_bias_total_scalars": 512,
            "syn_film_key": "encoder.tokens.syn_film.weight",
            "syn_film_total_scalars": 2 * child_a.config.d_model * 5,
            "total_new_scalars_tiny": 512 + 2 * child_a.config.d_model * 5,
            "deck_graph": False,
        },
        "f0_privacy_gate": {
            "worlds_tested": 17,
            "hidden_worlds_syn_bitmask_max_abs_diff": f0_17_bit_max_diff,
            "hidden_worlds_syn_scalars_max_abs_diff": f0_17_scalar_max_diff,
            "hidden_worlds_log_pi_max_abs_diff": f0_17_logpi_max_diff,
            "hidden_worlds_v_pub_logit_max_abs_diff": f0_17_vpub_max_diff,
            "closed_deck_swap_syn_bitmask_max_abs_diff": closed_bit_diff,
            "closed_deck_swap_exposure_max_abs_diff": closed_exposure_diff,
            "closed_deck_swap_syn_scalars_max_abs_diff": closed_scalar_diff,
            "closed_deck_swap_log_pi_max_abs_diff": closed_logpi_diff,
            "closed_deck_swap_v_pub_logit_max_abs_diff": closed_vpub_diff,
            "open_deck_swap_exposure_max_abs_diff_positive_control": round(open_exposure_diff, 6),
            "passed": (
                f0_17_bit_max_diff == 0
                and f0_17_scalar_max_diff == 0.0
                and f0_17_logpi_max_diff == 0.0
                and f0_17_vpub_max_diff == 0.0
                and closed_bit_diff == 0
                and closed_scalar_diff == 0.0
                and closed_logpi_diff == 0.0
                and closed_vpub_diff == 0.0
                and open_exposure_diff > 0.0
            ),
        },
        "f1_zero_drift_gate": {
            "opening_frames": 36,
            "opening_paths": int(b_open36["frame_offsets"][-1]),
            "active_main_frames": 36,
            "active_main_paths": int(b_act36["frame_offsets"][-1]),
            "single_a_fp32": f1_a_fp32,
            "single_a_bf16": f1_a_bf16,
            "stacked_ab_fp32": f1_ab_fp32,
            "stacked_ab_bf16": f1_ab_bf16,
            "passed": all(
                d["log_pi_max_abs_diff"] == 0.0 and d["v_pub_logit_max_abs_diff"] == 0.0
                for d in (f1_a_fp32, f1_a_bf16, f1_ab_fp32, f1_ab_bf16)
            ),
        },
    }
    report["all_passed"] = report["f0_privacy_gate"]["passed"] and report["f1_zero_drift_gate"]["passed"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "target/v7-3a/f0_f1_report.json")
    summary = generate_f0_f1_report(target)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not summary["all_passed"]:
        raise SystemExit(1)
