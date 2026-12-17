"""验证 Learner 单遍主网留图（keep_k_chunks）、V6 tiny LoRA 零漂移合并导出与 50/30/20 专精混合对手池"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from torch import nn

from tcg_ai.v4.batch import FEAT4_COLUMNS, adapt_batch
from tcg_ai.v4.checkpoint import (
    build_v4_model_from_safetensors,
    save_v4_inference_safetensors,
)
from tcg_ai.v4.config import V4ModelConfig
from tcg_ai.v4.model import V4Model
from tcg_ai.v4.privileged import PrivilegedCritic
from tcg_ai.v4.training import v6_adapter as va
from tcg_ai.v4.training import v6_pool as vp
from tcg_ai.v4.training.aux_heads import AllPassAuxHead
from tcg_ai.v4.training.reservoir import ValueSample
from tcg_ai.v4.training.stage2_runner import RolloutBatch, run_chunked_rnad_update, split_obs_to_frame_records

_BASE_META = {
    "base_sha256": "0fedd920a03890cae7782ccd92b3fb1bfc13e9e8f72db63dc2f6d8a81873e53a",
    "deck_id": "budapest-irelia",
}
_TABLE_META = {"card_ids_sha256": "cd" * 32, "embedding_sha256": "de" * 32}


def _tiny_model(**options) -> V4Model:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20261217)
        cfg = V4ModelConfig.tiny(card_id_dropout=0.0, **options)
        return V4Model(cfg, torch.zeros(32, 16)).eval()


def _synthetic_world_batch():
    unsigned = {"frames", "pages", "page_keys", "bucket_counts"}
    obs = {
        key: np.empty((0, len(cols)), dtype=np.uint64 if key in unsigned else np.int64)
        for key, cols in FEAT4_COLUMNS.items()
        if key != "symbols"
    }
    obs["abi"] = "feat4"
    obs["global"] = np.zeros((1, 19), dtype=np.int64)
    obs["global_player"] = np.zeros((2, 33), dtype=np.int64)
    obs["global_player"][:, :5] = [[1, 7, 8, 1, 1], [0, 4, 8, 4, 0]]
    obs["token_header"] = np.array(
        [
            [0, 6, 0, 0, -1],
            [1, 6, 0, 0, -1],
            [1, 6, 0, 0, -1],
            [11, 1, 1, 0, 3],
            [11, 1, 1, 1, 4],
            [10, 0, 0, 0, 5],
        ],
        dtype=np.int64,
    )
    obs["entity_dyn"] = np.zeros((6, 39), dtype=np.int64)
    obs["entity_dyn"][:, 38] = 1
    obs["rel_bitmask_u16"] = np.zeros(36, dtype=np.uint16)
    obs["page_keys"] = np.array([[0, 71, i, 1] for i in range(6)], dtype=np.uint64)
    obs["pages"] = np.array([[0, 0, 6, 64]], dtype=np.uint64)
    obs["bucket_counts"] = np.array([[64, 1]], dtype=np.uint64)
    obs["frames"] = np.array([[0, 71, 0, 0, 6, 6, 64, 0, 0, 1]], dtype=np.uint64)
    return adapt_batch(obs)


@torch.inference_mode()
def _infer_public(model: V4Model, *, bf16: bool = False):
    dev_type = next(model.parameters()).device.type
    with torch.amp.autocast(dev_type, enabled=bf16, dtype=torch.bfloat16):
        wb = _synthetic_world_batch()
        if dev_type != "cpu":
            wb = adapt_batch(
                {
                    "abi": "feat4",
                    **{
                        k: np.empty(
                            (0, len(cols)),
                            dtype=np.uint64 if k in {"frames", "pages", "page_keys", "bucket_counts"} else np.int64,
                        )
                        for k, cols in FEAT4_COLUMNS.items()
                        if k != "symbols"
                    },
                    "global": np.zeros((1, 19), dtype=np.int64),
                    "global_player": np.zeros((2, 33), dtype=np.int64),
                    "token_header": np.array(
                        [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1], [11, 1, 1, 0, 3]], dtype=np.int64
                    ),
                    "entity_dyn": np.zeros((4, 39), dtype=np.int64),
                    "rel_bitmask_u16": np.zeros(16, dtype=np.uint16),
                    "page_keys": np.array([[0, 71, i, 1] for i in range(4)], dtype=np.uint64),
                    "pages": np.array([[0, 0, 4, 64]], dtype=np.uint64),
                    "bucket_counts": np.array([[64, 1]], dtype=np.uint64),
                    "frames": np.array([[0, 71, 0, 0, 4, 4, 64, 0, 0, 1]], dtype=np.uint64),
                },
                device=next(model.parameters()).device,
                config=model.config,
            )
        w = model(wb)
        targets = torch.tensor([[5, 35, 0], [25, 35, 0]], device=w.h.device)
        frames = torch.tensor([0, 0], device=w.h.device)
        logits = model.decoder(w.h, w.valid, frames, targets)
        return w.h, w.v_pub_logit, logits


def _assert_bit_equal(lhs_seq, rhs_seq) -> None:
    for x, y in zip(lhs_seq, rhs_seq, strict=True):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert torch.equal(x.detach().contiguous().view(torch.uint8), y.detach().contiguous().view(torch.uint8))


@pytest.mark.parametrize("bf16", [False, True])
def test_tiny_lora_zero_drift_merge_into_plain_and_121_public_tensors(tmp_path: Path, bf16: bool) -> None:
    """验证 6.21M tiny 秩 8 LoRA 第 0 步逐位零误差、原位 merge_into_plain 与 121 张量标准推理导出"""
    base = _tiny_model()
    expected = _infer_public(base, bf16=bf16)
    model = copy.deepcopy(base)
    plain = copy.deepcopy(base)

    va.inject(model, rank=8, seed=13)
    # tiny 4 层编码器：底层 0, 1 保持普通 nn.Linear 冻结，上层 2, 3 + value_head + decoder 挂载 LoRA（共 27 层）。
    assert type(model.encoder.layers[0].qkv) is nn.Linear
    assert type(model.encoder.layers[1].qkv) is nn.Linear
    assert len(va.target_projection_names(base)) == 27
    assert len(va.trainable_parameters(model)) == 54

    _assert_bit_equal(_infer_public(model, bf16=bf16), expected)
    _assert_bit_equal(va.merged_state_dict(model).values(), base.state_dict().values())

    move0 = va.adapter_movement_metrics(model, base.state_dict())
    assert move0["public_rel_fro_pct"] == 0.0 and move0["bf16_changed_pct"] == 0.0

    # 执行两步真实梯度更新，验证主干完全冻结、lora_a/lora_b 均被更新，且 merge_into_plain 逐位等价于 merged_copy。
    opt = torch.optim.AdamW(va.trainable_parameters(model), lr=1e-3)
    for _ in range(2):
        wb = _synthetic_world_batch()
        w = model(wb)
        logits = model.decoder(w.h, w.valid, torch.tensor([0, 0]), torch.tensor([[5, 37, 0], [25, 39, 0]]))
        (w.v_pub_logit.sum() + logits.square().mean()).backward()
        va.assert_isolated(model, opt)
        opt.step()
        opt.zero_grad(set_to_none=True)

    for k, p in base.named_parameters():
        assert torch.equal(p, model.get_parameter(k))

    va.merge_into_plain(model, plain)
    merged = va.merged_copy(model)
    _assert_bit_equal(_infer_public(plain, bf16=bf16), _infer_public(model, bf16=bf16))
    _assert_bit_equal(_infer_public(merged, bf16=bf16), _infer_public(model, bf16=bf16))

    move2 = va.adapter_movement_metrics(model, base.state_dict())
    assert move2["public_rel_fro_pct"] > 0.0 and move2["decoder_rel_fro_pct"] > 0.0

    # 导出标准公开推理 safetensors：tiny 必须精确含 121 个公开张量且可被 build_v4_model_from_safetensors 自动异构加载。
    inf_path = tmp_path / "irelia_tiny.inference.safetensors"
    save_v4_inference_safetensors(inf_path, plain, **_TABLE_META)
    with safe_open(str(inf_path), framework="pt") as reader:
        keys = list(reader.keys())
        assert len(keys) == 121
        assert not any("lora" in k or "private" in k for k in keys)

    reloaded = build_v4_model_from_safetensors(inf_path, torch.zeros(32, 16), **_TABLE_META)
    assert reloaded.config.encoder_layers == 4 and reloaded.config.d_model == 256
    _assert_bit_equal(_infer_public(reloaded, bf16=bf16), _infer_public(model, bf16=bf16))

    # 校验独立 LoRA 旁路存取与特权 Critic 隔离。
    critic = va.inject(PrivilegedCritic(base.config), rank=8, seed=14)
    assert len(va.trainable_parameters(critic)) == 26
    ad_path = tmp_path / "public_lora.safetensors"
    va.save_adapter(ad_path, model, **_BASE_META)
    fresh = va.inject(_tiny_model(), rank=8, seed=99)
    va.load_adapter(ad_path, fresh, **_BASE_META)
    _assert_bit_equal(_infer_public(fresh, bf16=bf16), _infer_public(model, bf16=bf16))
    with pytest.raises(ValueError, match="metadata"):
        va.load_adapter(ad_path, critic, **_BASE_META)


@pytest.mark.parametrize("use_lora", [False, True])
@pytest.mark.parametrize("keep_k", [1, 2, -1])
def test_single_pass_keep_k_chunks_equivalence(packed_world, make_model, use_lora: bool, keep_k: int) -> None:
    """验证 keep_k_chunks (1 / 2 / 全保留) 相对原双遍 k=0 的损失、梯度、参数更新与 AdamW 状态一致性"""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    steps = []
    for t, lengths in enumerate(((29, 45), (18, 70), (65, 22), (31, 19))):
        row = []
        for b, length in enumerate(lengths):
            symbols = np.array([[2, 1 + b, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            legal = np.array([[2, 1, 0, 0], [2, 2, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            obs = packed_world(length, request=t * 2 + b, viewer=b)
            # 注入链响应窗口标记以覆盖 learner_chain_ess 计算。
            if t % 2 == 0:
                obs["global"][0, FEAT4_COLUMNS["global"].index("is_chain_window")] = 1
            row.extend(split_obs_to_frame_records(obs, [symbols], [(legal, np.array([2, 1], dtype=np.uint64))]))
        steps.append(row)

    no_priv = np.empty((0, 4), dtype=np.uint64)
    rollout = RolloutBatch(
        steps=steps,
        privileged=[[no_priv, no_priv] for _ in steps],
        behavior_logp=np.full((4, 2), -0.65, dtype=np.float32),
        rewards=np.array([[0, 0], [0, 0], [0, 1], [1, -1]], dtype=np.float32),
        done=np.array([[False, False], [False, False], [False, True], [True, True]]),
        actors=np.tile([0, 1], (4, 1)),
        policy_mask=np.array([[True, False], [False, True], [True, False], [True, True]]),
        valid_mask=np.ones((4, 2), dtype=bool),
        next_records=[None, None],
        next_privileged=[None, None],
        next_actors=np.zeros(2, dtype=np.int64),
        next_valid=np.zeros(2, dtype=bool),
    )
    val_sample = ValueSample(
        steps[0],
        np.array([1.0, 0.0], dtype=np.float32),
        np.zeros(2),
        np.full(2, 0.5),
        np.full(2, 0.5),
        np.ones(2, dtype=np.float32),
    )

    init_model = make_model(16, seed=71).to(device)
    init_critic = PrivilegedCritic(init_model.config).to(device)
    reg_net = copy.deepcopy(init_model).requires_grad_(False).eval()
    init_ap = AllPassAuxHead(init_model.config).to(device)
    if use_lora:
        va.inject(init_model, rank=8, seed=101)
        va.inject(init_critic, rank=8, seed=102)

    def _run_once(k_val: int):
        m = copy.deepcopy(init_model)
        c = copy.deepcopy(init_critic)
        ap = copy.deepcopy(init_ap)
        trainable = (
            va.trainable_parameters(m) + va.trainable_parameters(c) if use_lora else [*m.parameters(), *c.parameters()]
        )
        opt = torch.optim.AdamW(trainable, lr=5e-4)
        ap_opt = torch.optim.AdamW(ap.parameters(), lr=1e-4)
        metrics = run_chunked_rnad_update(
            m,
            reg_net,
            c,
            opt,
            rollout,
            device=device,
            chunk_steps=1,
            use_bf16=use_bf16,
            pub_value_mode="hybrid",
            pub_vtrace_weight=0.5,
            pub_value_weight=0.25,
            value_sample=val_sample,
            entropy_coef=0.005,
            z_weight=1e-3,
            logit_l2_weight=1e-3,
            all_pass_head=ap,
            all_pass_optimizer=ap_opt,
            keep_k_chunks=k_val,
        )
        return m, c, opt, metrics

    m_ref, c_ref, opt_ref, met_ref = _run_once(0)
    m_cand, c_cand, opt_cand, met_cand = _run_once(keep_k)

    assert met_ref["learner_chain_count"] == 2.0
    assert 0.0 < met_ref["learner_chain_ess"] <= 1.0
    if device.type == "cuda":
        assert met_cand == met_ref
        for p0, p1 in zip(
            [*m_ref.parameters(), *c_ref.parameters()], [*m_cand.parameters(), *c_cand.parameters()], strict=True
        ):
            assert (p0.grad is None) == (p1.grad is None)
            if p0.grad is not None and p1.grad is not None:
                assert torch.equal(p0.grad, p1.grad)
            assert torch.equal(p0, p1)
        for s0, s1 in zip(opt_ref.state.values(), opt_cand.state.values(), strict=True):
            for key in ("exp_avg", "exp_avg_sq"):
                assert torch.equal(s0[key], s1[key])
    else:
        for key, v_ref in met_ref.items():
            assert met_cand[key] == pytest.approx(v_ref, rel=1e-5, abs=1e-6), key
        for p0, p1 in zip(
            [*m_ref.parameters(), *c_ref.parameters()], [*m_cand.parameters(), *c_cand.parameters()], strict=True
        ):
            assert (p0.grad is None) == (p1.grad is None)
            if p0.grad is not None and p1.grad is not None:
                torch.testing.assert_close(p1.grad, p0.grad, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(p1, p0, rtol=1e-5, atol=1e-6)


def test_tiny_irelia_opponent_pool_single_card_and_holdout_blocking(monkeypatch) -> None:
    """核验单卡刀锋舞者（索引 13）50/30/20 混合池、冷启动回退、留出黑名单与断点无损恢复"""
    decks = tuple(sorted(vp.TOURNAMENT_DECKS))
    assert decks[13] == "budapest-irelia" and decks[0] == "budapest-04"

    p_parent = Path("milestones/armB_15gpuh.inference.safetensors").resolve()
    p_legacy = Path("milestones/armB_5gpuh.inference.safetensors").resolve()
    p_hist1 = Path("runs/snapshots/rnad_u001527.inference.safetensors").resolve()
    p_hist2 = Path("runs/snapshots/rnad_u001627.inference.safetensors").resolve()
    p_hold10 = Path("milestones/armB_10gpuh.inference.safetensors").resolve()

    mem_files: dict[Path, bytes] = {
        p_parent: b"armB_15gpuh",
        p_legacy: b"armB_5gpuh",
        p_hist1: b"irelia_u1527",
        p_hist2: b"irelia_u1627",
        p_hold10: b"armB_10gpuh_holdout",
    }
    sha_parent = hashlib.sha256(mem_files[p_parent]).hexdigest()
    sha_legacy = hashlib.sha256(mem_files[p_legacy]).hexdigest()
    sha_hold10 = hashlib.sha256(mem_files[p_hold10]).hexdigest()

    orig_resolve = Path.resolve
    orig_open = Path.open

    def _fake_resolve(self: Path, strict: bool = False) -> Path:
        candidate = orig_resolve(self, strict=False)
        if strict and candidate not in mem_files and candidate.suffix == ".safetensors":
            raise FileNotFoundError(candidate)
        return candidate

    def _fake_open(self: Path, *args, **kwargs):
        if self in mem_files:
            return io.BytesIO(mem_files[self])
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", _fake_resolve)
    monkeypatch.setattr(Path, "open", _fake_open)

    pool = vp.OpponentPool(
        decks,
        "budapest-irelia",
        p_parent,
        p_legacy,
        seed=20261217,
        block=64,
        rank=0,
        world_size=1,
        parent_update=1427,
        legacy_update=467,
        parent_sha256=sha_parent,
        legacy_sha256=sha_legacy,
        holdout_sha256s={sha_hold10, vp.SHA256_TINY_ROUTE_BEST, vp.SHA256_BASE_50K},
    )
    assert pool.target_index == 13

    # 10 个 64 局块必须精确命中 50% parent (320) / 30% mirror (192) / 20% legacy (128)，且每块仅 1 个活跃快照。
    role_counts: Counter[str] = Counter()
    opp_seen: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _ in range(10):
        batch = pool.draw_many(64)
        assert len({(m.role, m.snapshot_id, m.snapshot_path) for m in batch}) == 1
        for m in batch:
            assert (m.d0, m.d1)[m.learner_seat] == 13
            opp_deck = (m.d0, m.d1)[1 - m.learner_seat]
            role_counts[m.role] += 1
            opp_seen[m.role].append((opp_deck, m.learner_seat))
    assert role_counts == {"parent": 320, "mirror": 192, "legacy": 128}
    assert {d for d, _ in opp_seen["mirror"]} == {13}
    assert {d for d, _ in opp_seen["parent"][:36]} == set(range(36))

    # 留出权重伪装成专精历史时必须被立即拦截。
    mem_files[p_hist1] = mem_files[p_hold10]
    with pytest.raises(ValueError, match="留出"):
        pool.add_history(1527, p_hist1)
    mem_files[p_hist1] = b"irelia_u1527"

    pool.add_history(1527, p_hist1)
    pool.add_history(1627, p_hist2)
    for n in (17, 64, 5, 91):
        pool.draw_many(n)

    saved = json.loads(json.dumps(pool.state_dict()))
    restored = vp.OpponentPool(
        decks,
        "budapest-irelia",
        p_parent,
        p_legacy,
        seed=20261217,
        block=64,
        rank=0,
        world_size=1,
        parent_update=1427,
        legacy_update=467,
        parent_sha256=sha_parent,
        legacy_sha256=sha_legacy,
        holdout_sha256s={sha_hold10, vp.SHA256_TINY_ROUTE_BEST, vp.SHA256_BASE_50K},
    )
    restored.load_state_dict(saved)
    rng = random.Random(77)
    for _ in range(25):
        k = rng.randint(1, 128)
        assert restored.draw_many(k) == pool.draw_many(k)
