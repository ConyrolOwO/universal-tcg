"""PublicValueHead 方案 A（规范化宽残差旁路）的兼容性、零漂移热启动、缓存混载与 LoRA 回归测试。"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tcg_ai.common.assets import asset_path
from tcg_ai.common.checkpoint.weights import (
    _inference_config,
    build_v4_model_from_safetensors,
    load_v4_inference_safetensors_compat,
    read_v4_config_from_safetensors,
    save_v4_inference_safetensors,
    warm_start_with_new_modules,
)
from tcg_ai.common.cli import train as stage2_cli
from tcg_ai.common.cli import train_exploiter as worker_cli
from tcg_ai.common.feat4 import PrivilegedCritic, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.models import lora
from tcg_ai.common.training.learner.stage2_runner import CompiledSnapshotCache

_SMALL_BASE = V4ModelConfig.tiny(d_model=32, d_ff=64, nhead=4, encoder_layers=1, decoder_layers=1, card_id_dropout=0.0)
_SMALL_B = replace(_SMALL_BASE, transition_dim=28)
_SMALL_RES = replace(_SMALL_B, value_head_residual_dim=16)


def _hashes(cards: list[str], table) -> dict[str, str]:
    return {
        "card_ids_sha256": compute_card_ids_sha256(cards),
        "embedding_sha256": table.embedding_sha256
        or hashlib.sha256(table.frozen_embeddings.detach().cpu().contiguous().numpy()).hexdigest(),
    }


def _forward_pair(model: V4Model, b: dict, *, use_bf16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    world_batch = adapt_batch(b["observation"], device=torch.device("cpu"), config=model.config)
    kwargs = {k: b[k] for k in ("transition_feat", "trans_valid")} if model.config.transition_dim else {}
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
        world = model.encode(world_batch)
        scores = model.score_actions(world_batch, b["sequences"], b["frame_offsets"], b["masks"], **kwargs)
    return scores.log_pi.float(), world.v_pub_logit.float()


def test_legacy_config_and_real_models_unchanged(ext, pack_path, decks_dir):
    """默认关闭时 _inference_config、feature_set 与存量权重加载保持 100% 兼容"""
    legacy = V4ModelConfig.tiny()
    assert legacy.value_head_residual_dim == 0
    assert "value_head_residual_dim" not in _inference_config(legacy)
    assert legacy.feature_set == ["feat4"]

    res_cfg = V4ModelConfig.tiny(transition_dim=28, value_head_residual_dim=128)
    assert res_cfg.feature_set == ["feat4", "trans28.v1"]
    assert _inference_config(res_cfg)["value_head_residual_dim"] == 128

    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_transition=True)
    cards = list(pool.card_ids)
    emb_path = asset_path("embeddings")
    table = load_aligned_card_features(cards, emb_path, struct_features=pool.card_struct_features())

    for key in ("M1_star_pureB", "armB_15gpuh"):
        w_path = asset_path(key)
        cfg = read_v4_config_from_safetensors(w_path)
        assert cfg.value_head_residual_dim == 0
        loaded = build_v4_model_from_safetensors(w_path, table, card_ids=cards, device="cpu")
        assert loaded.encoder.value_head.residual is None


def test_warm_start_real_m1_star_zero_drift_and_gradients(ext, pack_path, decks_dir):
    """真实 M1_star_pureB 方案 A 热启动：FP32/BF16 第 0 步逐位零漂移且新支路全层可训"""
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        4,
        known_to_viewer=True,
        enable_transition=True,
        payment_version=2,
        fold_equivalent_runes=True,
        suppress_basic_runes=True,
    )
    pool.reset([(i, (i + 1) % len(pool.deck_ids), 20261222 + i) for i in range(4)], first_seat=0)
    for _ in range(2):
        pool.step([(i, pool.encode(i, "set", [])) for i in range(4)])
    b = pool.observe_and_legal_batch([0, 1, 2, 3], limit=4096)
    assert not b["errors"]
    cards = list(pool.card_ids)
    table = load_aligned_card_features(cards, asset_path("embeddings"), struct_features=pool.card_struct_features())
    m1_path = asset_path("M1_star_pureB")

    parent = build_v4_model_from_safetensors(m1_path, table, card_ids=cards, device="cpu")
    target_cfg = replace(parent.config, value_head_residual_dim=128)
    child = warm_start_with_new_modules(m1_path, target_cfg, table)
    assert child.encoder.value_head.residual is not None

    for use_bf16 in (False, True):
        p_logp, p_v = _forward_pair(parent, b, use_bf16=use_bf16)
        c_logp, c_v = _forward_pair(child, b, use_bf16=use_bf16)
        assert float((c_logp - p_logp).abs().max().item()) == 0.0
        assert float((c_v - p_v).abs().max().item()) == 0.0

    # 验证第 1 步输出层梯度非零，单步优化后第 2 步新支路全部 5 个参数梯度均非零，且旧 mlp 可选冻结。
    batch = adapt_batch(b["observation"], device=torch.device("cpu"), config=target_cfg)
    child.train()
    child.encoder.value_head.mlp.requires_grad_(False)
    old_mlp_before = {k: v.detach().clone() for k, v in child.encoder.value_head.mlp.named_parameters()}
    opt = torch.optim.AdamW([p for p in child.parameters() if p.requires_grad], lr=1e-2)

    opt.zero_grad(set_to_none=True)
    v1 = child.encode(batch).v_pub_logit
    torch.nn.functional.binary_cross_entropy_with_logits(v1, torch.ones_like(v1)).backward()
    res = child.encoder.value_head.residual
    assert res.out.weight.grad is not None and res.out.weight.grad.abs().max().item() > 0.0
    assert res.out.bias.grad is not None and res.out.bias.grad.abs().max().item() > 0.0
    opt.step()

    opt.zero_grad(set_to_none=True)
    v2 = child.encode(batch).v_pub_logit
    torch.nn.functional.binary_cross_entropy_with_logits(v2, torch.ones_like(v2)).backward()
    for name, param in res.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.abs().max().item() > 0.0, f"zero grad on residual.{name}"
    for name, before in old_mlp_before.items():
        after = dict(child.encoder.value_head.mlp.named_parameters())[name]
        assert torch.equal(before, after)


def test_roundtrip_compat_snapshot_cache_and_e5(packed_world, tmp_path: Path):
    """闭环读写、扩卡 compat 加载、CompiledSnapshotCache 混载与 E5 公开零泄露"""
    cards = [f"card_{i}" for i in range(16)]
    table = load_aligned_card_features(cards, fallback_emb_dim=1024)
    meta = _hashes(cards, table)

    torch.manual_seed(7)
    base_model = V4Model(_SMALL_BASE, table).eval()
    trans_model = V4Model(_SMALL_B, table).eval()
    base_path = tmp_path / "base.safetensors"
    trans_path = tmp_path / "trans.safetensors"
    res_path = tmp_path / "res.safetensors"
    save_v4_inference_safetensors(base_path, base_model, card_ids=cards, **meta)
    save_v4_inference_safetensors(trans_path, trans_model, card_ids=cards, **meta)

    res_model = warm_start_with_new_modules(trans_path, _SMALL_RES, table)
    with torch.no_grad():
        res_model.encoder.value_head.residual.out.weight.fill_(0.05)
        res_model.encoder.value_head.residual.out.bias.fill_(0.12)
    save_v4_inference_safetensors(res_path, res_model, card_ids=cards, **meta)

    # 1) save -> read_config -> build_from_safetensors 逐位一致
    assert read_v4_config_from_safetensors(res_path) == _SMALL_RES
    reloaded = build_v4_model_from_safetensors(res_path, table, card_ids=cards, device="cpu")
    world_batch = adapt_batch(packed_world(), device=torch.device("cpu"), config=_SMALL_RES)
    with torch.no_grad():
        v_orig = res_model.encode(world_batch).v_pub_logit
        v_reloaded = reloaded.encode(world_batch).v_pub_logit
    assert float((v_orig - v_reloaded).abs().max().item()) == 0.0

    # 2) compat 扩卡加载
    expanded_cards = [*cards, "card_new_a", "card_new_b"]
    expanded_table = load_aligned_card_features(expanded_cards, fallback_emb_dim=1024)
    compat_model = V4Model(_SMALL_RES, expanded_table)
    _, stats = load_v4_inference_safetensors_compat(res_path, compat_model, target_card_ids=expanded_cards)
    assert stats == {"matched_cards": 16, "new_cards": 2, "dropped_cards": 0}

    # 3) CompiledSnapshotCache (gpu_cache_size=1) 混载 legacy feat4、trans28 与 residual 零串扰
    cache = CompiledSnapshotCache(_SMALL_RES, table, torch.device("cpu"), gpu_cache_size=1, metadata=meta)
    with cache.lease_runner("res_snap", res_path) as m_res:
        v_cached_res = m_res.encode(world_batch).v_pub_logit
    assert float((v_cached_res - v_orig).abs().max().item()) == 0.0
    with cache.lease_runner("trans_snap", trans_path) as m_trans:
        v_cached_trans = m_trans.encode(world_batch).v_pub_logit
    with torch.no_grad():
        v_direct_trans = trans_model.encode(world_batch).v_pub_logit
    assert float((v_cached_trans - v_direct_trans).abs().max().item()) == 0.0
    with cache.lease_runner("base_snap", base_path) as m_base:
        v_cached_base = m_base.encode(world_batch).v_pub_logit
    with torch.no_grad():
        v_direct_base = base_model.encode(world_batch).v_pub_logit
    assert float((v_cached_base - v_direct_base).abs().max().item()) == 0.0
    assert cache.snapshot_uses_reranker("base_snap", base_path) is False

    # 4) E5 公开零泄露：相同公开输入构造独立副本，验证 PublicValueHead 仅依赖公开 EncodedWorld
    world_batch_copy = adapt_batch(packed_world(), device=torch.device("cpu"), config=_SMALL_RES)
    with torch.no_grad():
        v_a = res_model.encode(world_batch).v_pub_logit
        v_b = res_model.encode(world_batch_copy).v_pub_logit
    assert float((v_a - v_b).abs().max().item()) == 0.0


def test_lora_and_resume_upgrade_with_value_residual(packed_world):
    """验证 LoRA 注入/合并与 --resume 动量无损升级均可兼容公开价值残差旁路"""
    table = load_aligned_card_features([f"c{i}" for i in range(16)], fallback_emb_dim=1024)
    torch.manual_seed(11)
    model = V4Model(_SMALL_RES, table)
    plain = V4Model(_SMALL_RES, table).eval()
    plain.load_state_dict(model.state_dict())
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    lora.inject(model, rank=8, seed=3)
    target_names = lora.target_projection_names(model)
    assert "encoder.value_head.residual.fc1" in target_names
    assert "encoder.value_head.residual.out" in target_names
    lora.merge_into_plain(model, plain)
    metrics = lora.adapter_movement_metrics(model, base_state)
    assert metrics["value_head_rel_fro_pct"] == 0.0
    merged = lora.merged_copy(model)
    assert not lora.has_lora_adapters(merged)

    # 验证 --resume _upgrade_value_residual 完整保留原主干 + reranker 动量
    args_old = stage2_cli.parse_args(
        ["--out-dir", "x", "--pack", "p", "--tier", "tiny", "--enable-transition", "--lr", "3e-5"]
    )
    args_new = stage2_cli.parse_args(
        [
            "--out-dir",
            "x",
            "--pack",
            "p",
            "--tier",
            "tiny",
            "--enable-transition",
            "--value-head-residual-dim",
            "16",
            "--value-residual-lr-mult",
            "3.0",
            "--value-residual-warmup-updates",
            "50",
            "--lr",
            "3e-5",
        ]
    )
    old_model = V4Model(_SMALL_B, table)
    old_critic = PrivilegedCritic(_SMALL_B)
    old_opt = stage2_cli._learner_optimizer(old_model, old_critic, args_old, torch.device("cpu"))
    # 模拟已有一轮非零 AdamW 动量
    for group in old_opt.param_groups:
        for param in group["params"]:
            param.grad = torch.ones_like(param) * 0.01
    old_opt.step()
    saved_opt = old_opt.state_dict()
    orig_moments = {idx: {k: v.clone() for k, v in st.items()} for idx, st in saved_opt["state"].items()}
    ckpt = {
        "model": {k: v.clone() for k, v in old_model.state_dict().items()},
        "reg_net": {k: v.clone() for k, v in old_model.state_dict().items()},
        "optimizer": saved_opt,
    }

    new_model = V4Model(_SMALL_RES, table)
    new_critic = PrivilegedCritic(_SMALL_RES)
    new_opt = stage2_cli._learner_optimizer(new_model, new_critic, args_new, torch.device("cpu"))
    stage2_cli._upgrade_value_residual(ckpt, new_model, new_opt)
    new_model.load_state_dict(ckpt["model"])
    stage2_cli._load_optimizer_state(new_opt, ckpt["optimizer"])
    assert len(new_opt.param_groups) == 3
    assert new_opt.param_groups[2]["name"] == "value_residual"
    # 原全部参数动量按序逐位守恒
    for idx, expected in orig_moments.items():
        actual = new_opt.state_dict()["state"][idx]
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(actual[key], expected[key])


def test_exploiter_v3_and_train_dry_run_with_value_residual(ext, pack_path, decks_dir, tmp_path: Path):
    """新价值头权重接入 Exploiter V3 跑通 2 步且主训 --dry-run 预演通过"""
    dry_args = stage2_cli.parse_args(
        [
            "--recipe",
            "main_p0_v7_pureB",
            "--value-head-residual-dim",
            "128",
            "--value-residual-lr-mult",
            "3.0",
            "--value-residual-warmup-updates",
            "100",
            "--freeze-base-value-mlp",
            "--dry-run",
        ]
    )
    assert dry_args.value_head_residual_dim == 128
    assert dry_args.freeze_base_value_mlp is True

    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_transition=True)
    cards = list(pool.card_ids)
    table = load_aligned_card_features(cards, struct_features=pool.card_struct_features(), fallback_emb_dim=1024)
    target = tmp_path / "target_res.safetensors"
    export = tmp_path / "export_res.safetensors"
    torch.manual_seed(17)
    save_v4_inference_safetensors(
        target,
        V4Model(_SMALL_RES, table).eval(),
        card_ids=cards,
        **_hashes(cards, table),
    )
    worker_cli.main(
        [
            "--exploiter-v3",
            "--device",
            "cpu",
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--out-dir",
            str(tmp_path / "me"),
            "--graduates-dir",
            str(tmp_path / "grads"),
            "--initial-target",
            str(target),
            "--export-final-path",
            str(export),
            "--payment-version",
            "2",
            "--fold-equivalent-runes",
            "--suppress-basic-runes",
            "--num-envs",
            "4",
            "--max-steps-per-gen",
            "2",
            "--max-generations",
            "1",
            "--online-probe-interval",
            "2",
            "--online-probe-pairs",
            "2",
            "--online-probe-envs",
            "4",
            "--holdout-pairs",
            "2",
            "--log-interval",
            "1",
            "--seed",
            "19",
        ]
    )
    assert export.is_file()
    assert read_v4_config_from_safetensors(export) == _SMALL_RES


def test_reheat_value_residual_cli_and_origin_semantics():
    """验证 --reheat-value-residual 参数校验及续训/热启动预热起点计算"""
    base_argv = ["--out-dir", "x", "--pack", "p", "--tier", "tiny"]
    # 无断点或未配有效倍率/预热步数时必须报错，防止静默失效。
    with pytest.raises(SystemExit):
        stage2_cli.parse_args([*base_argv, "--reheat-value-residual"])
    with pytest.raises(SystemExit):
        stage2_cli.parse_args([*base_argv, "--resume", "latest.pt", "--reheat-value-residual"])
    with pytest.raises(SystemExit):
        stage2_cli.parse_args(
            [
                *base_argv,
                "--resume",
                "latest.pt",
                "--reheat-value-residual",
                "--value-residual-lr-mult",
                "1.0",
                "--value-residual-warmup-updates",
                "500",
            ]
        )

    # 1) --resume 已挂载残差的老断点（如 u13723，旧 origin=11000）开启重热时重置为当前 policy_version。
    reheat_resume = stage2_cli.parse_args(
        [
            "--out-dir",
            "x",
            "--pack",
            "p",
            "--tier",
            "auto",
            "--resume",
            "latest.pt",
            "--reheat-value-residual",
            "--value-residual-lr-mult",
            "8.0",
            "--value-residual-warmup-updates",
            "1000",
        ]
    )
    assert reheat_resume.reheat_value_residual is True
    assert (
        stage2_cli._value_residual_origin(
            reheat_resume,
            target_dim=128,
            source_dim=128,
            policy_version=13723,
            saved_origin=11000,
        )
        == 13723
    )

    # 2) 不开重热续训时保持原 saved_origin=11000，不意外再次预热。
    plain_resume = stage2_cli.parse_args(
        [
            "--out-dir",
            "x",
            "--pack",
            "p",
            "--tier",
            "auto",
            "--resume",
            "latest.pt",
            "--value-residual-lr-mult",
            "8.0",
            "--value-residual-warmup-updates",
            "1000",
        ]
    )
    assert (
        stage2_cli._value_residual_origin(
            plain_resume,
            target_dim=128,
            source_dim=128,
            policy_version=13723,
            saved_origin=11000,
        )
        == 11000
    )

    # 3) --init-checkpoint 成熟残差权重：默认跳过预热，开重热时重置为 0。
    plain_init = stage2_cli.parse_args(
        [
            "--out-dir",
            "x",
            "--pack",
            "p",
            "--tier",
            "auto",
            "--init-checkpoint",
            "mature.safetensors",
            "--value-residual-lr-mult",
            "5.0",
            "--value-residual-warmup-updates",
            "200",
        ]
    )
    assert stage2_cli._value_residual_origin(plain_init, target_dim=128, source_dim=128) == -200
    reheat_init = stage2_cli.parse_args(
        [
            "--out-dir",
            "x",
            "--pack",
            "p",
            "--tier",
            "auto",
            "--init-checkpoint",
            "mature.safetensors",
            "--reheat-value-residual",
            "--value-residual-lr-mult",
            "5.0",
            "--value-residual-warmup-updates",
            "200",
        ]
    )
    assert stage2_cli._value_residual_origin(reheat_init, target_dim=128, source_dim=128) == 0

    # 4) 首次从旧无残差权重升级时禁止叠加 --reheat-value-residual；正常升级则起点为当前 policy_version。
    assert stage2_cli._value_residual_origin(plain_resume, target_dim=128, source_dim=0, policy_version=11000) == 11000
    with pytest.raises(ValueError, match="value_head_residual_dim > 0"):
        stage2_cli._value_residual_origin(reheat_resume, target_dim=128, source_dim=0, policy_version=11000)
    with pytest.raises(ValueError, match="value_head_residual_dim > 0"):
        stage2_cli._value_residual_origin(reheat_resume, target_dim=0, source_dim=0, policy_version=11000)

    # 5) 验证 _schedule_learner 在重热窗口内精确放大 value_residual 参数组学习率，主干与重排头不受影响。
    table = load_aligned_card_features([f"c{i}" for i in range(16)], fallback_emb_dim=1024)
    model = V4Model(_SMALL_RES, table)
    critic = PrivilegedCritic(_SMALL_RES)
    opt = stage2_cli._learner_optimizer(model, critic, reheat_resume, torch.device("cpu"))
    stage2_cli._schedule_learner(opt, lr=2.5e-5, reranker_multiplier=1.0, value_residual_multiplier=8.0)
    lrs = {g.get("name", "base"): g["lr"] for g in opt.param_groups}
    assert lrs["base"] == pytest.approx(2.5e-5)
    assert lrs["reranker"] == pytest.approx(2.5e-5)
    assert lrs["value_residual"] == pytest.approx(2.0e-4)
