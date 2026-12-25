"""V7.5/V8 P4 蒸馏补齐（价值残差头/优化器分组/热启动双条件早停）与原型 LoRA Soup 软路由测试。"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import tcg_ai.common.training.distillation.train as distill_mod
from tcg_ai.common.checkpoint.weights import (
    read_v4_config_from_safetensors,
    save_v4_inference_safetensors,
)
from tcg_ai.common.feat4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import CARD_ID_OFFSET, compute_card_ids_sha256
from tcg_ai.common.models import lora
from tcg_ai.games.riftbound.specialization import (
    MECH_FEATURE_NAMES,
    ArchetypeExpert,
    ArchetypeLoRASoupRouter,
    DeckListSpec,
    DePromotionInput,
    DualScaleDeckEmbedder,
    MatchupEvalEntry,
    MetaDeconfoundedReport,
    PilotBiasRiskScorer,
    PilotBiasRiskTier,
    SynergySidecarTable,
    bo3_match_winrate,
    cluster_decks_by_mechanics,
    cluster_decks_by_overlap,
    compute_l1_dro_lower_bound,
    compute_weighted_cvar,
    deck_weighted_jaccard,
    detect_pilot_bias_rank_reversal,
    evaluate_de_promotion_gates,
    load_deck_spec,
)


def _v(i: int) -> tuple[int, int, int, int]:
    return (0, i, 0, 0)


def _p(i: int, viewer: int = 0, req: int = 71) -> tuple[int, int, int, int]:
    return (1, i, viewer, req)


_STOP = _v(0)


def _pack_paths(paths: list[tuple[tuple[int, int, int, int], ...]]) -> dict[str, np.ndarray]:
    return {
        "offsets": np.asarray([0, *np.cumsum([len(path) for path in paths])], dtype=np.uint64),
        "symbols": np.asarray([sym for path in paths for sym in path], dtype=np.uint64),
    }


def _build_tree_csr(
    paths: list[tuple[tuple[int, int, int, int], ...]],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    legal: dict[tuple[tuple[int, int, int, int], ...], set[tuple[int, int, int, int]]] = {}
    for path in paths:
        for step_idx, sym in enumerate(path):
            legal.setdefault(path[:step_idx], set()).add(sym)
    prefixes = [path[:step_idx] for path in paths for step_idx in range(len(path))]
    masks = _pack_paths([tuple(sorted(legal[pref])) for pref in prefixes])
    return _pack_paths(paths), np.asarray([0, len(paths)], dtype=np.uint64), masks


def _make_deck(deck_id: str, legend: str, champion: str, card_counts: dict[str, int]) -> DeckListSpec:
    return DeckListSpec(
        deck_id=deck_id,
        legend=legend,
        chosen_champion=champion,
        main_counts=card_counts,
    )


def _write_tcgsyn01(path: Path, card_ids: list[str], matrix: np.ndarray) -> None:
    meta = json.dumps({"card_ids": card_ids}).encode("utf-8")
    header = b"TCGSYN01" + struct.pack("<I", 1) + b"\x00" * 32 + struct.pack("<II", len(card_ids), len(meta))
    payload = np.asarray(matrix, dtype="<u2").tobytes()
    path.write_bytes(header + meta + payload)


# ---------------------------------------------------------------------------
# 一、P4 蒸馏三处补齐（残差价值头、优化器分组、热启动双条件早停）
# ---------------------------------------------------------------------------


def test_distill_value_head_residual_dim_resolution_and_cli(tmp_path):
    """验证 build_student_config、resolve_student_value_head_residual_dim 与 parse_args 参数契约"""
    s2_cfg = distill_mod.build_student_config("s2", value_head_residual_dim=128)
    assert s2_cfg.d_model == 384 and s2_cfg.encoder_layers == 6 and s2_cfg.value_head_residual_dim == 128

    tiny_128 = V4ModelConfig.tiny(value_head_residual_dim=128)
    tiny_0 = V4ModelConfig.tiny(value_head_residual_dim=0)

    # 冷启动：CLI 透传。
    assert distill_mod.resolve_student_value_head_residual_dim(0) == 0
    assert distill_mod.resolve_student_value_head_residual_dim(128) == 128

    # 热启动自动继承 128；允许 0 -> 128 扩容挂接；显式冲突硬拒绝。
    assert distill_mod.resolve_student_value_head_residual_dim(0, init_cfg=tiny_128) == 128
    assert distill_mod.resolve_student_value_head_residual_dim(128, init_cfg=tiny_128) == 128
    assert distill_mod.resolve_student_value_head_residual_dim(128, init_cfg=tiny_0) == 128
    with pytest.raises(ValueError, match="conflicts with --init-student"):
        distill_mod.resolve_student_value_head_residual_dim(64, init_cfg=tiny_128)

    # 续训自动恢复 128；显式冲突硬拒绝。
    assert distill_mod.resolve_student_value_head_residual_dim(0, resume_dim=128) == 128
    assert distill_mod.resolve_student_value_head_residual_dim(128, resume_dim=128) == 128
    with pytest.raises(ValueError, match="conflicts with resume checkpoint"):
        distill_mod.resolve_student_value_head_residual_dim(64, resume_dim=128)

    args = distill_mod.parse_args(
        [
            "--out-dir",
            str(tmp_path),
            "--pack",
            str(tmp_path / "dummy.tcgpak"),
            "--base-teacher",
            str(tmp_path / "base.safetensors"),
            "--tier",
            "s2",
            "--value-head-residual-dim",
            "128",
            "--value-residual-lr-scale",
            "1.75",
            "--warm-early-stop-winrate",
            "0.495",
            "--warm-early-stop-spec-acc",
            "0.93",
        ]
    )
    assert args.value_head_residual_dim == 128
    assert args.value_residual_lr_scale == pytest.approx(1.75)
    assert args.warm_early_stop_winrate == pytest.approx(0.495)
    assert args.warm_early_stop_spec_acc == pytest.approx(0.93)

    with pytest.raises(SystemExit):
        distill_mod.parse_args(
            [
                "--out-dir",
                str(tmp_path),
                "--pack",
                str(tmp_path / "dummy.tcgpak"),
                "--base-teacher",
                str(tmp_path / "base.safetensors"),
                "--value-residual-lr-scale",
                "0.0",
            ]
        )


def test_distill_optimizer_value_residual_param_group():
    """验证 encoder.value_head.residual.* 独立分入 1.5x 参数组，无残差时维持 2 组向后兼容"""
    card_ids = [f"c_{i}" for i in range(12)]
    table = load_aligned_card_features(card_ids, fallback_emb_dim=64)

    # 1) 启用 value_head_residual_dim=128：必须严格拆分 3 组，且覆盖全体参数无重复。
    cfg_res = V4ModelConfig.tiny(
        d_model=64,
        d_ff=128,
        nhead=4,
        encoder_layers=2,
        decoder_layers=1,
        value_head_residual_dim=128,
    )
    stu_res = V4Model(cfg_res, table)
    opt_res = distill_mod.build_distill_optimizer(
        stu_res,
        lr=3e-4,
        weight_decay=1e-4,
        value_lr_scale=0.25,
        value_weight_decay=1e-2,
        value_residual_lr_scale=1.5,
        device=torch.device("cpu"),
    )
    assert len(opt_res.param_groups) == 3
    g_base, g_val, g_res = opt_res.param_groups
    assert g_base["lr"] == pytest.approx(3e-4)
    assert g_base["lr_scale"] == pytest.approx(1.0)
    assert g_base["weight_decay"] == pytest.approx(1e-4)

    assert g_val["lr"] == pytest.approx(3e-4 * 0.25)
    assert g_val["lr_scale"] == pytest.approx(0.25)
    assert g_val["weight_decay"] == pytest.approx(1e-2)

    assert g_res["lr"] == pytest.approx(3e-4 * 1.5)
    assert g_res["lr_scale"] == pytest.approx(1.5)
    assert g_res["weight_decay"] == pytest.approx(1e-4)

    id_to_name = {id(p): name for name, p in stu_res.named_parameters()}
    base_names = {id_to_name[id(p)] for p in g_base["params"]}
    val_names = {id_to_name[id(p)] for p in g_val["params"]}
    res_names = {id_to_name[id(p)] for p in g_res["params"]}

    assert res_names and all(n.startswith("encoder.value_head.residual.") for n in res_names)
    assert val_names and all(
        n.startswith("encoder.value_head.") and not n.startswith("encoder.value_head.residual.") for n in val_names
    )
    assert base_names and all(not n.startswith("encoder.value_head.") for n in base_names)
    assert base_names.isdisjoint(val_names) and base_names.isdisjoint(res_names) and val_names.isdisjoint(res_names)
    assert (base_names | val_names | res_names) == set(id_to_name.values())

    # 2) 未启用残差头（value_head_residual_dim=0）：保持 2 组向后兼容。
    cfg_plain = replace(cfg_res, value_head_residual_dim=0)
    stu_plain = V4Model(cfg_plain, table)
    opt_plain = distill_mod.build_distill_optimizer(stu_plain, device=torch.device("cpu"))
    assert len(opt_plain.param_groups) == 2


def test_distill_should_early_stop_cold_vs_warm():
    """验证冷启动单阈值与热启动双条件（总体胜率 >= 0.495 且专精 Top-1 >= 0.92）早停门禁"""
    # 冷启动维持 0.45 单阈值。
    assert distill_mod.should_early_stop(is_warm_start=False, eval_winrate=0.449, early_stop_winrate=0.45)[0] is False
    assert distill_mod.should_early_stop(is_warm_start=False, eval_winrate=0.450, early_stop_winrate=0.45)[0] is True
    assert distill_mod.should_early_stop(is_warm_start=False, eval_winrate=0.90, early_stop_winrate=0.0)[0] is False

    # 热启动防第 0 步误早停：虽然胜率 50% >= 49.5%，但专精拟合率尚未达标（80% 或 None）时不得早停！
    stop_low_spec, _ = distill_mod.should_early_stop(
        is_warm_start=True,
        eval_winrate=0.505,
        early_stop_winrate=0.45,
        warm_early_stop_winrate=0.495,
        warm_early_stop_spec_acc=0.92,
        specialist_top1_acc=0.80,
        has_specialists=True,
    )
    assert stop_low_spec is False

    stop_none_spec, _ = distill_mod.should_early_stop(
        is_warm_start=True,
        eval_winrate=0.505,
        early_stop_winrate=0.45,
        specialist_top1_acc=None,
        has_specialists=True,
    )
    assert stop_none_spec is False

    # 专精拟合率达标但总体胜率跌破 49.5%：不得早停。
    stop_low_wr, _ = distill_mod.should_early_stop(
        is_warm_start=True,
        eval_winrate=0.490,
        early_stop_winrate=0.45,
        specialist_top1_acc=0.95,
        has_specialists=True,
    )
    assert stop_low_wr is False

    # 双条件同时达标：正常早停。
    stop_ok, reason = distill_mod.should_early_stop(
        is_warm_start=True,
        eval_winrate=0.498,
        early_stop_winrate=0.45,
        specialist_top1_acc=0.925,
        has_specialists=True,
    )
    assert stop_ok is True and "warm_start dual gate met" in reason

    # 无专精教师时仅检查胜率门禁；任一关闭阈值置 <= 0 时关闭早停。
    assert (
        distill_mod.should_early_stop(
            is_warm_start=True,
            eval_winrate=0.496,
            early_stop_winrate=0.45,
            specialist_top1_acc=None,
            has_specialists=False,
        )[0]
        is True
    )
    assert (
        distill_mod.should_early_stop(
            is_warm_start=True,
            eval_winrate=0.60,
            early_stop_winrate=0.0,
            specialist_top1_acc=0.99,
            has_specialists=True,
        )[0]
        is False
    )
    assert (
        distill_mod.should_early_stop(
            is_warm_start=True,
            eval_winrate=0.60,
            early_stop_winrate=0.45,
            warm_early_stop_winrate=0.0,
            specialist_top1_acc=0.99,
            has_specialists=True,
        )[0]
        is False
    )


def test_distill_warm_start_residual_128_e2e_and_resume(ext, pack_path, decks_dir, tmp_path, monkeypatch):
    """实包端到端验证：从含 value_head_residual_dim=128 的父网热启动 P4、第 0 步零误差自检与续训恢复"""
    monkeypatch.setattr(distill_mod, "bridge", lambda **kw: ext)

    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_transition=True)
    card_ids = list(pool.card_ids)
    table = load_aligned_card_features(card_ids, struct_features=pool.card_struct_features(), fallback_emb_dim=1024)
    c_sha = compute_card_ids_sha256(card_ids)
    e_sha = hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    meta = {"card_ids_sha256": c_sha, "embedding_sha256": e_sha}

    res_cfg = V4ModelConfig.tiny(
        d_model=64,
        d_ff=128,
        nhead=4,
        encoder_layers=2,
        decoder_layers=1,
        transition_dim=28,
        value_head_residual_dim=128,
    )
    torch.manual_seed(501)
    parent = V4Model(res_cfg, table).eval()
    with torch.no_grad():
        parent.decoder.reranker.out.weight.normal_(0.0, 0.05)
        assert parent.encoder.value_head.residual is not None
        parent.encoder.value_head.residual.out.weight.normal_(0.0, 0.05)
    parent_path = tmp_path / "u13723_like.inference.safetensors"
    save_v4_inference_safetensors(parent_path, parent, card_ids=card_ids, **meta)

    torch.manual_seed(502)
    spec = V4Model(res_cfg, table).eval()
    spec_path = tmp_path / "budapest12_spec.inference.safetensors"
    save_v4_inference_safetensors(spec_path, spec, card_ids=card_ids, **meta)

    monkeypatch.setattr(
        distill_mod,
        "build_student_config",
        lambda tier, *, card_id_dropout=0.1: replace(
            res_cfg,
            card_id_dropout=card_id_dropout,
            transition_dim=0,
            value_head_residual_dim=0,
        ),
    )

    out_dir = tmp_path / "p4_res128_run"
    common = [
        "--out-dir",
        str(out_dir),
        "--pack",
        pack_path,
        "--decks",
        decks_dir,
        "--base-teacher",
        str(parent_path),
        "--specialist",
        f"budapest-12={spec_path}",
        "--tier",
        "tiny",
        "--d1-frames",
        "48",
        "--num-envs",
        "1",
        "--unroll-steps",
        "16",
        "--batch-size",
        "4",
        "--min-buffer-frames",
        "4",
        "--buffer-capacity",
        "256",
        "--max-replay",
        "2",
        "--eval-every-frames",
        "120",
        "--eval-pairs",
        "1",
        "--eval-envs",
        "2",
        "--warm-early-stop-winrate",
        "0.0",
        "--snapshot-every-steps",
        "2",
        "--checkpoint-every-steps",
        "2",
        "--log-interval",
        "1",
        "--payment-version",
        "2",
        "--suppress-basic-runes",
        "--fold-equivalent-runes",
        "--device",
        "cpu",
    ]
    # 不显式传 --value-head-residual-dim，验证自动从 --init-student 继承 128 且第 0 步零误差自检通过。
    distill_mod.main([*common, "--init-student", str(parent_path), "--total-frames", "240"])
    summary1 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary1["counters"]["error_games"] == 0
    assert summary1["last_eval"] is not None
    assert "eval_specialist_top1_acc" in summary1["last_eval"]
    inf_path = out_dir / "tiny_route.inference.safetensors"
    assert read_v4_config_from_safetensors(inf_path).value_head_residual_dim == 128
    ckpt = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["model_config"]["value_head_residual_dim"] == 128
    assert len(ckpt["optimizer"]["param_groups"]) == 3
    assert ckpt["optimizer"]["param_groups"][2]["lr_scale"] == pytest.approx(1.5)

    # 续训时同样不显式传 --value-head-residual-dim，验证自动从 latest.pt 恢复 128 与 3 组优化器。
    distill_mod.main([*common, "--resume", str(out_dir / "latest.pt"), "--total-frames", "360"])
    summary2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary2["counters"]["error_games"] == 0
    assert summary2["collected_frames"] >= 360
    assert read_v4_config_from_safetensors(inf_path).value_head_residual_dim == 128


# ---------------------------------------------------------------------------
# 二、双尺度构筑嵌入、原型聚类与置信门控 LoRA Soup 软路由
# ---------------------------------------------------------------------------


def test_synergy_sidecar_dual_scale_embedder_and_clustering(tmp_path):
    """验证 TCGSYN01 读写、20 维机制/协同指纹、重叠度聚类与机制 K-Means 聚类"""
    card_ids = [f"riftbound:card_{i:02d}" for i in range(24)]
    mat = np.zeros((24, 24), dtype=np.uint16)
    # 构造强协同组（0..7）的 ENABLES + LOOP + SPECIFIC 边。
    for i in range(8):
        for j in range(8):
            if i != j:
                mat[i, j] = (1 << 2) | (1 << 11) | (1 << 12)
    syn_path = tmp_path / "mini.synergy.bin"
    _write_tcgsyn01(syn_path, card_ids, mat)

    syn_tbl = SynergySidecarTable.from_file(syn_path)
    assert len(syn_tbl.card_ids) == 24

    struct_feats = np.zeros((24 + CARD_ID_OFFSET, 64), dtype=np.float32)
    for idx in range(24):
        r = idx + CARD_ID_OFFSET
        struct_feats[r, 0] = 1.0
        if idx < 12:
            struct_feats[r, 1] = 0.2  # 低费组合技/法术
            struct_feats[r, 17] = 1.0  # spell
            struct_feats[r, 58] = 1.0  # reaction
            struct_feats[r, 4] = 1.0
        else:
            struct_feats[r, 1] = 0.6  # 高费中速单位
            struct_feats[r, 16] = 1.0  # unit
            struct_feats[r, 3] = 0.5  # might
            struct_feats[r, 5] = 1.0
    table = load_aligned_card_features(card_ids, struct_features=struct_feats, fallback_emb_dim=32)
    embedder = DualScaleDeckEmbedder(card_ids=card_ids, card_table=table, synergy_table=syn_tbl)

    combo_a = _make_deck("combo-a", "leg-k", "champ-k", {f"riftbound:card_{i:02d}": 3 for i in range(10)})
    combo_a_tweak = _make_deck(
        "combo-a-tweak",
        "leg-k",
        "champ-k",
        {**{f"riftbound:card_{i:02d}": 3 for i in range(8)}, "riftbound:card_10": 3, "riftbound:card_11": 3},
    )
    midrange_b = _make_deck("midrange-b", "leg-k", "champ-k", {f"riftbound:card_{i:02d}": 3 for i in range(12, 22)})

    b_combo = embedder.embed(combo_a)
    b_tweak = embedder.embed(combo_a_tweak)
    b_mid = embedder.embed(midrange_b)
    assert b_combo.mech_vec.shape == (len(MECH_FEATURE_NAMES),)
    assert b_combo.mech_vec[15] > 0.5  # syn_enables 高
    assert b_combo.mech_vec[19] > 0.5  # syn_loop 高
    assert b_mid.mech_vec[15] == pytest.approx(0.0)
    assert b_mid.mech_vec[4] > 0.9  # unit_ratio 高

    # 同传奇但不同构筑（combo_a vs midrange_b）必须被重叠度聚类分开，而微调变体合在同一簇。
    ov_clusters = cluster_decks_by_overlap([combo_a, combo_a_tweak, midrange_b], max_distance=0.45)
    assert len(ov_clusters) == 2
    member_sets = [set(c.member_deck_ids) for c in ov_clusters]
    assert {"combo-a", "combo-a-tweak"} in member_sets
    assert {"midrange-b"} in member_sets

    mech_clusters = cluster_decks_by_mechanics([b_combo, b_tweak, b_mid], n_clusters=2)
    assert len(mech_clusters) == 2
    assert {"combo-a", "combo-a-tweak"} in [set(c.member_deck_ids) for c in mech_clusters]

    # 若本地存在真实 36 套赛事构筑，验证布达佩斯凯南（b12/b15）同簇且与马尼拉凯南分离。
    tourney_dir = Path(__file__).resolve().parents[4] / "tcg_database/games/riftbound/decks/tournament"
    b12_file = tourney_dir / "budapest-12.json"
    b15_file = tourney_dir / "budapest-15.json"
    manila_file = tourney_dir / "manila-kennen.json"
    if b12_file.is_file() and b15_file.is_file() and manila_file.is_file():
        d_b12 = load_deck_spec(b12_file)
        d_b15 = load_deck_spec(b15_file)
        d_mk = load_deck_spec(manila_file)
        assert deck_weighted_jaccard(d_b12, d_b15) > 0.60
        assert deck_weighted_jaccard(d_b12, d_mk) < 0.35
        k_clusters = cluster_decks_by_overlap([d_b12, d_b15, d_mk], max_distance=0.45)
        k_sets = [set(c.member_deck_ids) for c in k_clusters]
        assert {"budapest-12", "budapest-15"} in k_sets
        assert {"manila-kennen"} in k_sets


@torch.no_grad()
def test_lora_soup_single_expert_exact_parity_and_safetensors_roundtrip(packed_world, tmp_path):
    """验证单专家精确命中时 LoRA Soup 与 lora.merged_copy 逐位一致（含 reranker 与 residual 头）"""
    card_ids = [f"riftbound:c_{i:02d}" for i in range(20)]
    table = load_aligned_card_features(card_ids, fallback_emb_dim=64)
    cfg = V4ModelConfig.tiny(
        d_model=64,
        d_ff=128,
        nhead=4,
        encoder_layers=2,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=128,
    )
    torch.manual_seed(77)
    base_model = V4Model(cfg, table).eval()
    base_snap = {k: v.clone() for k, v in base_model.state_dict().items()}

    # 克隆并注入 LoRA + 非零增量 + 非零 reranker 改写。
    adapted = V4Model(cfg, table).eval()
    adapted.load_state_dict(base_snap)
    lora.inject(adapted, rank=8, seed=11)
    torch.manual_seed(88)
    for name, param in adapted.named_parameters():
        if name.endswith(".lora_b") or name.startswith("decoder.reranker."):
            param.normal_(0.0, 0.08)

    base_sha = "a" * 64
    adapter_path = tmp_path / "kennen_b12.lora.safetensors"
    lora.save_adapter(adapter_path, adapted, base_sha256=base_sha, deck_id="budapest-12")

    proto_deck = _make_deck("budapest-12", "leg-kennen", "champ-k", {f"riftbound:c_{i:02d}": 3 for i in range(13)})
    expert = ArchetypeExpert.from_adapter_file(
        "kennen-budapest",
        adapter_path,
        [proto_deck],
        expected_base_sha256=base_sha,
    )
    router = ArchetypeLoRASoupRouter([expert])

    merged, decision = router.build_merged_model(base_model, proto_deck)
    assert decision.exact_snap_expert_id == "kennen-budapest"
    assert decision.alpha_0 == 0.0
    assert decision.expert_weights == {"kennen-budapest": 1.0}
    assert decision.fallback_to_base is False
    assert not lora.has_lora_adapters(merged)

    # 校验 base_model 未被原地修改。
    for k, v in base_snap.items():
        assert torch.equal(base_model.state_dict()[k], v)

    # 与官方 lora.merged_copy 做权重与前向输出逐位等价验证。
    ref_merged = lora.merged_copy(adapted)
    for k, v in ref_merged.state_dict().items():
        assert torch.equal(merged.state_dict()[k], v), f"mismatch at {k}"

    world_obs = adapt_batch(packed_world(n=10, viewer=0), device="cpu", config=cfg)
    paths = [(_v(1), _STOP), (_v(5), _p(5, viewer=0), _STOP), (_v(5), _p(6, viewer=0), _STOP)]
    seqs, offs, masks = _build_tree_csr(paths)
    tf = torch.randn(3, 28, dtype=torch.float32)
    tv = torch.tensor([True])

    enc_soup = merged.encode(world_obs)
    enc_ref = ref_merged.encode(world_obs)
    lp_soup = merged.decoder.score_log_probs(enc_soup, seqs, offs, masks, transition_feat=tf, trans_valid=tv)
    lp_ref = ref_merged.decoder.score_log_probs(enc_ref, seqs, offs, masks, transition_feat=tf, trans_valid=tv)

    assert float((enc_soup.v_pub_logit - enc_ref.v_pub_logit).abs().max().item()) == 0.0
    assert float((lp_soup - lp_ref).abs().max().item()) == 0.0

    # 错误的 base_sha256 必须硬拒绝。
    with pytest.raises(ValueError, match="base_sha256 mismatch"):
        ArchetypeExpert.from_adapter_file(
            "bad-sha",
            adapter_path,
            [proto_deck],
            expected_base_sha256="b" * 64,
        )


@torch.no_grad()
def test_lora_soup_tweaked_deck_blend_and_ood_safe_fallback(packed_world):
    """验证微调构筑双专家平滑混合、未见传奇 OOD 构筑 alpha_0 > 0.9 零负迁移回退与原位复用零残留"""
    card_ids = [f"riftbound:c_{i:02d}" for i in range(40)]
    struct_feats = np.zeros((40 + CARD_ID_OFFSET, 64), dtype=np.float32)
    for i in range(40):
        struct_feats[i + CARD_ID_OFFSET, 1] = 0.2 if i < 20 else 0.7
        struct_feats[i + CARD_ID_OFFSET, 16 if i >= 20 else 17] = 1.0
    table = load_aligned_card_features(card_ids, struct_features=struct_feats, fallback_emb_dim=32)
    embedder = DualScaleDeckEmbedder(card_ids=card_ids, card_table=table)

    cfg = V4ModelConfig.tiny(
        d_model=64,
        d_ff=128,
        nhead=4,
        encoder_layers=2,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=128,
    )
    torch.manual_seed(101)
    base_model = V4Model(cfg, table).eval()
    base_state = {k: v.clone() for k, v in base_model.state_dict().items()}

    def _build_expert(seed: int, eid: str, deck: DeckListSpec) -> ArchetypeExpert:
        m = V4Model(cfg, table).eval()
        m.load_state_dict(base_state)
        lora.inject(m, rank=8, seed=seed)
        torch.manual_seed(seed + 1000)
        for name, param in m.named_parameters():
            if name.endswith(".lora_b") or name.startswith("decoder.reranker."):
                param.normal_(0.0, 0.08)
        return ArchetypeExpert.from_adapted_model(eid, m, [deck])

    # 专家 A：卡牌 0..12（39 张）；专家 B：卡牌 7..19（39 张，与 A 有部分交集）。
    deck_a = _make_deck("proto-a", "leg-a", "champ-a", {f"riftbound:c_{i:02d}": 3 for i in range(13)})
    deck_b = _make_deck("proto-b", "leg-b", "champ-b", {f"riftbound:c_{i:02d}": 3 for i in range(7, 20)})
    exp_a = _build_expert(1, "exp-a", deck_a)
    exp_b = _build_expert(2, "exp-b", deck_b)
    router = ArchetypeLoRASoupRouter([exp_a, exp_b], embedder=embedder)

    # 1) 玩家微调牌表（在 A 基础上改换 9 张牌并混入部分 B 组件）。
    tweaked = _make_deck(
        "player-tweaked",
        "leg-a",
        "champ-a",
        {**{f"riftbound:c_{i:02d}": 3 for i in range(10)}, **{f"riftbound:c_{i:02d}": 3 for i in range(13, 16)}},
    )
    merged_tweak, dec_tweak = router.build_merged_model(base_model, tweaked)
    assert dec_tweak.fallback_to_base is False
    assert dec_tweak.exact_snap_expert_id is None
    wa = dec_tweak.expert_weights["exp-a"]
    wb = dec_tweak.expert_weights["exp-b"]
    assert 0.0 < wa < 1.0 and 0.0 < wb < wa
    assert dec_tweak.alpha_0 + wa + wb == pytest.approx(1.0, abs=1e-9)

    # 逐层校验 LoRA 线性权重与全量替换 reranker 权重的解析凸组合精度。
    check_layer = "encoder.value_head.residual.out"
    expected_w = (
        base_state[f"{check_layer}.weight"]
        + wa * (exp_a.adapter_state[f"{check_layer}.lora_b"] @ exp_a.adapter_state[f"{check_layer}.lora_a"])
        + wb * (exp_b.adapter_state[f"{check_layer}.lora_b"] @ exp_b.adapter_state[f"{check_layer}.lora_a"])
    )
    actual_w = merged_tweak.get_submodule(check_layer).weight
    assert float((actual_w - expected_w).abs().max().item()) < 1e-6

    rerank_key = "decoder.reranker.out.weight"
    expected_rr = (
        dec_tweak.alpha_0 * base_state[rerank_key]
        + wa * exp_a.adapter_state[rerank_key]
        + wb * exp_b.adapter_state[rerank_key]
    )
    assert float((merged_tweak.state_dict()[rerank_key] - expected_rr).abs().max().item()) < 1e-6

    # 2) 未见传奇远距离 OOD 构筑（使用卡牌 25..37，与专家 A/B 几乎零重合）。
    ood_deck = _make_deck(
        "unseen-legend-ood",
        "leg-unseen-99",
        "champ-unseen-99",
        {**{f"riftbound:c_{i:02d}": 3 for i in range(25, 37)}, "riftbound:c_00": 3},
    )
    merged_ood, dec_ood = router.build_merged_model(base_model, ood_deck)
    assert dec_ood.raw_alpha_0 > 0.90
    assert dec_ood.alpha_0 > 0.90
    assert dec_ood.fallback_to_base is True
    assert all(w == 0.0 for w in dec_ood.expert_weights.values())

    world_obs = adapt_batch(packed_world(n=10, viewer=0), device="cpu", config=cfg)
    paths = [(_v(1), _STOP), (_v(5), _p(5, viewer=0), _STOP), (_v(5), _p(6, viewer=0), _STOP)]
    seqs, offs, masks = _build_tree_csr(paths)
    tf = torch.randn(3, 28, dtype=torch.float32)
    tv = torch.tensor([True])

    enc_base = base_model.encode(world_obs)
    enc_ood = merged_ood.encode(world_obs)
    lp_base = base_model.decoder.score_log_probs(enc_base, seqs, offs, masks, transition_feat=tf, trans_valid=tv)
    lp_ood = merged_ood.decoder.score_log_probs(enc_ood, seqs, offs, masks, transition_feat=tf, trans_valid=tv)
    assert float((enc_ood.v_pub_logit - enc_base.v_pub_logit).abs().max().item()) < 1e-5
    assert float((lp_ood - lp_base).abs().max().item()) < 1e-5

    # 3) 验证原位 merge_into_plain 在从专家构筑切回 OOD 构筑后严格归零无残留。
    reusable = V4Model(cfg, table).eval()
    reusable.load_state_dict(base_state)
    router.merge_into_plain(reusable, base_state, router.route(deck_a))
    assert not torch.equal(reusable.state_dict()[rerank_key], base_state[rerank_key])
    router.merge_into_plain(reusable, base_state, dec_ood)
    for k, v in base_state.items():
        assert torch.equal(reusable.state_dict()[k], v), f"residue after OOD fallback at {k}"


# ---------------------------------------------------------------------------
# 三、去混淆评测：操作偏差风险分档、DRO / CVaR / BO3 与 DE 三道晋升门禁
# ---------------------------------------------------------------------------


def test_pilot_bias_risk_scorer_tiers():
    """验证零 GPU 操作偏差风险评分器准确区分 LOW / MEDIUM / HIGH 三档构筑"""
    card_ids = [f"riftbound:c_{i:02d}" for i in range(40)]
    mat = np.zeros((40, 40), dtype=np.uint16)
    for i in range(15, 25):
        for j in range(15, 25):
            if i != j:
                mat[i, j] = (1 << 2) | (1 << 11) | (1 << 12)
    syn_tbl = SynergySidecarTable(card_ids, mat)

    struct_feats = np.zeros((40 + CARD_ID_OFFSET, 64), dtype=np.float32)
    for i in range(15, 25):
        struct_feats[i + CARD_ID_OFFSET, 58] = 1.0  # 高 reaction 比例
    table = load_aligned_card_features(card_ids, struct_features=struct_feats, fallback_emb_dim=32)
    embedder = DualScaleDeckEmbedder(card_ids=card_ids, card_table=table, synergy_table=syn_tbl)

    train_deck_1 = _make_deck("train-1", "leg-1", "ch-1", {f"riftbound:c_{i:02d}": 3 for i in range(13)})
    train_deck_2 = _make_deck("train-2", "leg-2", "ch-2", {f"riftbound:c_{i:02d}": 3 for i in range(10, 23)})
    scorer = PilotBiasRiskScorer([train_deck_1, train_deck_2], embedder=embedder)

    # 1) 已知低协同训练集构筑 -> LOW。
    rep_low = scorer.score(train_deck_1)
    assert rep_low.tier is PilotBiasRiskTier.LOW
    assert rep_low.unseen_copy_ratio == 0.0
    assert rep_low.nearest_wjac == pytest.approx(1.0)

    # 2) 中度微调（改换 6 张训练集未见牌）且含高协同/反应组件的新构筑 -> MEDIUM。
    med_deck = _make_deck(
        "tweaked-combo",
        "leg-2",
        "ch-2",
        {
            **{f"riftbound:c_{i:02d}": 3 for i in range(15, 23)},
            "riftbound:c_10": 3,
            "riftbound:c_11": 3,
            "riftbound:c_12": 3,
            "riftbound:c_23": 3,
            "riftbound:c_24": 3,
        },
    )
    rep_med = scorer.score(med_deck)
    assert rep_med.tier is PilotBiasRiskTier.MEDIUM
    assert rep_med.synergy_complexity > 0.3

    # 3) 未见传奇 + 大量新牌 OOD 构筑 -> HIGH（强制禁止仅凭冻结主网淘汰）。
    high_deck = _make_deck(
        "unseen-ood",
        "leg-new",
        "ch-new",
        {f"riftbound:c_{i:02d}": 3 for i in range(26, 39)},
    )
    rep_high = scorer.score(high_deck)
    assert rep_high.tier is PilotBiasRiskTier.HIGH
    assert rep_high.unseen_copy_ratio > 0.9
    assert rep_high.recommended_action == "trigger_tta_or_search_calibration_before_pruning"


def test_meta_deconfounded_report_dro_cvar_bo3_and_rank_reversal():
    """验证精确 L1-ball DRO、加权 CVaR、BO3 换备解析公式及冻结/适应榜首反转检测"""
    # 5 套主流环境：胜率 [0.70, 0.60, 0.55, 0.45, 0.30]，权重 [0.25, 0.25, 0.20, 0.20, 0.10]。
    wrs = [0.70, 0.60, 0.55, 0.45, 0.30]
    wts = [0.25, 0.25, 0.20, 0.20, 0.10]
    exp_wr = sum(w * p for w, p in zip(wrs, wts, strict=True))

    # rho=0 -> 期望胜率；rho=2 -> 最差对阵；rho=0.20 -> 从 0.70 转移 0.10 概率至 0.30。
    assert compute_l1_dro_lower_bound(wrs, wts, rho=0.0) == pytest.approx(exp_wr, abs=1e-9)
    assert compute_l1_dro_lower_bound(wrs, wts, rho=2.0) == pytest.approx(0.30, abs=1e-9)
    assert compute_l1_dro_lower_bound(wrs, wts, rho=0.20) == pytest.approx(exp_wr - 0.10 * (0.70 - 0.30), abs=1e-9)

    # 加权 CVaR_0.25：最差 0.10 质量为 0.30，再取 0.15 质量为 0.45 -> (0.10*0.30 + 0.15*0.45)/0.25 = 0.39。
    assert compute_weighted_cvar(wrs, wts, alpha=1.0) == pytest.approx(exp_wr, abs=1e-9)
    assert compute_weighted_cvar(wrs, wts, alpha=0.25) == pytest.approx(0.39, abs=1e-9)

    # BO3 解析公式验证。
    assert bo3_match_winrate(0.60, 0.60) == pytest.approx(3 * 0.60**2 - 2 * 0.60**3, abs=1e-9)
    assert bo3_match_winrate(0.45, 0.60) > bo3_match_winrate(0.45, 0.45)

    # 模拟“简单中速卡组（冻结 0.53 / 适应 0.54）” vs “高操作门槛组合技（冻结 0.46 / 适应 0.59）”。
    simple_entries = [
        MatchupEvalEntry("meta-1", 0.35, frozen_winrate=0.55, adapted_winrate=0.56, bo3_post_sideboard_winrate=0.56),
        MatchupEvalEntry("meta-2", 0.35, frozen_winrate=0.52, adapted_winrate=0.53, bo3_post_sideboard_winrate=0.54),
        MatchupEvalEntry("meta-3", 0.30, frozen_winrate=0.52, adapted_winrate=0.53, bo3_post_sideboard_winrate=0.52),
    ]
    combo_entries = [
        MatchupEvalEntry("meta-1", 0.35, frozen_winrate=0.45, adapted_winrate=0.62, bo3_post_sideboard_winrate=0.65),
        MatchupEvalEntry("meta-2", 0.35, frozen_winrate=0.48, adapted_winrate=0.60, bo3_post_sideboard_winrate=0.62),
        MatchupEvalEntry("meta-3", 0.30, frozen_winrate=0.45, adapted_winrate=0.54, bo3_post_sideboard_winrate=0.58),
    ]
    rep_simple = MetaDeconfoundedReport.from_matchups("simple-midrange", simple_entries, ood_winrate=0.52)
    rep_combo = MetaDeconfoundedReport.from_matchups("complex-combo", combo_entries, ood_winrate=0.55)

    assert rep_combo.frozen_expected_winrate < rep_simple.frozen_expected_winrate
    assert rep_combo.adapted_expected_winrate > rep_simple.adapted_expected_winrate
    assert rep_combo.delta_tta > 0.10
    assert rep_combo.dro_lower_bound <= rep_combo.adapted_expected_winrate
    assert rep_combo.cvar_lower_bound <= rep_combo.adapted_expected_winrate
    assert rep_combo.bo3_expected_match_winrate is not None
    assert rep_combo.bo3_expected_match_winrate > rep_combo.adapted_expected_winrate
    assert detect_pilot_bias_rank_reversal([rep_simple, rep_combo]) is True
    assert rep_combo.to_dict()["deck_id"] == "complex-combo"


def test_de_promotion_three_gates():
    """验证 DE 克星晋升 P4 蒸馏教师池的三道门禁：拦截过拟合克星，放行真上限专精"""
    # 1) 真上限专精：三道门禁全部通过。
    good = evaluate_de_promotion_gates(
        DePromotionInput(
            deck_id="budapest-12",
            mirror_winrate=0.604,
            mirror_lb95=0.552,
            panel_gain_pp=3.57,
            panel_gain_lb95_pp=1.40,
            holdout_anchor_diffs_pp=(0.85, 0.42),
        )
    )
    assert good.promoted is True
    assert good.gate1_mirror_pass and good.gate2_panel_pass and good.gate3_holdout_pass
    assert good.failed_reasons == ()

    # 2) 针对母本漏洞过拟合的畸形克星：镜像和面板高，但在未见锚点 2 倒退 -> 门禁 3 硬拦截！
    overfit_exploiter = evaluate_de_promotion_gates(
        DePromotionInput(
            deck_id="de-overfit",
            mirror_winrate=0.630,
            mirror_lb95=0.580,
            panel_gain_pp=2.80,
            panel_gain_lb95_pp=0.90,
            holdout_anchor_diffs_pp=(0.50, -1.10),
        )
    )
    assert overfit_exploiter.promoted is False
    assert overfit_exploiter.gate1_mirror_pass is True
    assert overfit_exploiter.gate2_panel_pass is True
    assert overfit_exploiter.gate3_holdout_pass is False
    assert len(overfit_exploiter.failed_reasons) == 1 and "gate3_holdout_failed" in overfit_exploiter.failed_reasons[0]

    # 3) 门禁 1 镜像未达 52% 或 LB95 <= 50%，门禁 2 面板未达 +2pp，或外部锚点不足 2 个均拦截。
    weak = evaluate_de_promotion_gates(
        DePromotionInput(
            deck_id="manila-kennen",
            mirror_winrate=0.515,
            mirror_lb95=0.495,
            panel_gain_pp=0.86,
            panel_gain_lb95_pp=-0.30,
            holdout_anchor_diffs_pp=(0.20,),
        )
    )
    assert weak.promoted is False
    assert not weak.gate1_mirror_pass and not weak.gate2_panel_pass and not weak.gate3_holdout_pass
    assert len(weak.failed_reasons) == 3
