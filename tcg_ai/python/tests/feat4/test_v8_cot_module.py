"""V8.5 结构化思维链（cot_v8）与 V8.0/V8.1 探针（v8_probe）单元测试。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.common.features.batch import FEAT4_COLUMNS, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.cot_v8 import (
    NUM_OPP_THREAT_DIMS,
    OPP_THREAT_NAMES,
    PLAN_SLOTS,
    BeliefPlanCoTWrapper,
    CoTConfig,
    GateMode,
    GateReason,
    PlanVerb,
    StanceKind,
    compute_cot_losses,
)
from tcg_ai.common.models.policy import V4Model
from tcg_ai.games.riftbound.evaluation.v8_probe import (
    compute_binary_auc,
    compute_brier,
    evaluate_counterfactual_faithfulness,
    run_smoke_probe,
    split_games_no_leakage,
)


def _make_multi_mode_batch() -> tuple[dict, dict, np.ndarray, dict, np.ndarray, np.ndarray]:
    """构造 4 帧公开批次：ShowdownFocus / SpellPriority / 高危主阶段 / 低风险非门控主阶段"""
    n_frames = 4
    n_tok = 10
    bucket = 64
    glob = np.zeros((n_frames, 19), dtype=np.int64)
    players = np.zeros((2 * n_frames, 33), dtype=np.int64)
    headers = np.zeros((n_frames * n_tok, 5), dtype=np.int64)
    entities = np.zeros((n_frames * n_tok, 39), dtype=np.int64)
    entities[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
    entities[:, 38] = 1
    rel = np.zeros(n_frames * n_tok * n_tok, dtype=np.uint16)
    pages = np.zeros((n_frames, 4), dtype=np.uint64)
    page_keys = np.zeros((n_frames * n_tok, 4), dtype=np.uint64)
    frames = np.zeros((n_frames, 10), dtype=np.uint64)

    # 帧 0: Mode A · ShowdownFocus（空链交锋窗，含 Pass + Play）
    glob[0, [0, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [4, 1, 1, 5, 1, 0, 3, 1, 1, 0]
    players[0, :13] = [1, 4, 8, 4, 0, 0, 4, 3, 3, 0, 28, 1, 0]
    players[1, :13] = [0, 4, 8, 4, 0, 0, 4, 2, 2, 2, 28, 1, 0]

    # 帧 1: Mode A · SpellPriority（连锁响应窗，含 Pass + Play）
    glob[1, [0, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [5, 0, 1, 5, 3, 2, -1, -1, -1, 1]
    players[2, :13] = [1, 6, 8, 2, 0, 0, 5, 3, 4, 0, 24, 3, 0]
    players[3, :13] = [0, 6, 8, 2, 0, 0, 5, 2, 3, 3, 24, 3, 1]

    # 帧 2: Mode B · 高危主阶段（对手留 3 费且握 2 暗手 + 盖伏）
    glob[2, [0, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [6, 1, 1, 5, 0, 0, -1, -1, -1, 0]
    players[4, :13] = [1, 5, 8, 3, 0, 0, 6, 5, 4, 0, 20, 4, 0]
    players[5, :13] = [0, 5, 8, 3, 0, 0, 6, 3, 2, 2, 20, 4, 1]

    # 帧 3: 低风险非门控主阶段（对手 0 费、0 暗手、0 盖牌、距胜 6 分、仅 1 个非资源动作族 + EndTurn）
    glob[3, [0, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [2, 1, 1, 5, 0, 0, -1, -1, -1, 0]
    players[6, :13] = [1, 2, 8, 6, 0, 0, 3, 2, 3, 0, 32, 0, 0]
    players[7, :13] = [0, 2, 8, 6, 0, 0, 3, 0, 0, 0, 32, 0, 0]

    for f in range(n_frames):
        t0 = f * n_tok
        headers[t0 : t0 + 3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
        headers[t0 + 3] = [4, 5, 0, 0, 1]
        for k in range(4, n_tok):
            headers[t0 + k] = [10, 0, 0, 0, (f + k) % 13]
            entities[t0 + k, 0] = k - 2
            entities[t0 + k, 8] = int(k < 7)
        pages[f] = [f, t0, n_tok, bucket]
        for k in range(n_tok):
            page_keys[t0 + k] = [0, 100 + f, k, 1]
        frames[f] = [0, 100 + f, 1, t0, n_tok, n_tok, bucket, f * n_tok * n_tok, f, 1]

    per_frame_paths = [
        # 帧 0: Pass, Play(4), Reveal(5)
        [
            [[0, 1, 0, 0], [0, 0, 0, 0]],
            [[0, 5, 0, 0], [1, 4, 0, 100], [0, 0, 0, 0]],
            [[0, 9, 0, 0], [1, 5, 0, 100], [0, 0, 0, 0]],
        ],
        # 帧 1: Pass, Play(4)
        [[[0, 1, 0, 0], [0, 0, 0, 0]], [[0, 5, 0, 0], [1, 4, 0, 101], [0, 0, 0, 0]]],
        # 帧 2: EndTurn, Play(4), Move(5), Activate(6)
        [
            [[0, 2, 0, 0], [0, 0, 0, 0]],
            [[0, 5, 0, 0], [1, 4, 0, 102], [0, 0, 0, 0]],
            [[0, 10, 0, 0], [1, 5, 0, 102], [0, 0, 0, 0]],
            [[0, 15, 0, 0], [1, 6, 0, 102], [0, 0, 0, 0]],
        ],
        # 帧 3: EndTurn, Play(4)（仅 1 非资源家族，且无 trans 分叉）
        [[[0, 2, 0, 0], [0, 0, 0, 0]], [[0, 5, 0, 0], [1, 4, 0, 103], [0, 0, 0, 0]]],
    ]
    seq_syms: list[list[int]] = []
    seq_offs = [0]
    mask_syms: list[list[int]] = []
    mask_offs = [0]
    frame_offs = [0]
    trans_rows: list[np.ndarray] = []
    for f, paths in enumerate(per_frame_paths):
        first_syms = [p[0] for p in paths]
        for c_i, path in enumerate(paths):
            seq_syms.extend(path)
            seq_offs.append(len(seq_syms))
            for pos, sym in enumerate(path):
                allowed = first_syms if pos == 0 else [sym]
                mask_syms.extend(allowed)
                mask_offs.append(len(mask_syms))
            row = np.zeros(28, dtype=np.float32)
            row[23] = 1.0
            if f != 3:
                row[15] = 0.2 * c_i
            trans_rows.append(row)
        frame_offs.append(len(seq_offs) - 1)

    unsigned = {"frames", "pages", "page_keys", "bucket_counts"}
    obs = {
        key: np.empty((0, len(cols)), dtype=np.uint64 if key in unsigned else np.int64)
        for key, cols in FEAT4_COLUMNS.items()
        if key != "symbols"
    }
    obs.update(
        {
            "abi": "feat4",
            "frames": frames,
            "bucket_counts": np.array([[bucket, n_frames]], dtype=np.uint64),
            "global": glob,
            "global_player": players,
            "token_header": headers,
            "entity_dyn": entities,
            "rel_bitmask_u16": rel,
            "pages": pages,
            "page_keys": page_keys,
        }
    )
    seqs = {"symbols": np.asarray(seq_syms, dtype=np.uint64), "offsets": np.asarray(seq_offs, dtype=np.uint64)}
    masks = {"symbols": np.asarray(mask_syms, dtype=np.uint64), "offsets": np.asarray(mask_offs, dtype=np.uint64)}
    return (
        obs,
        seqs,
        np.asarray(frame_offs, dtype=np.int64),
        masks,
        np.stack(trans_rows, axis=0),
        np.ones(n_frames, dtype=np.bool_),
    )


def test_zero_drift_real_u13723_architecture_fp32_and_bf16():
    """包裹真实 u13723 规格 V4Model（transition_dim=28, value_head_residual_dim=128）第 0 步逐位零漂移"""
    torch.manual_seed(42)
    cfg = V4ModelConfig.tiny(transition_dim=28, value_head_residual_dim=128, card_id_dropout=0.0)
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=1024)
    base_model = V4Model(cfg, table).eval()
    # 模拟已唤醒重排头与 128d 公开价值残差头。
    with torch.no_grad():
        base_model.decoder.reranker.out.weight.normal_(std=0.2)
        base_model.encoder.value_head.residual.out.weight.normal_(std=0.1)
        base_model.encoder.value_head.residual.out.bias.fill_(0.05)

    wrapper = BeliefPlanCoTWrapper(base_model, CoTConfig()).eval()
    obs, seqs, f_offs, masks, trans_feat, trans_valid = _make_multi_mode_batch()
    batch = adapt_batch(obs, device=torch.device("cpu"), config=cfg)

    for use_bf16 in (False, True):
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            ref_world = base_model.encode(batch)
            ref_scores = base_model.score_actions(
                batch,
                seqs,
                f_offs,
                masks,
                transition_feat=trans_feat,
                trans_valid=trans_valid,
            )
            for force_gate, disable_gate in ((False, False), (True, False), (False, True)):
                out = wrapper(
                    batch,
                    sequences=seqs,
                    frame_offsets=f_offs,
                    masks=masks,
                    transition_feat=trans_feat,
                    trans_valid=trans_valid,
                    force_gate=force_gate,
                    disable_gate=disable_gate,
                )
                assert out.log_pi_final is not None and out.delta_cot is not None
                assert float((out.log_pi_final - ref_scores.log_pi).abs().max().item()) == 0.0
                assert float((out.v_pub_logit_final - ref_world.v_pub_logit).abs().max().item()) == 0.0
                assert float(out.delta_cot.abs().max().item()) == 0.0
                assert float(out.v_cot_delta.abs().max().item()) == 0.0


def test_gate_modes_and_non_gated_frames_stay_strictly_zero():
    """验证交锋窗触发 Mode A、高危主阶段触发 Mode B，且非门控帧在非零适配权重下仍严格零增量"""
    torch.manual_seed(7)
    cfg = V4ModelConfig.tiny(
        d_model=64,
        nhead=4,
        d_ff=128,
        encoder_layers=2,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=32,
    )
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=1024)
    base_model = V4Model(cfg, table).eval()
    # 设低熵阈值远大于 log(2)，确保帧 3 不会因随机初值熵误触发。
    cot_cfg = CoTConfig(gate=CoTConfig().gate.__class__(entropy_threshold=1.2))
    wrapper = BeliefPlanCoTWrapper(base_model, cot_cfg).eval()
    with torch.no_grad():
        wrapper.cot_rerank.out.weight.normal_(std=1.2)
        wrapper.cot_value.out.weight.normal_(std=0.6)
        wrapper.cot_value.out.bias.fill_(0.3)

    obs, seqs, f_offs, masks, trans_feat, trans_valid = _make_multi_mode_batch()
    batch = adapt_batch(obs, device=torch.device("cpu"), config=cfg)

    with torch.no_grad():
        out = wrapper(
            batch,
            sequences=seqs,
            frame_offsets=f_offs,
            masks=masks,
            transition_feat=trans_feat,
            trans_valid=trans_valid,
        )

    assert out.gate.active.tolist() == [True, True, True, False]
    assert out.gate.mode.tolist() == [
        int(GateMode.MODE_A_SHOWDOWN_CHAIN),
        int(GateMode.MODE_A_SHOWDOWN_CHAIN),
        int(GateMode.MODE_B_MAIN),
        int(GateMode.SKIP),
    ]
    assert bool(out.gate.reason_mask[0].item() & int(GateReason.MODE_A_SHOWDOWN_CHAIN))
    assert bool(out.gate.reason_mask[0].item() & int(GateReason.MODE_A_HAS_RESPONSE_WITH_PASS))
    assert bool(out.gate.reason_mask[1].item() & int(GateReason.MODE_A_CONCEALED_PRESENT))
    assert bool(out.gate.reason_mask[2].item() & int(GateReason.MODE_B_OPP_OPEN_RES_HAND))
    assert out.gate.reason_mask[3].item() == int(GateReason.NONE)

    # 非门控帧（帧 3）严格零增量，门控帧（0/1/2）产生真实非零修正。
    assert out.delta_cot is not None and out.log_pi_final is not None and out.base_scores is not None
    f3_a, f3_b = int(f_offs[3]), int(f_offs[4])
    assert float(out.delta_cot[f3_a:f3_b].abs().max().item()) == 0.0
    assert float((out.log_pi_final[f3_a:f3_b] - out.base_scores.log_pi[f3_a:f3_b]).abs().max().item()) == 0.0
    assert float(out.v_cot_delta[3].abs().item()) == 0.0
    assert float((out.v_pub_logit_final[3] - out.base_world.v_pub_logit[3]).abs().item()) == 0.0
    assert float(out.delta_cot[:f3_a].abs().max().item()) > 0.0
    assert float(out.v_cot_delta[:3].abs().max().item()) > 0.0


def test_counterfactual_override_and_coach_export():
    """非零权重下反事实篡改 `[OPP_READ]` 真实驱动 `[STANCE]`、`[BRANCH_PLAN]` 与 `<ACT>` 分布变化"""
    torch.manual_seed(19)
    cfg = V4ModelConfig.tiny(
        d_model=64,
        nhead=4,
        d_ff=128,
        encoder_layers=2,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=32,
    )
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=1024)
    wrapper = BeliefPlanCoTWrapper(V4Model(cfg, table).eval(), CoTConfig()).eval()
    with torch.no_grad():
        wrapper.cot_rerank.out.weight.normal_(std=3.0)
        wrapper.cot_value.out.weight.normal_(std=1.0)
        wrapper.stance_budget.stance_out.weight.normal_(std=2.0)
        wrapper.branch_plan.verb_head.weight.normal_(std=2.0)

    obs, seqs, f_offs, masks, trans_feat, trans_valid = _make_multi_mode_batch()
    batch = adapt_batch(obs, device=torch.device("cpu"), config=cfg)

    cf = evaluate_counterfactual_faithfulness(
        wrapper,
        batch,
        seqs,
        f_offs,
        masks,
        transition_feat=trans_feat,
        trans_valid=trans_valid,
        force_gate=True,
    )
    assert cf.num_frames == 4
    assert cf.stance_or_plan_change_rate > 0.0
    assert cf.act_tv_distance > 1e-3

    with torch.no_grad():
        out = wrapper(
            batch,
            sequences=seqs,
            frame_offsets=f_offs,
            masks=masks,
            transition_feat=trans_feat,
            trans_valid=trans_valid,
            force_gate=True,
        )
    traces = wrapper.export_coach_trace(out)
    assert len(traces) == 4
    required_keys = {
        "gate_active",
        "gate_mode",
        "gate_reason_mask",
        "public_risk_score",
        "opp_threat_probs",
        "stance",
        "stance_probs",
        "reserve_bucket",
        "plan_root",
        "plan_if_pass",
        "plan_if_disrupt",
        "cot_branch_divergence",
        "v_pub_base_prob",
        "v_pub_cot_prob",
    }
    for row in traces:
        assert required_keys.issubset(row.keys())
        assert set(row["opp_threat_probs"].keys()) == set(OPP_THREAT_NAMES)
        assert row["stance"] in {s.name for s in StanceKind}
        assert row["plan_root"]["verb"] in {v.name for v in PlanVerb}
        assert len(row["plan_if_pass"]) == 2
        assert 0.0 <= row["cot_branch_divergence"] <= 1.0


def test_multitask_cot_gradients_and_scheduled_sampling():
    """验证完整并行教师强制与 Scheduled Sampling 均可稳定回传有限梯度至全部 V8.5 子模块"""
    torch.manual_seed(123)
    cfg = V4ModelConfig.tiny(
        d_model=32,
        nhead=4,
        d_ff=64,
        encoder_layers=1,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=16,
    )
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=1024)
    wrapper = BeliefPlanCoTWrapper(V4Model(cfg, table), CoTConfig(rerank_hidden_dim=32, value_hidden_dim=32))
    obs, seqs, f_offs, masks, trans_feat, trans_valid = _make_multi_mode_batch()
    batch = adapt_batch(obs, device=torch.device("cpu"), config=cfg)

    opt = torch.optim.AdamW(wrapper.cot_parameters(), lr=1e-2)
    b = 4
    n_cands = int(f_offs[-1])
    act_probs = torch.zeros(n_cands, dtype=torch.float32)
    for i in range(b):
        a, z = int(f_offs[i]), int(f_offs[i + 1])
        act_probs[a:z] = 1.0 / (z - a)

    for tf_prob in (1.0, 0.5):
        opt.zero_grad(set_to_none=True)
        out = wrapper(
            batch,
            sequences=seqs,
            frame_offsets=f_offs,
            masks=masks,
            transition_feat=trans_feat,
            trans_valid=trans_valid,
            force_gate=True,
            teacher_stance=torch.tensor([0, 2, 3, 4]),
            teacher_reserve=torch.tensor([0, 1, 2, 3]),
            teacher_plan_verbs=torch.full((b, PLAN_SLOTS), int(PlanVerb.PLAY), dtype=torch.long),
            teacher_plan_ptrs=torch.tensor([[4, 5, -1, 6]] * b, dtype=torch.long),
            teacher_forcing_prob=tf_prob,
            detach_base_for_cot=True,
        )
        loss, metrics = compute_cot_losses(
            out,
            opp_threat_targets=torch.ones((b, NUM_OPP_THREAT_DIMS)),
            stance_targets=torch.tensor([0, 2, 3, 4]),
            reserve_targets=torch.tensor([0, 1, 2, 3]),
            plan_verb_targets=torch.full((b, PLAN_SLOTS), int(PlanVerb.PLAY), dtype=torch.long),
            plan_ptr_targets=torch.tensor([[4, 5, -1, 6]] * b, dtype=torch.long),
            act_teacher_probs=act_probs,
            value_targets=torch.tensor([0.8, 0.2, 0.6, 0.5]),
        )
        assert torch.isfinite(loss) and metrics["loss_total"] > 0.0
        loss.backward()
        opt.step()

    # 经过 2 步更新后，零初始化输出层均应成功被唤醒并具备非零梯度与权重。
    assert wrapper.cot_rerank.out.weight.abs().max().item() > 0.0
    assert wrapper.cot_value.out.weight.abs().max().item() > 0.0
    assert wrapper.window_residual.proj.weight.abs().max().item() > 0.0


def test_v8_probe_metrics_split_and_smoke_pipeline():
    """检验 AUC/Brier 数学口径、整局无泄漏切分与 `--smoke` 全链路"""
    assert compute_binary_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert compute_binary_auc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert compute_binary_auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert compute_binary_auc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])) is None
    assert compute_brier(np.array([0, 1]), np.array([0.2, 0.8])) == pytest.approx(0.04)

    gids = [f"g{i // 3}" for i in range(30)]
    tr, va = split_games_no_leakage(gids, val_ratio=0.2, seed=9)
    assert set(gids[i] for i in tr).isdisjoint(set(gids[i] for i in va))
    assert len(tr) + len(va) == 30
    with pytest.raises(ValueError, match="at least 2 distinct"):
        split_games_no_leakage(["only_one", "only_one"])

    summary = run_smoke_probe(seed=20261225)
    v80 = summary["v80_probe"]
    v81 = summary["v81_counterfactual"]
    assert v80["game_split_disjoint"] is True
    assert len(v80["per_dim"]) == NUM_OPP_THREAT_DIMS
    assert v80["core_probe_auc_mean"] >= 0.72
    assert v80["core_auc_gain_mean"] >= 0.05
    assert v80["passed_go_gate"] is True
    assert v81["num_frames"] > 0
    assert v81["stance_or_plan_change_rate"] >= 0.30
    assert v81["act_flip_rate"] >= 0.12
    assert v81["passed_go_gate"] is True


def test_real_bridge_e5_hidden_permutation_zero_leakage(ext):
    """在真实 Rust 桥 17 世界暗区置换下验证 V8.5 全段输出 `max_abs_diff == 0.0`"""
    data_dir = os.environ.get("TCG_DATA_DIR")
    if not data_dir or not Path(data_dir).is_dir():
        pytest.skip("未配置 TCG_DATA_DIR，跳过实包 17 世界 E5 置换回归")
    from tcg_ai.common.assets import asset_path
    from tcg_ai.common.assets import decks_dir as tournament_decks_dir

    pack_path = str(asset_path("main_pack"))
    decks_dir = str(tournament_decks_dir())
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        17,
        known_to_viewer=True,
        enable_privileged=True,
        enable_transition=True,
        payment_version=2,
        fold_equivalent_runes=True,
        suppress_basic_runes=True,
    )
    pool.reset_slots([(0, 0, 1, 20261225)], first_seat=0)
    for _ in range(2):
        pool.step([(0, pool.encode(0, "set", []))])
    # 推进掉起手单选强制步，确保落到真实多候选主阶段或交锋决策帧后再裂出 17 个暗区世界。
    for _ in range(16):
        probe = pool.observe_and_legal_batch([0], limit=4096)
        assert not probe["errors"]
        if len(probe["model_slots"]) == 1:
            break
        assert len(probe["forced_slots"]) == 1
        pool.step([(0, probe["forced_paths"][0])])
    pool.diagnostic_worlds(0, list(range(16)))
    slots = list(range(17))
    priv = pool.observe_privileged_for_slots(slots, 40)
    worlds = np.split(priv["cards"], priv["offsets"][1:-1].astype(int))
    opp_hands = {w[(w[:, 1] == 0) & (w[:, 2] == 0), 0].tobytes() for w in worlds}
    assert len(opp_hands) > 1

    cfg = V4ModelConfig.tiny(
        d_model=64,
        nhead=4,
        d_ff=128,
        encoder_layers=2,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=32,
    )
    table = load_aligned_card_features(
        list(pool.card_ids),
        fallback_emb_dim=1024,
        struct_features=pool.card_struct_features(),
    )
    torch.manual_seed(99)
    wrapper = BeliefPlanCoTWrapper(V4Model(cfg, table).eval(), CoTConfig()).eval()
    with torch.no_grad():
        wrapper.cot_rerank.out.weight.normal_(std=0.8)
        wrapper.cot_value.out.weight.normal_(std=0.5)
        wrapper.window_residual.proj.weight.normal_(std=0.1)

    ref_out = None
    for slot in slots:
        b = pool.observe_and_legal_batch([slot], limit=4096)
        assert not b["errors"]
        wb = adapt_batch(b["observation"], device=torch.device("cpu"), config=cfg)
        with torch.no_grad():
            out = wrapper(
                wb,
                sequences=b["sequences"],
                frame_offsets=b["frame_offsets"],
                masks=b["masks"],
                transition_feat=b["transition_feat"],
                trans_valid=b["trans_valid"],
                force_gate=True,
            )
        assert out.log_pi_final is not None
        if ref_out is None:
            ref_out = out
            continue
        # 同批宽逐世界比对消除 CPU BLAS 分块尾差，验证 17 暗区世界逐位零泄露。
        for cur, ref in (
            (out.opp_threat_logits, ref_out.opp_threat_logits),
            (out.stance_logits, ref_out.stance_logits),
            (out.reserve_logits, ref_out.reserve_logits),
            (out.plan.verb_logits, ref_out.plan.verb_logits),
            (out.plan.ptr_logits, ref_out.plan.ptr_logits),
            (out.v_pub_logit_final, ref_out.v_pub_logit_final),
            (out.log_pi_final, ref_out.log_pi_final),
        ):
            assert float((cur - ref).abs().max().item()) == 0.0
