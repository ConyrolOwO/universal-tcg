"""V8.5 三阶段思维链训练编排器（CoTTrainer）全链路回归测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.common.features.batch import FEAT4_COLUMNS, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.cot_v8 import (
    ABLATION_MODES,
    NUM_OPP_THREAT_DIMS,
    PLAN_SLOTS,
    WIRE_VERB_TO_PLAN_VERB,
    BeliefPlanCoTWrapper,
    CoTConfig,
    PlanVerb,
    StanceKind,
    count_false_pass_plan_labels,
    map_wire_verb_to_plan_verb,
)
from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.training.cot_trainer import (
    COT_LEGACY_SHARD_SNAPSHOT_VERSION,
    COT_SHARD_SNAPSHOT_VERSION,
    CoTBatch,
    CoTTrainConfig,
    CoTTrainer,
    _legal_root_plan_pairs,
    _load_cot_shard_batches,
    compute_flip_quality_from_probs,
    compute_honest_opp_read_auc,
    cosine_scheduled_sampling_prob,
    evaluate_branch_value_diagnostics,
    load_cot_adapter,
    save_cot_adapter,
)


def _build_synthetic_cot_batch(
    cfg: V4ModelConfig,
    *,
    num_frames: int = 16,
    seed: int = 20261225,
    abstained_fraction: float = 0.0,
    distinct_entity_slots: bool = False,
) -> CoTBatch:
    """构造含可学公开实体威胁线索、双分支标签与成对反事实标签的合成 `CoTBatch`"""
    rng = np.random.default_rng(seed)
    n_tok = 10
    bucket = 64

    glob = np.zeros((num_frames, 19), dtype=np.int64)
    players = np.zeros((2 * num_frames, 33), dtype=np.int64)
    headers = np.zeros((num_frames * n_tok, 5), dtype=np.int64)
    entities = np.zeros((num_frames * n_tok, 39), dtype=np.int64)
    entities[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
    entities[:, 38] = 1
    rel = np.zeros(num_frames * n_tok * n_tok, dtype=np.uint16)
    pages = np.zeros((num_frames, 4), dtype=np.uint64)
    page_keys = np.zeros((num_frames * n_tok, 4), dtype=np.uint64)
    frames = np.zeros((num_frames, 10), dtype=np.uint64)

    opp_targets = np.zeros((num_frames, NUM_OPP_THREAT_DIMS), dtype=np.float32)
    cf_opp = np.zeros((num_frames, NUM_OPP_THREAT_DIMS), dtype=np.float32)
    stance_targets = np.zeros(num_frames, dtype=np.int64)
    cf_stance = np.zeros(num_frames, dtype=np.int64)
    reserve_targets = np.zeros(num_frames, dtype=np.int64)
    cf_reserve = np.zeros(num_frames, dtype=np.int64)
    plan_verbs = np.zeros((num_frames, PLAN_SLOTS), dtype=np.int64)
    plan_ptrs = np.zeros((num_frames, PLAN_SLOTS), dtype=np.int64)
    cf_plan_verbs = np.zeros((num_frames, PLAN_SLOTS), dtype=np.int64)
    cf_plan_ptrs = np.zeros((num_frames, PLAN_SLOTS), dtype=np.int64)
    val_targets = np.zeros(num_frames, dtype=np.float32)
    cf_val = np.zeros(num_frames, dtype=np.float32)
    abstained = np.zeros(num_frames, dtype=np.bool_)

    seq_syms: list[list[int]] = []
    seq_offs = [0]
    mask_syms: list[list[int]] = []
    mask_offs = [0]
    frame_offs = [0]
    trans_rows: list[np.ndarray] = []
    act_probs_list: list[float] = []
    cf_act_probs_list: list[float] = []

    n_abs = int(round(num_frames * abstained_fraction))
    if n_abs > 0:
        abstained[:n_abs] = True

    for f in range(num_frames):
        is_abstained = bool(abstained[f])
        is_showdown = (f % 2) == 0
        high_threat = (f % 2) == 1
        if is_abstained:
            # 弃权帧模拟暗区高度模糊的公开状态（中档资源、中性目标），便于验证不确定度感知反幻觉正则。
            opp_res = 2
            opp_hand = 3
        else:
            opp_res = 3 if high_threat else 1
            opp_hand = 2 if high_threat else 1

        glob[f, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [
            9 if is_abstained else 4 + (f % 5),
            1,
            0 if is_showdown else 1,
            1,
            5,
            1 if is_showdown else 0,
            1 if is_showdown else 0,
            3 if is_showdown else -1,
            1 if is_showdown else -1,
            1 if is_showdown else -1,
            1 if is_showdown else 0,
        ]
        players[2 * f, :13] = [1, 5, 8, 3, 0, 0, 5, 4, 4, 0, 24, 2, 0]
        players[2 * f + 1, :13] = [
            0,
            5,
            8,
            3,
            0,
            0,
            5,
            opp_res,
            opp_hand,
            opp_hand,
            24,
            2,
            0 if is_abstained else int(high_threat),
        ]

        t0 = f * n_tok
        headers[t0 : t0 + 3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
        headers[t0 + 3] = [4, 5, 0, 0, 1]
        for k in range(4, n_tok):
            headers[t0 + k] = [
                10,
                0,
                (k - 4) if distinct_entity_slots else 0,
                0,
                (13 if is_abstained else (2 + 5 * int(high_threat) + k) % 14),
            ]
            if distinct_entity_slots:
                entities[t0 + k, 0] = (k - 3) * 3
                entities[t0 + k, 1] = k - 3
                entities[t0 + k, 2] = int(k == 5) * 4
            else:
                entities[t0 + k, 0] = 4 if is_abstained else (6 if high_threat else 2)
            entities[t0 + k, 8] = int(k < 7)
            entities[t0 + k, 13] = 0 if is_abstained else int(k == 9 and high_threat)

        pages[f] = [f, t0, n_tok, bucket]
        for k in range(n_tok):
            page_keys[t0 + k] = [0, f + 1, k, 1]
        frames[f] = [0, f + 1, 1, t0, n_tok, n_tok, bucket, f * n_tok * n_tok, f, 1]

        opp_targets[f] = 0.5 if is_abstained else (1.0 if high_threat else 0.0)
        cf_opp[f] = 0.0 if high_threat else 1.0

        # 低威胁偏强攻推进，高威胁偏留费试探/防守，反事实标签严格对偶。
        if high_threat:
            stance_targets[f] = int(StanceKind.HOLD_AND_PROTECT)
            cf_stance[f] = int(StanceKind.TEMPO_CONTEST)
            reserve_targets[f] = 2
            cf_reserve[f] = 0
            plan_verbs[f] = [
                int(PlanVerb.PASS_BAIT),
                int(PlanVerb.PLAY),
                int(PlanVerb.HOLD_DEFEND),
                int(PlanVerb.HOLD_DEFEND),
            ]
            plan_ptrs[f] = [-1, 4, -1, -1]
            cf_plan_verbs[f] = [
                int(PlanVerb.MOVE),
                int(PlanVerb.PLAY),
                int(PlanVerb.MOVE),
                int(PlanVerb.PASS_BAIT),
            ]
            cf_plan_ptrs[f] = [5, 4, 6, -1]
            val_targets[f] = 0.25
            cf_val[f] = 0.78
            p_act = [0.85, 0.10, 0.05]
            p_cf = [0.05, 0.10, 0.85]
        else:
            stance_targets[f] = int(StanceKind.TEMPO_CONTEST)
            cf_stance[f] = int(StanceKind.HOLD_AND_PROTECT)
            reserve_targets[f] = 0
            cf_reserve[f] = 2
            plan_verbs[f] = [
                int(PlanVerb.MOVE),
                int(PlanVerb.PLAY),
                int(PlanVerb.MOVE),
                int(PlanVerb.PASS_BAIT),
            ]
            plan_ptrs[f] = [5, 4, 6, -1]
            cf_plan_verbs[f] = [
                int(PlanVerb.PASS_BAIT),
                int(PlanVerb.PLAY),
                int(PlanVerb.HOLD_DEFEND),
                int(PlanVerb.HOLD_DEFEND),
            ]
            cf_plan_ptrs[f] = [-1, 4, -1, -1]
            val_targets[f] = 0.78
            cf_val[f] = 0.25
            p_act = [0.05, 0.10, 0.85]
            p_cf = [0.85, 0.10, 0.05]

        first_verb = 1 if is_showdown else 2
        cand_paths = [
            [[0, first_verb, 0, 0], [0, 0, 0, 0]],
            [[0, 5, 0, 0], [1, 4, 0, f + 1], [0, 0, 0, 0]],
            [[0, 10, 0, 0], [1, 5, 0, f + 1], [0, 0, 0, 0]],
        ]
        step0_mask = [[0, first_verb, 0, 0], [0, 5, 0, 0], [0, 10, 0, 0]]
        for idx_c, path in enumerate(cand_paths):
            seq_syms.extend(path)
            seq_offs.append(len(seq_syms))
            for pos, sym in enumerate(path):
                allowed = step0_mask if pos == 0 else [sym]
                mask_syms.extend(allowed)
                mask_offs.append(len(mask_syms))
            t_row = np.zeros(28, dtype=np.float32)
            t_row[6] = 0.2 * (idx_c - 1)
            t_row[15] = 0.3 * (idx_c - 1) + float(rng.normal(0.0, 0.02))
            t_row[17] = 0.5 if idx_c == 2 else 0.0
            t_row[23] = 1.0
            trans_rows.append(t_row)
            act_probs_list.append(p_act[idx_c])
            cf_act_probs_list.append(p_cf[idx_c])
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
            "bucket_counts": np.array([[bucket, num_frames]], dtype=np.uint64),
            "global": glob,
            "global_player": players,
            "token_header": headers,
            "entity_dyn": entities,
            "rel_bitmask_u16": rel,
            "pages": pages,
            "page_keys": page_keys,
        }
    )
    wb = adapt_batch(obs, device=torch.device("cpu"), config=cfg)
    seqs = {"symbols": np.asarray(seq_syms, dtype=np.uint64), "offsets": np.asarray(seq_offs, dtype=np.uint64)}
    masks = {"symbols": np.asarray(mask_syms, dtype=np.uint64), "offsets": np.asarray(mask_offs, dtype=np.uint64)}
    return CoTBatch(
        world_batch=wb,
        sequences=seqs,
        frame_offsets=np.asarray(frame_offs, dtype=np.int64),
        masks=masks,
        transition_feat=np.stack(trans_rows, axis=0),
        trans_valid=np.ones(num_frames, dtype=np.bool_),
        opp_threat_targets=torch.from_numpy(opp_targets),
        stance_targets=torch.from_numpy(stance_targets),
        reserve_targets=torch.from_numpy(reserve_targets),
        plan_verb_targets=torch.from_numpy(plan_verbs),
        plan_ptr_targets=torch.from_numpy(plan_ptrs),
        plan_step_mask=torch.ones((num_frames, PLAN_SLOTS), dtype=torch.float32),
        act_teacher_probs=torch.tensor(act_probs_list, dtype=torch.float32),
        value_targets=torch.from_numpy(val_targets),
        abstained=torch.from_numpy(abstained),
        counterfactual_opp_read=torch.from_numpy(cf_opp),
        counterfactual_stance_targets=torch.from_numpy(cf_stance),
        counterfactual_reserve_targets=torch.from_numpy(cf_reserve),
        counterfactual_plan_verbs=torch.from_numpy(cf_plan_verbs),
        counterfactual_plan_ptrs=torch.from_numpy(cf_plan_ptrs),
        counterfactual_act_probs=torch.tensor(cf_act_probs_list, dtype=torch.float32),
        counterfactual_value_targets=torch.from_numpy(cf_val),
    )


def _make_wrapper(seed: int = 42) -> tuple[V4ModelConfig, BeliefPlanCoTWrapper]:
    torch.manual_seed(seed)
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
    base = V4Model(cfg, table).eval()
    wrapper = BeliefPlanCoTWrapper(base, CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64))
    return cfg, wrapper


def test_cosine_scheduled_sampling_monotonic_and_endpoints():
    """验证 Scheduled Sampling 余弦日程严格由 1.0 单调平滑退火至 0.0"""
    vals = [cosine_scheduled_sampling_prob(step, 9, start_prob=1.0, end_prob=0.0) for step in range(9)]
    assert vals[0] == pytest.approx(1.0)
    assert vals[-1] == pytest.approx(0.0)
    assert vals[4] == pytest.approx(0.5)
    assert all(a > b for a, b in zip(vals[:-1], vals[1:], strict=True))
    assert cosine_scheduled_sampling_prob(0, 1, start_prob=1.0, end_prob=0.0) == pytest.approx(0.0)


def test_three_stage_training_zero_drift_counterfactual_and_adapter_roundtrip(tmp_path: Path):
    """完整跑通 Stage A -> B -> C 闭环，验证零漂移、退火、反事实忠实度跃升与旁路权重逐位保存/重载"""
    cfg, wrapper = _make_wrapper(seed=42)
    base_snapshot = {k: v.detach().clone() for k, v in wrapper.base_model.state_dict().items()}

    train_batches = [
        _build_synthetic_cot_batch(cfg, num_frames=16, seed=101),
        _build_synthetic_cot_batch(cfg, num_frames=16, seed=102),
    ]
    val_batches = [_build_synthetic_cot_batch(cfg, num_frames=16, seed=201)]

    train_cfg = CoTTrainConfig(
        stage_a_epochs=6,
        stage_b_epochs=6,
        stage_c_epochs=10,
        stage_a_lr=5e-3,
        stage_b_lr=5e-3,
        stage_c_lr=4e-3,
        adapter_lr_mult=4.0,
        anti_hallucination_weight=0.1,
        kl_to_base_weight=0.02,
        max_kl_to_base=2.0,
        counterfactual_loss_weight=1.0,
    )
    trainer = CoTTrainer(wrapper, train_cfg)

    # 0) 训练第 0 步：与底座逐位零漂移，且反事实动作改选率为 0。
    assert trainer.verify_step0_zero_drift(val_batches[0]) is True
    cf_before = trainer.evaluate_online_counterfactual(val_batches)
    assert cf_before.act_flip_rate == 0.0

    # 1) 执行 Stage A -> B -> C。
    hist = trainer.fit(train_batches, val_batches)
    assert hist.step0_zero_drift_ok is True
    assert len(hist.stage_a) == train_cfg.stage_a_epochs
    assert len(hist.stage_b) == train_cfg.stage_b_epochs
    assert len(hist.stage_c) == train_cfg.stage_c_epochs

    # 2) 底座参数全程严格冻结零修改。
    for key, before in base_snapshot.items():
        after = wrapper.base_model.state_dict()[key]
        assert torch.equal(before, after), f"base_model.{key} mutated during CoT training"

    # 3) Stage A 验证读牌 AUC 达到高水准，且 Stage B Scheduled Sampling 严格从高退火到 0.0。
    assert hist.stage_a[-1].val_core_auc is not None and hist.stage_a[-1].val_core_auc >= 0.85
    ss_probs = [m.scheduled_sampling_prob for m in hist.stage_b]
    assert ss_probs[0] > ss_probs[-1]
    assert ss_probs[-1] == pytest.approx(0.0)
    assert hist.stage_b[-1].loss_plan < hist.stage_b[0].loss_plan

    # 4) Stage C 后在线反事实忠实度显著跃升并过 V8.1 Go 门禁。
    cf_after = hist.stage_c[-1].counterfactual
    assert cf_after is not None
    assert cf_after.plan_change_rate > 0.0
    assert cf_after.stance_or_plan_change_rate >= 0.30
    assert cf_after.act_flip_rate >= 0.12
    assert cf_after.act_flip_rate > cf_before.act_flip_rate
    assert cf_after.faithfulness_gate_ok is True
    assert np.isfinite(cf_after.kl_to_base) and cf_after.kl_to_base >= 0.0

    # 5) 纯 CoT 旁路权重保存与重载逐位一致，且不触碰底座权重。
    adapter_path = tmp_path / "cot_v8_adapter.safetensors"
    save_cot_adapter(adapter_path, wrapper, extra_metadata={"parent_sha": "test_u13723"})
    wrapper.eval()
    with torch.no_grad():
        vb = val_batches[0]
        ref_out = wrapper(
            vb.world_batch,
            sequences=vb.sequences,
            frame_offsets=vb.frame_offsets,
            masks=vb.masks,
            transition_feat=vb.transition_feat,
            trans_valid=vb.trans_valid,
            force_gate=True,
        )

    # 构造带相同底座权重但全新初始化旁路的新包装器，重载后应逐位一致。
    _, fresh_wrapper = _make_wrapper(seed=999)
    fresh_wrapper.base_model.load_state_dict(base_snapshot)
    loaded_meta = load_cot_adapter(adapter_path, fresh_wrapper)
    assert loaded_meta["extra_metadata"]["parent_sha"] == "test_u13723"
    fresh_wrapper.eval()
    with torch.no_grad():
        reloaded_out = fresh_wrapper(
            vb.world_batch,
            sequences=vb.sequences,
            frame_offsets=vb.frame_offsets,
            masks=vb.masks,
            transition_feat=vb.transition_feat,
            trans_valid=vb.trans_valid,
            force_gate=True,
        )
    assert ref_out.log_pi_final is not None and reloaded_out.log_pi_final is not None
    assert float((ref_out.log_pi_final - reloaded_out.log_pi_final).abs().max().item()) == 0.0
    assert float((ref_out.v_pub_logit_final - reloaded_out.v_pub_logit_final).abs().max().item()) == 0.0
    assert float((ref_out.opp_threat_logits - reloaded_out.opp_threat_logits).abs().max().item()) == 0.0
    assert float((ref_out.plan.verb_logits - reloaded_out.plan.verb_logits).abs().max().item()) == 0.0


def test_anti_hallucination_suppresses_residuals_on_abstained_frames():
    """验证反幻觉正则在混合批次的 `abstained=True` 高不确定帧上显著压低适配层残差 L2"""
    cfg, wrapper_no_reg = _make_wrapper(seed=77)
    _, wrapper_with_reg = _make_wrapper(seed=77)
    wrapper_with_reg.load_state_dict(wrapper_no_reg.state_dict())

    # 预先给适配层施加同等非零残差初值，模拟已有策略偏置后遇到混合高确定+高不确定弃权帧。
    for w in (wrapper_no_reg, wrapper_with_reg):
        with torch.no_grad():
            torch.manual_seed(55)
            w.cot_rerank.out.weight.normal_(std=1.2)
            w.cot_value.out.weight.normal_(std=0.8)
            w.cot_value.out.bias.fill_(0.5)

    mixed_batch = _build_synthetic_cot_batch(cfg, num_frames=16, seed=303, abstained_fraction=0.5)
    # 置空成对反事实目标，孤立检验混合批次下 `abstained=True` 帧的反幻觉残差抑制效果。
    mixed_only = CoTBatch(
        world_batch=mixed_batch.world_batch,
        sequences=mixed_batch.sequences,
        frame_offsets=mixed_batch.frame_offsets,
        masks=mixed_batch.masks,
        transition_feat=mixed_batch.transition_feat,
        trans_valid=mixed_batch.trans_valid,
        opp_threat_targets=mixed_batch.opp_threat_targets,
        stance_targets=mixed_batch.stance_targets,
        reserve_targets=mixed_batch.reserve_targets,
        plan_verb_targets=mixed_batch.plan_verb_targets,
        plan_ptr_targets=mixed_batch.plan_ptr_targets,
        plan_step_mask=mixed_batch.plan_step_mask,
        act_teacher_probs=mixed_batch.act_teacher_probs,
        value_targets=mixed_batch.value_targets,
        abstained=mixed_batch.abstained,
    )
    assert mixed_only.abstained is not None
    abs_frame_mask = mixed_only.abstained.bool()

    def _abstained_residual_l2(w: BeliefPlanCoTWrapper) -> tuple[float, float]:
        w.eval()
        with torch.no_grad():
            out = w(
                mixed_only.world_batch,
                sequences=mixed_only.sequences,
                frame_offsets=mixed_only.frame_offsets,
                masks=mixed_only.masks,
                transition_feat=mixed_only.transition_feat,
                trans_valid=mixed_only.trans_valid,
                force_gate=True,
            )
        assert out.delta_cot is not None and out.base_scores is not None
        abs_cand_mask = abs_frame_mask.index_select(0, out.base_scores.frames)
        act_l2 = float(out.delta_cot[abs_cand_mask].square().mean().item())
        val_l2 = float(out.v_cot_delta[abs_frame_mask].square().mean().item())
        return act_l2, val_l2

    init_act_l2, init_val_l2 = _abstained_residual_l2(wrapper_with_reg)
    assert init_act_l2 > 1e-2 and init_val_l2 > 1e-2

    base_cfg = dict(
        stage_a_epochs=0,
        stage_b_epochs=0,
        stage_c_epochs=15,
        stage_c_lr=5e-3,
        adapter_lr_mult=4.0,
        kl_to_base_weight=0.0,
        counterfactual_loss_weight=0.0,
    )
    trainer_no_reg = CoTTrainer(
        wrapper_no_reg,
        CoTTrainConfig(**base_cfg, anti_hallucination_weight=0.0, abstained_residual_weight=0.0),
    )
    trainer_with_reg = CoTTrainer(
        wrapper_with_reg,
        CoTTrainConfig(**base_cfg, anti_hallucination_weight=2.0, abstained_residual_weight=3.0),
    )

    trainer_no_reg.run_stage_c([mixed_only])
    hist_reg = trainer_with_reg.run_stage_c([mixed_only])

    no_reg_act_l2, no_reg_val_l2 = _abstained_residual_l2(wrapper_no_reg)
    reg_act_l2, reg_val_l2 = _abstained_residual_l2(wrapper_with_reg)

    assert hist_reg[0].loss_anti_hallucination > hist_reg[-1].loss_anti_hallucination
    assert reg_act_l2 < 0.25 * init_act_l2
    assert reg_val_l2 < 0.25 * init_val_l2
    assert reg_act_l2 < no_reg_act_l2
    assert reg_val_l2 < no_reg_val_l2


def test_stage_freezing_and_adapter_safety_guards(tmp_path: Path):
    """验证 Stage A/B 严格冻结下游模块保持零漂移，以及旁路重载拒绝底座键污染或维度错配"""
    from safetensors.torch import save_file

    cfg, wrapper = _make_wrapper(seed=123)
    batch = _build_synthetic_cot_batch(cfg, num_frames=8, seed=404)
    plan_before = {k: v.detach().clone() for k, v in wrapper.branch_plan.state_dict().items()}
    rerank_before = {k: v.detach().clone() for k, v in wrapper.cot_rerank.state_dict().items()}
    val_before = {k: v.detach().clone() for k, v in wrapper.cot_value.state_dict().items()}

    trainer = CoTTrainer(
        wrapper,
        CoTTrainConfig(stage_a_epochs=2, stage_b_epochs=2, stage_c_epochs=0),
    )
    trainer.run_stage_a([batch], [batch])
    for k, v in plan_before.items():
        assert torch.equal(v, wrapper.branch_plan.state_dict()[k])
    for k, v in rerank_before.items():
        assert torch.equal(v, wrapper.cot_rerank.state_dict()[k])
    for k, v in val_before.items():
        assert torch.equal(v, wrapper.cot_value.state_dict()[k])
    assert trainer.verify_step0_zero_drift(batch) is True

    trainer.run_stage_b([batch], [batch])
    for k, v in rerank_before.items():
        assert torch.equal(v, wrapper.cot_rerank.state_dict()[k])
    for k, v in val_before.items():
        assert torch.equal(v, wrapper.cot_value.state_dict()[k])
    assert trainer.verify_step0_zero_drift(batch) is True

    # 缺少合法 `format_version` 或污染 `base_model.*` 键的旁路文件都必须被显式拒绝。
    no_ver_path = tmp_path / "no_version_adapter.safetensors"
    save_file({"dummy": torch.zeros(1)}, str(no_ver_path))
    with pytest.raises(ValueError, match="format_version"):
        load_cot_adapter(no_ver_path, wrapper)

    bad_path = tmp_path / "polluted_adapter.safetensors"
    save_file(
        {"base_model.dummy": torch.zeros(1)},
        str(bad_path),
        metadata={
            "format_version": "cot_v8_adapter.v1",
            "base_d_model": str(wrapper.base_model.config.d_model),
            "base_nhead": str(wrapper.base_model.config.nhead),
            "base_transition_dim": str(wrapper.base_model.config.transition_dim),
        },
    )
    with pytest.raises(ValueError, match="must not contain base_model"):
        load_cot_adapter(bad_path, wrapper)

    # 通道维度错配的旁路文件必须被拒绝。
    good_path = tmp_path / "good_adapter.safetensors"
    save_cot_adapter(good_path, wrapper)
    cfg_other = V4ModelConfig.tiny(
        d_model=48,
        nhead=4,
        d_ff=96,
        encoder_layers=1,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=32,
    )
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=1024)
    other_wrapper = BeliefPlanCoTWrapper(V4Model(cfg_other, table).eval(), CoTConfig())
    with pytest.raises(ValueError, match="base geometry mismatch"):
        load_cot_adapter(good_path, other_wrapper)


def test_dropout_zero_key_drift_stage_c_read_freeze_and_restore_best(tmp_path: Path):
    """验证 `dropout` 零键名变化兼容旧旁路、`stage_c_read_lr_mult=0.0` 严冻读牌头与 `restore_best_stage_a`"""
    cfg, w_no_drop = _make_wrapper(seed=21)
    base_sd = {k: v.detach().clone() for k, v in w_no_drop.base_model.state_dict().items()}
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=1024)
    base_copy = V4Model(cfg, table).eval()
    base_copy.load_state_dict(base_sd)
    w_drop = BeliefPlanCoTWrapper(
        base_copy,
        CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64, dropout=0.25),
    )

    # 无参数 nn.Dropout 不得增删或偏移任何参数键名。
    assert list(w_no_drop.state_dict().keys()) == list(w_drop.state_dict().keys())
    adapter_path = tmp_path / "compat_dropout.safetensors"
    save_cot_adapter(adapter_path, w_no_drop)
    load_cot_adapter(adapter_path, w_drop, strict=True)

    train_b = [_build_synthetic_cot_batch(cfg, num_frames=12, seed=501)]
    val_b = [_build_synthetic_cot_batch(cfg, num_frames=12, seed=502)]
    w_no_drop.eval()
    w_drop.eval()
    with torch.no_grad():
        o1 = w_no_drop(val_b[0].world_batch, force_gate=True)
        o2 = w_drop(val_b[0].world_batch, force_gate=True)
    assert float((o1.opp_threat_logits - o2.opp_threat_logits).abs().max().item()) == 0.0

    trainer = CoTTrainer(
        w_drop,
        CoTTrainConfig(
            stage_a_epochs=3,
            stage_b_epochs=2,
            stage_c_epochs=3,
            stage_a_lr=5e-3,
            stage_b_lr=4e-3,
            stage_c_lr=4e-3,
            stage_c_read_lr_mult=0.0,
            restore_best_stage_a=True,
        ),
    )
    trainer.run_stage_a(train_b, val_b)
    trainer.run_stage_b(train_b, val_b)

    # 锁定 Stage C 前的 opp_read 与 window_residual 参数快照。
    opp_read_before = {k: v.detach().clone() for k, v in w_drop.opp_read.state_dict().items()}
    winres_before = {k: v.detach().clone() for k, v in w_drop.window_residual.state_dict().items()}
    rerank_before = {k: v.detach().clone() for k, v in w_drop.cot_rerank.state_dict().items()}

    hist_c = trainer.run_stage_c(train_b, val_b)
    assert len(hist_c) == 3
    for k, v in opp_read_before.items():
        assert torch.equal(v, w_drop.opp_read.state_dict()[k]), f"opp_read.{k} mutated under stage_c_read_lr_mult=0.0"
    for k, v in winres_before.items():
        assert torch.equal(v, w_drop.window_residual.state_dict()[k]), f"window_residual.{k} mutated"
    assert any(not torch.equal(v, w_drop.cot_rerank.state_dict()[k]) for k, v in rerank_before.items())


def test_fit_sharded_streaming_and_ood_val_metrics(tmp_path: Path):
    """验证 `fit_sharded` 逐片流式加载释放、余弦退火归零以及独立 OOD 验证集读牌 AUC 产出"""
    from tcg_ai.common.training.cot_trainer import _load_cot_shard_batches
    from tcg_ai.games.riftbound.evaluation.cot_dataset import save_cot_dataset_snapshot

    cfg, wrapper = _make_wrapper(seed=31)
    shard_paths: list[Path] = []
    for s_idx in range(3):
        b_list = [_build_synthetic_cot_batch(cfg, num_frames=8, seed=600 + s_idx)]
        sp = tmp_path / f"shard_{s_idx:02d}.pt"
        save_cot_dataset_snapshot(sp, b_list, [], metadata={"shard": s_idx})
        shard_paths.append(sp)

    val_batches = [_build_synthetic_cot_batch(cfg, num_frames=8, seed=700)]
    ood_batches = [_build_synthetic_cot_batch(cfg, num_frames=8, seed=701)]

    loaded_calls: list[Path] = []

    def _tracked_loader(path: Path, dev: torch.device):
        loaded_calls.append(path)
        return _load_cot_shard_batches(path, dev)

    trainer = CoTTrainer(
        wrapper,
        CoTTrainConfig(
            stage_a_epochs=2,
            stage_b_epochs=2,
            stage_c_epochs=2,
            stage_a_lr=5e-3,
            stage_b_lr=4e-3,
            stage_c_lr=4e-3,
            stage_c_read_lr_mult=0.0,
            restore_best_stage_a=True,
        ),
    )
    hist = trainer.fit_sharded(
        shard_paths,
        val_batches,
        ood_val_batches=ood_batches,
        shard_loader=_tracked_loader,
    )
    assert hist.step0_zero_drift_ok is True
    # 3 分片 × (2+2+2) 轮 = 18 次逐片流式加载。
    assert len(loaded_calls) == 18
    assert len(hist.stage_a) == 2 and len(hist.stage_b) == 2 and len(hist.stage_c) == 2
    assert hist.stage_a[-1].val_core_auc is not None
    assert hist.stage_a[-1].ood_val_core_auc is not None
    assert hist.stage_b[-1].scheduled_sampling_prob == pytest.approx(0.0)
    assert hist.stage_c[-1].counterfactual is not None
    assert hist.stage_c[-1].decision_quality is not None
    assert hist.stage_c[-1].ood_val_core_auc is not None


def test_decision_quality_metrics_external_referee_and_targeted_vs_irrelevant():
    """验证改对/改错净收益口径、独立裁判覆写、定向威胁敏感率、无关维稳定率与根规划合法率"""
    # 1) 精确核验 `compute_flip_quality_from_probs` 在 4 有效帧 + 1 弃权帧上的数学恒等式。
    # 帧 0: base=0(错), cot=1(对), ref=1 -> correct_flip
    # 帧 1: base=1(对), cot=0(错), ref=1 -> harmful_flip
    # 帧 2: base=1(对), cot=1(对), ref=1 -> both_right
    # 帧 3: base=0(错), cot=0(错), ref=1 -> both_wrong
    # 帧 4: abstained=True -> 必须跳过
    base_lp = np.array([-0.1, -2.0, -2.0, -0.1, -2.0, -0.1, -0.1, -2.0, -0.1, -2.0], dtype=np.float32)
    cot_lp = np.array([-2.0, -0.1, -0.1, -2.0, -2.0, -0.1, -0.1, -2.0, -2.0, -0.1], dtype=np.float32)
    ref_p = np.array([0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9], dtype=np.float32)
    f_offs = np.array([0, 2, 4, 6, 8, 10], dtype=np.int64)
    abstained = np.array([False, False, False, False, True], dtype=np.bool_)
    fq = compute_flip_quality_from_probs(base_lp, cot_lp, ref_p, f_offs, abstained=abstained)
    assert fq["num_teacher_frames"] == 4
    assert fq["correct_flips"] == 1 and fq["harmful_flips"] == 1
    assert fq["correct_flip_rate"] == pytest.approx(0.25)
    assert fq["harmful_flip_rate"] == pytest.approx(0.25)
    assert fq["net_flip_gain"] == pytest.approx(0.0)
    assert fq["conditional_fix_rate"] == pytest.approx(0.5)
    assert fq["conditional_break_rate"] == pytest.approx(0.5)
    assert fq["cot_top1_acc"] - fq["base_top1_acc"] == pytest.approx(fq["net_flip_gain"])

    # 2) 构造定向单窗威胁 (0, 3) 主导动作、无关维 (5) 独立噪声的训练批次，验证定向敏感与无关稳定。
    cfg, wrapper = _make_wrapper(seed=314)
    base_batch = _build_synthetic_cot_batch(cfg, num_frames=16, seed=808, distinct_entity_slots=True)

    def _with_targeted_signal(batch: CoTBatch, seed_offset: int) -> CoTBatch:
        r = np.random.default_rng(900 + seed_offset)
        b = batch.world_batch.valid.size(0)
        assert batch.opp_threat_targets is not None and batch.counterfactual_opp_read is not None
        # 仅保留即时单窗威胁维 (0, 3) 承载强对偶信号，无关维 col 5 (OPP_HIGH_COST_FINISHER) 设为随机无关噪声。
        opp_t = torch.full((b, NUM_OPP_THREAT_DIMS), 0.2, dtype=torch.float32)
        cf_t = torch.full((b, NUM_OPP_THREAT_DIMS), 0.2, dtype=torch.float32)
        high = batch.opp_threat_targets[:, 0] > 0.5
        for col in (0, 3):
            opp_t[:, col] = torch.where(high, 1.0, 0.0)
            cf_t[:, col] = torch.where(high, 0.0, 1.0)
        noise_col5 = torch.from_numpy(r.integers(0, 2, size=b).astype(np.float32))
        opp_t[:, 5] = noise_col5
        cf_t[:, 5] = noise_col5
        # 让全部 ROOT_STEP 动词/指针合法（Pass 在 Showdown 帧、EndTurn->HOLD_DEFEND 在 Main 帧、Move(5) 在低危帧）。
        assert batch.plan_verb_targets is not None and batch.plan_ptr_targets is not None
        p_v = batch.plan_verb_targets.clone()
        for f_i in range(b):
            is_showdown = (f_i % 2) == 0
            if bool(high[f_i]):
                p_v[f_i, 0] = int(PlanVerb.PASS_BAIT) if is_showdown else int(PlanVerb.HOLD_DEFEND)
        return CoTBatch(
            world_batch=batch.world_batch,
            sequences=batch.sequences,
            frame_offsets=batch.frame_offsets,
            masks=batch.masks,
            transition_feat=batch.transition_feat,
            trans_valid=batch.trans_valid,
            opp_threat_targets=opp_t,
            stance_targets=batch.stance_targets,
            reserve_targets=batch.reserve_targets,
            plan_verb_targets=p_v,
            plan_ptr_targets=batch.plan_ptr_targets,
            plan_step_mask=batch.plan_step_mask,
            plan_ptr_mask=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * b, dtype=torch.float32),
            act_teacher_probs=batch.act_teacher_probs,
            value_targets=batch.value_targets,
            abstained=batch.abstained,
            counterfactual_opp_read=cf_t,
            counterfactual_stance_targets=batch.counterfactual_stance_targets,
            counterfactual_reserve_targets=batch.counterfactual_reserve_targets,
            counterfactual_plan_verbs=batch.counterfactual_plan_verbs,
            counterfactual_plan_ptrs=batch.counterfactual_plan_ptrs,
            counterfactual_act_probs=batch.counterfactual_act_probs,
            counterfactual_value_targets=batch.counterfactual_value_targets,
        )

    tr_b = [
        _with_targeted_signal(base_batch, 1),
        _with_targeted_signal(
            _build_synthetic_cot_batch(cfg, num_frames=16, seed=809, distinct_entity_slots=True),
            2,
        ),
    ]
    va_b = [
        _with_targeted_signal(
            _build_synthetic_cot_batch(cfg, num_frames=16, seed=810, distinct_entity_slots=True),
            3,
        )
    ]

    trainer = CoTTrainer(
        wrapper,
        CoTTrainConfig(
            stage_a_epochs=4,
            stage_b_epochs=5,
            stage_c_epochs=10,
            stage_a_lr=6e-3,
            stage_b_lr=6e-3,
            stage_c_lr=5e-3,
            adapter_lr_mult=4.0,
            kl_to_base_weight=0.01,
            counterfactual_loss_weight=1.0,
        ),
    )
    hist = trainer.fit(tr_b, va_b)
    dq = hist.stage_c[-1].decision_quality
    assert dq is not None
    assert dq.num_teacher_frames == 16
    assert dq.cot_top1_acc > dq.base_top1_acc
    assert dq.net_flip_gain > 0.0
    assert dq.correct_flip_rate - dq.harmful_flip_rate == pytest.approx(dq.net_flip_gain)
    assert dq.targeted_threat_sensitivity >= 0.5
    assert dq.irrelevant_intervention_stability >= 0.85
    assert dq.plan_root_legal_rate >= 0.75

    # 3) 验证外部独立裁判动作分布可无缝覆写 `batch.act_teacher_probs` 核算净收益。
    k_val = int(va_b[0].frame_offsets[-1])
    ext_ref = np.zeros(k_val, dtype=np.float32)
    for i in range(16):
        a = int(va_b[0].frame_offsets[i])
        ext_ref[a + 1] = 1.0  # 独立裁判偏爱候选 1（与原教师偏向 0/2 不同）
    dq_ext = trainer.evaluate_decision_quality(va_b, referee_act_probs=[ext_ref])
    assert dq_ext.num_teacher_frames == 16
    assert dq_ext.cot_top1_acc != dq.cot_top1_acc


def test_all_ablation_arms_training_cand_branch_losses_and_v2_shard_guard(tmp_path: Path):
    """全量跑通 4 消融臂（Arm B/G、C、D、E/F）训练、候选双分支监督、旁路互拒与 v2 快照拒收旧 v1"""
    from tcg_ai.games.riftbound.evaluation.cot_dataset import save_cot_dataset_snapshot

    cfg, base_ref = _make_wrapper(seed=52)
    base_sd = {k: v.detach().clone() for k, v in base_ref.base_model.state_dict().items()}
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=1024)

    raw_tr = _build_synthetic_cot_batch(cfg, num_frames=12, seed=911)
    raw_va = _build_synthetic_cot_batch(cfg, num_frames=8, seed=912)

    def _attach_branch_supervision(batch: CoTBatch) -> CoTBatch:
        b = batch.world_batch.valid.size(0)
        k = int(batch.frame_offsets[-1])
        ptr_mask = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * b, dtype=torch.float32)
        vp_t = torch.full((b,), 0.72, dtype=torch.float32)
        vd_t = torch.full((b,), 0.28, dtype=torch.float32)
        vb_m = torch.ones((b, 2), dtype=torch.float32)
        vb_m[::2, 1] = 0.0

        cand_p = torch.full((k,), 0.35, dtype=torch.float32)
        cand_vp = torch.full((k,), 0.75, dtype=torch.float32)
        cand_vd = torch.full((k,), 0.25, dtype=torch.float32)
        cand_m = torch.ones((k, 3), dtype=torch.float32)
        # 故意对无合法反制世界候选置 mask=0 且填 NaN，确保训练期零污染。
        cand_m[::3, 2] = 0.0
        cand_vd[::3] = float("nan")
        return CoTBatch(
            world_batch=batch.world_batch,
            sequences=batch.sequences,
            frame_offsets=batch.frame_offsets,
            masks=batch.masks,
            transition_feat=batch.transition_feat,
            trans_valid=batch.trans_valid,
            opp_threat_targets=batch.opp_threat_targets,
            stance_targets=batch.stance_targets,
            reserve_targets=batch.reserve_targets,
            plan_verb_targets=batch.plan_verb_targets,
            plan_ptr_targets=batch.plan_ptr_targets,
            plan_step_mask=batch.plan_step_mask,
            act_teacher_probs=batch.act_teacher_probs,
            value_targets=batch.value_targets,
            abstained=batch.abstained,
            counterfactual_opp_read=batch.counterfactual_opp_read,
            counterfactual_stance_targets=batch.counterfactual_stance_targets,
            counterfactual_reserve_targets=batch.counterfactual_reserve_targets,
            counterfactual_plan_verbs=batch.counterfactual_plan_verbs,
            counterfactual_plan_ptrs=batch.counterfactual_plan_ptrs,
            counterfactual_act_probs=batch.counterfactual_act_probs,
            counterfactual_value_targets=batch.counterfactual_value_targets,
            plan_ptr_mask=ptr_mask,
            v_pass_targets=vp_t,
            v_disrupt_targets=vd_t,
            v_branch_mask=vb_m,
            cand_p_disrupt_targets=cand_p,
            cand_v_pass_targets=cand_vp,
            cand_v_disrupt_targets=cand_vd,
            cand_branch_masks=cand_m,
        )

    tr_b = [_attach_branch_supervision(raw_tr)]
    va_b = [_attach_branch_supervision(raw_va)]
    saved_adapters: dict[str, Path] = {}

    for mode in ABLATION_MODES:
        base_m = V4Model(cfg, table).eval()
        base_m.load_state_dict(base_sd)
        w = BeliefPlanCoTWrapper(
            base_m,
            CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64, ablation_mode=mode),
        )
        trainer = CoTTrainer(
            w,
            CoTTrainConfig(
                stage_a_epochs=2,
                stage_b_epochs=2,
                stage_c_epochs=3,
                stage_a_lr=4e-3,
                stage_b_lr=4e-3,
                stage_c_lr=4e-3,
                adapter_lr_mult=3.0,
            ),
        )
        hist = trainer.fit(tr_b, va_b)
        assert hist.step0_zero_drift_ok is True
        for key, before in base_sd.items():
            assert torch.equal(before, w.base_model.state_dict()[key])

        if mode == "plain_residual":
            assert len(hist.stage_a) == 0 and len(hist.stage_b) == 0
            assert len(hist.stage_c) == 3
            assert hist.stage_c[-1].val_core_auc is None
        elif mode in ("read_rerank", "read_stance_rerank"):
            assert len(hist.stage_a) == 2 and len(hist.stage_b) == 0 and len(hist.stage_c) == 3
        else:
            assert len(hist.stage_a) == 2 and len(hist.stage_b) == 2 and len(hist.stage_c) == 3
            assert hist.stage_b[-1].loss_plan_verb > 0.0 and hist.stage_b[-1].loss_plan_ptr > 0.0
            assert hist.stage_b[-1].loss_branch_value > 0.0 and hist.stage_b[-1].loss_cand_branch > 0.0
            assert float(w.cot_rerank.alpha_q.detach().abs().item()) > 0.0

        dq = hist.stage_c[-1].decision_quality
        assert dq is not None and dq.num_teacher_frames == 8
        assert np.isfinite(hist.stage_c[-1].loss_total)

        ap = tmp_path / f"adapter_{mode}.safetensors"
        save_cot_adapter(ap, w)
        saved_adapters[mode] = ap

        # 同构重载逐位一致。
        base_m2 = V4Model(cfg, table).eval()
        base_m2.load_state_dict(base_sd)
        w2 = BeliefPlanCoTWrapper(
            base_m2,
            CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64, ablation_mode=mode),
        )
        load_cot_adapter(ap, w2, strict=True)
        w.eval()
        w2.eval()
        with torch.no_grad():
            o1 = w(
                va_b[0].world_batch,
                sequences=va_b[0].sequences,
                frame_offsets=va_b[0].frame_offsets,
                masks=va_b[0].masks,
                transition_feat=va_b[0].transition_feat,
                trans_valid=va_b[0].trans_valid,
                force_gate=True,
            )
            o2 = w2(
                va_b[0].world_batch,
                sequences=va_b[0].sequences,
                frame_offsets=va_b[0].frame_offsets,
                masks=va_b[0].masks,
                transition_feat=va_b[0].transition_feat,
                trans_valid=va_b[0].trans_valid,
                force_gate=True,
            )
        assert o1.log_pi_final is not None and o2.log_pi_final is not None
        assert float((o1.log_pi_final - o2.log_pi_final).abs().max().item()) == 0.0

    # 跨消融模式或 use_branch_q_in_rerank 开关不匹配的旁路必须显式报错拒收。
    base_plain = V4Model(cfg, table).eval()
    w_plain = BeliefPlanCoTWrapper(
        base_plain,
        CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64, ablation_mode="plain_residual"),
    )
    with pytest.raises(ValueError, match="ablation_mode"):
        load_cot_adapter(saved_adapters["full_tree"], w_plain)

    w_no_q = BeliefPlanCoTWrapper(
        base_plain,
        CoTConfig(
            plan_layers=2,
            rerank_hidden_dim=64,
            value_hidden_dim=64,
            ablation_mode="full_tree",
            use_branch_q_in_rerank=False,
        ),
    )
    with pytest.raises(ValueError, match="ablation_mode"):
        load_cot_adapter(saved_adapters["full_tree"], w_no_q)

    # 验证 `_load_cot_shard_batches` 接受 v2 且默认拒收旧版 v1 快照。
    v2_path = tmp_path / "shard_v2.pt"
    save_cot_dataset_snapshot(v2_path, [raw_va], [])
    raw_payload = torch.load(str(v2_path), map_location="cpu", weights_only=True)
    assert raw_payload["format_version"] == COT_SHARD_SNAPSHOT_VERSION
    loaded_v2 = _load_cot_shard_batches(v2_path, torch.device("cpu"))
    assert len(loaded_v2) == 1

    v1_path = tmp_path / "shard_v1_legacy.pt"
    legacy_payload = dict(raw_payload)
    legacy_payload["format_version"] = COT_LEGACY_SHARD_SNAPSHOT_VERSION
    torch.save(legacy_payload, str(v1_path))
    with pytest.raises(ValueError, match="format_version"):
        _load_cot_shard_batches(v1_path, torch.device("cpu"))
    loaded_v1 = _load_cot_shard_batches(v1_path, torch.device("cpu"), allow_legacy_v1=True)
    assert len(loaded_v1) == 1


def test_all_abstained_batch_masks_all_decision_and_aux_losses_without_nan():
    """确定性验证全弃权小批 (`abstained=[True, True]`) 在 Stage B 与 Stage C 零辅助监督泄漏且无 NaN"""
    cfg, wrapper = _make_wrapper(seed=2026)
    # 给末层残差注入非零微扰，确保反幻觉惩罚项在弃权帧上严格为正且生效。
    with torch.no_grad():
        wrapper.cot_rerank.out.weight.fill_(0.05)
        wrapper.cot_value.out.weight.fill_(0.05)

    raw = _build_synthetic_cot_batch(cfg, num_frames=2, seed=2027)
    k = int(raw.frame_offsets[-1])
    all_abs_batch = CoTBatch(
        world_batch=raw.world_batch,
        sequences=raw.sequences,
        frame_offsets=raw.frame_offsets,
        masks=raw.masks,
        transition_feat=raw.transition_feat,
        trans_valid=raw.trans_valid,
        opp_threat_targets=raw.opp_threat_targets,
        stance_targets=raw.stance_targets,
        reserve_targets=raw.reserve_targets,
        plan_verb_targets=raw.plan_verb_targets,
        plan_ptr_targets=raw.plan_ptr_targets,
        plan_step_mask=torch.ones((2, PLAN_SLOTS), dtype=torch.float32),
        plan_ptr_mask=torch.ones((2, PLAN_SLOTS), dtype=torch.float32),
        v_pass_targets=torch.tensor([0.75, 0.25], dtype=torch.float32),
        v_disrupt_targets=torch.tensor([0.30, 0.65], dtype=torch.float32),
        v_branch_mask=torch.ones((2, 2), dtype=torch.float32),
        cand_p_disrupt_targets=torch.full((k,), 0.4, dtype=torch.float32),
        cand_v_pass_targets=torch.full((k,), 0.7, dtype=torch.float32),
        cand_v_disrupt_targets=torch.full((k,), 0.3, dtype=torch.float32),
        cand_branch_masks=torch.ones((k, 3), dtype=torch.float32),
        act_teacher_probs=raw.act_teacher_probs,
        value_targets=raw.value_targets,
        abstained=torch.tensor([True, True], dtype=torch.bool),
    )

    trainer = CoTTrainer(
        wrapper,
        CoTTrainConfig(
            stage_a_epochs=0,
            stage_b_epochs=1,
            stage_c_epochs=1,
            stage_b_lr=1e-3,
            stage_c_lr=1e-3,
            stage_c_read_lr_mult=1.0,
            anti_hallucination_weight=0.5,
            abstained_residual_weight=2.0,
        ),
    )

    # 1) Stage B：全弃权小批所有规划/姿态/分支价值损失必须严格为 0.0，仅 `opp_read` 与反幻觉项生效且无 NaN！
    b_groups = trainer._set_stage_trainable("B")
    b_params = [p for g in b_groups for p in g["params"]]
    b_opt = torch.optim.AdamW(b_groups, weight_decay=trainer.config.weight_decay)
    b_metrics = trainer._step_batch("B", all_abs_batch, b_opt, b_params, p_tf=0.5)
    assert all(np.isfinite(v) for v in b_metrics.values()), b_metrics
    assert b_metrics["loss_plan"] == 0.0
    assert b_metrics["loss_plan_verb"] == 0.0
    assert b_metrics["loss_plan_ptr"] == 0.0
    assert b_metrics["loss_stance"] == 0.0
    assert b_metrics["loss_act"] == 0.0
    assert b_metrics["loss_value"] == 0.0
    assert b_metrics["loss_branch_value"] == 0.0
    assert b_metrics["loss_cand_branch"] == 0.0
    assert b_metrics["loss_opp_read"] > 0.0
    assert b_metrics["loss_anti_hallucination"] > 0.0

    # 2) Stage C：全弃权小批所有动作/价值/规划/姿态/分支价值损失必须严格为 0.0，仅 `opp_read` 与反幻觉项生效且无 NaN！
    c_groups = trainer._set_stage_trainable("C")
    c_params = [p for g in c_groups for p in g["params"]]
    c_opt = torch.optim.AdamW(c_groups, weight_decay=trainer.config.weight_decay)
    c_metrics = trainer._step_batch("C", all_abs_batch, c_opt, c_params, p_tf=0.0)
    assert all(np.isfinite(v) for v in c_metrics.values()), c_metrics
    assert c_metrics["loss_plan"] == 0.0
    assert c_metrics["loss_plan_verb"] == 0.0
    assert c_metrics["loss_plan_ptr"] == 0.0
    assert c_metrics["loss_stance"] == 0.0
    assert c_metrics["loss_act"] == 0.0
    assert c_metrics["loss_value"] == 0.0
    assert c_metrics["loss_branch_value"] == 0.0
    assert c_metrics["loss_cand_branch"] == 0.0
    assert c_metrics["loss_opp_read"] > 0.0
    assert c_metrics["loss_anti_hallucination"] > 0.0


def test_loss_act_normalizes_by_valid_supervised_frames_invariant_to_abstained():
    """验证 `loss_act` 按有效监督帧数归一：追加 6 个弃权帧不稀释梯度，全弃权批返回 0.0 无 NaN"""
    from tcg_ai.common.models.cot_v8 import compute_cot_losses

    cfg, wrapper = _make_wrapper(seed=2028)
    wrapper.eval()

    # 构造 8 帧基础批与前 2 帧完全同种子的 2 帧批：第 0..1 帧为有效监督帧，第 2..7 帧为弃权帧。
    b8_raw = _build_synthetic_cot_batch(cfg, num_frames=8, seed=2029)
    b2_raw = _build_synthetic_cot_batch(cfg, num_frames=2, seed=2029)

    # 用 `b8_raw` 的前 2 帧观测切片重建完全一致的 2 帧批（逐位同输入、同候选、同教师概率）。
    # 为避免合成随机特征差异，直接比较同一 wrapper 在 `b2_raw` 与 `b2_raw + 6 弃权帧` 拼批上的 `loss_act`！
    k2 = int(b2_raw.frame_offsets[-1])
    k8 = int(b8_raw.frame_offsets[-1])
    # 将 `b8_raw` 前 2 帧与 `b2_raw` 对齐：因为二者使用相同 seed=2029，前 2 帧的 `obs`、`sequences`、
    # `masks`、`transition_feat` 与 `act_teacher_probs[:k2]` 按生成循环逐位完全一致！
    assert np.array_equal(b8_raw.frame_offsets[:3], b2_raw.frame_offsets)
    assert np.allclose(b8_raw.transition_feat[:k2], b2_raw.transition_feat)
    assert torch.equal(b8_raw.act_teacher_probs[:k2], b2_raw.act_teacher_probs)

    abs_2_plus_6 = torch.tensor([False, False, True, True, True, True, True, True], dtype=torch.bool)
    b8_mixed = CoTBatch(
        world_batch=b8_raw.world_batch,
        sequences=b8_raw.sequences,
        frame_offsets=b8_raw.frame_offsets,
        masks=b8_raw.masks,
        transition_feat=b8_raw.transition_feat,
        trans_valid=b8_raw.trans_valid,
        opp_threat_targets=b8_raw.opp_threat_targets,
        stance_targets=b8_raw.stance_targets,
        reserve_targets=b8_raw.reserve_targets,
        plan_verb_targets=b8_raw.plan_verb_targets,
        plan_ptr_targets=b8_raw.plan_ptr_targets,
        plan_step_mask=b8_raw.plan_step_mask,
        act_teacher_probs=b8_raw.act_teacher_probs,
        value_targets=b8_raw.value_targets,
        abstained=abs_2_plus_6,
    )
    b8_all_abs = CoTBatch(
        world_batch=b8_raw.world_batch,
        sequences=b8_raw.sequences,
        frame_offsets=b8_raw.frame_offsets,
        masks=b8_raw.masks,
        transition_feat=b8_raw.transition_feat,
        trans_valid=b8_raw.trans_valid,
        opp_threat_targets=b8_raw.opp_threat_targets,
        stance_targets=b8_raw.stance_targets,
        reserve_targets=b8_raw.reserve_targets,
        plan_verb_targets=b8_raw.plan_verb_targets,
        plan_ptr_targets=b8_raw.plan_ptr_targets,
        plan_step_mask=b8_raw.plan_step_mask,
        act_teacher_probs=torch.zeros(k8, dtype=torch.float32),
        value_targets=b8_raw.value_targets,
        abstained=torch.ones(8, dtype=torch.bool),
    )

    trainer = CoTTrainer(wrapper, CoTTrainConfig(stage_a_epochs=0, stage_b_epochs=0, stage_c_epochs=1))
    with torch.no_grad():
        out2 = wrapper(
            b2_raw.world_batch,
            sequences=b2_raw.sequences,
            frame_offsets=b2_raw.frame_offsets,
            masks=b2_raw.masks,
            transition_feat=b2_raw.transition_feat,
            trans_valid=b2_raw.trans_valid,
            force_gate=True,
        )
        out8 = wrapper(
            b8_mixed.world_batch,
            sequences=b8_mixed.sequences,
            frame_offsets=b8_mixed.frame_offsets,
            masks=b8_mixed.masks,
            transition_feat=b8_mixed.transition_feat,
            trans_valid=b8_mixed.trans_valid,
            force_gate=True,
        )

    p2 = trainer._masked_act_probs(b2_raw, out2)
    p8_mixed = trainer._masked_act_probs(b8_mixed, out8)
    p8_all_abs = trainer._masked_act_probs(b8_all_abs, out8)
    _, m2 = compute_cot_losses(out2, act_teacher_probs=p2)
    _, m8_mixed = compute_cot_losses(out8, act_teacher_probs=p8_mixed)
    loss_all_abs, m8_all_abs = compute_cot_losses(out8, act_teacher_probs=p8_all_abs)

    assert m2["loss_act"] > 0.0
    assert m8_mixed["loss_act"] == pytest.approx(m2["loss_act"], abs=1e-6)
    assert m8_all_abs["loss_act"] == 0.0
    assert np.isfinite(float(loss_all_abs.detach().item()))


def test_wire_verb_mapping_forbids_false_pass_and_legal_root_pairs_skips_unmapped():
    """验证唯一底层动词映射表严禁未映射动词落入 `PASS_BAIT`，且合法根规划集合跳过未映射动词"""
    # 1) 仅底层动词 `1=Pass` 允许映射为 `PlanVerb.PASS_BAIT`。
    pass_keys = [k for k, v in WIRE_VERB_TO_PLAN_VERB.items() if v == PlanVerb.PASS_BAIT]
    assert pass_keys == [1]
    assert map_wire_verb_to_plan_verb(0) == PlanVerb.END_PLAN
    assert map_wire_verb_to_plan_verb(1) == PlanVerb.PASS_BAIT
    assert map_wire_verb_to_plan_verb(2) == PlanVerb.HOLD_DEFEND
    for v in (5, 6, 7):
        assert map_wire_verb_to_plan_verb(v) == PlanVerb.PLAY
    assert map_wire_verb_to_plan_verb(8) == PlanVerb.HIDE_SET
    assert map_wire_verb_to_plan_verb(9) == PlanVerb.REVEAL_FLIP
    for v in (10, 11, 12):
        assert map_wire_verb_to_plan_verb(v) == PlanVerb.MOVE
    for v in (13, 15, 16, 17):
        assert map_wire_verb_to_plan_verb(v) == PlanVerb.ACTIVATE
    for unmapped in (-1, 3, 4, 14, 18, 19, 99):
        assert map_wire_verb_to_plan_verb(unmapped) is None

    # 2) `count_false_pass_plan_labels` 精准检出激活掩码下的伪 `PASS_BAIT`，支持 Tensor/ndarray/含 None 序列。
    w_t = torch.tensor([[1, 18, 3, 18], [5, 1, 4, 19]], dtype=torch.long)
    p_t = torch.tensor(
        [
            [int(PlanVerb.PASS_BAIT), int(PlanVerb.PASS_BAIT), int(PlanVerb.PASS_BAIT), int(PlanVerb.PASS_BAIT)],
            [int(PlanVerb.PLAY), int(PlanVerb.PASS_BAIT), int(PlanVerb.END_PLAN), int(PlanVerb.PASS_BAIT)],
        ],
        dtype=torch.long,
    )
    m_t = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    assert count_false_pass_plan_labels(w_t, p_t, m_t) == 2
    assert count_false_pass_plan_labels([None, 1, 18], [int(PlanVerb.PASS_BAIT)] * 3, [1.0, 1.0, 0.0]) == 1
    assert count_false_pass_plan_labels(np.array([1, 18]), np.array([int(PlanVerb.PASS_BAIT), 0]), [1.0, 0.0]) == 0
    with pytest.raises(ValueError, match="shape mismatch"):
        count_false_pass_plan_labels([1, 2], [0], [1.0, 1.0])

    # 3) `_legal_root_plan_pairs` 对纯未映射动词帧返回空集，绝不混入伪 `PASS_BAIT` 或 `END_PLAN`。
    paths = [
        # 帧 0：仅含未映射底层动词（ResourceTap=18, AcceptOrPay=3, DeclineOrSkip=4, ResourceRecycle=19）
        [[0, 18, 0, 0], [1, 4, 0, 1], [0, 0, 0, 0]],
        [[0, 3, 0, 0], [0, 0, 0, 0]],
        [[0, 4, 0, 0], [0, 0, 0, 0]],
        [[0, 19, 0, 0], [1, 5, 0, 1], [0, 0, 0, 0]],
        # 帧 1：混合 Pass(1)、Play(5, ptr=4) 与 ResourceTap(18)
        [[0, 1, 0, 0], [0, 0, 0, 0]],
        [[0, 5, 0, 0], [1, 4, 0, 2], [0, 0, 0, 0]],
        [[0, 18, 0, 0], [1, 6, 0, 2], [0, 0, 0, 0]],
    ]
    syms: list[list[int]] = []
    offs = [0]
    for path in paths:
        syms.extend(path)
        offs.append(len(syms))
    seqs = {"symbols": np.asarray(syms, dtype=np.uint64), "offsets": np.asarray(offs, dtype=np.uint64)}
    frame_offs = np.array([0, 4, 7], dtype=np.int64)
    pairs = _legal_root_plan_pairs(seqs, frame_offs, num_frames=2, n_tokens=10)
    assert pairs[0] == set()
    assert pairs[1] == {(int(PlanVerb.PASS_BAIT), 10), (int(PlanVerb.PLAY), 4)}


def test_three_independent_supervision_masks_stage_b_and_stage_c():
    """验证 `action_supervision_mask`、`unique_root_plan_mask` 与 `branch_supervision_mask` 三掩码完全独立"""
    from tcg_ai.common.models.cot_v8 import compute_cot_losses

    cfg, wrapper = _make_wrapper(seed=2031)
    with torch.no_grad():
        wrapper.cot_rerank.out.weight.fill_(0.05)
        wrapper.cot_value.out.weight.fill_(0.05)

    raw = _build_synthetic_cot_batch(cfg, num_frames=2, seed=2032)
    raw_1 = _build_synthetic_cot_batch(cfg, num_frames=1, seed=2032)
    k = int(raw.frame_offsets[-1])

    def _make_tri_batch(
        action_mask: list[bool],
        plan_mask: list[bool],
        branch_mask: list[bool],
    ) -> CoTBatch:
        return CoTBatch(
            world_batch=raw.world_batch,
            sequences=raw.sequences,
            frame_offsets=raw.frame_offsets,
            masks=raw.masks,
            transition_feat=raw.transition_feat,
            trans_valid=raw.trans_valid,
            opp_threat_targets=raw.opp_threat_targets,
            stance_targets=raw.stance_targets,
            reserve_targets=raw.reserve_targets,
            plan_verb_targets=raw.plan_verb_targets,
            plan_ptr_targets=raw.plan_ptr_targets,
            plan_step_mask=torch.ones((2, PLAN_SLOTS), dtype=torch.float32),
            plan_ptr_mask=torch.ones((2, PLAN_SLOTS), dtype=torch.float32),
            v_pass_targets=torch.tensor([0.75, 0.25], dtype=torch.float32),
            v_disrupt_targets=torch.tensor([0.30, 0.65], dtype=torch.float32),
            v_branch_mask=torch.ones((2, 2), dtype=torch.float32),
            cand_p_disrupt_targets=torch.full((k,), 0.4, dtype=torch.float32),
            cand_v_pass_targets=torch.full((k,), 0.7, dtype=torch.float32),
            cand_v_disrupt_targets=torch.full((k,), 0.3, dtype=torch.float32),
            cand_branch_masks=torch.ones((k, 3), dtype=torch.float32),
            act_teacher_probs=raw.act_teacher_probs,
            value_targets=raw.value_targets,
            abstained=torch.tensor([False, False], dtype=torch.bool),
            action_supervision_mask=torch.tensor(action_mask, dtype=torch.bool),
            unique_root_plan_mask=torch.tensor(plan_mask, dtype=torch.bool),
            branch_supervision_mask=torch.tensor(branch_mask, dtype=torch.bool),
        )

    def _run_one_step(stage: str, batch: CoTBatch) -> dict[str, float]:
        _, w_local = _make_wrapper(seed=2031)
        with torch.no_grad():
            w_local.cot_rerank.out.weight.fill_(0.05)
            w_local.cot_value.out.weight.fill_(0.05)
        tr = CoTTrainer(
            w_local,
            CoTTrainConfig(
                stage_a_epochs=0,
                stage_b_epochs=1,
                stage_c_epochs=1,
                stage_b_lr=1e-3,
                stage_c_lr=1e-3,
                stage_c_read_lr_mult=1.0,
                anti_hallucination_weight=0.5,
                abstained_residual_weight=2.0,
            ),
        )
        groups = tr._set_stage_trainable(stage)
        params = [p for g in groups for p in g["params"]]
        opt = torch.optim.AdamW(groups, weight_decay=tr.config.weight_decay)
        return tr._step_batch(stage, batch, opt, params, p_tf=0.0)

    # 1) 近似打平 / 未映射动作帧：仅监督动作与胜率，彻底关闭唯一根规划、姿态与分支价值监督。
    b_act_only = _make_tri_batch([True, True], [False, False], [False, False])
    m_b_act = _run_one_step("B", b_act_only)
    assert all(np.isfinite(v) for v in m_b_act.values()), m_b_act
    assert m_b_act["loss_opp_read"] > 0.0
    assert m_b_act["loss_plan"] == 0.0
    assert m_b_act["loss_stance"] == 0.0
    assert m_b_act["loss_branch_value"] == 0.0
    assert m_b_act["loss_cand_branch"] == 0.0

    m_c_act = _run_one_step("C", b_act_only)
    assert all(np.isfinite(v) for v in m_c_act.values()), m_c_act
    assert m_c_act["loss_act"] > 0.0
    assert m_c_act["loss_value"] > 0.0
    assert m_c_act["loss_opp_read"] > 0.0
    assert m_c_act["loss_plan"] == 0.0
    assert m_c_act["loss_stance"] == 0.0
    assert m_c_act["loss_branch_value"] == 0.0
    assert m_c_act["loss_cand_branch"] == 0.0

    # 2) 混合批（帧 0 仅动作有效、帧 1 全部掩码）：`loss_act` 严格按 1 个有效帧归一，帧 1 触发反幻觉惩罚。
    b_mixed = _make_tri_batch([True, False], [False, False], [False, False])
    trainer_eval = CoTTrainer(wrapper, CoTTrainConfig(stage_a_epochs=0, stage_b_epochs=0, stage_c_epochs=1))
    wrapper.eval()
    with torch.no_grad():
        out1 = wrapper(
            raw_1.world_batch,
            sequences=raw_1.sequences,
            frame_offsets=raw_1.frame_offsets,
            masks=raw_1.masks,
            transition_feat=raw_1.transition_feat,
            trans_valid=raw_1.trans_valid,
            force_gate=True,
        )
        out2 = wrapper(
            b_mixed.world_batch,
            sequences=b_mixed.sequences,
            frame_offsets=b_mixed.frame_offsets,
            masks=b_mixed.masks,
            transition_feat=b_mixed.transition_feat,
            trans_valid=b_mixed.trans_valid,
            force_gate=True,
        )
    _, m_single = compute_cot_losses(out1, act_teacher_probs=trainer_eval._masked_act_probs(raw_1, out1))
    _, m_mixed_act = compute_cot_losses(out2, act_teacher_probs=trainer_eval._masked_act_probs(b_mixed, out2))
    assert m_mixed_act["loss_act"] == pytest.approx(m_single["loss_act"], abs=1e-6)

    m_c_mixed = _run_one_step("C", b_mixed)
    assert all(np.isfinite(v) for v in m_c_mixed.values()), m_c_mixed
    assert m_c_mixed["loss_act"] > 0.0
    assert m_c_mixed["loss_value"] > 0.0
    assert m_c_mixed["loss_opp_read"] > 0.0
    assert m_c_mixed["loss_anti_hallucination"] > 0.0
    assert m_c_mixed["loss_plan"] == 0.0
    assert m_c_mixed["loss_stance"] == 0.0
    assert m_c_mixed["loss_branch_value"] == 0.0
    assert m_c_mixed["loss_cand_branch"] == 0.0

    # 3) 仅分支价值有效：动作/胜率/规划/姿态严格为 0.0，分支价值与候选分支损失严格为正且无 NaN。
    b_branch_only = _make_tri_batch([False, False], [False, False], [True, True])
    m_c_branch = _run_one_step("C", b_branch_only)
    assert all(np.isfinite(v) for v in m_c_branch.values()), m_c_branch
    assert m_c_branch["loss_branch_value"] > 0.0
    assert m_c_branch["loss_cand_branch"] > 0.0
    assert m_c_branch["loss_opp_read"] > 0.0
    assert m_c_branch["loss_anti_hallucination"] > 0.0
    assert m_c_branch["loss_act"] == 0.0
    assert m_c_branch["loss_value"] == 0.0
    assert m_c_branch["loss_plan"] == 0.0
    assert m_c_branch["loss_stance"] == 0.0

    # 4) 仅唯一根规划有效：规划与姿态严格为正，动作/胜率/分支价值严格为 0.0。
    b_plan_only = _make_tri_batch([False, False], [True, True], [False, False])
    m_c_plan = _run_one_step("C", b_plan_only)
    assert all(np.isfinite(v) for v in m_c_plan.values()), m_c_plan
    assert m_c_plan["loss_plan"] > 0.0
    assert m_c_plan["loss_stance"] > 0.0
    assert m_c_plan["loss_act"] == 0.0
    assert m_c_plan["loss_value"] == 0.0
    assert m_c_plan["loss_branch_value"] == 0.0
    assert m_c_plan["loss_cand_branch"] == 0.0


def test_opp_read_mask_zero_nan_and_honest_auc_missing_core_dims():
    """验证 `opp_read_mask` 全零/局部屏蔽零 NaN 无假负例泄漏，且诚实 AUC 显式暴露缺失与零正例核心维"""
    from tcg_ai.common.models.cot_v8 import OPP_THREAT_NAMES, compute_cot_losses
    from tcg_ai.games.riftbound.evaluation.train_cot_v8_cli import (
        _compute_auc_slice,
        evaluate_holdout_read_metrics,
    )

    cfg, wrapper = _make_wrapper(seed=2041)
    raw = _build_synthetic_cot_batch(cfg, num_frames=8, seed=2042)
    b = 8
    out = wrapper(raw.world_batch, force_gate=True, detach_base_for_cot=True)
    out.opp_threat_logits.retain_grad()

    # 1) 全零 `opp_read_mask` 且目标全 NaN：损失严格为 0.0、有限无 NaN、无梯度污染。
    nan_tgt = torch.full((b, NUM_OPP_THREAT_DIMS), float("nan"), dtype=torch.float32)
    loss_zero, m_zero = compute_cot_losses(
        out,
        opp_threat_targets=nan_tgt,
        opp_read_mask=torch.zeros((b, NUM_OPP_THREAT_DIMS), dtype=torch.float32),
        weights={"opp_read": 1.0, "stance": 0.0, "plan": 0.0, "act": 0.0, "value": 0.0, "delta_l2": 0.0},
    )
    assert torch.isfinite(loss_zero) and m_zero["loss_opp_read"] == 0.0

    # 2) 前 6 维掩码为 0（且置 NaN 极端脏值），仅监督后 4 维：前 6 维零梯度且损失严格等于后 4 维 BCE。
    partial_tgt = torch.zeros((b, NUM_OPP_THREAT_DIMS), dtype=torch.float32)
    partial_tgt[:, :6] = float("nan")
    partial_tgt[::2, 6:] = 1.0
    partial_mask = torch.zeros((b, NUM_OPP_THREAT_DIMS), dtype=torch.float32)
    partial_mask[:, 6:] = 1.0
    loss_part, m_part = compute_cot_losses(
        out,
        opp_threat_targets=partial_tgt,
        opp_read_mask=partial_mask,
        weights={"opp_read": 1.0, "stance": 0.0, "plan": 0.0, "act": 0.0, "value": 0.0, "delta_l2": 0.0},
    )
    assert torch.isfinite(loss_part) and m_part["loss_opp_read"] > 0.0
    loss_part.backward()
    assert out.opp_threat_logits.grad is not None
    assert torch.isfinite(out.opp_threat_logits.grad).all()
    assert float(out.opp_threat_logits.grad[:, :6].abs().max().item()) == 0.0
    assert float(out.opp_threat_logits.grad[:, 6:].abs().max().item()) > 0.0

    # 3) 诚实核心 AUC 报告：前 6 维全屏蔽（核心维 0/2 有效帧=0），核心维 8 有效但 0 正例，仅核心维 6 可定义。
    probs_np = np.linspace(0.1, 0.9, b * NUM_OPP_THREAT_DIMS, dtype=np.float64).reshape(b, NUM_OPP_THREAT_DIMS)
    labels_np = np.zeros((b, NUM_OPP_THREAT_DIMS), dtype=np.float64)
    labels_np[b // 2 :, 6] = 1.0  # 仅 OPP_WILL_RESPOND_WINDOW(6) 有正负例
    labels_np[:, 8] = 0.0  # OPP_WILL_FLIP_SITE_OR_KILL(8) 有效帧 8 但 0 正例
    mask_np = np.zeros((b, NUM_OPP_THREAT_DIMS), dtype=np.float32)
    mask_np[:, 6:] = 1.0

    honest = compute_honest_opp_read_auc(probs_np, labels_np, mask_np)
    assert honest["core_total_dims"] == 4
    assert honest["core_defined_dims"] == 1
    assert honest["core_auc_complete"] is False
    assert honest["core_auc_complete_mean"] is None
    assert honest["core_auc_mean"] == pytest.approx(1.0)
    assert honest["missing_or_zero_pos_core_dims"] == [
        "OPP_PLAYABLE_REACTION_NOW",
        "OPP_CONCEALED_READY_THREAT",
        "OPP_WILL_FLIP_SITE_OR_KILL",
    ]
    assert honest["per_dim_valid_frames"]["OPP_PLAYABLE_REACTION_NOW"] == 0
    assert honest["per_dim_valid_frames"]["OPP_WILL_FLIP_SITE_OR_KILL"] == b
    assert honest["per_dim_pos_counts"]["OPP_WILL_FLIP_SITE_OR_KILL"] == 0
    assert honest["per_dim_pos_counts"]["OPP_WILL_RESPOND_WINDOW"] == b // 2

    # 校验 CLI `_compute_auc_slice`、`evaluate_holdout_read_metrics` 与 `CoTTrainer` 详版口径一致。
    cli_slice = _compute_auc_slice(probs_np, labels_np, np.ones(b, dtype=bool), opp_read_mask=mask_np)
    assert cli_slice["core_defined_dims"] == 1 and cli_slice["core_total_dims"] == 4
    assert cli_slice["core_auc_complete"] is False
    assert cli_slice["missing_or_zero_pos_core_dims"] == honest["missing_or_zero_pos_core_dims"]
    assert cli_slice["per_dim_pos_counts"] == honest["per_dim_pos_counts"]
    assert cli_slice["per_dim_valid_frames"] == honest["per_dim_valid_frames"]

    masked_batch = CoTBatch(
        world_batch=raw.world_batch,
        sequences=raw.sequences,
        frame_offsets=raw.frame_offsets,
        masks=raw.masks,
        transition_feat=raw.transition_feat,
        trans_valid=raw.trans_valid,
        opp_threat_targets=torch.from_numpy(labels_np.astype(np.float32)),
        opp_read_mask=torch.from_numpy(mask_np),
    )
    trainer = CoTTrainer(wrapper)
    tr_detail = trainer.evaluate_opp_read_auc_detailed([masked_batch])
    assert tr_detail["core_defined_dims"] == 1 and tr_detail["core_total_dims"] == 4
    assert tr_detail["missing_or_zero_pos_core_dims"] == honest["missing_or_zero_pos_core_dims"]
    assert set(tr_detail["per_dim_pos_counts"].keys()) == set(OPP_THREAT_NAMES)

    hm = evaluate_holdout_read_metrics(wrapper, [masked_batch], nontrivial_filter=False)
    merged_hm = hm["all_frames"]["merged"]
    assert merged_hm["core_defined_dims"] == 1 and merged_hm["core_total_dims"] == 4
    assert merged_hm["missing_or_zero_pos_core_dims"] == honest["missing_or_zero_pos_core_dims"]


def test_evaluate_branch_value_diagnostics_calibration_ranking_and_sign_acc():
    """验证分支价值诊断 7 项硬指标：BCE >= 熵下界、Brier、相关系数、候选排序一致率与双侧有效方向准确率"""
    import json

    cfg, wrapper = _make_wrapper(seed=2051)
    raw = _build_synthetic_cot_batch(cfg, num_frames=4, seed=2052)
    k = int(raw.frame_offsets[-1])  # 4 帧 × 3 候选 = 12 候选

    # 帧 0/1：双侧同时有效（0: v_pass > v_disrupt；1: v_pass < v_disrupt）；帧 2：仅 pass 有效；帧 3：被掩码剔除。
    v_pass_t = torch.tensor([0.80, 0.25, 0.65, 0.90], dtype=torch.float32)
    v_disr_t = torch.tensor([0.20, 0.75, 0.50, 0.10], dtype=torch.float32)
    v_bm = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    branch_sup = torch.tensor([True, True, True, False], dtype=torch.bool)

    cand_p = torch.full((k,), 0.4, dtype=torch.float32)
    cand_vp = torch.tensor([0.2, 0.5, 0.9] * 4, dtype=torch.float32)
    cand_vd = torch.tensor([0.1, 0.4, 0.8] * 4, dtype=torch.float32)
    cand_m = torch.ones((k, 3), dtype=torch.float32)

    batch = CoTBatch(
        world_batch=raw.world_batch,
        sequences=raw.sequences,
        frame_offsets=raw.frame_offsets,
        masks=raw.masks,
        transition_feat=raw.transition_feat,
        trans_valid=raw.trans_valid,
        opp_threat_targets=raw.opp_threat_targets,
        stance_targets=raw.stance_targets,
        reserve_targets=raw.reserve_targets,
        plan_verb_targets=raw.plan_verb_targets,
        plan_ptr_targets=raw.plan_ptr_targets,
        plan_step_mask=raw.plan_step_mask,
        v_pass_targets=v_pass_t,
        v_disrupt_targets=v_disr_t,
        v_branch_mask=v_bm,
        cand_p_disrupt_targets=cand_p,
        cand_v_pass_targets=cand_vp,
        cand_v_disrupt_targets=cand_vd,
        cand_branch_masks=cand_m,
        act_teacher_probs=raw.act_teacher_probs,
        value_targets=raw.value_targets,
        abstained=torch.zeros(4, dtype=torch.bool),
        branch_supervision_mask=branch_sup,
    )

    diag = evaluate_branch_value_diagnostics(wrapper, [batch])
    json.dumps(diag, allow_nan=False)
    assert diag["num_branch_value_entries"] == 5  # 帧0(2) + 帧1(2) + 帧2(1) + 帧3(掩码掉)
    assert diag["both_branches_valid_frames"] == 2
    assert diag["pass_minus_disrupt_evaluated_frames"] == 2
    assert diag["cand_ranking_pairs"] == 9  # 3 有效帧 × C(3,2) = 9 候选对
    assert diag["val_branch_bce"] is not None and diag["val_branch_bce_entropy_floor"] is not None
    assert diag["val_branch_bce_gap"] is not None and diag["val_branch_bce_gap"] >= 0.0
    assert diag["val_branch_bce"] >= diag["val_branch_bce_entropy_floor"] - 1e-12
    assert diag["val_branch_bce_gap"] == pytest.approx(
        diag["val_branch_bce"] - diag["val_branch_bce_entropy_floor"], abs=1e-9
    )
    assert diag["val_branch_brier"] is not None and 0.0 <= diag["val_branch_brier"] <= 1.0
    assert diag["cand_value_ranking_acc"] is not None and 0.0 <= diag["cand_value_ranking_acc"] <= 1.0
    assert diag["pass_minus_disrupt_sign_acc"] is not None and 0.0 <= diag["pass_minus_disrupt_sign_acc"] <= 1.0

    # 用完美预测器直核数学精确性：BCE gap -> 0、Brier -> 0、Pearson -> 1.0、双侧方向准确率 -> 1.0、候选排序 -> 1.0。
    from tcg_ai.common.models.cot_v8 import BranchPlanOutput, CandidateBranchOutput, CoTForwardOutput

    orig_fwd = wrapper.forward
    teacher_q = (1.0 - cand_p) * cand_vp + cand_p * cand_vd

    def _perfect_fwd(*args, **kwargs):
        out_real = orig_fwd(*args, **kwargs)
        p_plan = BranchPlanOutput(
            verb_logits=out_real.plan.verb_logits,
            ptr_logits=out_real.plan.ptr_logits,
            pred_verbs=out_real.plan.pred_verbs,
            pred_ptrs=out_real.plan.pred_ptrs,
            slot_hidden=out_real.plan.slot_hidden,
            branch_divergence=out_real.plan.branch_divergence,
            v_pass_logit=torch.logit(v_pass_t),
            v_disrupt_logit=torch.logit(v_disr_t),
        )
        p_cb = (
            CandidateBranchOutput(
                eval_mask=out_real.cand_branch.eval_mask,
                p_disrupt_logit=out_real.cand_branch.p_disrupt_logit,
                p_disrupt=out_real.cand_branch.p_disrupt,
                v_pass_logit=out_real.cand_branch.v_pass_logit,
                v_disrupt_logit=out_real.cand_branch.v_disrupt_logit,
                q_branch=teacher_q,
            )
            if out_real.cand_branch is not None
            else None
        )
        return CoTForwardOutput(
            gate=out_real.gate,
            base_world=out_real.base_world,
            base_scores=out_real.base_scores,
            log_pi_final=out_real.log_pi_final,
            delta_cot=out_real.delta_cot,
            v_pub_logit_final=out_real.v_pub_logit_final,
            v_cot_delta=out_real.v_cot_delta,
            opp_threat_logits=out_real.opp_threat_logits,
            opp_threat_probs=out_real.opp_threat_probs,
            stance_logits=out_real.stance_logits,
            reserve_logits=out_real.reserve_logits,
            plan=p_plan,
            cand_branch=p_cb,
        )

    wrapper.forward = _perfect_fwd  # type: ignore[method-assign]
    try:
        perf = evaluate_branch_value_diagnostics(wrapper, [batch])
    finally:
        wrapper.forward = orig_fwd  # type: ignore[method-assign]

    assert perf["val_branch_bce_gap"] == pytest.approx(0.0, abs=1e-6)
    assert perf["val_branch_brier"] == pytest.approx(0.0, abs=1e-6)
    assert perf["val_branch_pearson_corr"] == pytest.approx(1.0, abs=1e-6)
    assert perf["pass_minus_disrupt_sign_acc"] == pytest.approx(1.0)
    assert perf["cand_value_ranking_acc"] == pytest.approx(1.0)


def test_align_train_eval_candidate_selection_and_early_exit_fast_path():
    """验证默认 `align_train_eval_candidate_selection=True` 训练/推理候选对齐，及真早退门控零子模块调用与逐位一致"""
    cfg, wrapper = _make_wrapper(seed=2061)

    # 1) 构造 1 帧含 8 条普通 Move 候选的批次（超过 cand_branch_top_k=4），核验训练/推理候选选择严格对齐。
    base_1 = _build_synthetic_cot_batch(cfg, num_frames=1, seed=2062)
    paths_8 = [[[0, 10, 0, 0], [1, 4 + (i % 6), 0, 1], [0, 0, 0, 0]] for i in range(8)]
    seq_syms: list[list[int]] = []
    seq_offs = [0]
    mask_syms: list[list[int]] = []
    mask_offs = [0]
    step0 = [[0, 10, 0, 0]]
    for p in paths_8:
        seq_syms.extend(p)
        seq_offs.append(len(seq_syms))
        for pos, sym in enumerate(p):
            mask_syms.extend(step0 if pos == 0 else [sym])
            mask_offs.append(len(mask_syms))
    seqs_8 = {"symbols": np.asarray(seq_syms, dtype=np.uint64), "offsets": np.asarray(seq_offs, dtype=np.uint64)}
    masks_8 = {"symbols": np.asarray(mask_syms, dtype=np.uint64), "offsets": np.asarray(mask_offs, dtype=np.uint64)}
    f_offs_8 = np.array([0, 8], dtype=np.int64)
    tf_8 = np.zeros((8, 28), dtype=np.float32)
    tf_8[:, 23] = 1.0
    batch_8 = CoTBatch(
        world_batch=base_1.world_batch,
        sequences=seqs_8,
        frame_offsets=f_offs_8,
        masks=masks_8,
        transition_feat=tf_8,
        trans_valid=np.ones(1, dtype=np.bool_),
        opp_threat_targets=base_1.opp_threat_targets,
        stance_targets=base_1.stance_targets,
        reserve_targets=base_1.reserve_targets,
        plan_verb_targets=base_1.plan_verb_targets,
        plan_ptr_targets=base_1.plan_ptr_targets,
        plan_step_mask=base_1.plan_step_mask,
        cand_p_disrupt_targets=torch.full((8,), 0.4, dtype=torch.float32),
        cand_v_pass_targets=torch.full((8,), 0.7, dtype=torch.float32),
        cand_v_disrupt_targets=torch.full((8,), 0.3, dtype=torch.float32),
        cand_branch_masks=torch.ones((8, 3), dtype=torch.float32),
        act_teacher_probs=torch.full((8,), 1.0 / 8.0, dtype=torch.float32),
        value_targets=base_1.value_targets,
        abstained=torch.zeros(1, dtype=torch.bool),
    )

    # 先测纯推理 `eval_mask` 基线（仅选 Top-4 关键候选）。
    wrapper.eval()
    with torch.no_grad():
        eval_out = wrapper(
            batch_8.world_batch,
            sequences=batch_8.sequences,
            frame_offsets=batch_8.frame_offsets,
            masks=batch_8.masks,
            transition_feat=batch_8.transition_feat,
            trans_valid=batch_8.trans_valid,
            force_gate=True,
        )
    assert eval_out.cand_branch is not None
    infer_eval_mask = eval_out.cand_branch.eval_mask.clone()
    assert int(infer_eval_mask.sum().item()) == 4

    captured_masks: list[torch.Tensor] = []

    def _capture_cand_mask(_mod, inputs):
        # CandidateBranchEvaluator.forward 的第 7 个位置参数（下标 6）为 eval_mask。
        captured_masks.append(inputs[6].detach().clone())

    assert wrapper.cand_branch_eval is not None
    h_cap = wrapper.cand_branch_eval.register_forward_pre_hook(_capture_cand_mask)
    try:
        # 默认 align_train_eval_candidate_selection=True：训练期仅评估与推理完全同源的 4 个关键候选。
        tr_aligned = CoTTrainer(wrapper, CoTTrainConfig(stage_a_epochs=0, stage_b_epochs=1, stage_c_epochs=0))
        assert tr_aligned.config.align_train_eval_candidate_selection is True
        g_b = tr_aligned._set_stage_trainable("B")
        p_b = [p for g in g_b for p in g["params"]]
        tr_aligned._step_batch("B", batch_8, torch.optim.AdamW(g_b), p_b, p_tf=0.0)
        assert len(captured_masks) == 1
        assert torch.equal(captured_masks[0], infer_eval_mask)

        # 关闭对齐（align_train_eval_candidate_selection=False）：退回旧行为注入全部 8 个教师候选。
        captured_masks.clear()
        tr_unaligned = CoTTrainer(
            wrapper,
            CoTTrainConfig(
                stage_a_epochs=0,
                stage_b_epochs=1,
                stage_c_epochs=0,
                align_train_eval_candidate_selection=False,
            ),
        )
        g_b2 = tr_unaligned._set_stage_trainable("B")
        p_b2 = [p for g in g_b2 for p in g["params"]]
        tr_unaligned._step_batch("B", batch_8, torch.optim.AdamW(g_b2), p_b2, p_tf=0.0)
        assert len(captured_masks) == 1
        assert int(captured_masks[0].sum().item()) == 8
    finally:
        h_cap.remove()

    # 2) 真早退门控快路径：推理模式全非门控帧时零调用全部 CoT 子模块，且策略/价值与常规路径逐位完全一致。
    _, w_fast = _make_wrapper(seed=2063)
    with torch.no_grad():
        w_fast.cot_rerank.out.weight.normal_(std=1.5)
        w_fast.cot_value.out.weight.normal_(std=0.8)
        w_fast.cot_value.out.bias.fill_(0.4)
        w_fast.window_residual.proj.weight.normal_(std=0.2)

    submodules = {
        "window_residual": w_fast.window_residual,
        "opp_read": w_fast.opp_read,
        "stance_budget": w_fast.stance_budget,
        "branch_plan": w_fast.branch_plan,
        "cand_branch_eval": w_fast.cand_branch_eval,
        "cot_rerank": w_fast.cot_rerank,
        "cot_value": w_fast.cot_value,
    }
    call_counts = {name: 0 for name in submodules}
    handles = []
    for name, mod in submodules.items():
        assert mod is not None
        handles.append(
            mod.register_forward_pre_hook(lambda _m, _inp, n=name: call_counts.__setitem__(n, call_counts[n] + 1))
        )

    try:
        # 2a) 推理模式 + disable_gate=True（全批 gate.active=False）：触发真早退，零子模块被调用！
        w_fast.eval()
        with torch.no_grad():
            out_fast = w_fast(
                batch_8.world_batch,
                sequences=batch_8.sequences,
                frame_offsets=batch_8.frame_offsets,
                masks=batch_8.masks,
                transition_feat=batch_8.transition_feat,
                trans_valid=batch_8.trans_valid,
                disable_gate=True,
            )
        assert all(cnt == 0 for cnt in call_counts.values()), call_counts
        assert out_fast.cand_branch is None
        traces_fast = w_fast.export_coach_trace(out_fast)
        assert len(traces_fast) == 1 and traces_fast[0]["gate_active"] is False

        # 2b) 对照常规路径（train 模式关闭早退但同样 disable_gate=True，dropout=0）：验证输出逐位完全一致！
        w_fast.train()
        w_fast.base_model.eval()
        with torch.no_grad():
            out_regular = w_fast(
                batch_8.world_batch,
                sequences=batch_8.sequences,
                frame_offsets=batch_8.frame_offsets,
                masks=batch_8.masks,
                transition_feat=batch_8.transition_feat,
                trans_valid=batch_8.trans_valid,
                disable_gate=True,
            )
        assert all(cnt == 1 for cnt in call_counts.values()), call_counts
        assert out_fast.log_pi_final is not None and out_regular.log_pi_final is not None
        assert out_fast.delta_cot is not None and out_regular.delta_cot is not None
        assert float((out_fast.log_pi_final - out_regular.log_pi_final).abs().max().item()) == 0.0
        assert float((out_fast.v_pub_logit_final - out_regular.v_pub_logit_final).abs().max().item()) == 0.0
        assert float(out_fast.delta_cot.abs().max().item()) == 0.0
        assert float(out_fast.v_cot_delta.abs().max().item()) == 0.0
    finally:
        for h in handles:
            h.remove()
