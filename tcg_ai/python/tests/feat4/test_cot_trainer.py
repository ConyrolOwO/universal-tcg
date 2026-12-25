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
    NUM_OPP_THREAT_DIMS,
    PLAN_SLOTS,
    BeliefPlanCoTWrapper,
    CoTConfig,
    PlanVerb,
    StanceKind,
)
from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.training.cot_trainer import (
    CoTBatch,
    CoTTrainConfig,
    CoTTrainer,
    cosine_scheduled_sampling_prob,
    load_cot_adapter,
    save_cot_adapter,
)


def _build_synthetic_cot_batch(
    cfg: V4ModelConfig,
    *,
    num_frames: int = 16,
    seed: int = 20261225,
    abstained_fraction: float = 0.0,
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
            headers[t0 + k] = [10, 0, 0, 0, (13 if is_abstained else (2 + 5 * int(high_threat) + k) % 14)]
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
