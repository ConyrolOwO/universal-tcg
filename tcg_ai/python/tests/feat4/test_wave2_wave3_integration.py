"""Wave 2–4 新增核心模块的跨模块端到端接口契约联调测试。

覆盖六条纯 `tcg_ai` 内部跨模块链路（严守 `common` 零游戏层依赖边界）：
1. `scorecard.py` JSON → `train_exploiter.resolve_focus_decks` 与 `_FocusedExploiterSlotScheduler`；
2. `archetype_router.py`（真实 36 套赛事构筑聚类与 LoRA Soup 路由）→ `meta_optimizer.py`；
3. `cot_v8.py` → `cot_trainer.py`（`CoTTrainer.fit` + 旁路权重原子保存/重载）→ `v8_probe.py`；
4. `ood_deck_audit.py`（`OodHoldoutSuite` 主牌 SHA-256 签名）→ `human_calibration.SeenDeckIndex`；
5. `endgame_bank.py` / `human_replay_miner.py` JSONL → `train.py::build_endgame_curriculum` 与 `_reset_and_fold_slots`；
6. `cot_dataset.py` → `CoTTrainer.fit()` → `cot_coach.py::format_cot_coach_cards_from_output` V8.5 全栈闭环。
"""

from __future__ import annotations

import base64
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.common.cli import train as train_cli
from tcg_ai.common.cli import train_exploiter
from tcg_ai.common.evaluation import scorecard
from tcg_ai.common.features.batch import FEAT4_COLUMNS, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_file_sha256
from tcg_ai.common.models import lora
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
    load_cot_adapter,
    save_cot_adapter,
)
from tcg_ai.common.training.endgame_curriculum import HoldoutLeakageError
from tcg_ai.common.training.runtime import ROOT
from tcg_ai.games.riftbound.adapters.cot_coach import (
    COT_COACH_CARD_SCHEMA_VERSION,
    format_cot_coach_cards_from_output,
)
from tcg_ai.games.riftbound.evaluation.cot_dataset import (
    CoTDatasetConfig,
    CoTEpisode,
    CoTEpisodeFrame,
    build_train_val_cot_batches,
    load_cot_dataset_snapshot,
    save_cot_dataset_snapshot,
)
from tcg_ai.games.riftbound.evaluation.endgame_bank import (
    EndgameBankRecord,
    export_jsonl,
)
from tcg_ai.games.riftbound.evaluation.human_calibration import (
    SeenDeckIndex,
    canonical_mainboard_signature,
    evaluate_human_calibration,
    parse_calibration_record,
)
from tcg_ai.games.riftbound.evaluation.human_replay_miner import run_smoke_benchmark
from tcg_ai.games.riftbound.evaluation.v8_probe import (
    V81CounterfactualReport,
    evaluate_counterfactual_faithfulness,
)
from tcg_ai.games.riftbound.specialization.archetype_router import (
    ArchetypeExpert,
    ArchetypeLoRASoupRouter,
    DeckListSpec,
    DualScaleDeckEmbedder,
    PilotBiasRiskScorer,
    cluster_decks_by_mechanics,
    cluster_decks_by_overlap,
    load_deck_spec,
)
from tcg_ai.games.riftbound.specialization.meta_optimizer import (
    CandidateDeckProfile,
    CardMarginalEffect,
    MetaDeckOptimizer,
    MetaTarget,
    optimize_sideboard_plan,
)
from tcg_ai.games.riftbound.specialization.ood_deck_audit import (
    OodHoldoutSuiteConfig,
    OodStratum,
    build_ood_holdout_deck_suite,
)

TOURNAMENT_DECKS_DIR = ROOT / "tcg_database/games/riftbound/decks/tournament"


def _build_tiny_cot_batch(cfg: V4ModelConfig, *, num_frames: int = 12, seed: int = 42) -> CoTBatch:
    """构造带清晰威胁信号与对偶反事实标签的合成 `CoTBatch` 供联调测试使用。"""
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

    seq_syms: list[list[int]] = []
    seq_offs = [0]
    mask_syms: list[list[int]] = []
    mask_offs = [0]
    frame_offs = [0]
    trans_rows: list[np.ndarray] = []
    act_probs_list: list[float] = []
    cf_act_probs_list: list[float] = []

    for f in range(num_frames):
        high = (f % 2) == 1
        showdown = (f % 2) == 0
        glob[f, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [
            4 + (f % 4),
            1,
            0 if showdown else 1,
            1,
            5,
            1 if showdown else 0,
            1 if showdown else 0,
            3 if showdown else -1,
            1 if showdown else -1,
            1 if showdown else -1,
            1 if showdown else 0,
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
            3 if high else 1,
            2 if high else 1,
            2 if high else 1,
            24,
            2,
            int(high),
        ]

        t0 = f * n_tok
        headers[t0 : t0 + 3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
        headers[t0 + 3] = [4, 5, 0, 0, 1]
        for k in range(4, n_tok):
            headers[t0 + k] = [10, 0, 0, 0, (2 + 5 * int(high) + k) % 14]
            entities[t0 + k, 0] = 6 if high else 2
            entities[t0 + k, 8] = int(k < 7)
            entities[t0 + k, 13] = int(k == 9 and high)

        pages[f] = [f, t0, n_tok, bucket]
        for k in range(n_tok):
            page_keys[t0 + k] = [0, f + 1, k, 1]
        frames[f] = [0, f + 1, 1, t0, n_tok, n_tok, bucket, f * n_tok * n_tok, f, 1]

        opp_targets[f] = 1.0 if high else 0.0
        cf_opp[f] = 0.0 if high else 1.0
        if high:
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
            cf_plan_verbs[f] = [int(PlanVerb.MOVE), int(PlanVerb.PLAY), int(PlanVerb.MOVE), int(PlanVerb.PASS_BAIT)]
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
            plan_verbs[f] = [int(PlanVerb.MOVE), int(PlanVerb.PLAY), int(PlanVerb.MOVE), int(PlanVerb.PASS_BAIT)]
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

        first_verb = 1 if showdown else 2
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
        abstained=torch.zeros(num_frames, dtype=torch.bool),
        counterfactual_opp_read=torch.from_numpy(cf_opp),
        counterfactual_stance_targets=torch.from_numpy(cf_stance),
        counterfactual_reserve_targets=torch.from_numpy(cf_reserve),
        counterfactual_plan_verbs=torch.from_numpy(cf_plan_verbs),
        counterfactual_plan_ptrs=torch.from_numpy(cf_plan_ptrs),
        counterfactual_act_probs=torch.tensor(cf_act_probs_list, dtype=torch.float32),
        counterfactual_value_targets=torch.from_numpy(cf_val),
    )


def test_scorecard_json_feeds_train_exploiter_focus_decks_and_scheduler(tmp_path: Path) -> None:
    """`scorecard.py` 真实格式 JSON 直喂 `train_exploiter.resolve_focus_decks` 与聚焦调度器零字段漂移。"""
    deck_paths = sorted(TOURNAMENT_DECKS_DIR.glob("*.json"))
    assert len(deck_paths) >= 36
    deck_ids = [load_deck_spec(p).deck_id for p in deck_paths]

    # 构造 36 套构筑真实分胜率轨迹，令下标 [3, 9, 14, 21, 30] 明确成为 Worst-5。
    intended_worst = [deck_ids[i] for i in (3, 9, 14, 21, 30)]
    worst_set = set(intended_worst)
    game_records: list[dict] = []
    for idx, did in enumerate(deck_ids):
        wins = [0.0, 0.0, 0.0, 1.0] if did in worst_set else [1.0, 1.0, 1.0, 0.0]
        for g_idx, w in enumerate(wins):
            game_records.append(
                {
                    "seat": (idx + g_idx) % 2,
                    "won": w,
                    "deck_id": did,
                    "steps": 48,
                    "model_frames": 20,
                    "trans_valid_frames": 20,
                }
            )

    dim6 = scorecard.compute_opening_tempo_metrics(game_records, top_worst_k=5)
    dimensions = {
        "lethal_combo": {"skipped": True},
        "tactical_safety": {"skipped": True},
        "closed_vs_open": {"skipped": True},
        "ood_closed": {"skipped": True},
        "value_calibration_plasticity": {"skipped": True},
        "opening_tempo_health": dim6,
    }
    report = {
        "schema": scorecard.SCORECARD_SCHEMA,
        "weights": "synthetic_u13723.inference.safetensors",
        "weights_sha256": "0" * 64,
        "feature_set": ["feat4", "trans28.v1"],
        "value_head_residual_dim": 128,
        "primary_decode_metric": scorecard.PRIMARY_DECODE_MODE,
        "action_rules": scorecard.SCORECARD_RULES.metadata(),
        "compat_load": False,
        "quick": True,
        "elapsed_seconds": 1.2,
        "dimensions": dimensions,
        "gate_verdict": scorecard.evaluate_scorecard_gates(dimensions, has_transition=True),
    }
    md_text = scorecard.render_scorecard_markdown(report)
    assert "Worst-5" in md_text or "opening_tempo_health" in md_text

    scorecard_path = tmp_path / "scorecard_u13723.json"
    scorecard_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1) 直接路径与 `@路径` 两种 CLI 传参口径均应零漂移解析出完全相同的 Worst-5。
    names_plain, indices_plain = train_exploiter.resolve_focus_decks([str(scorecard_path)], deck_ids)
    names_at, indices_at = train_exploiter.resolve_focus_decks([f"@{scorecard_path}"], deck_ids)
    expected_worst_ids = [row["deck_id"] for row in dim6["worst5_decks"]]
    assert names_plain == names_at == expected_worst_ids
    assert set(names_plain) == worst_set
    assert [deck_ids[i] for i in indices_plain] == expected_worst_ids
    assert indices_plain == indices_at

    # 2) 验证加权概率分布与配对换席聚焦调度器契约。
    focus_prob = 0.65
    weights = train_exploiter.build_focus_deck_weights(len(deck_ids), indices_plain, focus_prob)
    assert weights is not None and len(weights) == len(deck_ids)
    assert sum(weights) == pytest.approx(1.0, abs=1e-9)
    assert sum(weights[i] for i in indices_plain) == pytest.approx(focus_prob, abs=1e-9)

    scheduler = train_exploiter._FocusedExploiterSlotScheduler(
        len(deck_ids),
        random.Random(20261225),
        indices_plain,
        focus_prob,
    )
    focus_idx_set = set(indices_plain)
    focus_hits = 0
    total_slots = 0
    seen_focus: set[int] = set()
    for _ in range(300):
        d0_a, d1_a, seed_a, seat_a = scheduler.draw()
        d0_b, d1_b, seed_b, seat_b = scheduler.draw()
        assert (d0_a, d1_a, seed_a) == (d0_b, d1_b, seed_b)
        assert (seat_a, seat_b) == (0, 1)
        for d_idx in (d0_a, d1_a):
            total_slots += 1
            if d_idx in focus_idx_set:
                focus_hits += 1
                seen_focus.add(d_idx)
    assert seen_focus == focus_idx_set
    assert 0.56 <= focus_hits / total_slots <= 0.74


def test_archetype_router_36_decks_feeds_meta_optimizer_and_sideboard(ext, pack_path, decks_dir) -> None:
    """真实 36 套赛事构筑经 `archetype_router` 聚类与 LoRA Soup 路由后直连 `MetaDeckOptimizer` 与换备求解。"""
    deck_paths = sorted(Path(decks_dir).glob("*.json"))
    decks = [load_deck_spec(p) for p in deck_paths]
    assert len(decks) >= 36
    by_id = {d.deck_id: d for d in decks}

    # 1) 使用真实卡池结构特征执行双尺度嵌入、重叠聚类与机制聚类。
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True)
    card_ids = list(pool.card_ids)
    table = load_aligned_card_features(
        card_ids,
        struct_features=pool.card_struct_features(),
        fallback_emb_dim=64,
    )
    embedder = DualScaleDeckEmbedder(card_ids=card_ids, card_table=table)
    bundles = [embedder.embed(d) for d in decks]
    overlap_clusters = cluster_decks_by_overlap(decks, max_distance=0.45)
    mech_clusters = cluster_decks_by_mechanics(bundles, n_clusters=8, seed=42)
    assert sum(len(c.member_deck_ids) for c in overlap_clusters) == len(decks)
    assert sum(len(c.member_deck_ids) for c in mech_clusters) == len(decks)
    assert len(mech_clusters) == 8

    # 2) 用前 6 个原型簇质心构建 LoRA Soup 路由器，验证近邻路由与远距 OOD 安全回退。
    top_clusters = mech_clusters[:6]
    tiny_cfg = V4ModelConfig.tiny(d_model=32, d_ff=64, nhead=4, encoder_layers=1, decoder_layers=1, transition_dim=0)
    torch.manual_seed(17)
    base_model = V4Model(tiny_cfg, table).eval()
    experts: list[ArchetypeExpert] = []
    for idx, cluster in enumerate(top_clusters):
        lora_model = deepcopy(base_model)
        lora.inject(lora_model, rank=8, seed=idx + 1)
        with torch.no_grad():
            for name, param in lora_model.named_parameters():
                if name.endswith(".lora_b"):
                    param.fill_(0.01 * (idx + 1))
        experts.append(
            ArchetypeExpert(
                expert_id=cluster.cluster_id,
                prototype_decks=tuple(by_id[mid] for mid in cluster.member_deck_ids),
                adapter_state=lora.adapter_state_dict(lora_model),
            )
        )
    router = ArchetypeLoRASoupRouter(experts, embedder=embedder)

    # 簇中心构筑应高置信命中所属原型簇（alpha_0 < 0.05 且主簇权重占优）；未见构筑应回退至通用主网。
    medoid0 = by_id[top_clusters[0].medoid_deck_id]
    exact_dec = router.route(medoid0)
    assert not exact_dec.fallback_to_base
    assert exact_dec.alpha_0 < 0.05
    assert exact_dec.expert_weights[top_clusters[0].cluster_id] > 0.90

    rogue_deck = DeckListSpec(
        deck_id="cand-unseen-rogue-integration",
        legend="riftbound:unseen-legend-int",
        chosen_champion="riftbound:unseen-champ-int",
        main_counts={f"riftbound:unseen-card-{i:02d}": 3 for i in range(13)},
        sideboard={"riftbound:sb-counter": 3, "riftbound:sb-wipe": 3, "riftbound:sb-hate": 2},
    )
    ood_dec = router.route(rogue_deck)
    assert ood_dec.fallback_to_base is True
    assert ood_dec.alpha_0 == pytest.approx(1.0, abs=1e-6)

    # 3) 将聚类出的 6 个真实原型中心直接作为预期比赛环境输入 `MetaDeckOptimizer` 与 `optimize_sideboard_plan`。
    meta_targets = [
        MetaTarget(
            deck_id=c.medoid_deck_id,
            meta_share=float(len(c.member_deck_ids)),
            deck=by_id[c.medoid_deck_id],
        )
        for c in top_clusters
    ]
    mids = [t.deck_id for t in meta_targets]
    sb_tech = {"riftbound:sb-counter": 3, "riftbound:sb-wipe": 3, "riftbound:sb-hate": 2}

    def _attach_sb(src: DeckListSpec, new_id: str) -> DeckListSpec:
        return DeckListSpec(
            deck_id=new_id,
            legend=src.legend,
            chosen_champion=src.chosen_champion,
            main_counts=src.main_counts,
            battlefields=src.battlefields,
            runes=src.runes,
            sideboard=sb_tech,
        )

    cand_safe = _attach_sb(by_id[top_clusters[0].medoid_deck_id], "cand-safe-medoid")
    cand_combo = _attach_sb(by_id[top_clusters[1].medoid_deck_id], "cand-combo-tta-boosted")

    def _effects(deck: DeckListSpec) -> dict[str, dict[str, CardMarginalEffect]]:
        cuts = [cid for cid, cnt in sorted(deck.main_counts.items()) if cnt >= 2][:2]
        out: dict[str, dict[str, CardMarginalEffect]] = {}
        for j, oid in enumerate(mids):
            effs = {
                "riftbound:sb-counter": CardMarginalEffect(
                    "riftbound:sb-counter", 0.030, uncertainty=0.005, role_tag="anti-combo"
                ),
                "riftbound:sb-wipe": CardMarginalEffect(
                    "riftbound:sb-wipe", 0.024, uncertainty=0.005, role_tag="sweeper"
                ),
                "riftbound:sb-hate": CardMarginalEffect(
                    "riftbound:sb-hate", 0.015 if j % 2 == 0 else -0.005, uncertainty=0.005
                ),
            }
            for cid in cuts:
                effs[cid] = CardMarginalEffect(cid, -0.012, uncertainty=0.003, role_tag="dead-slot")
            out[oid] = effs
        return out

    # 利用路由器置信度推导去混淆适应增益，验证榜首反转检测与高风险未标定保护名单。
    combo_decision = router.route(cand_combo)
    assert not combo_decision.fallback_to_base
    optimizer = MetaDeckOptimizer(meta_targets, risk_scorer=PilotBiasRiskScorer(decks))
    summary = optimizer.rank_candidates(
        [
            CandidateDeckProfile(
                deck=cand_safe,
                raw_g1_winrates=dict.fromkeys(mids, 0.53),
                adapted_g1_winrates=dict.fromkeys(mids, 0.535),
                games_per_matchup=dict.fromkeys(mids, 100),
                matchup_card_effects=_effects(cand_safe),
                ood_winrate=0.52,
            ),
            CandidateDeckProfile(
                deck=cand_combo,
                raw_g1_winrates=dict.fromkeys(mids, 0.46),
                adapted_g1_winrates=dict.fromkeys(mids, 0.59),
                games_per_matchup=dict.fromkeys(mids, 100),
                matchup_card_effects=_effects(cand_combo),
                ood_winrate=0.55,
            ),
            CandidateDeckProfile(
                deck=rogue_deck,
                raw_g1_winrates=dict.fromkeys(mids, 0.52),
                adapted_g1_winrates=None,
                games_per_matchup=dict.fromkeys(mids, 60),
                matchup_card_effects=_effects(rogue_deck),
                ood_winrate=0.50,
            ),
        ]
    )

    assert summary.ranked_candidates[0].deck_id == "cand-combo-tta-boosted"
    assert summary.pilot_bias_rank_reversal is True
    assert "cand-unseen-rogue-integration" in summary.protected_candidates
    assert "cand-combo-tta-boosted" in summary.format_markdown_report()
    json.dumps(summary.to_dict(), ensure_ascii=False, allow_nan=False)

    # 独立校验单对局 `optimize_sideboard_plan` 严格满足 8 张备牌与主牌张数守恒契约。
    first_plan = optimize_sideboard_plan(
        cand_combo,
        mids[0],
        0.59,
        _effects(cand_combo)[mids[0]],
        max_sideboard_size=8,
        max_copies_per_card=3,
    )
    assert first_plan.swap_count > 0 and first_plan.swap_count <= 8
    assert sum(first_plan.in_cards.values()) == sum(first_plan.out_cards.values()) == first_plan.swap_count
    assert set(first_plan.in_cards).isdisjoint(first_plan.out_cards)
    assert sum(first_plan.post_board_main_counts.values()) == sum(cand_combo.main_counts.values())
    assert sum(first_plan.remaining_sideboard_counts.values()) == sum(cand_combo.sideboard.values())
    assert first_plan.expected_bo3_match_winrate > first_plan.baseline_bo3_match_winrate


def test_cot_v8_trainer_fit_reload_into_v8_probe_counterfactual(tmp_path: Path) -> None:
    """`CoTTrainer.fit()` 产出的旁路权重经原子保存重载后，无缝输入 `v8_probe.evaluate_counterfactual_faithfulness`。"""
    cfg = V4ModelConfig.tiny(
        d_model=32,
        d_ff=64,
        nhead=4,
        encoder_layers=1,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=16,
    )
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=64)
    torch.manual_seed(2026)
    base_model = V4Model(cfg, table)
    base_snapshot = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    cot_cfg = CoTConfig(plan_layers=1, rerank_hidden_dim=32, value_hidden_dim=32)
    wrapper = BeliefPlanCoTWrapper(base_model, cot_cfg)
    train_batch = _build_tiny_cot_batch(cfg, num_frames=12, seed=101)
    val_batch = _build_tiny_cot_batch(cfg, num_frames=8, seed=202)

    trainer = CoTTrainer(
        wrapper,
        CoTTrainConfig(
            stage_a_epochs=2,
            stage_b_epochs=2,
            stage_c_epochs=4,
            stage_a_lr=3e-3,
            stage_b_lr=3e-3,
            stage_c_lr=3e-3,
            adapter_lr_mult=3.0,
            counterfactual_loss_weight=1.0,
            kl_to_base_weight=0.01,
            seed=20261225,
        ),
    )
    history = trainer.fit([train_batch], [val_batch])
    assert history.step0_zero_drift_ok is True
    assert len(history.stage_a) == 2 and len(history.stage_b) == 2 and len(history.stage_c) == 4
    assert history.stage_c[-1].counterfactual is not None

    # 底座 V4Model 必须全程冻结、逐位不动。
    for name, tensor in base_model.state_dict().items():
        assert torch.equal(tensor, base_snapshot[name]), f"base_model param mutated: {name}"

    # 保存纯 CoT 旁路并重载至全新包装器实例，验证逐位一致输出。
    adapter_path = save_cot_adapter(tmp_path / "cot_v8_adapter.safetensors", wrapper, extra_metadata={"stage": "C"})
    fresh_base = deepcopy(base_model)
    reloaded = BeliefPlanCoTWrapper(fresh_base, cot_cfg)
    meta = load_cot_adapter(adapter_path, reloaded, strict=True)
    assert meta["extra_metadata"]["stage"] == "C"

    wrapper.eval()
    reloaded.eval()
    with torch.no_grad():
        out_orig = wrapper(
            val_batch.world_batch,
            sequences=val_batch.sequences,
            frame_offsets=val_batch.frame_offsets,
            masks=val_batch.masks,
            transition_feat=val_batch.transition_feat,
            trans_valid=val_batch.trans_valid,
            force_gate=True,
        )
        out_reloaded = reloaded(
            val_batch.world_batch,
            sequences=val_batch.sequences,
            frame_offsets=val_batch.frame_offsets,
            masks=val_batch.masks,
            transition_feat=val_batch.transition_feat,
            trans_valid=val_batch.trans_valid,
            force_gate=True,
        )
    assert out_orig.log_pi_final is not None and out_reloaded.log_pi_final is not None
    assert float((out_orig.log_pi_final - out_reloaded.log_pi_final).abs().max().item()) == 0.0
    assert float((out_orig.v_pub_logit_final - out_reloaded.v_pub_logit_final).abs().max().item()) == 0.0

    # 重载后的包装器直接送入 `v8_probe.evaluate_counterfactual_faithfulness` 检验跨模块接口契约。
    cf_report = evaluate_counterfactual_faithfulness(
        reloaded,
        val_batch.world_batch,
        val_batch.sequences,
        val_batch.frame_offsets,
        val_batch.masks,
        transition_feat=val_batch.transition_feat,
        trans_valid=val_batch.trans_valid,
        force_gate=True,
    )
    assert isinstance(cf_report, V81CounterfactualReport)
    assert cf_report.num_frames == 8
    assert 0.0 <= cf_report.stance_change_rate <= 1.0
    assert 0.0 <= cf_report.plan_change_rate <= 1.0
    assert 0.0 <= cf_report.stance_or_plan_change_rate <= 1.0
    assert 0.0 <= cf_report.act_flip_rate <= 1.0
    assert cf_report.stance_or_plan_change_rate > 0.0
    assert cf_report.act_tv_distance > 0.0

    # 校验 CoTTrainer 在线反事实统计与 v8_probe 独立评测口径逐位一致。
    online_cf = trainer.evaluate_online_counterfactual([val_batch])
    assert online_cf.num_frames == cf_report.num_frames
    assert online_cf.stance_change_rate == pytest.approx(cf_report.stance_change_rate, abs=1e-6)
    assert online_cf.plan_change_rate == pytest.approx(cf_report.plan_change_rate, abs=1e-6)
    assert online_cf.act_flip_rate == pytest.approx(cf_report.act_flip_rate, abs=1e-6)
    assert online_cf.act_tv_distance == pytest.approx(cf_report.act_tv_distance, abs=1e-5)


def _deck_to_calibration_dict(deck: DeckListSpec) -> dict:
    """将 `DeckListSpec` 转为 `human_calibration` 可签名的构筑字典格式。"""
    return {
        "deck_id": deck.deck_id,
        "deck": {
            "sections": {
                "legend": [{"card_id": deck.legend, "count": 1}],
                "chosen_champion": [{"card_id": deck.chosen_champion, "count": 1}],
                "main": [{"card_id": cid, "count": int(cnt)} for cid, cnt in sorted(deck.main_counts.items())],
            }
        },
    }


def _make_legal_40_deck(
    deck_id: str,
    legend: str,
    champ: str,
    prefix: str,
    dom_pair: tuple[str, str],
) -> DeckListSpec:
    counts = {f"riftbound:{prefix}_c{idx:02d}": 3 for idx in range(13)}
    return DeckListSpec(
        deck_id=deck_id,
        legend=legend,
        chosen_champion=champ,
        main_counts=counts,
        runes={f"riftbound:{dom_pair[0]}-rune": 6, f"riftbound:{dom_pair[1]}-rune": 6},
    )


def test_ood_deck_audit_suite_zero_collision_with_human_calibration_seen_index(decks_dir) -> None:
    """`ood_deck_audit` 产出的 `OodHoldoutSuite` 主牌签名与 `SeenDeckIndex` 零碰撞且未见层精确判为 `unseen`。"""
    tourney_dir = Path(decks_dir)
    train_decks = [load_deck_spec(p) for p in sorted(tourney_dir.glob("*.json"))]
    assert len(train_decks) >= 36

    # 用真实 36 套赛事构筑目录初始化 `human_calibration.SeenDeckIndex`。
    seen_index = SeenDeckIndex.from_dirs([tourney_dir])
    assert seen_index.total_decks >= 36
    train_sigs = {canonical_mainboard_signature(_deck_to_calibration_dict(d)) for d in train_decks}

    dom_pairs = [
        ("fury", "calm"),
        ("mind", "body"),
        ("chaos", "order"),
        ("fury", "mind"),
        ("calm", "chaos"),
        ("body", "order"),
    ]
    # 混合候选池：故意混入真实赛事构筑副本（必被拦）、未见传奇层与已见传奇深裂变层。
    unseen_cands = [
        _make_legal_40_deck(
            f"ood-unseen-leg-{i:02d}",
            f"riftbound:ood-novel-legend-{i:02d}",
            f"riftbound:ood-novel-champ-{i:02d}",
            f"oodu{i:02d}",
            dom_pairs[i % 6],
        )
        for i in range(10)
    ]
    split_legends = sorted({d.legend for d in train_decks if d.legend})[:5]
    split_cands = [
        _make_legal_40_deck(
            f"ood-split-leg-{i:02d}",
            leg,
            f"riftbound:ood-split-champ-{i:02d}",
            f"oods{i:02d}",
            dom_pairs[i % 6],
        )
        for i, leg in enumerate(split_legends)
    ]
    dup_of_train = DeckListSpec(
        deck_id="sneaky-dup-of-train",
        legend=train_decks[0].legend,
        chosen_champion=train_decks[0].chosen_champion,
        main_counts=train_decks[0].main_counts,
        runes=train_decks[0].runes,
    )
    all_candidates = [dup_of_train, *unseen_cands, *split_cands]
    by_id = {d.deck_id: d for d in all_candidates}

    suite = build_ood_holdout_deck_suite(
        train_decks,
        all_candidates,
        config=OodHoldoutSuiteConfig(
            unseen_legend_count=8,
            seen_legend_split_count=4,
            max_seen_wjac=0.35,
            max_intra_wjac=0.60,
            max_per_legend=2,
            seed=20261225,
        ),
    )
    assert len(suite.entries) == 12
    assert suite.screening_stats["rejected_duplicate_sig"] >= 1
    assert "sneaky-dup-of-train" not in {e.deck_id for e in suite.entries}

    # 1) 全部入选构筑的 `mainboard_sha256` 与 36 套训练池主牌签名严格零碰撞。
    suite_sigs = {e.mainboard_sha256 for e in suite.entries}
    assert len(suite_sigs) == len(suite.entries)
    assert suite_sigs.isdisjoint(train_sigs)

    # 2) 将未见传奇层构筑直接喂给 `human_calibration.parse_calibration_record` 与 80% 标定报表，验证全数判为 unseen。
    unseen_entries = [e for e in suite.entries if e.stratum is OodStratum.UNSEEN_LEGEND]
    assert len(unseen_entries) == 8
    cal_records = []
    for idx, entry in enumerate(unseen_entries):
        deck_obj = _deck_to_calibration_dict(by_id[entry.deck_id])
        assert canonical_mainboard_signature(deck_obj) == entry.mainboard_sha256
        novelty, _ = seen_index.classify(deck_obj=deck_obj, deck_id=entry.deck_id)
        assert novelty == "unseen"
        raw = {
            "game_id": f"ood_cal_g{idx:02d}",
            "pair_id": f"ood_pair_{idx // 2:02d}",
            "ai_model_id": "v4_nemesis_v2_u13723",
            "ai_budget": "m1_standard",
            "player_id": "skilled_tester",
            "player_tier": "skilled",
            "deck_novelty": "unseen",
            "visibility": "closed",
            "ai_seat": "first" if idx % 2 == 0 else "second",
            "outcome": "W",
            "think_time_sec": 25.0,
            "human_deck_id": entry.deck_id,
            "human_deck": deck_obj,
        }
        rec = parse_calibration_record(raw, seen_index=seen_index)
        assert rec.effective_deck_novelty == "unseen"
        assert "mislabeled_unseen_matched_training_deck" not in rec.audit_flags
        cal_records.append(rec)

    report = evaluate_human_calibration(cal_records)
    assert report["audit"]["valid_games"] == 8
    assert report["audit"]["mislabeled_unseen_caught"] == 0
    assert report["certification_80pct"]["primary_summary"]["complete_pairs"] == 4
    assert report["certification_80pct"]["primary_summary"]["seat_balanced"] is True

    # 3) 对照防误标验证：若将训练池构筑改名并谎标为 unseen，SeenDeckIndex 必精准拦截。
    caught = parse_calibration_record(
        {
            "game_id": "sneaky_train_game",
            "player_tier": "skilled",
            "deck_novelty": "unseen",
            "visibility": "closed",
            "ai_seat": "first",
            "outcome": "W",
            "think_time_sec": 20.0,
            "human_deck_id": "renamed_secret_deck",
            "human_deck": _deck_to_calibration_dict(dup_of_train),
        },
        seen_index=seen_index,
    )
    assert caught.effective_deck_novelty == "seen"
    assert "mislabeled_unseen_matched_training_deck" in caught.audit_flags


def test_endgame_bank_and_miner_jsonl_feeds_train_curriculum_and_slot_reset(
    ext,
    pack_path,
    decks_dir,
    tmp_path: Path,
) -> None:
    """`endgame_bank` 与 `human_replay_miner` 导出的 JSONL 直喂 `train.py` 残局课表与真包槽位重置且零留出泄漏。"""
    # 1) `human_replay_miner` 导出的 train + holdout JSONL 直喂 `train.build_endgame_curriculum` 并隔离 holdout。
    miner_dir = tmp_path / "miner_smoke"
    miner_res = run_smoke_benchmark(out_dir=miner_dir, seed=20261225)
    train_jsonl = Path(miner_res["outputs"]["train_jsonl"])
    holdout_jsonl = Path(miner_res["outputs"]["holdout_jsonl"])
    assert train_jsonl.is_file() and holdout_jsonl.is_file()

    train_lines = [line for line in train_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    holdout_lines = [line for line in holdout_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert train_lines and holdout_lines

    mixed_miner_jsonl = tmp_path / "miner_mixed.jsonl"
    mixed_miner_jsonl.write_text("\n".join([*train_lines, *holdout_lines]) + "\n", encoding="utf-8")
    miner_args = train_cli.parse_args(
        [
            "--out-dir",
            str(tmp_path / "out_miner"),
            "--pack",
            str(pack_path),
            "--tier",
            "tiny",
            "--endgame-bank-jsonl",
            str(mixed_miner_jsonl),
            "--endgame-mix-prob",
            "0.20",
            "--endgame-warmup-updates",
            "100",
        ]
    )
    miner_sched = train_cli.build_endgame_curriculum(miner_args)
    assert miner_sched is not None
    holdout_ids = {json.loads(line)["record_id"] for line in holdout_lines}
    active_ids = {s.record_id for s in miner_sched.samples}
    assert active_ids and active_ids.isdisjoint(holdout_ids)

    # 若外部 holdout_series 命中任一训练样本的 series_id，必须立刻触发 HoldoutLeakageError。
    leaked_series = json.loads(train_lines[0])["series_id"]
    leak_file = tmp_path / "leaked_series.txt"
    leak_file.write_text(f"{leaked_series}\n", encoding="utf-8")
    bad_miner_args = train_cli.parse_args(
        [
            "--out-dir",
            str(tmp_path / "out_miner_bad"),
            "--pack",
            str(pack_path),
            "--tier",
            "tiny",
            "--endgame-bank-jsonl",
            str(mixed_miner_jsonl),
            "--endgame-mix-prob",
            "0.20",
            "--endgame-holdout-series",
            str(leak_file),
        ]
    )
    with pytest.raises(HoldoutLeakageError, match="holdout_series"):
        train_cli.build_endgame_curriculum(bad_miner_args)

    # 2) 用新编真桥抓取真实 pv2 快照，经 `endgame_bank.export_jsonl` 导出后直喂 `train._reset_and_fold_slots`。
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        2,
        known_to_viewer=True,
        enable_privileged=True,
        enable_transition=True,
        payment_version=2,
        fold_equivalent_runes=True,
        suppress_basic_runes=True,
    )
    deck_ids = list(pool.deck_ids)
    pack_sha = compute_file_sha256(Path(pack_path))

    pool.reset_slots([(0, 0, 1, 20261225), (1, 0, 1, 20261226)])
    pool.fold_forced_slots([0, 1], max_forced=64)
    prefix: list[list[list[int]]] = []
    for _ in range(4):
        info = pool.active_actors()
        if 0 not in info["slot_ids"].tolist():
            break
        _, wire = pool.tactical_actions_for_slots([0], 0.0, 0.0, False)[0]
        prefix.append([[int(c) for c in row] for row in wire])
        winners, errors, _ = pool.step_resilient_and_fold_forced([(0, wire)], max_forced=64)
        assert errors[0] is None
        if winners[0] is not None:
            break

    snap_metrics = pool.endgame_metrics_for_slots([0], compute_fingerprints=True, compute_legal_count=False)[0]
    snap_b64 = base64.b64encode(bytes(pool.save_snapshot(0))).decode("ascii")
    expected_fp = str(snap_metrics["public_board_fingerprint"])
    expected_actor = int(snap_metrics["actor"])
    expected_turn = int(snap_metrics["turn"])

    train_rec = EndgameBankRecord(
        record_id="real_eb_train_01",
        pack_sha256=pack_sha,
        deck0=deck_ids[0],
        deck1=deck_ids[1],
        seed=20261225,
        first_seat=0,
        turn=expected_turn,
        step=len(prefix),
        actor=expected_actor,
        phase_tag=str(snap_metrics["phase_tag"]),
        action_prefix=prefix,
        mistake_category="MISSED_LETHAL_COMBO",
        severity="blunder",
        best_action_path=[],
        played_action_path=[],
        wp_gap=0.32,
        wp_best=0.88,
        wp_played=0.56,
        abstained=False,
        abstention_verdict="confident_better",
        difficulty_bucket="hard",
        game_id="real_g_train",
        series_id="real_ser_train",
        split="train",
        public_board_fingerprint=expected_fp,
        snapshot_b64=snap_b64,
    )
    abstained_rec = EndgameBankRecord(
        **{
            **train_rec.__dict__,
            "record_id": "real_eb_abstained_02",
            "abstained": True,
            "abstention_verdict": "abstain_close_margin",
            "mistake_category": None,
            "game_id": "real_g_abs",
            "series_id": "real_ser_abs",
            "public_board_fingerprint": "fp_abstained_02",
        }
    )
    holdout_rec = EndgameBankRecord(
        **{
            **train_rec.__dict__,
            "record_id": "real_eb_holdout_03",
            "split": "holdout",
            "game_id": "real_g_ho",
            "series_id": "real_ser_holdout",
            "public_board_fingerprint": "fp_holdout_03",
        }
    )

    real_bank_path = export_jsonl(tmp_path / "real_endgame_bank.jsonl", [train_rec, abstained_rec, holdout_rec])
    real_args = train_cli.parse_args(
        [
            "--out-dir",
            str(tmp_path / "out_real"),
            "--pack",
            str(pack_path),
            "--tier",
            "tiny",
            "--endgame-bank-jsonl",
            str(real_bank_path),
            "--endgame-mix-prob",
            "1.0",
            "--endgame-warmup-updates",
            "0",
        ]
    )
    real_sched = train_cli.build_endgame_curriculum(real_args, pack_sha256=pack_sha)
    assert real_sched is not None
    assert real_sched.active_count == 1
    assert real_sched.filtered_abstained == 1
    assert {s.record_id for s in real_sched.samples} == {"real_eb_train_01"}

    # 先把槽位重置到完全不同的开局，再通过 `_reset_and_fold_slots` 恢复残局并逐位核验指纹与行动席。
    pool.reset_slots([(0, 2, 3, 999999), (1, 2, 3, 999998)])
    episodes = [train_cli._SlotEpisode(), train_cli._SlotEpisode()]
    opp_mgr = train_cli._ActiveOpponentManager(1, 8)
    errs, dones = train_cli._reset_and_fold_slots(
        pool,
        [0, 1],
        episodes,
        num_decks=len(deck_ids),
        rng=random.Random(77),
        next_game_id=[1],
        league=None,
        opp_mgr=opp_mgr,
        exploiter_mode=False,
        max_forced=64,
        deck_ids=deck_ids,
        endgame_curriculum=real_sched,
        endgame_step=1,
    )
    assert errs == 0 and dones == 0
    assert episodes[0].endgame_record_id == "real_eb_train_01"
    restored = pool.endgame_metrics_for_slots([0], compute_fingerprints=True, compute_legal_count=False)[0]
    assert str(restored["public_board_fingerprint"]) == expected_fp
    assert int(restored["actor"]) == expected_actor


def _make_episode_obs_and_cands(
    *,
    viewer: int,
    request_id: int,
    turn: int,
    is_showdown: bool,
    opp_concealed: int,
    high_threat: bool,
) -> tuple[dict, dict, dict, np.ndarray]:
    n_tok = 10
    bucket = 64
    glob = np.zeros((1, 19), dtype=np.int64)
    glob[0, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [
        turn,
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
    players = np.zeros((2, 33), dtype=np.int64)
    players[0, :13] = [1, 5, 8, 3, 0, 0, 5, 3, 4, 0, 24, 2, 0]
    players[1, :13] = [0, 5, 8, 3, 0, 0, 5, 3 if high_threat else 1, 3, 3, 24, 2, opp_concealed]
    headers = np.zeros((n_tok, 5), dtype=np.int64)
    headers[:3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
    headers[3] = [4, 5, 0, 0, 1]
    entities = np.zeros((n_tok, 39), dtype=np.int64)
    entities[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
    entities[:, 38] = 1
    for k in range(4, n_tok):
        headers[k] = [10, 0, 0, 0, (2 + 5 * int(high_threat) + k) % 14]
        entities[k, 0] = 6 if high_threat else 2
        entities[k, 8] = int(k < 7)
        entities[k, 13] = int(k == 9 and opp_concealed > 0)
        entities[k, 27] = 1 if k < 7 else -1

    unsigned = {"frames", "pages", "page_keys", "bucket_counts"}
    obs = {
        key: np.empty((0, len(cols)), dtype=np.uint64 if key in unsigned else np.int64)
        for key, cols in FEAT4_COLUMNS.items()
        if key != "symbols"
    }
    obs.update(
        {
            "abi": "feat4",
            "frames": np.array([[viewer, request_id, 1, 0, n_tok, n_tok, bucket, 0, 0, 1]], dtype=np.uint64),
            "bucket_counts": np.array([[bucket, 1]], dtype=np.uint64),
            "global": glob,
            "global_player": players,
            "token_header": headers,
            "entity_dyn": entities,
            "rel_bitmask_u16": np.zeros(n_tok * n_tok, dtype=np.uint16),
            "pages": np.array([[0, 0, n_tok, bucket]], dtype=np.uint64),
            "page_keys": np.array([[viewer, request_id, k, 1] for k in range(n_tok)], dtype=np.uint64),
        }
    )

    first_verb = 1 if is_showdown else 2
    cand_paths = [
        [[0, first_verb, 0, 0], [0, 0, 0, 0]],
        [[0, 5, 0, 0], [1, 4, viewer, request_id], [0, 0, 0, 0]],
        [[0, 10, 0, 0], [1, 5, viewer, request_id], [0, 0, 0, 0]],
    ]
    step0 = [[0, first_verb, 0, 0], [0, 5, 0, 0], [0, 10, 0, 0]]
    seq_syms: list[list[int]] = []
    seq_offs = [0]
    mask_syms: list[list[int]] = []
    mask_offs = [0]
    trans_rows: list[np.ndarray] = []
    for idx_c, path in enumerate(cand_paths):
        seq_syms.extend(path)
        seq_offs.append(len(seq_syms))
        for pos, sym in enumerate(path):
            mask_syms.extend(step0 if pos == 0 else [sym])
            mask_offs.append(len(mask_syms))
        row = np.zeros(28, dtype=np.float32)
        row[6] = 0.2 * (idx_c - 1)
        row[15] = 0.25 * (idx_c - 1)
        row[23] = 1.0
        trans_rows.append(row)
    seqs = {"symbols": np.asarray(seq_syms, dtype=np.uint64), "offsets": np.asarray(seq_offs, dtype=np.uint64)}
    masks = {"symbols": np.asarray(mask_syms, dtype=np.uint64), "offsets": np.asarray(mask_offs, dtype=np.uint64)}
    return obs, seqs, masks, np.stack(trans_rows, axis=0)


def test_cot_dataset_to_trainer_fit_to_cot_coach_full_stack(tmp_path: Path) -> None:
    """`cot_dataset` → `CoTTrainer.fit()` → `format_cot_coach_cards_from_output` V8.5 全栈闭环。"""
    cfg = V4ModelConfig.tiny(
        d_model=32,
        d_ff=64,
        nhead=4,
        encoder_layers=1,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=16,
    )
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=64)

    # 1) 构造跨 5 个独立 series_id 的多步整局轨迹（含特权暗区、对手响应分支、弃权帧）。
    episodes: list[CoTEpisode] = []
    for ep_idx in range(6):
        disrupted = (ep_idx % 2) == 0
        req = 500 + ep_idx * 10
        obs0, s0, m0, t0 = _make_episode_obs_and_cands(
            viewer=0,
            request_id=req,
            turn=5,
            is_showdown=disrupted,
            opp_concealed=1 if disrupted else 0,
            high_threat=disrupted,
        )
        pf = np.zeros((2, 20), dtype=np.float32)
        pm = np.zeros(2, dtype=np.bool_)
        if disrupted:
            pf[0, [0, 7, 11, 16, 18]] = 1.0
            pf[0, 8] = 2.0 / 12.0
            pf[1, [2, 7, 11, 19]] = 1.0
            pf[1, 8] = 1.0 / 12.0
            pm[:] = True
        obs1, s1, m1, t1 = _make_episode_obs_and_cands(
            viewer=1 if disrupted else 0,
            request_id=req + 1,
            turn=5,
            is_showdown=disrupted,
            opp_concealed=0,
            high_threat=False,
        )
        obs2, s2, m2, t2 = _make_episode_obs_and_cands(
            viewer=0,
            request_id=req + 2,
            turn=5,
            is_showdown=False,
            opp_concealed=0,
            high_threat=False,
        )
        frames = [
            CoTEpisodeFrame(
                obs=obs0,
                sequences=s0,
                masks=m0,
                actor=0,
                turn=5,
                chosen_cand_idx=0 if disrupted else 2,
                transition_feat=t0,
                trans_valid=True,
                priv_feat=pf,
                priv_mask=pm,
                abstained=(ep_idx == 1),
            ),
            CoTEpisodeFrame(
                obs=obs1,
                sequences=s1,
                masks=m1,
                actor=1 if disrupted else 0,
                turn=5,
                chosen_cand_idx=1,
                transition_feat=t1,
                trans_valid=True,
            ),
            CoTEpisodeFrame(
                obs=obs2,
                sequences=s2,
                masks=m2,
                actor=0,
                turn=5,
                chosen_cand_idx=2,
                transition_feat=t2,
                trans_valid=True,
            ),
        ]
        episodes.append(
            CoTEpisode(
                episode_id=f"cot_fs_ep_{ep_idx}",
                frames=frames,
                series_id=f"cot_fs_series_{ep_idx // 2 if ep_idx < 2 else ep_idx}",
                winner=0 if not disrupted else 1,
            )
        )

    ds_cfg = CoTDatasetConfig(batch_size=8, val_ratio=0.25, seed=2026, model_config=cfg)
    train_batches, val_batches, audit = build_train_val_cot_batches(episodes, ds_cfg)
    assert train_batches and val_batches
    assert audit["zero_series_leakage"] is True

    # 2) 验证 `.pt` 离线数据集快照无损保存与 `weights_only=True` 安全重载。
    snap_path = save_cot_dataset_snapshot(
        tmp_path / "cot_v8_ds.pt",
        train_batches,
        val_batches,
        metadata={"source": "wave4_integration"},
    )
    loaded_train, loaded_val, snap_meta = load_cot_dataset_snapshot(snap_path, device="cpu")
    assert snap_meta["source"] == "wave4_integration"
    assert len(loaded_train) == len(train_batches) and len(loaded_val) == len(val_batches)

    # 3) 直接喂入 `CoTTrainer.fit()` 跑通 Stage A -> B -> C，并核验底座参数零修改。
    torch.manual_seed(2026)
    base_model = V4Model(cfg, table)
    base_before = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    wrapper = BeliefPlanCoTWrapper(base_model, CoTConfig(plan_layers=1, rerank_hidden_dim=32, value_hidden_dim=32))
    trainer = CoTTrainer(
        wrapper,
        CoTTrainConfig(
            stage_a_epochs=1,
            stage_b_epochs=1,
            stage_c_epochs=2,
            stage_a_lr=2e-3,
            stage_b_lr=2e-3,
            stage_c_lr=2e-3,
            seed=20261225,
        ),
    )
    history = trainer.fit(loaded_train, loaded_val)
    assert history.step0_zero_drift_ok is True
    assert len(history.stage_a) == 1 and len(history.stage_b) == 1 and len(history.stage_c) == 2
    for name, tensor in base_model.state_dict().items():
        assert torch.equal(tensor, base_before[name]), f"base_model param mutated: {name}"

    # 4) 在验证集小批上执行前向并直连 `format_cot_coach_cards_from_output` 生成中文复盘卡片。
    val_b = loaded_val[0]
    wrapper.eval()
    with torch.no_grad():
        out = wrapper(
            val_b.world_batch,
            sequences=val_b.sequences,
            frame_offsets=val_b.frame_offsets,
            masks=val_b.masks,
            transition_feat=val_b.transition_feat,
            trans_valid=val_b.trans_valid,
            force_gate=True,
        )
    n_val = int(val_b.world_batch.valid.size(0))
    entity_maps = [{4: "风暴斩", 5: "先锋卫士"} for _ in range(n_val)]
    cards = format_cot_coach_cards_from_output(wrapper, out, entity_labels_by_frame=entity_maps)
    assert len(cards) == n_val
    for card in cards:
        assert card["schema_version"] == COT_COACH_CARD_SCHEMA_VERSION
        assert isinstance(card["headline_zh"], str) and card["headline_zh"]
        assert card["stance_and_reserve_zh"]
        branches = card["conditional_branches_zh"]
        assert isinstance(branches, dict)
        assert branches["root_zh"] and branches["if_opp_pass_zh"] and branches["if_opp_disrupts_zh"]
        assert branches["summary_zh"]
        assert card["verdict"] in ("high_alert_branch", "tactical_plan", "uncertain_abstain")
    # 严禁任何 NaN/Inf 漏入工作台复盘卡片 JSON。
    json.dumps(cards, ensure_ascii=False, allow_nan=False)
