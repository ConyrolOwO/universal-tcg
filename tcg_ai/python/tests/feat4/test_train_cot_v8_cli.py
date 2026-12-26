"""V8.5 思维链采集与三阶段训练 CLI（train_cot_v8_cli.py）全链路纯 CPU 回归测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.common.features.batch import adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.cot_v8 import BeliefPlanCoTWrapper, CoTConfig
from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.training.cot_trainer import CoTTrainConfig, CoTTrainer, load_cot_adapter, save_cot_adapter
from tcg_ai.games.riftbound.adapters.cot_coach import COT_COACH_CARD_SCHEMA_VERSION
from tcg_ai.games.riftbound.evaluation.cot_dataset import (
    CoTDatasetConfig,
    build_train_val_cot_batches,
    collate_feat4_observations,
)
from tcg_ai.games.riftbound.evaluation.train_cot_v8_cli import (
    _build_endgame_gen_config,
    _build_smoke_episodes,
    build_arg_parser,
    collect_real_cot_episodes,
    disable_window_residual,
    evaluate_holdout_read_metrics,
    main,
    parse_opponent_weights_specs,
    slice_single_frame_obs,
)


def test_slice_single_frame_obs_roundtrip_bit_exact():
    """验证多帧 `feat4` 观察切片后再经 `collate_feat4_observations` 重拼逐位等价"""
    episodes = _build_smoke_episodes(num_series=2, seed=11)
    singles = [episodes[0].frames[0].obs, episodes[0].frames[1].obs, episodes[1].frames[0].obs]
    # 注入非空帧级侧表与对应双向 Targets 邻接位，验证偏移切分与重拼严格正确。
    for idx, obs in enumerate(singles):
        tgt = 4 + idx
        obs["ordered_targets"] = np.array([[0, 0, 1, 0, tgt]], dtype=np.int64)
        rel_mat = obs["rel_bitmask_u16"].reshape(10, 10)
        rel_mat[0, tgt] |= 64
        rel_mat[tgt, 0] |= 128
        obs["revealed_faces"] = np.array([[0, 1, idx + 2]], dtype=np.int64)
        obs["quotes"] = np.array([[tgt, 2, 1]], dtype=np.int64)

    collated = collate_feat4_observations(singles)
    sliced = [slice_single_frame_obs(collated, i) for i in range(len(singles))]
    recollated = collate_feat4_observations(sliced)

    for key in (
        "frames",
        "bucket_counts",
        "global",
        "global_player",
        "token_header",
        "entity_dyn",
        "rel_bitmask_u16",
        "pages",
        "page_keys",
        "ordered_targets",
        "revealed_faces",
        "quotes",
    ):
        assert np.array_equal(collated[key], recollated[key]), f"mismatch on feat4 table {key}"

    wb = adapt_batch(recollated, device=torch.device("cpu"))
    assert wb.valid.shape[0] == len(singles)


def test_disable_window_residual_zero_weights_and_strict_adapter_reload(tmp_path: Path):
    """验证 `--disable-window-residual` 在 Stage A->B->C 全程保持零参数且与标准旁路重载严格兼容"""
    torch.manual_seed(77)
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
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    cot_cfg = CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64)
    wrapper = BeliefPlanCoTWrapper(base, cot_cfg)
    disable_window_residual(wrapper)

    episodes = _build_smoke_episodes(num_series=6, seed=19)
    train_b, val_b, _ = build_train_val_cot_batches(episodes, CoTDatasetConfig(batch_size=8, seed=19, model_config=cfg))
    trainer = CoTTrainer(
        wrapper,
        CoTTrainConfig(stage_a_epochs=2, stage_b_epochs=2, stage_c_epochs=2, stage_a_lr=4e-3),
    )
    hist = trainer.fit(train_b, val_b)
    assert hist.step0_zero_drift_ok is True

    # 禁用后 `window_residual` 所有参数在整个三阶段训练后严格保持 0.0。
    for name, param in wrapper.window_residual.named_parameters():
        assert float(param.abs().max().item()) == 0.0, f"window_residual.{name} became non-zero"

    # 落盘的纯旁路权重必须能 `strict=True` 无损加载回标准未修改的 `BeliefPlanCoTWrapper`，且推理输出逐位一致！
    adapter_path = tmp_path / "cot_no_winres.safetensors"
    save_cot_adapter(adapter_path, wrapper)
    fresh_base = V4Model(cfg, table).eval()
    fresh_base.load_state_dict(base_sd)
    fresh_wrapper = BeliefPlanCoTWrapper(fresh_base, cot_cfg).eval()
    load_cot_adapter(adapter_path, fresh_wrapper, strict=True)

    vb = val_b[0]
    wrapper.eval()
    with torch.no_grad():
        out_a = wrapper(
            vb.world_batch,
            sequences=vb.sequences,
            frame_offsets=vb.frame_offsets,
            masks=vb.masks,
            transition_feat=vb.transition_feat,
            trans_valid=vb.trans_valid,
            force_gate=True,
        )
        out_b = fresh_wrapper(
            vb.world_batch,
            sequences=vb.sequences,
            frame_offsets=vb.frame_offsets,
            masks=vb.masks,
            transition_feat=vb.transition_feat,
            trans_valid=vb.trans_valid,
            force_gate=True,
        )
    assert out_a.log_pi_final is not None and out_b.log_pi_final is not None
    assert float((out_a.log_pi_final - out_b.log_pi_final).abs().max().item()) == 0.0
    assert float((out_a.v_pub_logit_final - out_b.v_pub_logit_final).abs().max().item()) == 0.0


def test_cli_smoke_outputs_adapter_nontrivial_auc_and_three_coach_cards(tmp_path: Path):
    """端到端运行 `--smoke` CLI，校验旁路权重、非平凡留费 AUC 拆分与 3 条无 NaN 中文复盘卡片"""
    snap_path = tmp_path / "smoke_ds.pt"
    rc = main(
        [
            "--smoke",
            "--out-dir",
            str(tmp_path),
            "--stage-a-epochs",
            "3",
            "--stage-b-epochs",
            "3",
            "--stage-c-epochs",
            "4",
            "--disable-window-residual",
            "--nontrivial-eval-filter",
            "--save-dataset",
            str(snap_path),
            "--num-sample-cards",
            "3",
        ]
    )
    assert rc == 0
    assert snap_path.exists()

    adapter_path = tmp_path / "cot_v8_adapter.safetensors"
    report_path = tmp_path / "cot_train_report.json"
    cards_path = tmp_path / "sample_coach_cards.json"
    assert adapter_path.exists() and report_path.exists() and cards_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert report["mode"] == "smoke"
    assert report["device"] == "cpu"
    assert report["step0_zero_drift_ok"] is True
    assert report["disable_window_residual"] is True
    assert report["dataset_audit"]["zero_series_leakage"] is True

    # 校验全量与非平凡留费帧（opp_avail_res>=2 & opp_hidden_hand>=1）AUC 字段完整。
    hm = report["holdout_read_metrics"]
    assert hm["nontrivial_filter_enabled"] is True
    assert hm["all_frames"]["merged"]["num_frames"] > 0
    assert hm["nontrivial_frames"] is not None
    assert hm["nontrivial_frames"]["merged"]["num_frames"] > 0
    assert hm["nontrivial_frames"]["merged"]["core_auc_mean"] is not None

    # 校验 3 条中文复盘卡片 Schema 与无 NaN。
    cards = json.loads(cards_path.read_text(encoding="utf-8"))
    assert len(cards) == 3
    for card in cards:
        assert card["schema_version"] == COT_COACH_CARD_SCHEMA_VERSION
        assert isinstance(card["headline_zh"], str) and len(card["headline_zh"]) > 0
        assert isinstance(card["full_commentary_zh"], str) and len(card["full_commentary_zh"]) > 0

    # 验证 `--load-dataset` 快照直连跳过采集也能完整跑通。
    out_dir_2 = tmp_path / "from_snap"
    rc2 = main(
        [
            "--smoke",
            "--out-dir",
            str(out_dir_2),
            "--load-dataset",
            str(snap_path),
            "--stage-a-epochs",
            "1",
            "--stage-b-epochs",
            "1",
            "--stage-c-epochs",
            "1",
            "--no-nontrivial-eval-filter",
        ]
    )
    assert rc2 == 0
    report2 = json.loads((out_dir_2 / "cot_train_report.json").read_text(encoding="utf-8"))
    assert report2["holdout_read_metrics"]["nontrivial_frames"] is None
    assert report2["dataset_audit"]["loaded_from"] == str(snap_path)

    # 单独验证 `evaluate_holdout_read_metrics` 支持闭表/开表分拆统计。
    episodes = _build_smoke_episodes(num_series=6, seed=31)
    _, val_b, _ = build_train_val_cot_batches(episodes, CoTDatasetConfig(batch_size=16, val_ratio=0.5, seed=31))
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
    w = BeliefPlanCoTWrapper(
        V4Model(cfg, table).eval(), CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64)
    )
    res = evaluate_holdout_read_metrics(w, val_b, nontrivial_filter=True)
    assert res["all_frames"]["closed_only"]["num_frames"] > 0
    assert res["all_frames"]["open_only"]["num_frames"] > 0


def test_explicit_lock_path_handles_frozen_endgame_gen_config(tmp_path: Path):
    """验证显式传入 `--lock-path` 经 `dataclasses.replace` 安全构造冻结 `EndgameGenConfig` 而不抛异常"""
    custom_lock = tmp_path / "custom_evaluation_lock.json"
    custom_weights = tmp_path / "u13723.inference.safetensors"
    args = build_arg_parser().parse_args(
        [
            "--lock-path",
            str(custom_lock),
            "--weights",
            str(custom_weights),
            "--deck-source",
            "tournament",
            "--device",
            "cpu",
            "--num-envs",
            "4",
        ]
    )
    gen_cfg = _build_endgame_gen_config(args, torch.device("cpu"))
    assert gen_cfg.lock_path == custom_lock
    assert gen_cfg.weights_path == custom_weights
    assert gen_cfg.num_envs == 4


def test_collect_real_cot_episodes_step_resilient_isolates_single_slot_error():
    """验证采集步进使用 `step_resilient`：单槽报错时丢弃未完局缓冲、计错并复用槽位跑完剩余对局"""
    torch.manual_seed(99)
    cfg = V4ModelConfig.tiny(
        d_model=64,
        nhead=4,
        d_ff=128,
        encoder_layers=1,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=32,
    )
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=1024)
    model = V4Model(cfg, table).eval()
    smoke_eps = _build_smoke_episodes(num_series=2, seed=2026)
    template_frames = [smoke_eps[0].frames[0], smoke_eps[0].frames[2]]

    class _FaultInjectingPool:
        """纯 CPU 桩环境池：禁用 `step()`，在首局槽 0 注入单槽引擎异常检验容错与槽位复用"""

        def __init__(self, pool_size: int) -> None:
            self.pool_size = pool_size
            self.slot_step: dict[int, int] = {}
            self.injected_once = False
            self.resilient_calls = 0

        def reset_slots(self, resets: list[tuple[int, int, int, int]], first_seat: int = 0) -> None:
            del first_seat
            for s_id, _d0, _d1, _seed in resets:
                self.slot_step[int(s_id)] = 0

        def active_actors(self) -> dict[str, np.ndarray]:
            slots = sorted(self.slot_step.keys())
            return {"slot_ids": np.asarray(slots, dtype=np.int64)}

        def slot_turns_and_actors(self, slots: list[int]) -> list[tuple[int, int, bool]]:
            return [(4 + self.slot_step[s], self.slot_step[s] % 2, True) for s in slots]

        def observe_and_legal_batch(self, slots: list[int], limit: int = 4096, **_kwargs: object) -> dict[str, object]:
            del limit
            obs_list = []
            seq_syms = []
            seq_offs = [0]
            mask_syms = []
            mask_offs = [0]
            frame_offs = [0]
            trans_parts = []
            sym_acc = 0
            mask_acc = 0
            cand_acc = 0
            for s_id in slots:
                step_i = self.slot_step[s_id]
                tpl = template_frames[step_i % len(template_frames)]
                obs_list.append(tpl.obs)
                s_s = np.asarray(tpl.sequences["symbols"], dtype=np.uint64)
                s_o = np.asarray(tpl.sequences["offsets"], dtype=np.int64)
                m_s = np.asarray(tpl.masks["symbols"], dtype=np.uint64)
                m_o = np.asarray(tpl.masks["offsets"], dtype=np.int64)
                k = len(s_o) - 1
                seq_syms.append(s_s)
                seq_offs.extend((s_o[1:] + sym_acc).tolist())
                sym_acc += int(s_s.shape[0])
                mask_syms.append(m_s)
                mask_offs.extend((m_o[1:] + mask_acc).tolist())
                mask_acc += int(m_s.shape[0])
                cand_acc += k
                frame_offs.append(cand_acc)
                assert tpl.transition_feat is not None
                trans_parts.append(tpl.transition_feat)
            return {
                "errors": [],
                "forced_slots": np.asarray([], dtype=np.int64),
                "forced_paths": [],
                "model_slots": np.asarray(slots, dtype=np.int64),
                "exhaustive": np.ones(len(slots), dtype=np.bool_),
                "observation": collate_feat4_observations(obs_list),
                "sequences": {
                    "symbols": np.concatenate(seq_syms, axis=0),
                    "offsets": np.asarray(seq_offs, dtype=np.uint64),
                },
                "masks": {
                    "symbols": np.concatenate(mask_syms, axis=0),
                    "offsets": np.asarray(mask_offs, dtype=np.uint64),
                },
                "frame_offsets": np.asarray(frame_offs, dtype=np.int64),
                "transition_feat": np.concatenate(trans_parts, axis=0),
                "trans_valid": np.ones(len(slots), dtype=np.bool_),
            }

        def observe_privileged_for_slots(self, slots: list[int], top_k: int = 0) -> dict[str, np.ndarray]:
            del top_k
            rows = np.array([[2, 0, 0, 0] for _ in slots], dtype=np.uint64)
            offs = np.arange(len(slots) + 1, dtype=np.uint64)
            return {"slot_ids": np.asarray(slots, dtype=np.uint64), "offsets": offs, "cards": rows}

        def step(self, _actions: object) -> object:
            raise AssertionError("collect_real_cot_episodes must call step_resilient(), not step()")

        def step_resilient(
            self, actions: list[tuple[int, list[list[int]]]]
        ) -> tuple[list[int | None], list[str | None]]:
            self.resilient_calls += 1
            winners: list[int | None] = []
            errors: list[str | None] = []
            for s_id, _wire in actions:
                if s_id == 0 and not self.injected_once:
                    self.injected_once = True
                    self.slot_step.pop(s_id, None)
                    winners.append(None)
                    errors.append("synthetic single-slot engine error")
                    continue
                self.slot_step[s_id] += 1
                if self.slot_step[s_id] >= 2:
                    self.slot_step.pop(s_id, None)
                    winners.append(0)
                    errors.append(None)
                else:
                    winners.append(None)
                    errors.append(None)
            return winners, errors

    class _FakeAssets:
        def __init__(self) -> None:
            self.deck_ids = ["deck_a", "deck_b", "deck_c", "deck_d"]
            self.card_table = table
            self.model = model
            self.device = torch.device("cpu")
            self.use_bf16 = False
            self.pools: list[_FaultInjectingPool] = []

        def make_pool(self, pool_size: int, **_kwargs: object) -> _FaultInjectingPool:
            p = _FaultInjectingPool(pool_size)
            self.pools.append(p)
            return p

    fake_assets = _FakeAssets()
    stats: dict[str, int] = {}
    episodes = collect_real_cot_episodes(
        fake_assets,
        num_games=4,
        num_envs=2,
        closed_ratio=1.0,
        temperature=0.0,
        seed=7,
        collection_stats=stats,
    )
    assert len(fake_assets.pools) == 1
    assert fake_assets.pools[0].resilient_calls >= 3
    assert stats["scheduled_games"] == 4
    assert stats["step_errors"] == 1
    assert stats["error_games"] == 1
    assert stats["completed_games"] == 3
    assert len(episodes) == 3
    assert all(len(ep.frames) == 2 and ep.winner == 0 for ep in episodes)


def test_parse_opponent_weights_specs_validation():
    """验证 `--opponent-weights` 多对手权重解析与越界总和拒绝"""
    parsed = parse_opponent_weights_specs(
        ["u13723.safetensors=0.30,M1_star.safetensors=0.20", "u15000.safetensors=0.10"]
    )
    assert len(parsed) == 3
    assert parsed[0] == (Path("u13723.safetensors"), pytest.approx(0.30))
    assert parsed[1] == (Path("M1_star.safetensors"), pytest.approx(0.20))
    assert parsed[2] == (Path("u15000.safetensors"), pytest.approx(0.10))

    with pytest.raises(ValueError, match="exceeds 1.0"):
        parse_opponent_weights_specs(["a.safetensors=0.70,b.safetensors=0.40"])
    with pytest.raises(ValueError, match="expected 'path=prob'"):
        parse_opponent_weights_specs(["bad_entry_without_prob"])


def test_collect_only_shards_and_sharded_streaming_train_with_ood_cli(tmp_path: Path):
    """端到端纯 CPU 验证 `--collect-only` 分片落盘与 `--train-shards-glob` + `--ood-val-dataset` 流式训练闭环"""
    shards_dir = tmp_path / "train_shards"
    val_dir = tmp_path / "val_shards"
    ood_dir = tmp_path / "ood_shards"
    train_out = tmp_path / "train_out"

    # 1) 分片采集：8 局按每片 4 局切为 2 片（起始偏移 2 -> pilot_0002.pt, pilot_0003.pt）。
    rc_c = main(
        [
            "--smoke",
            "--collect-only",
            "--shards-dir",
            str(shards_dir),
            "--num-games",
            "8",
            "--shard-size-games",
            "4",
            "--shard-prefix",
            "pilot",
            "--shard-index-offset",
            "2",
            "--batch-size",
            "4",
            "--seed",
            "1001",
        ]
    )
    assert rc_c == 0
    assert (shards_dir / "pilot_0002.pt").exists()
    assert (shards_dir / "pilot_0003.pt").exists()
    manifest = json.loads((shards_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_shards"] == 2
    assert manifest["total_frames"] > 0

    # 2) 分别生成同分布验证集与 Batch 11 OOD 验证集快照。
    assert (
        main(
            [
                "--smoke",
                "--collect-only",
                "--shards-dir",
                str(val_dir),
                "--num-games",
                "4",
                "--shard-size-games",
                "4",
                "--shard-prefix",
                "val",
                "--batch-size",
                "4",
                "--seed",
                "2002",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--smoke",
                "--collect-only",
                "--shards-dir",
                str(ood_dir),
                "--num-games",
                "4",
                "--shard-size-games",
                "4",
                "--shard-prefix",
                "ood",
                "--batch-size",
                "4",
                "--seed",
                "3003",
            ]
        )
        == 0
    )

    # 3) 分片流式训练 + 独立 OOD 评测 + dropout / stage_c_read_lr_mult=0.0 / restore_best_stage_a。
    rc_t = main(
        [
            "--smoke",
            "--out-dir",
            str(train_out),
            "--train-shards-glob",
            str(shards_dir / "pilot_*.pt"),
            "--val-dataset",
            str(val_dir / "val_0000.pt"),
            "--ood-val-dataset",
            str(ood_dir / "ood_0000.pt"),
            "--dropout",
            "0.15",
            "--weight-decay",
            "0.02",
            "--stage-c-read-lr-mult",
            "0.0",
            "--restore-best-stage-a",
            "--bf16",
            "--stage-a-epochs",
            "2",
            "--stage-b-epochs",
            "2",
            "--stage-c-epochs",
            "2",
            "--disable-window-residual",
            "--nontrivial-eval-filter",
            "--adapter-filename",
            "cot_v8_sharded.safetensors",
        ]
    )
    assert rc_t == 0
    report = json.loads((train_out / "cot_train_report.json").read_text(encoding="utf-8"))
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert report["dataset_audit"]["sharded_streaming"] is True
    assert report["dataset_audit"]["num_train_shards"] == 2
    assert report["step0_zero_drift_ok"] is True
    assert report["base_model_frozen_ok"] is True
    assert report["dropout"] == pytest.approx(0.15)
    assert report["stage_c_read_lr_mult"] == pytest.approx(0.0)
    assert report["restore_best_stage_a"] is True
    assert report["holdout_read_metrics"]["nontrivial_frames"]["merged"]["num_frames"] > 0
    assert report["ood_holdout_read_metrics"] is not None
    assert report["ood_holdout_read_metrics"]["nontrivial_frames"]["merged"]["num_frames"] > 0
    assert (train_out / "cot_v8_sharded.safetensors").exists()


def test_cli_ablation_plain_residual_flags_and_decision_quality_report(tmp_path: Path):
    """回归验证 `--ablation-mode plain_residual --no-branch-q-in-rerank --no-followup-ptrs --smoke` 全链路"""
    out_dir = tmp_path / "plain_res_run"
    rc = main(
        [
            "--smoke",
            "--out-dir",
            str(out_dir),
            "--ablation-mode",
            "plain_residual",
            "--no-branch-q-in-rerank",
            "--no-followup-ptrs",
            "--stage-a-epochs",
            "2",
            "--stage-b-epochs",
            "2",
            "--stage-c-epochs",
            "2",
            "--adapter-filename",
            "cot_plain_residual.safetensors",
        ]
    )
    assert rc == 0

    adapter_path = out_dir / "cot_plain_residual.safetensors"
    report_path = out_dir / "cot_train_report.json"
    assert adapter_path.exists() and report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert report["ablation_mode"] == "plain_residual"
    assert report["use_branch_q_in_rerank"] is False
    assert report["supervise_followup_ptrs"] is False
    assert isinstance(report["trainable_params"], int) and report["trainable_params"] > 0
    assert report["step0_zero_drift_ok"] is True
    assert report["base_model_frozen_ok"] is True
    # plain_residual 自动跳过 Stage A/B，直接训练 Stage C。
    assert report["stage_a"] == [] and report["stage_b"] == []
    assert len(report["stage_c"]) == 2
    dq = report["decision_quality"]
    assert dq is not None
    for key in ("correct_flip_rate", "harmful_flip_rate", "net_flip_gain", "plan_root_legal_rate"):
        assert key in dq and isinstance(dq[key], (int, float))
    assert dq["correct_flip_rate"] - dq["harmful_flip_rate"] == pytest.approx(dq["net_flip_gain"])
    # 验证 `--no-followup-ptrs` 已透传至 CoTDatasetConfig（后续实体指针全部屏蔽，ptr_valid_rate == 0.0）。
    assert report["dataset_audit"]["train_stats"]["ptr_masked_rate"] == pytest.approx(1.0)
    assert report["dataset_audit"]["train_stats"]["ptr_valid_rate"] == pytest.approx(0.0)
