"""波次批搜索、V3 参数透传、开局调度护栏与真实赛事包竞技场的集成验证"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from test_bridge_e2e import DECKS_DIR, EMB_PATH, PACK_PATH

from tcg_ai.common.assets import CONFIG_DIR, REPO_ROOT
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import (
    FEAT_ABI_VERSION,
    OPP_BELIEF_SLOTS,
    ArtifactAbiMetadata,
    ChoiceSchemaKind,
    ModelConfig,
    PublicObsBatch,
    compute_card_ids_sha256,
    compute_file_sha256,
    save_inference_safetensors,
)
from tcg_ai.common.inference.service import PublicInferenceService
from tcg_ai.common.models.graph_policy.network import AllocateHead, TcgPolicyValueNet
from tcg_ai.common.search import OPP_TRACKER_PAYABLE_COL, SEARCH_BUDGETS, MctsSearchEngine, is_opening_mulligan_mask

if TYPE_CHECKING:
    from _tcg_ai_bridge import RiftboundEnvPool

SearchFixture = tuple["RiftboundEnvPool", MctsSearchEngine, Path]
MODEL_V3_TINY = CONFIG_DIR / "model_v3_tiny.yaml"


@pytest.fixture(scope="module")
def search_fixture(tmp_path_factory: pytest.TempPathFactory) -> SearchFixture:
    """加载真实赛事包、V3-Tiny feat3 公开推理权重和两个可复用的环境槽位"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists() or not EMB_PATH.exists():
        pytest.skip("缺少本地赛事验证包、1024d 卡文底座或赛事牌表目录")
    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 2, enable_privileged=False, fold_forced_single=True)
    card_ids = pool.card_ids()
    table = load_aligned_card_features(
        card_ids,
        safetensors_path=EMB_PATH,
        struct_features=pool.card_struct_features(),
    )
    cfg = ModelConfig.from_yaml(MODEL_V3_TINY)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20261208)
        net = TcgPolicyValueNet(cfg.for_inference(), table)
    assert table.embedding_sha256 is not None
    abi = ArtifactAbiMetadata(
        feat_abi_version=FEAT_ABI_VERSION,
        pack_sha256=compute_file_sha256(PACK_PATH),
        card_ids_sha256=compute_card_ids_sha256(card_ids),
        embedding_sha256=table.embedding_sha256,
        model_config_json=cfg.for_inference().to_canonical_json(),
    )
    weights = tmp_path_factory.mktemp("mcts_v3") / "v3_tiny.inference.safetensors"
    save_inference_safetensors(weights, net, abi)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return pool, MctsSearchEngine(PublicInferenceService(net, device=device), leaf_beam_width=2), weights


def test_v3_search_budget_defaults_match_rust_presets() -> None:
    """校验 Python 搜索预算档位与 Rust V3 锁定超参严格对齐"""
    assert SEARCH_BUDGETS["ex-it-train"].num_worlds == 4
    assert SEARCH_BUDGETS["ex-it-train"].sims_per_world == 24
    assert SEARCH_BUDGETS["ex-it-train"].deadline_ms == 2_000
    assert SEARCH_BUDGETS["ex-it-train"].risk_lambda == pytest.approx(0.05)
    assert SEARCH_BUDGETS["neural-v3-fast"].num_worlds == 8
    assert SEARCH_BUDGETS["neural-v3-fast"].sims_per_world == 32
    assert SEARCH_BUDGETS["neural-v3-fast"].deadline_ms == 500
    assert SEARCH_BUDGETS["neural-v3-tournament"].num_worlds == 16
    assert SEARCH_BUDGETS["neural-v3-tournament"].sims_per_world == 64
    assert SEARCH_BUDGETS["neural-v3-tournament"].deadline_ms == 2_000
    assert OPP_TRACKER_PAYABLE_COL == 14


def test_allocate_beam_merges_paths_and_preserves_constraints() -> None:
    """去重不同次序抵达的分配，并保留合法预算及累积概率"""
    head = AllocateHead(8)
    h_cls = torch.zeros(1, 8)
    candidates = torch.zeros(1, 3, 8)
    mask = torch.tensor([[True, False, True]])
    mandatory = head.beam_search(h_cls, candidates, mask, budget=4, min_each=1, max_each=3, allow_unused=False)
    assert {tuple(alloc) for alloc, _ in mandatory} == {(3, 0, 1), (2, 0, 2), (1, 0, 3)}
    assert sum(math.exp(score) for _, score in mandatory) == pytest.approx(1.0)
    optional = head.beam_search(h_cls, candidates, mask, budget=1, min_each=0, max_each=2, allow_unused=True)
    assert {tuple(alloc) for alloc, _ in optional} == {(0, 0, 0), (1, 0, 0), (0, 0, 1)}
    assert sum(math.exp(score) for _, score in optional) == pytest.approx(1.0)


@pytest.mark.parametrize("fpu_mode", ["public_value", "katago", "parent_mean"])
def test_public_waves_fpu_modes_and_v3_candidate_diagnostics(search_fixture: SearchFixture, fpu_mode: str) -> None:
    """对两个乱序槽位验证三种 FPU 模式、根覆盖诊断字段与列 14 可支付性对齐"""
    pool, engine, _ = search_fixture
    pool.reset([(0, 1, 7), (2, 3, 9)])
    before = pool.observe_public()
    batches: list[int] = []

    def record_batch(_net: object, args: tuple[PublicObsBatch], _out: object) -> None:
        batches.append(args[0].done.shape[0])

    with engine.inference.net.register_forward_hook(record_batch):
        actions, outputs = engine.select_batch_actions_mcts(
            pool,
            [1, 0],
            "ex-it-train",
            seed=42,
            num_worlds=2,
            sims_per_world=4,
            deadline_ms=2_000,
            fpu_mode=fpu_mode,
            root_fpu_reduction=0.05,
            child_fpu_reduction=0.15,
            min_key_action_visits_per_world=1,
            key_action_coverage_width=2,
        )
    assert batches[0] == 2 and max(batches[1:]) == 4
    assert [output["slot_id"] for output in outputs] == [1, 0]
    assert actions == [output["best_action"] for output in outputs]
    for slot_id, output in zip([1, 0], outputs, strict=True):
        assert output["worlds_sampled"] == 2
        assert output["simulations_completed"] == 8
        assert output["opponent_hand_belief"]
        expected_payable = {
            int(cid): bool(flag > 0.5)
            for cid, active, flag in zip(
                before["deck_tracker_card_id"][slot_id, -OPP_BELIEF_SLOTS:],
                before["deck_tracker_mask"][slot_id, -OPP_BELIEF_SLOTS:],
                before["deck_tracker_feat"][slot_id, -OPP_BELIEF_SLOTS:, OPP_TRACKER_PAYABLE_COL],
                strict=True,
            )
            if active
        }
        for cid, _prob, affordable in output["opponent_hand_belief"]:
            assert affordable == expected_payable[cid]
        assert sum(prob for _, prob in output["improved_policy"]) == pytest.approx(1.0)
        assert any(item["visit_share"] > 0.0 for item in output["top_candidates"])
        for cand in output["top_candidates"]:
            assert isinstance(cand["raw_prior_rank"], int) and cand["raw_prior_rank"] >= 0
            assert isinstance(cand["protected_root_admitted"], bool)
            assert 0 <= cand["worlds_visited"] <= 2
            assert 0.0 <= cand["world_coverage"] <= 1.0
    after = pool.observe_public()
    assert {name: raw.tobytes() if isinstance(raw, np.ndarray) else raw for name, raw in before.items()} == {
        name: raw.tobytes() if isinstance(raw, np.ndarray) else raw for name, raw in after.items()
    }


def test_opening_mulligan_slot_is_guarded_from_mcts(search_fixture: SearchFixture) -> None:
    """开启 expose_mulligan 时开局调度帧应被识别并拒绝直接调用 MCTS"""
    source, engine, _ = search_fixture
    mulligan_pool = type(source)(
        str(PACK_PATH),
        str(DECKS_DIR),
        1,
        enable_privileged=False,
        fold_forced_single=True,
        expose_mulligan=True,
    )
    mulligan_pool.reset([(0, 1, 7)])
    raw = mulligan_pool.observe_public()
    assert is_opening_mulligan_mask(raw).tolist() == [True]
    with pytest.raises(ValueError, match="开局调度帧不支持 MCTS"):
        engine.select_batch_actions_mcts(mulligan_pool, [0])


def test_forced_option_skips_network_and_simulations(search_fixture: SearchFixture) -> None:
    """唯一的原生 Option 动作直接返回，使网络与模拟都保持空闲"""
    source, engine, _ = search_fixture
    pool = type(source)(str(PACK_PATH), str(DECKS_DIR), 1, enable_privileged=False, fold_forced_single=False)
    pool.reset([(0, 1, 7)])
    for _ in range(64):
        raw = pool.observe_public()
        if raw["choice_schema_kind"][0] == ChoiceSchemaKind.OPTION and raw["choice_candidate_count"][0] == 1:
            break
        assert pool.step(pool.select_tactical_actions(0.0, 0.0))["errors"] == [None]
    else:
        pytest.fail("真实对局未出现唯一 Option 动作的选票")

    def unexpected_forward(*_args: object) -> None:
        pytest.fail("唯一 Option 动作无需公开网络前向")

    with engine.inference.net.register_forward_pre_hook(unexpected_forward):
        actions, (result,) = engine.select_batch_actions_mcts(pool, [0])
    assert actions == [("option", int(np.argmax(raw["cand_mask"][0])))]
    assert result["simulations_completed"] == result["worlds_sampled"] == 0


def test_real_set_macro_and_analysis_statistics(search_fixture: SearchFixture) -> None:
    """验证真实 Set 宏分支和局面分析中的搜索统计及变化序列"""
    pool, engine, _ = search_fixture
    pool.reset([(0, 1, 7), (2, 3, 9)])
    for _ in range(32):
        raw = pool.observe_public()
        set_slots = np.flatnonzero(raw["choice_schema_kind"] == ChoiceSchemaKind.SET)
        if len(set_slots):
            slot = int(set_slots[0])
            break
        result = pool.step(pool.select_tactical_actions(0.0, 0.0))
        assert result["errors"] == [None, None]
    else:
        pytest.fail("真实对局未出现 Set 选票")

    actions, outputs = engine.select_batch_actions_mcts(pool, [slot], "ex-it-train", deadline_ms=2_000)
    tag, selected = actions[0]
    assert tag == "set"
    assert pool.set_prefix_legality(slot, selected)[1]
    assert outputs[0]["simulations_completed"] > 0
    selected_obs = PublicObsBatch.from_bridge_dict(pool.observe_public_slots([slot]), engine.inference.device)
    analysis = engine.inference.analyze_position(
        selected_obs,
        "real-set-ballot",
        pool.card_ids(),
        budget_profile="ex-it-train",
        pool=pool,
        slot_id=slot,
        search_engine=engine,
    )
    assert analysis.simulations_completed > 1
    assert analysis.worlds_sampled == 4
    assert analysis.opponent_hand_belief
    assert analysis.top_candidates
    assert any(candidate.visit_share > 0 for candidate in analysis.top_candidates)
    assert any(len(candidate.principal_variation) > 1 for candidate in analysis.top_candidates)
    assert all(-1.0 <= item.q_mean <= 1.0 and item.q_std >= 0.0 for item in analysis.top_candidates)


@pytest.mark.parametrize("profile", ["ex-it-train", "neural-v3-fast"])
def test_mcts_completes_public_games(search_fixture: SearchFixture, profile: str) -> None:
    """用指定 V3 档位调度两局公开自博弈直到终局，并检查原生动作提交"""
    pool, engine, _ = search_fixture
    pool.reset([(0, 1, 7), (2, 3, 9)])
    active = [0, 1]
    schemas: set[int] = set()
    sims_completed = 0
    for step in range(1_024):
        observations = pool.observe_public_slots(active)
        schemas.update(observations["choice_schema_kind"].tolist())
        actions, outputs = engine.select_batch_actions_mcts(
            pool, active, profile, seed=step, num_worlds=1, sims_per_world=2, deadline_ms=250
        )
        sims_completed += sum(item["simulations_completed"] for item in outputs)
        merged = [("option", 0), ("option", 0)]
        for slot, action in zip(active, actions, strict=True):
            merged[slot] = action
        result = pool.step(merged)
        assert result["errors"] == [None, None]
        active = [slot for slot in active if not result["done"][slot]]
        if not active:
            break
    assert not active
    assert ChoiceSchemaKind.OPTION in schemas
    assert sims_completed > 0


def test_eval_arena_v3_search_and_expose_mulligan_cli(search_fixture: SearchFixture, tmp_path: Path) -> None:
    """运行带 --expose-mulligan 与 V3 FPU 参数的竞技场搜索 CLI 并校验诊断指标"""
    _, _, weights = search_fixture
    report_path = tmp_path / "arena.json"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "tcg_ai.common.cli.flat.eval_arena",
            "--weights",
            str(weights),
            "--model-config",
            str(MODEL_V3_TINY),
            "--pack-path",
            str(PACK_PATH),
            "--decks-dir",
            str(DECKS_DIR),
            "--emb-path",
            str(EMB_PATH),
            "--opponent",
            str(weights),
            "--expose-mulligan",
            "--search-budget",
            "neural-v3-tournament",
            "--opponent-search-budget",
            "none",
            "--search-worlds",
            "1",
            "--search-sims",
            "2",
            "--search-deadline-ms",
            "150",
            "--search-fpu-mode",
            "public_value",
            "--search-leaf-beam-width",
            "2",
            "--num-pairs",
            "1",
            "--num-envs",
            "2",
            "--greedy",
            "--out-json",
            str(report_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1"},
        check=False,
        timeout=120,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["feat_abi_version"] == "feat3"
    assert report["expose_mulligan"] is True
    assert report["error_games"] == 0 and report["valid_games"] == 2
    assert report["draws_or_cap"] == report["draws"] + report["cap_games"]
    assert report["searched_decisions"] > 0
    assert report["mean_search_ms"] > 0 and report["p95_search_ms"] > 0
    assert report["mean_search_simulations"] > 0
    assert 0.0 <= report["mean_top1_world_coverage"] <= 1.0
