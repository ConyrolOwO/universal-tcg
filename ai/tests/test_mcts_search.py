"""波次批搜索、公开组合选票和真实赛事包竞技场的集成验证"""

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
from safetensors.torch import load_file, save_file
from test_bridge_e2e import AI_DIR, DECKS_DIR, EMB_PATH, PACK_PATH, REPO_ROOT

from tcg_ai.contracts import ChoiceSchemaKind, ModelConfig, PublicObsBatch
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.inference.service import PublicInferenceService
from tcg_ai.model.network import AllocateHead, TcgPolicyValueNet
from tcg_ai.search import MctsSearchEngine

if TYPE_CHECKING:
    from _tcg_ai_bridge import RiftboundEnvPool

SearchFixture = tuple["RiftboundEnvPool", MctsSearchEngine, Path]
LOCAL_WEIGHTS = REPO_ROOT / "target/local-p0p1-20261207/stage2_rnad/stage2_rnad.inference.safetensors"


@pytest.fixture(scope="module")
def search_fixture(tmp_path_factory: pytest.TempPathFactory) -> SearchFixture:
    """加载真实赛事包、V2-Tiny 公开权重和两个可复用的环境槽位"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists():
        pytest.skip("缺少本地赛事验证包或赛事牌表目录")
    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 2, enable_privileged=False, fold_forced_single=True)
    table = load_aligned_card_features(pool.card_ids(), safetensors_path=EMB_PATH if EMB_PATH.exists() else None)
    net = TcgPolicyValueNet(ModelConfig.from_yaml(AI_DIR / "configs/model_v2_tiny.yaml"), table)
    weights = Path(os.environ.get("TCG_MCTS_TEST_WEIGHTS", LOCAL_WEIGHTS))
    if weights.exists():
        net.load_state_dict(load_file(str(weights)), strict=True)
    else:
        weights = tmp_path_factory.mktemp("mcts") / "v2_tiny.inference.safetensors"
        save_file(net.state_dict(), str(weights))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return pool, MctsSearchEngine(PublicInferenceService(net, device=device)), weights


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


def test_public_waves_share_one_forward_and_leave_the_live_pool_intact(search_fixture: SearchFixture) -> None:
    """对两个乱序槽位合批搜索并逐字节核对真实观测"""
    pool, engine, _ = search_fixture
    pool.reset([(0, 1, 7), (2, 3, 9)])
    before = pool.observe_public()
    batches: list[int] = []

    def record_batch(_net: object, args: tuple[PublicObsBatch], _out: object) -> None:
        batches.append(args[0].done.shape[0])

    with engine.inference.net.register_forward_hook(record_batch):
        actions, outputs = engine.select_batch_actions_mcts(
            pool, [1, 0], "ex-it-train", seed=42, num_worlds=2, sims_per_world=4, deadline_ms=2_000
        )
    assert batches[0] == 2 and max(batches[1:]) == 4
    assert [output["slot_id"] for output in outputs] == [1, 0]
    assert actions == [output["best_action"] for output in outputs]
    for output in outputs:
        assert output["worlds_sampled"] == 2
        assert output["simulations_completed"] == 8
        assert output["opponent_hand_belief"]
        assert sum(prob for _, prob in output["improved_policy"]) == pytest.approx(1.0)
        assert any(item["visit_share"] > 0.0 for item in output["top_candidates"])
    after = pool.observe_public()
    assert {name: raw.tobytes() for name, raw in before.items()} == {name: raw.tobytes() for name, raw in after.items()}

    tiny_actions, tiny = engine.select_batch_actions_mcts(pool, [0], deadline_ms=1)
    tag, index = tiny_actions[0]
    assert tag == "option" and before["cand_mask"][0, index]
    assert tiny[0]["simulations_completed"] < 8 * 32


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
    assert any(candidate.q_std > 0 for candidate in analysis.top_candidates)
    assert all(-1.0 <= item.q_mean <= 1.0 and item.q_std >= 0.0 for item in analysis.top_candidates)


@pytest.mark.parametrize("profile", ["ex-it-train", "neural-v2-fast"])
def test_mcts_completes_public_games(search_fixture: SearchFixture, profile: str) -> None:
    """用指定档位调度两局公开自博弈直到终局，并检查原生动作提交"""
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


def test_eval_arena_search_cli(search_fixture: SearchFixture, tmp_path: Path) -> None:
    """运行模型对照模式的搜索 CLI 并读取端到端搜索指标"""
    _, _, weights = search_fixture
    report_path = tmp_path / "arena.json"
    process = subprocess.run(
        [
            sys.executable,
            str(AI_DIR / "scripts/eval_arena.py"),
            "--weights",
            str(weights),
            "--opponent",
            str(weights),
            "--search-budget",
            "neural-v2-tournament",
            "--opponent-search-budget",
            "none",
            "--search-worlds",
            "1",
            "--search-sims",
            "2",
            "--search-deadline-ms",
            "150",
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
    assert process.returncode == 0, process.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["error_games"] == 0 and report["valid_games"] == 2
    assert report["searched_decisions"] > 0
    assert report["mean_search_ms"] > 0 and report["p95_search_ms"] > 0
    assert report["mean_search_simulations"] > 0
