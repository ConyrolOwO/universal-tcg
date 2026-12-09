"""PFSP 角色分支、空池回退与联赛断点回归"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pytest

from tcg_ai.training.league import LeagueSnapshot, PFSPLeague


def _snapshot(name: str, role: str) -> LeagueSnapshot:
    return LeagueSnapshot(name, role, 1, f"{name}.inference.safetensors")


class _FixedBranch(random.Random):
    def __init__(self, value: float) -> None:
        super().__init__(0)
        self.value = value
        self.offered: list[str] = []
        self.weights: list[float] = []

    def random(self) -> float:
        return self.value

    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        self.offered = [snapshot.snapshot_id for snapshot in population]
        self.weights = list(weights or [])
        return population[:k]


def test_pfsp_role_probabilities_and_weights() -> None:
    """十万次抽样核验分角色比例和 PFSP 平滑权重"""
    league = PFSPLeague()
    for role in ("main", "exploiter"):
        for offset in range(3):
            league.register(_snapshot(f"{role}_{offset}", role))
    for _ in range(15):
        league.record_result("main_0", True)
        league.record_result("main_1", False)
    rng = random.Random(314159)
    roles = {snap.snapshot_id: snap.role for snap in league.snapshots}
    roles["self"] = "self"
    counts = Counter(roles[league.sample_opponent(rng)] for _ in range(100_000))
    for role, probability in (("self", 0.5), ("main", 0.35), ("exploiter", 0.15)):
        assert abs(counts[role] / 100_000 - probability) < 0.005
    forced = _FixedBranch(0.6)
    assert league.sample_opponent(forced) == "main_0"
    assert forced.offered == ["main_0", "main_1", "main_2"]
    main_snaps = [snap for snap in league.snapshots if snap.role == "main"]
    assert forced.weights == pytest.approx([(1 - snap.main_winrate) ** 2 + 0.05 for snap in main_snaps])
    forced = _FixedBranch(0.95)
    assert league.sample_opponent(forced) == "exploiter_0"
    assert forced.offered == ["exploiter_0", "exploiter_1", "exploiter_2"]


def test_pfsp_cold_start_fallbacks() -> None:
    """主线及克星池分别为空时核验确定性回退"""
    league = PFSPLeague()
    assert league.sample_opponent(_FixedBranch(0.60)) == "self"
    assert league.sample_opponent(_FixedBranch(0.99)) == "self"
    league.register(_snapshot("e", "exploiter"))
    assert league.sample_opponent(_FixedBranch(0.60)) == "self"
    assert league.sample_opponent(_FixedBranch(0.99)) == "e"

    league = PFSPLeague()
    league.register(_snapshot("m", "main"))
    assert league.sample_opponent(_FixedBranch(0.51)) == "m"
    assert league.sample_opponent(_FixedBranch(0.99)) == "m"
    assert league.sample_opponent(_FixedBranch(0.1)) == "self"


def test_pfsp_checkpoint_restores_exploiter_stats_and_sampling() -> None:
    """JSON 断点还原滑动统计、角色容量及克星周期"""
    league = PFSPLeague(
        max_history=2,
        max_exploiters=1,
        exploiter_min_games=2,
        exploiter_reset_interval=2,
        exploiter_reset_winrate=0.8,
    )
    for name in ("a", "b", "c"):
        league.register(_snapshot(name, "main"))
    assert [snapshot.snapshot_id for snapshot in league.snapshots] == ["b", "c"]
    league.register(_snapshot("e1", "exploiter"))
    league.register(_snapshot("e2", "exploiter"))
    assert [snapshot.snapshot_id for snapshot in league.snapshots] == ["b", "c", "e2"]
    league.record_result("b", 0.5)
    league.record_result("c", True)
    league.record_result("e2", False)
    league.record_exploiter_update([0.5])
    assert not league.should_reset_exploiter()

    restored = PFSPLeague()
    restored.load_state_dict(json.loads(json.dumps(league.state_dict())))
    assert restored.state_dict() == league.state_dict()
    assert restored.exploiter_winrate == 0.5
    expected_rng, restored_rng = random.Random(71), random.Random(71)
    assert [restored.sample_opponent(restored_rng) for _ in range(50)] == [
        league.sample_opponent(expected_rng) for _ in range(50)
    ]
    restored.record_exploiter_update([])
    assert restored.should_reset_exploiter()
    restored.reset_exploiter()
    assert restored.exploiter_generation == 1 and restored.exploiter_steps == 0
    assert restored.exploiter_games == 0 and restored.exploiter_winrate == 0.0
    restored.record_exploiter_update([1.0, 1.0])
    assert restored.exploiter_steps == 1 and restored.should_reset_exploiter()


def test_active_opponent_pool_preserves_pfsp_ratios_and_caps_active_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    """活跃对手池严格保持 50/35/15 角色比例、限制同时在场历史对手数并在轮换中覆盖全池"""
    import importlib
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    s2 = importlib.import_module("train_stage2_rnad")

    league = PFSPLeague(max_history=20, max_exploiters=4)
    for idx in range(16):
        league.register(_snapshot(f"rnad_u{idx:04d}", "main"))
    for idx in range(2):
        league.register(_snapshot(f"exploiter_u{idx:04d}", "exploiter"))

    pool = s2._ActiveOpponentPool(max_history=2, refresh_games=8)
    rng = random.Random(20261209)
    counts = {"self": 0, "main": 0, "exploiter": 0}
    seen_history: set[str] = set()
    for _ in range(4000):
        match = pool.sample_match(league, rng)
        assert len(pool.history_slots) <= 2
        if match.opponent_id == "self":
            counts["self"] += 1
        elif match.opponent_id.startswith("exploiter_"):
            counts["exploiter"] += 1
        else:
            counts["main"] += 1
            seen_history.add(match.opponent_id)

    assert counts["self"] / 4000 == pytest.approx(0.50, abs=0.025)
    assert counts["main"] / 4000 == pytest.approx(0.35, abs=0.025)
    assert counts["exploiter"] / 4000 == pytest.approx(0.15, abs=0.025)
    assert len(seen_history) >= 12


def test_snapshot_cache_hot_swaps_weights_identically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """单编译槽位 _SnapshotCache 热切与驱逐重载后前向输出与独立加载逐元素一致"""
    import importlib

    import numpy as np
    import torch

    from tcg_ai.contracts import (
        CARD_STRUCT_DIM,
        FEAT_ABI_VERSION,
        ArtifactAbiMetadata,
        ModelConfig,
        PublicObsBatch,
        save_inference_safetensors,
    )
    from tcg_ai.embeddings import CardFeatureTable
    from tcg_ai.model.network import TcgPolicyValueNet

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    s2 = importlib.import_module("train_stage2_rnad")
    monkeypatch.setattr(s2, "_SNAPSHOT_CACHE_SIZE", 1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "model_v3_tiny.yaml")
    vocab = 16
    table = CardFeatureTable(
        frozen_embeddings=torch.zeros((vocab, 64), dtype=torch.float32),
        struct_features=torch.zeros((vocab, CARD_STRUCT_DIM), dtype=torch.float32),
        matched_count=vocab - 2,
        total_cards=vocab - 2,
        card_ids_sha256="cards",
        embedding_sha256="test",
    )
    meta = ArtifactAbiMetadata(
        feat_abi_version=FEAT_ABI_VERSION,
        pack_sha256="pack",
        card_ids_sha256="cards",
        embedding_sha256="test",
        model_config_json=cfg.for_inference().to_canonical_json(),
    )
    torch.manual_seed(1)
    net_a = TcgPolicyValueNet(cfg.for_inference(), table).to(device).eval()
    torch.manual_seed(2)
    net_b = TcgPolicyValueNet(cfg.for_inference(), table).to(device).eval()
    path_a = tmp_path / "a.inference.safetensors"
    path_b = tmp_path / "b.inference.safetensors"
    save_inference_safetensors(path_a, net_a, meta)
    save_inference_safetensors(path_b, net_b, meta)

    obs = PublicObsBatch.from_bridge_dict(
        {
            "global_feat": np.zeros((2, 136), dtype=np.float32),
            "choice_meta_feat": np.zeros((2, 16), dtype=np.float32),
            "prompt_source_card_id": np.zeros((2,), dtype=np.int64),
            "prompt_source_ptr": np.full((2,), -1, dtype=np.int64),
            "entity_card_id": np.zeros((2, 96), dtype=np.int64),
            "entity_mask": np.zeros((2, 96), dtype=bool),
            "entity_num_feat": np.zeros((2, 96, 80), dtype=np.float32),
            "rel_edge_type": np.zeros((2, 96, 96), dtype=np.int64),
            "deck_tracker_card_id": np.zeros((2, 48), dtype=np.int64),
            "deck_tracker_mask": np.zeros((2, 48), dtype=bool),
            "deck_tracker_feat": np.zeros((2, 48, 16), dtype=np.float32),
            "history_card_id": np.zeros((2, 32), dtype=np.int64),
            "history_action_kind": np.zeros((2, 32), dtype=np.int64),
            "history_mask": np.zeros((2, 32), dtype=bool),
            "history_feat": np.zeros((2, 32, 16), dtype=np.float32),
            "cand_card_id": np.zeros((2, 64), dtype=np.int64),
            "cand_action_kind": np.zeros((2, 64), dtype=np.int64),
            "cand_mask": np.array([[True] + [False] * 63] * 2, dtype=bool),
            "cand_feat": np.zeros((2, 64, 32), dtype=np.float32),
            "cand_src_ptr": np.full((2, 64), -1, dtype=np.int64),
            "cand_dst_ptr": np.full((2, 64), -1, dtype=np.int64),
            "choice_schema_kind": np.zeros((2,), dtype=np.int64),
            "choice_min_items": np.zeros((2,), dtype=np.int64),
            "choice_max_items": np.zeros((2,), dtype=np.int64),
            "choice_budget": np.zeros((2,), dtype=np.int64),
            "choice_candidate_count": np.ones((2,), dtype=np.int64),
            "acting_seat": np.zeros((2,), dtype=np.int64),
            "done": np.zeros((2,), dtype=bool),
            "winner_code": np.zeros((2,), dtype=np.int64),
        },
        device=device,
    )

    cache = s2._SnapshotCache(cfg, table, meta, device, compile_net=False)
    with torch.no_grad():
        ref_a = net_a(obs).public_value_logit
        ref_b = net_b(obs).public_value_logit
        out_a1 = cache.get(str(path_a)).net(obs).public_value_logit
        out_b = cache.get(str(path_b)).net(obs).public_value_logit
        # 再次切回 path_a（触发 GPU 驱逐 + CPU 二级缓存热重载）
        out_a2 = cache.get(str(path_a)).net(obs).public_value_logit

    assert torch.allclose(out_a1, ref_a, atol=1e-6)
    assert torch.allclose(out_b, ref_b, atol=1e-6)
    assert torch.allclose(out_a2, ref_a, atol=1e-6)
    assert not torch.allclose(ref_a, ref_b, atol=1e-4)
