"""v136 实包、feat3 模型与公开推理服务的端到端测试"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from tcg_ai.contracts import ChoiceSchemaKind, ModelConfig, PublicObsBatch
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.inference.service import PublicInferenceService, SetActionTrace
from tcg_ai.model import TcgPolicyValueNetV3

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_DIR = REPO_ROOT / "ai"
DECKS_DIR = REPO_ROOT / "decks" / "reference" / "tournament"


def _find_asset(env_var: str, rel_path: str) -> Path:
    if explicit := os.environ.get(env_var):
        return Path(explicit)
    if data_dir := os.environ.get("TCG_DATA_DIR"):
        return Path(data_dir) / rel_path
    for base in (REPO_ROOT / "assets", REPO_ROOT.parent / "tcg_database_v2"):
        candidate = base / rel_path
        if candidate.exists():
            return candidate
    return REPO_ROOT / "assets" / rel_path


PACK_PATH = _find_asset(
    "TCG_PACK_PATH",
    "packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak",
)
EMB_PATH = _find_asset(
    "TCG_EMB_PATH",
    "embeddings/riftbound_2026-11-29_standard_v136_tournament-validation_bge-m3-1024d.safetensors",
)


@pytest.mark.parametrize("expose_mulligan", [False, True])
def test_v3_public_inference_steps_real_v136_duels(expose_mulligan: bool) -> None:
    """在两种开局换牌模式下从真实观测生成合法动作并执行

    Args:
        expose_mulligan: 是否把开局换牌作为 Set 选票交给公开策略。
    """
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists() or not EMB_PATH.exists():
        pytest.skip("需要 v136 规则包、赛事牌表和 BGE-M3 卡表")

    device = torch.device("cpu")
    pool = bridge.RiftboundEnvPool(
        str(PACK_PATH), str(DECKS_DIR), 2, enable_privileged=False, expose_mulligan=expose_mulligan
    )
    assert pool.expose_mulligan is expose_mulligan
    assert pool.feat_abi_version() == "feat3"
    assert len(pool.deck_ids()) == 36

    card_ids = pool.card_ids()
    table = load_aligned_card_features(card_ids, safetensors_path=EMB_PATH, struct_features=pool.card_struct_features())
    assert table.matched_count == table.total_cards == 1106
    cfg = ModelConfig.from_yaml(REPO_ROOT / "ai" / "configs" / "model_v3_tiny.yaml")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(39)
        service = PublicInferenceService(TcgPolicyValueNetV3(cfg, table), device=device)
        pool.reset([(0, 1, 71), (2, 3, 83)])

        raw = pool.observe_public()
        expected_schema = ChoiceSchemaKind.SET if expose_mulligan else ChoiceSchemaKind.OPTION
        assert (raw["choice_schema_kind"] == expected_schema).all()

        opening_completed = False
        for step in range(14):
            obs = PublicObsBatch.from_bridge_dict(raw, device=device)
            traces: list[SetActionTrace | None] = []
            actions, logp, value = service.select_batch_actions(
                obs, greedy=step % 2 == 0, pool=pool, action_trace=traces
            )
            assert torch.isfinite(logp).all()
            assert torch.isfinite(value).all() and value.abs().le(1).all()
            assert len(actions) == len(traces) == 2
            for slot, action in enumerate(actions):
                pool.validate_public_action(slot, action)
                if step == 0 and expose_mulligan:
                    assert action[0] == "set" and traces[slot] is not None

            if not opening_completed and raw["choice_schema_kind"][0] == ChoiceSchemaKind.OPTION:
                single = PublicObsBatch.from_bridge_dict(pool.observe_public_slots([0]), device=device)
                analysis = service.analyze_position(single, request_id="feat3-v136", card_id_lookup=card_ids)
                assert 0.0 <= analysis.public_winrate <= 1.0
                assert analysis.budget_profile == "neural-v3-fast"
                assert analysis.top_candidates
                opening_completed = True

            step_out = pool.step(actions)
            assert step_out["errors"] == [None, None]
            raw = pool.observe_public()

        assert opening_completed
