"""隐藏信息零泄露双门禁测试（AST 静态导入门禁 + Rust 暗区置换逐字节一致门禁）"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.contracts import HIDDEN_BACK_CARD_ID, PAD_CARD_ID, ModelConfig, PublicObsBatch
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.model.network import TcgPolicyValueNet

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_ROOT = Path(__file__).resolve().parents[1] / "tcg_ai"
DECKS_DIR = REPO_ROOT / "decks" / "reference" / "tournament"


def _find_pack() -> Path:
    rel = Path("packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak")
    if explicit := os.environ.get("TCG_PACK_PATH"):
        return Path(explicit)
    if data_dir := os.environ.get("TCG_DATA_DIR"):
        return Path(data_dir) / rel
    for base in (REPO_ROOT / "assets", REPO_ROOT.parent / "tcg_database_v2"):
        candidate = base / rel
        if candidate.exists():
            return candidate
    return REPO_ROOT / "assets" / rel


PACK_PATH = _find_pack()


def test_inference_and_eval_never_import_privileged_module() -> None:
    """在推理、搜索、评测、公开模型与 ExIt 采集路径检查特权模块导入"""
    checked_dirs = [AI_ROOT / "inference", AI_ROOT / "eval", AI_ROOT / "search"]
    scripts = AI_ROOT.parent / "scripts"
    checked_files = [
        AI_ROOT / "contracts.py",
        AI_ROOT / "embeddings.py",
        AI_ROOT / "model" / "__init__.py",
        AI_ROOT / "model" / "network.py",
        scripts / "eval_arena.py",
        scripts / "collect_stage3_exit.py",
    ]
    for directory in checked_dirs:
        checked_files.extend(sorted(directory.rglob("*.py")))

    violations: list[str] = []
    for path in checked_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "privileged" in alias.name:
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "privileged" in mod or any("privileged" in a.name for a in node.names):
                    violations.append(f"{path.name}: from {mod} import ...")

    assert not violations, f"发现推理/评测路径违规导入特权模块：{violations}"


def test_env_pool_blocks_privileged_observation_in_inference_mode() -> None:
    """推理模式（`enable_privileged=False`）下 Rust 桥必须硬拒绝特权观测请求"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists():
        pytest.skip("缺少 v136 赛事验证包或赛事牌表目录")

    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 2, enable_privileged=False)
    pool.reset([(0, 1, 7), (2, 3, 9)])
    with pytest.raises(RuntimeError, match="privileged"):
        pool.observe_privileged()

    raw_pub = pool.observe_public()
    obs = PublicObsBatch.from_bridge_dict(raw_pub, device=torch.device("cpu"))
    cfg = ModelConfig(name="v3-tiny")
    table = load_aligned_card_features(pool.card_ids(), struct_features=pool.card_struct_features())
    net = TcgPolicyValueNet(cfg, table).eval()
    with torch.no_grad():
        out1 = net(obs)
        out2 = net(obs)
    assert torch.equal(out1.option_logits, out2.option_logits)
    assert torch.equal(out1.public_value, out2.public_value)
    assert torch.equal(out1.belief_logits, out2.belief_logits)


def test_hide_history_redacts_the_opponent_card_identity() -> None:
    """按固定赛程实作暗置，验证换席后的 Python 公开张量不含暗牌真实 ID"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists():
        pytest.skip("缺少本地赛事验证包或赛事牌表目录")

    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 1, enable_privileged=False)
    personas = (REPO_ROOT / "ai/configs/stage1_personas.yaml").read_text(encoding="utf-8")
    persona = pool.load_personas_yaml(personas).index("ability_hidden")
    decks = pool.deck_ids()
    pool.reset_slots([(0, decks.index("manila-07"), decks.index("budapest-09"), 20261210, persona, persona)])

    hide_kind = 0x207
    hidden = None
    for _ in range(64):
        obs = pool.observe_public()
        actor = int(obs["acting_seat"][0])
        if hidden is not None and hidden[0] != actor:
            _, card_id = hidden
            history_kinds = obs["history_action_kind"][0]
            opponent_hide = (history_kinds == hide_kind) & (obs["history_feat"][0, :, 0] == 0)
            opponent_hide &= obs["history_mask"][0]
            assert opponent_hide.any()
            assert (obs["history_card_id"][0, opponent_hide] == PAD_CARD_ID).all()
            assert HIDDEN_BACK_CARD_ID in obs["entity_card_id"][0]
            assert card_id not in obs["entity_card_id"][0]
            return

        actions = pool.select_tactical_actions(temperature=0.4, epsilon=0.15)
        if hidden is None and int(obs["choice_schema_kind"][0]) == 0:
            kinds = obs["cand_action_kind"][0]
            card_ids = obs["cand_card_id"][0]
            choices = np.flatnonzero(obs["cand_mask"][0] & (kinds == hide_kind) & (card_ids > HIDDEN_BACK_CARD_ID))
            if choices.size:
                option = int(choices[0])
                hidden = actor, int(card_ids[option])
                actions = [("option", option)]

        result = pool.step(actions)
        assert result["errors"][0] is None, result["errors"]

    pytest.fail("固定对局未走到暗置后的对手观测")
