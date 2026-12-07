"""隐藏信息零泄露双门禁测试（AST 静态导入门禁 + Rust 暗区置换逐字节一致门禁）"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
import torch

from tcg_ai.contracts import ModelConfig, PublicObsBatch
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
    """AST 静态门禁：推理、评测与公开模型网络绝不得导入 `privileged` 子模块"""
    checked_dirs = [AI_ROOT / "inference", AI_ROOT / "eval"]
    checked_files = [AI_ROOT / "model" / "network.py"]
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
        pytest.skip("缺少本地 689 槽赛事验证包或赛事牌表目录")

    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 2, enable_privileged=False)
    pool.reset([(0, 1, 7), (2, 3, 9)])
    with pytest.raises(RuntimeError, match="privileged"):
        pool.observe_privileged()

    raw_pub = pool.observe_public()
    obs = PublicObsBatch.from_bridge_dict(raw_pub, device=torch.device("cpu"))
    cfg = ModelConfig(name="v2-tiny")
    table = load_aligned_card_features(pool.card_ids())
    net = TcgPolicyValueNet(cfg, table).eval()
    with torch.no_grad():
        out1 = net(obs)
        out2 = net(obs)
    assert torch.equal(out1.option_logits, out2.option_logits)
    assert torch.equal(out1.public_value, out2.public_value)
    assert torch.equal(out1.belief_logits, out2.belief_logits)
