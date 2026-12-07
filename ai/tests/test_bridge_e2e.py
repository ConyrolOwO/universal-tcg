"""Rust `_tcg_ai_bridge` + 689 槽赛事包 + 真实 `.safetensors` + PyTorch CUDA 端到端冒烟"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import pytest
import torch

from tcg_ai.contracts import ModelConfig, PrivilegedObsBatch, PublicObsBatch
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.eval.arena import build_mirror_schedule, wilson_lower_bound
from tcg_ai.inference.service import PublicInferenceService
from tcg_ai.training.league import LeagueSnapshot, PFSPLeague
from tcg_ai.training.rnad import RNaDConfig
from tcg_ai.training.runner import TrainingBundle

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_DIR = Path(__file__).resolve().parents[1]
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
    "embeddings/"
    "riftbound_95638c1a5025103f7a1cbf5510bcb6b4253d933c0ae87973fc9dc02afb23afba_"
    "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f.safetensors",
)


def test_bridge_e2e_bc_rnad_analysis_and_export(tmp_path: Path) -> None:
    """跑通真实 689 槽验证包：并行采样 -> Stage 1 BC -> Stage 2 R-NaD -> 纯净权重导出 -> Stockfish 分析"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists():
        pytest.skip("缺少本地 689 槽赛事验证包或赛事牌表目录")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_envs = 8
    pool = bridge.RiftboundEnvPool(
        str(PACK_PATH),
        str(DECKS_DIR),
        num_envs,
        enable_privileged=True,
        fold_forced_single=True,
        record_trace=True,
    )
    assert len(pool.deck_ids()) == 36
    assert len(pool.card_ids()) > 600

    # 加载全局 Stage 1 风格人格配置并验证 Rust 解析
    personas_yaml = (AI_DIR / "configs" / "stage1_personas.yaml").read_text(encoding="utf-8")
    persona_names = pool.load_personas_yaml(personas_yaml)
    assert len(persona_names) == 4
    pool.set_slot_personas([(i % 4, (i + 1) % 4) for i in range(num_envs)])

    # 对齐真实外置 .safetensors 向量（要求 100% 全量命中）
    card_table = load_aligned_card_features(pool.card_ids(), safetensors_path=EMB_PATH if EMB_PATH.exists() else None)
    if EMB_PATH.exists():
        assert card_table.matched_count == card_table.total_cards == 1106
    cfg = ModelConfig.from_yaml(AI_DIR / "configs" / "model_v2_tiny.yaml")
    bundle = TrainingBundle(cfg, card_table, device=device, lr=3e-4)

    # 重置 8 场并发赛事对局
    matchups = [(i, (i + 1) % 36, 1000 + i) for i in range(num_envs)]
    pool.reset(matchups)

    # 1. Stage 1 BC 冒烟（用 Rust 战术教师给出目标动作）
    pub = PublicObsBatch.from_bridge_dict(pool.observe_public(), device=device)
    priv = PrivilegedObsBatch.from_bridge_dict(pool.observe_privileged(), device=device)
    tactical_acts = pool.select_tactical_actions()
    teacher_idx = torch.tensor(
        [int(payload) if kind == "option" else 0 for kind, payload in tactical_acts],
        dtype=torch.long,
        device=device,
    )
    outcomes = torch.ones((num_envs,), dtype=torch.float32, device=device)
    bc_loss = bundle.stage1_bc_step(pub, priv, teacher_idx, outcomes)
    assert torch.isfinite(bc_loss.total)

    # 2. Stage 2 R-NaD 短轨迹（T=4）采样与更新冒烟
    reg_net = bundle.policy_net.__class__(cfg, card_table).to(device)
    reg_net.load_state_dict(bundle.policy_net.state_dict())
    infer_svc = PublicInferenceService(bundle.policy_net, device=device)

    traj_pub, traj_priv = [], []
    act_seq, logp_seq, rew_seq, done_seq = [], [], [], []
    t0 = time.perf_counter()
    for _ in range(4):
        cur_pub = PublicObsBatch.from_bridge_dict(pool.observe_public(), device=device)
        cur_priv = PrivilegedObsBatch.from_bridge_dict(pool.observe_privileged(), device=device)
        acts, logps, _ = infer_svc.select_batch_actions(cur_pub, greedy=False)
        step_out = pool.step(acts)
        traj_pub.append(cur_pub)
        traj_priv.append(cur_priv)
        act_seq.append(
            torch.tensor(
                [int(payload) if kind == "option" else 0 for kind, payload in acts],
                dtype=torch.long,
                device=device,
            )
        )
        logp_seq.append(logps.detach())
        rew_seq.append(torch.as_tensor(step_out["reward_seat_0"], dtype=torch.float32, device=device))
        done_seq.append(torch.as_tensor(step_out["done"], dtype=torch.bool, device=device))
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0

    rnad_loss = bundle.stage2_rnad_step(
        traj_pub=traj_pub,
        traj_priv=traj_priv,
        actions=torch.stack(act_seq, dim=0),
        behavior_logp=torch.stack(logp_seq, dim=0),
        raw_rewards=torch.stack(rew_seq, dim=0),
        dones=torch.stack(done_seq, dim=0),
        terminal_outcomes=torch.zeros((4, num_envs), dtype=torch.float32, device=device),
        reg_net=reg_net,
        rnad_cfg=RNaDConfig(),
    )
    assert torch.isfinite(rnad_loss.total)

    # 3. 剥离特权头导出纯净推理权重
    export_path = tmp_path / "v2_tiny.inference.safetensors"
    meta = bundle.export_inference_weights(export_path)
    assert export_path.exists()
    assert meta["param_count"] > 1_000_000

    # 4. Stockfish 风格复盘分析协议与 Rust MCTS 投票接口验证
    single_pub = PublicObsBatch.from_bridge_dict(
        {k: v[:1] for k, v in pool.observe_public().items()},
        device=device,
    )
    analysis = infer_svc.analyze_position(single_pub, request_id="smoke-req-1", card_id_lookup=pool.card_ids())
    assert 0.0 <= analysis.public_winrate <= 1.0
    assert len(analysis.top_candidates) >= 1

    vote = bridge.mcts_aggregate_votes(
        [0.0, 0.0],
        [[0.55, 0.90], [0.55, 0.90], [0.55, 0.22], [0.55, 0.22]],
        [[8, 8]] * 4,
        0.15,
    )
    assert vote["best_action"] == 0

    # 5. PFSP League 与 400 局固定镜像赛程验证
    league = PFSPLeague()
    league.register(LeagueSnapshot("m1", "main", 10000, "m1.safetensors"))
    league.record_result("m1", main_won=False)
    assert league.sample_opponent(random.Random(42)) in ("self", "m1")

    sched = build_mirror_schedule(num_decks=36, num_pairs=200)
    assert len(sched) == 400
    assert wilson_lower_bound(44, 72, z=1.645) > 0.50
