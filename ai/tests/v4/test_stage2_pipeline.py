"""Stage 2 生产级并发原语、向量化 V-trace、分块反传等价、热切缓存与断点续训/监考回归测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import PrivilegedCritic, V4Model, V4ModelConfig
from tcg_ai.v4.checkpoint import save_v4_inference_safetensors
from tcg_ai.v4.training import decision_vtrace
from tcg_ai.v4.training.shards import split_tactical_batch
from tcg_ai.v4.training.stage2_runner import (
    CompiledSnapshotCache,
    RolloutBatch,
    decision_vtrace_batch,
    pack_records_world_and_actions,
    run_chunked_rnad_update,
)


def test_rust_stage2_fold_forced_and_parallel_privileged(ext, pack_path, decks_dir):
    """验证 observe_privileged_for_slots 权限隔离、乱序槽位对齐与 step_resilient_and_fold_forced"""
    no_priv = ext.Feat4EnvPool(pack_path, decks_dir, 4, known_to_viewer=True, enable_privileged=False)
    priv = ext.Feat4EnvPool(pack_path, decks_dir, 8, known_to_viewer=True, enable_privileged=True)
    no_priv.reset_slots([(i, i, (i + 1) % len(no_priv.deck_ids), 5100 + i) for i in range(4)])
    priv.reset_slots([(i, i, (i + 1) % len(priv.deck_ids), 5100 + i) for i in range(8)])

    with pytest.raises(ValueError, match="disabled"):
        no_priv.observe_privileged_for_slots([0, 1], top_k=3)

    full = priv.observe_privileged(top_k=3)
    subset_slots = [6, 1, 4, 0, 7, 2, 5, 3]
    sub = priv.observe_privileged_for_slots(subset_slots, top_k=3)
    assert sub["slot_ids"].tolist() == subset_slots
    for idx, slot in enumerate(subset_slots):
        a0, a1 = int(sub["offsets"][idx]), int(sub["offsets"][idx + 1])
        b0, b1 = int(full["offsets"][slot]), int(full["offsets"][slot + 1])
        np.testing.assert_array_equal(sub["cards"][a0:a1], full["cards"][b0:b1])

    # 折叠强制步 + 单槽错误隔离：slot 2 注入非法动作，其余 7 槽正常推进且不崩溃。
    tac = priv.tactical_observe_and_decide(
        temperature=0.5, epsilon=0.05, legacy=False, use_slot_personas=True, max_teacher_paths=1
    )
    recs = split_tactical_batch(tac)
    actions = [
        (
            slot,
            [[0, 31, 0, 0]]
            if slot == 2
            else (rec.step_path if rec.step_path is not None else rec.path_symbols).tolist(),
        )
        for slot, rec in recs
    ]
    winners, errors, folded = priv.step_resilient_and_fold_forced(actions, max_forced=32)
    assert errors[2] is not None and winners[2] is None and folded[2] == 0
    assert all(errors[i] is None for i in range(8) if i != 2)


def test_decision_vtrace_batch_matches_scalar_1d():
    """验证 2D [T, B] 向量化双人零和 V-trace 与 1D 标量参考逐列一致"""
    torch.manual_seed(7)
    t_len, batch = 8, 5
    log_pi = torch.randn(t_len, batch)
    beh = log_pi + torch.randn(t_len, batch) * 0.4
    rewards = torch.zeros(t_len, batch)
    done = torch.zeros(t_len, batch, dtype=torch.bool)
    done[3, 1] = True
    rewards[3, 1] = 1.0
    done[7, 4] = True
    rewards[7, 4] = -1.0
    values = torch.randn(t_len, batch) * 0.5
    actors = torch.randint(0, 2, (t_len, batch))
    boot = torch.randn(batch) * 0.5
    boot_actors = torch.randint(0, 2, (batch,))

    vs_2d, adv_2d = decision_vtrace_batch(
        log_pi,
        beh,
        rewards,
        values,
        done,
        actors,
        bootstrap=boot,
        bootstrap_actors=boot_actors,
        gamma=0.99,
        rho_bar=1.0,
        c_bar=0.95,
    )
    for b in range(batch):
        b_signed = float(boot[b].item()) * (1.0 if boot_actors[b] == actors[-1, b] else -1.0)
        vs_1d, adv_1d = decision_vtrace(
            log_pi[:, b],
            beh[:, b],
            rewards[:, b],
            values[:, b],
            done[:, b],
            actors[:, b],
            bootstrap=b_signed,
            gamma=0.99,
            rho_bar=1.0,
            c_bar=0.95,
        )
        torch.testing.assert_close(vs_2d[:, b], vs_1d, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(adv_2d[:, b], adv_1d, rtol=1e-6, atol=1e-6)


def test_chunked_rnad_parity_and_critic_warmup_isolation(ext, pack_path, decks_dir):
    """验证分块反传与整批反传参数更新等价，以及 critic_warmup 期间公开网零参数漂移"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True, enable_privileged=True)
    pool.reset_slots([(0, 0, 1, 6100), (1, 2, 3, 6101)])
    steps_recs = []
    steps_priv = []
    actors = np.zeros((4, 2), dtype=np.int64)
    for t in range(4):
        tac = pool.tactical_observe_and_decide(
            temperature=0.6, epsilon=0.05, legacy=False, use_slot_personas=True, max_teacher_paths=1
        )
        recs = [rec for _, rec in split_tactical_batch(tac)]
        priv_raw = pool.observe_privileged_for_slots([0, 1], top_k=3)
        offs = priv_raw["offsets"]
        p_row = [priv_raw["cards"][int(offs[i]) : int(offs[i + 1])].copy() for i in range(2)]
        steps_recs.append(recs)
        steps_priv.append(p_row)
        actors[t] = [recs[0].actor, recs[1].actor]
        pool.step_resilient(
            [
                (0, (recs[0].step_path if recs[0].step_path is not None else recs[0].path_symbols).tolist()),
                (1, (recs[1].step_path if recs[1].step_path is not None else recs[1].path_symbols).tolist()),
            ]
        )

    rollout = RolloutBatch(
        steps=steps_recs,
        privileged=steps_priv,
        behavior_logp=np.full((4, 2), -1.2, dtype=np.float32),
        rewards=np.array([[0, 0], [0, 0], [0, 0], [1, -1]], dtype=np.float32),
        done=np.array([[0, 0], [0, 0], [0, 0], [1, 1]], dtype=np.bool_),
        actors=actors,
        policy_mask=np.ones((4, 2), dtype=np.bool_),
        valid_mask=np.ones((4, 2), dtype=np.bool_),
        next_records=[None, None],
        next_privileged=[None, None],
        next_actors=np.zeros(2, dtype=np.int64),
        next_valid=np.zeros(2, dtype=np.bool_),
    )

    table = load_aligned_card_features(
        pool.card_ids, struct_features=pool.card_struct_features(), fallback_emb_dim=1024
    )
    cfg = V4ModelConfig.tiny(card_id_dropout=0.0)
    torch.manual_seed(99)
    m_full = V4Model(cfg, table)
    c_full = PrivilegedCritic(cfg)
    r_full = deepcopy(m_full).requires_grad_(False).eval()

    m_chunk = deepcopy(m_full)
    c_chunk = deepcopy(c_full)
    r_chunk = deepcopy(r_full)

    opt_full = torch.optim.SGD([*m_full.parameters(), *c_full.parameters()], lr=1e-2)
    opt_chunk = torch.optim.SGD([*m_chunk.parameters(), *c_chunk.parameters()], lr=1e-2)

    out_full = run_chunked_rnad_update(
        m_full, r_full, c_full, opt_full, rollout, device=torch.device("cpu"), chunk_steps=4
    )
    out_chunk = run_chunked_rnad_update(
        m_chunk, r_chunk, c_chunk, opt_chunk, rollout, device=torch.device("cpu"), chunk_steps=2
    )
    assert out_chunk["loss_total"] == pytest.approx(out_full["loss_total"], abs=1e-5)
    for (k1, p1), (k2, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters(), strict=True):
        assert k1 == k2
        torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)

    # critic_warmup=True 期间公开策略网全部参数必须保持逐位不变，仅更新特权 Critic。
    pub_before = {k: p.detach().clone() for k, p in m_full.named_parameters()}
    priv_before = {k: p.detach().clone() for k, p in c_full.named_parameters()}
    run_chunked_rnad_update(
        m_full, r_full, c_full, opt_full, rollout, device=torch.device("cpu"), chunk_steps=2, critic_warmup=True
    )
    for k, p in m_full.named_parameters():
        assert torch.equal(p, pub_before[k]), f"public param {k} changed during critic_warmup"
    assert any(not torch.equal(p, priv_before[k]) for k, p in c_full.named_parameters())


@pytest.mark.parametrize(
    "device_name",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_compiled_snapshot_cache_hotswap_exact(ext, pack_path, decks_dir, tmp_path, device_name):
    """验证 A → B → C → A 驻留命中、LRU 淘汰和回载与独立前向逐元素一致"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True)
    pool.reset_slots([(0, 0, 1, 7777)])
    tac = pool.tactical_observe_and_decide(temperature=0.6, epsilon=0.0, legacy=False, use_slot_personas=False)
    rec = split_tactical_batch(tac)[0][1]
    device = torch.device(device_name)
    table = load_aligned_card_features(
        pool.card_ids, struct_features=pool.card_struct_features(), fallback_emb_dim=1024
    )
    cfg = V4ModelConfig.tiny()
    meta = {"card_ids_sha256": compute_card_ids_sha256(pool.card_ids), "embedding_sha256": "a" * 64}
    world, actions = pack_records_world_and_actions([rec], device=device, config=cfg)
    refs = {}
    paths = {}

    @torch.no_grad()
    def evaluate(model):
        encoded = model.encode(world)
        logits = model.decoder(encoded.h, encoded.valid, None, actions.targets)
        return encoded.h, encoded.v_pub_logit, logits

    for seed, key in enumerate("abcd", start=1):
        torch.manual_seed(seed)
        model = V4Model(cfg, table).eval()
        paths[key] = tmp_path / f"snap_{key}.safetensors"
        save_v4_inference_safetensors(paths[key], model, **meta)
        refs[key] = evaluate(model.to(device))

    cache = CompiledSnapshotCache(cfg, table, device, cpu_cache_size=4, gpu_cache_size=3)
    missing = tmp_path / "should_not_read.safetensors"

    def assert_snapshot(key, path):
        runner = cache.get_runner(key, path)
        assert not runner.training
        assert runner.decoder.verb_embedding is runner.encoder.tokens.verb_embedding
        for result, expected in zip(evaluate(runner), refs[key], strict=True):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        return runner

    runner_a = assert_snapshot("a", paths["a"])
    runner_b = assert_snapshot("b", paths["b"])
    runner_c = assert_snapshot("c", paths["c"])
    assert len({runner_a, runner_b, runner_c}) == 3
    assert assert_snapshot("a", missing) is runner_a
    assert assert_snapshot("d", paths["d"]) is runner_b  # A 刚命中，B 是最旧设备槽。
    assert assert_snapshot("a", missing) is runner_a
    assert assert_snapshot("b", missing) is runner_c  # B 已离开设备，仍可从主机回载。


def test_stage2_rnad_resume_and_1k_watcher_e2e(tmp_path, pack_path, decks_dir):
    """实包端到端联调 Stage 2 R-NaD（含 PFSP 联赛、Exploiter 重置、断点续训与双教师监考）"""
    scripts = Path(__file__).resolve().parents[2] / "scripts/v4"
    s2_dir = tmp_path / "stage2_rnad"

    def run(cmd: list[str]) -> None:
        subprocess.run([sys.executable, "-B", "-W", "error::UserWarning", *cmd], check=True, timeout=360)

    # 第一段：u0 -> u4，触发 critic_warmup、Exploiter 冻结入池与 u000002 / u000004 快照。
    run(
        [
            str(scripts / "train_v4_stage2_rnad.py"),
            "--out-dir",
            str(s2_dir),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--tier",
            "tiny",
            "--reset-priv-critic",
            "--critic-warmup-updates",
            "1",
            "--enable-league",
            "--exploiter-update-ratio",
            "0.5",
            "--exploiter-reset-interval",
            "1",
            "--num-envs",
            "4",
            "--unroll-steps",
            "4",
            "--learner-chunk-steps",
            "2",
            "--total-updates",
            "4",
            "--reg-update-interval",
            "2",
            "--snapshot-interval",
            "2",
            "--checkpoint-interval",
            "2",
            "--archive-checkpoint-interval",
            "4",
            "--entropy-coef",
            "3e-3",
            "--log-ratio-clip",
            "5.0",
            "--vtrace-value-clip",
            "1.5",
            "--adv-clip",
            "2.0",
            "--reg-sync-max-kl",
            "0.25",
            "--reg-sync-max-z-loss",
            "10.0",
            "--log-interval",
            "2",
            "--value-batch",
            "8",
            "--device",
            "cpu",
        ]
    )
    summary1 = json.loads((s2_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary1["total_updates"] == 4 and summary1["exploiter_generation"] >= 1
    assert (s2_dir / "latest.pt").is_file()
    assert (s2_dir / "checkpoints/ckpt_u000004.pt").is_file()
    assert (s2_dir / "snapshots/rnad_u000002.inference.safetensors").is_file()
    assert (s2_dir / "snapshots/rnad_u000004.inference.safetensors").is_file()
    m_rows = [
        json.loads(line) for line in (s2_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert all("log_ratio_clip_rate" in row for row in m_rows)

    # 第二段：从 latest.pt 续训至 u6。
    run(
        [
            str(scripts / "train_v4_stage2_rnad.py"),
            "--out-dir",
            str(s2_dir),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--tier",
            "tiny",
            "--resume",
            str(s2_dir / "latest.pt"),
            "--enable-league",
            "--exploiter-update-ratio",
            "0.5",
            "--exploiter-reset-interval",
            "1",
            "--num-envs",
            "4",
            "--unroll-steps",
            "4",
            "--learner-chunk-steps",
            "2",
            "--total-updates",
            "6",
            "--reg-update-interval",
            "2",
            "--snapshot-interval",
            "2",
            "--checkpoint-interval",
            "2",
            "--archive-checkpoint-interval",
            "4",
            "--entropy-coef",
            "3e-3",
            "--log-ratio-clip",
            "5.0",
            "--vtrace-value-clip",
            "1.5",
            "--adv-clip",
            "2.0",
            "--reg-sync-max-kl",
            "0.25",
            "--reg-sync-max-z-loss",
            "10.0",
            "--log-interval",
            "2",
            "--value-batch",
            "8",
            "--device",
            "cpu",
        ]
    )
    summary2 = json.loads((s2_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary2["total_updates"] == 6 and summary2["exploiter_generation"] >= summary1["exploiter_generation"]
    assert (s2_dir / "snapshots/rnad_u000006.inference.safetensors").is_file()

    # 监考脚本按 every=2 自动评测全部三个整步快照并写入 arena_every_1000.jsonl。
    run(
        [
            str(scripts / "watch_v4_arena_every_1000.py"),
            "--stage2-dir",
            str(s2_dir),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--tier",
            "tiny",
            "--every",
            "2",
            "--num-pairs",
            "1",
            "--num-envs",
            "2",
            "--device",
            "cpu",
            "--once",
        ]
    )
    rows = [
        json.loads(line)
        for line in (s2_dir / "evals/arena_every_1000.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["update"] for r in rows] == [2, 4, 6]
    assert all(r["errors"] == 0 for r in rows)

    # 第三段：验证从 .inference.safetensors 快照接力启动（零浪费历史步数 + 独立目录 + 护栏生效）。
    relay_dir = tmp_path / "stage2_relay"
    run(
        [
            str(scripts / "train_v4_stage2_rnad.py"),
            "--out-dir",
            str(relay_dir),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--tier",
            "tiny",
            "--init-checkpoint",
            str(s2_dir / "snapshots/rnad_u000004.inference.safetensors"),
            "--reset-priv-critic",
            "--critic-warmup-updates",
            "1",
            "--bc-kl-weight",
            "0.0",
            "--entropy-coef",
            "3e-3",
            "--num-envs",
            "2",
            "--unroll-steps",
            "4",
            "--learner-chunk-steps",
            "2",
            "--total-updates",
            "2",
            "--reg-update-interval",
            "1",
            "--snapshot-interval",
            "2",
            "--checkpoint-interval",
            "2",
            "--archive-checkpoint-interval",
            "2",
            "--log-interval",
            "1",
            "--value-batch",
            "4",
            "--device",
            "cpu",
        ]
    )
    assert (relay_dir / "snapshots/rnad_u000000.inference.safetensors").is_file()
    assert (relay_dir / "snapshots/rnad_u000002.inference.safetensors").is_file()
    assert (relay_dir / "checkpoints/ckpt_u000002.pt").is_file()
