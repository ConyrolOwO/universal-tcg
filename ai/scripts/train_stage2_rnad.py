"""Stage 2 非对称特权 Critic + R-NaD + PFSP League 自博弈训练脚本

支持从 Stage 1 BC 断点起步并自动执行前 5% 步 KL 退火断奶，随后滚动更新 R-NaD 正则锚点 `reg_net`；
通过单槽自动重置（`reset_slots`）保持 Rayon 并发池满载，支持时间步梯度检查点（`--use-checkpoint`）
以兼容本机 8 GB 显存调试与云端大显存高批吞吐，定期落盘完整断点与纯净 `.safetensors` 推理权重。
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import _tcg_ai_bridge as bridge
import numpy as np
import torch
from _common import (
    AI_ROOT,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    append_jsonl,
    load_card_table,
    resolve_device,
    save_json,
)

from tcg_ai.contracts import ModelConfig, PrivilegedObsBatch, PublicObsBatch
from tcg_ai.inference.service import PublicInferenceService
from tcg_ai.training.league import LeagueSnapshot, PFSPLeague
from tcg_ai.training.rnad import RNaDConfig
from tcg_ai.training.runner import TrainingBundle


def parse_args() -> argparse.Namespace:
    """解析 Stage 2 R-NaD 自博弈训练命令行参数"""
    parser = argparse.ArgumentParser(description="Stage 2 非对称 R-NaD + PFSP League 自博弈训练")
    parser.add_argument("--out-dir", type=Path, required=True, help="断点、快照与指标输出目录")
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v2_tiny.yaml")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="可选 Stage 1 BC 初始断点（.pt）")
    parser.add_argument("--resume", type=Path, default=None, help="可选 Stage 2 续训断点（.pt）")
    parser.add_argument("--num-envs", type=int, default=36, help="并发自博弈环境数")
    parser.add_argument("--unroll-steps", type=int, default=16, help="单次 R-NaD 更新轨迹切片长度 T")
    parser.add_argument("--total-updates", type=int, default=50, help="总梯度更新步数")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="AdamW 学习率")
    parser.add_argument("--rnad-eta", type=float, default=0.20, help="R-NaD 正则化强度 eta")
    parser.add_argument("--bc-kl-wean-frac", type=float, default=0.05, help="前 N% 步数将初始 BC KL 线性退火至 0")
    parser.add_argument("--reg-update-interval", type=int, default=20, help="滚动刷新 reg_net 正则锚点间隔")
    parser.add_argument("--snapshot-interval", type=int, default=25, help="保存联赛快照与断点间隔")
    parser.add_argument("--temperature", type=float, default=1.0, help="自博弈采样温度")
    parser.add_argument("--use-checkpoint", action="store_true", help="开启时间步梯度检查点以压缩显存")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=20261206)
    return parser.parse_args()


def main() -> None:
    """运行 Stage 2 非对称 R-NaD 稳态自博弈训练并周期导出纯净权重"""
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = args.out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = resolve_device(args.device)

    pool = bridge.RiftboundEnvPool(
        str(args.pack_path),
        str(args.decks_dir),
        args.num_envs,
        enable_privileged=True,
        fold_forced_single=True,
        record_trace=False,
    )
    deck_ids = pool.deck_ids()
    num_decks = len(deck_ids)
    card_table = load_card_table(pool.card_ids(), args.emb_path)

    cfg = ModelConfig.from_yaml(args.model_config)
    bundle = TrainingBundle(cfg, card_table, device=device, lr=args.lr)
    reg_net = bundle.policy_net.__class__(cfg, card_table).to(device)
    league = PFSPLeague()

    start_update = 1
    has_bc_init = False
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        bundle.policy_net.load_state_dict(ckpt["policy_net"])
        bundle.priv_critic.load_state_dict(ckpt["priv_critic"])
        bundle.optimizer.load_state_dict(ckpt["optimizer"])
        reg_net.load_state_dict(ckpt.get("reg_net", ckpt["policy_net"]))
        start_update = int(ckpt.get("update", 0)) + 1
    elif args.init_checkpoint is not None:
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
        bundle.policy_net.load_state_dict(ckpt["policy_net"])
        if "priv_critic" in ckpt:
            bundle.priv_critic.load_state_dict(ckpt["priv_critic"])
        reg_net.load_state_dict(bundle.policy_net.state_dict())
        has_bc_init = True
    else:
        reg_net.load_state_dict(bundle.policy_net.state_dict())

    infer_svc = PublicInferenceService(bundle.policy_net, device=device)

    next_seed = args.seed + 100
    init_updates = []
    for slot_id in range(args.num_envs):
        da = rng.randrange(num_decks)
        db = rng.randrange(num_decks)
        init_updates.append((slot_id, da, db, next_seed, 0, 0))
        next_seed += 1
    pool.reset_slots(init_updates)

    wean_end = int(args.total_updates * args.bc_kl_wean_frac) if has_bc_init else 0
    metrics_path = args.out_dir / "metrics.jsonl"
    completed_games = 0
    error_games = 0
    total_transitions = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()

    for upd in range(start_update, args.total_updates + 1):
        t_step = time.perf_counter()
        # 计算当前 R-NaD eta（前 5% 步数对初始 BC 锚点线性退火断奶，之后按滚动自身策略正则）
        if has_bc_init and wean_end > 0 and upd <= wean_end:
            frac = 1.0 - (upd - 1) / max(wean_end, 1)
            cur_eta = args.rnad_eta * frac
            phase_tag = "wean_bc"
        else:
            if has_bc_init and upd == wean_end + 1:
                reg_net.load_state_dict(bundle.policy_net.state_dict())
            elif upd > 1 and (upd - wean_end) % max(args.reg_update_interval, 1) == 0:
                reg_net.load_state_dict(bundle.policy_net.state_dict())
            cur_eta = args.rnad_eta
            phase_tag = "rnad"

        traj_pub: list[PublicObsBatch] = []
        traj_priv: list[PrivilegedObsBatch] = []
        act_seq: list[torch.Tensor] = []
        logp_seq: list[torch.Tensor] = []
        rew_seq: list[torch.Tensor] = []
        done_seq: list[torch.Tensor] = []
        seat_seq: list[torch.Tensor] = []
        pmask_seq: list[torch.Tensor] = []

        bundle.policy_net.eval()
        for _t in range(args.unroll_steps):
            pub_raw = pool.observe_public()
            priv_raw = pool.observe_privileged()
            cur_pub = PublicObsBatch.from_bridge_dict(pub_raw, device=device)
            cur_priv = PrivilegedObsBatch.from_bridge_dict(priv_raw, device=device)
            acting_seat = pub_raw["acting_seat"]
            schema_arr = pub_raw["choice_schema_kind"]

            acts, logps, _ = infer_svc.select_batch_actions(
                cur_pub,
                greedy=False,
                temperature=args.temperature,
            )
            step_out = pool.step(acts)
            r0 = np.asarray(step_out["reward_seat_0"], dtype=np.float32)
            r1 = np.asarray(step_out["reward_seat_1"], dtype=np.float32)
            done_arr = np.asarray(step_out["done"], dtype=bool)
            errors = step_out["errors"]

            # 对齐行动席位视角奖励（双人零和）
            actor_rew = np.where(acting_seat == 0, r0, r1)
            for slot_id in range(args.num_envs):
                if errors[slot_id] is not None:
                    actor_rew[slot_id] = 0.0
                    error_games += 1
                elif bool(done_arr[slot_id]):
                    completed_games += 1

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
            rew_t = torch.as_tensor(actor_rew, dtype=torch.float32, device=device)
            rew_seq.append(rew_t)
            done_seq.append(torch.as_tensor(done_arr, dtype=torch.bool, device=device))
            seat_seq.append(torch.as_tensor(acting_seat, dtype=torch.long, device=device))
            pmask_seq.append(torch.as_tensor(schema_arr == 0, dtype=torch.bool, device=device))

            # 对已终局槽位即时单槽重置，保持满并发无空转
            reset_queue = []
            for slot_id in range(args.num_envs):
                if bool(done_arr[slot_id]):
                    da = rng.randrange(num_decks)
                    db = rng.randrange(num_decks)
                    reset_queue.append((slot_id, da, db, next_seed, 0, 0))
                    next_seed += 1
            if reset_queue:
                pool.reset_slots(reset_queue)

        # 读取切片末尾下一帧 s_T 供 V-trace 自举（避免未终局截断步被错误拉向 0）
        boot_pub = PublicObsBatch.from_bridge_dict(pool.observe_public(), device=device)
        boot_priv = PrivilegedObsBatch.from_bridge_dict(pool.observe_privileged(), device=device)

        rnad_cfg = RNaDConfig(eta=cur_eta)
        loss_bd = bundle.stage2_rnad_step(
            traj_pub=traj_pub,
            traj_priv=traj_priv,
            actions=torch.stack(act_seq, dim=0),
            behavior_logp=torch.stack(logp_seq, dim=0),
            raw_rewards=torch.stack(rew_seq, dim=0),
            dones=torch.stack(done_seq, dim=0),
            terminal_outcomes=None,
            reg_net=reg_net,
            rnad_cfg=rnad_cfg,
            use_amp=True,
            use_checkpoint=args.use_checkpoint,
            acting_seats=torch.stack(seat_seq, dim=0),
            bootstrap_pub=boot_pub,
            bootstrap_priv=boot_priv,
            policy_mask=torch.stack(pmask_seq, dim=0),
        )
        if device.type == "cuda":
            torch.cuda.synchronize()

        step_sec = time.perf_counter() - t_step
        batch_transitions = args.unroll_steps * args.num_envs
        total_transitions += batch_transitions
        peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0

        row = {
            "update": upd,
            "phase": phase_tag,
            "eta": round(cur_eta, 4),
            "loss_total": round(float(loss_bd.total.item()), 4),
            "loss_policy": round(float(loss_bd.policy.item()), 4),
            "loss_v_priv": round(float(loss_bd.priv_value.item()), 4),
            "loss_v_pub": round(float(loss_bd.pub_value.item()), 4),
            "loss_belief": round(float(loss_bd.belief.item()), 4),
            "entropy": round(float(loss_bd.entropy.item()), 4),
            "completed_games": completed_games,
            "error_games": error_games,
            "samples_per_sec": round(batch_transitions / max(step_sec, 1e-6), 1),
            "peak_vram_gb": round(peak_vram, 2),
        }
        append_jsonl(metrics_path, row)

        if upd == start_update or upd % max(1, min(10, args.snapshot_interval)) == 0 or upd == args.total_updates:
            print(
                f"[Stage2 RNaD][upd {upd}/{args.total_updates}][{phase_tag}] "
                f"loss={row['loss_total']:.4f} ent={row['entropy']:.3f} eta={row['eta']:.3f} "
                f"games={completed_games} ({row['samples_per_sec']:.1f} samp/s, VRAM={peak_vram:.2f}GB)"
            )

        if upd % max(args.snapshot_interval, 1) == 0 or upd == args.total_updates:
            snap_name = f"rnad_u{upd:06d}"
            infer_path = snap_dir / f"{snap_name}.inference.safetensors"
            bundle.export_inference_weights(infer_path)
            league.register(LeagueSnapshot(snap_name, "main", upd, str(infer_path)))
            torch.save(
                {
                    "update": upd,
                    "policy_net": bundle.policy_net.state_dict(),
                    "priv_critic": bundle.priv_critic.state_dict(),
                    "reg_net": reg_net.state_dict(),
                    "optimizer": bundle.optimizer.state_dict(),
                    "model_config": str(args.model_config),
                    "stage": "stage2_rnad",
                },
                args.out_dir / "latest.pt",
            )

    final_infer = bundle.export_inference_weights(args.out_dir / "stage2_rnad.inference.safetensors")
    summary = {
        "total_updates": args.total_updates,
        "total_transitions": total_transitions,
        "completed_games": completed_games,
        "error_games": error_games,
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "peak_vram_gb": round(
            (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0,
            2,
        ),
        "league_snapshots": len(league.snapshots),
        "inference_weights": final_infer,
    }
    save_json(args.out_dir / "summary.json", summary)
    print(f"[Stage2 RNaD] 完成 -> games={completed_games} infer={Path(final_infer['path']).name}")


if __name__ == "__main__":
    main()
