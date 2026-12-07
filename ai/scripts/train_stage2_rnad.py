"""Stage 2 非对称特权 Critic + R-NaD + PFSP League 自博弈训练脚本（支持单卡与多卡 DDP）

支持从 Stage 1 BC 断点起步并自动执行前 5% 步 KL 退火断奶，随后滚动更新 R-NaD 正则锚点 `reg_net`；
通过 `torchrun --nproc_per_node=N` 在多张 GPU 上并行运行独立 Rayon 并发池并同步归约梯度；
通过单槽自动重置（`reset_slots`）保持并发池满载，支持时间步梯度检查点（`--use-checkpoint`）
以兼容本机 8 GB 显存调试与多卡 4090/A800 高批吞吐，定期落盘完整断点与纯净 `.safetensors` 推理权重。
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import _tcg_ai_bridge as bridge
import numpy as np
import torch
import torch.distributed as dist
from _common import (
    AI_ROOT,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    append_jsonl,
    build_set_decisions,
    cleanup_distributed,
    init_distributed,
    load_card_table,
    pack_set_traces,
    save_checkpoint,
    save_json,
)

from tcg_ai.contracts import ChoiceSchemaKind, ModelConfig, PrivilegedObsBatch, PublicObsBatch
from tcg_ai.inference.service import PublicInferenceService, SetActionTrace
from tcg_ai.training.league import LeagueSnapshot, PFSPLeague
from tcg_ai.training.rnad import RNaDConfig
from tcg_ai.training.runner import SetDecisions, TrainingBundle


def parse_args() -> argparse.Namespace:
    """解析 Stage 2 R-NaD 自博弈训练命令行参数"""
    parser = argparse.ArgumentParser(description="Stage 2 非对称 R-NaD + PFSP League 自博弈训练（支持多卡 DDP）")
    parser.add_argument("--out-dir", type=Path, required=True, help="断点、快照与指标输出目录")
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v2_tiny.yaml")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="可选 Stage 1 BC 初始断点（.pt）")
    parser.add_argument(
        "--reset-priv-critic",
        action="store_true",
        help="从 Stage 1 BC 起步时重置特权 Critic 权重，避免把离线分片过拟合带入在线自博弈",
    )
    parser.add_argument(
        "--critic-warmup-updates",
        type=int,
        default=40,
        help="重置特权 Critic 时仅更新价值与信念头、冻结策略梯度的预热步数",
    )
    parser.add_argument("--resume", type=Path, default=None, help="可选 Stage 2 续训断点（.pt）")
    parser.add_argument("--num-envs", type=int, default=36, help="每卡并发自博弈环境数")
    parser.add_argument("--unroll-steps", type=int, default=16, help="单次 R-NaD 更新轨迹切片长度 T")
    parser.add_argument("--total-updates", type=int, default=50, help="总梯度更新步数")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="AdamW 学习率")
    parser.add_argument("--rnad-eta", type=float, default=0.20, help="R-NaD 正则化强度 eta")
    parser.add_argument(
        "--policy-mode",
        type=str,
        default="vtrace_pg",
        choices=["vtrace_pg", "neurd"],
        help="策略损失形式：默认 vtrace_pg（R-NaD + 有界 V-trace 策略梯度），可选 neurd 消融",
    )
    parser.add_argument("--neurd-p-min", type=float, default=0.05, help="neurd 消融模式下逆行为概率权重的概率下限")
    parser.add_argument("--bc-kl-wean-frac", type=float, default=0.05, help="前 N% 步数将初始 BC KL 线性退火至 0")
    parser.add_argument("--reg-update-interval", type=int, default=20, help="滚动刷新 reg_net 正则锚点间隔")
    parser.add_argument("--snapshot-interval", type=int, default=25, help="保存联赛快照与断点间隔")
    parser.add_argument("--log-interval", type=int, default=10, help="控制台打印日志间隔步数")
    parser.add_argument("--temperature", type=float, default=1.0, help="自博弈采样温度")
    parser.add_argument("--use-checkpoint", action="store_true", help="开启时间步梯度检查点以压缩显存")
    parser.add_argument("--learner-chunk-steps", type=int, default=2, help="批量 Learner 每个梯度分块的时间步数")
    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 编译模型张量计算")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.learner_chunk_steps < 1:
        parser.error("--learner-chunk-steps must be at least 1")
    return args


def _gather_rank_state(local: dict[str, Any], rank: int, world_size: int) -> list[dict[str, Any]] | None:
    if world_size == 1:
        return [local]
    states = [{} for _ in range(world_size)] if rank == 0 else None
    dist.gather_object(local, states, dst=0)
    return states


def main() -> None:
    """运行 Stage 2 非对称 R-NaD 稳态自博弈训练并周期导出纯净权重"""
    args = parse_args()
    device, rank, _local_rank, world_size = init_distributed(args.device)
    is_main = rank == 0

    try:
        snap_dir = args.out_dir / "snapshots"
        if is_main:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            snap_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        torch.manual_seed(args.seed + rank * 1009)
        rng = random.Random(args.seed + rank * 100_003)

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
        has_bc_init = args.init_checkpoint is not None
        warmup_updates = args.critic_warmup_updates if args.reset_priv_critic else 0
        wean_end = int(args.total_updates * args.bc_kl_wean_frac) if has_bc_init else 0
        eta = args.rnad_eta
        policy_mode = args.policy_mode
        reg_update_interval = max(args.reg_update_interval, 1)
        neurd_p_min = args.neurd_p_min
        temperature = args.temperature
        rank_state: dict[str, Any] = {}
        next_seed = args.seed + rank * 10_000_000 + 100
        global_games = 0
        global_errors = 0
        global_caps = 0
        total_transitions = 0
        if args.resume is not None:
            ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
            bundle.policy_net.load_state_dict(ckpt["policy_net"])
            bundle.priv_critic.load_state_dict(ckpt["priv_critic"])
            bundle.priv_critic.use_public_prior = bool(ckpt.get("critic_public_prior", False))
            bundle.optimizer.load_state_dict(ckpt["optimizer"])
            reg_net.load_state_dict(ckpt.get("reg_net", ckpt["policy_net"]))
            start_update = int(ckpt.get("update", 0)) + 1
            has_bc_init = bool(ckpt.get("has_bc_init", has_bc_init))
            wean_end = int(ckpt.get("wean_end", wean_end))
            warmup_updates = int(ckpt.get("critic_warmup_updates", warmup_updates))
            eta = float(ckpt.get("rnad_eta", eta))
            policy_mode = str(ckpt.get("policy_mode", policy_mode))
            reg_update_interval = int(ckpt.get("reg_update_interval", reg_update_interval))
            neurd_p_min = float(ckpt.get("neurd_p_min", neurd_p_min))
            temperature = float(ckpt.get("temperature", temperature))
            global_games = int(ckpt.get("global_games", 0))
            global_errors = int(ckpt.get("global_errors", 0))
            global_caps = int(ckpt.get("global_caps", 0))
            total_transitions = int(ckpt.get("total_transitions", 0))
            rank_states = ckpt.get("ranks")
            if rank_states is not None:
                if len(rank_states) != world_size:
                    raise ValueError("续训卡数与断点内保存的逐 rank 状态不一致")
                rank_state = rank_states[rank]
                rng.setstate(rank_state["python_rng"])
                torch.set_rng_state(rank_state["torch_rng"])
                if device.type == "cuda" and rank_state.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(rank_state["cuda_rng"], device=device)
            elif is_main and "wean_end" not in ckpt:
                print("[Stage2 RNaD] 旧断点未记录调度与采集状态，调度参数沿用当前命令行", flush=True)
            next_seed = int(rank_state.get("next_seed", ckpt.get("next_seed", next_seed)))
            del ckpt
        elif args.init_checkpoint is not None:
            ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
            bundle.policy_net.load_state_dict(ckpt["policy_net"])
            if "priv_critic" in ckpt and not args.reset_priv_critic:
                bundle.priv_critic.load_state_dict(ckpt["priv_critic"])
                bundle.priv_critic.use_public_prior = bool(ckpt.get("critic_public_prior", False))
            reg_net.load_state_dict(bundle.policy_net.state_dict())
            del ckpt
        else:
            reg_net.load_state_dict(bundle.policy_net.state_dict())

        # 多卡启动时统一从 rank 0 广播参数与正则锚点
        bundle.broadcast_parameters(src=0)
        if world_size > 1:
            with torch.no_grad():
                for param in reg_net.parameters():
                    dist.broadcast(param.data, src=0)

        if args.compile:
            bundle.policy_net.enable_compile()
            bundle.priv_critic.enable_compile()
            reg_net.enable_compile()

        infer_svc = PublicInferenceService(bundle.policy_net, device=device)

        init_updates = []
        for slot_id in range(args.num_envs):
            da = rng.randrange(num_decks)
            db = rng.randrange(num_decks)
            init_updates.append((slot_id, da, db, next_seed, 0, 0))
            next_seed += 1
        pool.reset_slots(init_updates)

        metrics_path = args.out_dir / "metrics.jsonl"
        local_completed_games = int(rank_state.get("local_completed_games", global_games if rank == 0 else 0))
        local_error_games = int(rank_state.get("local_error_games", global_errors if rank == 0 else 0))
        local_cap_games = int(rank_state.get("local_cap_games", global_caps if rank == 0 else 0))
        wean_anchor = wean_end + warmup_updates

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_all = time.perf_counter()

        for upd in range(start_update, args.total_updates + 1):
            t_step = time.perf_counter()
            in_critic_warmup = upd <= warmup_updates
            if in_critic_warmup:
                cur_eta = eta
                phase_tag = "critic_warmup"
            elif has_bc_init and wean_end > 0 and upd <= wean_anchor:
                wean_step = upd - warmup_updates
                frac = 1.0 - max(wean_step - 1, 0) / max(wean_end, 1)
                cur_eta = eta * frac
                phase_tag = "wean_bc"
            else:
                if has_bc_init and upd == wean_anchor + 1:
                    reg_net.load_state_dict(bundle.policy_net.state_dict())
                elif upd > 1 and (upd - wean_anchor) % reg_update_interval == 0:
                    reg_net.load_state_dict(bundle.policy_net.state_dict())
                cur_eta = eta
                phase_tag = "rnad"

            traj_pub: list[PublicObsBatch] = []
            traj_priv: list[PrivilegedObsBatch] = []
            act_seq: list[torch.Tensor] = []
            logp_seq: list[torch.Tensor] = []
            rew_seq: list[torch.Tensor] = []
            done_seq: list[torch.Tensor] = []
            seat_seq: list[torch.Tensor] = []
            pmask_seq: list[torch.Tensor] = []
            loss_mask_seq: list[torch.Tensor] = []
            set_seq: list[SetDecisions | None] = []
            local_set_steps = 0

            bundle.policy_net.eval()
            for _t in range(args.unroll_steps):
                pub_raw = pool.observe_public()
                priv_raw = pool.observe_privileged()
                cur_pub = PublicObsBatch.from_bridge_dict(pub_raw, device=device)
                cur_priv = PrivilegedObsBatch.from_bridge_dict(priv_raw, device=device)
                acting_seat = pub_raw["acting_seat"]
                schema_arr = pub_raw["choice_schema_kind"]

                traces: list[SetActionTrace | None] = []
                acts, logps, _ = infer_svc.select_batch_actions(
                    cur_pub,
                    greedy=False,
                    temperature=temperature,
                    pool=pool,
                    action_trace=traces,
                )
                step_out = pool.step(acts)
                r0 = np.asarray(step_out["reward_seat_0"], dtype=np.float32)
                r1 = np.asarray(step_out["reward_seat_1"], dtype=np.float32)
                done_arr = np.asarray(step_out["done"], dtype=bool)
                errors = step_out["errors"]
                error_mask = np.fromiter((error is not None for error in errors), dtype=bool, count=args.num_envs)
                active_before = ~pub_raw["done"]
                loss_mask = active_before & ~error_mask
                local_error_games += int(error_mask.sum())
                completed = active_before & done_arr & ~error_mask
                local_completed_games += int(completed.sum())
                local_cap_games += int((completed & (r0 == 0.0) & (r1 == 0.0)).sum())
                valid_traces = [
                    trace if valid and schema == ChoiceSchemaKind.SET else None
                    for trace, valid, schema in zip(traces, loss_mask, schema_arr, strict=True)
                ]
                set_decisions = None
                if any(trace is not None for trace in valid_traces):
                    set_decisions = build_set_decisions(
                        pack_set_traces(valid_traces, width=0), np.arange(args.num_envs), device
                    )
                    if set_decisions is not None:
                        local_set_steps += set_decisions.rows.numel()
                set_seq.append(set_decisions)

                actor_rew = np.where(acting_seat == 0, r0, r1)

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
                pmask_seq.append(torch.as_tensor(schema_arr == ChoiceSchemaKind.OPTION, device=device))
                loss_mask_seq.append(torch.as_tensor(loss_mask, device=device))

                reset_queue = []
                for slot_id in range(args.num_envs):
                    if bool(done_arr[slot_id]):
                        da = rng.randrange(num_decks)
                        db = rng.randrange(num_decks)
                        reset_queue.append((slot_id, da, db, next_seed, 0, 0))
                        next_seed += 1
                if reset_queue:
                    pool.reset_slots(reset_queue)

            boot_pub = PublicObsBatch.from_bridge_dict(pool.observe_public(), device=device)
            boot_priv = PrivilegedObsBatch.from_bridge_dict(pool.observe_privileged(), device=device)

            rnad_cfg = RNaDConfig(
                eta=cur_eta,
                policy_mode=policy_mode,
                neurd_p_min=neurd_p_min,
                policy_coef=0.0 if in_critic_warmup else 1.0,
                entropy_coef=0.0 if in_critic_warmup else 0.01,
            )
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
                learner_chunk_steps=args.learner_chunk_steps,
                acting_seats=torch.stack(seat_seq, dim=0),
                bootstrap_pub=boot_pub,
                bootstrap_priv=boot_priv,
                policy_mask=torch.stack(pmask_seq, dim=0),
                loss_mask=torch.stack(loss_mask_seq, dim=0),
                set_decisions=set_seq,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()

            step_sec = time.perf_counter() - t_step
            batch_transitions = args.unroll_steps * args.num_envs * world_size
            total_transitions += batch_transitions

            # 跨卡归约完赛局数、异常局数与监控损失
            stats_t = torch.tensor(
                [
                    float(local_completed_games),
                    float(local_error_games),
                    float(loss_bd.total.item()),
                    float(loss_bd.policy.item()),
                    float(loss_bd.priv_value.item()),
                    float(loss_bd.pub_value.item()),
                    float(loss_bd.belief.item()),
                    float(loss_bd.entropy.item()),
                    float(loss_bd.pre_clip_grad_norm.item()),
                    float(loss_bd.kl_to_reg.item()),
                    float(loss_bd.neurd_gate_rate.item()),
                    float(loss_bd.vtrace_clip_rate.item()),
                    float(local_set_steps),
                    float(local_cap_games),
                ],
                dtype=torch.float64,
                device=device,
            )
            if world_size > 1:
                dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            global_games = int(round(stats_t[0].item()))
            global_errors = int(round(stats_t[1].item()))
            global_caps = int(round(stats_t[13].item()))
            inv_w = 1.0 / world_size
            peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0

            save_snapshot = upd % max(args.snapshot_interval, 1) == 0 or upd == args.total_updates
            rank_states = None
            if save_snapshot:
                bundle.assert_rank_consistency(reg_net)
                rank_states = _gather_rank_state(
                    {
                        "next_seed": next_seed,
                        "local_completed_games": local_completed_games,
                        "local_error_games": local_error_games,
                        "local_cap_games": local_cap_games,
                        "python_rng": rng.getstate(),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    },
                    rank,
                    world_size,
                )

            if is_main:
                row = {
                    "update": upd,
                    "world_size": world_size,
                    "phase": phase_tag,
                    "eta": round(cur_eta, 4),
                    "loss_total": round(float(stats_t[2].item() * inv_w), 4),
                    "loss_policy": round(float(stats_t[3].item() * inv_w), 4),
                    "loss_v_priv": round(float(stats_t[4].item() * inv_w), 4),
                    "loss_v_pub": round(float(stats_t[5].item() * inv_w), 4),
                    "loss_belief": round(float(stats_t[6].item() * inv_w), 4),
                    "entropy": round(float(stats_t[7].item() * inv_w), 4),
                    "pre_clip_grad_norm": float(stats_t[8].item() * inv_w),
                    "kl_to_reg": float(stats_t[9].item() * inv_w),
                    "neurd_gate_rate": float(stats_t[10].item() * inv_w),
                    "vtrace_clip_rate": float(stats_t[11].item() * inv_w),
                    "set_steps": int(round(stats_t[12].item())),
                    "completed_games": global_games,
                    "error_games": global_errors,
                    "cap_games": global_caps,
                    "samples_per_sec": round(batch_transitions / max(step_sec, 1e-6), 1),
                    "peak_vram_gb": round(peak_vram, 2),
                }
                append_jsonl(metrics_path, row)

                if upd == start_update or upd % max(1, args.log_interval) == 0 or upd == args.total_updates:
                    print(
                        f"[Stage2 RNaD][upd {upd}/{args.total_updates}][gpus={world_size}][{phase_tag}] "
                        f"loss={row['loss_total']:.4f} ent={row['entropy']:.3f} eta={row['eta']:.3f} "
                        f"games={global_games} ({row['samples_per_sec']:.1f} samp/s, VRAM={peak_vram:.2f}GB)",
                        flush=True,
                    )

                if save_snapshot:
                    snap_name = f"rnad_u{upd:06d}"
                    infer_path = snap_dir / f"{snap_name}.inference.safetensors"
                    bundle.export_inference_weights(infer_path)
                    league.register(LeagueSnapshot(snap_name, "main", upd, str(infer_path)))
                    save_checkpoint(
                        args.out_dir / "latest.pt",
                        {
                            "update": upd,
                            "policy_net": bundle.policy_net.state_dict(),
                            "priv_critic": bundle.priv_critic.state_dict(),
                            "critic_public_prior": bundle.priv_critic.use_public_prior,
                            "reg_net": reg_net.state_dict(),
                            "optimizer": bundle.optimizer.state_dict(),
                            "model_config": str(args.model_config),
                            "stage": "stage2_rnad",
                            "has_bc_init": has_bc_init,
                            "wean_end": wean_end,
                            "critic_warmup_updates": warmup_updates,
                            "rnad_eta": eta,
                            "policy_mode": policy_mode,
                            "reg_update_interval": reg_update_interval,
                            "neurd_p_min": neurd_p_min,
                            "temperature": temperature,
                            "next_seed": next_seed,
                            "local_completed_games": local_completed_games,
                            "local_error_games": local_error_games,
                            "global_games": global_games,
                            "global_errors": global_errors,
                            "global_caps": global_caps,
                            "total_transitions": total_transitions,
                            "ranks": rank_states,
                        },
                    )

        if world_size > 1:
            dist.barrier()

        if is_main:
            final_infer = bundle.export_inference_weights(args.out_dir / "stage2_rnad.inference.safetensors")
            summary = {
                "world_size": world_size,
                "total_updates": args.total_updates,
                "total_transitions": total_transitions,
                "completed_games": global_games,
                "error_games": global_errors,
                "cap_games": global_caps,
                "elapsed_seconds": round(time.perf_counter() - t_all, 2),
                "peak_vram_gb": round(
                    (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0,
                    2,
                ),
                "league_snapshots": len(league.snapshots),
                "inference_weights": final_infer,
            }
            save_json(args.out_dir / "summary.json", summary)
            print(
                f"[Stage2 RNaD] 完成 -> gpus={world_size} games={global_games} infer={Path(final_infer['path']).name}",
                flush=True,
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
