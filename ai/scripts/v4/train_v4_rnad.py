"""用完整自博弈对局、冻结历史对手和分层公开价值样本训练 V4。"""

import random
import sys
from collections import deque
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4 import FEAT4_COLUMNS, PrivilegedCritic, adapt_batch, enumerate_actions
from tcg_ai.v4.checkpoint import load_v4_inference_safetensors, save_v4_inference_safetensors
from tcg_ai.v4.training import (
    ChainDiagnostics,
    ValueReservoir,
    compute_v4_rnad_loss,
    critical_frames,
    sample_chain_action,
)
from tcg_ai.v4.training.runtime import build_model, parser, report, setup
from tcg_ai.v4.training.trajectory import Decision, merge_observations, private_inputs, replay


def _freeze(model):
    return deepcopy(model).requires_grad_(False).eval()


@torch.no_grad()
def _play(pool, model, opponent, game, args, diagnostics):
    n = len(pool.deck_ids)
    pool.reset([(game % n, (game + 1) % n, args.seed + game)])
    records = []
    for _ in range(4096):
        obs = pool.observe()
        actor = int(obs["frames"][0, 0])
        learner = opponent is None or actor == (game // 2) % 2
        policy = model if learner else opponent
        paths, offsets, masks = enumerate_actions(pool, obs)
        world = policy(adapt_batch(obs, device=args.device))
        scores = policy.decoder.score_sequences(world, paths, offsets, masks)
        candidates = [paths["symbols"][a:b].tolist() for a, b in pairwise(paths["offsets"])]
        chain = bool(obs["global"][0, FEAT4_COLUMNS["global"].index("is_chain_window")])
        action = sample_chain_action(
            scores.log_pi, candidates, is_chain_window=chain, epsilon_chain=args.epsilon_chain if learner else 0.0
        )
        if learner:
            diagnostics.record(action)
        row = action.path
        native = pool.prefix_masks([(0, row[:i]) for i in range(len(row))])
        # 已决定公开动作后才请求训练标签，特权数据不会进入决策或价值蓄水池。
        private = pool.observe_privileged()["cards"]
        records.append(
            Decision(obs, row, native, private, action.behavior_logp, world.v_pub_logit.sigmoid().item(), learner)
        )
        (winner,) = pool.step([(0, row)])
        if winner is not None:
            return records, winner
    raise RuntimeError("self-play exceeded 4096 decisions without an outcome")


def _window(records, length, rng, game):
    # 连续时间窗保留对手转移。首局使用结尾，后续围绕学习席请求采样。
    last = len(records) - 1
    if game:
        center = rng.choice([i for i, r in enumerate(records) if r.learner])
        last = min(last, max(length - 1, center + length // 2))
    return records[max(0, last + 1 - length) : last + 1], last + 1


def main():
    """每局自博弈更新一次策略和特权残差，输出推理权重、训练断点及诊断"""
    cli = parser(__doc__)
    cli.add_argument("--policy-mode", choices=["vtrace_pg", "neurd"], default="vtrace_pg")
    cli.add_argument("--checkpoint", type=Path, help="可选 BC 或公开策略初始化权重")
    cli.add_argument("--steps", type=int)
    cli.add_argument("--window", type=int, default=32)
    cli.add_argument("--value-batch", type=int, default=16)
    cli.add_argument("--epsilon-chain", type=float, default=0.15)
    cli.add_argument("--tau", type=float, default=0.5)
    cli.add_argument("--reg-interval", type=int, default=16)
    args = cli.parse_args()
    steps = args.steps if args.steps is not None else (2 if args.smoke else 32)
    if min(steps, args.window, args.value_batch, args.reg_interval) < 1:
        cli.error("step, window, value batch and regularizer interval must be positive")
    _, pool = setup(args, privileged=True)
    model, metadata = build_model(pool, args)
    if args.checkpoint:
        load_v4_inference_safetensors(args.checkpoint, model, **metadata)
    critic = PrivilegedCritic(model.config).to(args.device)
    params = [*model.parameters(), *critic.parameters()]
    optimizer = torch.optim.AdamW(params, lr=0.00015)
    reg_net = _freeze(model)
    snapshots = deque(maxlen=3)
    values = ValueReservoir(seed=args.seed, tau=args.tau)
    diagnostics = ChainDiagnostics()
    rng = random.Random(args.seed)
    history = []
    for game in range(steps):
        opponent = rng.choice(snapshots) if game % 2 else None
        records, winner = _play(pool, model.eval(), opponent, game, args, diagnostics)
        values.add_game(
            game,
            [r.observation for r in records],
            outcomes=[float(r.actor == winner) for r in records],
            predictions=[r.prediction for r in records],
            critical=[critical_frames(r.observation)[0] for r in records],
        )
        sample = values.sample(args.value_batch)
        segment, end = _window(records, args.window, rng, game)
        rewards = torch.zeros(len(segment), device=args.device)
        terminal = torch.zeros_like(rewards, dtype=torch.bool)
        bootstrap = 0.0
        if end == len(records):
            terminal[-1] = True
            rewards[-1] = 1.0 if segment[-1].actor == winner else -1.0
        else:
            successor = records[end]
            with torch.no_grad():
                estimate = model(adapt_batch(successor.observation, device=args.device)).value.item()
            bootstrap = estimate if successor.actor == segment[-1].actor else -estimate
        snapshots.append(_freeze(model))
        optimizer.zero_grad(set_to_none=True)
        losses = compute_v4_rnad_loss(
            model.train(),
            reg_net,
            critic,
            *replay(segment, args.device),
            behavior_logp=torch.tensor([r.behavior_logp for r in segment], device=args.device),
            rewards=rewards,
            done=terminal,
            bootstrap=bootstrap,
            policy_mask=torch.tensor([r.learner for r in segment], device=args.device),
            **private_inputs(segment, args.device),
            value_batch=adapt_batch(merge_observations(sample.records), device=args.device),
            value_targets=sample.targets,
            value_weights=sample.weights,
            policy_mode=args.policy_mode,
        )
        losses.loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (game + 1) % args.reg_interval == 0:
            reg_net.load_state_dict(model.state_dict())
        history.append(
            dict(
                losses.metrics,
                **diagnostics.metrics(),
                frames=len(records),
                window=len(segment),
                historical_opponent=opponent is not None,
                grad_norm=float(grad),
                value_ess=sample.ess,
                max_weight=sample.max_weight,
                stratum_seen=values.counts.tolist(),
                stratum_sampled=np.bincount(sample.strata, minlength=3).tolist(),
                overlap_count=values.overlap_count,
            )
        )
    stem = args.out_dir / f"rnad_{args.policy_mode}"
    save_v4_inference_safetensors(stem.with_suffix(".safetensors"), model, **metadata)
    torch.save(
        dict(
            feat_abi_version="feat4",
            **metadata,
            step=steps,
            policy_mode=args.policy_mode,
            model=model.state_dict(),
            critic=critic.state_dict(),
            reg_net=reg_net.state_dict(),
            snapshots=[s.state_dict() for s in snapshots],
            optimizer=optimizer.state_dict(),
            rng=rng.getstate(),
            torch_rng=torch.get_rng_state(),
        ),
        stem.with_suffix(".pt"),
    )
    report(
        stem.with_suffix(".json"),
        steps=steps,
        policy_mode=args.policy_mode,
        history=history,
        metrics=history[-1],
        checkpoint=str(stem.with_suffix(".pt")),
        snapshots=len(snapshots),
    )


if __name__ == "__main__":
    main()
