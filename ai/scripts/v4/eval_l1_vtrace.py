"""用真实本地自博弈和冻结权重测量完整动作的 V-trace 截断代价。"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from l1_local import DEFAULT_DECKS_DIR, DEFAULT_PACK_PATH, frozen_model, local_bridge, save_result
from torch.nn import functional as F
from train_v4_stage2_rnad import _ActiveOpponentManager, _collect_unroll, _reset_and_fold_slots, _SlotEpisode

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.v4 import PrivilegedCritic, adapt_batch
from tcg_ai.v4.training.exploration import ChainDiagnostics
from tcg_ai.v4.training.losses import _private_tokens, _public_loss
from tcg_ai.v4.training.reservoir import ValueReservoir
from tcg_ai.v4.training.stage2_runner import (
    decision_vtrace_batch,
    merge_frame_records_to_obs,
    pack_privileged_batch,
    pack_records_world_and_actions,
)


class _ObservedPool:
    def __init__(self, native):
        self.native = native
        self.groups = []

    def __getattr__(self, key):
        return getattr(self.native, key)

    def observe_and_legal_batch(self, slots, limit):
        batch = self.native.observe_and_legal_batch(slots, limit=limit)
        group = {int(s): True for s in batch["forced_slots"]}
        group.update(zip(map(int, batch["model_slots"]), map(bool, batch["exhaustive"]), strict=True))
        self.groups.append(group)
        return batch


def _forward(model, records, device, critic=None, private=None):
    batch, actions = pack_records_world_and_actions(records, device=device, config=model.config)
    world = model.encode(batch)
    logits = model.decoder(world.h, world.valid, None, actions.targets)
    scores = model.decoder._scores(logits, actions, len(records))
    baseline = world.value
    if critic is not None:
        ids, valid, roles = pack_privileged_batch(private, device)
        tokens, mask = _private_tokens(model, ids, valid, roles, world)
        baseline = critic(world, tokens, mask)
    return scores.log_pi.float(), world.v_pub_logit.float(), baseline.float()


@torch.no_grad()
def _targets(batch, net, ref, device, critic, bf16):
    steps, n = batch.done.shape
    actor = torch.as_tensor(batch.actors, device=device)
    done = torch.as_tensor(batch.done, device=device)
    reward = torch.as_tensor(batch.rewards, device=device)
    mu = torch.as_tensor(batch.behavior_logp, device=device)
    active = np.flatnonzero(batch.next_valid)
    boot_pub = torch.zeros(n, device=device)
    boot_critic = torch.zeros(n, device=device)
    logs, values, private_values, refs = [], [], [], []
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        for records, private in zip(batch.steps, batch.privileged, strict=True):
            lp, pub, base = _forward(net, records, device, critic, private)
            logs.append(lp)
            values.append(2 * pub.sigmoid() - 1)
            private_values.append(base)
            refs.append(_forward(ref, records, device)[0])
        if len(active):
            obs = merge_frame_records_to_obs([batch.next_records[i] for i in active])
            world = net.encode(adapt_batch(obs, device=device, config=net.config))
            boot_pub[active] = world.value
            if critic is None:
                boot_critic[active] = world.value
            else:
                p = pack_privileged_batch([batch.next_privileged[i] for i in active], device)
                toks, mask = _private_tokens(net, *p, world)
                boot_critic[active] = critic(world, toks, mask)
    lp, pub, base, reg = map(torch.stack, (logs, values, private_values, refs))
    boot_actor = torch.as_tensor(batch.next_actors, device=device)
    shaped = reward - 0.2 * (lp - reg)
    _, adv = decision_vtrace_batch(
        lp, mu, shaped, base, done, actor, bootstrap=boot_critic, bootstrap_actors=boot_actor
    )
    public, _ = decision_vtrace_batch(lp, mu, reward, pub, done, actor, bootstrap=boot_pub, bootstrap_actors=boot_actor)
    rho = (lp - mu).double().exp()
    return (
        (lp - mu).double().cpu().numpy(),
        (adv.double() / rho.clamp(max=1)).cpu().numpy(),
        adv,
        ((public.clamp(-1, 1) + 1) * 0.5) * 0.97 + 0.015,
    )


def _gradients(batch, net, adv, public, fifo, device, bf16):
    # 以微批累加同一损失的梯度，然后再取范数/夹角，避免把微批范数的均值误当整批范数。
    net.train()
    layers = [list(layer.parameters()) for layer in net.encoder.layers]
    params = [param for layer in layers for param in layer]
    policy_grad = [torch.zeros_like(p, device="cpu") for p in params]
    value_grad = [torch.zeros_like(p, device="cpu") for p in params]

    def accumulate(loss, dest, retain=False):
        gradients = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
        for tensor, grad in zip(dest, gradients, strict=True):
            if grad is not None:
                tensor.add_(grad.detach().cpu())

    torch.manual_seed(8500)
    sample = fifo.sample(128)
    pol_value, pub_value = 0.0, 0.0
    for t, records in enumerate(batch.steps):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            lp, logit, _ = _forward(net, records, device)
            pol = -(lp * adv[t]).sum() / adv.numel()
            pub = 0.5 * F.binary_cross_entropy_with_logits(logit, public[t], reduction="sum") / public.numel()
        accumulate(pol, policy_grad, True)
        accumulate(pub, value_grad)
        pol_value += float(pol.detach())
        pub_value += float(pub.detach())
    for first in range(0, len(sample.records), 8):
        stop = min(first + 8, len(sample.records))
        obs = merge_frame_records_to_obs(sample.records[first:stop])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = net.encode(adapt_batch(obs, device=device, config=net.config)).v_pub_logit
            fifo_loss = (
                0.25
                * (stop - first)
                / len(sample.records)
                * _public_loss(logits, sample.targets[first:stop], sample.weights[first:stop], smoothing=0.03)
            )
        accumulate(fifo_loss, value_grad)
        pub_value += float(fifo_loss.detach())
    out = {}
    offset = 0
    for i, group in enumerate(layers):
        indexes = range(offset, offset + len(group))
        a = sum(float(policy_grad[j].square().sum()) for j in indexes)
        b = sum(float(value_grad[j].square().sum()) for j in indexes)
        dot = sum(float((policy_grad[j] * value_grad[j]).sum()) for j in indexes)
        out[str(i)] = {"policy_norm": a**0.5, "public_norm": b**0.5, "cosine": dot / (a * b) ** 0.5 if a * b else None}
        offset += len(group)
    net.eval()
    return {
        "layers": out,
        "policy_loss": pol_value,
        "hybrid_loss": pub_value,
        "same_stream_count": adv.numel(),
        "fifo_count": len(sample.records),
        "fifo_counts": fifo.counts.tolist(),
    }


def _summarize(group):
    d, a = np.asarray(group, dtype=np.float64).T
    rho = np.exp(d)
    extra = np.maximum(rho - 1, 0)
    weighted = (np.abs(a) * rho).sum()
    return dict(
        n=len(d),
        clip_rate=float((d > 1e-6).mean()),
        ess_n=float(rho.mean() ** 2 / np.mean(rho**2)),
        logrho_q05_p50_p95=np.quantile(d, [0.05, 0.50, 0.95]).tolist(),
        excess_mass=float(extra.mean()),
        adv_weighted_fraction=float(np.dot(np.abs(a), extra) / weighted) if weighted else None,
    )


def main():
    """按真实前缀分支数、动词和采样支持拆解比率及公开主干梯度"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blocks", type=int, default=20)
    p.add_argument("--envs", type=int, default=6)
    p.add_argument("--behavior-step", type=int, help="缺省时行为策略与本次目标策略同版本")
    p.add_argument("--reference-step", type=int, default=6500)
    p.add_argument("--epsilon", type=float, default=0.03)
    p.add_argument("--full-checkpoint", type=Path)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--name", default="l1_vtrace")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(931)
    device = torch.device("cuda")
    ext = local_bridge()
    pool = _ObservedPool(
        ext.Feat4EnvPool(
            str(DEFAULT_PACK_PATH), str(DEFAULT_DECKS_DIR), args.envs, known_to_viewer=True, enable_privileged=True
        )
    )
    net = frozen_model(pool, 8000, device)
    ref = frozen_model(pool, args.reference_step, device)
    learner_step = 8000
    critic = None
    if args.full_checkpoint:
        checkpoint = torch.load(args.full_checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if (
            checkpoint["feat_abi_version"] != "feat4"
            or checkpoint["tier"] != "base"
            or checkpoint["card_ids_sha256"] != compute_card_ids_sha256(pool.card_ids)
        ):
            raise ValueError("断点格式、模型层级或有序卡表不匹配")
        learner_step = int(checkpoint["update"])
        net.load_state_dict(checkpoint["model"], strict=True)
        ref.load_state_dict(checkpoint["reg_net"], strict=True)
        critic = PrivilegedCritic(net.config).to(device).eval()
        critic.load_state_dict(checkpoint["critic"], strict=True)
        del checkpoint
    behavior_step = args.behavior_step or learner_step
    behavior = net if behavior_step == learner_step else frozen_model(pool, behavior_step, device)
    rng = random.Random(931)
    trng = torch.Generator().manual_seed(931)
    episodes = [_SlotEpisode() for _ in range(args.envs)]
    manager = _ActiveOpponentManager(0, 1)
    next_id = [0]
    errors, _ = _reset_and_fold_slots(
        pool,
        list(range(args.envs)),
        episodes,
        num_decks=len(pool.deck_ids),
        rng=rng,
        next_game_id=next_id,
        league=None,
        opp_mgr=manager,
        exploiter_mode=False,
        max_forced=128,
    )
    fifo = ValueReservoir(eviction="fifo", seed=931, capacity_per_stratum=8192)
    groups = defaultdict(list)
    gradients = None
    games = 0
    for it in range(args.blocks):
        pool.groups.clear()
        roll, summary = _collect_unroll(
            pool,
            episodes,
            learner_model=behavior,
            main_frozen_model=None,
            snapshot_cache=None,
            reservoir=fifo,
            league=None,
            opp_mgr=manager,
            exploiter_mode=False,
            unroll_steps=16,
            temperature=1.0,
            epsilon_chain=args.epsilon,
            limit=4096,
            beam_width=32,
            max_game_steps=2048,
            max_forced=128,
            device=device,
            use_bf16=not args.fp32,
            rng=rng,
            torch_rng=trng,
            next_game_id=next_id,
            diagnostics=ChainDiagnostics(),
        )
        errors += summary["error_games"]
        if errors or summary["cap_games"] or not roll.valid_mask.all() or len(pool.groups) != len(roll.steps):
            raise RuntimeError(f"采集出错或根计数不一致 {errors} {summary}")
        games += summary["completed_games"]
        d, a, adv, public = _targets(roll, net, ref, device, critic, not args.fp32)
        for t, records in enumerate(roll.steps):
            for slot, rec in enumerate(records):
                length = int(np.sum(rec.mask_lengths > 1))
                verb = int(rec.path_symbols[0, 1])
                path = "exhaustive" if pool.groups[t][slot] else "beam"
                val = (d[t, slot], a[t, slot])
                for key in ("all", f"length={length}", f"verb={verb}", path, f"length={length}/verb={verb}/{path}"):
                    groups[key].append(val)
        if it == args.blocks - 1 and sum(fifo.counts) > 0:
            gradients = _gradients(roll, net, adv, public, fifo, device, not args.fp32)
    save_result(
        f"{args.name}.json",
        dict(
            seed=931,
            blocks=args.blocks,
            envs=args.envs,
            finished_games=games,
            errors=errors,
            epsilon=args.epsilon,
            device=torch.cuda.get_device_name(),
            bf16=not args.fp32,
            learner=learner_step,
            behavior=behavior_step,
            full_checkpoint=str(args.full_checkpoint) if args.full_checkpoint else None,
            reference="checkpoint reg_net" if critic else args.reference_step,
            advantage_baseline="privileged checkpoint" if critic else "public value proxy",
            weighting="sum |A_pre-rho| (rho-1)+ / sum |A_pre-rho| rho, c=1 fixed",
            groups={k: _summarize(v) for k, v in groups.items()},
            gradient=gradients,
        ),
    )


if __name__ == "__main__":
    main()
