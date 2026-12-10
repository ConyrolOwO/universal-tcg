"""用 V136 教师完整对局训练公开网络并逐位校验纯净权重。"""

import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4.checkpoint import load_v4_inference_safetensors, save_v4_inference_safetensors
from tcg_ai.v4.training import compute_v4_bc_loss
from tcg_ai.v4.training.runtime import build_model, parser, report, setup
from tcg_ai.v4.training.trajectory import Decision, replay


def _collect(pool, games, seed, legacy):
    records, labels = [], []
    for game in range(games):
        pool.reset([(game % len(pool.deck_ids), (game + 1) % len(pool.deck_ids), seed + game)])
        start = len(records)
        for _ in range(4096):
            observation = pool.observe()
            ((slot, path),) = pool.tactical_actions(legacy=legacy)
            masks = pool.prefix_masks([(slot, path[:i]) for i in range(len(path))])
            records.append(Decision(observation, path, masks))
            (winner,) = pool.step([(slot, path)])
            if winner is not None:
                labels.extend(float(r.actor == winner) for r in records[start:])
                break
        else:
            raise RuntimeError("teacher game exceeded 4096 decisions without an outcome")
    return records, labels


def main():
    """采集教师轨迹、执行联合 BC 更新并复核模型重载前后的策略和价值"""
    cli = parser(__doc__)
    cli.add_argument("--games", type=int)
    cli.add_argument("--steps", type=int)
    cli.add_argument("--batch-size", type=int, default=12)
    cli.add_argument("--legacy", action="store_true")
    args = cli.parse_args()
    _, pool = setup(args)
    games = args.games if args.games is not None else (1 if args.smoke else 8)
    steps = args.steps if args.steps is not None else (2 if args.smoke else 128)
    if min(steps, games, args.batch_size) < 1:
        cli.error("games, steps, batch-size must be positive")
    model, metadata = build_model(pool, args)
    records, labels = _collect(pool, games, args.seed, args.legacy)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    rng = random.Random(args.seed)
    history = []
    for _ in range(steps):
        indices = rng.sample(range(len(records)), min(args.batch_size, len(records)))
        batch, *paths = replay([records[i] for i in indices], args.device)
        outcomes = torch.tensor([labels[i] for i in indices], device=args.device)
        opt.zero_grad(set_to_none=True)
        loss = compute_v4_bc_loss(model, batch, *paths, outcomes=outcomes)
        loss.loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        history.append(dict(loss.metrics, total=float(loss.loss.detach()), grad_norm=float(grad)))
    checkpoint = args.out_dir / "bc.safetensors"
    save_v4_inference_safetensors(checkpoint, model, **metadata)
    restored, _ = build_model(pool, args)
    load_v4_inference_safetensors(checkpoint, restored, **metadata)
    with torch.no_grad():
        left, right = model.eval()(batch), restored(batch)
        for x, y in (
            (left.h, right.h),
            (left.v_pub_logit, right.v_pub_logit),
            (
                model.decoder.score_sequences(left, *paths).log_pi,
                restored.decoder.score_sequences(right, *paths).log_pi,
            ),
        ):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    report(
        args.out_dir / "bc.json",
        games=games,
        frames=len(records),
        steps=steps,
        history=history,
        checkpoint=str(checkpoint),
        bitwise_reload=True,
        teacher="legacy_tactical" if args.legacy else "tactical",
    )


if __name__ == "__main__":
    main()
