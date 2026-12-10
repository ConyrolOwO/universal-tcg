"""在离线多源训练分区上拟合独立信念模型，校准与留出评测使用独立入口。"""

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4.checkpoint import load_v4_belief_safetensors, save_v4_belief_safetensors
from tcg_ai.v4.training.belief import supervision_loss
from tcg_ai.v4.training.belief_data import load_dataset
from tcg_ai.v4.training.runtime import ROOT, build_belief_model, parser, report, setup


def main():
    """加载整局隔离的训练数据，更新独立图网络并校验推理权重"""
    cli = parser(__doc__)
    root = ROOT / "target/feat43-review"
    cli.set_defaults(out_dir=root)
    cli.add_argument("--data-dir", type=Path, default=root / "data")
    cli.add_argument("--epochs", type=int)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--lr", type=float, default=0.0001)
    cli.add_argument("--event-draws", type=int, default=16)
    cli.add_argument("--checkpoint", type=Path, help="可选的独立信念起点，训练前恢复单位温度")
    args = cli.parse_args()
    epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 4)
    if min(epochs, args.batch_size, args.event_draws) < 1 or not 0 < args.lr < math.inf:
        cli.error("positive epochs, batch size, draws and learning rate required")
    _, pool = setup(args)
    model, metadata = build_belief_model(pool, args)
    path = args.data_dir / "collection.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf8"))
        if manifest.get("card_ids_sha256") != metadata["card_ids_sha256"]:
            raise ValueError("training and environment card IDs disagree")
    rows = load_dataset(args.data_dir, split="train")
    if not rows:
        raise ValueError("no training frames")
    if args.checkpoint:
        load_v4_belief_safetensors(args.checkpoint, model, **metadata)
        model.temperature = 1.0
    rng = random.Random(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    history = []
    step = 0
    for epoch in range(epochs):
        rng.shuffle(rows)
        total = frames = 0
        grad_max = 0.0
        for i in range(0, len(rows), args.batch_size):
            group = rows[i : i + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = supervision_loss(model, group, event_draws=args.event_draws, seed=rng.getrandbits(63))
            if not torch.isfinite(loss):
                raise ValueError("non-finite belief loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            grad_max = max(grad_max, float(grad))
            total += float(loss.detach()) * len(group)
            frames += len(group)
            step += 1
            if args.smoke and step >= 2:
                break
        history.append(
            dict(epoch=epoch + 1, frames=frames, steps=step, mean_loss=total / frames, max_grad_norm=grad_max)
        )
        print(json.dumps(history[-1]), flush=True)
        if args.smoke:
            break
    dest = args.out_dir / "belief.safetensors"
    save_v4_belief_safetensors(dest, model, **metadata)
    restored, _ = build_belief_model(pool, args)
    load_v4_belief_safetensors(dest, restored, **metadata)
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    report(
        args.out_dir / "belief_train.json",
        checkpoint=str(dest),
        parameters=sum(p.numel() for p in model.parameters()),
        seed=args.seed,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=history,
        steps=step,
        device=args.device,
        games=len({r.game_id for r in rows}),
        frames=len(rows),
        sources=dict(Counter(r.source for r in rows)),
        supervision=dict(Counter(r.supervision for r in rows)),
        bitwise_reload=True,
        **metadata,
    )


if __name__ == "__main__":
    main()
