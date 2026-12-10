"""从三类冻结策略和完整原生录像采集公开图与独立 Belief 训练标签。"""

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4 import adapt_batch, enumerate_actions
from tcg_ai.v4.checkpoint import load_v4_inference_safetensors
from tcg_ai.v4.training.belief_data import SPLITS, BeliefExample, save_dataset
from tcg_ai.v4.training.runtime import ROOT, build_model, parser, report, setup

# 固定教师保留给最终测试，训练与验证分别使用其他行为分布。
_TEACHERS = {"train": (0.85, 0.08), "validation": (0.45, 0.04), "test": (0.6, 0.02)}


def _records(root):
    if root is None:
        return []
    result = []
    for p in sorted(root.glob("local_vs_codex_u16k*/game_*_state.json")):
        state = json.loads(p.read_text(encoding="utf8"))
        raw = p.parent / "postmortem" / p.name.replace("state", "trace")
        trace = json.loads(raw.read_text(encoding="utf8"))
        if not trace or len(trace) != state["result"]["native_decisions"]:
            raise ValueError(f"incomplete raw replay: {p}")
        result.append((f"{p.parent.name}-{state['game_id']}", state, trace))
    if len(result) != 10:
        raise ValueError("expected ten complete Codex replays")
    return result


def _native(pool, row, step, obs):
    if row["decision_index"] != step or obs["frames"][0, :2].tolist() != [row["actor_seat"], row["request_id"]]:
        raise ValueError(f"raw replay diverged at decision {step}")
    ((kind, value),) = row["action"].items()
    if kind == "Allocate":
        value = [n for pair in value for n in pair]
    return pool.encode(0, kind.lower(), value if isinstance(value, list) else [value])


def _policy(pool, obs, model, device):
    paths, offsets, masks = enumerate_actions(pool, obs)
    context = model(adapt_batch(obs, device=device))
    logp = model.decoder.score_sequences(context, paths, offsets, masks).log_pi
    i = int(torch.multinomial(logp.exp(), 1).item())
    a, b = paths["offsets"][i : i + 2]
    return paths["symbols"][a:b].tolist()


def _play(ext, pool, args, *, split, source, opponent, decks, seed, game_id, capacity, model=None, record=None):
    ids = [pool.deck_ids.index(d) for d in decks]
    match = [(*ids, seed)]
    if record is not None:
        state, trace = record
        pool.reset(match, first_seat=state["starting_seat"])
    else:
        pool.reset(match)
    # 历史裁判按费用自动换牌，postmortem 保存的是换牌之后的原生请求。
    for _ in range(2):
        pool.step(pool.tactical_actions())
    selected = []
    seen = 0
    rng = random.Random(args.seed + seed)
    for step in range(4096):
        obs = pool.observe()
        if record is not None:
            path = _native(pool, trace[step], step, obs)
        elif model is not None:
            path = _policy(pool, obs, model, args.device)
        else:
            ((_, path),) = pool.tactical_actions(*_TEACHERS[split], legacy=source == "legacy_tactical")
        # 先确定本次公开动作。以均匀蓄水抽取完整决策，不按真值或结局筛帧。
        if record is None or int(obs["frames"][0, 0]) != state["codex_seat"]:
            seen += 1
            j = seen - 1 if seen <= capacity else rng.randrange(seen)
            if j < capacity:
                spec, _ = ext.Feat4MctsBatchSearch.belief_plan(pool, 0)
                cards = pool.observe_privileged(top_k=0)["cards"]
                example = BeliefExample(
                    obs,
                    spec,
                    game_id,
                    step,
                    source,
                    opponent,
                    decks,
                    split,
                    "full",
                    cards[cards[:, 1] == 1, 0].tolist(),
                    sorted(cards[cards[:, 1] == 0, 0].tolist()),
                )
                spec.score(example.concealed, example.hand)
                if j == len(selected):
                    selected.append(example)
                else:
                    selected[j] = example
        (winner,) = pool.step([(0, path)])
        if winner is not None:
            if record is not None and (step + 1 != len(trace) or winner != state["result"]["winner_seat"]):
                raise ValueError(f"replay terminal mismatch: {game_id}")
            summary = dict(
                game_id=game_id,
                decks=decks,
                seed=seed,
                source=source,
                opponent=opponent,
                split=split,
                decisions=step + 1,
                winner=winner,
                eligible=seen,
                sampled=len(selected),
                codex_seat=state["codex_seat"] if record is not None else None,
            )
            print(json.dumps(summary), flush=True)
            return sorted(selected, key=lambda row: row.step), summary
    raise RuntimeError(f"game failed to terminate: {game_id}")


def _snapshot_id(model):
    # 以实际参数内容标识快照，重命名文件或重写 metadata 不能绕过隔离。
    digest = hashlib.sha256()
    for key, param in model.named_parameters():
        digest.update(key.encode())
        digest.update(param.detach().cpu().contiguous().numpy().tobytes())
    return "self_play-" + digest.hexdigest()


@torch.inference_mode()
def main():
    """按互斥构筑、教师参数和快照划分整局，生成离线训练与留出数据"""
    cli = parser(__doc__)
    cli.set_defaults(out_dir=ROOT / "target/feat43-review/data")
    cli.add_argument("--snapshots", type=Path, nargs=3, required=True, metavar=("TRAIN", "VALIDATION", "TEST"))
    cli.add_argument("--codex-runs", type=Path, help="含两轮历史裁判目录的 runs 根目录，只读取 JSON")
    cli.add_argument("--games-per-source", type=int, nargs=3, default=(4, 2, 3))
    cli.add_argument("--frames-per-game", type=int, nargs=3, default=(32, 12, 12))
    args = cli.parse_args()
    if min(*args.games_per_source, *args.frames_per_game) < 1:
        cli.error("game and frame counts must be positive")
    ext, pool = setup(args, privileged=True)
    model, metadata = build_model(pool, args)
    records = _records(args.codex_runs)
    held = {state[k] for _, state, _ in records for k in ("deck0", "deck1")}
    choices = [d for d in pool.deck_ids if d not in held]
    if len(choices) < 6:
        raise ValueError("need two independent deck ids per split")
    n = max(2, len(choices) // 4)
    partitions = (choices[: -2 * n], choices[-2 * n : -n], choices[-n:])
    examples, results = [], []

    def collect(**kwargs):
        rows, summary = _play(ext, pool, args, **kwargs)
        examples.extend(rows)
        results.append(summary)

    for name, state, trace in records:
        collect(
            split="test",
            source="codex",
            opponent="codex",
            decks=(state["deck0"], state["deck1"]),
            seed=state["seed"],
            game_id=name,
            capacity=args.frames_per_game[-1],
            record=(state, trace),
        )
    policies = set()
    for i, (split, decks, checkpoint) in enumerate(zip(SPLITS, partitions, args.snapshots, strict=True)):
        load_v4_inference_safetensors(checkpoint, model, **metadata)
        snapshot = _snapshot_id(model)
        if snapshot in policies:
            raise ValueError("policy snapshots must be disjoint across splits")
        policies.add(snapshot)
        for j, source in enumerate(("tactical", "legacy_tactical", "self_play")):
            for g in range(args.games_per_source[i]):
                a = (g * 2 + j * 2) % len(decks)
                collect(
                    split=split,
                    source=source,
                    opponent=snapshot if j == 2 else f"{source}-{_TEACHERS[split]}",
                    decks=(decks[a], decks[(a + 1) % len(decks)]),
                    seed=args.seed + 100000 * i + 10000 * j + g,
                    game_id=f"{split}-{source}-{g}",
                    capacity=args.frames_per_game[i],
                    model=model if j == 2 else None,
                )
    save_dataset(args.out_dir, examples)
    report(
        args.out_dir / "collection.json",
        games=results,
        frames=len(examples),
        **metadata,
        splits=dict(Counter(r.split for r in examples)),
        sources=dict(Counter(r.source for r in examples)),
        concealed_frames=sum(bool(r.concealed) for r in examples),
        hand_sizes=dict(Counter(len(r.hand) for r in examples)),
        teacher_settings=_TEACHERS,
    )


if __name__ == "__main__":
    main()
