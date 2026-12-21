"""独立的 V2 动作后果评测。采集与模型打分分离，保留规则器的逐字段有效掩码。"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK, _load_model
from tcg_ai.common.feat4 import FEAT4_ABI_VERSION, FEAT4_COLUMNS, adapt_batch
from tcg_ai.common.training import extract_leaf_with_masks
from tcg_ai.common.training.learner.consequence import ConsequenceHead
from tcg_ai.common.training.learner.stage2_runner import split_obs_to_frame_records
from tcg_ai.common.training.rollout.trajectory import merge_observations, merge_paths, pack_paths
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_arena import _hash
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_pairs import RULES

_MOVE = 10
_BASE, _FIELD, _CARD = 3, 4, 10
_IN_ZONE = 1 << 0
_SHOWDOWN = FEAT4_COLUMNS["global"].index("showdown_site")
_IS_OWN = FEAT4_COLUMNS["entity_dyn"].index("is_own")
_UNIT_FLAG = FEAT4_COLUMNS["entity_dyn"].index("summoning_sick")
_FACE_DOWN = FEAT4_COLUMNS["entity_dyn"].index("is_face_down_hidden")


def _targets(rec):
    # InZone 的正向边由实体指向所在区域。只跟踪场上能确定身份的公开单位，
    # 不将手牌、墓地、隐藏背面或观察内出现的同名历史对象作为存活目标。
    header = rec.token_header
    dyn = rec.entity_dyn
    kinds = header[:, 0]
    pointers = [int(s[1]) for s in rec.path_symbols if s[0] == 1]
    site = next((i for i in pointers if kinds[i] == _FIELD), None)
    if site is None and rec.global_row[_SHOWDOWN] >= 0:
        site = int(rec.global_row[_SHOWDOWN])
    n = len(header)
    graph = rec.rel_bitmask_u16.reshape(n, n)
    visible = (kinds == _CARD) & (header[:, 4] >= 0) & (dyn[:, _UNIT_FLAG] >= 0) & (dyn[:, _FACE_DOWN] == 0)
    units = np.flatnonzero(visible)
    source, zone = np.nonzero(graph[units] & _IN_ZONE)
    board = {int(units[j]): int(z) for j, z in zip(source, zone, strict=True) if kinds[z] in (_BASE, _FIELD)}
    # 多个同侧单位时优先选动作明确指向的单位。没有明确目标只接受唯一参战单位。
    entities = []
    for own in (1, 0):
        direct = next((i for i in pointers if i in board and dyn[i, _IS_OWN] == own), None)
        if direct is None and site is not None:
            # Move 有时只给目的地，只有一个场外己方单位时才能据此确定移动者。
            moving = own == 1 and rec.path_symbols[0, 1] == _MOVE
            candidates = [
                i for i, z in board.items() if (z != site if moving else z == site) and dyn[i, _IS_OWN] == own
            ]
            if len(candidates) == 1:
                direct = candidates[0]
        entities.append(direct)
    return entities, site


def _category(labels, mask):
    if mask["combat"]:
        combat = labels["combat"]
        if combat == 3:
            return "combat_win"
        if combat in (1, 2):
            return "combat_loss_or_tie"
        if combat != 0:
            raise ValueError("invalid combat class")
    if mask["score"] and any(labels["score"]):
        return "score_change"
    if mask["score"] or mask["combat"] or mask["control"] or any(mask["alive"]):
        return "neutral_quiet"
    return None


def _label(pool, batch, wire):
    actions = [p.tolist() for p in split_paths(batch["sequences"])]
    idx = actions.index(wire)
    path, syms, lens = extract_leaf_with_masks(batch["sequences"], batch["masks"], idx)
    obs = batch["observation"]
    rec = split_obs_to_frame_records(obs, [path], [(syms, lens)])[0]
    entities, site = _targets(rec)
    truth = pool.collect_consequence(0, wire, entities=entities, battlefield=site)
    if truth["actor"] != rec.actor:
        raise ValueError("actor mismatch")
    labels, mask = truth["labels"], truth["mask"]
    cat = _category(labels, mask)
    if cat is None:
        return None
    masks = {"symbols": syms, "offsets": np.cumsum([0, *lens.tolist()], dtype=np.uint64)}
    public = {k: v for k, v in obs.items() if k in FEAT4_COLUMNS or k in ("abi", "own_pool")}
    return dict(category=cat, request=int(obs["frames"][0, 1]), labels=labels, mask=mask, action=wire), public, masks


def _write_batch(directory, index, rows):
    data = merge_observations([x[1] for x in rows])
    np.savez_compressed(
        directory / f"batch_{index:04d}.npz",
        **{k: v for k, v in data.items() if k != "abi"},
        **{"path_" + k: v for k, v in pack_paths([x[0]["action"] for x in rows]).items()},
        **{"mask_" + k: v for k, v in merge_paths([x[2] for x in rows]).items()},
    )


def _collect(args):
    ext = bridge(training=False)
    pool = ext.Feat4EnvPool(
        str(args.pack),
        str(args.decks),
        1,
        known_to_viewer=True,
        enable_privileged=True,
        use_deck_summary=True,
        **RULES.pool_kwargs(),
    )
    args.data.mkdir(parents=True, exist_ok=False)
    rows, pending, games = [], [], []
    totals = Counter()
    batches = 0
    for g in range(args.games):
        seed = args.seed + g
        rng = random.Random(seed)
        d0, d1 = rng.sample(range(len(pool.deck_ids)), 2)
        pool.reset([(d0, d1, seed)], first_seat=g % 2)
        buckets = defaultdict(list)
        trace = []
        error = None
        for _ in range(768):
            moves = pool.tactical_actions_for_slots([0], temperature=0.7, epsilon=0.05)
            wire = np.asarray(moves[0][1]).tolist()
            trace.append(wire)
            batch = pool.observe_and_legal_batch([0], limit=4096)
            if batch["errors"]:
                error = str(batch["errors"])
                break
            if wire[0][1] != 22 and len(batch["model_slots"]) and batch["exhaustive"][0]:
                item = _label(pool, batch, wire)
                if item:
                    item[0]["seed"] = seed
                    buckets[item[0]["category"]].append(item)
            winners, errors = pool.step_resilient(moves)
            error = errors[0]
            if winners[0] is not None or error:
                break
        else:
            error = "cap"
        games.append({"seed": seed, "setup": [d0, d1, seed], "first": g % 2, "error": error, "history": trace})
        if error:
            totals["error"] += 1
            continue
        # 分层抽样防止大量无事件窗口冲淡战斗类，单个原局每类最多三帧。
        for cat, items in sorted(buckets.items()):
            chosen = rng.sample(items, min(len(items), 3))
            totals[cat] += len(chosen)
            pending.extend(chosen)
            rows.extend(item[0] for item in chosen)
        while len(pending) >= 32:
            _write_batch(args.data, batches, pending[:32])
            batches += 1
            del pending[:32]
        if (g + 1) % 20 == 0:
            print(g + 1, len(rows), totals, flush=True)
    if pending:
        _write_batch(args.data, batches, pending)
        batches += 1
    (args.data / "games.json").write_text(json.dumps(games, separators=(",", ":")), encoding="utf8")
    meta = dict(
        pack=_hash(args.pack),
        engine_sha256=_hash(ext.__file__),
        seed=args.seed,
        replay_sha256=_hash(args.data / "games.json"),
        batch_sha256=[_hash(args.data / f"batch_{i:04d}.npz") for i in range(batches)],
        deck_ids=list(pool.deck_ids),
        action_rules=RULES.metadata(),
        games=args.games,
        batches=batches,
        totals=totals,
        rows=rows,
    )
    (args.data / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(len(rows), totals, flush=True)


def _extract(args):
    # 完整断点留在训练主机。只导出后果线性层并验证其配套的公开主干。
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    with safe_open(str(args.weights), framework="pt") as weights:
        exported = set(weights.keys())
        for k in exported:
            if not torch.equal(weights.get_tensor(k), state["model"][k]):
                raise ValueError("raw and exported model differ at " + k)

    # 推理导出只保存共享参数一次。遗漏项必须是相同形状、步长和底层存储的别名。
    def storage(t):
        return t.data_ptr(), t.shape, t.stride(), t.dtype

    refs = {storage(state["model"][k]) for k in exported}
    if any(storage(state["model"][k]) not in refs for k in set(state["model"]) - exported):
        raise ValueError("weights and model keys differ")
    meta = {"weights_sha256": _hash(args.weights), "update": str(state["update"]), "pack_sha256": state["pack_sha256"]}
    save_file(state["consequence_aux"]["head"], str(args.head), metadata=meta)
    print(meta, _hash(args.head))


def _metrics(rows):
    computed = {}
    for name in ("score", "alive", "control", "combat", "combat_only"):
        field = "combat" if name == "combat_only" else name
        keep = np.array([x["mask"][field] for x in rows], dtype=bool)
        truth = np.array([x["labels"][field] for x in rows])
        pred = np.array([x["pred"][field] for x in rows])
        if name == "combat_only":
            keep &= truth != 0
        if not keep.any():
            continue
        x = pred[keep]
        y = truth[keep]
        if name == "score":
            computed[name] = dict(
                n=len(y),
                mae=float(abs(x - y).mean()),
                zero_mae=float(abs(y).mean()),
                sign_hits=int((np.sign(x[:, 0] - x[:, 1]) == np.sign(y[:, 0] - y[:, 1]))[y[:, 0] != y[:, 1]].sum()),
                nonzero=int((y[:, 0] != y[:, 1]).sum()),
            )
            continue
        p = (x > 0).astype(int) if name == "alive" else np.argmax(x, axis=1)
        counts = Counter(map(int, y))
        recall = {k: float(np.mean(p[y == k] == k)) for k in counts}
        computed[name] = dict(
            n=len(y),
            hits=int(np.sum(p == y)),
            accuracy=float(np.mean(p == y)),
            majority=max(counts.values()) / len(y),
            balanced=float(np.mean(list(recall.values()))),
            counts=dict(counts),
            recall=recall,
        )
    return computed


@torch.inference_mode()
def _evaluate(args):
    device = torch.device("cpu")
    torch.set_num_threads(2)
    meta = json.loads((args.data / "index.json").read_text(encoding="utf8"))
    ext = bridge(training=False)
    if meta["action_rules"] != RULES.metadata():
        raise ValueError("incompatible consequence evaluation rules")
    if "engine_sha256" in meta:
        if meta["engine_sha256"] != _hash(ext.__file__) or meta["replay_sha256"] != _hash(args.data / "games.json"):
            raise ValueError("wrong engine or replay for consequence evaluation")
        if meta["batch_sha256"] != [_hash(args.data / f"batch_{i:04d}.npz") for i in range(meta["batches"])]:
            raise ValueError("altered consequence observations")
    model = _load_model(ext, args.pack, args.decks, args.embeddings, args.weights, device)
    with safe_open(str(args.head), framework="pt") as f:
        h = f.metadata()
    if (
        h["weights_sha256"] != _hash(args.weights)
        or h["pack_sha256"] != _hash(args.pack)
        or meta["pack"] != h["pack_sha256"]
    ):
        raise ValueError("incompatible head, weights or pack")
    head = ConsequenceHead(model.config.d_model).eval()
    head.load_state_dict(load_file(str(args.head)))
    rows = meta["rows"]
    pos = 0
    for i in range(meta["batches"]):
        with np.load(args.data / f"batch_{i:04d}.npz", allow_pickle=False) as npz:
            obs = {k: npz[k] for k in npz if not k.startswith(("path_", "mask_"))}
            obs["abi"] = FEAT4_ABI_VERSION
            paths = {k: npz["path_" + k] for k in ("offsets", "symbols")}
            masks = {k: npz["mask_" + k] for k in ("offsets", "symbols")}
        n = len(obs["frames"])
        batch = adapt_batch(obs, device=device, config=model.config)
        z = model.score_actions(batch, paths, np.arange(n + 1, dtype=np.uint64), masks, return_stop=True).z_a
        output = head(z)
        for j in range(n):
            rows[pos + j]["pred"] = {k: v[j].tolist() for k, v in output.items()}
        pos += n
    if not pos or pos != len(rows):
        raise ValueError("incomplete holdout")
    summary = _metrics(rows)
    report = dict(model=h, summary=summary, rows=rows, index_sha256=_hash(args.data / "index.json"))
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
    print(json.dumps(summary))


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("collect", "extract", "eval"))
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--head", type=Path)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--games", type=int, default=144)
    cli.add_argument("--seed", type=int, default=9750000)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    args = cli.parse_args()
    if args.mode == "collect":
        if args.games < 1 or args.seed < 0 or args.seed + args.games > 2**64:
            cli.error("invalid consequence holdout seed range")
        _collect(args)
    elif args.mode == "extract":
        _extract(args)
    else:
        _evaluate(args)


if __name__ == "__main__":
    _main()
