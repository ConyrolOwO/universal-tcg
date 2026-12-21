"""从公开响应和同构目标选择生成 V5 配对终局样本，按世界分离筛选与确认。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tcg_ai.common.features.batch import FEAT4_COLUMNS
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.training import ChainSupervisionDataset, ForkRankingSample, extract_leaf_with_masks
from tcg_ai.common.training.runtime import ROOT, bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.build_chain_datasets import (
    _chain_top_info,
    _find_contrasting_target_pair,
)
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_pairs import TACTICAL, _arm, _snapshot, arm_digest

RULES = Feat4Rules(True, True, 2)
CHAIN = FEAT4_COLUMNS["global"].index("is_chain_window")
SCORE = FEAT4_COLUMNS["global_player"].index("score")


def _public_source(obs, paths, ids, kind):
    p = paths[0]
    if p[0][1] in (5, 6, 7, 9, 15, 16, 17) and p[1][0] == 1:
        cid = int(obs["token_header"][int(p[1][1]), 4])
        if 0 <= cid < len(ids):
            return ids[cid]
    # 目标选择缺少主体指针时以公开链顶为准。不从隐藏区补身份。
    top = _chain_top_info(obs, ids)["top_card"]
    if top is None and kind == "target":
        return None
    return top


def _candidate(batch, ids, rng):
    obs = batch["observation"]
    paths = split_paths(batch["sequences"])
    verbs = [int(p[0, 1]) for p in paths]
    if 1 in verbs and obs["global"][0, CHAIN]:
        options = defaultdict(list)
        for i, v in enumerate(verbs):
            if v in (5, 6, 7, 9, 15, 16, 17):
                options[(v, int(paths[i][1, 1]))].append(i)
        if options:
            i = rng.choice(rng.choice(list(options.values())))
            top = _chain_top_info(obs, ids)
            return i, verbs.index(1), "response", top["top_own"]
    if len(paths) <= 96 and any(v in (5, 6, 7, 15, 16, 17, 21, 23, 24) for v in verbs):
        pair = _find_contrasting_target_pair(obs, batch["sequences"])
        if pair:
            i, j, _ = pair
            return i, j, "target", None
    return None


def _difference(outcomes, actor):
    a, b = outcomes
    if any(x["winner"] not in (0, 1) or x["error"] for arm in outcomes for x in arm):
        return {"complete": False}
    diffs = [int(x["winner"] == actor) - int(y["winner"] == actor) for x, y in zip(a, b, strict=True)]
    pos = diffs.count(1)
    neg = diffs.count(-1)
    k = pos + neg
    # 对独立确认世界作双侧精确配对检验，平局只进入收益分母。
    p = min(1.0, 2 * sum(math.comb(k, j) for j in range(min(pos, neg) + 1)) / 2**k)
    return {
        "complete": True,
        "delta": sum(diffs) / len(diffs),
        "n": len(diffs),
        "positive": pos,
        "negative": neg,
        "p": p,
    }


def _fork(pool, root, paths, seeds, actor):
    a, b = (_arm(pool, seeds, p, root) for p in paths)
    outcomes = [a[0], b[0]]
    return dict(seeds=seeds, results=outcomes, checksums=[a[1], b[1]], **_difference(outcomes, actor))


def _accepted(screen, confirm):
    return (
        screen["complete"]
        and confirm["complete"]
        and confirm["p"] <= 0.01
        and abs(confirm["delta"]) >= 0.25
        and screen["delta"] * confirm["delta"] > 0
    )


def _category(kind, own, better):
    if kind == "target":
        return "target_choice"
    if better:
        return "own_chain_benefit" if own else "hostile_save"
    return "self_counter_avoid" if own else "hostile_pass"


def _record(pool, batch, meta, ids, i, j, kind, own, args):
    root, _ = _snapshot(pool, 0)
    obs = batch["observation"]
    actor, req = map(int, obs["frames"][0, :2])
    paths = [p.tolist() for p in split_paths(batch["sequences"])]
    arms = [paths[i], paths[j]]
    source = _public_source(obs, arms, ids, kind)
    if not source:
        return None, None
    # 在任何续演发生前固定样本去向。分别预留未见构筑、未见主体牌种与新发牌。
    family_hold = int(hashlib.sha256(source.encode()).hexdigest()[:8], 16) % 5 == 0
    split = (
        "decks" if meta["deck_holdout"] else "family" if family_hold else "seen" if meta["seed"] % 11 == 0 else "train"
    )
    if args.training_only and split != "train":
        return None, None
    seed = meta["seed"]
    frame_id = f"p{seed}_r{req}"
    row = dict(
        **meta,
        frame_id=frame_id,
        split=split,
        subject=source,
        actor=actor,
        request=req,
        kind=kind,
        own_chain=own,
        arms=arms,
        root_sha256=root,
        accepted=False,
    )
    seeds = random.Random((seed << 20) + req).sample(range(1, 2**52), args.screen + args.confirm)
    screen = _fork(pool, root, arms, seeds[: args.screen], actor)
    row.update(screen=screen)
    if not screen["complete"] or abs(screen["delta"]) < args.screen_min / args.screen:
        return row, None
    confirm = _fork(pool, root, arms, seeds[args.screen :], actor)
    row.update(confirm=confirm)
    if not _accepted(screen, confirm):
        return row, None
    better = confirm["delta"] > 0
    cat = _category(kind, own, better)
    row.update(accepted=True, category=cat, preferred=0 if better else 1)
    win, lose = (i, j) if better else (j, i)

    def extract(n):
        return extract_leaf_with_masks(batch["sequences"], batch["masks"], n)

    sample = ForkRankingSample(
        frame_id, seed, cat, obs, *extract(win), *extract(lose), weight=min(1.0, abs(confirm["delta"]) * 2), margin=1.0
    )
    return row, sample


def _collect(args):
    ext = bridge(training=False)
    pool = ext.Feat4EnvPool(
        str(args.pack),
        str(args.decks),
        1 + max(args.screen, args.confirm),
        known_to_viewer=True,
        enable_privileged=True,
        use_deck_summary=True,
        **RULES.pool_kwargs(),
    )
    ids = pool.card_ids
    decks = pool.deck_ids
    order = list(range(len(decks)))
    random.Random(512407).shuffle(order)
    t0 = time.perf_counter()
    tally = Counter()
    samples = defaultdict(list)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "evidence.jsonl"
    if manifest.exists():
        raise FileExistsError(manifest)
    with manifest.open("x", encoding="utf8") as log:
        for g in range(args.games):
            seed = args.seed + g
            if args.training_only and (seed % 7 == 0 or seed % 11 == 0):
                tally["reserved_source"] += 1
                continue
            rng = random.Random(seed)
            deck_holdout = seed % 7 == 0
            d0, d1 = rng.sample(order[:8] if deck_holdout else order[8:], 2)
            game = (d0, d1, seed)
            pool.reset([game] * (1 + max(args.screen, args.confirm)), first_seat=seed % 2)
            history = []
            attempts = 0
            preferred = "target" if not args.response_only and seed % 4 == 0 else "response"
            for _ in range(640):
                batch = pool.observe_and_legal_batch([0], limit=4096)
                if batch["errors"]:
                    tally["bad_source"] += 1
                    break
                if (
                    len(batch["model_slots"])
                    and batch["exhaustive"][0]
                    and max(batch["observation"]["global_player"][:, SCORE]) >= args.min_score
                ):
                    candidate = _candidate(batch, ids, rng)
                    if candidate is not None and (
                        candidate[2] == preferred or (not args.response_only and len(history) > 220)
                    ):
                        i, j, kind, own = candidate
                        meta = dict(
                            seed=seed,
                            first_seat=seed % 2,
                            decks=[decks[d0], decks[d1]],
                            deck_holdout=deck_holdout,
                            history=history,
                            public_scores=batch["observation"]["global_player"][:, SCORE].tolist(),
                        )
                        try:
                            row, sample = _record(pool, batch, meta, ids, i, j, kind, own, args)
                        except (ValueError, RuntimeError) as exc:
                            if "改变了根观察" in str(exc):
                                raise
                            tally["unavailable"] += 1
                            log.write(json.dumps(dict(seed=seed, error=str(exc))) + "\n")
                            row = None
                        if row is not None:
                            attempts += 1
                            tally["screened"] += 1
                            tally["confirmed"] += int("confirm" in row)
                            log.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                            if sample is not None:
                                tally["accepted"] += 1
                                tally[sample.category] += 1
                                samples[row["split"]].append(sample)
                                break
                            if attempts >= args.candidates:
                                break
                action = pool.tactical_actions_for_slots([0], temperature=0.7, epsilon=0.05)
                history.append(np.asarray(action[0][1]).tolist())
                winners, errors = pool.step_resilient(action)
                if errors[0]:
                    tally["source_error"] += 1
                    break
                if winners[0] is not None:
                    break
            if (g + 1) % 10 == 0 or g + 1 == args.games:
                print(g + 1, round(time.perf_counter() - t0, 2), dict(tally), flush=True)
                log.flush()
    meta = dict(
        seed=args.seed,
        games=args.games,
        teacher=TACTICAL,
        action_rules=RULES.metadata(),
        screen=args.screen,
        confirm=args.confirm,
        min_score=args.min_score,
        response_only=args.response_only,
        training_only=args.training_only,
        screen_min=args.screen_min,
        counts=tally,
        elapsed=time.perf_counter() - t0,
    )
    for split, rows in samples.items():
        ChainSupervisionDataset(fork_samples=rows).save(args.out / split, extra_meta={**meta, "split": split})
    (args.out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


def _audit(row, stats):
    """合并时独立按逐世界结果重算标签，并核验教师、路径和配对世界。"""
    if not row.get("accepted") or len(row["arms"]) != 2 or row["arms"][0] == row["arms"][1]:
        raise ValueError("invalid accepted pair")
    if not stats["seed"] <= row["seed"] < stats["seed"] + stats["games"]:
        raise ValueError("source seed outside shard")
    seen = set()
    for name in ("screen", "confirm"):
        arm = row[name]
        seeds = arm["seeds"]
        if len(seeds) != stats[name] or len(set(seeds)) != len(seeds) or not seen.isdisjoint(seeds):
            raise ValueError("duplicate or missing worlds")
        seen.update(seeds)
        if len(arm["results"]) != 2 or any(len(result) != len(seeds) for result in arm["results"]):
            raise ValueError("world count mismatch")
        checksums = [
            arm_digest(row["root_sha256"], seeds, path, TACTICAL, result)
            for path, result in zip(row["arms"], arm["results"], strict=True)
        ]
        if checksums != arm["checksums"]:
            raise ValueError("counterfactual digest mismatch")
        recomputed = _difference(arm["results"], row["actor"])
        if any(arm[k] != v for k, v in recomputed.items()):
            raise ValueError("inconsistent outcomes")
    if abs(row["screen"]["delta"]) < stats["screen_min"] / stats["screen"] or not _accepted(
        row["screen"], row["confirm"]
    ):
        raise ValueError("pair did not pass independent confirmation")
    better = row["confirm"]["delta"] > 0
    if row["preferred"] != int(not better) or row["category"] != _category(row["kind"], row["own_chain"], better):
        raise ValueError("reversed label or category")


def _merge(args):
    if args.out.exists():
        raise FileExistsError("write to a new output to avoid replacing a frozen dataset")
    samples = defaultdict(list)
    seeds = set()
    evidence = {}
    totals = Counter()
    shards = {}
    roots = set()
    sources = set()
    for root in sorted(args.shards):
        stats = json.loads((root / "summary.json").read_text(encoding="utf8"))
        if stats["action_rules"] != RULES.metadata() or stats["teacher"] != TACTICAL:
            raise ValueError("rule or teacher mismatch")
        source = range(stats["seed"], stats["seed"] + stats["games"])
        if not sources.isdisjoint(source) or root.name in shards:
            raise ValueError("overlapping source games or shards")
        sources.update(source)
        shards[root.name] = stats
        totals.update(stats["counts"])
        with (root / "evidence.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                if not row.get("accepted"):
                    continue
                _audit(row, stats)
                if row["frame_id"] in evidence or row["root_sha256"] in roots:
                    raise ValueError("duplicate frame or public root")
                evidence[row["frame_id"]] = row
                roots.add(row["root_sha256"])
        for split in ("train", "seen", "family", "decks"):
            if not (root / split / "manifest.json").exists():
                continue
            for x in ChainSupervisionDataset.load(root / split).forks:
                row = evidence[x.frame_id]
                if x.source_seed != row["seed"] or x.source_seed in seeds or "own_pool" not in x.obs:
                    raise ValueError("duplicate or incomplete source")
                if row["split"] != split or row["category"] != x.category:
                    raise ValueError("invalid split or category")
                for k, path in enumerate((x.preferred_path, x.disfavored_path)):
                    if row["arms"][row["preferred"] ^ k] != path.tolist():
                        raise ValueError("changed ranked path")
                if x.margin != 1 or x.weight != min(1.0, abs(row["confirm"]["delta"]) * 2):
                    raise ValueError("changed supervision weight")
                seeds.add(x.source_seed)
                samples[split].append(x)
    if len(evidence) != len(seeds) or len(seeds) != totals["accepted"]:
        raise ValueError("missing accepted pair")

    def _set(split, key):
        return {
            s
            for r in evidence.values()
            if r["split"] == split
            for s in (r[key] if isinstance(r[key], list) else [r[key]])
        }

    if not _set("train", "decks").isdisjoint(_set("decks", "decks")):
        raise ValueError("held-out decks overlap training")
    if not _set("train", "subject").isdisjoint(_set("family", "subject")):
        raise ValueError("held-out subjects overlap training")
    meta = dict(
        sources=len(sources),
        shards=shards,
        counts=totals,
        teacher=TACTICAL,
        action_rules=RULES.metadata(),
        splits={k: dict(Counter(x.category for x in v)) for k, v in samples.items()},
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for split, rows in samples.items():
        ChainSupervisionDataset(fork_samples=rows).save(args.out / split, extra_meta={**meta, "split": split})
    (args.out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    (args.out / "accepted.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in evidence.values()), encoding="utf8"
    )
    print(json.dumps(meta, indent=2))


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--pack", type=Path)
    cli.add_argument("--decks", type=Path, default=ROOT / "tcg_database/games/riftbound/decks/tournament")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--shards", nargs="+", type=Path)
    cli.add_argument("--seed", type=int, default=8110000)
    cli.add_argument("--games", type=int, default=40)
    cli.add_argument("--screen", type=int, default=6)
    cli.add_argument("--screen-min", type=int, default=2)
    cli.add_argument("--confirm", type=int, default=32)
    cli.add_argument("--candidates", type=int, default=3)
    cli.add_argument("--min-score", type=int, default=5)
    cli.add_argument("--response-only", action="store_true", help="仅从可让过的响应窗口采集，与后续胜负无关")
    cli.add_argument("--training-only", action="store_true", help="补充训练数据时提前跳过预留发牌、构筑和主体牌种")
    args = cli.parse_args()
    if args.shards:
        _merge(args)
    else:
        if not args.pack or not 0 < args.screen_min <= args.screen or args.confirm < 16:
            cli.error("采集需要实包、有效初筛参数及至少 16 个独立确认世界")
        _collect(args)


if __name__ == "__main__":
    _main()
