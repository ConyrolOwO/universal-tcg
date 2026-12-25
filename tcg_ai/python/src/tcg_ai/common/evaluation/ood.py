"""V7 OOD 四局簇评测。默认 armB 自对，正式赛程为 94 套 × 12 簇 × 双席 × 双臂。"""

from __future__ import annotations

import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

import tcg_ai.common.evaluation.eval_common as common
from tcg_ai.common.checkpoint.weights import read_v4_config_from_safetensors, validate_action_rules_match

_ARMS = ("candidate", "baseline")
_OOD = common.DECKS.with_name("tournament-ood")


def _decks(folder: Path, expected: int) -> list[dict]:
    paths = sorted(folder.rglob("*.json"), key=lambda path: path.relative_to(folder).as_posix())
    if len(paths) != expected:
        raise ValueError(f"{folder}: expected {expected} decks, got {len(paths)}")
    decks = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        sections = data["deck"]["sections"]
        if (
            not data["deck_id"]
            or data["deck"]["game_id"] != "riftbound"
            or len(sections["legend"]) != 1
            or sections["legend"][0]["count"] != 1
        ):
            raise ValueError(f"invalid deck: {path}")
        decks.append(data)
    if len({d["deck_id"] for d in decks}) != expected:
        raise ValueError(f"duplicate deck_id in {folder}")
    return decks


def _pool(
    ext,
    pack,
    decks,
    envs,
    deck_summary,
    *,
    known_to_viewer: bool = True,
    enable_transition=False,
    synergy_kwargs=None,
):
    # 原生桥只读目录第一层。临时文件前缀固定索引，不改写赛事源文件。
    with tempfile.TemporaryDirectory(prefix="v7-ood-") as folder:
        for index, deck in enumerate(decks):
            common._write(Path(folder) / f"{index:03d}.json", deck)
        pool = ext.Feat4EnvPool(
            str(pack),
            folder,
            envs,
            known_to_viewer=known_to_viewer,
            use_deck_summary=deck_summary,
            **({"enable_transition": True} if enable_transition else {}),
            **(synergy_kwargs or {}),
            **common.RULES.pool_kwargs(),
        )
    common.RULES.check_pool(pool)
    ids = [d["deck_id"] for d in decks]
    if len(set(ids)) != len(ids) or ids != list(pool.deck_ids):
        raise ValueError("ambiguous or reordered deck IDs")
    # 构造器只查询主牌等计数区，另核对传奇与备牌，且在截取冒烟子集之前逐套启动原生对局。
    known = set(pool.card_ids)
    for index, deck in enumerate(decks):
        for entries in deck["deck"]["sections"].values():
            for card in entries:
                if card["card_id"] not in known:
                    raise ValueError(f"{ids[index]}: unknown card {card['card_id']}")
        pool.reset_slots([(0, index, (index + 1) % len(ids), index)])
    return pool


def _schedule(ood, rivals, clusters_per_deck: int, max_decks: int, *, development: bool) -> list[dict]:
    if not 1 <= max_decks <= len(ood) or not 1 <= clusters_per_deck <= 100_000:
        raise ValueError("expected 1..94 decks and 1..100000 clusters per deck")
    start = common.SEED_BASE + (common.DEV_OFFSET if development else 0)
    deals = []
    for index, deck in enumerate(ood[:max_decks]):
        for cluster in range(clusters_per_deck):
            opponent = (index * clusters_per_deck + cluster) % len(rivals)
            deals.append(
                {
                    "seed": start + index * 100_000 + cluster,
                    "deck": deck["deck_id"],
                    "legend": deck["deck"]["sections"]["legend"][0]["card_id"],
                    "rival_deck": rivals[opponent]["deck_id"],
                    "target": index,
                    "opponent": len(ood) + opponent,
                }
            )
    return deals


def _games(deals: list[dict]) -> list[dict]:
    games = []
    for idx, deal in enumerate(deals):
        d0, d1 = deal["target"], deal["opponent"]
        for seat, decks in enumerate(((d0, d1), (d1, d0))):
            for arm in _ARMS:
                games.append(dict(pair=idx, arm=arm, seat=seat, d0=decks[0], d1=decks[1], seed=deal["seed"], steps=0))
    return games


@torch.inference_mode()
def _play(pool, models, games, device):
    active: dict[int, dict] = {}
    cursor = 0
    while active or cursor < len(games):
        resets = []
        for slot in range(min(pool.num_envs, len(games))):
            if slot not in active and cursor < len(games):
                game = active[slot] = games[cursor]
                cursor += 1
                resets.append((slot, game["d0"], game["d1"], game["seed"]))
        if resets:
            pool.reset_slots(resets)
            for slot, *_ in resets:
                active[slot]["opening"] = common.arena._opening_digest(pool, slot)

        info = pool.active_actors()
        groups = defaultdict(list)
        for slot, actor in zip(info["slot_ids"].tolist(), info["actors"].tolist(), strict=True):
            if slot in active:
                game = active[slot]
                groups[game["arm"] if actor == game["seat"] else "rival"].append(slot)

        actions = []
        for role, slots in groups.items():
            chosen, errors, *_ = common.arena._choose_model_actions(
                pool,
                models[role],
                slots,
                greedy=True,
                decode_mode="step_greedy",
                temperature=0.0,
                limit=4096,
                beam_width=32,
                device=device,
                use_bf16=device.type == "cuda",
            )
            if errors:
                for slot in errors:
                    active[slot].update(error="observe_and_legal_batch", controller=role)
                return
            actions.extend(chosen)
        if len(actions) != len(active) or {slot for slot, _ in actions} != active.keys():
            raise RuntimeError("missing or duplicate action")
        winners, errors = pool.step_resilient(actions)
        failed = False
        for (slot, _), winner, error in zip(actions, winners, errors, strict=True):
            game = active[slot]
            game["steps"] += 1
            if error is not None:
                game["error"] = str(error)
                failed = True
            elif winner is not None:
                game["won"] = int(winner == game["seat"])
                del active[slot]
            elif game["steps"] >= 4096:
                game["cap"] = True
                failed = True
        if failed:
            return


def _summary(outcomes: list[list[list[int]]], *, ci: bool = False) -> dict[str, Any]:
    # [发牌簇, 席位, 两臂]，先在簇内求均值，再对同一行的配对净差重抽。
    values = np.asarray(outcomes, dtype=np.float64)
    cand, base = values.mean(axis=1).T
    flips = values[:, :, 0] - values[:, :, 1]
    diff = (cand - base) * 100
    result = {
        "clusters": len(values),
        "games_per_arm": 2 * len(values),
        "candidate_wins": int(values[:, :, 0].sum()),
        "baseline_wins": int(values[:, :, 1].sum()),
        "candidate_winrate": round(float(cand.mean()), 6),
        "baseline_winrate": round(float(base.mean()), 6),
        "net_pp": round(float(diff.mean()), 6),
        "flips": {"gain": int((flips > 0).sum()), "loss": int((flips < 0).sum()), "same": int((flips == 0).sum())},
    }
    if ci:
        for key, samples in (("candidate_ci95", cand), ("baseline_ci95", base), ("net_ci95_pp", diff)):
            result[key] = common.arena._bootstrap_cluster_ci95(samples, reps=common.REPS, seed=common.BOOT_SEED)
    return result


def _report(deals, games) -> dict:
    health = {}
    for arm in _ARMS:
        rows = [g for g in games if g["arm"] == arm]
        health[arm] = {
            "err": sum("error" in g for g in rows),
            "cap": sum("cap" in g for g in rows),
            "completed": sum("won" in g for g in rows),
        }
    report = {
        "scheduled_games": 4 * len(deals),
        "valid_games": sum(row["completed"] for row in health.values()),
        "error_games": sum(row["err"] for row in health.values()),
        "cap_games": sum(row["cap"] for row in health.values()),
        "arms": health,
    }
    if report["error_games"] or report["cap_games"]:
        return dict(report, valid=False, failures=[g for g in games if "error" in g or "cap" in g])

    expected = _games(deals)
    for row, spec in zip(games, expected, strict=True):
        if row.get("won") not in (0, 1) or any(row[key] != spec[key] for key in spec if key != "steps"):
            raise ValueError("unpaired or incomplete games")
    outcomes = []
    by_deck, by_legend = defaultdict(list), defaultdict(list)
    for idx, deal in enumerate(deals):
        cluster = []
        for seat in (0, 1):
            start = 4 * idx + 2 * seat
            cand, base = games[start : start + 2]
            if cand["opening"] != base["opening"]:
                raise ValueError(f"opening mismatch: seed {deal['seed']} seat {seat}")
            cluster.append([cand["won"], base["won"]])
        outcomes.append(cluster)
        by_deck[deal["deck"]].append(cluster)
        by_legend[deal["legend"]].append(cluster)
    return dict(
        report,
        valid=True,
        overall=_summary(outcomes, ci=True),
        per_deck={k: _summary(v) for k, v in by_deck.items()},
        by_legend={k: _summary(v) for k, v in by_legend.items()},
        outcomes=outcomes,
    )


def main(argv: list[str] | None = None) -> None:
    """执行 OOD 固定对手配对评测并写入 JSON

    Args:
        argv: 命令行参数。缺省读取进程参数。

    Raises:
        ValueError: 资产、卡表、种子或配对核验失败。
        RuntimeError: 对局出错或达到限步。
    """
    cli = common._parser(__doc__)
    cli.add_argument("--baseline-weights", type=Path, help="同席比较基线，缺省 armB_15gpuh")
    cli.add_argument("--opponent-weights", type=Path, help="对手控制器，缺省 armB_15gpuh")
    cli.add_argument("--clusters-per-deck", type=int, default=12)
    cli.add_argument("--max-decks", type=int, default=94)
    cli.add_argument(
        "--closed-decklist",
        action="store_true",
        help="开启闭表模式（known_to_viewer=False），在未曝光对手牌表条件下评测 OOD 泛化",
    )
    args = cli.parse_args(argv)
    ood = _decks(_OOD, 94)
    rivals = _decks(common.DECKS, 36)
    clusters, maximum = (1, 1) if args.smoke else (args.clusters_per_deck, args.max_decks)
    dev = (clusters, maximum) != (12, 94)
    deals = _schedule(ood, rivals, clusters, maximum, development=dev)
    games = _games(deals)
    args.num_envs = min(args.num_envs, len(games))
    device, files, ext, record = common._setup(args, ood=True)
    roles = (*_ARMS, "rival")
    for role in roles:
        validate_action_rules_match(files[role], common.RULES)
    configs = {k: read_v4_config_from_safetensors(files[k]) for k in roles}
    record.update(common.arena._decode_report("step_greedy", **configs))
    record["decklist_visibility"] = "closed" if args.closed_decklist else "open"
    record["primary_decode_metric"] = record.get("decode_mode", "step_greedy")
    synergy_kwargs = common._synergy_pool_kwargs(files["ood_pack"], configs, args, record)
    pool = _pool(
        ext,
        files["ood_pack"],
        ood + rivals,
        args.num_envs,
        any(c.use_deck_summary for c in configs.values()),
        known_to_viewer=not bool(args.closed_decklist),
        enable_transition=any(c.transition_dim for c in configs.values()),
        synergy_kwargs=synergy_kwargs,
    )
    table = common._table(pool, files, record)
    models = {role: common._controller(role, pool, files, table, device, record, cross_pack=True) for role in roles}

    record.update(
        development=dev,
        checked_ood=len(ood),
        checked_rivals=len(rivals),
        clusters_per_deck=clusters,
        scheduled_games=len(games),
        outcomes_axes=["deal", "seat", ["candidate", "baseline"]],
    )
    common._register(args.out_json, record, deals)
    start = time.monotonic()
    _play(pool, models, games, device)
    report = _report(deals, games)
    record.update(report, elapsed_seconds=round(time.monotonic() - start, 2))
    common._write(args.out_json, record)
    if not report["valid"]:
        raise RuntimeError(f"invalid panel: {args.out_json}")
    print(args.out_json, report["overall"], "err=0 cap=0", flush=True)


if __name__ == "__main__":
    main()
