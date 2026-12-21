"""校验 V5 双席赛程、原始逐局结果和权重身份，导出对战索引及分构筑统计。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path


@lru_cache
def _sha(p):
    with p.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def _check(k, ok, note):
    if not ok:
        raise ValueError(f"{k}: {note}")


def _pairtest(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (1 << n))


def _identity(w):
    p = Path(str(w).replace(chr(92), "/"))
    return p.parent.name + "_" + p.name.split(".")[0].replace("rnad_", "")


def _verify(file, root, strict, holdout_root=None):
    p = file.relative_to(root).as_posix()
    m = re.fullmatch(r"(.+)_u(\d+)_vs_(.+)_v(\d+)_(\d+)_(\d+)\.json", file.name)
    if not m or m[1] != file.parent.name:
        raise ValueError(p)
    stage, step, ref, ver, seed, rounds = m.groups()
    step, ver, seed, rounds = map(int, (step, ver, seed, rounds))
    r = _read(file)
    _check(p, (r["payment_version"], r["seed"], r["rounds"]) == (ver, seed, rounds), "label vs actual")
    _check(p, _identity(r["weights"][0]) == f"{stage}_u{step:06d}", "primary snapshot")
    _check(
        p,
        r["suppress"] == [ver == 2] * 2 and r["action_rules"]["suppress_basic_runes"] == (ver == 2),
        "rune projection",
    )
    _check(
        p,
        r["decoder"] == "step_greedy" and r["bf16"] and r["action_rules"]["fold_equivalent_runes"],
        "decoder or rules",
    )
    if strict:
        for w, sha in zip(r["weights"], r["sha256"], strict=True):
            weight = Path(str(w).replace(chr(92), "/"))
            _check(p, _sha(weight) == sha, weight)
    decks = r["deck_ids"]
    games = r["games"]
    n = len(decks)
    _check(p, len(games) == r["n"] == rounds * n and n == len(set(decks)) == 36, "rounds")
    rng = random.Random(seed)
    paired = Counter()
    wins = Counter()
    losses = Counter()
    for cycle in range(rounds):
        ids = list(range(n))
        rng.shuffle(ids)
        for j in range(n // 2):
            pair = cycle * n // 2 + j
            a, b = ids[2 * j : 2 * j + 2]
            count = 0
            for seat in (0, 1):
                g = games[2 * pair + seat]
                _check(
                    p,
                    (g["pair"], g["d0"], g["d1"], g["new_seat"], g["seed"]) == (pair, a, b, seat, seed + 127 * pair),
                    "schedule",
                )
                _check(p, g["winner"] in (0, 1) and int(g["winner"] == seat) == g["won"], "outcome")
                _check(
                    p,
                    sum(sum(role.get(k, 0) for k in ("greedy", "forced", "wide")) for role in g["roles"]) == g["steps"],
                    "request totals",
                )
                (wins if g["won"] else losses)[decks[(a, b)[seat]]] += 1
                count += g["won"]
            paired[count] += 1
    _check(p, all(wins[d] + losses[d] == rounds for d in decks), "per deck")
    _check(p, [paired[i] for i in (0, 1, 2)] == r["pair_0_1_2"], "paired totals")
    _check(p, r["wins"] == sum(wins.values()) and r["rate"] == r["wins"] / len(games), "summary")
    label = f"{stage}_u{step:06d}"
    hp = (holdout_root or root) / stage / f"holdout_{label}.json"
    h = _read(hp)["summary"] if hp.is_file() else None
    row = dict(
        stage=stage,
        update=step,
        opponent=ref,
        actual_opponent=_identity(r["weights"][1]),
        known=r["known"],
        version=ver,
        views="/".join(r["views"]),
        seed=seed,
        games=len(games),
        wins=r["wins"],
        rate=r["rate"],
        low=r["ci95"][0],
        high=r["ci95"][1],
        double_win=paired[2],
        split=paired[1],
        double_loss=paired[0],
        exact_p=_pairtest(paired[2], paired[0]),
        tactical=h["overall_bidirectional_hits"] if h else None,
        response=h["response_direction_flip"]["bidirectional_hits"] if h else None,
        target=h["target_choice_flip"]["hits"] if h else None,
        net_requests=sum(y.get("greedy", 0) + y.get("wide", 0) for y in r["roles"]),
        resp_total=r["roles"][0].get("response_windows", 0),
        responded=r["roles"][0].get("responses", 0),
        response_opp_total=r["roles"][1].get("response_windows", 0),
        responded_opp=r["roles"][1].get("responses", 0),
        elapsed=r["elapsed"],
        sha256=r["sha256"][0],
        opponent_sha256=r["sha256"][1],
        relative=p,
        holdout=Path(os.path.relpath(hp, root)).as_posix() if h else "",
        file_sha256=_sha(file),
    )
    by_deck = [dict(relative=p, deck=d, wins=wins[d], games=rounds, rate=wins[d] / rounds) for d in decks]
    return row, by_deck, (r["pack_sha256"], r["emb_sha256"], r["dll_sha256"], tuple(decks))


def _csv(p, rows):
    with p.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--holdout-root", type=Path)
    cli.add_argument("--out", type=Path, required=True, help="在输入目录之外新建报告目录")
    cli.add_argument("--strict", action="store_true", help="重新核对所有本地快照字节")
    args = cli.parse_args()
    out = args.out
    for source in (args.root, args.holdout_root):
        if source is not None and out.resolve().is_relative_to(source.resolve()):
            cli.error("--out 不能位于输入目录内")
    if out.exists():
        cli.error("--out 必须是尚不存在的新目录")
    rows = []
    decks = []
    assets = set()
    for p in sorted(args.root.glob("*/*_u0*_vs_*_v?_*.json")):
        row, by_deck, keys = _verify(p, args.root, args.strict, args.holdout_root)
        rows.append(row)
        decks.extend(by_deck)
        assets.add(keys)
    if not rows or len(assets) != 1:
        raise ValueError("missing results or different engine assets")
    out.mkdir(parents=True)
    _csv(out / "duels.csv", rows)
    _csv(out / "duels_decks.csv", decks)
    report = dict(
        strict=args.strict,
        count=len(rows),
        games=sum(row["games"] for row in rows),
        inputs=next(iter(assets)),
        duels=rows,
    )
    with (out / "duels.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(len(rows), "runs", report["games"], "games", "strict", args.strict)


if __name__ == "__main__":
    _main()
