"""G0 首招后的配对终局。只读首轮夹具，按原生前缀去重，按原局种子自举。"""

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
P0 = ROOT / "target/v5-p0-feasibility"
OUT = ROOT / "target/v5-g0-impl"
DECKS = ROOT / "tcg_database/games/riftbound/decks/tournament"
PACK = Path(
    os.environ.get("TCG_PACK_PATH")
    or Path(os.environ.get("TCG_DATA_DIR", ROOT / "assets"))
    / "packs/riftbound/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak"
)
BOOT_SEED = 32026
BOOT_REPS = 10000
# 冻结首轮资产的来源校验。复用仅限同一批 V0、同一原始世界、同一教师配置。
P0_SHA = {
    "cases": "363e9335668870c763ed09b0e115da0b8424cbed9abd56e6e8153fdbde11a662",
    "terminal": "e04378362eca9a948c7faa5c9098886ce5a2640dad11e1e21026f734c717e578",
    "pack": "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3",
    "decks": "7f07b955acc96c96068e812315bae62b0156db98ff1e2388758f894bcaa0d739",
    "teacher": "bae93a306cb3c21674dbdc42cf53674bda9d2176a25a23373965c241dc203939",
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _decks(variant):
    return DECKS if variant == "base" else P0 / "decks" / variant


def _assets(cases, reuse):
    decks = hashlib.sha256()
    for var in sorted({v for (v, _), c in cases.items() if c["primary"]}):
        for path in sorted(_decks(var).glob("*.json")):
            decks.update(var.encode() + b"\0" + path.name.encode() + b"\0" + bytes.fromhex(_sha(path)))
    result = dict(
        cases=_sha(P0 / "relay_cases.json"),
        pack=_sha(PACK),
        decks=decks.hexdigest(),
        teacher=hashlib.sha256(
            Path(__file__).with_name("v5_p0_return.py").read_text(encoding="utf8").encode()
        ).hexdigest(),
    )
    if reuse:
        result["terminal"] = _sha(P0 / "terminal.jsonl")
        if result != P0_SHA:
            raise ValueError(f"首轮复用资产变化 {result}，请确认后使用 --no-reuse 全量新跑")
    return result


def _rows(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _signature(variant, seed, req, best):
    return json.dumps([variant, seed, req, [best]], separators=(",", ":"))


def _historical():
    results = {}
    for row in _rows(P0 / "terminal.jsonl"):
        if len(row["steps"]) != 1 or row["reps"] != 8:
            continue
        key = _signature(row["variant"], row["seed"], row["req"], row["steps"][0])
        winners = row["winners"]
        if row["id"] != key or key in results or len(winners) != 8 or not set(winners) <= {0, 1}:
            raise ValueError(f"无效的历史终局记录 {key}")
        results[key] = winners
    return results


def _collect(rows, cases, args):
    cohorts = defaultdict(dict)
    jobs = {}
    for r in rows:
        track, req, group = r["track"], r["req"], r["group"]
        if req not in args.req or args.tracks and track not in args.tracks or args.groups and group not in args.groups:
            continue
        key = r["variant"], r["seed"]
        c = cases[key]
        if not c["primary"]:
            continue
        for source in (r, r.get("action_rules", {}), r.get("opts", {}), r.get("options", {}), r.get("meta", {})):
            if source.get("payment_version", 0) != 0:
                raise ValueError("该续演只支持 V0，禁止跨支付版本复用")
        bucket = cohorts[track, req, group]
        if key in bucket:
            raise ValueError(f"重复搜索行 {track} {req} {group} {key}")
        t = c["trace"][req - 7]
        best = r["best"]
        if t["req"] != req or best not in t["actions"] or r["chosen"] is not (best in t["targets"]):
            raise ValueError(f"原生首招、请求或命中标记不匹配 {track} {req} {group} {key}")
        action = t["names"][t["actions"].index(best)].replace(c["field"], "paired-site")
        signature = _signature(*key, req, best)
        bucket[key] = dict(id=signature, action=action, chosen=r["chosen"], search_seed=r.get("search_seed"))
        jobs[signature] = c, req, best
    expected = {k for k, c in cases.items() if c["primary"]}
    if len(expected) != 50 or len({s for _, s in expected}) != 25:
        raise ValueError("需要完整的 25 对普通场和荒原夹具")
    tracks = args.tracks or sorted({track for track, _, _ in cohorts})
    if not tracks:
        raise ValueError("未读到符合条件的搜索结果")
    for track in tracks:
        for req in args.req:
            groups = args.groups or {g for tr, n, g in cohorts if tr == track and n == req}
            for group in set(groups) | {"A"}:
                current = cohorts.get((track, req, group), {})
                if current.keys() != expected:
                    raise ValueError(f"{track} {req} {group} 缺少 {len(expected - current.keys())} 个配对根")
    return cohorts, jobs


def _run(jobs, old, reps, assets, self_test):
    results = {}
    pools = {}
    ext = None
    for key, (c, req, best) in jobs.items():
        if key in old:
            winners, source = old[key], "p0_v0"
        else:
            if self_test:
                raise AssertionError("离线自检不应加载 DLL")
            if ext is None:
                import l1_local as lib
                from v5_p0_return import continuation

                ext = lib.local_bridge()
                assets["dll"] = _sha(Path(ext.__file__))
            variant = c["variant"]
            if variant not in pools:
                pools[variant] = ext.Feat4EnvPool(
                    str(PACK),
                    str(_decks(variant)),
                    reps,
                    known_to_viewer=True,
                    fold_equivalent_runes=False,
                    payment_version=0,
                    skip_forced=False,
                )
            winners = continuation(pools[variant], c, req, [best], reps)
            source = "fresh_v0"
        if len(winners) != reps or not set(winners) <= {0, 1}:
            raise ValueError(f"存在未终局样本 {key}")
        results[key] = dict(
            id=key,
            variant=c["variant"],
            seed=c["seed"],
            req=req,
            best=best,
            source=source,
            winners=winners,
            rate=winners.count(0) / reps,
        )
    return results


def _summary(cohorts, results, reps):
    # 每个自举簇保留该起点双场、对照组和同一组教师槽位，不把 200 局当独立世界。
    picks = np.random.default_rng(BOOT_SEED).integers(25, size=(BOOT_REPS, 25))
    rows = []
    pairs = []
    for (track, req, group), bucket in sorted(cohorts.items()):
        base = cohorts[track, req, "A"]
        paired = []
        for seed, variant in sorted((s, v) for v, s in bucket if v != "base"):
            normal, waste = bucket["base", seed], bucket[variant, seed]
            a, b = base["base", seed], base[variant, seed]
            choices = [normal, waste, a, b]
            if len({r["search_seed"] for r in choices}) > 1:
                raise ValueError(f"搜索种子未配对 {track} {req} {group} {seed}")
            refs = [results[r["id"]] for r in choices]
            paired.append([r["rate"] for r in refs])
            pairs.append(
                dict(
                    track=track,
                    req=req,
                    group=group,
                    seed=seed,
                    normal=normal,
                    waste=waste,
                    baseline_normal=a["id"],
                    baseline_waste=b["id"],
                )
            )
        normal, waste, a, b = np.asarray(paired).T
        changed = sum(bucket["base", s]["action"] != x["action"] for (v, s), x in bucket.items() if v != "base")
        direction = sum(bucket["base", s]["chosen"] and not x["chosen"] for (v, s), x in bucket.items() if v != "base")
        row = dict(
            track=track,
            req=req,
            group=group,
            pairs=25,
            games_per_side=25 * reps,
            normal_wins=round(normal.sum() * reps),
            waste_wins=round(waste.sum() * reps),
            first_action_flips=changed,
            target_direction_flips=direction,
            p0_reused_rows=sum(results[r["id"]]["source"] == "p0_v0" for r in bucket.values()),
        )
        for label, values in {
            "normal": normal,
            "waste": waste,
            "normal_minus_waste": normal - waste,
            "normal_vs_A": normal - a,
            "waste_vs_A": waste - b,
            "gap_vs_A": (normal - waste) - (a - b),
        }.items():
            lo, hi = np.quantile(values[picks].mean(1), [0.025, 0.975])
            row[label] = round(float(values.mean()), 10)
            row[label + "_lo"] = round(float(lo), 10)
            row[label + "_hi"] = round(float(hi), 10)
            if label not in ("normal", "waste"):
                # 使用整盘胜差的符号，避免非 8 槽续演中同一差值因浮点相减误判。
                wins = np.rint(values * reps)
                row[label + "_positive_seeds"] = int((wins > 0).sum())
                row[label + "_tied_seeds"] = int((wins == 0).sum())
                row[label + "_negative_seeds"] = int((wins < 0).sum())
        rows.append(row)
    return rows, pairs


def _old_rows(reqs):
    rows = []
    for req in reqs:
        for arm in ("A", "D2+"):
            for path in sorted((P0 / "p0").glob(f"{arm}_req{req}_q0_*.json")):
                rows.extend(dict(track="p0_control", **r) for r in json.loads(path.read_text(encoding="utf8")))
    return rows


def _self_check(summary, pairs, results):
    old = json.loads((P0 / "returns.json").read_text(encoding="utf8"))
    reference = {(r["group"], r["req"], r["variant"], r["seed"]): r["winners"] for r in old}
    for p in pairs:
        for side in ("normal", "waste"):
            run = results[p[side]["id"]]
            assert run["source"] == "p0_v0"
            assert run["winners"] == reference[p["group"] + ":0", p["req"], run["variant"], p["seed"]]
    with (P0 / "p0_funnel.csv").open(encoding="utf-8-sig") as src:
        expected = {(r["group"], int(r["req"]), r["variant"]): r for r in csv.DictReader(src) if r["q"] == "0"}
    for r in summary:
        for var, name in (("base", "normal"), ("waste", "waste")):
            check = expected[r["group"], r["req"], var]
            assert np.isclose(r[name], float(check["matched"]))
            assert r["first_action_flips"] == int(check["flips"])
            assert r["target_direction_flips"] == int(check["strict_flip"])


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="relay.jsonl")
    parser.add_argument("--bundle", action="store_true")
    parser.add_argument("--prefix", default="terminal")
    parser.add_argument("--req", nargs="+", type=int, choices=(7, 13), default=[7])
    parser.add_argument("--tracks", nargs="+")
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--no-reuse", action="store_true", help="禁用历史 V0 复用，组间相同前缀仍只跑一次")
    parser.add_argument("--self-test", action="store_true", help="离线比对首轮 A 和 D2+ 的配对终局")
    parser.add_argument("--dry-run", action="store_true", help="只检查分母与预计新增盘数，不加载扩展")
    args = parser.parse_args()
    directory = OUT.with_name("v5-g0-g1-bundle") if args.bundle else OUT
    if args.reps < 1 or args.self_test and (args.no_reuse or args.reps != 8):
        parser.error("每起点至少续演一盘，离线自检固定复用 8 盘历史")
    if any(Path(name).name != name or not name for name in (args.input, args.prefix)):
        parser.error("只接受 G0 目录内的文件名与前缀")
    fixtures = json.loads((P0 / "relay_cases.json").read_text(encoding="utf8"))
    cases = {(c["variant"], c["seed"]): c for c in fixtures}
    if args.self_test:
        inputs = _old_rows(args.req)
    else:
        source = (directory / args.input).read_bytes()
        inputs = [json.loads(line) for line in source.decode("utf-8-sig").splitlines() if line.strip()]
    cohorts, jobs = _collect(inputs, cases, args)
    reuse = not args.no_reuse and args.reps == 8
    assets = _assets(cases, reuse)
    if not args.self_test:
        assets["search_input"] = hashlib.sha256(source).hexdigest()
    old = _historical() if reuse else {}
    needed = len(jobs.keys() - old.keys())
    stats = dict(
        unique_prefixes=len(jobs),
        p0_unique=len(jobs) - needed,
        p0_games=(len(jobs) - needed) * args.reps,
        new_unique=needed,
        fresh_games=needed * args.reps,
        logical_games=50 * len(cohorts) * args.reps,
    )
    print(stats, flush=True)
    if args.dry_run:
        return
    results = _run(jobs, old, args.reps, assets, args.self_test)
    summary, pairs = _summary(cohorts, results, args.reps)
    if args.self_test:
        _self_check(summary, pairs, results)
    meta = dict(
        offline_check=args.self_test,
        sha256=assets,
        payment_version=0,
        known_to_viewer=True,
        fold_equivalent_runes=False,
        teacher="public tactical",
        temperature=0.65,
        epsilon=0.025,
        max_forced=64,
        teacher_slots=args.reps,
        bootstrap_seed=BOOT_SEED,
        bootstrap_samples=BOOT_REPS,
        units="fraction",
        reuse_p0=reuse,
        **stats,
    )
    prefix = "terminal_selftest" if args.self_test else args.prefix
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{prefix}.json").write_text(
        json.dumps(
            dict(meta=meta, summary=summary, pairs=pairs, rollouts=list(results.values())),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf8",
    )
    with (directory / f"{prefix}.csv").open("w", encoding="utf-8-sig", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    for r in summary:
        print(r["track"], r["req"], r["group"], r["normal_wins"], r["waste_wins"], r["normal_vs_A"], r["waste_vs_A"])


if __name__ == "__main__":
    _main()
