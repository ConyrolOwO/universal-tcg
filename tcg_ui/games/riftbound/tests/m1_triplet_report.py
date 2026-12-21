"""从 M1 三档同开局记录生成逐卡组报告与推荐表"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from tcg_ui.games.riftbound.backend.agents.deck_search import DIRECT
from tcg_ui.games.riftbound.backend.agents.m1_search import SEARCH_LEVELS
from tcg_ui.games.riftbound.backend.config import load_config

_STANDARD = "m1_standard"
_DEEP = "m1_deep"
_NAMES = {DIRECT: "直选", _STANDARD: "标准", _DEEP: "深度"}
_CANDIDATES = (DIRECT, _DEEP)
_DECK_COUNT = 36
_CYCLES = 6
_FDR = 0.05
_OPENING = ("decks", "seed", "first", "target", "cycle", "round")
_COUNTS = ("group", "round", "seed", "cycle", "first", "target", "winner", "steps", "searches", "changes", "sims")


def _check_game(row, decks):
    """先排除坏行，防止档位、席位或实际模拟数对不上。"""
    if not isinstance(row, dict) or any(type(row.get(k)) is not int or row[k] < 0 for k in _COUNTS):
        raise ValueError("对局缺少非负整数记录")
    group = row["group"]
    if row["target"] > 1 or row["first"] != 0 or row["winner"] > 1 or row["cycle"] >= _CYCLES:
        raise ValueError(f"第 {group} 组的先手、被测席、胜者或轮次无效")
    pair = row.get("decks")
    if (
        not isinstance(pair, (tuple, list))
        or len(pair) != 2
        or pair[0] == pair[1]
        or any(not isinstance(slug, str) or slug not in decks for slug in pair)
    ):
        raise ValueError(f"第 {group} 组须使用两套不同的已知赛事牌表")
    if not row["steps"] or not row["changes"] <= row["searches"] <= row["steps"]:
        raise ValueError(f"第 {group} 组的步数或改招次数异常")

    mode = row.get("mode")
    if not isinstance(mode, str) or mode not in _NAMES or "seat" not in row:
        raise ValueError(f"第 {group} 组的档位或搜索席位无效")
    if mode == DIRECT:
        if row["seat"] is not None or row["searches"] or row["sims"]:
            raise ValueError(f"第 {group} 组的直选局须双方均直选")
    else:
        if type(row["seat"]) is not int or row["seat"] != row["target"]:
            raise ValueError(f"第 {group} 组只有被测一席可使用搜索")
        if row["sims"] != row["searches"] * math.prod(SEARCH_LEVELS[mode]):
            raise ValueError(f"第 {group} 组的{_NAMES[mode]}档实际模拟次数不匹配")


def _triplets(decks, rows):
    """按全局组号配对，校验种子、同开局、对手覆盖及每个有向对阵的先后手。"""
    if len(decks) != _DECK_COUNT:
        raise ValueError(f"评测清单须覆盖 {_DECK_COUNT} 套赛事牌组")
    groups = defaultdict(dict)
    for row in rows:
        _check_game(row, decks)
        group = groups[row["group"]]
        if row["mode"] in group:
            raise ValueError(f"第 {row['group']} 组有重复档位")
        group[row["mode"]] = row

    by_deck = defaultdict(list)
    seeds = set()
    cycles = defaultdict(set)
    first_counts = Counter()
    for number, group in groups.items():
        if group.keys() != _NAMES.keys():
            raise ValueError(f"第 {number} 组三档未跑齐")
        direct = group[DIRECT]
        for mode in SEARCH_LEVELS:
            row = group[mode]
            if any(direct[k] != row[k] for k in _OPENING):
                raise ValueError(f"第 {number} 组三档开局或分片不一致")
            if not row["changes"] and (row["winner"], row["steps"]) != (direct["winner"], direct["steps"]):
                raise ValueError(f"第 {number} 组的{_NAMES[mode]}档未改招却出现胜者或步数变化")
        if direct["seed"] in seeds:
            raise ValueError(f"第 {number} 组与其他组的种子重复")
        seeds.add(direct["seed"])

        seat = direct["target"]
        slug, opponent = direct["decks"][seat], direct["decks"][1 - seat]
        pair = slug, opponent
        if direct["cycle"] in cycles[pair]:
            raise ValueError(f"第 {number} 组的对阵轮次重复")
        cycles[pair].add(direct["cycle"])
        first_counts[pair] += seat == direct["first"]
        by_deck[slug].append(group)

    for slug in decks:
        for opponent in decks:
            if slug == opponent:
                continue
            pair = slug, opponent
            if len(cycles[pair]) != _CYCLES or first_counts[pair] != _CYCLES // 2:
                raise ValueError(f"{slug} 对 {opponent} 的轮次或先后手不全")
    return by_deck


def _paired_p(gains, losses):
    """仅在胜负不同的配对中，算零假设下候选档至少翻胜这么多局的概率。"""
    n = gains + losses
    return sum(math.comb(n, wins) for wins in range(gains, n + 1)) / (1 << n)


def _adjust_bh(tests):
    """所有牌组的两个方向一起校正。逆序取最小值使同一 p 值的结果一致。"""
    ranked = sorted(tests, key=lambda t: t["p"])
    q = 1.0
    for rank in range(len(ranked), 0, -1):
        test = ranked[rank - 1]
        q = min(q, test["p"] * len(ranked) / rank)
        test["q"] = q


def _summary(groups, *, testing):
    """三档胜局均从被测席统计，翻胜和翻负固定以同开局的标准档为参照。"""
    levels = {}
    for mode in _NAMES:
        first = second = gains = losses = changes = searches = 0
        for group in groups:
            row = group[mode]
            seat = row["target"]
            won = row["winner"] == seat
            baseline = group[_STANDARD]["winner"] == seat
            first += won and row["first"] == seat
            second += won and row["first"] != seat
            gains += won and not baseline
            losses += baseline and not won
            changes += row["changes"]
            searches += row["searches"]
        levels[mode] = dict(
            wins=first + second,
            first_wins=first,
            second_wins=second,
            gains=gains,
            losses=losses,
            changes=changes,
            searches=searches,
            p=_paired_p(gains, losses) if testing and mode != _STANDARD else None,
            q=None,
        )
    return dict(groups=len(groups), levels=levels)


def _pick(levels):
    eligible = [mode for mode in _CANDIDATES if levels[mode]["q"] <= _FDR]
    if not eligible:
        return _STANDARD, "两档均未显著优于标准"
    if len(eligible) == 1:
        choice = eligible[0]
        return choice, f"{_NAMES[choice]}显著优于标准"
    if levels[DIRECT]["wins"] == levels[_DEEP]["wins"]:
        return DIRECT, "两档都显著优于标准，胜局相同选直选"
    choice = max(eligible, key=lambda mode: levels[mode]["wins"])
    return choice, f"两档都显著优于标准，{_NAMES[choice]}胜局更多"


def _report(decks, rows):
    """校验全部同开局记录后统一选档，返回 Markdown、工作台推荐表和实测页数据。"""
    by_deck = _triplets(decks, rows)
    cards = [
        dict(id=slug, name=decks[slug][0], **_summary(by_deck[slug], testing=True))
        for slug in sorted(decks, key=lambda slug: (decks[slug][0], slug))
    ]
    _adjust_bh(card["levels"][mode] for card in cards for mode in _CANDIDATES)
    table = {}
    for card in cards:
        card["default_budget"], card["reason"] = _pick(card["levels"])
        slug = card["id"]
        table[slug] = [decks[slug][1], card["default_budget"]]

    totals = _summary([group for batch in by_deck.values() for group in batch], testing=False)
    dashboard = dict(games=3 * totals["groups"], groups=totals["groups"], decks=cards, totals=totals)
    return _markdown(dashboard), table, dashboard


def _markdown(dashboard):
    cards = dashboard["decks"]
    n = dashboard["groups"]
    per_deck = cards[0]["groups"]
    counts = Counter(card["default_budget"] for card in cards)
    totals = dashboard["totals"]["levels"]
    delta = totals[_STANDARD]["wins"] - totals[DIRECT]["wins"]
    deep_delta = totals[_DEEP]["wins"] - totals[_STANDARD]["wins"]
    lowest_q = min(c["levels"][k]["q"] for c in cards for k in _CANDIDATES)
    lines = [
        "# M1* Pure-B 三档同开局实测",
        "",
        f"共 {len(cards)} 套牌、{n:,} 组配对、{dashboard['games']:,} 局。"
        f"每套牌与其余 {len(cards) - 1} 套牌各打 {_CYCLES} 组，"
        f"合计 {per_deck} 组，先手和后手各 {per_deck // 2} 组。"
        "每组固定双方牌表、席位、先手和发牌种子。只改变被测一方的档位，对手始终直选。",
        "",
        f"默认标准 {counts[_STANDARD]} 套，直选 {counts[DIRECT]} 套，深度 {counts[_DEEP]} 套。",
        "",
        "## 整体胜负",
        "",
        f"标准相对直选翻胜 {totals[DIRECT]['losses']} 局，翻负 {totals[DIRECT]['gains']} 局，净胜变化 {delta:+d} 局，"
        f"胜率变化 {100 * delta / n:+.2f} 个百分点。",
        "",
        f"深度相对标准翻胜 {totals[_DEEP]['gains']} 局，翻负 {totals[_DEEP]['losses']} 局，净胜变化"
        f" {deep_delta:+d} 局，"
        f"胜率变化 {100 * deep_delta / n:+.2f} 个百分点。下表的改招指搜索结果与该步的模型首选不同。",
        "",
        "| 档位 | 胜局 / 总局 | 胜率 | 先手胜局 | 后手胜局 | 改招 / 搜索步 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, stats in totals.items():
        actions = f"{stats['changes']:,}/{stats['searches']:,}" if mode != DIRECT else "—"
        lines.append(
            f"| {_NAMES[mode]} | {stats['wins']:,}/{n:,} | {stats['wins'] / n:.2%} | "
            f"{stats['first_wins']:,}/{n // 2:,} | {stats['second_wins']:,}/{n // 2:,} | {actions} |"
        )
    lines += [
        "",
        "## 分卡组默认档位",
        "",
        f"各卡组对标准档的比较中，最低校正值 q 为 {lowest_q:.6g}。"
        f"切换档位的门槛为 q ≤ {_FDR:g}。整体增益不能说明每套牌都有同样的增益。",
        "",
        f"各档均列出 {per_deck} 组中的胜局数，括号内依次为先手和后手的胜局数。净胜为同开局的胜局数之差。",
        "",
        "| 牌组 | 直选 | 标准 | 深度 | 标准较直选净胜 | 深度较标准净胜 | 默认 | 依据 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for card in cards:
        stats = card["levels"]
        scores = " | ".join(f"{s['wins']}（{s['first_wins']}，{s['second_wins']}）" for s in stats.values())
        baseline = stats[_STANDARD]["wins"]
        lines.append(
            f"| {card['name']} | {scores} | {baseline - stats[DIRECT]['wins']:+d} | "
            f"{stats[_DEEP]['wins'] - baseline:+d} | {_NAMES[card['default_budget']]} | {card['reason']} |"
        )

    lines += [
        "",
        "## 替代标准档的证据",
        "",
        "以下以标准档为参照。翻胜表示同一开局中标准输、候选赢，翻负表示标准赢、候选输。"
        "只在两档胜负不同的开局上做单侧精确配对二项检验，计算候选档优于标准的证据。无胜负翻转时 p 记为 1。",
        "",
        f"将 {len(cards)} 套牌的 {2 * len(cards)} 项检验一起做 Benjamini–Hochberg 校正，q 为校正后的 p 值。"
        f"只在 q ≤ {_FDR:g} 时改用候选档。两档都通过时取胜局较多的一档，持平选直选。判定使用未舍入数值。",
        "",
        "保留标准表示当前样本不足以支持改档。结果适用于本次牌表、预算和直选对手，对手也启用搜索时的表现仍需单独测试。",
        "",
        "| 牌组 | 候选档 | 翻胜 | 翻负 | 净胜 | 先手净胜 | 后手净胜 | p | q |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for card in cards:
        baseline = card["levels"][_STANDARD]
        for mode in _CANDIDATES:
            stats = card["levels"][mode]
            lines.append(
                f"| {card['name']} | {_NAMES[mode]} | {stats['gains']} | {stats['losses']} | "
                f"{stats['gains'] - stats['losses']:+d} | {stats['first_wins'] - baseline['first_wins']:+d} | "
                f"{stats['second_wins'] - baseline['second_wins']:+d} | {stats['p']:.6g} | {stats['q']:.6g} |"
            )
    return "\n".join(lines) + "\n"


def _checked_decks(cfg, manifest, *, check_model):
    fingerprints = json.loads(manifest.read_text(encoding="utf-8"))
    decks = {}
    for path in cfg.tournament_decks_dir.glob("*.json"):
        data = path.read_bytes()
        deck = json.loads(data)
        slug = deck["deck_id"]
        if slug != path.stem or slug in decks:
            raise ValueError(f"牌组标识重复或与文件名不匹配，{path.name}")
        decks[slug] = (deck["deck"]["name"], hashlib.sha256(data).hexdigest())
    if fingerprints["decks"] != {slug: digest for slug, (_, digest) in decks.items()}:
        raise ValueError("评测牌表与当前赛事牌表不一致")
    if fingerprints["levels"] != {mode: list(budget) for mode, budget in SEARCH_LEVELS.items()}:
        raise ValueError("评测预算与当前搜索档位不一致")
    if check_model:
        with cfg.weights_path.open("rb") as stream:
            if fingerprints["model"] != hashlib.file_digest(stream, "sha256").hexdigest():
                raise ValueError("评测模型与当前权重不一致")
    return decks


def _read_games(paths):
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def _publish(path, text):
    """同目录原子替换，避免工作台热更新时读取尚未写完的表。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="\n", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    """校验 M1 三档完整对照并生成报告，可同时发布实测页数据和推荐表"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, nargs="+", required=True, help="一个或多个 JSONL 或 JSONL.GZ 对局文件")
    parser.add_argument("--manifest", type=Path, required=True, help="评测时使用的牌表、档位与模型指纹")
    parser.add_argument("--report", type=Path, required=True, help="逐卡组 Markdown 报告")
    parser.add_argument("--dashboard", type=Path, help="工作台实测页数据")
    parser.add_argument("--table", type=Path, help="核对权重指纹后发布推荐表")
    args = parser.parse_args()
    decks = _checked_decks(load_config(), args.manifest, check_model=args.table is not None)
    report, table, dashboard = _report(decks, _read_games(args.games))
    _publish(args.report, report)
    if args.dashboard:
        _publish(args.dashboard, json.dumps(dashboard, ensure_ascii=False, indent=2) + "\n")
    if args.table:
        _publish(args.table, json.dumps(table, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
