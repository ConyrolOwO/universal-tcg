"""校验 M1 对局记录，按同一开局比较固定搜索与直选，输出逐卡组报告和部署候选。"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass

from tcg_ui.games.riftbound.backend.agents.deck_search import DIRECT
from tcg_ui.games.riftbound.backend.agents.m1_search import SEARCH_LEVELS

_NAMES = {DIRECT: "直选", "m1_standard": "标准", "m1_deep": "深度"}


@dataclass(frozen=True)
class _Pair:
    """只改变本席预算的一组对照

    Attributes:
        slug: 被评估的牌组。
        opponent: 对手牌组。
        level: 受测档位。
        first: 被评估的一方是否先手。
        base: 直选是否获胜。
        won: 搜索是否获胜。
        searches: 进入搜索的主行动数。
        changes: 搜索改变首选的次数。
        drift: 搜索未改招但局长或胜者不同。
        round_id: 同一复核批次的先后手共用的轮次编号。
    """

    slug: str
    opponent: str
    level: str
    first: bool
    base: bool
    won: bool
    searches: int
    changes: int
    drift: bool
    round_id: int | None = None


def _pairs(rows, *, screen):
    """核对开局、席位、模拟次数与控制组，拒绝缺局、重复配对和不完整搜索。"""
    by_game = defaultdict(dict)
    for r in rows:
        mode, seat = r["mode"], r["seat"]
        if r["winner"] not in (0, 1) or r["first"] not in (0, 1) or len(r["decks"]) != 2 or r["steps"] <= 0:
            raise ValueError("无效的对局")
        if mode == DIRECT:
            if seat is not None or r["searches"] or r["sims"]:
                raise ValueError("对照组必须双方直选")
        elif mode in SEARCH_LEVELS and seat in (0, 1):
            w, n = SEARCH_LEVELS[mode]
            if r["sims"] != w * n * r["searches"]:
                raise ValueError("实际模拟次数不匹配")
        else:
            raise ValueError("无效的档位或席位")
        if not 0 <= r["changes"] <= r["searches"] <= r["steps"]:
            raise ValueError("改招次数异常")
        group = by_game[(tuple(r["decks"]), r["seed"], r["first"])]
        if (mode, seat) in group:
            raise ValueError("对局重复")
        group[mode, seat] = r
    result = []
    for (decks, _, first), group in by_game.items():
        control = group.pop((DIRECT, None), None)
        if not control or not group:
            raise ValueError("对照组缺少配对")
        if screen and set(group) != {(mode, seat) for mode in SEARCH_LEVELS for seat in (0, 1)}:
            raise ValueError("筛选对局不全")
        for (level, seat), r in group.items():
            drift = not r["changes"] and (r["steps"], r["winner"]) != (control["steps"], control["winner"])
            result.append(
                _Pair(
                    decks[seat],
                    decks[1 - seat],
                    level,
                    first == seat,
                    control["winner"] == seat,
                    r["winner"] == seat,
                    r["searches"],
                    r["changes"],
                    drift,
                    r.get("round"),
                )
            )
    return result


def _net(pairs):
    return sum(int(p.won) - int(p.base) for p in pairs if not p.drift)


def _review(screen, validation, *, interim=False):
    """按同一批有效对照计算复核成绩和试用门槛，避免选档时引入旧对手或单边数据。"""
    old = {p.opponent for p in screen}
    batches = defaultdict(list)
    for p in validation:
        if p.opponent not in old and p.opponent != p.slug and not p.drift:
            batches[p.opponent, p.round_id].append(p)
    paired = []
    for batch in batches.values():
        # 不跨轮补齐缺失的先后手，也不按记录返回顺序挑选其中几局。
        if sum(p.first for p in batch) * 2 == len(batch):
            paired.extend(batch)
    opponents = {p.opponent for p in paired}
    improvements = sum(_net(p for p in paired if p.opponent == opp) > 0 for opp in opponents)
    first_net = _net(p for p in paired if p.first)
    second_net = _net(p for p in paired if not p.first)

    reason = ""
    if interim:
        reason = "阶段记录，暂不选档"
    elif _net(screen) <= 0:
        reason = "主测试未净增胜局"
    elif len(opponents) < 6:
        reason = "有效新对手不足 6 个"
    elif first_net + second_net < 2:
        reason = "复核净增不足 2 局"
    elif improvements < 2:
        reason = "净增胜局的对手不足 2 个"
    elif first_net < 0:
        reason = "先手净损失"
    elif second_net < 0:
        reason = "后手净损失"

    return dict(
        **_stats(paired),
        opponents=len(opponents),
        first_net=first_net,
        second_net=second_net,
        excluded=len(validation) - len(paired),
        passed=not reason,
        reason=reason or "通过试用门槛",
    )


def _confirmed(screen, validation):
    return _review(screen, validation)["passed"]


def _stats(rows):
    return dict(
        games=len(rows),
        base_wins=sum(p.base for p in rows),
        wins=sum(p.won for p in rows),
        gains=sum(not p.base and p.won for p in rows),
        losses=sum(p.base and not p.won for p in rows),
        changes=sum(p.changes for p in rows),
        searches=sum(p.searches for p in rows),
        drift=sum(p.drift for p in rows),
    )


def _table_row(stats):
    if not stats["games"]:
        return "— | — | — | — | —"
    return "{base_wins}/{games} | {wins}/{games} | {gains} | {losses} | {changes}/{searches}".format(**stats)


def _timing_stats(rows, decks):
    """核对每副牌的三档计时来自同一局面，统计串行决策延迟及足额模拟次数。"""
    samples = defaultdict(dict)
    positions = {}
    for row in rows:
        slug, mode = row["deck"], row["mode"]
        position = row["seed"], row["step"]
        if slug not in decks or mode not in _NAMES or slug in samples[mode]:
            raise ValueError("计时样本重复或不属于当前测试清单")
        if positions.setdefault(slug, position) != position or not math.isfinite(row["ms"]) or row["ms"] <= 0:
            raise ValueError("计时局面或耗时异常")
        samples[mode][slug] = row
    timing = {}
    for mode in _NAMES:
        if samples[mode].keys() != set(decks) or not decks:
            raise ValueError("计时未覆盖每副牌的三个档位")
        batch = samples[mode].values()
        values = sorted(row["ms"] for row in batch)
        target = math.prod(SEARCH_LEVELS[mode]) if mode != DIRECT else 0
        timing[mode] = dict(
            samples=len(values),
            median_ms=round(statistics.median(values), 1),
            p95_ms=round(values[math.ceil(0.95 * len(values)) - 1], 1),
            complete=sum(row["actual"] == mode and row["sims"] == target for row in batch),
            changed=sum(row["changed"] for row in batch),
        )
    return timing


def _review_summary(level, screen_by_deck, pairs):
    """按有效对照汇总同一复核批次，定向加测另计。"""
    by_slug = defaultdict(list)
    for p in pairs:
        if p.level == level:
            by_slug[p.slug].append(p)
    groups = [_review(screen_by_deck[slug, level], rows) for slug, rows in by_slug.items()]
    fields = ("games", "wins", "base_wins", "gains", "losses", "excluded")
    totals = {key: sum(g[key] for g in groups) for key in fields}
    totals["decks"] = sum(g["games"] > 0 for g in groups)
    totals["positive"] = sum(g["wins"] > g["base_wins"] for g in groups)
    totals["negative"] = sum(g["wins"] < g["base_wins"] for g in groups)
    return totals


def _report(decks, raw, extra, *, supplement=None, interim=False):
    supplement = supplement or []
    screen = _pairs(raw, screen=True)
    primary = _pairs(extra, screen=False)
    if {g["seed"] for g in extra} & {g["seed"] for g in supplement}:
        raise ValueError("定向加测与复核种子重复")
    verify = primary + _pairs(supplement, screen=False)
    if {g["seed"] for g in raw} & {g["seed"] for g in extra + supplement}:
        raise ValueError("复核与筛选种子重复")
    if set(p.slug for p in screen) != set(decks):
        raise ValueError("筛选未覆盖当前赛事牌组")
    if any(p.slug not in decks or p.opponent not in decks for p in verify):
        raise ValueError("复核中存在未知赛事牌组")
    by_slug = defaultdict(list)
    checked = defaultdict(list)
    for p in screen:
        by_slug[p.slug, p.level].append(p)
    for p in verify:
        checked[p.slug, p.level].append(p)
    for rows in by_slug.values():
        if not interim and sum(p.first for p in rows) * 2 != len(rows):
            raise ValueError("缺少先后手对照")
    reviews = {key: _review(by_slug[key], rows, interim=interim) for key, rows in checked.items()}
    recommended = {}
    n_review = len(extra) + len(supplement)
    dashboard = dict(screen_games=len(raw), validation_games=n_review, interim=interim, decks=[])
    lines = [
        "# M1* Pure-B 分卡组实战记录",
        "",
        f"共 {len(raw) + n_review} 局，含 {len(raw)} 局主测试和 {n_review} 局独立复核。"
        "主测试每个开局打五局。先由双方直选，再依次给两席中的一席启用标准或深度搜索，对面始终直选。"
        "两席共用同一场直选基线，因此表中两组对照不能相加当作独立样本。",
        "",
        "## 同开局胜负",
        "",
        "分数均为胜局数 / 总局数。负转胜、胜转负都以被测卡组的视角统计。改招按搜索动作与该步 M1 直选动作的差异计数。",
        "",
        "| 搜索档 | 直选 | 搜索 | 负转胜 | 胜转负 | 改招 / 搜索步 | 排除差异后净增 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for level in SEARCH_LEVELS:
        sample = [p for p in screen if p.level == level]
        lines.append(f"| {_NAMES[level]} | {_table_row(_stats(sample))} | {_net(sample):+d} |")
    if primary:
        dashboard["supplement_games"] = len(supplement)
        dashboard["comparison"] = {}
        lines += [
            "",
            "## 换对手后的表现",
            "",
            f"下表汇总 {len(extra)} 局换对手复核，排除同一轮内先后手未配齐或存在批次差异的样本。"
            "各档只与本档同开局的直选比较。"
            + (f"另有 {len(supplement)} 局定向加测，只用于下方逐卡组复核和选档。" if supplement else ""),
            "",
            "| 搜索档 | 直选 | 搜索 | 净增 | 负转胜 | 胜转负 | 收益 / 持平 / 退步的卡组数 | 排除组数 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for level in SEARCH_LEVELS:
            t = _review_summary(level, by_slug, primary)
            dashboard["comparison"][level] = t
            if not t["games"]:
                continue
            flat = t["decks"] - t["positive"] - t["negative"]
            lines.append(
                f"| {_NAMES[level]} | {t['base_wins']}/{t['games']} | {t['wins']}/{t['games']} | "
                f"{t['wins'] - t['base_wins']:+d} | {t['gains']} | {t['losses']} | "
                f"{t['positive']} / {flat} / {t['negative']} | {t['excluded']} |"
            )
    lines += [
        "",
        "## 每副牌的主测试",
        "",
        ("本次为阶段记录，未纳入尚未完整换先手的第二轮，不据此更新默认档位。" if interim else "同一对阵交换先手。")
        + "样本领先一栏在胜局相同时优先计算量小的档位，仅用于筛选。工作台默认值需额外通过下表的复核。",
        "",
        "| 牌组 | 对手 | 直选 | 标准 | 深度 | 样本领先 | 工作台默认 |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for slug in sorted(decks, key=lambda k: decks[k][0]):
        rows = {level: by_slug[slug, level] for level in SEARCH_LEVELS}
        base = next(iter(rows.values()))
        score = {DIRECT: sum(p.base for p in base), **{key: sum(p.won for p in r) for key, r in rows.items()}}
        winner = max(score, key=score.get)
        validation = {key: reviews[slug, key] for key in SEARCH_LEVELS if (slug, key) in reviews}
        eligible = {
            key: (stats["wins"] - stats["base_wins"]) / stats["games"]
            for key, stats in validation.items()
            if stats["passed"]
        }
        pick = max(eligible, key=eligible.get, default=DIRECT)
        recommended[slug] = [decks[slug][1], pick]
        names = [decks[k][0] for k in sorted({p.opponent for p in base})]
        dashboard["decks"].append(
            dict(
                id=slug,
                name=decks[slug][0],
                opponents=names,
                default_budget=pick,
                screen={key: _stats(r) for key, r in rows.items()},
                validation=validation,
            )
        )
        opponents = "、".join(names)
        scores = " | ".join(f"{value}/{len(base)}" for value in score.values())
        lines.append(f"| {decks[slug][0]} | {opponents} | {scores} | {_NAMES[winner]} | {_NAMES[pick]} |")
    lines += [
        "",
        "## 换对手复核",
        "",
        "每个开局只改变被测一席。工作台试用门槛为主测试净增胜局，复核覆盖至少六个新对手且均打过先后手，复核净增至少两局，至少对两个对手有净收益，先后手分开计算均无净损失。未达门槛则保留直选。此门槛用于决定是否值得增加等待时间，不能证明统计显著或全局最优。",
        "",
        "复核表与选档都只统计主测试未遇到的新对手。排除无改招但轨迹不同的对照后，同轮同对手的先后手数量必须相等，"
        "否则该轮对这位对手的对照全部排除。排除数按开局对照组计。"
        "两个档位均达标时，优先选有效对照中胜率提升更大的档位，持平时选标准。",
        "",
        "| 牌组 | 档位 | 有效对手 | 直选 | 搜索 | 负转胜 | 胜转负 | 改招 / 搜索步 |"
        " 先手净胜 | 后手净胜 | 排除组数 | 复核结论 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for (slug, key), stats in sorted(reviews.items()):
        net = f"{stats['first_net']:+d} | {stats['second_net']:+d}" if stats["games"] else "— | —"
        lines.append(
            f"| {decks[slug][0]} | {_NAMES[key]} | {stats['opponents']} | {_table_row(stats)} | "
            f"{net} | {stats['excluded']} | {stats['reason']} |"
        )
    drift = [p for p in screen + verify if p.drift]
    lines += [
        "",
        "## 适用范围",
        "",
        "- 主测试中每套牌的对手和种子有限。复核单独报告，避免用定向样本抬高整体胜率。",
        "- 搜索只用于可结束回合且存在非产费选择的主行动。"
        "标准为 2 个世界各 8 次，深度为 4 个世界各 16 次。离线评测跑满模拟数，工作台另有单步时间保护。",
        f"- 使用公开视角原生引擎和批量 BF16 推理。不同批次可能在相近得分间产生差异。"
        f"共有 {len(drift)} 组无改招但步数或胜者不同，其中 {sum(p.base != p.won for p in drift)} 组胜者不同。"
        "主测试胜负表保留原始结果，复核表与选档排除这些差异。",
        "- 卡组默认值仅对相同赛事牌表文件生效。未测、自组或牌表变更后默认直选，手动选择优先。",
        "",
    ]
    return "\n".join(lines), recommended, dashboard
