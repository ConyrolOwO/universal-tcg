"""用小型对照组验证 M1 搜索评测的配对、去重和推荐门槛。"""

from __future__ import annotations

import pytest

from .m1_deck_arena import _panel, _schedule
from .m1_deck_report import _confirmed, _pairs, _report, _review, _timing_stats


def test_timing_compares_identical_positions_and_retains_incomplete_search():
    """串行耗时不丢弃未跑满的样本，拒绝重复、缺档和换局面"""
    rows = [
        dict(deck=deck, mode=mode, actual=mode, seed=1, step=2, ms=ms, sims=sims, changed=False)
        for deck, ms in (("a", 10), ("b", 20))
        for mode, sims in (("step_greedy", 0), ("m1_standard", 16), ("m1_deep", 64))
    ]
    rows[-1]["sims"] = 32
    stats = _timing_stats(rows, {"a", "b"})
    assert stats["m1_deep"] == dict(samples=2, median_ms=15.0, p95_ms=20, complete=1, changed=0)
    assert stats["m1_standard"]["complete"] == 2
    for invalid in (rows[:-1], [*rows, rows[0]], [*rows[:-1], dict(rows[-1], seed=2)]):
        with pytest.raises(ValueError):
            _timing_stats(invalid, {"a", "b"})


def _game(level="step_greedy", seat=None, winner=0, **changes):
    row = dict(
        mode=level,
        seat=seat,
        winner=winner,
        first=0,
        decks=["a", "b"],
        seed=1,
        steps=64,
        searches=int(seat is not None),
        changes=int(seat is not None),
        sims={"step_greedy": 0, "m1_standard": 16, "m1_deep": 64}[level],
    )
    return {**row, **changes}


def _opening():
    return [_game(), _game("m1_standard", 0), _game("m1_standard", 1, 1), _game("m1_deep", 0, 1), _game("m1_deep", 1)]


def test_schedule_covers_both_seats_and_rotates_opponents():
    """每轮覆盖所有牌组，复核对每个新对手都有先后手"""
    decks = [str(i) for i in range(36)]
    seen = set()
    for idx in range(35):
        games = _schedule(decks, 11, idx)
        assert sorted(i for game in games for i in game[:2]) == list(range(len(decks)))
        for a, b, _ in games:
            assert frozenset((a, b)) not in seen
            seen.add(frozenset((a, b)))
    assert _panel(decks, ["2"], ["3", "4"], 9) == [(2, 3, 9), (3, 2, 10), (2, 4, 11), (4, 2, 12)]
    with pytest.raises(ValueError):
        _panel(decks, ["2"], ["2"], 9)


def test_report_does_not_count_both_profiles_as_independent_baselines():
    """按被测席位核算翻胜和翻负，拒绝缺项和重复计数"""
    screen = _opening()
    pairs = _pairs(screen, screen=True)
    assert len(pairs) == 4
    assert [(p.slug, p.base, p.won) for p in pairs] == [
        ("a", True, True),
        ("b", False, True),
        ("a", True, False),
        ("b", False, False),
    ]
    for rows in (screen[:-1], screen[1:], screen + [screen[2]], [*screen[:-1], dict(screen[-1], sims=60)]):
        with pytest.raises(ValueError):
            _pairs(rows, screen=True)
    decks = {"a": ("甲", "aa"), "b": ("乙", "bb")}
    with pytest.raises(ValueError, match="先后手"):
        _report(decks, screen, [])
    _, partial, snapshot = _report(decks, screen, [], interim=True)
    assert snapshot["interim"] and all(row[1] == "step_greedy" for row in partial.values())
    screen.extend([dict(r, first=1) for r in screen])
    body, table, dashboard = _report(decks, screen, [])
    assert dashboard["screen_games"] == 10 and dashboard["validation_games"] == 0
    assert {r["id"]: r["screen"]["m1_standard"]["wins"] for r in dashboard["decks"]} == {"a": 2, "b": 2}
    assert all(not r["validation"] for r in dashboard["decks"])
    assert table == {"a": ["aa", "step_greedy"], "b": ["bb", "step_greedy"]}
    assert "共 10 局" in body and "标准 | 2/4 | 4/4 | 2 | 0" in body
    with pytest.raises(ValueError, match="种子重复"):
        _report(decks, screen, _opening()[:2])


def test_default_requires_fresh_paired_validation():
    """只凭初筛、少量对手或未改招的轨迹差异都不能自动切换档位"""
    selected = [_pairs(_opening(), screen=True)[1]]
    rows = []
    for opponent in range(6):
        for first in (0, 1):
            control = _game(first=first, decks=[str(opponent), "b"], seed=10 + opponent)
            search = _game(
                "m1_standard",
                1,
                first=first,
                decks=control["decks"],
                seed=control["seed"],
                winner=int(opponent < 2 and opponent == first),
            )
            rows.extend([control, search])
    assert not _confirmed(selected, _pairs(rows[:-2], screen=False))
    assert _confirmed(selected, _pairs(rows, screen=False))
    rows[1]["changes"] = 0
    assert not _confirmed(selected, _pairs(rows, screen=False))


def _review_games(opponent, level, seed, first, net=1, *, batch=100, drift=False):
    group = dict(decks=[opponent, "b"], first=first, seed=seed, round=batch)
    return [_game(winner=int(net < 0), **group), _game(level, 1, int(net > 0), changes=int(not drift), **group)]


def test_review_excludes_unbalanced_batches_without_cross_round_pairing():
    """旧对手、漂移和跨轮单边记录不改变已完整复核的先后手成绩"""
    selected = [_pairs(_opening(), screen=True)[1]]
    level = "m1_standard"
    rows = [
        *_review_games("a", level, 2, 0),
        *_review_games("a", level, 3, 1),
        *_review_games("c", level, 4, 1, -1),
        *_review_games("c", level, 5, 0),
        *_review_games("c", level, 6, 0, batch=101),
        *_review_games("c", level, 7, 1, batch=102),
        *_review_games("d", level, 8, 0),
        *_review_games("d", level, 9, 1, drift=True),
        *_review_games("e", level, 10, 0),
        *_review_games("e", level, 11, 1),
        *_review_games("e", level, 12, 1),
    ]
    stats = _review(selected, _pairs(rows, screen=False))
    assert stats == _review(selected, _pairs(reversed(rows), screen=False))
    assert stats["games"] == 2 and stats["excluded"] == 9 and stats["opponents"] == 1
    assert stats["base_wins"] == stats["wins"] == 1
    assert stats["first_net"] == -1 and stats["second_net"] == 1
    assert stats["drift"] == 0 and stats["reason"] == "有效新对手不足 6 个"


def test_report_uses_validated_scores_to_choose_between_qualified_levels():
    """复核表和选档采用相同分母，排除的胜局不能压过实际领先的档位"""
    decks = {slug: (slug, slug) for slug in "abcdefgh"}
    screen = []
    for left, right in ("ab", "cd", "ef", "gh"):
        for first in (0, 1):
            opening = _opening()
            opening[-1]["winner"] = 1
            screen.extend(dict(row, decks=[left, right], first=first) for row in opening)
    validation = []
    for level, seed, gains in (("m1_standard", 20, 3), ("m1_deep", 40, 2)):
        for i, opponent in enumerate("cdefgh"):
            for first in (0, 1):
                validation.extend(_review_games(opponent, level, seed + i, first, int(i < gains and first == i % 2)))
    # 深度在旧对手上多两场翻胜，纳入这两场就会错误地将其列为默认档。
    validation.extend(_review_games("a", "m1_deep", 60, 0))
    validation.extend(_review_games("a", "m1_deep", 61, 1))
    body, table, dashboard = _report(decks, screen, validation)
    checked = next(deck["validation"] for deck in dashboard["decks"] if deck["id"] == "b")
    assert all(stats["passed"] and stats["games"] == 12 and stats["opponents"] == 6 for stats in checked.values())
    assert checked["m1_deep"]["excluded"] == 2 and checked["m1_deep"]["wins"] == 2
    assert checked["m1_standard"]["wins"] == 3 and checked["m1_standard"]["excluded"] == 0
    assert table["b"][1] == "m1_standard"
    assert "| b | 深度 | 6 | 0/12 | 2/12 | 2 | 0 | 12/12 | +1 | +1 | 2 | 通过试用门槛 |" in body


def test_review_requires_nonnegative_results_for_each_starting_position():
    """总净增达到两场时仍需单独检查先后手是否亏损"""
    selected = [_pairs(_opening(), screen=True)[1]]
    for losing_first, reason in ((1, "先手净损失"), (0, "后手净损失")):
        rows = []
        for i, opponent in enumerate("cdefgh"):
            for first in (0, 1):
                net = -int(i == 0) if first == losing_first else int(i < 3)
                rows.extend(_review_games(opponent, "m1_standard", 20 + i, first, net))
        stats = _review(selected, _pairs(rows, screen=False))
        assert stats["first_net"] + stats["second_net"] == 2
        assert not stats["passed"] and stats["reason"] == reason
