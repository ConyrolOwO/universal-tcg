"""合成 36 套同开局记录，复核 M1 的三档配对、检验与发布，不运行模型"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections import Counter
from itertools import islice
from types import SimpleNamespace

import pytest

from . import m1_triplet_report as report

_DIRECT, _STANDARD, _DEEP = "step_greedy", "m1_standard", "m1_deep"
_DECKS = {f"d{i:02d}": (f"牌组 {i:02d}", f"hash{i}") for i in range(36)}


def _games():
    """每档共同赢最后 50 组，另让部分候选赢指定数量，以验证单双档达标及校正。"""
    extra = {"d00": (14, 0), "d01": (0, 13), "d02": (12, 13), "d03": (11, 11), "d04": (5, 0)}
    group = 0
    for slug in _DECKS:
        direct, deep = extra.get(slug, (0, 0))
        for opponent in _DECKS:
            if slug == opponent:
                continue
            for cycle in range(6):
                target = cycle % 2
                idx = group % 210
                base = dict(
                    group=group,
                    round=group // 35,
                    cycle=cycle,
                    first=0,
                    target=target,
                    seed=10000 + group,
                    decks=[opponent, slug] if target else [slug, opponent],
                    steps=10,
                )
                # d05 只让标准赢 9 组，验证单侧检验方向没有取反。
                for mode, bonus, sims in (
                    (_DEEP, deep, 64),
                    (_DIRECT, direct, 0),
                    (_STANDARD, 9 if slug == "d05" else 0, 16),
                ):
                    won = idx >= 160 or idx < bonus
                    yield dict(
                        **base,
                        mode=mode,
                        seat=target if sims else None,
                        searches=int(bool(sims)),
                        sims=sims,
                        changes=int(won != (idx >= 160 or idx < direct)),
                        winner=target if won else 1 - target,
                    )
                group += 1


def test_paired_exact_binomial_and_bh():
    """精确检验包含观察值本身，BH 对并列值应用同一个校正结果"""
    assert report._paired_p(0, 0) == 1
    assert report._paired_p(3, 1) == 5 / 16
    assert report._paired_p(1, 3) == 15 / 16
    assert report._paired_p(10, 0) == 1 / 1024
    tests = [{"p": p} for p in (0.03, 0.01, 1.0, 0.03, 0.032)]
    report._adjust_bh(tests)
    assert [t["q"] for t in tests] == pytest.approx([0.04, 0.04, 1.0, 0.04, 0.04])


def test_full_report_uses_target_seat_and_corrected_threshold():
    """全量覆盖两席，候选均相对标准，只有校正后显著的差异可改档"""
    text, table, data = report._report(_DECKS, _games())
    assert data["games"] == 22680 and data["groups"] == data["totals"]["groups"] == 7560
    assert len(data["decks"]) == 36 and all(c["groups"] == 210 for c in data["decks"])
    assert Counter(level for _, level in table.values()) == {_STANDARD: 32, _DIRECT: 2, _DEEP: 2}
    assert [table[f"d0{i}"][1] for i in range(6)] == [_DIRECT, _DEEP, _DEEP, _DIRECT, _STANDARD, _STANDARD]
    for card in data["decks"]:
        assert table[card["id"]] == [_DECKS[card["id"]][1], card["default_budget"]]
        assert card["reason"] in text
        assert card["levels"][_STANDARD]["q"] is None
        assert card["levels"][_STANDARD]["p"] is None
    levels = data["decks"][0]["levels"]
    assert levels[_DIRECT]["gains"] == 14 and levels[_DIRECT]["losses"] == 0
    assert levels[_DIRECT]["first_wins"] == levels[_DIRECT]["second_wins"] == 32
    # 第二、第三项均为 2**-13，第三项的校正值更小，需要回传至第一项。
    assert levels[_DIRECT]["p"] == 2**-14 and levels[_DIRECT]["q"] == 72 * 2**-13 / 3
    assert levels[_STANDARD]["changes"] == 14 and levels[_STANDARD]["searches"] == 210
    borderline = data["decks"][4]["levels"][_DIRECT]
    assert borderline["p"] < 0.05 < borderline["q"]
    assert data["decks"][5]["levels"][_DEEP]["losses"] == 9
    totals = data["totals"]["levels"]
    assert all(s["p"] is None and s["q"] is None for s in totals.values())
    assert totals[_STANDARD]["wins"] == 36 * 50 + 9
    assert totals[_DIRECT]["gains"] == 42 and totals[_DIRECT]["losses"] == 9
    assert "标准相对直选翻胜 9 局，翻负 42 局" in text
    assert "72 项检验" in text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sims": 16}, "模拟次数"),
        ({"changes": 2}, "改招次数"),
        ({"changes": 0}, "未改招"),
        ({"winner": 0, "changes": 0, "steps": 8}, "未改招"),
        ({"seat": 1}, "被测一席"),
        ({"first": 1}, "先手"),
        ({"target": 1, "seat": 1}, "开局"),
        ({"decks": ["d00", "d02"]}, "开局"),
        ({"decks": ["d00", "d00"]}, "赛事牌表"),
        ({"decks": ["d00", "other"]}, "赛事牌表"),
        ({"round": 1000}, "分片"),
        ({"seed": 12345}, "开局"),
        ({"cycle": 6}, "轮次"),
        ({"group": True}, "整数"),
        ({"mode": "old"}, "档位"),
    ],
)
def test_inconsistent_game_is_rejected(change, message):
    """拒绝预算、开局、被测席或未改招轨迹不一致的数据"""
    deep, direct, standard = islice(_games(), 3)
    with pytest.raises(ValueError, match=message):
        report._report(_DECKS, [dict(deep, **change), direct, standard])


def test_pairing_and_schedule_must_be_complete():
    """拒绝缺局、重复种子、重复轮次、缺少对手或单边先手"""
    rows = list(islice(_games(), 6))
    for invalid, message in [
        (rows[1:], "三档未跑齐"),
        ([*rows, rows[0]], "重复档位"),
        ([*rows[:3], *[dict(r, seed=10000) for r in rows[3:]]], "种子重复"),
        ([*rows[:3], *[dict(r, cycle=0) for r in rows[3:]]], "轮次重复"),
        ([dict(rows[1], seat=0), rows[0], rows[2]], "双方均直选"),
        (islice(_games(), 22677), "轮次或先后手"),
    ]:
        with pytest.raises(ValueError, match=message):
            report._report(_DECKS, invalid)
    whole = iter(_games())
    for _ in range(3):
        next(whole)
    shifted = [dict(r, target=1, decks=["d01", "d00"], seat=1 if r["seat"] is not None else None) for r in rows[:3]]
    with pytest.raises(ValueError, match="先后手"):
        report._report(_DECKS, shifted + list(whole))
    with pytest.raises(ValueError, match="36 套"):
        report._report({}, [])


def test_cli_checks_fingerprints_before_publishing(tmp_path, monkeypatch):
    """无权重也能重算报告，发布时必须额外匹配权重，失败保持旧表"""
    folder = tmp_path / "decks"
    folder.mkdir()
    hashes = {}
    for slug, (name, _) in _DECKS.items():
        payload = json.dumps({"deck_id": slug, "deck": {"name": name}}).encode()
        (folder / f"{slug}.json").write_bytes(payload)
        hashes[slug] = hashlib.sha256(payload).hexdigest()
    weights = tmp_path / "fake-weights"
    cfg = SimpleNamespace(tournament_decks_dir=folder, weights_path=weights)
    monkeypatch.setattr(report, "load_config", lambda: cfg)
    manifest = tmp_path / "manifest.json"
    fingerprints = dict(decks=hashes, levels=report.SEARCH_LEVELS, model=hashlib.sha256(b"fixture").hexdigest())
    manifest.write_text(json.dumps(fingerprints))
    parts = [tmp_path / "a.jsonl", tmp_path / "b.jsonl.gz"]
    with parts[0].open("w", encoding="utf-8") as left, gzip.open(parts[1], "wt", encoding="utf-8") as right:
        for i, row in enumerate(_games()):
            print(json.dumps(row), file=left if i % 2 else right)
    dashboard = tmp_path / "api" / "page.json"
    markdown = tmp_path / "report.md"
    table = tmp_path / "recommendations.json"
    argv = ["report", "--games", *parts, "--manifest", manifest, "--report", markdown, "--dashboard", dashboard]
    monkeypatch.setattr(sys, "argv", list(map(str, argv)))
    report.main()
    assert json.loads(dashboard.read_text(encoding="utf8"))["games"] == 22680
    assert "22,680" in markdown.read_text(encoding="utf8")
    sys.argv.extend(["--table", str(table)])
    table.write_text("old")
    weights.write_bytes(b"other")
    with pytest.raises(ValueError, match="权重"):
        report.main()
    assert table.read_text() == "old"
    weights.write_bytes(b"fixture")
    report.main()
    assert json.loads(table.read_text())["d01"] == [hashes["d01"], _DEEP]
    for key, message in (("decks", "牌表"), ("levels", "搜索档位")):
        manifest.write_text(json.dumps({**fingerprints, key: {}}))
        with pytest.raises(ValueError, match=message):
            report.main()
