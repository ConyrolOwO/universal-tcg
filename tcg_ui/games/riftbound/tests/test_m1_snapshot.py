"""仅从归档复查 M1 默认档，不加载模型或运行对局。"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from tcg_ui.games.riftbound.backend.agents.m1_search import SEARCH_LEVELS

from .m1_deck_report import _pairs, _report, _timing_stats
from .m1_triplet_arena import SHARDS, schedule
from .m1_triplet_report import _read_games
from .m1_triplet_report import _report as _triplet_report

_REPO = Path(__file__).resolve().parents[1]
_DOCS = Path(os.environ.get("TCG_DATA_DIR", "")) / "replays/riftbound/regression/m1-search"
_DIGESTS = {
    "manifest.json": "a72f2b522f36589530db221f3aab4b3075be6ce0ab6bd5581a4b757747fffd49",
    "4090-2/screen.jsonl": "384705b9882bb3b50b083f533d5003fc12403cd38ba57883e8a4e3f6e587386f",
    "4090-2/review.jsonl": "0e85972d4129c50814d21c20f09c0b9cae3c226a6437225f9b38f9fe5caa2a15",
    "4090-2/supplement.jsonl": "020c8fd60523895aec60020fa3376d418cb4edc2f4334d65acf1d096b59efa38",
    "4090-2/latency.jsonl": "a7b00de7db7091b9176945d1cdfa03b2ca0b005a643a8d8debddd35d64daec2f",
    "4090-2/dashboard.json": "ce049644675e875f7efbda11e3ef4f66e6bfe8722357162490f4218b5de264e9",
    "triplets/games.jsonl.gz": "9b4b3f3eb037151599cb2a271965d51f05602456a8855ee0546b9e3cce100e3c",
    "triplets/results.md": "ccea1d288869d3b6a5979b7eb59a124fcbc1c1998679299054f080512dbacaf2",
}


@pytest.fixture(scope="module", autouse=True)
def _verify_archive():
    if not os.environ.get("TCG_DATA_DIR") or not _DOCS.is_dir():
        pytest.skip("本机未安装 M1 档位复核数据集")
    for rel, sha in _DIGESTS.items():
        assert hashlib.sha256((_DOCS / rel).read_bytes()).hexdigest() == sha


_GAMES = _DOCS / "4090-2"


def _read(name):
    return [json.loads(line) for line in (_GAMES / name).read_text(encoding="utf8").splitlines()]


def test_server_campaign_coverage():
    """主测试每副牌有三位对手，全量复核的每档另有七位新对手，均交换先手"""
    slugs = json.loads((_DOCS / "manifest.json").read_text(encoding="utf8"))["decks"]
    screen = _pairs(_read("screen.jsonl"), screen=True)
    review = _pairs(_read("review.jsonl"), screen=False)
    assert len(screen) == len(slugs) * 2 * 3 * len(SEARCH_LEVELS)
    assert len(review) == len(slugs) * 2 * 7 * len(SEARCH_LEVELS)
    for slug in slugs:
        old = {p.opponent for p in screen if p.slug == slug}
        fresh = {p.opponent for p in review if p.slug == slug}
        assert len(old) == 3 and len(fresh) == 7
        assert not old & fresh and slug not in old | fresh
        for pairs, opponents in ((screen, old), (review, fresh)):
            observed = Counter((p.level, p.opponent, p.first) for p in pairs if p.slug == slug)
            expected = Counter((level, opp, first) for level in SEARCH_LEVELS for opp in opponents for first in (0, 1))
            assert observed == expected


def test_archived_report_matches_first_campaign():
    """历史结果和基准计时仍可从首轮原始记录复算"""
    dashboard = json.loads((_GAMES / "dashboard.json").read_text(encoding="utf8"))
    manifest = json.loads((_DOCS / "manifest.json").read_text(encoding="utf8"))
    decks = {r["id"]: (r["name"], manifest["decks"][r["id"]]) for r in dashboard["decks"]}
    assert set(decks) == set(manifest["decks"])
    _, _, expected = _report(decks, _read("screen.jsonl"), _read("review.jsonl"), supplement=_read("supplement.jsonl"))
    expected["timing"] = _timing_stats(_read("latency.jsonl"), decks)
    assert expected == dashboard
    assert expected["timing"] == json.loads(
        (_REPO / "frontend/public/m1-search-timing.json").read_text(encoding="utf8")
    )


def test_triplet_schedule():
    """所有分片均含 36 套牌，三档用同一组开局，每套牌和每个对手先后手各三次"""
    decks = sorted(json.loads((_DOCS / "manifest.json").read_text(encoding="utf8"))["decks"])
    games = []
    for shard in range(SHARDS):
        plan = list(schedule(decks, shard))
        assert plan == list(schedule(list(reversed(decks)), shard))
        assert sorted(row["decks"][row["target"]] for row in plan) == decks
        assert sum(row["target"] for row in plan) == 18
        games.extend(plan)
    assert len(games) == len({row["group"] for row in games}) == len({row["seed"] for row in games}) == 7560
    observed = Counter((r["decks"][r["target"]], r["decks"][1 - r["target"]], r["target"]) for r in games)
    assert observed == {(a, b, seat): 3 for a in decks for b in decks if a != b for seat in (0, 1)}


def test_report_and_deployed_defaults_match_games():
    """从完整的三档对照记录重算实测页和部署表，核对与赛程一致"""
    dashboard = json.loads((_REPO / "frontend/public/m1-search.json").read_text(encoding="utf8"))
    manifest = json.loads((_DOCS / "manifest.json").read_text(encoding="utf8"))
    decks = {r["id"]: (r["name"], manifest["decks"][r["id"]]) for r in dashboard["decks"]}
    assert set(decks) == set(manifest["decks"])
    assert dashboard["groups"] == 7560 and dashboard["games"] == 22680
    path = _DOCS / "triplets" / "games.jsonl.gz"
    rows = list(_read_games([path]))
    plan = {r["group"]: r for i in range(SHARDS) for r in schedule(list(decks), i)}
    for row in rows:
        assert all(row[k] == v for k, v in plan[row["group"]].items())
    body, table, expected = _triplet_report(decks, rows)
    assert expected == dashboard
    assert body == (_DOCS / "triplets" / "results.md").read_text(encoding="utf8")
    assert table == json.loads((_REPO / "backend/agents/m1_recommendations.json").read_text(encoding="utf8"))
