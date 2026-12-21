"""从冻结的 Python V136 导出正式赛事构筑的开局差分凭证"""

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import islice, product
from pathlib import Path

from tcg_data.database.effect_programs import load_verified_effect_catalog
from tcg_kernel.session import AwaitingChoice
from tcg_rules.riftbound.cards import Deck, DeckValidationError
from tcg_rules.riftbound.fixtures import create_published_legend_match

SNAPSHOT = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
RELEASE = "6fe85e10ada222758628ce1af115ac8d16e2bd8a3ab8370c1b48ddb4780c0ed9"
SEATS = ("A", "B")
ANSWERS = ((2, 0), (1,))


def _read_decks(directory):
    decks = {}
    for path in sorted(directory.glob("*.json")):
        fixture = json.loads(path.read_text(encoding="utf-8"))
        sections = {
            name: tuple(line["card_id"] for line in lines for _ in range(line["count"]))
            for name, lines in fixture["deck"]["sections"].items()
        }
        (legend,) = sections["legend"]
        (champion,) = sections["chosen_champion"]
        decks[fixture["deck_id"]] = Deck(
            legend,
            champion,
            (champion, *sections["main"]),
            sections["runes"],
            sections["battlefields"],
            sections.get("extra_legends", ()),
        )
    if len(decks) != 36:
        raise ValueError(f"需要 36 套正式赛事构筑，实际读取 {len(decks)} 套")
    return decks


def _random_picks(facts):
    picks = []
    for fact in facts:
        if fact.kind == "RandomSampled":
            picks.append((fact.payload["limit"], fact.payload["result"]))
        if fact.kind == "ZoneShuffled":
            order = fact.payload["before"].copy()
            expected = fact.payload["after"]
            for last in range(len(order) - 1, 0, -1):
                # V1 只记录洗牌前后。反向 Fisher–Yates 可按唯一的物理对象反解每一步。
                pick = order.index(expected[last], 0, last + 1)
                picks.append((last + 1, pick))
                order[last], order[pick] = order[pick], order[last]
            if order != expected:
                raise ValueError(f"无法重放旧版洗牌 {fact.payload['zone']}")
    return picks


def _board(session):
    result = {
        "world": {name: list(zone.cards) for name, zone in session.world.zones.items()},
        "views": {},
    }
    for seat in SEATS:
        observation = session.observe(seat, include_events=False)
        if observation["known_cards"] or observation["relations"]:
            raise ValueError("开局出现未预期的隐区身份或物件关系")
        result["views"][seat] = {
            name: [zone.get("count"), [card["card_id"] for card in zone["cards"]]]
            for name, zone in observation["zones"].items()
        }
    return result


def _first_decision(session):
    before = len(session.facts)
    pending = session.advance_match()
    first = {
        "random": _random_picks(session.facts),
        "world": {name: list(zone.cards) for name, zone in session.world.zones.items()},
        "facts": [[fact.kind, fact.payload] for fact in session.facts[before:]],
    }
    if not isinstance(pending, AwaitingChoice):
        first["window"] = "ended"
        first["winner"] = pending.winner
        return first

    actor = pending.seat
    choice = pending.request
    for seat in SEATS:
        expected = choice if seat == actor else None
        if session.observe(seat, include_events=False)["choice"] != expected:
            raise ValueError(f"首个决策的 {seat} 观察与选票不一致")
    first.update(
        window=choice["window"],
        actor=actor,
        schema=[choice["schema"], choice["min"], choice["max"]],
        options=[
            {"public": public, "value": trusted["value"]}
            for public, trusted in zip(
                choice["candidates"], session._state.pending.candidates, strict=True
            )
        ],
    )
    return first


def _mulligans(session):
    mulligans = []
    for indexes in ANSWERS:
        pending = session.advance_match()
        actor = pending.seat
        choice = pending.request
        if choice["window"] != "mulligan":
            raise ValueError(f"预期换牌，实际等待 {choice['window']}")
        other = SEATS[actor == "A"]
        if session.observe(other, include_events=False)["choice"] is not None:
            raise ValueError("旧版对手观察暴露换牌选票")
        options = choice["candidates"]
        hand = session.world.zones[f"{actor}.hand"].cards
        step = _board(session)
        step.update(
            actor=actor,
            schema=[choice["schema"], choice["min"], choice["max"]],
            options=[
                [entity, option["card_id"]]
                for entity, option in zip(hand, options, strict=True)
            ],
            answer=indexes,
        )
        mulligans.append(step)
        session.submit_choice(
            actor,
            choice["request_id"],
            choice["version"],
            [options[index]["id"] for index in indexes],
        )
    return {
        "random": _random_picks(session.facts),
        "mulligans": mulligans,
        "handoff": _board(session),
        "fact_digest": session.facts_digest(),
    }


def _opening(connection, catalog, by_seat, seed, *, first_decision):
    session = create_published_legend_match(
        connection, by_seat, release_id=RELEASE, seed=seed, verified_catalog=catalog
    )
    result = _mulligans(session)
    if first_decision:
        result["first_decision"] = _first_decision(session)
    return result


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("deck_directory", type=Path)
    parser.add_argument("--limit", type=int, help="只导出前几个有序配对，用于定位问题")
    parser.add_argument(
        "--first-decision", action="store_true", help="换牌后继续至首个真实决策"
    )
    args = parser.parse_args()
    decks = _read_decks(args.deck_directory)
    db_uri = args.database.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        catalog = load_verified_effect_catalog(connection, SNAPSHOT, release_id=RELEASE)
        for seed, pair in islice(
            enumerate(product(sorted(decks), repeat=2), start=1), args.limit
        ):
            record = {
                "snapshot": SNAPSHOT,
                "release": RELEASE,
                "seed": seed,
                "decks": pair,
            }
            by_seat = {
                seat: decks[deck_id] for seat, deck_id in zip(SEATS, pair, strict=True)
            }
            try:
                record.update(
                    _opening(
                        connection,
                        catalog,
                        by_seat,
                        seed,
                        first_decision=args.first_decision,
                    )
                )
            except DeckValidationError as error:
                record["legacy_rejection"] = str(error)
            print(
                json.dumps(record, ensure_ascii=True, separators=(",", ":")), flush=True
            )


if __name__ == "__main__":
    _main()
