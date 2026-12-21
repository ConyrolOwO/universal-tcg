"""从只读 V136 发行导出 36 套赛事构筑的完整对局

每行记录一场。候选顺序、冻结引擎的选择值和物理暗区仅供可信差分。
常规录制使用快速会话，挂起恢复验证使用具备完整日志的会话。
"""

import argparse
import gzip
import hashlib
import json
import sqlite3
import sys
from contextlib import ExitStack, closing
from pathlib import Path

from tcg_data.database.effect_programs import load_verified_effect_catalog
from tcg_kernel.session import AwaitingChoice, GameSession, InvalidChoice, MatchEnded
from tcg_rules.riftbound.fixtures import create_published_legend_match
from tcg_rules.riftbound.state.statuses import empower_count
from v136_opening_oracle import (
    RELEASE,
    SEATS,
    SNAPSHOT,
    _mulligans,
    _random_picks,
    _read_decks,
)

SCHEMA_VERSION = 3
POLICY = "balanced-progression-v1"
CHOICE_LIMIT = 2_000
KNOWN_REJECTION_SEED = 1075
CHECKPOINT_WINDOWS = {"main", "declare_targets", "combat_assignment"}
ACTION_RANK = {
    "move": 70,
    "play_unit": 60,
    "play_gear": 40,
    "play_spell": 30,
    "hide_card": 20,
    "end_turn": 9,
    "pass": 9,
}


def _encode(record):
    return json.dumps(record, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()


def _sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _cohort(names):
    count = len(names)
    for index, first in enumerate(names):
        opponent = (index + 1) % count
        yield index, index * count + opponent + 1, (first, names[opponent])


def _answer_indices(player, request, *, defer_trash_flow):
    candidates = request["candidates"]
    if request["schema"] != "option":
        selected = request["min"]
        if request.get("window") == "move_units":
            selected = min(request["max"], len(candidates))
        return list(range(selected))
    opponent = SEATS[player == "A"]

    def score(option):
        rank = ACTION_RANK.get(option.get("action"), 0)
        # 保留弃牌区 Flow 的完整选票。单独的回放验证探针会提交被冻结规则拒绝的路线。
        if defer_trash_flow and option.get("flow") is True and option.get("zone") == f"{player}.trash":
            rank -= 25
        destination = option.get("destination", "")
        if destination.startswith("battlefield."):
            rank += 5
        if destination == f"{opponent}.base":
            rank -= 100
        return rank

    return [max(range(len(candidates)), key=lambda index: score(candidates[index]))]


def _session(connection, catalog, decks, seed, *, verify_checkpoints):
    initial = create_published_legend_match(connection, decks, release_id=RELEASE, seed=seed, verified_catalog=catalog)
    if verify_checkpoints:
        return initial
    return GameSession(
        initial.world,
        initial.programs,
        initial.dialect,
        seed=seed,
        game=initial._manifest["game"],
        format=initial._manifest["format"],
        rule_state=initial._state.rule_state,
        fast_mode=True,
    )


def _observations(session, pending):
    views = {seat: session.observe(seat, include_events=False) for seat in SEATS}
    for seat, view in views.items():
        expected = pending.request if isinstance(pending, AwaitingChoice) and pending.seat == seat else None
        if view["choice"] != expected:
            raise ValueError(f"{seat} 观察与其认证选票不一致")
    return views


def _frame(session, views, start, tape, *, full_views):
    world = session._state.world
    match = views["A"]["match"]
    if match["scores"] != views["B"]["match"]["scores"]:
        raise ValueError("双方观察的比分不同")
    facts = session._state.facts[start:]
    # 上界为一时旧引擎也记事实，但不会推进随机数生成器。
    tape.extend(pick for pick in _random_picks(facts) if pick[0] > 1)
    objects = {}
    for physical, card in world.entities.items():
        counters = card.counters.copy()
        # 冻结引擎的 Empowered 层数存于牌面状态，和普通指示物共用对拍表示。
        if count := empower_count(world, physical):
            counters["empowered"] = count
        objects[physical] = [card.card_id, card.owner, card.controller, card.orientation, counters]
    record = {
        "world": {name: zone.cards.copy() for name, zone in world.zones.items()},
        "objects": objects,
        "scores": match["scores"],
        "turn": match["turn"],
        "active_player": match["active_player"],
        "phase": match["phase"],
        "battlefield_control": match["battlefield_control"],
        "facts": [[fact.kind, fact.payload] for fact in facts],
        "random_cursor": len(tape),
        "view_sha256": {seat: hashlib.sha256(_encode(view)).hexdigest() for seat, view in views.items()},
    }
    if full_views:
        record["views"] = views
    return record


def _offer(session, pending, index, answer):
    choice = pending.request
    window = choice.get("window", "effect_choice")
    options = [
        {"public": public, "value": trusted["value"]}
        for public, trusted in zip(choice["candidates"], session._state.pending.candidates, strict=True)
    ]
    if window == "trigger_order":
        queued = session._state.rule_state["queued_triggers"]
        for option in options:
            capture = queued[option["value"]]
            if option["public"]["event"] != capture["event"]:
                raise ValueError("触发选票事件与挂起触发不一致")
            # 冻结的选择值是队列位置。导出触发来源便于跨引擎识别实际对象。
            option["trigger_source"] = capture["source"]
            if capture["event"] == "target_declared":
                option["trigger_subject"] = capture["event_subject"]
    return {
        "index": index,
        "window": window,
        "actor": pending.seat,
        "schema": [choice["schema"], choice["min"], choice["max"]],
        "options": options,
        "answer": answer,
        "request": {name: value for name, value in choice.items() if name != "candidates"},
    }


def _submit(session, pending, answer):
    choice = pending.request
    selected = [choice["candidates"][index]["id"] for index in answer]
    session.submit_choice(
        pending.seat,
        choice["request_id"],
        choice["version"],
        selected[0] if choice["schema"] == "option" else selected,
    )


def _submit_and_check_reload(session, pending, views, answer, index):
    before = session.snapshot()
    restored = GameSession.restore(before, session.programs, session.dialect)
    if restored.snapshot() != before or restored.advance_match() != pending:
        raise ValueError(f"选票 {index} 的快照恢复不一致")
    if _observations(restored, pending) != views:
        raise ValueError(f"选票 {index} 的恢复观察不一致")
    _submit(session, pending, answer)
    _submit(restored, pending, answer)
    next_step = session.advance_match()
    if restored.advance_match() != next_step:
        raise ValueError(f"选票 {index} 恢复后的下一步不同")
    after = session.snapshot()
    if restored.snapshot() != after or restored.replay().snapshot() != after:
        raise ValueError(f"选票 {index} 恢复后的快照或日志重放不一致")
    return {
        "index": index,
        "window": pending.request.get("window", "effect_choice"),
        "before_sha256": hashlib.sha256(before).hexdigest(),
        "after_sha256": hashlib.sha256(after).hexdigest(),
        "next_window": next_step.request.get("window", "effect_choice")
        if isinstance(next_step, AwaitingChoice)
        else "ended",
    }


def _reject_unpayable_flow(session, pending, offer):
    for option_index, option in enumerate(offer["options"]):
        public = option["public"]
        if (
            public.get("card_id") != "riftbound:sacrifice"
            or public.get("zone") != f"{pending.seat}.trash"
            or public.get("flow") is not True
        ):
            continue
        fork = session.fork()
        try:
            _submit(fork, pending, [option_index])
        except InvalidChoice as error:
            if option_index in offer["answer"]:
                raise ValueError("完整轨迹选中了冻结引擎拒绝的候选") from error
            option["frozen_rejection"] = str(error)


def _trajectory(session, *, verify_checkpoints, full_views, defer_trash_flow=True, probe_rejections=False):
    opening = _mulligans(session)
    tape = list(opening["random"])
    checked = []
    check_windows = CHECKPOINT_WINDOWS.copy() if verify_checkpoints else set()
    decisions = []
    cursor = session.fact_count
    for index in range(CHOICE_LIMIT + 1):
        pending = session.advance_match()
        views = _observations(session, pending)
        frame = _frame(session, views, cursor, tape, full_views=full_views)
        cursor = session.fact_count
        if isinstance(pending, MatchEnded):
            return {
                **opening,
                "random_full": tape,
                "decisions": decisions,
                "terminal": {**frame, "winner": pending.winner, "reason": pending.reason},
                "reload_checks": checked,
            }
        if index == CHOICE_LIMIT:
            raise ValueError(f"完整对局超过 {CHOICE_LIMIT} 个选票")
        answer = _answer_indices(pending.seat, pending.request, defer_trash_flow=defer_trash_flow)
        offer = _offer(session, pending, index, answer)
        if probe_rejections:
            _reject_unpayable_flow(session, pending, offer)
        decisions.append({**frame, **offer})
        try:
            if offer["window"] in check_windows:
                checked.append(_submit_and_check_reload(session, pending, views, answer, index))
                check_windows.remove(offer["window"])
            else:
                _submit(session, pending, answer)
        except InvalidChoice as error:
            return {
                **opening,
                "random_full": tape,
                "decisions": decisions,
                "terminal": None,
                "reload_checks": checked,
                "oracle_error": str(error),
            }
    raise AssertionError("决策循环缺少终局或上限")


def _probe_sacrifice(connection, catalog, decks, seed):
    session = _session(connection, catalog, decks, seed, verify_checkpoints=False)
    transcript = _trajectory(session, verify_checkpoints=False, full_views=False, defer_trash_flow=False)
    if transcript["terminal"] is not None:
        raise ValueError("冻结 V136 的 Sacrifice 宣告拒绝未重现")
    decision = transcript["decisions"][-1]
    (selected,) = decision["answer"]
    candidate = decision["options"][selected]["public"]
    if (
        decision["window"] != "spell_priority"
        or candidate.get("card_id") != "riftbound:sacrifice"
        or candidate.get("zone") != f"{decision['actor']}.trash"
        or candidate.get("flow") is not True
    ):
        raise ValueError("冻结 V136 拒绝了意外选票")
    return {"error": transcript["oracle_error"], "decision": decision}


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("deck_directory", type=Path)
    parser.add_argument("--pack", type=Path, required=True, help="记录对应赛事包的完整文件 SHA-256")
    parser.add_argument("--output", type=Path, help="写入新 JSONL 文件，.gz 使用无时间戳 gzip，缺省写到标准输出")
    parser.add_argument("--start", type=int, default=0, help="从指定的 0 起算配对开始")
    parser.add_argument("--limit", type=int, default=36, help="最多导出指定数量的配对")
    parser.add_argument("--full-views", action="store_true", help="附上双方完整观察，默认记录观察 SHA-256")
    parser.add_argument(
        "--verify-checkpoints", action="store_true", help="在首个主阶段、宣告选票与战斗分配验证恢复及日志重放"
    )
    arguments = parser.parse_args()
    all_decks = _read_decks(arguments.deck_directory)
    if not 0 <= arguments.start < len(all_decks) or arguments.limit < 1:
        parser.error("配对起点或数量超出范围")
    pack_sha256 = _sha256_file(arguments.pack)
    db_uri = arguments.database.resolve(strict=True).as_uri() + "?mode=ro"
    with ExitStack() as stack:
        connection = stack.enter_context(closing(sqlite3.connect(db_uri, uri=True)))
        connection.execute("PRAGMA query_only=ON")
        catalog = load_verified_effect_catalog(connection, SNAPSHOT, release_id=RELEASE)
        destination = sys.stdout.buffer
        if arguments.output is not None:
            destination = stack.enter_context(arguments.output.open("xb"))
            if arguments.output.suffix == ".gz":
                destination = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=destination, mtime=0))
        for ordinal, seed, pair in _cohort(tuple(sorted(all_decks))):
            if not arguments.start <= ordinal < arguments.start + arguments.limit:
                continue
            decks = {seat: all_decks[deck] for seat, deck in zip(SEATS, pair, strict=True)}
            session = _session(connection, catalog, decks, seed, verify_checkpoints=arguments.verify_checkpoints)
            record = {
                "schema_version": SCHEMA_VERSION,
                "snapshot": SNAPSHOT,
                "release": RELEASE,
                "pack_file_sha256": pack_sha256,
                "decks": pair,
                "seed": seed,
                "policy": POLICY,
                **_trajectory(
                    session,
                    verify_checkpoints=arguments.verify_checkpoints,
                    full_views=arguments.full_views,
                    probe_rejections=seed == KNOWN_REJECTION_SEED,
                ),
            }
            if seed == KNOWN_REJECTION_SEED:
                record["oracle_issues"] = [_probe_sacrifice(connection, catalog, decks, seed)]
            destination.write(_encode(record) + b"\n")
            destination.flush()
            if record["terminal"] is None:
                raise ValueError(f"配对 {pair} 在种子 {seed} 的合法选票遭冻结 V136 拒绝")


if __name__ == "__main__":
    _main()
