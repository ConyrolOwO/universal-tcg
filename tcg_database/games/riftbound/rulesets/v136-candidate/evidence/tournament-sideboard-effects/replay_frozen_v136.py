"""用只读 V136 基线复验四张备牌的既有公开裁定。"""

import argparse
import importlib
import inspect
import json
import os
import sqlite3
import sys
import unittest
from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from tests.riftbound_public_goldens import pinned_archive

RELEASE = "6fe85e10ada222758628ce1af115ac8d16e2bd8a3ab8370c1b48ddb4780c0ed9"
SNAPSHOT = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"

CASES = (
    (
        "ashe-focused",
        "hand_information",
        "HandInformation",
        "test_ashe_returns_only_the_linked_instance_on_opponents_hold_after_she_died",
    ),
    (
        "ravenbloom-prefect",
        "rune_and_gear_triggers",
        "RuneAndGearTrigger",
        "test_prefect_declines_or_pays_source_banish_before_the_linked_gear_resolves",
    ),
    (
        "ravenbloom-prefect",
        "rune_and_gear_triggers",
        "RuneAndGearTrigger",
        "test_prefects_source_stays_banished_when_the_exact_gear_has_already_left",
    ),
    (
        "soulgorger",
        "instructed_play",
        "RiftboundInstructedPlay",
        "test_on_play_parents_can_accept_without_an_energy_cap_or_decline_before_resolving",
    ),
    (
        "nami-headstrong",
        "next_play",
        "NextPlay",
        "test_nami_optional_stun_and_hold_trigger_ready_and_buff_only_one_unit",
    ),
    (
        "nami-headstrong",
        "next_play",
        "NextPlay",
        "test_nami_declined_cost_does_not_stun",
    ),
)


def _v136(test, _generation):
    return pinned_archive(test, 136)


def _run(archive: Path) -> dict:
    records = []
    suite = unittest.TestSuite()
    with (
        closing(sqlite3.connect(archive.as_uri() + "?mode=ro", uri=True)) as connection,
        ExitStack() as bindings,
    ):
        snapshot = connection.execute(
            "SELECT snapshot_id FROM effect_program_releases WHERE release_id = ?",
            (RELEASE,),
        ).fetchone()
        if snapshot != (SNAPSHOT,):
            raise SystemExit("冻结 V136 回放的快照不匹配")
        bindings.enter_context(
            patch.dict(
                os.environ,
                {
                    "TCG_RIFTBOUND_V136_ARCHIVE": str(archive),
                    "TCG_RIFTBOUND_V136_RELEASE": RELEASE,
                },
            )
        )
        for card, module_name, class_name, case in CASES:
            card = f"riftbound:{card}"
            module = importlib.import_module(f"tests.test_riftbound_{module_name}")
            bindings.enter_context(patch.object(module, "pinned_archive", _v136))
            test_class = getattr(module, f"Published{class_name}Tests")
            programs = connection.execute(
                "SELECT program_sha256 FROM effect_programs WHERE release_id = ? AND card_id = ? ORDER BY slot",
                (RELEASE, card),
            ).fetchall()
            if not programs:
                raise SystemExit(f"冻结 V136 缺少 {card} 的来源程序")
            suite.addTest(test_class(case))
            records.append(
                {
                    "card": card,
                    "case": case,
                    "module": f"{test_class.__module__}.{test_class.__name__}",
                    "case_sha256": sha256(
                        inspect.getsource(getattr(test_class, case)).encode("utf-8")
                    ).hexdigest(),
                    "program_sha256": [digest for (digest,) in programs],
                }
            )
        result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun != len(records):
        raise SystemExit("冻结 V136 回放未全部通过")
    return {
        "source_release": RELEASE,
        "snapshot": SNAPSHOT,
        "archive_mode": "read-only",
        "cases": records,
        "result": {"passed": result.testsRun, "failed": 0, "skipped": 0},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = _run(args.archive.resolve())
    args.output.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
