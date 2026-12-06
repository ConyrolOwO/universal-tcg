"""对同一份冻结 V136 发行运行放逐关联与死亡重打的旧版回放"""

import argparse
import json
import os
import sqlite3
import sys
import unittest
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from tests import test_riftbound_banished_replay, test_riftbound_linked_kill_followups
from tests.riftbound_public_goldens import pinned_archive

RELEASE = "6fe85e10ada222758628ce1af115ac8d16e2bd8a3ab8370c1b48ddb4780c0ed9"
SNAPSHOT = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
CARDS = ("riftbound:cursed-sarcophagus", "riftbound:death-from-below")


def _pinned_v136(case, _historical_generation):
    return pinned_archive(case, 136)


def _source_slots(archive: Path) -> list[dict]:
    query = """
        SELECT card_id AS card, slot, revision_id AS revision, program_sha256
        FROM effect_programs
        WHERE release_id = ? AND card_id IN (?, ?)
        ORDER BY card_id, slot
    """
    with closing(
        sqlite3.connect(archive.as_uri() + "?mode=ro", uri=True)
    ) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(query, (RELEASE, *CARDS))]


def _run(archive: Path) -> dict:
    cases = (
        (
            test_riftbound_banished_replay,
            test_riftbound_banished_replay.PublishedBanishedReplayTests,
            "test_sarcophagus_",
        ),
        (
            test_riftbound_linked_kill_followups,
            test_riftbound_linked_kill_followups.PublishedRiftboundLinkedKillTests,
            "test_death_from_below_",
        ),
    )
    suites = []
    records = []
    for module, test_case, prefix in cases:
        selected = [
            name
            for name in unittest.defaultTestLoader.getTestCaseNames(test_case)
            if name.startswith(prefix)
        ]
        suites.extend(test_case(name) for name in selected)
        records.append(
            {
                "test_module": module.__name__,
                "original_test_sha256": sha256(
                    Path(module.__file__).read_bytes()
                ).hexdigest(),
                "cases": selected,
            }
        )
    with (
        patch.dict(
            os.environ,
            {
                "TCG_RIFTBOUND_V136_ARCHIVE": str(archive),
                "TCG_RIFTBOUND_V136_RELEASE": RELEASE,
            },
        ),
        patch.object(test_riftbound_banished_replay, "pinned_archive", _pinned_v136),
        patch.object(
            test_riftbound_linked_kill_followups, "pinned_archive", _pinned_v136
        ),
    ):
        result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(
            unittest.TestSuite(suites)
        )
    if not result.wasSuccessful() or result.skipped or result.testsRun != 6:
        raise SystemExit("冻结 V136 必须恰好通过六项回放")
    return {
        "source_release": RELEASE,
        "snapshot": SNAPSHOT,
        "database_mode": "SQLite mode=ro",
        "source_slots": _source_slots(archive),
        "replays": records,
        "result": "6 passed",
    }


if __name__ == "__main__":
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
