"""用冻结 V136 只读归档复核赛事战场观察者"""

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
        "abandoned-hall",
        "test_riftbound_completed_play_battlefields",
        "PublishedCompletedPlayBattlefieldTests",
        "test_abandoned_hall_lets_the_caster_choose_even_on_an_opponents_battlefield",
    ),
    (
        "back-alley-bar",
        "test_riftbound_declaration_goldens",
        "PublishedRiftboundDeclarationGoldenTests",
        "test_declaration_pilot_new_cards_and_archive_parity",
    ),
    (
        "rakelstake",
        "test_riftbound_play_receipt_predicates",
        "PublishedPlayReceiptPredicateTests",
        "test_rakelstake_first_play_here_is_private_and_does_not_count_base",
    ),
    (
        "rakelstake",
        "test_riftbound_play_receipt_predicates",
        "PublishedPlayReceiptPredicateTests",
        "test_rakelstake_tracks_both_players_within_one_turn",
    ),
    (
        "valley-of-idols",
        "test_riftbound_completed_play_battlefields",
        "PublishedCompletedPlayBattlefieldTests",
        "test_valley_follows_the_same_unit_across_board_moves_but_not_a_new_play",
    ),
)


def _pinned_v136(case, _historical_generation):
    return pinned_archive(case, 136)


def _run(archive: Path) -> dict:
    records = []
    with (
        closing(sqlite3.connect(archive.as_uri() + "?mode=ro", uri=True)) as connection,
        ExitStack() as patches,
    ):
        query = "SELECT program_sha256 FROM effect_programs WHERE release_id = ? AND card_id = ? AND slot = 'rules'"
        patches.enter_context(
            patch.dict(
                os.environ,
                {
                    "TCG_RIFTBOUND_V136_ARCHIVE": str(archive),
                    "TCG_RIFTBOUND_V136_RELEASE": RELEASE,
                },
            )
        )
        suite = unittest.TestSuite()
        for card_id, module_name, class_name, case in CASES:
            card = f"riftbound:{card_id}"
            (program,) = connection.execute(query, (RELEASE, card)).fetchone()
            module = importlib.import_module(f"tests.{module_name}")
            patches.enter_context(patch.object(module, "pinned_archive", _pinned_v136))
            test_class = getattr(module, class_name)
            source = inspect.getsource(getattr(test_class, case)).encode("utf-8")
            suite.addTest(test_class(case))
            records.append(
                {
                    "card": card,
                    "case": case,
                    "module": f"{module.__name__}.{class_name}",
                    "case_sha256": sha256(source).hexdigest(),
                    "program_sha256": program,
                }
            )
        result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun != len(CASES):
        raise SystemExit("冻结 V136 赛事战场回放未全部通过")
    return {
        "source_release": RELEASE,
        "snapshot": SNAPSHOT,
        "archive_mode": "read-only",
        "cases": records,
        "result": {"passed": result.testsRun, "failed": 0, "skipped": 0},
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
