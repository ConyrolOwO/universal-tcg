"""用冻结 V136 只读归档回放动作观察者"""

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
        "ripper-s-bay",
        "test_riftbound_location_action_receipts",
        "PublishedLocationActionReceiptTests",
        "test_bay_gives_fee_to_the_actual_receiver_and_channels_exhausted",
    ),
    (
        "ripper-s-bay",
        "test_riftbound_location_action_receipts",
        "PublishedLocationActionReceiptTests",
        "test_bay_does_not_observe_a_return_from_base_or_a_kill_at_bay",
    ),
    (
        "diana-lunari",
        "test_riftbound_deck_observations",
        "PublishedDeckObservationTests",
        "test_diana_pays_at_showdown_even_without_combat_and_reveals_after_predict",
    ),
    (
        "blade-dancer",
        "test_riftbound_target_watch",
        "PublishedRiftboundTargetWatchTests",
        "test_spirit_wheel_and_blade_dancer_share_target_and_native_fees",
    ),
    (
        "veiled-temple",
        "test_riftbound_granted_combat_effects",
        "PublishedRiftboundGrantedCombatTests",
        "test_veiled_temple_can_detach_armor_between_capture_and_its_resolution",
    ),
    (
        "veiled-temple",
        "test_riftbound_hidden_equipment",
        "PublishedRiftboundHiddenEquipmentTests",
        "test_veiled_temple_can_ready_plain_gear_or_decline",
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
        snapshot = connection.execute(
            "SELECT snapshot_id FROM effect_program_releases WHERE release_id = ?",
            (RELEASE,),
        ).fetchone()
        if snapshot != (SNAPSHOT,):
            raise SystemExit("冻结 V136 快照标识与回放收据不一致")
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
        raise SystemExit("冻结 V136 动作观察者回放未全部通过")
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
