"""用冻结 V136 只读归档回放指令出牌与费用观察者"""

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
        "fizz-trickster",
        "test_riftbound_instructed_spell",
        "PublishedRiftboundInstructedSpellTests",
        "test_fizz_casts_a_targeted_spell_with_real_power_and_deflect_then_recycles",
    ),
    (
        "fizz-trickster",
        "test_riftbound_instructed_spell",
        "PublishedRiftboundInstructedSpellTests",
        "test_fizz_casts_abandon_from_trash_to_counter_only_an_older_finalized_spell",
    ),
    (
        "fizz-trickster",
        "test_riftbound_instructed_spell",
        "PublishedRiftboundInstructedSpellTests",
        "test_fizz_preserves_the_childs_mandatory_nonresource_cost",
    ),
    (
        "temporal-breach",
        "test_riftbound_banish_play",
        "PublishedRiftboundBanishPlayTests",
        "test_temporal_breach_captures_the_targets_location_at_resolution_after_a_reaction",
    ),
    (
        "temporal-breach",
        "test_riftbound_banish_play",
        "PublishedRiftboundBanishPlayTests",
        "test_hidden_temporal_breach_only_chooses_here_and_the_old_target_reference_expires",
    ),
    (
        "temporal-breach",
        "test_riftbound_banish_play",
        "PublishedRiftboundBanishPlayTests",
        "test_temporal_breach_cannot_replay_a_stolen_unit_into_a_different_players_base",
    ),
    (
        "the-harrowing",
        "test_riftbound_instructed_play",
        "PublishedRiftboundInstructedPlayTests",
        "test_harrowing_pays_printed_power_and_runs_the_childs_real_on_play",
    ),
    (
        "the-harrowing",
        "test_riftbound_instructed_play",
        "PublishedRiftboundInstructedPlayTests",
        "test_harrowing_with_no_affordable_unit_finishes_without_an_illegal_choice",
    ),
    (
        "the-harrowing",
        "test_riftbound_instructed_play",
        "PublishedRiftboundInstructedPlayTests",
        "test_instructed_play_preserves_the_childs_optional_fee_and_payment_receipt",
    ),
    (
        "rift-herald",
        "test_riftbound_source_lifecycle",
        "PublishedSourceLifecycleTests",
        "test_rift_herald_deathknell_waives_energy_and_only_plays_to_base",
    ),
    (
        "rift-herald",
        "test_riftbound_source_lifecycle",
        "PublishedSourceLifecycleTests",
        "test_rift_herald_move_uses_private_deck_prefix_and_public_selected_reveal",
    ),
    (
        "glasc-mixologist",
        "test_riftbound_instructed_play",
        "PublishedRiftboundInstructedPlayTests",
        "test_glasc_replaces_its_lone_battlefield_unit_through_a_free_real_play",
    ),
    (
        "thrill-of-the-hunt",
        "test_riftbound_banish_play",
        "PublishedRiftboundBanishPlayTests",
        "test_thrill_reacts_and_offers_every_battlefield_even_when_not_controlled",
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
        raise SystemExit("冻结 V136 指令出牌与费用观察者回放未全部通过")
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
