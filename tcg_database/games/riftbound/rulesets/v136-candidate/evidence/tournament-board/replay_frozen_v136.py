"""复放冻结 V136 的 7 张赛事牌场地和信息行为。"""

import hashlib
import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from tests import (
    test_riftbound_hidden_scopes as hidden,
)
from tests import (
    test_riftbound_library_choices as library,
)
from tests import (
    test_riftbound_mixed_board_actions as mixed,
)
from tests import (
    test_riftbound_ordered_moves as ordered,
)
from tests import (
    test_riftbound_recycle_actions as recycle,
)
from tests import (
    test_riftbound_source_moves as source,
)
from tests.riftbound_public_goldens import pinned_archive

SNAPSHOT = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
RELEASE = "6fe85e10ada222758628ce1af115ac8d16e2bd8a3ab8370c1b48ddb4780c0ed9"


def _v136(case, _generation):
    connection, release = pinned_archive(case, 136)
    row = connection.execute(
        "SELECT snapshot_id FROM effect_program_releases WHERE release_id = ?",
        (release,),
    ).fetchone()
    case.assertEqual((release, row[0]), (RELEASE, SNAPSHOT))
    return connection, release


class CandlelitWitness(library.ArchivedRiftboundLibraryChoiceTests):
    def setUp(self):
        self.connection, release = _v136(self, 136)
        self.enterContext(patch.object(library, "_V19_RELEASE", release))


CASES = (
    (
        "bandle-tree",
        hidden,
        hidden.PublishedHiddenScopeTests,
        "test_bandle_keeps_each_hidden_card_age_and_reveals_only_the_announced_instance",
    ),
    (
        "the-candlelit-sanctum",
        library,
        CandlelitWitness,
        "test_candlelit_sanctum_lets_the_conquering_player_order_their_deck",
    ),
    (
        "pack-of-wonders",
        mixed,
        mixed.PublishedMixedBoardActionsTests,
        "test_pack_returns_a_friendly_unit_gear_or_unrevealed_facedown_object",
    ),
    (
        "elnuk-herd",
        recycle,
        recycle.PublishedRiftboundRecycleActionsTests,
        "test_elnuk_errata_allows_self_on_a_normal_play_without_recycling",
    ),
    (
        "elnuk-herd",
        recycle,
        recycle.PublishedRiftboundRecycleActionsTests,
        "test_elnuk_hidden_target_scope_and_independent_recycle_use_the_same_source",
    ),
    (
        "moonfall",
        ordered,
        ordered.PublishedOrderedMoveTests,
        "test_moonfall_applies_field_effect_after_optional_move_or_no_move",
    ),
    (
        "resonating-strike",
        ordered,
        ordered.PublishedOrderedMoveTests,
        "test_resonating_strike_uses_hidden_field_and_offsite_friendly_unit",
    ),
    (
        "resonating-strike",
        ordered,
        ordered.PublishedOrderedMoveTests,
        "test_resonating_still_grants_might_when_the_move_is_prohibited",
    ),
    (
        "janna-savior",
        source,
        source.PublishedSourceMoveTests,
        "test_janna_heals_before_an_optional_move_and_still_heals_if_skipped",
    ),
)


def _receipt(result):
    entries = []
    for card, module, _, testcase in CASES:
        module_path = Path(module.__file__)
        entries.append(
            {
                "card": f"riftbound:{card}",
                "testcase": testcase,
                "original_fixture": module_path.name,
                "original_test_sha256": hashlib.sha256(
                    module_path.read_bytes()
                ).hexdigest(),
                "result": "ok",
            }
        )
    receipt = {
        "source_release": RELEASE,
        "snapshot": SNAPSHOT,
        "database_mode": "SQLite mode=ro",
        "replay": Path(__file__).name,
        "tests_run": result.testsRun,
        "tests_passed": len(entries),
        "cases": entries,
    }
    return json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"


def _main():
    suite = unittest.TestSuite(klass(testcase) for _, _, klass, testcase in CASES)
    with ExitStack() as scopes:
        for module in {module for _, module, _, _ in CASES if module is not library}:
            scopes.enter_context(patch.object(module, "pinned_archive", _v136))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        return 1
    print(_receipt(result), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
