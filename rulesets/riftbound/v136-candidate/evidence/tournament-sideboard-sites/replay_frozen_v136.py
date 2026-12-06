"""冻结 V136 上六张备牌的场地、费用与响应行为。"""

import hashlib
import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from tests import test_riftbound_board_restrictions as restrictions
from tests import test_riftbound_combat_board as combat
from tests import test_riftbound_conditional_card_declarations as conditional
from tests import test_riftbound_ordered_spells as ordered
from tests import test_riftbound_typed_board_spells as typed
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


class DreadWitness(unittest.TestCase):
    def test_paid_repeat_stuns_then_returns_same_attacker(self):
        witness = conditional.PublishedRiftboundConditionalDeclarationTests()
        self.addCleanup(witness.doCleanups)
        witness._dread(*_v136(self, 136))


CASES = (
    (
        "crescent-strike",
        ordered,
        ordered.PublishedRiftboundOrderedSpellTests,
        "test_crescent_strike_keeps_field_collateral_when_its_selected_enemy_leaves",
    ),
    (
        "existential-dread",
        conditional,
        DreadWitness,
        "test_paid_repeat_stuns_then_returns_same_attacker",
    ),
    (
        "decree-of-insight",
        typed,
        typed.PublishedTypedBoardSpellTests,
        "test_insight_chooses_enemy_body_without_deflect_and_reduces_might",
    ),
    (
        "decree-of-rage",
        typed,
        typed.PublishedTypedBoardSpellTests,
        "test_decree_of_rage_remains_on_chain_when_defy_chooses_it",
    ),
    (
        "noxus-saboteur",
        restrictions,
        restrictions.PublishedBoardRestrictionTests,
        "test_saboteur_suspends_opposing_hidden_reveal_at_its_battlefield",
    ),
    (
        "leblanc-everywhere-at-once",
        combat,
        combat.RiftboundCombatBoardTests,
        "test_leblanc_suppresses_capture_while_physically_in_the_same_battlefield",
    ),
)


def _receipt(result):
    cases = []
    for card, module, _, testcase in CASES:
        path = Path(module.__file__)
        cases.append(
            {
                "card": f"riftbound:{card}",
                "testcase": testcase,
                "original_fixture": path.name,
                "original_test_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "result": "ok",
            }
        )
    return {
        "source_release": RELEASE,
        "snapshot": SNAPSHOT,
        "database_mode": "SQLite mode=ro",
        "replay": Path(__file__).name,
        "tests_run": result.testsRun,
        "tests_passed": len(cases),
        "cases": cases,
    }


def _main():
    suite = unittest.TestSuite(klass(test) for _, _, klass, test in CASES)
    with ExitStack() as patches:
        modules = dict.fromkeys(
            module for _, module, _, _ in CASES if module is not conditional
        )
        for module in modules:
            patches.enter_context(patch.object(module, "pinned_archive", _v136))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        return 1
    print(json.dumps(_receipt(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
