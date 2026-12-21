"""通过冻结 V136 验证赛事牌的伏置、炫耀、移位与私有预视"""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

from tests import (
    test_riftbound_conditional_card_declarations as conditional,
)
from tests import (
    test_riftbound_ending_empower as empower,
)
from tests import (
    test_riftbound_extended_ordered_moves as movement,
)
from tests import (
    test_riftbound_hidden_observers as hidden,
)
from tests import (
    test_riftbound_show_off_followups as show_off,
)
from tests.riftbound_public_goldens import pinned_archive

SNAPSHOT = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"


def _v136(case, _generation):
    connection, release = pinned_archive(case, 136)
    row = connection.execute(
        "SELECT snapshot_id FROM effect_program_releases WHERE release_id = ?",
        (release,),
    ).fetchone()
    case.assertEqual(row[0], SNAPSHOT)
    return connection, release


class TournamentVisibilityWitness(unittest.TestCase):
    """验证是否抽牌由实际打出来源决定"""

    def test_back_off_cast_origin_and_target_recheck(self):
        witness = conditional.PublishedRiftboundConditionalDeclarationTests()
        self.addCleanup(witness.doCleanups)
        archive = _v136(self, 136)
        for from_hidden in (False, True):
            for lose_target in (False, True):
                with self.subTest(from_hidden=from_hidden, lose_target=lose_target):
                    witness._back_off(
                        *archive, from_hidden=from_hidden, lose_target=lose_target
                    )


def _main():
    specs = (
        (
            hidden,
            hidden.PublishedRiftboundHiddenObserverTests,
            (
                "test_normal_evelynn_duel_loads_agony_and_academy_from_both_rosters",
                "test_hide_orders_katarina_and_academy_without_revealing_the_card",
            ),
        ),
        (
            empower,
            empower.PublishedRiftboundEndingEmpowerTests,
            ("test_tornado_warrior_only_schedules_from_genuine_hidden_play",),
        ),
        (
            movement,
            movement.PublishedExtendedOrderedMoveTests,
            (
                "test_smoke_and_mirrors_hidden_selects_offsite_temporary_and_exchanges_before_triggers",
                "test_smoke_draws_without_a_temporary_recipient",
                "test_smoke_draws_when_the_first_token_is_removed_in_response",
            ),
        ),
        (
            show_off,
            show_off.PublishedRiftboundShowOffFollowupTests,
            (
                "test_empyrean_predicts_printed_power_and_draws_even_if_it_is_zero",
                "test_gutter_guardian_adds_before_priority_and_cannot_show_a_facedown_card",
                "test_battle_preparations_binds_runes_from_either_side_separately_from_the_unit",
            ),
        ),
    )
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TournamentVisibilityWitness
    )
    with ExitStack() as scopes:
        for module, klass, names in specs:
            scopes.enter_context(patch.multiple(module, pinned_archive=_v136))
            suite.addTests(klass(name) for name in names)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(_main())
