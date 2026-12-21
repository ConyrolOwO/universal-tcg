"""在只读 V136 发行上复验赛事落位、费用和计分规则"""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

from tests import (
    test_riftbound_board_keywords as keywords,
)
from tests import (
    test_riftbound_board_restrictions as restrictions,
)
from tests import (
    test_riftbound_combat_triggers as combat,
)
from tests import (
    test_riftbound_contextual_energy_declarations as energy,
)
from tests import (
    test_riftbound_instructed_move as movement,
)
from tests import (
    test_riftbound_local_quote as quotes,
)
from tests import (
    test_riftbound_turn_policies as turns,
)
from tests.riftbound_public_goldens import pinned_archive, replay_public_choice

SNAPSHOT = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"


def _v136(case, _generation):
    connection, release = pinned_archive(case, 136)
    row = connection.execute(
        "SELECT snapshot_id FROM effect_program_releases WHERE release_id = ?",
        (release,),
    ).fetchone()
    case.assertEqual(row[0], SNAPSHOT)
    return connection, release


class TournamentPlacementWitness(unittest.TestCase):
    """直接复用发布归档的公开交互驱动"""

    def test_vilemaw_lair_restricts_instructed_move_to_base(self):
        witness = movement.PublishedRiftboundInstructedMoveTests()
        self.addCleanup(witness.doCleanups)
        witness._ride_restricted(*_v136(self, 136), movement._VILEMAW)

    def test_find_your_center_requotes_from_actual_score_changes(self):
        witness = energy.PublishedRiftboundContextualEnergyTests()
        self.addCleanup(witness.doCleanups)
        witness._center(*_v136(self, 136))

    def test_poppy_paragon_readies_and_awards_three_experience_at_five(self):
        witness = combat.PublishedRiftboundCombatTriggerTests()
        self.addCleanup(witness.doCleanups)
        db, release = _v136(self, 136)
        card = "riftbound:poppy-paragon"
        for opposing_score, orientation, xp in ((4, "exhausted", 0), (5, "ready", 3)):
            with self.subTest(opponent=opposing_score):
                fixture, world, loaded, _, bootstrap = witness._fixture(
                    db, release, card
                )
                (source,) = [
                    entity
                    for entity in world.zones["A.hand"].cards
                    if world.entities[entity].card_id == card
                ]
                witness._fund(world, "A", loaded.dialect.units[card])
                driver = witness._driver(
                    fixture,
                    world,
                    loaded,
                    registration_bootstrap=bootstrap,
                    scores={"A": 0, "B": opposing_score},
                )

                def finish(branch, source=source, orientation=orientation, xp=xp):
                    branch.pick(
                        "A", "main", "play_unit", card_id=card, destination="A.base"
                    )
                    if xp:
                        branch.pass_priority()
                    branch.request("A", "main")
                    game = branch.game
                    self.assertEqual(
                        game.world.entities[source].orientation, orientation
                    )
                    self.assertEqual(game.observe("A")["match"]["experience"]["A"], xp)

                replay_public_choice(driver, "A", "main", finish)


def _main():
    cases = (
        (
            restrictions,
            restrictions.PublishedBoardRestrictionTests,
            (
                "test_rockfall_blocks_unit_plays_but_allows_native_moves",
                "test_rockfall_checks_free_token_placement_and_hidden_bound_destination",
            ),
        ),
        (
            keywords,
            keywords.RiftboundBoardKeywordsTests,
            (
                "test_exile_readies_registered_and_base_units_and_tokens_only_at_controlled_field",
            ),
        ),
        (
            turns,
            turns.PublishedTurnPolicyTests,
            (
                "test_monument_allows_control_but_scores_and_captures_hold_only_from_third_turn",
                "test_forge_discounts_first_gear_and_vaults_changes_unit_quotes_for_the_turn",
            ),
        ),
        (
            quotes,
            quotes.PublishedLocalQuoteTests,
            (
                "test_sandswept_tomb_prices_the_actual_friendly_target",
                "test_local_quote_preserves_paired_and_split_target_roles",
                "test_local_quote_keeps_an_ordered_choice_payable_via_its_later_target",
            ),
        ),
    )
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TournamentPlacementWitness)
    with ExitStack() as stack:
        for module, klass, names in cases:
            stack.enter_context(patch.multiple(module, pinned_archive=_v136))
            suite.addTests(klass(name) for name in names)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(_main())
