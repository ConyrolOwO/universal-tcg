"""使用只读 V136 归档复验赛事卡的伏击、交锋与持续效果"""

import unittest
from unittest.mock import patch

from tests import (
    test_riftbound_buff as buffs,
)
from tests import (
    test_riftbound_combat_win as wins,
)
from tests import (
    test_riftbound_contextual_placement as placement,
)
from tests import (
    test_riftbound_keyword_grants as keywords,
)
from tests import (
    test_riftbound_linked_cost_unit as linked,
)
from tests import (
    test_riftbound_might_thresholds as might,
)
from tests import (
    test_riftbound_stun as stun,
)
from tests.riftbound_public_goldens import pinned_archive

SNAPSHOT = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"


def _v136(case, _generation):
    connection, release = pinned_archive(case, 136)
    row = connection.execute(
        "SELECT snapshot_id FROM effect_program_releases WHERE release_id = ?", (release,)
    ).fetchone()
    case.assertEqual(row[0], SNAPSHOT)
    return connection, release


class TournamentCombatWitness(unittest.TestCase):
    """验证七张赛事卡在冻结发行的实际交互"""

    def test_chakram_live_group(self):
        """核对来源和友方移动后待结算的护盾目标集"""
        witness = keywords.PublishedRiftboundKeywordGrantTests()
        self.addCleanup(witness.doCleanups)
        connection, release = _v136(self, 136)
        for source_moves in (False, True):
            with self.subTest(source_moves=source_moves):
                witness._live_group(connection, release, keywords._CHAKRAM, "shield", source_moves=source_moves)

    def test_sett_continuous_buff_count(self):
        """核对单位移位与获得强化后的实时战力"""
        witness = buffs.PublishedRiftboundBuffTests()
        self.addCleanup(witness.doCleanups)
        witness._continuous(*_v136(self, 136))

    def test_vi_attack_and_ambush(self):
        """核对伏击入场后进入真实攻击角色与宣告眩晕目标"""
        witness = stun.PublishedRiftboundStunTests()
        self.addCleanup(witness.doCleanups)
        witness._combat_and_ambush(*_v136(self, 136))


def _main():
    cases = (
        (
            wins,
            wins.PublishedRiftboundCombatWinTests,
            "test_nidalee_ambush_win_waits_for_deathknell_and_allows_a_reaction",
        ),
        (
            might,
            might.RiftboundMightThresholdTests,
            "test_victorious_drops_its_own_shield_when_might_falls_and_regains_it",
        ),
        (
            linked,
            linked.PublishedLinkedCostUnitTests,
            "test_barbara_checks_seven_controlled_runes_and_branches_on_live_enemy_gear",
        ),
        (
            placement,
            placement.PublishedContextualPlacementTests,
            "test_rengar_ambushes_to_enemy_without_friendly_unit_but_never_to_empty_or_base",
        ),
    )
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TournamentCombatWitness)
    with (
        patch.multiple(wins, pinned_archive=_v136),
        patch.multiple(might, pinned_archive=_v136),
        patch.multiple(linked, pinned_archive=_v136),
        patch.multiple(placement, pinned_archive=_v136),
    ):
        suite.addTests(klass(case) for _, klass, case in cases)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(_main())
