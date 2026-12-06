"""回放 V136 赛事重打、Flow 和激活费用的基准裁定。"""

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

from tests import test_riftbound_v136_completion as completion
from tests.riftbound_public_goldens import pinned_archive, replay_public_choice

RELEASE = "6fe85e10ada222758628ce1af115ac8d16e2bd8a3ab8370c1b48ddb4780c0ed9"
SNAPSHOT = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"

CASES = (
    (
        "kennen-keeper-of-balance",
        "paid_stun",
        "RiftboundPaidStun",
        "test_normal_play_and_attack_each_have_their_own_paid_stun",
    ),
    (
        "kennen-keeper-of-balance",
        "paid_stun",
        "RiftboundPaidStun",
        "test_hidden_stun_remembers_play_location_and_source_incarnation",
    ),
    (
        "curator-of-the-sands",
        "completed_activations",
        "CompletedActivation",
        "test_curator_uses_activated_base_energy_then_pays_exhaust_with_up_to_two_targets",
    ),
    (
        "curator-of-the-sands",
        "completed_activations",
        "CompletedActivation",
        "test_curator_checks_printed_permanent_cost_after_discounted_play",
    ),
    (
        "tail-cloaked-matriarch",
        "linked_cost_unit",
        "LinkedCostUnit",
        "test_empowered_matriarch_targets_own_trash_and_waives_both_printed_costs",
    ),
    (
        "meticulous-restorationist",
        "trash_recovery",
        "TrashRecovery",
        "test_restorationist_plays_exact_trash_source_for_order_power_after_completed_big_play",
    ),
    (
        "kharox",
        "burn_sequences",
        "BurnSequence",
        "test_kharox_burns_opponent_then_can_play_a_unit_from_their_trash",
    ),
    (
        "shuriken-flip",
        "extended_ordered_moves",
        "ExtendedOrderedMove",
        "test_shuriken_flip_flow_accepts_rainbow_and_skips_or_deals_independent_damage",
    ),
    (
        "last-rites",
        "equipment_physical_costs",
        "PhysicalEquipment",
        "test_last_rites_recycles_exactly_two_and_plays_the_original_unit_for_full_price",
    ),
    (
        "last-rites",
        "equipment_physical_costs",
        "PhysicalEquipment",
        "test_last_rites_weaponmaster_needs_two_recycles_and_retains_chaos_power",
    ),
)


class V136KennenWitness(completion.PublishedRiftboundV136CompletionTests):
    def test_kennen_burns_and_grants_flow_to_one_physical_spell(self):
        kennen = completion.KENNEN_STORM_OF_SHURIKEN
        discipline = completion._DISCIPLINE
        site = completion._OTHER
        fixture, world, loaded, bootstrap, state = self._arena(
            units=(kennen,), spells=(discipline,)
        )
        mover = self._spawn_unit(world, loaded, bootstrap, "A", "A.base", kennen)
        source = world.create(kennen, "A", "A.hand", traits={"kind": "unit"})
        spells = [
            world.create(discipline, "A", "A.trash", traits={"kind": "spell"})
            for _ in range(2)
        ]
        for _ in range(4):
            world.create(discipline, "A", "A.deck", traits={"kind": "spell"})
        for dom in ("chaos", "mind", "calm", "order", "body", "fury"):
            self._runes(world, "A", dom, 6)
        driver = self._driver(
            fixture, world, loaded, registration_bootstrap=bootstrap, **state
        )
        driver.pick(
            "A",
            "main",
            "play_unit",
            handle=self._handle(driver, source),
            destination="A.base",
        )
        driver.pass_priority()
        driver.request("A", "main")
        self.assertEqual(
            completion.fixtures._facts(driver.game, "CardsBurned", seat="A")[
                -1
            ].payload["count"],
            2,
        )
        self._helper._move(self, driver, "A", site, mover)
        driver.pick("A", "showdown_focus", "pass")
        driver.pick("B", "showdown_focus", "pass")

        def finish(branch):
            target, not_granted = (self._handle(branch, spell) for spell in spells)
            branch.pick("A", "kennen_trash_spell", "choose_trash_spell", handle=target)
            branch.pass_priority()
            request = branch.request("A", "main")
            options = [
                option
                for option in request["candidates"]
                if option["action"] == "play_spell"
            ]
            (granted,) = [
                option
                for option in options
                if option.get("flow") and option.get("handle") == target
            ]
            self.assertTrue(
                all(option.get("handle") != not_granted for option in options)
            )
            printed = loaded.dialect.spells[discipline]
            self.assertEqual(
                (granted["energy"], granted["power"]), (printed.energy, printed.power)
            )
            branch.pick("A", "main", "play_spell", handle=target)
            branch.pick(
                "A",
                "declare_targets",
                "choose_target",
                handle=self._handle(branch, mover),
            )
            branch.pass_priority()
            branch.request("A", "main")
            self.assertEqual(branch.game.world.locate(spells[0]), "A.banish")
            self.assertEqual(branch.game.world.locate(spells[1]), "A.trash")

        replay_public_choice(driver, "A", "kennen_trash_spell", finish)


def _v136(test, _generation):
    return pinned_archive(test, 136)


def _run(archive: Path) -> dict:
    records = []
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
        cases = []
        for card, module_name, class_name, case in CASES:
            module = importlib.import_module(f"tests.test_riftbound_{module_name}")
            bindings.enter_context(patch.object(module, "pinned_archive", _v136))
            cases.append((card, getattr(module, f"Published{class_name}Tests"), case))
        cases.append(
            (
                "kennen-storm-of-shuriken",
                V136KennenWitness,
                "test_kennen_burns_and_grants_flow_to_one_physical_spell",
            )
        )
        suite = unittest.TestSuite()
        for card, test_class, case in cases:
            card = f"riftbound:{card}"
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
