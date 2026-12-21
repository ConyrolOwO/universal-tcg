"""核对已编译的简中特性及其冻结参数。"""

import json
import os
import unittest

from .abilities import _RULES, compile_ability
from .snapshot import source_dir


class AbilityTest(unittest.TestCase):
    """只接受按正文核验过的印刷版本。"""

    def test_same_name_different_amount(self):
        """同名同效果可有不同数值，勘误前不可默认映射。"""
        for value in (20, 30, 40):
            body = f"这只宝可梦所受到的招式的伤害「-{value}」。"
            compiled = compile_ability({"name": "坚硬身躯", "text": body})
            if value == 40:
                self.assertIsNone(compiled)
            else:
                self.assertEqual(compiled["kind"], "reduce")
                self.assertEqual(compiled["value"], value)

    def test_restrictions_are_not_optional(self):
        """规范化排版时保留行动门槛。"""
        text = "在自己的回合可以使用1次。\n从自己牌库上方抽取1张卡牌。"
        self.assertEqual(compile_ability({"name": "急步", "text": text})["kind"], "draw")
        self.assertIsNone(compile_ability({"name": "急步", "text": text.splitlines()[-1]}))

    @unittest.skipUnless(os.getenv("TCG_DATA_DIR"), "需要独立数据根")
    def test_snapshot(self):
        """确认每个特性分支均来自指定简中快照。"""
        cards = json.loads((source_dir() / "standard-cn.json").read_bytes())
        abilities = [a for card in cards for a in card["abilities"]]
        for card in cards:
            if card["kind"] == "pokemon":
                for ability in card["abilities"]:
                    with self.subTest(card=card["id"], ability=ability["name"]):
                        self.assertIsNotNone(compile_ability(ability))
        compiled = [r for a in abilities if (r := compile_ability(a)) is not None]
        self.assertEqual(len(compiled), 350)
        self.assertEqual(
            {(r["name"], r["kind"], r["value"], r["n"]) for r in compiled},
            {(name, *params) for (name, _), params in _RULES.items()},
        )


if __name__ == "__main__":
    unittest.main()
