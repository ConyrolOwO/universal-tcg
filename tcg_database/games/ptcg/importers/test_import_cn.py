"""简中标准卡池的快照与字段回归测试。"""

import hashlib
import json
import os
import unittest
from collections import Counter

from . import import_cn as source


class ImportTest(unittest.TestCase):
    """验证独立于外部网络的规则与本地快照。"""

    def test_deck_name(self):
        """博士与老大的卡面人物不形成额外的构筑槽位。"""
        self.assertEqual(source._name({"cardName": "博士的研究（红豆杉博士）"}), "博士的研究")
        self.assertEqual(source._name({"cardName": "老大的指令（坂木）"}), "老大的指令")

    def test_evolution_parent(self):
        """区分训练家前缀、地区形态和化石。"""
        family = {"索罗亚克": "索罗亚", "椰蛋树": "蛋蛋"}
        self.assertEqual(source._parent("N的索罗亚克ex", family), "N的索罗亚")
        self.assertEqual(source._parent("洗翠 索罗亚克", family), "洗翠 索罗亚")
        self.assertEqual(source._parent("阿罗拉 椰蛋树ex", family), "蛋蛋")
        self.assertEqual(source._parent("触手百合", family), "古老的根状化石")

    def test_rules_sections(self):
        """特性或招式正文不可被末尾的通用限制覆盖。"""
        self.assertEqual(
            source._trainer_text("条件|招式|效果|在自己的回合可以使用任意张物品卡。"),
            "条件\n招式\n效果",
        )

    @unittest.skipUnless(
        os.getenv("TCG_DATA_DIR"),
        "先执行 import_cn.py --fetch",
    )
    def test_snapshot(self):
        """核对离线快照、编号唯一性和仅限当前环境的别名。"""
        cards = source._load(source.source_dir(), False)
        self.assertEqual(len(cards), len({c["id"] for c in cards}))
        self.assertEqual(
            Counter(c["kind"] for c in cards),
            {
                "pokemon": 2192,
                "basic_energy": 8,
                "special_energy": 14,
                "item": 86,
                "tool": 50,
                "supporter": 96,
                "stadium": 29,
            },
        )
        self.assertTrue(all(c["mark"] in source.MARKS for c in cards))
        aliases = {k: c for c in cards for k in c["prints"]}
        self.assertEqual(len(aliases), 6576)
        self.assertNotIn("SVP-498", aliases)
        self.assertNotIn("30thC-136", aliases)
        self.assertIn("30thP-040", aliases)
        self.assertEqual(aliases["CS1DC-196"]["name"], "博士的研究")
        self.assertEqual(aliases["CBB7C-0307"]["name"], "小霞的可达鸭")
        self.assertEqual(aliases["SVP-489"]["attacks"][0]["damage"], "300")
        for key in ("CSVH5C-003", "CSVNC-010", "SVP-319"):
            self.assertEqual(aliases[key]["id"], "ptcg:cn-csvh5c-003")
            self.assertIn("附着于自己的宝可梦身上", aliases[key]["attacks"][0]["text"])
        self.assertNotEqual(aliases["151C-001"]["id"], aliases["30thP-001"]["id"])
        payload = (json.dumps(cards, ensure_ascii=False, indent=2) + "\n").encode()
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "2470787d05c51732403f30a4c59e38b1b9eda66e29a186172e8b24117aae0eae",
        )


if __name__ == "__main__":
    unittest.main()
