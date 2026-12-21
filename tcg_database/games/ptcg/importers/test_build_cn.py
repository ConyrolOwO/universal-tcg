"""冻结卡池的可执行范围、招式匹配与组牌入口一致性。"""

import csv
import hashlib
import json
import os
import unittest

from .build_cn import RULES, _compile_card
from .snapshot import data_root, source_dir
from .techniques import compile_attack


def _attack(text, damage="", cost="C"):
    return compile_attack({"name": "测试", "text": text, "damage": damage, "cost": cost})


class TechniqueTest(unittest.TestCase):
    """完整解析组合效果，避免按第一句放行。"""

    def test_unknown_remainder_is_blocked(self):
        """未知的第二句必须阻止整招上线。"""
        self.assertIsNotNone(_attack("从自己牌库上方抽取2张卡牌。"))
        self.assertIsNone(_attack("从自己牌库上方抽取2张卡牌。加入额外效果。", "10"))
        self.assertIsNone(_attack("", "20", "Z"))
        self.assertIsNone(_attack("", "20+"))
        self.assertIsNone(_attack("回复这只宝可梦「20」HP。", "20+"))
        self.assertIsNone(_attack("令对手的战斗宝可梦陷入【睡眠】和【麻痹】状态。"))

    def test_formula_must_match_printed_numbers(self):
        """区分基础值、乘数和减数。"""
        hits = "抛掷2次硬币，造成正面次数×30伤害。"
        self.assertIsNone(_attack(hits, "20×"))
        self.assertEqual(_attack(hits, "30×")["technique"], {"kind": "heads", "n": 2, "value": 30})
        minus = "这个招式的伤害会被减少相当于这只宝可梦身上放置的伤害指示物数量×20的数值。"
        self.assertEqual(_attack(minus, "130-")["damage"]["value"], 130)
        self.assertIsNone(_attack(minus, "130"))

    def test_field_attachment_has_target(self):
        """同名异文中的己方目标与自身目标不可混用。"""
        text = "选择自己牌库中1张「基本【草】能量」，附着于自己的宝可梦身上。并重洗牌库。"
        self.assertEqual(
            _attack(text)["technique"],
            {"kind": "attach_deck_up_field", "value": 1, "n": 3},
        )
        self.assertEqual(
            _attack(text.replace("自己的", "这只"))["technique"]["kind"],
            "attach_deck_up_self",
        )
        self.assertIsNone(_attack(text.removesuffix("并重洗牌库。")))


class BuildTest(unittest.TestCase):
    """卡源、逐卡清单与前端实际展示应一致。"""

    @unittest.skipUnless(
        os.getenv("TCG_DATA_DIR"),
        "本地简中快照尚未构建",
    )
    def test_frozen_pool(self):
        """刻意删去一个攻击脚本时也不能靠空 YAML 进入可用卡池。"""
        base = data_root() / "packs/ptcg"
        cards = json.loads((source_dir() / "standard-cn.json").read_bytes())
        ui = json.loads((base / "ptcg-cn-ui.json").read_bytes())
        self.assertEqual(
            ui["sha256"],
            hashlib.sha256((base / "ptcg-cn.tcgpak").read_bytes()).hexdigest(),
        )
        with (RULES / "coverage.csv").open(encoding="utf-8-sig", newline="") as stream:
            status = {row["id"]: row["status"] for row in csv.DictReader(stream)}
        ready = {c["id"] for c in ui["cards"]}
        disabled = {c["key"] for c in ui["pending"]}
        self.assertEqual((len(ready), len(disabled)), (2475, 0))
        self.assertEqual(sum(len(c["attacks"]) for c in ui["cards"]), 3350)
        self.assertEqual(sum(len(c["prints"]) for c in ui["cards"]), 6576)
        self.assertFalse(ready & disabled)
        self.assertEqual(ready | disabled, {c["id"] for c in cards})
        self.assertEqual(ready, {"ptcg:cn-" + p.stem for p in (RULES / "cards").glob("*.yaml")})
        for deck in ui["decks"]:
            self.assertEqual(len(deck), 60)
            self.assertTrue(set(deck) <= ready)
        for c in cards:
            _, script, reasons = _compile_card(c)
            key = c["id"]
            self.assertEqual(bool(script), key in ready, key)
            self.assertEqual(bool(reasons), key in disabled, key)
            self.assertEqual(status[key], "ready" if key in ready else "pending", key)
        unit = next(c for c in cards if c["kind"] == "pokemon" and c["id"] in ready)
        unit["attacks"][0]["text"] += "未知追加条件。"
        self.assertIsNone(_compile_card(unit)[1])


if __name__ == "__main__":
    unittest.main()
