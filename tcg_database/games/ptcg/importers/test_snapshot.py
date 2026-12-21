"""冻结简中标准发行的独立性、完整性和配对回归。"""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .build_cn import _build
from .snapshot import DEFINITION, data_root, verify_pair, verify_release


class ReleaseTest(unittest.TestCase):
    """在读取外部资产前拒绝错误的游戏、快照、路径及指纹"""

    def test_identity_and_asset_mismatches(self):
        """拒绝串用其他游戏或旧快照、越界路径、摘要替换和重复字段"""
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, TCG_DATA_DIR=directory):
            manifest = Path(directory) / "test.json"
            release = dict(DEFINITION, git_sha="a" * 40)
            cases = {
                "game_id": "mtg",
                "format_id": "expanded",
                "snapshot_id": "ptcg-cn-standard-2026-12-20",
                "git_sha": "x",
                "pack": dict(DEFINITION["pack"], path="../ptcg-cn.tcgpak"),
                "ui": dict(DEFINITION["ui"], pack_sha256="0" * 64),
                "sources": {},
                "card_ids_sha256": "0" * 64,
            }
            for key, value in cases.items():
                with self.subTest(key=key):
                    manifest.write_text(json.dumps({**release, key: value}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, key):
                        verify_release(manifest)
            manifest.write_text('{"game_id":"mtg","game_id":"ptcg"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "重复"):
                verify_release(manifest)

    def test_only_explicit_data_root(self):
        """禁用旧仓目录、当前工作目录和归档回退"""
        with patch.dict(os.environ, TCG_DATA_DIR=""), self.assertRaisesRegex(ValueError, "TCG_DATA_DIR"):
            data_root()

    def test_build_does_not_overwrite(self):
        """候选目录已存在时立即退出，不覆盖任何活动文件"""
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            marker = destination / "ptcg-cn.tcgpak"
            marker.write_bytes(b"previous")
            for frozen in (False, True):
                with self.assertRaises(FileExistsError):
                    _build(Path("tcg-db"), Path("standard-cn.json"), destination, frozen=frozen)
                self.assertEqual(marker.read_bytes(), b"previous")


@unittest.skipUnless(os.getenv("TCG_DATA_DIR"), "需要简中标准外部资产")
class FrozenPairTest(unittest.TestCase):
    """使用真实的简中标准卡源和运行二件验证配对"""

    def test_release(self):
        """独立清单副本必须能对齐全部六件实物与版本化脚本"""
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "test.json"
            manifest.write_text(json.dumps(dict(DEFINITION, git_sha="a" * 40)), encoding="utf-8")
            self.assertEqual(verify_release(manifest)["card_count"], 2475)

    def test_reject_corrupt_pair(self):
        """包与卡表不能互换，任一实物的单字节变更也必须报错"""
        pack = data_root() / DEFINITION["pack"]["path"]
        ui = data_root() / DEFINITION["ui"]["path"]
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_pair(ui, pack)
        with tempfile.TemporaryDirectory() as directory:
            modified = Path(directory) / "corrupt"
            for source in (pack, ui):
                with self.subTest(source=source.name):
                    data = bytearray(source.read_bytes())
                    data[-1] ^= 1
                    modified.write_bytes(data)
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        if source == pack:
                            verify_pair(modified, ui)
                        else:
                            verify_pair(pack, modified)

    def test_reject_wrong_internal_binding_and_reordered_rows(self):
        """即使重新登记变更后的卡表摘要，也要核对内部绑定和行序"""
        pack = data_root() / DEFINITION["pack"]["path"]
        original = json.loads((data_root() / DEFINITION["ui"]["path"]).read_bytes())
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / "index.json"
            for message, change in (
                ("配对", {"sha256": "0" * 64}),
                ("行序", {"cards": original["cards"][::-1]}),
            ):
                with self.subTest(message=message):
                    data = json.dumps({**original, **change}, ensure_ascii=False).encode()
                    index.write_bytes(data)
                    with (
                        patch.dict(DEFINITION["ui"], sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)),
                        self.assertRaisesRegex(ValueError, message),
                    ):
                        verify_pair(pack, index)
