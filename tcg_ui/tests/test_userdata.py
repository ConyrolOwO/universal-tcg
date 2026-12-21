"""验证只读快照、跨席位指纹、重入与原件保护。"""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from tcg_ui.tools.migrate_userdata import migrate


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    src = tmp_path / "old"
    decks = src / "custom_decks"
    drafts = src / "drafts"
    decks.mkdir(parents=True)
    drafts.mkdir()
    release = tmp_path / "data"
    catalog = release / "packs/ptcg/catalog.json"
    catalog.parent.mkdir(parents=True)
    catalog.write_bytes(b'{"cards":[{"key":"a"},{"key":"b"}]}')
    index = release / "manifests/ptcg/current.json"
    index.parent.mkdir(parents=True)
    index.write_text(
        json.dumps(
            {"ui": {"path": "packs/ptcg/catalog.json", "sha256": hashlib.sha256(catalog.read_bytes()).hexdigest()}}
        ),
        encoding="utf-8",
    )
    return release, decks, drafts, "phase5"


def test_round_trip_and_retry(tmp_path: Path) -> None:
    """用 Rust 已定标的卡组和未满 60 张的两席草稿核对字节与指纹"""
    args = _fixture(tmp_path)
    root, decks, drafts, batch = args
    original = Path(__file__).resolve().parents[2] / "tcg_database/games/riftbound/decks/benchmark/master_yi.json"
    shutil.copyfile(original, decks / "中文.json")
    (drafts / "pair.json").write_bytes(b'[["a","b","a"], ["b","a","a"]]')
    before = {f: f.stat().st_mtime_ns for src in (decks, drafts) for f in src.iterdir()}
    first = migrate(*args)
    assert first == migrate(*args)
    game = first["games"]
    assert game["riftbound"]["items"]["中文.json"]["decks"] == [
        "4e90b143dfe1e92382604453611840dc260e003b508a8f55e606ebc805095260"
    ]
    seat_a, seat_b = game["ptcg"]["items"]["pair.json"]["decks"]
    assert seat_a == seat_b
    for key, src in (("riftbound/custom_decks", decks / "中文.json"), ("ptcg/drafts", drafts / "pair.json")):
        snap = root / "userdata/.migration-snapshots" / batch / key / src.name
        target = root / "userdata/default" / key / src.name
        assert not snap.stat().st_mode & 0o222
        assert not snap.samefile(src) and not target.samefile(snap) and not src.samefile(target)
        assert snap.read_bytes() == target.read_bytes() == src.read_bytes()
        assert src.stat().st_mtime_ns == before[src]
    (drafts / "pair.json").write_bytes(b"[[],[]]")
    with pytest.raises(FileExistsError):
        migrate(*args)
    with pytest.raises(FileExistsError):
        migrate(*args[:3], "next")
    assert target.read_bytes() == b'[["a","b","a"], ["b","a","a"]]'


def test_preflight_and_empty_sources(tmp_path: Path) -> None:
    """无输入不制造样本，非法草稿阻止整批进入默认用户目录"""
    args = _fixture(tmp_path)
    root, decks, drafts, _ = args
    (drafts / "bad.json").write_bytes(b'[["unknown"],[]]')
    with pytest.raises(ValueError, match="未知卡号"):
        migrate(*args)
    assert not (root / "userdata/default").exists()
    (drafts / "bad.json").unlink()
    result = migrate(root, decks, drafts, "empty")
    assert all(g["source"] == g["target_matched"] == 0 for g in result["games"].values())
    with pytest.raises(ValueError):
        migrate(root, root / "userdata/default/riftbound/custom_decks", drafts, "overlap")
    with pytest.raises(ValueError):
        migrate(root, decks, drafts, "../traversal")
