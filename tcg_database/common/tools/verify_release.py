"""只读核对当前发行清单、资产副本和 Git 中的卡组文件"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[3]


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file(root: Path, name: str, *, asset: bool = False) -> Path:
    rel = PurePosixPath(name)
    if (
        not rel.parts
        or rel.is_absolute()
        or ".." in rel.parts
        or "\\" in name
        or ":" in name
    ):
        raise ValueError(f"清单路径越界 {name}")
    path = root
    for part in rel.parts:
        path /= part
        info = path.lstat()
        flags = getattr(info, "st_file_attributes", 0)
        if stat.S_ISLNK(info.st_mode) or flags & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"拒绝联接 {path}")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"需要普通文件 {path}")
    if asset and (info.st_nlink != 1 or info.st_mode & 0o222):
        raise ValueError(f"需要独立只读副本 {path}")
    return path


def _check(root: Path, entry: dict) -> Path:
    path = _file(root, entry["path"], asset=True)
    if path.stat().st_size != entry["bytes"] or _digest(path) != entry["sha256"]:
        raise ValueError(f"资产大小或摘要不符 {path}")
    return path


def _split(root: Path, release: dict, split: str, seen: set[str]) -> int:
    entry = release["decks"][split]
    index = json.loads(_check(root, entry).read_bytes())
    for key in ("game_id", "git_sha"):
        if index[key] != release[key]:
            raise ValueError(f"卡组索引的 {key} 不符")
    rows = index["decks"]
    if index["split"] != split or len(rows) != entry["count"] or not rows:
        raise ValueError(f"卡组分区或数量不符 {split}")
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["deck_id"]):
        deck_id = row["deck_id"]
        path = _file(REPO, row["path"])
        raw = path.read_bytes()
        spec = json.loads(raw)
        if deck_id in seen or spec["deck_id"] != deck_id:
            raise ValueError(f"卡组 ID 不符或分区重复 {path}")
        if (
            spec["deck"]["game_id"] != release["game_id"]
            or hashlib.sha256(raw).hexdigest() != row["file_sha256"]
        ):
            raise ValueError(f"卡组文件与已审计的原件不符 {path}")
        seen.add(deck_id)
        digest.update(f"{row['deck_sha256']}  {deck_id}\n".encode())
    if digest.hexdigest() != entry["aggregate_sha256"]:
        raise ValueError(f"卡组玩法指纹汇总不符 {split}")
    return len(rows)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", required=True)
    parser.add_argument("--host", choices=("local", "4090-2"), required=True)
    args = parser.parse_args()
    if not os.environ.get("TCG_DATA_DIR"):
        parser.error("请先设置 TCG_DATA_DIR")
    root = Path(os.environ["TCG_DATA_DIR"]).resolve(strict=True)
    current = _file(root, f"manifests/{args.game}/current.json", asset=True)
    release = json.loads(current.read_bytes())
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    if release["game_id"] != args.game or release["git_sha"] != head:
        raise ValueError("清单与当前游戏或 Git 提交不符")
    files = [release["pack"], release["embeddings"], release["embeddings"]["index"]]
    files.extend(release.get("evaluation_packs", []))
    files.extend(
        model for model in release["models"] if args.host in model["availability"]
    )
    for item in files:
        _check(root, item)
    seen: set[str] = set()
    counts = {
        split: _split(root, release, split, seen) for split in ("train", "holdout")
    }
    print(
        json.dumps(
            {
                "git_sha": head,
                "manifest_sha256": _digest(current),
                "files": len(files),
                **counts,
            }
        )
    )


if __name__ == "__main__":
    _main()
