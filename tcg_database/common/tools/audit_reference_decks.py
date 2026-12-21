"""逐套核验参考卡组迁移，输出可供双端清单使用的 JSON

先在仓库根运行 cargo build --locked -p tcg-db --example deck_fingerprints。
基线取自本仓 Git 对象。迁移前后均由同一 Rust 程序调用 DeckSpec.deck_sha256。
"""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE_COMMIT = "fec997cc04f0bf299dfc6d950e17f06221aa589c"
BASE_DIR = Path("decks/reference")
GAMES = Path("tcg_database/games")
PROGRAM = "deck_fingerprints.exe" if os.name == "nt" else "deck_fingerprints"
FINGERPRINTER = ROOT / "target/debug/examples" / PROGRAM
GROUPS = {
    "preconstructed": ("historical_preconstructed", "preconstructed"),
    "benchmark": ("benchmark", "benchmark"),
    "tournament": ("tournament", "train"),
    "tournament-ood/city": ("tournament_ood", "holdout"),
    "tournament-ood/major": ("tournament_ood", "holdout"),
}


def _git(*args: str, data: bytes | None = None) -> bytes:
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args],
        cwd=ROOT,
        input=data,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )


def _baseline(staging: Path) -> dict[str, bytes]:
    """按 Git blob 原字节提取基线，不使用 checkout 的换行转换"""
    listing = _git("ls-tree", "-r", "-z", BASE_COMMIT, "--", BASE_DIR.as_posix())
    blobs = {}
    for entry in listing.rstrip(b"\0").split(b"\0"):
        descriptor, raw_name = entry.split(b"\t", 1)
        name = raw_name.decode()
        if not name.lower().endswith(".json"):
            continue
        mode, kind, oid = descriptor.split()
        if mode != b"100644" or kind != b"blob":
            raise ValueError(f"基线卡组不是普通文件 {name}")
        blobs[name] = oid

    if len(blobs) != 146:
        raise ValueError(f"基线应有 146 份卡组，实际 {len(blobs)} 份")

    request = b"\n".join(blobs.values()) + b"\n"
    batch = io.BytesIO(_git("cat-file", "--batch", data=request))
    files = {}
    for name, oid in blobs.items():
        actual_oid, kind, length = batch.readline().split()
        data = batch.read(int(length))
        complete = len(data) == int(length) and batch.read(1) == b"\n"
        if actual_oid != oid or kind != b"blob" or not complete:
            raise ValueError(f"无法完整读取 Git 对象 {name}")
        path = staging / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[name] = data
    return files


def _index(program: Path, root: Path, directories: list[Path]) -> dict[str, dict]:
    output = subprocess.check_output([program, *directories], cwd=root)
    rows = {}
    ids = set()
    for row in json.loads(output):
        path = Path(row.pop("path")).as_posix()
        if path in rows or row["deck_id"] in ids:
            raise ValueError(f"重复路径或 deck_id {path} {row['deck_id']}")
        rows[path] = row
        ids.add(row["deck_id"])
    return rows


def _audit(program: Path) -> dict:
    target = ROOT / "target"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target, prefix="reference-decks-") as temp:
        staging = Path(temp)
        files = _baseline(staging)
        baseline = _index(program, staging, [BASE_DIR])

    mismatch = baseline.keys() ^ files.keys()
    if mismatch:
        raise ValueError(f"基线卡组索引路径不符 {sorted(mismatch)}")
    directories = (ROOT / GAMES).glob("*/decks")
    migrated = _index(program, ROOT, sorted(p.relative_to(ROOT) for p in directories))
    rows = []
    for name, raw in sorted(files.items()):
        before = baseline[name]
        relative = Path(name).relative_to(BASE_DIR)
        group = relative.parent.as_posix()
        origin, split = GROUPS[group]
        if before["origin_kind"] != origin:
            raise ValueError(f"来源与路径分组不符 {name}")
        path = (GAMES / before["game_id"] / "decks" / relative).as_posix()
        after = migrated.pop(path, None)
        if after is None:
            raise ValueError(f"缺少迁移目标 {name} -> {path}")
        differences = [key for key in before if before[key] != after.get(key)]
        if raw != (ROOT / path).read_bytes() or before != after:
            raise ValueError(f"卡组迁移不一致 {name} -> {path}，差异字段 {differences}")
        rows.append(
            {
                "base_path": name,
                "base_file_sha256": before["file_sha256"],
                "base_deck_sha256": before["deck_sha256"],
                "path": path,
                "group": group,
                "split": split,
                **after,
            }
        )
    if migrated:
        raise ValueError(f"多出未登记卡组 {sorted(migrated)}")

    # Phase 0 以 decks/reference 目录为根，旧工作区的 CRLF 仅用于解释历史磁盘摘要。
    def collection_digest(*, crlf: bool) -> str:
        digest = hashlib.sha256()
        for name, raw in sorted(files.items()):
            relative = Path(name).relative_to(BASE_DIR).as_posix()
            payload = raw.replace(b"\n", b"\r\n") if crlf else raw
            sha256 = hashlib.sha256(payload).hexdigest()
            digest.update(f"{sha256}  {relative}\n".encode())
        return digest.hexdigest()

    return {
        "version": 1,
        "base_commit": BASE_COMMIT,
        "deck_hash_contract": "tcg.deck.v1",
        "count": len(rows),
        "by_game": Counter(row["game_id"] for row in rows),
        "by_split": Counter(row["split"] for row in rows),
        "by_group": Counter(row["group"] for row in rows),
        "base_collection_sha256": collection_digest(crlf=False),
        "base_crlf_projection_sha256": collection_digest(crlf=True),
        "decks": rows,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fingerprinter",
        type=Path,
        default=FINGERPRINTER,
        help="已构建的 deck_fingerprints",
    )
    parser.add_argument("--output", type=Path, help="清单输出路径，默认写到标准输出")
    args = parser.parse_args()
    data = _audit(args.fingerprinter.resolve(strict=True))
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)
    payload = (text + "\n").encode()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
    else:
        sys.stdout.buffer.write(payload)


if __name__ == "__main__":
    _main()
