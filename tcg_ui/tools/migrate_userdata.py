"""只读快照、逐套验真和本机工作台导入。PTCG 输入为从旧站点显式导出的两席数组。"""

import argparse
import hashlib
import json
import os
import re
import stat
from collections import Counter
from pathlib import Path


def _safe(path: Path) -> Path:
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"需要不含上级跳转的绝对路径 {path}")
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"不跟随联接 {part}")
        if not stat.S_ISDIR(info.st_mode) and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise ValueError(f"需要独立普通文件 {part}")
    return path


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files(folder: Path) -> dict[str, str]:
    result = {}
    for file in sorted(_safe(folder).iterdir()):
        if not _safe(file).is_file() or file.suffix != ".json" or file.stat().st_size > 1024 * 1024:
            raise ValueError(f"需单独核查的输入 {file}")
        result[file.name] = _digest(file.read_bytes())
    return result


def _copy(data: bytes, path: Path, *, freeze: bool) -> None:
    if not _safe(path).exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
        if freeze:
            path.chmod(stat.S_IREAD)
    if path.read_bytes() != data or (freeze and path.stat().st_mode & 0o222):
        raise FileExistsError(f"副本冲突或未锁定，拒绝覆盖 {path}")


def _identity(game: str, sections: dict[str, Counter[str]]) -> str:
    # 对齐 tcg-pack::DeckSpec::deck_sha256 的 tcg.deck.v1 编码，忽略元数据与条目顺序。
    sha = hashlib.sha256(b"tcg.deck.v1\0")

    def number(n: int) -> None:
        sha.update(n.to_bytes(8, "little"))

    def label(s: str) -> None:
        encoded = s.encode("utf-8")
        number(len(encoded))
        sha.update(encoded)

    label(game)
    number(sum(bool(values) for values in sections.values()))
    for key, counts in sorted(sections.items()):
        if not counts:
            continue
        label(key)
        number(len(counts))
        for card, count in sorted(counts.items()):
            label(card)
            number(count)
    return sha.hexdigest()


def _cards(root: Path) -> set[str]:
    release = json.loads(_safe(root / "manifests/ptcg/current.json").read_bytes())
    entry = release["ui"]
    path = _safe(root / entry["path"])
    if not path.is_relative_to(root / "packs/ptcg") or _digest(path.read_bytes()) != entry["sha256"]:
        raise ValueError("PTCG 简中卡表与清单不符")
    return {card["key"] for card in json.loads(path.read_bytes())["cards"]}


def _fingerprints(data: bytes, game: str, cards: set[str]) -> list[str]:
    value = json.loads(data.decode("utf-8"))
    if game == "ptcg":
        if len(data) > 65536 or not isinstance(value, list) or len(value) != 2:
            raise ValueError("PTCG 每份应为两席草稿")
        for seat in value:
            if (
                not isinstance(seat, list)
                or len(seat) > 60
                or any(not isinstance(key, str) or key not in cards for key in seat)
            ):
                raise ValueError("PTCG 草稿超长或有未知卡号")
        return [_identity(game, {"main": Counter(seat)}) for seat in value]

    deck = value.get("deck", value)
    if deck.get("game_id") != game or not deck.get("sections"):
        raise ValueError("符文战场卡组游戏或分区不符")
    sections: dict[str, Counter[str]] = {}
    for name, entries in deck["sections"].items():
        if not name or not isinstance(entries, list):
            raise ValueError("卡组分区格式有误")
        sections[name] = Counter()
        for entry in entries:
            card, count = entry["card_id"], entry["count"]
            if not isinstance(card, str) or not card or type(count) is not int or not 0 < count < 2**32:
                raise ValueError("牌组条目缺少有效卡号或张数")
            sections[name][card] += count
    return [_identity(game, sections)]


def migrate(root: Path, riftbound: Path, ptcg: Path, batch: str) -> dict:
    """先生成全批次独立只读副本，再导入本机默认用户目录

    Args:
        root: 发行数据根。
        riftbound: 符文战场自组牌目录。
        ptcg: 明确导出的旧浏览器草稿目录。
        batch: 每次源集合的唯一标识。相同内容允许反复执行。

    Returns:
        含各游戏文件数量、源字节摘要、逐套指纹和目标匹配数的回执。

    Raises:
        ValueError: 路径、发行或牌组格式错误。
        FileExistsError: 当前批次或目标发生冲突。
        OSError: 文件读写失败或来源在导入期间改变。
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", batch):
        raise ValueError("无效批次名")
    base = _safe(root / "userdata")
    snap = _safe(base / ".migration-snapshots" / batch)
    live = _safe(base / "default")
    sources = {"riftbound/custom_decks": riftbound, "ptcg/drafts": ptcg}
    for source in sources.values():
        if any(source.is_relative_to(p) or p.is_relative_to(source) for p in (snap, live)):
            raise ValueError("源与快照或工作台目录不能重叠")
    inventory = {key: _files(folder) for key, folder in sources.items()}
    receipt = {"batch": batch, "algorithm": "tcg.deck.v1", "games": {}}
    for key, folder in sources.items():
        _safe(snap / key).mkdir(parents=True, exist_ok=True)
        for name in inventory[key]:
            _copy(_safe(folder / name).read_bytes(), snap / key / name, freeze=True)
        if _files(snap / key) != inventory[key]:
            raise FileExistsError("源或批次集合已变化，请检查后使用新批次")

    cards = _cards(root) if inventory["ptcg/drafts"] else set()
    for key, files in inventory.items():
        game = key.split("/")[0]
        items = {}
        for name, sha in files.items():
            frozen = (snap / key / name).read_bytes()
            target = _safe(live / key / name)
            if target.exists() and target.read_bytes() != frozen:
                raise FileExistsError(f"本机已有不同内容，未覆盖 {target}")
            items[name] = {"sha256": sha, "decks": _fingerprints(frozen, game, cards)}
        receipt["games"][game] = {"source": len(files), "items": items}

    for key, folder in sources.items():
        if _files(folder) != inventory[key]:
            raise OSError("来源有变化，停止导入")
    for key, files in inventory.items():
        game = key.split("/")[0]
        _safe(live / key).mkdir(parents=True, exist_ok=True)
        record = receipt["games"][game]
        for name, sha in files.items():
            target = live / key / name
            frozen = _safe(snap / key / name).read_bytes()
            if _digest(frozen) != sha:
                raise OSError("快照发生变化")
            _copy(frozen, target, freeze=game == "ptcg")
            actual = target.read_bytes()
            if _digest(actual) != sha or _fingerprints(actual, game, cards) != record["items"][name]["decks"]:
                raise OSError(f"目标核对失败 {target}")
        matches = _files(live / key).items() & files.items()
        if len(matches) != len(files):
            raise OSError("目标文件数或摘要不符")
        record["target_matched"] = len(matches)
        record["decks_matched"] = sum(len(item["decks"]) for item in record["items"].values())
    body = json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    _copy(body.encode("utf-8"), snap / "receipt.json", freeze=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--riftbound", type=Path, required=True)
    parser.add_argument("--ptcg", type=Path, required=True)
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    result = migrate(Path(os.environ["TCG_DATA_DIR"]), args.riftbound, args.ptcg, args.batch)
    for game_id, report in result["games"].items():
        print(game_id, {k: v for k, v in report.items() if k != "items"})
