"""按 Git 快照定义核对简中标准发行清单、规则包及配套卡表。"""

import argparse
import csv
import hashlib
import json
import os
import re
import struct
from pathlib import Path

GAME = Path(__file__).resolve().parents[1]
RULES = GAME / "rulesets" / "standard-cn"
SCHEMA = GAME / "rulesets" / "schema-dict.yaml"
DEFINITION = json.loads((GAME / "catalog" / "standard-cn.json").read_bytes())


def data_root() -> Path:
    """获取独立数据根目录

    Returns:
        已配置的 TCG_DATA_DIR 绝对路径。

    Raises:
        ValueError: 数据根未配置或不存在。
    """
    path = os.environ.get("TCG_DATA_DIR")
    if not path or not Path(path).is_dir():
        raise ValueError(f"请设置有效的 TCG_DATA_DIR，当前值 {path!r}")
    return Path(path).resolve()


def _path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"清单路径越界 {relative}")
    return path


def source_dir() -> Path:
    """返回简中标准快照的独立原件目录"""
    return _path(data_root(), DEFINITION["sources"]["standard-cn.json"]["path"]).parent


def _verified(path: Path, expected: dict) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少 {path}，预期 SHA-256={expected['sha256']}，TCG_DATA_DIR={os.getenv('TCG_DATA_DIR')}"
        )
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected["sha256"] or len(data) != expected["bytes"]:
        raise ValueError(f"{path} 长度或 SHA-256 不符，预期 {expected['sha256']}，实际 {digest}")
    return data


def verify_pair(pack_path: Path, ui_path: Path) -> dict:
    """验证同一份冻结规则包与界面卡表

    Args:
        pack_path: 待验证的规则包。
        ui_path: 待验证的配套卡表。

    Returns:
        已核验的界面卡表。

    Raises:
        FileNotFoundError: 缺少运行文件。
        ValueError: 摘要、包头身份、卡牌行序、印次或示例牌组不符。
    """
    pack = _verified(pack_path, DEFINITION["pack"])
    ui = json.loads(_verified(ui_path, DEFINITION["ui"]))
    # 固定头布局来自 tcg-pack::game_pack::container，完整归档由 tcg-db inspect-pack 验证。
    magic, version, size, ir, dialect, body_size, game_len, snapshot_len = struct.unpack_from("<8sHHHHQHH", pack)
    meta = DEFINITION["pack"]
    if (
        magic != b"TCGPAK\0\0"
        or (version, size, body_size) != (meta["pack_format_version"], 256, len(pack) - 256)
        or (ir, dialect) != (meta["ir_abi_version"], meta["dialect_abi_version"])
        or pack[64 : 64 + game_len] != DEFINITION["game_id"].encode()
        or pack[128 : 128 + snapshot_len] != DEFINITION["snapshot_id"].encode()
    ):
        raise ValueError("规则包格式、ABI 或快照身份不符")
    if not ui.get("sha256") == DEFINITION["ui"]["pack_sha256"] == meta["sha256"]:
        raise ValueError("界面卡表与规则包配对摘要不符")
    cards = ui["cards"]
    ids = [c["key"] for c in cards]
    keys = set(ids)
    if (
        len(keys) != len(cards)
        or len(keys) != DEFINITION["card_count"]
        or ui["pending"]
        or any(c["key"] != c["id"] for c in cards)
        or hashlib.sha256("".join(key + "\n" for key in ids).encode()).hexdigest() != DEFINITION["card_ids_sha256"]
    ):
        raise ValueError("界面卡牌定义、行序或覆盖不符")
    prints = [alias for c in cards for alias in c["prints"]]
    if len(prints) != len(set(prints)) or len(prints) != DEFINITION["print_count"]:
        raise ValueError("印次索引有重复或缺漏")
    if len(ui["decks"]) != 2 or any(
        len(deck) != DEFINITION["deck_rules"]["main_deck_size"] or set(deck) - keys for deck in ui["decks"]
    ):
        raise ValueError("简中示例牌组数量、长度或卡号不符")
    return ui


def _unique_fields(pairs: list[tuple]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("发行清单字段重复")
    return fields


def verify_release(manifest: Path | None = None) -> dict:
    """验证简中标准发行的六份实物、源卡表、界面索引与规则清单

    Args:
        manifest: 指定发行清单，默认读取数据根下的 manifests/ptcg/current.json。

    Returns:
        通过校验的发行清单。

    Raises:
        FileNotFoundError: 实物或冻结定义文件缺失。
        ValueError: 清单、摘要、规则或配对不符。
    """
    root = data_root()
    manifest = manifest or _path(root, "manifests/ptcg/current.json")
    release = json.loads(manifest.read_bytes(), object_pairs_hook=_unique_fields)
    if (
        not isinstance(release, dict)
        or not isinstance(release.get("git_sha"), str)
        or not re.fullmatch(r"[a-f0-9]{40}", release["git_sha"])
    ):
        raise ValueError("发行清单缺少有效 git_sha")
    # 路径及摘要必须同时匹配 Git 里的冻结定义，拒绝同时替换文件和发行清单。
    for key, expected in DEFINITION.items():
        if json.dumps(release.get(key), sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"发行清单与简中标准快照不符 {key}")
    ui = verify_pair(_path(root, release["pack"]["path"]), _path(root, release["ui"]["path"]))
    sources = release["sources"]
    for name, entry in sources.items():
        data = _verified(_path(root, entry["path"]), entry)
        if name == "standard-cn.json":
            cards = json.loads(data)
            if [(c["id"], c["prints"]) for c in cards] != [(c["key"], c["prints"]) for c in ui["cards"]]:
                raise ValueError("源表与界面索引的卡号或印次不符")
    with (RULES / "coverage.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [(r["id"], int(r["prints"]), r["status"]) for r in csv.DictReader(stream)]
    if rows != [(c["key"], len(c["prints"]), "ready") for c in ui["cards"]]:
        raise ValueError("逐卡覆盖清单与界面索引不符")
    if {p.name for p in (RULES / "cards").glob("*.yaml")} != {
        c["key"].removeprefix("ptcg:cn-") + ".yaml" for c in ui["cards"]
    }:
        raise ValueError("冻结脚本集合与界面索引不符")
    return release


def verify_candidate(directory: Path) -> None:
    """逐文件核对独立重建的规则目录及运行配对

    Args:
        directory: 不带 --frozen 的构建输出目录。

    Raises:
        ValueError: 规则文件名、内容或运行资产不符合冻结定义。
        FileNotFoundError: 重建产物缺失。
    """
    verify_pair(directory / "ptcg-cn.tcgpak", directory / "ptcg-cn-ui.json")
    candidate = directory / "standard-cn"
    generated = {p.relative_to(candidate) for p in candidate.rglob("*") if p.is_file()}
    expected = {p.relative_to(RULES) for p in (RULES / "cards").glob("*.yaml")}
    expected.update((Path("combat.json"), Path("coverage.csv")))
    if generated != expected or len(expected) != DEFINITION["card_count"] + 2:
        raise ValueError("重建产物与冻结规则集文件名不符")
    for name in sorted(expected):
        if (candidate / name).read_bytes() != (RULES / name).read_bytes():
            raise ValueError(f"重建产物与冻结规则内容不符 {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--manifest", type=Path, help="本次核验的发行清单")
    selection.add_argument("--candidate", type=Path, help="核验独立重建的规则目录和运行配对")
    args = parser.parse_args()
    if args.candidate is not None:
        verify_candidate(args.candidate)
        result = DEFINITION
    else:
        result = verify_release(args.manifest)
    print(result["snapshot_id"], result["card_count"], result["pack"]["sha256"], result["ui"]["sha256"])
