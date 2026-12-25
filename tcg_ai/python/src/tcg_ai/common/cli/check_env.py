"""只读核验当前提交、原生桥、发行清单及训练与评测所用的逐项资产"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import tcg_ai
from tcg_ai.common.assets import (
    DEFAULT_GAME,
    REPO_ROOT,
    asset_path,
    contained,
    data_root,
    decks_dir,
    load_release,
    release_entry,
)
from tcg_ai.common.bridge import REQUIRED_CAPABILITIES, bridge_path, load_bridge, probe_names, validate_capabilities
from tcg_ai.common.features.contracts import compute_card_ids_sha256, compute_file_sha256


@contextmanager
def _checking(errors: list[str], item: str) -> Iterator[None]:
    # 每个独立输入单独报错，避免一块缺失的桥或资产掩盖其余发行问题。
    try:
        yield
    except Exception as exc:
        errors.append(f"{item} · {type(exc).__name__} · {exc}")


def _same(name: str, actual, expected) -> None:
    if actual != expected:
        raise ValueError(f"{name} 不符，实际 {actual!r}，预期 {expected!r}")


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"git {args} 退出码 {result.returncode}")
    return result.stdout.strip()


def _runtime(report: dict, required: Sequence[str]):
    errors = report["errors"]
    with _checking(errors, "Git HEAD"):
        _same("Git 根目录", Path(_git("rev-parse", "--show-toplevel")).resolve(), REPO_ROOT)
        report["git_sha"] = _git("rev-parse", "HEAD")
    with _checking(errors, "Git 工作树"):
        changes = _git("status", "--porcelain", "-uall")
        report["clean"] = not changes
        if changes:
            raise ValueError(f"存在未提交改动\n{changes}")
    with _checking(errors, "Python 包"):
        package = Path(tcg_ai.__file__).resolve()
        report["python_package"] = str(package)
        _same("可编辑安装", package, REPO_ROOT / "tcg_ai/python/src/tcg_ai/__init__.py")
    ext = None
    with _checking(errors, "加载原生桥"):
        ext = load_bridge()
    if ext is None:
        return None
    with _checking(errors, "桥能力"):
        report["capabilities"] = list(getattr(ext, "BRIDGE_CAPABILITIES", ()))
        report["abi_probes"] = probe_names(required)
        errors.extend(f"桥能力 · {error}" for error in validate_capabilities(ext, required))
    with _checking(errors, "BRIDGE_GIT_SHA"):
        report["bridge_git_sha"] = ext.BRIDGE_GIT_SHA
        _same("编译提交", ext.BRIDGE_GIT_SHA, report.get("git_sha"))
    with _checking(errors, "桥实际路径"):
        path = bridge_path(ext).resolve(strict=True)
        report["bridge_path"] = str(path)
        if not path.name.endswith((*EXTENSION_SUFFIXES, ".dll")):
            raise ValueError(f"需要实际原生扩展文件 {path}")
        if override := os.environ.get("TCG_FEAT4_EXTENSION"):
            _same("指定的桥", path, Path(override).resolve())
        elif not path.is_relative_to(Path(sys.prefix).resolve()):
            raise ValueError(f"加载了当前 Python 环境外的桥 {path}")
        report["bridge_sha256"] = compute_file_sha256(path)
    return ext


def _host(host: str | None, release: dict, root: Path) -> str:
    if override := host or os.environ.get("TCG_HOST"):
        return override
    for name, hostname in release.get("hosts", {}).items():
        if hostname == platform.node():
            return name
    for model in release["models"]:
        if model["kind"] == "full_checkpoint" and contained(root, model["path"]).is_file():
            return "4090-2"
    return "local"


def _verify_file(path: Path, entry: dict) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}，预期 SHA-256={entry['sha256']}")
    _same(f"{path} SHA-256", compute_file_sha256(path), entry["sha256"])
    _same(f"{path} 字节数", path.stat().st_size, entry["bytes"])


def _file(report: dict, release: dict, root: Path, key: str) -> Path:
    split = key in {"train", "holdout"}
    entry = release["decks"][key] if split else release_entry(release, key)
    declared = contained(root, entry["path"])
    _verify_file(declared, entry)
    path = declared if split else asset_path(key, release=release)
    if path.resolve() != declared.resolve():
        _verify_file(path, entry)
    report["files"][key] = {"path": str(path), "sha256": entry["sha256"], "bytes": entry["bytes"]}
    return path


def _deck(row: dict, game: str, fmt: str, split: str, folder: Path, seen: set[str]) -> Path:
    path = contained(REPO_ROOT, row["path"])
    relative = path.relative_to(REPO_ROOT / "tcg_database" / "games" / game / "decks")
    group = relative.parent.as_posix()
    groups = {"tournament"} if split == "train" else {"tournament-ood/city", "tournament-ood/major"}
    if group not in groups:
        raise ValueError(f"未授权分区 {group}")
    _same("group", row["group"], group)
    raw = path.read_bytes()
    _same(f"{path} SHA-256", hashlib.sha256(raw).hexdigest(), row["file_sha256"])
    actual = folder.joinpath(*relative.parts[1:])
    if actual.resolve() != path.resolve():
        _same(f"{actual} SHA-256", compute_file_sha256(actual), row["file_sha256"])
    spec = json.loads(raw)
    deck = spec["deck"]
    deck_id = row["deck_id"]
    _same("deck_id", spec["deck_id"], deck_id)
    _same("game_id", (row["game_id"], deck["game_id"]), (game, game))
    _same("target_format", (row["target_format"], deck["target_format"]), (fmt, fmt))
    origin = "tournament" if split == "train" else "tournament_ood"
    _same("origin_kind", (row["origin_kind"], deck["metadata"]["origin_kind"]), (origin, origin))
    if not deck_id or deck_id in seen or not re.fullmatch("[0-9a-f]{64}", row["deck_sha256"]):
        raise ValueError(f"空白或重复 deck_id，或玩法指纹无效 {deck_id!r}")
    seen.add(deck_id)
    return actual


def _split(report: dict, release: dict, split: str, path: Path, seen: set[str]) -> None:
    index = json.loads(path.read_bytes())
    entry = release["decks"][split]
    _same("卡组契约", release["decks"]["contract"], "tcg.deck.v1")
    _same("卡组路径基准", (release["decks"]["path_base"], index["path_base"]), ("git_root", "git_root"))
    for key in ("game_id", "git_sha"):
        _same(key, index[key], release[key])
    _same("split", index["split"], split)
    rows = index["decks"]
    if not rows:
        raise ValueError("卡组索引为空")
    _same("count", len(rows), entry["count"])
    game = release["game_id"]
    folder = decks_dir(split, game=game)
    expected = set()
    # 玩法指纹来自 Rust 已审计清单。逐文件验证相同原字节后再按清单契约汇总。
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["deck_id"]):
        with _checking(report["errors"], f"{split}/{row['deck_id']}"):
            expected.add(_deck(row, game, release["format_id"], split, folder, seen))
        digest.update(f"{row['deck_sha256']}  {row['deck_id']}\n".encode())
    if diff := expected.symmetric_difference(folder.rglob("*.json")):
        raise ValueError(f"实际文件与卡组清单不符 {sorted(map(str, diff))}")
    _same("索引玩法摘要", digest.hexdigest(), index["aggregate_sha256"])
    _same("发行玩法摘要", digest.hexdigest(), entry["aggregate_sha256"])
    report["decks"][split] = {"count": len(rows), "aggregate_sha256": digest.hexdigest()}


def _embeddings(release: dict, paths: dict[str, Path]) -> list[str]:
    from safetensors import safe_open

    entry = release["embeddings"]
    index = json.loads(paths["embeddings_meta"].read_bytes())
    scope = index["scope"]
    for key in ("game_id", "snapshot_id"):
        _same(key, scope[key], release[key])
    _same("向量模型", index["model"], entry["model"])
    _same("matrix_sha256", index["matrix_sha256"], entry["sha256"])
    _same("pack_sha256", scope["pack_sha256"], release["pack"]["sha256"])
    _same("pack_sha256", entry["pack_sha256"], scope["pack_sha256"])
    rows = index["rows"]
    ids = [row["card_id"] for row in rows]
    _same("唯一卡牌数", len(set(ids)), entry["rows"])
    _same("向量行数", len(ids), entry["rows"])
    for i, row in enumerate(rows):
        _same(f"第 {i} 行 card_def_id", row["card_def_id"], i)
    ordered = compute_card_ids_sha256(ids)
    for source in (entry, scope, release["pack"]):
        _same("ordered_card_ids_sha256", source["ordered_card_ids_sha256"], ordered)
    with safe_open(str(paths["embeddings"]), framework="pt", device="cpu") as reader:
        matrix = reader.get_tensor("embeddings").numpy()
        _same("向量形状", matrix.shape, (len(rows), entry["dimensions"]))
        _same("向量类型", str(matrix.dtype), "float32")
        for i, vector in enumerate(matrix):
            _same(f"第 {i} 行向量 SHA-256", hashlib.sha256(vector).hexdigest(), rows[i]["vector_sha256"])
    return ids


def _pack(ext, release: dict, paths: dict[str, Path], key: str, ids: list[str] | None) -> str:
    import torch

    from tcg_ai.common.features.card_table import load_aligned_card_features

    entry = release_entry(release, key)
    usage = "training_and_inference" if key == "main_pack" else "holdout_evaluation_only"
    _same("usage", entry["usage"], usage)
    _same("snapshot_id", entry["snapshot_id"], release["snapshot_id"])
    # OOD 包兼容训练牌表。仅建一槽读取原生卡序与结构矩阵，不发起对局。
    folder = decks_dir(game=release["game_id"])
    pool = ext.Feat4EnvPool(str(paths[key]), str(folder), 1, enable_transition=True)
    cards = list(pool.card_ids)
    _same("card_count", len(cards), entry["card_count"])
    if ids is not None and ids != cards:
        raise ValueError("原生卡序与向量逐行索引不一致")
    table = load_aligned_card_features(
        cards, paths["embeddings"], paths["embeddings_meta"], struct_features=pool.card_struct_features()
    )
    _same("ordered_card_ids_sha256", table.card_ids_sha256, entry["ordered_card_ids_sha256"])
    raw = torch.cat((table.frozen_embeddings, table.struct_features), dim=1).contiguous().numpy()
    digest = hashlib.sha256(raw).hexdigest()
    _same("card_table_sha256", digest, entry["card_table_sha256"])
    return digest


def _inference(path: Path, entry: dict, release: dict) -> None:
    from safetensors import safe_open

    from tcg_ai.common.checkpoint.weights import read_v4_config_from_safetensors

    cfg = read_v4_config_from_safetensors(path)
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata()
        reranker = "decoder.reranker.out.weight" in reader.keys()
    _same("feature_abi", meta["feat_abi_version"], entry["feature_abi"])
    _same("feature_set", cfg.feature_set, entry["feature_set"])
    _same("model_config", json.loads(meta["model_config_json"]), entry["model_config"])
    _same("has_reranker", (reranker, cfg.transition_dim == 28), (entry["has_reranker"],) * 2)
    _same("parent_sha256", meta.get("parent_sha256"), entry.get("parent_sha256"))
    for key, expected in (
        ("card_ids_sha256", release["pack"]["ordered_card_ids_sha256"]),
        ("card_table_sha256", release["pack"]["card_table_sha256"]),
        ("embedding_sha256", release["embeddings"]["sha256"]),
    ):
        _same(key, (meta[key], entry[key]), (expected, expected))


def _models(report: dict, root: Path, release: dict) -> None:
    errors = report["errors"]
    entries = release["models"]
    with _checking(errors, "基线与锚点"):
        anchors = release["league_anchors"]
        baseline = release["inference_baseline"]
        inference = [m for m in entries if m["kind"] == "inference_safetensors"]
        _same("模型 ID 去重", len({m["model_id"] for m in entries}), len(entries))
        _same("推理基线", [m["model_id"] for m in inference if m["role"] == "baseline_inference"], [baseline])
        _same("固定锚点", {m["model_id"] for m in inference if m["pinned"]}, set(anchors))
        _same("锚点编号", [release_entry(release, key)["anchor_number"] for key in anchors], [1, 2, 3, 4])
        if len(inference) < 5:
            raise ValueError(f"推理模型数量 与发行不匹配，预期 >= 5，实际 {len(inference)}")
        _same("完整断点数量", sum(m["kind"] == "full_checkpoint" for m in entries), 2)
        report["league_anchors"] = anchors
        report["inference_baseline"] = baseline
    for index, model in enumerate(entries):
        with _checking(errors, f"models[{index}]"):
            key = model["model_id"]
            kind = model["kind"]
            if kind == "full_checkpoint" and report["host"] == "local" and "local" not in model["availability"]:
                report["unavailable_locally"].append(key)
                continue
            if report["host"] not in model["availability"]:
                raise ValueError(f"{key} 未登记当前机器 {report['host']}")
            with _checking(errors, key):
                path = _file(report, release, root, key)
                if kind == "inference_safetensors":
                    _inference(path, model, release)
                elif kind != "full_checkpoint":
                    raise ValueError(f"未知模型类型 {kind}")


def check_environment(
    game: str = DEFAULT_GAME,
    *,
    manifest: Path | None = None,
    required_caps: Sequence[str] = REQUIRED_CAPABILITIES,
    host: str | None = None,
) -> dict:
    """核验当前安装、工作树、编译提交与发行资产是否可以一起使用

    Args:
        game: 目标游戏标识。
        manifest: 指定发行清单，缺省读取当前游戏的 current.json。
        required_caps: 此次验收所需的桥能力名称。
        host: 指定发行机器名称，缺省按环境、主机登记及生产断点探测。

    Returns:
        包含 ok、errors、环境与逐项摘要的 JSON 兼容报告。
    """
    errors = []
    report = {
        "game": game,
        "TCG_DATA_DIR": os.environ.get("TCG_DATA_DIR"),
        "required_caps": list(required_caps),
        "files": {},
        "decks": {},
        "unavailable_locally": [],
        "errors": errors,
    }
    ext = _runtime(report, required_caps)
    release = None
    with _checking(errors, "发行清单"):
        root = data_root()
        if not re.fullmatch(r"[\w-]+", game):
            raise ValueError(f"无效游戏标识 {game!r}")
        path = manifest or contained(root, f"manifests/{game}/current.json")
        report["manifest"] = str(path)
        report["manifest_sha256"] = compute_file_sha256(path)
        release = load_release(game, path)
    if release is not None:
        with _checking(errors, "发行版本"):
            _same("git_sha", release["git_sha"], report.get("git_sha"))
            _same("schema_version", release["schema_version"], 1)
            _same("path_base", release["path_base"], "TCG_DATA_DIR")
        with _checking(errors, "发行机器"):
            report["host"] = _host(host, release, root)
            if report["host"] not in {"local", "4090-2"}:
                raise ValueError(f"未知发行机器 {report['host']}")
        paths = {}
        for key in ("main_pack", "ood_pack", "embeddings", "embeddings_meta", "train", "holdout"):
            with _checking(errors, key):
                paths[key] = _file(report, release, root, key)
        seen = set()
        for split in ("train", "holdout"):
            if split in paths:
                with _checking(errors, split):
                    _split(report, release, split, paths[split], seen)
        if {"embeddings", "embeddings_meta"} <= paths.keys():
            ids = None
            with _checking(errors, "向量行序"):
                ids = _embeddings(release, paths)
                report["embedding_rows"] = len(ids)
            for key in ("main_pack", "ood_pack"):
                if ext is not None and key in paths:
                    with _checking(errors, f"{key} 卡表"):
                        report["files"][key]["card_table_sha256"] = _pack(ext, release, paths, key, ids)
        with _checking(errors, "模型清单"):
            _models(report, root, release)
    report["ok"] = not errors
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """输出可读的 JSON 自检报告

    Args:
        argv: 命令行参数，缺省使用进程参数。

    Returns:
        核验通过返回 0，存在错误返回 1。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", default=DEFAULT_GAME)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--host", choices=("local", "4090-2"))
    parser.add_argument("--require-caps", default=",".join(REQUIRED_CAPABILITIES), help="逗号分隔的桥能力列表")
    args = parser.parse_args(argv)
    required = [value.strip() for value in args.require_caps.split(",")]
    if not all(required):
        parser.error("所需能力名不能为空")
    report = check_environment(args.game, host=args.host, manifest=args.manifest, required_caps=required)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
