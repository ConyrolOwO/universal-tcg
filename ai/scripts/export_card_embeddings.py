"""按 v136 规则包词表导出或离线校验 Riftbound 的 BGE-M3 卡文向量

安装 `ai[embeddings]` 后运行本脚本。首次填充模型缓存时传入 `--download-model`，
后续可从相同缓存离线重跑。`--verify-only` 只读取规则包、目录数据库和导出产物。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import struct
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from _common import DEFAULT_DECKS_DIR, DEFAULT_PACK_PATH, REPO_ROOT, _resolve_external_asset
from safetensors.numpy import load, save

from tcg_ai.contracts import CARD_ID_OFFSET
from tcg_ai.embeddings import load_aligned_card_features

MODEL_NAME = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DIMENSIONS = 1024
MAX_SEQ_LENGTH = 512
BATCH_SIZE = 16
CARD_COUNT = 1106
TENSOR_NAME = "embeddings"
FORMAT_VERSION = 1
TEXT_TEMPLATE_VERSION = "riftbound-card-text-v1"
TEXT_TEMPLATE = (
    "Name: {name}\n"
    "Types: {types}\n"
    "Supertypes: {supertypes}\n"
    "Domains: {domains}\n"
    "Energy: {energy}\n"
    "Power: {power}\n"
    "Might: {might}\n"
    "Might bonus: {might_bonus}\n"
    "Keywords: {keywords}\n"
    "Rules language: {language}\n"
    "Rules text:\n{rules}\n"
    "Attached effect text:\n{effect}"
)
MODEL_SPEC = {
    "name": MODEL_NAME,
    "model_revision": MODEL_REVISION,
    "dimensions": DIMENSIONS,
    "pooling": "cls",
    "dtype": "float32",
    "normalized": True,
    "max_seq_length": MAX_SEQ_LENGTH,
}
SNAPSHOT_SPEC = REPO_ROOT / "tcg_database/games/riftbound/catalog/riftbound.json"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _pack_identity(path: Path) -> tuple[str, str]:
    """从 TCGPAK v2 固定头读取编译快照 ID，归档完整性由 Rust bridge 校验"""
    with path.open("rb") as stream:
        header = stream.read(256)
    if len(header) != 256 or header[:8] != b"TCGPAK\0\0" or struct.unpack_from("<HH", header, 8) != (2, 256):
        raise ValueError(f"规则包缺少受支持的 TCGPAK v2 固定头：{path}")

    game_len, snapshot_len = struct.unpack_from("<HH", header, 24)
    if not (1 <= game_len <= 64 and 1 <= snapshot_len <= 128):
        raise ValueError(f"规则包游戏或快照 ID 长度无效：{path}")
    return header[64 : 64 + game_len].decode("utf-8"), header[128 : 128 + snapshot_len].decode("utf-8")


def _card_text(name: str, language: str, rules: str, effect: str, payload: dict[str, Any]) -> str:
    cost = payload["cost"]
    stats = payload["stats"]
    return (
        TEXT_TEMPLATE.format(
            name=name,
            types=", ".join(payload["card_types"]),
            supertypes=", ".join(payload.get("super_types", [])),
            domains=", ".join(payload["domains"]),
            energy=json.dumps(cost["energy"]),
            power=json.dumps(cost["power"]),
            might=json.dumps(stats["might"]),
            might_bonus=json.dumps(stats["might_bonus"]),
            keywords=", ".join(sorted({keyword["name"] for keyword in payload.get("keywords", [])})),
            language=language,
            rules=rules,
            effect=effect,
        )
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )


def _snapshot_texts(catalog: Path, snapshot_id: str, game_id: str, card_ids: list[str]) -> list[str]:
    spec = json.loads(SNAPSHOT_SPEC.read_text(encoding="utf-8"))
    scope_fields = ("game_id", "as_of", "region", "format_id", "event")
    expected_scope = tuple(spec[field] for field in scope_fields)
    with closing(sqlite3.connect(f"{catalog.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        scope = connection.execute(
            "SELECT game_id, as_of, region, format_id, event FROM rule_snapshots WHERE snapshot_id = ?",
            (snapshot_id,),
        ).fetchone()
        if scope != expected_scope or game_id != spec["game_id"]:
            raise ValueError(f"规则包快照 {snapshot_id} 与 {SNAPSHOT_SPEC} 范围不一致")
        rows = connection.execute(
            """
            SELECT card_id, name, rules_language, rules_text, effect_text, gameplay_payload_json
            FROM v_snapshot_card_context WHERE snapshot_id = ?
            """,
            (snapshot_id,),
        ).fetchall()

    by_id = {cid: (name, lang, rules, effect, raw) for cid, name, lang, rules, effect, raw in rows}
    missing = set(card_ids) - by_id.keys()
    extra = by_id.keys() - set(card_ids)
    if missing or extra:
        raise ValueError(f"目录快照与规则包词表不一致，缺失 {sorted(missing)}，额外 {sorted(extra)}")
    return [
        _card_text(name, lang, rules, effect, json.loads(raw))
        for name, lang, rules, effect, raw in (by_id[cid] for cid in card_ids)
    ]


def _encode(texts: list[str], cache_dir: Path | None, device: str, *, download: bool) -> np.ndarray:
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("导出需要在项目环境执行 python -m pip install -e 'ai[embeddings]'") from exc

    # 固定精度和算子实现。CUDA 路径须在初始化 cuBLAS 之前声明工作区。
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    source = {"revision": MODEL_REVISION, "cache_dir": cache_dir, "local_files_only": not download}
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, **source)
        model = AutoModel.from_pretrained(
            MODEL_NAME, attn_implementation="eager", dtype=torch.float32, use_safetensors=False, **source
        ).eval()
    except OSError as exc:
        raise RuntimeError(
            f"模型 {MODEL_NAME}@{MODEL_REVISION} 无法加载，请检查缓存或使用 --download-model：{exc}"
        ) from exc

    tokens = tokenizer(texts, truncation=False)["input_ids"]
    longest = max(map(len, tokens))
    if longest > MAX_SEQ_LENGTH:
        raise ValueError(f"最长卡文为 {longest} token，超出模板上限 {MAX_SEQ_LENGTH}，无法完整编码")
    if len({tuple(ids) for ids in tokens}) != len(texts):
        raise ValueError("不同卡牌的分词结果相同")

    print(f"{MODEL_NAME}@{MODEL_REVISION}，{device} float32，最长卡文 {longest}/{MAX_SEQ_LENGTH} token", flush=True)
    model.to(device)
    matrix = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(texts[start : start + BATCH_SIZE], padding=True, truncation=False, return_tensors="pt")
            cls = model(**batch.to(device)).last_hidden_state[:, 0].cpu()
            matrix.append(torch.nn.functional.normalize(cls, p=2, dim=1).numpy())
    return np.concatenate(matrix)


def _validate_matrix(matrix: np.ndarray, n_cards: int) -> tuple[float, float]:
    if matrix.shape != (n_cards, DIMENSIONS) or matrix.dtype != np.float32:
        raise ValueError(f"预期 float32 矩阵 [{n_cards}, {DIMENSIONS}]，收到 {matrix.dtype} {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("向量包含 NaN 或 Inf")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(norms, 1.0, rtol=0, atol=1e-6):
        raise ValueError("存在零向量或未执行 L2 归一化的行")
    if len(np.unique(matrix, axis=0)) != n_cards:
        raise ValueError("不同卡牌的向量存在重复行")
    return float(norms.min()), float(norms.max())


def _row_manifest(card_ids: list[str], texts: list[str], matrix: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "card_def_id": index,
            "card_id": cid,
            "input_sha256": _sha256(text.encode("utf-8")),
            "vector_sha256": _sha256(vector.astype("<f4", copy=False).tobytes()),
        }
        for index, (cid, text, vector) in enumerate(zip(card_ids, texts, matrix, strict=True))
    ]


def _manifest_contract(matrix_path: Path, scope: dict[str, str]) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "scope": scope,
        "model": MODEL_SPEC,
        "text_template_version": TEXT_TEMPLATE_VERSION,
        "text_template": TEXT_TEMPLATE,
        "matrix_filename": matrix_path.name,
    }


def _verify_artifacts(
    matrix_path: Path, card_ids: list[str], texts: list[str], scope: dict[str, str]
) -> tuple[float, float]:
    manifest_path = matrix_path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, expected in _manifest_contract(matrix_path, scope).items():
        if manifest.get(key) != expected:
            raise ValueError(f"清单字段不匹配：{key}")

    matrix_bytes = matrix_path.read_bytes()
    if manifest.get("matrix_sha256") != _sha256(matrix_bytes):
        raise ValueError("矩阵文件 SHA-256 与清单不一致")
    tensors = load(matrix_bytes)
    if tensors.keys() != {TENSOR_NAME}:
        raise ValueError("向量文件必须只包含 embeddings 张量")
    matrix = tensors[TENSOR_NAME]
    norms = _validate_matrix(matrix, len(card_ids))
    if manifest.get("rows") != _row_manifest(card_ids, texts, matrix):
        raise ValueError("逐行清单与规则包顺序、输入或向量 SHA-256 不一致")

    aligned = load_aligned_card_features(card_ids, safetensors_path=matrix_path, manifest_path=manifest_path)
    if aligned.matched_count != aligned.total_cards or aligned.total_cards != len(card_ids):
        raise ValueError(f"V2 加载器仅匹配 {aligned.matched_count}/{len(card_ids)} 行")
    if aligned.emb_dim != DIMENSIONS or not np.array_equal(aligned.frozen_embeddings[CARD_ID_OFFSET:].numpy(), matrix):
        raise ValueError("V2 加载器的矩阵维度或行顺序不匹配")
    return norms


def _export(
    matrix_path: Path,
    card_ids: list[str],
    texts: list[str],
    scope: dict[str, str],
    matrix: np.ndarray,
    device: str,
) -> None:
    _validate_matrix(matrix, len(card_ids))
    matrix_bytes = save({TENSOR_NAME: np.ascontiguousarray(matrix)})
    manifest = {
        **_manifest_contract(matrix_path, scope),
        "encoder_runtime": {
            "device": device,
            "batch_size": BATCH_SIZE,
            "torch_version": str(torch.__version__),
            "attention_implementation": "eager",
        },
        "matrix_sha256": _sha256(matrix_bytes),
        "rows": _row_manifest(card_ids, texts, matrix),
    }
    manifest_path = matrix_path.with_suffix(".json")
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=matrix_path.parent) as staging:
        staged_matrix = Path(staging) / matrix_path.name
        staged_manifest = staged_matrix.with_suffix(".json")
        staged_matrix.write_bytes(matrix_bytes)
        staged_manifest.write_bytes(manifest_bytes)
        _verify_artifacts(staged_matrix, card_ids, texts, scope)

        artifacts = ((matrix_path, staged_matrix, matrix_bytes), (manifest_path, staged_manifest, manifest_bytes))
        for path, _, expected in artifacts:
            if path.exists() and path.read_bytes() != expected:
                raise FileExistsError(f"目标已存在且内容不同：{path}")
        for path, staged, expected in artifacts:
            try:
                path.hardlink_to(staged)
            except FileExistsError:
                if path.read_bytes() != expected:
                    raise


def main() -> None:
    """从命令行导出或校验完整的 Riftbound v136 冻结语义向量底座"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=_resolve_external_asset("TCG_CATALOG_PATH", Path("database/tcg_catalog.sqlite3")),
    )
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face 模型缓存目录")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--download-model", action="store_true", help="允许下载指定 revision 的模型及 tokenizer")
    parser.add_argument("--verify-only", action="store_true", help="只验证产物，包括 V2 加载器对齐结果")
    args = parser.parse_args()

    try:
        from _tcg_ai_bridge import RiftboundEnvPool

        game_id, snapshot_id = _pack_identity(args.pack)
        pool = RiftboundEnvPool(str(args.pack), str(args.decks_dir), 1)
        card_ids = pool.card_ids()
        if len(card_ids) != CARD_COUNT or len(set(card_ids)) != CARD_COUNT:
            raise ValueError(f"预期 v136 规则包有 {CARD_COUNT} 个唯一 card_id，收到 {len(card_ids)} 个定义")
        texts = _snapshot_texts(args.catalog, snapshot_id, game_id, card_ids)
        scope = {
            "game_id": game_id,
            "snapshot_id": snapshot_id,
            "pack_filename": args.pack.name,
            "pack_sha256": _file_sha256(args.pack),
            # 固化目录 ID 的 UTF-8 顺序，包含末行 LF。
            "ordered_card_ids_sha256": _sha256(("\n".join(card_ids) + "\n").encode("utf-8")),
        }
        output_dir = (
            args.output_dir or Path(os.environ.get("TCG_DATA_DIR", REPO_ROOT / "assets")) / "embeddings" / game_id
        )
        matrix_path = output_dir / f"{args.pack.stem}_bge-m3-1024d.safetensors"
        if not args.verify_only:
            matrix = _encode(texts, args.cache_dir, args.device, download=args.download_model)
            _export(matrix_path, card_ids, texts, scope, matrix, args.device)
        norm_min, norm_max = _verify_artifacts(matrix_path, card_ids, texts, scope)
    except (ImportError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"卡文向量导出或校验失败：{exc}\n")

    print(f"{len(card_ids)}/{len(card_ids)} 行对齐，维度 {DIMENSIONS}，L2 [{norm_min:.9f}, {norm_max:.9f}]")
    print(f"{matrix_path} SHA-256={_file_sha256(matrix_path)}")
    print(f"{matrix_path.with_suffix('.json')} SHA-256={_file_sha256(matrix_path.with_suffix('.json'))}")


if __name__ == "__main__":
    main()
