"""验证独立的 feat4 片段清单、脱敏导出与本地证据"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path

from tcg_ai.games.riftbound.riftatlas import verify_training_export as training
from tcg_ai.games.riftbound.riftatlas.paths import review_root

DEFAULT_MANIFEST = review_root() / "segments" / "manifest.json"
IDENTITY_KEYS = {"game", "segment", "decision"}
PUBLIC_KEYS = IDENTITY_KEYS | {"ir", "wirePath"}
EVIDENCE_KEYS = IDENTITY_KEYS | {
    "actor",
    "rawFrom",
    "sourceRaw",
    "checkpointRaw",
    "irSha256",
    "wirePath",
}
EXPORT_KEYS = {
    "path",
    "evidencePath",
    "sha256",
    "evidenceSha256",
    "decisionCount",
    "segmentCount",
}
STOP = [0, 0, 0, 0]


def _unsigned(value: object) -> bool:
    return type(value) is int and value >= 0


def _identity(row: object, fields: set[str]) -> tuple[int, int, int] | None:
    if not isinstance(row, dict) or set(row) != fields:
        return None
    game, segment, decision = row["game"], row["segment"], row["decision"]
    if not all(_unsigned(value) for value in (game, segment, decision)) or segment > 1:
        return None
    return game, segment, decision


def _manifest_errors(manifest: object, pack_sha256: str | None) -> list[str]:
    if not isinstance(manifest, dict):
        return ["manifest must be an object"]
    version = manifest.get("schemaVersion")
    if type(version) is not int or version != 1:
        return ["schemaVersion must be 1"]
    digest = manifest.get("packSha256")
    if not training._is_digest(digest) or (pack_sha256 is not None and digest != pack_sha256):
        return ["packSha256 is invalid or does not match the requested pack"]
    games = manifest.get("games")
    if not isinstance(games, list) or any(not isinstance(game, dict) for game in games):
        return ["games must be a list of match records in cohort order"]
    export = manifest.get("export")
    if not isinstance(export, dict) or not EXPORT_KEYS <= export.keys():
        return ["manifest has no complete export section"]
    for field, suffix in (("path", ".jsonl"), ("evidencePath", ".json")):
        value = export[field]
        if not isinstance(value, str) or not value.endswith(suffix) or Path(value).is_absolute():
            return [f"export.{field} must be a relative {suffix} path"]
    if any(not training._is_digest(export[key]) for key in ("sha256", "evidenceSha256")):
        return ["export digests must be SHA-256"]
    if any(not _unsigned(export[key]) for key in ("decisionCount", "segmentCount")):
        return ["export counts must be nonnegative integers"]
    return []


def _recovered(game: dict, source: dict) -> bool:
    recovery = game.get("recovery")
    if not isinstance(recovery, dict) or recovery.get("status") != "recovered":
        return False
    branches, anchor = recovery.get("branches"), recovery.get("anchorRaw")
    return _unsigned(branches) and branches >= 2 and _unsigned(anchor) and anchor <= source["rawFrom"]


def _checked_evidence(content: bytes, manifest: dict, errors: list[str]) -> dict[tuple[int, int, int], dict]:
    export = manifest["export"]
    if hashlib.sha256(content).hexdigest() != export["evidenceSha256"]:
        errors.append("private evidence SHA-256 mismatch")
        return {}
    try:
        details = json.loads(content, object_pairs_hook=training._unique_object)
    except (ValueError, RecursionError):
        errors.append("private evidence has invalid or duplicate-member JSON")
        return {}
    if not isinstance(details, list):
        errors.append("private evidence must be a list of native decisions")
        return {}

    proof = {}
    games = manifest["games"]
    for index, detail in enumerate(details, start=1):
        key = _identity(detail, EVIDENCE_KEYS)
        if key is None or key[0] >= len(games) or key in proof:
            errors.append(f"private evidence row {index}: invalid or duplicate identity")
            continue
        actor = detail["actor"]
        raw_from, source, checkpoint = (detail[field] for field in ("rawFrom", "sourceRaw", "checkpointRaw"))
        if (
            type(actor) is not int
            or actor not in (0, 1)
            or not all(_unsigned(raw) for raw in (raw_from, source, checkpoint))
            or not raw_from < source <= checkpoint
            or not training._is_digest(detail["irSha256"])
        ):
            errors.append(f"private evidence row {index}: bad actor, digest or source/checkpoint ordering")
            continue
        if key[1] == 1 and not _recovered(games[key[0]], detail):
            errors.append(f"private evidence row {index}: missing or invalid recovered anchor")
            continue
        proof[key] = detail
    return proof


def _wire_scope(wire: list, *, viewer: int, request: int, token_count: int) -> bool:
    if len(wire) < 2 or wire[-1] != STOP or STOP in wire[:-1]:
        return False
    for row in wire:
        if len(row) != 4 or any(not _unsigned(cell) for cell in row):
            return False
        tag, value, seat, prompt = row
        if tag == 1:
            if seat != viewer or prompt != request or value >= token_count:
                return False
        elif seat or prompt or tag not in (0, 2) or value > (31 if tag == 0 else 15):
            return False
    return wire[0][0] == 0


def _matches_proof(row: dict, proof: dict) -> bool:
    ir = row["ir"]
    if not isinstance(ir, dict):
        return False
    request, tokens = ir.get("request"), ir.get("tokens")
    if not _unsigned(request) or request == 0 or not isinstance(tokens, list):
        return False
    viewer = proof["actor"]
    wire = row["wirePath"]
    native = {
        "wire_path": proof["wirePath"],
        "ir_viewer": viewer,
        "ir_request": request,
        "ir_tokens": len(tokens),
    }
    if (
        not training._matches_wire(wire, native)
        or not _wire_scope(wire, viewer=viewer, request=request, token_count=len(tokens))
        or not training._valid_ir(ir, native)
    ):
        return False
    canonical = json.dumps(ir, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest() == proof["irSha256"]


def _check_rows(lines: Iterable[bytes], export: dict, proof: dict[tuple[int, int, int], dict]) -> list[str]:
    errors = []
    digest = hashlib.sha256()
    seen = set()
    for number, line in enumerate(lines, 1):
        digest.update(line)
        try:
            row = json.loads(line, object_pairs_hook=training._unique_object)
        except (ValueError, RecursionError):
            errors.append(f"public row {number}: invalid or duplicate-member JSON")
            continue
        key = _identity(row, PUBLIC_KEYS)
        if key is None or key not in proof or key in seen:
            errors.append(f"public row {number}: unproven, non-ordinal or duplicate decision")
            continue
        seen.add(key)
        if not _matches_proof(row, proof[key]):
            errors.append(f"public row {number}: unsafe feat4 IR or wire action disagrees with native evidence")
    if digest.hexdigest() != export["sha256"]:
        errors.append("public JSONL SHA-256 mismatch")
    if seen != proof.keys() or len(seen) != export["decisionCount"]:
        errors.append("public JSONL does not cover exactly the proven decisions")
    if len({(game, segment) for game, segment, _ in seen}) != export["segmentCount"]:
        errors.append("public JSONL does not match the declared segment count")
    return errors


def verify(
    manifest: object,
    evidence: bytes,
    lines: Iterable[bytes],
    *,
    pack_sha256: str | None = None,
) -> list[str]:
    """核对片段清单、原生来源与逐行脱敏导出

    Args:
        manifest: 已解析的片段清单。
        evidence: 私有证据文件的原始字节。
        lines: 公开 JSONL 文件的字节行迭代器。
        pack_sha256: 可选的预期卡包摘要。

    Returns:
        验收问题清单，空清单表示交付文件通过核验。
    """
    errors = _manifest_errors(manifest, pack_sha256)
    if not errors:
        proof = _checked_evidence(evidence, manifest, errors)
        if not errors:
            errors.extend(_check_rows(lines, manifest["export"], proof))
    return errors


def _file_inside(root: Path, path: str) -> Path:
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("export path escapes the segment manifest directory")
    return resolved


def main(argv: list[str]) -> int:
    """读取片段交付文件，输出验证结果并返回退出码

    Args:
        argv: 除脚本名以外的命令行参数。

    Returns:
        验证成功时为 0，证据无效时为 1。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--pack-sha256", help="要求清单对应此卡包 SHA-256")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_bytes(), object_pairs_hook=training._unique_object)
        errors = _manifest_errors(manifest, args.pack_sha256)
        if not errors:
            export = manifest["export"]
            root = args.manifest.resolve().parent
            private = _file_inside(root, export["evidencePath"]).read_bytes()
            with _file_inside(root, export["path"]).open("rb") as public:
                errors = verify(manifest, private, public, pack_sha256=args.pack_sha256)
    except (OSError, ValueError, RecursionError) as error:
        errors = [str(error)]
    if errors:
        print("\n".join(f"INVALID: {error}" for error in errors), file=sys.stderr)
        return 1
    print(json.dumps(manifest["export"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
