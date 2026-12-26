"""固定符文战场工作台的一次发行和独立的用户目录"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from tcg_ai.common.assets import CONFIG_DIR, REPO_ROOT, contained, data_root, load_release, release_entry

# 现有浏览器设置与授权回放保存的模型标识。
M1_MODEL_ID = "v4_M1_star_pureB"
M1_BASELINE = "M1_star_pureB"
STATIC_ROOT = Path(__file__).resolve().parents[1] / "frontend" / "dist"
_ENV_PREFIX = "RIFTBOUND_WORKBENCH_"

_KNOWN_DISPLAY_NAMES: dict[str, str] = {
    "M1_star_pureB": "M1* Pure-B",
    "nemesis_v2_u13723": "Nemesis V2 (u13723)",
}


def adapter_id_for_model(model_id: str) -> str:
    """将发行清单模型 ID 映射为工作台适配器 ID。

    Args:
        model_id: 发行清单中的 `model_id`。

    Returns:
        工作台适配器 ID（保留 `M1_star_pureB` 的既有标识）。
    """
    if model_id == M1_BASELINE:
        return M1_MODEL_ID
    return f"v4_{model_id}"


def display_name_for_model(model_id: str, entry: dict | None = None) -> str:
    """解析模型的可读展示名。

    Args:
        model_id: 发行清单中的 `model_id`。
        entry: 可选的发行清单模型条目。

    Returns:
        面向工作台界面的模型名称。
    """
    if entry and isinstance(entry.get("display_name"), str) and entry["display_name"].strip():
        return entry["display_name"].strip()
    return _KNOWN_DISPLAY_NAMES.get(model_id, model_id)


@dataclass(frozen=True)
class CotAdapterSpec:
    """工作台自动发现或环境变量指定的 V8.5 思维链旁路权重描述。

    Attributes:
        id: 旁路唯一标识（通常为去扩展名文件名）。
        name: 面向界面的中文可读名称。
        path: `.safetensors` 旁路文件绝对路径。
        size_mb: 文件大小（MiB，保留 2 位小数）。
        base_hint: 适配底座提示（如 `u16000` / `u13723` / `d=256/h=8`）。
    """

    id: str
    name: str
    path: Path
    size_mb: float
    base_hint: str = ""


def _read_safetensors_meta_fast(path: Path) -> dict[str, str]:
    """仅用标准库读取 `.safetensors` 头部元数据（不导入 torch 或 safetensors）。"""
    try:
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return {}
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > 16 * 1024 * 1024:
                return {}
            header = json.loads(fh.read(header_len).decode("utf-8"))
        meta = header.get("__metadata__")
        return {str(k): str(v) for k, v in meta.items()} if isinstance(meta, dict) else {}
    except (OSError, ValueError, UnicodeDecodeError, struct.error):
        return {}


def _infer_cot_adapter_display(stem: str, meta: dict[str, str], *, from_env: bool) -> tuple[str, str]:
    """由文件名与元数据推导中文展示名和适配底座提示。"""
    lower = stem.lower()
    hints: list[str] = []
    if match := re.search(r"u(\d{4,6})", lower):
        hints.append(f"u{match.group(1)}")
    elif "m1" in lower:
        hints.append("M1*")
    if meta.get("base_d_model") and meta.get("base_nhead"):
        hints.append(f"d={meta['base_d_model']}/h={meta['base_nhead']}")
    base_hint = " · ".join(hints)

    tags: list[str] = []
    if match := re.search(r"u(\d{4,6})", lower):
        tags.append(f"u{match.group(1)}")
    elif "m1" in lower:
        tags.append("M1*")
    if "4090" in lower:
        tags.append("4090 正式版")
    elif "pilot" in lower:
        tags.append("试训版")
    elif "26k" in lower or "human" in lower:
        tags.append("大池正式版")
    if from_env:
        tags.append("指定旁路")
    label = f"V8.5 思维链（{' · '.join(tags)}）" if tags else f"V8.5 思维链（{stem}）"
    return label, base_hint


def discover_cot_adapters(root: Path, env_path: Path | None = None) -> tuple[CotAdapterSpec, ...]:
    """自动发现可用的 V8.5 思维链旁路权重（优先环境变量，再扫描 `models/riftbound/cot_v8*.safetensors`）。

    Args:
        root: `TCG_DATA_DIR` 根目录。
        env_path: 环境变量指定的旁路路径（可为空）。

    Returns:
        按优先级去重后的 `CotAdapterSpec` 元组。
    """
    candidates: list[tuple[Path, bool]] = []
    if env_path is not None and env_path.is_file():
        candidates.append((env_path.resolve(), True))
    models_dir = root / "models" / "riftbound"
    if models_dir.is_dir():
        found = [p for p in models_dir.glob("cot_v8*.safetensors") if p.is_file()]
        found.sort(key=lambda p: (-p.stat().st_mtime_ns, p.name))
        for item in found:
            candidates.append((item.resolve(), False))

    specs: list[CotAdapterSpec] = []
    seen_paths: set[Path] = set()
    used_ids: set[str] = set()
    for path, from_env in candidates:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        meta = _read_safetensors_meta_fast(path)
        # 仅自动收录合法 V8.5 旁路；环境变量显式指定的文件即使损坏也保留以便前端展示降级提示。
        if not from_env and meta.get("format_version") not in ("cot_v8_adapter.v1", None, ""):
            continue
        stem = path.stem
        adapter_id = stem
        suffix = 2
        while adapter_id in used_ids:
            adapter_id = f"{stem}_{suffix}"
            suffix += 1
        used_ids.add(adapter_id)
        name, base_hint = _infer_cot_adapter_display(stem, meta, from_env=from_env)
        size_mb = round(path.stat().st_size / (1024.0 * 1024.0), 2)
        specs.append(CotAdapterSpec(id=adapter_id, name=name, path=path, size_mb=size_mb, base_hint=base_hint))
    return tuple(specs)


@dataclass(frozen=True)
class WorkbenchConfig:
    """工作台的不可变启动配置

    Attributes:
        pack_path: 规则包。
        pack_sha256: 规则包的文件摘要。
        card_ids_sha256: 有序卡牌 ID 摘要。
        release_sha: 发行对应的原生桥提交。
        tournament_decks_dir: 发行清单核验过的赛事牌组。
        tournament_fingerprints: 赛事牌组 ID 与文件摘要，用于判定是否为公开牌表。
        personas_path: 内核战术策略配置。
        workbench_dir: 用户独立可写目录。
        zh_catalog_path: 中文卡表。
        catalog_db: 只读卡库。
        ai_enabled: 是否开放推理与分析。
        recommendations_snapshot: 与发行绑定的推荐表原始字节。
        weights_path: M1 公开推理权重。
        embeddings_path: 冻结卡文向量。
        embeddings_meta_path: 与向量逐行对应的索引。
        belief_path: 可选的校准读牌权重。
        cot_adapter_path: 可选的 V8.5 思维链旁路适配器路径（默认 None，未配置时零开销跳过）。
        cot_adapters: 启动时发现的可用 V8.5 思维链旁路清单（环境变量 + `models/riftbound/cot_v8*.safetensors`）。
        device: 推理设备。
        host: 本机监听地址。
        port: 候选工作台端口。
        browser_path: 用于导出视频的可选无头浏览器。
        ffmpeg_path: 用于导出视频的可选编码程序。
        codex_runs_dirs: 已授权的历史对局目录，默认不载入。
    """

    pack_path: Path
    pack_sha256: str
    card_ids_sha256: str
    release_sha: str
    tournament_decks_dir: Path
    tournament_fingerprints: tuple[tuple[str, str], ...]
    personas_path: Path
    workbench_dir: Path
    zh_catalog_path: Path
    catalog_db: Path
    ai_enabled: bool
    recommendations_snapshot: bytes = b""
    weights_path: Path | None = None
    embeddings_path: Path | None = None
    embeddings_meta_path: Path | None = None
    belief_path: Path | None = None
    cot_adapter_path: Path | None = None
    cot_adapters: tuple[CotAdapterSpec, ...] = ()
    baseline_model_id: str = M1_BASELINE
    baseline_adapter_id: str = M1_MODEL_ID
    baseline_display_name: str = "M1* Pure-B"
    secondary_models: tuple[tuple[str, str, Path], ...] = ()
    device: str = "cpu"
    host: str = "127.0.0.1"
    port: int = 8782
    browser_path: Path | None = None
    ffmpeg_path: Path | None = None
    codex_runs_dirs: tuple[Path, ...] = ()

    @property
    def merged_decks_dir(self) -> Path:
        """供内核读取的合并牌组目录"""
        return self.workbench_dir / "decks"

    @property
    def custom_decks_dir(self) -> Path:
        """用户自定义牌组的源目录"""
        return self.workbench_dir / "custom_decks"

    @property
    def videos_dir(self) -> Path:
        """导出视频的目录"""
        return self.workbench_dir / "videos"


def _tool(key: str, names: tuple[str, ...]) -> Path | None:
    override = os.environ.get(_ENV_PREFIX + key)
    for name in (override,) if override is not None else names:
        if executable := shutil.which(name):
            return Path(executable).resolve()
    return None


def _optional_cot_adapter_path() -> Path | None:
    """读取可选的 V8.5 思维链旁路适配器路径（环境变量未配置时返回 None）。"""
    raw = (os.environ.get("TCG_COT_ADAPTER_PATH") or os.environ.get(_ENV_PREFIX + "COT_ADAPTER_PATH") or "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def _check(label: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise ValueError(f"{label} 与发行不匹配，预期 {expected}，实际 {actual}")


@lru_cache(maxsize=128)
def _digest(path: Path, size: int, modified_ns: int, inode: int) -> str:
    # 同一进程重复创建测试服务时避免重读同版 SQLite。
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_file(path: Path, sha: str, size: int | None = None) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}，预期 SHA-256={sha}，TCG_DATA_DIR={data_root()}")
    stat = path.stat()
    if size is not None:
        _check(f"{path} 字节数", stat.st_size, size)
    _check(f"{path} SHA-256", _digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ino), sha)
    return path


def _asset(root: Path, entry: dict) -> Path:
    return _verify_file(contained(root, entry["path"]), entry["sha256"], entry["bytes"])


def _tournament(root: Path, release: dict) -> tuple[Path, tuple[tuple[str, str], ...]]:
    decks = release["decks"]
    _check("牌组协议", decks["contract"], "tcg.deck.v1")
    entry = decks["train"]
    index = json.loads(_asset(root, entry).read_bytes())
    _check("牌组路径基准", (decks["path_base"], index["path_base"]), ("git_root", "git_root"))
    for key in ("game_id", "git_sha"):
        _check(key, index[key], release[key])
    _check("牌组分区", index["split"], "train")
    folder = REPO_ROOT / "tcg_database/games/riftbound/decks/tournament"
    paths = set()
    rows = sorted(index["decks"], key=lambda row: row["deck_id"])
    _check("牌组数", len(rows), entry["count"])
    _check("唯一牌组数", len({row["deck_id"] for row in rows}), len(rows))
    digest = hashlib.sha256()
    for row in rows:
        path = contained(REPO_ROOT, row["path"])
        _check("赛事牌组目录", path.parent, folder)
        _check("赛事牌组文件名", path.name, f"{row['deck_id']}.json")
        paths.add(_verify_file(path, row["file_sha256"]))
        spec = json.loads(path.read_bytes())
        _check("牌组 ID", spec["deck_id"], row["deck_id"])
        _check("牌组游戏", spec["deck"]["game_id"], release["game_id"])
        _check("牌组赛制", spec["deck"]["target_format"], release["format_id"])
        digest.update(f"{row['deck_sha256']}  {row['deck_id']}\n".encode())
    if not paths or paths != set(folder.glob("*.json")):
        raise ValueError("已安装的赛事牌组与清单不符")
    for source in (index, entry):
        _check("牌组有序摘要", digest.hexdigest(), source["aggregate_sha256"])
    return folder, tuple((row["deck_id"], row["file_sha256"]) for row in rows)


def _ai_assets(root: Path, release: dict) -> dict[str, object]:
    pack = release["pack"]
    baseline = str(release["inference_baseline"]).strip()
    if not baseline:
        raise ValueError("发行清单缺少 inference_baseline")
    model = release_entry(release, baseline)
    _check("模型类型", model["kind"], "inference_safetensors")
    _check("模型特征", model["feature_set"], ["feat4", "trans28.v1"])
    _check("模型重排头", model["has_reranker"], True)
    _check("模型卡表", model["card_table_sha256"], pack["card_table_sha256"])
    _check("模型卡序", model["card_ids_sha256"], pack["ordered_card_ids_sha256"])
    embeddings = release["embeddings"]
    _check("向量卡序", embeddings["ordered_card_ids_sha256"], pack["ordered_card_ids_sha256"])
    _check("向量规则包", embeddings["pack_sha256"], pack["sha256"])
    _check("模型向量", model["embedding_sha256"], embeddings["sha256"])
    paths: dict[str, object] = {
        "weights_path": _asset(root, model),
        "embeddings_path": _asset(root, embeddings),
        "embeddings_meta_path": _asset(root, embeddings["index"]),
        "baseline_model_id": baseline,
        "baseline_adapter_id": adapter_id_for_model(baseline),
        "baseline_display_name": display_name_for_model(baseline, model),
    }
    from tcg_ai.common.cli.check_env import _embeddings, _inference

    _embeddings(release, {"embeddings": paths["embeddings_path"], "embeddings_meta": paths["embeddings_meta_path"]})
    _inference(paths["weights_path"], model, release)

    # 默认模型升级后仍保留 M1_star_pureB 作为次级可选对手与旧回放别名（文件存在时才挂载）。
    secondary: list[tuple[str, str, Path]] = []
    if baseline != M1_BASELINE:
        try:
            legacy_entry = release_entry(release, M1_BASELINE)
            legacy_path = _asset(root, legacy_entry)
            _inference(legacy_path, legacy_entry, release)
            secondary.append((M1_MODEL_ID, display_name_for_model(M1_BASELINE, legacy_entry), legacy_path))
        except (KeyError, FileNotFoundError):
            pass
    paths["secondary_models"] = tuple(secondary)

    ui = release["ui"]
    if belief := ui.get("belief"):
        _check("读牌模型规则包", belief["pack_sha256"], pack["sha256"])
        paths["belief_path"] = _asset(root, belief)
    snapshot = (Path(__file__).with_name("agents") / "m1_recommendations.json").read_bytes()
    _check("推荐表 SHA-256", hashlib.sha256(snapshot).hexdigest(), ui["recommendations_sha256"])
    return dict(paths, recommendations_snapshot=snapshot)


def load_config(*, no_ai: bool = False) -> WorkbenchConfig:
    """读取并核验工作台所需的发行资产

    Args:
        no_ai: 双人模式跳过模型、向量和读牌资源。

    Returns:
        本次启动固定使用的路径与校验摘要。

    Raises:
        ValueError: 清单、路径或校验失败。
        FileNotFoundError: 缺少使用中功能的必需文件。
    """
    _check("已安装的 tcg_ai 源码根", REPO_ROOT, Path(__file__).resolve().parents[4])
    root = data_root()
    release = load_release("riftbound")
    no_ai = no_ai or os.environ.get(_ENV_PREFIX + "NO_AI") == "1"
    try:
        _check("发行版本", release["schema_version"], 1)
        _check("路径基准", release["path_base"], "TCG_DATA_DIR")
        _check("赛制", release["format_id"], "standard")
        pack = release["pack"]
        _check("包用途", pack["usage"], "training_and_inference")
        _check("快照", pack["snapshot_id"], release["snapshot_id"])
        catalog = release["ui"]["catalog"]
        _check("卡表规则包", catalog["pack_sha256"], pack["sha256"])
        ordered = pack["ordered_card_ids_sha256"]
        _check("卡表行序", catalog["ordered_card_ids_sha256"], ordered)
        zh = _asset(root, catalog)
        table = json.loads(zh.read_bytes())
        _check("语言", table["locale"], "zh-CN")
        _check("卡表快照", table["snapshot_id"], release["snapshot_id"])
        _check("卡数", len(table["cards"]), pack["card_count"])
        _check("中文卡序", hashlib.sha256(("\n".join(table["cards"]) + "\n").encode()).hexdigest(), ordered)
        folder, fingerprints = _tournament(root, release)
        env_cot_path = None if no_ai else _optional_cot_adapter_path()
        cot_adapters = () if no_ai else discover_cot_adapters(root, env_cot_path)
        return WorkbenchConfig(
            pack_path=_asset(root, pack),
            pack_sha256=pack["sha256"],
            card_ids_sha256=ordered,
            release_sha=release.get("bridge_git_sha", release["git_sha"]),
            tournament_decks_dir=folder,
            tournament_fingerprints=fingerprints,
            personas_path=CONFIG_DIR / "stage1_personas.yaml",
            workbench_dir=Path(os.environ.get(_ENV_PREFIX + "DIR") or root / "userdata/default/riftbound").resolve(),
            zh_catalog_path=zh,
            catalog_db=_asset(root, release_entry(release, "catalog")),
            ai_enabled=not no_ai,
            cot_adapter_path=env_cot_path,
            cot_adapters=cot_adapters,
            device=os.environ.get(_ENV_PREFIX + "DEVICE", "cpu"),
            host=os.environ.get(_ENV_PREFIX + "HOST", "127.0.0.1"),
            port=int(os.environ.get(_ENV_PREFIX + "PORT", "8782")),
            browser_path=_tool("BROWSER", ("chrome", "google-chrome", "chromium", "msedge")),
            ffmpeg_path=_tool("FFMPEG", ("ffmpeg",)),
            **({} if no_ai else _ai_assets(root, release)),
        )
    except KeyError as error:
        raise ValueError(f"符文战场发行清单缺少必需项 {error}，TCG_DATA_DIR={root}") from error
