"""卡组合并目录：赛事卡组副本、自定义卡组校验与热更新。

:class:`DeckStore` 把只读的赛事卡组目录与用户自定义卡组目录合并成一个引擎可直接
加载的目录（`userdata/<profile>/decks`），并提供组牌器形状卡组的合法性校验。

同步使用文件复制而非符号链接（Windows 下符号链接权限不可靠），且只在源与目标内容不同
或目标缺失时同步。因此组牌器保存自定义卡组后无需重启服务，新开对局立刻能选到。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

__all__ = ["DeckStore", "DeckSummary"]

#: 主牌组张数（含一张自选英雄）。
MAIN_SIZE = 40
#: 符文组张数。
RUNE_SIZE = 12
#: 战场张数。
BATTLEFIELD_COUNT = 3
#: 同名牌在主牌组中的张数上限（含自选英雄区那一张）。
COPY_LIMIT = 3
#: 额外传奇的上限。
EXTRA_LEGEND_LIMIT = 3
#: 引擎卡组文件使用的游戏标识。
GAME_ID = "riftbound"
#: 引擎卡组文件使用的赛制。
TARGET_FORMAT = "standard"

_CARD_ID_PATTERN = re.compile(r"^riftbound:[\w-]+$", re.ASCII)
_ILLEGAL_FILENAME_PATTERN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WHITESPACE_PATTERN = re.compile(r"\s+")
_DASH_PATTERN = re.compile(r"-{2,}")


@dataclass(frozen=True)
class DeckSummary:
    """合并目录中一套卡组的摘要。

    Attributes:
        id: 卡组 slug，与引擎 `deck_ids()` 中的取值一致。
        name: 展示名，形如 `slug · 传奇中文名`。
        legend_id: 传奇卡牌标识。
        champion_id: 自选英雄卡牌标识。
        source: 卡组来源，`"tournament"` 或 `"custom"`。
    """

    id: str
    name: str
    legend_id: str
    champion_id: str
    source: str


@dataclass(frozen=True)
class _MergedDeck:
    """合并目录中一个卡组文件的缓存信息。

    Attributes:
        deck_id: 卡组 slug，取自文件的 `deck_id` 字段，缺失时用文件名。
        legend_id: 传奇卡牌标识。
        champion_id: 自选英雄卡牌标识。
        source: 卡组来源。
        origin: 源文件路径；直接放进合并目录的卡组没有源文件。
        mtime_ns: 源文件的修改时间（纳秒），用于缓存失效判断。
    """

    deck_id: str
    legend_id: str
    champion_id: str
    source: str
    origin: Path | None
    mtime_ns: int


def _is_card_id(value: object) -> bool:
    """判断取值是否为合法的卡牌标识。

    Args:
        value: 待判断的取值。

    Returns:
        形如 `riftbound:card-id` 时返回 `True`。
    """
    return isinstance(value, str) and bool(_CARD_ID_PATTERN.fullmatch(value))


def _normalize_name(name: str) -> str:
    """把牌组名称规范成可用的文件名词干。

    Args:
        name: 牌组名称。

    Returns:
        去掉文件名非法字符、空白与重复连字符后的名称；结果为空时返回 `"deck"`。
    """
    text = _ILLEGAL_FILENAME_PATTERN.sub("-", name)
    text = _WHITESPACE_PATTERN.sub("-", text)
    text = _DASH_PATTERN.sub("-", text).strip("-")
    return text or "deck"


def _json_files(directory: Path) -> list[Path]:
    """列出目录下的 JSON 文件。

    Args:
        directory: 目标目录。

    Returns:
        按文件名排序的 JSON 文件列表。
    """
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.glob("*.json") if path.is_file())


def _copy_if_newer(source: Path, target: Path) -> bool:
    """源文件比目标新或目标缺失时复制过去。

    Args:
        source: 源文件。
        target: 目标文件。

    Returns:
        发生复制时返回 `True`。
    """
    if target.exists() and target.read_bytes() == source.read_bytes():
        return False
    shutil.copy2(source, target)
    return True


def _first_card_id(sections: Mapping[str, Any], section: str) -> str:
    """读取分区里的第一张卡牌标识。

    Args:
        sections: 卡组的 `sections` 映射。
        section: 分区名。

    Returns:
        卡牌标识；分区缺失或为空时返回空字符串。
    """
    entries = sections.get(section)
    if not isinstance(entries, list) or not entries:
        return ""
    first = entries[0]
    if not isinstance(first, dict):
        return ""
    card_id = first.get("card_id")
    return card_id if isinstance(card_id, str) else ""


def _read_deck(path: Path, source: str, origin: Path | None) -> _MergedDeck | None:
    """读取一个卡组文件并缓存其摘要信息。

    Args:
        path: 卡组文件路径。
        source: 卡组来源。
        origin: 源文件路径；直接放进合并目录的卡组传 `None`。

    Returns:
        缓存信息；文件损坏时返回 `None`。
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    deck = payload.get("deck") if isinstance(payload.get("deck"), dict) else payload
    sections = deck.get("sections")
    sections = sections if isinstance(sections, dict) else {}
    deck_id = payload.get("deck_id")
    if not isinstance(deck_id, str) or not deck_id:
        deck_id = path.stem
    return _MergedDeck(
        deck_id=deck_id,
        legend_id=_first_card_id(sections, "legend"),
        champion_id=_first_card_id(sections, "chosen_champion"),
        source=source,
        origin=origin,
        mtime_ns=path.stat().st_mtime_ns,
    )


class DeckStore:
    """赛事卡组与自定义卡组的合并目录。

    Args:
        tournament_dir: 只读的赛事卡组目录。
        workbench_dir: 外置的用户数据目录，其下使用 `decks`（合并目录）与
            `custom_decks`（自定义卡组源目录）。
    """

    def __init__(self, tournament_dir: Path, workbench_dir: Path) -> None:
        self._tournament_dir = Path(tournament_dir)
        self._workbench_dir = Path(workbench_dir)
        self._merged_dir = self._workbench_dir / "decks"
        self._custom_dir = self._workbench_dir / "custom_decks"
        self._decks: dict[str, _MergedDeck] = {}
        self._signature: tuple[Any, ...] | None = None

    @property
    def merged_dir(self) -> Path:
        """合并目录路径（引擎加载这个目录）。"""
        return self._merged_dir

    @property
    def custom_dir(self) -> Path:
        """自定义卡组源目录路径。"""
        return self._custom_dir

    def refresh(self) -> bool:
        """目录变化时重新同步合并目录。

        目录签名由文件名、修改时间与大小组成，检测过程不读取文件内容。

        Returns:
            发生同步时返回 `True`，目录没有变化时返回 `False`。
        """
        signature = self._current_signature()
        if signature == self._signature:
            return False
        self._sync()
        self._signature = self._current_signature()
        return True

    def list_summaries(self, legend_name: Callable[[str], str] | None = None) -> list[DeckSummary]:
        """列出合并目录里全部卡组的摘要。

        Args:
            legend_name: 把传奇标识翻成中文名的回调；缺省时直接使用标识。

        Returns:
            按合并目录文件名排序的摘要列表。
        """
        return [self._summary(self._decks[name], legend_name) for name in sorted(self._decks)]

    def deck_ids(self) -> list[str]:
        """列出合并目录里的卡组 slug。

        Returns:
            与引擎 `deck_ids()` 一致、顺序稳定的 slug 列表。
        """
        return [self._decks[name].deck_id for name in sorted(self._decks)]

    def _registered_file(self, deck_id: str) -> Path:
        names = [key for key, item in self._decks.items() if item.deck_id == deck_id]
        if len(names) != 1:
            raise KeyError("牌组不存在或标识冲突")
        return self._merged_dir / names[0]

    def file_sha256(self, deck_id: str) -> str:
        """读取牌表原始文件摘要，用于防止复盘时发生同名替换

        Args:
            deck_id: 已登记的牌组标识。

        Returns:
            当前文件的 SHA-256，与游戏玩法指纹分开记录。
        """
        return hashlib.sha256(self._registered_file(deck_id).read_bytes()).hexdigest()

    def definition(self, deck_id: str) -> dict[str, Any]:
        """读取指定牌组，转换为工坊所需的分区

        Args:
            deck_id: 已登记的牌组标识。

        Returns:
            工坊格式的牌组，主牌组包含自选英雄。

        Raises:
            KeyError: 牌组未登记。
        """
        self.refresh()
        data = json.loads(self._registered_file(deck_id).read_text(encoding="utf-8"))
        deck = data.get("deck", data)
        sections = deck["sections"]

        def expand(name: str) -> list[str]:
            return [row["card_id"] for row in sections.get(name, []) for _ in range(row["count"])]

        champion = expand("chosen_champion")
        return {
            "name": deck.get("name") or deck_id,
            "legend": expand("legend")[0],
            "champion": champion[0],
            "main": expand("main") + champion,
            "runes": expand("runes"),
            "battlefields": expand("battlefields"),
            "extra_legends": expand("extra_legends"),
        }

    def validate(self, deck: dict) -> list[str]:
        """校验组牌器形状的卡组。

        Args:
            deck: 组牌器导出的卡组字典，`main` 与 `runes` 可以是卡牌标识列表，
                也可以是 `{卡牌标识: 张数}` 映射。

        Returns:
            中文错误列表；空列表表示卡组合法。
        """
        if not isinstance(deck, Mapping):
            return ["牌组必须是 JSON 对象"]
        errors: list[str] = []
        name = deck.get("name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            errors.append("牌组名称必须是非空文本")
        legend = deck.get("legend")
        if not _is_card_id(legend):
            errors.append("请选择传奇卡牌")
        champion = deck.get("champion")
        if not _is_card_id(champion):
            errors.append("请选择自选英雄")
        main_counts, main_total, main_errors = self._section_counts(deck.get("main"), "主牌组")
        errors.extend(main_errors)
        _, rune_total, rune_errors = self._section_counts(deck.get("runes"), "符文组")
        errors.extend(rune_errors)
        field_counts, field_total, field_errors = self._section_counts(deck.get("battlefields"), "战场")
        errors.extend(field_errors)
        if not main_errors and main_total != MAIN_SIZE:
            errors.append(f"主牌组（含自选英雄）必须包含 {MAIN_SIZE} 张卡牌，当前 {main_total} 张")
        if not rune_errors and rune_total != RUNE_SIZE:
            errors.append(f"符文组必须包含 {RUNE_SIZE} 张卡牌，当前 {rune_total} 张")
        if not field_errors:
            if field_total != BATTLEFIELD_COUNT:
                errors.append(f"战场必须包含 {BATTLEFIELD_COUNT} 张卡牌，当前 {field_total} 张")
            elif len(field_counts) != BATTLEFIELD_COUNT:
                errors.append("三个战场必须互不相同")
        if _is_card_id(champion) and not main_errors and champion not in main_counts:
            errors.append("自选英雄必须包含在主牌组中")
        for card_id, total in main_counts.items():
            if total > COPY_LIMIT:
                errors.append(f"卡牌 {card_id} 出现 {total} 张，超过同名上限 {COPY_LIMIT} 张")
        extra = deck.get("extra_legends")
        if extra is not None:
            if not isinstance(extra, (list, tuple)):
                errors.append("额外传奇必须是卡牌标识列表")
            elif len(extra) > EXTRA_LEGEND_LIMIT:
                errors.append(f"额外传奇最多 {EXTRA_LEGEND_LIMIT} 张")
            elif not all(_is_card_id(card) for card in extra):
                errors.append("额外传奇包含无效的卡牌标识")
        return errors

    def save_custom(self, deck: dict, *, validate_native: Callable[[Path], None] | None = None) -> DeckSummary:
        """保存自定义卡组并同步进合并目录。

        Args:
            deck: 组牌器形状的卡组字典。
            validate_native: 原子替换前，用原生规则验证只包含待存牌表的临时目录。

        Returns:
            保存后卡组的摘要。

        Raises:
            ValueError: 卡组不合法时抛出，消息为拼接的中文错误。
        """
        errors = self.validate(deck)
        if errors:
            raise ValueError("；".join(errors))
        name = str(deck.get("name") or "").strip() or "自定义牌组"
        self._custom_dir.mkdir(parents=True, exist_ok=True)
        slug = self._allocate_slug(name)
        payload = {"deck_id": slug, "deck": self._engine_spec(deck, name)}
        path = self._custom_dir / f"{slug}.json"
        with TemporaryDirectory(dir=self._workbench_dir, prefix="deck-check-") as staging:
            candidate = Path(staging) / path.name
            candidate.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if validate_native is not None:
                validate_native(candidate.parent)
            candidate.replace(path)
        self.refresh()
        entry = self._decks.get(path.name)
        if entry is None:
            raise ValueError(f"自定义卡组未能同步到合并目录：{slug}")
        return self._summary(entry, None)

    def delete_custom(self, deck_id: str) -> bool:
        """删除自定义卡组。

        Args:
            deck_id: 卡组 slug。

        Returns:
            删除成功时返回 `True`；卡组不存在或属于赛事卡组时返回 `False`。
        """
        self.refresh()
        targets = [
            name
            for name, deck in self._decks.items()
            if deck.deck_id == deck_id and deck.source == "custom" and deck.origin is not None
        ]
        if not targets:
            return False
        for name in targets:
            (self._custom_dir / name).unlink(missing_ok=True)
        self.refresh()
        return True

    @staticmethod
    def _section_counts(value: object, label: str) -> tuple[dict[str, int], int, list[str]]:
        """统计一个分区里每张卡牌的张数。

        Args:
            value: 分区取值，可以是卡牌标识列表或 `{卡牌标识: 张数}` 映射。
            label: 分区中文名，用于错误消息。

        Returns:
            `(每张卡牌的张数, 总张数, 错误列表)`。
        """
        counts: dict[str, int] = {}
        errors: list[str] = []
        if isinstance(value, (list, tuple)):
            for card in value:
                if not _is_card_id(card):
                    errors.append(f"{label}包含无效的卡牌标识：{card!r}")
                    continue
                counts[card] = counts.get(card, 0) + 1
            return counts, len(value), errors
        if isinstance(value, Mapping):
            total = 0
            for card, count in value.items():
                if not _is_card_id(card):
                    errors.append(f"{label}包含无效的卡牌标识：{card!r}")
                    continue
                if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                    errors.append(f"{label}中 {card} 的张数必须是正整数")
                    continue
                counts[card] = counts.get(card, 0) + count
                total += count
            return counts, total, errors
        errors.append(f"{label}必须是卡牌标识列表或 {{卡牌标识: 张数}} 映射")
        return counts, 0, errors

    @staticmethod
    def _entries(counts: Mapping[str, int]) -> list[dict[str, Any]]:
        """把张数映射转成引擎卡组文件的分区条目。

        Args:
            counts: 每张卡牌的张数。

        Returns:
            引擎卡组文件的 `[{"card_id": ..., "count": ...}]` 条目列表。
        """
        return [{"card_id": card_id, "count": count} for card_id, count in counts.items()]

    def _engine_spec(self, deck: Mapping[str, Any], name: str) -> dict[str, Any]:
        """把组牌器形状的卡组转成引擎卡组文件形状。

        主牌组含自选英雄，因此写入引擎文件时把一张自选英雄移到
        `chosen_champion` 分区，主牌组分区留下其余 39 张。

        Args:
            deck: 组牌器形状的卡组字典。
            name: 牌组展示名。

        Returns:
            引擎卡组文件里的 `deck` 对象。
        """
        main_counts, _, _ = self._section_counts(deck.get("main"), "主牌组")
        champion = str(deck["champion"])
        main_counts[champion] = main_counts.get(champion, 0) - 1
        if main_counts[champion] <= 0:
            del main_counts[champion]
        rune_counts, _, _ = self._section_counts(deck.get("runes"), "符文组")
        field_counts, _, _ = self._section_counts(deck.get("battlefields"), "战场")
        sections: dict[str, list[dict[str, Any]]] = {
            "legend": [{"card_id": str(deck["legend"]), "count": 1}],
            "chosen_champion": [{"card_id": champion, "count": 1}],
            "main": self._entries(main_counts),
            "runes": self._entries(rune_counts),
            "battlefields": self._entries(field_counts),
        }
        extra = deck.get("extra_legends")
        if extra:
            sections["extra_legends"] = [{"card_id": str(card), "count": 1} for card in extra]
        return {
            "game_id": GAME_ID,
            "name": name,
            "target_format": TARGET_FORMAT,
            "sections": sections,
            "metadata": {
                "origin_kind": "custom",
                "tags": ["custom", "riftbound"],
                "attributes": {"origin": "workbench"},
            },
        }

    def _allocate_slug(self, name: str) -> str:
        """为自定义卡组分配 slug。

        Args:
            name: 牌组名称。

        Returns:
            `custom-<规范化名称>` 形式的 slug；同名卡组复用原 slug，不同名时追加序号。
        """
        base = f"custom-{_normalize_name(name)}"
        slug = base
        index = 2
        while True:
            path = self._custom_dir / f"{slug}.json"
            if not path.exists():
                return slug
            if self._stored_name(path) == name:
                return slug
            slug = f"{base}-{index}"
            index += 1

    @staticmethod
    def _stored_name(path: Path) -> str:
        """读取卡组文件里保存的牌组名称。

        Args:
            path: 卡组文件路径。

        Returns:
            牌组名称；文件损坏时返回空字符串。
        """
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        if not isinstance(payload, dict):
            return ""
        deck = payload.get("deck") if isinstance(payload.get("deck"), dict) else payload
        name = deck.get("name")
        return name if isinstance(name, str) else ""

    @staticmethod
    def _summary(deck: _MergedDeck, legend_name: Callable[[str], str] | None) -> DeckSummary:
        """把缓存信息转成摘要。

        Args:
            deck: 缓存信息。
            legend_name: 把传奇标识翻成中文名的回调。

        Returns:
            卡组摘要。
        """
        label = deck.legend_id
        if legend_name is not None and deck.legend_id:
            try:
                candidate = legend_name(deck.legend_id)
            except (KeyError, LookupError):
                candidate = None
            if candidate:
                label = str(candidate)
        return DeckSummary(
            id=deck.deck_id,
            name=f"{deck.deck_id} · {label}",
            legend_id=deck.legend_id,
            champion_id=deck.champion_id,
            source=deck.source,
        )

    def _directory_signature(self, directory: Path) -> tuple[tuple[str, int, int], ...]:
        """计算一个目录的签名。

        Args:
            directory: 目标目录。

        Returns:
            每个 JSON 文件的 `(文件名, 修改时间, 大小)` 列表。
        """
        signature = []
        for path in _json_files(directory):
            stat = path.stat()
            signature.append((path.name, stat.st_mtime_ns, stat.st_size))
        return tuple(signature)

    def _current_signature(self) -> tuple[Any, ...]:
        """计算赛事目录、自定义目录与合并目录的整体签名。"""
        return (
            self._directory_signature(self._tournament_dir),
            self._directory_signature(self._custom_dir),
            self._directory_signature(self._merged_dir),
        )

    def _sync(self) -> None:
        """把赛事卡组与自定义卡组复制进合并目录。"""
        self._merged_dir.mkdir(parents=True, exist_ok=True)
        self._custom_dir.mkdir(parents=True, exist_ok=True)
        previous = self._decks
        merged: dict[str, _MergedDeck] = {}
        tracked: set[str] = set()
        for source, directory in (
            ("tournament", self._tournament_dir),
            ("custom", self._custom_dir),
        ):
            for path in _json_files(directory):
                if path.name in tracked:
                    raise ValueError("自定义牌组不可覆盖赛事目录")
                tracked.add(path.name)
                copied = _copy_if_newer(path, self._merged_dir / path.name)
                entry = previous.get(path.name)
                if entry is None or copied or entry.origin != path or entry.mtime_ns != path.stat().st_mtime_ns:
                    entry = _read_deck(path, source, path)
                if entry is not None:
                    merged[path.name] = entry
        for path in _json_files(self._merged_dir):
            if path.name in tracked:
                continue
            stale = previous.get(path.name)
            if stale is not None and stale.origin is not None:
                path.unlink(missing_ok=True)
                continue
            entry = _read_deck(path, "custom", None)
            if entry is not None:
                merged[path.name] = entry
        self._decks = merged
