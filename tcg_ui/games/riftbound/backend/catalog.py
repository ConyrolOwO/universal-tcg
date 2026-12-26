"""卡表：简体中文覆盖 + 规则库里的英文名与高清图源。

数据来源（只读）：

- `ui.catalog`：官方简体中文卡名、卡文与图源；
- `database/tcg_catalog.sqlite3`：英文名、规则文本与备用图源。
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

_SQL = """
SELECT c.card_id, c.name, c.base_rules_text, c.base_effect_text,
       MIN(CASE WHEN pi.url LIKE 'https://cmsassets.rgpub.io/%' THEN pi.url END) AS riot_url,
       MIN(pi.url) AS any_url
FROM cards c
LEFT JOIN printing_faces pf ON pf.card_key = c.card_key
LEFT JOIN printing_images pi ON pi.printing_face_key = pf.printing_face_key
WHERE c.game_id = 'riftbound'
GROUP BY c.card_id
"""


def _empty(card_id: str) -> dict[str, Any]:
    """构造一条空卡表记录。

    Args:
        card_id: 卡牌 ID。

    Returns:
        字段齐全的空记录。
    """
    return {
        "card_id": card_id,
        "zh_name": "",
        "en_name": "",
        "zh_text": "",
        "en_text": "",
        "image_url": "",
        "fallback_image_url": "",
        "set_code": "",
        "printing_code": "",
    }


class CardCatalog:
    """按 card_id 索引的卡表。"""

    def __init__(self, zh_path: Path, db_path: Path) -> None:
        """加载并合并两个来源。

        Args:
            zh_path: 简体中文卡表 JSON 路径。
            db_path: 规则与图源 SQLite 库路径。
        """
        self._cards: dict[str, dict[str, Any]] = {}
        self._by_en_name: dict[str, str] = {}
        self._gzip: bytes | None = None
        self._etag: str = ""
        if zh_path.is_file():
            raw = json.loads(zh_path.read_text(encoding="utf-8-sig"))
            for cid, info in (raw.get("cards") or {}).items():
                if not isinstance(info, dict):
                    continue
                entry = _empty(cid)
                entry.update(
                    {
                        "zh_name": info.get("title") or "",
                        "zh_text": info.get("text") or "",
                        "image_url": info.get("image_url") or "",
                        "set_code": info.get("set_code") or "",
                        "printing_code": info.get("printing_code") or "",
                    }
                )
                self._cards[cid] = entry
        if db_path.is_file():
            con = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
            try:
                for (
                    cid,
                    en_name,
                    rules_text,
                    effect_text,
                    riot_url,
                    any_url,
                ) in con.execute(_SQL):
                    entry = self._cards.setdefault(cid, _empty(cid))
                    entry["en_name"] = en_name or ""
                    entry["en_text"] = rules_text or effect_text or ""
                    fallback = riot_url or any_url or ""
                    if not entry["image_url"]:
                        entry["image_url"] = fallback
                    elif fallback and fallback != entry["image_url"]:
                        entry["fallback_image_url"] = fallback
            finally:
                con.close()
        for entry in self._cards.values():
            en_name = (entry.get("en_name") or "").strip().lower()
            zh_name = (entry.get("zh_name") or "").strip()
            if en_name and zh_name and en_name not in self._by_en_name:
                self._by_en_name[en_name] = zh_name

    def __len__(self) -> int:
        """卡表条目数。"""
        return len(self._cards)

    def get(self, card_id: str | None) -> dict[str, Any] | None:
        """按卡牌 ID 查询。

        Args:
            card_id: 卡牌 ID，可为空。

        Returns:
            卡表记录；不存在时返回 None。
        """
        if not card_id:
            return None
        return self._cards.get(card_id)

    def zh_name_by_en(self, en_name: str | None) -> str | None:
        """按英文卡名（忽略大小写与前后空白）反查中文卡名。

        Args:
            en_name: 英文卡名或战场名。

        Returns:
            匹配到的中文卡名；未命中返回 None。
        """
        if not en_name:
            return None
        key = en_name.strip().lower()
        if not key:
            return None
        direct = self._by_en_name.get(key)
        if direct:
            return direct
        for prefix in ("battlefield:", "site:"):
            if key.startswith(prefix):
                trimmed = key[len(prefix) :].strip()
                hit = self._by_en_name.get(trimmed)
                if hit:
                    return hit
        return None

    def name(self, card_id: str | None, fallback: str = "") -> str:
        """返回卡牌显示名（优先中文，缺 card_id 时尝试按英文名反查中文）。

        Args:
            card_id: 卡牌 ID。
            fallback: 卡表缺记录时的兜底名或英文卡名。

        Returns:
            显示名。
        """
        info = self.get(card_id)
        if info is None and card_id:
            info = self.get(card_id.removeprefix("riftbound:"))
        if info is not None:
            return info["zh_name"] or info["en_name"] or fallback or (card_id or "")
        if fallback:
            zh = self.zh_name_by_en(fallback)
            if zh:
                return zh
        return fallback or (card_id or "")

    def as_dict(self) -> dict[str, dict[str, Any]]:
        """返回整张卡表（只读使用）。

        Returns:
            card_id 到记录的字典。
        """
        return self._cards

    def payload(self) -> tuple[bytes, str]:
        """返回 gzip 压缩后的整表与 ETag。

        Returns:
            `(gzip 字节, ETag)`，首次调用后缓存。
        """
        if self._gzip is None:
            blob = json.dumps(self._cards, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._gzip = gzip.compress(blob, compresslevel=6)
            self._etag = '"' + hashlib.sha256(blob).hexdigest()[:24] + '"'
        return self._gzip, self._etag
