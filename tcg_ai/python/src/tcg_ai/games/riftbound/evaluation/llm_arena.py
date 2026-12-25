"""单仓 `feat4` 高性价比 Tier 1 推理 LLM 无头自动化标定裁判

核心规格：
- 内置 `--preset tier1_48`：48 局 = 24 对（对 2 个冻结守门员各 6 对 36 套开表 + 6 对 OOD 闭表，固定先/后换席）；
- 零泄露单席位投影：严格通过 `describe_public_slot(0, viewer_seat=llm_seat)` 采集当前行动方公开视图，
  绝不访问或拼接对手暗手、牌库或私密构筑表；
- 动态内联卡文消除背牌歧视：只读加载中文 UI 卡表或 SQLite 规则库，仅按当前局面的可见 `card_id` 动态内联精简规则文本；
- 对称 `pv2` 支付与多步前缀校验：支持 `Option` / `Set` / `Ordered` / `Allocate` / `Amount`，
  对 `Set`/`Ordered` 逐前缀核验 `set_prefix_legality` 并经 `validate_public_action` 终验，
  格式或合法性出错时允许最多 2 次纠错重试并记录 `format_retry_rate`；
- 通用 OpenAI-compatible HTTP 接口 + 离线 `MockLLMProvider`（`--provider mock`）；
- 直接导出兼容 `tcg-relo/1` `calibration.json` 的 `pairs`（`WW/WL/LW/LL`）及成本/token 审计明细。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
import time
import urllib.request
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch

import tcg_ai.common.evaluation.arena as arena
import tcg_ai.common.evaluation.eval_common as common
import tcg_ai.common.evaluation.ood as ood_mod
from tcg_ai.common.checkpoint.weights import (
    read_v4_config_from_safetensors,
    validate_action_rules_match,
)
from tcg_ai.common.feat4 import V4Model
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.training.runtime import DATA_ROOT, DEFAULT_EMB, DEFAULT_PACK, bridge

#: LLM 标定报告 Schema 版本号。
LLM_CALIBRATION_SCHEMA = "llm-calibration/1"
#: LLM 标定独立种子命名空间（落在 V7 合法区间内且与 OOD、Anchors 零重叠）。
LLM_SEED_BASE = common.SEED_BASE + 900_000_000
#: Tier 1 48 局默认双守门员（V5 50k + M1*）。
DEFAULT_TIER1_RIVALS: tuple[str, str] = ("v5_50k", "m1_star")
#: 默认推理 LLM 单步超时秒数。
DEFAULT_LLM_TIMEOUT = 120.0
#: 统一 `pv2` 规则（与标准训练/评测权重元数据对齐，并对称屏蔽独立基本符文操作）。
LLM_SYMMETRIC_RULES = Feat4Rules(
    fold_equivalent_runes=True,
    skip_forced=False,
    payment_version=2,
    suppress_basic_runes=True,
)
_BASIC_RUNE_ACTION_KINDS = frozenset({"ExhaustRune", "RecycleRune"})
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_VALID_ACTION_KINDS = frozenset({"option", "set", "ordered", "allocate", "amount"})
_SQL_CARDS = """
SELECT card_id, name, base_rules_text, base_effect_text
FROM cards
WHERE game_id = 'riftbound'
"""


@dataclass(frozen=True)
class LLMCompletion:
    """单次 LLM 推理调用返回与用量统计

    Attributes:
        content: 模型输出的文本主体。
        prompt_tokens: 输入 token 数。
        completion_tokens: 输出 token 数（含推理 token）。
        latency_ms: 单次请求耗时（毫秒）。
        model: 服务端返回的模型标识。
    """

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    model: str = ""


class LLMProvider(Protocol):
    """外部或离线模拟 LLM 提供方协议"""

    model_name: str

    def complete(self, messages: list[dict[str, str]], *, timeout: float = DEFAULT_LLM_TIMEOUT) -> LLMCompletion:
        """提交对话消息并返回模型补全结果"""
        ...


@dataclass(frozen=True)
class LLMDecision:
    """单步 LLM 动作选择结果与格式纠错审计

    Attributes:
        action: 经原生引擎核验合法的 `(kind, payload)` 动作。
        attempts: 本步总调用次数（含首次与纠错重试）。
        format_retries: 本步触发的格式/合法性纠错重试次数（`0..max_format_retries`）。
        used_fallback: 是否在重试耗尽后回退至保底合法动作。
        prompt_tokens: 本步累计输入 token 数。
        completion_tokens: 本步累计输出 token 数。
        latency_ms: 本步累计耗时（毫秒）。
        last_error: 末次重试失败原因，成功时为空串。
    """

    action: tuple[str, Any]
    attempts: int
    format_retries: int
    used_fallback: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    last_error: str = ""


def _wilson_ci95(hits: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    z = 1.959963984540054
    p = hits / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return [round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)]


class CardRulesCatalog:
    """只读卡文规则索引，按当前局面出现的 `card_id` 动态内联精简规则文本"""

    def __init__(
        self,
        *,
        zh_catalog_path: Path | None = None,
        sqlite_catalog_path: Path | None = None,
        cards: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        """初始化只读规则卡表

        Args:
            zh_catalog_path: 可选简体中文 UI 卡表 JSON 路径。
            sqlite_catalog_path: 可选 `tcg_catalog.sqlite3` 规则库路径。
            cards: 可选内存卡牌字典（用于单元测试或自定义覆盖）。
        """
        self._cards: dict[str, dict[str, str]] = {}
        if zh_catalog_path is not None and zh_catalog_path.is_file():
            raw = json.loads(zh_catalog_path.read_text(encoding="utf-8-sig"))
            for cid, info in (raw.get("cards") or {}).items():
                if not isinstance(info, dict):
                    continue
                self._cards[str(cid)] = {
                    "name": str(info.get("title") or cid),
                    "rules_text": str(info.get("text") or "").strip(),
                }
        if sqlite_catalog_path is not None and sqlite_catalog_path.is_file():
            con = sqlite3.connect(f"{sqlite_catalog_path.as_uri()}?mode=ro", uri=True)
            try:
                for cid, name, rules_text, effect_text in con.execute(_SQL_CARDS):
                    entry = self._cards.setdefault(str(cid), {"name": str(name or cid), "rules_text": ""})
                    if not entry["name"]:
                        entry["name"] = str(name or cid)
                    if not entry["rules_text"]:
                        entry["rules_text"] = str(rules_text or effect_text or "").strip()
            finally:
                con.close()
        if cards is not None:
            for cid, info in cards.items():
                self._cards[str(cid)] = {
                    "name": str(info.get("name") or info.get("title") or cid),
                    "rules_text": str(info.get("rules_text") or info.get("text") or "").strip(),
                }

    @classmethod
    def from_default_manifest(cls) -> CardRulesCatalog:
        """按默认发行清单定位并只读加载简体中文卡表与 SQLite 规则库"""
        manifest_path = DATA_ROOT / "manifests/riftbound/current.json"
        zh_path: Path | None = None
        db_path: Path | None = None
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            ui_rel = ((manifest.get("ui") or {}).get("catalog") or {}).get("path")
            db_rel = ((manifest.get("database") or {}).get("catalog") or {}).get("path")
            if ui_rel:
                zh_path = DATA_ROOT / ui_rel
            if db_rel:
                db_path = DATA_ROOT / db_rel
        return cls(zh_catalog_path=zh_path, sqlite_catalog_path=db_path)

    def lookup(self, card_id: str) -> dict[str, str]:
        """按 `card_id` 查询卡名与精简规则文本"""
        entry = self._cards.get(card_id)
        if entry is None:
            return {"card_id": card_id, "name": card_id, "rules_text": ""}
        return {"card_id": card_id, "name": entry["name"], "rules_text": entry["rules_text"]}

    def render_inline_glossary(
        self,
        card_ids: Sequence[str],
        *,
        max_text_chars: int = 240,
    ) -> list[dict[str, str]]:
        """为当前公开局面中出现的卡牌生成精简内联规则词表"""
        glossary: list[dict[str, str]] = []
        seen: set[str] = set()
        for cid in card_ids:
            if not cid or cid in seen:
                continue
            seen.add(cid)
            entry = self.lookup(cid)
            text = " ".join(entry["rules_text"].split())
            if len(text) > max_text_chars:
                text = text[: max_text_chars - 1].rstrip() + "…"
            glossary.append({"card_id": cid, "name": entry["name"], "rules_text": text})
        return glossary


def extract_visible_card_ids(desc: Mapping[str, Any]) -> list[str]:
    """仅从单席位公开投影中收集当前可见牌面与候选引用的 `card_id`

    Args:
        desc: `describe_public_slot(0, viewer_seat=llm_seat)` 的输出字典。

    Returns:
        按字典序去重后的可见 `card_id` 列表。
    """
    found: set[str] = set()

    def _collect(obj: Any) -> None:
        if isinstance(obj, Mapping):
            if obj.get("hidden_back"):
                return
            cid = obj.get("card_id")
            if isinstance(cid, str) and cid:
                found.add(cid)
            for val in obj.values():
                _collect(val)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _collect(item)

    for section in ("hand", "board", "battlefields", "chain", "candidates"):
        _collect(desc.get(section))
    for zone in desc.get("zones") or ():
        if not isinstance(zone, Mapping):
            continue
        for pub_key in ("legend", "champion", "discard", "banish", "runes", "visible_hand"):
            _collect(zone.get(pub_key))
    return sorted(found)


def filter_symmetric_candidates(
    desc: Mapping[str, Any],
    *,
    suppress_basic_runes: bool = True,
) -> list[dict[str, Any]]:
    """按 `pv2` 对称规则过滤独立基本符文操作，同时保留引擎原始候选下标 `idx`

    Args:
        desc: 当前单席位公开投影。
        suppress_basic_runes: 是否隐藏普通优先权下的独立横置/回收基本符文选项。

    Returns:
        供 LLM 决策展示的候选列表。若过滤后为空则原样保留全部候选。
    """
    raw_cands = [dict(c) for c in (desc.get("candidates") or ()) if isinstance(c, Mapping)]
    if not suppress_basic_runes:
        return raw_cands
    schema_kind = str((desc.get("choice_schema") or {}).get("kind") or "").lower()
    if schema_kind != "option":
        return raw_cands
    filtered = [c for c in raw_cands if str(c.get("action_kind") or "") not in _BASIC_RUNE_ACTION_KINDS]
    return filtered if filtered else raw_cands


def sanitize_llm_view(
    desc: Mapping[str, Any],
    *,
    llm_seat: int,
    visibility: str,
    catalog: CardRulesCatalog,
    suppress_basic_runes: bool = True,
    known_opponent_deck: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """核验单席位零泄露边界，并构造附带动态内联牌文的精简 LLM 观测载荷

    Args:
        desc: 原生引擎 `describe_public_slot(0, viewer_seat=llm_seat)` 的投影结果。
        llm_seat: LLM 当前执牌席位（`0` 或 `1`）。
        visibility: 开闭表模式（`"open"` 或 `"closed"`）。
        catalog: 只读规则卡表，用于动态内联当局面牌文。
        suppress_basic_runes: 是否按 `pv2` 口径对称隐藏独立基本符文操作。
        known_opponent_deck: 仅在 `visibility == "open"` 时允许传入的公开对手构筑清单；
            闭表模式即使传入也会被强制忽略。

    Returns:
        零泄露、可直接序列化给 LLM 的结构化局面字典。

    Raises:
        ValueError: `viewer_seat` / `active_seat` 与 `llm_seat` 不一致，或检测到对手暗手泄露。
    """
    if visibility not in ("open", "closed"):
        raise ValueError(f"visibility must be 'open' or 'closed', got {visibility!r}")
    viewer = desc.get("viewer_seat")
    active = desc.get("active_seat")
    if viewer != llm_seat or active != llm_seat:
        raise ValueError(
            f"seat projection violation: expected llm_seat={llm_seat}, got viewer={viewer}, active={active}"
        )
    opp_seat = 1 - llm_seat
    zones_raw = desc.get("zones") or []
    sanitized_zones: list[dict[str, Any]] = []
    for idx, zone in enumerate(zones_raw):
        if not isinstance(zone, Mapping):
            continue
        seat_id = int(zone.get("seat", idx))
        clean_zone = {
            "seat": seat_id,
            "deck_count": int(zone.get("deck_count", 0)),
            "hand_count": int(zone.get("hand_count", 0)),
            "rune_deck_count": int(zone.get("rune_deck_count", 0)),
            "legend": zone.get("legend"),
            "champion": zone.get("champion"),
            "runes": zone.get("runes") or [],
            "discard": zone.get("discard") or [],
            "banish": zone.get("banish") or [],
            "visible_hand": zone.get("visible_hand") or [],
        }
        if seat_id == opp_seat and "hidden_hand" in zone:
            raise ValueError("hidden opponent hand leaked into public projection")
        sanitized_zones.append(clean_zone)

    board_clean = [
        {k: card.get(k) for k in ("handle", "zone_id", "controller", "hidden_back")}
        if isinstance(card, Mapping) and card.get("hidden_back")
        else card
        for card in (desc.get("board") or [])
    ]
    visible_cands = filter_symmetric_candidates(desc, suppress_basic_runes=suppress_basic_runes)
    visible_ids = extract_visible_card_ids(desc)
    glossary = catalog.render_inline_glossary(visible_ids)

    view: dict[str, Any] = {
        "viewer_seat": llm_seat,
        "active_seat": active,
        "decklist_visibility": visibility,
        "turn": desc.get("turn"),
        "phase": desc.get("phase"),
        "window": desc.get("window"),
        "scores": desc.get("scores"),
        "hand": desc.get("hand") or [],
        "board": board_clean,
        "battlefields": desc.get("battlefields") or [],
        "chain": desc.get("chain") or [],
        "showdown": desc.get("showdown"),
        "zones": sanitized_zones,
        "choice_schema": desc.get("choice_schema"),
        "set_prefix_legality": desc.get("set_prefix_legality"),
        "candidates": visible_cands,
        "card_glossary": glossary,
    }
    if visibility == "open" and known_opponent_deck is not None:
        view["known_opponent_decklist"] = list(known_opponent_deck)
    return view


def _normalize_action(kind: str, payload: Any) -> tuple[str, Any]:
    k = str(kind).strip().lower()
    if k not in _VALID_ACTION_KINDS:
        raise ValueError(f"unsupported action kind: {kind!r}")
    if k in ("option", "amount"):
        if isinstance(payload, bool) or not isinstance(payload, int):
            raise ValueError(f"{k} payload must be an integer, got {payload!r}")
        return (k, int(payload))
    if k in ("set", "ordered"):
        if not isinstance(payload, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in payload):
            raise ValueError(f"{k} payload must be a list of integers, got {payload!r}")
        return (k, [int(x) for x in payload])
    if not isinstance(payload, list):
        raise ValueError(f"allocate payload must be a list of [idx, amount] pairs, got {payload!r}")
    pairs: list[tuple[int, int]] = []
    for item in payload:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or isinstance(item[0], bool)
            or isinstance(item[1], bool)
            or not isinstance(item[0], int)
            or not isinstance(item[1], int)
            or item[1] < 0
        ):
            raise ValueError(f"invalid allocate entry: {item!r}")
        if item[1] > 0:
            pairs.append((int(item[0]), int(item[1])))
    return ("allocate", pairs)


def parse_llm_action_response(raw_text: str) -> tuple[str, Any]:
    """从 LLM 回复中提取并规范化 `(kind, payload)` 动作元组

    支持纯 JSON 对象、Markdown ```json 代码块以及带前置推理文字的尾部 JSON 对象。

    Args:
        raw_text: LLM 原始回复文本。

    Returns:
        规范动作元组 `(kind, payload)`。

    Raises:
        ValueError: 未能提取合法 JSON 或动作结构非法。
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("empty LLM response")
    candidate_json: str | None = None
    fences = _JSON_FENCE_RE.findall(text)
    if fences:
        candidate_json = fences[-1]
    elif text.startswith("{") and text.endswith("}"):
        candidate_json = text
    else:
        start = text.rfind("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate_json = text[start : end + 1]
    if candidate_json is None:
        raise ValueError("no JSON object found in LLM response")
    try:
        obj = json.loads(candidate_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in LLM response: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("LLM JSON response must be an object")

    action_field = obj.get("action")
    if isinstance(action_field, list) and len(action_field) == 2:
        return _normalize_action(str(action_field[0]), action_field[1])
    if isinstance(action_field, dict) and "kind" in action_field and "payload" in action_field:
        return _normalize_action(str(action_field["kind"]), action_field["payload"])
    if "kind" in obj and "payload" in obj:
        return _normalize_action(str(obj["kind"]), obj["payload"])
    raise ValueError("response JSON must contain 'action': [kind, payload]")


def validate_action_with_prefix_check(
    env: Any,
    desc: Mapping[str, Any],
    action: tuple[str, Any],
) -> None:
    """对动作执行选票模式核对、`Set`/`Ordered` 逐前缀合法性检查与原生引擎终验

    Args:
        env: 提供 `set_prefix_legality(0, prefix)` 与 `validate_public_action(0, action)` 的环境池。
        desc: 当前公开投影字典。
        action: 待核验的 `(kind, payload)` 动作。

    Raises:
        ValueError: 选票种类不匹配、前缀越界、未达到停步条件或原生引擎拒绝。
    """
    kind, payload = action
    schema = desc.get("choice_schema") or {}
    expected_kind = str(schema.get("kind") or "").lower()
    if expected_kind and kind != expected_kind:
        raise ValueError(f"choice_schema expects kind={expected_kind!r}, got {kind!r}")

    cands = desc.get("candidates") or []
    valid_indices = {int(c["idx"]) for c in cands if isinstance(c, Mapping) and "idx" in c}

    if kind == "option":
        if payload not in valid_indices:
            raise ValueError(f"option index {payload} not in legal candidates {sorted(valid_indices)}")
    elif kind in ("set", "ordered"):
        min_len = schema.get("min")
        max_len = schema.get("max")
        if min_len is not None and len(payload) < int(min_len):
            raise ValueError(f"{kind} requires at least {min_len} items, got {len(payload)}")
        if max_len is not None and len(payload) > int(max_len):
            raise ValueError(f"{kind} allows at most {max_len} items, got {len(payload)}")
        prefix: list[int] = []
        for idx in payload:
            mask, _can_stop = env.set_prefix_legality(0, prefix)
            if idx < 0 or idx >= len(mask) or not bool(mask[idx]):
                raise ValueError(f"{kind} illegal prefix extension {prefix} -> {idx}")
            prefix.append(idx)
        _, can_stop = env.set_prefix_legality(0, prefix)
        if not bool(can_stop):
            raise ValueError(f"{kind} cannot stop at prefix {prefix}")
    elif kind == "allocate":
        total = 0
        for idx, amount in payload:
            if idx not in valid_indices:
                raise ValueError(f"allocate candidate index {idx} not in legal candidates")
            total += amount
        cap = schema.get("max_total_stat")
        if cap is not None and total > int(cap):
            raise ValueError(f"allocate total {total} exceeds max_total_stat {cap}")

    try:
        env.validate_public_action(0, action)
    except Exception as exc:
        raise ValueError(f"engine rejected action {action}: {exc}") from exc


def _safe_legal_fallback(env: Any, desc: Mapping[str, Any]) -> tuple[str, Any]:
    """当 LLM 连续格式纠错均失败时，按原生前缀掩码构造确定性保底合法动作"""
    schema = desc.get("choice_schema") or {}
    kind = str(schema.get("kind") or "option").lower()
    cands = desc.get("candidates") or []

    if kind == "option":
        for cand in cands:
            action = ("option", int(cand["idx"]))
            try:
                env.validate_public_action(0, action)
                return action
            except Exception:
                continue
    elif kind in ("set", "ordered"):
        prefix: list[int] = []
        for _ in range(max(1, len(cands) + 1)):
            mask, can_stop = env.set_prefix_legality(0, prefix)
            if can_stop:
                action = (kind, list(prefix))
                try:
                    env.validate_public_action(0, action)
                    return action
                except Exception:
                    pass
            next_idx = next((i for i, ok in enumerate(mask) if bool(ok)), None)
            if next_idx is None:
                break
            prefix.append(next_idx)
    elif kind == "allocate":
        action = ("allocate", [])
        try:
            env.validate_public_action(0, action)
            return action
        except Exception:
            if cands:
                return ("allocate", [(int(cands[0]["idx"]), 1)])
    elif kind == "amount":
        lo = int(schema.get("min", 0))
        return ("amount", lo)

    raise RuntimeError(f"unable to construct safe legal fallback for schema={schema}")


def build_llm_messages(view: Mapping[str, Any]) -> list[dict[str, str]]:
    """将零泄露局面与内联牌文封装为标准 OpenAI `messages` 列表"""
    system_prompt = (
        "你是《符文战场（Riftbound）》高水平竞技牌手。请严格依据当前公开局面、自身手牌与内联卡牌规则文本，"
        "选择最优合法动作。禁止假设任何未曝光的对手暗手信息。\n"
        "输出格式硬性要求：仅返回一个 JSON 对象，字段必须包含 `action`（形如 "
        '`["option", 2]`、`["set", [0, 1]]`、`["ordered", [1, 0]]`、`["allocate", [[0, 2]]]` 或 `["amount", 1]`），'
        "可选附带简短 `reasoning` 字段。"
    )
    user_payload = json.dumps(view, ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"当前局面 JSON（含当局面全部相关卡文）：\n{user_payload}"},
    ]


def choose_llm_action(
    provider: LLMProvider,
    env: Any,
    desc: Mapping[str, Any],
    catalog: CardRulesCatalog,
    *,
    llm_seat: int,
    visibility: str,
    suppress_basic_runes: bool = True,
    known_opponent_deck: Sequence[dict[str, Any]] | None = None,
    max_format_retries: int = 2,
    timeout: float = DEFAULT_LLM_TIMEOUT,
) -> LLMDecision:
    """执行单步 LLM 决策，包含零泄露投影、内联牌文、前缀核验与最多 `max_format_retries` 次纠错重试

    Args:
        provider: 实现 `LLMProvider` 的推理提供方。
        env: 提供 `set_prefix_legality` 与 `validate_public_action` 的权威引擎池。
        desc: `describe_public_slot(0, viewer_seat=llm_seat)` 的原始输出字典。
        catalog: 只读卡文规则索引。
        llm_seat: LLM 执牌席位（`0` 或 `1`）。
        visibility: `"open"` 或 `"closed"`。
        suppress_basic_runes: 是否按 `pv2` 规则对称过滤独立基本符文操作。
        known_opponent_deck: 仅开表时可选透传的公开对手牌表。
        max_format_retries: 最大纯格式/合法性纠错重试次数，默认 `2`。
        timeout: 单次请求超时秒数。

    Returns:
        包含合法动作与重试/token 统计的 `LLMDecision`。
    """
    view = sanitize_llm_view(
        desc,
        llm_seat=llm_seat,
        visibility=visibility,
        catalog=catalog,
        suppress_basic_runes=suppress_basic_runes,
        known_opponent_deck=known_opponent_deck,
    )
    messages = build_llm_messages(view)
    prompt_tokens = 0
    completion_tokens = 0
    latency_ms = 0
    last_error = ""

    for attempt in range(max_format_retries + 1):
        reply = provider.complete(messages, timeout=timeout)
        prompt_tokens += int(reply.prompt_tokens)
        completion_tokens += int(reply.completion_tokens)
        latency_ms += int(reply.latency_ms)
        try:
            action = parse_llm_action_response(reply.content)
            validate_action_with_prefix_check(env, desc, action)
            return LLMDecision(
                action=action,
                attempts=attempt + 1,
                format_retries=attempt,
                used_fallback=False,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                last_error="",
            )
        except ValueError as exc:
            last_error = str(exc)
            if attempt < max_format_retries:
                messages.append({"role": "assistant", "content": reply.content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"动作解析或合法性校验失败：{last_error}。"
                            "请检查 `choice_schema`、`set_prefix_legality` 与候选 `idx`，仅输出合法 JSON 动作。"
                        ),
                    }
                )

    fallback = _safe_legal_fallback(env, desc)
    return LLMDecision(
        action=fallback,
        attempts=max_format_retries + 1,
        format_retries=max_format_retries,
        used_fallback=True,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        last_error=last_error,
    )


class OpenAICompatibleProvider:
    """基于标准库 `urllib.request` 的通用 OpenAI-compatible 推理 LLM 客户端"""

    def __init__(
        self,
        *,
        api_base: str,
        model: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        price_input_per_1m: float = 0.0,
        price_output_per_1m: float = 0.0,
    ) -> None:
        """初始化 OpenAI-compatible 远程提供方

        Args:
            api_base: OpenAI 兼容接口根地址（如 `https://api.openai.com/v1`）。
            model: 模型名称（如 `o4-mini`、`deepseek-reasoner`、`gpt-5-mini`）。
            api_key: 可选显式 API Key；缺省从 `api_key_env` 环境变量读取。
            api_key_env: 存放 API Key 的环境变量名。
            reasoning_effort: 可选推理强度（如 `low` / `medium` / `high`）。
            temperature: 可选采样温度（推理模型常需置 `None`）。
            price_input_per_1m: 每百万输入 token 美元单价，用于自动成本估算。
            price_output_per_1m: 每百万输出 token 美元单价，用于自动成本估算。

        Raises:
            ValueError: 缺少 API Key 或 `api_base` 非法。
        """
        resolved_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
        if not resolved_key:
            raise ValueError(f"missing API key: set {api_key_env} or pass api_key")
        self.api_base = api_base.rstrip("/")
        self.model_name = model
        self._api_key = resolved_key
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.price_input_per_1m = float(price_input_per_1m)
        self.price_output_per_1m = float(price_output_per_1m)

    def complete(self, messages: list[dict[str, str]], *, timeout: float = DEFAULT_LLM_TIMEOUT) -> LLMCompletion:
        """发送 `/chat/completions` 请求并解析正文与 token 用量"""
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            body["temperature"] = self.temperature
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = str(message.get("content") or "")
        usage = data.get("usage") or {}
        return LLMCompletion(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=elapsed_ms,
            model=str(data.get("model") or self.model_name),
        )


@dataclass
class MockLLMProvider:
    """离线可复现模拟 LLM 提供方，支持零费用联调与格式纠错回归测试

    Attributes:
        model_name: 模拟模型名称标识。
        inject_bad_format_every: 若大于 0，则每逢该整数倍首次调用时故意输出非法格式，用于检验重试路径。
        price_input_per_1m: 模拟输入单价。
        price_output_per_1m: 模拟输出单价。
        seen_messages: 记录全部收到的 prompt 消息副本，便于单元测试断言零泄露与卡文内联。
    """

    model_name: str = "mock-reasoning-llm"
    inject_bad_format_every: int = 0
    price_input_per_1m: float = 0.0
    price_output_per_1m: float = 0.0
    seen_messages: list[list[dict[str, str]]] = field(default_factory=list)
    _decision_calls: int = 0

    def complete(self, messages: list[dict[str, str]], *, timeout: float = DEFAULT_LLM_TIMEOUT) -> LLMCompletion:
        """解析局面 JSON 并返回确定性合法动作（或按配置注入一次格式错误）"""
        del timeout
        self.seen_messages.append([dict(m) for m in messages])
        is_first_attempt = len(messages) == 2
        if is_first_attempt:
            self._decision_calls += 1
            if self.inject_bad_format_every > 0 and self._decision_calls % self.inject_bad_format_every == 0:
                return LLMCompletion(
                    content="NOT_VALID_JSON_ON_PURPOSE",
                    prompt_tokens=120,
                    completion_tokens=8,
                    latency_ms=1,
                    model=self.model_name,
                )

        user_text = messages[1]["content"]
        payload = json.loads(user_text.split("\n", 1)[1])
        schema = payload.get("choice_schema") or {}
        kind = str(schema.get("kind") or "option").lower()
        cands = payload.get("candidates") or []

        if kind == "option":
            picked = int(cands[0]["idx"]) if cands else 0
            action: list[Any] = ["option", picked]
        elif kind in ("set", "ordered"):
            prefix_info = payload.get("set_prefix_legality") or {}
            if prefix_info.get("can_stop", True):
                action = [kind, []]
            else:
                next_ids = prefix_info.get("next_indices") or []
                action = [kind, [int(next_ids[0])] if next_ids else []]
        elif kind == "allocate":
            action = ["allocate", []]
        else:
            action = ["amount", int(schema.get("min", 0))]

        return LLMCompletion(
            content=json.dumps({"action": action, "reasoning": "mock deterministic choice"}, ensure_ascii=False),
            prompt_tokens=max(1, len(user_text) // 4),
            completion_tokens=24,
            latency_ms=1,
            model=self.model_name,
        )


def build_tier1_48_schedule(
    tournament_decks: Sequence[Mapping[str, Any]],
    ood_decks: Sequence[Mapping[str, Any]],
    *,
    rivals: Sequence[str] = DEFAULT_TIER1_RIVALS,
    open_pairs_per_rival: int = 6,
    closed_ood_pairs_per_rival: int = 6,
    seed_base: int = LLM_SEED_BASE,
) -> list[dict[str, Any]]:
    """生成高性价比 Tier 1 48 局（24 对）确定性预登记标定赛程

    默认 2 个冻结守门员 × (6 对 36 套开表 + 6 对 OOD 闭表) × 双席换先手 = 48 局：
    - 先手 24 局、后手 24 局严格平衡；
    - 开表 24 局、OOD 闭表 24 局严格平衡；
    - 全部种子位于独立 `LLM_SEED_BASE` 区间，与 V7 OOD / Anchors 零重叠。

    Args:
        tournament_decks: 36 套主赛构筑列表。
        ood_decks: 94 套未见 OOD 构筑列表。
        rivals: 冻结守门员 ID 序列（默认 `("v5_50k", "m1_star")`）。
        open_pairs_per_rival: 每位守门员在 36 套开表层的对数，默认 `6`。
        closed_ood_pairs_per_rival: 每位守门员在 OOD 闭表层的对数，默认 `6`。
        seed_base: 独立起始种子。

    Returns:
        逐局赛程列表，每两局组成一对同发牌双席互换簇。

    Raises:
        ValueError: 构筑池为空、守门员重复或发牌对数非正。
    """
    if not tournament_decks or not ood_decks:
        raise ValueError("tournament_decks and ood_decks must be non-empty")
    if not rivals or len(set(rivals)) != len(rivals):
        raise ValueError("rivals must be non-empty and unique")
    if (
        open_pairs_per_rival < 0
        or closed_ood_pairs_per_rival < 0
        or (open_pairs_per_rival + closed_ood_pairs_per_rival) == 0
    ):
        raise ValueError("must schedule at least one pair per rival")

    n_tour = len(tournament_decks)
    n_ood = len(ood_decks)
    games: list[dict[str, Any]] = []
    pair_global = 0

    for r_idx, rival_id in enumerate(rivals):
        # 分层 A：36 套开表（与历史 36 套天梯直接对齐）
        for p_idx in range(open_pairs_per_rival):
            d0_idx = (r_idx * open_pairs_per_rival * 2 + p_idx * 3) % n_tour
            d1_idx = (d0_idx + 1 + p_idx) % n_tour
            deal_seed = int(seed_base + r_idx * 100_000 + p_idx * 17 + 1)
            d0_id = str(tournament_decks[d0_idx]["deck_id"])
            d1_id = str(tournament_decks[d1_idx]["deck_id"])
            for llm_seat in (0, 1):
                games.append(
                    {
                        "game_index": len(games),
                        "pair_global": pair_global,
                        "pair_in_stratum": p_idx,
                        "rival": rival_id,
                        "stratum": "open_36",
                        "visibility": "open",
                        "deck_pool": "tournament",
                        "seed": deal_seed,
                        "d0_idx": d0_idx,
                        "d1_idx": d1_idx,
                        "d0_id": d0_id,
                        "d1_id": d1_id,
                        "llm_seat": llm_seat,
                    }
                )
            pair_global += 1

        # 分层 B：未见合法构筑（OOD 94 套）+ 闭表（对齐 80% 真实人类目标分母）
        for p_idx in range(closed_ood_pairs_per_rival):
            ood_idx = (r_idx * closed_ood_pairs_per_rival * 5 + p_idx * 7) % n_ood
            tour_idx = (r_idx * closed_ood_pairs_per_rival * 3 + p_idx * 5) % n_tour
            deal_seed = int(seed_base + r_idx * 100_000 + 50_000 + p_idx * 17 + 1)
            d0_id = str(ood_decks[ood_idx]["deck_id"])
            d1_id = str(tournament_decks[tour_idx]["deck_id"])
            for llm_seat in (0, 1):
                games.append(
                    {
                        "game_index": len(games),
                        "pair_global": pair_global,
                        "pair_in_stratum": p_idx,
                        "rival": rival_id,
                        "stratum": "closed_ood",
                        "visibility": "closed",
                        "deck_pool": "ood",
                        "seed": deal_seed,
                        "d0_idx": ood_idx,
                        "d1_idx": n_ood + tour_idx,
                        "d0_id": d0_id,
                        "d1_id": d1_id,
                        "llm_seat": llm_seat,
                    }
                )
            pair_global += 1

    return games


def _encode_action_to_feat4(feat4_pool: Any, action: tuple[str, Any]) -> Any:
    kind, payload = action
    if kind in ("option", "amount"):
        values = [int(payload)]
    elif kind in ("set", "ordered"):
        values = [int(x) for x in payload]
    else:
        values = []
        for idx, amt in payload:
            values.extend([int(idx), int(amt)])
    return feat4_pool.encode(0, kind, values)


def _decode_feat4_to_action(feat4_pool: Any, path: Any) -> tuple[str, Any]:
    kind, values = feat4_pool.decode(0, path)
    if kind in ("option", "amount"):
        return (str(kind), int(values[0]))
    if kind in ("set", "ordered"):
        return (str(kind), [int(x) for x in values])
    pairs = [(int(values[i]), int(values[i + 1])) for i in range(0, len(values), 2) if int(values[i + 1]) > 0]
    return ("allocate", pairs)


def _choose_rival_action_lockstep(
    rp_pool: Any,
    feat4_pool: Any | None,
    rival_model: V4Model | None,
    *,
    device: torch.device,
    use_bf16: bool,
    suppress_basic_runes: bool = True,
) -> tuple[str, Any]:
    """在锁步双池上为守门员选招（支持 `V4Model` 与原生 `tactical` 守门员）"""
    if rival_model is None or feat4_pool is None:
        raw = rp_pool.select_tactical_actions(0.0, 0.0)[0]
        return _normalize_action(str(raw[0]), raw[1])

    if suppress_basic_runes and hasattr(feat4_pool, "diagnostic_rune_projection"):
        feat4_pool.diagnostic_rune_projection(True)
    try:
        chosen, errs, *_ = arena._choose_model_actions(
            feat4_pool,
            rival_model,
            [0],
            greedy=True,
            decode_mode="leaf_greedy" if rival_model.config.transition_dim else "step_greedy",
            temperature=0.0,
            limit=4096,
            beam_width=32,
            device=device,
            use_bf16=use_bf16,
        )
        if errs or not chosen:
            raise RuntimeError(f"rival model failed to choose action: errs={errs}")
        action = _decode_feat4_to_action(feat4_pool, chosen[0][1])
    finally:
        if suppress_basic_runes and hasattr(feat4_pool, "diagnostic_rune_projection"):
            feat4_pool.diagnostic_rune_projection(False)
    return action


def play_single_llm_game(
    rp_pool: Any,
    feat4_pool: Any | None,
    provider: LLMProvider,
    rival_model: V4Model | None,
    catalog: CardRulesCatalog,
    game_spec: Mapping[str, Any],
    *,
    device: torch.device,
    use_bf16: bool = False,
    suppress_basic_runes: bool = True,
    max_format_retries: int = 2,
    timeout: float = DEFAULT_LLM_TIMEOUT,
    max_steps: int = 2048,
    known_opponent_deck: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """在单局锁步环境中运行 LLM 与守门员对弈并返回逐局审计结果

    Args:
        rp_pool: 权威 `RiftboundEnvPool`（负责 `describe_public_slot` 与动作终验）。
        feat4_pool: 可选锁步 `Feat4EnvPool`（当守门员为 `V4Model` 时必需）。
        provider: LLM 提供方。
        rival_model: 守门员 `V4Model`；为 `None` 时使用原生 `tactical` 守门员。
        catalog: 只读卡文规则表。
        game_spec: 赛程中的单局配置字典。
        device: 守门员推理设备。
        use_bf16: 守门员推理是否开启 BF16。
        suppress_basic_runes: 是否对双方启用对称基本符文屏蔽。
        max_format_retries: LLM 每步允许的最大格式纠错重试次数。
        timeout: LLM 单步超时秒数。
        max_steps: 单局步数硬上限。
        known_opponent_deck: 仅开表时透传的对手构筑清单。

    Returns:
        包含胜负、步数、重试次数、回退次数与 token 消耗的逐局字典。
    """
    d0 = int(game_spec["d0_idx"])
    d1 = int(game_spec["d1_idx"])
    seed = int(game_spec["seed"])
    llm_seat = int(game_spec["llm_seat"])
    visibility = str(game_spec["visibility"])

    rp_pool.reset([(d0, d1, seed)], first_seat=0)
    if feat4_pool is not None:
        feat4_pool.reset([(d0, d1, seed)], first_seat=0)

    steps = 0
    llm_decisions = 0
    format_retries = 0
    invalid_fallbacks = 0
    prompt_tokens = 0
    completion_tokens = 0
    llm_latency_ms = 0
    winner: int | None = None
    error_msg: str | None = None

    while steps < max_steps:
        desc_active = json.loads(rp_pool.describe_public_slot(0, viewer_seat=None))
        if desc_active.get("done"):
            raw_winner = desc_active.get("winner_seat")
            winner = int(raw_winner) if raw_winner is not None else None
            break
        active_seat = int(desc_active["active_seat"])
        if active_seat == llm_seat:
            # 严格只按 llm_seat 单席位投影采集公开观测。
            desc_llm = json.loads(rp_pool.describe_public_slot(0, viewer_seat=llm_seat))
            decision = choose_llm_action(
                provider,
                rp_pool,
                desc_llm,
                catalog,
                llm_seat=llm_seat,
                visibility=visibility,
                suppress_basic_runes=suppress_basic_runes,
                known_opponent_deck=known_opponent_deck if visibility == "open" else None,
                max_format_retries=max_format_retries,
                timeout=timeout,
            )
            action = decision.action
            llm_decisions += 1
            format_retries += decision.format_retries
            invalid_fallbacks += int(decision.used_fallback)
            prompt_tokens += decision.prompt_tokens
            completion_tokens += decision.completion_tokens
            llm_latency_ms += decision.latency_ms
        else:
            action = _choose_rival_action_lockstep(
                rp_pool,
                feat4_pool,
                rival_model,
                device=device,
                use_bf16=use_bf16,
                suppress_basic_runes=suppress_basic_runes,
            )

        if feat4_pool is not None:
            wire_path = _encode_action_to_feat4(feat4_pool, action)
            f4_winners = feat4_pool.step([(0, wire_path)])
            _ = f4_winners
        step_out = rp_pool.step([action])
        err = step_out["errors"][0]
        steps += 1
        if err is not None:
            error_msg = str(err)
            break

    outcome_code = "D"
    if winner is not None:
        outcome_code = "W" if winner == llm_seat else "L"

    return {
        **dict(game_spec),
        "steps": steps,
        "winner_seat": winner,
        "llm_outcome": outcome_code,
        "llm_decisions": llm_decisions,
        "format_retries": format_retries,
        "invalid_fallbacks": invalid_fallbacks,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "llm_latency_ms": llm_latency_ms,
        "error": error_msg,
    }


def build_calibration_export(
    game_results: Sequence[Mapping[str, Any]],
    *,
    benchmark_id: str,
    benchmark_name: str,
    subject: str,
    source: str,
    rivals: Sequence[str],
    preset: str,
    provider_meta: Mapping[str, Any],
    price_input_per_1m: float = 0.0,
    price_output_per_1m: float = 0.0,
) -> dict[str, Any]:
    """将逐局结果聚合为标定报告与可直接写入 `tcg-relo/1` `calibration.json` 的 `pairs` 结构

    Args:
        game_results: 逐局审计结果列表。
        benchmark_id: `tcg-relo/1` 基准标识（如 `llm_tier1_o4_mini`）。
        benchmark_name: 展示名称。
        subject: 受测模型完整版本号与推理配置说明。
        source: 原始回放/结果文件出处路径。
        rivals: 守门员 ID 列表。
        preset: 所用赛程预设名（如 `tier1_48`）。
        provider_meta: 提供方、模型名、推理强度等元数据。
        price_input_per_1m: 每百万输入 token 价格（美元）。
        price_output_per_1m: 每百万输出 token 价格（美元）。

    Returns:
        含 `summary`、`tcg_relo_benchmark`、`pairs_by_stratum` 与 `games` 的完整导出字典。
    """
    pair_buckets: dict[tuple[str, str, int], dict[int, str]] = defaultdict(dict)
    by_rival: dict[str, list[str]] = defaultdict(list)
    by_stratum: dict[str, list[str]] = defaultdict(list)
    by_seat: dict[int, list[str]] = {0: [], 1: []}

    total_decisions = 0
    total_retries = 0
    total_fallbacks = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    error_games = 0

    for row in game_results:
        if row.get("error"):
            error_games += 1
        code = str(row["llm_outcome"])
        rival = str(row["rival"])
        stratum = str(row["stratum"])
        pair_idx = int(row["pair_in_stratum"])
        seat = int(row["llm_seat"])
        pair_buckets[(rival, stratum, pair_idx)][seat] = code
        by_rival[rival].append(code)
        by_stratum[stratum].append(code)
        if seat in by_seat:
            by_seat[seat].append(code)
        total_decisions += int(row.get("llm_decisions", 0))
        total_retries += int(row.get("format_retries", 0))
        total_fallbacks += int(row.get("invalid_fallbacks", 0))
        total_prompt_tokens += int(row.get("prompt_tokens", 0))
        total_completion_tokens += int(row.get("completion_tokens", 0))

    pairs_all: dict[str, list[str]] = {r: [] for r in rivals}
    pairs_by_stratum: dict[str, dict[str, list[str]]] = defaultdict(lambda: {r: [] for r in rivals})
    for (rival, stratum, _pair_idx), seats_map in sorted(pair_buckets.items()):
        if 0 in seats_map and 1 in seats_map:
            pair_code = seats_map[0] + seats_map[1]
            pairs_all.setdefault(rival, []).append(pair_code)
            pairs_by_stratum[stratum].setdefault(rival, []).append(pair_code)

    def _rate_summary(codes: Sequence[str]) -> dict[str, Any]:
        wins = sum(1 for c in codes if c == "W")
        losses = sum(1 for c in codes if c == "L")
        draws = sum(1 for c in codes if c == "D")
        n = len(codes)
        score = wins + 0.5 * draws
        return {
            "games": n,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "winrate": round(score / n, 6) if n else None,
            "wilson95": _wilson_ci95(wins, n) if draws == 0 else None,
        }

    all_codes = [str(r["llm_outcome"]) for r in game_results]
    est_cost = (total_prompt_tokens / 1_000_000.0) * price_input_per_1m + (
        total_completion_tokens / 1_000_000.0
    ) * price_output_per_1m
    pair_counts = [len(pairs_all[r]) for r in rivals]
    min_pairs = min(pair_counts) if pair_counts else 0
    max_pairs = max(pair_counts) if pair_counts else 0

    tcg_relo_benchmark = {
        "id": benchmark_id,
        "name": benchmark_name,
        "subject": subject,
        "source": source,
        "eval_protocol": f"headless/{preset}/paired/pv2_symmetric",
        "rivals": list(rivals),
        "min_pairs": min_pairs,
        "max_pairs": max_pairs,
        "pairs": pairs_all,
    }

    return {
        "schema": LLM_CALIBRATION_SCHEMA,
        "preset": preset,
        "provider": dict(provider_meta),
        "action_rules": LLM_SYMMETRIC_RULES.metadata(),
        "payment_symmetry": {
            "llm_suppress_basic_runes": True,
            "rival_diagnostic_rune_projection": True,
            "prefix_validation": "set_prefix_legality + validate_public_action",
        },
        "summary": {
            "overall": _rate_summary(all_codes),
            "by_rival": {r: _rate_summary(by_rival[r]) for r in rivals},
            "by_stratum": {s: _rate_summary(codes) for s, codes in sorted(by_stratum.items())},
            "seat0": _rate_summary(by_seat[0]),
            "seat1": _rate_summary(by_seat[1]),
            "error_games": error_games,
            "total_llm_decisions": total_decisions,
            "total_format_retries": total_retries,
            "format_retry_rate": round(total_retries / total_decisions, 6) if total_decisions else 0.0,
            "invalid_fallbacks": total_fallbacks,
            "fallback_rate": round(total_fallbacks / total_decisions, 6) if total_decisions else 0.0,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "estimated_cost_usd": round(est_cost, 6),
        },
        "tcg_relo_benchmark": tcg_relo_benchmark,
        "pairs_by_stratum": dict(pairs_by_stratum),
        "games": list(game_results),
    }


def _deck_summary_cards(deck: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sections = (deck.get("deck") or {}).get("sections") or {}
    for sec_name, entries in sorted(sections.items()):
        for item in entries or ():
            rows.append({"section": sec_name, "card_id": item["card_id"], "count": int(item["count"])})
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析无头 LLM 外部标定裁判命令行参数"""
    cli = argparse.ArgumentParser(description="单仓 feat4 Tier 1 推理 LLM 外部棋力自动化标定裁判")
    cli.add_argument("--preset", choices=("tier1_48", "smoke_4"), default="tier1_48", help="预置标定赛程")
    cli.add_argument("--provider", choices=("openai", "mock"), default="openai", help="LLM 提供方类型")
    cli.add_argument("--api-base", default="https://api.openai.com/v1", help="OpenAI-compatible 接口根地址")
    cli.add_argument("--api-key-env", default="OPENAI_API_KEY", help="存放 API Key 的环境变量名")
    cli.add_argument("--model", default="o4-mini", help="受测推理 LLM 模型标识")
    cli.add_argument("--reasoning-effort", default="medium", help="可选推理强度（如 low / medium / high）")
    cli.add_argument("--timeout", type=float, default=DEFAULT_LLM_TIMEOUT, help="单步 LLM HTTP 超时秒数")
    cli.add_argument("--max-format-retries", type=int, default=2, help="单步格式/合法性最大重试次数")
    cli.add_argument("--price-input-per-1m", type=float, default=0.0, help="输入百万 token 美元单价")
    cli.add_argument("--price-output-per-1m", type=float, default=0.0, help="输出百万 token 美元单价")
    cli.add_argument("--rivals", default="v5_50k,m1_star", help="逗号分隔的冻结守门员 ID（与 --rival-weights 对应）")
    cli.add_argument(
        "--rival-weights",
        action="append",
        default=[],
        help="守门员权重映射 `rival_id=path/to/weights.safetensors`（省略某守门员时回退原生 tactical）",
    )
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="36 套开表卡包路径")
    cli.add_argument("--ood-pack", type=Path, help="OOD 闭表卡包路径（缺省同 --pack）")
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB, help="外置卡文向量路径")
    cli.add_argument("--benchmark-id", default="llm_tier1", help="导出至 tcg-relo/1 的 benchmark id")
    cli.add_argument("--benchmark-name", default="Tier 1 推理 LLM 外部标定", help="导出展示名称")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--out-json", type=Path, required=True, help="标定报告与 tcg-relo/1 导出路径")
    return cli.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """运行单仓无头 LLM 标定赛程并输出兼容 `tcg-relo/1` 的标定结果"""
    args = parse_args(argv)
    rivals = [r.strip() for r in args.rivals.split(",") if r.strip()]
    rival_weight_map: dict[str, Path] = {}
    for entry in args.rival_weights:
        if "=" not in entry:
            raise ValueError(f"--rival-weights must be in 'rival_id=path' format, got {entry!r}")
        rid, raw_path = entry.split("=", 1)
        w_path = Path(raw_path)
        validate_action_rules_match(w_path, LLM_SYMMETRIC_RULES)
        rival_weight_map[rid.strip()] = w_path

    tournament_decks = ood_mod._decks(common.DECKS, 36)
    ood_decks = ood_mod._decks(ood_mod._OOD, 94)
    open_pairs = 1 if args.preset == "smoke_4" else 6
    ood_pairs = 1 if args.preset == "smoke_4" else 6
    schedule = build_tier1_48_schedule(
        tournament_decks,
        ood_decks,
        rivals=rivals,
        open_pairs_per_rival=open_pairs,
        closed_ood_pairs_per_rival=ood_pairs,
    )
    seed_audit = common._check_seeds(sorted({int(g["seed"]) for g in schedule}))

    if args.provider == "mock":
        provider: LLMProvider = MockLLMProvider(
            model_name=args.model,
            price_input_per_1m=args.price_input_per_1m,
            price_output_per_1m=args.price_output_per_1m,
        )
    else:
        provider = OpenAICompatibleProvider(
            api_base=args.api_base,
            model=args.model,
            api_key_env=args.api_key_env,
            reasoning_effort=args.reasoning_effort,
            price_input_per_1m=args.price_input_per_1m,
            price_output_per_1m=args.price_output_per_1m,
        )

    catalog = CardRulesCatalog.from_default_manifest()
    device = torch.device(
        "cuda:0" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    use_bf16 = device.type == "cuda"
    ext = bridge(training=False)

    results: list[dict[str, Any]] = []
    for pool_kind in ("tournament", "ood"):
        pool_games = [g for g in schedule if g["deck_pool"] == pool_kind]
        if not pool_games:
            continue
        pack_path = args.pack if pool_kind == "tournament" else (args.ood_pack or args.pack)
        decks_list = tournament_decks if pool_kind == "tournament" else (ood_decks + tournament_decks)
        with tempfile.TemporaryDirectory(prefix=f"llm-arena-{pool_kind}-") as folder:
            for idx, deck in enumerate(decks_list):
                common._write(Path(folder) / f"{idx:03d}.json", deck)
            rp_pool = ext.RiftboundEnvPool(
                str(pack_path),
                folder,
                1,
                enable_privileged=False,
                fold_forced_single=False,
                record_trace=False,
                fold_equivalent_runes=False,
                expose_mulligan=True,
            )
            models: dict[str, V4Model] = {}
            feat4_pools: dict[str, Any] = {}
            if rival_weight_map:
                meta_f4 = ext.Feat4EnvPool(str(pack_path), folder, 1, known_to_viewer=True)
                card_ids = list(meta_f4.card_ids)
                table = load_aligned_card_features(
                    card_ids,
                    args.embeddings,
                    struct_features=meta_f4.card_struct_features(),
                    fallback_emb_dim=1024,
                )
                card_ids_sha = compute_card_ids_sha256(card_ids)
                emb_sha = (
                    table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
                )
                del meta_f4
                for rid, w_path in rival_weight_map.items():
                    cfg = read_v4_config_from_safetensors(w_path)
                    models[rid], _ = arena._load_controller(
                        w_path,
                        table,
                        card_ids=card_ids,
                        card_ids_sha256=card_ids_sha,
                        embedding_sha256=emb_sha,
                        device=device,
                        compat_load=pool_kind == "ood",
                    )
                    f4_kwargs: dict[str, Any] = {
                        "known_to_viewer": pool_kind == "tournament",
                        "enable_privileged": False,
                        "fold_equivalent_runes": False,
                        "skip_forced": False,
                        "payment_version": 0,
                        "use_deck_summary": bool(cfg.use_deck_summary),
                    }
                    if cfg.transition_dim:
                        f4_kwargs["enable_transition"] = True
                    feat4_pools[rid] = ext.Feat4EnvPool(str(pack_path), folder, 1, **f4_kwargs)

            for g in pool_games:
                rid = str(g["rival"])
                opp_deck_idx = int(g["d1_idx"]) if int(g["llm_seat"]) == 0 else int(g["d0_idx"])
                opp_deck_cards = _deck_summary_cards(decks_list[opp_deck_idx]) if g["visibility"] == "open" else None
                row = play_single_llm_game(
                    rp_pool,
                    feat4_pools.get(rid),
                    provider,
                    models.get(rid),
                    catalog,
                    g,
                    device=device,
                    use_bf16=use_bf16,
                    suppress_basic_runes=True,
                    max_format_retries=args.max_format_retries,
                    timeout=args.timeout,
                    known_opponent_deck=opp_deck_cards,
                )
                results.append(row)

    export = build_calibration_export(
        results,
        benchmark_id=args.benchmark_id,
        benchmark_name=args.benchmark_name,
        subject=f"{args.model} (effort={args.reasoning_effort})",
        source=str(args.out_json),
        rivals=rivals,
        preset=args.preset,
        provider_meta={
            "provider": args.provider,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "timeout": args.timeout,
            "max_format_retries": args.max_format_retries,
            "seed_audit": seed_audit,
        },
        price_input_per_1m=args.price_input_per_1m,
        price_output_per_1m=args.price_output_per_1m,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(export, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(export["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
