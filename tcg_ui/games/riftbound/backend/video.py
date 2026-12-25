"""对局回放视频导出：分镜生成、无头浏览器帧捕获与 FFmpeg H.264 编码。

复用真实 React 前端（`frontend` 的 `?video_stage=1` 广播视图）逐帧渲染对局，
保证卡面、状态徽章、装备堆叠、连锁栈、SVG 指向线与胜率曲线与交互式工作台一致。
同时提供命令行入口::

    python -m tcg_ui.games.riftbound.backend.video <match.json> --output <match.mp4>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

from . import labels
from .catalog import CardCatalog
from .config import STATIC_ROOT, WorkbenchConfig, load_config
from .engine.actions import Action, action_text
from .engine.session import EngineSession
from .projection import (
    VIEW_SEAT,
    build_view,
    candidate_label_zh,
)
from .runtime.jobs import CancelToken, JobCancelled
from .statuses import decode_unit_statuses

#: 支持的节奏预设。
VIDEO_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "smart",
        "name": "智能精简（推荐）",
        "description": "折叠纯让过与中间选目标步骤，突出打牌、移动、交锋、连锁与得分",
    },
    {
        "id": "full",
        "name": "完整逐步",
        "description": "保留每一步决策帧（含自动让过与触发顺序），适合精细规则复盘",
    },
    {
        "id": "fast",
        "name": "快速总览",
        "description": "在智能精简基础上加快节奏，适合快速浏览整局走势与关键转折",
    },
)

#: 支持的分辨率预设。
RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1080p": (1920, 1080),
    "720p": (1280, 720),
}

#: 视为纯过场的动作种类（无视觉与状态变化时可在智能模式折叠）。
_BOOKKEEPING_KINDS = frozenset({"Pass", "SkipTriggerFee", "OrderTrigger", "DeclineTrigger"})

#: 多步动作的起始种类（选目标 / 选宿主 / 选编队前常不改变桌面，可与后续步合并文案）。
_MULTI_STEP_STARTERS = frozenset({"Move", "PlaySpell", "ActivateGear", "ActivateAbility", "ActivateLegend"})

#: 多步动作的续接种类。
_MULTI_STEP_FOLLOWUPS = frozenset(
    {
        "SelectSpellTarget",
        "SelectTarget",
        "Target",
        "SelectChainSpell",
        "SelectEquipmentHost",
        "SelectOrderedDestination",
        "SelectTriggerTarget",
        "ChooseDestination",
        "ChooseSpellZone",
        "ChooseTriggerZone",
        "ChooseBattlefield",
        "ChooseMode",
        "set",
        "ordered",
    }
)

#: 重大动作种类（给更充足的视觉停留时间）。
_MAJOR_PLAY_KINDS = frozenset(
    {
        "PlayUnit",
        "PlaySpell",
        "PlayGear",
        "PlayHidden",
        "Hide",
        "HideCard",
        "Move",
        "MoveUnit",
        "ActivateGear",
        "ActivateAbility",
        "ActivateLegend",
        "Equip",
        "AllocateCombatDamage",
        "allocate",
    }
)

#: 纯内部不公开文案的动作（在玩家视角下脱敏）。
_PRIVATE_PREDICT_KINDS = frozenset({"PredictKeep", "PredictRecycle"})

_DEVTOOLS_RE = re.compile(r"DevTools listening on (ws://\S+)")

ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class VideoExportOptions:
    """视频导出参数。

    Attributes:
        preset: 节奏模式（`smart` / `full` / `fast`）。
        perspective: 观看视角（`seat` 单席位暗牌视角）。
        viewer_seat: 画面底部对应的席位（0 或 1）。
        resolution: 分辨率预设（`1080p` / `720p`）。
        speed: 播放倍速（越大越快，范围 0.4–3.0）。
        fps: 目标帧率（范围 15–60）。
        show_sidebar: 是否展示右侧胜率走势、焦点卡与实时战报侧栏。
        include_intro: 是否在开头生成片头卡片。
        include_outro: 是否在结尾生成结算卡片。
    """

    preset: str = "smart"
    perspective: str = "seat"
    viewer_seat: int = 0
    resolution: str = "1080p"
    speed: float = 1.0
    fps: int = 30
    show_sidebar: bool = True
    include_intro: bool = True
    include_outro: bool = True

    @property
    def dimensions(self) -> tuple[int, int]:
        """返回 `(宽, 高)` 像素尺寸。"""
        return RESOLUTIONS.get(self.resolution, RESOLUTIONS["1080p"])

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> VideoExportOptions:
        """从 HTTP 请求体解析并校验视频导出参数。

        Args:
            payload: 请求参数字典。

        Returns:
            规范化后的参数对象。

        Raises:
            ValueError: 参数取值非法。
        """
        raw = payload or {}
        preset = str(raw.get("preset") or "smart")
        if preset not in {item["id"] for item in VIDEO_PRESETS}:
            raise ValueError(f"不支持的节奏模式：{preset}")
        perspective = str(raw.get("perspective") or "seat")
        if perspective != VIEW_SEAT:
            raise ValueError("仅支持授权席位视角")
        viewer_seat = int(raw.get("viewer_seat", 0))
        if viewer_seat not in (0, 1):
            raise ValueError("viewer_seat 只能是 0 或 1")
        resolution = str(raw.get("resolution") or "1080p")
        if resolution not in RESOLUTIONS:
            raise ValueError(f"不支持的分辨率：{resolution}")
        speed = float(raw.get("speed", 1.0))
        if not 0.4 <= speed <= 3.0:
            raise ValueError("播放倍速必须在 0.4 到 3.0 之间")
        fps = int(raw.get("fps", 30))
        if not 15 <= fps <= 60:
            raise ValueError("帧率必须在 15 到 60 之间")
        return cls(
            preset=preset,
            perspective=perspective,
            viewer_seat=viewer_seat,
            resolution=resolution,
            speed=speed,
            fps=fps,
            show_sidebar=bool(raw.get("show_sidebar", True)),
            include_intro=bool(raw.get("include_intro", True)),
            include_outro=bool(raw.get("include_outro", True)),
        )


def video_export_capability(cfg: WorkbenchConfig) -> dict[str, Any]:
    """返回本机视频导出能力检测结果（供 `/api/v1/config` 下发）。

    Args:
        cfg: 工作台配置。

    Returns:
        包含 `ready`、`reason`、`presets` 与 `resolutions` 的字典。
    """
    missing: list[str] = []
    if cfg.browser_path is None or not cfg.browser_path.is_file():
        missing.append("未找到 Chrome / Edge（可用 RIFTBOUND_WORKBENCH_BROWSER 指定）")
    if cfg.ffmpeg_path is None or not cfg.ffmpeg_path.is_file():
        missing.append("未找到 FFmpeg（可用 RIFTBOUND_WORKBENCH_FFMPEG 指定）")
    return {
        "ready": not missing,
        "reason": "；".join(missing),
        "presets": list(VIDEO_PRESETS),
        "resolutions": [{"id": key, "width": size[0], "height": size[1]} for key, size in RESOLUTIONS.items()],
    }


# ---------------------------------------------------------------------- 分镜编译


def _card_sig(card: dict[str, Any]) -> tuple[Any, ...]:
    """抽取单卡的可见状态签名（用于检测桌面是否发生视觉变化）。"""
    if card.get("back"):
        return ("back", card.get("handle"), card.get("controller"))
    statuses = card.get("statuses") or {}
    return (
        card.get("handle"),
        card.get("card_id"),
        card.get("controller"),
        card.get("zone_id"),
        bool(card.get("exhausted")),
        int(card.get("damage") or 0),
        int(card.get("might") or 0),
        bool(card.get("facedown")),
        tuple(card.get("attached_to") or ()),
        bool(statuses.get("stunned")),
        int(statuses.get("buff") or 0),
        bool(statuses.get("empowered")),
        bool(statuses.get("attacking")),
        bool(statuses.get("in_combat")),
    )


def _visual_signature(view: dict[str, Any]) -> dict[str, Any]:
    """计算一帧的视觉状态摘要，用来判断两步之间发生了哪些界面变化。"""
    seats_sig = []
    for seat in view.get("seats") or []:
        hand = seat.get("hand") or {}
        hand_cards = tuple(c.get("card_id") or ("back", c.get("handle")) for c in hand.get("cards") or [])
        runes = seat.get("runes") or {}
        seats_sig.append(
            (
                int(hand.get("count") or 0),
                hand_cards,
                int(seat.get("deck_count") or 0),
                len(seat.get("discard") or ()),
                len(seat.get("banish") or ()),
                int(runes.get("energy") or 0),
                int(runes.get("ready") or 0),
                int(runes.get("total") or 0),
                tuple(sorted((runes.get("power") or {}).items())),
                tuple(_card_sig(c) for c in seat.get("base") or ()),
                tuple(_card_sig(c) for c in seat.get("legend") or ()),
                tuple(_card_sig(c) for c in seat.get("champion") or ()),
            )
        )
    bfs_sig = tuple(
        (
            bf.get("zone_id"),
            bf.get("controller"),
            tuple(bf.get("scored") or ()),
            tuple(_card_sig(c) for c in bf.get("units") or ()),
            tuple(_card_sig(c) for c in bf.get("hidden") or ()),
        )
        for bf in view.get("battlefields") or ()
    )
    chain_sig = tuple(
        (
            item.get("id"),
            (item.get("card") or {}).get("card_id"),
            item.get("controller"),
            tuple((t or {}).get("handle") for t in item.get("targets") or ()),
        )
        for item in view.get("chain") or ()
    )
    showdown = view.get("showdown")
    showdown_sig = (showdown.get("zone_id"), showdown.get("attacker")) if isinstance(showdown, dict) else None
    return {
        "scores": tuple(view.get("scores") or ()),
        "turn": int(view.get("turn") or 0),
        "phase": view.get("phase"),
        "done": bool(view.get("done")),
        "board": (bfs_sig, tuple(s[9] for s in seats_sig)),
        "hands": tuple((s[0], s[1]) for s in seats_sig),
        "runes": tuple((s[5], s[6], s[7], s[8]) for s in seats_sig),
        "chain": chain_sig,
        "showdown": showdown_sig,
        "seats": tuple(seats_sig),
    }


def _collect_board_cards(view: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """收集帧内所有带整数 handle 的场上实体（基地、战场单位、盖伏、传奇/英雄、符文）。"""
    found: dict[int, dict[str, Any]] = {}
    for seat in view.get("seats") or []:
        for bucket in ("base", "legend", "champion"):
            for card in seat.get(bucket) or []:
                handle = card.get("handle")
                if isinstance(handle, int):
                    found[handle] = card
        for card in (seat.get("runes") or {}).get("cards") or []:
            handle = card.get("handle")
            if isinstance(handle, int):
                found[handle] = card
    for bf in view.get("battlefields") or []:
        for bucket in ("units", "hidden"):
            for card in bf.get(bucket) or []:
                handle = card.get("handle")
                if isinstance(handle, int):
                    found[handle] = card
    return found


def _build_broadcast_view(
    session: EngineSession,
    *,
    viewer_seat: int,
    perspective: str,
    catalog: CardCatalog,
    card_ids: list[str],
    seat_metas: list[dict[str, Any]],
    match_id: str,
    mode: str,
    step: int,
    log_rows: list[dict[str, Any]],
    winrate_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """按单一观看席位生成广播视图"""
    desc_viewer = session.describe(viewer_seat=viewer_seat)
    units = [card for card in desc_viewer.get("board") or [] if not card.get("hidden_back")]
    statuses: dict[int, dict[str, Any]] = {}
    if units:
        public = session.observe_public()
        features = public["entity_num_feat"]
        on_board = (features[..., 3] > 0) | (features[..., 10] > 0)
        statuses = decode_unit_statuses(
            {"board": units},
            dict(public, entity_mask=public["entity_mask"] & on_board),
            card_ids,
        )
    meta = {
        "match_id": match_id,
        "mode": mode,
        "revision": step,
        "coach_agent": "",
        "xray_enabled": False,
        "step": step,
        "seats": seat_metas,
        "log": log_rows,
        "event_times": {},
        "winrate": winrate_rows,
        "xray": None,
        "priority_mode": "full",
        "can": {"undo": False, "ai_step": False, "takeover": False, "fork": False},
        "thinking": None,
    }
    if perspective != VIEW_SEAT:
        raise ValueError("仅允许席位投影")
    view = build_view(
        desc_viewer,
        viewer_seat=viewer_seat,
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta=meta,
        ballot_meta=None,
        statuses=statuses,
    )
    view["ballot"] = None
    view["thinking"] = None

    return view


def _extract_action_details(
    action: Action,
    desc_before: dict[str, Any],
    catalog: CardCatalog,
    viewer_seat: int,
    perspective: str,
    seat_names: tuple[str, str],
) -> dict[str, Any]:
    """从行动前的引擎描述抽取规范动作语义、中文文案、主体/目标句柄与焦点卡。"""
    acting = int(desc_before.get("active_seat") or 0)
    if acting != viewer_seat:
        # 对手选票上的目标、手牌、盖伏牌与分配顺序均不属于本席。视觉效果由场面差分产生。
        return {
            "actor_seat": acting,
            "action_kind": "OpponentAction",
            "text": f"{seat_names[acting]}完成行动",
            "subject_handle": None,
            "subject_card_id": None,
            "subject_name": "",
            "target_handle": None,
            "target_card_id": None,
            "target_name": "",
            "dest_zone_id": None,
            "dest_zone_zh": "",
            "selected_handles": [],
            "spotlight_card_id": None,
        }
    cands = desc_before.get("candidates") or []
    prompt = desc_before.get("prompt_context") or {}
    prompt_source = prompt.get("source") if isinstance(prompt.get("source"), dict) else {}
    window = str(desc_before.get("window") or "")

    action_kind = action[0]
    subject_handle: int | None = None
    subject_card_id: str | None = None
    subject_name = ""
    target_handle: int | None = None
    target_card_id: str | None = None
    target_name = ""
    dest_zone_id: int | None = None
    dest_zone_zh = ""
    selected_handles: list[int] = []
    selected_card_ids: list[str] = []

    if action[0] == "option":
        cand = next((c for c in cands if c.get("idx") == action[1]), {})
        action_kind = str(cand.get("action_kind") or "option")
        subj = cand.get("subject")
        if isinstance(subj, dict):
            if isinstance(subj.get("handle"), int):
                subject_handle = int(subj["handle"])
            if subj.get("card_id"):
                subject_card_id = str(subj["card_id"])
            subject_name = catalog.name(subject_card_id, str(subj.get("name") or ""))
        tgt = cand.get("target")
        if isinstance(tgt, dict):
            if isinstance(tgt.get("handle"), int):
                target_handle = int(tgt["handle"])
            if tgt.get("card_id"):
                target_card_id = str(tgt["card_id"])
            target_name = catalog.name(target_card_id, str(tgt.get("name") or ""))
        dest = cand.get("destination")
        if isinstance(dest, dict):
            if dest.get("zone_id") is not None:
                dest_zone_id = int(dest["zone_id"])
            if dest.get("zone"):
                dest_zone_zh = labels.zone_zh(str(dest["zone"]), viewer_seat)
    elif action[0] in ("set", "ordered"):
        for idx in action[1]:
            cand = next((c for c in cands if c.get("idx") == idx), {})
            ref = cand.get("subject") or cand.get("target")
            if isinstance(ref, dict):
                if isinstance(ref.get("handle"), int):
                    selected_handles.append(int(ref["handle"]))
                if ref.get("card_id"):
                    selected_card_ids.append(str(ref["card_id"]))
    elif action[0] == "allocate":
        action_kind = "AllocateCombatDamage"
        for idx, amount in action[1]:
            if int(amount) <= 0:
                continue
            cand = next((c for c in cands if c.get("idx") == idx), {})
            ref = cand.get("subject") or cand.get("target")
            if isinstance(ref, dict):
                if isinstance(ref.get("handle"), int):
                    selected_handles.append(int(ref["handle"]))
                if ref.get("card_id"):
                    selected_card_ids.append(str(ref["card_id"]))

    # 将战场英文区域名替换为卡表中的官方中文战场名。
    bf_name_by_zone: dict[int, str] = {}
    bf_en_to_zh: list[tuple[str, str]] = []
    for bf in desc_before.get("battlefields") or []:
        zh = catalog.name(bf.get("card_id"), str(bf.get("name") or ""))
        if bf.get("zone_id") is not None and zh:
            bf_name_by_zone[int(bf["zone_id"])] = zh
        raw_name = str(bf.get("name") or "")
        if raw_name and zh and raw_name != zh:
            bf_en_to_zh.append((raw_name, zh))
    if dest_zone_id is not None and dest_zone_id in bf_name_by_zone:
        dest_zone_zh = bf_name_by_zone[dest_zone_id]

    if window.startswith("Mulligan"):
        action_kind = "Mulligan"

    prompt_card_id = prompt.get("card_id") or prompt_source.get("card_id")
    prompt_name = catalog.name(prompt_card_id, str(prompt.get("name") or prompt_source.get("name") or ""))
    full_text = action_text(
        action,
        cands,
        lambda cand: candidate_label_zh(cand, catalog.name, viewer_seat, prompt_source_name=prompt_name),
    )
    for en_name, zh_name in bf_en_to_zh:
        full_text = full_text.replace(en_name, zh_name)
    full_text = full_text.removeprefix("多选: ")
    if action_kind == "Mulligan":
        if selected_card_ids:
            names = "、".join(catalog.name(cid) for cid in selected_card_ids)
            full_text = f"起手调度 · 换掉 {names}"
        else:
            full_text = "起手调度 · 保留全部起手"

    spotlight_card_id = subject_card_id or (str(prompt_card_id) if prompt_card_id else None) or target_card_id
    if not spotlight_card_id and selected_card_ids:
        spotlight_card_id = selected_card_ids[0]
    return {
        "actor_seat": acting,
        "action_kind": action_kind,
        "text": full_text,
        "subject_handle": subject_handle,
        "subject_card_id": subject_card_id,
        "subject_name": subject_name,
        "target_handle": target_handle,
        "target_card_id": target_card_id,
        "target_name": target_name,
        "dest_zone_id": dest_zone_id,
        "dest_zone_zh": dest_zone_zh,
        "selected_handles": selected_handles,
        "spotlight_card_id": spotlight_card_id,
    }


def _collect_image_urls(storyboard_frames: list[dict[str, Any]], catalog: CardCatalog) -> list[str]:
    """收集整个分镜用到的所有不重复卡图 URL（便于预加载）。"""
    card_ids: set[str] = set()
    for frame in storyboard_frames:
        spotlight = frame.get("spotlight_card_id")
        if spotlight:
            card_ids.add(str(spotlight))
        view = frame.get("view") or {}
        for seat in view.get("seats") or []:
            for bucket in ("legend", "champion", "base", "discard", "banish"):
                for card in seat.get(bucket) or []:
                    if card.get("card_id"):
                        card_ids.add(str(card["card_id"]))
            for card in (seat.get("runes") or {}).get("cards") or []:
                if card.get("card_id"):
                    card_ids.add(str(card["card_id"]))
            hand = seat.get("hand") or {}
            for bucket in ("cards", "revealed_cards"):
                for card in hand.get(bucket) or []:
                    if card.get("card_id"):
                        card_ids.add(str(card["card_id"]))
        for bf in view.get("battlefields") or []:
            if (bf.get("card") or {}).get("card_id"):
                card_ids.add(str(bf["card"]["card_id"]))
            for bucket in ("units", "hidden"):
                for card in bf.get(bucket) or []:
                    if card.get("card_id"):
                        card_ids.add(str(card["card_id"]))
        for item in view.get("chain") or []:
            if (item.get("card") or {}).get("card_id"):
                card_ids.add(str(item["card"]["card_id"]))

    urls: list[str] = []
    seen: set[str] = set()
    for cid in sorted(card_ids):
        info = catalog.get(cid)
        if not info:
            continue
        url = str(info.get("image_url") or info.get("fallback_image_url") or "")
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _frame_duration_ms(
    *,
    action_kind: str,
    score_changed: bool,
    turn_changed: bool,
    chain_resolved: bool,
    showdown_changed: bool,
    done: bool,
    options: VideoExportOptions,
) -> int:
    """按动作语义与事件重要性计算该帧停留时长（毫秒）。"""
    if (
        options.preset == "full"
        and action_kind in _BOOKKEEPING_KINDS
        and not (score_changed or chain_resolved or showdown_changed or turn_changed or done)
    ):
        base = 420
    elif action_kind == "Mulligan":
        base = 1650
    elif action_kind in _MAJOR_PLAY_KINDS:
        base = 1450
    elif chain_resolved or showdown_changed:
        base = 1080
    elif action_kind == "EndTurn" or turn_changed:
        base = 920
    else:
        base = 860

    if score_changed:
        base += 780
    elif done:
        base += 650

    preset_factor = 0.68 if options.preset == "fast" else 1.0
    duration = round((base * preset_factor) / options.speed)
    return max(260, min(5000, duration))


def _build_frame_arrows(
    view: dict[str, Any],
    *,
    action_kind: str,
    subject_handle: int | None,
    target_handle: int | None,
    dest_zone_id: int | None,
    selected_handles: list[int],
    prev_cards: dict[int, dict[str, Any]],
    curr_cards: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """为当前帧自动生成 SVG 指向箭头（连锁目标、移动轨迹、法术/装备指向）。"""
    arrows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def add_arrow(src: dict[str, Any], dst: dict[str, Any], tone: str, order: int | None = None) -> None:
        key = (tuple(sorted(src.items())), tuple(sorted(dst.items())), tone)
        if key in seen:
            return
        seen.add(key)
        entry: dict[str, Any] = {"from": src, "to": dst, "tone": tone}
        if order is not None:
            entry["order"] = order
        arrows.append(entry)

    # 1. 连锁栈中的所有有效指向（含实体目标与反制法术指向的连锁目标，带序号）。
    for item in view.get("chain") or []:
        cid = item.get("id")
        if cid is None:
            continue
        tone = "spell" if item.get("kind") == "spell" else "attack"
        for idx, target in enumerate(item.get("targets") or []):
            if isinstance(target, dict) and isinstance(target.get("handle"), int):
                add_arrow({"chainId": cid}, {"handle": int(target["handle"])}, tone, idx + 1)
        for target_cid in item.get("target_chain_ids") or []:
            if target_cid is not None and target_cid != cid:
                add_arrow({"chainId": cid}, {"chainId": target_cid}, "attack")

    # 2. 单位从原区域移动到新区域：画从旧区域到该单位的绿色移动轨迹。
    for handle in selected_handles or ([subject_handle] if subject_handle is not None else []):
        if handle is None:
            continue
        before = prev_cards.get(handle)
        after = curr_cards.get(handle)
        if before and after and before.get("zone_id") != after.get("zone_id") and before.get("zone_id") is not None:
            add_arrow({"zoneId": int(before["zone_id"])}, {"handle": handle}, "drag")

    # 3. 直接指向目标（主体与目标都仍在牌桌上时，排除单纯进场出牌）。
    if subject_handle is not None and target_handle is not None and subject_handle != target_handle:
        if subject_handle in curr_cards and target_handle in curr_cards:
            add_arrow({"handle": subject_handle}, {"handle": target_handle}, "spell")
    elif (
        action_kind in ("Move", "MoveUnit", "SelectOrderedDestination")
        and subject_handle is not None
        and dest_zone_id is not None
        and subject_handle in curr_cards
        and int(curr_cards[subject_handle].get("zone_id") or -1) != dest_zone_id
    ):
        add_arrow({"handle": subject_handle}, {"zoneId": dest_zone_id}, "drag")

    return arrows


def build_video_storyboard(
    *,
    session_factory: Callable[[], EngineSession],
    history: list[Action],
    catalog: CardCatalog,
    card_ids: list[str],
    seat_metas: list[dict[str, Any]],
    match_id: str,
    mode: str,
    deck_names: tuple[str, str],
    first_seat: int,
    log_rows: list[dict[str, Any]],
    winrate_rows: list[dict[str, Any]],
    options: VideoExportOptions,
) -> dict[str, Any]:
    """重放完整对局并编译出视频分镜数据。

    Args:
        session_factory: 创建干净初始 `EngineSession` 的工厂函数。
        history: 规范动作历史。
        catalog: 卡表。
        card_ids: 引擎卡牌 ID 顺序表（用于解码单位状态）。
        seat_metas: 两席位展示元数据（与 `MatchService._seat_meta` 同形）。
        match_id: 对局号。
        mode: 对局模式。
        deck_names: 两席卡组展示名。
        first_seat: 先手席位。
        log_rows: 对局原始动作日志（可选，用于补充 AI 思考耗时）。
        winrate_rows: 对局胜率曲线点（可选）。
        options: 视频导出配置。

    Returns:
        包含 `meta`、`preload_urls`、`total_duration_ms` 与 `frames` 的完整分镜字典。
    """
    session = session_factory()
    total_steps = len(history)
    viewer_seat = options.viewer_seat
    seat_names = (
        str(seat_metas[0].get("name") or "席 0"),
        str(seat_metas[1].get("name") or "席 1"),
    )
    elapsed_by_step: dict[int, int] = {}
    for row in log_rows:
        step_no = row.get("step")
        ms = row.get("elapsed_ms")
        if isinstance(step_no, int) and isinstance(ms, int):
            elapsed_by_step[step_no] = ms

    sanitized_winrate: list[dict[str, Any]] = []
    for point in winrate_rows:
        clean = {k: v for k, v in point.items() if not k.startswith("_")}
        if point.get("seat") != viewer_seat:
            continue
        sanitized_winrate.append(clean)

    # 步 0：开局画面
    view0 = _build_broadcast_view(
        session,
        viewer_seat=viewer_seat,
        perspective=options.perspective,
        catalog=catalog,
        card_ids=card_ids,
        seat_metas=seat_metas,
        match_id=match_id,
        mode=mode,
        step=0,
        log_rows=[],
        winrate_rows=[],
    )
    prev_sig = _visual_signature(view0)
    prev_cards = _collect_board_cards(view0)
    prev_chain_top = None

    raw_frames: list[dict[str, Any]] = []
    feed: list[dict[str, Any]] = []
    pending_intent: dict[str, Any] | None = None
    last_spotlight: str | None = (
        (view0["seats"][viewer_seat].get("legend") or [{}])[0].get("card_id") if view0.get("seats") else None
    )

    if options.include_intro:
        intro_ms = max(1400, round(2600 / options.speed))
        raw_frames.append(
            {
                "kind": "intro",
                "duration_ms": intro_ms,
                "step": 0,
                "total_steps": total_steps,
                "turn": int(view0.get("turn") or 0),
                "turn_banner": "",
                "score_delta": [0, 0],
                "actor_seat": None,
                "actor_name": "",
                "action_kind": "Intro",
                "action_text": "对局即将开始",
                "elapsed_ms": None,
                "spotlight_card_id": last_spotlight,
                "highlight_handles": [],
                "target_handles": [],
                "target_zone_ids": [],
                "arrows": [],
                "view": view0,
                "feed": [],
                "winrate": [],
                "show_sidebar": options.show_sidebar,
                "perspective": options.perspective,
            }
        )

    for step_idx, action in enumerate(history, start=1):
        desc_before = session.describe(viewer_seat=viewer_seat)
        details = _extract_action_details(action, desc_before, catalog, viewer_seat, options.perspective, seat_names)
        session.apply(action)
        curr_winrate = [p for p in sanitized_winrate if int(p.get("step", 0)) < step_idx]
        view = _build_broadcast_view(
            session,
            viewer_seat=viewer_seat,
            perspective=options.perspective,
            catalog=catalog,
            card_ids=card_ids,
            seat_metas=seat_metas,
            match_id=match_id,
            mode=mode,
            step=step_idx,
            log_rows=[],
            winrate_rows=curr_winrate,
        )
        curr_sig = _visual_signature(view)
        curr_cards = _collect_board_cards(view)

        prev_scores = list(prev_sig["scores"]) if len(prev_sig["scores"]) == 2 else [0, 0]
        curr_scores = list(curr_sig["scores"]) if len(curr_sig["scores"]) == 2 else [0, 0]
        score_delta = [curr_scores[0] - prev_scores[0], curr_scores[1] - prev_scores[1]]
        score_changed = score_delta != [0, 0]
        turn_changed = curr_sig["turn"] != prev_sig["turn"] and curr_sig["turn"] > 0
        board_changed = curr_sig["board"] != prev_sig["board"]
        hand_changed = curr_sig["hands"] != prev_sig["hands"]
        chain_changed = curr_sig["chain"] != prev_sig["chain"]
        chain_resolved = len(curr_sig["chain"]) < len(prev_sig["chain"])
        showdown_changed = curr_sig["showdown"] != prev_sig["showdown"]
        done = bool(curr_sig["done"])
        any_visual_change = curr_sig["seats"] != prev_sig["seats"] or board_changed or chain_changed or showdown_changed

        action_kind = details["action_kind"]
        action_label = details["text"]
        actor_seat = int(details["actor_seat"])
        spotlight = details["spotlight_card_id"] or last_spotlight
        subject_handle = details["subject_handle"]
        target_handle = details["target_handle"]
        dest_zone_id = details["dest_zone_id"]
        selected_handles = list(details["selected_handles"])

        # 智能模式折叠无视觉变化的纯过场步与多步动作中间提示。
        if options.preset in ("smart", "fast"):
            is_noop_bookkeeping = (
                action_kind in _BOOKKEEPING_KINDS
                and not (score_changed or turn_changed or board_changed or chain_changed or showdown_changed or done)
                and not hand_changed
            )
            if is_noop_bookkeeping:
                prev_sig = curr_sig
                prev_cards = curr_cards
                prev_chain_top = view["chain"][-1]["card"].get("name") if view.get("chain") else None
                continue

            is_pending_start = action_kind in _MULTI_STEP_STARTERS and not (
                board_changed or chain_changed or score_changed or done
            )
            if is_pending_start:
                pending_intent = {
                    "actor_seat": actor_seat,
                    "action_kind": action_kind,
                    "text": action_label,
                    "spotlight_card_id": details["spotlight_card_id"],
                    "subject_handle": subject_handle,
                    "dest_zone_id": dest_zone_id,
                    "dest_zone_zh": details["dest_zone_zh"],
                    "targets": [],
                }
                prev_sig = curr_sig
                prev_cards = curr_cards
                continue

            if (
                pending_intent is not None
                and pending_intent["actor_seat"] == actor_seat
                and action_kind in _MULTI_STEP_FOLLOWUPS
            ):
                if action_kind in (
                    "SelectOrderedDestination",
                    "ChooseDestination",
                    "ChooseSpellZone",
                    "ChooseTriggerZone",
                    "ChooseBattlefield",
                ):
                    if details["dest_zone_zh"]:
                        pending_intent["dest_zone_zh"] = details["dest_zone_zh"]
                        pending_intent["dest_zone_id"] = details["dest_zone_id"]
                elif details["target_name"]:
                    pending_intent["targets"].append(details["target_name"])
                elif details["subject_name"]:
                    pending_intent["targets"].append(details["subject_name"])
                if not (board_changed or chain_changed or score_changed or done):
                    prev_sig = curr_sig
                    prev_cards = curr_cards
                    continue
                # 多步动作落地：合成易读的完整中文描述。
                if pending_intent["action_kind"] == "Move" and pending_intent["dest_zone_zh"]:
                    action_label = f"{action_label} → {pending_intent['dest_zone_zh']}"
                    dest_zone_id = dest_zone_id or pending_intent["dest_zone_id"]
                elif pending_intent["targets"]:
                    target_str = "、".join(pending_intent["targets"])
                    suffix = f" → {pending_intent['dest_zone_zh']}" if pending_intent["dest_zone_zh"] else ""
                    action_label = f"{pending_intent['text']} → {target_str}{suffix}"
                else:
                    action_label = f"{pending_intent['text']} · {action_label}"
                action_kind = pending_intent["action_kind"]
                spotlight = pending_intent["spotlight_card_id"] or spotlight
                if subject_handle is None:
                    subject_handle = pending_intent["subject_handle"]
                pending_intent = None
            else:
                pending_intent = None

        # 为「让过 / 结束回合触发结算或得分」补充直观解说文案。
        score_text = f"（{curr_scores[viewer_seat]} : {curr_scores[1 - viewer_seat]}）"
        if action_kind == "Pass":
            if score_changed:
                scorer = 0 if score_delta[0] > 0 else 1
                action_label = f"战场结算 · {seat_names[scorer]}得分{score_text}"
            elif chain_resolved and prev_chain_top:
                action_label = f"连锁结算 · 「{prev_chain_top}」生效"
            elif showdown_changed:
                action_label = "交锋结算完成"
        elif action_kind == "EndTurn" and score_changed:
            scorer = 0 if score_delta[0] > 0 else 1
            action_label = f"结束回合 · {seat_names[scorer]}坚守得分{score_text}"

        if spotlight:
            last_spotlight = spotlight

        # 检测新登场或移动的实体句柄，用于牌面高亮。
        highlight_handles: list[int] = []
        for handle, card in curr_cards.items():
            before = prev_cards.get(handle)
            if before is None or before.get("zone_id") != card.get("zone_id"):
                highlight_handles.append(handle)
        if subject_handle is not None and subject_handle in curr_cards and subject_handle not in highlight_handles:
            highlight_handles.append(subject_handle)
        for handle in selected_handles:
            if handle in curr_cards and handle not in highlight_handles:
                highlight_handles.append(handle)

        target_handles: list[int] = []
        if target_handle is not None and target_handle in curr_cards:
            target_handles.append(target_handle)
        for item in view.get("chain") or []:
            for target in item.get("targets") or []:
                if isinstance(target, dict) and isinstance(target.get("handle"), int):
                    th = int(target["handle"])
                    if th in curr_cards and th not in target_handles:
                        target_handles.append(th)

        target_zone_ids: list[int] = []
        if dest_zone_id is not None and any_visual_change:
            target_zone_ids.append(dest_zone_id)

        arrows = _build_frame_arrows(
            view,
            action_kind=action_kind,
            subject_handle=subject_handle,
            target_handle=target_handle,
            dest_zone_id=dest_zone_id,
            selected_handles=selected_handles,
            prev_cards=prev_cards,
            curr_cards=curr_cards,
        )

        turn_banner = ""
        if turn_changed and not done:
            turn_owner = int(view.get("active_seat") or 0)
            turn_banner = f"第 {curr_sig['turn']} 回合 · {seat_names[turn_owner]}回合"

        feed_entry = {
            "step": step_idx,
            "turn": int(desc_before.get("turn") or 0),
            "seat": actor_seat,
            "actor": seat_names[actor_seat],
            "text": action_label,
            "score_changed": score_changed,
        }
        feed.append(feed_entry)

        duration_ms = _frame_duration_ms(
            action_kind=action_kind,
            score_changed=score_changed,
            turn_changed=turn_changed,
            chain_resolved=chain_resolved,
            showdown_changed=showdown_changed,
            done=done,
            options=options,
        )
        raw_frames.append(
            {
                "kind": "step",
                "duration_ms": duration_ms,
                "step": step_idx,
                "total_steps": total_steps,
                "turn": int(view.get("turn") or 0),
                "turn_banner": turn_banner,
                "score_delta": score_delta,
                "actor_seat": actor_seat,
                "actor_name": seat_names[actor_seat],
                "action_kind": action_kind,
                "action_text": action_label,
                "elapsed_ms": elapsed_by_step.get(step_idx),
                "spotlight_card_id": spotlight,
                "highlight_handles": highlight_handles[:8],
                "target_handles": target_handles[:8],
                "target_zone_ids": target_zone_ids,
                "arrows": arrows,
                "view": view,
                "feed": list(feed[-10:]),
                "winrate": curr_winrate,
                "show_sidebar": options.show_sidebar,
                "perspective": options.perspective,
            }
        )
        prev_sig = curr_sig
        prev_cards = curr_cards
        prev_chain_top = view["chain"][-1]["card"].get("name") if view.get("chain") else None

    # 结尾结算帧
    final_view = raw_frames[-1]["view"] if raw_frames else view0
    if options.include_outro:
        outro_ms = max(2200, round(3800 / options.speed))
        winner = final_view.get("winner_seat")
        final_scores = final_view.get("scores") or [0, 0]
        if winner is None:
            result_text = f"对局回放结束（{final_scores[viewer_seat]} : {final_scores[1 - viewer_seat]}）"
        else:
            result_text = (
                f"{seat_names[int(winner)]} 获胜（{final_scores[viewer_seat]} : {final_scores[1 - viewer_seat]}）"
            )
        raw_frames.append(
            {
                "kind": "outro",
                "duration_ms": outro_ms,
                "step": total_steps,
                "total_steps": total_steps,
                "turn": int(final_view.get("turn") or 0),
                "turn_banner": "",
                "score_delta": [0, 0],
                "actor_seat": winner,
                "actor_name": seat_names[int(winner)] if winner in (0, 1) else "",
                "action_kind": "Outro",
                "action_text": result_text,
                "elapsed_ms": None,
                "spotlight_card_id": last_spotlight,
                "highlight_handles": [],
                "target_handles": [],
                "target_zone_ids": [],
                "arrows": [],
                "view": final_view,
                "feed": list(feed[-10:]),
                "winrate": sanitized_winrate,
                "show_sidebar": options.show_sidebar,
                "perspective": options.perspective,
            }
        )

    total_frames = len(raw_frames)
    for idx, frame in enumerate(raw_frames):
        frame["index"] = idx
        frame["total_frames"] = total_frames

    total_duration_ms = sum(int(frame["duration_ms"]) for frame in raw_frames)
    width, height = options.dimensions
    return {
        "meta": {
            "match_id": match_id,
            "mode": mode,
            "first_seat": first_seat,
            "deck_names": list(deck_names),
            "seat_names": list(seat_names),
            "total_steps": total_steps,
            "total_turns": int(final_view.get("turn") or 0),
            "final_scores": list(final_view.get("scores") or [0, 0]),
            "winner_seat": final_view.get("winner_seat"),
            "viewer_seat": viewer_seat,
            "perspective": options.perspective,
            "preset": options.preset,
            "width": width,
            "height": height,
            "fps": options.fps,
            "speed": options.speed,
        },
        "preload_urls": _collect_image_urls(raw_frames, catalog),
        "total_duration_ms": total_duration_ms,
        "frames": raw_frames,
    }


# ---------------------------------------------------------------------- 轻量纯标准库 CDP 客户端


class _WsClient:
    """面向本机 Chrome DevTools Protocol 的最小 RFC 6455 WebSocket 客户端。"""

    def __init__(self, ws_url: str, timeout: float = 30.0) -> None:
        """建立到 `ws://127.0.0.1:<port>/...` 的 WebSocket 连接。"""
        parsed = urlsplit(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._buf = bytearray()

        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(handshake.encode("ascii"))
        header = self._read_until(b"\r\n\r\n")
        status_line = header.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        if " 101 " not in status_line:
            self.close()
            raise RuntimeError(f"CDP WebSocket 握手失败：{status_line}")
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected.encode("ascii") not in header:
            self.close()
            raise RuntimeError("CDP WebSocket 握手摘要校验失败")

    def _read_exact(self, n: int) -> bytes:
        """从缓冲区读取精确 `n` 字节。"""
        while len(self._buf) < n:
            chunk = self._sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("CDP WebSocket 连接已断开")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _read_until(self, marker: bytes) -> bytes:
        """持续读取直到出现分隔符。"""
        while True:
            pos = self._buf.find(marker)
            if pos >= 0:
                end = pos + len(marker)
                out = bytes(self._buf[:end])
                del self._buf[:end]
                return out
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket 握手期间连接断开")
            self._buf.extend(chunk)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        """按客户端掩码规范发送单帧。"""
        header = bytearray([0x80 | (opcode & 0x0F)])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask = secrets.token_bytes(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        """发送 UTF-8 文本消息。"""
        self._send_frame(0x1, text.encode("utf-8"))

    def recv_text(self) -> str:
        """接收一条完整的文本消息（自动重组分片并响应 Ping）。"""
        chunks: list[bytes] = []
        while True:
            head = self._read_exact(2)
            fin = bool(head[0] & 0x80)
            opcode = head[0] & 0x0F
            masked = bool(head[1] & 0x80)
            length = head[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else b""
            payload = self._read_exact(length) if length else b""
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x9:  # Ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode == 0x8:  # Close
                raise ConnectionError("CDP WebSocket 被浏览器关闭")
            chunks.append(payload)
            if fin:
                return b"".join(chunks).decode("utf-8")

    def close(self) -> None:
        """关闭底层套接字。"""
        try:
            self._sock.close()
        except OSError:
            pass


class _CdpSession:
    """无头浏览器进程与单标签页 CDP 会话管理器。"""

    def __init__(self, browser_path: Path, width: int, height: int, cache_dir: Path) -> None:
        """配置无头浏览器会话参数。"""
        self._browser_path = browser_path
        self._width = width
        self._height = height
        self._cache_dir = cache_dir
        self._proc: subprocess.Popen[bytes] | None = None
        self._ws: _WsClient | None = None
        self._seq = 0
        self._temp_profile: Path | None = None

    def __enter__(self) -> Self:
        """启动无头浏览器并附着到新建标签页。"""
        self._temp_profile = Path(tempfile.mkdtemp(prefix="rb-video-chrome-"))
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        args = [
            str(self._browser_path),
            "--headless=new",
            "--disable-gpu-sandbox",
            "--hide-scrollbars",
            "--mute-audio",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-sync",
            "--disable-extensions",
            "--remote-debugging-port=0",
            f"--user-data-dir={self._temp_profile}",
            f"--disk-cache-dir={self._cache_dir}",
            f"--window-size={self._width},{self._height}",
            "about:blank",
        ]
        self._proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        debug_port = self._wait_for_debug_port(timeout=20.0)
        target_ws = self._open_tab(debug_port)
        self._ws = _WsClient(target_ws, timeout=60.0)
        self.call("Page.enable")
        self.call("Runtime.enable")
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": self._width,
                "height": self._height,
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )
        return self

    def _wait_for_debug_port(self, timeout: float) -> int:
        """从浏览器 stderr 解析随机分配的 DevTools 调试端口。"""
        assert self._proc is not None and self._proc.stderr is not None
        port_holder: list[int] = []
        stderr_lines: list[str] = []

        def reader() -> None:
            assert self._proc is not None and self._proc.stderr is not None
            for raw_line in self._proc.stderr:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    stderr_lines.append(line)
                match = _DEVTOOLS_RE.search(line)
                if match and not port_holder:
                    parsed = urlsplit(match.group(1))
                    if parsed.port:
                        port_holder.append(parsed.port)
                        return

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if port_holder:
                return port_holder[0]
            if self._proc.poll() is not None:
                break
            time.sleep(0.05)
        detail = "; ".join(stderr_lines[-5:]) or f"exit={self._proc.poll()}"
        raise RuntimeError(f"无头浏览器启动失败：{detail}")

    @staticmethod
    def _open_tab(port: int) -> str:
        """获取或创建一个可控制的页面级 WebSocket URL。"""
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/json/list", timeout=10) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        for item in targets:
            if item.get("type") == "page" and item.get("webSocketDebuggerUrl"):
                return str(item["webSocketDebuggerUrl"])
        req = urllib.request.Request(f"{base}/json/new?about:blank", method="PUT")
        with urllib.request.urlopen(req, timeout=10) as resp:
            created = json.loads(resp.read().decode("utf-8"))
        return str(created["webSocketDebuggerUrl"])

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """发送一条 CDP 命令并等待响应。"""
        if self._ws is None:
            raise RuntimeError("CDP 会话未连接")
        self._seq += 1
        req_id = self._seq
        self._ws.send_text(
            json.dumps(
                {"id": req_id, "method": method, "params": params or {}},
                ensure_ascii=False,
            )
        )
        while True:
            msg = json.loads(self._ws.recv_text())
            if msg.get("id") != req_id:
                continue
            if "error" in msg:
                raise RuntimeError(f"CDP {method} 失败：{msg['error']}")
            return msg.get("result") or {}

    def evaluate(self, expression: str, *, await_promise: bool = True) -> Any:
        """在页面中求值一段 JavaScript 表达式。"""
        result = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
        )
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            desc = (details.get("exception") or {}).get("description") or details.get("text") or "JS 执行异常"
            raise RuntimeError(f"视频舞台脚本异常：{desc}")
        return (result.get("result") or {}).get("value")

    def capture_png(self) -> bytes:
        """捕获当前视口 PNG 字节。"""
        result = self.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        return base64.b64decode(result["data"])

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """释放 WebSocket、终止无头浏览器并清理临时配置目录。"""
        if self._ws is not None:
            self._ws.close()
            self._ws = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self._proc.kill()
                self._proc.wait(timeout=5)
            self._proc = None
        if self._temp_profile is not None:
            shutil.rmtree(self._temp_profile, ignore_errors=True)
            self._temp_profile = None


# ---------------------------------------------------------------------- 渲染与编码


def _output_frames(durations_ms: list[int], fps: int) -> int:
    if not durations_ms or fps <= 0:
        raise ValueError("没有可编码的视频帧或帧率无效")
    return max(1, (sum(max(ms, 40) for ms in durations_ms) * fps + 500) // 1000)


def _encode_concat_mp4(
    ffmpeg_path: Path,
    frames_dir: Path,
    frame_durations_ms: list[int],
    output_path: Path,
    fps: int,
    token: CancelToken | None = None,
) -> None:
    """用 FFmpeg concat demuxer 将关键帧 PNG 序列编码为标准 CFR H.264 MP4。"""
    frame_count = _output_frames(frame_durations_ms, fps)
    concat_file = frames_dir / "frames.txt"
    lines: list[str] = []
    for idx, dur_ms in enumerate(frame_durations_ms):
        frame_name = f"frame_{idx:05d}.png"
        lines.append(f"file '{frame_name}'")
        lines.append(f"duration {max(dur_ms, 40) / 1000.0:.3f}")
    # FFmpeg concat demuxer 需要重复最后一帧以保留其 duration。
    lines.append(f"file 'frame_{len(frame_durations_ms) - 1:05d}.png'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg_path),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        # 只按分镜时间戳采样一次。补齐 PNG 输入时基的舍入误差，截掉末尾重复帧。
        "-vf",
        f"fps={fps}:round=near,tpad=stop_mode=clone:stop={fps}",
        "-frames:v",
        str(frame_count),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    while proc.poll() is None:
        if token is not None and token.cancelled:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise JobCancelled("视频导出已取消")
        time.sleep(0.1)
    _, stderr = proc.communicate()
    if proc.returncode != 0:
        err = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg 编码失败（退出码 {proc.returncode}）：{err}")


def render_storyboard_to_mp4(
    storyboard: dict[str, Any],
    *,
    server_base_url: str,
    cfg: WorkbenchConfig,
    output_path: Path,
    token: CancelToken | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """用真实前端视频舞台渲染分镜并编码为 MP4。

    Args:
        storyboard: `build_video_storyboard` 生成的分镜字典。
        server_base_url: 运行中的工作台 HTTP 根地址。
        cfg: 工作台配置（含 `browser_path` 与 `ffmpeg_path`）。
        output_path: 目标 `.mp4` 文件路径。
        token: 可选的取消令牌。
        on_progress: 可选的进度回调。

    Returns:
        导出结果元数据（文件大小、时长、帧数、分辨率等）。

    Raises:
        RuntimeError: 缺少浏览器 / FFmpeg，或渲染 / 编码失败。
    """
    cap = video_export_capability(cfg)
    if not cap["ready"]:
        raise RuntimeError(f"当前环境暂不支持视频导出：{cap['reason']}")
    assert cfg.browser_path is not None and cfg.ffmpeg_path is not None

    meta = storyboard["meta"]
    frames: list[dict[str, Any]] = storyboard["frames"]
    total = len(frames)
    width = int(meta["width"])
    height = int(meta["height"])
    fps = int(meta["fps"])
    cache_dir = cfg.workbench_dir / "video_browser_cache"

    def emit(stage: str, current: int, total_items: int, percent: int, message: str) -> None:
        if on_progress is not None:
            on_progress(
                {
                    "stage": stage,
                    "current": current,
                    "total": total_items,
                    "percent": percent,
                    "message": message,
                }
            )

    def check_cancel() -> None:
        if token is not None:
            token.check()

    t0 = time.perf_counter()
    emit("preparing", 0, total, 5, "正在启动无头渲染舞台…")
    check_cancel()

    with tempfile.TemporaryDirectory(prefix="rb-video-frames-") as tmp_dir:
        frames_dir = Path(tmp_dir)
        stage_url = f"{server_base_url.rstrip('/')}/?video_stage=1&w={width}&h={height}"
        with _CdpSession(cfg.browser_path, width, height, cache_dir) as cdp:
            cdp.call("Page.navigate", {"url": stage_url})
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                check_cancel()
                ready = cdp.evaluate("Boolean(window.__VIDEO_STAGE__ && window.__VIDEO_STAGE__.ready)")
                if ready:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("视频舞台页面加载超时，请确认前端已构建（frontend/dist）")

            preload_urls = storyboard.get("preload_urls") or []
            emit(
                "preloading",
                0,
                len(preload_urls),
                12,
                f"正在预加载 {len(preload_urls)} 张卡图…",
            )
            if preload_urls:
                cdp.evaluate(f"window.__VIDEO_STAGE__.preloadImages({json.dumps(preload_urls, ensure_ascii=False)})")

            durations_ms: list[int] = []
            for idx, frame in enumerate(frames):
                check_cancel()
                payload = {**frame, "meta": meta}
                cdp.evaluate(f"window.__VIDEO_STAGE__.setFrame({json.dumps(payload, ensure_ascii=False)})")
                png_bytes = cdp.capture_png()
                (frames_dir / f"frame_{idx:05d}.png").write_bytes(png_bytes)
                durations_ms.append(int(frame["duration_ms"]))
                pct = 15 + int(70 * (idx + 1) / max(1, total))
                emit(
                    "capturing",
                    idx + 1,
                    total,
                    pct,
                    f"正在渲染回放帧 {idx + 1} / {total}…",
                )

        check_cancel()
        emit("encoding", total, total, 90, f"正在用 FFmpeg 编码 {height}p MP4…")
        _encode_concat_mp4(cfg.ffmpeg_path, frames_dir, durations_ms, output_path, fps, token)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    size_bytes = output_path.stat().st_size if output_path.is_file() else 0
    duration_sec = round(_output_frames(durations_ms, fps) / fps, 2)
    emit("done", total, total, 100, "视频导出完成")
    return {
        "path": str(output_path),
        "filename": output_path.name,
        "size_bytes": size_bytes,
        "duration_sec": duration_sec,
        "frame_count": total,
        "width": width,
        "height": height,
        "fps": fps,
        "elapsed_ms": elapsed_ms,
        "preset": meta["preset"],
        "perspective": meta["perspective"],
    }


# ---------------------------------------------------------------------- 命令行入口


def export_replay_json_to_mp4(
    json_path: Path,
    output_path: Path,
    options: VideoExportOptions | None = None,
    *,
    cfg: WorkbenchConfig | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """直接将工作台导出的对局 JSON 文件渲染为 MP4 视频。

    Args:
        json_path: `riftbound-*.json` 对局记录路径。
        output_path: 输出 `.mp4` 路径。
        options: 视频导出配置，缺省使用智能精简 1080p 上帝双明牌视角。
        cfg: 可选工作台配置。
        on_progress: 可选进度回调。

    Returns:
        导出结果元数据字典。
    """
    from .bridge import load_bridge
    from .engine.decks import DeckStore
    from .http.server import WorkbenchHandler, WorkbenchServer
    from .runtime.events import EventBus
    from .runtime.jobs import JobRunner
    from .service import MatchService

    resolved_cfg = cfg or load_config(no_ai=True)
    opts = options or VideoExportOptions()
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("session"), dict):
        raise TypeError("无效的工作台对局 JSON")

    bridge = load_bridge(resolved_cfg)
    catalog = CardCatalog(resolved_cfg.zh_catalog_path, resolved_cfg.catalog_db)
    decks = DeckStore(resolved_cfg.tournament_decks_dir, resolved_cfg.workbench_dir)
    decks.refresh()
    personas = resolved_cfg.personas_path.read_text(encoding="utf-8") if resolved_cfg.personas_path.is_file() else ""

    class _MinimalRegistry:
        """命令行导出无需加载神经模型，仅提供最小卡表与名称查询。"""

        def list_json(self) -> list[dict[str, Any]]:
            return []

        def default_id(self) -> str:
            return "human"

        def get(self, agent_id: str) -> Any:
            return type(
                "_Ad",
                (),
                {
                    "id": agent_id,
                    "name": _friendly_agent_name(agent_id),
                    "family": "human" if agent_id == "human" else "feat4",
                    "capabilities": frozenset(),
                    "budgets": (),
                    "ready": False,
                    "budget": lambda self, bid: None,
                },
            )()

    registry = _MinimalRegistry()
    jobs = JobRunner(max_workers=1)
    events = EventBus()
    service = MatchService(resolved_cfg, bridge, catalog, registry, decks, jobs, events, personas)
    httpd = WorkbenchServer(("127.0.0.1", 0), WorkbenchHandler)
    httpd.service = service
    httpd.catalog = catalog
    httpd.cfg = resolved_cfg
    httpd.jobs = jobs
    httpd.static_root = STATIC_ROOT
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        imported = service.import_replay({"replay": raw, "viewer_seat": opts.viewer_seat})
        match_id = str(imported["match_id"])
        storyboard = service.build_video_storyboard(match_id, opts)
        base_url = f"http://127.0.0.1:{httpd.server_port}"
        return render_storyboard_to_mp4(
            storyboard,
            server_base_url=base_url,
            cfg=resolved_cfg,
            output_path=output_path,
            on_progress=on_progress,
        )
    finally:
        service.shutdown()
        httpd.shutdown()
        httpd.server_close()


def _friendly_agent_name(agent_id: str) -> str:
    """将常见模型 ID 转为简洁展示名（离线回放兜底）。"""
    known = {
        "human": "你",
        "v4_M1_star_pureB": "M1* Pure-B",
        "M1_star_pureB": "M1* Pure-B",
        "v4_nemesis_v2_u13723": "Nemesis V2 (u13723)",
        "nemesis_v2_u13723": "Nemesis V2 (u13723)",
        "blind_ai": "AI 对手（盲测）",
        "tactical": "战术启发式",
        "legacy_tactical": "旧版启发式",
    }
    if agent_id in known:
        return known[agent_id]
    return agent_id


def main(argv: list[str] | None = None) -> None:
    """命令行入口：将对局 JSON 导出为 MP4 视频。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="将符文战场工作台导出的对局 JSON 渲染为 MP4 回放视频")
    parser.add_argument("input_json", type=Path, help="工作台导出的对局 JSON 文件路径")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="输出 MP4 路径（默认与输入同目录同名）",
    )
    parser.add_argument("--preset", choices=["smart", "full", "fast"], default="smart", help="节奏模式")
    parser.add_argument("--perspective", choices=["seat"], default="seat", help="仅导出已授权席位")
    parser.add_argument("--viewer-seat", type=int, choices=[0, 1], default=0, help="画面底部对应的席位")
    parser.add_argument("--resolution", choices=["1080p", "720p"], default="1080p", help="输出分辨率")
    parser.add_argument("--speed", type=float, default=1.0, help="播放倍速（0.4–3.0）")
    parser.add_argument("--fps", type=int, default=30, help="帧率（15–60）")
    parser.add_argument("--no-sidebar", action="store_true", help="隐藏右侧胜率与战报侧栏")
    parser.add_argument("--no-intro", action="store_true", help="跳过片头")
    parser.add_argument("--no-outro", action="store_true", help="跳过片尾")
    args = parser.parse_args(argv)

    input_path = args.input_json.resolve()
    if not input_path.is_file():
        raise SystemExit(f"找不到输入文件：{input_path}")
    output_path = (args.output or input_path.with_suffix(".mp4")).resolve()
    opts = VideoExportOptions(
        preset=args.preset,
        perspective=args.perspective,
        viewer_seat=args.viewer_seat,
        resolution=args.resolution,
        speed=args.speed,
        fps=args.fps,
        show_sidebar=not args.no_sidebar,
        include_intro=not args.no_intro,
        include_outro=not args.no_outro,
    )

    def log_progress(info: dict[str, Any]) -> None:
        print(f"[{info['percent']:3d}%] {info['message']}", flush=True)

    result = export_replay_json_to_mp4(input_path, output_path, opts, on_progress=log_progress)
    size_mb = result["size_bytes"] / (1024 * 1024)
    print(
        f"导出完成：{result['path']} "
        f"({result['width']}x{result['height']}, {result['duration_sec']}s, {result['frame_count']} 帧, "
        f"{size_mb:.2f} MB, 耗时 {result['elapsed_ms'] / 1000:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
