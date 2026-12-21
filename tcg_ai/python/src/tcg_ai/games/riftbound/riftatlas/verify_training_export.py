"""核对独立的 feat4 JSONL 导出及其原生决策证明"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

IR_FIELDS = {
    "world": {
        "abi",
        "viewer",
        "request",
        "global",
        "players",
        "tokens",
        "relations",
        "ordered_targets",
        "decklist_visibility",
        "opp_pool",
        "own_pool",
        "syn_bitmask_u16",
        "syn_entity_scalars",
        "known_deck_positions",
        "revealed_faces",
        "untrimmed_len",
    },
    "global": {
        "turn",
        "starting_seat_is_own",
        "is_my_turn",
        "has_priority",
        "phase_id",
        "window_type",
        "chain_len",
        "steps_in_turn",
        "showdown_site",
        "attacker_is_own",
        "focus_is_own",
        "shape",
        "min",
        "max",
        "budget",
        "min_each",
        "max_each",
        "allow_unused",
        "is_chain_window",
    },
    "player": {
        "is_own",
        "score",
        "win_target",
        "distance_to_win",
        "is_match_point",
        "pending_hold_score",
        "total_resources",
        "available_resources",
        "hand_count",
        "hidden_hand_count",
        "deck_left",
        "graveyard_count",
        "concealed_count",
        "acted_this_turn",
        "one_shot_discount",
        "one_shot_power_discount",
        "persistent_discount",
        "persistent_power_discount",
        "dialect",
    },
    "token": {"header", "entity", "event"},
    "header": {"kind", "role", "topology", "local_position", "definition"},
    "entity": {
        "curr_atk",
        "curr_hp",
        "remaining_hp",
        "damage_taken",
        "curr_cost",
        "chain_pos_from_top",
        "atk_delta",
        "cost_delta",
        "is_own",
        "is_resource_card",
        "is_exhausted",
        "summoning_sick",
        "can_act_now",
        "is_face_down_hidden",
        "is_on_chain",
        "is_scoring_or_win_trigger",
        "controller_is_own",
        "has_scored",
        "concealed_slots",
        "quotes",
        "hide_quote",
        "activation_quotes",
        "can_afford",
        "alternate_cost",
        "cost_modifiers",
        "is_prompt_source",
        "already_selected_order",
        "incoming_chain_target_count",
        "zone_kind",
        "chain_kind",
        "is_reflexive",
        "selected_mode",
        "turns_on_board",
        "acted_count",
        "counters",
        "keywords",
        "option_parameters",
        "produced_energy",
        "stack_count",
    },
    "discount": {
        "beneficiary_is_own",
        "destination",
        "route",
        "resource",
        "amount",
        "floor",
        "once_per_turn",
        "consumed",
    },
    "event": {
        "is_draw",
        "verb",
        "actor_is_own",
        "turns_ago",
        "steps_ago",
        "phase_id",
        "is_chain_response",
        "card",
        "cost_paid",
        "open_resources_after",
        "hand_size_after",
        "score_delta",
        "units_destroyed",
    },
    "target": {"source_chain_idx", "role_id", "ordinal", "target_idx"},
    "relations": {"stride", "bits"},
}
HEADER_ENUMS = {
    "kind": {
        "GameState",
        "Player",
        "LegendChampion",
        "Base",
        "Battlefield",
        "Hand",
        "Chain",
        "Temporary",
        "Graveyard",
        "History",
        "Card",
        "ChainItem",
        "Event",
        "ChoiceOption",
    },
    "role": {
        "Unit",
        "Spell",
        "Gear",
        "Legend",
        "Champion",
        "Battlefield",
        "Container",
        "TempOption",
    },
    "topology": {"UnorderedSet", "Ordered1D", "Grid2D"},
}

HEX_SHA256 = re.compile(r"[0-9a-f]{64}")


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and HEX_SHA256.fullmatch(value) is not None


def validate_manifest(export: object, eligible: dict[int, int]) -> list[str]:
    """核对导出文件声明与有资格的对局、决策数

    Args:
        export: 验收报告的 trainingExport 字段。
        eligible: 可训练的对局序号及对应驱动决策数。

    Returns:
        声明有误时返回问题，合法时返回空列表。
    """
    if export is None:
        return ["eligible games need a trainingExport manifest"] if eligible else []
    if not isinstance(export, dict) or set(export) != {
        "path",
        "sha256",
        "gameCount",
        "decisionCount",
    }:
        return ["trainingExport must contain only path, sha256, gameCount and decisionCount"]
    if not isinstance(export["path"], str) or not export["path"] or not _is_digest(export["sha256"]):
        return ["trainingExport path or SHA-256 is invalid"]
    summary = {"gameCount": len(eligible), "decisionCount": sum(eligible.values())}
    if not eligible or any(type(export[key]) is not int or export[key] != count for key, count in summary.items()):
        return ["trainingExport counts must match exactly the eligible games and decisions"]
    return []


def _shape(value: object, schema: str) -> bool:
    return isinstance(value, dict) and set(value) == IR_FIELDS[schema]


def _numeric_tree(value: object) -> bool:
    if isinstance(value, list):
        return all(_numeric_tree(item) for item in value)
    return value is None or type(value) in (int, bool)


def _numbers(record: dict, except_keys: Iterable[str] = ()) -> bool:
    excluded = frozenset(except_keys)
    return all(_numeric_tree(value) for key, value in record.items() if key not in excluded)


def _numeric_struct_list(value: object, schema: str) -> bool:
    return isinstance(value, list) and all(_shape(item, schema) and _numbers(item) for item in value)


def _private_position_list(value: object, size: int) -> bool:
    return isinstance(value, list) and all(
        isinstance(position, list)
        and len(position) == size
        and type(position[0]) is bool
        and all(type(cell) is int and cell >= 0 for cell in position[1:])
        for position in value
    )


def _valid_history(event: object) -> bool:
    if event is None:
        return True
    if not _shape(event, "event") or not _numbers(event, ("card",)):
        return False
    card = event["card"]
    if isinstance(card, dict):
        return set(card) == {"Public"} and type(card["Public"]) is int and card["Public"] >= 0
    return card in ("None", "HiddenCard")


def _valid_token(token: object) -> bool:
    if not _shape(token, "token"):
        return False
    header, entity = token["header"], token["entity"]
    return (
        _shape(header, "header")
        and all(isinstance(header[key], str) and header[key] in choices for key, choices in HEADER_ENUMS.items())
        and _numbers(header, HEADER_ENUMS)
        and _shape(entity, "entity")
        and _numbers(entity, ("cost_modifiers",))
        and _numeric_struct_list(entity["cost_modifiers"], "discount")
        and _valid_history(token["event"])
    )


def _valid_relations(relations: object, size: int) -> bool:
    if not _shape(relations, "relations") or type(relations["stride"]) is not int or relations["stride"] != size:
        return False
    bits = relations["bits"]
    return (
        isinstance(bits, list)
        and len(bits) == size**2
        and all(type(value) is int and 0 <= value < 65536 for value in bits)
    )


def _valid_target_links(links: object, relations: dict, size: int) -> bool:
    return _numeric_struct_list(links, "target") and all(
        all(type(value) is int and value >= 0 for value in link.values())
        and link["source_chain_idx"] < size
        and link["target_idx"] < size
        and relations["bits"][link["source_chain_idx"] * size + link["target_idx"]] & (1 << 6)
        for link in links
    )


def _valid_ir(ir: object, proof: dict) -> bool:
    if not _shape(ir, "world"):
        return False
    viewer, request, tokens = ir["viewer"], ir["request"], ir["tokens"]
    if (
        ir["abi"] != "feat4"
        or ir["decklist_visibility"] != "UnknownToViewer"
        or ir["opp_pool"] != {}
        or ir["own_pool"] is not None
        or ir["syn_bitmask_u16"] is not None
        or ir["syn_entity_scalars"] is not None
        or type(viewer) is not int
        or viewer != proof.get("ir_viewer")
        or type(request) is not int
        or request != proof.get("ir_request")
        or not isinstance(tokens, list)
        or len(tokens) != proof.get("ir_tokens")
        or len(tokens) < 3
    ):
        return False
    size = len(tokens)
    return (
        all(_valid_token(token) for token in tokens)
        and [token["header"]["kind"] for token in tokens[:3]] == ["GameState", "Player", "Player"]
        and _shape(ir["global"], "global")
        and _numbers(ir["global"])
        and _numeric_struct_list(ir["players"], "player")
        and len(ir["players"]) == 2
        and _private_position_list(ir["known_deck_positions"], 3)
        and _private_position_list(ir["revealed_faces"], 2)
        and type(ir["untrimmed_len"]) is int
        and ir["untrimmed_len"] >= size
        and _valid_relations(ir["relations"], size)
        and _valid_target_links(ir["ordered_targets"], ir["relations"], size)
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON member")
    return result


def _row_identity(row: object) -> tuple[int, int] | None:
    if not isinstance(row, dict) or set(row) != {"game", "decision", "ir", "wirePath"}:
        return None
    game, decision = row["game"], row["decision"]
    if type(game) is not int or game < 0 or type(decision) is not int or decision < 0:
        return None
    return game, decision


def _matches_wire(wire: object, proof: dict) -> bool:
    return (
        isinstance(wire, list)
        and all(isinstance(row, list) and all(type(cell) is int for cell in row) for row in wire)
        and wire == proof["wire_path"]
    )


def validate_rows(lines: Iterable[bytes], export: dict, expected: dict[tuple[int, int], dict]) -> list[str]:
    """逐行核对已批准的决策、原生 IR 摘要与导出摘要

    Args:
        lines: JSONL 文件的字节行迭代器。
        export: 已通过 validate_manifest 的文件声明。
        expected: 对局序号和决定序号对应的原生 feat4 证明。

    Returns:
        导出文件的核验问题清单。
    """
    digest = hashlib.sha256()
    seen = set()
    errors: list[str] = []
    for number, line in enumerate(lines, 1):
        digest.update(line)
        try:
            row = json.loads(line, object_pairs_hook=_unique_object)
        except ValueError:
            errors.append(f"training export line {number}: invalid or duplicate-member JSON")
            continue
        identity = _row_identity(row)
        if identity is None:
            errors.append(f"training export line {number}: unexpected fields or non-ordinal identifiers")
            continue
        proof = expected.get(identity)
        if proof is None or identity in seen:
            errors.append(f"training export line {number}: ineligible, unproven or duplicate decision")
            continue
        seen.add(identity)
        if not _matches_wire(row["wirePath"], proof) or not _valid_ir(row["ir"], proof):
            errors.append(
                f"training export line {number}: invalid closed-list IR or action is not the proven wire path"
            )
            continue
        encoded = json.dumps(row["ir"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(encoded).hexdigest() != proof.get("ir_sha256"):
            errors.append(f"training export line {number}: IR does not match the native proof SHA-256")
    if digest.hexdigest() != export["sha256"]:
        errors.append("training export SHA-256 mismatch")
    if seen != expected.keys() or len(seen) != export["decisionCount"]:
        errors.append("training export does not cover exactly the eligible native decisions")
    return errors


def verify_file(root: Path, export: dict, expected: dict[tuple[int, int], dict]) -> list[str]:
    """在验收目录内打开导出文件并检查全部内容

    Args:
        root: 验收报告所在目录。
        export: 验收报告的导出文件声明。
        expected: 对局序号和决定序号对应的原生 feat4 证明。

    Returns:
        导出文件的核验问题清单。
    """
    resolved = (root / export["path"]).resolve()
    if not resolved.is_relative_to(root):
        return ["training export path escapes the evidence directory"]
    try:
        with resolved.open("rb") as file:
            return validate_rows(file, export, expected)
    except OSError as error:
        return [f"cannot read training export: {error}"]
