"""跨游戏扫描通用 TCG 内核牌效 IR 原语用卡数并校验 Obsidian 沉淀表完整性"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

KNOWN_GAMES: tuple[str, ...] = ("riftbound", "mtg", "ptcg", "ygo", "opcg")
DEFAULT_REPO = Path(__file__).resolve().parents[3]
CAMEL_BOUNDARY = re.compile(r"(?<!^)(?=[A-Z])")
ENUM_BLOCK_TEMPLATE = r"pub enum {name}\s*\{{(?P<body>.*?)\n\}}"
STRUCT_BLOCK_TEMPLATE = r"pub struct {name}\s*\{{(?P<body>.*?)\n\}}"
ENUM_VARIANT_LINE = re.compile(r"^\s{4}([A-Z][A-Za-z0-9]*)\b", re.MULTILINE)
STRUCT_FIELD_LINE = re.compile(r"^\s{4}pub\s+([a-z][a-z0-9_]*)\s*:", re.MULTILINE)


@dataclass
class GameSummary:
    """单款 TCG 规则集的卡牌与逃生舱统计摘要

    Attributes:
        game: 游戏标识，如 riftbound、mtg、ptcg。
        total_cards: 已落盘的卡牌 YAML 文件总数。
        pure_generic_cards: 完全不含 dialect_op 的纯通用 IR 卡牌数。
        dialect_cards: 含 dialect_op 调用的卡牌数。
        registered_dialect_ops: schema-dict.yaml 登记的方言算子数量。
        max_dialect_op_id: schema-dict.yaml 中登记的最大方言算子编号。
        single_use_dialect_ops: 全卡池仅被 1 张卡调用的方言算子数量。
    """

    game: str
    total_cards: int = 0
    pure_generic_cards: int = 0
    dialect_cards: int = 0
    registered_dialect_ops: int = 0
    max_dialect_op_id: int = 0
    single_use_dialect_ops: int = 0


@dataclass
class AuditReport:
    """牌效 IR 跨游戏扫描与源码原语提取报告

    Attributes:
        repo: 被扫描的内核仓库根路径。
        branch: 当前 Git 分支名。
        commit: 当前 Git 短提交哈希。
        games: 按顺序列出的游戏摘要字典。
        rust_primitives: 从 Rust 源码提取的各类标准原语集合。
        counts: 每个原语键在各游戏下的命中卡牌集合。
        samples: 每个原语键在各游戏下的代表卡牌标识列表。
    """

    repo: Path
    branch: str
    commit: str
    games: dict[str, GameSummary] = field(default_factory=dict)
    rust_primitives: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    counts: dict[str, dict[str, set[str]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(set))
    )
    samples: dict[str, dict[str, list[str]]] = field(default_factory=dict)


def to_snake_case(identifier: str) -> str:
    """将 PascalCase 枚举变体名转换为与 YAML tag 一致的 snake_case 名称

    Args:
        identifier: Rust 枚举变体标识符。

    Returns:
        转换后的小写下划线命名字符串。
    """
    return CAMEL_BOUNDARY.sub("_", identifier).lower()


def read_git_metadata(repo: Path) -> tuple[str, str]:
    """只读查询目标仓库当前的 Git 分支与短提交哈希

    Args:
        repo: 内核仓库根目录。

    Returns:
        由分支名称与短提交哈希组成的二元组。
    """
    branch = "unknown"
    commit = "unknown"
    try:
        branch_proc = subprocess.run(
            ["git", "-C", str(repo), "branch", "--show-current"],
            capture_output=True,
            check=False,
            text=True,
        )
        if branch_proc.returncode == 0 and branch_proc.stdout.strip():
            branch = branch_proc.stdout.strip()
        else:
            branch = "detached HEAD"

        commit_proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            check=False,
            text=True,
        )
        if commit_proc.returncode == 0 and commit_proc.stdout.strip():
            commit = commit_proc.stdout.strip()
    except OSError:
        return branch, commit

    return branch, commit


def extract_rust_primitives(repo: Path) -> dict[str, list[tuple[str, str]]]:
    """从 tcg-db 的 Rust AST 定义中提取所有公开牌效 IR 原语

    Args:
        repo: 内核仓库根目录。

    Returns:
        按分类键组织的 (PascalCase或字段名, snake_case) 列表字典。
    """
    ir_dir = repo / "tcg_database" / "common" / "tcg-db" / "src" / "ir"
    decl_src = (ir_dir / "declarations.rs").read_text(encoding="utf-8")
    inst_src = (ir_dir / "instructions.rs").read_text(encoding="utf-8")

    result: dict[str, list[tuple[str, str]]] = {}

    play_match = re.search(
        STRUCT_BLOCK_TEMPLATE.format(name="PlaySpec"), decl_src, re.DOTALL
    )
    if play_match:
        fields = STRUCT_FIELD_LINE.findall(play_match.group("body"))
        result["play"] = [(name, name) for name in fields]

    enum_targets = [
        ("cost_override", "CostOverride", decl_src),
        ("modifier", "Modifier", decl_src),
        ("effect", "Effect", decl_src),
        ("trigger_capture", "TriggerCapture", decl_src),
        ("usage_limit", "UsageLimit", decl_src),
        ("op", "Instruction", inst_src),
        ("intent", "Intent", inst_src),
    ]
    for category, enum_name, source in enum_targets:
        match = re.search(ENUM_BLOCK_TEMPLATE.format(name=enum_name), source, re.DOTALL)
        if not match:
            continue
        variants = ENUM_VARIANT_LINE.findall(match.group("body"))
        result[category] = [(variant, to_snake_case(variant)) for variant in variants]

    return result


def walk_instruction_tree(
    instructions: list[Any] | None,
    game: str,
    slug: str,
    counts: dict[str, dict[str, set[str]]],
    dialect_hits: dict[str, set[str]],
) -> None:
    """递归扫描指令块列表并累加指令与意图命中记录

    Args:
        instructions: YAML 反序列化得到的指令列表。
        game: 当前所属游戏标识。
        slug: 当前卡牌文件名标识。
        counts: 跨游戏原语命中统计字典。
        dialect_hits: 当前游戏内各 dialect_op 命中的卡牌集合。
    """
    if not instructions:
        return

    for node in instructions:
        if not isinstance(node, dict):
            continue

        opcode = node.get("op")
        if isinstance(opcode, str):
            counts[f"op:{opcode}"][game].add(slug)
            if opcode == "emit_intent":
                intent = node.get("intent")
                if isinstance(intent, dict) and isinstance(intent.get("kind"), str):
                    intent_kind = intent["kind"]
                    counts[f"intent:{intent_kind}"][game].add(slug)
                    if intent_kind in ("add_modifier", "add_group_modifier"):
                        mod = intent.get("modifier")
                        if isinstance(mod, dict) and isinstance(mod.get("kind"), str):
                            counts[f"modifier:{mod['kind']}"][game].add(slug)
            elif opcode == "dialect_op":
                op_id = node.get("op_id")
                if isinstance(op_id, str):
                    dialect_hits[op_id].add(slug)

        for value in node.values():
            if isinstance(value, list):
                walk_instruction_tree(value, game, slug, counts, dialect_hits)
            elif isinstance(value, dict):
                nested_body = value.get("body")
                if isinstance(nested_body, list):
                    walk_instruction_tree(nested_body, game, slug, counts, dialect_hits)


def scan_game_rulesets(repo: Path, report: AuditReport) -> None:
    """扫描 rulesets 目录下各款 TCG 的 schema-dict 与全部卡牌 YAML

    Args:
        repo: 内核仓库根目录。
        report: 待填充的扫描审计报告对象。
    """
    rulesets_dir = repo / "tcg_database" / "games"
    if not rulesets_dir.is_dir():
        raise FileNotFoundError(rulesets_dir)
    discovered_games = list(KNOWN_GAMES)
    for child in sorted(rulesets_dir.iterdir()):
        if child.is_dir() and child.name not in discovered_games:
            discovered_games.append(child.name)

    for game in discovered_games:
        summary = GameSummary(game=game)
        game_dir = rulesets_dir / game / "rulesets"
        report.games[game] = summary
        if not game_dir.is_dir():
            continue

        schema_path = game_dir / "schema-dict.yaml"
        if schema_path.is_file():
            schema_doc = yaml.safe_load(schema_path.read_text(encoding="utf-8")) or {}
            dialect_ops = schema_doc.get("dialect_ops") or {}
            if isinstance(dialect_ops, dict):
                summary.registered_dialect_ops = len(dialect_ops)
                ids = [
                    int(entry["id"])
                    for entry in dialect_ops.values()
                    if isinstance(entry, dict) and isinstance(entry.get("id"), int)
                ]
                if ids:
                    summary.max_dialect_op_id = max(ids)

        dialect_hits: dict[str, set[str]] = defaultdict(set)
        card_files = sorted(game_dir.glob("**/cards/*.yaml"))
        for card_file in card_files:
            raw_text = card_file.read_text(encoding="utf-8")
            doc = yaml.safe_load(raw_text) or {}
            if not isinstance(doc, dict):
                continue

            slug = card_file.stem
            summary.total_cards += 1
            before_dialect = len(report.counts["op:dialect_op"][game])
            scan_single_card(doc, game, slug, report.counts, dialect_hits)
            if len(report.counts["op:dialect_op"][game]) > before_dialect:
                summary.dialect_cards += 1
            else:
                summary.pure_generic_cards += 1

        summary.single_use_dialect_ops = sum(
            1 for cards in dialect_hits.values() if len(cards) == 1
        )

    for feature_key, per_game in report.counts.items():
        report.samples[feature_key] = {
            game: sorted(cards)[:3] for game, cards in per_game.items() if cards
        }


def scan_single_card(
    doc: dict[str, Any],
    game: str,
    slug: str,
    counts: dict[str, dict[str, set[str]]],
    dialect_hits: dict[str, set[str]],
) -> None:
    """解析单张卡牌的五段结构并登记命中的牌效 IR 原语

    Args:
        doc: 单张卡牌 YAML 解析后的字典。
        game: 所属游戏标识。
        slug: 卡牌文件主名。
        counts: 跨游戏原语命中统计字典。
        dialect_hits: 当前游戏内各 dialect_op 命中的卡牌集合。
    """
    play = doc.get("play")
    if isinstance(play, dict):
        for field_name, value in play.items():
            if value is not None and value != [] and value != {}:
                counts[f"play:{field_name}"][game].add(slug)

        default_grant = play.get("default")
        if isinstance(default_grant, dict):
            override = default_grant.get("cost_override")
            if isinstance(override, dict) and isinstance(override.get("kind"), str):
                counts[f"cost_override:{override['kind']}"][game].add(slug)

        alt_routes = play.get("alt_routes")
        if isinstance(alt_routes, list):
            for route in alt_routes:
                if isinstance(route, dict):
                    override = route.get("cost_override")
                    if isinstance(override, dict) and isinstance(
                        override.get("kind"), str
                    ):
                        counts[f"cost_override:{override['kind']}"][game].add(slug)

        modes = play.get("modes")
        if isinstance(modes, dict) and isinstance(modes.get("options"), list):
            for option in modes["options"]:
                if isinstance(option, dict):
                    walk_instruction_tree(
                        option.get("body"), game, slug, counts, dialect_hits
                    )

    for static_ability in doc.get("static_abilities") or []:
        if not isinstance(static_ability, dict):
            continue
        for modifier in static_ability.get("modifiers") or []:
            if isinstance(modifier, dict) and isinstance(modifier.get("kind"), str):
                counts[f"modifier:{modifier['kind']}"][game].add(slug)

    for replacement in doc.get("replacements") or []:
        if not isinstance(replacement, dict):
            continue
        counts["replacement:rule"][game].add(slug)
        if replacement.get("requires_registration"):
            counts["replacement:requires_registration"][game].add(slug)
        walk_instruction_tree(replacement.get("body"), game, slug, counts, dialect_hits)

    for effect in doc.get("effects") or []:
        if not isinstance(effect, dict):
            continue
        effect_kind = effect.get("kind")
        if isinstance(effect_kind, str):
            counts[f"effect:{effect_kind}"][game].add(slug)

        capture = effect.get("capture")
        if isinstance(capture, str):
            counts[f"trigger_capture:{capture}"][game].add(slug)
        elif effect_kind == "triggered":
            counts["trigger_capture:current"][game].add(slug)

        usage_limit = effect.get("usage_limit")
        if isinstance(usage_limit, dict) and isinstance(usage_limit.get("kind"), str):
            counts[f"usage_limit:{usage_limit['kind']}"][game].add(slug)

        if effect.get("finalization_cost"):
            counts["trigger:finalization_cost"][game].add(slug)
        if effect.get("zone_target"):
            counts["trigger:zone_target"][game].add(slug)
        if effect.get("player_target"):
            counts["trigger:player_target"][game].add(slug)

        event = effect.get("event")
        if isinstance(event, dict) and event.get("completed_play"):
            counts["trigger:completed_play"][game].add(slug)

        walk_instruction_tree(effect.get("body"), game, slug, counts, dialect_hits)

    for subroutine in doc.get("subroutines") or []:
        if isinstance(subroutine, dict):
            walk_instruction_tree(
                subroutine.get("body"), game, slug, counts, dialect_hits
            )


def build_audit_report(repo: Path) -> AuditReport:
    """执行完整的仓库只读扫描并生成审计报告

    Args:
        repo: 内核仓库根目录。

    Returns:
        填充完毕的 AuditReport 实例。
    """
    branch, commit = read_git_metadata(repo)
    report = AuditReport(
        repo=repo,
        branch=branch,
        commit=commit,
        rust_primitives=extract_rust_primitives(repo),
    )
    scan_game_rulesets(repo, report)
    return report


def check_obsidian_doc(report: AuditReport, doc_path: Path) -> list[str]:
    """校验 Obsidian 沉淀表文档是否完整覆盖 Rust 源码中的非逃生舱原语

    Args:
        report: 已生成的内核扫描报告。
        doc_path: Obsidian 沉淀表 Markdown 文件路径。

    Returns:
        缺失原语提示列表；为空列表表示全部通过。
    """
    if not doc_path.is_file():
        return [f"沉淀表文件不存在: {doc_path}"]

    content = doc_path.read_text(encoding="utf-8")
    missing: list[str] = []
    checked_categories = ("play", "modifier", "effect", "op", "intent")

    for category in checked_categories:
        for pascal_name, snake_name in report.rust_primitives.get(category, []):
            if category == "op" and snake_name == "dialect_op":
                continue
            if pascal_name not in content and snake_name not in content:
                missing.append(f"{category}:{pascal_name} ({snake_name})")

    return missing


def format_text_report(report: AuditReport) -> str:
    """将审计报告格式化为终端易读的跨游戏对照文本

    Args:
        report: 已生成的内核扫描报告。

    Returns:
        多行汇总文本。
    """
    lines: list[str] = [
        f"Repo   : {report.repo}",
        f"Git    : {report.branch} @ {report.commit}",
        "",
        "=== 各游戏规则集概览 ===",
    ]
    for game, summary in report.games.items():
        retired = max(0, summary.max_dialect_op_id - summary.registered_dialect_ops)
        lines.append(
            f"- {game:10s}: total={summary.total_cards:4d}, "
            f"pure_generic={summary.pure_generic_cards:4d}, "
            f"dialect_cards={summary.dialect_cards:3d}, "
            f"dialect_ops={summary.registered_dialect_ops:2d} "
            f"(max_id={summary.max_dialect_op_id:2d}, ~retired={retired:2d}, "
            f"single_card_ops={summary.single_use_dialect_ops:2d})"
        )

    lines.append("")
    lines.append("=== 跨游戏 IR 原语用卡数 (RB | MTG | PTCG | YGO | OPCG) ===")
    all_keys = set(report.counts.keys())
    for category, pairs in report.rust_primitives.items():
        for _, snake_name in pairs:
            all_keys.add(f"{category}:{snake_name}")

    for key in sorted(all_keys):
        rb = len(report.counts[key]["riftbound"])
        mtg = len(report.counts[key]["mtg"])
        ptcg = len(report.counts[key]["ptcg"])
        ygo = len(report.counts[key]["ygo"])
        opcg = len(report.counts[key]["opcg"])
        sample_rb = ", ".join(report.samples.get(key, {}).get("riftbound", [])[:2])
        sample_other = ", ".join(
            f"{g}:{s}"
            for g in ("mtg", "ptcg", "ygo", "opcg")
            for s in report.samples.get(key, {}).get(g, [])[:1]
        )
        samples = " | ".join(part for part in (sample_rb, sample_other) if part)
        lines.append(
            f"{key:54s} | {rb:3d} | {mtg:2d} | {ptcg:2d} | {ygo:2d} | {opcg:2d} | {samples}"
        )

    return "\n".join(lines)


def serialize_json_report(report: AuditReport) -> str:
    """将审计报告序列化为结构化 JSON 字符串

    Args:
        report: 已生成的内核扫描报告。

    Returns:
        格式化后的 JSON 字符串。
    """
    all_keys = set(report.counts.keys())
    for category, pairs in report.rust_primitives.items():
        for _, snake_name in pairs:
            all_keys.add(f"{category}:{snake_name}")

    payload = {
        "repo": str(report.repo),
        "branch": report.branch,
        "commit": report.commit,
        "games": {
            game: {
                "total_cards": s.total_cards,
                "pure_generic_cards": s.pure_generic_cards,
                "dialect_cards": s.dialect_cards,
                "registered_dialect_ops": s.registered_dialect_ops,
                "max_dialect_op_id": s.max_dialect_op_id,
                "single_use_dialect_ops": s.single_use_dialect_ops,
            }
            for game, s in report.games.items()
        },
        "primitives": {
            key: {
                "counts": {
                    game: len(report.counts[key][game]) for game in report.games
                },
                "samples": report.samples.get(key, {}),
            }
            for key in sorted(all_keys)
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数

    Args:
        argv: 可选的参数列表，默认读取 sys.argv。

    Returns:
        解析后的参数命名空间。
    """
    parser = argparse.ArgumentParser(
        description="只读扫描通用 TCG 内核各游戏牌效 IR 用卡数并核对 Obsidian 沉淀表。"
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=DEFAULT_REPO,
        help="TCG 单仓路径，默认使用脚本所在的仓库。",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="输出格式：text（默认表格文本）或 json。",
    )
    parser.add_argument(
        "--check-doc",
        type=Path,
        default=None,
        help="校验指定的 Obsidian 牌效 IR 效果沉淀表是否完整收录全部非逃生舱 Rust 原语。",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """命令行主入口

    Args:
        argv: 可选的参数列表。

    Returns:
        进程退出码，0 表示成功，非 0 表示存在未登记原语或路径错误。
    """
    args = parse_args(argv)
    repo = args.repo.resolve()
    report = build_audit_report(repo)

    if args.format == "json":
        print(serialize_json_report(report))
    else:
        print(format_text_report(report))

    if args.check_doc is not None:
        missing = check_obsidian_doc(report, args.check_doc)
        if missing:
            print("\n[校验未通过] 以下 Rust IR 原语尚未写入沉淀表：", file=sys.stderr)
            for item in missing:
                print(f"  - {item}", file=sys.stderr)
            return 1
        print(
            f"\n[校验通过] 沉淀表已完整覆盖全部非逃生舱 Rust IR 原语: {args.check_doc}",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
