"""符文战场 P3 大赛 BO3 一键备赛总编排器（`bo3_prep_pipeline.py`）回归测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import tcg_ai.games.riftbound.specialization.bo3_prep_pipeline as prep_mod
from tcg_ai.games.riftbound.specialization.archetype_router import DeckListSpec, PilotBiasRiskTier
from tcg_ai.games.riftbound.specialization.bo3_prep_pipeline import (
    BO3_PREP_SCHEMA,
    BO3PrepConfig,
    CandidatePrepInput,
    run_bo3_tournament_prep,
    run_smoke_demo,
)
from tcg_ai.games.riftbound.specialization.meta_optimizer import MetaTarget
from tcg_ai.games.riftbound.specialization.sideboard_tech_pool import TechRoleTag, extract_domain_tech_prior


def _deck(
    deck_id: str,
    doms: tuple[str, str],
    prefix: str,
    *,
    legend: str = "riftbound:leg-0",
    chosen_champion: str = "riftbound:ch-0",
    sideboard: dict[str, int] | None = None,
) -> DeckListSpec:
    return DeckListSpec(
        deck_id=deck_id,
        legend=legend,
        chosen_champion=chosen_champion,
        main_counts={f"riftbound:{prefix}_c{i:02d}": 3 for i in range(13)},
        runes={f"riftbound:{doms[0]}-rune": 6, f"riftbound:{doms[1]}-rune": 6},
        sideboard=sideboard or {},
    )


def test_run_bo3_tournament_prep_end_to_end_mixed_existing_and_bo1_candidates():
    """验证混合已有 8 张合法备牌 + 无备牌 BO1 + 未见传奇未标定 OOD 的全流程编排与防偏保护"""
    dom_override = {
        "riftbound:f-counter": ["fury"],
        "riftbound:f-react": ["fury"],
        "riftbound:f-sweep": ["fury"],
        "riftbound:f-finish": ["fury"],
        "riftbound:c-counter": ["calm"],
        "riftbound:c-react": ["calm"],
        "riftbound:c-sweep": ["calm"],
        "riftbound:c-finish": ["calm"],
        "riftbound:m-counter": ["mind"],
        "riftbound:m-react": ["mind"],
        "riftbound:m-sweep": ["mind"],
        "riftbound:m-finish": ["mind"],
    }
    role_override = {
        "riftbound:f-counter": TechRoleTag.COUNTER,
        "riftbound:f-react": TechRoleTag.REACTION,
        "riftbound:f-sweep": TechRoleTag.SWEEPER,
        "riftbound:f-finish": TechRoleTag.FINISHER,
        "riftbound:c-counter": TechRoleTag.COUNTER,
        "riftbound:c-react": TechRoleTag.REACTION,
        "riftbound:c-sweep": TechRoleTag.SWEEPER,
        "riftbound:c-finish": TechRoleTag.FINISHER,
        "riftbound:m-counter": TechRoleTag.COUNTER,
        "riftbound:m-react": TechRoleTag.REACTION,
        "riftbound:m-sweep": TechRoleTag.SWEEPER,
        "riftbound:m-finish": TechRoleTag.FINISHER,
    }
    ref_decks = [
        _deck(
            "meta-1",
            ("fury", "calm"),
            "m1",
            legend="riftbound:leg-1",
            sideboard={
                "riftbound:f-counter": 2,
                "riftbound:f-react": 2,
                "riftbound:c-sweep": 2,
                "riftbound:c-finish": 2,
            },
        ),
        _deck(
            "meta-2",
            ("calm", "mind"),
            "m2",
            legend="riftbound:leg-2",
            sideboard={
                "riftbound:c-counter": 2,
                "riftbound:c-react": 2,
                "riftbound:m-sweep": 2,
                "riftbound:m-finish": 2,
            },
        ),
        _deck(
            "meta-3",
            ("fury", "mind"),
            "m3",
            legend="riftbound:leg-3",
            sideboard={
                "riftbound:f-sweep": 2,
                "riftbound:f-finish": 2,
                "riftbound:m-counter": 2,
                "riftbound:m-react": 2,
            },
        ),
    ]
    prior = extract_domain_tech_prior(ref_decks, card_domains_override=dom_override, card_roles_override=role_override)
    targets = [
        MetaTarget("meta-1", 0.40, ref_decks[0]),
        MetaTarget("meta-2", 0.35, ref_decks[1]),
        MetaTarget("meta-3", 0.25, ref_decks[2]),
    ]

    # 候选 1：已有合法 8 张备牌的稳健构筑（应保留 existing_legal）。
    cand_existing = CandidatePrepInput(
        deck=ref_decks[0],
        raw_g1_winrates={"meta-1": 0.53, "meta-2": 0.53, "meta-3": 0.52},
        adapted_g1_winrates={"meta-1": 0.53, "meta-2": 0.53, "meta-3": 0.53},
        games_per_matchup={"meta-1": 150, "meta-2": 150, "meta-3": 150},
    )
    # 候选 2：无备牌 BO1 组合技构筑（冻结被低估，TTA 适应后登顶触发榜首反转，且自动合成合法 8 张备牌）。
    cand_bo1_combo = CandidatePrepInput(
        deck=_deck("bo1-combo", ("fury", "mind"), "m3", legend="riftbound:leg-3"),
        raw_g1_winrates={"meta-1": 0.46, "meta-2": 0.47, "meta-3": 0.46},
        adapted_g1_winrates={"meta-1": 0.59, "meta-2": 0.58, "meta-3": 0.58},
        games_per_matchup={"meta-1": 150, "meta-2": 150, "meta-3": 150},
    )
    # 候选 3：未见传奇无备牌未标定 OOD 构筑（HIGH 风险应自动进入 protected_candidates 防误淘汰）。
    cand_unseen = CandidatePrepInput(
        deck=_deck("bo1-unseen-ood", ("calm", "mind"), "unseen_x", legend="riftbound:leg-unseen"),
        raw_g1_winrates={"meta-1": 0.51, "meta-2": 0.50, "meta-3": 0.50},
        adapted_g1_winrates=None,
        games_per_matchup={"meta-1": 50, "meta-2": 50, "meta-3": 50},
    )

    playbook = run_bo3_tournament_prep(
        targets,
        [cand_existing, cand_bo1_combo, cand_unseen],
        reference_decks=ref_decks,
        tech_prior=prior,
        config=BO3PrepConfig(tournament_name="测试大赛"),
    )

    assert playbook.schema == BO3_PREP_SCHEMA
    assert playbook.all_sideboards_valid is True
    assert playbook.recommended_deck_id == "bo1-combo"
    assert playbook.optimization_summary.pilot_bias_rank_reversal is True
    assert "bo1-unseen-ood" in playbook.optimization_summary.protected_candidates

    d_exist = playbook.candidate_diagnostics["meta-1"]
    d_combo = playbook.candidate_diagnostics["bo1-combo"]
    d_unseen = playbook.candidate_diagnostics["bo1-unseen-ood"]
    assert d_exist.sideboard_source == "existing_legal" and sum(d_exist.sideboard.values()) == 8
    assert d_combo.sideboard_source == "synthesized_bo1" and sum(d_combo.sideboard.values()) == 8
    assert d_combo.sideboard_distinct_roles == 4
    assert d_unseen.pilot_bias.tier is PilotBiasRiskTier.HIGH
    assert d_unseen.sideboard_valid is True

    md = playbook.format_obsidian_playbook(top_n_sideboard_guides=2)
    assert "# 测试大赛 · 大赛 BO3 备赛战术手册" in md
    assert "bo1-combo" in md and "bo1-unseen-ood" in md
    payload = playbook.to_dict()
    assert payload["all_sideboards_valid"] is True and payload["recommended_deck_id"] == "bo1-combo"


def test_bo3_prep_pipeline_smoke_real_36_decks_and_cli(tmp_path, capsys):
    """基于真实 36 套赛事构筑演练 6 套主流环境 BO3 备赛并验证 CLI 导出 Markdown 与 JSON"""
    tourney_dir = Path(__file__).resolve().parents[4] / "tcg_database/games/riftbound/decks/tournament"
    if not tourney_dir.is_dir():
        pytest.skip("tournament decks directory unavailable")

    playbook = run_smoke_demo(tournament_dir=tourney_dir)
    assert len(playbook.meta_targets) == 6
    assert playbook.all_sideboards_valid is True
    assert playbook.recommended_deck_id == "prep-kennen-combo"
    assert playbook.optimization_summary.pilot_bias_rank_reversal is True
    assert len(playbook.optimization_summary.protected_candidates) >= 1

    out_md = tmp_path / "playbook.md"
    out_json = tmp_path / "playbook.json"
    prep_mod.main(["--smoke", "--out-md", str(out_md), "--out-json", str(out_json)])
    captured = capsys.readouterr()
    assert "大赛 BO3 备赛战术手册" in captured.out
    assert out_md.is_file() and out_json.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["schema"] == BO3_PREP_SCHEMA
    assert parsed["all_sideboards_valid"] is True
