"""符文战场 BO1 人类构筑合法 8 张科技备牌池自动生成器（`sideboard_tech_pool.py`）回归测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import tcg_ai.games.riftbound.specialization.sideboard_tech_pool as sb_mod
from tcg_ai.games.riftbound.specialization.archetype_router import DeckListSpec, load_deck_spec
from tcg_ai.games.riftbound.specialization.meta_optimizer import optimize_sideboard_plan
from tcg_ai.games.riftbound.specialization.sideboard_tech_pool import (
    TechRoleTag,
    build_matchup_card_effects,
    extract_domain_tech_prior,
    run_smoke_demo,
    synthesize_legal_sideboard,
    validate_sideboard_legality,
)


def _deck(
    deck_id: str,
    doms: tuple[str, str],
    main: dict[str, int],
    *,
    sideboard: dict[str, int] | None = None,
    legend: str = "riftbound:leg-0",
    chosen_champion: str = "riftbound:champ-0",
) -> DeckListSpec:
    return DeckListSpec(
        deck_id=deck_id,
        legend=legend,
        chosen_champion=chosen_champion,
        main_counts=main,
        runes={f"riftbound:{doms[0]}-rune": 6, f"riftbound:{doms[1]}-rune": 6},
        sideboard=sideboard or {},
    )


def test_domain_intersection_prevents_off_domain_leakage_and_classifies_roles():
    """验证严格领域交集定理杜绝跨领域污染，且结合结构特征精准划分四类战术标签"""
    # `decree-of-focus` 出现在 fury+calm 和 mind+calm 两套牌中 -> 交集锁定单领域 calm（绝不泄露给 fury+body）！
    # `fury-bolt` 出现在 fury+calm 和 fury+body 两套牌中 -> 交集锁定单领域 fury！
    ref_decks = [
        _deck(
            "d-fc",
            ("fury", "calm"),
            {"riftbound:fury-bolt": 3, "riftbound:calm-draw": 3},
            sideboard={
                "riftbound:decree-of-focus": 3,
                "riftbound:not-so-fast": 2,
                "riftbound:fury-sweeper": 3,
            },
        ),
        _deck(
            "d-mc",
            ("mind", "calm"),
            {"riftbound:mind-engine": 3, "riftbound:calm-draw": 2},
            sideboard={
                "riftbound:decree-of-focus": 3,
                "riftbound:not-so-fast": 2,
                "riftbound:unchecked-power": 2,
            },
        ),
        _deck(
            "d-fb",
            ("fury", "body"),
            {"riftbound:fury-bolt": 2, "riftbound:body-titan": 3},
            sideboard={
                "riftbound:ferrous-forerunner": 3,
                "riftbound:fury-sweeper": 2,
                "riftbound:decree-of-strength": 2,
            },
        ),
        _deck(
            "d-bo",
            ("body", "order"),
            {"riftbound:body-titan": 3, "riftbound:order-wall": 3},
            sideboard={
                "riftbound:decree-of-strength": 3,
                "riftbound:body-finisher": 3,
                "riftbound:order-counter": 2,
            },
        ),
    ]

    # 构造 64 维结构特征（offset=2），验证 reaction / cost / unit / spell 准确映射四类标签。
    cids = [
        "riftbound:decree-of-focus",
        "riftbound:not-so-fast",
        "riftbound:fury-sweeper",
        "riftbound:ferrous-forerunner",
        "riftbound:decree-of-strength",
        "riftbound:body-finisher",
    ]
    sf = np.zeros((len(cids) + 2, 64), dtype=np.float32)
    # 0: decree-of-focus -> reaction spell
    sf[2, 1], sf[2, 17], sf[2, 58] = 1 / 12, 1.0, 1.0
    # 1: not-so-fast -> counter reaction spell
    sf[3, 1], sf[3, 17], sf[3, 58] = 2 / 12, 1.0, 1.0
    # 2: fury-sweeper -> low-cost spell
    sf[4, 1], sf[4, 17] = 3 / 12, 1.0
    # 3: ferrous-forerunner -> high-cost unit (fury pdom col 4+3=7)
    sf[5, 1], sf[5, 3], sf[5, 7], sf[5, 16] = 6 / 12, 6 / 12, 1.0, 1.0
    # 4: decree-of-strength -> counter spell (body pdom col 4+0=4)
    sf[6, 1], sf[6, 4], sf[6, 17] = 1 / 12, 1.0, 1.0
    # 5: body-finisher -> high-cost unit (body pdom col 4+0=4)
    sf[7, 1], sf[7, 3], sf[7, 4], sf[7, 16] = 7 / 12, 7 / 12, 1.0, 1.0

    prior = extract_domain_tech_prior(ref_decks, card_ids=cids, card_struct_features=sf)
    assert prior.cards["riftbound:decree-of-focus"].required_domains == frozenset({"calm"})
    assert prior.cards["riftbound:decree-of-focus"].role is TechRoleTag.REACTION
    assert prior.cards["riftbound:not-so-fast"].role is TechRoleTag.COUNTER
    assert prior.cards["riftbound:fury-sweeper"].role is TechRoleTag.SWEEPER
    assert prior.cards["riftbound:ferrous-forerunner"].role is TechRoleTag.FINISHER
    assert prior.cards["riftbound:ferrous-forerunner"].required_domains == frozenset({"fury"})

    # 关键防污染断言：fury+body 的合法候选中绝不允许出现 calm 单卡 decree-of-focus 或 not-so-fast！
    fb_legal_ids = {c.card_id for c in prior.legal_candidates(("fury", "body"))}
    assert "riftbound:decree-of-focus" not in fb_legal_ids
    assert "riftbound:not-so-fast" not in fb_legal_ids
    assert {"riftbound:fury-sweeper", "riftbound:ferrous-forerunner", "riftbound:decree-of-strength"} <= fb_legal_ids


def test_synthesize_legal_sideboard_constraints_diversity_and_meta_optimizer_handoff():
    """验证 8 张合成备牌严格满足张数、同名<=3（含选定英雄）、同领域、多标签覆盖，并直通 BO3 求解器"""
    dom_override = {
        "riftbound:f-counter": ["fury"],
        "riftbound:f-react": ["fury"],
        "riftbound:f-sweep": ["fury"],
        "riftbound:f-finish": ["fury"],
        "riftbound:b-counter": ["body"],
        "riftbound:b-react": ["body"],
        "riftbound:b-sweep": ["body"],
        "riftbound:b-finish": ["body"],
        "riftbound:c-illegal": ["calm"],  # 跨领域干扰卡，绝不可入选！
    }
    role_override = {
        "riftbound:f-counter": TechRoleTag.COUNTER,
        "riftbound:f-react": TechRoleTag.REACTION,
        "riftbound:f-sweep": TechRoleTag.SWEEPER,
        "riftbound:f-finish": TechRoleTag.FINISHER,
        "riftbound:b-counter": TechRoleTag.COUNTER,
        "riftbound:b-react": TechRoleTag.REACTION,
        "riftbound:b-sweep": TechRoleTag.SWEEPER,
        "riftbound:b-finish": TechRoleTag.FINISHER,
        "riftbound:c-illegal": TechRoleTag.COUNTER,
    }
    ref = [
        _deck(
            "ref-fb",
            ("fury", "body"),
            {"riftbound:f-finish": 2},
            sideboard={
                "riftbound:f-counter": 3,
                "riftbound:f-react": 3,
                "riftbound:f-sweep": 3,
                "riftbound:b-finish": 3,
                "riftbound:b-counter": 2,
                "riftbound:b-sweep": 2,
            },
        ),
        _deck("ref-c", ("calm", "mind"), {}, sideboard={"riftbound:c-illegal": 3}),
    ]
    prior = extract_domain_tech_prior(ref, card_domains_override=dom_override, card_roles_override=role_override)

    # 目标 BO1 人类构筑：主牌已满 3 张 f-counter，且选定英雄 + 主牌 2 张 = 3 张 f-finish -> 二者备牌余量均为 0！
    bo1_human = _deck(
        "human-bo1-fb",
        ("fury", "body"),
        {
            "riftbound:f-counter": 3,
            "riftbound:f-finish": 2,
            "riftbound:f-react": 2,  # 余量仅 1 张
            **{f"riftbound:main-filler-{i}": 3 for i in range(10)},
            "riftbound:main-filler-last": 2,
        },
        chosen_champion="riftbound:f-finish",
        sideboard={},
    )
    res = synthesize_legal_sideboard(bo1_human, prior, meta_opponents=ref)
    assert res.is_valid is True
    assert res.violations == ()
    assert sum(res.sideboard.values()) == 8
    assert "riftbound:c-illegal" not in res.sideboard
    assert "riftbound:f-counter" not in res.sideboard
    assert "riftbound:f-finish" not in res.sideboard
    assert res.sideboard.get("riftbound:f-react", 0) <= 1
    assert res.distinct_roles_covered == 4

    # 校验 validate_sideboard_legality 精准捕捉跨领域违规。
    bad_deck = _deck(
        "bad", ("fury", "body"), bo1_human.main_counts, sideboard={"riftbound:c-illegal": 3, "riftbound:f-sweep": 5}
    )
    errs = validate_sideboard_legality(bad_deck, prior)
    assert any("off_domain_card" in e for e in errs)
    assert any("copy_cap_exceeded" in e for e in errs)

    # 直连 meta_optimizer.optimize_sideboard_plan 完成 BO3 换备求解！
    effs = build_matchup_card_effects(res.deck_with_sideboard, ref[0], prior)
    plan = optimize_sideboard_plan(res.deck_with_sideboard, "ref-fb", 0.50, effs)
    assert sum(plan.post_board_main_counts.values()) == sum(bo1_human.main_counts.values())
    assert sum(plan.remaining_sideboard_counts.values()) == 8
    assert plan.expected_bo3_gain >= 0.0


def test_real_36_tournament_prior_and_smoke_cli(capsys):
    """在真实 36 套赛事备牌先验上验证全 36 套剥离备牌重构 36/36 合法 0 违规与 CLI --smoke"""
    tourney_dir = Path(__file__).resolve().parents[4] / "tcg_database/games/riftbound/decks/tournament"
    if not tourney_dir.is_dir():
        pytest.skip("tournament decks directory unavailable")

    report = run_smoke_demo(tournament_dir=tourney_dir, use_pack_struct=False)
    assert report["total_targets"] == 36
    assert report["valid_count"] == 36
    assert report["violation_count"] == 0
    assert report["mean_distinct_roles"] >= 2.5

    # 验证真实 36 套赛事构筑下所有 15 种双领域组合均能合成 8 张 0 违规备牌。
    decks = [load_deck_spec(p) for p in sorted(tourney_dir.glob("*.json"))]
    prior = extract_domain_tech_prior(decks)
    doms = ("fury", "calm", "mind", "body", "chaos", "order")
    for i in range(6):
        for j in range(i + 1, 6):
            probe = _deck(
                f"probe-{doms[i]}-{doms[j]}", (doms[i], doms[j]), {f"riftbound:dummy_{k}": 3 for k in range(13)}
            )
            out = synthesize_legal_sideboard(probe, prior)
            assert out.is_valid, f"failed on {doms[i]}+{doms[j]}: {out.violations}"
            assert sum(out.sideboard.values()) == 8

    sb_mod.main(["--smoke", "--no-pack"])
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["valid_count"] == 36 and parsed["violation_count"] == 0
