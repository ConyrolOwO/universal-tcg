"""符文战场 Batch 11 黄金 OOD 未见构筑留出池构建器（`ood_deck_audit.py`）回归测试。"""

from __future__ import annotations

import json

import tcg_ai.games.riftbound.specialization.ood_deck_audit as ood_audit_mod
from tcg_ai.games.riftbound.evaluation.human_calibration import SeenDeckIndex, canonical_mainboard_signature
from tcg_ai.games.riftbound.specialization.archetype_router import DeckListSpec, weighted_jaccard
from tcg_ai.games.riftbound.specialization.ood_deck_audit import (
    OOD_SUITE_SCHEMA,
    RIFTBOUND_DOMAINS,
    OodHoldoutSuiteConfig,
    OodStratum,
    build_ood_holdout_deck_suite,
    deck_mainboard_sha256,
    extract_deck_domains,
    is_legal_40_card_deck,
)


def _make_40_deck(
    deck_id: str,
    legend: str,
    champ: str,
    prefix: str,
    dom_pair: tuple[str, str],
    *,
    shared_cards: dict[str, int] | None = None,
) -> DeckListSpec:
    counts = dict(shared_cards or {})
    rem = 39 - sum(counts.values())
    idx = 0
    while rem > 0:
        take = min(3, rem)
        counts[f"riftbound:{prefix}_c{idx:02d}"] = take
        rem -= take
        idx += 1
    return DeckListSpec(
        deck_id=deck_id,
        legend=legend,
        chosen_champion=champ,
        main_counts=counts,
        runes={f"riftbound:{dom_pair[0]}-rune": 6, f"riftbound:{dom_pair[1]}-rune": 6},
    )


def test_mainboard_signature_matches_human_calibration_and_legality():
    """验证主牌组签名与 human_calibration.canonical_mainboard_signature 逐位一致且合法性门禁严密"""
    deck = _make_40_deck("d-1", "riftbound:leg-a", "riftbound:ch-a", "pa", ("fury", "calm"))
    raw_obj = {
        "deck_id": "renamed-id",
        "deck": {
            "sections": {
                "legend": [{"card_id": "riftbound:leg-a", "count": 1}],
                "chosen_champion": [{"card_id": "riftbound:ch-a", "count": 1}],
                "main": [{"card_id": k, "count": v} for k, v in deck.main_counts.items()],
                "sideboard": [{"card_id": "riftbound:sb-only", "count": 3}],
            }
        },
    }
    assert deck_mainboard_sha256(deck) == canonical_mainboard_signature(raw_obj)
    assert extract_deck_domains(deck) == ("fury", "calm")
    assert is_legal_40_card_deck(deck) is True

    # 38 张主牌（总 39）或含 4 张同名牌必须判非法。
    short_deck = DeckListSpec(
        deck_id="short",
        legend="riftbound:leg-a",
        chosen_champion="riftbound:ch-a",
        main_counts={f"riftbound:x_{i}": 3 for i in range(12)},
    )
    assert is_legal_40_card_deck(short_deck) is False

    over_cap = DeckListSpec(
        deck_id="over",
        legend="riftbound:leg-a",
        chosen_champion="riftbound:ch-a",
        main_counts={"riftbound:x_0": 4, **{f"riftbound:x_{i}": 3 for i in range(1, 12)}, "riftbound:x_12": 2},
    )
    assert is_legal_40_card_deck(over_cap) is False


def test_build_ood_holdout_suite_filtering_stratification_domain_balance_and_dedup():
    """验证严格 OOD 过滤（wJac<0.35）、两层配额、6 大领域均衡、池内去重（wJac<=0.60）与零训练集泄漏"""
    train_decks = [
        _make_40_deck("train-k", "riftbound:kennen", "riftbound:k-ch", "tk", ("mind", "chaos")),
        _make_40_deck("train-i", "riftbound:irelia", "riftbound:i-ch", "ti", ("calm", "order")),
        _make_40_deck("train-n", "riftbound:nasus", "riftbound:n-ch", "tn", ("body", "fury")),
    ]

    # 1) 构造应被拦截的坏样本：非法 37 张、与训练集同签名重复、与训练集高重合（wJac ~ 0.65 >= 0.35）。
    bad_illegal = DeckListSpec(
        deck_id="bad-short",
        legend="riftbound:new-bad",
        chosen_champion="riftbound:new-bad-ch",
        main_counts={f"riftbound:bs_{i}": 3 for i in range(10)},
    )
    bad_dup = DeckListSpec(
        deck_id="bad-dup-of-train-k",
        legend=train_decks[0].legend,
        chosen_champion=train_decks[0].chosen_champion,
        main_counts=train_decks[0].main_counts,
        runes=train_decks[0].runes,
    )
    # 共享 train-k 前 30 张 -> wJac > 0.60，应被 max_seen_wjac=0.35 拦掉。
    shared_30 = dict(list(train_decks[0].main_counts.items())[:10])
    bad_too_close = _make_40_deck(
        "bad-too-close", "riftbound:kennen", "riftbound:k-ch", "close", ("mind", "chaos"), shared_cards=shared_30
    )

    # 2) 未见传奇层候选（覆盖全部 6 领域，并混入一对高度相似的近亲测试 max_intra_wjac=0.60 去重）。
    dom_pairs = [
        ("fury", "calm"),
        ("mind", "body"),
        ("chaos", "order"),
        ("fury", "mind"),
        ("calm", "chaos"),
        ("body", "order"),
    ]
    unseen_cands: list[DeckListSpec] = []
    for i in range(12):
        unseen_cands.append(
            _make_40_deck(
                f"unseen-{i:02d}", f"riftbound:new-leg-{i}", f"riftbound:new-ch-{i}", f"un{i}", dom_pairs[i % 6]
            )
        )
    # 与 unseen-00 共享 33 张牌（wJac > 0.70）的近亲，绝不可与 unseen-00 同时入选！
    near_twin_shared = dict(list(unseen_cands[0].main_counts.items())[:11])
    near_twin = _make_40_deck(
        "unseen-00-twin",
        "riftbound:new-leg-twin",
        "riftbound:new-ch-twin",
        "twin",
        ("fury", "calm"),
        shared_cards=near_twin_shared,
    )

    # 3) 已见传奇深裂变层候选（同传奇但全新主牌 -> wJac=0.0 < 0.35）。
    split_cands = [
        _make_40_deck("split-k-1", "riftbound:kennen", "riftbound:k-alt-1", "sk1", ("mind", "body")),
        _make_40_deck("split-k-2", "riftbound:kennen", "riftbound:k-alt-2", "sk2", ("chaos", "fury")),
        _make_40_deck("split-i-1", "riftbound:irelia", "riftbound:i-alt-1", "si1", ("calm", "order")),
        _make_40_deck("split-i-2", "riftbound:irelia", "riftbound:i-alt-2", "si2", ("body", "calm")),
        _make_40_deck("split-n-1", "riftbound:nasus", "riftbound:n-alt-1", "sn1", ("order", "fury")),
    ]

    all_cands = [bad_illegal, bad_dup, bad_too_close, near_twin, *unseen_cands, *split_cands]
    cfg = OodHoldoutSuiteConfig(
        unseen_legend_count=8,
        seen_legend_split_count=4,
        max_seen_wjac=0.35,
        max_intra_wjac=0.60,
        max_per_legend=2,
        seed=42,
    )
    suite = build_ood_holdout_deck_suite(train_decks, all_cands, config=cfg)

    assert suite.schema == OOD_SUITE_SCHEMA
    assert len(suite.entries) == 12
    assert suite.stratum_counts[OodStratum.UNSEEN_LEGEND.value] == 8
    assert suite.stratum_counts[OodStratum.SEEN_LEGEND_SPLIT.value] == 4
    assert suite.screening_stats["rejected_illegal_40"] == 1
    assert suite.screening_stats["rejected_duplicate_sig"] == 1
    assert suite.screening_stats["rejected_too_close_to_train"] == 1

    # 硬不变量核验：所有入选构筑满足 40 张、wJac < 0.35、池内两两 <= 0.60、6 领域全部覆盖且与 SeenDeckIndex 零交集！
    selected_ids = {e.deck_id for e in suite.entries}
    assert not ({"unseen-00", "unseen-00-twin"} <= selected_ids)
    assert all(e.main40_copies == 40 for e in suite.entries)
    assert all(e.nearest_train_wjac < 0.35 for e in suite.entries)
    assert suite.max_selected_pair_wjac <= 0.60
    assert all(suite.domain_coverage[d] >= 2 for d in RIFTBOUND_DOMAINS)

    # 校验与 human_calibration.SeenDeckIndex 零交集。
    seen_idx = SeenDeckIndex()
    for td in train_decks:
        seen_idx.add_deck(
            {
                "legend": [{"card_id": td.legend, "count": 1}],
                "chosen_champion": [{"card_id": td.chosen_champion, "count": 1}],
                "main": [{"card_id": k, "count": v} for k, v in td.main_counts.items()],
            },
            deck_id=td.deck_id,
        )
    by_id = {d.deck_id: d for d in all_cands}
    for entry in suite.entries:
        src = by_id[entry.deck_id]
        raw = {
            "legend": [{"card_id": src.legend, "count": 1}],
            "chosen_champion": [{"card_id": src.chosen_champion, "count": 1}],
            "main": [{"card_id": k, "count": v} for k, v in src.main_counts.items()],
        }
        assert seen_idx.classify(deck_obj=raw, deck_id=entry.deck_id)[0] == "unseen"

    # 校验真实两两主牌互距确与报告 max_selected_pair_wjac 一致。
    sel_decks = [by_id[e.deck_id] for e in suite.entries]
    for i in range(len(sel_decks)):
        for j in range(i + 1, len(sel_decks)):
            assert weighted_jaccard(sel_decks[i].main40_counts(), sel_decks[j].main40_counts()) <= 0.60 + 1e-9


def test_ood_deck_audit_cli_smoke(tmp_path, capsys):
    """验证 --smoke CLI 端到端输出 JSON 与 Markdown 报表"""
    out_json = tmp_path / "ood_smoke.json"
    out_md = tmp_path / "ood_smoke.md"
    ood_audit_mod.main(["--smoke", "--out-json", str(out_json), "--out-md", str(out_md)])
    captured = capsys.readouterr()
    assert "Batch 11 黄金 OOD 未见构筑留出池清单" in captured.out
    assert out_json.is_file() and out_md.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == OOD_SUITE_SCHEMA
    assert payload["total_decks"] == 12
    assert payload["max_selected_pair_wjac"] <= 0.60
    assert all(v >= 1 for v in payload["domain_coverage"].values())
