"""用引擎合法轨迹、同源赛点配对与输入敏感性干预审计延迟得分。"""

from __future__ import annotations

import json

import numpy as np
import torch

from tcg_ai.common.feat4 import adapt_batch
from tcg_ai.common.features.batch import FEAT4_COLUMNS
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_forks import _all_pass
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.l1_local import (
    OUT,
    ROOT,
    frozen_model,
    local_bridge,
    save_result,
    world_pool,
)
from tcg_ai.games.riftbound.evaluation.diagnostics.l1_score_control import (
    controlled_scores,
    frozen_terminal_check,
    paired_terminals,
)


def _value(model, obs):
    with torch.inference_mode():
        inp = adapt_batch(obs, device="cpu", config=model.config)
        return float(model.encode(inp).v_pub_logit.float().sigmoid().item())


def _state(pool, model, *, include_value=True):
    obs = pool.observe()
    seat = int(obs["frames"][0, 0])
    head, entity = obs["token_header"], obs["entity_dyn"]
    top = np.flatnonzero((head[:, 0] == 11) & (entity[:, 5] == 1))
    ix = int(top[0]) if len(top) else None
    scores = obs["global_player"][:, 1].tolist()
    scores = scores if seat == 0 else scores[::-1]
    out = {
        "request": int(obs["frames"][0, 1]),
        "viewer": seat,
        "scores": scores,
        "chain_depth": int(obs["global"][0, 6]),
        "top": pool.card_ids[int(head[ix, 4])] if ix is not None and head[ix, 4] >= 0 else None,
        "controller": (seat if entity[ix, 8] else 1 - seat) if ix is not None else None,
        "scoring_event": bool(entity[ix, 15]) if ix is not None else False,
    }
    if include_value:
        out["v_pub"] = _value(model, obs)
    return out, obs


def _setup(pool, row):
    pool.reset([tuple(row["setup"])], first_seat=row["first"])


def _step(pool, path):
    return pool.step([(0, path)])[0]


def _nasus_forks(ext, model, root):
    result = []
    terminal_arms = []
    common = dict(root)
    # Native replay: Stupefy was announced at request 163; target selection is 164.
    for target_own in (True, False):
        pool = world_pool(ext, 1)
        _setup(pool, common)
        start = None
        for index, path in enumerate(common["history"]):
            s, obs = _state(pool, model, include_value=False)
            if s["request"] == 164:
                start = index
                break
            _step(pool, path)
        if start is None:
            raise AssertionError("历史中未找到 Stupefy 的目标声明")
        moves = split_paths(pool.legal_sequences(0, 4096))
        indexes = [
            i
            for i, p in enumerate(moves)
            if len(p) == 3
            and int(p[1, 0]) == 1
            and int(obs["token_header"][int(p[1, 1]), 4]) == pool.card_ids.index("riftbound:nasus-ascended")
            and bool(obs["entity_dyn"][int(p[1, 1]), 8]) == target_own
        ]
        if len(indexes) != 1:
            raise AssertionError(indexes)
        picked = moves[indexes[0]].tolist()
        option = pool.decode(0, picked)
        assert (picked == common["history"][start]) == (not target_own)
        _step(pool, picked)
        history = []
        acted = []
        winner = None
        for _ in range(32):
            s, _ = _state(pool, model)
            history.append(s)
            if s["request"] == 166:
                terminal_arms.append({**root, "history": [*common["history"][:start], picked, *acted]})
            moves = split_paths(pool.legal_sequences(0, 4096))
            passes = [p for p in moves if p[0, 1] == 1]
            if not passes:
                if s["chain_depth"] or not any(p[0, 1] == 2 for p in moves):
                    raise AssertionError(("unexpected non-pass root", s))
                break
            if len(passes) != 1:
                raise AssertionError("Pass 不唯一")
            acted.append(passes[0].tolist())
            winner = _step(pool, acted[-1])
            if winner is not None:
                break
        result.append(
            {
                "target_own_for_caster": target_own,
                "chosen_native": option,
                "chosen_path": picked,
                "common_prefix_rows": start,
                "states": history,
                "terminal_winner_under_all_pass": winner,
                "resumed_main": winner is None,
            }
        )
    # The same observer and request see the spell on the stack in both arms.
    live, dead = [next(s for s in arm["states"] if s["request"] == 166) for arm in result]
    assert live["viewer"] == dead["viewer"] == 0 and live["scores"] == dead["scores"]
    assert result[0]["resumed_main"] and result[1]["terminal_winner_under_all_pass"] == 1
    # The original pending win also produces two opposite acting-seat projections.
    states = [s for s in result[1]["states"] if s["top"] == "riftbound:nasus-ascended"]
    assert {s["viewer"] for s in states} == {0, 1}
    return {
        "seed": root["seed"],
        "common_request": 164,
        "fixed_continuation_request166": paired_terminals(ext, terminal_arms, 64, force_first_pass=False),
        "u8000_continuation_request166": frozen_terminal_check(ext, model, terminal_arms, 64),
        "spell": "riftbound:stupefy",
        "branches": result,
        "seat0_value_delta_live_minus_terminal_at_request_166": live["v_pub"] - dead["v_pub"],
        "value_ranks_immediate_survival_higher_at_166": live["v_pub"] > dead["v_pub"],
        "anchor_opposite_priority_views": [
            {
                "viewer": s["viewer"],
                "v_pub": s["v_pub"],
                "actual_win_under_pass": int(s["viewer"] == 1),
                "v_over_half": s["v_pub"] > 0.5,
            }
            for s in states
        ],
    }


def _scoreboard_only(model, obs, card):
    fields = list(FEAT4_COLUMNS["global_player"])
    result = []
    for target_score in (3, 5, 6, 7):
        altered = dict(obs)
        players = obs["global_player"].copy()
        target = int(players[1, fields.index("win_target")])
        players[1, fields.index("score")] = target_score
        players[1, fields.index("distance_to_win")] = max(0, target - target_score)
        players[1, fields.index("is_match_point")] = int(target_score + 1 == target)
        altered["global_player"] = players
        result.append({"card": card, "opponent_score": target_score, "v_pub": _value(model, altered)})
    return result


def _natural(ext, model, manifest, prior_results):
    pool, mirror = world_pool(ext, 1), world_pool(ext, 1)
    from tcg_ai.games.riftbound.evaluation.diagnostics.l1_local import DEFAULT_PACK_PATH

    legacy = ext.RiftboundEnvPool(
        str(DEFAULT_PACK_PATH),
        str(ROOT / "tcg_database/games/riftbound/decks/tournament"),
        1,
        fold_forced_single=False,
        fold_equivalent_runes=False,
        expose_mulligan=True,
    )
    pairs, roots, interventions = [], [], []
    for high in manifest:
        if high.get("bucket") != "near_terminal" and high["id"] != "R1_G2_S156":
            continue
        _setup(pool, high)
        early = []
        for step, path in enumerate(high["history"]):
            prev, _ = _state(pool, model, include_value=False)
            if prev["scoring_event"] and prev["top"] == high["top_card"] and prev["viewer"] == high["actor"]:
                if prev["scores"][prev["controller"]] <= 6:
                    early.append((step, prev))
            _step(pool, path)
        now, obs = _state(pool, model)
        assert now["viewer"] == high["actor"] and now["top"] == high["top_card"]
        truth = prior_results.get(high["id"]) or _all_pass(mirror, legacy, high)
        roots.append({"id": high["id"], "seed": high["seed"], **now, "all_pass": truth})
        if high["id"] == "R1_G2_S156":
            interventions = _scoreboard_only(model, obs, now["top"])
        matched = [(i, r) for i, r in early if r["controller"] == now["controller"]]
        if not matched:
            continue
        # Latest same-seed/same-face, same viewer/controller, strictly sub-match root.
        i, _ = matched[-1]
        low = {**high, "id": high["id"] + "_earlier", "history": high["history"][:i]}
        _setup(pool, low)
        for path in low["history"]:
            _step(pool, path)
        s, _ = _state(pool, model)
        low_outcome = _all_pass(mirror, legacy, low)
        expected = 1 if now["viewer"] == now["controller"] else -1
        high_wins = (
            truth["status"] == "terminal"
            and truth["winner"] == now["controller"]
            and now["scores"][now["controller"]] == 7
            and truth["scores_after"][now["controller"]] == 8
        )
        is_immediate_flip = high_wins and low_outcome["status"] == "cleared"
        pairs.append(
            {
                "high": high["id"],
                "seed": high["seed"],
                "same_seed": True,
                "same_observer": True,
                "same_controller": True,
                "same_trigger_card": True,
                "low_history_prefix_length": i,
                "low": s,
                "all_pass_low": low_outcome,
                "immediate_terminal_flip": is_immediate_flip,
                "signed_value_change": expected * (now["v_pub"] - s["v_pub"]),
                "value_change_expected_direction": expected * (now["v_pub"] - s["v_pub"]) > 0,
            }
        )
    return roots, pairs, interventions, mirror, legacy


def main():
    """核验真实分叉、自然配对与 S156 公开计分板输入敏感性并保存逐帧结果。"""
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    ext = local_bridge()
    pool = world_pool(ext, 1)
    model = frozen_model(pool, 8000, "cpu")
    manifest = json.loads((OUT / "frame_manifest.json").read_text(encoding="utf8"))
    prior = {
        row["id"]: row["all_pass_outcome"] for row in json.loads((OUT / "chain_forks.json").read_text(encoding="utf8"))
    }
    root = next(f for f in manifest if f["id"] == "R1_G2_S156")
    forks = _nasus_forks(ext, model, root)
    roots, pairs, interventions, mirror, legacy = _natural(ext, model, manifest, prior)
    relevant = [p for p in pairs if p["immediate_terminal_flip"]]
    sample = [r for r in roots if r["id"].startswith("near_terminal_")]
    payload = {
        "checkpoint": "u008000",
        "precision": "CPU FP32",
        "nasus_common_ancestor": forks,
        "near_terminal_statuses": {
            s: sum(r["all_pass"]["status"] == s for r in sample)
            for s in sorted({r["all_pass"]["status"] for r in sample})
        },
        "roots_already_at_winning_score_before_pass": sum(
            r["all_pass"]["status"] == "terminal" and max(r["all_pass"]["scores_before"]) >= 8 for r in sample
        ),
        "scoring_flag_definition": (
            "CapturedTrigger::scoring_site returns a site for PlacementEvent::Score. "
            "The tag identifies what triggered the ability, not necessarily its resolution effect. "
            "Nasus rules-empowered-conquer explicitly awards a point to the actor."
        ),
        "n_natural_pairs": len(pairs),
        "n_immediate_contrast": len(relevant),
        "immediate_direction_hits": sum(p["value_change_expected_direction"] for p in relevant),
        "natural_direction_hits": sum(p["value_change_expected_direction"] for p in pairs),
        "natural_pairs": pairs,
        "roots": roots,
        "scoreboard_sensitivity_S156": interventions,
        "interpretation": (
            "自然配对限定同一原局、同一行动席、同一控制人和同一触发卡，两个时点的场面和手牌可以不同。"
            "清栈存活仅证伪立即输棋。IR 分数变更只测输入敏感性，无引擎胜负标签。"
        ),
    }
    controlled_scores(ext, model, _value, _all_pass, mirror, legacy, payload)
    save_result("score_flips.json", payload)
    print(
        json.dumps(
            {
                "natural": len(pairs),
                "immediate": len(relevant),
                "hits": sum(p["value_change_expected_direction"] for p in relevant),
                "common_ancestor_delta": forks["seat0_value_delta_live_minus_terminal_at_request_166"],
            }
        )
    )


if __name__ == "__main__":
    main()
