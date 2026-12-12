"""独立于剑圣评测与模型推理的 V136 多段组合技夹具。"""

import hashlib
import json
import os

import l1_local as lib
import numpy as np

from tcg_ai.v4.diagnostics.chain_frames import action_names, split_paths

OUT = lib.ROOT / "target/v5-p0-feasibility"
ACTION_VERBS = {"Play", "PlayAlt1", "PlayAlt2", "Activate1", "Activate2", "Activate3", "Move"}


def is_solved(fixture: dict, obs: dict, winner: int | None = None) -> bool:
    """按同一回合已结清的公开局面判断目标，允许不同出牌顺序或替代牌。

    Args:
        fixture: fixtures.json 中的单题。
        obs: 保留帧维度的单帧 feat4 观察。
        winner: 终局胜者的绝对席位，未终局时为 None。

    Returns:
        是否满足预先定义的结算目标或直接获胜。
    """
    if winner is not None:
        return winner == fixture["actor"]
    glob = obs["global"][0]
    if obs["frames"][0, 0] != fixture["actor"] or glob[0] != fixture["turn"]:
        return False
    if not (glob[2] and glob[3] and glob[4] == 5 and glob[5] == 0 and glob[6] == 0 and glob[8] == -1):
        return False
    # TokenKind::Battlefield，controller_is_own。固定 T5/T7 起点己方均未得分。
    hdr, dyn = obs["token_header"], obs["entity_dyn"]
    held = (hdr[:, 0] == 4) & (dyn[:, 16] == 1)
    score = int(obs["global_player"][0, 1])
    goal = fixture["goal"]
    if score < goal["points"] or int(held.sum()) < goal["fields"]:
        return False
    if "blocker" in goal:
        # 要夺取指定场且对方守军确实进弃牌堆，单独征服另一空场不算。
        if not np.any(held & (hdr[:, 4] == goal["site"])):
            return False
        rel = obs["rel_bitmask_u16"].reshape(len(hdr), len(hdr))
        defeated = (hdr[:, 0] == 10) & (hdr[:, 4] == goal["blocker"]) & (dyn[:, 8] == 0)
        if not np.any(rel[defeated][:, hdr[:, 0] == 8] & 1):
            return False
    return True


def _frame(pool):
    obs = pool.observe()
    seq = pool.legal_sequences(0, 4096)
    assert seq["exhaustive"]
    names = [n.replace("riftbound:", "") for n in action_names(obs, seq, pool.card_ids)]
    return obs, names, [p.tolist() for p in split_paths(seq)]


def _setup(pool, decks, seed, turn, blocked):
    pool.reset([(*map(pool.deck_ids.index, decks), seed)], first_seat=0)
    history = []
    site = None
    for _ in range(60):
        obs, names, paths = _frame(pool)
        t = int(obs["global"][0, 0])
        actor = int(obs["frames"][0, 0])
        if t == turn and "EndTurn" in names:
            assert actor == 0
            assert int(obs["global_player"][0, 1]) == 0
            assert bool(site) == blocked
            return history, site
        plays = [n for n in names if n.startswith("Play #5 ")]
        moves = [n for n in names if n.startswith("Move ")]
        if blocked and actor == 1 and t == 4 and plays:
            pick = plays[0]
        elif blocked and actor == 1 and t == 6 and "EndTurn" in names and site is None and moves:
            pick = moves[0]
            site = pick.split()[-1]
        elif "Pass" in names:
            pick = "Pass"
        elif "EndTurn" in names:
            pick = "EndTurn"
        else:
            pick = names[0]
        history.append(paths[names.index(pick)])
        pool.step([(0, history[-1])])
    raise ValueError("未能复现组合技起点")


def _pick(names, selector, site):
    if selector == "take":
        return next(n for n in names if n.startswith("Move ") and site in n)
    if selector.startswith("single/"):
        return next(n for n in names if n.startswith("Move ") and n.count("#") == 2 and selector[7:] in n)
    if selector.startswith("move/"):
        return [n for n in names if n.startswith("Move ")][int(selector[-1])]
    return next(n for n in names if selector in n)


def _case(pool, key, decks, seed, turn, blocker, length, scripts):
    # 只依据卡牌规则与原生可执行性选题，全程不读取策略或搜索结果。
    history, site = _setup(pool, decks, seed, turn, blocker is not None)
    if blocker is None:
        goal = {"points": 2, "fields": 2}
    else:
        goal = {
            "points": 1,
            "fields": 1,
            "site": pool.card_ids.index("riftbound:" + site),
            "blocker": pool.card_ids.index("riftbound:" + blocker),
            "site_name": site,
            "blocker_name": blocker,
        }
    fixture = {
        "id": key,
        "decks": decks,
        "seed": seed,
        "turn": turn,
        "first_seat": 0,
        "actor": 0,
        "history": history,
        "steps": length,
        "goal": goal,
        "first_moves": [],
        "alternates": [],
    }
    for selectors in scripts:
        pool.reset([(*map(pool.deck_ids.index, decks), seed)], first_seat=0)
        for move in history:
            pool.step([(0, move)])
        script = list(selectors)
        trace = []
        actions = []
        for _ in range(50):
            obs, names, paths = _frame(pool)
            if not script and "EndTurn" in names:
                assert is_solved(fixture, obs), (key, selectors, trace)
                break
            assert not is_solved(fixture, obs)
            if "Pass" in names:
                pick = "Pass"
            elif "AcceptOrPay" in names and all(n.startswith(("AcceptOrPay", "Resource")) for n in names):
                pick = "AcceptOrPay"
            elif len(names) == 1 and "EndTurn" not in names:
                pick = names[0]
            else:
                assert script, (key, names, trace)
                pick = _pick(names, script.pop(0), site)
            actor = int(obs["frames"][0, 0])
            assert actor == 0 or pick == "Pass"
            is_action = "EndTurn" in names and pick.split()[0] in ACTION_VERBS
            wire = paths[names.index(pick)]
            trace.append(
                {
                    "actor": actor,
                    "request": int(obs["frames"][0, 1]),
                    "n": len(names),
                    "name": pick,
                    "action": is_action,
                }
            )
            actions.append(wire)
            pool.step([(0, wire)])
        else:
            raise ValueError(key)
        assert not script and sum(t["action"] for t in trace) == length
        assert actions[0] not in fixture["first_moves"]
        fixture["first_moves"].append(actions[0])
        if "solution" not in fixture:
            fixture.update(solution=actions, trace=trace)
        else:
            fixture["alternates"].append({"solution": actions, "first": trace[0]["name"]})
    return fixture


def _generate(pool):
    burst = ["sprite-burst", "move/0", "single/sprite", "move/1"]
    clear = ["falling-star", "PlayAlt", "take"]
    dance = ["irelia-fervent", "discipline", "irelia-fervent", "ChooseOrder", "AcceptOrPay", "take", "DeclineOrSkip"]
    engineer = ["discipline", "reckless-innovator", "AcceptOrPay", "take", "Mode1", "DeclineOrSkip"]
    split = ["move/0", "single/lillia-fae-fawn", "move/1"]
    pit = ["sprite-fountain", "ChooseOrder", "move/0", "single/pit-crew", "DeclineOrSkip", "move/1"]
    brawl = [
        [ally, "first-mate", ally, "punch-first", ally, "take"]
        for ally in ("sett-kingpin", "fiora-victorious", "kinkou-initiate", "pit-rookie")
    ]
    return [
        _case(pool, "burst", ["shanghai-03", "budapest-16"], 702, 5, None, 3, [burst]),
        _case(
            pool,
            "clear",
            ["budapest-08", "shanghai-04"],
            702,
            7,
            "sett-kingpin",
            3,
            [clear, ["PlayAlt", "falling-star", "sett-kingpin", "sett-kingpin", "take"]],
        ),
        _case(
            pool,
            "dance",
            ["budapest-04", "budapest-07"],
            702,
            7,
            "irelia-fervent",
            3,
            [dance, ["reckless-innovator", *engineer], ["PlayAlt", *engineer]],
        ),
        _case(
            pool,
            "bloom",
            ["manila-09", "manila-16"],
            703,
            7,
            None,
            4,
            [["PlayAlt", "Activate1", *split], ["Activate1", "PlayAlt", *split]],
        ),
        _case(
            pool,
            "crew",
            ["budapest-ornn", "manila-10"],
            714,
            5,
            None,
            4,
            [["Play #28 pit-crew", *pit], ["Play #29 pit-crew", *pit]],
        ),
        _case(pool, "brawl", ["shanghai-04", "manila-10"], 706, 7, "rengar-trophy-hunter", 4, brawl),
    ]


def _verify(pool, fixture):
    for solution in [fixture["solution"], *(alt["solution"] for alt in fixture["alternates"])]:
        pool.reset([(*map(pool.deck_ids.index, fixture["decks"]), fixture["seed"])], first_seat=fixture["first_seat"])
        for move in [*fixture["history"], *solution]:
            _, _, paths = _frame(pool)
            if move not in paths:
                raise ValueError((fixture["id"], move))
            pool.step([(0, move)])
        obs, names, _ = _frame(pool)
        assert "EndTurn" in names and is_solved(fixture, obs)


def _main():
    if os.environ.get("TCG_V5_OVERLAP_PAYMENT") == "1":
        raise ValueError("夹具必须使用默认支付")
    ext = lib.local_bridge()
    pool = lib.world_pool(ext, 1)
    folded = ext.Feat4EnvPool(
        str(lib.DEFAULT_PACK_PATH), str(lib.DEFAULT_DECKS_DIR), 1, known_to_viewer=True, fold_equivalent_runes=True
    )
    fixtures = _generate(pool)
    for fixture in fixtures:
        _verify(pool, fixture)
        _verify(folded, fixture)
        print(fixture["id"], len(fixture["history"]), len(fixture["solution"]), len(fixture["first_moves"]))
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "fixtures.json"
    path.write_text(json.dumps(fixtures, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    _main()
