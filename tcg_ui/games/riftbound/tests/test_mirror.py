"""M1 推理：镜像与权威会话逐帧同步。"""

from __future__ import annotations

import pytest

from tcg_ui.games.riftbound.backend.agents.base import AgentUnavailable
from tcg_ui.games.riftbound.backend.agents.m1 import Feat4EnvMirror
from tcg_ui.games.riftbound.backend.engine.session import EngineOptions
from tcg_ui.games.riftbound.tests.conftest import make_position, play_tactical

#: 涉及 M1 镜像时必须关闭折叠，否则两套选票的候选空间不一致。
CROSS_ENGINE = EngineOptions(fold_forced_single=False, fold_equivalent_runes=False, expose_mulligan=True)


def test_mirror_follows_session(cfg, bridge, session_factory) -> None:
    """镜像按历史推进后行动方与权威会话一致。"""
    session = session_factory(options=CROSS_ENGINE)
    play_tactical(session, 40)
    mirror = Feat4EnvMirror(bridge, cfg.pack_path, cfg.tournament_decks_dir)
    mirror.sync(make_position(session, session.describe()["active_seat"]))
    assert mirror.steps == session.step_count
    assert mirror.active_actor() == int(session.describe()["active_seat"])


def test_mirror_reaches_same_winner(cfg, bridge, session_factory) -> None:
    """整局走完后镜像与权威会话的胜者一致。"""
    session = session_factory(seed=777, decks=(5, 11), first_seat=1, options=CROSS_ENGINE)
    play_tactical(session, 2000)
    desc = session.describe()
    assert desc["done"]
    mirror = Feat4EnvMirror(bridge, cfg.pack_path, cfg.tournament_decks_dir)
    mirror.sync(make_position(session, 0))
    assert mirror.winner() == int(desc["winner_seat"])


def test_mirror_incremental_sync(cfg, bridge, session_factory) -> None:
    """增量同步只推进新增的步数。"""
    session = session_factory(options=CROSS_ENGINE)
    play_tactical(session, 10)
    mirror = Feat4EnvMirror(bridge, cfg.pack_path, cfg.tournament_decks_dir)
    mirror.sync(make_position(session, 0))
    play_tactical(session, 5)
    mirror.sync(make_position(session, 0))
    assert mirror.steps == 15


def test_mirror_resyncs_after_undo(cfg, bridge, session_factory) -> None:
    """权威会话悔棋后，镜像自动重置并重放到目标步数。"""
    session = session_factory(options=CROSS_ENGINE)
    play_tactical(session, 12)
    mirror = Feat4EnvMirror(bridge, cfg.pack_path, cfg.tournament_decks_dir)
    mirror.sync(make_position(session, int(session.describe()["active_seat"])))
    assert mirror.steps == 12
    session.undo_to(4)
    mirror.sync(make_position(session, int(session.describe()["active_seat"])))
    assert mirror.steps == 4
    assert mirror.active_actor() == int(session.describe()["active_seat"])


def test_mirror_rejects_replaced_custom_deck(local_service, bridge) -> None:
    """同名牌表被另一套合法构筑覆盖后，新建和增量镜像都不得接受旧局。"""
    service = local_service
    cfg = service._cfg
    first = {**service.deck_definition("budapest-04"), "name": "同名预检"}
    replacement = {**service.deck_definition("budapest-05"), "name": first["name"]}
    slug = service.save_deck(first)["id"]
    view = service.create_match(
        {
            "mode": "hotseat",
            "deck0": slug,
            "deck1": "budapest-05",
            "first_seat": 0,
            "engine": {"fold_forced_single": False, "fold_equivalent_runes": False},
        }
    )
    session = service._get(view["match_id"]).session
    ctx = make_position(session, 0)
    mirror = Feat4EnvMirror(bridge, cfg.pack_path, cfg.merged_decks_dir)
    mirror.sync(ctx)
    assert not mirror.public_decklists
    assert service.save_deck(replacement)["id"] == slug
    for candidate in (mirror, Feat4EnvMirror(bridge, cfg.pack_path, cfg.merged_decks_dir)):
        with pytest.raises(AgentUnavailable, match="开局牌表已变化"):
            candidate.sync(ctx)
    assert service.save_deck(first)["id"] == slug
    mirror.sync(ctx)
    assert mirror.active_actor() == session.describe()["active_seat"]
