"""符文战场的原生桥与隔离工作台夹具"""

from __future__ import annotations

from typing import Any

import pytest

from ..backend.agents.trusted import TrustedPosition
from ..backend.bridge import load_bridge
from ..backend.catalog import CardCatalog
from ..backend.config import WorkbenchConfig, load_config
from ..backend.engine.session import EngineOptions, EngineSession


@pytest.fixture(scope="session")
def cfg(tmp_path_factory: pytest.TempPathFactory) -> WorkbenchConfig:
    """工作台配置。"""
    with pytest.MonkeyPatch.context() as env:
        env.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path_factory.mktemp("workbench")))
        return load_config()


@pytest.fixture(scope="session")
def bridge(cfg: WorkbenchConfig) -> Any:
    """统一内核模块。"""
    return load_bridge(cfg)


@pytest.fixture(scope="session")
def catalog(cfg: WorkbenchConfig) -> CardCatalog:
    """卡表。"""
    return CardCatalog(cfg.zh_catalog_path, cfg.catalog_db)


@pytest.fixture
def session_factory(cfg: WorkbenchConfig, bridge: Any) -> Any:
    """创建直接读赛事卡组目录的会话（不经过合并目录）。"""

    def make(
        seed: int = 12345,
        decks: tuple[int, int] = (0, 1),
        first_seat: int = 0,
        options: EngineOptions | None = None,
    ) -> EngineSession:
        return EngineSession(
            bridge,
            cfg.pack_path,
            cfg.tournament_decks_dir,
            decks,
            seed,
            first_seat,
            options or EngineOptions(expose_mulligan=True),
        )

    return make


def make_position(session: EngineSession, seat: int) -> TrustedPosition:
    """按会话当前状态构造局面引用。

    Args:
        session: 权威会话。
        seat: 行动席位。

    Returns:
        局面引用。
    """
    return TrustedPosition(
        deck_indices=session.deck_indices,
        seed=session.seed,
        first_seat=session.first_seat,
        options=session.options,
        history=tuple(session.history),
        step=session.step_count,
        acting_seat=seat,
        session=session,
    )


def play_tactical(session: EngineSession, steps: int) -> None:
    """用战术教师推进若干步。

    Args:
        session: 权威会话。
        steps: 步数。
    """
    for _ in range(steps):
        desc = session.describe()
        if desc.get("done"):
            return
        raw = session.pool.select_tactical_actions(0.0, 0.0)[0]
        session.apply((str(raw[0]), raw[1]))


@pytest.fixture
def local_service(tmp_path, monkeypatch):
    """在临时用户目录装配纯双人服务"""
    from ..backend.__main__ import build_service

    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path))
    service, jobs, _ = build_service("127.0.0.1", 0, warmup=False, no_ai=True)
    try:
        yield service
    finally:
        service.shutdown()
        jobs.shutdown()
