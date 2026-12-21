"""启动仅监听本机的符文战场候选工作台"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

from tcg_ui.games.riftbound.backend.agents.registry import AgentRegistry
from tcg_ui.games.riftbound.backend.bridge import load_bridge
from tcg_ui.games.riftbound.backend.catalog import CardCatalog
from tcg_ui.games.riftbound.backend.config import STATIC_ROOT, WorkbenchConfig, load_config
from tcg_ui.games.riftbound.backend.engine.decks import DeckStore
from tcg_ui.games.riftbound.backend.http.server import WorkbenchHandler, WorkbenchServer
from tcg_ui.games.riftbound.backend.runtime.events import EventBus
from tcg_ui.games.riftbound.backend.runtime.jobs import JobRunner
from tcg_ui.games.riftbound.backend.service import MatchService


def build_service(
    host: str | None = None, port: int | None = None, warmup: bool = True, *, no_ai: bool = False
) -> tuple[MatchService, JobRunner, WorkbenchConfig]:
    """组装全部组件并返回对局服务。

    Args:
        host: 监听地址。
        port: 监听端口。
        warmup: 是否预加载默认模型。
        no_ai: 仅开放本机手控。

    Returns:
        `(对局服务, 作业队列, 运行配置)`。
    """
    cfg = load_config(no_ai=no_ai)
    cfg = replace(cfg, host=host or cfg.host, port=cfg.port if port is None else port)
    if cfg.host != "127.0.0.1" or cfg.port == 8781 or not 0 <= cfg.port <= 65535:
        raise ValueError("候选服务须监听 IPv4 回环地址并避开原服务端口")
    bridge = load_bridge(cfg)
    catalog = CardCatalog(cfg.zh_catalog_path, cfg.catalog_db)
    decks = DeckStore(cfg.tournament_decks_dir, cfg.workbench_dir)
    decks.refresh()
    if cfg.ai_enabled and cfg.device == "cpu" and "OMP_NUM_THREADS" not in os.environ:
        import torch

        # 单局推理以小批次为主，多线程调度会耗尽逐步搜索时限。
        torch.set_num_threads(1)
    registry = AgentRegistry(cfg, bridge, catalog, cfg.merged_decks_dir)
    if warmup and cfg.ai_enabled:
        registry.warmup(registry.default_id())
    jobs = JobRunner(max_workers=3)
    events = EventBus()
    personas = cfg.personas_path.read_text(encoding="utf-8") if cfg.personas_path.is_file() else ""
    service = MatchService(cfg, bridge, catalog, registry, decks, jobs, events, personas)
    return service, jobs, cfg


def main(argv: list[str] | None = None) -> None:
    """命令行入口。

    Args:
        argv: 参数列表，缺省取 `sys.argv[1:]`。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="符文战场通用对战工作台")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--no-warmup", action="store_true", help="跳过默认模型预加载")
    parser.add_argument("--no-ai", action="store_true", help="仅启用本机双人对战，不加载推理资源")
    args = parser.parse_args(argv)
    service, jobs, cfg = build_service(args.host, args.port, not args.no_warmup, no_ai=args.no_ai)
    server = WorkbenchServer((cfg.host, cfg.port), WorkbenchHandler)
    server.service = service
    server.catalog = service._catalog  # noqa: SLF001  # 同包内装配
    server.cfg = cfg
    server.jobs = jobs
    server.static_root = STATIC_ROOT
    print(f"Riftbound Workbench · http://{cfg.host}:{server.server_port}/", flush=True)
    print(f"内核 {cfg.release_sha}，默认选手 {service._registry.default_id()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
