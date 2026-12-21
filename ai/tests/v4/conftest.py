"""仅供 V4 使用的实包夹具和按 Rust 列契约构造的可控图。"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="session")
def ext():
    """加载独立工作树的真实 PyO3 扩展并校验两代 ABI"""
    name = "_tcg_ai_bridge"
    bridge = _ROOT / "crates/tcg-ai-bridge/target"
    dll = next((p for mode in ("release", "debug") if (p := bridge / mode / f"{name}.dll").is_file()), None)
    if explicit := os.environ.get("TCG_FEAT4_EXTENSION"):
        dll = Path(explicit).resolve(strict=True)
    if dll is not None and ("TCG_FEAT4_EXTENSION" in os.environ or sys.platform == "win32"):
        loader = importlib.machinery.ExtensionFileLoader(name, str(dll))
        spec = importlib.util.spec_from_loader(name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
    else:
        module = importlib.import_module(name)
    assert (module.FEAT_ABI_VERSION, module.FEAT4_ABI_VERSION) == ("feat3", "feat4")
    return module


@pytest.fixture(scope="session")
def pack_path() -> str:
    """返回签名 V136 验证卡包的绝对路径"""
    name = "riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak"
    default = Path(os.environ.get("TCG_DATA_DIR", _ROOT / "assets")) / "packs/riftbound" / name
    return os.environ.get("TCG_RIFTBOUND_V136_PACK") or os.environ.get("TCG_PACK_PATH") or str(default)


@pytest.fixture(scope="session")
def decks_dir() -> str:
    """返回真实赛事构筑目录"""
    return str(_ROOT / "tcg_database/games/riftbound/decks/tournament")


@pytest.fixture
def make_model():
    """返回固定种子的零卡文底座 Tiny 模型工厂"""
    from tcg_ai.embeddings import load_aligned_card_features
    from tcg_ai.v4.config import V4ModelConfig
    from tcg_ai.v4.model import V4Model

    def build(num_cards: int, seed: int = 42):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            table = load_aligned_card_features([str(i) for i in range(num_cards)], fallback_emb_dim=1024)
            return V4Model(V4ModelConfig.tiny(), table)

    return build


def _bucket(n: int) -> int:
    return next((b for b in (64, 128, 192, 256) if n <= b), n)


@pytest.fixture
def packed_world():
    """返回单帧图工厂，复刻 Rust 的三头、单页和溢出归属布局"""
    from tcg_ai.v4.batch import FEAT4_COLUMNS

    def build(n: int = 12, request: int = 71, viewer: int = 0):
        assert n >= 6
        unsigned = {"frames", "pages", "page_keys", "bucket_counts"}
        obs = {
            key: np.empty((0, len(cols)), dtype=np.uint64 if key in unsigned else np.int64)
            for key, cols in FEAT4_COLUMNS.items()
            if key != "symbols"
        }
        obs["abi"] = "feat4"
        obs["global"] = np.zeros((1, 19), dtype=np.int64)
        obs["global"][0, [0, 1, 2, 3, 6, 8, 9, 10]] = [4, 1, 1, 1, 2, -1, -1, -1]
        obs["global_player"] = np.zeros((2, 33), dtype=np.int64)
        obs["global_player"][:, :5] = [[1, 7, 8, 1, 1], [0, 4, 8, 4, 0]]
        header = np.zeros((n, 5), dtype=np.int64)
        header[:3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
        header[3:5] = [[11, 1, 1, 0, 3], [11, 1, 1, 1, 4]]
        header[5:, 0] = 10
        header[5:, 4] = np.arange(5, n) % 13
        obs["token_header"] = header
        entity = np.zeros((n, 39), dtype=np.int64)
        entity[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
        entity[:, 38] = 1
        entity[3:5, 14] = 1
        entity[3:5, 5] = [1, 2]
        entity[5:, 0] = np.arange(n - 5) % 13
        obs["entity_dyn"] = entity
        obs["rel_bitmask_u16"] = np.zeros(n * n, dtype=np.uint16)
        keys, pages = [], []
        for start in range(3, n, 253):
            indices = [0, 1, 2, *range(start, min(start + 253, n))]
            pages.append([0, len(keys), len(indices), _bucket(len(indices))])
            keys.extend([viewer, request, i, int(start == 3 or i >= 3)] for i in indices)
        obs["page_keys"] = np.asarray(keys, dtype=np.uint64)
        obs["pages"] = np.asarray(pages, dtype=np.uint64)
        obs["bucket_counts"] = np.array([[_bucket(n), 1]], dtype=np.uint64)
        obs["frames"] = np.array([[viewer, request, 0, 0, n, n, _bucket(n), 0, 0, len(pages)]], dtype=np.uint64)
        return obs

    return build
