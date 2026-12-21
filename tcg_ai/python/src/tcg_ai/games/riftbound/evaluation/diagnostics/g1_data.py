"""本地 G1 小样本的公开输入与冻结资产。"""

import json
from dataclasses import dataclass

import numpy as np
from safetensors import safe_open

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.common.checkpoint.weights import load_v4_inference_safetensors
from tcg_ai.common.features.batch import adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.inference.policy import enumerate_actions
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.policy import V4Model
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_bench import MODEL
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import PREVIOUS
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_runner import _asset

OUT = lib.ROOT / "target/v5-g0-g1-bundle"
HOLD = OUT / "g1_holdout"


def dump(path, data):
    """只写入本轮目录，禁止 NaN、无穷大和无意跨轮写入。"""
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def make_pool(ext, *, variant="base", deck=False, closed=False, privileged=False):
    """选择只读赛制牌表及用于配对的冻结场地变体。"""
    decks = lib.DEFAULT_DECKS_DIR if variant == "base" else PREVIOUS / "decks" / variant
    return ext.Feat4EnvPool(
        str(lib.DEFAULT_PACK_PATH),
        str(decks),
        1,
        known_to_viewer=not closed,
        enable_privileged=privileged,
        use_deck_summary=deck,
    )


class Assets:
    """同一份权重、配置、卡文投影底座与白名单。"""

    def __init__(self, ext):
        pool = make_pool(ext)
        self.table = load_aligned_card_features(
            pool.card_ids, lib.DEFAULT_EMB_PATH, struct_features=pool.card_struct_features()
        )
        self.meta = dict(
            card_ids_sha256=compute_card_ids_sha256(pool.card_ids), embedding_sha256=self.table.embedding_sha256
        )
        self.digest = dict(
            model=_asset(MODEL),
            pack=_asset(lib.DEFAULT_PACK_PATH),
            embedding=_asset(lib.DEFAULT_EMB_PATH),
            dll=_asset(ext.__file__),
        )
        assert self.digest["model"].startswith("b912a25d4a97") and self.digest["pack"].startswith("8f59d925655f")

    def load(self, deck=False, path=MODEL):
        """每次从源权重重新加载，可在原配置上显式开启门控。"""
        with safe_open(path, framework="pt") as f:
            cfg = json.loads(f.metadata()["model_config_json"])
        cfg.update(buckets=tuple(cfg["buckets"]), use_deck_summary=deck)
        net = V4Model(V4ModelConfig(**cfg), self.table)
        return load_v4_inference_safetensors(path, net, **self.meta)


@dataclass
class Frame:
    """仅保留公开可见观察和原生路径，标注独立存储。"""

    obs: dict
    seqs: dict
    offsets: np.ndarray
    masks: dict
    paths: list
    names: list

    def inputs(self, net):
        """将单帧内所有动作放入同一分母。"""
        return (
            adapt_batch(self.obs, device=next(net.parameters()).device, config=net.config),
            self.seqs,
            self.offsets,
            self.masks,
        )


def frame(pool):
    """精确枚举当前请求，保留指针作用域。"""
    obs = pool.observe()
    seqs, offsets, masks = enumerate_actions(pool, obs)
    paths = [p.tolist() for p in split_paths(seqs)]
    return Frame(obs, seqs, offsets, masks, paths, action_names(obs, seqs, pool.card_ids))
