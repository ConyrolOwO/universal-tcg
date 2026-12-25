"""教练独立读牌。先展示公开库存基线，后台以同一帧的冻结观察估计整手边际概率。"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tcg_ai.games.riftbound.adapters.m1 import M1Runtime

_LOG = logging.getLogger(__name__)
_DRAWS = 1024
# 使用固定公共随机流，重看同一局面不会因发牌种子、搜索预算或异步调度抖动。
_SEED = 4281
# feat43-review 校准快照早于这些选项。只在各项均为对应类型的关闭值时兼容。
_LEGACY_DISABLED = {
    "use_deck_summary": False,
    "own_deck_only": False,
    "deck_graph": False,
    "num_syn_bits": 0,
    "syn_entity_scalars": 0,
    "transition_dim": 0,
    "value_head_residual_dim": 0,
}

# 精确枚举历史已发布快照对应的字段省略集，拒绝任意非法部分缺失。
_LEGACY_OMITTED_SETS: tuple[tuple[str, ...], ...] = (
    ("value_head_residual_dim",),
    ("use_deck_summary",),
    ("use_deck_summary", "value_head_residual_dim"),
    (
        "use_deck_summary",
        "own_deck_only",
        "deck_graph",
        "num_syn_bits",
        "syn_entity_scalars",
        "transition_dim",
    ),
    tuple(_LEGACY_DISABLED),
)


def hypergeom_prob(k: float, n: float, h: float) -> float:
    """精确整手超几何：至少持有 1 张的概率。

    Args:
        k: 牌库中该牌的剩余张数。
        n: 未知牌总数。
        h: 对手手牌数。

    Returns:
        概率（0 到 1）。
    """
    ki, ni, hi = round(k), round(n), round(h)
    if ki <= 0 or hi <= 0 or ni <= 0:
        return 0.0
    if ki >= ni or hi > ni - ki:
        return 1.0
    return 1.0 - (math.comb(ni - ki, hi) / math.comb(ni, hi))


def _matches_legacy_config(actual: str | None, current: str) -> bool:
    """从当前配置重建受支持的历史序列化结果，拒绝任意组合的字段缺失。"""
    config = json.loads(current)
    for key, disabled in _LEGACY_DISABLED.items():
        value = config.get(key)
        if type(value) is not type(disabled) or value != disabled:
            return False
    for omitted in _LEGACY_OMITTED_SETS:
        historical = {key: value for key, value in config.items() if key not in omitted}
        if actual == json.dumps(historical, sort_keys=True, separators=(",", ":")):
            return True
    return False


def _load_calibrated(path: Path, model: Any, card_ids_sha: str, emb_sha: str) -> Any:
    """严格校验当前格式或精确匹配的旧读牌配置。全程只读原文件。"""
    import torch
    from safetensors import safe_open

    from tcg_ai.common.checkpoint.weights import _belief_metadata, _belief_parameters

    expected = _belief_metadata(model, card_ids_sha, emb_sha)
    with safe_open(path, framework="pt", device="cpu") as reader, torch.no_grad():
        meta = reader.metadata() or {}
        if set(meta) != {*expected, "temperature"}:
            raise ValueError("unexpected belief metadata")
        for key, value in expected.items():
            if meta[key] == value:
                continue
            if key == "belief_config_json" and _matches_legacy_config(meta[key], value):
                continue
            raise ValueError(f"belief metadata mismatch: {key}")
        temperature = float(meta.get("temperature", "nan"))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("invalid belief temperature")
        params = _belief_parameters(model)
        if set(params) != set(reader.keys()):
            raise ValueError("unexpected belief parameters")
        tensors = {name: reader.get_tensor(name) for name in params}
        for name, param in params.items():
            tensor = tensors[name]
            if tensor.shape != param.shape or tensor.dtype != param.dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"invalid belief parameter: {name}")
        for name, param in params.items():
            param.copy_(tensors[name])
        model.temperature = temperature
    return model.eval().requires_grad_(False)


def _printed_cost(features: np.ndarray, resources: dict[str, int], showdown: bool) -> tuple[str, bool | None]:
    # pack_store.rs::write_struct_features 冻结的静态列。此处只估算牌面费用，
    # 不使用对手真实候选列表，也不假设窗口、目标、费用折扣或额外条件已满足。
    if not features[0]:
        return "", None
    energy, power = round(float(features[1]) * 12), round(float(features[2]) * 6)
    label = f"{energy}费" + (f"/{power}力" if power else "")
    if not resources:
        return label, None
    if energy > resources["available_resources"] + (resources["dialect14"] if showdown else 0):
        return label, False
    # feat4 的费用特征有饱和上限，不能由截断值断言一定付得起。
    if energy >= 12 or power >= 6:
        return label, None
    if power == 0:
        return label, True
    domains = np.flatnonzero(features[4:10])
    if not len(domains):
        return label, None
    # V136 六色符文每枚只有一个领域。横置过的符文仍可回收支付符能。
    available = sum(resources[f"dialect{i}"] + resources[f"dialect{i + 6}"] for i in domains)
    if features[17]:
        available += resources["dialect12"]  # 法术专用
    elif features[18]:
        available += resources["dialect13"]  # 装备专用
    return label, available >= power


def _rank(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda row: (-row["prob"], row["card_id"]))


@dataclass(frozen=True)
class HandEstimate:
    """当前视角的即时结果与可选的后台计算

    Attributes:
        rows: 每个候选牌种在未公开手牌中至少出现一次的概率。
        meta: 数据来源、状态、样本数及公开的手牌张数。
    """

    rows: list[dict]
    meta: dict
    _predict: Callable[[], dict[str, float]] | None = field(default=None, repr=False)

    def refine(self) -> tuple[list[dict], dict]:
        """仅用已冻结的公开信息在 CPU 上估计手牌概率

        Returns:
            独立预测结果和状态。权重或推理异常时保留原始基线并说明原因。
        """
        if self._predict is None:
            return self.rows, self.meta
        try:
            by_card = self._predict()
            rows = [dict(row, prob=by_card[row["card_id"]], source="model") for row in self.rows]
            return _rank(rows), dict(self.meta, state="ready", reason="", draws=_DRAWS)
        except Exception:
            _LOG.warning("独立读牌失败，保留超几何基线", exc_info=True)
            return self.rows, dict(self.meta, state="baseline", reason="读牌权重校验或推理失败")


class HandReader:
    """M1 教练的公开视角读牌器

    Args:
        runtime: 共享的卡表和统一内核运行时。策略模型与读牌模型独立。
    """

    def __init__(self, runtime: M1Runtime) -> None:
        self._runtime = runtime
        self._lock = Lock()
        self._net = None

    def _model(self) -> Any:
        import torch

        from tcg_ai.common.models.belief_net import BeliefNet

        with self._lock:
            if self._net is None:
                runtime = self._runtime
                with runtime._lock:
                    runtime._ensure_card_table()
                with torch.random.fork_rng(devices=[]):
                    model = BeliefNet(runtime._card_table).cpu()
                self._net = _load_calibrated(runtime._cfg.belief_path, model, runtime._card_ids_sha, runtime._emb_sha)
            return self._net

    def _marginals(self, obs: dict, spec: Any, slugs: tuple[str, ...]) -> dict[str, float]:
        import torch

        from tcg_ai.common.features.batch import adapt_batch

        model = self._model()
        with torch.inference_mode():
            batch = adapt_batch(obs, device="cpu", config=model.config)
            memory = model.encode(batch, [spec])
            (probs,) = model.marginals(memory, [spec], draws=_DRAWS, seed=_SEED)
        if not np.isfinite(probs).all() or np.any(probs < 0) or np.any(probs > 1):
            raise ValueError("invalid hand probabilities")
        return {slug: float(p) for slug, p in zip(slugs, probs, strict=True)}

    def prepare(self, pool: Any, *, mulligan: bool) -> HandEstimate:
        """在镜像锁内提取当前公开帧并计算超几何基线

        Args:
            pool: 同步到该局面的单槽 feat4 镜像。
            mulligan: 当前是否处于换牌阶段。

        Returns:
            公开库存基线和可供异步执行的独立计划。闭表不推测对手构筑。
        """
        meta = dict(state="unavailable", reason="", hand_size=0, draws=0)
        try:
            return self._prepare(pool, mulligan, meta)
        except Exception:
            _LOG.warning("公开读牌帧无法解析", exc_info=True)
            return HandEstimate([], dict(meta, state="unavailable", reason="公开牌池不可用"))

    def _prepare(self, pool: Any, mulligan: bool, meta: dict) -> HandEstimate:
        from tcg_ai.common.features.batch import FEAT4_COLUMNS
        from tcg_ai.common.features.contracts import CARD_ID_OFFSET

        raw = pool.observe()
        (frame,) = raw["frames"]
        if frame[FEAT4_COLUMNS["frames"].index("opp_decklist_visibility")] != 0:
            return HandEstimate([], dict(meta, reason="闭表未公开对手构筑"))
        (other,) = [row for row in raw["global_player"] if row[0] == 0]
        player = dict(zip(FEAT4_COLUMNS["global_player"], map(int, other), strict=True))
        hand = player["hidden_hand_count"]
        meta.update(hand_size=hand, total_hand_size=player["hand_count"], concealed=player["concealed_count"])
        if hand == 0:
            return HandEstimate([], dict(meta, state="empty", reason="对手没有未公开手牌"))
        inventory = sorted((int(card), int(n)) for index, card, n in raw["opp_pool"] if index == 0)
        size = sum(n for _, n in inventory)
        if not 0 < hand <= size or len(dict(inventory)) != len(inventory) or any(n <= 0 for _, n in inventory):
            return HandEstimate([], dict(meta, reason="公开牌池与手牌数不符"))
        runtime = self._runtime
        ids = runtime._card_ids or pool.card_ids
        features = pool.card_struct_features()
        showdown = raw["global"][0, FEAT4_COLUMNS["global"].index("showdown_site")] >= 0
        rows = []
        for card, count in inventory:
            if not 0 <= card < len(ids):
                raise ValueError("invalid feat4 card definition")
            # spec 与 opp_pool 存的是原生定义号。仅冻结的结构张量带保留行。
            slug = ids[card]
            static = features[card + CARD_ID_OFFSET]
            cost, affordable = _printed_cost(static, {} if mulligan else player, showdown)
            p = hypergeom_prob(count, size, hand)
            rows.append(
                dict(
                    card_id=slug,
                    name=runtime.name_of(slug, slug),
                    remaining=count,
                    prob=p,
                    hypergeom=p,
                    affordable=affordable,
                    response=bool(static[58]),
                    cost=cost,
                    source="baseline",
                )
            )
        meta.update(state="baseline", inventory_size=size)
        rows = _rank(rows)
        if mulligan:
            return HandEstimate(rows, dict(meta, reason="换牌期仅展示超几何基线"))
        path = runtime._cfg.belief_path
        if path is None or not path.is_file():
            return HandEstimate(rows, dict(meta, reason="未启用读牌模型" if path is None else "未找到读牌权重"))
        try:
            spec, _ = runtime._bridge.Feat4MctsBatchSearch.belief_plan(pool, 0)
            if spec.hand_size != hand or spec.public_totals is None or list(spec.inventory) != inventory:
                raise ValueError("inconsistent public inventory")
            slugs = tuple(ids[card] for card in spec.card_ids)
            # Rust 返回的 spec 自持有物理约束，不保留环境引用。观察也取独立副本。
            obs = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in raw.items()}
        except Exception:
            _LOG.warning("无法建立公开读牌计划，保留超几何基线", exc_info=True)
            return HandEstimate(rows, dict(meta, reason="读牌计划不可用"))
        return HandEstimate(rows, dict(meta, state="pending"), lambda: self._marginals(obs, spec, slugs))
