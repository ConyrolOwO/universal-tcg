"""符文战场 M1 公开权重、卡表和读牌模型"""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from tcg_ai.games.riftbound.adapters.hand import HandReader


class InferenceAssets(Protocol):
    """模型运行所需的只读配置

    Attributes:
        pack_path: 规则包。
        tournament_decks_dir: 赛事构筑目录。
        embeddings_path: 卡文向量文件。
        embeddings_meta_path: 与向量逐行对应的索引。
        belief_path: 可选的读牌权重。
        device: 推理设备。
    """

    pack_path: Path
    tournament_decks_dir: Path
    embeddings_path: Path
    embeddings_meta_path: Path
    belief_path: Path | None
    device: str


class M1Runtime:
    """复用 M1 公开模型与对齐的卡表向量"""

    def __init__(self, cfg: InferenceAssets, bridge: Any, name_of: Any) -> None:
        """初始化共享运行时（卡表与模型按首次推理延迟加载）。

        Args:
            cfg: 工作台配置。
            bridge: 统一内核模块。
            name_of: 卡牌取名函数 `(card_id, fallback) -> str`。
        """
        self._cfg = cfg
        self._bridge = bridge
        self.name_of = name_of
        import torch

        self.device = torch.device(cfg.device)
        self._card_ids: list[str] | None = None
        self._card_table: Any = None
        self._card_ids_sha = ""
        self._emb_sha = ""
        self._models: dict[str, Any] = {}
        self._lock = Lock()
        self.inference_lock = Lock()
        self.hand_reader = HandReader(self)

    def _ensure_card_table(self) -> None:
        """按需构造对齐的 M1 卡牌嵌入与结构特征表（调用方需持锁）。"""
        if self._card_table is not None:
            return
        from tcg_ai.common.features.card_table import load_aligned_card_features  # noqa: PLC0415
        from tcg_ai.common.features.contracts import compute_card_ids_sha256  # noqa: PLC0415

        meta = self._bridge.Feat4EnvPool(
            str(self._cfg.pack_path),
            str(self._cfg.tournament_decks_dir),
            1,
            known_to_viewer=True,
        )
        self._card_ids = list(meta.card_ids)
        struct_features = meta.card_struct_features()
        del meta
        table = load_aligned_card_features(
            self._card_ids,
            self._cfg.embeddings_path,
            self._cfg.embeddings_meta_path,
            struct_features=struct_features,
            fallback_emb_dim=1024,
        )
        if not table.embedding_sha256:
            raise ValueError("M1 需要发行清单中核验过的卡文向量")
        self._card_table = table
        self._card_ids_sha = compute_card_ids_sha256(self._card_ids)
        self._emb_sha = table.embedding_sha256

    def model(self, weights_path: Path) -> Any:
        """按权重路径读取并缓存冻结的 M1 公开模型。

        Args:
            weights_path: `.inference.safetensors` 推理权重路径。

        Returns:
            置于目标设备且处于 `eval()` 状态的 `V4Model`。
        """
        key = str(weights_path)
        with self._lock:
            cached = self._models.get(key)
            if cached is not None:
                return cached
            self._ensure_card_table()
            from tcg_ai.common.checkpoint.weights import build_v4_model_from_safetensors

            net = build_v4_model_from_safetensors(weights_path, self._card_table, device=self.device)
            self._models[key] = net
            return net
