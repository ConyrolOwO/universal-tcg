"""仅保存 feat4 公开推理权重，严格绑定模型配置、卡牌顺序与外置卡表。"""

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tcg_ai.common.features.card_table import CardFeatureTable
from tcg_ai.common.features.contracts import CARD_ID_OFFSET, compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.models.belief_net import BeliefNet
from tcg_ai.common.models.config import FEAT4_ABI_VERSION, V4ModelConfig
from tcg_ai.common.models.policy import V4Model

_GATE = "encoder.deck_gate"
_FEATURE_FIELDS = ("num_syn_bits", "syn_entity_scalars", "deck_graph", "transition_dim")
_ADDITIVE_FIELDS = (*_FEATURE_FIELDS, "value_head_residual_dim")
_ACTION_RULES_KEYS = ("fold_equivalent_runes", "payment_version", "suppress_basic_runes")


def _normalize_action_rules(rules: Feat4Rules | Mapping[str, Any]) -> dict[str, bool | int]:
    """将动作规则规范化为持久化校验所需的最小三元组字典"""
    if isinstance(rules, Feat4Rules):
        raw: Mapping[str, Any] = rules.metadata()
    elif isinstance(rules, Mapping):
        raw = rules
    else:
        raise ValueError("action_rules must be Feat4Rules or a mapping")
    missing = [key for key in _ACTION_RULES_KEYS if key not in raw]
    if missing:
        raise ValueError(f"action_rules missing required keys: {missing}")
    fold = raw["fold_equivalent_runes"]
    pv = raw["payment_version"]
    suppress = raw["suppress_basic_runes"]
    if type(fold) is not bool or type(suppress) is not bool:
        raise ValueError("fold_equivalent_runes and suppress_basic_runes must be boolean")
    if type(pv) is not int or pv not in (0, 1, 2):
        raise ValueError("payment_version must be 0, 1 or 2")
    return {
        "fold_equivalent_runes": fold,
        "payment_version": pv,
        "suppress_basic_runes": suppress,
    }


def _parse_action_rules_json(raw: str) -> dict[str, bool | int]:
    """解析并校验 safetensors 元数据中的 `action_rules_json`"""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid feat4 metadata: action_rules_json") from exc
    if not isinstance(parsed, dict) or set(parsed.keys()) != set(_ACTION_RULES_KEYS):
        raise ValueError("invalid feat4 metadata: action_rules_json")
    return _normalize_action_rules(parsed)


def read_action_rules_from_safetensors(path: str | Path) -> dict[str, bool | int] | None:
    """从公开推理 safetensors 元数据读取已绑定的动作支付规则

    Args:
        path: 公开推理 `.safetensors` 文件路径。

    Returns:
        含 `payment_version`、`suppress_basic_runes`、`fold_equivalent_runes` 的字典；
        旧版未写入 `action_rules_json` 的权重返回 `None`。

    Raises:
        ValueError: 元数据中存在损坏或非法的 `action_rules_json`。
    """
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
    raw = meta.get("action_rules_json")
    if raw is None:
        return None
    return _parse_action_rules_json(raw)


def validate_action_rules_match(
    path: str | Path,
    rules: Feat4Rules | Mapping[str, Any],
    *,
    strict: bool = False,
) -> dict[str, bool | int] | None:
    """核验推理权重内嵌动作规则与当前评测/推理配置一致，阻断静默失配

    Args:
        path: 公开推理 `.safetensors` 文件路径。
        rules: 当前评测或推理所用的 `Feat4Rules` 或规则字典。
        strict: 为 `True` 时拒绝缺少 `action_rules_json` 的旧权重；默认 `False` 兼容历史权重。

    Returns:
        校验通过时返回权重内嵌规则字典；旧权重未记录且 `strict=False` 时返回 `None`。

    Raises:
        ValueError: 权重内嵌规则与当前运行规则不一致，或 `strict=True` 时权重缺少规则元数据。
    """
    expected = _normalize_action_rules(rules)
    embedded = read_action_rules_from_safetensors(path)
    if embedded is None:
        if strict:
            raise ValueError(f"checkpoint lacks action_rules_json metadata: {path}")
        return None
    if embedded != expected:
        raise ValueError(
            f"action_rules mismatch for {path}: checkpoint expects {embedded}, but current run uses {expected}"
        )
    return embedded


def _inference_config(cfg: V4ModelConfig, *, legacy: bool = False) -> dict:
    config = asdict(cfg)
    if legacy or not config["own_deck_only"]:
        del config["own_deck_only"]
    if legacy or not config["use_deck_summary"]:
        del config["use_deck_summary"]
    if not cfg.value_head_residual_dim:
        del config["value_head_residual_dim"]
    # 关闭扩展时保持 V4–V6 的 model_config_json 逐字节不变，开启任一扩展则写全四个字段。
    if not cfg.num_syn_bits and not cfg.transition_dim:
        for key in _FEATURE_FIELDS:
            del config[key]
    return config


def _config_json(model: V4Model, *, legacy: bool = False) -> str:
    return json.dumps(_inference_config(model.config, legacy=legacy), sort_keys=True, separators=(",", ":"))


def _check_digest(name: str, value: str | None) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"expected lowercase SHA-256 digest: {name}")


def _check_inference_metadata(meta: dict[str, str], config: V4ModelConfig) -> None:
    # 旧权重缺省只允许 feat4。完整版本列表必须与配置一致，包括顺序和重复项。
    try:
        features = json.loads(meta["feature_set"]) if "feature_set" in meta else [FEAT4_ABI_VERSION]
    except json.JSONDecodeError as exc:
        raise ValueError("invalid feat4 metadata: feature_set") from exc
    if features != config.feature_set:
        raise ValueError("feat4 metadata mismatch: feature_set")
    if "parent_sha256" in meta:
        _check_digest("parent_sha256", meta["parent_sha256"])
    for name in ("card_ids_sha256", "embedding_sha256", "card_table_sha256"):
        _check_digest(name, meta.get(name))
    if "card_ids_json" in meta:
        ids = json.loads(meta["card_ids_json"])
        if not isinstance(ids, list) or not all(isinstance(card, str) for card in ids):
            raise ValueError("invalid card_ids_json")
        if compute_card_ids_sha256(ids) != meta["card_ids_sha256"]:
            raise ValueError("card_ids_json does not match card_ids_sha256")
    if "action_rules_json" in meta:
        _parse_action_rules_json(meta["action_rules_json"])


def _hot_start(model: V4Model, metadata: dict[str, str]) -> bool:
    # 只允许精确的旧配置升到开启模式，带门控的检查点必须携带训练后的参数。
    return model.config.use_deck_summary and metadata.get("model_config_json") == _config_json(model, legacy=True)


def _metadata(model: V4Model, card_ids_sha256: str, embedding_sha256: str) -> dict[str, str]:
    if not isinstance(model, V4Model) or model.feat_abi_version != FEAT4_ABI_VERSION:
        raise ValueError("expected a feat4 public V4Model")
    _check_digest("card_ids_sha256", card_ids_sha256)
    _check_digest("embedding_sha256", embedding_sha256)
    # 加验实际加载的结构槽和向量，避免仅凭同名元数据接受不同底座。
    table = model.encoder.tokens.card_table.detach().cpu().contiguous().view(torch.uint8).numpy()
    return {
        "feat_abi_version": FEAT4_ABI_VERSION,
        "model_config_json": _config_json(model),
        "card_ids_sha256": card_ids_sha256,
        "embedding_sha256": embedding_sha256,
        "card_table_sha256": hashlib.sha256(table).hexdigest(),
    }


def _public(model: V4Model) -> dict[str, torch.Tensor]:
    # 仅从两个公开子树取参数。named_parameters 自动去重共享动词，不导出任何 buffer。
    if model.decoder.verb_embedding is not model.encoder.tokens.verb_embedding:
        raise ValueError("feat4 requires shared verb prototypes")
    public = torch.nn.ModuleDict({"encoder": model.encoder, "decoder": model.decoder})
    return dict(public.named_parameters())


def save_v4_inference_safetensors(
    path: str | Path,
    model: V4Model,
    *,
    card_ids_sha256: str,
    embedding_sha256: str,
    card_ids: Sequence[str] | None = None,
    parent_sha256: str | None = None,
    action_rules: Feat4Rules | Mapping[str, Any] | None = None,
) -> None:
    """以同目录原子替换方式导出公开网络和可核验的 feat4 元数据

    Args:
        path: 目标 safetensors 文件。
        model: 公开策略和价值网。
        card_ids_sha256: 有序卡牌标识摘要。
        embedding_sha256: 外置卡文文件摘要，零底座采用向量内容摘要。
        card_ids: 可选的有序卡牌标识列表，写入后支持跨扩卡卡包的按名零样本加载。
        parent_sha256: 可选的父权重文件摘要。特征版本由当前模型配置自动生成。
        action_rules: 可选的训练动作与支付规则（写入 `action_rules_json` 供评测启动强校验）。

    Raises:
        ValueError: 模型、哈希、卡牌清单、动作规则或参数无效。
    """
    metadata = _metadata(model, card_ids_sha256, embedding_sha256)
    metadata["feature_set"] = json.dumps(model.config.feature_set, separators=(",", ":"))
    if parent_sha256 is not None:
        _check_digest("parent_sha256", parent_sha256)
        metadata["parent_sha256"] = parent_sha256
    if card_ids is not None:
        ordered = [str(cid) for cid in card_ids]
        if compute_card_ids_sha256(ordered) != card_ids_sha256:
            raise ValueError("card_ids does not match card_ids_sha256")
        metadata["card_ids_json"] = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
    if action_rules is not None:
        normalized_rules = _normalize_action_rules(action_rules)
        metadata["action_rules_json"] = json.dumps(normalized_rules, sort_keys=True, separators=(",", ":"))
    tensors = {key: p.detach().cpu().contiguous() for key, p in _public(model).items()}
    if any(not torch.isfinite(x).all() for x in tensors.values()):
        raise ValueError("non-finite feat4 parameter")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        save_file(tensors, str(tmp), metadata=metadata)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def load_v4_inference_safetensors(
    path: str | Path, model: V4Model, *, card_ids_sha256: str, embedding_sha256: str
) -> V4Model:
    """核完整个文件后原位加载，失败时保持原参数不变

    Args:
        path: 输入 safetensors 文件。
        model: 已按正确卡表和配置构造的公开模型。
        card_ids_sha256: 当前卡牌顺序的摘要。
        embedding_sha256: 当前卡文文件或零底座摘要。

    Returns:
        已切换到推理模式的模型，动词原型保持共享。

    Raises:
        ValueError: ABI、配置、卡表、键集合、形状、精度或参数有限性不一致。
    """
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        if meta.get("feat_abi_version") != FEAT4_ABI_VERSION:
            raise ValueError("expected feat4 ABI")
        _check_inference_metadata(meta, model.config)
        hot = _hot_start(model, meta)
        for key, value in _metadata(model, card_ids_sha256, embedding_sha256).items():
            if hot and key == "model_config_json":
                continue
            if meta.get(key) != value:
                raise ValueError(f"feat4 metadata mismatch: {key}")
        params = _public(model)
        if set(reader.keys()) != set(params).difference({_GATE} if hot else ()):
            raise ValueError("unexpected or missing feat4 parameter keys")
        tensors = {key: reader.get_tensor(key) for key in reader.keys()}
        if hot:
            tensors[_GATE] = torch.zeros_like(params[_GATE], device="cpu")
        for key, p in params.items():
            t = tensors[key]
            if t.shape != p.shape or t.dtype != p.dtype or not torch.isfinite(t).all():
                raise ValueError(f"invalid feat4 parameter: {key}")
        for key, p in params.items():
            p.copy_(tensors[key])
    return model.eval()


def read_v4_config_from_safetensors(path: str | Path) -> V4ModelConfig:
    """从公开推理 safetensors 元数据解析并校验 feat4 模型容量配置

    Args:
        path: 待读取的公开推理 `.safetensors` 路径。

    Returns:
        与文件元数据及门控键一致的 `V4ModelConfig`（自动覆盖 `tiny` / `s2` / `base` / `large` 等）。

    Raises:
        ValueError: ABI、配置、特征版本、摘要或构筑摘要门控不匹配。
    """
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        if meta.get("feat_abi_version") != FEAT4_ABI_VERSION or "model_config_json" not in meta:
            raise ValueError("expected a feat4 inference safetensors with model_config_json")
        raw = json.loads(meta["model_config_json"])
        if not isinstance(raw, dict):
            raise ValueError("invalid model_config_json object")
        enabled = raw.get("use_deck_summary", False)
        if type(enabled) is not bool or enabled != (_GATE in reader.keys()):
            raise ValueError("inconsistent deck summary metadata and gate")
    if "buckets" in raw and isinstance(raw["buckets"], list):
        raw["buckets"] = tuple(raw["buckets"])
    try:
        config = V4ModelConfig(**raw)
    except TypeError as exc:
        raise ValueError("invalid feat4 metadata: model_config_json") from exc
    if raw != _inference_config(config):
        raise ValueError("incomplete or inconsistent feat4 metadata: model_config_json")
    _check_inference_metadata(meta, config)
    return config


@torch.no_grad()
def build_v4_model_from_safetensors(
    path: str | Path,
    table: CardFeatureTable | torch.Tensor,
    *,
    card_ids_sha256: str | None = None,
    embedding_sha256: str | None = None,
    card_ids: Sequence[str] | None = None,
    device: torch.device | str = "cpu",
) -> V4Model:
    """从公开推理 safetensors 的 `model_config_json` 自动构建异构容量模型并完成严格核验加载

    取消进程内单一容量档位假设，使 `tiny` / `s2` / `base` / `large` 可在同一蒸馏、热启动或换席评测进程内共存。

    Args:
        path: 输入公开推理 `.safetensors` 文件路径。
        table: 与当前环境卡表顺序对齐的 `CardFeatureTable` 或已拼接卡表张量。
        card_ids_sha256: 可选的有序卡牌标识 SHA-256；缺省时优先从 `card_ids` 或 `table` 读取。
        embedding_sha256: 可选的外置卡文 SHA-256；缺省时从 `table` 读取或计算零底座内容摘要。
        card_ids: 可选的有序卡牌标识序列，用于在离线零底座模式下派生 `card_ids_sha256`。
        device: 加载完成后迁移的目标设备。

    Returns:
        已完成全量 `feat4` 元数据、卡表摘要与有限性核验、处于 `eval()` 模式的 `V4Model`。

    Raises:
        ValueError: ABI、配置、卡表/向量摘要、张量键集合、形状、精度或有限性校验失败。
    """
    config = read_v4_config_from_safetensors(path)

    derived_card_sha = compute_card_ids_sha256([str(cid) for cid in card_ids]) if card_ids is not None else None
    table_card_sha = table.card_ids_sha256 if isinstance(table, CardFeatureTable) else None
    for candidate in (derived_card_sha, table_card_sha):
        if card_ids_sha256 is not None and candidate is not None and card_ids_sha256 != candidate:
            raise ValueError("feat4 metadata mismatch: card_ids_sha256")
    resolved_card_sha = card_ids_sha256 or derived_card_sha or table_card_sha

    table_emb_sha: str | None = None
    if isinstance(table, CardFeatureTable):
        table_emb_sha = (
            table.embedding_sha256
            or hashlib.sha256(table.frozen_embeddings.detach().cpu().contiguous().numpy()).hexdigest()
        )
        if (
            embedding_sha256 is not None
            and table.embedding_sha256 is not None
            and embedding_sha256 != table.embedding_sha256
        ):
            raise ValueError("feat4 metadata mismatch: embedding_sha256")
    resolved_emb_sha = embedding_sha256 or table_emb_sha

    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        if resolved_card_sha is None:
            file_card_sha = meta.get("card_ids_sha256")
            if not isinstance(file_card_sha, str) or len(file_card_sha) != 64:
                raise ValueError("missing or invalid card_ids_sha256 in safetensors metadata")
            resolved_card_sha = file_card_sha
        if resolved_emb_sha is None:
            file_emb_sha = meta.get("embedding_sha256")
            if not isinstance(file_emb_sha, str) or len(file_emb_sha) != 64:
                raise ValueError("missing or invalid embedding_sha256 in safetensors metadata")
            resolved_emb_sha = file_emb_sha

    with torch.random.fork_rng(devices=[]):
        model = V4Model(config, table)
    load_v4_inference_safetensors(
        path,
        model,
        card_ids_sha256=resolved_card_sha,
        embedding_sha256=resolved_emb_sha,
    )
    return model.to(device).eval()


@torch.no_grad()
def warm_start_with_new_modules(
    parent_path: str | Path,
    target_config: V4ModelConfig,
    table: CardFeatureTable | torch.Tensor,
    *,
    strict_zero_parity_fn: Callable[[V4Model, V4Model], bool | None] | None = None,
) -> V4Model:
    """严格继承父网参数，只保留本次启用的协同投影、重排头或公开价值残差旁路的初始化值

    Args:
        parent_path: 父网公开推理权重，必须能独立严格加载。
        target_config: 仅允许在原配置上增量启用 feat4.1、trans28.v1 或 value_head_residual_dim。
        table: 与父权重严格匹配的卡表。
        strict_zero_parity_fn: 可选的前向自检，依次接收父网和目标网，失败时返回 False 或抛异常。
            即使未提供样本，仍逐项核对继承参数和新增零输出层。

    Returns:
        保持共享动词原型、处于推理模式的目标网。

    Raises:
        ValueError: 父权重不完整、改变已有配置或参数、出现白名单外键、非零初始化或自检失败。
    """
    parent = build_v4_model_from_safetensors(parent_path, table)
    previous = parent.config
    restored = replace(target_config, **{name: getattr(previous, name) for name in _ADDITIVE_FIELDS})
    if restored != previous or not set(previous.feature_set).issubset(target_config.feature_set):
        raise ValueError("warm start only allows additive feature_set or value_head_residual_dim changes")
    if previous.value_head_residual_dim and target_config.value_head_residual_dim != previous.value_head_residual_dim:
        raise ValueError("warm start cannot replace an existing value_head_residual_dim")
    with torch.random.fork_rng(devices=[]):
        target = V4Model(target_config, table).eval()

    source, params = _public(parent), _public(target)
    if source.keys() - params.keys() or params.keys() != dict(target.named_parameters()).keys():
        raise ValueError("unexpected or missing public parameters in warm start")
    added = params.keys() - source.keys()
    allowed = set()
    if target_config.num_syn_bits and not previous.num_syn_bits:
        allowed.update(f"encoder.layers.{i}.syn_bias.weight" for i in range(target_config.encoder_layers))
        allowed.add("encoder.tokens.syn_film.weight")
    if target_config.transition_dim and not previous.transition_dim:
        allowed.update(key for key in added if key.startswith("decoder.reranker."))
    if target_config.value_head_residual_dim and not previous.value_head_residual_dim:
        allowed.update(key for key in added if key.startswith("encoder.value_head.residual."))
    if added - allowed:
        raise ValueError(f"unexpected warm start parameters: {sorted(added - allowed)}")
    for key in added:
        # 多层残差支路只需将末层输出置零，保留上游初值以便反传；单层投影则整体为零。
        hidden = (
            "decoder.reranker.out.weight" in added
            and key.startswith("decoder.reranker.")
            and not key.startswith("decoder.reranker.out.")
        ) or (
            "encoder.value_head.residual.out.weight" in added
            and key.startswith("encoder.value_head.residual.")
            and not key.startswith("encoder.value_head.residual.out.")
        )
        if not torch.isfinite(params[key]).all() or (not hidden and torch.count_nonzero(params[key])):
            raise ValueError(f"invalid zero initialization: {key}")
    for key, weight in source.items():
        param = params[key]
        if param.shape != weight.shape or param.dtype != weight.dtype:
            raise ValueError(f"incompatible warm start parameter: {key}")
        param.copy_(weight)
        if not torch.equal(param, weight):
            raise ValueError(f"warm start changed parameter: {key}")
    if strict_zero_parity_fn is not None:
        passed = strict_zero_parity_fn(parent, target)
        if passed is not None and not passed:
            raise ValueError("warm start parity check failed")
    return target


@torch.no_grad()
def load_v4_inference_safetensors_compat(
    path: str | Path,
    model: V4Model,
    *,
    target_card_ids: Sequence[str],
    source_card_ids: Sequence[str] | None = None,
) -> tuple[V4Model, dict[str, int]]:
    """按卡牌 ID 名称对齐加载公开权重，支持扩卡卡包上的零样本推理评估

    未在旧权重中出现的新卡保持零初始化的 `card_id_embedding`，完全依赖冻结卡文向量与
    64 维结构特征回退。若任意校验失败，保持目标模型参数不变。

    Args:
        path: 输入 safetensors 权重文件。
        model: 已按目标卡包和目标卡文向量构造的公开模型。
        target_card_ids: 目标环境的有序卡牌标识列表。
        source_card_ids: 可选的源卡包有序标识；缺省时从权重元数据 `card_ids_json` 读取。

    Returns:
        二元组 `(model, stats)`，其中 `stats` 包含 `matched_cards`、`new_cards` 与 `dropped_cards`。

    Raises:
        ValueError: ABI、配置、源卡牌摘要、参数键、非卡表张量形状或参数有限性不匹配。
    """
    target_ids = [str(cid) for cid in target_card_ids]
    card_emb_key = "encoder.tokens.card_id_embedding.weight"
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        if meta.get("feat_abi_version") != FEAT4_ABI_VERSION:
            raise ValueError("expected feat4 ABI")
        _check_inference_metadata(meta, model.config)
        hot = _hot_start(model, meta)
        if not hot and meta.get("model_config_json") != _config_json(model):
            raise ValueError("feat4 metadata mismatch: model_config_json")
        if source_card_ids is None:
            raw_ids = meta.get("card_ids_json")
            if raw_ids is None:
                raise ValueError("checkpoint lacks card_ids_json metadata; pass source_card_ids explicitly")
            src_ids = [str(cid) for cid in json.loads(raw_ids)]
        else:
            src_ids = [str(cid) for cid in source_card_ids]
        if compute_card_ids_sha256(src_ids) != meta.get("card_ids_sha256"):
            raise ValueError("source_card_ids does not match checkpoint card_ids_sha256")
        params = _public(model)
        if set(reader.keys()) != set(params).difference({_GATE} if hot else ()):
            raise ValueError("unexpected or missing feat4 parameter keys")
        ready: dict[str, torch.Tensor] = {}
        matched = 0
        for key, param in params.items():
            if hot and key == _GATE:
                ready[key] = torch.zeros_like(param)
                continue
            tensor = reader.get_tensor(key)
            if tensor.dtype != param.dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"invalid feat4 parameter: {key}")
            if key == card_emb_key:
                if tensor.shape != (len(src_ids) + CARD_ID_OFFSET, param.shape[1]):
                    raise ValueError(f"invalid source card_id_embedding shape: {tuple(tensor.shape)}")
                if param.shape != (len(target_ids) + CARD_ID_OFFSET, tensor.shape[1]):
                    raise ValueError(f"invalid target card_id_embedding shape: {tuple(param.shape)}")
                remapped = torch.zeros_like(param, device="cpu")
                src_index = {cid: idx + CARD_ID_OFFSET for idx, cid in enumerate(src_ids)}
                for dst_idx, cid in enumerate(target_ids):
                    src_row = src_index.get(cid)
                    if src_row is not None:
                        remapped[dst_idx + CARD_ID_OFFSET].copy_(tensor[src_row])
                        matched += 1
                ready[key] = remapped.to(param.device)
            else:
                if tensor.shape != param.shape:
                    raise ValueError(f"invalid feat4 parameter: {key}")
                ready[key] = tensor.to(param.device)
        for key, param in params.items():
            param.copy_(ready[key])
    stats = {
        "matched_cards": matched,
        "new_cards": len(target_ids) - matched,
        "dropped_cards": len(src_ids) - matched,
    }
    return model.eval(), stats


def _belief_metadata(model, card_ids_sha256, embedding_sha256):
    if not isinstance(model, BeliefNet) or model.feat_abi_version != FEAT4_ABI_VERSION:
        raise ValueError("expected independent feat4 belief")
    for digest in (card_ids_sha256, embedding_sha256):
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("expected lowercase SHA-256 digest")
    table = model.tokens.card_table.detach().cpu().contiguous().view(torch.uint8).numpy()
    return {
        "feat_abi_version": FEAT4_ABI_VERSION,
        "belief_config_json": json.dumps(asdict(model.config), sort_keys=True, separators=(",", ":")),
        "card_ids_sha256": card_ids_sha256,
        "embedding_sha256": embedding_sha256,
        "card_table_sha256": hashlib.sha256(table).hexdigest(),
    }


def _belief_parameters(model):
    fields = {"tokens", "pool_projection", "layers", "norm", "stage", "start", "decoder", "out_norm", "query"}
    return {name: p for name, p in model.named_parameters() if name.partition(".")[0] in fields}


def save_v4_belief_safetensors(
    path: str | Path, model: BeliefNet, *, card_ids_sha256: str, embedding_sha256: str
) -> None:
    """以同目录原子替换方式保存独立信念推理权重与校准温度

    Args:
        path: 目标 safetensors 文件。
        model: 独立信念网络，冻结卡表与训练标签不入文件。
        card_ids_sha256: 有序牌号摘要。
        embedding_sha256: 外置卡文摘要。

    Raises:
        ValueError: 模型、摘要、温度或参数无效。
    """
    metadata = _belief_metadata(model, card_ids_sha256, embedding_sha256)
    if not math.isfinite(model.temperature) or model.temperature <= 0:
        raise ValueError("invalid belief temperature")
    metadata["temperature"] = repr(float(model.temperature))
    params = {k: p.detach().cpu().contiguous() for k, p in _belief_parameters(model).items()}
    if not all(torch.isfinite(p).all() for p in params.values()):
        raise ValueError("non-finite belief parameter")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        save_file(params, str(tmp), metadata=metadata)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def load_v4_belief_safetensors(
    path: str | Path, model: BeliefNet, *, card_ids_sha256: str, embedding_sha256: str
) -> BeliefNet:
    """完整预检文件并备齐目标设备张量后，原位恢复信念模型

    Args:
        path: 待加载的独立信念权重。
        model: 用相同配置和外部卡表构造的目标网络。
        card_ids_sha256: 当前有序牌号摘要。
        embedding_sha256: 当前外置卡文摘要。

    Returns:
        带已校准温度、处于推理模式的信念网络。

    Raises:
        ValueError: ABI、配置、摘要、温度、键、形状、精度或有限性校验失败。
    """
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        expected = _belief_metadata(model, card_ids_sha256, embedding_sha256)
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(f"belief metadata mismatch: {key}")
        temperature = float(meta.get("temperature", "nan"))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("invalid belief temperature")
        params = _belief_parameters(model)
        if set(reader.keys()) != set(params):
            raise ValueError("unexpected or missing belief parameter keys")
        ready = {}
        for key, p in params.items():
            t = reader.get_tensor(key)
            if t.shape != p.shape or t.dtype != p.dtype or not torch.isfinite(t).all():
                raise ValueError(f"invalid belief parameter: {key}")
            ready[key] = t.to(p.device)
        for key, p in params.items():
            p.copy_(ready[key])
        model.temperature = temperature
    return model.eval()
