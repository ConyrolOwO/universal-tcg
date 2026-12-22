"""在冻结的 feat4 公开模型或独立特权价值网中注入零初始化低秩（LoRA）旁路"""

from __future__ import annotations

import copy
import math
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.models.privileged import PrivilegedCritic
from tcg_ai.common.models.reranker import TransitionReranker

if TYPE_CHECKING:
    from torch.optim import Optimizer

_Model = TypeVar("_Model", V4Model, PrivilegedCritic)
SUPPORTED_RANKS = (8, 16)
ADAPTER_FORMAT = "v6-lora-fp32-v1"


class _LoraLinear(nn.Linear):
    """在冻结线性层上叠加 FP32 精确合并的低秩残差投影"""

    def __init__(self, source: nn.Linear, rank: int, rng: torch.Generator) -> None:
        # 复用原参数对象和键名，跳过 Linear.reset_parameters，避免扰动外部训练随机流。
        nn.Module.__init__(self)
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.weight = source.weight
        self.register_parameter("bias", source.bias)
        bound = self.in_features**-0.5
        a_init = torch.empty((rank, self.in_features), device="cpu", dtype=torch.float32)
        self.lora_a = nn.Parameter(a_init.uniform_(-bound, bound, generator=rng).to(source.weight.device))
        self.lora_b = nn.Parameter(source.weight.new_zeros((self.out_features, rank)))
        self.train(source.training)

    def _effective(self) -> Tensor:
        # 无论外层是否启用 BF16 autocast，均在 FP32 精度合并权重，保证第 0 步逐位零漂移且 B 梯度正常传播。
        with torch.amp.autocast(self.weight.device.type, enabled=False):
            return self.weight + self.lora_b @ self.lora_a

    def forward(self, x: Tensor) -> Tensor:
        """使用合并后的权重执行一次线性投影"""
        return F.linear(x, self._effective(), self.bias)


def has_lora_adapters(model: nn.Module) -> bool:
    """判断给定网络中是否已注入 `_LoraLinear` 低秩旁路模块

    Args:
        model: 待检查的 PyTorch 模块。

    Returns:
        含至少一个 `_LoraLinear` 子模块时返回 `True`。
    """
    return any(isinstance(mod, _LoraLinear) for mod in model.modules())


def default_top_encoder_layers(depth: int) -> int:
    """按编码器总层数计算默认挂载的顶层编码器层数

    Args:
        depth: 编码器 Transformer 层数（如 tiny 为 4，s2 为 6，base 为 8）。

    Returns:
        顶层挂载层数（底层共享牌理冻结，上层半数层挂载：tiny=2，s2=3，base=4）。

    Raises:
        ValueError: 层数小于 1。
    """
    if depth < 1:
        raise ValueError("encoder depth must be positive")
    return max(1, depth // 2)


def target_projection_names(model: _Model, *, top_encoder_layers: int | None = None) -> list[str]:
    """返回指定模型应挂载 LoRA 的线性投影模块路径清单

    Args:
        model: 公开策略价值网 `V4Model` 或独立特权评论器 `PrivilegedCritic`。
        top_encoder_layers: 可选的编码器顶层挂载层数；缺省取 `max(1, depth // 2)`。

    Returns:
        按网络拓扑有序排列的模块路径列表。

    Raises:
        TypeError: 输入模型类型不受支持。
        ValueError: 公开模型存在非法辅助子模块、未共享动词原型、启用构筑摘要或层数越界。
    """
    if type(model) is PrivilegedCritic:
        if top_encoder_layers is not None:
            raise ValueError("top_encoder_layers only applies to V4Model")
        return [
            "public_proj",
            "private_proj",
            *(f"layers.{i}.{key}" for i in range(len(model.layers)) for key in ("q", "kv", "out", "ff.1", "ff.3")),
            "delta.1",
        ]
    if type(model) is not V4Model:
        raise TypeError("expected V4Model or independent PrivilegedCritic")
    if model.config.use_deck_summary or model.decoder.verb_embedding is not model.encoder.tokens.verb_embedding:
        raise ValueError("expected shared verb embedding and disabled deck summary")
    if set(model._modules) != {"encoder", "decoder"} or any(isinstance(m, PrivilegedCritic) for m in model.modules()):
        raise ValueError("unexpected auxiliary module in public model")
    if model.config.transition_dim:
        if type(model.decoder.reranker) is not TransitionReranker:
            raise ValueError("expected decoder.reranker for trans28.v1")
    elif model.decoder.reranker is not None:
        raise ValueError("unexpected decoder.reranker without transition features")
    if model.config.num_syn_bits:
        syn_film = model.encoder.tokens.syn_film
        if (
            type(syn_film) is not nn.Linear
            or syn_film.bias is not None
            or any(
                type(layer.syn_bias) is not nn.Linear or layer.syn_bias.bias is not None
                for layer in model.encoder.layers
            )
        ):
            raise ValueError("expected zero-bias syn_bias and syn_film modules for feat4.1")
    elif model.encoder.tokens.syn_film is not None or any(layer.syn_bias is not None for layer in model.encoder.layers):
        raise ValueError("unexpected synergy modules without num_syn_bits")
    if model.config.value_head_residual_dim:
        res = model.encoder.value_head.residual
        if (
            res is None
            or not isinstance(res.fc1, nn.Linear)
            or not isinstance(res.out, nn.Linear)
            or res.fc1.out_features != model.config.value_head_residual_dim
        ):
            raise ValueError("expected encoder.value_head.residual for value_head_residual_dim")
    elif model.encoder.value_head.residual is not None:
        raise ValueError("unexpected encoder.value_head.residual without value_head_residual_dim")

    depth = len(model.encoder.layers)
    n_enc = default_top_encoder_layers(depth) if top_encoder_layers is None else top_encoder_layers
    if type(n_enc) is not int or not 1 <= n_enc <= depth:
        raise ValueError(f"top_encoder_layers must be in [1, {depth}], got {top_encoder_layers!r}")
    start_layer = depth - n_enc
    return [
        *(f"encoder.layers.{i}.{key}" for i in range(start_layer, depth) for key in ("qkv", "out", "gate_up", "down")),
        "encoder.value_head.mlp.0",
        "encoder.value_head.mlp.2",
        *(
            ("encoder.value_head.residual.fc1", "encoder.value_head.residual.out")
            if model.config.value_head_residual_dim
            else ()
        ),
        *(
            f"decoder.layers.{i}.{key}"
            for i in range(len(model.decoder.layers))
            for key in ("qkv", "self_out", "query", "memory_kv", "cross_out", "gate_up", "down")
        ),
        "decoder.action_query",
        "decoder.amount.0",
        "decoder.amount.2",
    ]


def _replace_submodule(model: nn.Module, path: str, layer: nn.Linear) -> None:
    parent, _, attr = path.rpartition(".")
    setattr(model.get_submodule(parent), attr, layer)


def _storage_key(param: Tensor) -> tuple[torch.device, int]:
    return param.device, param.untyped_storage().data_ptr()


def _infer_top_encoder_layers(model: _Model, actual_names: set[str]) -> int | None:
    if type(model) is not V4Model:
        return None
    enc_indices = {
        int(match.group(1))
        for name in actual_names
        if (match := re.fullmatch(r"encoder\.layers\.(\d+)\.(?:qkv|out|gate_up|down)", name))
    }
    if not enc_indices:
        raise ValueError("missing encoder LoRA projections")
    depth = len(model.encoder.layers)
    min_idx = min(enc_indices)
    if enc_indices != set(range(min_idx, depth)):
        raise ValueError("encoder LoRA layers must form a contiguous top suffix")
    return depth - min_idx


def _layers(model: _Model) -> dict[str, _LoraLinear]:
    actual = {name: layer for name, layer in model.named_modules() if isinstance(layer, _LoraLinear)}
    if not actual:
        raise ValueError("model contains no injected LoRA projections")
    inferred_top = _infer_top_encoder_layers(model, set(actual))
    expected = target_projection_names(model, top_encoder_layers=inferred_top)
    if set(actual) != set(expected):
        raise ValueError("missing or unexpected LoRA projection")
    ordered = {name: actual[name] for name in expected}
    rank = next(iter(ordered.values())).lora_a.size(0)
    for name, layer in ordered.items():
        if (
            rank not in SUPPORTED_RANKS
            or layer.lora_a.shape != (rank, layer.in_features)
            or layer.lora_b.shape != (layer.out_features, rank)
            or any(p.dtype != torch.float32 or p.device != layer.weight.device for p in layer.parameters())
        ):
            raise ValueError(f"invalid LoRA layout: {name}")
    return ordered


def _reranker_params(model: _Model) -> dict[str, nn.Parameter]:
    if type(model) is V4Model and model.config.transition_dim:
        return dict(model.decoder.reranker.named_parameters(prefix="decoder.reranker"))
    return {}


def _synergy_params(model: _Model) -> dict[str, nn.Parameter]:
    if type(model) is V4Model and model.config.num_syn_bits:
        out: dict[str, nn.Parameter] = {
            f"encoder.layers.{i}.syn_bias.weight": layer.syn_bias.weight
            for i, layer in enumerate(model.encoder.layers)
            if layer.syn_bias is not None
        }
        if model.encoder.tokens.syn_film is not None:
            out["encoder.tokens.syn_film.weight"] = model.encoder.tokens.syn_film.weight
        return out
    return {}


def _params(model: _Model) -> dict[str, nn.Parameter]:
    params = {
        f"{name}.{key}": getattr(layer, key) for name, layer in _layers(model).items() for key in ("lora_a", "lora_b")
    }
    params.update(_reranker_params(model))
    params.update(_synergy_params(model))
    return params


def inject(
    model: _Model,
    rank: int = 8,
    *,
    seed: int = 0,
    top_encoder_layers: int | None = None,
) -> _Model:
    """冻结主干，原地注入零增量低秩旁路，启用过渡特征时整块微调重排头

    Args:
        model: 已加载基础权重的公开模型或独立特权评论器（参数保持 FP32）。
        rank: 统一低秩维度，支持 8 或 16。
        seed: 初始化 `lora_a` 的独立 CPU 随机种子（`lora_b` 严格全零）。
        top_encoder_layers: 可选的编码器顶层挂载层数；缺省取 `max(1, depth // 2)`。

    Returns:
        原地注入后的同一模型对象，保留原训练/评估模式与共享动词原型。

    Raises:
        TypeError: 输入不属于受支持的网络类型。
        ValueError: 配置、秩、线性层精度或共享别名检查失败。
    """
    if type(rank) is not int or rank not in SUPPORTED_RANKS:
        raise ValueError("expected rank 8 or 16")
    target_names = target_projection_names(model, top_encoder_layers=top_encoder_layers)
    targets = {name: model.get_submodule(name) for name in target_names}
    if any(type(mod) is not nn.Linear or mod.weight.dtype != torch.float32 for mod in targets.values()):
        raise ValueError("expected unadapted FP32 linear projections")

    # 被适配的权重存储必须全局唯一，避免合并导出时共享别名互相覆盖。
    reranker = _reranker_params(model)
    synergy = _synergy_params(model)
    if any(p.dtype != torch.float32 for p in (*reranker.values(), *synergy.values())):
        raise ValueError("expected FP32 reranker and synergy parameters")
    weights = {_storage_key(mod.weight) for mod in targets.values()}
    weights.update(_storage_key(p) for p in (*reranker.values(), *synergy.values()))
    total_refs = sum(_storage_key(p) in weights for _, p in model.named_parameters(remove_duplicate=False))
    if len(weights) != len(targets) + len(reranker) + len(synergy) or total_refs != len(weights):
        raise ValueError("cannot adapt tied projections")

    rng = torch.Generator(device="cpu").manual_seed(seed)
    with torch.inference_mode(False):
        layers = {name: _LoraLinear(layer, rank, rng) for name, layer in targets.items()}
    model.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    for param in (*reranker.values(), *synergy.values()):
        param.requires_grad_(True)
    for name, layer in layers.items():
        _replace_submodule(model, name, layer)
    assert_isolated(model)
    return model


def assert_isolated(model: _Model, optimizer: Optimizer | None = None) -> int:
    """校验可训练参数集合、存储物理隔离与冻结主干零梯度

    Args:
        model: 已注入 LoRA 旁路的模型。
        optimizer: 可选的仅管理该模型低秩旁路及重排头参数的优化器。

    Returns:
        可训练增量标量总数。

    Raises:
        ValueError: 旁路缺失、冻结主干出现梯度、参数存储别名或优化器越界。
    """
    expected = _params(model)
    active = {name: p for name, p in model.named_parameters(remove_duplicate=False) if p.requires_grad}
    if active.keys() != expected.keys() or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise ValueError("unexpected trainable parameters or frozen gradients")
    storage = {_storage_key(p) for p in active.values()}
    if len(storage) != len(expected) or any(
        _storage_key(p) in storage for p in model.parameters() if not p.requires_grad
    ):
        raise ValueError("aliased adapter storage")
    if optimizer is not None:
        ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        if len(ids) != len(expected) or set(ids) != {id(p) for p in expected.values()}:
            raise ValueError("optimizer must own exactly this adapter")
    return sum(p.numel() for p in expected.values())


def trainable_parameters(model: _Model) -> list[nn.Parameter]:
    """按模块注册顺序返回低秩旁路与可选重排头的可训练参数列表

    Args:
        model: 已注入 LoRA 旁路的模型。

    Returns:
        可直接传入优化器的参数列表。
    """
    assert_isolated(model)
    return [p for p in model.parameters() if p.requires_grad]


def adapter_state_dict(model: _Model) -> dict[str, Tensor]:
    """提取与原存储完全解耦的专精增量 CPU 状态字典

    Args:
        model: 已注入 LoRA 旁路的公开模型或独立特权评论器。

    Returns:
        键为 `<layer>.lora_a`、`<layer>.lora_b` 和可选 `decoder.reranker.*` 的连续 CPU 张量字典。
    """
    return {name: p.detach().to(device="cpu", copy=True).contiguous() for name, p in _params(model).items()}


def _validate_adapter_tensors(state: Mapping[str, Tensor], params: Mapping[str, Tensor]) -> None:
    if set(state) != set(params):
        raise ValueError("unexpected or missing adapter keys")
    for key, param in params.items():
        tensor = state[key]
        if (
            not isinstance(tensor, Tensor)
            or tensor.shape != param.shape
            or tensor.dtype != param.dtype
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"invalid adapter tensor: {key}")


@torch.no_grad()
def load_adapter_state_dict(model: _Model, state: Mapping[str, Tensor]) -> _Model:
    """校验整份快照后原位恢复低秩旁路和重排头权重，保留优化器参数引用

    Args:
        model: 已注入 LoRA 旁路的目标模型。
        state: 仅含专精增量参数的字典。

    Returns:
        原模型对象。

    Raises:
        ValueError: 键集合、形状、精度或数值有限性校验失败。
    """
    params = _params(model)
    _validate_adapter_tensors(state, params)
    for key, param in params.items():
        param.copy_(state[key])
        param.grad = None
    return model


@torch.no_grad()
def merged_state_dict(model: _Model) -> dict[str, Tensor]:
    """合并为可由原始未注入同类网络严格加载的标准参数字典

    Args:
        model: 已注入 LoRA 旁路的公开模型或独立特权评论器。

    Returns:
        消除 `lora_a` / `lora_b` 并将有效权重写回 `.weight` 的常规 `state_dict`。
    """
    state = dict(model.state_dict())
    for name, layer in _layers(model).items():
        state[f"{name}.weight"] = layer._effective()
        del state[f"{name}.lora_a"], state[f"{name}.lora_b"]
    return state


@torch.no_grad()
def merge_into_plain(adapted: _Model, plain: _Model) -> _Model:
    """在卡内 HBM 原位将已适配模型的合并权重刷新至同构常规推理副本

    仅更新挂载了 LoRA 的线性层 `.weight` 和可选重排头（零主机往返）。

    Args:
        adapted: 已注入 LoRA 旁路的训练模型。
        plain: 同配置、未注入 LoRA 的冻结推理副本。

    Returns:
        更新后的 `plain` 推理模型。

    Raises:
        ValueError: `plain` 含 LoRA 层或形状不匹配。
    """
    if any(isinstance(m, _LoraLinear) for m in plain.modules()):
        raise ValueError("plain target model must not contain _LoraLinear modules")
    source, target = _reranker_params(adapted), _reranker_params(plain)
    if source.keys() != target.keys() or any(p.shape != target[k].shape for k, p in source.items()):
        raise ValueError("plain reranker mismatch")
    syn_source, syn_target = _synergy_params(adapted), _synergy_params(plain)
    if syn_source.keys() != syn_target.keys() or any(p.shape != syn_target[k].shape for k, p in syn_source.items()):
        raise ValueError("plain synergy module mismatch")
    for name, layer in _layers(adapted).items():
        dst_mod = plain.get_submodule(name)
        if type(dst_mod) is not nn.Linear or dst_mod.weight.shape != layer.weight.shape:
            raise ValueError(f"plain submodule mismatch at {name}")
        dst_mod.weight.copy_(layer._effective())
    for name, param in source.items():
        target[name].copy_(param)
    for name, param in syn_source.items():
        syn_target[name].copy_(param)
    return plain


@torch.no_grad()
def merged_copy(model: _Model) -> _Model:
    """构造不含任何 LoRA 子模块的独立冻结常规推理副本

    Args:
        model: 已注入 LoRA 旁路的公开模型或独立特权评论器。

    Returns:
        可直接通过 `save_v4_inference_safetensors` 导出公开权重的评估态常规网络。
    """
    result = copy.deepcopy(model)
    for path, layer in _layers(result).items():
        plain = nn.Linear(layer.in_features, layer.out_features, bias=False, device="meta")
        plain.weight = nn.Parameter(layer._effective(), requires_grad=False)
        plain.bias = layer.bias
        _replace_submodule(result, path, plain)
    return result.requires_grad_(False).eval()


@torch.no_grad()
def adapter_movement_metrics(model: V4Model, base_state: Mapping[str, Tensor]) -> dict[str, float]:
    """计算公开适配矩阵相对冻结母本的相对 Frobenius 变化率与 BF16 有效变动率

    Args:
        model: 已注入 LoRA 旁路的公开 `V4Model`。
        base_state: 冻结母本的原始 `state_dict`（CPU 或同设备均可）。

    Returns:
        包含总体、编码器、解码器、公开价值头相对变化百分比及 BF16 舍入后非零变动比例的字典。
    """
    layers = _layers(model)
    sq_delta_all = sq_base_all = 0.0
    sq_delta_enc = sq_base_enc = 0.0
    sq_delta_dec = sq_base_dec = 0.0
    sq_delta_val = sq_base_val = 0.0
    changed_bf16 = 0
    total_elems = 0

    weights = {f"{name}.weight": layer._effective() for name, layer in layers.items()}
    weights.update(_reranker_params(model))
    weights.update(_synergy_params(model))
    for key, weight in weights.items():
        base_w = base_state[key].detach().to(device=weight.device, dtype=torch.float32)
        eff_w = weight.detach().float()
        diff = eff_w - base_w
        d2 = float(diff.double().square().sum().item())
        b2 = float(base_w.double().square().sum().item())
        sq_delta_all += d2
        sq_base_all += b2
        if key.startswith("decoder."):
            sq_delta_dec += d2
            sq_base_dec += b2
        elif key.startswith("encoder.value_head."):
            sq_delta_val += d2
            sq_base_val += b2
        else:
            sq_delta_enc += d2
            sq_base_enc += b2
        changed_bf16 += int((eff_w.bfloat16() != base_w.bfloat16()).sum().item())
        total_elems += base_w.numel()

    def _pct(num_sq: float, den_sq: float) -> float:
        return 100.0 * math.sqrt(num_sq / max(den_sq, 1e-30))

    return {
        "public_rel_fro_pct": round(_pct(sq_delta_all, sq_base_all), 6),
        "encoder_rel_fro_pct": round(_pct(sq_delta_enc, sq_base_enc), 6),
        "decoder_rel_fro_pct": round(_pct(sq_delta_dec, sq_base_dec), 6),
        "value_head_rel_fro_pct": round(_pct(sq_delta_val, sq_base_val), 6),
        "bf16_changed_pct": round(100.0 * changed_bf16 / max(total_elems, 1), 4),
    }


def _metadata(model: _Model, base_sha256: str, deck_id: str | int) -> dict[str, str]:
    if (
        re.fullmatch(r"[0-9a-fA-F]{64}", base_sha256) is None
        or not isinstance(deck_id, str | int)
        or not str(deck_id).strip()
    ):
        raise ValueError("expected base SHA-256 and deck ID")
    layers = _layers(model)
    meta = {
        "format": ADAPTER_FORMAT,
        "network": type(model).__name__,
        "rank": str(next(iter(layers.values())).lora_a.size(0)),
        "num_layers": str(len(layers)),
        "base_sha256": base_sha256.lower(),
        "deck_id": str(deck_id),
    }
    if type(model) is V4Model:
        meta["d_model"] = str(model.config.d_model)
        meta["encoder_layers"] = str(model.config.encoder_layers)
        if model.config.transition_dim:
            meta["transition_dim"] = str(model.config.transition_dim)
        if model.config.num_syn_bits:
            meta["num_syn_bits"] = str(model.config.num_syn_bits)
            meta["syn_entity_scalars"] = str(model.config.syn_entity_scalars)
    return meta


def save_adapter(path: str | Path, model: _Model, *, base_sha256: str, deck_id: str | int) -> None:
    """原子写入严格绑定母本 SHA-256、目标构筑与网络规格的独立 LoRA safetensors 文件

    Args:
        path: 输出路径。
        model: 已注入 LoRA 旁路的公开模型或独立特权评论器。
        base_sha256: 已核验的母本权重文件 SHA-256。
        deck_id: 专精目标牌表稳定标识（如 `'budapest-irelia'`）。

    Raises:
        ValueError: 元数据标识、网络结构或张量有限性检查失败。
    """
    metadata = _metadata(model, base_sha256, deck_id)
    state = adapter_state_dict(model)
    _validate_adapter_tensors(state, state)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=out_path.name, suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        save_file(state, str(tmp), metadata=metadata)
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)


def load_adapter(path: str | Path, model: _Model, *, base_sha256: str, deck_id: str | int) -> _Model:
    """严格核验母本 SHA-256、构筑标识与网络规格后加载 LoRA 旁路参数

    Args:
        path: 保存旁路参数的 safetensors 文件路径。
        model: 已注入同规格 LoRA 旁路的目标模型。
        base_sha256: 已核验的母本权重文件 SHA-256。
        deck_id: 专精来源牌表标识（做零样本同传奇迁移评测时仍传训练来源标识）。

    Returns:
        原模型对象。

    Raises:
        ValueError: 文件元数据、网络规格或张量不匹配。
    """
    expected = _metadata(model, base_sha256, deck_id)
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        if reader.metadata() != expected:
            raise ValueError("adapter metadata mismatch")
        state = {key: reader.get_tensor(key) for key in reader.keys()}
    return load_adapter_state_dict(model, state)
