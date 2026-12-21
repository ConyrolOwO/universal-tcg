"""V4 单帧公开信息白盒探针。所有重放与干预仅使用局部张量。"""

from __future__ import annotations

import base64
import json
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from tcg_ai.common.evaluation.inspect_html import HTML
from tcg_ai.common.features.actions import ActionBatch, PackedPaths
from tcg_ai.common.features.batch import FEAT4_COLUMNS, WorldBatch
from tcg_ai.common.models.encoder import _edge_indices, unpack_relations
from tcg_ai.common.models.policy import V4Model

RELATIONS = (
    "IN_ZONE",
    "CONTAINS",
    "CONTROLLED_BY",
    "CONTROLS",
    "ADJACENT_NEXT",
    "ADJACENT_PREV",
    "TARGETS",
    "TARGETED_BY",
    "ATTACHED_TO",
    "HAS_ATTACHMENT",
    "SCORES_FOR",
    "SCORED_BY",
    "EFFECT_SOURCE",
    "SOURCE_OF_EFFECT",
    "HIST_TARGET",
    "HIST_TARGET_OF",
)
_KINDS = (
    "GameState",
    "Player",
    "LegendChampion",
    "Base",
    "Battlefield",
    "Hand",
    "Chain",
    "Temporary",
    "Graveyard",
    "History",
    "Card",
    "ChainItem",
    "Event",
    "ChoiceOption",
)
_ROLES = ("Unit", "Spell", "Gear", "Legend", "Champion", "Battlefield", "Container", "TempOption")
_VERBS = (
    "Stop",
    "Pass",
    "EndTurn",
    "AcceptOrPay",
    "DeclineOrSkip",
    "Play",
    "PlayAlt1",
    "PlayAlt2",
    "HideOrSet",
    "RevealOrFlip",
    "Move",
    "Attack",
    "Block",
    "EquipOrAttach",
    "ChangeStance",
    "Activate1",
    "Activate2",
    "Activate3",
    "ResourceTap",
    "ResourceRecycle",
    "PaySacOrDiscard",
    "SelectTarget",
    "MulliganSwap",
    "ChooseSet",
    "ChooseOrder",
    "ChooseAllocate",
    "Mode1",
    "Mode2",
    "Mode3",
    "Mode4",
    "Reserved0",
    "Reserved1",
)


def _blob(value: Tensor):
    array = value.detach().float().cpu().numpy().astype("<f4", copy=False)
    data = base64.b64encode(zlib.compress(array.tobytes(), level=3)).decode("ascii")
    return {"shape": list(array.shape), "zlib_f32le": data}


def _fields(name, values):
    return dict(zip(FEAT4_COLUMNS[name], values, strict=True))


def _card(definition, card_names):
    if definition < 0:
        return "隐藏牌面" if definition == -2 else ""
    return card_names.get(definition, f"牌定义 #{definition}")


def _tokens(group, page, ids, card_names):
    result = {}
    headers = group.header[page, : len(ids)].tolist()
    entities = group.entity[page, : len(ids)].tolist()
    events = group.history[page, : len(ids)].tolist()
    for idx, header, entity, event in zip(ids, headers, entities, events, strict=True):
        kind, role, _, pos, definition = header
        dyn = _fields("entity_dyn", entity)
        name = _card(definition, card_names)
        detail = dyn
        label = f"{_KINDS[kind]} {name}".strip()
        if kind == 1:
            detail = _fields("global_player", group.players[page, idx - 1].tolist())
            label = "我方玩家" if detail["is_own"] else "对方玩家"
        elif kind == 0:
            detail = _fields("global", group.game[page].tolist())
        elif kind == 12:
            detail = _fields("history_event", event)
            name = _card(detail["card"], card_names)
            verb = "抽牌" if detail["is_draw"] else (_VERBS[detail["verb"]] if detail["verb"] >= 0 else "事件")
            label = f"历史 · {'我方' if detail['actor_is_own'] else '对方'} {verb} {name} · {detail['steps_ago']} 步前"
        result[idx] = {
            "id": idx,
            "label": label,
            "kind": _KINDS[kind],
            "role": _ROLES[role],
            "position": pos,
            "card": name,
            "details": detail,
        }
    return result


def _trace_encoder(model, world, card_names):
    baseline = model.encode(world)
    n = int(world.valid.sum())
    nodes = {}
    edges = {}
    pages = []
    rows, positions = [], []
    for group in world.groups:
        x = model.encoder.tokens(group)
        hot = unpack_relations(group.relations, x.dtype)
        offsets = _edge_indices(group.links, x.size(1))
        panels = []
        rollouts = []
        head_rollouts = []
        for p in range(x.shape[0]):
            valid_count = int(group.valid[p].sum())
            ids = group.keys[p, :valid_count, 2].tolist()
            owned = group.keys[p, :valid_count, 3].bool().tolist()
            meta = _tokens(group, p, ids, card_names)
            nodes.update({i: meta[i] for i, owner in zip(ids, owned, strict=True) if owner})
            bits = group.relations[p, :valid_count, :valid_count].cpu().numpy()
            for i, j in zip(*np.nonzero(bits), strict=True):
                edges[ids[i], ids[j]] = int(bits[i, j])
            panel = {"ids": ids, "owned": owned, "layers": []}
            panels.append(panel)
            identity = torch.eye(valid_count, device=x.device)
            rollouts.append(identity)
            head_rollouts.append(identity.expand(model.config.nhead, -1, -1))
        for layer in model.encoder.layers:
            b, w, d = x.shape
            qkv = layer.qkv(layer.norm(x)).view(b, w, 3, layer.heads, d // layer.heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            content = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
            bias = layer._bias(hot, group.links, offsets).permute(0, 3, 1, 2)
            attention = (content + bias).masked_fill(~group.valid[:, None, None, :], -torch.inf).softmax(-1)
            x = x + layer.out((attention @ v).transpose(1, 2).reshape(b, w, d))
            gate, up = layer.gate_up(layer.ff_norm(x)).chunk(2, dim=-1)
            x = x + layer.down(F.silu(gate) * up)
            for p, panel in enumerate(panels):
                m = len(panel["ids"])
                att = attention[p, :, :m, :m]
                panel["layers"].append(
                    {
                        "content": _blob(content[p, :, :m, :m]),
                        "bias": _blob(bias[p, :, :m, :m]),
                        "attention": _blob(att),
                    }
                )
                residual = (att + torch.eye(m, device=x.device)) / 2
                rollouts[p] = residual.mean(0) @ rollouts[p]
                head_rollouts[p] = residual @ head_rollouts[p]
        for panel, rollout, by_head in zip(panels, rollouts, head_rollouts, strict=True):
            panel["rollout_heads"] = _blob(by_head)
            panel["rollout"] = _blob(rollout)
        pages.extend(panels)
        local, ordinal = group.owners.unbind(1)
        rows.append(x.flatten(0, 1).index_select(0, local))
        positions.append(ordinal)
    h = torch.zeros_like(baseline.h).view(-1, baseline.h.shape[-1])
    h = h.index_copy(0, torch.cat(positions), torch.cat(rows)).view_as(baseline.h)
    if len(world.cross_relations):
        h = model.encoder.layers[-1].cross_page(h, world.cross_relations, world.cross_links)
    for _, source, target, bits in world.cross_relations.tolist():
        edges[source, target] = bits
    for (source, target), bits in edges.items():
        if bits & 1:
            nodes[source].setdefault("zones", []).append(nodes[target]["label"])
        if bits & 4:
            nodes[source].setdefault("controllers", []).append(nodes[target]["label"])
    h = model.encoder.norm(h)
    value = model.encoder.value_head(h, world.valid)
    torch.testing.assert_close(h, baseline.h, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(value, baseline.v_pub_logit, atol=1e-4, rtol=1e-4)
    query = model.encoder.value_head.q_val
    keys = baseline.h[:, :n].view(1, n, query.size(1), -1).transpose(1, 2)
    focus = ((query @ keys.transpose(-1, -2)) * (query.size(-1) ** -0.5)).softmax(-1)[0, :, 0]
    return baseline, {
        "nodes": [nodes[i] for i in range(n)],
        "edges": [[a, b, m] for (a, b), m in sorted(edges.items())],
        "ordered": [row[1:] for row in world.links.tolist()],
        "pages": pages,
        "focus": _blob(focus),
        "v_pub": float(baseline.v_pub_logit.sigmoid()[0]),
        "scope": world.scope[0].tolist(),
        "h_max_error": float((baseline.h - h).abs().max()),
        "value_logit_error": float((value - baseline.v_pub_logit).abs().max()),
    }


def _cross_attention(decoder, h, valid, targets):
    previous = F.pad(targets[:, :-1], (1, 0), value=-1)
    frames = targets.new_zeros(len(targets))
    x = decoder._embed(h, frames, previous, 0)
    mask = valid[:, None, None, :]
    layers = []
    for layer in decoder.layers:
        memory = layer.memory(h)
        q, k, v = (layer.split_heads(z) for z in layer.qkv(layer.self_norm(x)).chunk(3, -1))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        hidden = x + layer.self_out(mixed.transpose(1, 2).flatten(2))
        q = layer.split_heads(layer.query(layer.cross_norm(hidden)))
        scores = (q @ memory[0].transpose(-2, -1)) * (q.size(-1) ** -0.5)
        layers.append(scores.masked_fill(~mask, -torch.inf).softmax(-1))
        x, _ = layer(x, memory, mask, frames, None)
    return torch.stack(layers, 1)


def _logp(decoder, h, valid, targets, legal, active):
    repeats = h.shape[0]
    frames = torch.arange(repeats, device=h.device).repeat_interleave(len(targets))
    y, mask, selected = (z.repeat((repeats,) + (1,) * (z.ndim - 1)) for z in (targets, legal, active))
    logits = decoder(h, valid, frames, y)
    step = logits.masked_fill(~mask, -torch.inf).log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return step.masked_fill(~selected, 0).sum(-1).view(repeats, len(targets))


def _attribution(model, encoded, actions, pair, chunk):
    base = encoded.h.detach()
    valid = encoded.valid
    n = int(valid.sum())
    with torch.enable_grad():
        h = base.clone().requires_grad_()
        value = model.encoder.value_head(h, valid).sigmoid()
        g = torch.autograd.grad(value.sum(), h)[0][0, :n]
        grad = {"value": _blob(g), "value_dot_h": (g * base[0, :n]).sum(-1).tolist()}
        if pair is not None:
            args = (actions.targets[pair], actions.legal[pair], actions.valid[pair])
            logp = _logp(model.decoder, h, valid, *args)
            contrast = logp[0, 0] - logp[0, 1]
            g = torch.autograd.grad(contrast, h)[0][0, :n]
            grad.update({"contrast": _blob(g), "contrast_dot_h": (g * base[0, :n]).sum(-1).tolist()})
    value_loo, contrast_loo = [], []
    with torch.no_grad():
        for i in range(0, n, chunk):
            ids = torch.arange(i, min(i + chunk, n), device=base.device)
            h = base.expand(len(ids), -1, -1).clone()
            h[torch.arange(len(ids), device=h.device), ids] = 0
            mask = valid.expand(len(ids), -1)
            value_loo.extend((model.encoder.value_head(h, mask).sigmoid() - value.detach()).tolist())
            if pair is not None:
                logp = _logp(model.decoder, h, mask, *args)
                contrast_loo.extend((logp[:, 0] - logp[:, 1] - contrast.detach()).tolist())
    return {**grad, "value_loo": value_loo, "contrast_loo": contrast_loo if pair is not None else None}


@torch.inference_mode(False)
@torch.no_grad()
def inspect_v4_frame(
    model: V4Model,
    world_batch: WorldBatch,
    *,
    sequences: PackedPaths,
    masks: PackedPaths,
    card_names: Mapping[int, str] | None = None,
    exhaustive: bool = True,
    action_names: Sequence[str] | None = None,
    response_indices: Sequence[int] | None = None,
    chunk_size: int = 8,
) -> dict:
    """在冻结模型上重放一帧，提取注意力、解码与编码后节点干预结果

    Args:
        model: eval 模式、FP32 的公开模型。探针不写参数、梯度或注册钩子。
        world_batch: 单个请求的分桶输入，可含多个归属页。
        sequences: 原生完整动作路径与偏移。
        masks: 对应的原生前缀掩码，包含结束符。
        card_names: 从公开环境卡表取得的零起始定义编号到可读牌名。
        exhaustive: 是否覆盖全部合法叶。截断集仅报告集合内排名。
        action_names: 可选、与路径原序对齐的原生动作说明。
        response_indices: 原生响应动作的索引。缺省按出牌、揭示和启动动词选择。
        chunk_size: 遮蔽节点时的并行副本数。

    Returns:
        可直接序列化的帧字典。稠密张量以无损压缩的小端 FP32 储存。

    Raises:
        ValueError: 帧数、模型模式、动作标签或数值精度不符合要求。
    """
    if len(world_batch.valid) != 1 or model.training or next(model.parameters()).dtype != torch.float32:
        raise ValueError("expected one frame and an eval-mode FP32 model")
    if torch.is_autocast_enabled(world_batch.valid.device.type) or chunk_size < 1:
        raise ValueError("disable autocast and use a positive chunk_size")
    encoded, result = _trace_encoder(model, world_batch, card_names or {})
    offsets = np.array([0, len(sequences["offsets"]) - 1])
    actions = ActionBatch.pack(encoded, sequences, offsets, masks)
    scores = model.decoder.score_sequences(encoded, sequences, offsets, masks)
    if action_names is not None and len(action_names) != len(scores.log_pi):
        raise ValueError("expected one action label per complete leaf")
    rank = scores.log_pi.argsort(descending=True, stable=True).tolist()
    if exhaustive and abs(float(scores.log_pi.exp().sum()) - 1) >= 1e-4:
        raise ValueError("exhaustive leaf probabilities do not sum to one")
    first = actions.targets[:, 0].tolist()
    passes = [j for j in rank if first[j] == 1]
    allowed = (
        set(response_indices)
        if response_indices is not None
        else {j for j in rank if first[j] in (5, 6, 7, 9, 15, 16, 17)}
    )
    if not allowed.issubset(set(rank) - set(passes)):
        raise ValueError("response indices must identify non-pass leaves in this frame")
    reacts = [j for j in rank if j in allowed]
    pair = [reacts[0], passes[0]] if len(passes) == 1 and reacts else None
    best = rank[:5]
    cross = _cross_attention(model.decoder, encoded.h, encoded.valid, actions.targets[best])
    result.update(
        {
            "exhaustive": exhaustive,
            "count": len(rank),
            "leaf_mass": float(scores.log_pi.exp().sum()),
            "contrast_pair": pair,
            "actions": [],
            "attribution": _attribution(model, encoded, actions, pair, chunk_size),
        }
    )
    n = len(result["nodes"])
    for k, j in enumerate(best):
        t = int(actions.valid[j].sum())
        start, end = sequences["offsets"][j : j + 2]
        symbols = np.asarray(sequences["symbols"])[start:end, :2].tolist()
        captions = [
            _VERBS[x] if kind == 0 else (result["nodes"][x]["label"] if kind == 1 else str(x)) for kind, x in symbols
        ]
        result["actions"].append(
            {
                "index": j,
                "name": str(action_names[j]) if action_names is not None else " → ".join(captions),
                "steps": captions,
                "log_p_t": scores.log_p_t[j, :t].tolist(),
                "log_pi": float(scores.log_pi[j]),
                "cross": _blob(cross[k, :, :, :t, :n]),
            }
        )
    return result


def export_inspector_html(
    path: str | Path,
    frames: Mapping[str, dict],
    *,
    model: V4Model,
    previous_model: V4Model | None = None,
    checkpoint: str = "u008000",
    previous_checkpoint: str = "u004750",
) -> None:
    """导出自包含、可离线选择帧和实体的交互报告

    Args:
        path: HTML 输出路径。
        frames: 帧名到 inspect_v4_frame 返回值的有序映射。
        model: 生成帧数据的模型，读取其逐层关系权重。
        previous_model: 可选的对照 checkpoint 模型。
        checkpoint: 当前权重名称。
        previous_checkpoint: 对照权重名称。
    """
    if not frames:
        raise ValueError("expected at least one inspected frame")
    weights = {checkpoint: [layer.rel_bias.weight.detach().cpu().tolist() for layer in model.encoder.layers]}
    if previous_model is not None:
        weights[previous_checkpoint] = [
            layer.rel_bias.weight.detach().cpu().tolist() for layer in previous_model.encoder.layers
        ]
    payload = json.dumps(
        {"frames": frames, "weights": weights, "relations": RELATIONS},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(HTML.replace("/*V4_DATA*/", payload), encoding="utf-8")
