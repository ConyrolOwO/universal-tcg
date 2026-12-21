"""规范动作、JSON 编解码与中文描述。

规范动作是 原生引擎的 `(kind, payload)` 元组：

- `option`：单个候选下标；
- `set` / `ordered`：候选下标列表；
- `allocate`：`[(候选下标, 数量)]` 列表；
- `amount`：数值选票的取值（引擎原生线动作，Codex 复盘历史里会出现）。

模型使用符号路径表示动作，由推理适配器负责与本模块互转。
"""

from __future__ import annotations

from typing import Any

Action = tuple[str, Any]

#: 引擎接受的五种动作类型。
ACTION_KINDS: tuple[str, ...] = ("option", "set", "ordered", "allocate", "amount")


def normalize_action(kind: str, payload: Any) -> Action:
    """把接口传入的松散动作规范化成 `(kind, payload)`。

    Args:
        kind: 动作类型，取值为 `option` / `set` / `ordered` / `allocate` / `amount`。
        payload: 原始载荷。

    Returns:
        规范化后的动作元组。

    Raises:
        ValueError: 动作类型未知或载荷不合法。
    """
    if kind not in ACTION_KINDS:
        raise ValueError(f"未知动作类型：{kind}")
    if kind == "option":
        return ("option", int(payload))
    if kind == "amount":
        value = payload[0] if isinstance(payload, (list, tuple)) else payload
        return ("amount", int(value))
    if kind in ("set", "ordered"):
        if not isinstance(payload, (list, tuple)):
            raise ValueError(f"{kind} 动作需要候选下标列表")
        return (kind, [int(x) for x in payload])
    if not isinstance(payload, (list, tuple)):
        raise ValueError("allocate 动作需要 [下标, 数量] 列表")
    pairs: list[tuple[int, int]] = []
    for item in payload:
        idx, amount = int(item[0]), int(item[1])
        if amount > 0:
            pairs.append((idx, amount))
    return ("allocate", pairs)


def action_to_json(action: Action) -> list[Any]:
    """把动作转成可 JSON 序列化的 `[kind, payload]`。

    Args:
        action: 规范动作。

    Returns:
        可直接写入日志或导出文件的列表。
    """
    kind, payload = action
    if kind == "allocate":
        return [kind, [[int(i), int(a)] for i, a in payload]]
    if kind in ("option", "amount"):
        return [kind, int(payload)]
    return [kind, [int(x) for x in payload]]


def action_from_json(obj: Any) -> Action:
    """从 `[kind, payload]` 还原规范动作。

    Args:
        obj: 日志或复盘文件里的一行动作。

    Returns:
        规范动作。

    Raises:
        ValueError: 结构不合法。
    """
    if not isinstance(obj, (list, tuple)) or len(obj) != 2:
        raise ValueError("动作必须是 [kind, payload]")
    return normalize_action(str(obj[0]), obj[1])


def action_text(action: Action, candidates: list[dict[str, Any]], label: Any) -> str:
    """把动作渲染成中文描述。

    Args:
        action: 规范动作。
        candidates: 该动作所属选票的候选列表。
        label: 把单个候选渲染成中文的可调用对象。

    Returns:
        中文动作描述。
    """
    kind, payload = action
    by_idx = {int(c["idx"]): c for c in candidates if isinstance(c, dict) and "idx" in c}
    if kind == "amount":
        return f"数值 {payload}"
    if kind == "option":
        cand = by_idx.get(int(payload))
        return label(cand) if cand else f"选项 #{payload}"
    if kind in ("set", "ordered"):
        if not payload:
            return "确认（空选）"
        tag = "排序" if kind == "ordered" else "多选"
        parts = [label(by_idx[i]) if i in by_idx else f"#{i}" for i in payload]
        return f"{tag}: " + " / ".join(parts)
    parts = [f"{label(by_idx[i]) if i in by_idx else '#' + str(i)} ×{amt}" for i, amt in payload]
    return "分配: " + ", ".join(parts)
