"""feat4 统一动作配置与逐请求原生回放"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Feat4Rules:
    """从同一配置生成环境参数、搜索参数和可核验的回放元数据

    Attributes:
        fold_equivalent_runes: 环境和搜索是否同时折叠严格等价的符文。
        skip_forced: 树内对精确唯一的后继请求跳过网络，照常提交原生动作。
        payment_version: 自动报价版本，0 为 Legacy，1 为 Overlap，2 为 Auto。
        suppress_basic_runes: 仅从 AI 普通优先权候选中去掉独立符文操作，V2 默认开启。
        allow_banned: 是否放行禁卡构筑（仅用于全量人类卡组池等离线训练场景）。

    Raises:
        ValueError: 值类型错误或未知支付版本。
    """

    fold_equivalent_runes: bool = False
    skip_forced: bool = False
    payment_version: int = 0
    suppress_basic_runes: bool | None = None
    allow_banned: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.fold_equivalent_runes) is not bool
            or type(self.skip_forced) is not bool
            or type(self.allow_banned) is not bool
        ):
            raise ValueError("fold_equivalent_runes, skip_forced and allow_banned must be boolean")
        if type(self.payment_version) is not int or self.payment_version not in (0, 1, 2):
            raise ValueError("payment_version must be 0 (Legacy), 1 (Overlap) or 2 (Auto)")
        if self.suppress_basic_runes is None:
            object.__setattr__(self, "suppress_basic_runes", self.payment_version == 2)
        elif type(self.suppress_basic_runes) is not bool:
            raise ValueError("suppress_basic_runes must be boolean")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Feat4Rules:
        """从共享命令行读取动作配置

        Args:
            args: 解析后的参数，旧入口可以省略新字段。

        Returns:
            具有显式开关及版本号的配置。
        """
        return cls(
            getattr(args, "fold_equivalent_runes", False),
            getattr(args, "skip_forced", False),
            getattr(args, "payment_version", 0),
            getattr(args, "suppress_basic_runes", None),
            getattr(args, "allow_banned", False),
        )

    def pool_kwargs(self) -> dict[str, bool | int]:
        """生成环境配置

        Returns:
            创建 Feat4EnvPool 的关键字参数。关闭新功能时兼容旧版扩展。
        """
        result: dict[str, bool | int] = {"fold_equivalent_runes": self.fold_equivalent_runes}
        if self.payment_version:
            result["payment_version"] = self.payment_version
        if self.skip_forced:
            result["skip_forced"] = True
        if self.payment_version == 2 or self.suppress_basic_runes:
            result["suppress_basic_runes"] = bool(self.suppress_basic_runes)
        if self.allow_banned:
            result["allow_banned"] = True
        return result

    def search_options(self) -> dict[str, bool]:
        """生成搜索配置

        Returns:
            树根和全部后继共用的折叠与唯一推进参数。
        """
        return {"unified_fold": self.fold_equivalent_runes, "skip_forced": self.skip_forced}

    def metadata(self) -> dict[str, bool | int]:
        """导出完整有效配置

        Returns:
            可用于回放的动作设置，包括使用默认值的字段。
        """
        meta: dict[str, bool | int] = {
            "fold_equivalent_runes": self.fold_equivalent_runes,
            "payment_version": self.payment_version,
            "suppress_basic_runes": bool(self.suppress_basic_runes),
            **self.search_options(),
        }
        if self.allow_banned:
            meta["allow_banned"] = True
        return meta

    @classmethod
    def from_replay(cls, record: dict[str, Any]) -> Feat4Rules:
        """读取回放动作配置

        Args:
            record: 含 action_rules 的回放记录或旧版记录。

        Returns:
            完整动作配置。旧记录缺失 action_rules 时按 V0 解读。

        Raises:
            ValueError: 新格式字段不完整，版本未知或折叠开关矛盾。
        """
        if "action_rules" not in record:
            return cls()
        values = record["action_rules"]
        if not isinstance(values, dict):
            raise ValueError("invalid action_rules in replay")
        if "suppress_basic_runes" not in values and values.get("payment_version") in (0, 1):
            values = {**values, "suppress_basic_runes": False}
        allow_banned = values.get("allow_banned", False)
        if type(allow_banned) is not bool:
            raise ValueError("invalid allow_banned in replay")
        base_values = {k: v for k, v in values.items() if k != "allow_banned"}
        if base_values.keys() != cls().metadata().keys() or type(base_values["suppress_basic_runes"]) is not bool:
            raise ValueError("invalid action_rules in replay")
        if base_values["unified_fold"] is not base_values["fold_equivalent_runes"]:
            raise ValueError("inconsistent unified_fold in replay")
        return cls(
            base_values["fold_equivalent_runes"],
            base_values["skip_forced"],
            base_values["payment_version"],
            base_values["suppress_basic_runes"],
            allow_banned,
        )

    def check_pool(self, pool: Any) -> None:
        """在首次提交前核验环境

        Args:
            pool: 拟使用的 feat4 环境池。

        Raises:
            ValueError: 支付、候选或搜索配置与回放记录不符。
        """
        active = Feat4Rules(
            pool.fold_equivalent_runes,
            getattr(pool, "skip_forced", False),
            getattr(pool, "payment_version", 0),
            getattr(pool, "suppress_basic_runes", False),
            getattr(pool, "allow_banned", False),
        )
        if active != self:
            raise ValueError(f"replay action_rules mismatch: expected {self}, got {active}")


def add_rule_arguments(cli: argparse.ArgumentParser, *, search: bool = True) -> None:
    """注册显式动作开关

    Args:
        cli: 目标入口的命令行解析器。
        search: 启用树内唯一推进选项。纯策略和训练入口设为 False。
    """
    cli.add_argument(
        "--fold-equivalent-runes",
        "--unified-fold",
        action="store_true",
        help="环境和搜索统一折叠可证明等价的基本符文操作",
    )
    if search:
        cli.add_argument("--skip-forced", action="store_true", help="树内唯一后继按原生请求提交并跳过网络")
    cli.add_argument(
        "--payment-version", type=int, choices=(0, 1, 2), default=0, help="自动支付版本，0 Legacy，1 Overlap，2 Auto"
    )
    cli.add_argument(
        "--suppress-basic-runes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="AI 过滤普通独立横置和回收，V2 默认开启",
    )
    cli.add_argument(
        "--allow-banned",
        action="store_true",
        help="允许环境池使用含禁卡构筑（仅限离线全量人类卡组池训练与诊断）",
    )


def replay_native(pool: Any, record: dict[str, Any]) -> int | None:
    """在单槽环境依次重放完整的原生动作，保留双方响应及唯一请求

    Args:
        pool: 按回放规则创建的单槽环境。
        record: 包含 action_rules、decks、seed、first_seat、history 及可选 winner 的回放。

    Returns:
        终局胜者席位，尚未终局时返回 None。

    Raises:
        ValueError: 配置、原生动作、终局请求数或胜者不符。
    """
    Feat4Rules.from_replay(record).check_pool(pool)
    first, second = [pool.deck_ids.index(name) for name in record["decks"]]
    pool.reset([(first, second, record["seed"])], first_seat=record["first_seat"])
    winner = None
    for path in record["history"]:
        if winner is not None:
            raise ValueError("extra replay action after terminal state")
        (winner,) = pool.step([(0, path)])
    if "winner" in record and winner != record["winner"]:
        raise ValueError("replay winner mismatch")
    return winner
