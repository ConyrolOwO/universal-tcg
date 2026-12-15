"""显式 V5 阶段接力。普通恢复仍要求现有规则和网络形状完全相容。"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import torch

from tcg_ai.v4.config import V4ModelConfig
from tcg_ai.v4.rules import Feat4Rules

if TYPE_CHECKING:
    from argparse import Namespace


@dataclass(frozen=True)
class Relay:
    """一条训练分支的学习率与后果梯度进度，按完整更新号恢复。

    Attributes:
        name: 在完整断点内稳定标识本阶段。同名中断恢复必须使用相同训练设置。
        origin: 父断点的步号。
        initial_lr: 父断点中实际保存的主参数组学习率。
        target_lr: 此阶段的稳定学习率。
        ramp_steps: 线性回升的更新数。零表示固定目标学习率。
        f_origin: 首次加入后果头的步号，跨阶段继续计时。
        head_only: 起步期 F 仅对辅助头反传的步数。
        f_ramp: 后续开放主干梯度的步数。
        policy: 探索、作用范围与辅助损失的关键实验条件。
    """

    name: str
    origin: int
    initial_lr: float
    target_lr: float
    ramp_steps: int
    f_origin: int | None
    head_only: int
    f_ramp: int
    policy: dict[str, Any]

    def lr(self, update: int) -> float:
        """计算当前接力阶段的学习率

        Args:
            update: 从训练原点累计的更新编号。

        Returns:
            有爬坡时首步沿用父断点学习率，末步达到目标值。

        Raises:
            ValueError: 更新编号没有超过父断点。
        """
        if update <= self.origin:
            raise ValueError("update must follow relay origin")
        if self.ramp_steps <= 1 or update >= self.origin + self.ramp_steps:
            return self.target_lr
        frac = (update - self.origin - 1) / (self.ramp_steps - 1)
        return self.initial_lr + (self.target_lr - self.initial_lr) * frac

    def shared(self, update: int) -> float:
        """计算后果辅助损失对共享网络的梯度倍率

        Args:
            update: 从训练原点累计的更新编号。

        Returns:
            从零到一的倍率，辅助头自身的权重保持不变。
        """
        if self.f_origin is None:
            return 0.0
        step = update - self.f_origin - self.head_only
        if step <= 0:
            return 0.0
        return min(1.0, step / max(1, self.f_ramp))


def _with_gate(state, config):
    if "encoder.deck_gate" in state:
        raise ValueError("source gate contradicts checkpoint config")
    if not config.use_deck_summary:
        raise ValueError("target missing deck gate")
    return {**state, "encoder.deck_gate": torch.zeros(())}


def _upgrade_optimizer(saved, target):
    groups = saved["param_groups"]
    new = target.state_dict()["param_groups"]
    if len(groups) != 1 or len(new) != 2 or new[1].get("name") != "deck_gate":
        raise ValueError("expected one legacy group and one new gate")
    if groups[0]["params"] != new[0]["params"] or set(saved["state"]).difference(groups[0]["params"]):
        raise ValueError("optimizer parameter order mismatch")
    for i, param in zip(groups[0]["params"], target.param_groups[0]["params"], strict=True):
        moment = saved["state"].get(i, {})
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in moment and moment[key].shape != param.shape:
                raise ValueError(f"optimizer moment shape mismatch at {i}")
    return {**saved, "param_groups": [groups[0], new[1]]}


def _supervision_identity(root, rules):
    if not root:
        return None
    manifest = (root / "manifest.json").read_bytes()
    index = json.loads(manifest)
    meta = index.get("meta", {})
    if meta.get("split") not in (None, "train"):
        raise ValueError("held-out supervision cannot be used for training")
    if meta.get("action_rules"):
        src = Feat4Rules.from_replay(meta)
        # 树内跳过唯一转移不影响单帧选票，其他配置必须相同。
        if src != Feat4Rules(
            rules.fold_equivalent_runes, src.skip_forced, rules.payment_version, rules.suppress_basic_runes
        ):
            raise ValueError("supervision ballot mismatch")
    digest = hashlib.sha256(manifest)
    for path in sorted(root.rglob("*.npz")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare_relay(
    ckpt: dict[str, Any],
    args: Namespace,
    config: V4ModelConfig,
    rules: Feat4Rules,
    metadata: dict[str, str],
    optimizer: torch.optim.AdamW,
    exploiter_optimizer: torch.optim.AdamW | None,
) -> Relay:
    """校验完整接力断点，按白名单迁移模型、参考网、利用者和 AdamW。

    Args:
        ckpt: 仅在内存中迁移的完整训练断点。
        args: 显式指定阶段的训练参数。
        config: 目标模型配置。
        rules: 目标规则投影。
        metadata: 实际卡表、嵌入及规则包指纹。
        optimizer: 已按新参数顺序构造的主优化器。
        exploiter_optimizer: 利用者优化器，未启用时为 None。

    Returns:
        应保存到所有后续完整断点的接力进度。

    Raises:
        ValueError: 未授权的参数形状、规则、资产、进度或接力方向改变。
    """
    if not args.v5_stage or ckpt.get("feat_abi_version") != "feat4" or ckpt.get("tier") != args.tier:
        raise ValueError("V5 relay requires a named stage and matching feat4 tier")
    for key, value in metadata.items():
        if key == "pack_sha256" and key not in ckpt and ckpt.get("v5_relay") is None:
            # V4.5 旧完整断点不含包指纹，外部在母本汇总核对。
            continue
        if ckpt.get(key) != value:
            raise ValueError(f"V5 relay {key} mismatch")
    if not ckpt.get("optimizer") or "model_config" not in ckpt:
        raise ValueError("V5 relay requires a complete optimizer checkpoint")
    if (
        bool(ckpt.get("exploiter")) != (exploiter_optimizer is not None)
        or bool(ckpt.get("league")) != args.enable_league
    ):
        raise ValueError("V5 relay must preserve league and exploiter state")
    if (ckpt.get("all_pass_aux") is not None) != (args.all_pass_aux_weight > 0):
        raise ValueError("V5 relay must preserve the all-pass head")
    saved = V4ModelConfig(**ckpt["model_config"])
    if ckpt.get("use_deck_summary", saved.use_deck_summary) is not saved.use_deck_summary:
        raise ValueError("inconsistent use_deck_summary")
    add_gate = config.use_deck_summary and not saved.use_deck_summary
    target = asdict(config)
    if add_gate:
        target.update(use_deck_summary=False, own_deck_only=False)
    if asdict(saved) != target:
        raise ValueError("V5 relay architecture mismatch")
    version = Feat4Rules.from_replay(ckpt)
    # 旧 V4.5 完整断点未保存折叠参数。首次显式接力使用本次声明的折叠配置，
    # 只把支付版本解读为 V0。已记录规则的断点仍要求折叠和跳过设置一致。
    if "action_rules" not in ckpt:
        if ckpt.get("v5_relay") is not None:
            raise ValueError("V5 checkpoint missing action_rules")
        version = Feat4Rules(rules.fold_equivalent_runes, rules.skip_forced, 0)
    if rules != version and not (
        rules.payment_version == 2
        and version.payment_version in (0, 1)
        and rules.fold_equivalent_runes == version.fold_equivalent_runes
        and rules.skip_forced == version.skip_forced
    ):
        raise ValueError("V5 relay only allows an explicit V0/V1 to V2 transition")
    previous = ckpt.get("v5_relay")
    old_head = ckpt.get("consequence_aux") is not None
    if old_head and not args.online_consequence:
        raise ValueError("V5 relay cannot silently discard the consequence head")
    new_head = args.online_consequence and not old_head
    step = int(ckpt["update"])
    lr = float(ckpt["optimizer"]["param_groups"][0]["lr"])
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("invalid checkpoint learning rate")
    policy = {
        k: getattr(args, k)
        for k in (
            "proposal_mode",
            "epsilon_chain",
            "temperature",
            "online_consequence",
            "consequence_aux_weight",
            "consequence_batch",
            "consequence_interval",
            "consequence_lr_mult",
            "consequence_sample_prob",
            "consequence_max_per_step",
            "consequence_min_ready",
            "consequence_capacity",
            "consequence_neutral_keep",
            "fork_rank_weight",
            "fork_rank_batch",
            "fork_rank_interval",
            "deck_gate_lr_mult",
            "own_deck_only",
            "use_deck_summary",
            "num_envs",
            "unroll_steps",
            "all_pass_aux_weight",
            "online_all_pass",
            "policy_mode",
            "pub_value_mode",
            "weight_decay",
            "entropy_coef",
            "rnad_eta",
            "bf16",
            "seed",
        )
    }
    policy.update(
        action_rules=rules.metadata(),
        chain_supervision_dir=str(args.chain_supervision_dir or ""),
        supervision_sha256=_supervision_identity(args.chain_supervision_dir, rules),
    )
    same = previous is not None and previous["name"] == args.v5_stage
    origin = previous["origin"] if same else step
    f_origin = previous.get("f_origin") if previous else None
    if new_head:
        f_origin = step
    elif old_head and f_origin is None:
        # 已训练的旧 G2 辅助头无需重新预热。
        f_origin = step - args.consequence_head_only - args.consequence_ramp
    schedule = Relay(
        args.v5_stage,
        origin,
        previous["initial_lr"] if same else lr,
        args.lr,
        args.relay_ramp_steps,
        f_origin,
        args.consequence_head_only,
        args.consequence_ramp,
        policy,
    )
    if same and (asdict(schedule) != previous or not math.isclose(lr, schedule.lr(step), rel_tol=1e-8)):
        raise ValueError("changed V5 settings on interruption resume; choose a new stage name")
    if add_gate:
        # 仅增加一个零标量。原先参数的顺序与动量保持不变。
        for state, opt in ((ckpt, optimizer), (ckpt.get("exploiter"), exploiter_optimizer)):
            if state is None:
                continue
            for key in ("model", "reg_net", "target_net"):
                if key in state:
                    state[key] = _with_gate(state[key], config)
            state["optimizer"] = _upgrade_optimizer(state["optimizer"], opt)
    return schedule
