"""完整动作上的链响应探索及其离策略采样诊断。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from tcg_ai.v4.actions import WirePath


@dataclass(frozen=True)
class ChainAction:
    """完整规范动作及其采集概率

    Attributes:
        index: 叶子在输入中的位置。
        path: 原生规范路径。
        behavior_logp: 混合行为策略下整条路径的对数概率。
        is_chain_window: 当前是否为链窗口。
        non_pass: 本次采样是否为非 Pass。
        eligible: 当前链窗口是否有合法非 Pass。
        ratio: 未经截断的联合 π/μ。
    """

    index: int
    path: WirePath
    behavior_logp: float
    is_chain_window: bool
    non_pass: bool
    eligible: bool
    ratio: float


@torch.no_grad()
def sample_chain_action(
    log_pi: Tensor,
    paths: Sequence[WirePath],
    *,
    is_chain_window: bool,
    epsilon_chain: float = 0.1,
    generator: torch.Generator | None = None,
) -> ChainAction:
    """在完整叶集上混入均匀非 Pass 质量，不按前缀或符号独立加噪

    Args:
        log_pi: 单帧全部合法动作的原始联合对数概率。
        paths: 与概率同序的完整规范路径。
        is_chain_window: 是否为链响应窗口。
        epsilon_chain: 非 Pass 探索底噪，须给原策略保留正质量。
        generator: 与输入同设备的随机数生成器。

    Returns:
        采样动作与实际行为概率。完整叶概率等于沿途各前缀条件概率的乘积。

    Raises:
        ValueError: 非完整分布、空路径或非法底噪。
    """
    if not 0 <= epsilon_chain < 1 or not len(paths) or log_pi.shape != (len(paths),):
        raise ValueError("expected 0 <= epsilon_chain < 1 and one score per path")
    if any(not len(p) or p[-1][0] != 0 or p[-1][1] != 0 for p in paths):
        raise ValueError("expected complete paths ending in STOP")
    if len({tuple(map(tuple, path)) for path in paths}) != len(paths):
        raise ValueError("duplicate canonical action in exploration distribution")
    logp = log_pi.double()
    norm = torch.logsumexp(logp, 0)
    if not torch.isfinite(logp).all() or not abs(norm.item()) < 1e-5:
        raise ValueError("chain exploration requires exhaustive normalized leaf scores")
    logp = logp - norm
    # Verb::Pass = 1。整数和指针同值时不属于 Pass。
    alternatives = [not (p[0][0] == 0 and p[0][1] == 1) for p in paths]
    n = sum(alternatives)
    eligible = bool(is_chain_window and n)
    log_mu = logp
    if eligible and epsilon_chain:
        mix = torch.full_like(logp, -torch.inf)
        mix[torch.as_tensor(alternatives, device=logp.device)] = math.log(epsilon_chain / n)
        log_mu = torch.logaddexp(logp + math.log1p(-epsilon_chain), mix)
    i = int(torch.multinomial(log_mu.exp(), 1, generator=generator).item())
    ratio = (logp[i] - log_mu[i]).exp().item()
    return ChainAction(i, paths[i], log_mu[i].item(), bool(is_chain_window), bool(alternatives[i]), eligible, ratio)


@dataclass
class ChainDiagnostics:
    """按完整请求统计链窗口曝光、非 Pass 选择和窗口内未裁剪 ESS

    Attributes:
        requests: 已采样的决策数。
        windows: 链窗口决策数。
        eligible: 存在合法非 Pass 的窗口数。
        non_pass: 选中非 Pass 的窗口数。
        sum_ratio: 窗口内联合概率比之和。
        sum_square: 窗口内联合概率比的平方和。
    """

    requests: int = 0
    windows: int = 0
    eligible: int = 0
    non_pass: int = 0
    sum_ratio: float = 0.0
    sum_square: float = 0.0

    def record(self, action: ChainAction) -> None:
        """计入本次实际采样的完整动作

        Args:
            action: 单次请求的采样结果。
        """
        self.requests += 1
        if action.is_chain_window:
            self.windows += 1
            self.eligible += int(action.eligible)
            self.non_pass += int(action.non_pass)
            self.sum_ratio += action.ratio
            self.sum_square += action.ratio**2

    def metrics(self) -> dict[str, float]:
        """返回窗口占全部请求比例、可响应占窗口比例、窗口非 Pass 比例及窗口 ESS"""
        return {
            "chain_window_rate": self.windows / max(1, self.requests),
            "chain_eligible_rate": self.eligible / max(1, self.windows),
            "chain_non_pass_rate": self.non_pass / max(1, self.windows),
            "chain_ess": self.sum_ratio**2 / self.sum_square if self.sum_square else 0.0,
        }
