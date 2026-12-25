"""P0 外部真人棋力标定套件（Human Calibration Protocol & Tracker）

严格对齐诚实 80% 终极目标分母：
“在未参与训练的合法构筑（`unseen`）、闭表（`closed`）、正常思考时间、先后手平衡的条件下，
对熟练真人玩家（`skilled`）达到 80% 胜率。”

核心能力：
1. 兼容读取工作台完整复盘导出（`scope == "full_replay"` / `scope == "seat"`）与人工/ArenaBar 登记表（JSON/JSONL）；
2. 基于规范化主牌组签名（`legend + chosen_champion + main`，与文件名/顺序/备牌无关）自动核验 `seen` / `unseen`，
   防止“训练见过构筑被误标为未见构筑”污染诚实分母；
3. 四维正交分层统计（`player_tier × deck_novelty × visibility × seat`），附带先后手平衡、思考时间、
   作弊/X-Ray/教练提示与异常中断审计；
4. 80% 熟练真人诚实认证门禁：精确胜率、Wilson 95% CI、配对整簇 Bootstrap 95% CI、
   120 局（60 对）`>= 93/120` 进度跟踪，以及精确 Wald SPRT（$H_0: p \\le 0.70$ vs $H_1: p \\ge 0.80$）
   提前判定与达成 95% 把握所需剩余局数估算；
5. 一键导出 JSON 战报、Obsidian 可直接粘贴的中文 Markdown 分层报表、`--init-template` 空白登记表
   与 `--smoke` 离线合成演练入口。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: 真人标定报告 Schema 版本号。
HUMAN_CALIBRATION_SCHEMA = "tcg-human-calibration/1"
#: 玩家水平三层定义。
VALID_PLAYER_TIERS: tuple[str, ...] = ("casual", "skilled", "competitive")
#: 构筑新颖度两档定义。
VALID_DECK_NOVELTY: tuple[str, ...] = ("seen", "unseen")
#: 信息模式两档定义。
VALID_VISIBILITY: tuple[str, ...] = ("open", "closed")
#: 先后手席位两档定义。
VALID_SEATS: tuple[str, ...] = ("first", "second")
#: 熟练真人主认证标准样本量（60 对 = 120 局）。
CERT_TARGET_GAMES = 120
#: 120 局主认证通过最低胜场线（93/120 = 77.5%，单侧拒绝 p0=0.70）。
CERT_MIN_WINS_AT_120 = 93
#: SPRT 提前通过的最小样本保护门槛（至少 20 对 = 40 局且先后手平衡）。
DEFAULT_MIN_SPRT_GAMES = 40
#: 默认正常思考时间上限（单步最大思考秒数，默认 180 秒）。
DEFAULT_MAX_THINK_TIME_SEC = 180.0
#: Bootstrap 重抽默认次数与种子。
DEFAULT_BOOTSTRAP_REPS = 20_000
DEFAULT_BOOTSTRAP_SEED = 181213

_TIER_ZH = {"casual": "普通玩家", "skilled": "熟练玩家", "competitive": "竞技玩家"}
_NOVELTY_ZH = {"seen": "训练见过", "unseen": "未见合法构筑"}
_VISIBILITY_ZH = {"open": "开表", "closed": "闭表"}
_SEAT_ZH = {"first": "先手", "second": "后手"}


def _normalize_card_entries(entries: Any) -> list[tuple[str, int]]:
    """把构筑某一区的卡牌条目规范化为 `(card_id, count)` 排序累加列表"""
    counts: Counter[str] = Counter()
    if isinstance(entries, Mapping):
        for cid, cnt in entries.items():
            c = int(cnt)
            if c > 0:
                counts[str(cid).strip()] += c
    elif isinstance(entries, Sequence) and not isinstance(entries, (str, bytes)):
        for item in entries:
            if isinstance(item, Mapping):
                cid = str(item.get("card_id") or item.get("id") or "").strip()
                c = int(item.get("count", 1))
                if cid and c > 0:
                    counts[cid] += c
            elif isinstance(item, str) and item.strip():
                counts[item.strip()] += 1
    return sorted(counts.items())


def _extract_sections(deck_obj: Mapping[str, Any]) -> Mapping[str, Any]:
    """从包装构筑对象或裸构筑对象提取 `sections` 映射"""
    if "deck" in deck_obj and isinstance(deck_obj["deck"], Mapping):
        inner = deck_obj["deck"]
        if "sections" in inner and isinstance(inner["sections"], Mapping):
            return inner["sections"]
        return inner
    if "sections" in deck_obj and isinstance(deck_obj["sections"], Mapping):
        return deck_obj["sections"]
    return deck_obj


def canonical_mainboard_signature(deck_obj: Mapping[str, Any]) -> str:
    """计算构筑的规范化主牌组 SHA-256 签名（忽略文件名、牌序、战场与备牌）

    主牌组由 `legend`、`chosen_champion` 与 `main` 三个核心区唯一定义；
    相同主牌换名或重排后签名完全一致，用于自动识别训练见过构筑并防止误标。

    Args:
        deck_obj: 构筑 JSON 字典（兼容赛事包、`arenabar_human_all` 与裸 `sections` 结构）。

    Returns:
        64 位小写十六进制 SHA-256 签名。

    Raises:
        ValueError: 构筑缺少全部主牌核心区（`legend` / `chosen_champion` / `main`）。
    """
    sections = _extract_sections(deck_obj)
    payload = {
        "legend": _normalize_card_entries(sections.get("legend")),
        "chosen_champion": _normalize_card_entries(sections.get("chosen_champion")),
        "main": _normalize_card_entries(sections.get("main")),
    }
    if not any(payload.values()):
        raise ValueError("deck object lacks legend/chosen_champion/main sections")
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class SeenDeckIndex:
    """已参与训练构筑的规范化签名索引，用于自动核验 `seen` / `unseen` 防误标"""

    def __init__(self) -> None:
        """初始化空索引"""
        self._by_main_sig: dict[str, set[str]] = defaultdict(set)
        self._by_deck_id: dict[str, str] = {}
        self._by_file_sha: dict[str, str] = {}

    @property
    def total_decks(self) -> int:
        """已登记的训练构筑条数"""
        return len(self._by_deck_id)

    @property
    def unique_mainboard_signatures(self) -> int:
        """去重后的规范化主牌组签名数"""
        return len(self._by_main_sig)

    def add_deck(
        self,
        deck_obj: Mapping[str, Any],
        *,
        deck_id: str | None = None,
        file_sha256: str | None = None,
    ) -> str:
        """向索引登记单套训练构筑

        Args:
            deck_obj: 构筑 JSON 对象。
            deck_id: 可选构筑标识；缺省从 `deck_obj["deck_id"]` 提取。
            file_sha256: 可选原始文件 SHA-256。

        Returns:
            该构筑的规范化主牌组签名。
        """
        sig = canonical_mainboard_signature(deck_obj)
        resolved_id = str(deck_id or deck_obj.get("deck_id") or sig[:12]).strip()
        self._by_main_sig[sig].add(resolved_id)
        self._by_deck_id[resolved_id] = sig
        if file_sha256:
            self._by_file_sha[str(file_sha256).lower()] = resolved_id
        return sig

    @classmethod
    def from_dirs(cls, directories: Sequence[Path]) -> SeenDeckIndex:
        """递归扫描一个或多个训练卡组目录并构建主牌组签名索引

        Args:
            directories: 训练卡组目录列表（如 `decks/tournament`、`arenabar_human_all`）。

        Returns:
            已索引全部合法 JSON 构筑的 `SeenDeckIndex`。

        Raises:
            FileNotFoundError: 指定目录不存在。
        """
        index = cls()
        for folder in directories:
            root = Path(folder)
            if not root.exists():
                raise FileNotFoundError(f"seen deck directory not found: {root}")
            paths = [root] if root.is_file() else sorted(root.rglob("*.json"))
            for path in paths:
                raw_bytes = path.read_bytes()
                data = json.loads(raw_bytes.decode("utf-8-sig"))
                if not isinstance(data, Mapping):
                    continue
                try:
                    index.add_deck(
                        data,
                        deck_id=str(data.get("deck_id") or path.stem),
                        file_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                    )
                except ValueError:
                    continue
        return index

    def classify(
        self,
        *,
        deck_obj: Mapping[str, Any] | None = None,
        deck_id: str | None = None,
        file_sha256: str | None = None,
    ) -> tuple[str | None, str]:
        """按主牌组签名优先、文件摘要与 ID 兜底的顺序判定构筑是否见过

        Args:
            deck_obj: 可选构筑完整字典（最高优先级，按规范化主牌组签名精确核验）。
            deck_id: 可选构筑 ID。
            file_sha256: 可选构筑文件 SHA-256。

        Returns:
            `(novelty, reason)` 二元组，其中 `novelty` 为 `"seen"`、`"unseen"` 或 `None`（缺少可核验信息）。
        """
        if deck_obj is not None:
            sig = canonical_mainboard_signature(deck_obj)
            matched = self._by_main_sig.get(sig)
            if matched:
                sample = sorted(matched)[0]
                return "seen", f"mainboard_signature_match:{sample}"
            return "unseen", f"mainboard_signature_novel:{sig[:12]}"
        if file_sha256:
            hit_id = self._by_file_sha.get(str(file_sha256).lower())
            if hit_id is not None:
                return "seen", f"file_sha256_match:{hit_id}"
        if deck_id:
            clean_id = str(deck_id).strip()
            if clean_id in self._by_deck_id:
                return "seen", f"deck_id_match:{clean_id}"
            if self._by_deck_id:
                return "unseen", f"deck_id_not_in_seen_index:{clean_id}"
        return None, "unverified"


@dataclass(frozen=True)
class HumanGameRecord:
    """标准化后的单局真人对抗记录

    Attributes:
        game_id: 唯一局号（如工作台 `match_id`）。
        pair_id: 可选配对发牌簇 ID（同簇两局互换先后手）。
        ai_model_id: 受测 AI 模型 ID（如 `v4_nemesis_v2_u13723`）。
        ai_budget: 受测 AI 思考预算档位（如 `m1_standard`）。
        player_id: 匿名化真人牌手标识。
        player_tier: 玩家分段（`casual` / `skilled` / `competitive`）。
        declared_deck_novelty: 原始登记的构筑新颖度（`seen` / `unseen`）。
        effective_deck_novelty: 经 `SeenDeckIndex` 核验后的最终构筑新颖度（`seen` / `unseen`）。
        visibility: 信息模式（`open` / `closed`）。
        ai_seat: AI 执牌先后手（`first` / `second`）。
        ai_won: AI 终局得分（`1.0` 胜、`0.0` 负、`0.5` 和局）。
        think_time_sec: 人类代表思考时长（秒；工作台回放取单步最大思考时长）。
        mean_step_think_sec: 可选人类单步平均思考时长（秒）。
        aborted: 是否发生异常中断/未完赛。
        integrity_clean: 是否满足盲测完整性（无 X-Ray、无教练提示、无预览作弊）。
        blind_mode: 是否开启盲测隐藏 AI 身份。
        human_deck_id: 人类方构筑 ID。
        ai_deck_id: AI 方构筑 ID。
        novelty_audit: 构筑新颖度核验结论说明。
        audit_flags: 审计发现的问题标签列表。
        source_path: 原始记录文件路径。
    """

    game_id: str
    pair_id: str | None
    ai_model_id: str
    ai_budget: str
    player_id: str
    player_tier: str
    declared_deck_novelty: str
    effective_deck_novelty: str
    visibility: str
    ai_seat: str
    ai_won: float
    think_time_sec: float | None
    mean_step_think_sec: float | None
    aborted: bool
    integrity_clean: bool
    blind_mode: bool
    human_deck_id: str
    ai_deck_id: str
    novelty_audit: str
    audit_flags: tuple[str, ...]
    source_path: str = ""


def wilson_ci95(hits: int, total: int) -> list[float] | None:
    """计算二项胜率的 Wilson 95% 置信区间

    Args:
        hits: 胜场数。
        total: 有效决胜局数。

    Returns:
        `[lo, hi]` 闭区间；`total <= 0` 时返回 `None`。
    """
    if total <= 0:
        return None
    z = 1.959963984540054
    p = hits / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return [round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)]


def paired_cluster_bootstrap_ci95(
    pair_scores: Sequence[float],
    *,
    reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> list[float] | None:
    """对同发牌先后手配对簇均值执行整簇 Bootstrap 95% 置信区间估计

    Args:
        pair_scores: 每对（2 局）的平均得分序列，元素取值为 `0.0`、`0.5`、`1.0`（或含和局）。
        reps: 重抽次数，默认 `20,000`。
        seed: 确定性随机种子。

    Returns:
        `[lo, hi]` 95% 置信区间；配对数少于 2 对时返回 `None`。
    """
    arr = np.asarray(pair_scores, dtype=np.float64)
    if len(arr) < 2 or reps <= 0:
        return None
    rng = np.random.default_rng(seed)
    means = np.empty(reps, dtype=np.float64)
    block = max(1, min(512, 1_000_000 // len(arr)))
    for lo in range(0, reps, block):
        hi = min(lo + block, reps)
        idx = rng.integers(0, len(arr), size=(hi - lo, len(arr)))
        means[lo:hi] = arr[idx].mean(axis=1)
    q_lo, q_hi = np.quantile(means, [0.025, 0.975]).tolist()
    return [round(float(q_lo), 6), round(float(q_hi), 6)]


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log(1.0 - p)
    )


def exact_binomial_upper_pvalue(wins: int, total: int, p0: float = 0.70) -> float | None:
    """计算精确单侧二项检验 p 值 $P(\\mathrm{Bin}(n, p_0) \\ge k)$（纯标准库，无 SciPy 依赖）"""
    if total <= 0:
        return None
    if wins <= 0:
        return 1.0
    if wins > total:
        return 0.0
    log_terms = [_log_binom_pmf(k, total, p0) for k in range(wins, total + 1)]
    m = max(log_terms)
    prob = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return round(min(1.0, max(0.0, prob)), 8)


def compute_sprt_status(
    wins: int,
    total: int,
    *,
    p0: float = 0.70,
    p1: float = 0.80,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> dict[str, Any]:
    """执行精确 Wald 序贯概率比检验（SPRT）并估算达成 95% 把握的剩余局数

    检验原假设 $H_0: p \\le p_0$（默认 `0.70`）对备择假设 $H_1: p \\ge p_1$（默认 `0.80`）：
    - 决策上界 $A = \\ln((1 - \\beta) / \\alpha)$；
    - 决策下界 $B = \\ln(\\beta / (1 - \\alpha))$；
    - 对数似然比 $\\Lambda_n = k \\ln(p_1/p_0) + (n - k) \\ln((1 - p_1)/(1 - p_0))$。

    Args:
        wins: AI 决胜胜场数。
        total: 有效决胜总局数（不含和局）。
        p0: 零假设胜率上界，默认 `0.70`。
        p1: 目标备择胜率下界，默认 `0.80`。
        alpha: I 类错误率（假通过概率），默认 `0.05`。
        beta: II 类错误率（假拒绝概率），默认 `0.05`。

    Returns:
        包含 `llr`、上下界 `upper_bound` / `lower_bound`、`decision`（`ACCEPT_H1` / `REJECT_H1` / `CONTINUE`）、
        `exact_pvalue_vs_p0` 与达成 95% 把握所需剩余局数估算的字典。

    Raises:
        ValueError: 参数范围非法或 `p0 >= p1`。
    """
    if not (0.0 < p0 < p1 < 1.0):
        raise ValueError(f"require 0 < p0 < p1 < 1, got p0={p0}, p1={p1}")
    if not (0.0 < alpha < 0.5 and 0.0 < beta < 0.5):
        raise ValueError(f"require 0 < alpha, beta < 0.5, got alpha={alpha}, beta={beta}")
    if total < 0 or wins < 0 or wins > total:
        raise ValueError(f"invalid win/total counts: wins={wins}, total={total}")

    log_win = math.log(p1 / p0)
    log_loss = math.log((1.0 - p1) / (1.0 - p0))
    upper_bound = math.log((1.0 - beta) / alpha)
    lower_bound = math.log(beta / (1.0 - alpha))
    llr = wins * log_win + (total - wins) * log_loss

    if llr >= upper_bound:
        decision = "ACCEPT_H1"
    elif llr <= lower_bound:
        decision = "REJECT_H1"
    else:
        decision = "CONTINUE"

    # 无差异临界胜率 p*：令单局期望 LLR 漂移为 0。
    indifference_p = -log_loss / (log_win - log_loss)
    drift_h1 = p1 * log_win + (1.0 - p1) * log_loss
    gap_to_accept = max(0.0, upper_bound - llr)
    rem_under_h1 = 0 if decision == "ACCEPT_H1" else int(math.ceil(gap_to_accept / drift_h1))
    min_streak_wins = 0 if decision == "ACCEPT_H1" else int(math.ceil(gap_to_accept / log_win))

    rem_at_current: int | None = None
    if decision == "ACCEPT_H1":
        rem_at_current = 0
    elif total > 0:
        p_hat = wins / total
        if p_hat > indifference_p + 1e-9:
            drift_cur = p_hat * log_win + (1.0 - p_hat) * log_loss
            rem_at_current = int(math.ceil(gap_to_accept / drift_cur))

    return {
        "h0_p": p0,
        "h1_p": p1,
        "alpha": alpha,
        "beta": beta,
        "wins": wins,
        "decisive_games": total,
        "llr": round(llr, 6),
        "upper_bound": round(upper_bound, 6),
        "lower_bound": round(lower_bound, 6),
        "indifference_winrate": round(indifference_p, 6),
        "decision": decision,
        "exact_pvalue_vs_p0": exact_binomial_upper_pvalue(wins, total, p0),
        "expected_remaining_games_under_h1": rem_under_h1,
        "expected_remaining_games_at_current_rate": rem_at_current,
        "min_consecutive_wins_to_accept": min_streak_wins,
    }


def _normalize_seat_label(raw: Any) -> str:
    if isinstance(raw, str):
        token = raw.strip().lower()
        if token in ("first", "0", "s0", "seat0", "先手"):
            return "first"
        if token in ("second", "1", "s1", "seat1", "后手"):
            return "second"
    elif isinstance(raw, int) and not isinstance(raw, bool):
        if raw == 0:
            return "first"
        if raw == 1:
            return "second"
    raise ValueError(f"invalid seat label: {raw!r}")


def _normalize_outcome(raw: Any) -> float:
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val in (0.0, 0.5, 1.0):
            return val
    if isinstance(raw, str):
        token = raw.strip().upper()
        if token in ("W", "WIN", "AI_WIN", "1", "TRUE"):
            return 1.0
        if token in ("L", "LOSS", "HUMAN_WIN", "0", "FALSE"):
            return 0.0
        if token in ("D", "DRAW", "0.5"):
            return 0.5
    raise ValueError(f"invalid outcome value: {raw!r}")


def _normalize_tier(raw: Any) -> str:
    token = str(raw or "").strip().lower()
    aliases = {
        "casual": "casual",
        "regular": "casual",
        "普通": "casual",
        "普通玩家": "casual",
        "skilled": "skilled",
        "advanced": "skilled",
        "熟练": "skilled",
        "熟练玩家": "skilled",
        "competitive": "competitive",
        "pro": "competitive",
        "竞技": "competitive",
        "竞技玩家": "competitive",
    }
    if token not in aliases:
        raise ValueError(f"invalid player_tier: {raw!r}; expected one of {VALID_PLAYER_TIERS}")
    return aliases[token]


def _normalize_visibility(raw: Any) -> str:
    token = str(raw or "").strip().lower()
    aliases = {"open": "open", "开表": "open", "closed": "closed", "闭表": "closed"}
    if token not in aliases:
        raise ValueError(f"invalid visibility: {raw!r}; expected 'open' or 'closed'")
    return aliases[token]


def _normalize_novelty(raw: Any) -> str:
    token = str(raw or "").strip().lower()
    aliases = {
        "seen": "seen",
        "trained": "seen",
        "in_dist": "seen",
        "训练见过": "seen",
        "unseen": "unseen",
        "ood": "unseen",
        "novel": "unseen",
        "未见": "unseen",
        "未见构筑": "unseen",
    }
    if token not in aliases:
        raise ValueError(f"invalid deck_novelty: {raw!r}; expected 'seen' or 'unseen'")
    return aliases[token]


def _check_integrity_flags(flags: Mapping[str, Any] | None) -> tuple[bool, list[str]]:
    if not flags:
        return True, []
    issues: list[str] = []
    if flags.get("xray_ever_enabled"):
        issues.append("integrity_xray_enabled")
    if int(flags.get("coach_count", 0)) > 0:
        issues.append("integrity_coach_used")
    if int(flags.get("preview_count", 0)) > 0:
        issues.append("integrity_preview_used")
    return len(issues) == 0, issues


def _extract_seat_agent(seat_entry: Mapping[str, Any]) -> tuple[str, str]:
    """从工作台 `full_replay` 或 `seat` 导出条目的 `seats[i]` 解析 `(agent_id, budget_id)`"""
    raw_agent = seat_entry.get("agent")
    if isinstance(raw_agent, Mapping):
        agent_id = str(raw_agent.get("id") or raw_agent.get("agent_id") or "").strip()
        budget_id = str(
            raw_agent.get("budget")
            or raw_agent.get("budget_id")
            or seat_entry.get("budget")
            or seat_entry.get("budget_id")
            or "default"
        ).strip()
        return agent_id, budget_id
    agent_id = str(raw_agent or seat_entry.get("agent_id") or "").strip()
    budget_id = str(seat_entry.get("budget") or seat_entry.get("budget_id") or "default").strip()
    return agent_id, budget_id


def _extract_seat_deck_info(seat_entry: Mapping[str, Any]) -> tuple[str, Mapping[str, Any] | None]:
    """从 `seats[i]["deck"]` 提取构筑 ID 与可选结构化主牌组对象"""
    raw_deck = seat_entry.get("deck")
    if isinstance(raw_deck, Mapping):
        deck_id = str(raw_deck.get("id") or raw_deck.get("deck_id") or "").strip()
        has_sections = any(key in raw_deck for key in ("sections", "deck", "main", "legend", "chosen_champion"))
        return deck_id, (raw_deck if has_sections else None)
    if isinstance(raw_deck, str):
        return raw_deck.strip(), None
    return "", None


def parse_calibration_record(
    raw: Mapping[str, Any],
    *,
    metadata_override: Mapping[str, Any] | None = None,
    seen_index: SeenDeckIndex | None = None,
    source_path: str = "",
) -> HumanGameRecord:
    """解析单条工作台导出 JSON 或人工标定登记记录并执行构筑签名与完整性核验

    兼容三种输入形态：
    1. 工作台完整复盘导出（`scope == "full_replay"`）；
    2. 工作台单席位导出（`scope == "seat"`，支持嵌套 `seats[i].agent` / `seats[i].deck` 与 `calibration_meta`）；
    3. 人工/ArenaBar 平面标定登记记录（`--init-template` 格式）。

    字段合并优先级：`metadata_override > 顶层字段 > calibration_meta`。

    Args:
        raw: 原始 JSON 对象。
        metadata_override: 可选外部侧车补充字段（如按 `match_id` 补充 `player_tier` / `pair_id` / `winner_seat`）。
        seen_index: 可选已训练构筑签名索引；传入后自动核验并防误标 `seen`/`unseen`。
        source_path: 原始记录文件路径（用于追溯）。

    Returns:
        完成归一化与初步审计的 `HumanGameRecord`。

    Raises:
        ValueError: 缺少必要字段或取值非法。
    """
    merged: dict[str, Any] = {}
    cal_meta = raw.get("calibration_meta")
    if isinstance(cal_meta, Mapping):
        for key, val in cal_meta.items():
            if val not in (None, ""):
                merged[key] = val
    for key, val in raw.items():
        if val not in (None, "") or key not in merged:
            merged[key] = val
    if metadata_override:
        merged.update(metadata_override)

    scope = str(merged.get("scope") or "")
    audit_flags: list[str] = []

    if scope in ("full_replay", "seat"):
        game_id = str(merged.get("match_id") or merged.get("game_id") or "").strip()
        if not game_id:
            raise ValueError("workbench record missing match_id")
        seats_meta = merged.get("seats") or []
        human_seat_idx: int | None = None
        ai_seat_idx: int | None = None
        ai_model_id = str(merged.get("ai_model_id") or "")
        ai_budget = str(merged.get("ai_budget") or "")
        seat_deck_ids: dict[int, str] = {}
        seat_deck_objs: dict[int, Mapping[str, Any]] = {}
        for idx, s in enumerate(seats_meta):
            if not isinstance(s, Mapping):
                continue
            seat_num = int(s["seat"]) if isinstance(s.get("seat"), int) else idx
            agent_id, budget_id = _extract_seat_agent(s)
            deck_id, deck_obj = _extract_seat_deck_info(s)
            if deck_id:
                seat_deck_ids[seat_num] = deck_id
            if deck_obj is not None:
                seat_deck_objs[seat_num] = deck_obj
            if agent_id == "human":
                human_seat_idx = seat_num
            elif agent_id:
                ai_seat_idx = seat_num
                ai_model_id = ai_model_id or agent_id
                ai_budget = ai_budget or budget_id
        if human_seat_idx is None or ai_seat_idx is None:
            raise ValueError(f"workbench record {game_id} is not a PvE human-vs-AI match")

        session_info = merged.get("session") if isinstance(merged.get("session"), Mapping) else {}
        first_seat = int(merged.get("first_seat", session_info.get("first_seat", 0)))
        ai_seat = "first" if ai_seat_idx == first_seat else "second"

        if "ai_won" in merged or "outcome" in merged:
            ai_won = _normalize_outcome(merged.get("ai_won", merged.get("outcome")))
            aborted = bool(merged.get("aborted", False))
        else:
            winner_seat = merged.get("winner_seat")
            done_flag = merged.get("done")
            if winner_seat is None and done_flag is False:
                aborted = True
                ai_won = 0.0
                audit_flags.append("game_aborted_unfinished")
            elif winner_seat is None:
                aborted = bool(merged.get("aborted", False))
                ai_won = 0.5
            else:
                aborted = bool(merged.get("aborted", False))
                ai_won = 1.0 if int(winner_seat) == ai_seat_idx else 0.0

        decks_list = list(merged.get("decks") or [])
        human_deck_id = str(
            merged.get("human_deck_id")
            or (decks_list[human_seat_idx] if len(decks_list) > human_seat_idx and decks_list[human_seat_idx] else "")
            or seat_deck_ids.get(human_seat_idx, "")
        )
        ai_deck_id = str(
            merged.get("ai_deck_id")
            or (decks_list[ai_seat_idx] if len(decks_list) > ai_seat_idx and decks_list[ai_seat_idx] else "")
            or seat_deck_ids.get(ai_seat_idx, "")
        )
        if "human_deck" not in merged and human_seat_idx in seat_deck_objs:
            merged["human_deck"] = seat_deck_objs[human_seat_idx]
        if "ai_deck" not in merged and ai_seat_idx in seat_deck_objs:
            merged["ai_deck"] = seat_deck_objs[ai_seat_idx]
        deck_shas = list(merged.get("deck_file_sha256") or [])
        human_deck_sha = str(
            merged.get("human_deck_file_sha256")
            or (deck_shas[human_seat_idx] if len(deck_shas) > human_seat_idx else "")
        )
        ai_deck_sha = str(
            merged.get("ai_deck_file_sha256") or (deck_shas[ai_seat_idx] if len(deck_shas) > ai_seat_idx else "")
        )

        raw_vis = merged.get("visibility") or merged.get("force_visibility") or "closed"
        visibility = _normalize_visibility(raw_vis)
        integrity_clean, int_issues = _check_integrity_flags(merged.get("integrity_flags"))
        audit_flags.extend(int_issues)
        blind_mode = bool(merged.get("blind_mode", False))

        # 从 think_ms_by_step 或 log 中提取人类方思考时间（毫秒 -> 秒）。
        think_rows = merged.get("think_ms_by_step") or merged.get("log") or []
        human_think_secs = [
            float(row["think_ms"]) / 1000.0
            for row in think_rows
            if isinstance(row, Mapping)
            and row.get("think_ms") is not None
            and int(row.get("seat", -1)) == human_seat_idx
        ]
        if merged.get("think_time_sec") is not None:
            think_time_sec: float | None = float(merged["think_time_sec"])
        elif human_think_secs:
            think_time_sec = round(max(human_think_secs), 4)
        else:
            think_time_sec = None
        mean_step_think_sec = round(float(np.mean(human_think_secs)), 4) if human_think_secs else None
        player_id = str(merged.get("player_id") or "anonymous_human")
        player_tier = _normalize_tier(merged.get("player_tier", "skilled"))
        pair_id = str(merged["pair_id"]) if merged.get("pair_id") not in (None, "") else None
    else:
        game_id = str(merged.get("game_id") or merged.get("match_id") or "").strip()
        if not game_id:
            raise ValueError("registry record missing game_id")
        pair_id = str(merged["pair_id"]) if merged.get("pair_id") not in (None, "") else None
        ai_model_id = str(merged.get("ai_model_id") or merged.get("model_id") or "unknown_ai")
        ai_budget = str(merged.get("ai_budget") or merged.get("budget") or "default")
        player_id = str(merged.get("player_id") or "anonymous_human")
        player_tier = _normalize_tier(merged.get("player_tier"))
        visibility = _normalize_visibility(merged.get("visibility"))
        ai_seat = _normalize_seat_label(merged.get("ai_seat", merged.get("seat")))
        ai_won = _normalize_outcome(merged.get("ai_won", merged.get("outcome")))
        aborted = bool(merged.get("aborted", False))
        if aborted:
            audit_flags.append("game_aborted_unfinished")
        if "integrity_flags" in merged:
            integrity_clean, int_issues = _check_integrity_flags(merged.get("integrity_flags"))
            audit_flags.extend(int_issues)
        else:
            integrity_clean = bool(merged.get("integrity_clean", True))
            if not integrity_clean:
                audit_flags.append("integrity_flagged_unclean")
        blind_mode = bool(merged.get("blind_mode", True))
        if merged.get("think_time_sec") is not None:
            think_time_sec = float(merged["think_time_sec"])
        elif merged.get("think_ms") is not None:
            think_time_sec = round(float(merged["think_ms"]) / 1000.0, 4)
        else:
            think_time_sec = None
        mean_step_think_sec = (
            float(merged["mean_step_think_sec"]) if merged.get("mean_step_think_sec") is not None else think_time_sec
        )
        human_deck_id = str(merged.get("human_deck_id") or "")
        ai_deck_id = str(merged.get("ai_deck_id") or "")
        human_deck_sha = str(merged.get("human_deck_file_sha256") or "")
        ai_deck_sha = str(merged.get("ai_deck_file_sha256") or "")

    # 构筑新颖度核验：只要双方中任一方使用了可查实的已训练主牌组，或人类/AI 新颖度策略命中训练池即标注。
    # 诚实 80% 要求“未参与训练的合法构筑”——若提供 human_deck / ai_deck 任一对象且在训练池命中，
    # 自动核查并阻断误标为 unseen。
    raw_declared = merged.get("deck_novelty")
    declared_novelty = _normalize_novelty(raw_declared) if raw_declared not in (None, "") else None
    effective_novelty = declared_novelty
    novelty_audit = "declared_only"

    if seen_index is not None:
        checks: list[tuple[str, str | None, str]] = []
        for role_label, obj_key, did, sha in (
            ("human", "human_deck", human_deck_id, human_deck_sha),
            ("ai", "ai_deck", ai_deck_id, ai_deck_sha),
        ):
            deck_obj = merged.get(obj_key) if isinstance(merged.get(obj_key), Mapping) else None
            if deck_obj is not None or did or sha:
                verdict, reason = seen_index.classify(deck_obj=deck_obj, deck_id=did or None, file_sha256=sha or None)
                checks.append((role_label, verdict, reason))
        seen_hits = [(role, reason) for role, verdict, reason in checks if verdict == "seen"]
        unseen_hits = [(role, reason) for role, verdict, reason in checks if verdict == "unseen"]
        if seen_hits:
            effective_novelty = "seen"
            novelty_audit = "; ".join(f"{role}:{reason}" for role, reason in seen_hits)
            if declared_novelty == "unseen":
                audit_flags.append("mislabeled_unseen_matched_training_deck")
        elif unseen_hits:
            effective_novelty = "unseen"
            novelty_audit = "; ".join(f"{role}:{reason}" for role, reason in unseen_hits)
            if declared_novelty == "seen":
                audit_flags.append("declared_seen_but_unseen_in_index")
        else:
            novelty_audit = "unverified_no_deck_payload"

    if effective_novelty is None:
        raise ValueError(f"record {game_id} missing deck_novelty and could not infer from seen_index")
    final_declared = declared_novelty or effective_novelty

    return HumanGameRecord(
        game_id=game_id,
        pair_id=pair_id,
        ai_model_id=ai_model_id,
        ai_budget=ai_budget,
        player_id=player_id,
        player_tier=player_tier,
        declared_deck_novelty=final_declared,
        effective_deck_novelty=effective_novelty,
        visibility=visibility,
        ai_seat=ai_seat,
        ai_won=ai_won,
        think_time_sec=think_time_sec,
        mean_step_think_sec=mean_step_think_sec,
        aborted=aborted,
        integrity_clean=integrity_clean,
        blind_mode=blind_mode,
        human_deck_id=human_deck_id,
        ai_deck_id=ai_deck_id,
        novelty_audit=novelty_audit,
        audit_flags=tuple(sorted(set(audit_flags))),
        source_path=source_path,
    )


def _iter_json_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        if "records" in data and isinstance(data["records"], list):
            return [row for row in data["records"] if isinstance(row, dict)]
        if "games" in data and isinstance(data["games"], list):
            return [row for row in data["games"] if isinstance(row, dict)]
        return [data]
    raise ValueError(f"unsupported JSON top-level type in {path}")


def load_metadata_sidecar(path: Path | None) -> dict[str, dict[str, Any]]:
    """读取可选的按 `match_id` / `game_id` 索引的登记补充表"""
    if path is None:
        return {}
    rows = _iter_json_records(path)
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get("match_id") or row.get("game_id") or "").strip()
        if key:
            out[key] = row
    return out


def load_calibration_records(
    inputs: Sequence[Path],
    *,
    metadata_map: Mapping[str, Mapping[str, Any]] | None = None,
    seen_index: SeenDeckIndex | None = None,
) -> list[HumanGameRecord]:
    """批量加载工作台导出目录与 JSON/JSONL 标定登记记录

    Args:
        inputs: 文件或目录路径列表。
        metadata_map: 可选 `match_id -> 补充字段` 映射。
        seen_index: 可选已训练构筑索引，用于自动核验 `seen`/`unseen`。

    Returns:
        规范化后的 `HumanGameRecord` 列表。
    """
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in (".json", ".jsonl")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"calibration input not found: {p}")

    records: list[HumanGameRecord] = []
    meta = metadata_map or {}
    for path in files:
        for raw in _iter_json_records(path):
            key = str(raw.get("match_id") or raw.get("game_id") or "").strip()
            override = meta.get(key) if key else None
            records.append(
                parse_calibration_record(
                    raw,
                    metadata_override=override,
                    seen_index=seen_index,
                    source_path=str(path),
                )
            )
    return records


def _summarize_slice(
    records: Sequence[HumanGameRecord],
    *,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """汇总任意子集的局数、胜率、Wilson 95% CI、先后手分布及配对整簇 Bootstrap CI"""
    n = len(records)
    wins = sum(1 for r in records if r.ai_won == 1.0)
    losses = sum(1 for r in records if r.ai_won == 0.0)
    draws = sum(1 for r in records if r.ai_won == 0.5)
    score = sum(r.ai_won for r in records)
    first_rows = [r for r in records if r.ai_seat == "first"]
    second_rows = [r for r in records if r.ai_seat == "second"]

    # 按 pair_id 识别完整的（先手 + 后手）同发牌配对簇。
    pair_groups: dict[str, dict[str, list[HumanGameRecord]]] = defaultdict(lambda: {"first": [], "second": []})
    for r in records:
        if r.pair_id is not None:
            pair_groups[r.pair_id][r.ai_seat].append(r)
    complete_pair_scores: list[float] = []
    for seats_map in sorted(pair_groups.values(), key=lambda x: len(x["first"])):
        k = min(len(seats_map["first"]), len(seats_map["second"]))
        for idx in range(k):
            complete_pair_scores.append(0.5 * (seats_map["first"][idx].ai_won + seats_map["second"][idx].ai_won))

    s0_wr = round(float(np.mean([r.ai_won for r in first_rows])), 6) if first_rows else None
    s1_wr = round(float(np.mean([r.ai_won for r in second_rows])), 6) if second_rows else None
    seat_gap_pp = round((s0_wr - s1_wr) * 100.0, 4) if (s0_wr is not None and s1_wr is not None) else None
    decisive = wins + losses
    return {
        "games": n,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "winrate": round(score / n, 6) if n > 0 else None,
        "wilson95": wilson_ci95(wins, decisive) if draws == 0 else None,
        "complete_pairs": len(complete_pair_scores),
        "paired_games": 2 * len(complete_pair_scores),
        "paired_bootstrap_ci95": paired_cluster_bootstrap_ci95(
            complete_pair_scores,
            reps=bootstrap_reps,
            seed=bootstrap_seed,
        ),
        "first_games": len(first_rows),
        "second_games": len(second_rows),
        "first_winrate": s0_wr,
        "second_winrate": s1_wr,
        "seat_gap_pp": seat_gap_pp,
        "seat_balanced": n > 0 and len(first_rows) == len(second_rows),
    }


def _pair_outcome_code(first_won: float, second_won: float) -> str:
    def _one(val: float) -> str:
        if val == 1.0:
            return "W"
        if val == 0.0:
            return "L"
        return "D"

    return _one(first_won) + _one(second_won)


def evaluate_human_calibration(
    records: Sequence[HumanGameRecord],
    *,
    max_think_time_sec: float = DEFAULT_MAX_THINK_TIME_SEC,
    require_think_time_present: bool = False,
    min_sprt_games: int = DEFAULT_MIN_SPRT_GAMES,
    sprt_p0: float = 0.70,
    sprt_p1: float = 0.80,
    sprt_alpha: float = 0.05,
    sprt_beta: float = 0.05,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """执行四维正交分层统计、完整性审计与 80% 熟练真人诚实认证门禁判定

    Args:
        records: 标准化后的 `HumanGameRecord` 序列。
        max_think_time_sec: 正常思考时间上限（秒），超出记为超时并从主认证分母剔除。
        require_think_time_present: 为 `True` 时要求必须提供非空 `think_time_sec`。
        min_sprt_games: SPRT 提前判定通过的最小平衡样本量，默认 `40`（20 对）。
        sprt_p0: SPRT 零假设胜率上界，默认 `0.70`。
        sprt_p1: SPRT 目标胜率下界，默认 `0.80`。
        sprt_alpha: SPRT I 类错误率，默认 `0.05`。
        sprt_beta: SPRT II 类错误率，默认 `0.05`。
        bootstrap_reps: 配对整簇 Bootstrap 重抽次数。
        bootstrap_seed: Bootstrap 随机种子。

    Returns:
        包含 `audit`、`overall`、四维边际与交叉分层、2×2 矩阵、`certification_80pct` 与 `tcg_relo_pairs` 的完整报告。
    """
    valid_records: list[HumanGameRecord] = []
    excluded_rows: list[dict[str, Any]] = []
    think_violations = 0
    aborted_count = 0
    integrity_violations = 0
    mislabeled_novelty_count = 0
    blind_count = 0

    for rec in records:
        if "mislabeled_unseen_matched_training_deck" in rec.audit_flags:
            mislabeled_novelty_count += 1
        if rec.blind_mode:
            blind_count += 1

        reasons: list[str] = []
        if rec.aborted:
            aborted_count += 1
            reasons.append("aborted")
        if not rec.integrity_clean:
            integrity_violations += 1
            reasons.append("integrity_violation")
        if rec.think_time_sec is None:
            if require_think_time_present:
                think_violations += 1
                reasons.append("missing_think_time")
        elif (
            not math.isfinite(rec.think_time_sec) or rec.think_time_sec < 0.0 or rec.think_time_sec > max_think_time_sec
        ):
            think_violations += 1
            reasons.append(f"think_time_exceeded:{rec.think_time_sec}>{max_think_time_sec}")

        if reasons:
            excluded_rows.append({"game_id": rec.game_id, "reasons": reasons, "audit_flags": list(rec.audit_flags)})
        else:
            valid_records.append(rec)

    # 1) 边际与 4D 正交分层
    by_tier = {
        tier: _summarize_slice(
            [r for r in valid_records if r.player_tier == tier],
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed + idx,
        )
        for idx, tier in enumerate(VALID_PLAYER_TIERS)
    }
    by_novelty = {
        nov: _summarize_slice(
            [r for r in valid_records if r.effective_deck_novelty == nov],
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed + 10 + idx,
        )
        for idx, nov in enumerate(VALID_DECK_NOVELTY)
    }
    by_visibility = {
        vis: _summarize_slice(
            [r for r in valid_records if r.visibility == vis],
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed + 20 + idx,
        )
        for idx, vis in enumerate(VALID_VISIBILITY)
    }
    by_seat = {
        seat: _summarize_slice(
            [r for r in valid_records if r.ai_seat == seat],
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed + 30 + idx,
        )
        for idx, seat in enumerate(VALID_SEATS)
    }

    # 2) 2×2 矩阵（构筑新颖度 × 开闭表）：全局与熟练玩家子集
    matrix_2x2_all: dict[str, dict[str, Any]] = {}
    matrix_2x2_skilled: dict[str, dict[str, Any]] = {}
    for nov in VALID_DECK_NOVELTY:
        for vis in VALID_VISIBILITY:
            key = f"{nov}_{vis}"
            matrix_2x2_all[key] = _summarize_slice(
                [r for r in valid_records if r.effective_deck_novelty == nov and r.visibility == vis],
                bootstrap_reps=bootstrap_reps,
                bootstrap_seed=bootstrap_seed + 40,
            )
            matrix_2x2_skilled[key] = _summarize_slice(
                [
                    r
                    for r in valid_records
                    if r.player_tier == "skilled" and r.effective_deck_novelty == nov and r.visibility == vis
                ],
                bootstrap_reps=bootstrap_reps,
                bootstrap_seed=bootstrap_seed + 50,
            )

    # 3) 完整 4D 正交网格（player_tier × deck_novelty × visibility × seat）
    strata_4d: dict[str, dict[str, Any]] = {}
    for tier in VALID_PLAYER_TIERS:
        for nov in VALID_DECK_NOVELTY:
            for vis in VALID_VISIBILITY:
                for seat in VALID_SEATS:
                    cell = [
                        r
                        for r in valid_records
                        if r.player_tier == tier
                        and r.effective_deck_novelty == nov
                        and r.visibility == vis
                        and r.ai_seat == seat
                    ]
                    if cell:
                        strata_4d[f"{tier}|{nov}|{vis}|{seat}"] = _summarize_slice(
                            cell,
                            bootstrap_reps=bootstrap_reps,
                            bootstrap_seed=bootstrap_seed + 60,
                        )

    # 4) 按 AI 模型拆分与 tcg-relo/1 配对串导出（按玩家层级 → AI 模型）
    model_ids = sorted({r.ai_model_id for r in valid_records})
    by_model = {
        mid: _summarize_slice(
            [r for r in valid_records if r.ai_model_id == mid],
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed + 70,
        )
        for mid in model_ids
    }
    tcg_relo_pairs: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    tier_model_pairs: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    for r in valid_records:
        if r.pair_id is not None:
            tier_model_pairs[(r.player_tier, r.ai_model_id, r.pair_id)][r.ai_seat] = r.ai_won
    for (tier, mid, _pid), seats_map in sorted(tier_model_pairs.items()):
        if "first" in seats_map and "second" in seats_map:
            tcg_relo_pairs[tier][mid].append(_pair_outcome_code(seats_map["first"], seats_map["second"]))

    # 5) 诚实 80% 熟练真人认证主分母：skilled & unseen & closed & 正常思考 & 完整无作弊
    honest_eligible = [
        r
        for r in valid_records
        if r.player_tier == "skilled" and r.effective_deck_novelty == "unseen" and r.visibility == "closed"
    ]
    # 构建严格先后手配对平衡子集（同一 pair_id 恰有一先一后）。
    pair_map: dict[str, dict[str, list[HumanGameRecord]]] = defaultdict(lambda: {"first": [], "second": []})
    for r in honest_eligible:
        if r.pair_id is not None:
            pair_map[r.pair_id][r.ai_seat].append(r)
    strict_paired_records: list[HumanGameRecord] = []
    for pid in sorted(pair_map):
        s_map = pair_map[pid]
        k = min(len(s_map["first"]), len(s_map["second"]))
        for idx in range(k):
            strict_paired_records.append(s_map["first"][idx])
            strict_paired_records.append(s_map["second"][idx])

    honest_all_sum = _summarize_slice(
        honest_eligible,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed + 80,
    )
    honest_paired_sum = _summarize_slice(
        strict_paired_records,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed + 81,
    )

    # 若存在完整配对，则主认证严格以配对平衡集为准；若全部未填 pair_id 但先/后手精确相等，则采用 honest_eligible。
    use_paired = len(strict_paired_records) > 0
    primary_sum = honest_paired_sum if use_paired else honest_all_sum
    primary_seat_balanced = bool(primary_sum["seat_balanced"])
    decisive_wins = int(primary_sum["wins"])
    decisive_total = int(primary_sum["wins"] + primary_sum["losses"])
    sprt = compute_sprt_status(
        decisive_wins,
        decisive_total,
        p0=sprt_p0,
        p1=sprt_p1,
        alpha=sprt_alpha,
        beta=sprt_beta,
    )

    completed_n = int(primary_sum["games"])
    remaining_to_120 = max(0, CERT_TARGET_GAMES - completed_n)
    wins_needed_93 = max(0, CERT_MIN_WINS_AT_120 - decisive_wins)
    can_still_reach_93 = wins_needed_93 <= remaining_to_120
    on_pace_for_93 = primary_sum["winrate"] is not None and primary_sum["winrate"] >= (
        CERT_MIN_WINS_AT_120 / CERT_TARGET_GAMES
    )

    if completed_n == 0:
        cert_status = "PENDING"
    elif not primary_seat_balanced:
        cert_status = "BLOCKED_SEAT_IMBALANCE"
    elif completed_n >= CERT_TARGET_GAMES and decisive_wins >= CERT_MIN_WINS_AT_120:
        cert_status = "CERTIFIED_PASS"
    elif sprt["decision"] == "ACCEPT_H1" and completed_n >= min_sprt_games:
        cert_status = "CERTIFIED_PASS_EARLY_SPRT"
    elif sprt["decision"] == "REJECT_H1" or (completed_n >= CERT_TARGET_GAMES and decisive_wins < CERT_MIN_WINS_AT_120):
        cert_status = "CERTIFIED_FAIL"
    else:
        cert_status = "IN_PROGRESS"

    return {
        "schema": HUMAN_CALIBRATION_SCHEMA,
        "config": {
            "max_think_time_sec": max_think_time_sec,
            "require_think_time_present": require_think_time_present,
            "cert_target_games": CERT_TARGET_GAMES,
            "cert_min_wins_at_120": CERT_MIN_WINS_AT_120,
            "min_sprt_games": min_sprt_games,
        },
        "audit": {
            "total_input_games": len(records),
            "valid_games": len(valid_records),
            "excluded_games": len(excluded_rows),
            "aborted_games": aborted_count,
            "think_time_violations": think_violations,
            "integrity_violations": integrity_violations,
            "mislabeled_unseen_caught": mislabeled_novelty_count,
            "blind_mode_games": blind_count,
            "blind_mode_rate": round(blind_count / len(records), 6) if records else None,
            "excluded_details": excluded_rows,
        },
        "overall": _summarize_slice(valid_records, bootstrap_reps=bootstrap_reps, bootstrap_seed=bootstrap_seed),
        "by_player_tier": by_tier,
        "by_deck_novelty": by_novelty,
        "by_visibility": by_visibility,
        "by_seat": by_seat,
        "matrix_2x2_all": matrix_2x2_all,
        "matrix_2x2_skilled": matrix_2x2_skilled,
        "strata_4d": strata_4d,
        "by_ai_model": by_model,
        "certification_80pct": {
            "status": cert_status,
            "denominator_rule": (
                "player_tier == 'skilled' & deck_novelty == 'unseen' & visibility == 'closed' "
                "& seat_balanced & think_time_ok & integrity_clean"
            ),
            "uses_strict_paired_subset": use_paired,
            "all_eligible_summary": honest_all_sum,
            "primary_summary": primary_sum,
            "unpaired_eligible_games": len(honest_eligible) - len(strict_paired_records) if use_paired else 0,
            "progress_to_120": {
                "completed_games": completed_n,
                "target_games": CERT_TARGET_GAMES,
                "remaining_games": remaining_to_120,
                "target_min_wins_at_120": CERT_MIN_WINS_AT_120,
                "current_wins": decisive_wins,
                "wins_needed_for_93_of_120": wins_needed_93,
                "can_still_reach_93": can_still_reach_93,
                "on_pace_for_93": on_pace_for_93,
            },
            "sprt": sprt,
        },
        "tcg_relo_pairs": {tier: dict(models) for tier, models in tcg_relo_pairs.items()},
    }


def render_human_calibration_markdown(report: Mapping[str, Any]) -> str:
    """将真人标定 JSON 渲染为 Obsidian 可直接粘贴的中文 Markdown 分层战报

    Args:
        report: `evaluate_human_calibration` 返回的完整报告字典。

    Returns:
        结构化中文 Markdown 文本。
    """
    audit = report["audit"]
    cert = report["certification_80pct"]
    p_sum = cert["primary_summary"]
    prog = cert["progress_to_120"]
    sprt = cert["sprt"]

    def _pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val * 100:.2f}%"

    def _ci(ci: list[float] | None) -> str:
        if not ci:
            return "N/A"
        return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"

    wld = f"{p_sum['wins']}W-{p_sum['losses']}L-{p_sum['draws']}D"
    seat_txt = (
        f"先手 {p_sum['first_games']} 局（{_pct(p_sum['first_winrate'])}） / "
        f"后手 {p_sum['second_games']} 局（{_pct(p_sum['second_winrate'])}）"
    )
    prog_txt = (
        f"{prog['completed_games']} / {prog['target_games']} 局（距 93 胜还需 {prog['wins_needed_for_93_of_120']} 胜）"
    )
    sprt_txt = (
        f"**`{sprt['decision']}`**（LLR={sprt['llr']:+.3f} ∈ [{sprt['lower_bound']:.2f}, {sprt['upper_bound']:.2f}]）"
    )
    rem_txt = (
        f"80% 趋势下 **{sprt['expected_remaining_games_under_h1']}** 局"
        f"（按当前趋势：{sprt['expected_remaining_games_at_current_rate']}）"
    )
    lines = [
        f"# 外部真人棋力标定战报（80% 诚实认证状态：`{cert['status']}`）",
        "",
        (
            "> [!IMPORTANT] 诚实 80% 主认证分母：`熟练玩家（skilled）` + "
            "`未见合法构筑（unseen）` + `闭表（closed）` + `先后手平衡` + `正常思考时间`"
        ),
        "",
        "## 1. 80% 熟练真人诚实认证进度与 SPRT 判定",
        "",
        "| 指标 | 当前实测 | 说明 / 目标线 |",
        "| --- | --- | --- |",
        f"| 主认证状态 | **`{cert['status']}`** | 配对平衡子集启用：`{cert['uses_strict_paired_subset']}` |",
        f"| 主分母胜率 | **{_pct(p_sum['winrate'])}** ({wld}) | Wilson 95% CI: {_ci(p_sum['wilson95'])} |",
        (
            f"| 配对整簇 95% CI | {_ci(p_sum['paired_bootstrap_ci95'])} | "
            f"完整配对：{p_sum['complete_pairs']} 对（{p_sum['paired_games']} 局） |"
        ),
        f"| 先后手平衡 | {seat_txt} | 平衡校验：`{p_sum['seat_balanced']}` |",
        (
            f"| 120 局 `>=93/120` 进度 | {prog_txt} | "
            f"剩余 {prog['remaining_games']} 局，按势达标：`{prog['on_pace_for_93']}` |"
        ),
        f"| SPRT ($H_0\\le 70\\%$ vs $H_1\\ge 80\\%$) | {sprt_txt} | 单侧精确 $p$={sprt['exact_pvalue_vs_p0']} |",
        f"| 达 95% 把握预计剩余局数 | {rem_txt} | 最少连胜通过：{sprt['min_consecutive_wins_to_accept']} 局 |",
        "",
        "## 2. 熟练玩家 2×2 因子矩阵（构筑新颖度 × 开闭表）",
        "",
        "| 构筑新颖度 | 信息模式 | 局数 | 胜率 | Wilson 95% CI | 先后手差 |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ]
    m_sk = report["matrix_2x2_skilled"]
    for nov in VALID_DECK_NOVELTY:
        for vis in VALID_VISIBILITY:
            row = m_sk[f"{nov}_{vis}"]
            gap = "N/A" if row["seat_gap_pp"] is None else f"{row['seat_gap_pp']:+.2f} pp"
            lines.append(
                f"| {_NOVELTY_ZH[nov]} (`{nov}`) | {_VISIBILITY_ZH[vis]} (`{vis}`) | {row['games']} | "
                f"{_pct(row['winrate'])} | {_ci(row['wilson95'])} | {gap} |"
            )

    lines.extend(
        [
            "",
            "## 3. 四维边际分层（玩家分段 / 构筑新颖度 / 信息模式 / 先后手）",
            "",
            "| 维度 | 分层 | 局数 | 胜-负-和 | 胜率 | Wilson 95% CI |",
            "| --- | --- | ---: | --- | ---: | --- |",
        ]
    )
    for tier in VALID_PLAYER_TIERS:
        r = report["by_player_tier"][tier]
        lines.append(
            f"| 玩家分段 | {_TIER_ZH[tier]} (`{tier}`) | {r['games']} | "
            f"{r['wins']}-{r['losses']}-{r['draws']} | {_pct(r['winrate'])} | {_ci(r['wilson95'])} |"
        )
    for nov in VALID_DECK_NOVELTY:
        r = report["by_deck_novelty"][nov]
        lines.append(
            f"| 构筑新颖度 | {_NOVELTY_ZH[nov]} (`{nov}`) | {r['games']} | "
            f"{r['wins']}-{r['losses']}-{r['draws']} | {_pct(r['winrate'])} | {_ci(r['wilson95'])} |"
        )
    for vis in VALID_VISIBILITY:
        r = report["by_visibility"][vis]
        lines.append(
            f"| 信息模式 | {_VISIBILITY_ZH[vis]} (`{vis}`) | {r['games']} | "
            f"{r['wins']}-{r['losses']}-{r['draws']} | {_pct(r['winrate'])} | {_ci(r['wilson95'])} |"
        )
    for seat in VALID_SEATS:
        r = report["by_seat"][seat]
        lines.append(
            f"| AI 先后手 | {_SEAT_ZH[seat]} (`{seat}`) | {r['games']} | "
            f"{r['wins']}-{r['losses']}-{r['draws']} | {_pct(r['winrate'])} | {_ci(r['wilson95'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. 数据完整性与防作弊审计",
            "",
            (
                f"- **总输入局数**: {audit['total_input_games']} | "
                f"**有效入统**: {audit['valid_games']} | **剔除局数**: {audit['excluded_games']}"
            ),
            (
                f"- **超时违例**: {audit['think_time_violations']} | "
                f"**异常中断**: {audit['aborted_games']} | **X-Ray/教练违例**: {audit['integrity_violations']}"
            ),
            (
                f"- **构筑误标拦截（`unseen` 实为训练见过）**: {audit['mislabeled_unseen_caught']} | "
                f"**盲测启用率**: {_pct(audit['blind_mode_rate'])}"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def build_blank_template() -> dict[str, Any]:
    """生成可供真人测试组织者直接填写的空白登记表模板"""
    return {
        "schema": HUMAN_CALIBRATION_SCHEMA,
        "instructions": (
            "每局填写一条记录；同一组配对发牌（先手 + 后手）请填写相同 `pair_id`。"
            "若提供 `human_deck` / `ai_deck` 完整构筑对象并传入 `--seen-deck-dirs`，"
            "脚本将自动按规范化主牌组签名核验 `seen`/`unseen` 防止误标。"
        ),
        "allowed_values": {
            "player_tier": list(VALID_PLAYER_TIERS),
            "deck_novelty": list(VALID_DECK_NOVELTY),
            "visibility": list(VALID_VISIBILITY),
            "ai_seat": list(VALID_SEATS),
            "outcome": ["W", "L", "D"],
        },
        "records": [
            {
                "game_id": "hc_20261225_p01_g1",
                "pair_id": "hc_20261225_p01",
                "ai_model_id": "v4_nemesis_v2_u13723",
                "ai_budget": "m1_standard",
                "player_id": "tester_01",
                "player_tier": "skilled",
                "deck_novelty": "unseen",
                "visibility": "closed",
                "ai_seat": "first",
                "outcome": "W",
                "think_time_sec": 38.5,
                "aborted": False,
                "integrity_clean": True,
                "blind_mode": True,
                "human_deck_id": "custom_human_deck_01",
                "ai_deck_id": "custom_ai_deck_01",
            },
            {
                "game_id": "hc_20261225_p01_g2",
                "pair_id": "hc_20261225_p01",
                "ai_model_id": "v4_nemesis_v2_u13723",
                "ai_budget": "m1_standard",
                "player_id": "tester_01",
                "player_tier": "skilled",
                "deck_novelty": "unseen",
                "visibility": "closed",
                "ai_seat": "second",
                "outcome": "W",
                "think_time_sec": 42.0,
                "aborted": False,
                "integrity_clean": True,
                "blind_mode": True,
                "human_deck_id": "custom_ai_deck_01",
                "ai_deck_id": "custom_human_deck_01",
            },
        ],
    }


def generate_smoke_records() -> list[HumanGameRecord]:
    """构造覆盖四维正交、误标拦截与 80% SPRT 演练的确定性离线合成对局样本"""
    rows: list[dict[str, Any]] = []
    # 熟练玩家 + 未见构筑 + 闭表：30 对 = 60 局（AI 49 胜 11 负 = 81.67%，演示 SPRT 提前判定或进度）
    for pair_idx in range(30):
        pid = f"smoke_skilled_uc_{pair_idx:02d}"
        for seat_idx, seat_name in enumerate(VALID_SEATS):
            g_num = pair_idx * 2 + seat_idx
            won = "L" if g_num % 6 == 5 else "W"
            rows.append(
                {
                    "game_id": f"{pid}_{seat_name}",
                    "pair_id": pid,
                    "ai_model_id": "v4_nemesis_v2_u13723",
                    "ai_budget": "m1_standard",
                    "player_id": f"skilled_{(pair_idx % 5) + 1:02d}",
                    "player_tier": "skilled",
                    "deck_novelty": "unseen",
                    "visibility": "closed",
                    "ai_seat": seat_name,
                    "outcome": won,
                    "think_time_sec": 35.0 + (pair_idx % 20),
                    "blind_mode": True,
                    "integrity_clean": True,
                }
            )
    # 其余 2×2 单元与普通/竞技分层：各补 4 对演示四维拆分
    extras = [
        ("skilled", "unseen", "open", 0.875),
        ("skilled", "seen", "closed", 0.875),
        ("skilled", "seen", "open", 1.0),
        ("casual", "unseen", "closed", 1.0),
        ("competitive", "unseen", "closed", 0.625),
    ]
    for e_idx, (tier, nov, vis, target_wr) in enumerate(extras):
        wins_quota = round(8 * target_wr)
        for g_i in range(8):
            pid = f"smoke_extra_{e_idx}_{g_i // 2}"
            seat_name = VALID_SEATS[g_i % 2]
            rows.append(
                {
                    "game_id": f"{pid}_{seat_name}",
                    "pair_id": pid,
                    "ai_model_id": "v4_nemesis_v2_u13723",
                    "ai_budget": "m1_standard",
                    "player_id": f"{tier}_01",
                    "player_tier": tier,
                    "deck_novelty": nov,
                    "visibility": vis,
                    "ai_seat": seat_name,
                    "outcome": "W" if g_i < wins_quota else "L",
                    "think_time_sec": 40.0,
                    "blind_mode": True,
                    "integrity_clean": True,
                }
            )
    return [parse_calibration_record(row) for row in rows]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析外部真人棋力标定套件命令行参数"""
    cli = argparse.ArgumentParser(description="TCG AI 外部真人棋力四维标定与 80% 诚实认证追踪器")
    cli.add_argument("--inputs", type=Path, nargs="*", default=[], help="工作台复盘 JSON/目录或人工标定 JSON/JSONL")
    cli.add_argument("--metadata", type=Path, help="可选按 match_id 补充 player_tier/pair_id 的侧车 JSON/JSONL")
    cli.add_argument(
        "--seen-deck-dirs",
        type=Path,
        action="append",
        default=[],
        help="训练构筑目录（可多次传入，按主牌组签名自动核验 seen/unseen 防误标）",
    )
    cli.add_argument(
        "--max-think-time-sec", type=float, default=DEFAULT_MAX_THINK_TIME_SEC, help="正常思考时长上限（秒）"
    )
    cli.add_argument("--require-think-time", action="store_true", help="要求每局必须包含有效思考时间记录")
    cli.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS, help="配对整簇 Bootstrap 重抽次数")
    cli.add_argument("--init-template", type=Path, help="生成空白真人测试登记表 JSON 模板并退出")
    cli.add_argument("--smoke", action="store_true", help="运行离线合成四维与 SPRT 演练")
    cli.add_argument("--out-json", type=Path, help="标定战报 JSON 输出路径")
    cli.add_argument("--out-md", type=Path, help="Obsidian 中文 Markdown 报表输出路径")
    return cli.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """运行外部真人棋力标定分析、模板初始化或离线演练"""
    args = parse_args(argv)
    if args.init_template is not None:
        template = build_blank_template()
        args.init_template.parent.mkdir(parents=True, exist_ok=True)
        args.init_template.write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"template written: {args.init_template}", flush=True)
        return

    if args.smoke:
        records = generate_smoke_records()
        reps = min(args.bootstrap_reps, 2_000)
    else:
        if not args.inputs:
            raise ValueError("must provide --inputs, --smoke, or --init-template")
        seen_index = SeenDeckIndex.from_dirs(args.seen_deck_dirs) if args.seen_deck_dirs else None
        meta_map = load_metadata_sidecar(args.metadata)
        records = load_calibration_records(args.inputs, metadata_map=meta_map, seen_index=seen_index)
        reps = args.bootstrap_reps

    report = evaluate_human_calibration(
        records,
        max_think_time_sec=args.max_think_time_sec,
        require_think_time_present=bool(args.require_think_time),
        bootstrap_reps=reps,
    )
    md = render_human_calibration_markdown(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
