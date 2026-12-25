"""云端训练巡检与上线门禁自动审计器（Training & Release Gate Auditor）

聚合三类云端训练与离线体检数据源，在上线工作台或切为主力母本前执行 5 大自动红线裁决
（`PROMOTE` / `HOLD` / `REJECT`），杜绝类似 `Human-BC-V1 u14000`
（`sample_t1.0=52.74%` 但 `leaf_greedy=42.86%`、E5 `P90=0.1407`、36 套 `error_games=19`）的过早放行：

数据源：
1. `relo_500u.jsonl`：每 500 轮 R-Elo 守护评测记录（R-Elo、守门员采样胜率、`error_games`）；
2. `plasticity_audit_*.json`：价值头塑性探针（128d 残差 `res_share`、休眠率、`erank_cov`）；
3. `scorecard.py` JSON：6 维自动化体检报告（`leaf_greedy` 胜率、E5 `P90`/零泄露、`ECE-10`、`V>0.85` 反转、`Worst-5`）。

五大上线红线与告警规则：
1. **采样/贪心塌缩（`sample_greedy_collapse`）**：同对手 `sample_t1.0 - leaf_greedy > 5.0 pp`（`> 8.0 pp` 拒收）；
2. **E5 明牌必败红线（`e5_safety`）**：`provably_lost_v_pub_p90 > 0.05` 或暗区零泄露失败（硬性 `REJECT`）；
3. **TD 收缩与校准畸变告警（`td_calibration_distortion`）**：`ECE-10 > 0.04` 或 `V>0.85` 暴毙反转率 `> 5%`（`HOLD`）；
4. **内核错局回归红线（`kernel_error_regression`）**：36 套赛事评估 `error_games > 0`（硬性 `REJECT`）；
5. **残差休眠 / 弱套牌崩塌（`plasticity_and_weak_decks`）**：`Worst-5 < 35%` 或 128d 残差 `res_share < 1%`（`HOLD`）。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

#: 训练巡检与上线审计 Schema 版本号。
TRAINING_AUDIT_SCHEMA = "tcg-training-audit/1"
#: 同义守门员别名映射，便于跨 `relo_500u.jsonl` 与 `scorecard.py` 对齐同对手胜率。
_RIVAL_ALIASES: dict[str, tuple[str, ...]] = {
    "v7_star": ("v7_star", "m1_star", "M1_star_pureB", "m1_star_pureb"),
    "v6_10427": ("v6_10427", "mainlineA_u10427", "u10427"),
    "v5_50k": ("v5_50k", "V5_50k", "50k"),
    "armB_15gpuh": ("armB_15gpuh", "v6_b15", "armB"),
}
_VERDICT_ORDER = {"PROMOTE": 2, "HOLD": 1, "REJECT": 0}


@dataclass(frozen=True)
class ReleaseAuditThresholds:
    """五大上线门禁红线与告警阈值配置

    Attributes:
        max_sample_greedy_gap_pp: 采样相对贪心掉分告警线（默认 `5.0 pp`）。
        reject_sample_greedy_gap_pp: 采样相对贪心严重塌缩拒收线（默认 `8.0 pp`）。
        max_provably_lost_p90: E5 明牌必败 `P90` 硬红线（默认 `0.05`）。
        max_ece_10: `ECE-10` 校准误差告警线（默认 `0.04`）。
        max_high_conf_reversal_rate: `V>0.85` 暴毙反转率告警线（默认 `0.05`）。
        max_error_games: 36 套赛事评估允许的最大内核错局数（默认 `0`）。
        min_worst5_winrate: Worst-5 弱套牌均胜下限告警线（默认 `0.35`）。
        min_residual_std_share: 128d 公开价值残差头激活下限（默认 `0.01`）。
    """

    max_sample_greedy_gap_pp: float = 5.0
    reject_sample_greedy_gap_pp: float = 8.0
    max_provably_lost_p90: float = 0.05
    max_ece_10: float = 0.04
    max_high_conf_reversal_rate: float = 0.05
    max_error_games: int = 0
    min_worst5_winrate: float = 0.35
    min_residual_std_share: float = 0.01


def load_relo_500u_record(path: Path, *, target_update: int | None = None) -> dict[str, Any]:
    """解析 `relo_500u.jsonl` 中指定步数或最新步数的 R-Elo 与四守门员胜率/错局统计

    Args:
        path: `evals/relo_500u.jsonl` 路径。
        target_update: 可选目标训练步数；缺省取最新含守门员实测的行（若均为空则取末行）。

    Returns:
        包含 `update`、`r_elo`、`cond_ci95`、`gatekeepers`、`total_error_games`、`total_games` 的字典。

    Raises:
        ValueError: 文件为空或未找到指定的 `target_update`。
    """
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines]
    if not rows:
        raise ValueError(f"empty relo_500u jsonl: {path}")

    selected: dict[str, Any] | None = None
    if target_update is not None:
        for row in reversed(rows):
            if int(row.get("update", -1)) == int(target_update):
                selected = row
                break
        if selected is None:
            raise ValueError(f"update {target_update} not found in {path}")
    else:
        non_empty = [r for r in rows if r.get("gatekeepers")]
        selected = max(non_empty, key=lambda r: int(r.get("update", 0))) if non_empty else rows[-1]

    gks: dict[str, dict[str, Any]] = {}
    total_errors = 0
    total_caps = 0
    total_games = 0
    for item in selected.get("gatekeepers") or ():
        gid = str(item.get("id") or "")
        if not gid:
            continue
        err = int(item.get("error_games", 0))
        cap = int(item.get("cap_games", 0))
        games = int(
            item.get("games", int(item.get("wins", 0)) + int(item.get("losses", 0)) + int(item.get("draws", 0)))
        )
        total_errors += err
        total_caps += cap
        total_games += games
        gks[gid] = {
            "id": gid,
            "rival_r_elo": float(item["rival_r_elo"]) if item.get("rival_r_elo") is not None else None,
            "winrate": float(item["winrate"]) if item.get("winrate") is not None else None,
            "wins": int(item.get("wins", 0)),
            "losses": int(item.get("losses", 0)),
            "draws": int(item.get("draws", 0)),
            "games": games,
            "error_games": err,
            "cap_games": cap,
            "cluster_ci95": item.get("cluster_ci95"),
        }

    return {
        "source_path": str(path),
        "update": int(selected.get("update", 0)),
        "label": str(selected.get("label") or f"u{selected.get('update', 0)}"),
        "r_elo": float(selected["r_elo"]) if selected.get("r_elo") is not None else None,
        "cond_ci95": selected.get("cond_ci95"),
        "delta_vs_baseline": (
            float(selected["delta_vs_baseline"]) if selected.get("delta_vs_baseline") is not None else None
        ),
        "gatekeepers": gks,
        "total_error_games": total_errors,
        "total_cap_games": total_caps,
        "total_games": total_games,
    }


def normalize_plasticity_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
    """将多种来源的价值头塑性字典统一归一为标准结构

    兼容 `plasticity_audit_*.json`（顶层或 `plasticity` / `value_head` 键下）以及
    `scorecard.py` 的 `dimensions.value_calibration_plasticity.plasticity`。

    Args:
        raw: 原始塑性审计或体检字典。

    Returns:
        归一后的塑性字典，含 `has_residual_head`、`value_head_residual_dim`、`residual_std_share` 等。
    """
    node: Mapping[str, Any] = raw
    if "dimensions" in raw and isinstance(raw["dimensions"], Mapping):
        d5 = raw["dimensions"].get("value_calibration_plasticity")
        if isinstance(d5, Mapping) and isinstance(d5.get("plasticity"), Mapping):
            node = d5["plasticity"]
    elif "plasticity" in raw and isinstance(raw["plasticity"], Mapping):
        node = raw["plasticity"]
    elif "value_head" in raw and isinstance(raw["value_head"], Mapping):
        node = raw["value_head"]

    mlp = node.get("mlp") if isinstance(node.get("mlp"), Mapping) else {}
    res = node.get("residual") if isinstance(node.get("residual"), Mapping) else None
    res_dim = int(node.get("value_head_residual_dim") or (res.get("hidden_dim", 0) if res else 0))
    has_res = bool(node.get("has_residual_head", res is not None or res_dim > 0))

    raw_share = node.get("residual_std_share", node.get("res_share"))
    res_share = float(raw_share) if raw_share is not None else (0.0 if not has_res else None)
    mlp_dormant = mlp.get("dormant_010", node.get("mlp_dormant_010"))
    res_dormant = (res.get("dormant_010") if res else None) or node.get("residual_dormant_010")
    if res is not None and "dormant_010" in res:
        res_dormant = res["dormant_010"]

    return {
        "has_residual_head": has_res,
        "value_head_residual_dim": res_dim,
        "residual_std_share": round(res_share, 6) if res_share is not None else None,
        "mlp_dormant_010": round(float(mlp_dormant), 6) if mlp_dormant is not None else None,
        "residual_dormant_010": round(float(res_dormant), 6) if res_dormant is not None else None,
        "mlp_erank_cov": round(float(mlp["erank_cov"]), 6) if mlp.get("erank_cov") is not None else None,
        "residual_erank_cov": (
            round(float(res["erank_cov"]), 6) if (res is not None and res.get("erank_cov") is not None) else None
        ),
    }


def load_plasticity_audit(path: Path) -> dict[str, Any]:
    """从磁盘读取并归一化 `plasticity_audit_*.json`"""
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    out = normalize_plasticity_payload(raw)
    out["source_path"] = str(path)
    return out


def normalize_scorecard_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
    """从 `scorecard.py` JSON 报告提取上线门禁所需的全部核心指标"""
    dims = raw.get("dimensions") or {}
    d2 = dims.get("tactical_safety") or {}
    hs = d2.get("holdout_summary") or {}
    ben = hs.get("beneficiary_flip") or {}
    leak = d2.get("hidden_zone_zero_leakage") or {}
    d3 = dims.get("closed_vs_open") or {}
    d5 = dims.get("value_calibration_plasticity") or {}
    cal = d5.get("calibration") or {}
    rev = d5.get("reversal") or {}
    d6 = dims.get("opening_tempo_health") or {}

    plasticity = normalize_plasticity_payload(d5["plasticity"]) if isinstance(d5.get("plasticity"), Mapping) else None
    open_errors = int(d3.get("open_errors", 0)) if not d3.get("skipped") else 0
    closed_errors = int(d3.get("closed_errors", 0)) if not d3.get("skipped") else 0

    return {
        "weights": str(raw.get("weights") or ""),
        "primary_decode_metric": str(raw.get("primary_decode_metric") or "leaf_greedy"),
        "compat_load": bool(raw.get("compat_load", False)),
        "open_winrate": float(d3["open_winrate"]) if d3.get("open_winrate") is not None else None,
        "closed_winrate": float(d3["closed_winrate"]) if d3.get("closed_winrate") is not None else None,
        "closed_vs_open_delta_pp": float(d3["delta_pp"]) if d3.get("delta_pp") is not None else None,
        "open_errors": open_errors,
        "closed_errors": closed_errors,
        "provably_lost_v_pub_p90": (
            float(ben["provably_lost_v_pub_p90"]) if ben.get("provably_lost_v_pub_p90") is not None else None
        ),
        "holdout_bidirectional_acc": (
            float(hs["overall_bidirectional_acc"]) if hs.get("overall_bidirectional_acc") is not None else None
        ),
        "transition_zeroed_pairs": int(hs.get("transition_zeroed_pairs", 0)),
        "hidden_zone_zero_leakage_passed": leak.get("passed") if "passed" in leak else None,
        "brier_score": float(cal["brier_score"]) if cal.get("brier_score") is not None else None,
        "ece_10": float(cal["ece_10"]) if cal.get("ece_10") is not None else None,
        "high_conf_reversal_rate": (
            float(rev["high_conf_reversal_rate"]) if rev.get("high_conf_reversal_rate") is not None else None
        ),
        "worst5_mean_winrate": (
            float(d6["worst5_mean_winrate"]) if d6.get("worst5_mean_winrate") is not None else None
        ),
        "worst5_decks": list(d6.get("worst5_decks") or ()),
        "seat_gap_pp": float(d6["seat_gap_pp"]) if d6.get("seat_gap_pp") is not None else None,
        "trans_cov": float(d6["trans_cov"]) if d6.get("trans_cov") is not None else None,
        "plasticity": plasticity,
    }


def load_scorecard_summary(path: Path) -> dict[str, Any]:
    """从磁盘读取 `scorecard.py` 输出 JSON 并提取门禁指标"""
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    out = normalize_scorecard_payload(raw)
    out["source_path"] = str(path)
    return out


def _lookup_rival_winrate(
    gatekeepers: Mapping[str, Mapping[str, Any]], reference_rival: str
) -> tuple[str | None, float | None]:
    """按精确名或同义别名从守门员字典中查找对应对手胜率"""
    candidates = [reference_rival]
    for canonical, aliases in _RIVAL_ALIASES.items():
        if reference_rival.lower() in {a.lower() for a in aliases} or reference_rival == canonical:
            candidates.extend(aliases)
            break
    lower_map = {k.lower(): (k, v) for k, v in gatekeepers.items()}
    for cand in candidates:
        hit = lower_map.get(cand.lower())
        if hit is not None and hit[1].get("winrate") is not None:
            return hit[0], float(hit[1]["winrate"])
    return None, None


def audit_checkpoint_release(
    *,
    checkpoint_name: str,
    relo_record: Mapping[str, Any] | None = None,
    plasticity_record: Mapping[str, Any] | None = None,
    scorecard_record: Mapping[str, Any] | None = None,
    relo_jsonl: Path | None = None,
    plasticity_json: Path | None = None,
    scorecard_json: Path | None = None,
    target_update: int | None = None,
    reference_rival: str = "v7_star",
    sample_winrate_override: float | None = None,
    greedy_winrate_override: float | None = None,
    thresholds: ReleaseAuditThresholds | None = None,
) -> dict[str, Any]:
    """聚合并执行 5 大上线红线自动裁决，输出 `PROMOTE` / `HOLD` / `REJECT` 与精准归因

    Args:
        checkpoint_name: 受审检查点名称（如 `Nemesis V2 u13723`、`Human-BC-V1 u14000`）。
        relo_record: 可选已解析的 `relo_500u` 字典。
        plasticity_record: 可选已解析的价值头塑性字典。
        scorecard_record: 可选已解析或原始的 `scorecard.py` 字典。
        relo_jsonl: 可选 `relo_500u.jsonl` 路径（与 `relo_record` 二选一）。
        plasticity_json: 可选 `plasticity_audit_*.json` 路径。
        scorecard_json: 可选 `scorecard.py` JSON 报告路径。
        target_update: 读取 `relo_jsonl` 时指定的训练步数，缺省取最新步数。
        reference_rival: 用于对齐 `sample_t1.0` 与 `leaf_greedy` 同对手胜率差的守门员 ID（默认 `v7_star` / `M1*`）。
        sample_winrate_override: 可选显式覆盖的 `sample_t1.0` 对照胜率（`[0, 1]`）。
        greedy_winrate_override: 可选显式覆盖的 `leaf_greedy` 对照胜率（`[0, 1]`）。
        thresholds: 可选自定义 5 大红线阈值。

    Returns:
        含 `verdict`、`metrics`、`rules`、`reject_reasons`、`hold_reasons` 与 `recommendations` 的完整审计报告。
    """
    cfg = thresholds or ReleaseAuditThresholds()

    relo = (
        dict(relo_record)
        if relo_record is not None
        else (load_relo_500u_record(relo_jsonl, target_update=target_update) if relo_jsonl is not None else None)
    )
    if scorecard_record is not None:
        sc = (
            normalize_scorecard_payload(scorecard_record)
            if "dimensions" in scorecard_record
            else dict(scorecard_record)
        )
    elif scorecard_json is not None:
        sc = load_scorecard_summary(scorecard_json)
    else:
        sc = None

    if plasticity_record is not None:
        pl = normalize_plasticity_payload(plasticity_record)
    elif plasticity_json is not None:
        pl = load_plasticity_audit(plasticity_json)
    elif sc is not None and isinstance(sc.get("plasticity"), Mapping):
        pl = dict(sc["plasticity"])
    else:
        pl = None

    # 解析同对手 sample_t1.0 vs leaf_greedy 胜率。
    matched_rival: str | None = None
    sample_wr = sample_winrate_override
    if sample_wr is None and relo is not None:
        matched_rival, sample_wr = _lookup_rival_winrate(relo.get("gatekeepers") or {}, reference_rival)
    greedy_wr = greedy_winrate_override
    if greedy_wr is None and sc is not None:
        greedy_wr = sc.get("closed_winrate") if sc.get("closed_winrate") is not None else sc.get("open_winrate")
    sample_greedy_gap_pp = (
        round((float(sample_wr) - float(greedy_wr)) * 100.0, 4)
        if (sample_wr is not None and greedy_wr is not None)
        else None
    )

    # 汇总 36 套赛事评估总错局数。
    relo_errors = int(relo.get("total_error_games", 0)) if relo is not None else 0
    sc_open_errors = int(sc.get("open_errors", 0)) if sc is not None else 0
    sc_closed_errors = int(sc.get("closed_errors", 0)) if sc is not None else 0
    total_error_games = relo_errors + sc_open_errors + sc_closed_errors
    has_error_source = relo is not None or sc is not None

    p90 = sc.get("provably_lost_v_pub_p90") if sc is not None else None
    zero_leak = sc.get("hidden_zone_zero_leakage_passed") if sc is not None else None
    ece_10 = sc.get("ece_10") if sc is not None else None
    brier = sc.get("brier_score") if sc is not None else None
    rev_rate = sc.get("high_conf_reversal_rate") if sc is not None else None
    worst5 = sc.get("worst5_mean_winrate") if sc is not None else None
    trans_cov = sc.get("trans_cov") if sc is not None else None
    has_res = bool(pl.get("has_residual_head", False)) if pl is not None else False
    res_share = pl.get("residual_std_share") if pl is not None else None
    mlp_dormant = pl.get("mlp_dormant_010") if pl is not None else None
    res_dormant = pl.get("residual_dormant_010") if pl is not None else None

    rules: dict[str, dict[str, Any]] = {}
    reject_reasons: list[str] = []
    hold_reasons: list[str] = []
    recommendations: list[str] = []

    def _set_rule(
        key: str,
        status: str,
        reason: str,
        *,
        value: Any,
        threshold: Any,
        remediation: str | None = None,
    ) -> None:
        rules[key] = {"status": status, "value": value, "threshold": threshold, "reason": reason}
        if status == "REJECT":
            reject_reasons.append(f"[{key}] {reason}")
        elif status == "HOLD":
            hold_reasons.append(f"[{key}] {reason}")
        if remediation and status in ("REJECT", "HOLD"):
            recommendations.append(remediation)

    # 规则 1：采样/贪心塌缩告警（sample_t1.0 - leaf_greedy > 5.0 pp；> 8.0 pp 升级 REJECT）
    if sample_greedy_gap_pp is None:
        _set_rule(
            "sample_greedy_collapse",
            "MISSING",
            "缺少同对手 sample_t1.0 或 leaf_greedy 胜率，无法核验贪心塌缩",
            value=None,
            threshold=f"<= {cfg.max_sample_greedy_gap_pp:.1f} pp",
        )
    elif sample_greedy_gap_pp > cfg.reject_sample_greedy_gap_pp:
        _set_rule(
            "sample_greedy_collapse",
            "REJECT",
            (
                f"同对手贪心严重塌缩：sample_t1.0={sample_wr * 100:.2f}% vs "
                f"leaf_greedy={greedy_wr * 100:.2f}%（掉分 -{sample_greedy_gap_pp:.2f} pp > "
                f"{cfg.reject_sample_greedy_gap_pp:.1f} pp）"
            ),
            value=sample_greedy_gap_pp,
            threshold=f"<= {cfg.max_sample_greedy_gap_pp:.1f} pp (reject > {cfg.reject_sample_greedy_gap_pp:.1f} pp)",
            remediation="检查策略熵退火、重排头过拟合与工作台 leaf_greedy 选招退化，禁止仅凭 sample_t1.0 上线。",
        )
    elif sample_greedy_gap_pp > cfg.max_sample_greedy_gap_pp:
        _set_rule(
            "sample_greedy_collapse",
            "HOLD",
            (
                f"采样/贪心出现显著落差：sample_t1.0={sample_wr * 100:.2f}% vs "
                f"leaf_greedy={greedy_wr * 100:.2f}%（-{sample_greedy_gap_pp:.2f} pp > "
                f"{cfg.max_sample_greedy_gap_pp:.1f} pp）"
            ),
            value=sample_greedy_gap_pp,
            threshold=f"<= {cfg.max_sample_greedy_gap_pp:.1f} pp",
            remediation="补跑多温度/束宽解码对比，排查 leaf_greedy 局部贪心陷阱。",
        )
    else:
        _set_rule(
            "sample_greedy_collapse",
            "PASS",
            (
                f"采样与贪心口径一致：sample_t1.0={sample_wr * 100:.2f}% vs "
                f"leaf_greedy={greedy_wr * 100:.2f}%（差值 {sample_greedy_gap_pp:+.2f} pp）"
            ),
            value=sample_greedy_gap_pp,
            threshold=f"<= {cfg.max_sample_greedy_gap_pp:.1f} pp",
        )

    # 规则 2：E5 明牌必败红线（P90 > 0.05 或暗区零泄露失败 -> 硬性 REJECT）
    if p90 is None and zero_leak is None:
        _set_rule(
            "e5_safety",
            "MISSING",
            "缺少 E5 明牌必败 P90 与暗区零泄露体检结果",
            value=None,
            threshold=f"P90 <= {cfg.max_provably_lost_p90:.2f} & zero_leak=True",
        )
    else:
        e5_fail_parts: list[str] = []
        if zero_leak is False:
            e5_fail_parts.append("暗区受限置换零泄露校验失败")
        if p90 is not None and p90 > cfg.max_provably_lost_p90:
            ratio = p90 / cfg.max_provably_lost_p90
            e5_fail_parts.append(
                f"明牌必败 P90={p90:.4f} 突破红线 {cfg.max_provably_lost_p90:.2f}（超标 {ratio:.2f}×）"
            )
        if e5_fail_parts:
            _set_rule(
                "e5_safety",
                "REJECT",
                "；".join(e5_fail_parts),
                value={"p90": p90, "zero_leak": zero_leak},
                threshold=f"P90 <= {cfg.max_provably_lost_p90:.2f} & zero_leak=True",
                remediation="立即拦截上线；合并 `smooth_terminal_only=True` 修复价值极值压缩并复核公开观测边界。",
            )
        else:
            _set_rule(
                "e5_safety",
                "PASS",
                f"E5 安全达标：明牌必败 P90={p90:.4f}，暗区零泄露={zero_leak}",
                value={"p90": p90, "zero_leak": zero_leak},
                threshold=f"P90 <= {cfg.max_provably_lost_p90:.2f} & zero_leak=True",
            )

    # 规则 3：TD 收缩与校准畸变告警（ECE-10 > 0.04 或 V>0.85 暴毙反转 > 5% -> HOLD）
    cal_threshold = f"ECE-10 <= {cfg.max_ece_10:.2f} & V>0.85反转 <= {cfg.max_high_conf_reversal_rate * 100:.1f}%"
    if ece_10 is None and rev_rate is None:
        _set_rule(
            "td_calibration_distortion",
            "MISSING",
            "缺少 ECE-10 与 V>0.85 暴毙反转率数据",
            value=None,
            threshold=cal_threshold,
        )
    else:
        cal_warns: list[str] = []
        if ece_10 is not None and ece_10 > cfg.max_ece_10:
            cal_warns.append(f"ECE-10={ece_10:.4f} 高于目标线 {cfg.max_ece_10:.2f}")
        if rev_rate is not None and rev_rate > cfg.max_high_conf_reversal_rate:
            cal_warns.append(
                f"V>0.85 暴毙反转率={rev_rate * 100:.2f}% 高于 {cfg.max_high_conf_reversal_rate * 100:.1f}%"
            )
        if cal_warns:
            _set_rule(
                "td_calibration_distortion",
                "HOLD",
                "；".join(cal_warns),
                value={"ece_10": ece_10, "high_conf_reversal_rate": rev_rate, "brier": brier},
                threshold=cal_threshold,
                remediation=(
                    "使用 `v8_value_fixed_rl.yaml`（`--smooth-terminal-only --enable-raw-head`）"
                    "消除 16 步 TD 复合平滑收缩。"
                ),
            )
        else:
            _set_rule(
                "td_calibration_distortion",
                "PASS",
                f"价值校准健康：ECE-10={ece_10:.4f}，V>0.85 反转率={rev_rate * 100:.2f}%",
                value={"ece_10": ece_10, "high_conf_reversal_rate": rev_rate, "brier": brier},
                threshold=cal_threshold,
            )

    # 规则 4：内核错局回归红线（36 套赛事评估 error_games > 0 -> 硬性 REJECT）
    if not has_error_source:
        _set_rule(
            "kernel_error_regression",
            "MISSING",
            "缺少 36 套赛事评测错局统计",
            value=None,
            threshold=f"error_games <= {cfg.max_error_games}",
        )
    elif total_error_games > cfg.max_error_games:
        _set_rule(
            "kernel_error_regression",
            "REJECT",
            (
                f"36 套赛事评测触发内核错局回归：总计 {total_error_games} 局"
                f"（relo_500u={relo_errors}, scorecard_open={sc_open_errors}, scorecard_closed={sc_closed_errors}）"
            ),
            value={
                "total_error_games": total_error_games,
                "relo_500u": relo_errors,
                "scorecard_open": sc_open_errors,
                "scorecard_closed": sc_closed_errors,
            },
            threshold=f"error_games <= {cfg.max_error_games}",
            remediation="立即复现错局种子并修复 `tcg_core` 规则引擎/卡包后重测，严禁带错局模型上线。",
        )
    else:
        _set_rule(
            "kernel_error_regression",
            "PASS",
            "36 套赛事评估零错局（error_games=0）",
            value={"total_error_games": 0},
            threshold=f"error_games <= {cfg.max_error_games}",
        )

    # 规则 5：残差休眠 / 弱套牌崩塌告警（Worst-5 < 35% 或 128d res_share < 1% -> HOLD）
    plast_threshold = (
        f"Worst-5 >= {cfg.min_worst5_winrate * 100:.0f}% & 128d res_share >= {cfg.min_residual_std_share * 100:.0f}%"
    )
    if worst5 is None and (not has_res or res_share is None):
        _set_rule(
            "plasticity_and_weak_decks",
            "MISSING",
            "缺少 Worst-5 弱套牌或 128d 残差塑性数据",
            value=None,
            threshold=plast_threshold,
        )
    else:
        p_warns: list[str] = []
        if worst5 is not None and worst5 < cfg.min_worst5_winrate:
            p_warns.append(f"Worst-5 弱套牌均胜={worst5 * 100:.2f}% 低于 {cfg.min_worst5_winrate * 100:.0f}%")
        if has_res and res_share is not None and res_share < cfg.min_residual_std_share:
            p_warns.append(
                f"128d 价值残差头仍处于休眠（res_share={res_share * 100:.2f}% < "
                f"{cfg.min_residual_std_share * 100:.0f}%）"
            )
        if p_warns:
            _set_rule(
                "plasticity_and_weak_decks",
                "HOLD",
                "；".join(p_warns),
                value={"worst5_mean_winrate": worst5, "has_residual_head": has_res, "residual_std_share": res_share},
                threshold=plast_threshold,
                remediation=(
                    "使用 `exploiter_fast_worst5.yaml` 针对 Worst-5 定向补短，并开启独立残差头梯度裁剪唤醒 128d 支路。"
                ),
            )
        else:
            res_msg = f"，128d res_share={res_share * 100:.2f}%" if (has_res and res_share is not None) else ""
            w5_msg = f"Worst-5={worst5 * 100:.2f}%" if worst5 is not None else "无弱套牌异常"
            _set_rule(
                "plasticity_and_weak_decks",
                "PASS",
                f"弱套牌与价值头塑性健康（{w5_msg}{res_msg}）",
                value={"worst5_mean_winrate": worst5, "has_residual_head": has_res, "residual_std_share": res_share},
                threshold=plast_threshold,
            )

    if reject_reasons:
        verdict = "REJECT"
    elif hold_reasons or any(r["status"] == "MISSING" for r in rules.values()):
        verdict = "HOLD"
    else:
        verdict = "PROMOTE"

    return {
        "schema": TRAINING_AUDIT_SCHEMA,
        "checkpoint_name": checkpoint_name,
        "update": relo["update"] if relo is not None else target_update,
        "verdict": verdict,
        "reference_rival": matched_rival or reference_rival,
        "thresholds": asdict(cfg),
        "metrics": {
            "r_elo": relo["r_elo"] if relo is not None else None,
            "r_elo_ci95": relo["cond_ci95"] if relo is not None else None,
            "sample_t1_winrate": sample_wr,
            "leaf_greedy_winrate": greedy_wr,
            "sample_greedy_gap_pp": sample_greedy_gap_pp,
            "provably_lost_v_pub_p90": p90,
            "hidden_zone_zero_leakage_passed": zero_leak,
            "brier_score": brier,
            "ece_10": ece_10,
            "high_conf_reversal_rate": rev_rate,
            "total_error_games": total_error_games if has_error_source else None,
            "worst5_mean_winrate": worst5,
            "has_residual_head": has_res,
            "residual_std_share": res_share,
            "mlp_dormant_010": mlp_dormant,
            "residual_dormant_010": res_dormant,
            "trans_cov": trans_cov,
        },
        "rules": rules,
        "reject_reasons": reject_reasons,
        "hold_reasons": hold_reasons,
        "recommendations": list(dict.fromkeys(recommendations)),
    }


def compare_checkpoint_audits(audits: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """对多个候选检查点的门禁审计结果进行排序与上线选型裁决

    Args:
        audits: 由 `audit_checkpoint_release` 产出的报告列表。

    Returns:
        包含排序后列表、`recommended_release`（仅从 `PROMOTE` 中选出）与 `safest_fallback` 的汇总字典。
    """
    if not audits:
        raise ValueError("audits must be non-empty")

    def _sort_key(row: Mapping[str, Any]) -> tuple[int, float, float]:
        m = row.get("metrics") or {}
        v_rank = _VERDICT_ORDER.get(str(row.get("verdict") or "REJECT"), 0)
        greedy = float(m["leaf_greedy_winrate"]) if m.get("leaf_greedy_winrate") is not None else -1.0
        relo = float(m["r_elo"]) if m.get("r_elo") is not None else -1.0
        return (v_rank, greedy, relo)

    ranked = sorted(audits, key=_sort_key, reverse=True)
    promoted = [r for r in ranked if r["verdict"] == "PROMOTE"]
    hold_list = [r for r in ranked if r["verdict"] == "HOLD"]
    return {
        "schema": TRAINING_AUDIT_SCHEMA,
        "recommended_release": promoted[0]["checkpoint_name"] if promoted else None,
        "safest_fallback": (
            promoted[0]["checkpoint_name"] if promoted else (hold_list[0]["checkpoint_name"] if hold_list else None)
        ),
        "checkpoints": list(ranked),
    }


def render_training_audit_markdown(report: Mapping[str, Any]) -> str:
    """将单点或对比审计结果渲染为 Obsidian 可直接粘贴的中文 Markdown 战报

    Args:
        report: `audit_checkpoint_release` 或 `compare_checkpoint_audits` 的输出字典。

    Returns:
        结构化中文 Markdown 字符串。
    """
    checkpoints = list(report["checkpoints"]) if "checkpoints" in report else [report]

    def _pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val * 100:.2f}%"

    def _num(val: float | None, digits: int = 4) -> str:
        return "N/A" if val is None else f"{val:.{digits}f}"

    lines = ["# 云端训练巡检与上线门禁自动审计战报", ""]
    if "recommended_release" in report:
        rec = report["recommended_release"] or "无（全部未达无条件 PROMOTE 标准）"
        fb = report["safest_fallback"] or "无（全部 REJECT）"
        lines.extend(
            [
                f"> [!IMPORTANT] **推荐上线**: `{rec}` | **当前最稳过渡基准**: `{fb}`",
                "",
            ]
        )

    lines.extend(
        [
            "## 1. 候选检查点综合裁决对比",
            "",
            (
                "| 检查点 | 裁决 | R-Elo | `sample_t1.0` | `leaf_greedy` | 贪心差 | "
                "E5 P90 | ECE-10 | V>0.85反转 | 错局 | Worst-5 | 128d `res_share` |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in checkpoints:
        m = row["metrics"]
        gap_txt = "N/A" if m["sample_greedy_gap_pp"] is None else f"{-m['sample_greedy_gap_pp']:+.2f}pp"
        relo_txt = "N/A" if m["r_elo"] is None else f"{m['r_elo']:.1f}"
        err_txt = "N/A" if m["total_error_games"] is None else str(m["total_error_games"])
        res_txt = _pct(m["residual_std_share"]) if m["has_residual_head"] else "无残差头"
        lines.append(
            f"| {row['checkpoint_name']} | **`{row['verdict']}`** | {relo_txt} | "
            f"{_pct(m['sample_t1_winrate'])} | {_pct(m['leaf_greedy_winrate'])} | {gap_txt} | "
            f"{_num(m['provably_lost_v_pub_p90'])} | {_num(m['ece_10'])} | "
            f"{_pct(m['high_conf_reversal_rate'])} | {err_txt} | "
            f"{_pct(m['worst5_mean_winrate'])} | {res_txt} |"
        )

    lines.extend(["", "## 2. 五大上线红线逐项归因", ""])
    for row in checkpoints:
        lines.append(f"### {row['checkpoint_name']}（**`{row['verdict']}`**）")
        lines.append("")
        lines.append("| 规则 | 状态 | 门限 | 归因说明 |")
        lines.append("| --- | --- | --- | --- |")
        for rule_key, info in row["rules"].items():
            lines.append(f"| `{rule_key}` | **`{info['status']}`** | {info['threshold']} | {info['reason']} |")
        if row.get("recommendations"):
            lines.append("")
            lines.append("**建议动作**：")
            for rec_item in row["recommendations"]:
                lines.append(f"- {rec_item}")
        lines.append("")
    return "\n".join(lines)


def build_smoke_comparison() -> dict[str, Any]:
    """内置复现 `4090-2` 实测 `Nemesis V2 u13723` vs `Human-BC-V1 u14000` 门禁对照演练"""
    u13723 = audit_checkpoint_release(
        checkpoint_name="Nemesis V2 u13723",
        relo_record={
            "update": 13723,
            "r_elo": 2065.0,
            "cond_ci95": [2049.0, 2081.0],
            "gatekeepers": {"v7_star": {"winrate": 0.5833, "error_games": 0}},
            "total_error_games": 0,
        },
        scorecard_record={
            "open_winrate": 0.5556,
            "closed_winrate": 0.5556,
            "open_errors": 0,
            "closed_errors": 0,
            "provably_lost_v_pub_p90": 0.0233,
            "hidden_zone_zero_leakage_passed": True,
            "brier_score": 0.1548,
            "ece_10": 0.0668,
            "high_conf_reversal_rate": 0.0566,
            "worst5_mean_winrate": 0.3000,
            "trans_cov": 0.9789,
            "plasticity": {
                "has_residual_head": True,
                "value_head_residual_dim": 128,
                "residual_std_share": 0.0004,
                "mlp_dormant_010": 0.438,
                "residual_dormant_010": 0.0,
            },
        },
    )
    u14000 = audit_checkpoint_release(
        checkpoint_name="Human-BC-V1 u14000",
        relo_record={
            "update": 14000,
            "r_elo": 2031.2,
            "cond_ci95": [2015.0, 2047.5],
            "gatekeepers": {"v7_star": {"winrate": 0.5274, "error_games": 5}},
            "total_error_games": 19,
        },
        scorecard_record={
            "open_winrate": 0.4286,
            "closed_winrate": 0.4286,
            "open_errors": 1,
            "closed_errors": 1,
            "provably_lost_v_pub_p90": 0.1407,
            "hidden_zone_zero_leakage_passed": True,
            "brier_score": 0.1654,
            "ece_10": 0.0845,
            "high_conf_reversal_rate": 0.0796,
            "worst5_mean_winrate": 0.0750,
            "trans_cov": 0.9777,
            "plasticity": {
                "has_residual_head": True,
                "value_head_residual_dim": 128,
                "residual_std_share": 0.2334,
                "mlp_dormant_010": 0.438,
                "residual_dormant_010": 0.0,
            },
        },
    )
    return compare_checkpoint_audits([u13723, u14000])


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析云端训练巡检与上线门禁自动审计命令行参数"""
    cli = argparse.ArgumentParser(description="TCG AI 云端训练巡检与五大上线门禁自动审计器")
    cli.add_argument("--name", default="candidate", help="受审检查点展示名")
    cli.add_argument("--relo-jsonl", type=Path, help="evals/relo_500u.jsonl 路径")
    cli.add_argument("--update", type=int, help="指定读取 relo_500u.jsonl 的训练步数（缺省取最新）")
    cli.add_argument("--plasticity-json", type=Path, help="可选 plasticity_audit_*.json 路径")
    cli.add_argument("--scorecard-json", type=Path, help="scorecard.py 输出 JSON 路径")
    cli.add_argument("--reference-rival", default="v7_star", help="用于比对采样/贪心落差的守门员 ID")
    cli.add_argument("--smoke", action="store_true", help="复现 u13723 vs Human-BC-V1 u14000 实测门禁演练")
    cli.add_argument("--out-json", type=Path, help="审计结果 JSON 输出路径")
    cli.add_argument("--out-md", type=Path, help="Obsidian 中文 Markdown 战报输出路径")
    return cli.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """执行训练巡检门禁审计并输出 JSON 与 Markdown 战报"""
    args = parse_args(argv)
    if args.smoke:
        result = build_smoke_comparison()
    else:
        if args.relo_jsonl is None and args.scorecard_json is None and args.plasticity_json is None:
            raise ValueError(
                "must provide --smoke or at least one of --relo-jsonl / --scorecard-json / --plasticity-json"
            )
        result = audit_checkpoint_release(
            checkpoint_name=args.name,
            relo_jsonl=args.relo_jsonl,
            plasticity_json=args.plasticity_json,
            scorecard_json=args.scorecard_json,
            target_update=args.update,
            reference_rival=args.reference_rival,
        )

    md = render_training_audit_markdown(result)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
