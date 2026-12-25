"""纯策略解码温控、响应窗保守门控与四阶段分布漂移归因回归测试（纯 CPU）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tcg_ai.common.features.batch import FEAT4_COLUMNS
from tcg_ai.games.riftbound.evaluation.decode_ablation import (
    DECODE_ABLATION_SCHEMA_VERSION,
    DEFAULT_DECODE_STRATEGIES,
    VERB_MULLIGAN_SWAP,
    DecodeStrategy,
    DecodeStrategyKind,
    RecordedDecisionFrame,
    attribute_strategies_on_frames,
    classify_frame_phase,
    effective_action_probs,
    evaluate_single_strategy_paired,
    main,
    parse_args,
    render_decode_ablation_markdown,
    resolve_strategy_presets,
    run_smoke_ablation,
    select_action_index,
    trans28_tiebreak_score,
    wilson_ci_95,
    winrate_to_elo_delta,
)
from tcg_ai.games.riftbound.evaluation.endgame_common import VERB_PASS


def _global_row(
    *,
    turn: int = 4,
    is_my_turn: int = 1,
    phase_id: int = 5,
    window_type: int = 0,
    chain_len: int = 0,
    showdown_site: int = -1,
    is_chain_window: int = 0,
) -> np.ndarray:
    row = np.zeros(len(FEAT4_COLUMNS["global"]), dtype=np.int64)
    row[FEAT4_COLUMNS["global"].index("turn")] = turn
    row[FEAT4_COLUMNS["global"].index("is_my_turn")] = is_my_turn
    row[FEAT4_COLUMNS["global"].index("phase_id")] = phase_id
    row[FEAT4_COLUMNS["global"].index("window_type")] = window_type
    row[FEAT4_COLUMNS["global"].index("chain_len")] = chain_len
    row[FEAT4_COLUMNS["global"].index("showdown_site")] = showdown_site
    row[FEAT4_COLUMNS["global"].index("is_chain_window")] = is_chain_window
    return row


def test_decode_strategy_family_probabilities_and_invariants() -> None:
    """验证 6 类解码策略的数学不变量：温度单调性、Top-p 截断、响应窗保守 Pass 与平局微调。"""
    # 概率分布近似 [0.46, 0.42, 0.08, 0.04]，其中动作 0=Play，动作 1=Pass。
    log_pi = np.log(np.array([0.46, 0.42, 0.08, 0.04], dtype=np.float64))
    verbs = (5, VERB_PASS, 9, 15)

    p_greedy = effective_action_probs(log_pi, DecodeStrategy("g", DecodeStrategyKind.LEAF_GREEDY))
    assert p_greedy.tolist() == [1.0, 0.0, 0.0, 0.0]

    p_t1 = effective_action_probs(log_pi, DecodeStrategy("t1", DecodeStrategyKind.SAMPLE_T1, temperature=1.0))
    p_t05 = effective_action_probs(log_pi, DecodeStrategy("t05", DecodeStrategyKind.LOW_TEMP_SAMPLE, temperature=0.50))
    p_t025 = effective_action_probs(
        log_pi, DecodeStrategy("t025", DecodeStrategyKind.LOW_TEMP_SAMPLE, temperature=0.25)
    )
    # 温度越低，分布越尖锐（Top-1 质量严格单调递增，熵严格单调递减）。
    assert p_t1[0] < p_t05[0] < p_t025[0] < 1.0
    assert float(p_t1.sum()) == pytest.approx(1.0)
    assert float(p_t05.sum()) == pytest.approx(1.0)
    assert float(p_t025.sum()) == pytest.approx(1.0)

    # Top-p 核采样截断极低概率尾部并归一化。
    p_nuc = effective_action_probs(
        log_pi, DecodeStrategy("nuc", DecodeStrategyKind.TOP_P_NUCLEUS, temperature=0.50, top_p=0.85)
    )
    assert pytest.approx(1.0) == float(p_nuc.sum())
    assert p_nuc[3] == 0.0 and p_nuc[2] == 0.0
    assert p_nuc[0] > p_nuc[1] > 0.0

    # response_cautious_greedy：仅在 battle/chain 响应窗对 Pass 施加保守偏移，main 阶段严格退化为贪心。
    cautious = DecodeStrategy(
        "cautious",
        DecodeStrategyKind.RESPONSE_CAUTIOUS_GREEDY,
        pass_bonus_logit=0.45,
        response_temperature=0.0,
    )
    p_main = effective_action_probs(log_pi, cautious, phase_tag="main", first_verbs=verbs)
    p_chain = effective_action_probs(log_pi, cautious, phase_tag="chain", first_verbs=verbs)
    p_battle = effective_action_probs(log_pi, cautious, phase_tag="battle", first_verbs=verbs)
    assert int(np.argmax(p_main)) == 0
    assert int(np.argmax(p_chain)) == 1
    assert int(np.argmax(p_battle)) == 1

    # vpub_tiebreak_greedy：Top-1 与 Top-2 相差 4 pp <= 10 pp 时，用公开 trans28 优势翻选更优动作；
    # 若胜率差距拉大超出平局带，则不误改高自信主选。
    t_feat = np.zeros((4, 28), dtype=np.float32)
    t_feat[0, 1] = 0.0  # 动作 0 无即时优势
    t_feat[1, 2] = 0.75  # 动作 1 显著得分净增
    t_feat[1, 17] = 0.50  # 且控场优势
    assert trans28_tiebreak_score(t_feat[1]) > trans28_tiebreak_score(t_feat[0])

    tie_strat = DecodeStrategy(
        "tie",
        DecodeStrategyKind.VPUB_TIEBREAK_GREEDY,
        tie_margin_prob=0.10,
        tie_vpub_weight=0.80,
    )
    p_tie = effective_action_probs(
        log_pi, tie_strat, phase_tag="main", first_verbs=verbs, transition_feat=t_feat, trans_valid=True
    )
    assert int(np.argmax(p_tie)) == 1

    confident_lp = np.log(np.array([0.82, 0.10, 0.05, 0.03], dtype=np.float64))
    p_conf = effective_action_probs(
        confident_lp, tie_strat, phase_tag="main", first_verbs=verbs, transition_feat=t_feat, trans_valid=True
    )
    assert int(np.argmax(p_conf)) == 0

    # 确定性 RNG 复用应保证可重现选招，且不报错。
    idx_a, _ = select_action_index(log_pi, DEFAULT_DECODE_STRATEGIES[1], np.random.default_rng(123))
    idx_b, _ = select_action_index(log_pi, DEFAULT_DECODE_STRATEGIES[1], np.random.default_rng(123))
    assert idx_a == idx_b


def test_phase_classification_offline_attribution_and_elo_helpers() -> None:
    """核验四阶段划分、动作族分裂反转、循环检测、响应窗 Pass 率归因与 R-Elo 换算。"""
    assert classify_frame_phase(_global_row(turn=0, is_my_turn=0, phase_id=0)) == "mulligan"
    assert classify_frame_phase(_global_row(), first_verbs=(VERB_MULLIGAN_SWAP, VERB_PASS)) == "mulligan"
    assert classify_frame_phase(_global_row(window_type=3, is_chain_window=1, chain_len=1)) == "chain"
    assert classify_frame_phase(_global_row(window_type=1, showdown_site=0)) == "battle"
    assert classify_frame_phase(_global_row(window_type=0, showdown_site=-1)) == "main"

    assert winrate_to_elo_delta(0.5) == pytest.approx(0.0, abs=1e-9)
    assert winrate_to_elo_delta(0.645) > winrate_to_elo_delta(0.5833) > 0.0
    assert np.isfinite(winrate_to_elo_delta(1.0)) and np.isfinite(winrate_to_elo_delta(0.0))
    lo, hi = wilson_ci_95(60, 100)
    assert 0.49 < lo < 0.60 < hi < 0.70

    # 构造 4 帧覆盖四阶段：含多目标族分裂反转、交锋响应窗接近 Pass、以及同状态重复动作循环。
    frames = [
        # main 帧 1：Pass 单动作 0.34，但同类 Move(10,1,3) 拆成 3 个目标各 0.22（合计 0.66）-> 触发族分裂反转。
        RecordedDecisionFrame(
            phase_tag="main",
            log_pi=np.log(np.array([0.34, 0.22, 0.22, 0.22], dtype=np.float64)),
            first_verbs=(VERB_PASS, 10, 10, 10),
            action_families=((VERB_PASS, 0, 0), (10, 1, 3), (10, 1, 3), (10, 1, 3)),
            turn=3,
            board_signature="fp_main_1",
            action_wires=("w0", "w1", "w2", "w3"),
        ),
        # main 帧 2 & 3：同回合、同盘面指纹下重复同一主动动作 -> 检测 repeat_loop。
        RecordedDecisionFrame(
            phase_tag="main",
            log_pi=np.log(np.array([0.80, 0.20], dtype=np.float64)),
            first_verbs=(10, VERB_PASS),
            action_families=((10, 1, 2), (VERB_PASS, 0, 0)),
            turn=4,
            board_signature="fp_loop",
            action_wires=("move_a", "pass"),
        ),
        RecordedDecisionFrame(
            phase_tag="main",
            log_pi=np.log(np.array([0.80, 0.20], dtype=np.float64)),
            first_verbs=(10, VERB_PASS),
            action_families=((10, 1, 2), (VERB_PASS, 0, 0)),
            turn=4,
            board_signature="fp_loop",
            action_wires=("move_a", "pass"),
        ),
        # chain 响应帧：激进反应 0.54 vs Pass 0.46 -> leaf_greedy 交牌，response_cautious_greedy 克制 Pass。
        RecordedDecisionFrame(
            phase_tag="chain",
            log_pi=np.log(np.array([0.54, 0.46], dtype=np.float64)),
            first_verbs=(9, VERB_PASS),
            action_families=((9, 1, 7), (VERB_PASS, 0, 0)),
            turn=6,
            board_signature="fp_chain_1",
            action_wires=("flip_hb", "pass"),
        ),
        # battle 响应帧：Play gust 0.52 vs Pass 0.48。
        RecordedDecisionFrame(
            phase_tag="battle",
            log_pi=np.log(np.array([0.52, 0.48], dtype=np.float64)),
            first_verbs=(5, VERB_PASS),
            action_families=((5, 1, 8), (VERB_PASS, 0, 0)),
            turn=6,
            board_signature="fp_battle_1",
            action_wires=("play_gust", "pass"),
        ),
        # mulligan 帧。
        RecordedDecisionFrame(
            phase_tag="mulligan",
            log_pi=np.log(np.array([0.70, 0.30], dtype=np.float64)),
            first_verbs=(VERB_MULLIGAN_SWAP, VERB_PASS),
            action_families=((VERB_MULLIGAN_SWAP, 0, 0), (VERB_PASS, 0, 0)),
            turn=0,
            board_signature="fp_mull",
            action_wires=("swap", "keep"),
        ),
    ]
    report = attribute_strategies_on_frames(frames, DEFAULT_DECODE_STRATEGIES, seed=42)
    assert report["schema_version"] == DECODE_ABLATION_SCHEMA_VERSION
    assert report["num_frames"] == 6

    greedy_att = report["strategies"]["leaf_greedy"]["attribution"]
    cautious_att = report["strategies"]["response_cautious_greedy"]["attribution"]
    sample_att = report["strategies"]["sample_t1.0"]["attribution"]

    # 确定性贪心 0 偏离自身，但检测到 main 循环事件与族分裂反转。
    assert greedy_att["overall"]["greedy_disagreement_rate"] == 0.0
    assert greedy_att["overall"]["repeat_loop_events"] == 1
    assert greedy_att["by_phase"]["main"]["argmax_vs_family_flip_rate"] == pytest.approx(1.0 / 3.0)
    # 交锋/连锁响应窗：leaf_greedy 0% Pass，response_cautious_greedy 100% Pass，sample_t1.0 期望 Pass 约 47%。
    assert greedy_att["response_window_pass_rate"] == 0.0
    assert cautious_att["response_window_pass_rate"] == 1.0
    assert 0.45 < float(sample_att["response_window_expected_pass_rate"]) < 0.49
    # 非法预设名抛错。
    with pytest.raises(ValueError, match="unknown decode strategy"):
        resolve_strategy_presets(["nonexistent_strategy"])


def test_smoke_cpu_real_bridge_and_cli_outputs(tmp_path: Path) -> None:
    """纯 CPU 跑通真实 Feat4EnvPool `--smoke` 闭环、JSON/Markdown 落盘与无 NaN 校验。"""
    args = parse_args(["--smoke", "--strategies", "leaf_greedy,sample_t1.0,response_cautious_greedy"])
    assert args.smoke is True and args.device == "cpu"

    subset = resolve_strategy_presets(["leaf_greedy", "sample_t1.0", "low_temp_0.25", "response_cautious_greedy"])
    report = run_smoke_ablation(strategies=subset, num_pairs=1, seed=20261225)
    assert report["schema_version"] == DECODE_ABLATION_SCHEMA_VERSION
    assert report["device"] == "cpu"
    assert len(report["results"]) == 4
    for row in report["results"]:
        assert row["games_finished"] == 2
        assert row["error_games"] == 0
        assert 0.0 <= row["winrate"] <= 1.0
        assert row["attribution"]["overall"]["frames"] >= 1
    assert report["shared_frame_offline_attribution"] is not None
    assert len(report["diagnostic_findings_zh"]) >= 1

    md = render_decode_ablation_markdown(report)
    assert "解码策略总榜" in md and "四阶段逐帧熵" in md

    out_json = tmp_path / "decode_smoke.json"
    out_md = tmp_path / "decode_smoke.md"
    rc = main(
        [
            "--smoke",
            "--num-pairs",
            "1",
            "--strategies",
            "leaf_greedy,sample_t1.0,top_p_0.85_t0.50,vpub_tiebreak_greedy",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file() and out_md.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == DECODE_ABLATION_SCHEMA_VERSION
    assert len(loaded["results"]) == 4


def test_step_resilient_isolates_single_slot_error_and_finishes_batch() -> None:
    """验证单槽在 step_resilient 报错时安全记入 error_games、回收槽位并无崩盘跑完剩余对局。"""
    import torch

    from tcg_ai.common.assets import CONFIG_DIR
    from tcg_ai.common.feat4 import V4Model, V4ModelConfig
    from tcg_ai.common.training.runtime import locked_asset_path
    from tcg_ai.games.riftbound.evaluation.decode_ablation import _create_pool
    from tcg_ai.games.riftbound.evaluation.endgame_common import ENDGAME_RULES, TOURNAMENT_DECKS_DIR

    lock = json.loads((CONFIG_DIR / "evaluation_lock.json").read_text(encoding="utf-8"))
    pack_path = locked_asset_path(lock, "main_pack")
    real_pool = _create_pool(pack_path, TOURNAMENT_DECKS_DIR, 2, ENDGAME_RULES, enable_transition=True)

    class _InjectOneStepErrorPool:
        """代理真实环境池，仅在首次步进槽 0 时注入单槽异常以检验容错回收。"""

        def __init__(self, inner) -> None:
            self._inner = inner
            self._injected = False
            self.resilient_calls = 0

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def step(self, _actions):
            raise AssertionError("decode_ablation must call step_resilient(), not step()")

        def step_resilient(self, actions):
            self.resilient_calls += 1
            if not self._injected:
                for idx, (slot_id, _wire) in enumerate(actions):
                    if int(slot_id) == 0:
                        self._injected = True
                        other = [item for j, item in enumerate(actions) if j != idx]
                        other_w, other_e = self._inner.step_resilient(other) if other else ([], [])
                        winners: list[int | None] = []
                        errors: list[str | None] = []
                        pos = 0
                        for j in range(len(actions)):
                            if j == idx:
                                winners.append(None)
                                errors.append("invalid captured trigger (injected)")
                            else:
                                winners.append(other_w[pos])
                                errors.append(other_e[pos])
                                pos += 1
                        return winners, errors
            return self._inner.step_resilient(actions)

    torch.manual_seed(20261225)
    num_cards = max(len(real_pool.card_ids) + 4, 1024)
    tiny_cfg = V4ModelConfig(
        d_model=32,
        nhead=4,
        d_ff=64,
        encoder_layers=1,
        decoder_layers=1,
        transition_dim=28,
    )
    model = V4Model(tiny_cfg, torch.randn((num_cards, 8))).eval()
    model.requires_grad_(False)

    proxy_pool = _InjectOneStepErrorPool(real_pool)
    res = evaluate_single_strategy_paired(
        proxy_pool,
        model,
        DEFAULT_DECODE_STRATEGIES[0],
        opponent_mode="tactical",
        num_pairs=2,
        num_envs=2,
        max_steps=160,
        seed=20261225,
        device=torch.device("cpu"),
        use_bf16=False,
    )
    assert proxy_pool.resilient_calls > 0
    assert res["games_scheduled"] == 4
    assert res["error_games"] == 1
    assert res["games_finished"] == 3
    assert res["wins"] + res["losses"] + res["draws"] == 3
