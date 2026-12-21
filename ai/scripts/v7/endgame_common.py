"""高复杂度必胜残局生成管线的共用配置、资产加载、推理封装与无损回放核验"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "ai") not in sys.path:
    sys.path.insert(0, str(ROOT / "ai"))
if str(ROOT / "ai/scripts/v4") not in sys.path:
    sys.path.insert(0, str(ROOT / "ai/scripts/v4"))
if str(ROOT / "ai/scripts/v7") not in sys.path:
    sys.path.insert(0, str(ROOT / "ai/scripts/v7"))

import eval_v4_policy_arena as arena  # noqa: E402
import v7_eval_common as common  # noqa: E402

from tcg_ai.contracts import compute_file_sha256  # noqa: E402
from tcg_ai.embeddings import CardFeatureTable  # noqa: E402
from tcg_ai.v4 import V4Model, adapt_batch  # noqa: E402
from tcg_ai.v4.checkpoint import read_v4_config_from_safetensors  # noqa: E402
from tcg_ai.v4.decoder import beam_search  # noqa: E402
from tcg_ai.v4.diagnostics.chain_frames import split_paths  # noqa: E402
from tcg_ai.v4.inference import evaluate_mcts_wave, transition_inputs  # noqa: E402
from tcg_ai.v4.rules import Feat4Rules  # noqa: E402
from tcg_ai.v4.training.runtime import bridge  # noqa: E402

VERB_NAMES: tuple[str, ...] = (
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

ENDGAME_RULES = Feat4Rules(payment_version=2, suppress_basic_runes=True, fold_equivalent_runes=True)
TOURNAMENT_DECKS_DIR = ROOT / "tcg_database/games/riftbound/decks/tournament"
OOD_DECKS_DIR = ROOT / "tcg_database/games/riftbound/decks/tournament-ood"

# 非平凡/特殊机制动作动词编号，用于纯通用机制复合度标签统计。
VERB_PASS = 1
VERB_END_TURN = 2
VERB_CHOOSE_SET = 23
VERB_CHOOSE_ORDER = 24
VERB_CHOOSE_ALLOCATE = 25


@dataclass(frozen=True)
class EndgameGenConfig:
    """四阶段高复杂度必胜残局生成管线的完整配置

    Attributes:
        lock_path: 冻结资产锁 `v7_stage0_lock.json` 路径。
        weights_path: 强模型 `.inference.safetensors` 路径，None 时使用锁内 `armB_15gpuh`。
        deck_source: 构筑池来源（`tournament` / `ood` / `mixed`）。
        synergy_sidecar: 可选 `TCGSYN01` 协同侧车路径。
        synergy_search: 是否在 MCTS 中启用轨 A 协同续招与根节点组合提议。
        out_dir: 输出资产目录（写入 `manifest.json`、`puzzles.jsonl`、`snapshots.bin`）。
        run_id: 运行标识。
        device: 推理设备（`auto` / `cuda` / `cpu`）。
        seed: 顶层确定性随机种子。
        target_puzzles: 目标留存残局数量。
        max_games: Stage 1 允许推进的最大完整对局数。
        num_envs: 并行环境池槽数。
        perturb_game_ratio: 启用中后盘短步高温扰动的对局比例。
        perturb_temp_min: 短步高温扰动温度下界。
        perturb_temp_max: 短步高温扰动温度上界。
        min_board_entities: Stage 1 场上活体实体（单位+装备+暗置+链上项）最小数量。
        min_total_hand: Stage 1 双方手牌总数下限。
        max_points_to_win: Stage 1 任一方距获胜分差上限。
        late_turn_threshold: 允许按中后盘回合数进入候选窗口的回合门槛。
        min_legal_actions: Stage 1 根节点折叠后合法选项最小数量。
        min_total_resources: Stage 1 双方可用资源总和下限。
        max_roots_per_game: 单局最多截获的母体残局数。
        deck_mutations_per_root: 每个母体生成的合法暗区/牌库顺序变体数。
        worldplan_mutation_ratio: 变体中采用方式 A（WorldPlan 全暗区重采）的比例，其余采用方式 B（纯牌库序重排）。
        max_solve_turns: 必胜解允许跨越的最大回合增量。
        max_solve_plies: 单次续演安全步数上限。
        l1_max_root_actions: L1 批探针单根最多展开的首步数量。
        l1_zero_win_quota: L1 纯网全输但高复杂度候选送入 L2 深搜的配额占比。
        solver_root_sims: L2 根节点精确世界 MCTS 模拟数。
        solver_step_sims: L2 后续进攻步精确世界 MCTS 模拟数。
        defender_sims: L2 主线对抗防守方精确世界 MCTS 模拟数。
        verify_defender_sims: L2 独立高预算强搜索防守验真模拟数。
        verify_branch_points: 独立防守验真时展开反制分支的关键防守节点数上限。
        verify_branch_width: 每个关键防守节点测试的高威胁反制分支数上限。
        quiescence_depth: MCTS 静止搜索延伸深度。
        max_root_trials: L2 单个候选最多尝试求解的根节点高潜力动作数。
        sharpness_extra_checks: 窄门审计时额外用深搜复核的非 L1 胜出首步数上限。
        min_winner_steps: Stage 3 进攻方非强制显式决策步数下限。
        min_defender_decisions: Stage 3 防守方有效非强制决策次数下限。
        max_winning_root_ratio: Stage 3 必胜首步占比上限（窄门反平庸门禁）。
        order_probe_steps: Stage 3 次序敏感度检测的前 K 个进攻方非强制决策步数。
        deck_order_shuffle_trials: Stage 3 未揭示牌库随机重洗探针次数 R。
        deck_order_sensitivity_threshold: 判定 `deck_order_critical` 的敏感度下限。
        only_strict_forced_win: 是否仅保留通过独立强搜索防守验真的 `strict_forced_win`。
        require_deck_order_sensitive: 是否强制要求全部留存残局满足 `deck_order_critical == true`。
        min_deck_order_critical_ratio: 未开启硬过滤时，优先保障的牌库顺序关键题占比下限。
        max_puzzles_per_game: 同一母局最多留存的终选残局数。
        max_puzzles_per_matchup: 同一构筑对阵最多留存的终选残局数。
        mcts_batch_size: L2/Stage 3 并发精确世界 MCTS 批宽。
    """

    lock_path: Path = ROOT / "ai/configs/v7_stage0_lock.json"
    weights_path: Path | None = None
    deck_source: str = "tournament"
    synergy_sidecar: Path | None = None
    synergy_search: bool = False
    out_dir: Path = ROOT / "target/endgame_gen/smoke"
    run_id: str = "smoke"
    device: str = "auto"
    seed: int = 20261219
    target_puzzles: int = 30
    max_games: int = 160
    num_envs: int = 64
    perturb_game_ratio: float = 0.35
    perturb_temp_min: float = 1.4
    perturb_temp_max: float = 1.8
    min_board_entities: int = 6
    min_total_hand: int = 5
    max_points_to_win: int = 3
    late_turn_threshold: int = 9
    min_legal_actions: int = 4
    min_total_resources: int = 4
    max_roots_per_game: int = 3
    deck_mutations_per_root: int = 4
    worldplan_mutation_ratio: float = 0.25
    max_solve_turns: int = 3
    max_solve_plies: int = 96
    l1_max_root_actions: int = 10
    l1_zero_win_quota: float = 0.25
    solver_root_sims: int = 96
    solver_step_sims: int = 40
    defender_sims: int = 40
    verify_defender_sims: int = 64
    verify_branch_points: int = 2
    verify_branch_width: int = 2
    quiescence_depth: int = 2
    max_root_trials: int = 2
    sharpness_extra_checks: int = 2
    min_winner_steps: int = 4
    min_defender_decisions: int = 1
    max_winning_root_ratio: float = 0.30
    order_probe_steps: int = 4
    deck_order_shuffle_trials: int = 8
    deck_order_sensitivity_threshold: float = 0.25
    only_strict_forced_win: bool = True
    require_deck_order_sensitive: bool = False
    min_deck_order_critical_ratio: float = 0.30
    max_puzzles_per_game: int = 2
    max_puzzles_per_matchup: int = 6
    mcts_batch_size: int = 16


@dataclass
class CandidateRoot:
    """Stage 1 截获或变异产出的候选残局快照

    Attributes:
        candidate_id: 候选唯一编号。
        source_type: 来源分类（`selfplay` / `perturbed` / `deck_mutated`）。
        mutation_mode: 变异模式（`none` / `deck_order` / `worldplan`）。
        source_game_id: 来源对局标识。
        snapshot_bytes: 可无损加载的 `TCGENDG\\0` 二进制快照。
        metrics: Rust 侧导出的通用场面复杂度指标字典。
        v_pub: 强模型公开胜率估计（[0, 1]）。
        policy_entropy: 强模型根节点策略熵。
        harvest_priority: 综合策略张力与复杂度的入队优先级分数。
    """

    candidate_id: str
    source_type: str
    mutation_mode: str
    source_game_id: str
    snapshot_bytes: bytes
    metrics: dict[str, Any]
    v_pub: float
    policy_entropy: float
    harvest_priority: float


@dataclass
class PvStep:
    """必胜主变线中的单个决策记录

    Attributes:
        step: 从 0 开始的主线步序号。
        seat: 行动席位（0 或 1）。
        turn: 执行该步时的回合数。
        forced: 是否为单合法动作强制步。
        legal_count: 该帧折叠后合法动作总数。
        phase_tag: 通用窗口标签（`main` / `chain` / `battle` / `choice` / `trigger`）。
        wire: 规范 feat4 动作线协议序列。
        desc: 可读动作摘要。
        scores_after: 执行后双方分数 `[s0, s1]`。
        deck_actions_delta: 本步触发的牌库事件增量。
    """

    step: int
    seat: int
    turn: int
    forced: bool
    legal_count: int
    phase_tag: str
    wire: list[list[int]]
    desc: str
    scores_after: list[int]
    deck_actions_delta: int


@dataclass
class VerifiedPuzzle:
    """通过四维硬门禁的标准化必胜残局记录

    Attributes:
        puzzle_id: 残局编号。
        source_type: 来源类型（`selfplay` / `perturbed` / `deck_mutated`）。
        mutation_mode: 变异模式（`none` / `deck_order` / `worldplan`）。
        source_game_id: 母局标识。
        decks: 双方构筑 ID `[deck0, deck1]`。
        winner_seat: 必胜行动方席位。
        turn: 根节点回合数。
        scores: 根节点双方分数 `[s0, s1]`。
        win_target: 获胜目标分数。
        phase_tag: 根节点窗口标签。
        verification_tier: 验真等级（`strict_forced_win` / `policy_only_win`）。
        public_board_fingerprint: 公开局面规范指纹。
        deck_orders_sha256: 双方牌库精确顺序摘要。
        snapshot_bytes: 紧凑二进制快照字节。
        metrics: 四维量化指标与机制复合度字典。
        board_summary: 可读公开/特权盘面摘要字典。
        pv: 经对抗验真的完整必胜主线。
    """

    puzzle_id: str
    source_type: str
    mutation_mode: str
    source_game_id: str
    decks: list[str]
    winner_seat: int
    turn: int
    scores: list[int]
    win_target: int
    phase_tag: str
    verification_tier: str
    public_board_fingerprint: str
    deck_orders_sha256: str
    snapshot_bytes: bytes
    metrics: dict[str, Any]
    board_summary: dict[str, Any]
    pv: list[PvStep] = field(default_factory=list)


@dataclass
class LoadedEndgameAssets:
    """已校验并就绪的强模型、卡包、构筑目录与环境池工厂

    Attributes:
        ext: 原生 `_tcg_ai_bridge` 扩展模块。
        device: 推理设备。
        use_bf16: 是否启用 CUDA BF16 自动混合精度。
        model: 处于 eval 模式的强模型 `V4Model`。
        card_table: 对齐后的卡牌嵌入与结构特征表。
        pack_path: 规则包路径。
        pack_sha256: 规则包 SHA-256。
        weights_path: 强模型权重路径。
        weights_sha256: 强模型权重 SHA-256。
        feature_set: 模型元数据中的特征集列表。
        decks_dir: 展平后的构筑目录路径（可直接传给 `Feat4EnvPool`）。
        deck_ids: 按目录索引对齐的构筑 ID 列表。
        synergy_sidecar: 可选的 `TCGSYN01` 协同侧车路径。
        synergy_sidecar_sha256: 协同侧车 SHA-256（未启用时为 None）。
        enable_transition: 是否需要启用 `trans28.v1` 过渡摘要。
        enable_world_synergy: 模型编码器是否需要 `feat4.1` 动态协同输入。
        use_deck_summary: 模型编码器是否需要构筑台账输入。
        _temp_dir: 若使用了临时展平构筑目录，持有其句柄确保生命周期覆盖全流程。
    """

    ext: Any
    device: torch.device
    use_bf16: bool
    model: V4Model
    card_table: CardFeatureTable
    pack_path: Path
    pack_sha256: str
    weights_path: Path
    weights_sha256: str
    feature_set: list[str]
    decks_dir: Path
    deck_ids: list[str]
    synergy_sidecar: Path | None
    synergy_sidecar_sha256: str | None
    enable_transition: bool
    enable_world_synergy: bool
    use_deck_summary: bool
    _temp_dir: tempfile.TemporaryDirectory[str] | None = None

    def make_pool(
        self,
        num_envs: int,
        *,
        enable_privileged: bool = True,
        known_to_viewer: bool = True,
        enable_transition: bool | None = None,
    ) -> Any:
        """按当前已校验资产与规则配置构造新的 `Feat4EnvPool`

        Args:
            num_envs: 槽位数量。
            enable_privileged: 是否开启特权观察与精确世界搜索权限。
            known_to_viewer: 是否开启公开牌表可见性。
            enable_transition: 覆盖过渡摘要开关，None 时按模型配置自动决定。

        Returns:
            已完成规则校验的 `Feat4EnvPool` 实例。
        """
        use_trans = self.enable_transition if enable_transition is None else enable_transition
        kwargs: dict[str, Any] = {
            "known_to_viewer": known_to_viewer,
            "enable_privileged": enable_privileged,
            "use_deck_summary": self.use_deck_summary,
            **ENDGAME_RULES.pool_kwargs(),
        }
        if use_trans:
            kwargs["enable_transition"] = True
        if self.enable_world_synergy:
            if self.synergy_sidecar is None:
                raise ValueError("feat4.1 模型需要有效的 TCGSYN01 协同侧车路径")
            kwargs["enable_synergy"] = True
            kwargs["synergy_sidecar"] = str(self.synergy_sidecar)
        pool = self.ext.Feat4EnvPool(str(self.pack_path), str(self.decks_dir), num_envs, **kwargs)
        ENDGAME_RULES.check_pool(pool)
        return pool

    def close(self) -> None:
        """释放临时构筑目录资源"""
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


def _collect_decks_flat(deck_source: str) -> tuple[Path, list[str], tempfile.TemporaryDirectory[str] | None]:
    if deck_source == "tournament":
        paths = sorted(TOURNAMENT_DECKS_DIR.glob("*.json"))
        ids = [json.loads(p.read_text(encoding="utf-8"))["deck_id"] for p in paths]
        return TOURNAMENT_DECKS_DIR, ids, None

    sources: list[Path] = []
    if deck_source in ("mixed", "tournament"):
        sources.extend(sorted(TOURNAMENT_DECKS_DIR.glob("*.json")))
    if deck_source in ("mixed", "ood"):
        sources.extend(sorted(OOD_DECKS_DIR.rglob("*.json"), key=lambda p: p.relative_to(OOD_DECKS_DIR).as_posix()))
    if not sources:
        raise ValueError(f"未找到构筑文件：deck_source={deck_source!r}")

    tmp = tempfile.TemporaryDirectory(prefix=f"endgame-decks-{deck_source}-")
    tmp_path = Path(tmp.name)
    ids: list[str] = []
    seen: set[str] = set()
    for idx, src in enumerate(sources):
        payload = json.loads(src.read_text(encoding="utf-8"))
        deck_id = str(payload["deck_id"])
        if deck_id in seen:
            raise ValueError(f"构筑目录存在重复 deck_id：{deck_id}")
        seen.add(deck_id)
        ids.append(deck_id)
        (tmp_path / f"{idx:04d}.json").write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
    return tmp_path, ids, tmp


def load_endgame_assets(cfg: EndgameGenConfig) -> LoadedEndgameAssets:
    """按资产锁与命令行覆盖项加载并校验规则包、卡表嵌入、强模型与可选协同侧车

    Args:
        cfg: 残局生成配置。

    Returns:
        就绪的 `LoadedEndgameAssets` 对象。

    Raises:
        ValueError: 构筑源未知、卡包/嵌入/权重哈希或 `feature_set` 不匹配。
        FileNotFoundError: 所需资产文件缺失。
    """
    if cfg.deck_source not in ("tournament", "ood", "mixed"):
        raise ValueError(f"不支持的 deck_source={cfg.deck_source!r}，可选 tournament / ood / mixed")

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("RAYON_NUM_THREADS", str(min(12, max(4, (os.cpu_count() or 8) - 2))))
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda"

    lock = json.loads(cfg.lock_path.read_text(encoding="utf-8"))
    use_ood_pack = cfg.deck_source in ("ood", "mixed")
    pack_key = "ood_pack" if use_ood_pack else "main_pack"
    pack_path = common._asset(lock, pack_key)
    emb_path = common._asset(lock, "embeddings")
    emb_meta_path = common._asset(lock, "embeddings_meta")
    assert pack_path is not None and emb_path is not None and emb_meta_path is not None

    if cfg.weights_path is not None:
        weights_path = cfg.weights_path.resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f"强模型权重不存在：{weights_path}")
    else:
        default_w = common._asset(lock, "armB_15gpuh")
        assert default_w is not None
        weights_path = default_w

    model_cfg = read_v4_config_from_safetensors(weights_path)
    enable_transition = bool(model_cfg.transition_dim > 0)
    enable_world_synergy = bool(model_cfg.num_syn_bits > 0)
    use_deck_summary = bool(model_cfg.use_deck_summary)

    synergy_sidecar: Path | None = None
    synergy_sha: str | None = None
    if cfg.synergy_sidecar is not None or cfg.synergy_search or enable_world_synergy:
        try:
            synergy_sidecar = arena.resolve_synergy_sidecar(pack_path, cfg.synergy_sidecar)
            synergy_sha = compute_file_sha256(synergy_sidecar)
        except (FileNotFoundError, ValueError):
            if cfg.synergy_sidecar is not None or enable_world_synergy:
                raise
            synergy_sidecar = None

    ext = bridge(training=True)
    decks_dir, expected_deck_ids, tmp_dir = _collect_decks_flat(cfg.deck_source)
    probe_pool = ext.Feat4EnvPool(
        str(pack_path),
        str(decks_dir),
        1,
        known_to_viewer=True,
        enable_privileged=True,
        **ENDGAME_RULES.pool_kwargs(),
    )
    if list(probe_pool.deck_ids) != expected_deck_ids:
        if tmp_dir is not None:
            tmp_dir.cleanup()
        raise ValueError("环境池加载的构筑顺序与目录清单不一致")

    files = {
        pack_key: pack_path,
        "embeddings": emb_path,
        "embeddings_meta": emb_meta_path,
        "strong": weights_path,
    }
    record: dict[str, Any] = {
        "card_ids_sha256": lock["card_ids_sha256"],
        "card_table_sha256": lock[pack_key]["card_table_sha256"],
        "cards": lock["card_count"],
    }
    table = common._table(probe_pool, files, record)
    with safe_open(str(weights_path), framework="pt") as reader:
        meta = reader.metadata() or {}
    feature_set = json.loads(meta.get("feature_set", '["feat4"]'))
    model = common._controller(
        "strong",
        probe_pool,
        files,
        table,
        device,
        record,
        cross_pack=use_ood_pack,
    )

    return LoadedEndgameAssets(
        ext=ext,
        device=device,
        use_bf16=use_bf16,
        model=model,
        card_table=table,
        pack_path=pack_path,
        pack_sha256=compute_file_sha256(pack_path),
        weights_path=weights_path,
        weights_sha256=compute_file_sha256(weights_path),
        feature_set=feature_set,
        decks_dir=decks_dir,
        deck_ids=expected_deck_ids,
        synergy_sidecar=synergy_sidecar,
        synergy_sidecar_sha256=synergy_sha,
        enable_transition=enable_transition,
        enable_world_synergy=enable_world_synergy,
        use_deck_summary=use_deck_summary,
        _temp_dir=tmp_dir,
    )


def wire_key(wire: Sequence[Sequence[int]]) -> tuple[tuple[int, int, int, int], ...]:
    """将可变的动作线协议列表转换为可哈希的不可变元组键

    Args:
        wire: 规范 feat4 符号列表。

    Returns:
        由四元组组成的不可变键。
    """
    return tuple((int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in wire)


def describe_wire_action(obs: dict[str, Any], wire: Sequence[Sequence[int]], card_ids: Sequence[str]) -> str:
    """将单条规范动作线协议渲染为包含动词、卡牌名与目标指针的可读文本

    Args:
        obs: 单帧公开观察字典（来自 `pool.observe_for_slots([slot])`）。
        wire: 完整动作路径（末尾包含 STOP）。
        card_ids: 与卡包索引严格对齐的卡牌 ID 列表。

    Returns:
        简洁的可读动作字符串。
    """
    parts: list[str] = []
    token_header = obs["token_header"]
    rows = [list(r) for r in wire]
    body = rows[:-1] if rows and rows[-1][0] == 0 and rows[-1][1] == 0 else rows
    for kind, value, _, _ in body:
        if kind == 0:
            parts.append(VERB_NAMES[value] if 0 <= value < len(VERB_NAMES) else f"Verb({value})")
        elif kind == 1:
            raw_def = int(token_header[value, 4]) if 0 <= value < len(token_header) else -1
            if 0 <= raw_def < len(card_ids):
                slug = card_ids[raw_def].removeprefix("riftbound:")
                parts.append(f"{slug}(#{value})")
            else:
                parts.append(f"#{value}")
        else:
            parts.append(str(value))
    return " ".join(parts) if parts else "Stop"


@dataclass
class PolicySlotEval:
    """单槽纯策略前向评估结果

    Attributes:
        slot: 槽位号。
        chosen_wire: 按指定解码策略选出的动作路径。
        greedy_wire: 严格贪心动作路径。
        v_pub: 公开胜率估计（[0, 1]）。
        entropy: 合法动作分布香农熵（nats）。
        is_forced: 是否单合法动作强制步。
        legal_wires: 完整枚举出的所有合法动作路径（若发生 Beam 截断则仅包含选中路径）。
        probs: 与 `legal_wires` 对齐的动作概率列表。
        greedy_idx: 贪心动作在 `legal_wires` 中的下标。
    """

    slot: int
    chosen_wire: list[list[int]]
    greedy_wire: list[list[int]]
    v_pub: float
    entropy: float
    is_forced: bool
    legal_wires: list[list[list[int]]]
    probs: list[float]
    greedy_idx: int
    legal_count: int = 0


@torch.inference_mode()
def evaluate_policy_batch(
    pool: Any,
    model: V4Model,
    slots: Sequence[int],
    *,
    device: torch.device,
    use_bf16: bool,
    greedy: bool = True,
    temperatures: Sequence[float] | None = None,
    rng: np.random.Generator | None = None,
    limit: int = 4096,
    beam_width: int = 32,
    return_all_legal: bool = True,
    need_entropy: bool = True,
) -> tuple[dict[int, PolicySlotEval], set[int]]:
    """对一组活动槽位执行单次批量纯网评估，返回动作、公开胜率与策略熵

    Args:
        pool: 持有活动局面的 `Feat4EnvPool`。
        model: 处于 eval 模式的强模型 `V4Model`。
        slots: 待评估的活动槽位号序列。
        device: 推理设备。
        use_bf16: 是否在 CUDA 上启用 BF16 混合精度。
        greedy: 是否使用贪心解码（`trans28.v1` 自动使用 `leaf_greedy`，其余使用 `step_greedy`）。
        temperatures: 可选的逐槽采样温度，仅在 `greedy=False` 时生效。
        rng: 可选的 NumPy 随机数生成器，用于非贪心温度采样。
        limit: 单帧完整动作枚举上限。
        beam_width: 枚举截断时的 Beam 宽度。
        return_all_legal: 是否返回全部合法动作线协议及概率列表（续演步可关闭以省去百万次列表转换）。
        need_entropy: 是否计算香农熵（纯贪心续演时可关闭）。

    Returns:
        `(按槽号索引的 PolicySlotEval 字典, 出错槽号集合)`。
    """
    results: dict[int, PolicySlotEval] = {}
    errored: set[int] = set()
    if not slots:
        return results, errored

    temp_by_slot: dict[int, float] = {}
    if temperatures is not None:
        for s, t in zip(slots, temperatures, strict=True):
            temp_by_slot[int(s)] = float(t)

    obs_kwargs: dict[str, Any] = {}
    if not model.config.transition_dim:
        obs_kwargs["compute_transition"] = False
    if not model.config.num_syn_bits and bool(getattr(pool, "enable_synergy", False)):
        obs_kwargs["compute_synergy"] = False

    batch = pool.observe_and_legal_batch(list(slots), limit=limit, **obs_kwargs)
    for err_slot, _msg in batch["errors"]:
        errored.add(int(err_slot))
    for f_slot, f_path in zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True):
        s_id = int(f_slot)
        wire = [list(r) for r in f_path]
        results[s_id] = PolicySlotEval(
            slot=s_id,
            chosen_wire=wire,
            greedy_wire=wire,
            v_pub=0.5,
            entropy=0.0,
            is_forced=True,
            legal_wires=[wire],
            probs=[1.0],
            greedy_idx=0,
            legal_count=1,
        )

    m_slots = [int(s) for s in batch["model_slots"].tolist()]
    if not m_slots:
        return results, errored

    world_batch = adapt_batch(batch["observation"], device=device, config=model.config)
    exhaustive = batch["exhaustive"].tolist()
    frame_offs = batch["frame_offsets"]
    transition = transition_inputs(model, batch)
    seqs = batch["sequences"]
    masks = batch["masks"]
    log_pi_all: np.ndarray | None = None
    log_p_t_all: np.ndarray | None = None

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        encoded = model.encode(world_batch)
        v_pubs = encoded.v_pub_logit.float().sigmoid().cpu().numpy().tolist()
        if int(frame_offs[-1]) > 0:
            if transition:
                scored = model.decoder.score_sequences(encoded, seqs, frame_offs, masks, **transition)
                log_pi_all = scored.log_pi.float().cpu().numpy()
            else:
                lp_t, step_t = model.decoder.score_log_probs(encoded, seqs, frame_offs, masks, return_step_logp=True)
                log_pi_all = lp_t.float().cpu().numpy()
                log_p_t_all = step_t.float().cpu().numpy()

    path_syms = seqs["symbols"]
    path_offs = seqs["offsets"]
    sample_rng = rng if rng is not None else np.random.default_rng(0)

    for frame_idx, slot in enumerate(m_slots):
        v_pub = float(v_pubs[frame_idx])
        if not exhaustive[frame_idx]:
            single = encoded.select(torch.tensor([frame_idx], device=device))
            candidates = beam_search(
                model.decoder,
                single,
                lambda prefixes, s=slot: pool.prefix_masks([(s, p) for p in prefixes]),
                beam_width,
            )
            if not candidates:
                errored.add(slot)
                continue
            beam_wires = [[list(r) for r in p] for p, _ in candidates]
            beam_lps = np.asarray([sc for _, sc in candidates], dtype=np.float64)
            shifted = beam_lps - beam_lps.max()
            probs_arr = np.exp(shifted)
            probs_arr /= probs_arr.sum()
            entropy = float(-np.sum(probs_arr * np.log(np.clip(probs_arr, 1e-12, 1.0))))
            g_idx = int(np.argmax(beam_lps))
            temp = temp_by_slot.get(slot, 0.0)
            if greedy or temp <= 1e-6:
                c_idx = g_idx
            else:
                scaled = (beam_lps - beam_lps.max()) / temp
                p_samp = np.exp(scaled)
                p_samp /= p_samp.sum()
                c_idx = int(sample_rng.choice(len(beam_wires), p=p_samp))
            results[slot] = PolicySlotEval(
                slot=slot,
                chosen_wire=beam_wires[c_idx],
                greedy_wire=beam_wires[g_idx],
                v_pub=v_pub,
                entropy=entropy,
                is_forced=False,
                legal_wires=beam_wires,
                probs=[float(x) for x in probs_arr.tolist()],
                greedy_idx=g_idx,
                legal_count=len(beam_wires),
            )
            continue

        start = int(frame_offs[frame_idx])
        end = int(frame_offs[frame_idx + 1])
        if end <= start or log_pi_all is None:
            errored.add(slot)
            continue
        frame_lps = log_pi_all[start:end].astype(np.float64, copy=False)
        temp = temp_by_slot.get(slot, 0.0)
        use_greedy_now = greedy or temp <= 1e-6

        if transition or log_p_t_all is None:
            g_local = int(np.argmax(frame_lps))
        else:
            g_local = arena._pick_step_greedy(path_syms, path_offs, log_p_t_all, start, end)

        if need_entropy or return_all_legal:
            shifted = frame_lps - frame_lps.max()
            probs_arr = np.exp(shifted)
            probs_arr /= probs_arr.sum()
            entropy = float(-np.sum(probs_arr * np.log(np.clip(probs_arr, 1e-12, 1.0))))
        else:
            probs_arr = None
            entropy = 0.0

        if use_greedy_now:
            c_local = g_local
        else:
            scaled = (frame_lps - frame_lps.max()) / temp
            p_samp = np.exp(scaled)
            p_samp /= p_samp.sum()
            c_local = int(sample_rng.choice(end - start, p=p_samp))

        if return_all_legal:
            legal_wires = [
                path_syms[int(path_offs[p_idx]) : int(path_offs[p_idx + 1])].tolist() for p_idx in range(start, end)
            ]
            chosen_wire = legal_wires[c_local]
            greedy_wire = legal_wires[g_local]
            probs_list = [float(x) for x in probs_arr.tolist()] if probs_arr is not None else []
        else:
            g_idx_abs = start + g_local
            c_idx_abs = start + c_local
            greedy_wire = path_syms[int(path_offs[g_idx_abs]) : int(path_offs[g_idx_abs + 1])].tolist()
            chosen_wire = (
                greedy_wire
                if c_local == g_local
                else path_syms[int(path_offs[c_idx_abs]) : int(path_offs[c_idx_abs + 1])].tolist()
            )
            legal_wires = []
            probs_list = []

        results[slot] = PolicySlotEval(
            slot=slot,
            chosen_wire=chosen_wire,
            greedy_wire=greedy_wire,
            v_pub=v_pub,
            entropy=entropy,
            is_forced=False,
            legal_wires=legal_wires,
            probs=probs_list,
            greedy_idx=g_local,
            legal_count=end - start,
        )

    return results, errored


def build_exact_search_options(
    *,
    sims: int,
    quiescence_depth: int,
    synergy_search: bool,
    is_root: bool = False,
    deadline_ms: int = 120000,
) -> dict[str, Any]:
    """构造单固定世界精确对抗 MCTS 的预算字典

    Args:
        sims: 单世界模拟次数。
        quiescence_depth: 静止延伸深度。
        synergy_search: 是否启用轨 A 协同续招与根节点组合提议。
        is_root: 是否为根节点求解（开启更宽的首访覆盖）。
        deadline_ms: 防挂超时毫秒上限。

    Returns:
        可直接传入 `Feat4MctsBatchSearch` 的 options 字典。
    """
    first_budget = min(16 if is_root else 10, max(2, sims // 3))
    fast_pass = 6 if sims >= 32 else 0
    effective_qd = max(0, int(quiescence_depth)) if is_root else min(1, max(0, int(quiescence_depth)))
    return {
        "sims_per_world": max(2, int(sims)),
        "max_depth": 64,
        "quiescence_depth": effective_qd,
        "deadline_ms": int(deadline_ms),
        "exploration": "first_visit",
        "first_budget": first_budget,
        "unified_fold": True,
        "skip_forced": True,
        "local_parameters": True,
        "pass_extension": False,
        "protect_responses": True,
        "parallel_worlds": False,
        "fast_pass": fast_pass,
        "stage_quota": 0,
        "split_visits": False,
        "synergy_continuation": bool(synergy_search),
        "synergy_quota": 4 if synergy_search else 0,
        "synergy_dfs_proposal": bool(synergy_search and is_root),
    }


@torch.inference_mode()
def run_exact_mcts_batch(
    assets: LoadedEndgameAssets,
    pool: Any,
    slots: Sequence[int],
    opts: dict[str, Any],
    *,
    seed: int,
    use_synergy_sidecar: bool = False,
) -> tuple[Any, dict[int, dict[str, Any]]]:
    """在锁定的精确物理世界上并行执行一批槽位的对抗 MCTS 搜索

    Args:
        assets: 已加载的模型与桥接资产。
        pool: 处于活动 post-mulligan 状态且开启特权的 `Feat4EnvPool`。
        slots: 待搜索的槽位号序列。
        opts: `V4SearchBudget` 字典。
        seed: 确定性搜索种子。
        use_synergy_sidecar: 是否挂载 `TCGSYN01` 协同侧车。

    Returns:
        `(Feat4MctsBatchSearch 实例, 按槽号索引的 finish 结果字典)`。
    """
    kwargs: dict[str, Any] = {
        "num_worlds": 1,
        "seed": int(seed) & 0xFFFFFFFFFFFFFFFF,
        "options": opts,
        "exact_world": True,
        "enable_transition": assets.enable_transition,
    }
    if use_synergy_sidecar and assets.synergy_sidecar is not None:
        kwargs["synergy_sidecar"] = str(assets.synergy_sidecar)

    search = assets.ext.Feat4MctsBatchSearch(pool, list(slots), **kwargs)
    with torch.amp.autocast(device_type=assets.device.type, dtype=torch.bfloat16, enabled=assets.use_bf16):
        while not search.is_done():
            wave = search.observe_leaves()
            rows = wave["rows"]
            if not rows and search.is_done():
                break
            replies = evaluate_mcts_wave(
                assets.model,
                search,
                wave,
                columns=assets.ext.FEAT4_COLUMNS,
                stable_beam=True,
            )
            search.apply_leaf_evaluations(replies)
    finished = search.finish()
    by_slot = {int(item["slot"]): item for item in finished}
    return search, by_slot


def extract_tree_proven_winners(
    tree_nodes: Sequence[tuple[int, int, int, list[Any], list[tuple[int, int, int, int]], bool]],
    winner_seat: int,
) -> list[list[list[int]]]:
    """从单世界 MCTS `diagnostic_tree()` 探索树中提取已触达己方终局胜的根节点动作

    对已探索子树做保守极小极大分析：己方节点存在任一必胜边则标记为可胜；对手节点需所有已展开边均通向必胜
    （且至少展开 1 条边）或单强制边通向必胜。若无严格极小极大证明，退回包含终局胜叶的根节点动作供后续对抗验真。

    Args:
        tree_nodes: 单槽 `diagnostic_tree()` 节点列表。
        winner_seat: 进攻方席位。

    Returns:
        按优先级排序的候选根节点动作线协议列表。
    """
    nodes_by_id: dict[int, tuple[int, list[Any], list[tuple[int, int, int, int]], bool]] = {}
    for world_idx, node_id, actor, actions, used, auto in tree_nodes:
        if world_idx == 0:
            nodes_by_id[int(node_id)] = (int(actor), actions, used, bool(auto))
    if 0 not in nodes_by_id:
        return []

    win_code = -1 - winner_seat
    reach_cache: dict[int, bool] = {}

    def can_reach_win(nid: int, visiting: set[int]) -> bool:
        if nid in reach_cache:
            return reach_cache[nid]
        if nid in visiting or nid not in nodes_by_id:
            return False
        visiting.add(nid)
        _, _, used, _ = nodes_by_id[nid]
        hit = any(child == win_code or (child >= 0 and can_reach_win(child, visiting)) for _, child, _, _ in used)
        visiting.remove(nid)
        reach_cache[nid] = hit
        return hit

    root_actor, root_actions, root_used, _ = nodes_by_id[0]
    if root_actor != winner_seat:
        return []

    scored: list[tuple[int, int, list[list[int]]]] = []
    for edge_idx, child, _, visits in root_used:
        if child == win_code:
            scored.append((2, int(visits), [list(r) for r in root_actions[edge_idx]]))
        elif child >= 0 and can_reach_win(child, set()):
            scored.append((1, int(visits), [list(r) for r in root_actions[edge_idx]]))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored]


def write_endgame_dataset(
    out_dir: Path,
    manifest: dict[str, Any],
    puzzles: Sequence[VerifiedPuzzle],
) -> tuple[Path, Path, Path]:
    """将标准化残局数据集原子落盘为 `snapshots.bin`、`puzzles.jsonl` 与 `manifest.json`

    Args:
        out_dir: 目标输出目录。
        manifest: 运行元信息与漏斗统计字典。
        puzzles: 通过门禁的残局列表。

    Returns:
        `(manifest_path, puzzles_path, snapshots_path)` 三元组。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshots_path = out_dir / "snapshots.bin"
    puzzles_path = out_dir / "puzzles.jsonl"
    manifest_path = out_dir / "manifest.json"

    offset = 0
    lines: list[str] = []
    with snapshots_path.open("wb") as snap_stream:
        for puzzle in puzzles:
            blob = puzzle.snapshot_bytes
            snap_stream.write(blob)
            row = {
                "puzzle_id": puzzle.puzzle_id,
                "source_type": puzzle.source_type,
                "mutation_mode": puzzle.mutation_mode,
                "source_game_id": puzzle.source_game_id,
                "decks": puzzle.decks,
                "winner_seat": puzzle.winner_seat,
                "turn": puzzle.turn,
                "scores": puzzle.scores,
                "win_target": puzzle.win_target,
                "phase_tag": puzzle.phase_tag,
                "verification_tier": puzzle.verification_tier,
                "public_board_fingerprint": puzzle.public_board_fingerprint,
                "deck_orders_sha256": puzzle.deck_orders_sha256,
                "snapshot_path": "snapshots.bin",
                "snapshot_offset": offset,
                "snapshot_length": len(blob),
                "snapshot_sha256": hashlib.sha256(blob).hexdigest(),
                "metrics": puzzle.metrics,
                "board_summary": puzzle.board_summary,
                "pv": [asdict(step) for step in puzzle.pv],
            }
            lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False))
            offset += len(blob)

    puzzles_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    manifest["snapshots_sha256"] = compute_file_sha256(snapshots_path)
    manifest["puzzles_sha256"] = compute_file_sha256(puzzles_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path, puzzles_path, snapshots_path


def verify_endgame_dataset_replay(
    out_dir: Path,
    pool_factory: Callable[[int], Any],
    *,
    max_solve_turns: int | None = None,
) -> dict[str, Any]:
    """在全新 `Feat4EnvPool` 上对落盘残局执行 100% 无损回放自检

    逐条读取 `puzzles.jsonl` 与 `snapshots.bin`，执行 `load_snapshot_exact` 并逐步回放 `pv`，
    断言每步合法、无错误、最终胜者严格等于 `winner_seat` 且未超时。

    Args:
        out_dir: 残局输出目录。
        pool_factory: 接收槽数并返回新 `Feat4EnvPool` 的工厂函数。
        max_solve_turns: 可选的最大回合跨度断言上限。

    Returns:
        包含 `total`、`passed`、`failed`、`pass_rate` 与 `failures` 明细的核验字典。
    """
    puzzles_path = out_dir / "puzzles.jsonl"
    snapshots_path = out_dir / "snapshots.bin"
    if not puzzles_path.is_file() or not snapshots_path.is_file():
        raise FileNotFoundError(f"残局数据集缺失：{out_dir}")

    raw_lines = [line for line in puzzles_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pool = pool_factory(1)
    failures: list[dict[str, Any]] = []
    passed = 0

    with snapshots_path.open("rb") as snap_stream:
        for line in raw_lines:
            record = json.loads(line)
            pid = str(record["puzzle_id"])
            snap_stream.seek(int(record["snapshot_offset"]))
            blob = snap_stream.read(int(record["snapshot_length"]))
            if hashlib.sha256(blob).hexdigest() != record["snapshot_sha256"]:
                failures.append({"puzzle_id": pid, "error": "snapshot_sha256 mismatch"})
                continue
            try:
                pool.load_snapshot_exact(0, blob)
                root_meta = pool.endgame_metrics_for_slots([0])[0]
                if root_meta["deck_orders_sha256"] != record["deck_orders_sha256"]:
                    raise RuntimeError("deck_orders_sha256 mismatch after exact load")
                if int(root_meta["actor"]) != int(record["winner_seat"]):
                    raise RuntimeError("root actor disagrees with winner_seat")

                final_winner: int | None = None
                last_turn = int(root_meta["turn"])
                for idx, pv_step in enumerate(record["pv"]):
                    cur_meta = pool.endgame_metrics_for_slots([0])[0]
                    last_turn = int(cur_meta["turn"])
                    if int(cur_meta["actor"]) != int(pv_step["seat"]):
                        raise RuntimeError(f"PV step {idx}: actor {cur_meta['actor']} != expected {pv_step['seat']}")
                    seqs = pool.legal_sequences(0, 4096)
                    legal_set = {wire_key(p.tolist()) for p in split_paths(seqs)}
                    wire = pv_step["wire"]
                    if seqs["exhaustive"] and wire_key(wire) not in legal_set:
                        raise RuntimeError(f"PV step {idx}: wire action not in legal set")
                    winners, errors = pool.step_resilient([(0, wire)])
                    if errors[0] is not None:
                        raise RuntimeError(f"PV step {idx}: engine error {errors[0]}")
                    if winners[0] is not None:
                        final_winner = int(winners[0])
                        if idx + 1 != len(record["pv"]):
                            raise RuntimeError(f"PV step {idx}: terminated earlier than recorded length")
                        break

                if final_winner != int(record["winner_seat"]):
                    raise RuntimeError(f"final winner {final_winner} != expected winner_seat {record['winner_seat']}")
                if max_solve_turns is not None and last_turn > int(record["turn"]) + int(max_solve_turns):
                    raise RuntimeError(
                        f"final turn {last_turn} exceeded start_turn {record['turn']} + {max_solve_turns}"
                    )
                passed += 1
            except Exception as exc:  # noqa: BLE001
                failures.append({"puzzle_id": pid, "error": str(exc)})

    total = len(raw_lines)
    return {
        "total": total,
        "passed": passed,
        "failed": len(failures),
        "pass_rate": 1.0 if total == 0 else passed / total,
        "failures": failures,
    }


def compute_complexity_score(metrics: dict[str, Any]) -> float:
    """计算通用四维综合复杂度得分，用于候选排序与精选展示

    Args:
        metrics: 残局四维量化指标字典。

    Returns:
        有限浮点综合分（越高越复杂、越窄门、越考牌库顺序与纯网盲区）。
    """
    score = 0.0
    score += 18.0 if metrics.get("policy_blunder") else 0.0
    score += 14.0 if metrics.get("deck_order_critical") else 0.0
    score += 12.0 * float(metrics.get("deck_order_sensitivity", 0.0))
    score += 10.0 * max(0.0, 1.0 - float(metrics.get("winning_root_ratio", 1.0)))
    score += 2.2 * float(metrics.get("winner_nonforced_steps", 0))
    score += 3.0 * float(metrics.get("defender_nontrivial_decisions", 0))
    score += 2.5 * float(metrics.get("critical_steps_count", 0))
    score += 0.8 * float(metrics.get("board_entities", 0))
    score += 0.5 * float(metrics.get("total_hand", 0))
    score += 4.0 if metrics.get("has_chain_interaction") else 0.0
    score += 3.0 if metrics.get("has_multi_battlefield") else 0.0
    score += 2.5 if metrics.get("has_draw_or_search_deck") else 0.0
    score += 2.5 if metrics.get("has_allocate_or_set") else 0.0
    score += 2.0 if metrics.get("has_quiet_setup_move") else 0.0
    prior = float(metrics.get("winning_action_prior", 1.0))
    score += 4.0 * max(0.0, min(1.0, -math.log(max(prior, 1e-4)) / 4.0))
    return round(score, 3)
