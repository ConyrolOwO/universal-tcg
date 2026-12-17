"""V6 Stage A 单构筑专精的 50/30/20 混合对手分配器

每个重置批次只驻留单个冻结活跃对手快照（64 局整块轮换，零小批碎片），
严格阻断留出检验权重混入训练对手池，同时兼容单卡与多卡（`world_size >= 1`）及 `tiny` / `base` 任意基座。
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

TOURNAMENT_DECKS: frozenset[str] = frozenset(
    (
        *(f"budapest-{i:02d}" for i in range(4, 17)),
        "budapest-irelia",
        "budapest-master-yi",
        "budapest-ornn",
        "manila-02",
        *(f"manila-{i:02d}" for i in range(5, 17)),
        "manila-evelynn",
        "manila-kennen",
        "manila-riven",
        "shanghai-03",
        "shanghai-04",
        "shanghai-fiora",
        "shanghai-nasus",
    )
)
DEFAULT_SPECIALIST_TARGETS: tuple[str, ...] = ("budapest-irelia", "manila-kennen")
POOL_ROLES: tuple[str, str, str] = ("parent", "mirror", "legacy")
# 任意连续三块至少含两种角色，每十块精确分配 5/3/2（50% 母本 / 30% 同牌专精历史 / 20% 早期锚点）。
ROLE_ROTATION: tuple[str, ...] = tuple(POOL_ROLES[i] for i in (0, 0, 1, 0, 2, 1, 0, 0, 1, 2))

# 已知锚点与严格防过拟合留出权重 SHA-256 清单。
SHA256_TINY_ARMB_15GPUH = "0fedd920a03890cae7782ccd92b3fb1bfc13e9e8f72db63dc2f6d8a81873e53a"
SHA256_TINY_ARMB_10GPUH = "2b1a9fcb67001a63122ddce9d5da9ffafbf0748affaf0c6898d9dbd6cc040e2c"
SHA256_TINY_ARMB_5GPUH = "41c85f278191502cf855d19330e1c35452fdf11df0d94a488b2ff55980b3d905"
SHA256_TINY_ROUTE_BEST = "10f0169a6cacda723dcce609ff480508ace97e16033995f3ea303beab6c208aa"
SHA256_BASE_50K = "5d38d69a803439dbe501d5cd14ab3ef3b4690a0700b09fabb634e3e29fbdc9f9"
SHA256_BASE_48K = "6d83ff68be3e84b7ed917837aa3d3199207a8fc6078d6b09ea1a41126c06afa9"
SHA256_BASE_46K = "700df1f77f1c041063689dc8c74dbf2a5df0defd1e7104f3bcb0861127559cc8"
SHA256_BASE_44K = "3b30b31a5c490dcb2ca5066538e584ac7df624eb774bcbef15d66c4b8116c574"
SHA256_BASE_40K = "2ea0628cf389358559f06235e4d24b8a1e0edb45ca32734f9dbf8bb7c0bf942a"
SHA256_BASE_ARMA_15GPUH = "8b13575d548aa2ec323dfad65fe28ab810af611b34d4924db72e3b068cc52443"

DEFAULT_HOLDOUT_SHA256S: frozenset[str] = frozenset(
    {
        SHA256_TINY_ARMB_10GPUH,
        SHA256_TINY_ROUTE_BEST,
        SHA256_BASE_ARMA_15GPUH,
        SHA256_BASE_48K,
        SHA256_BASE_44K,
        SHA256_BASE_40K,
    }
)


@dataclass(frozen=True, slots=True)
class Match:
    """一个仅对新开局生效的不可变冻结对阵规格

    Attributes:
        d0: 0 席构筑在环境中的 0 基索引。
        d1: 1 席构筑在环境中的 0 基索引。
        role: 新局对手角色（`'parent'`、`'mirror'` 或 `'legacy'`）。
        snapshot_id: 对手设备缓存键，冷启动镜像与母本复用同一键。
        snapshot_path: 只读推理权重 `.safetensors` 路径。
        learner_seat: 由本专精学习者控制的唯一席位（0 或 1）。
    """

    d0: int
    d1: int
    role: str
    snapshot_id: str
    snapshot_path: str
    learner_seat: int


@dataclass(frozen=True, slots=True)
class _Snapshot:
    update: int
    path: str
    sha256: str

    @property
    def key(self) -> str:
        return f"u{self.update:06d}-{self.sha256}"


def _verify_snapshot(
    update: int,
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    holdout_sha256s: frozenset[str],
    require_step_filename: bool = True,
) -> _Snapshot:
    resolved = Path(path).resolve(strict=True)
    if require_step_filename and resolved.name != f"rnad_u{update:06d}.inference.safetensors":
        raise ValueError(f"快照文件名与更新步不符: {resolved.name} (expected u{update:06d})")
    if resolved.suffix != ".safetensors":
        raise ValueError(f"快照必须为 .safetensors 文件: {resolved}")
    with resolved.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest in holdout_sha256s:
        raise ValueError(f"留出检验权重禁止进入专精训练池: {resolved.name} ({digest})")
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError(f"冻结权重 SHA-256 不符: {resolved.name} actual={digest} expected={expected_sha256}")
    return _Snapshot(update, str(resolved), digest)


@lru_cache(maxsize=64)
def _balanced_deck_cycle(
    seed: int, rank: int, role: str, cycle_idx: int, num_decks: int
) -> tuple[tuple[int, int], ...]:
    # 两轮各遍历全部构筑。第二轮将配对换席后重新洗牌，任意偶数前缀两席严格等量。
    rng = random.Random(f"v6/{seed}/{rank}/{role}/decks/{cycle_idx}")
    decks = list(range(num_decks))
    rng.shuffle(decks)
    first: list[tuple[int, int]] = []
    swapped: list[list[tuple[int, int]]] = []
    for i in range(0, len(decks), 2):
        seat = rng.randrange(2)
        first.extend(((decks[i], seat), (decks[i + 1], 1 - seat)))
        pair = [(decks[i], 1 - seat), (decks[i + 1], seat)]
        rng.shuffle(pair)
        swapped.append(pair)
    rng.shuffle(swapped)
    return (*first, *(item for pair in swapped for item in pair))


class OpponentPool:
    """按 64 局整块轮换分配单活跃专精对手，支持单卡及多卡独立记账与断点恢复

    Args:
        deck_ids: 环境加载的 36 套赛事构筑有序标识列表。
        target: 学习者专精构筑标识（如 `'budapest-irelia'` 或 `'manila-kennen'`）。
        parent_path: 50% 冻结通用基座公开推理权重（如 `armB_15gpuh.inference.safetensors`）。
        legacy_path: 20% 冻结早期锚点公开推理权重（如 `armB_5gpuh.inference.safetensors`）。
        seed: 调度随机种子，与环境发牌随机流物理隔离。
        block: 每块新开局额度，正式训练固定为 64。
        rank: 本进程逻辑卡号（`0 <= rank < world_size`）。
        world_size: 参与本专精训练的总卡数（默认 1，兼容 1..8 卡）。
        parent_update: 母本对应的基准更新步号（`armB_15gpuh` 为 `1427`，V5 `50k` 为 `31000`）。
        legacy_update: 早期锚点对应的更新步号（`armB_5gpuh` 为 `467`，V5 `46k` 为 `27000`）。
        parent_sha256: 可选的母本期望 SHA-256（传入时强制核验）。
        legacy_sha256: 可选的早期锚点期望 SHA-256（传入时强制核验）。
        holdout_sha256s: 严禁入池的留出权重 SHA-256 集合；缺省使用全量已知留出清单。
        allow_any_tournament_deck: 是否允许 36 套内任意合法赛事牌表作为专精目标（默认仅开放 MVP 试金石构筑）。

    Raises:
        ValueError: 构筑集合、目标牌表、块长、卡号或权重 SHA-256 校验不通过。
        OSError: 权重文件不存在或不可读。
    """

    def __init__(
        self,
        deck_ids: Sequence[str],
        target: str,
        parent_path: str | Path,
        legacy_path: str | Path,
        *,
        seed: int,
        block: int = 64,
        rank: int = 0,
        world_size: int = 1,
        parent_update: int = 1427,
        legacy_update: int = 467,
        parent_sha256: str | None = SHA256_TINY_ARMB_15GPUH,
        legacy_sha256: str | None = SHA256_TINY_ARMB_5GPUH,
        holdout_sha256s: Iterable[str] | None = None,
        allow_any_tournament_deck: bool = False,
    ) -> None:
        self.deck_ids = tuple(deck_ids)
        if len(self.deck_ids) != len(TOURNAMENT_DECKS) or set(self.deck_ids) != TOURNAMENT_DECKS:
            raise ValueError("需提供完整且唯一的赛事 36 套构筑")
        allowed_targets = TOURNAMENT_DECKS if allow_any_tournament_deck else frozenset(DEFAULT_SPECIALIST_TARGETS)
        if not isinstance(target, str) or target not in allowed_targets:
            raise ValueError(f"学习者目标构筑不受支持: {target!r}")
        if (
            type(seed) is not int
            or type(block) is not int
            or block < 1
            or type(world_size) is not int
            or world_size < 1
            or type(rank) is not int
            or rank not in range(world_size)
            or type(parent_update) is not int
            or type(legacy_update) is not int
            or parent_update <= legacy_update
        ):
            raise ValueError("调度种子、块长、卡号或母本/早期锚点步号异常")

        base_holdouts = set(
            DEFAULT_HOLDOUT_SHA256S if holdout_sha256s is None else (h.lower() for h in holdout_sha256s)
        )
        if parent_sha256 is not None and parent_sha256.lower() != SHA256_BASE_50K:
            base_holdouts.update({SHA256_BASE_50K, SHA256_BASE_46K})
        self._holdouts = frozenset(base_holdouts)

        self.target = target
        self._learner = self.deck_ids.index(target)
        self._seed = seed
        self._rank = rank
        self._world_size = world_size
        self._block = block
        self._parent_update = parent_update
        self._legacy_update = legacy_update
        self._allow_any = allow_any_tournament_deck

        offset = (seed + rank) % len(ROLE_ROTATION)
        self._order = ROLE_ROTATION[offset:] + ROLE_ROTATION[:offset]
        self._parent = _verify_snapshot(
            parent_update,
            parent_path,
            expected_sha256=parent_sha256,
            holdout_sha256s=self._holdouts,
            require_step_filename=False,
        )
        self._legacy = _verify_snapshot(
            legacy_update,
            legacy_path,
            expected_sha256=legacy_sha256,
            holdout_sha256s=self._holdouts,
            require_step_filename=False,
        )
        if self._parent.sha256 == self._legacy.sha256:
            raise ValueError("母本与早期锚点不能指向相同权重")

        self._history: list[_Snapshot] = []
        self._active: _Snapshot | None = None
        self._tickets = 0
        self._starts: dict[str, int] = dict.fromkeys(POOL_ROLES, 0)
        self._blocks: dict[str, int] = dict.fromkeys(POOL_ROLES, 0)
        self._snapshots: Counter[str] = Counter()
        self._zero_mirror = 0

    @property
    def target_index(self) -> int:
        """返回专精目标构筑在环境中的 0 基下标"""
        return self._learner

    @property
    def parent_sha256(self) -> str:
        """返回已核验的冻结母本 SHA-256"""
        return self._parent.sha256

    @property
    def legacy_sha256(self) -> str:
        """返回已核验的冻结早期锚点 SHA-256"""
        return self._legacy.sha256

    def add_history(self, update: int, path: str | Path) -> None:
        """登记当前专精刚导出的不可变合并推理快照，下一镜像块起可抽取

        Args:
            update: 从 `parent_update` 之后严格递增的全局更新号。
            path: 当前专精 `snapshots/rnad_uXXXXXX.inference.safetensors` 路径。

        Raises:
            ValueError: 更新号非严格递增、目录变更、伪装留出权重或冒充通用母本/锚点。
            OSError: 快照文件不可读。
        """
        previous = self._history[-1].update if self._history else self._parent_update
        if type(update) is not int or update <= previous:
            raise ValueError(f"自身专精历史快照必须从 {previous} 之后严格递增，收到 {update}")
        item = _verify_snapshot(
            update,
            path,
            expected_sha256=None,
            holdout_sha256s=self._holdouts,
            require_step_filename=True,
        )
        if item.sha256 in {self._parent.sha256, self._legacy.sha256}:
            raise ValueError("通用母本或早期锚点不能冒充专精历史快照")
        if self._history and Path(self._history[-1].path).parent != Path(item.path).parent:
            raise ValueError("专精历史快照目录发生变化")
        self._history.append(item)

    def _role(self) -> str | None:
        if not self._tickets:
            return None
        return self._order[(self._tickets - 1) % len(self._order)]

    def _credit(self, role: str) -> int:
        rounds, remainder = divmod(self._tickets, len(self._order))
        tickets = rounds * self._order.count(role) + self._order[:remainder].count(role)
        return tickets * self._block - self._starts[role]

    def _advance_block(self) -> None:
        # 重置批次不拆分以维持单活跃对手满批前向；跨块超发局数自动抵扣后续同角色额度。
        while True:
            self._tickets += 1
            role = self._role()
            assert role is not None
            if self._credit(role) > 0:
                break
        self._blocks[role] += 1
        if role == "legacy":
            self._active = self._legacy
        elif role == "mirror" and self._history:
            rng = random.Random(f"v6/{self._seed}/{self._rank}/mirror/{self._tickets}")
            self._active = rng.choice(self._history)
        else:
            self._active = self._parent

    def _draw_one(self, role: str, index: int) -> tuple[int, int]:
        if role == "mirror":
            return self._learner, (self._seed + self._rank + index) % 2
        num_decks = len(self.deck_ids)
        rnd, offset = divmod(index, num_decks * 2)
        return _balanced_deck_cycle(self._seed, self._rank, role, rnd, num_decks)[offset]

    def draw_many(self, n: int) -> list[Match]:
        """为同一批重置槽位分配对阵，批内严格共享单个冻结对手快照

        Args:
            n: 本次待重置的槽位数（0 槽位不消耗任何额度）。

        Returns:
            长度为 `n` 的不可变 `Match` 列表。

        Raises:
            ValueError: `n` 不是非负整数。
        """
        if type(n) is not int or n < 0:
            raise ValueError("重置批量必须是非负整数")
        if not n:
            return []
        cur_role = self._role()
        if self._active is None or cur_role is None or self._credit(cur_role) <= 0:
            self._advance_block()
        role = self._role()
        assert role is not None and self._active is not None
        key = self._active.key
        result: list[Match] = []
        for i in range(self._starts[role], self._starts[role] + n):
            opp, seat = self._draw_one(role, i)
            d0, d1 = (opp, self._learner) if seat else (self._learner, opp)
            result.append(Match(d0, d1, role, key, self._active.path, seat))
        self._starts[role] += n
        self._snapshots[key] += n
        if role == "mirror" and self._active == self._parent:
            self._zero_mirror += n
        return result

    def stats(self) -> dict[str, Any]:
        """汇总本卡自启动以来发出的全部新开局角色、席位与对手牌表统计"""
        opponents: dict[str, list[int]] = {}
        seats: dict[str, list[int]] = {}
        num_decks = len(self.deck_ids)
        for role, count in self._starts.items():
            if role == "mirror":
                buckets = [0] * num_decks
                buckets[self._learner] = count
            else:
                rounds, offset = divmod(count, num_decks)
                buckets = [rounds] * num_decks
                for i in range(count - offset, count):
                    buckets[self._draw_one(role, i)[0]] += 1
            opponents[role] = buckets
            positions = [count // 2] * 2
            if count % 2:
                positions[self._draw_one(role, count - 1)[1]] += 1
            seats[role] = positions
        role_now = self._role()
        return {
            "starts": self._starts.copy(),
            "seats": seats,
            "opponents": opponents,
            "blocks": self._blocks.copy(),
            "snapshots": dict(self._snapshots),
            "zero_mirror": self._zero_mirror,
            "active": (
                None
                if (self._active is None or role_now is None)
                else {"role": role_now, "snapshot_id": self._active.key}
            ),
            "remaining": {k: self._credit(k) for k in POOL_ROLES},
        }

    def _identity(self) -> dict[str, Any]:
        return {
            "version": 2,
            "seed": self._seed,
            "rank": self._rank,
            "world_size": self._world_size,
            "target": self.target,
            "block": self._block,
            "deck_ids": list(self.deck_ids),
            "parent": asdict(self._parent),
            "legacy": asdict(self._legacy),
        }

    def state_dict(self) -> dict[str, Any]:
        """导出可序列化的本卡对手池调度断点状态"""
        return {
            "identity": self._identity(),
            "history": [asdict(h) for h in self._history],
            "tickets": self._tickets,
            "starts": self._starts.copy(),
            "blocks": self._blocks.copy(),
            "zero_mirror": self._zero_mirror,
            "snapshots": dict(self._snapshots),
            "active": None if self._active is None else self._active.key,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """核验身份与全部冻结快照文件 SHA-256 后无损恢复调度状态

        Args:
            state: `state_dict()` 导出的字典。

        Raises:
            ValueError: 身份、计数器守恒关系或历史快照摘要校验失败。
            OSError: 快照文件缺失或不可读。
        """
        if state.get("identity") != self._identity():
            raise ValueError("调度断点身份不匹配")
        restored = OpponentPool(
            self.deck_ids,
            self.target,
            self._parent.path,
            self._legacy.path,
            seed=self._seed,
            block=self._block,
            rank=self._rank,
            world_size=self._world_size,
            parent_update=self._parent_update,
            legacy_update=self._legacy_update,
            parent_sha256=self._parent.sha256,
            legacy_sha256=self._legacy.sha256,
            holdout_sha256s=self._holdouts,
            allow_any_tournament_deck=self._allow_any,
        )
        for item in state["history"]:
            restored.add_history(item["update"], item["path"])
            if asdict(restored._history[-1]) != item:
                raise ValueError("专精历史快照摘要发生变化")
        restored._restore_counters(state)
        self.__dict__.update(restored.__dict__)

    def _restore_counters(self, state: dict[str, Any]) -> None:
        self._tickets = state["tickets"]
        self._starts = dict(state["starts"])
        self._blocks = dict(state["blocks"])
        self._zero_mirror = state["zero_mirror"]
        self._snapshots = Counter(state["snapshots"])
        values = [
            self._tickets,
            self._zero_mirror,
            *self._starts.values(),
            *self._blocks.values(),
            *self._snapshots.values(),
        ]
        if (
            set(self._starts) != set(POOL_ROLES)
            or set(self._blocks) != set(POOL_ROLES)
            or any(type(v) is not int or v < 0 for v in values)
        ):
            raise ValueError("对手池计数器无效")
        role = self._role()
        snapshots = {s.key: s for s in (self._parent, self._legacy, *self._history)}
        self._active = snapshots.get(state["active"])
        if (
            not self._snapshots.keys() <= snapshots.keys()
            or sum(self._starts.values()) != sum(self._snapshots.values())
            or self._snapshots[self._parent.key] != self._starts["parent"] + self._zero_mirror
            or self._snapshots[self._legacy.key] != self._starts["legacy"]
            or sum(self._blocks.values()) > self._tickets
            or any(
                self._blocks[r] > self._starts[r] or bool(self._blocks[r]) != bool(self._starts[r]) for r in POOL_ROLES
            )
            or any(self._credit(r) > (self._block - 1 if r == role else 0) for r in POOL_ROLES)
        ):
            raise ValueError("快照计数或配额不守恒")
        if role is None:
            if state["active"] is not None or any(self._starts.values()):
                raise ValueError("空池状态异常")
        elif (
            self._active is None
            or self._snapshots[self._active.key] == 0
            or self._starts[role] == 0
            or (role == "parent" and self._active != self._parent)
            or (role == "legacy" and self._active != self._legacy)
            or (role == "mirror" and self._active == self._legacy)
        ):
            raise ValueError("活动对手与角色来源不一致")
