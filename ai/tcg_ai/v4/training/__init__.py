"""公开训练目标、特权价值隔离、动作探索、链监督辅助头和分层采样接口。"""

from .aux_heads import AllPassAuxHead, AllPassPrediction
from .chain_supervision import (
    ONLINE_ALL_PASS_CATEGORIES,
    AllPassSample,
    ChainSupervisionDataset,
    ForkRankingSample,
    OnlineAllPassPool,
    classify_all_pass_outcome,
    compute_all_pass_aux_loss,
    compute_fork_ranking_loss,
    extract_leaf_with_masks,
)
from .exploration import (
    ChainAction,
    ChainDiagnostics,
    action_family_key,
    non_pass_proposal_logq,
    sample_chain_action,
)
from .losses import (
    TrainingLoss,
    compute_v4_bc_loss,
    compute_v4_bc_loss_from_actions,
    compute_v4_rnad_loss,
    decision_vtrace,
)
from .reservoir import ValueReservoir, ValueSample, critical_frames

__all__ = [
    "ONLINE_ALL_PASS_CATEGORIES",
    "AllPassAuxHead",
    "AllPassPrediction",
    "AllPassSample",
    "ChainAction",
    "ChainDiagnostics",
    "ChainSupervisionDataset",
    "ForkRankingSample",
    "OnlineAllPassPool",
    "TrainingLoss",
    "ValueReservoir",
    "ValueSample",
    "action_family_key",
    "classify_all_pass_outcome",
    "compute_all_pass_aux_loss",
    "compute_fork_ranking_loss",
    "compute_v4_bc_loss",
    "compute_v4_bc_loss_from_actions",
    "compute_v4_rnad_loss",
    "critical_frames",
    "decision_vtrace",
    "extract_leaf_with_masks",
    "non_pass_proposal_logq",
    "sample_chain_action",
]
