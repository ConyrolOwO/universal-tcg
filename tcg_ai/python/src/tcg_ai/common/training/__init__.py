"""公开训练目标、特权价值隔离、动作探索和离线样本接口"""

from tcg_ai.common.training.learner.chain_supervision import (
    AllPassSample,
    ChainSupervisionDataset,
    ForkRankingSample,
    extract_leaf_with_masks,
)
from tcg_ai.common.training.learner.losses import (
    TrainingLoss,
    compute_v4_bc_loss,
    compute_v4_bc_loss_from_actions,
    compute_v4_rnad_loss,
    decision_vtrace,
)
from tcg_ai.common.training.rollout.exploration import (
    ChainAction,
    ChainDiagnostics,
    action_family_key,
    non_pass_proposal_logq,
    sample_chain_action,
)

__all__ = [
    "AllPassSample",
    "ChainAction",
    "ChainDiagnostics",
    "ChainSupervisionDataset",
    "ForkRankingSample",
    "TrainingLoss",
    "action_family_key",
    "compute_v4_bc_loss",
    "compute_v4_bc_loss_from_actions",
    "compute_v4_rnad_loss",
    "decision_vtrace",
    "extract_leaf_with_masks",
    "non_pass_proposal_logq",
    "sample_chain_action",
]
