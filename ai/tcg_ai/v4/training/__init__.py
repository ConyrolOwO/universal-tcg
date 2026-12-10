"""公开训练目标、特权价值隔离、动作探索和分层采样接口。"""

from .exploration import ChainAction, ChainDiagnostics, sample_chain_action
from .losses import (
    TrainingLoss,
    compute_v4_bc_loss,
    compute_v4_bc_loss_from_actions,
    compute_v4_rnad_loss,
    decision_vtrace,
)
from .reservoir import ValueReservoir, ValueSample, critical_frames

__all__ = [
    "ChainAction",
    "ChainDiagnostics",
    "TrainingLoss",
    "ValueReservoir",
    "ValueSample",
    "compute_v4_bc_loss",
    "compute_v4_bc_loss_from_actions",
    "compute_v4_rnad_loss",
    "critical_frames",
    "decision_vtrace",
    "sample_chain_action",
]
