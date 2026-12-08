"""Environment-free agent-modeling and multi-agent credit-assignment cores.

This package holds pure-JAX algorithm cores shared across MARL-BattleGrounds
training hosts and external benchmark runners. Modules here must not import
from ``marl_battlegrounds.core``.
"""

from marl_battlegrounds.baselines.agent_models.bm_poam import (
    BMPOAMConfig,
    annealed_coefficient,
    compute_shapley_efficiency_targets,
    compute_truncated_td_lambda_returns,
    shape_other_agent_rewards,
    shapley_efficiency_value_loss,
    truncated_td_lambda_weights,
    validate_bm_poam_config,
)

__all__ = [
    "BMPOAMConfig",
    "annealed_coefficient",
    "compute_shapley_efficiency_targets",
    "compute_truncated_td_lambda_returns",
    "shape_other_agent_rewards",
    "shapley_efficiency_value_loss",
    "truncated_td_lambda_weights",
    "validate_bm_poam_config",
]
