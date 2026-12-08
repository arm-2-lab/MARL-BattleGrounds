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
from marl_battlegrounds.baselines.agent_models.hypermarl import (
    AgentEmbeddingTable,
    HyperMARLConfig,
    HyperMARLHead,
    MLPHyperNetwork,
    UniformRoster,
    apply_generated_mlp,
    apply_generated_multihead_mlp,
    hypernet_init,
    make_frozen_dense_hypernetwork_params,
    strip_identity_columns,
    validate_hypermarl_config,
    validate_uniform_roster,
)

__all__ = [
    "AgentEmbeddingTable",
    "BMPOAMConfig",
    "HyperMARLConfig",
    "HyperMARLHead",
    "MLPHyperNetwork",
    "UniformRoster",
    "annealed_coefficient",
    "apply_generated_mlp",
    "apply_generated_multihead_mlp",
    "compute_shapley_efficiency_targets",
    "compute_truncated_td_lambda_returns",
    "hypernet_init",
    "make_frozen_dense_hypernetwork_params",
    "shape_other_agent_rewards",
    "shapley_efficiency_value_loss",
    "strip_identity_columns",
    "truncated_td_lambda_weights",
    "validate_bm_poam_config",
    "validate_hypermarl_config",
    "validate_uniform_roster",
]
