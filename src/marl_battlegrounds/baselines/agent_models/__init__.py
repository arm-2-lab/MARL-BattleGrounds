"""Environment-free agent-modeling and multi-agent credit-assignment cores.

This package holds pure-JAX algorithm cores shared across MARL-BattleGrounds
training hosts and external benchmark runners. Configuration dataclasses from
``config.py`` load without importing JAX, Flax, Optax, or NumPy; numerical
symbols are resolved lazily on first attribute access.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from marl_battlegrounds.baselines.agent_models.config import (
    AGENT_MODELS as AGENT_MODELS,
)
from marl_battlegrounds.baselines.agent_models.config import (
    AgentModelConfig as AgentModelConfig,
)
from marl_battlegrounds.baselines.agent_models.config import (
    AuxPPOConfig as AuxPPOConfig,
)
from marl_battlegrounds.baselines.agent_models.config import (
    BMPOAMConfig as BMPOAMConfig,
)
from marl_battlegrounds.baselines.agent_models.config import (
    HyperMARLConfig as HyperMARLConfig,
)
from marl_battlegrounds.baselines.agent_models.config import (
    MIXConfig as MIXConfig,
)
from marl_battlegrounds.baselines.agent_models.config import (
    POAMConfig as POAMConfig,
)
from marl_battlegrounds.baselines.agent_models.config import (
    validate_aux_ppo_config as validate_aux_ppo_config,
)
from marl_battlegrounds.baselines.agent_models.config import (
    validate_bm_poam_config as validate_bm_poam_config,
)
from marl_battlegrounds.baselines.agent_models.config import (
    validate_hypermarl_config as validate_hypermarl_config,
)
from marl_battlegrounds.baselines.agent_models.config import (
    validate_poam_config as validate_poam_config,
)

if TYPE_CHECKING:
    from marl_battlegrounds.baselines.agent_models.aux_ppo import (
        AuxPPODecoders as AuxPPODecoders,
    )
    from marl_battlegrounds.baselines.agent_models.aux_ppo import (
        aux_ppo_param_counts as aux_ppo_param_counts,
    )
    from marl_battlegrounds.baselines.agent_models.aux_ppo import (
        match_aux_hidden_size as match_aux_hidden_size,
    )
    from marl_battlegrounds.baselines.agent_models.bm_poam import (
        annealed_coefficient as annealed_coefficient,
    )
    from marl_battlegrounds.baselines.agent_models.bm_poam import (
        compute_shapley_efficiency_targets as compute_shapley_efficiency_targets,
    )
    from marl_battlegrounds.baselines.agent_models.bm_poam import (
        compute_truncated_td_lambda_returns as compute_truncated_td_lambda_returns,
    )
    from marl_battlegrounds.baselines.agent_models.bm_poam import (
        shape_other_agent_rewards as shape_other_agent_rewards,
    )
    from marl_battlegrounds.baselines.agent_models.bm_poam import (
        shapley_efficiency_value_loss as shapley_efficiency_value_loss,
    )
    from marl_battlegrounds.baselines.agent_models.bm_poam import (
        truncated_td_lambda_weights as truncated_td_lambda_weights,
    )
    from marl_battlegrounds.baselines.agent_models.gate import (
        EXPERTS as EXPERTS,
    )
    from marl_battlegrounds.baselines.agent_models.gate import (
        MixGate as MixGate,
    )
    from marl_battlegrounds.baselines.agent_models.gate import (
        gate_layer as gate_layer,
    )
    from marl_battlegrounds.baselines.agent_models.gate import (
        mixed as mixed,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        AgentEmbeddingTable as AgentEmbeddingTable,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        HyperMARLHead as HyperMARLHead,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        MLPHyperNetwork as MLPHyperNetwork,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        UniformRoster as UniformRoster,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        apply_generated_mlp as apply_generated_mlp,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        apply_generated_multihead_mlp as apply_generated_multihead_mlp,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        hypernet_init as hypernet_init,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        make_frozen_dense_hypernetwork_params as make_frozen_dense_hypernetwork_params,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        strip_identity_columns as strip_identity_columns,
    )
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        validate_uniform_roster as validate_uniform_roster,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        MARL_BGS_SIZES as MARL_BGS_SIZES,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        AgentModel as AgentModel,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        AgentModelBase as AgentModelBase,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        GameSizes as GameSizes,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        JoinedSizes as JoinedSizes,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        ModelParams as ModelParams,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        ModelRows as ModelRows,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        PrepareInputs as PrepareInputs,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        build_agent_model_optimizer as build_agent_model_optimizer,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        clipped_adam as clipped_adam,
    )
    from marl_battlegrounds.baselines.agent_models.mix import (
        HEADS as HEADS,
    )
    from marl_battlegrounds.baselines.agent_models.mix import (
        MIX as MIX,
    )
    from marl_battlegrounds.baselines.agent_models.mix import (
        REWARD_OUTPUT_SIZE as REWARD_OUTPUT_SIZE,
    )
    from marl_battlegrounds.baselines.agent_models.mix import (
        RewardKeys as RewardKeys,
    )
    from marl_battlegrounds.baselines.agent_models.mix import (
        future_state_samples as future_state_samples,
    )
    from marl_battlegrounds.baselines.agent_models.mix import (
        infonce_contrast as infonce_contrast,
    )
    from marl_battlegrounds.baselines.agent_models.mix import (
        mix_extra_param_count as mix_extra_param_count,
    )
    from marl_battlegrounds.baselines.agent_models.mix import (
        summed_horizon_rewards as summed_horizon_rewards,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        POAMAgentModel as POAMAgentModel,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        POAMDecoder as POAMDecoder,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        POAMEncoder as POAMEncoder,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        build_decoder_inputs as build_decoder_inputs,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        build_decoder_targets as build_decoder_targets,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        build_encoder_inputs as build_encoder_inputs,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        build_upstream_ed_masks as build_upstream_ed_masks,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        detach_poam_embeddings as detach_poam_embeddings,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        make_poam_ed_optimizer as make_poam_ed_optimizer,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        off_diagonal_indices as off_diagonal_indices,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        poam_action_nll as poam_action_nll,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        poam_ed_loss as poam_ed_loss,
    )
    from marl_battlegrounds.baselines.agent_models.poam import (
        poam_param_counts as poam_param_counts,
    )

_LAZY_OWNERS: dict[str, str] = {
    "AuxPPODecoders": "aux_ppo",
    "aux_ppo_param_counts": "aux_ppo",
    "match_aux_hidden_size": "aux_ppo",
    "annealed_coefficient": "bm_poam",
    "compute_shapley_efficiency_targets": "bm_poam",
    "compute_truncated_td_lambda_returns": "bm_poam",
    "shape_other_agent_rewards": "bm_poam",
    "shapley_efficiency_value_loss": "bm_poam",
    "truncated_td_lambda_weights": "bm_poam",
    "EXPERTS": "gate",
    "MixGate": "gate",
    "gate_layer": "gate",
    "mixed": "gate",
    "AgentEmbeddingTable": "hypermarl",
    "HyperMARLHead": "hypermarl",
    "MLPHyperNetwork": "hypermarl",
    "UniformRoster": "hypermarl",
    "apply_generated_mlp": "hypermarl",
    "apply_generated_multihead_mlp": "hypermarl",
    "hypernet_init": "hypermarl",
    "make_frozen_dense_hypernetwork_params": "hypermarl",
    "strip_identity_columns": "hypermarl",
    "validate_uniform_roster": "hypermarl",
    "MARL_BGS_SIZES": "interface",
    "AgentModel": "interface",
    "AgentModelBase": "interface",
    "GameSizes": "interface",
    "JoinedSizes": "interface",
    "ModelParams": "interface",
    "ModelRows": "interface",
    "PrepareInputs": "interface",
    "build_agent_model_optimizer": "interface",
    "clipped_adam": "interface",
    "HEADS": "mix",
    "MIX": "mix",
    "REWARD_OUTPUT_SIZE": "mix",
    "RewardKeys": "mix",
    "future_state_samples": "mix",
    "infonce_contrast": "mix",
    "mix_extra_param_count": "mix",
    "summed_horizon_rewards": "mix",
    "POAMAgentModel": "poam",
    "POAMDecoder": "poam",
    "POAMEncoder": "poam",
    "build_decoder_inputs": "poam",
    "build_decoder_targets": "poam",
    "build_encoder_inputs": "poam",
    "build_upstream_ed_masks": "poam",
    "detach_poam_embeddings": "poam",
    "make_poam_ed_optimizer": "poam",
    "off_diagonal_indices": "poam",
    "poam_action_nll": "poam",
    "poam_ed_loss": "poam",
    "poam_param_counts": "poam",
}

__all__ = [
    "AGENT_MODELS",
    "EXPERTS",
    "HEADS",
    "MARL_BGS_SIZES",
    "MIX",
    "REWARD_OUTPUT_SIZE",
    "AgentEmbeddingTable",
    "AgentModel",
    "AgentModelBase",
    "AgentModelConfig",
    "AuxPPOConfig",
    "AuxPPODecoders",
    "BMPOAMConfig",
    "GameSizes",
    "HyperMARLConfig",
    "HyperMARLHead",
    "JoinedSizes",
    "MIXConfig",
    "MLPHyperNetwork",
    "MixGate",
    "ModelParams",
    "ModelRows",
    "POAMAgentModel",
    "POAMConfig",
    "POAMDecoder",
    "POAMEncoder",
    "PrepareInputs",
    "RewardKeys",
    "UniformRoster",
    "annealed_coefficient",
    "apply_generated_mlp",
    "apply_generated_multihead_mlp",
    "aux_ppo_param_counts",
    "build_agent_model_optimizer",
    "build_decoder_inputs",
    "build_decoder_targets",
    "build_encoder_inputs",
    "build_upstream_ed_masks",
    "clipped_adam",
    "compute_shapley_efficiency_targets",
    "compute_truncated_td_lambda_returns",
    "detach_poam_embeddings",
    "future_state_samples",
    "gate_layer",
    "hypernet_init",
    "infonce_contrast",
    "make_frozen_dense_hypernetwork_params",
    "make_poam_ed_optimizer",
    "match_aux_hidden_size",
    "mix_extra_param_count",
    "mixed",
    "off_diagonal_indices",
    "poam_action_nll",
    "poam_ed_loss",
    "poam_param_counts",
    "shape_other_agent_rewards",
    "shapley_efficiency_value_loss",
    "strip_identity_columns",
    "summed_horizon_rewards",
    "truncated_td_lambda_weights",
    "validate_aux_ppo_config",
    "validate_bm_poam_config",
    "validate_hypermarl_config",
    "validate_poam_config",
    "validate_uniform_roster",
]


def __getattr__(name: str) -> Any:  # noqa: ANN401
    """Lazily resolve numerical agent-model exports without eager JAX imports."""
    module_name = _LAZY_OWNERS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{module_name}")
    value = getattr(module, name)
    globals()[name] = value
    return value
