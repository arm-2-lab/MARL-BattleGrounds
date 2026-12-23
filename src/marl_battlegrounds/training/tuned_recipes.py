"""Hold each built-in method's tuned training recipe.

TUNED_RECIPES is the one home of these settings. tuned_config returns them as a
TrainConfig, and scripts/dev/generate_experiment_configs.py writes Hydra's
``recipe=default`` files from them. They are the settings of the ten training runs
that scripts/paper_experiments/tdm_baselines/final/ declares for each method, without
the opponents, which those files name. Importing this module starts no JAX device.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from marl_battlegrounds.baselines.methods import (
    TrainingMethod,
    method_settings_field,
    validate_training_method,
)
from marl_battlegrounds.training.config import TrainConfig, config_from_dict

_AGENT_REWARD = "marl_battlegrounds.training.reward_recipes:combat_support_reward"
_TEAM_REWARD = "marl_battlegrounds.training.reward_recipes:combat_support_team_reward"
_SHARED: dict[str, Any] = {
    "seed": 20261201,
    "total_env_steps": 250675200,
    "keep_past": 12,
    "past_capture_interval": 1376256,
    "validation_maps": [42, 43, 44, 45, 46],
    # Every 1.6% up to 16% of the budget and every 4.2% after it, plus 24, 32 and 40%.
    "validation_fractions": sorted(
        [
            *(round(0.016 * i, 3) for i in range(1, 11)),
            *(round(0.16 + 0.042 * i, 3) for i in range(1, 21)),
            0.24,
            0.32,
            0.4,
        ]
    ),
    "routine_seed_pairs": 4,
    "confirmation_seed_pairs": 8,
    "retain_all_actors": True,
}
_PPO: dict[str, Any] = {
    "actor_lr": 0.0001,
    "critic_lr": 0.00025,
    "rollout_length": 32,
    "epochs": 10,
    "minibatches": 2,
    "groups": 2,
    "gamma": 0.999,
    "gae_lambda": 0.95,
    "clip_epsilon": 0.1,
    "entropy_coefficient": 0.01,
    "value_coefficient": 0.5,
    "max_grad_norm": 0.5,
    "adam_epsilon": 1e-05,
    "input_scale": 0.01,
    "value_normalization": True,
}
# A critic that reads the full game state also reads its own agent's view.
_CENTRAL_PPO: dict[str, Any] = {**_PPO, "agent_specific_state": True}
_PQN: dict[str, Any] = {
    "rollout_length": 128,
    "memory_window": 4,
    "epochs": 4,
    "num_minibatches": 12,
    "q_lr": 0.00025,
    "lr_linear_decay": True,
    "max_grad_norm": 1.0,
    "gamma": 0.99,
    "td_lambda": 0.85,
    "eps_start": 1.0,
    "eps_finish": 0.01,
    # Exploration falls over about 2 million game steps, 20.35 of the 2,549 blocks.
    "eps_decay_fraction": 0.00798352295017654,
    "input_scale": 1.0,
    "reward_scale": 10.0,
    "normalization": "batch_norm",
}


def _ppo_recipe(settings: dict[str, Any]) -> dict[str, Any]:
    """Return a PPO method's recipe: 512 games, a reward per agent, its settings."""
    return {
        **_SHARED,
        "checkpoint_interval_updates": 25,
        "num_envs": 512,
        "reward": _AGENT_REWARD,
        "ppo": settings,
    }


def _q_recipe(
    reward: str, block: str, settings: dict[str, Any], save_every: int = 1600
) -> dict[str, Any]:
    """Return a Q method's recipe: 768 games, its reward, block and save interval."""
    return {
        **_SHARED,
        "checkpoint_interval_updates": save_every,
        "num_envs": 768,
        "reward": reward,
        block: settings,
    }


TUNED_RECIPES: Mapping[TrainingMethod, Mapping[str, Any]] = {
    "mappo": _ppo_recipe(_CENTRAL_PPO),
    "ippo": _ppo_recipe(_PPO),
    "ff_mappo": _ppo_recipe({**_CENTRAL_PPO, "actor_lr": 0.0003}),
    "ff_ippo": _ppo_recipe(_PPO),
    "happo": _ppo_recipe({**_CENTRAL_PPO, "parameter_sharing": "class"}),
    "tarmac": _ppo_recipe({**_CENTRAL_PPO, "message_rounds": 2}),
    "qmix": _q_recipe(
        _TEAM_REWARD,
        "qmix",
        {
            "rollout_length": 32,
            "buffer_size": 172,
            "min_buffer_size": 32,
            "sample_sequence_length": 20,
            "sample_batch_size": 128,
            "epochs": 48,
            "q_lr": 0.0001,
            "hard_update": True,
            "update_period": 128,
            "tau": 0.01,
            "gamma": 0.99,
            "eps_min": 0.05,
            "eps_decay": 2000000,
            "input_scale": 0.01,
            "reward_scale": 1.0,
        },
    ),
    "pqn_vdn": _q_recipe(_TEAM_REWARD, "pqn", _PQN),
    "pqn_iql": _q_recipe(
        _AGENT_REWARD, "pqn", {**_PQN, "normalization": "all_layer_norm"}, 256
    ),
}
"""Each method's tuned settings, as the JSON values of a training config."""


def tuned_config(method: TrainingMethod, **changes: object) -> TrainConfig:
    """Return a method's tuned training settings: Hydra's ``recipe=default``.

    Parameters
    ----------
    method : {"mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac", \
"qmix", "pqn_vdn", "pqn_iql"}
        The method to train.
    **changes
        TrainConfig fields to set instead, such as ``seed=1``. The method's own
        settings (``ppo``, ``qmix`` or ``pqn``) may be a mapping of the values to
        change, such as ``ppo={"actor_lr": 3e-4}``, which keeps every other tuned
        value. A whole PPOConfig, QMIXConfig or PQNConfig replaces them all.

    Returns
    -------
    TrainConfig
        250,675,200 game steps in 512 games at once (768 for QMIX, PQN-VDN and
        PQN-IQL), with the tuned learner settings, a combat and support reward,
        seed 20261201 and 33 validation points on maps 42 to 46. It names no
        opponents, so games are 80% self-play and 20% past copies, and nothing is
        validated until ``validation_opponents`` or a ``validation_panel`` is set.
        Every save also exports its actor, which takes gigabytes over a full run;
        ``retain_all_actors=False`` turns that off.

    Raises
    ------
    ValueError, TypeError
        The method is unknown, a change names no such field, or the changed
        settings are invalid.

    Notes
    -----
    Host-only: it builds settings and starts nothing. A plain
    ``TrainConfig(method=...)`` is a small run with untuned settings instead.
    """
    method = validate_training_method(method)
    config = config_from_dict({"method": method, **TUNED_RECIPES[method]})
    block = method_settings_field(method)
    if isinstance(changes.get(block), Mapping):
        settings = cast(Mapping[str, Any], changes[block])
        changes[block] = replace(getattr(config, block), **settings)
    return replace(config, **cast(dict[str, Any], changes))
