"""Environment-free aux-PPO auxiliary-loss control core in pure JAX/Flax.

Provides the parameter-matched auxiliary-loss control for MIX:

- Four training-only auxiliary decoders predicting the exact same four MIX
  targets (modeled agents' actions, modeled agents' observations via the
  Gram-matrix loss, future observations ``state_horizon`` steps ahead, and
  InfoNCE summed rewards over ``reward_horizon`` steps) directly from the host
  actor's shared recurrent trunk output ``h_t``.
- Strictly zero execution-time overhead and zero forward or gradient path from
  the auxiliary heads into the actor's post-memory torso or action heads:
  auxiliary gradients shape the shared recurrent trunk only.
- Exact closed-form ``match_aux_hidden_size`` sizes the four auxiliary decoders'
  hidden width to match MIX's total extra parameter count within ``<= 2%``
  without modifying the host actor's trunk or policy heads.

This module has no imports from ``marl_battlegrounds.core``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, isqrt
from typing import Any, ClassVar, cast

import jax
import jax.numpy as jnp
from jax import Array

from marl_battlegrounds.baselines.agent_models.interface import (
    MARL_BGS_SIZES,
    GameSizes,
    ModelRows,
    Tree,
)
from marl_battlegrounds.baselines.agent_models.losses import (
    action_loss,
    observation_loss,
)
from marl_battlegrounds.baselines.agent_models.mix import (
    HEADS,
    REWARD_OUTPUT_SIZE,
    MIXConfig,
    RewardKeys,
    future_state_samples,
    infonce_contrast,
    mix_extra_param_count,
    summed_horizon_rewards,
)
from marl_battlegrounds.baselines.agent_models.networks import Decoder


def _check_positive_int(value: int, name: str) -> None:
    """Validate that ``value`` is a positive plain Python int."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _check_finite_float(value: float, name: str, *, allow_zero: bool = False) -> None:
    """Validate that ``value`` is a finite positive (or nonnegative) real."""
    if (
        isinstance(value, bool)
        or not isinstance(cast(Any, value), (int, float))
        or not isfinite(value)
        or (value < 0.0 if allow_zero else value <= 0.0)
    ):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be a finite number {bound}, got {value!r}")


@dataclass(frozen=True)
class AuxPPOConfig:
    """Configuration for the parameter-matched aux-PPO auxiliary heads.

    Parameters
    ----------
    aux_hidden_size : int, default=128
        Hidden width of all four training-only auxiliary decoders and the
        contrastive reward-key network. Sized by ``match_aux_hidden_size`` to
        match MIX's total parameter count without changing the host actor.
    aux_loss_weight : float, default=1.0
        Scalar weight multiplying the sum of the four auxiliary losses when
        added to the host trunk update. Setting ``0.0`` disables auxiliary
        gradients (and omitting ``aux_ppo`` compiles them out completely).
    reward_horizon : int, default=5
        Number of steps of own reward summed for the contrastive return head.
    state_horizon : int, default=2
        Look-ahead steps for the future-state observation head.
    contrastive_temperature : float, default=0.2
        InfoNCE softmax temperature for the rewards head.

    Raises
    ------
    ValueError
        Any integer dimension/horizon is not a positive int, or any real
        hyperparameter is out of range.
    """

    aux_hidden_size: int = 128
    aux_loss_weight: float = 1.0
    reward_horizon: int = 5
    state_horizon: int = 2
    contrastive_temperature: float = 0.2
    acting: ClassVar[tuple[str, ...]] = ()
    grouped: ClassVar[bool] = True

    def __post_init__(self) -> None:
        """Validate all aux-PPO fields on construction."""
        validate_aux_ppo_config(self)

    @property
    def lookahead(self) -> int:
        """Number of future steps needed beyond the current training step."""
        return max(self.reward_horizon - 1, self.state_horizon)


def validate_aux_ppo_config(config: AuxPPOConfig) -> None:
    """Validate every field of an ``AuxPPOConfig``.

    Parameters
    ----------
    config : AuxPPOConfig
        Configuration to validate.

    Raises
    ------
    ValueError
        Any field is invalid.
    """
    _check_positive_int(config.aux_hidden_size, "aux_hidden_size")
    _check_positive_int(config.reward_horizon, "reward_horizon")
    _check_positive_int(config.state_horizon, "state_horizon")
    _check_finite_float(config.aux_loss_weight, "aux_loss_weight", allow_zero=True)
    _check_finite_float(config.contrastive_temperature, "contrastive_temperature")


def _aux_param_formula(hidden_size: int, trunk_dim: int, sizes: GameSizes) -> int:
    """Return exact total parameters of the four aux-PPO decoders plus RewardKeys."""
    out_sum = sizes.all_actions + 2 * sizes.observations + REWARD_OUTPUT_SIZE
    # Four 3-layer decoders (trunk -> H -> H -> out_k) plus RewardKeys (1 -> H -> 5)
    decoders_total = (
        4 * (trunk_dim * hidden_size + hidden_size)
        + 4 * (hidden_size * hidden_size + hidden_size)
        + hidden_size * out_sum
        + out_sum
    )
    reward_keys_total = (1 * hidden_size + hidden_size) + (
        hidden_size * REWARD_OUTPUT_SIZE + REWARD_OUTPUT_SIZE
    )
    return decoders_total + reward_keys_total


def match_aux_hidden_size(
    mix_config: MIXConfig,
    feature_size: int,
    *,
    trunk_dim: int = 128,
    sizes: GameSizes = MARL_BGS_SIZES,
) -> int:
    """Compute the auxiliary decoder hidden width matching MIX's total parameters.

    Solves the exact quadratic parameter equation for the four training-only
    auxiliary decoders and chooses the integer hidden width minimizing the
    absolute total-parameter difference against ``mix_extra_param_count``.
    The host actor's trunk and policy heads are never modified.

    Parameters
    ----------
    mix_config : MIXConfig
        Target MIX configuration to match in total parameter count.
    feature_size : int
        Encoder input feature width of the environment.
    trunk_dim : int, default=128
        Shared recurrent trunk hidden width feeding the auxiliary decoders.
    sizes : GameSizes, default=MARL_BGS_SIZES
        Modeled game dimensions.

    Returns
    -------
    int
        Positive integer ``aux_hidden_size`` matching MIX's extra parameters.
    """
    _check_positive_int(feature_size, "feature_size")
    _check_positive_int(trunk_dim, "trunk_dim")
    target = mix_extra_param_count(
        mix_config, feature_size, sizes, trunk_dim=trunk_dim
    )["total_extra_params"]
    out_sum = sizes.all_actions + 2 * sizes.observations + REWARD_OUTPUT_SIZE
    # Solve 4 * H^2 + b * H + c = target
    a = 4
    b = 4 * trunk_dim + 8 + out_sum + 2 + REWARD_OUTPUT_SIZE
    c = out_sum + REWARD_OUTPUT_SIZE
    if c >= target:
        return 1
    disc = b * b + 4 * a * (target - c)
    root = max(1, (-b + isqrt(disc)) // (2 * a))
    candidates = [max(1, root + delta) for delta in (-1, 0, 1, 2)]
    return min(
        candidates,
        key=lambda h: abs(_aux_param_formula(h, trunk_dim, sizes) - target),
    )


@dataclass(frozen=True)
class AuxPPODecoders:
    """Container managing the four training-only auxiliary decoders of aux-PPO.

    Attributes
    ----------
    config : AuxPPOConfig
        Auxiliary-head hyperparameters.
    sizes : GameSizes, default=MARL_BGS_SIZES
        Modeled game dimensions setting decoder output widths.
    """

    config: AuxPPOConfig
    sizes: GameSizes = MARL_BGS_SIZES

    def _decoders(self) -> dict[str, Decoder]:
        """Construct the four training-only decoders sized by ``self.sizes``."""
        widths: dict[str, int] = {
            "actions": self.sizes.all_actions,
            "observations": self.sizes.observations,
            "future_state": self.sizes.observations,
            "rewards": REWARD_OUTPUT_SIZE,
        }
        return {
            head: Decoder(self.config.aux_hidden_size, width)
            for head, width in widths.items()
        }

    def init(self, key: Array, trunk_dim: int) -> dict[str, Tree]:
        """Initialize the four training-only auxiliary decoders and reward-key MLP.

        Parameters
        ----------
        key : Array
            PRNG key.
        trunk_dim : int
            Width of the shared host trunk output ``h_t``.

        Returns
        -------
        dict[str, Tree]
            Flax parameter dictionary keyed by ``HEADS``.
        """
        _check_positive_int(trunk_dim, "trunk_dim")
        keys = dict(zip(HEADS, jax.random.split(key, len(HEADS)), strict=True))
        dummy_h = jnp.zeros((1, trunk_dim), jnp.float32)
        params: dict[str, Tree] = {
            head: module.init(jax.random.fold_in(keys[head], 1), dummy_h)
            for head, module in self._decoders().items()
        }
        params["rewards"] = {
            "decoder": params["rewards"],
            "keys": RewardKeys(self.config.aux_hidden_size).init(
                jax.random.fold_in(keys["rewards"], 2), jnp.zeros((1, 1), jnp.float32)
            ),
        }
        return params

    def loss(
        self,
        aux_params: Tree,
        trunk_hidden: Array,
        rows: ModelRows,
        key: Array,
    ) -> tuple[Array, dict[str, Array]]:
        """Compute weighted auxiliary loss and diagnostics from ``trunk_hidden``.

        Parameters
        ----------
        aux_params : Tree
            Parameters returned by ``init``.
        trunk_hidden : Array
            Float32 ``(T, E, A, H_trunk)`` shared recurrent trunk outputs from
            the host actor. Never passed back into actor policy heads.
        rows : ModelRows
            Training targets (modeled agents' observations, actions, future
            observations, rewards, and validity/sample masks).
        key : Array
            PRNG key for InfoNCE contrast-set sampling.

        Returns
        -------
        tuple[Array, dict[str, Array]]
            ``(weighted_total_loss, metrics)`` where ``metrics`` contains
            ``aux_loss`` (weighted), ``aux_raw_loss`` (unweighted sum), and
            each head's individual loss (``actions_loss``,
            ``observations_loss``, ``future_state_loss``, ``rewards_loss``).
        """
        decoders = self._decoders()
        steps = rows.samples.shape[0]
        modeled = rows.modeled[:steps] & rows.samples[..., None]

        act_logits = cast(
            Array, decoders["actions"].apply(aux_params["actions"], trunk_hidden)
        )
        act_l = action_loss(act_logits, rows.actions[:steps], modeled, rows.samples)

        obs_l = observation_loss(
            decoders["observations"],
            aux_params["observations"],
            trunk_hidden,
            rows.observations[:steps],
            modeled,
            rows.samples,
        )

        target_obs, fs_modeled, fs_samples = future_state_samples(
            rows, self.config.state_horizon
        )
        fs_l = observation_loss(
            decoders["future_state"],
            aux_params["future_state"],
            trunk_hidden,
            target_obs,
            fs_modeled,
            fs_samples,
        )

        summed = summed_horizon_rewards(rows, self.config.reward_horizon)
        rew_queries = cast(
            Array,
            decoders["rewards"].apply(aux_params["rewards"]["decoder"], trunk_hidden),
        )
        rew_keys = cast(
            Array,
            RewardKeys(self.config.aux_hidden_size).apply(
                aux_params["rewards"]["keys"], summed[..., None]
            ),
        )
        rew_l = infonce_contrast(
            rew_queries,
            rew_keys,
            rows.samples,
            self.config.contrastive_temperature,
            key,
        )

        raw_total = act_l + obs_l + fs_l + rew_l
        weighted = (
            jnp.asarray(self.config.aux_loss_weight, dtype=raw_total.dtype) * raw_total
        )
        return weighted, {
            "aux_loss": weighted,
            "aux_raw_loss": raw_total,
            "actions_loss": act_l,
            "observations_loss": obs_l,
            "future_state_loss": fs_l,
            "rewards_loss": rew_l,
        }


def aux_ppo_param_counts(aux_params: Tree) -> dict[str, int]:
    """Count execution-time (always 0) and training-only parameters of aux-PPO.

    Parameters
    ----------
    aux_params : Tree
        Parameter dictionary returned by ``AuxPPODecoders.init``.

    Returns
    -------
    dict[str, int]
        Dictionary with ``execution_extra_params`` (always ``0``) and
        ``aux_decoder_params`` (total training-only parameters).
    """
    dec = sum(int(leaf.size) for leaf in jax.tree.leaves(aux_params))
    return {
        "execution_extra_params": 0,
        "aux_decoder_params": dec,
    }
