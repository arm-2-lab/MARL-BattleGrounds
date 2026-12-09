"""Environment-free MIX intention-modeling core in pure JAX/Flax.

Ported from ``sypneiwski/Generalized-Intention-Modeling`` at commit
``0d9ad449`` (MIT License; ``intention_models/encoder_decoder.py``,
``mixers/nd_mixer.py``, ``trainer.py``):

- Four independent encoder-decoder pairs predicting modeled agents' actions,
  modeled agents' current observations, all active agents' future observations
  ``state_horizon`` steps ahead, and a contrastive InfoNCE return head over
  the modeling agent's own rewards summed over ``reward_horizon`` steps.
- A feature-wise policy gate (``gate.MixGate``) mixes the four embeddings
  before joining the host actor and critic.

This module has no imports from ``marl_battlegrounds.core``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from operator import itemgetter
from typing import Any, ClassVar, cast

import jax
import jax.numpy as jnp
from flax import linen as nn  # pyright: ignore[reportMissingTypeStubs]
from jax import Array

from marl_battlegrounds.baselines.agent_models.gate import MixGate
from marl_battlegrounds.baselines.agent_models.interface import (
    MARL_BGS_SIZES,
    AgentModelBase,
    GameSizes,
    JoinedSizes,
    ModelParams,
    ModelRows,
    Tree,
)
from marl_battlegrounds.baselines.agent_models.losses import (
    action_loss,
    observation_loss,
)
from marl_battlegrounds.baselines.agent_models.networks import (
    Decoder,
    Linear,
    RecurrentEncoder,
)

HEADS: tuple[str, ...] = ("actions", "observations", "future_state", "rewards")
"""The four MIX modeling heads in the order ``MixGate`` reads them."""

REWARD_OUTPUT_SIZE = 5
"""InfoNCE projection width (``infonce_dim = 5`` in the authors' configs)."""

_CONTRAST_ROWS = 2048


def _positive(value: float, name: str) -> None:
    """Validate that ``value`` is a finite positive real number (not bool)."""
    if (
        isinstance(value, bool)
        or not isinstance(cast(Any, value), (int, float))
        or not isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")


def _count(value: int, name: str) -> None:
    """Validate that ``value`` is a positive plain Python int."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _stack_leaves(*leaves: Array) -> Array:
    """Stack per-head parameter or memory leaves along leading axis 0."""
    return jnp.stack(leaves)


@dataclass(frozen=True)
class MIXConfig:
    """Settings for MIX at the authors' published defaults.

    Parameters
    ----------
    reward_horizon : int, default=5
        Number of steps of own reward summed to form the contrastive return target.
    state_horizon : int, default=2
        Look-ahead steps for the future-state observation decoder.
    contrastive_temperature : float, default=0.2
        InfoNCE softmax temperature for the rewards head.
    model_learning_rate : float, default=3e-4
        Adam learning rate for the four encoder-decoder pairs.
    model_hidden_size : int, default=128
        Hidden width of each encoder LSTM/MLP and each decoder.
    embedding_size : int, default=20
        Width of each of the four embeddings mixed by ``MixGate``.

    Raises
    ------
    ValueError
        Any count is not a positive Python int, or learning rate/temperature is
        not a finite positive real number.
    """

    reward_horizon: int = 5
    state_horizon: int = 2
    contrastive_temperature: float = 0.2
    model_learning_rate: float = 3e-4
    model_hidden_size: int = 128
    embedding_size: int = 20
    acting: ClassVar[tuple[str, ...]] = ("model_hidden_size", "embedding_size")
    grouped: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Validate all MIX configuration fields on construction."""
        for name in (
            "reward_horizon",
            "state_horizon",
            "model_hidden_size",
            "embedding_size",
        ):
            _count(getattr(self, name), name)
        for name in ("contrastive_temperature", "model_learning_rate"):
            _positive(getattr(self, name), name)

    @property
    def lookahead(self) -> int:
        """Number of future steps needed beyond the current training step."""
        return max(self.reward_horizon - 1, self.state_horizon)


class RewardKeys(nn.Module):
    """Two-layer MLP mapping summed scalar returns ``(..., 1)`` to ``(..., 5)`` keys.

    Parameters
    ----------
    hidden_size : int
        Width of the hidden ReLU layer.
    """

    hidden_size: int

    @nn.compact
    def __call__(self, summed: Array) -> Array:
        """Map ``(..., 1)`` summed rewards to ``(..., REWARD_OUTPUT_SIZE)`` keys."""
        hidden = nn.relu(Linear(self.hidden_size, name="hidden")(summed))
        return Linear(REWARD_OUTPUT_SIZE, name="output")(hidden)


def future_state_samples(
    rows: ModelRows, state_horizon: int
) -> tuple[Array, Array, Array]:
    """Build future-state target observations, modeled mask, and valid sample mask.

    Parameters
    ----------
    rows : ModelRows
        Rollout rows with at least ``state_horizon`` look-ahead steps.
    state_horizon : int
        Number of steps ahead to predict.

    Returns
    -------
    tuple[Array, Array, Array]
        ``(target_observations, modeled_mask, valid_samples)`` aligned to the
        ``T`` training steps, excluding steps whose episode ends or becomes
        non-real before ``t + state_horizon``.
    """
    steps = rows.samples.shape[0]
    live = jnp.ones_like(rows.real[:steps])
    for step in range(state_horizon):
        live = live & ~rows.ended[step : step + steps]
        live = live & rows.real[step + 1 : step + 1 + steps]
    samples = rows.samples & live[..., None]
    target_obs = rows.observations[state_horizon : state_horizon + steps]
    modeled = (
        rows.present[state_horizon : state_horizon + steps, :, None]
        & samples[..., None]
    )
    return target_obs, modeled, samples


def summed_horizon_rewards(rows: ModelRows, reward_horizon: int) -> Array:
    """Compute each modeling agent's truncated reward sum up to episode end.

    Parameters
    ----------
    rows : ModelRows
        Rollout rows with at least ``reward_horizon - 1`` look-ahead steps.
    reward_horizon : int
        Number of steps (including the current step) to accumulate.

    Returns
    -------
    Array
        Float32 ``(T, E, A)`` summed rewards stopped at episode termination.
    """
    steps = rows.samples.shape[0]
    summed = jnp.zeros_like(rows.rewards[:steps])
    counts = jnp.ones_like(rows.ended[:steps], dtype=rows.rewards.dtype)
    for step in range(reward_horizon):
        within = counts[..., None] * rows.rewards[step : step + steps]
        summed = summed + within * rows.real[step : step + steps][..., None]
        counts = counts * ~rows.ended[step : step + steps]
    return summed


def infonce_contrast(
    queries: Array,
    keys: Array,
    samples: Array,
    temperature: float,
    key: Array,
    *,
    contrast_rows: int | None = None,
) -> Array:
    """Compute InfoNCE loss in random contrast sets of at most 2,048 rows.

    Parameters
    ----------
    queries, keys : Array
        Float32 ``(T, E, A, D)`` query and key embeddings.
    samples : Array
        Bool ``(T, E, A)`` active sample mask.
    temperature : float
        Positive InfoNCE softmax temperature.
    key : Array
        PRNG key for partitioning rows into random contrast sets.
    contrast_rows : int or None, default=None
        Optional contrast set cap (defaults to module ``_CONTRAST_ROWS = 2048``).

    Returns
    -------
    Array
        Scalar InfoNCE loss averaged over active sample rows (``0.0`` when none).
    """

    def unit(vectors: Array) -> Array:
        """Normalize nonzero vectors to unit L2 norm while leaving zeros exact."""
        squares = jnp.sum(jnp.square(vectors), axis=-1, keepdims=True)
        some = squares > 0.0
        return jnp.where(some, vectors / jnp.sqrt(jnp.where(some, squares, 1.0)), 0.0)

    cap = _CONTRAST_ROWS if contrast_rows is None else contrast_rows
    flat = (samples.size, queries.shape[-1])
    z, r = unit(queries).reshape(flat), unit(keys).reshape(flat)
    live = samples.reshape(-1)
    size = min(cap, samples.size)
    sets = samples.size // size
    order = jax.random.permutation(key, samples.size)[: sets * size].reshape(sets, size)

    def one(picked: Array) -> tuple[Array, Array]:
        """Compute summed loss and sample count for one contrast set."""
        there = live[picked]
        logits = z[picked] @ r[picked].T / temperature
        logits = jnp.where(there[None, :], logits, -1e9)
        matched = cast(Array, jnp.diagonal(jax.nn.log_softmax(logits, axis=-1)))
        return -jnp.sum(jnp.where(there, matched, 0.0)), jnp.sum(there)

    totals, counts = cast(tuple[Array, Array], jax.lax.map(one, order))
    return jnp.sum(totals) / jnp.maximum(jnp.sum(counts), 1)


def _contrast(
    queries: Array, keys: Array, samples: Array, temperature: float, key: Array
) -> Array:
    """Backward-compatible wrapper around ``infonce_contrast``."""
    return infonce_contrast(queries, keys, samples, temperature, key)


@dataclass(frozen=True)
class MIX(AgentModelBase):
    """MIX intention-modeling method implementing ``AgentModel``.

    Attributes
    ----------
    config : MIXConfig
        Method hyperparameters.
    sizes : GameSizes, default=MARL_BGS_SIZES
        Modeled game dimensions setting decoder output widths.
    """

    config: MIXConfig
    sizes: GameSizes = MARL_BGS_SIZES

    @property
    def output_size(self) -> int:
        """Width of the four concatenated encoder embeddings."""
        return len(HEADS) * self.config.embedding_size

    @property
    def joined_sizes(self) -> JoinedSizes:
        """Gated actor input ``(4*Z)`` and mixed critic input ``(Z)``."""
        size = self.config.embedding_size
        return JoinedSizes("mix_experts", self.output_size, size)

    @property
    def parts(self) -> tuple[str, ...]:
        """Per-head loss names returned by ``loss``."""
        return tuple(f"{head}_loss" for head in HEADS)

    def minibatches(self, host_minibatches: int) -> int:
        """Half the host minibatches (at least 1), matching the authors' batch size."""
        return max(1, host_minibatches // 2)

    def clip_labels(self) -> ModelParams:
        """Assign each of the four encoder-decoder pairs its own clipping group."""
        names = {head: head for head in HEADS}
        return ModelParams(names, names)

    def _encoder(self) -> RecurrentEncoder:
        """Construct one head's ``RecurrentEncoder``."""
        return RecurrentEncoder(
            self.config.model_hidden_size, self.config.embedding_size
        )

    def _decoders(self) -> dict[str, Decoder]:
        """Construct all four head decoders sized by ``self.sizes``."""
        sizes: dict[str, int] = {
            "actions": self.sizes.all_actions,
            "observations": self.sizes.observations,
            "future_state": self.sizes.observations,
            "rewards": REWARD_OUTPUT_SIZE,
        }
        return {
            head: Decoder(self.config.model_hidden_size, size)
            for head, size in sizes.items()
        }

    def init(self, key: Array, feature_size: int) -> ModelParams:
        """Initialize all four encoders, decoders, and the reward-key network."""
        keys = dict(zip(HEADS, jax.random.split(key, len(HEADS)), strict=True))
        one = (
            jnp.zeros((1, 1, feature_size)),
            jnp.zeros((1, 1), bool),
            jnp.ones((1, 1), bool),
        )
        encoder = {
            head: self._encoder().init(
                jax.random.fold_in(head_key, 0), self._memory((1,)), *one
            )
            for head, head_key in keys.items()
        }
        embedding = jnp.zeros((1, self.config.embedding_size))
        decoder: dict[str, Tree] = {
            head: module.init(jax.random.fold_in(keys[head], 1), embedding)
            for head, module in self._decoders().items()
        }
        decoder["rewards"] = {
            "decoder": decoder["rewards"],
            "keys": RewardKeys(self.config.model_hidden_size).init(
                jax.random.fold_in(keys["rewards"], 2), jnp.zeros((1, 1))
            ),
        }
        return ModelParams(encoder, decoder)

    def _memory(self, shape: tuple[int, ...]) -> tuple[Array, Array]:
        """Zero ``(cell, hidden)`` memory for one LSTM encoder."""
        zero = jnp.zeros((*shape, self.config.model_hidden_size), jnp.float32)
        return zero, zero

    def initial_memory(self, shape: tuple[int, ...]) -> dict[str, tuple[Array, Array]]:
        """Return zero LSTM memories for all four heads."""
        return {head: self._memory(shape) for head in HEADS}

    def encode(
        self,
        encoder: Tree,
        memory: Tree,
        features: Array,
        resets: Array,
        valid: Array,
    ) -> tuple[Tree, Array]:
        """Run all four encoders as one vmapped pass and concatenate embeddings."""

        def stacked(tree: Tree) -> Tree:
            """Stack each head's leaves along axis 0 in ``HEADS`` order."""
            return jax.tree.map(_stack_leaves, *(tree[h] for h in HEADS))

        def run(weights: Tree, old: Tree) -> tuple[Tree, Array]:
            """Run one head's encoder over the sequence."""
            return cast(
                tuple[Tree, Array],
                self._encoder().apply(weights, old, features, resets, valid),
            )

        memories, outputs = jax.vmap(run)(stacked(encoder), stacked(memory))
        return (
            {
                head: jax.tree.map(itemgetter(index), memories)
                for index, head in enumerate(HEADS)
            },
            jnp.concatenate(list(outputs), axis=-1),
        )

    def loss(
        self, params: ModelParams, rows: ModelRows, key: Array
    ) -> tuple[Array, dict[str, Array]]:
        """Compute the sum of the four head losses and each individual loss."""
        _, joined = self.encode(
            params.encoder, rows.memory, rows.features, rows.resets, rows.valid
        )
        embeddings = dict(
            zip(HEADS, jnp.split(joined, len(HEADS), axis=-1), strict=True)
        )
        steps = rows.samples.shape[0]
        modeled = rows.modeled[:steps] & rows.samples[..., None]
        losses: dict[str, Array] = {
            "actions": action_loss(
                self._decode(params, "actions")(embeddings["actions"]),
                rows.actions[:steps],
                modeled,
                rows.samples,
            ),
            "observations": observation_loss(
                self._decoders()["observations"],
                params.decoder["observations"],
                embeddings["observations"],
                rows.observations[:steps],
                modeled,
                rows.samples,
            ),
            "future_state": self._future_state_loss(
                params, rows, embeddings["future_state"]
            ),
            "rewards": self._rewards_loss(params, rows, embeddings["rewards"], key),
        }
        return sum(losses.values(), jnp.asarray(0.0, dtype=rows.features.dtype)), {
            f"{head}_loss": losses[head] for head in HEADS
        }

    def _decode(self, params: ModelParams, head: str) -> Callable[[Array], Array]:
        """Return a callable running one head's decoder."""
        module, weights = self._decoders()[head], params.decoder[head]
        if head == "rewards":
            weights = weights["decoder"]

        def apply(embeddings: Array) -> Array:
            """Run this head's decoder."""
            return cast(Array, module.apply(weights, embeddings))

        return apply

    def _future_state_loss(
        self, params: ModelParams, rows: ModelRows, embeddings: Array
    ) -> Array:
        """Compute observation loss ``state_horizon`` steps ahead."""
        target_obs, modeled, samples = future_state_samples(
            rows, self.config.state_horizon
        )
        return observation_loss(
            self._decoders()["future_state"],
            params.decoder["future_state"],
            embeddings,
            target_obs,
            modeled,
            samples,
        )

    def _rewards_loss(
        self, params: ModelParams, rows: ModelRows, embeddings: Array, key: Array
    ) -> Array:
        """Compute InfoNCE loss between reward queries and summed-return keys."""
        summed = summed_horizon_rewards(rows, self.config.reward_horizon)
        keys = cast(
            Array,
            RewardKeys(self.config.model_hidden_size).apply(
                params.decoder["rewards"]["keys"], summed[..., None]
            ),
        )
        return _contrast(
            self._decode(params, "rewards")(embeddings),
            keys,
            rows.samples,
            self.config.contrastive_temperature,
            key,
        )


def mix_extra_param_count(
    config: MIXConfig,
    feature_size: int,
    sizes: GameSizes = MARL_BGS_SIZES,
    *,
    trunk_dim: int = 128,
) -> dict[str, int]:
    """Count all extra parameters MIX adds beyond the base PPO host.

    Parameters
    ----------
    config : MIXConfig
        MIX hyperparameters.
    feature_size : int
        Width of one agent's own encoder input.
    sizes : GameSizes, default=MARL_BGS_SIZES
        Modeled game dimensions.
    trunk_dim : int, default=128
        Post-memory torso width of the host actor and critic (for the bias-free
        joined linear projections).

    Returns
    -------
    dict[str, int]
        Parameter counts for ``encoder_params``, ``decoder_params``,
        ``gate_and_join_params``, ``execution_extra_params``, and
        ``total_extra_params``.
    """
    model = MIX(config, sizes)

    def _init_model(k: Array) -> ModelParams:
        return model.init(k, feature_size)

    def _init_gate(k: Array) -> Tree:
        return MixGate().init(k, jnp.zeros((1, model.output_size), jnp.float32))

    spec = jax.eval_shape(_init_model, jax.random.key(0))
    gate_spec = jax.eval_shape(_init_gate, jax.random.key(0))
    enc = sum(int(leaf.size) for leaf in jax.tree.leaves(spec.encoder))
    dec = sum(int(leaf.size) for leaf in jax.tree.leaves(spec.decoder))
    gate_only = sum(int(leaf.size) for leaf in jax.tree.leaves(gate_spec))
    actor_join = config.embedding_size * trunk_dim
    critic_join = config.embedding_size * trunk_dim
    return {
        "encoder_params": enc,
        "decoder_params": dec,
        "gate_and_join_params": gate_only + actor_join + critic_join,
        "execution_extra_params": enc + gate_only + actor_join,
        "total_extra_params": enc + dec + gate_only + actor_join + critic_join,
    }
