"""Protocol and data contracts for environment-free agent-modeling methods.

A method is one small frozen object called uniformly by training hosts:

- ``init``: initialize encoder weights (carried at execution) and decoder
  weights (training only).
- ``initial_memory`` and ``encode``: advance encoder memory and produce
  embeddings from an agent's own permitted inputs.
- ``loss``: compute training-only modeling losses on whole game sequences.

This module has no imports from ``marl_battlegrounds.core``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, Protocol, cast

from jax import Array

type Tree = Any


class GameSizes(NamedTuple):
    """Sizes of the game whose agents a modeling method predicts.

    Defaults match MARL-BattleGrounds Team Deathmatch (10 roster slots, 198
    categorical actions, 1,480-wide scaled observation targets). External
    environments pass their own sizes; no method code changes.

    Attributes
    ----------
    slots : int, default=10
        Total roster slots across both teams (Team A then Team B).
    actions : int, default=198
        Number of categorical actions per slot.
    observation : int, default=1480
        Width of one slot's scaled observation target vector.
    """

    slots: int = 10
    actions: int = 198
    observation: int = 1480

    @property
    def observations(self) -> int:
        """Total output width of a decoder predicting every slot's observation."""
        return self.slots * self.observation

    @property
    def all_actions(self) -> int:
        """Total output width of a decoder predicting every slot's action logits."""
        return self.slots * self.actions


MARL_BGS_SIZES = GameSizes()
"""Default Team Deathmatch sizes (10 slots, 198 actions, 1,480-d observations)."""


class JoinedSizes(NamedTuple):
    """Specification of what an agent model joins to a PPO host's post-memory torso.

    Attributes
    ----------
    actor : str
        Name of the actor's joined input: ``"agent_model"``, or
        ``"mix_experts"`` for MIX's gated mixture.
    actor_size : int
        Width of the vector supplied to the actor's joined input.
    critic_size : int
        Width of the vector supplied to the critic's ``"agent_model"`` input.
    """

    actor: str
    actor_size: int
    critic_size: int

    @property
    def gated(self) -> bool:
        """Whether the actor's gate mixes the embeddings before joining (MIX)."""
        return self.actor == "mix_experts"


class ModelParams(NamedTuple):
    """Separated encoder (execution + training) and decoder (training-only) weights."""

    encoder: Tree
    decoder: Tree


class ModelRows(NamedTuple):
    """Training sequences for one agent-model update, in Team A's own view.

    ``T`` steps train; target arrays carry ``K`` extra look-ahead steps
    (``model.lookahead``) when a method predicts future states or returns.

    Attributes
    ----------
    memory : Tree
        Encoder memory immediately before the first step, leaves ``(E, A, ...)``.
    features : Array
        Float32 ``(T, E, A, F)`` encoded own actor inputs.
    resets, valid : Array
        Bool ``(T, E, A)`` episode starts before a decision and real decisions.
    samples : Array
        Bool ``(T, E, A)`` rows whose agent was learning, active, and alive.
    observations : Array
        Float32 ``(T + K, E, S, O)`` scaled observation targets per roster slot.
    actions : Array
        Int32 ``(T + K, E, S)`` categorical action index per roster slot.
    modeled : Array
        Bool ``(T + K, E, A, S)`` slots each agent models (excluding self).
    present : Array
        Bool ``(T + K, E, S)`` active, living roster slots.
    rewards : Array
        Float32 ``(T + K, E, A)`` each Team A agent's host training reward.
    ended : Array
        Bool ``(T + K, E)`` whether the episode ended after the step.
    real : Array
        Bool ``(T + K, E)`` real decisions on every step including look-ahead.
    progress : Array
        Float32 scalar training progress in ``[0, 1]``.
    prepared : Tree, default=()
        Optional rollout-level targets produced by ``prepare``.
    """

    memory: Tree
    features: Array
    resets: Array
    valid: Array
    samples: Array
    observations: Array
    actions: Array
    modeled: Array
    present: Array
    rewards: Array
    ended: Array
    real: Array
    progress: Array
    prepared: Tree = ()


class PrepareInputs(NamedTuple):
    """Inputs handed to a method's optional once-per-rollout ``prepare`` hook.

    Attributes
    ----------
    params : ModelParams
        Weights before the update.
    rows : Callable
        Maps a 1-D array of game indices to those games' ``ModelRows``.
    blocks : Array
        Int32 ``(n, b)`` partition of all game indices into equal blocks.
    values : Callable
        Maps ``(T, B, A, K)`` joined inputs to the host critic's ``(T, B, A)``
        values before this update.
    ended, valid : Array
        Bool ``(T, B)`` episode-end and real-step masks.
    progress : Array
        Float32 scalar training progress in ``[0, 1]``.
    """

    params: ModelParams
    rows: Callable[[Array], ModelRows]
    blocks: Array
    values: Callable[[Array], Array]
    ended: Array
    valid: Array
    progress: Array


class AgentModelBase:
    """Shared default hooks for concrete ``AgentModel`` implementations.

    Attributes
    ----------
    config : Any
        Method-specific frozen configuration dataclass.
    sizes : GameSizes
        Modeled game dimensions.
    """

    config: Any
    sizes: GameSizes

    @property
    def learning_rate(self) -> float:
        """Adam learning rate for the encoder and decoder together."""
        return cast(float, self.config.model_learning_rate)

    @property
    def grad_norm_clip(self) -> float:
        """Global L2 gradient-norm clip threshold per clipping group."""
        return 0.5

    @property
    def adam_eps(self) -> float:
        """Adam denominator epsilon for the model optimizer."""
        return 1e-8

    @property
    def lookahead(self) -> int:
        """Number of future steps after a training step needed for targets."""
        return cast(int, self.config.lookahead)

    def minibatches(self, host_minibatches: int) -> int:
        """Number of optimizer steps per pass over a rollout."""
        return host_minibatches

    @property
    def sampled(self) -> bool:
        """Whether the embedding joined to the host is stochastically sampled."""
        return False

    def read_out(self, output: Array, noise: Array) -> Array:
        """Transform encoder output ``(..., K)`` into the host-joined vector."""
        del noise
        return output

    def trained(self, progress: Array) -> dict[str, Array]:
        """Optional per-clipping-group boolean mask controlling active updates."""
        del progress
        return {}

    def prepare(self, inputs: PrepareInputs, key: Array) -> Tree:
        """Optional once-per-rollout target preparation; returns ``()`` by default."""
        del inputs, key
        return ()


class AgentModel(Protocol):
    """Protocol implemented by every plug-in agent-modeling method."""

    @property
    def sizes(self) -> GameSizes:
        """Modeled game dimensions."""
        ...

    @property
    def joined_sizes(self) -> JoinedSizes:
        """Joined actor/critic block specification."""
        ...

    @property
    def sampled(self) -> bool:
        """Whether the host-joined output is stochastically sampled."""
        ...

    def read_out(self, output: Array, noise: Array) -> Array:
        """Transform encoder output into the host-joined vector."""
        ...

    def trained(self, progress: Array) -> dict[str, Array]:
        """Optional per-clipping-group training mask."""
        ...

    def prepare(self, inputs: PrepareInputs, key: Array) -> Tree:
        """Optional once-per-rollout target preparation."""
        ...

    @property
    def learning_rate(self) -> float:
        """Adam learning rate for the model optimizer."""
        ...

    @property
    def grad_norm_clip(self) -> float:
        """Global L2 gradient-norm clip threshold per clipping group."""
        ...

    @property
    def adam_eps(self) -> float:
        """Adam denominator epsilon for the model optimizer."""
        ...

    @property
    def parts(self) -> tuple[str, ...]:
        """Metric names returned alongside the scalar loss."""
        ...

    @property
    def lookahead(self) -> int:
        """Future look-ahead steps required by target construction."""
        ...

    def minibatches(self, host_minibatches: int) -> int:
        """Optimizer steps per epoch given ``host_minibatches``."""
        ...

    def clip_labels(self) -> ModelParams:
        """Prefix pytree naming each parameter leaf's gradient-clipping group."""
        ...

    def init(self, key: Array, feature_size: int) -> ModelParams:
        """Initialize encoder and decoder weights for width ``feature_size``."""
        ...

    def initial_memory(self, shape: tuple[int, ...]) -> Tree:
        """Return zero encoder memory for leading axes ``shape``."""
        ...

    def encode(
        self,
        encoder: Tree,
        memory: Tree,
        features: Array,
        resets: Array,
        valid: Array,
    ) -> tuple[Tree, Array]:
        """Run the encoder over ``(T, ..., F)`` sequences."""
        ...

    def loss(
        self, params: ModelParams, rows: ModelRows, key: Array
    ) -> tuple[Array, dict[str, Array]]:
        """Return scalar modeling loss and per-part metric dictionary."""
        ...
