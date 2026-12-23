"""Join compact training collection to the shared PPO updates.

init_learner owns host setup. build_ppo_batch applies the separate collection-time
critic, and update_learner accepts a completed collection block or returns a
sticky failure. Current actor variables have one persistent owner in collection
history. Critic variables, optimizers and memory never enter an actor System.
The numerical helpers support jit and write no files. Checkpoint validation is
host-only; this module starts no training loop, validation run or recording.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache, partial
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from marl_battlegrounds._task_settings import TaskName
from marl_battlegrounds.baselines.actions import (
    NUM_ACTIONS,
    categorical_action_mask,
    encode_actions,
)
from marl_battlegrounds.baselines.agent_models.config import AgentModelConfig
from marl_battlegrounds.baselines.agent_models.hosts import (
    ModelMemory,
    final_model_output,
    init_model,
    init_tail,
    join_variables,
    joined_sizes,
    make_agent_model,
    make_model_ppo_system,
    model_batch,
    model_metric_names,
    model_spec,
    split_variables,
    update_model,
)
from marl_battlegrounds.baselines.agent_models.interface import JoinedSizes
from marl_battlegrounds.baselines.config import (
    DEFAULT_PPO_CONFIG,
    PPOConfig,
    validate_ppo_batch_size,
)
from marl_battlegrounds.baselines.inputs import (
    TRAINING_STATE_FEATURE_SIZES,
    encode_actor_inputs,
    spawn_frame_flag,
    team_obstacle_partners,
    training_state_schema,
)
from marl_battlegrounds.baselines.ppo import (
    HIDDEN_SIZE,
    FeedForwardValueNet,
    PPOBatch,
    PPOLearningOutputs,
    PPOMetrics,
    PPOTrainState,
    RecurrentValueNet,
    ValueNormState,
    _actor_groups,  # pyright: ignore[reportPrivateUsage]
    _check_value_norm,  # pyright: ignore[reportPrivateUsage]
    _critic_network_values,  # pyright: ignore[reportPrivateUsage]
    _denormalize_values,  # pyright: ignore[reportPrivateUsage]
    _model_blocks,  # pyright: ignore[reportPrivateUsage]
    _owned_ppo_batch,  # pyright: ignore[reportPrivateUsage]
    initialize_ppo,
    is_recurrent_method,
    make_ppo_system,
    update_ppo,
    uses_local_critic,
    validate_ppo_method,
)
from marl_battlegrounds.core.types import (
    AGENT_FEATURE_CLASS_ID,
    NUM_MOVE_ACTIONS,
    NUM_TARGET_ACTIONS,
    NUM_ULTIMATE_ACTIONS,
    TASK_MODE_OUTCOME_DRAW,
    TASK_MODE_OUTCOME_TEAM_A_WIN,
    TASK_MODE_OUTCOME_TEAM_B_WIN,
    ActionMask,
)
from marl_battlegrounds.evaluation.policy_execution import Policy, System
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.input import (
    Observations,
    build_team_actor_input,
    mirror_team_view,
)
from marl_battlegrounds.training._compilation import (
    _place_training_state,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.training._content import PreparedTrainingContent
from marl_battlegrounds.training._continuation_schedules import (
    LearnerContinuation,
    continuation_config,
    schedule_continuation,
)

# These package-private guards keep collection's lifecycle and restore rules
# with their existing owner.
# pyright: reportPrivateUsage=false
from marl_battlegrounds.training.collection import (
    TrainingCarry,
    TrainingCollection,
    TrainingRollout,
    _failed,  # pyright: ignore[reportPrivateUsage]
    _validate_training_continuation,  # pyright: ignore[reportPrivateUsage]
    init_training_collection,
    learner_memory,
)
from marl_battlegrounds.training.config import (
    _check_happo_rosters,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.training.curriculum import TrainingSchedule
from marl_battlegrounds.training.opponents import (
    SnapshotEvent,
    opponent_counter_row,
    refresh_opponents,
)
from marl_battlegrounds.training.shaping import RewardFunction

type Tree = Any

LEARNER_KEY_SCHEMA_VERSION = 1
MODEL_INITIALIZATION_TAG = 0x4D415050
SHUFFLE_ROOT_TAG = 0x50504F55
AGENT_MODEL_INITIALIZATION_TAG = 0x414D4F44
AGENT_MODEL_SHUFFLE_TAG = 0x414D5348
AGENT_MODEL_BOOTSTRAP_TAG = 0x414D4253

LEARNER_ERROR_NONE = 0
LEARNER_ERROR_COLLECTION = 1
LEARNER_ERROR_BOUNDARY = 2
LEARNER_ERROR_NONFINITE_BATCH = 3
LEARNER_ERROR_ACTION = 4
LEARNER_ERROR_NONFINITE_UPDATE = 5
LEARNER_ERROR_HISTORY = 6
_MAX_COUNT = int(np.iinfo(np.int32).max)


class LearnerState(NamedTuple):
    """Keep one complete numerical PPO boundary with one current actor tree.

    Attributes
    ----------
    carry : TrainingCarry
        Complete collection state. carry.history.current_variables is the only
        current actor tree. Its environment is the true successor before reset.
    critic_params, actor_opt_state, critic_opt_state : PyTree
        Separate critic Flax variables and actor/critic Optax states. Their
        shapes and dtypes match initialize_ppo for the configured update.
    critic_memory : Array or tuple
        Float32 (B,5,128) carry before the next real decision. A bootstrap-only
        critic call never advances this stored memory. Feedforward uses ().
    shuffle_root : Array
        Scalar typed Threefry key derived from the collection root with
        SHUFFLE_ROOT_TAG. Each real update folds in its next update index.
    completed_updates : Array
        Nonnegative int32 scalar, equal to carry.history.current_update. At an
        accepted boundary, history.last_refresh_rounds equals progress.rounds.
    failed, failure_reason : Array
        Sticky scalar bool and int32 reason. Zero means no failure; 1 collection,
        2 boundary/count mismatch, 3 nonfinite batch, 4 invalid behavior action,
        5 nonfinite update, and 6 rejected history publication. Failed states
        must not be used for further collection or saved as usable checkpoints.
    value_norm : ValueNormState or None
        Three shared critic statistics when enabled, otherwise None. They belong
        to the accepted update boundary and roll back with all other learner state.
    model_state : PyTree, default=()
        Optional partner-modeling training state (``ModelTrainState`` for
        POAM/MIX), or ``()`` when disabled.

    Notes
    -----
    This immutable PyTree contains no host descriptor, saved rollout, expanded
    actor features or duplicate actor variables. Arrays stay dynamic under jit.
    """

    carry: TrainingCarry
    critic_params: Tree
    actor_opt_state: Tree
    critic_opt_state: Tree
    critic_memory: Tree
    shuffle_root: Array
    completed_updates: Array
    failed: Array
    failure_reason: Array
    value_norm: ValueNormState | None = None
    model_state: Tree = ()


class UpdateSummary(NamedTuple):
    """Hold small sums and counts from one accepted real prefix.

    PPO fills it for each learned update; QMIX fills it for every accepted
    block, including warmup blocks that store rows without learning; PQN-VDN
    fills it for every nonempty block, including initial random chunks and
    rejected blocks, whose summary is kept for diagnosis.

    task_reward_sum is float32 native reward summed over valid owned Team A rows;
    active_samples is its int32 denominator. shaping_reward_sum is float32
    summed once per valid game; real_transitions is its int32 denominator.
    live_actor_decisions counts valid owned living Team A rows once. These
    counts do not include repeated PPO epochs. These five fields are scalar.
    stage_completed is int32 (17,3) finished-game counts in Team A win/draw/loss
    order, grouped by the producing game's reset-time stage. stage_score_sums is
    int32 (17,2) summed Team A/B final scores; stage_length_sum is int32 (17,)
    summed completed-game lengths. stage_k20_count is int32 (17,) counting
    completed games where either team reached 20 points. Continuing games and
    padding contribute nothing to these four completion tables. Existing
    collection progress owns actual live decisions and exposure per stage.

    per_member_completed is int32 (R,3) win/draw/loss counts and
    per_member_score_sums is int32 (R,2) native final point totals, in collection
    opponent-row order. Only real completed games count. Accumulate both on
    the host so lifetime totals do not overflow device int32.

    per_member_length_sum is int32 (R,) summed completed-game lengths. The
    optional default supports older manually constructed summaries; all learner
    results fill it. PPO also fills used_policy_by_source/used_value_by_source
    int32 (source bank,) and used_policy_by_opponent/used_value_by_opponent
    int32 (R,). They count optimizer-used actor/value samples, including every
    epoch. Minibatches partition samples and do not add another multiplier.
    Non-PPO and collection-only summaries leave these four fields None.

    custom_reward_sum is a separate float32 sum over valid owned active slots,
    or None when custom rewards are disabled. Native task rewards remain separate.

    Empty or rejected updates return zeros; UpdateResult.performed decides
    whether these are observations. Accumulate whole-run counts as host integers.
    """

    task_reward_sum: Array
    shaping_reward_sum: Array
    active_samples: Array
    live_actor_decisions: Array
    real_transitions: Array
    stage_completed: Array
    stage_score_sums: Array
    stage_length_sum: Array
    stage_k20_count: Array
    per_member_completed: Array
    per_member_score_sums: Array
    custom_reward_sum: Array | None = None
    per_member_length_sum: Array | None = None
    used_policy_by_source: Array | None = None
    used_value_by_source: Array | None = None
    used_policy_by_opponent: Array | None = None
    used_value_by_opponent: Array | None = None


class UpdateResult(NamedTuple):
    """Return one fixed-shape update result for success, empty and failure paths.

    performed is scalar bool and is True only after a nonempty accepted update.
    metrics is PPOMetrics with (epochs,minibatches) leaves. failed/reason mirror
    the returned LearnerState. snapshot is the existing fixed SnapshotEvent;
    its created flag describes a history capture, not whether learning occurred.
    summary contains unrepeated experience sums/counts. model_metrics holds
    optional scalar training diagnostics returned by an active agent model
    (empty dict when none is active). Absent updates use zero
    metric/summary payloads and an absent snapshot. Report these measurements as
    missing when performed is False. All branches retain identical JAX structure.
    """

    performed: Array
    metrics: PPOMetrics
    failed: Array
    failure_reason: Array
    snapshot: SnapshotEvent
    summary: UpdateSummary
    model_metrics: dict[str, Array] = {}  # noqa: RUF012 - never changed in place


def _cond[T](predicate: Array, yes: Callable[[None], T], no: Callable[[None], T]) -> T:
    """Keep static type information around JAX's same-tree conditional branches."""
    return cast(T, jax.lax.cond(predicate, yes, no, None))


def _array(value: Array, shape: tuple[int, ...], dtype: object, name: str) -> None:
    """Reject a leaf whose static shape or dtype differs from its named contract."""
    if value.shape != shape or value.dtype != dtype:
        raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")


def _memory_shape(memory: Tree, games: int, method: str, name: str) -> None:
    """Check a method's recurrent float32 (B,5,128) carry or empty tuple.

    games is B and name labels shape errors. All inputs are static metadata or
    shape-bearing leaves. Raise ValueError for mismatches without device reads.
    """
    if is_recurrent_method(method):
        if not hasattr(memory, "shape"):
            raise ValueError(f"{name} must be a recurrent array")
        _array(memory, (games, 5, HIDDEN_SIZE), jnp.float32, name)
    elif not isinstance(memory, tuple) or len(cast(tuple[Tree, ...], memory)) != 0:
        raise ValueError(f"{name} must be an empty tuple for feedforward PPO")


def _host_memory(memory: Tree) -> Tree:
    """Return the host's own memory, without a model encoder's when there is one."""
    return memory.host if isinstance(memory, ModelMemory) else memory


def _host_variables(variables: Tree, agent_model: AgentModelConfig | None) -> Tree:
    """Return the host's own actor weights, without a model encoder's."""
    return variables if agent_model is None else split_variables(variables)[0]


def _state_shapes(state: LearnerState, *, method: str = "mappo") -> int:
    """Check fixed learner memory/key/count shapes and return its game count.

    This uses only static metadata and supports jit. Numerical values and the
    network/optimizer trees are checked at their separate setup/update boundaries.
    method is the static PPO choice and defaults to recurrent MAPPO.
    """
    games = state.carry.state.episode_id.shape[0]
    for name, memory in (
        ("Actor memory", _host_memory(learner_memory(state.carry))),
        ("Critic memory", state.critic_memory),
    ):
        _memory_shape(memory, games, method, name)
    for name in ("completed_updates", "failure_reason"):
        _array(getattr(state, name), (), jnp.int32, name)
    _array(state.failed, (), jnp.bool_, "failed")
    if (
        state.shuffle_root.shape != ()
        or str(jax.random.key_impl(state.shuffle_root)) != "threefry2x32"
    ):
        raise ValueError("Learner shuffle_root must be one typed Threefry key")
    return games


def _rollout_shapes(
    state: LearnerState, rollout: TrainingRollout, *, method: str = "mappo"
) -> tuple[int, int]:
    """Check static PPO rollout leaves before tracing critic or update work.

    Require positive output capacity, the method's critic features and the existing
    PPOLearningOutputs record, with TarMAC's (T,B,5,5) Boolean sender masks
    for "tarmac" and none for other methods. A centralized critic's rows and
    final state carry
    one training-state schema's width (920 or 973), the same in both; the run's
    own schema is checked where the learner is set up and validated.
    Real-prefix length remains a numerical guard.
    Return (capacity, games); these are structural Python integers.
    """
    games = _state_shapes(state, method=method)
    rows = rollout.transitions
    if rows.valid.ndim != 2 or rows.valid.shape[1] != games or rows.valid.shape[0] < 1:
        raise ValueError("PPO rollout needs positive (T,B) capacity")
    length = rows.valid.shape[0]
    if not isinstance(rows.learning_outputs, PPOLearningOutputs):
        raise TypeError("PPO collection must return PPOLearningOutputs")
    if uses_local_critic(method):
        if rows.training_state is not None or rollout.final_training_state is not None:
            raise ValueError("IPPO collection must omit physical training state")
    else:
        if rows.training_state is None or rollout.final_training_state is None:
            raise ValueError("MAPPO collection must enable collect_training_state")
        width = rows.training_state.shape[-1]
        if width not in TRAINING_STATE_FEATURE_SIZES.values():
            raise ValueError(
                f"training_state has {width} features, not a training-state "
                "schema's width (920 or 973)"
            )
        _array(
            rows.training_state, (length, games, width), jnp.float32, "training_state"
        )
        _array(
            rollout.final_training_state,
            (games, width),
            jnp.float32,
            "final_training_state",
        )
    _memory_shape(_host_memory(rollout.initial_memory), games, method, "initial_memory")
    _array(rollout.real_steps, (), jnp.int32, "real_steps")
    for name in ("valid", "episode_start", "ended"):
        _array(getattr(rows, name), (length, games), jnp.bool_, name)
    for name in ("active", "alive"):
        _array(getattr(rows, name), (length, games, 5), jnp.bool_, name)
    for name in ("final_active", "final_alive"):
        _array(getattr(rollout, name), (games, 5), jnp.bool_, name)
    if rollout.final_learner_active is not None:
        _array(
            rollout.final_learner_active, (games, 5), jnp.bool_, "final_learner_active"
        )
    _array(rollout.final_ended, (games,), jnp.bool_, "final_ended")
    _array(rows.task_rewards, (length, games, 5), jnp.float32, "task_rewards")
    if rows.learner_active is not None:
        _array(rows.learner_active, (length, games, 5), jnp.bool_, "learner_active")
    if rows.custom_rewards is not None:
        _array(rows.custom_rewards, (length, games, 5), jnp.float32, "custom_rewards")
    _array(rows.shaping_reward, (length, games), jnp.float32, "shaping_reward")
    _array(
        rows.learning_outputs.action_indices, (length, games, 5), jnp.int32, "actions"
    )
    _array(
        rows.learning_outputs.log_prob, (length, games, 5), jnp.float32, "old_log_prob"
    )
    senders = rows.learning_outputs.sender_mask
    if (senders is None) == (method == "tarmac"):
        raise ValueError(
            "TarMAC collection must return sender masks; other methods return none"
        )
    if senders is not None:
        _array(senders, (length, games, 5, 5), jnp.bool_, "sender_mask")
    _array(rows.learner_update, (length, games), jnp.int32, "learner_update")
    for head in rows.actions:
        _array(head, (length, games, 10), jnp.int32, "native action")
    return length, games


def _model_output_shapes(
    outputs: PPOLearningOutputs, sizes: JoinedSizes | None, length: int, games: int
) -> None:
    """Check the model outputs a rollout's actors read against their method's sizes."""
    expected = {
        "model_output": None if sizes is None else sizes.actor_size,
        "critic_output": sizes.critic_size
        if sizes is not None and sizes.gated
        else None,
    }
    for name, size in expected.items():
        value = getattr(outputs, name)
        if size is None:
            if value is not None:
                raise ValueError(f"This run's collection returns no {name}")
        else:
            if value is None:
                raise ValueError(f"This run's collection must return {name}")
            _array(value, (length, games, 5, size), jnp.float32, name)


def _inexact_finite_checks(tree: Tree) -> list[Array]:
    """Return one scalar on-device finite flag per inexact numerical leaf."""
    return [
        jnp.all(jnp.isfinite(value))
        for value in jax.tree.leaves(tree)
        if jnp.issubdtype(value.dtype, jnp.inexact)
    ]


def _finite(tree: Tree) -> Array:
    """Reduce inexact numerical leaves to one on-device finite flag.

    Integer, Boolean and key leaves need no finite check. No arrays are copied
    to the host; callers separately check their shapes and count/key contracts.
    """
    checks = _inexact_finite_checks(tree)
    return jnp.all(jnp.stack(checks)) if checks else jnp.bool_(True)


def _all_inexact_finite(tree: Tree) -> bool:
    """Return True when every floating-point leaf in tree is finite on the host.

    Parameters
    ----------
    tree : PyTree
        Learner boundary pytree, which may hold thousands of frozen opponent
        and partner weight arrays.

    Returns
    -------
    bool
        True when every inexact array leaf contains only finite values.

    Notes
    -----
    Evaluates per-leaf reductions eagerly followed by one batched host transfer
    so save/restore boundary admission never compiles a monolithic
    multi-thousand-node CUDA graph over frozen opponent and partner pools.
    """
    return all(bool(ok) for ok in jax.device_get(_inexact_finite_checks(tree)))


def _saved_numbers_valid(state: Any) -> bool:  # noqa: ANN401 - three learners' states.
    """Check every floating-point number a learner saves or restores, on the host.

    Parameters
    ----------
    state : LearnerState, QMIXLearnerState or PQNLearnerState
        Complete learner boundary, with its collection carry in ``state.carry``.

    Returns
    -------
    bool
        True when the frozen opponents' and partners' own variables hold no NaN and
        every other floating-point leaf is finite.

    Notes
    -----
    A frozen method may keep infinities in its variables on purpose: the scripted
    teams' route tables store "no path" as an infinite walk. Training never changes
    these variables.
    """
    frozen = ("pinned_opponent", "partner_values", "frozen_host_values")
    rest = state._replace(carry=state.carry._replace(**dict.fromkeys(frozen, ())))
    has_nan = [
        jnp.any(jnp.isnan(value))
        for value in jax.tree.leaves([getattr(state.carry, name) for name in frozen])
        if jnp.issubdtype(value.dtype, jnp.inexact)
    ]
    return _all_inexact_finite(rest) and not any(jax.device_get(has_nan))


def _saved_boundary_valid(state: LearnerState) -> bool:
    """Check saved numbers and value-normalization invariants on the host.

    Parameters
    ----------
    state : LearnerState
        Complete PPO learner boundary to admit before saving or after loading.

    Returns
    -------
    bool
        True when _saved_numbers_valid accepts every number and any enabled
        value-normalization statistics satisfy their nonnegativity and
        zero-weight invariants.

    Notes
    -----
    Saved normalization statistics must have nonnegative mean-square and a
    weight between zero and one. Zero weight means no samples, so both sums
    must also be zero. Shapes are checked separately before this call.
    """
    if not _saved_numbers_valid(state):
        return False
    norm = state.value_norm
    if norm is not None:
        mean, mean_sq, weight = jax.device_get(
            (norm.running_mean, norm.running_mean_sq, norm.debiasing_term)
        )
        m_val, ms_val, w_val = float(mean), float(mean_sq), float(weight)
        if not (
            ms_val >= 0.0
            and 0.0 <= w_val <= 1.0
            and (w_val > 0.0 or (m_val == 0.0 and ms_val == 0.0))
        ):
            return False
    return True


def _ppo_state(
    state: LearnerState, ppo: PPOConfig = DEFAULT_PPO_CONFIG
) -> PPOTrainState:
    """Borrow the current actor/critic trees for one temporary PPO update."""
    return PPOTrainState(
        _host_variables(state.carry.history.current_variables, ppo.agent_model),
        state.critic_params,
        state.actor_opt_state,
        state.critic_opt_state,
        state.value_norm,
    )


@lru_cache(maxsize=16)
def _ppo_spec(ppo: PPOConfig, method: str, training_state_schema: int) -> PPOTrainState:
    """Trace the known initializer once per static config to obtain safe leaf specs."""
    return cast(
        PPOTrainState,
        jax.eval_shape(
            partial(
                initialize_ppo,
                config=ppo,
                method=method,
                training_state_schema=training_state_schema,
                joined_sizes=joined_sizes(ppo.agent_model),
            ),
            jax.random.key(0),
        ),
    )


def init_learner(
    *,
    schedule: TrainingSchedule,
    seed: int = 42,
    initial_actor: Tree | None = None,
    ppo: PPOConfig = DEFAULT_PPO_CONFIG,
    method: str = "mappo",
    prepared: PreparedTrainingContent | None = None,
    shaping: bool = False,
    shaping_coefficient: float = 0.01,
    shaping_mode: str = "potential",
    reward: RewardFunction | None = None,
    reward_identity: dict[str, object] | None = None,
    metrics: str = "priority",
    recording: bool = False,
    pinned_opponent_share: float = 0.0,
    pinned_opponent: System | Policy | str | None = None,
    keep_past: int = 20,
    history_capture_capacity: int = 20,
    minimum_capture_rounds: int = 1,
    capture_interval_rounds: int = 0,
    opponent_population: Mapping[str, System | Policy | str] | None = None,
    opponent_selection: Mapping[str, float] | Sequence[str] | None = None,
    learner_slots: tuple[int, ...] | Mapping[tuple[int, ...], float] | None = None,
    partner_population: Mapping[str, System | Policy | str] | None = None,
    partner_selection: Mapping[str, float] | Sequence[str] | None = None,
    task: TaskName = "tdm",
) -> tuple[TrainingCollection, LearnerState]:
    """Initialize one untrained PPO learner and its verified collection setup.

    Parameters
    ----------
    schedule : TrainingSchedule
        Checked exact budget and positive even batch from make_training_schedule.
        Recurrent B must be divisible by groups*minibatches. Feedforward B must
        be divisible by groups, and rollout_length*B by groups*minibatches.
    seed : int, default=42
        Python run seed, excluding bool. Collection retains its own unchanged
        streams. Version-1 model/shuffle tags derive separate learner keys.
    ppo : PPOConfig, default=DEFAULT_PPO_CONFIG
        Static donor update settings, including the actor's input scale and
        spawn frame, which the actor System and every update then share. The
        default's frame is "left".
        Counters and per-minibatch sample counts must fit int32 for the
        complete scheduled run.
    method : {"mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac"}, \
default="mappo"
        Static actor/critic choice. IPPO uses only local critic inputs and omits
        physical-state collection. Feedforward methods keep empty actor/critic
        memory and require T*B, rather than B, divisible by groups*minibatches.
    initial_actor : numerical actor tree or None, default=None
        Compatible actor weights copied into a fresh learner before history is
        initialized. PPO takes actor parameters; QMIX takes online Q parameters
        (also used for its targets); PQN takes parameters and running statistics.
        Critic, mixer, optimizer, memory and counters start fresh. Initial
        exploration and collection keep this method's normal rules. Loaded arrays
        and fresh learner arrays receive one device placement before return;
        already resident buffers are reused.
    prepared : PreparedTrainingContent or None, default=None
        Existing verified content, or None to perform the collection preflight.
    shaping : bool, default=False
        Enable the chosen team reward adjustment. Potential uses ppo.gamma.
    shaping_coefficient : float, default=0.01
        Nonnegative finite weight checked by the existing shaping authority.
    shaping_mode : {"potential", "score_delta"}, default="potential"
        Fixed training reward method, used when shaping is enabled. Potential
        preserves the discounted task objective. Score_delta rewards the team's
        new points minus the enemy's new points (a Red Zone death gives 2
        points, any other death 1), including at a real ending, and changes
        that objective.
    reward, reward_identity : callable and dict or None, defaults=None
        Optional pure training reward and its saved identity. Forwarded to
        init_training_collection; None skips callback work and extra storage.
    metrics : str, default="priority"
        Collection metrics mode: "priority" or "none".
    recording : bool, default=False
        Retain numerical recording starts for a later caller-owned writer.
    pinned_opponent_share : float, default=0.0
        Static probability, within [0, 0.8], that a reset lane meets the pinned
        first-update actor outside rotating history. Zero keeps the existing 80/20
        self-play recipe. A positive share needs a schedule built with
        early_history_capture=True; the collection setup checks that pairing.
    pinned_opponent : System, Policy, str or None, default=None
        Named method that plays slot-0 lanes instead of the first-update actor;
        passed unchanged to init_training_collection, which documents the
        accepted forms. None keeps the self-play recipe above.

    keep_past, history_capture_capacity : int, defaults=20, 20
        Rolling copy count and maximum stable capture count. See
        init_training_collection for storage and counter meanings.
    minimum_capture_rounds, capture_interval_rounds : int, defaults=1, 0
        Minimum actual capture gap and optional recurring gap. The public runner
        checks the maximum game horizon and passes it as the minimum.

    opponent_population, opponent_selection : mapping, sequence or None
        Named frozen Systems and future-game shares or exact repeating order.
        Forwarded to init_training_collection; None keeps the existing recipe.
        Open member resources around setup and training, as public train does.

    learner_slots : tuple[int, ...] or mapping or None, default=None
        Physical Team A slots trained by this learner, or a mapping from slot
        subsets to shares, drawn per game. None owns all slots.
    partner_population, partner_selection : mapping, sequence or None
        Frozen named partners and their future-game shares or repeating order.
        Forwarded to init_training_collection with learner_slots.
    task : str, default="tdm"
        The run's mode name, as TrainConfig.task holds it. A centralized
        critic's input width follows its training-state schema (920 features
        for "tdm", 973 for other modes), and the collection keeps the task.

    Returns
    -------
    tuple[TrainingCollection, LearnerState]
        Stable host descriptor and dynamic numerical update-0 state. Critic
        memory and optimizer counters are zero; the history has no snapshots.

    Raises
    ------
    TypeError, ValueError
        Setup types, batch divisibility, counter capacity, verified content or
        the existing collection/shaping input contracts are invalid, or method is
        "happo" with parameter_sharing "class" and one of the schedule's "system"
        rosters repeats a class, whose second agent would never train.

    Notes
    -----
    Requires the training extra. Host setup performs content checks, allocation,
    network initialization and reset, but no actor decision or learner update.
    It opens no writer and saves no artifact. Reuse the returned descriptor.
    """
    if not isinstance(cast(object, schedule), TrainingSchedule) or not isinstance(
        cast(object, ppo), PPOConfig
    ):
        raise TypeError("Learner setup requires TrainingSchedule and PPOConfig")
    if type(seed) is not int:
        raise TypeError("Learner seed must be a Python integer")
    games = schedule.num_envs
    method = validate_ppo_method(method)
    _check_happo_rosters(method, ppo, schedule.curriculum)
    validate_ppo_batch_size(games, ppo, method=method)
    updates = (
        int(schedule.arrays.total_rounds) + ppo.rollout_length - 1
    ) // ppo.rollout_length
    if (
        updates * ppo.epochs * ppo.minibatches > _MAX_COUNT
        or ppo.rollout_length * games * 5 > _MAX_COUNT
    ):
        raise ValueError("Learner optimizer or block sample counts exceed int32")
    root = jax.random.key(seed, impl="threefry2x32")
    initialized = initialize_ppo(
        jax.random.fold_in(root, MODEL_INITIALIZATION_TAG),
        ppo,
        method=method,
        training_state_schema=training_state_schema(task),
        joined_sizes=joined_sizes(ppo.agent_model),
    )
    if ppo.agent_model is not None and initial_actor is not None:
        raise ValueError("An agent model cannot start from an initial actor's weights")
    if (
        ppo.hypermarl is not None
        and ppo.hypermarl.enabled
        and initial_actor is not None
    ):
        raise ValueError("HyperMARL cannot start from an initial actor's weights")
    if initial_actor is not None:
        from marl_battlegrounds.training.checkpoints import initial_actor_variables

        initialized = initialized._replace(
            actor_params=initial_actor_variables(
                initial_actor, initialized.actor_params
            )
        )
    actor_variables = initialized.actor_params
    model_state: Tree = ()
    if ppo.agent_model is None:
        actor = make_ppo_system(
            actor_variables,
            method=method,
            input_scale=ppo.input_scale,
            spawn_frame=ppo.spawn_frame,
            parameter_sharing=ppo.parameter_sharing,
            messages=ppo.messages,
            hypermarl=ppo.hypermarl,
        )
    else:
        encoder, model_state = init_model(
            jax.random.fold_in(root, AGENT_MODEL_INITIALIZATION_TAG),
            make_agent_model(ppo.agent_model),
            budget=schedule.arrays.total_rounds,
        )
        actor_variables = join_variables(actor_variables, encoder)
        actor = make_model_ppo_system(
            actor_variables, config=ppo, agent_model=ppo.agent_model, method=method
        )
    collection, carry = init_training_collection(
        actor,
        actor_variables,
        schedule=schedule,
        seed=seed,
        prepared=prepared,
        shaping=shaping,
        discount=ppo.gamma,
        coefficient=shaping_coefficient,
        shaping_mode=shaping_mode,
        reward=reward,
        reward_identity=reward_identity,
        collect_training_state=not uses_local_critic(method),
        metrics=metrics,
        recording=recording,
        pinned_opponent_share=pinned_opponent_share,
        pinned_opponent=pinned_opponent,
        keep_past=keep_past,
        history_capture_capacity=history_capture_capacity,
        minimum_capture_rounds=minimum_capture_rounds,
        capture_interval_rounds=capture_interval_rounds,
        opponent_population=opponent_population,
        opponent_selection=opponent_selection,
        learner_slots=learner_slots,
        partner_population=partner_population,
        partner_selection=partner_selection,
        task=task,
    )
    state = LearnerState(
        carry,
        initialized.critic_params,
        initialized.actor_opt_state,
        initialized.critic_opt_state,
        jnp.zeros((games, 5, HIDDEN_SIZE), jnp.float32)
        if is_recurrent_method(method)
        else (),
        jax.random.fold_in(root, SHUFFLE_ROOT_TAG),
        jnp.int32(0),
        jnp.bool_(False),
        jnp.int32(LEARNER_ERROR_NONE),
        initialized.value_norm,
        model_state._replace(
            tail=init_tail(
                make_agent_model(ppo.agent_model),
                carry.observations,
                (games, 5),
            )
        )
        if ppo.agent_model is not None
        else model_state,
    )
    _state_shapes(state, method=method)
    state = _place_training_state(state, sharding=state.carry.root_key.sharding)
    return collection, state


def _actor_view_critic_values(
    params: Tree,
    memory: Tree,
    observations: Observations,
    action_mask: ActionMask,
    episode_start: Array,
    valid: Array,
    *,
    ppo: PPOConfig,
    method: str,
    training_state: Array | None = None,
    model_output: Array | None = None,
) -> tuple[Tree, Array]:
    """Stream critic values that read each actor's own view, one time row at a time."""
    games = valid.shape[1]
    active_hyper = (
        ppo.hypermarl if (ppo.hypermarl is not None and ppo.hypermarl.enabled) else None
    )

    def row(
        carry: Tree,
        data: tuple[Observations, ActionMask, Array, Array, Array | None, Array | None],
    ) -> tuple[Tree, Array]:
        """Read a real decision row with independent critic memory."""
        compact, mask, starts, present, physical, output = data

        def apply(_: None) -> tuple[Tree, Array]:
            """Expand only this row's permitted inputs and apply its saved frame."""
            actors = jax.vmap(build_team_actor_input, in_axes=(0, None))(compact, 0)
            class_ids = (
                _actor_groups(actors, "class")[None]
                if active_hyper is not None
                else None
            )
            if ppo.spawn_frame != "world":
                actors, _frame_mask = mirror_team_view(
                    actors,
                    mask,
                    spawn_frame_flag(actors, ppo.spawn_frame),
                    obstacle_partners=team_obstacle_partners(actors),
                )
            features = encode_actor_inputs(actors)
            critic, own = (features, None) if physical is None else (physical, features)
            live = jnp.broadcast_to(present[:, None], (games, 5))
            if is_recurrent_method(method):
                resets = jnp.broadcast_to(starts[:, None], (games, 5))
                after, values = cast(
                    tuple[Array, Array],
                    RecurrentValueNet(
                        input_scale=ppo.input_scale, hypermarl=active_hyper
                    ).apply(
                        params,
                        carry,
                        critic[None],
                        resets[None],
                        live[None],
                        None if own is None else own[None],
                        _model_blocks(None if output is None else output[None]),
                        class_ids=class_ids,
                    ),
                )
                return after, jnp.where(live, values[0], 0.0)
            values = cast(
                Array,
                FeedForwardValueNet(input_scale=ppo.input_scale).apply(
                    params, critic, own, _model_blocks(output)
                ),
            )
            return (), jnp.where(live, values, 0.0)

        return _cond(
            jnp.any(present),
            apply,
            lambda _: (carry, jnp.zeros((games, 5), jnp.float32)),
        )

    return jax.lax.scan(
        row,
        memory,
        (
            observations,
            action_mask,
            episode_start,
            valid,
            training_state,
            model_output,
        ),
    )


def _feedforward_physical_values(
    params: Tree,
    features: Array,
    valid: Array,
    *,
    input_scale: float,
    model_output: Array | None = None,
) -> tuple[tuple[()], Array]:
    """Value each physical game row, once a game or once per actor with a model."""
    values = cast(
        Array,
        FeedForwardValueNet(input_scale=input_scale).apply(
            params, features, joined=_model_blocks(model_output)
        ),
    )
    if model_output is None:
        values = jnp.broadcast_to(values[..., None], (*values.shape, 5))
    return (), jnp.where(valid[..., None], values, 0.0)


def _first_critic_memory(
    state: LearnerState, rollout: TrainingRollout, method: str
) -> Tree:
    """Return critic memory before a rollout (zeroed where the first row starts)."""
    if not is_recurrent_method(method):
        return ()
    rows = rollout.transitions
    reset = (rows.valid[0] & rows.episode_start[0])[:, None, None]
    return jnp.where(reset, 0.0, state.critic_memory)


def _team_class_ids(observations: Observations) -> Array:
    """Extract int32 ``(..., 5)`` Team A class indices ``0..4`` from observations."""
    raw = observations.observation.self_features[..., :5, AGENT_FEATURE_CLASS_ID]
    return jnp.clip(raw.astype(jnp.int32) - 1, 0, 4)


def _sequence_values(
    state: LearnerState,
    rollout: TrainingRollout,
    ppo: PPOConfig,
    method: str,
    outputs: Array | None,
) -> tuple[Tree, Array]:
    """Value a rollout's steps with the critic held in ``state``."""
    rows = rollout.transitions
    memory = _first_critic_memory(state, rollout, method)
    active_hyper = (
        ppo.hypermarl if (ppo.hypermarl is not None and ppo.hypermarl.enabled) else None
    )
    if uses_local_critic(method) or ppo.agent_specific_state:
        return _actor_view_critic_values(
            state.critic_params,
            memory,
            rows.observations,
            rows.action_mask,
            rows.episode_start,
            rows.valid,
            ppo=ppo,
            method=method,
            training_state=rows.training_state,
            model_output=outputs,
        )
    if is_recurrent_method(method):
        return _critic_network_values(
            state.critic_params,
            cast(Array, memory),
            cast(Array, rows.training_state),
            rows.episode_start,
            rows.valid,
            input_scale=ppo.input_scale,
            joined=_model_blocks(outputs),
            hypermarl=active_hyper,
            class_ids=_team_class_ids(rows.observations)
            if active_hyper is not None
            else None,
        )
    return _feedforward_physical_values(
        state.critic_params,
        cast(Array, rows.training_state),
        rows.valid,
        input_scale=ppo.input_scale,
        model_output=outputs,
    )


def build_ppo_batch(
    state: LearnerState,
    rollout: TrainingRollout,
    *,
    ppo: PPOConfig = DEFAULT_PPO_CONFIG,
    method: str = "mappo",
    final_output: Array | None = None,
) -> tuple[PPOBatch, Tree]:
    """Pair same-call behavior with fixed pre-update critic values and memory.

    Parameters
    ----------
    state : LearnerState
        Accepted learner state immediately before collecting this block. Only
        its critic parameters and pre-sequence critic memory enter value work.
    rollout : TrainingRollout
        Compact PPO rollout with positive T capacity, optional suffix padding,
        PPOLearningOutputs and method-matching critic inputs. Its prefix and
        same-epoch fields must obey the existing collector contract.
    ppo : PPOConfig, default=DEFAULT_PPO_CONFIG
        Original learner settings. The critic uses its fixed input scale for
        both sequence values and the final bootstrap value. With
        critic_use_uncontrolled, partners' active rows keep their rewards and
        bootstrap values for the critic.
    method : {"mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac"}, \
default="mappo"
        Static initialized method. IPPO reconstructs only permitted local inputs,
        using the actor's saved frame and the critic's independent memory. A
        centralized-critic method with ppo.agent_specific_state reconstructs
        the same inputs and gives each critic row its own beside the physical
        view.
    final_output : Array or None, default=None
        Optional float32 (B,5,D) detached agent-model encoder output at the
        post-rollout bootstrap boundary when ``ppo.agent_model`` is active.
        None when no agent model is configured.

    Returns
    -------
    tuple[PPOBatch, PyTree]
        Complete fixed-length PPO batch and float32 (B,5,128) critic carry after
        real pre-action rows, or () for a feedforward method.
        The bootstrap-only call's memory is discarded.
        First-row start lanes have zero temporary initial actor/critic memory;
        continuing/dead lanes preserve it. Old values and final values use the
        same supplied critic. Padding values and terminal bootstraps are zero.
        A current-action oracle rollout's stored handed rows pass through
        unchanged as the batch's handed field, None otherwise.

    Raises
    ------
    TypeError, ValueError
        Static PPO output, memory, feature or decision-field shapes/dtypes fail.

    Notes
    -----
    Pure device work supports jit and changes no inputs. An empty real prefix
    skips both critic calls and retains memory; update_learner skips this whole
    helper for empty updates. No actor call, sampling, GAE, update or reset occurs.
    """
    length, games = _rollout_shapes(state, rollout, method=method)
    _check_value_norm(state.value_norm, ppo.value_normalization)
    rows = rollout.transitions
    physical = rows.training_state
    # Rows whose rewards and bootstrap values train the critic: the learner's
    # own, or every active teammate's with ppo.critic_use_uncontrolled.
    owned = (
        rows.active
        if rows.learner_active is None or ppo.critic_use_uncontrolled
        else rows.active & rows.learner_active
    )
    final_owned = (
        rollout.final_active
        if rollout.final_learner_active is None or ppo.critic_use_uncontrolled
        else rollout.final_active & rollout.final_learner_active
    )
    reset = (rows.valid[0] & rows.episode_start[0])[:, None, None]
    actor_memory = (
        jnp.where(reset, 0.0, _host_memory(rollout.initial_memory))
        if is_recurrent_method(method)
        else ()
    )
    critic_memory = _first_critic_memory(state, rollout, method)

    # Critics that read each actor's own view (IPPO's local critic, or an
    # agent-specific MAPPO critic) stream it one time row at a time.
    actor_view = uses_local_critic(method) or ppo.agent_specific_state
    active_hyper = (
        ppo.hypermarl if (ppo.hypermarl is not None and ppo.hypermarl.enabled) else None
    )
    model_outputs = rows.learning_outputs.model_output
    if (model_outputs is None) != (final_output is None):
        raise ValueError("An agent model's rollout and final outputs go together")
    outputs = rows.learning_outputs.critic_output
    if outputs is None:
        outputs = model_outputs

    def values(_: None) -> tuple[Tree, Array, Array]:
        """Read the sequence and value its successor without retaining that carry."""
        memory, old = _sequence_values(state, rollout, ppo, method, outputs)
        continues = ~rollout.final_ended

        def bootstrap(_: None) -> Array:
            """Value continuing final lanes without retaining bootstrap memory."""

            def time_axis(value: Array) -> Array:
                """Wrap the true successor as one compact time row."""
                return value[None]

            last_output = None if final_output is None else final_output[None]
            if actor_view:
                _unused_memory, final = _actor_view_critic_values(
                    state.critic_params,
                    memory,
                    jax.tree.map(time_axis, rollout.final_observations),
                    jax.tree.map(time_axis, rollout.final_action_mask),
                    jnp.zeros((1, games), jnp.bool_),
                    continues[None],
                    ppo=ppo,
                    method=method,
                    training_state=jax.tree.map(
                        time_axis, rollout.final_training_state
                    ),
                    model_output=last_output,
                )
            elif is_recurrent_method(method):
                _unused_memory, final = _critic_network_values(
                    state.critic_params,
                    cast(Array, memory),
                    cast(Array, rollout.final_training_state)[None],
                    jnp.zeros((1, games), jnp.bool_),
                    continues[None],
                    input_scale=ppo.input_scale,
                    joined=_model_blocks(last_output),
                    hypermarl=active_hyper,
                    class_ids=_team_class_ids(
                        jax.tree.map(time_axis, rollout.final_observations)
                    )
                    if active_hyper is not None
                    else None,
                )
            else:
                _unused_memory, final = _feedforward_physical_values(
                    state.critic_params,
                    cast(Array, rollout.final_training_state)[None],
                    continues[None],
                    input_scale=ppo.input_scale,
                    model_output=last_output,
                )
            return jnp.where(continues[:, None] & final_owned, final[0], 0.0)

        final = _cond(
            jnp.any(continues),
            bootstrap,
            lambda _: jnp.zeros((games, 5), jnp.float32),
        )
        return memory, jnp.where(rows.valid[..., None], old, 0.0), final

    def empty(_: None) -> tuple[Tree, Array, Array]:
        """Keep the input critic carry and emit finite values without a network call."""
        return (
            state.critic_memory,
            jnp.zeros((length, games, 5), jnp.float32),
            jnp.zeros((games, 5), jnp.float32),
        )

    memory, old_values, final_values = _cond(rollout.real_steps > 0, values, empty)
    old_normalized_values = None
    if state.value_norm is not None:
        old_normalized_values = old_values
        old_values = jnp.where(
            rows.valid[..., None],
            _denormalize_values(old_values, state.value_norm),
            0.0,
        )
        final_values = jnp.where(
            (rollout.real_steps > 0) & ~rollout.final_ended[:, None] & final_owned,
            _denormalize_values(final_values, state.value_norm),
            0.0,
        )
    batch = PPOBatch(
        rows.observations,
        physical,
        rows.action_mask,
        rows.learning_outputs.action_indices,
        rows.learning_outputs.log_prob,
        old_values,
        jnp.where(
            owned,
            rows.task_rewards
            + rows.shaping_reward[..., None]
            + (0.0 if rows.custom_rewards is None else rows.custom_rewards),
            0.0,
        ),
        rows.ended,
        rows.episode_start,
        rows.valid,
        rows.active,
        rows.alive,
        final_values,
        actor_memory,
        critic_memory,
        old_normalized_values,
        rows.learner_active,
        rows.learning_outputs.sender_mask,
        handed=rows.handed,
        model_output=model_outputs,
        critic_output=rows.learning_outputs.critic_output,
    )
    return _owned_ppo_batch(
        batch, critic_use_uncontrolled=ppo.critic_use_uncontrolled
    ), memory


def _absent_result(state: LearnerState, ppo: PPOConfig) -> UpdateResult:
    """Create fixed absent payloads and preserve the state's failure reason."""
    floats = jnp.zeros((ppo.epochs, ppo.minibatches), jnp.float32)
    counts = jnp.zeros((ppo.epochs, ppo.minibatches), jnp.int32)
    return UpdateResult(
        jnp.bool_(False),
        PPOMetrics(
            floats,
            floats,
            floats,
            counts,
            counts,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
            floats,
        ),
        state.failed,
        state.failure_reason,
        SnapshotEvent(
            jnp.bool_(False),
            jnp.int32(-1),
            jnp.int32(-1),
            jnp.int32(-1),
            jnp.zeros(20, jnp.bool_),
            jnp.int32(-1),
        ),
        UpdateSummary(
            jnp.float32(0),
            jnp.float32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.zeros((17, 3), jnp.int32),
            jnp.zeros((17, 2), jnp.int32),
            jnp.zeros(17, jnp.int32),
            jnp.zeros(17, jnp.int32),
            jnp.zeros((state.carry.progress.opponent_steps.shape[0], 3), jnp.int32),
            jnp.zeros((state.carry.progress.opponent_steps.shape[0], 2), jnp.int32),
            jnp.float32(0) if state.carry.env.training_facts else None,
            jnp.zeros(state.carry.progress.opponent_steps.shape[0], jnp.int32),
            jnp.zeros(_source_rows(state.carry), jnp.int32),
            jnp.zeros(_source_rows(state.carry), jnp.int32),
            jnp.zeros(state.carry.progress.opponent_steps.shape[0], jnp.int32),
            jnp.zeros(state.carry.progress.opponent_steps.shape[0], jnp.int32),
        ),
        _absent_model_metrics(ppo),
    )


def _absent_model_metrics(ppo: PPOConfig) -> dict[str, Array]:
    """Return zero-filled agent-model metrics matching update shapes."""
    if ppo.agent_model is not None:
        model = make_agent_model(ppo.agent_model)
        steps = (model.epochs(ppo.epochs), model.minibatches(ppo.minibatches))
        return dict.fromkeys(model_metric_names(model), jnp.zeros(steps, jnp.float32))
    return {}


def _reject(
    state: LearnerState, reason: Array, ppo: PPOConfig
) -> tuple[LearnerState, UpdateResult]:
    """Keep the previous boundary and make its first failure sticky."""
    failed = state._replace(
        failed=jnp.bool_(True),
        failure_reason=jnp.where(state.failed, state.failure_reason, reason),
    )
    return failed, _absent_result(failed, ppo)


def _same_memory(first: Tree, second: Tree) -> Array:
    """Return whether two memory pytrees hold equal values in every leaf."""

    def same(a: Array, b: Array) -> Array:
        return jnp.all(a == b)

    return jax.tree.reduce(
        jnp.logical_and, jax.tree.map(same, first, second), jnp.bool_(True)
    )


def _boundary_valid(
    state: LearnerState, collected: TrainingCarry, rollout: TrainingRollout
) -> Array:
    """Check round/update pairing and exact full-lane prefix before any value work."""
    rows = rollout.transitions
    length = rows.valid.shape[0]
    prefix = jnp.arange(length)[:, None] < rollout.real_steps
    prior = state.carry
    return (
        (state.completed_updates >= 0)
        & (state.completed_updates < _MAX_COUNT)
        & (state.completed_updates == prior.history.current_update)
        & (prior.history.last_refresh_rounds == prior.progress.rounds)
        & (collected.history.current_update == state.completed_updates)
        & (collected.history.last_refresh_rounds == prior.progress.rounds)
        & (rollout.real_steps >= 0)
        & (rollout.real_steps <= length)
        & (collected.progress.rounds >= prior.progress.rounds)
        & (collected.progress.rounds - prior.progress.rounds == rollout.real_steps)
        & jnp.all(rows.valid == prefix)
        & jnp.all(
            jnp.where(rows.valid, rows.learner_update == state.completed_updates, True)
        )
        & _same_memory(rollout.initial_memory, learner_memory(prior))
        & jnp.all(rollout.final_ended == collected.state.done.done)
    )


def _behavior_valid(rollout: TrainingRollout) -> Array:
    """Check probabilities, legality and agreement with submitted Team A actions."""
    rows = rollout.transitions
    actions = rows.learning_outputs.action_indices
    mask = categorical_action_mask(rows.action_mask)
    selected = jnp.take_along_axis(
        mask, jnp.clip(actions, 0, NUM_ACTIONS - 1)[..., None], axis=-1
    )[..., 0]
    native = ActorAction(*(head[..., :5] for head in rows.actions))
    if rows.learner_active is None:
        return (
            jnp.all((actions >= 0) & (actions < NUM_ACTIONS))
            & jnp.all(selected)
            & jnp.all(actions == encode_actions(native))
            & jnp.all(jnp.isfinite(rows.learning_outputs.log_prob))
        )
    checked = rows.valid[..., None] & rows.active & rows.learner_active
    return jnp.all(
        jnp.where(
            checked,
            (actions >= 0)
            & (actions < NUM_ACTIONS)
            & selected
            & (actions == encode_actions(native))
            & jnp.isfinite(rows.learning_outputs.log_prob),
            True,
        )
    )


def team_actions_legal(rollout: TrainingRollout) -> Array:
    """Check that every real Team A action the learner chose is a legal choice.

    Parameters
    ----------
    rollout : TrainingRollout
        One collected chunk of C rows and B games. Its transitions hold both teams'
        submitted actions, (C, B, 10), and Team A's masks, (C, B, 5, ...).

    Returns
    -------
    Array
        One bool, shape (). With fixed teammates (learner_active is not None) only
        the learner's own active slots count, because a teammate's choice trains
        nothing. Without them all five slots do. Padding rows, where valid is False,
        never count; a game that restarts inside the chunk goes on counting.

    Raises
    ------
    TypeError, ValueError
        The action or mask arrays do not have the shapes above or are not integer
        actions and boolean masks.

    Notes
    -----
    QMIX, PQN-VDN and PQN-IQL use it; PPO also checks its saved choices. Pure JAX.
    """
    rows = rollout.transitions
    native = ActorAction(*(head[..., :5] for head in rows.actions))
    indices = encode_actions(native)
    # Each head by itself: a head out of range can still encode to a legal index.
    in_range = jnp.ones(indices.shape, jnp.bool_)
    sizes = (NUM_MOVE_ACTIONS, NUM_TARGET_ACTIONS, NUM_ULTIMATE_ACTIONS)
    for head, size in zip(native, sizes, strict=True):
        in_range &= (head >= 0) & (head < size)
    legal = jnp.take_along_axis(
        categorical_action_mask(rows.action_mask),
        jnp.clip(indices, 0, NUM_ACTIONS - 1)[..., None],
        axis=-1,
    )[..., 0]
    checked = rows.valid[..., None]
    if rows.learner_active is not None:
        checked = checked & rows.active & rows.learner_active
    return jnp.all(jnp.where(checked, in_range & legal, True))


def _source_rows(carry: TrainingCarry) -> int:
    """Read the fixed source-bank row count without transferring its arrays."""
    assert carry.tracking.source_configs is not None
    return int(jax.tree.leaves(carry.tracking.source_configs)[0].shape[0])


def _summary(
    rollout: TrainingRollout,
    opponent_rows: int = 22,
    capture_capacity: int | Array = 20,
    *,
    ppo_epochs: int | None = None,
    source_rows: int = 0,
    critic_use_uncontrolled: bool = False,
) -> UpdateSummary:
    """Reduce only real transition rows to compact unrepeated learning-log facts.

    Shared by PPO updates, every accepted QMIX block (warmup included) and
    every nonempty PQN-VDN block (initial chunks and rejections included).
    PPO supplies its epoch count and bank size to count the exact masks used by
    update_ppo: valid owned active rows for values, also alive for policy loss.
    PPO also passes its critic_use_uncontrolled setting, which counts every
    valid active row for values, as update_ppo does. Every accepted epoch
    visits every eligible row once. Other callers omit these arguments and
    incur no grouped PPO reduction or output arrays.
    """
    rows = rollout.transitions
    owned = (
        rows.active
        if rows.learner_active is None
        else rows.active & rows.learner_active
    )
    active = rows.valid[..., None] & owned
    scored = rows.valid[..., None] & rows.active if critic_use_uncontrolled else active
    completed = rows.valid & rows.ended
    stages = jnp.where(completed, rows.episode_stage, 0).reshape(-1)

    def stage_sum(value: Array) -> Array:
        """Group masked completion facts without retaining a stage/time cube."""
        tail = value.shape[2:]
        return (
            jnp.zeros((17, *tail), jnp.int32).at[stages].add(value.reshape((-1, *tail)))
        )

    outcomes = jnp.stack(
        tuple(
            completed & (rows.outcome == code)
            for code in (
                TASK_MODE_OUTCOME_TEAM_A_WIN,
                TASK_MODE_OUTCOME_DRAW,
                TASK_MODE_OUTCOME_TEAM_B_WIN,
            )
        ),
        axis=-1,
    ).astype(jnp.int32)
    member_rows = opponent_counter_row(
        rows.opponent_snapshot, capture_capacity
    ).reshape(-1)

    def member_sum(value: Array) -> Array:
        """Group completed game facts by their producing opponent identity."""
        tail = value.shape[2:]
        return (
            jnp.zeros((opponent_rows, *tail), jnp.int32)
            .at[member_rows]
            .add(value.reshape((-1, *tail)))
        )

    def used_counts(mask: Array, ids: Array, size: int) -> Array | None:
        """Count actual eligible slots per category, including accepted epochs."""
        if ppo_epochs is None:
            return None
        counts = jnp.sum(mask, axis=-1, dtype=jnp.int32).reshape(-1)
        return (
            jnp.zeros(size, jnp.int32)
            .at[jnp.where(rows.valid, ids, 0).reshape(-1)]
            .add(counts)
        ) * jnp.int32(ppo_epochs)

    member_ids = member_rows.reshape(rows.valid.shape)
    return UpdateSummary(
        jnp.sum(jnp.where(active, rows.task_rewards, 0.0)),
        jnp.sum(jnp.where(rows.valid, rows.shaping_reward, 0.0)),
        jnp.sum(active, dtype=jnp.int32),
        jnp.sum(active & rows.alive, dtype=jnp.int32),
        jnp.sum(rows.valid, dtype=jnp.int32),
        stage_sum(outcomes),
        stage_sum(jnp.where(completed[..., None], rows.final_scores, 0)),
        stage_sum(jnp.where(completed, rows.episode_length, 0)),
        stage_sum(
            (completed & jnp.any(rows.final_scores >= 20, axis=-1)).astype(jnp.int32)
        ),
        member_sum(outcomes),
        member_sum(jnp.where(completed[..., None], rows.final_scores, 0)),
        None
        if rows.custom_rewards is None
        else jnp.sum(jnp.where(active, rows.custom_rewards, 0.0)),
        member_sum(jnp.where(completed, rows.episode_length, 0)),
        used_counts(active & rows.alive, rows.source_index, source_rows),
        used_counts(scored, rows.source_index, source_rows),
        used_counts(active & rows.alive, member_ids, opponent_rows),
        used_counts(scored, member_ids, opponent_rows),
    )


def update_learner(
    state: LearnerState,
    collected: TrainingCarry,
    rollout: TrainingRollout,
    *,
    ppo: PPOConfig = DEFAULT_PPO_CONFIG,
    method: str = "mappo",
    continuation: LearnerContinuation | None = None,
) -> tuple[LearnerState, UpdateResult]:
    """Accept one real collection block, update PPO and publish its actor once.

    Parameters
    ----------
    state : LearnerState
        Last accepted pre-collection boundary. Keep this unchanged while calling
        collection with state.carry. A failed state remains failed.
    collected : TrainingCarry
        Successor returned by that collection call. It must retain the same
        current actor/history version. No intervening update is permitted.
    rollout : TrainingRollout
        Matching compact rollout with T=ppo.rollout_length, including any final
        invalid suffix. B and T must satisfy the selected method's grouping
        rules checked by validate_ppo_batch_size.
    ppo : PPOConfig, default=DEFAULT_PPO_CONFIG
        Same static settings used at initialization. Capture these in the jit
        wrapper; changing ordinary state/data values does not make them static.
    method : {"mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac"}, \
default="mappo"
        Same static method used at initialization. Keep it in the compiled
        wrapper; it is not stored as a dynamic learner-state leaf.

    continuation : LearnerContinuation or None, default=None
        Checked static child declaration. It changes only explicitly declared
        future constant rates; all saved state and absolute clocks continue.

    Returns
    -------
    tuple[LearnerState, UpdateResult]
        Accepted successor and small fixed-shape result. A nonempty successful
        update advances the version once and refreshes opponents once. An empty
        block returns state unchanged. Invalid boundaries/actions, collection
        errors or nonfinite values reject the entire candidate and retain the
        prior numerical boundary with a sticky failure. Its recording may have
        progressed: the host must stop and recover from a saved checkpoint.

    Raises
    ------
    TypeError, ValueError
        Static rollout, behavior, memory or configured batch shapes are invalid.

    Notes
    -----
    Wrap in jit with fixed ppo. No host callbacks, extra actor call, reset, I/O
    or duplicated GAE calculation occurs. Finite checks reduce on device. Never
    collect from a returned failed state. Host code must check result.failed
    before logging an accepted update, saving it or scheduling another action.
    """
    ppo = continuation_config(ppo, continuation)
    length, games = _rollout_shapes(state, rollout, method=method)
    if length != ppo.rollout_length:
        raise ValueError("PPO needs T=rollout_length")
    _model_output_shapes(
        cast(PPOLearningOutputs, rollout.transitions.learning_outputs),
        joined_sizes(ppo.agent_model),
        length,
        games,
    )
    validate_ppo_batch_size(games, ppo, method=method)
    if collected.state.episode_id.shape != (games,):
        raise ValueError("Collected boundary must retain the learner batch")
    entry_reason = jnp.where(
        _failed(state.carry) | _failed(collected),
        LEARNER_ERROR_COLLECTION,
        jnp.where(
            _boundary_valid(state, collected, rollout),
            LEARNER_ERROR_NONE,
            LEARNER_ERROR_BOUNDARY,
        ),
    ).astype(jnp.int32)

    def nonempty(_: None) -> tuple[LearnerState, UpdateResult]:
        """Build fixed old-value data and conditionally accept the update."""
        batch, memory = build_ppo_batch(
            state,
            rollout,
            ppo=ppo,
            method=method,
            final_output=None
            if ppo.agent_model is None
            else final_model_output(
                state.carry.history.current_variables,
                learner_memory(collected).model,
                rollout,
                ppo,
                ppo.agent_model,
                method,
                jax.random.fold_in(
                    jax.random.fold_in(state.shuffle_root, AGENT_MODEL_BOOTSTRAP_TAG),
                    state.completed_updates + jnp.int32(1),
                ),
            ),
        )
        batch_reason = jnp.where(
            ~_finite((batch, memory)),
            LEARNER_ERROR_NONFINITE_BATCH,
            jnp.where(
                _behavior_valid(rollout), LEARNER_ERROR_NONE, LEARNER_ERROR_ACTION
            ),
        ).astype(jnp.int32)

        def learn(_: None) -> tuple[LearnerState, UpdateResult]:
            """Apply the existing PPO once; publish only a finite complete candidate."""
            index = state.completed_updates + jnp.int32(1)
            updated, metrics = update_ppo(
                _ppo_state(state, ppo),
                batch,
                jax.random.fold_in(state.shuffle_root, index),
                ppo,
                method=method,
            )
            actor_variables, model_state = updated.actor_params, state.model_state
            model_metrics: dict[str, Array] = {}
            model_values: Tree = ()
            if ppo.agent_model is not None:
                encoder, model_state, model_metrics = update_model(
                    make_agent_model(ppo.agent_model),
                    split_variables(state.carry.history.current_variables)[1],
                    state.model_state,
                    model_batch(rollout),
                    jax.random.fold_in(
                        jax.random.fold_in(state.shuffle_root, AGENT_MODEL_SHUFFLE_TAG),
                        index,
                    ),
                    ppo,
                    progress=jnp.minimum(
                        jnp.float32(collected.progress.rounds)
                        / jnp.float32(state.model_state.budget),
                        1.0,
                    ),
                    values=lambda joined: _sequence_values(
                        state, rollout, ppo, method, joined
                    )[1],
                )
                actor_variables = join_variables(actor_variables, encoder)
                model_values = (encoder, model_state)

            def publish(_: None) -> tuple[LearnerState, UpdateResult]:
                """Publish actor variables without changing either team's memory."""
                history, event = refresh_opponents(
                    collected.history,
                    actor_variables,
                    completed_rounds=collected.progress.rounds,
                    update_index=index,
                    schedule=collected.schedule,
                )
                successor = LearnerState(
                    collected._replace(history=history),
                    updated.critic_params,
                    updated.actor_opt_state,
                    updated.critic_opt_state,
                    memory,
                    state.shuffle_root,
                    index,
                    jnp.bool_(False),
                    jnp.int32(LEARNER_ERROR_NONE),
                    updated.value_norm,
                    model_state,
                )
                result = UpdateResult(
                    jnp.bool_(True),
                    metrics,
                    successor.failed,
                    successor.failure_reason,
                    event,
                    _summary(
                        rollout,
                        collected.progress.opponent_steps.shape[0],
                        collected.history.capture_capacity,
                        ppo_epochs=ppo.epochs,
                        source_rows=_source_rows(collected),
                        critic_use_uncontrolled=ppo.critic_use_uncontrolled,
                    ),
                    model_metrics,
                )
                return _cond(
                    history.error,
                    lambda _: _reject(state, jnp.int32(LEARNER_ERROR_HISTORY), ppo),
                    lambda _: (successor, result),
                )

            return _cond(
                _finite((updated, metrics, model_values, model_metrics)),
                publish,
                lambda _: _reject(
                    state, jnp.int32(LEARNER_ERROR_NONFINITE_UPDATE), ppo
                ),
            )

        return _cond(
            batch_reason == LEARNER_ERROR_NONE,
            learn,
            lambda _: _reject(state, batch_reason, ppo),
        )

    def accepted(_: None) -> tuple[LearnerState, UpdateResult]:
        """Skip all value/update/key/publication work for a genuinely empty prefix."""
        return _cond(
            rollout.real_steps > 0,
            nonempty,
            lambda _: (state, _absent_result(state, ppo)),
        )

    return _cond(
        state.failed | (entry_reason != LEARNER_ERROR_NONE),
        lambda _: _reject(state, entry_reason, ppo),
        accepted,
    )


def validate_learner(
    collection: TrainingCollection,
    state: LearnerState,
    *,
    ppo: PPOConfig = DEFAULT_PPO_CONFIG,
    method: str = "mappo",
    recheck_installed_content: bool = True,
) -> None:
    """Validate a complete accepted learner before any mutable recording recovery.

    Parameters
    ----------
    collection : TrainingCollection
        Reconstructed matching host descriptor with verified content/settings.
    state : LearnerState
        Fully restored numerical boundary, including initialization at update 0.
    ppo : PPOConfig, default=DEFAULT_PPO_CONFIG
        Original static learner settings; optimizer/network shapes must agree.
    method : {"mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac"}, \
default="mappo"
        Original static method; memory, critic payload and model shapes must
        match. Never infer it from actor shapes, which MAPPO and IPPO share. A
        centralized critic's input width follows collection.training_state_schema.
    recheck_installed_content : bool, default=True
        Python bool. True reruns installed-content preflight, as restore requires.
        Checkpoint saves use False to reuse the immutable descriptor verified
        at setup or restore. Both routes check the actual carried source bank,
        numerical state, keys and counters.

    Raises
    ------
    TypeError, ValueError
        Structure, shapes, dtypes, content, collection bindings, learner keys,
        counters, finite arrays or optimizer states do not describe a valid
        completed-update boundary. A sticky failure is never resumable here.
        The content-recheck switch must be a Python bool.

    Notes
    -----
    Host-only. Reuses collection's continuation check, with installed-content
    preflight enabled by default. It performs reductions/transfers and shape-only
    network tracing; no actor decision, reset, optimizer update or writer change occurs.
    Saved source/dependency/file hashes and configuration identity belong to the
    checkpoint owner and must be checked separately before invoking this helper.
    """
    if type(recheck_installed_content) is not bool:
        raise TypeError("recheck_installed_content must be a Python bool")
    ppo = continuation_config(ppo, schedule_continuation(collection.schedule))
    games = _state_shapes(state, method=method)
    _check_value_norm(state.value_norm, ppo.value_normalization)
    validate_ppo_batch_size(games, ppo, method=method)
    if collection.collect_training_state == uses_local_critic(method):
        raise ValueError("Learner descriptor or PPO batch is incompatible")
    if bool(state.failed) or int(state.failure_reason) != LEARNER_ERROR_NONE:
        raise ValueError("A failed learner boundary cannot be restored")
    _validate_training_continuation(
        collection,
        state.carry,
        recheck_installed_content=recheck_installed_content,
    )
    count = int(state.completed_updates)
    history = state.carry.history
    if (
        count < 0
        or count != int(history.current_update)
        or int(history.last_refresh_rounds) != int(state.carry.progress.rounds)
    ):
        raise ValueError("Learner update and collection boundary counts disagree")
    expected_key = jax.random.fold_in(state.carry.root_key, SHUFFLE_ROOT_TAG)
    if not np.array_equal(
        jax.random.key_data(state.shuffle_root), jax.random.key_data(expected_key)
    ):
        raise ValueError("Learner shuffle key does not match the run root")
    numerical: Tree = _ppo_state(state, ppo)
    spec: Tree = _ppo_spec(ppo, method, collection.training_state_schema)
    if ppo.agent_model is not None:
        encoder = split_variables(history.current_variables)[1]
        numerical = (numerical, (encoder, state.model_state))
        encoder_spec, model_state = model_spec(ppo.agent_model)
        tail = jax.eval_shape(
            partial(
                init_tail,
                make_agent_model(ppo.agent_model),
                memory_shape=(games, 5),
            ),
            state.carry.observations,
        )
        spec = (spec, (encoder_spec, model_state._replace(tail=tail)))
    elif state.model_state != ():
        raise ValueError("Learner holds model_state that its PPO settings lack")
    if jax.tree.structure(numerical) != jax.tree.structure(spec):
        raise ValueError("Learner network or optimizer structure is incompatible")
    for actual, expected in zip(
        jax.tree.leaves(numerical), jax.tree.leaves(spec), strict=True
    ):
        _array(actual, expected.shape, expected.dtype, "Learner network/optimizer leaf")
    # Save/restore admission checks the whole numerical boundary, including
    # frozen opponents and game/observation state, via eager per-leaf reductions.
    if not _saved_boundary_valid(state):
        raise ValueError(
            "Learner contains nonfinite values or invalid normalization statistics"
        )
    for optimizer in (state.actor_opt_state, state.critic_opt_state):
        for leaf in jax.tree.leaves(optimizer):
            if jnp.issubdtype(leaf.dtype, jnp.integer) and (
                np.any(np.asarray(leaf) < 0)
                or np.any(np.asarray(leaf) > count * ppo.epochs * ppo.minibatches)
            ):
                raise ValueError("Learner optimizer counter exceeds completed updates")
