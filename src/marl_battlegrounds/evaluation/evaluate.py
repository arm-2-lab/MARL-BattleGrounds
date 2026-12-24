"""Run frozen methods with exact schedules, compiled chunks and lane refill.

The schedule owns exact configs, episode IDs and random-stream identities.
JAX policies run in batches; host methods use synchronous Python calls with
the same decision inputs. Optional metrics/replays go to memory or RunWriter.
A saved run of a System with members (``scalar_reports.has_members``) also
records which member played each slot of each game.
Map defaults and saved-first conditions resolve before execution. Every pass
plays one mode, Team Deathmatch or Capture the Flag, chosen by evaluate's task
or by an exact schedule's configs. The outer programs the host calls (reset
and the JAX chunks) compile under the package's outer_jit_compiler_options, as
training's do, so validation and evaluation games compile one way. A pass with
a host-executed team takes the host route, whose environment step compiles
with early_launch_off_options() and whose network calls and bookkeeping
compile under JAX's defaults: those jits also run inside traced programs (the
JAX route's _jax_system_chunk, through _system_advance), and JAX accepts
compiler options only on a top-level jit. The execution settings saved with
every pass name the options its games ran under: the policy on the JAX route,
the environment step's options on the host route (its resets compile under the
policy on both routes).
This module does not train methods or use training trackers, automatic resets
or collectors.
"""

# Numerical execution and recording use shared private authorities.
# pyright: reportPrivateUsage=false

import json
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral
from pathlib import Path
from typing import Any, NamedTuple, cast
from uuid import uuid4

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray

from marl_battlegrounds._compiler_options import (
    early_launch_off_options,
    outer_jit_compiler_options,
)
from marl_battlegrounds._config_checks import run_config_check
from marl_battlegrounds._task_settings import (
    DEFAULT_SCORE_THRESHOLDS,
    TASK_MODES,
    TaskName,
    check_mode_released,
    check_task_name,
    released_task_names,
)
from marl_battlegrounds.core import env as core
from marl_battlegrounds.core.config import (
    validate_env_config,
    validate_scenario_initial_state,
)
from marl_battlegrounds.core.types import Action, DoneFlags, EnvConfig, EnvState, Reward
from marl_battlegrounds.environment import (
    Environment,
    EnvironmentState,
    EpisodeInfo,
    InitialSnapshot,
    MetricMode,
    make,
    score_threshold_for_mode,
)
from marl_battlegrounds.evaluation._metrics.episode_metrics import MetricValues
from marl_battlegrounds.evaluation._metrics.full_metrics import (
    metric_columns_for_totals,
)
from marl_battlegrounds.evaluation._metrics.scalar_reports import has_members
from marl_battlegrounds.evaluation._recording.collection_types import (
    CollectedAssignments,
)
from marl_battlegrounds.evaluation._recording.evaluation_capture import (
    evaluation_record_batch,
)
from marl_battlegrounds.evaluation._recording.recording_context import (
    build_recording_context,
    capture_recording_provenance,
    controller_names_by_slot,
)
from marl_battlegrounds.evaluation._recording.recording_types import (
    validate_recording_errors,
)
from marl_battlegrounds.evaluation._replays.replay import RuntimeProvenanceV1
from marl_battlegrounds.evaluation._replays.replay_capture import ReplayPackets
from marl_battlegrounds.evaluation._replays.replay_recording import ReplayCollector
from marl_battlegrounds.evaluation._replays.replay_v4 import ReplayArtifactV4
from marl_battlegrounds.evaluation._replays.replay_v5 import ReplayArtifactV5
from marl_battlegrounds.evaluation.evaluation_conditions import (
    OMITTED,
    Omitted,
    capture_ids,
    default_maps,
    option,
    prepare_schedule,
    prepare_source_choices,
    read_saved_pass,
    red_zone_depth_option,
    refuse_pass_saved_before_red_zone,
    restore_recorded_config,
    roster_default,
    same_float32,
    saved_specs,
)
from marl_battlegrounds.evaluation.host_evidence import HostRun, current_run
from marl_battlegrounds.evaluation.metric_catalog import (
    PRIORITY_METRIC_NAMES,
    metric_schema_for_task_mode,
    saved_metric_names,
)
from marl_battlegrounds.evaluation.models import (
    EvaluationEpisodeContextV4,
    EvaluationEpisodeContextV5,
)
from marl_battlegrounds.evaluation.policy_execution import (
    Policy,
    PolicyApply,
    PolicyTrace,
    PolicyTree,
    System,
    SystemState,
    _apply_system_pair,
    _init_system_pair,
    _SystemExecution,
    apply_policy_batch,
    initial_policy_carry,
    select_policy_carry,
    without_deprecated_policy_warnings,
)
from marl_battlegrounds.evaluation.recording_identity import (
    normalize_system_registration,
    policy_description,
)
from marl_battlegrounds.evaluation.recording_identity import (
    tree_digest as _tree_digest,
)
from marl_battlegrounds.evaluation.results import EpisodeResult, EvaluationResult
from marl_battlegrounds.evaluation.run_writer import (
    IDENTITY_COLUMNS,
    RunWriter,
    _json_bytes,  # pyright: ignore[reportPrivateUsage]
    _json_value,  # pyright: ignore[reportPrivateUsage]
    _prepare_pass_identity,
    configuration_identity,
)
from marl_battlegrounds.evaluation.system_evaluation import (
    freeze_evaluation_method,
    prepare_evaluation_system,
    replace_initialization_roots,
    validate_evaluation_rosters,
)
from marl_battlegrounds.policies.input import Observations
from marl_battlegrounds.tasks import (
    AgentClassName,
    TDMMapInfo,
    _roster_ids,
    _swap_spawn_banks,
    canonical_tournament_rosters,
    check_config_task,
    listed_map_id,
    make_standard_config,
    task_for_mode,
)

type Columns = dict[str, NDArray[np.generic]]
type MapInput = int | TDMMapInfo | EnvConfig
_ROSTER_A, _ROSTER_B = canonical_tournament_rosters()


@dataclass(frozen=True)
class EpisodeSpec:
    """One planned episode; RNG identity is independent of its unique row ID.

    Parameters
    ----------
    episode_id : int
        Positive int32-compatible ID, unique within the scheduled pass.
    env_config : EnvConfig
        Exact scalar EnvConfig. Evaluation does not move agents or
        exchange its banks implicitly. This public field replaces config;
        positional construction and historical serialized keys are unchanged.
    map_id : int | None
        Optional public map identity for recorded metadata. The config
        supplies actual conditions; a label does not change its values.
    seed_id : int | None
        Optional uint32 seed identity. If omitted, episode_id supplies
        it. A paired experiment may deliberately reuse seed_id in two games.
    initial_state : EnvState | None
        Optional exact Core EnvState for an authored start. It
        must be valid for env_config; the executor prepares its paired inputs.
    metadata : Mapping[str, object] | None
        Optional descriptive fields retained with the scheduled episode.

    source_config : EnvConfig | None
        Optional exact source for a declared complete spawn-bank relationship.
    spawn_locations : int | None
        Optional 0 for source banks or 1 for exchanged banks. This describes the
        supplied config; it never changes it. Requires matching source evidence.
    paired_comparison_key : str | None
        Optional nonempty key joining exactly two supplied conditions. Both need
        equal explicit seeds/maps. An authored comparison stays custom; a single
        authored episode without this key needs no counterpart.

    Construction only stores this immutable description. evaluate_episodes owns
    schedule/config/start validation before execution. Reordering specifications
    does not change their assigned random streams. Matching seeds do not promise
    matching sampled actions when observations or other conditions differ.
    """

    episode_id: int
    env_config: EnvConfig
    map_id: int | None = None
    seed_id: int | None = None
    initial_state: EnvState | None = None
    metadata: Mapping[str, object] | None = None
    source_config: EnvConfig | None = None
    spawn_locations: int | None = None
    paired_comparison_key: str | None = None

    @property
    def random_seed_id(self) -> int:
        """Return explicit seed_id, or episode_id when no seed was supplied."""
        return self.episode_id if self.seed_id is None else self.seed_id


class _Members(NamedTuple):
    """Track which member controlled each slot during a lane's current game.

    first is int32 (B, 10): each global slot's policy ID at the game's first
    decision, Team A slots 0-4 then Team B 5-9, -1 for unreported or inactive.
    changed is int32 (B, 10): the first decision at which a slot's ID differed
    from first, or -1 when it never did. Present only when a saved evaluation
    has a System with members (``has_members``).
    """

    first: Array
    changed: Array


class _Completed(NamedTuple):
    """Keep each lane's first terminal payload until the host handles this chunk.

    members holds the finished game's ``_Members`` rows, or None when no member
    record is kept.
    """

    completed: Array
    episode_id: Array
    outcome: Array
    length: Array
    scores: Array
    config: EnvConfig
    priority: MetricValues | None
    full: MetricValues | None
    decision_step: Array
    lifecycle_error: Array
    members: _Members | None = None

    @property
    def info(self) -> EpisodeInfo:
        """Package retained old-episode completion data for metric persistence."""
        return EpisodeInfo(
            self.episode_id,
            self.completed,
            self.outcome,
            self.config,
            self.priority,
            self.full,
            None,
            self.decision_step,
            self.length,
            self.scores,
            self.lifecycle_error,
        )


class _Carry(NamedTuple):
    """JAX chunk state: compact inputs, game state, two memory trees and completions."""

    observations: Observations
    state: EnvironmentState
    policy_a: PolicyTree
    policy_b: PolicyTree
    completed: _Completed


def episode_keys(
    root: Array, seed_ids: Array, local_steps: Array, stream: int
) -> Array:
    """Derive one random key per planned episode and local transition.

    Parameters
    ----------
    root : Array
        One typed or legacy JAX root key.
    seed_ids : Array
        uint32-compatible vector (B,) of planned episode seed identities.
    local_steps : Array
        Integer vector (B,) of steps since each episode's start.
    stream : int
        Integer stream tag; callers separate reset, game and actor draws.

    Returns
    -------
    Array
        B typed keys, or legacy keys shaped (B, 2). Each key folds stream, then
        its seed identity, then its local step into root.

    Notes
    -----
        Pure numerical and jittable. Equal coordinates reproduce equal keys;
        changing scheduling order or chunk size does not change those coordinates.
        The caller validates values and chooses distinct stream tags.
    """
    roots = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
        jax.random.fold_in(root, stream), seed_ids
    )
    return jax.vmap(jax.random.fold_in)(roots, local_steps)


def _actor_keys(root: Array, seed_ids: Array, local_steps: Array) -> Array:
    """Fold ten global actor slots into each lane's dedicated policy stream."""
    keys = episode_keys(root, seed_ids, local_steps, 2)
    return jax.vmap(jax.vmap(jax.random.fold_in, in_axes=(None, 0)), in_axes=(0, None))(
        keys, jnp.arange(10, dtype=jnp.uint32)
    )


def _empty_completed(
    state: EnvironmentState, members: _Members | None = None
) -> _Completed:
    """Allocate empty per-lane completion buffers matching enabled metric structures.

    members, when given, is the carry's member record; the buffer copies its
    shape so retained completions keep one tree structure. None keeps none.
    """
    count = state.episode_id.shape[0]

    def empty(size: int) -> MetricValues:
        """Create unavailable metric rows with one environment axis and fixed column
        count.
        """
        return MetricValues(
            jnp.zeros((count, size), jnp.float32), jnp.zeros((count, size), jnp.bool_)
        )

    return _Completed(
        jnp.zeros(count, jnp.bool_),
        state.episode_id,
        jnp.zeros(count, jnp.int32),
        jnp.zeros(count, jnp.int32),
        jnp.zeros((count, 2), jnp.int32),
        state.config,
        empty(len(PRIORITY_METRIC_NAMES)) if state.priority is not None else None,
        empty(len(metric_columns_for_totals(state.full)))
        if state.full is not None
        else None,
        jnp.full(count, -1, jnp.int32),
        state.lifecycle_error,
        None if members is None else _Members(*(jnp.full_like(v, -1) for v in members)),
    )


def _retain_completion(
    old: _Completed,
    state: EnvironmentState,
    info: EpisodeInfo,
    members: _Members | None = None,
) -> _Completed:
    """Retain terminal info and every lane's sticky failure across chunk rounds.

    state is retained for the existing chunk-call contract. Episode summaries
    come only from info; unfinished or padded rounds cannot replace them.
    Lifecycle failures are combined on every round, including unfinished games.
    members is the carry's member record after this decision, retained with the
    game that finished; None when no member record is kept.
    """
    del state
    current = _Completed(
        info.completed,
        info.episode_id,
        info.outcome,
        info.episode_length,
        info.team_scores,
        info.config,
        info.priority,
        info.full,
        info.decision_step,
        info.lifecycle_error,
        members,
    )
    retained = cast(_Completed, select_policy_carry(info.completed, current, old))
    return retained._replace(lifecycle_error=old.lifecycle_error | info.lifecycle_error)


@jax.jit(compiler_options=outer_jit_compiler_options())
def _reset(
    env: Environment,
    keys: Array,
    config: EnvConfig,
    ids: Array,
    state: EnvironmentState | None = None,
    reset_mask: Array | None = None,
    initial: InitialSnapshot | None = None,
) -> tuple[Observations, EnvironmentState]:
    """Call the shared compiled reset boundary with scheduled IDs and exact configs."""
    return env.reset(
        keys,
        config,
        episode_id=ids,
        state=state,
        reset_mask=reset_mask,
        initial=initial,
    )


def _initial_snapshots(
    specs: Sequence[EpisodeSpec],
    keys: Array,
    authored: dict[tuple[int, int], InitialSnapshot],
) -> InitialSnapshot | None:
    """Prepare authored starts only when this batch contains one.

    Build matching Core state/observation/masks for every lane, using ordinary
    reset for the remaining lanes. Inputs have already passed host validation.
    Return None for an entirely ordinary batch.

    An authored start takes no random key, so lanes that share the same authored
    state and configuration objects share one prepared start. ``authored`` holds
    the starts already prepared in this evaluate call, keyed by the two objects'
    ``id``; the caller creates it once per call and keeps every spec alive for
    the whole call, so an ``id`` cannot be reused for another object. Refills
    then reuse a start instead of repeating the host-side validation and
    observation work that otherwise dominates short scenario games. New starts
    are added to ``authored``, which keeps every distinct prepared start (state,
    observation and masks) on its device until the evaluate call returns.
    """
    if all(spec.initial_state is None for spec in specs):
        return None
    rows: list[InitialSnapshot] = []
    for index, spec in enumerate(specs):
        if spec.initial_state is None:
            state, observation, mask, _ = core.reset(spec.env_config, keys[index])
            rows.append((state, observation, mask))
            continue
        shared = (id(spec.initial_state), id(spec.env_config))
        if shared not in authored:
            state, observation, mask, _ = core.initialize_scenario_state(
                spec.initial_state, spec.env_config
            )
            authored[shared] = (state, observation, mask)
        rows.append(authored[shared])

    def stack(*values: Array) -> Array:
        """Stack scalar authored/ordinary starts into the active native batch."""
        return jnp.stack(values)

    return cast(InitialSnapshot, jax.tree.map(stack, *rows))


@jax.jit(
    static_argnames=("apply_a", "apply_b", "chunk_size"),
    compiler_options=outer_jit_compiler_options(),
)
def _jax_chunk(
    env: Environment,
    apply_a: PolicyApply,
    apply_b: PolicyApply,
    variables_a: PolicyTree,
    variables_b: PolicyTree,
    carry: _Carry,
    root_key: Array,
    seed_ids: Array,
    chunk_size: int,
) -> tuple[_Carry, ReplayPackets | None]:
    """Advance a fixed number of numerical rounds without host scheduling.

    Parameters and actor memory remain dynamic; policy callables and chunk length
    fix the program structure. Retain terminal payloads and freeze finished-lane
    memory until the host replaces lanes. Return final carry and optional selected
    replay packets, not a full observation history.
    """

    def advance(current: _Carry, unused: None) -> tuple[_Carry, ReplayPackets | None]:
        """Choose both teams' actions at one epoch, step once and retain first
        completions.
        """
        del unused
        local_steps = (
            current.state.core_state.step_count - current.state.initial_step_count
        )
        actor_keys = _actor_keys(root_key, seed_ids, local_steps)
        actions, next_a, next_b = apply_policy_batch(
            apply_a,
            apply_b,
            variables_a,
            variables_b,
            current.policy_a,
            current.policy_b,
            current.observations,
            current.state.action_mask,
            actor_keys,
            ~current.state.done.done,
        )
        observations, state, _, _, info = env.step(
            episode_keys(root_key, seed_ids, local_steps, 1), current.state, actions
        )
        return _Carry(
            observations,
            state,
            next_a,
            next_b,
            _retain_completion(current.completed, state, info),
        ), info.replay

    return jax.lax.scan(advance, carry, None, length=chunk_size)


def _advance_environment(
    env: Environment,
    key: Array,
    state: EnvironmentState,
    action: Action,
) -> tuple[Observations, EnvironmentState, Reward, DoneFlags, EpisodeInfo]:
    """Advance every game once through the wrapper's numerical step."""
    return env.step(key, state, action)


# _system_advance runs on both routes. Inside the JAX route's traced chunks this
# step is a nested jit, where JAX rejects compiler options; the host route calls
# _host_step_environment instead, a top-level program with early launch off.
_step_environment = jax.jit(_advance_environment)
_host_step_environment = jax.jit(
    _advance_environment, compiler_options=early_launch_off_options()
)


def _host_chunk(
    env: Environment,
    team_a: Policy,
    team_b: Policy,
    variables_a: PolicyTree,
    variables_b: PolicyTree,
    carry: _Carry,
    root_key: Array,
    seed_ids: Array,
    chunk_size: int,
) -> tuple[_Carry, ReplayPackets | None]:
    """Advance synchronous host policies at the same pre-step decision boundary.

    Skip method calls for finished lanes, retain their memory and submit inert
    padding actions. Each round may transfer inputs; stack returned actions before
    one batched game step. Return final carry and optional per-round capture.
    """
    packets: list[ReplayPackets] = []
    for _ in range(chunk_size):
        local_steps = carry.state.core_state.step_count - carry.state.initial_step_count
        keys = _actor_keys(root_key, seed_ids, local_steps)
        action, next_a, next_b = apply_policy_batch(
            team_a.apply,
            team_b.apply,
            variables_a,
            variables_b,
            carry.policy_a,
            carry.policy_b,
            carry.observations,
            carry.state.action_mask,
            keys,
            ~carry.state.done.done,
            execution_a=team_a.execution,
            execution_b=team_b.execution,
        )
        observations, state, _, _, info = cast(
            tuple[Observations, EnvironmentState, Reward, DoneFlags, EpisodeInfo],
            _host_step_environment(
                env,
                episode_keys(root_key, seed_ids, local_steps, 1),
                carry.state,
                action,
            ),
        )
        carry = _Carry(
            observations,
            state,
            next_a,
            next_b,
            _retain_completion(carry.completed, state, info),
        )
        if info.replay is not None:
            packets.append(info.replay)

    def stack_packets(*values: Array) -> Array:
        """Stack selected replay packets over the fixed host chunk length."""
        return jnp.stack(values)

    return carry, (
        cast(ReplayPackets, jax.tree.map(stack_packets, *packets)) if packets else None
    )


class _SystemCarry(NamedTuple):
    """Keep numerical or opaque System memory beside the existing game carry.

    members is the running ``_Members`` record of each lane's current game, or
    None when no member record is kept; None adds no array to the program.
    """

    observations: Observations
    state: EnvironmentState
    memory: SystemState
    completed: _Completed
    members: _Members | None


def _finished_members(
    completed: _Completed,
) -> dict[int, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """Return each game finished in this chunk with its member record on the host.

    Parameters
    ----------
    completed : _Completed
        The chunk's retained completions, with a ``_Members`` record; host or
        device arrays.

    Returns
    -------
    dict of int to (numpy.ndarray, numpy.ndarray)
        Episode ID to its int32 (10,) first policy IDs and first change
        decisions, for the lanes whose game finished in this chunk.

    Notes
    -----
    One transfer of the flags, IDs and the two (B, 10) arrays when given device
    arrays; no transfer for host arrays.
    """
    done, ids, members = cast(
        tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], _Members],
        jax.device_get((completed.completed, completed.episode_id, completed.members)),
    )
    return {
        int(ids[lane]): (
            np.asarray(members.first[lane]),
            np.asarray(members.changed[lane]),
        )
        for lane in np.flatnonzero(done)
    }


@jax.jit
def _update_members(members: _Members, trace: PolicyTrace) -> _Members:
    """Fold one decision's reported policy IDs into each lane's member record.

    Parameters
    ----------
    members : _Members
        Running record before this decision.
    trace : PolicyTrace
        The decision just applied. Only valid rows change the record; a valid
        row with decision_step 0 starts a new game for its lane.

    Returns
    -------
    _Members
        first is reset to this decision's IDs at a game's first decision.
        changed records the first later decision whose ID differs from first.

    Notes
    -----
    Jitted so a host System's loop pays one device call per decision.
    """
    valid = trace.valid[:, None]
    start = valid & (trace.decision_step == 0)[:, None]
    first = jnp.where(start, trace.policy_ids, members.first)
    differs = valid & ~start & (members.changed < 0) & (trace.policy_ids != first)
    changed = jnp.where(
        start,
        -1,
        jnp.where(differs, trace.decision_step[:, None], members.changed),
    )
    return _Members(first, changed.astype(jnp.int32))


def _selected_assignments(
    env: Environment,
    info: EpisodeInfo,
    trace: PolicyTrace,
) -> CollectedAssignments | None:
    """Gather compact replay-selected decisions without metric or config history.

    Return capacity-shaped rows for this round, or None when capture is disabled.
    Independent info IDs/epochs and lane indices remain beside supplied trace
    claims. trace.valid marks occupied rows; padding cannot become a decision.
    """
    capacity = min(env.num_envs or 1, env._execution.replay_capacity)
    if not capacity:
        return None
    selected = jnp.any(info.episode_id[:, None] == env._replay_ids[None, :], axis=1)
    selected &= info.decision_step >= 0
    indices = jnp.nonzero(selected, size=capacity, fill_value=0)[0]
    occupied = jnp.arange(capacity) < jnp.sum(selected)

    def take(value: Array) -> Array:
        """Select fixed-capacity rows from one trace field."""
        return value[indices]

    picked = cast(PolicyTrace, jax.tree.map(take, trace))
    picked = picked._replace(valid=picked.valid & occupied)
    return CollectedAssignments(
        picked,
        info.episode_id[indices],
        info.decision_step[indices],
        info.episode_length[indices],
        indices.astype(jnp.int32),
    )


def _system_advance(
    env: Environment,
    execution_a: _SystemExecution,
    execution_b: _SystemExecution,
    variables_a: PolicyTree,
    variables_b: PolicyTree,
    current: _SystemCarry,
    root_key: Array,
    seed_ids: Array,
    capture_routes: bool,
) -> tuple[_SystemCarry, tuple[ReplayPackets | None, CollectedAssignments | None]]:
    """Apply both methods once, then advance the same pre-step environment.

    Stable descriptors supply callables. Parameters, memories and scheduled roots
    remain dynamic. A carried member record folds in this decision's reported
    policy IDs before the finished game's fields are retained. Learner outputs
    are discarded inside application, before any host transfer. Refilling is the
    host scheduler's separate responsibility. A pass with a host-executed method
    runs this on the host, so its step is _host_step_environment; a pass of two
    JAX methods runs it inside _jax_system_chunk, so its step is a nested jit.
    """
    local = current.state.core_state.step_count - current.state.initial_step_count
    host = "host" in (execution_a.execution, execution_b.execution)
    step = _host_step_environment if host else _step_environment
    actions, memory, _ = _apply_system_pair(
        execution_a,
        execution_b,
        variables_a,
        variables_b,
        current.memory,
        current.observations,
        current.state,
        episode_keys(root_key, seed_ids, local, 2),
        actor_keys=_actor_keys(root_key, seed_ids, local),
        keep_learning_outputs=False,
    )
    observations, state, _, _, info = cast(
        tuple[Observations, EnvironmentState, Reward, DoneFlags, EpisodeInfo],
        step(env, episode_keys(root_key, seed_ids, local, 1), current.state, actions),
    )
    members = (
        None
        if current.members is None
        else cast(_Members, _update_members(current.members, memory.policy_trace))
    )
    return _SystemCarry(
        observations,
        state,
        memory,
        _retain_completion(current.completed, state, info, members),
        members,
    ), (
        info.replay,
        _selected_assignments(env, info, memory.policy_trace)
        if capture_routes
        else None,
    )


@jax.jit(
    static_argnames=("execution_a", "execution_b", "chunk_size", "capture_routes"),
    compiler_options=outer_jit_compiler_options(),
)
def _jax_system_chunk(
    env: Environment,
    execution_a: _SystemExecution,
    execution_b: _SystemExecution,
    variables_a: PolicyTree,
    variables_b: PolicyTree,
    carry: _SystemCarry,
    root_key: Array,
    seed_ids: Array,
    chunk_size: int,
    capture_routes: bool = False,
) -> tuple[_SystemCarry, tuple[ReplayPackets | None, CollectedAssignments | None]]:
    """Run a fixed numerical chunk with dynamic System values and compact capture."""

    def advance(
        current: _SystemCarry, unused: None
    ) -> tuple[_SystemCarry, tuple[ReplayPackets | None, CollectedAssignments | None]]:
        """Run one decision while retaining only requested recording outputs."""
        del unused
        return _system_advance(
            env,
            execution_a,
            execution_b,
            variables_a,
            variables_b,
            current,
            root_key,
            seed_ids,
            capture_routes,
        )

    return jax.lax.scan(advance, carry, None, length=chunk_size)


def _host_system_chunk(
    env: Environment,
    execution_a: _SystemExecution,
    execution_b: _SystemExecution,
    variables_a: PolicyTree,
    variables_b: PolicyTree,
    carry: _SystemCarry,
    root_key: Array,
    seed_ids: Array,
    chunk_size: int,
    capture_routes: bool = False,
) -> tuple[_SystemCarry, tuple[ReplayPackets | None, CollectedAssignments | None]]:
    """Keep a host method outside jit while its numerical opponent stays batched.

    A provider failure propagates before the environment step. Opaque memory is
    retained without array conversion. No provider rollback or retry is attempted.
    """
    captures = []
    evidence = current_run()
    for _ in range(chunk_size):
        scope = (
            evidence.decision(carry.state)
            if evidence is not None
            else nullcontext(False)
        )
        with scope as confirm_step:
            carry, capture = _system_advance(
                env,
                execution_a,
                execution_b,
                variables_a,
                variables_b,
                carry,
                root_key,
                seed_ids,
                capture_routes,
            )
            if confirm_step:
                jax.block_until_ready(carry.state)
        captures.append(capture)
    return carry, jax.tree.map(lambda *values: jnp.stack(values), *captures)


def positive_int(value: object, name: str) -> int:
    """Validate a positive integer setting at a host boundary.

    Parameters
    ----------
    value : object
        Python or NumPy Integral value; booleans are rejected.
    name : str
        Setting name used in the error message.

    Returns
    -------
    int
        Equivalent Python int greater than zero.

    Raises
    ------
    ValueError
        value is boolean, non-integral or less than one.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _stack_configs(specs: Sequence[EpisodeSpec]) -> EnvConfig:
    """Prepare one active batch of validated scalar episode configurations.

    Parameters
    ----------
    specs : Sequence[EpisodeSpec]
        Nonempty active or refill batch. Each configuration has already passed
        setup checks and has matching field shapes. Repeated immutable source
        objects are transferred to the host once within this call.

    Returns
    -------
    EnvConfig
        One device array per field, with the episode axis first. JAX's dtype
        promotion rules apply before host stacking. Values and source objects
        remain unchanged. This host setup helper does not retain a numerical
        copy of the complete schedule or run inside a compiled simulation step.
    """
    host_by_identity: dict[int, EnvConfig] = {}
    configs = []
    for spec in specs:
        identity = id(spec.env_config)
        if identity not in host_by_identity:
            host_by_identity[identity] = jax.device_get(spec.env_config)
        configs.append(host_by_identity[identity])

    def stack(*values: object) -> Array:
        """Stack matching host leaves and upload this whole field once."""
        dtype = jnp.result_type(*values)
        return jnp.asarray(
            np.stack([np.asarray(value, dtype=dtype) for value in values])
        )

    return cast(EnvConfig, jax.tree.map(stack, *configs))


def normalize_episode_specs(
    maps: Iterable[MapInput] | None,
    num_episodes: int,
    team_a_roster: Sequence[AgentClassName],
    team_b_roster: Sequence[AgentClassName],
    score_threshold: int,
    max_steps: int,
    *,
    red_zone_depth: float,
    task: TaskName = "tdm",
) -> tuple[EpisodeSpec, ...]:
    """Resolve map choices into an exact cyclic episode schedule.

    Parameters
    ----------
    maps : Iterable[MapInput] | None
        Integer IDs, TDMMapInfo or scalar EnvConfig entries. A TDMMapInfo
        must be the task's current entry (list_tdm_maps or list_ctf_maps). None
        uses the task's test maps (47-51 in both modes today); an explicit
        sequence must not be empty.
    num_episodes : int
        Positive total count, already validated by the caller.
    team_a_roster : Sequence[AgentClassName]
        Ordered classes for map-built Team A configs.
    team_b_roster : Sequence[AgentClassName]
        Ordered classes for map-built Team B configs.
    score_threshold : int
        Score target for map-built configs: TDM points, or CTF captures (pass
        DEFAULT_CTF_SCORE_THRESHOLD, 3, for CTF's default).
    max_steps : int
        Horizon in ticks for map-built configs.
    red_zone_depth : float
        Required keyword: Red Zone depth in map units for map-built configs
        (a Python float; 0.0 keeps one point per death). There is no default,
        so every caller states the rule it means; pass
        tasks.DEFAULT_TDM_RED_ZONE_DEPTH (5.0) for today's default. Under
        ``"ctf"`` it must be exactly 0.0, because CTF has no Red Zone.
    task : TaskName, default="tdm"
        The mode map-built configs play: ``"tdm"`` or ``"ctf"``, built with
        tasks.make_standard_config. Explicit EnvConfig entries keep their own
        mode; evaluate checks it against its task.

    Returns
    -------
    tuple[EpisodeSpec, ...]
        Tuple of num_episodes EpisodeSpec rows with IDs 1..N. Choices cycle in
        supplied order. Repeated IDs reuse one factory config; explicit configs
        are kept exactly and receive no inferred map label.

    Raises
    ------
    TypeError
        A choice is neither EnvConfig, TDMMapInfo nor an integer ID, or
        red_zone_depth is not a Python float (Core's check on a map-built
        config).
    ValueError
        Choices are empty, task is not a task name, or a map-built config is
        invalid, including a red_zone_depth that Core rejects or a CTF depth
        other than 0.0.

    Notes
    -----
        Host setup only. Explicit configs ignore the roster/rule arguments and are
        validated later by evaluate_episodes; evaluate checks supplied rules
        against them separately. No bank exchange, phase-based map selection or
        random episode sampling occurs.
    """
    choices = tuple(default_maps("evaluation", task) if maps is None else maps)
    if not choices:
        raise ValueError("maps must contain at least one map or configuration")
    resolved: list[tuple[int | None, EnvConfig]] = []
    cache: dict[int, EnvConfig] = {}
    for item in choices:
        if isinstance(item, EnvConfig):
            resolved.append((None, item))
            continue
        map_id = listed_map_id(item, task) if isinstance(item, TDMMapInfo) else item
        if isinstance(map_id, bool) or not isinstance(map_id, Integral):
            raise TypeError(
                "maps must contain integer map IDs, TDMMapInfo or EnvConfig"
            )
        map_id = int(map_id)
        if map_id not in cache:
            cache[map_id] = make_standard_config(
                task,
                map_id=map_id,
                team_a_roster=team_a_roster,
                team_b_roster=team_b_roster,
                score_threshold=score_threshold,
                max_steps=max_steps,
                red_zone_depth=red_zone_depth,
            )
        resolved.append((map_id, cache[map_id]))
    return tuple(
        EpisodeSpec(index + 1, config, map_id)
        for index in range(num_episodes)
        for map_id, config in (resolved[index % len(resolved)],)
    )


@dataclass
class _MetricTable:
    """Preallocate selected host metric rows, using NaN for unavailable values."""

    names: tuple[str, ...]
    ids: tuple[int, ...]
    rows: dict[int, int]
    values: NDArray[np.float32]

    @classmethod
    def create(cls, names: tuple[str, ...], ids: Iterable[int]) -> "_MetricTable":
        """Allocate rows in sorted ID order; an empty selection allocates no value
        rows.
        """
        ordered = tuple(sorted(ids))
        return cls(
            names,
            ordered,
            {value: index for index, value in enumerate(ordered)},
            np.full((len(ordered), len(names)), np.nan, dtype=np.float32),
        )

    def append(self, episode_id: int, values: MetricValues | None, lane: int) -> None:
        """Store one selected completion's valid values without retaining device
        history.
        """
        if episode_id not in self.rows:
            return
        if values is None:
            raise RuntimeError("requested episode metrics were not produced")
        self.values[self.rows[episode_id]] = np.where(
            values.valid[lane], values.values[lane], np.nan
        )

    def columns(
        self,
        specs: dict[int, EpisodeSpec],
        identity: dict[str, str | None],
        config_ids: dict[int, str],
    ) -> Columns:
        """Build aligned identity and value columns in the fixed output schema order."""
        if not self.ids:
            return {}
        columns: Columns = {
            **{
                name: np.asarray([value] * len(self.ids))
                for name, value in identity.items()
            },
            "episode_id": np.asarray(self.ids, dtype=np.int32),
            "seed_id": np.asarray(
                [specs[value].random_seed_id for value in self.ids], dtype=np.uint32
            ),
            "map_id": np.asarray([specs[value].map_id for value in self.ids]),
            "config_id": np.asarray(
                [config_ids[id(specs[value].env_config)] for value in self.ids]
            ),
        }
        configs = {
            id(specs[value].env_config): specs[value].env_config for value in self.ids
        }
        profiles = {
            identity: jax.device_get(config.agent_profile)
            for identity, config in configs.items()
        }
        classes = np.asarray(
            [profiles[id(specs[value].env_config)].class_ids for value in self.ids]
        )
        active = np.asarray(
            [profiles[id(specs[value].env_config)].active_mask for value in self.ids]
        )
        for slot in range(10):
            columns[f"agent_{slot}_class_id"] = classes[:, slot]
            columns[f"agent_{slot}_active"] = active[:, slot]
        columns.update(
            {name: self.values[:, index] for index, name in enumerate(self.names)}
        )
        return {name: columns[name] for name in (*IDENTITY_COLUMNS, *self.names)}


def _played_task(specs: Sequence[EpisodeSpec]) -> TaskName:
    """Return the one task an exact schedule plays.

    specs is a nonempty EpisodeSpec sequence. Every config must be in one
    task's mode: Team Deathmatch ("tdm") or Capture the Flag ("ctf"). Raise
    ValueError for a mode that is not released yet (check_mode_released), for a
    neutral or King of the Hills config ("evaluation plays
    only 'tdm' and 'ctf' configs, not task_mode 0") and for a schedule that
    mixes the two modes. Host-only; reads each config's task_mode int.
    """
    modes = {int(spec.env_config.task_mode) for spec in specs}
    for mode in sorted(modes):
        check_mode_released(mode)
    tasks = {task_for_mode(mode) for mode in modes}
    if None in tasks:
        raise ValueError(
            f"evaluation plays only {' and '.join(map(repr, released_task_names()))} "
            "configs, "
            f"not task_mode {min(m for m in modes if task_for_mode(m) is None)}"
        )
    if len(tasks) > 1:
        raise ValueError(
            "every episode config must play one mode; this schedule mixes "
            f"task_mode {sorted(modes)[0]} and {sorted(modes)[1]}"
        )
    return cast(TaskName, tasks.pop())


def _run_evaluation(
    team_a: System | Policy | str,
    team_b: System | Policy | str,
    episodes: Sequence[EpisodeSpec],
    *,
    seed: int = 0,
    num_envs: int = 128,
    keep_batch_size: bool = False,
    metrics: MetricMode = "priority",
    full_metrics_episodes: Iterable[int] = (),
    replay_episodes: Iterable[int] = (),
    output_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    writer: RunWriter | None = None,
    phase: str = "evaluation",
    pass_id: str = "1",
    chunk_size: int = 16,
    run_id: str | None = None,
    contract: dict[str, object] | None = None,
    saved: tuple[dict[str, object], dict[str, object]] | None = None,
    source_choices: Sequence[EpisodeSpec] | None = None,
    registered_maps: Mapping[int, Mapping[str, Any]] | None = None,
    _verify_only: bool = False,
) -> EvaluationResult:
    """Execute already resolved frozen methods through the chunk/refill authority.

    Parameters
    ----------
    team_a : System | Policy | str
        Frozen Team A method or built-in name. Numerical variables and memory
        templates are snapshotted once. No learning update is performed.
    team_b : System | Policy | str
        Frozen Team B method with separate episode memory. Host sessions remain
        caller-owned; this function cannot freeze or undo their external effects.
    episodes : Sequence[EpisodeSpec]
        EpisodeSpec sequence in scheduling order. Each item supplies
        an exact scalar config, a unique positive int32 episode ID, an
        optional seed ID and an optional authored start. Banks are not
        exchanged. Configs must pass Core's host validator: rule scalars
        are Python int/float values, while array fields are JAX arrays.
        Every config plays one mode, Team Deathmatch or Capture the Flag
        (_played_task); the game handle plays that mode.
    seed : int
        Root uint32 integer, default 0. Episode seed IDs and local step
        counts determine streams independently of scheduling order.
    num_envs : int
        Positive maximum batch size, default 128. The actual batch is
        capped by pending episodes unless keep_batch_size is True.
    keep_batch_size : bool, default=False
        Keep num_envs lanes even when fewer games remain, including on resume.
        Unused lanes are inactive before method initialization and produce no
        actions, transitions or records. Their inputs have valid=False. This
        preserves compiled batch shapes across short validation schedules.
    metrics : MetricMode
        "priority" by default; "full" adds all full metrics for every
        episode, and "none" skips default collection. Explicit full metric
        selections still collect their full and priority values.
    full_metrics_episodes : Iterable[int]
        Episode IDs selected for full metrics, default
        empty. Every selected ID must appear in episodes.
    replay_episodes : Iterable[int]
        Episode IDs selected for replay capture, default empty.
        Every selected ID must appear in episodes. Without a writer, replay
        objects are returned in memory; capture does not require a folder.
        Each replay records each team's name and the name of the method that
        plays each champion slot (a ``team(...)`` names its members per slot).
    output_dir : str | Path | None
        Optional parent folder for a new run. RunWriter creates a
        run folder below it. This call closes the writer it creates.
    resume_from : str | Path | None
        Optional existing run folder. Resume the same recorded
        pass and schedule, skipping its durably completed episode IDs.
        Partial episodes restart; policy memory is not a saved checkpoint.
        Batch size and chunk size may change. Supply this or output_dir,
        not both.
    writer : RunWriter | None
        Optional caller-owned open RunWriter. This call starts the named
        pass, writes and flushes its results, and records failures. It leaves
        the writer open. Do not also supply output_dir or resume_from.
    phase : str
        Nonempty saved label, default "evaluation". It does not choose
        maps, enforce map enrollment or change the supplied game conditions.
        With a writer, "tournament" selects match tables and requires pairing
        metadata; run_tournament supplies that metadata.
    pass_id : str
        Nonempty pass label, default "1". Together with phase it names
        the writer pass; resume checks that its saved details still match.
    chunk_size : int
        Positive number of steps per scheduling chunk, default 16.
        Finished lanes keep their terminal state until the chunk ends;
        pending episodes then replace those lanes and reset actor memory.
    run_id : str | None
        Optional in-memory run identity. The default is a fresh generated
        identity. With a writer, any supplied value must equal writer.run_id.
    contract : dict | None
        Private resolved evaluation contract, default None for the historical
        schedule route. Public resolvers supply versioned conditions and source
        evidence. This executor does not apply map defaults or expand schedules.
    saved : tuple[dict, dict] | None
        Private saved manifest/pass snapshot read before output mutation. None
        means no earlier snapshot was supplied. Scientific identity is checked
        again by the writer before recovery.
    source_choices : Sequence[EpisodeSpec] | None
        Complete ordered sources for a newly resolved generated schedule. Include
        unplayed choices. None preserves a resumed contract's saved references.
    registered_maps : mapping or None
        Private exact source map identities from an immutable tournament snapshot.
        None uses the current catalog. Supplied entries still require an approved
        current or historical identity and exact source geometry.
    _verify_only : bool, default=False
        Private read-only check of an existing saved pass. True returns empty
        result rows after the writer's shared identity/start checks, before any
        writer creation, method initialization or environment execution. The
        check keeps the saved pass's recorded code_revision (or its absence),
        so games saved by older source still verify; ordinary writer recovery
        still checks the current source identity.

    Returns
    -------
    EvaluationResult
        Without a writer, priority_metrics and full_metrics map column names to
        one-dimensional NumPy arrays ordered by episode ID;
        metric values are float32 and unavailable values are NaN. Unselected
        tables are empty dicts. These columns can be passed to pandas.DataFrame.
        With a writer, metric tables and replays stay in its files, and their
        in-memory result fields are empty. paths names those files, or is None.
        episodes contains compact results from this call. completed_episode_ids
        includes both earlier durable completions and this call's completions.
        metadata records the actual schedule, policies, settings and run identity.

    Raises
    ------
    TypeError
        A config, authored start or numerical policy input has an
        unsupported type or dtype.
    ValueError
        A setting, schedule, config, selection or output combination
        is invalid, or saved run details do not match the resumed pass.
        This includes configs of no task's mode or of two modes, and full
        metrics still to play whose task saves another metric schema than the
        run records (a pass keeps its run's schema), all refused before any
        game or file change.
    RuntimeError
        The writer is closed/failed, or execution violates an
        internal completion or requested-metric contract.
    OSError
        Run files cannot be opened, locked, read or written.

    This is a Python scheduling boundary, not a function to wrap in jax.jit.
    JAX policies run in compiled batches with dynamic variables and actor memory.
    If either policy uses host execution, policy calls run in Python and add
    per-step transfers. Both routes copy completion data to the host per chunk.
    Mutable NumPy policy values are copied at entry; input descriptions are not
    edited. Policy/provider errors propagate, including provider timeouts.
    """
    team_a = freeze_evaluation_method(team_a)
    team_b = freeze_evaluation_method(team_b)
    legacy = isinstance(team_a, Policy) and isinstance(team_b, Policy)
    specs = tuple(episodes)
    if not specs:
        raise ValueError("episodes must contain at least one specification")
    if type(keep_batch_size) is not bool:
        raise ValueError("keep_batch_size must be a bool")
    requested_batch_size = positive_int(num_envs, "num_envs")
    batch_size = (
        requested_batch_size
        if keep_batch_size
        else min(requested_batch_size, len(specs))
    )
    chunk_size = positive_int(chunk_size, "chunk_size")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or not 0 <= seed <= 0xFFFFFFFF
    ):
        raise ValueError("seed must be a uint32 integer")
    spec_by_id = {spec.episode_id: spec for spec in specs}
    if len(spec_by_id) != len(specs):
        raise ValueError("episode IDs must be unique")
    validated: set[int] = set()
    validated_starts: set[tuple[int, int]] = set()
    for spec in specs:
        episode_id = positive_int(spec.episode_id, "episode_id")
        if episode_id > np.iinfo(np.int32).max:
            raise ValueError("episode IDs must fit int32")
        if (
            isinstance(spec.random_seed_id, bool)
            or not isinstance(spec.random_seed_id, Integral)
            or not 0 <= spec.random_seed_id <= 0xFFFFFFFF
        ):
            raise ValueError("episode seed IDs must be uint32 integers")
        if spec.initial_state is not None:
            start_identity = (id(spec.env_config), id(spec.initial_state))
            if start_identity not in validated_starts:
                validate_scenario_initial_state(spec.env_config, spec.initial_state)
                validated_starts.add(start_identity)
        if id(spec.env_config) not in validated:
            run_config_check(validate_env_config, spec.env_config)
            validated.add(id(spec.env_config))
    task = _played_task(specs)
    if writer is not None and (output_dir is not None or resume_from is not None):
        raise ValueError("writer cannot be combined with output_dir or resume_from")
    if output_dir is not None and run_id is not None:
        raise ValueError(
            "run_id is for in-memory results or an existing writer; "
            "new runs allocate their own ID"
        )
    if not phase or not pass_id:
        raise ValueError("phase and pass_id must be nonempty")
    env = make(
        task,
        num_envs=batch_size,
        metrics=metrics,
        full_metrics_episodes=full_metrics_episodes,
        replay_episodes=replay_episodes,
    )
    full_selection = env.full_metrics_episodes
    replay_selection = env.replay_episodes
    for name, selected in (
        ("full_metrics_episodes", full_selection),
        ("replay_episodes", replay_selection),
    ):
        if not set(selected) <= spec_by_id.keys():
            raise ValueError(f"{name} contains an episode outside the schedule")
    full_ids = set(spec_by_id) if metrics == "full" else set(full_selection)
    priority_ids = set(spec_by_id) if metrics != "none" else full_ids
    execution_a, variables_a, base_carry_a = prepare_evaluation_system(team_a)
    execution_b, variables_b, base_carry_b = prepare_evaluation_system(team_b)
    native = team_a.execution == team_b.execution == "jax"
    # The options this pass's games compile under, for its record: the policy
    # on the JAX route; the host route's environment step options otherwise.
    ran_under = outer_jit_compiler_options() if native else early_launch_off_options()
    device = None
    if native:
        placements = {
            current
            for value in jax.tree.leaves((variables_a, variables_b))
            if isinstance(value, Array)
            for current in value.devices()
        }
        if len(placements) == 1:
            device = next(iter(placements))
        elif not placements:
            device = cast(Any, jax.local_devices()[0])
        # A caller's existing multi-device arrays keep their placement.

    def place[T](value: T) -> T:
        """Commit newly prepared numerical inputs once to the selected device."""
        return cast(T, jax.device_put(value, device)) if device is not None else value

    if native:
        variables_a, variables_b, base_carry_a, base_carry_b = place(
            (variables_a, variables_b, base_carry_a, base_carry_b)
        )
    for cfg in {id(spec.env_config): spec.env_config for spec in specs}.values():
        validate_evaluation_rosters(
            execution_a,
            execution_b,
            cfg,
            variables_a=variables_a,
            variables_b=variables_b,
        )
    recording = bool(
        writer is not None
        or output_dir is not None
        or resume_from is not None
        or replay_selection
    )
    # A run's full_metrics.csv has one column list, so a pass keeps the metric
    # schema its run recorded (a Capture the Flag run saved before
    # "marlbg.ctf.scalar" existed says "marlbg.tdm.scalar" 15); a new run, or
    # results kept in memory, take the task's.
    task_schema = metric_schema_for_task_mode(TASK_MODES[task])
    if writer is not None:
        run_schema = writer.metric_schema
    elif resume_from is not None:
        run_details = (
            saved[0]
            if saved is not None
            else json.loads((Path(resume_from) / "run_details.json").read_bytes())
        )
        run_schema = cast(
            tuple[str, int],
            (
                run_details.get("metric_schema_id"),
                run_details.get("metric_schema_version"),
            ),
        )
    else:
        run_schema = task_schema
    metric_schema_id, metric_schema_version = run_schema
    metadata: dict[str, object] = {
        "metric_schema_id": metric_schema_id,
        "metric_schema_version": metric_schema_version,
        "seed": int(seed),
        "rng_protocol": "episode-fold-in-v1",
        "phase": phase,
        "pass_id": pass_id,
        "num_episodes": len(specs),
        "episode_ids": sorted(spec_by_id),
        "num_envs": batch_size,
        "chunk_size": chunk_size,
        "metrics": metrics,
        "full_metrics_episodes": sorted(full_ids),
        "replay_episodes": list(replay_selection),
        "policies": [
            policy_description(
                team,
                team.variables,
                team.initial_carry,
                include_digests=recording or contract is not None,
            )
            if isinstance(team, Policy)
            else normalize_system_registration(team, phase=phase, frozen=True)[1]
            for team in (team_a, team_b)
        ],
    }
    if not legacy:
        metadata["rng_protocol"] = "evaluation-systems-v1"
    from marl_battlegrounds.evaluation._recording.sampling_evidence import (
        method_sampling_fact,
    )

    if recording:
        from marl_battlegrounds.evaluation.evaluation_conditions import read_saved_pass

        saved_sampling_pass = (
            saved
            if saved is not None
            else read_saved_pass(None, writer, phase, pass_id)
        )
        if saved_sampling_pass is None:
            metadata["method_sampling"] = {
                "team_a": method_sampling_fact(team_a),
                "team_b": method_sampling_fact(team_b),
            }
        else:
            previous_details = cast(
                Mapping[str, object], saved_sampling_pass[1]["details"]
            )
            # Keep old pass facts or their absence; current actors cannot
            # establish how earlier games used randomness.
            if "method_sampling" in previous_details:
                metadata["method_sampling"] = previous_details["method_sampling"]
        metadata.update(
            capture_recording_provenance(
                num_envs=batch_size, compiler_options=ran_under
            )
        )
        if _verify_only and saved_sampling_pass is not None:
            # Old games keep their original source evidence during inspection.
            # Ordinary writer recovery still checks the current source identity.
            saved_details = cast(
                Mapping[str, object], saved_sampling_pass[1]["details"]
            )
            if "code_revision" in saved_details:
                metadata["code_revision"] = saved_details["code_revision"]
            else:
                metadata.pop("code_revision", None)
        if device is not None:
            runtime = cast(dict[str, object], metadata["runtime_provenance"])
            metadata["runtime_provenance"] = {
                **runtime,
                "backend": device.platform,
                "device": device.device_kind,
                "runtime_version": " ".join(device.client.platform_version.split())
                or None,
            }
    else:
        from marl_battlegrounds.evaluation.runtime_provenance import (
            capture_execution_settings,
        )

        # Reading the declared XLA flags is free, so in-memory results report
        # them too. Sampling inspection is setup-only (at most one scalar read
        # from the device), so in-memory summaries label intervals as saved
        # runs do.
        metadata["execution_settings"] = capture_execution_settings(ran_under)
        metadata["method_sampling"] = {
            "team_a": method_sampling_fact(team_a),
            "team_b": method_sampling_fact(team_b),
        }
    schedule: dict[int, dict[str, object]] = {}
    if contract is None:
        configs = {id(spec.env_config): spec.env_config for spec in specs}

        def normalize(value: object) -> Array:
            """Convert a resolved config leaf to the numerical form used by content
            hashing.
            """
            return jnp.asarray(value)

        configuration_records = {
            key: configuration_identity(jax.tree.map(normalize, config))
            for key, config in configs.items()
        }
        config_ids = {key: value[0] for key, value in configuration_records.items()}
        metadata["configurations"] = {
            key: value for key, value in configuration_records.values()
        }
        schedule: dict[int, dict[str, object]] = {}
        if recording:
            starts = {
                id(spec.initial_state): spec.initial_state
                for spec in specs
                if spec.initial_state is not None
            }
            start_digests = {key: _tree_digest(value) for key, value in starts.items()}
            schedule = {
                spec.episode_id: {
                    **({} if spec.metadata is None else spec.metadata),
                    "episode_id": spec.episode_id,
                    "seed_id": spec.random_seed_id,
                    "map_id": spec.map_id,
                    "configuration_digest": config_ids[id(spec.env_config)],
                    "initial_state_digest": (
                        start_digests[id(spec.initial_state)]
                        if spec.initial_state is not None
                        else None
                    ),
                    "expected_horizon": int(spec.env_config.max_steps)
                    - (
                        int(spec.initial_state.step_count)
                        if spec.initial_state is not None
                        else 0
                    ),
                }
                for spec in specs
            }
        if recording:
            metadata["schedule_digest"] = sha256(
                _json_bytes(_json_value(list(schedule.values())))
            ).hexdigest()
    else:
        schedule, configuration_contents, config_ids = prepare_schedule(
            specs,
            registered_maps=registered_maps,
            saved_declarations=None
            if saved is None
            else cast(Mapping[str, object], saved[1].get("episodes")),
        )
        saved_details = (
            {} if saved is None else cast(dict[str, object], saved[1]["details"])
        )
        old_contract = cast(
            dict[str, object], saved_details.get("evaluation_contract", {})
        )
        if source_choices is not None:
            choices = prepare_source_choices(
                source_choices, schedule, configuration_contents, config_ids
            )
            if old_contract and choices != old_contract.get("source_choices"):
                raise ValueError("explicit maps differ from the saved source choices")
            contract["source_choices"] = choices
        elif contract.get("source_choices"):
            old_contents = cast(
                dict[str, dict[str, object]], saved_details.get("configurations", {})
            )
            for choice in cast(list[dict[str, object]], contract["source_choices"]):
                identifier = cast(str, choice["source_config_id"])
                if identifier not in configuration_contents:
                    content = old_contents.get(identifier)
                    if content is None:
                        raise ValueError("saved source choice lacks matching content")
                    try:
                        restore_recorded_config(content, identifier, validate=False)
                    except ValueError as error:
                        raise ValueError(
                            "saved source choice lacks matching content"
                        ) from error
                    configuration_contents[identifier] = content
        metadata["configurations"] = configuration_contents
        metadata["schedule_digest"] = sha256(
            _json_bytes(_json_value(list(schedule.values())))
        ).hexdigest()
        metadata["evaluation_contract"] = contract
    # Raw in-memory access uses the same exact declarations without triggering IO.
    descriptions = cast(list[dict[str, object]], metadata["policies"])
    policies: dict[str, object] = dict(
        zip(("team_a", "team_b"), descriptions, strict=True)
    )
    pass_details = dict(metadata)
    metadata["schedule"] = schedule
    registrations = {
        name: normalize_system_registration(value, phase=phase)
        for name, value in policies.items()
    }
    metadata["systems"] = {key: value for key, value in registrations.values()}
    metadata["system_ids"] = {name: value[0] for name, value in registrations.items()}
    # Factories validate recording identity without opening resources. Pending
    # work enters their contexts below, after the writer owns failure reporting.
    resource_scopes = [
        team.resource_scope(recording)
        for team in (team_a, team_b)
        if isinstance(team, System) and team.resource_scope is not None
    ]
    # Full metrics still to play must have the run's schema. Checked before the
    # writer opens, so a refused pass is never registered.
    done = cast(
        Iterable[int],
        () if saved is None else saved[1].get("completed_episode_ids", ()),
    )
    if not _verify_only and run_schema != task_schema and full_ids - set(done):
        raise ValueError(
            f"this run saves {run_schema[0]} version {run_schema[1]} full metrics, "
            f"and {task!r} games save {task_schema[0]} version {task_schema[1]}; "
            "start a new run for these games"
        )
    if _verify_only:
        if saved is None:
            raise ValueError("Read-only verification requires a saved pass")
        pass_key, _, _ = _prepare_pass_identity(
            saved[0], phase, pass_id, policies, None, pass_details
        )
        RunWriter._validate_saved_starts(
            saved[0], allow_pending=True, pass_key=pass_key
        )
        return EvaluationResult({}, {}, (), metadata, (), None)
    with ExitStack() as cleanup:
        if writer is None and (output_dir is not None or resume_from is not None):
            writer = cleanup.enter_context(
                RunWriter(
                    output_dir=output_dir,
                    resume_from=resume_from,
                    phase=phase,
                    pass_id=pass_id,
                    policies=policies,
                    task=task,
                    details=pass_details,
                    _expected_run_id=run_id if resume_from is not None else None,
                )
            )
        elif writer is not None:
            if run_id is not None and run_id != writer.run_id:
                raise ValueError("run_id differs from the writer identity")
            writer.start_pass(
                phase=phase, pass_id=pass_id, policies=policies, details=pass_details
            )

            def record_failure(
                exception_type: object,
                error: BaseException | None,
                traceback: object,
                recorder: RunWriter = writer,
            ) -> None:
                """Record an escaping failure without taking ownership of the caller's
                writer.
                """
                if error is not None:
                    recorder.record_failure(error)

            cleanup.push(record_failure)
        if writer is not None:
            if run_id is not None and run_id != writer.run_id:
                raise ValueError("run_id differs from the writer identity")
            run_id = writer.run_id
        elif run_id is None:
            run_id = "in-memory-" + uuid4().hex
        metadata["run_id"] = run_id
        identity = {
            "run_id": run_id,
            "phase": phase,
            "pass_id": pass_id,
            "team_a_policy": team_a.name,
            "team_b_policy": team_b.name,
            "checkpoint_id": None,
        }
        previous: frozenset[int] = frozenset()
        if writer is not None:
            writer.register_episodes(schedule.values())
            previous = writer.completed_episode_ids
            if contract is not None:
                writer.mark_pass_result(
                    "incomplete", schedule_digest=str(metadata["schedule_digest"])
                )
        pending = tuple(spec for spec in specs if spec.episode_id not in previous)
        if not pending:
            if writer is not None and writer.host_evidence:
                metadata["host_evidence"] = writer.host_evidence
            metadata["completion_order"] = []
            if writer is not None and contract is not None:
                writer.mark_pass_result(
                    "complete", schedule_digest=str(metadata["schedule_digest"])
                )
            if writer is not None and writer._waiting:
                return EvaluationResult({}, {}, (), metadata, tuple(sorted(previous)))
            return EvaluationResult(
                {},
                {},
                (),
                metadata,
                tuple(sorted(previous)),
                writer.paths if writer is not None else None,
            )
        evidence = (
            HostRun(
                run_id,
                phase,
                pass_id,
                writer.run_dir if writer is not None else None,
                metadata,
                writer.record_host_evidence if writer is not None else None,
                previous,
            )
            if resource_scopes
            else None
        )
        if writer is not None:
            writer._evidence_watches = evidence is not None
            cleanup.callback(setattr, writer, "_evidence_watches", False)
        if evidence is not None:
            cleanup.enter_context(evidence.scope())
        for scope in resource_scopes:
            cleanup.enter_context(scope)
        effective_batch_size = (
            batch_size if keep_batch_size else min(batch_size, len(pending))
        )
        if effective_batch_size != batch_size:
            metadata["num_envs"] = effective_batch_size
            runtime = cast(dict[str, object], metadata["runtime_provenance"])
            metadata["runtime_provenance"] = {
                **runtime,
                "environment_count": effective_batch_size,
                "batch_shape": [effective_batch_size],
            }
            pass_details.update(
                num_envs=effective_batch_size,
                runtime_provenance=metadata["runtime_provenance"],
            )
            if writer is not None:
                writer.start_pass(
                    phase=phase,
                    pass_id=pass_id,
                    policies=policies,
                    details=pass_details,
                )
        batch_size = effective_batch_size
        if writer is not None:
            # Replays name each champion's controller from the live methods.
            writer._name_replay_controllers(  # pyright: ignore[reportPrivateUsage]
                team_a, team_b
            )
        env = make(
            task,
            num_envs=batch_size,
            metrics=metrics,
            full_metrics_episodes=full_selection,
            replay_episodes=replay_selection,
        )
        priority = _MetricTable.create(
            PRIORITY_METRIC_NAMES, priority_ids if writer is None else ()
        )
        full = _MetricTable.create(
            cast(tuple[str, ...], saved_metric_names(*run_schema)),
            full_ids if writer is None else (),
        )
        replays: list[ReplayArtifactV4 | ReplayArtifactV5] = []
        collector = None
        if replay_selection and writer is None:

            def context(
                packet: ReplayPackets,
            ) -> tuple[
                EvaluationEpisodeContextV4 | EvaluationEpisodeContextV5,
                RuntimeProvenanceV1,
            ]:
                """Build known context for the first packet of one selected in-memory
                replay, naming each champion slot's controller from the live
                team_a and team_b methods.
                """
                return build_recording_context(
                    packet.config,
                    run_id=run_id,
                    phase=phase,
                    pass_id=pass_id,
                    episode=schedule[int(packet.episode_id)],
                    policies=policies,
                    details=metadata,
                    slot_controller_names=controller_names_by_slot(
                        team_a, team_b, packet.config
                    ),
                )

            collector = ReplayCollector(context)
            cleanup.callback(collector.close)
        env = place(env)
        metadata["execution_layout"] = {
            "device": str(device) if device is not None else "Caller context",
            "allocated_lanes": batch_size,
        }
        initial_a = initial_policy_carry(base_carry_a, batch_size) if legacy else ()
        initial_b = initial_policy_carry(base_carry_b, batch_size) if legacy else ()
        initial_a, initial_b = place((initial_a, initial_b))
        root = place(jax.random.key(int(seed)))
        lanes = list(pending[:batch_size])
        # Authored starts prepared in this call; `pending` keeps their specs alive.
        authored_starts: dict[tuple[int, int], InitialSnapshot] = {}
        real_lane_count = len(lanes)
        # Padding IDs cannot alias any real game, including completed resume rows.
        padding_count = batch_size - real_lane_count
        if padding_count > np.iinfo(np.int32).max - len(spec_by_id):
            raise ValueError("not enough unused positive int32 IDs for padding")
        candidate = 1
        while len(lanes) < batch_size:
            if candidate not in spec_by_id:
                lanes.append(EpisodeSpec(candidate, lanes[0].env_config))
            candidate += 1

        def seeds() -> Array:
            """Read the current lane schedule's independent uint32 random-stream IDs."""
            return place(
                jnp.asarray([spec.random_seed_id for spec in lanes], dtype=jnp.uint32)
            )

        def ids() -> Array:
            """Read current lane episode identities as positive int32 values."""
            return place(
                jnp.asarray([spec.episode_id for spec in lanes], dtype=jnp.int32)
            )

        lane_seeds = seeds()
        reset_keys = episode_keys(root, lane_seeds, jnp.zeros(batch_size, jnp.int32), 0)
        observations, state = cast(
            tuple[Observations, EnvironmentState],
            _reset(
                env,
                reset_keys,
                place(_stack_configs(lanes)),
                ids(),
                initial=place(_initial_snapshots(lanes, reset_keys, authored_starts)),
            ),
        )
        if padding_count:
            padding = jnp.arange(batch_size) >= real_lane_count
            # Finished-lane handling already skips actions, transitions and records.
            # Set this before init so custom memory sees the correct valid mask.
            state = state._replace(
                done=state.done._replace(truncated=state.done.truncated | padding),
                collect_metrics=state.collect_metrics & ~padding,
                collect_full_metrics=state.collect_full_metrics & ~padding,
                collect_replay=state.collect_replay & ~padding,
            )
        carry: _Carry | _SystemCarry
        if legacy:
            carry = _Carry(
                observations, state, initial_a, initial_b, _empty_completed(state)
            )
        else:
            memory = _init_system_pair(
                execution_a,
                execution_b,
                variables_a,
                variables_b,
                (base_carry_a, base_carry_b),
                observations,
                state,
                episode_keys(root, lane_seeds, jnp.zeros(batch_size, jnp.int32), 3),
            )
            # Members are recorded only in saved runs, for Systems that have them.
            members = (
                _Members(
                    jnp.full((batch_size, 10), -1, jnp.int32),
                    jnp.full((batch_size, 10), -1, jnp.int32),
                )
                if writer is not None
                and (
                    has_members(execution_a.component_count)
                    or has_members(execution_b.component_count)
                )
                else None
            )
            carry = _SystemCarry(
                observations,
                state,
                memory,
                _empty_completed(state, members),
                members,
            )
        carry = place(carry)
        observed_devices = sorted(
            {
                str(placed_device)
                for leaf in jax.tree.leaves((carry, variables_a, variables_b))
                if isinstance(leaf, Array)
                for placed_device in leaf.devices()
            }
        )
        cast(dict[str, object], metadata["execution_layout"])[
            "observed_numerical_devices"
        ] = observed_devices
        next_episode = batch_size
        results: dict[int, EpisodeResult] = {}

        empty_completed = place(jnp.zeros(batch_size, jnp.bool_))
        while len(results) < len(pending):
            carry = carry._replace(
                completed=carry.completed._replace(
                    completed=empty_completed,
                )
            )
            before_chunk = carry.state
            assignments = None
            try:
                if isinstance(carry, _SystemCarry):
                    runner = _jax_system_chunk if native else _host_system_chunk
                    carry, (packets, assignments) = cast(
                        tuple[
                            _SystemCarry,
                            tuple[ReplayPackets | None, CollectedAssignments | None],
                        ],
                        runner(
                            env,
                            execution_a,
                            execution_b,
                            variables_a,
                            variables_b,
                            carry,
                            root,
                            lane_seeds,
                            chunk_size,
                            capture_routes=writer is not None,
                        ),
                    )
                elif native:
                    carry, packets = cast(
                        tuple[_Carry, ReplayPackets | None],
                        _jax_chunk(
                            env,
                            team_a.apply,
                            team_b.apply,
                            variables_a,
                            variables_b,
                            carry,
                            root,
                            lane_seeds,
                            chunk_size,
                        ),
                    )
                else:
                    carry, packets = _host_chunk(
                        env,
                        cast(Policy, team_a),
                        cast(Policy, team_b),
                        variables_a,
                        variables_b,
                        carry,
                        root,
                        lane_seeds,
                        chunk_size,
                    )
                if evidence is not None:
                    evidence.flush()
                if writer is not None and assignments is not None:
                    if isinstance(carry, _SystemCarry) and carry.members is not None:
                        writer._stage_members(_finished_members(carry.completed))
                    writer._write_collected(
                        evaluation_record_batch(
                            before_chunk,
                            carry.completed,
                            packets,
                            assignments,
                        )
                    )
                    summary_fields = (
                        "completed",
                        "episode_id",
                        "outcome",
                        "length",
                        "scores",
                        "decision_step",
                        "lifecycle_error",
                    )
                    summary_values = jax.device_get(
                        tuple(getattr(carry.completed, name) for name in summary_fields)
                    )
                    completed = carry.completed._replace(
                        **dict(zip(summary_fields, summary_values, strict=True)),
                        priority=None,
                        full=None,
                    )
                    packets = None
                else:
                    completed, packets = jax.device_get((carry.completed, packets))
                publication = completed.info._replace(replay=packets)
                if writer is not None:
                    if assignments is None:
                        if completed.members is not None:
                            writer._stage_members(_finished_members(completed))
                        writer.write(publication)
                else:
                    validate_recording_errors(publication)
                    if packets is not None and collector is not None:
                        replays.extend(collector.write(packets))
                if evidence is not None and writer is not None:
                    evidence.completed(writer.completed_episode_ids)
            except BaseException as error:
                error.add_note(
                    f"Evaluation policies {team_a.name!r}/{team_b.name!r}; "
                    f"active episode IDs {[spec.episode_id for spec in lanes]}"
                )
                raise
            replace = np.zeros(batch_size, dtype=bool)
            for lane in np.flatnonzero(completed.completed):
                episode_id = int(completed.episode_id[lane])
                if episode_id in results:
                    raise RuntimeError("duplicate completed episode emitted")
                spec = spec_by_id[episode_id]
                results[episode_id] = EpisodeResult(
                    episode_id,
                    spec.random_seed_id,
                    spec.map_id,
                    int(completed.outcome[lane]),
                    int(completed.length[lane]),
                    int(completed.scores[lane, 0]),
                    int(completed.scores[lane, 1]),
                    config_ids[id(spec.env_config)],
                )
                priority.append(episode_id, completed.priority, int(lane))
                full.append(episode_id, completed.full, int(lane))
                if next_episode < len(pending):
                    lanes[lane] = pending[next_episode]
                    next_episode += 1
                    replace[lane] = True
            if np.any(replace):
                lane_seeds = seeds()
                mask = place(jnp.asarray(replace))
                reset_keys = episode_keys(
                    root, lane_seeds, jnp.zeros(batch_size, jnp.int32), 0
                )
                observations, state = cast(
                    tuple[Observations, EnvironmentState],
                    _reset(
                        env,
                        reset_keys,
                        place(_stack_configs(lanes)),
                        ids(),
                        carry.state,
                        mask,
                        place(_initial_snapshots(lanes, reset_keys, authored_starts)),
                    ),
                )
                if isinstance(carry, _SystemCarry):
                    memory = replace_initialization_roots(
                        carry.memory,
                        episode_keys(
                            root, lane_seeds, jnp.zeros(batch_size, jnp.int32), 3
                        ),
                        mask,
                    )
                    # A new game's first decision resets its lane's member record.
                    carry = carry._replace(
                        observations=observations, state=state, memory=memory
                    )
                else:
                    carry = _Carry(
                        observations,
                        state,
                        select_policy_carry(mask, initial_a, carry.policy_a),
                        select_policy_carry(mask, initial_b, carry.policy_b),
                        carry.completed,
                    )
                carry = place(carry)
        if evidence is not None:
            evidence.flush()
        if writer is not None:
            if evidence is not None or contract is None:
                writer._save()
            if evidence is not None:
                evidence.completed(writer.completed_episode_ids)
            if contract is not None:
                writer.mark_pass_result(
                    "complete", schedule_digest=str(metadata["schedule_digest"])
                )
        if writer is not None and writer.host_evidence:
            metadata["host_evidence"] = writer.host_evidence
        metadata["completion_order"] = list(results)
        if writer is not None and writer._waiting:
            # A tournament reads its files once, at the end. The record on disk may
            # still be older than this pass.
            return EvaluationResult(
                {},
                {},
                tuple(results[value] for value in sorted(results)),
                metadata,
                tuple(sorted(previous | results.keys())),
            )
        return EvaluationResult(
            priority.columns(spec_by_id, identity, config_ids),
            full.columns(spec_by_id, identity, config_ids),
            tuple(results[value] for value in sorted(results)),
            metadata,
            tuple(sorted(previous | results.keys())),
            {
                **writer.paths,
                **(evidence.paths if evidence is not None else {}),
            }
            if writer is not None
            else None,
            tuple(replays),
        )


def evaluate_scenarios(
    system: str | System | Policy = "tdm-alpha-v2",
    scenario_ids: Sequence[int] = (1,),
    *,
    opponent: str | System | Policy | None = None,
    num_episodes: int = 1,
    seed: int | None = None,
    num_envs: int = 32,
    metrics: MetricMode | None = None,
    replay_episodes: Sequence[int] | None = None,
    output_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
) -> tuple[EvaluationResult, ...]:
    """Run each exact scenario and return its ordinary evaluation result.

    Parameters
    ----------
    system : str or System or Policy, default='tdm-alpha-v2'
        Team A method. Strings use load_method: a built-in policy, saved actor
        directory or trusted module:function factory. Live methods keep their
        normal information limits; caller-owned external sessions stay open.
    scenario_ids : tuple or list of int, default=(1,)
        Distinct packaged scenario IDs from 1 through 8, in execution order.
        Preserve all five configured slots, including dead agents, and every
        authored state field. Do not reset, mirror or shorten these starts.
    opponent : str or System or Policy or None, default=None
        None uses each scenario's prescribed pressure. An explicit Team B method
        makes this a custom comparison. It does not change the authored start.
    num_episodes : int, default=1
        Positive trial count per scenario, at most 2**31 - 1. IDs and seed IDs
        are 1 through this count. Each trial uses the authored state and fresh
        method memory. Repeat this count when resuming an exact saved schedule.
    seed : int or None, default=None
        Evaluator random root. None uses its default on a fresh run and inherits
        the saved root on resume. An explicit value asserts equality on resume.
    num_envs : int, default=32
        Parallel worker count. Keep the batch shape when there are fewer trials;
        padded lanes perform no games. This changes no transition budget.
    metrics : {'priority', 'full', 'none'} or None, default=None
        None uses priority on a fresh run and inherits the saved choice on resume.
        Full metrics are for later analysis, not training.
    replay_episodes : tuple or list of int or None, default=None
        Trial IDs to record. None records none on a fresh run and inherits the
        saved selection on resume. IDs are local to each scenario result.
    output_dir : str or Path or None, default=None
        Optional parent for scenario-<id>/<generated-run> outputs. None creates
        no result files. Each result.run_dir contains its actual child path.
    resume_from : str or Path or None, default=None
        Exact saved result folder for one scenario. Omit output_dir and pass
        that same scenario, methods and trial count. Completed games stay saved;
        an unfinished game restarts at the authored state with fresh memory.

    Returns
    -------
    tuple of EvaluationResult
        One result per scenario, in requested order. Use result.run_dir and
        load_results to read all saved rows, including earlier resumed episodes.

    Raises
    ------
    ValueError, TypeError, OSError
        Invalid IDs, conflicting paths, method/schedule mismatch or input/output
        errors. Shared owners reject invalid inputs before their result writes.
        Execution errors retain completed result paths as exception notes.

    Notes
    -----
    Methods receive no invented history before the starting tick. Death and
    respawn do not start a new episode. Normal result files describe behavior;
    they do not certify protected evaluation, skill, or unseen training content.
    Each resolved method reference is loaded once. No method-family restriction
    or alternate evaluator is added. Paths use the caller's working folder.
    Use evaluate_episodes for custom starts, writers and other scheduling choices.
    The scripted teams tdm-alpha-v2, tdm-beta-v2, tdm-gamma-v2 and tdm-delta carry
    route tables for the 52 installed maps. make_fast_tdm_policy, in
    marl_battlegrounds.modes.team_deathmatch.bots.fast_bots, builds one of them with
    tables for other layouts, such as a scenario's.
    """
    from marl_battlegrounds._method_loading import (
        _method_loading_scope,
        _method_output_paths,
        load_method,
    )
    from marl_battlegrounds.modes.team_deathmatch.scenarios import TDM_BETA_SCENARIO_IDS
    from marl_battlegrounds.tasks import load_tdm_scenario

    if not scenario_ids or any(
        type(identifier) is not int for identifier in scenario_ids
    ):
        raise ValueError("scenario_ids must list distinct integers from 1 through 8")
    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("scenario_ids must not repeat a scenario")
    if (
        type(num_episodes) is not int
        or num_episodes < 1
        or num_episodes > np.iinfo(np.int32).max
    ):
        raise ValueError("num_episodes must fit positive int32 IDs")
    if resume_from is not None and (output_dir is not None or len(scenario_ids) != 1):
        raise ValueError("Resume one scenario result and omit output_dir")
    output_dir, resume_from = _method_output_paths(
        [system, opponent],
        output_dir=output_dir,
        resume_from=resume_from,
        result_children=[f"scenario-{identifier}" for identifier in scenario_ids],
    )
    scenarios = [load_tdm_scenario(identifier) for identifier in scenario_ids]
    with _method_loading_scope():
        challenger = load_method(system) if isinstance(system, str) else system
        opponents: list[System | Policy] = []
        for identifier in scenario_ids:
            if opponent is None:
                # Each scenario keeps the opponent that its winning line was found on.
                own = "tdm-beta" if identifier in TDM_BETA_SCENARIO_IDS else "tdm-alpha"
                with without_deprecated_policy_warnings():
                    opponents.append(load_method(own))
            else:
                opponents.append(
                    load_method(opponent) if isinstance(opponent, str) else opponent
                )
    options: dict[str, Any] = {}
    if seed is not None:
        options["seed"] = seed
    if metrics is not None:
        options["metrics"] = metrics
    if replay_episodes is not None:
        options["replay_episodes"] = replay_episodes
    results: list[EvaluationResult] = []
    try:
        for identifier, scenario, pressure in zip(
            scenario_ids, scenarios, opponents, strict=True
        ):
            schedule = [
                EpisodeSpec(
                    trial,
                    scenario.config,
                    seed_id=trial,
                    initial_state=scenario.initial_state,
                )
                for trial in range(1, num_episodes + 1)
            ]
            result = evaluate_episodes(
                challenger,
                pressure,
                schedule,
                num_envs=num_envs,
                keep_batch_size=True,
                chunk_size=2,
                output_dir=None
                if output_dir is None
                else Path(output_dir).expanduser() / f"scenario-{identifier}",
                resume_from=resume_from,
                **options,
            )
            results.append(result)
    except BaseException as error:
        for result in results:
            if result.run_dir is not None:
                error.add_note(f"Completed scenario result: {result.run_dir}")
        raise
    return tuple(results)


def evaluate_episodes(
    system: System | Policy | str,
    opponent: System | Policy | str,
    episodes: Sequence[EpisodeSpec],
    *,
    seed: int | Omitted = OMITTED,
    num_envs: int = 128,
    keep_batch_size: bool = False,
    metrics: MetricMode | Omitted = OMITTED,
    full_metrics_episodes: Iterable[int] | Omitted = OMITTED,
    replay_episodes: Iterable[int] | Omitted = OMITTED,
    save_replays: int | Omitted = OMITTED,
    output_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    writer: RunWriter | None = None,
    phase: str = "evaluation",
    pass_id: str = "1",
    chunk_size: int = 16,
    run_id: str | None = None,
) -> EvaluationResult:
    """Run an exact schedule once, with fixed Team A/B method ownership.

    Parameters
    ----------
    system, opponent : System | Policy | str
        Team A and Team B methods, or reference strings as evaluate takes them
        (built-in names, saved actors, model files, released model names or
        factories, loaded through load_method). Numerical values are frozen
        once for this pass. Memories are fresh for each team and episode. Host
        sessions remain caller-owned; keep their external behavior fixed.
    episodes : sequence of EpisodeSpec
        Nonempty exact scalar configurations and unique positive int32 IDs.
        No automatic bank exchange, extra game or counterpart is added. A single
        authored episode is valid. Declared comparisons need two exact conditions.
        Every config plays one mode, Team Deathmatch or Capture the Flag; the
        configs say which, so there is no task argument. A Capture the Flag
        pass records options["task"] = "ctf" and cannot capture replays yet.
        Only "tdm" can be played in this release.
    seed : int, default=0
        uint32 root for scheduled episode/decision keys. Omission on resume uses
        the saved value; explicitly passing zero checks that value instead.
    num_envs : int, default=128
        Positive maximum worker count, reduced to the number of pending games.
        It does not change schedule identities or random coordinates.
    keep_batch_size : bool, default=False
        Keep num_envs lanes on initial and resumed short schedules. Extra lanes
        have valid=False before System initialization; they produce no games,
        transitions or records. Host methods must respect that valid mask.
        This avoids compiling a new batch shape for a short validation pass.
    metrics : {'priority', 'full', 'none'}, default='priority'
        Default scalar collection. none still retains required game outcomes.
        Full columns follow the task: Capture the Flag games save their own
        list ("marlbg.ctf.scalar"), Team Deathmatch games "marlbg.tdm.scalar".
        A saved run keeps one list, so full metrics for games whose task saves
        another schema than the run recorded are refused before any game.
    full_metrics_episodes, replay_episodes : iterable of int, default=()
        Scheduled IDs for optional full measurements or replays. Selected full
        games retain priority values too, even under none. No selection is implicit.
    save_replays : int, default=0
        Select the first N scheduled IDs. Must not exceed the schedule length.
        Nonempty shorthand and explicit replay selections must identify the same
        set; conflicting selections fail instead of being combined. Each replay
        records each team's name and each champion's controller name.
    output_dir : str | Path | None, default=None
        Parent directory for a newly created run. No path means no files unless
        writer or resume_from is supplied. In-memory replays remain available.
    resume_from : str | Path | None, default=None
        Exact saved run directory. Omitted scientific settings inherit saved
        values; explicit settings assert equality. Supply exact authored arrays
        again when only their digest was saved. Completed games are not replayed.
    writer : RunWriter | None, default=None
        Optional caller-owned writer. Invalid conditions fail before pass changes.
        This call flushes its records and leaves the supplied writer open.
        Supply at most one of writer, output_dir and resume_from.
    phase, pass_id : str, default='evaluation' / '1'
        Nonempty identity of this pass. Exact schedules do not infer maps from
        phase. Resumption selects this saved identity, never the newest pass.
    chunk_size : int, default=16
        Positive decisions per compiled chunk. Finished lanes pad until refill.
        Worker count and chunk size may change on compatible resume.
    run_id : str | None, default=None
        Optional in-memory run identity; otherwise generated. A supplied value
        must equal the writer's identity when saving.

    Returns
    -------
    EvaluationResult
        Newly completed compact episodes and legacy metric/replay fields, plus
        uniform status, table and bounded iter_table access. Saved/resumed table
        views include all durable records in this pass. Disabled optional tables
        are empty; unavailable historical evidence raises with its reason.

    Raises
    ------
    ValueError, TypeError
        A method layout, configuration, selection, schedule, version or explicit
        resume assertion is invalid, or full metrics are asked for games whose
        task saves another metric schema than the run ("...; start a new run for
        these games"). Rejection precedes new output or recovery.
    RuntimeError
        Execution or a recording invariant fails. Provider errors propagate;
        no action is fabricated and external state is not rolled back.
    OSError
        Run files cannot be read, locked, written or synchronized.

    Notes
    -----
    This is a host scheduling call, not an outer jit/vmap/gradient interface.
    Numerical methods stay compiled and batched. Host methods receive permitted
    batched inputs; their JAX opponent remains batched. Each method chooses each
    valid action once. Learning outputs are discarded without host transfer.
    Validation uses fresh state/RNG/memory and does not edit training carry.
    """
    return _evaluate_tournament_episodes(
        system,
        opponent,
        episodes,
        seed=seed,
        num_envs=num_envs,
        keep_batch_size=keep_batch_size,
        metrics=metrics,
        full_metrics_episodes=full_metrics_episodes,
        replay_episodes=replay_episodes,
        save_replays=save_replays,
        output_dir=output_dir,
        resume_from=resume_from,
        writer=writer,
        phase=phase,
        pass_id=pass_id,
        chunk_size=chunk_size,
        run_id=run_id,
    )


def _evaluate_tournament_episodes(
    system: System | Policy | str,
    opponent: System | Policy | str,
    episodes: Sequence[EpisodeSpec],
    *,
    seed: int | Omitted = OMITTED,
    num_envs: int = 128,
    keep_batch_size: bool = False,
    metrics: MetricMode | Omitted = OMITTED,
    full_metrics_episodes: Iterable[int] | Omitted = OMITTED,
    replay_episodes: Iterable[int] | Omitted = OMITTED,
    save_replays: int | Omitted = OMITTED,
    output_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    writer: RunWriter | None = None,
    phase: str = "evaluation",
    pass_id: str = "1",
    chunk_size: int = 16,
    run_id: str | None = None,
    registered_maps: Mapping[int, Mapping[str, Any]] | None = None,
) -> EvaluationResult:
    """Share exact-schedule resolution with immutable tournament source maps.

    Arguments, defaults, outputs and errors match evaluate_episodes. The private
    registered_maps argument maps source map IDs to exact serialized TDMMapInfo
    identities; None uses current catalog metadata. Supplied identities undergo
    approved-history and source-geometry checks before writer mutation. No public
    setting or alternate executor is introduced. Results are returned after
    ordinary recording and pass completion through the shared RunWriter. A
    schedule whose configs play Capture the Flag records options["task"] =
    "ctf"; a Team Deathmatch schedule records no task key.
    """
    saved = read_saved_pass(resume_from, writer, phase, pass_id)
    details = None if saved is None else saved[1]["details"]
    previous_contract = None if details is None else details.get("evaluation_contract")
    saved_options = (
        None
        if details is None
        else (previous_contract["options"] if previous_contract else details)
    )
    options = {
        "seed": option(seed, saved_options, "seed", 0),
        "metrics": option(metrics, saved_options, "metrics", "priority"),
        "full_metrics_episodes": option(
            tuple(full_metrics_episodes)
            if not isinstance(full_metrics_episodes, Omitted)
            else OMITTED,
            saved_options,
            "full_metrics_episodes",
            (),
        ),
        "replay_episodes": option(
            tuple(replay_episodes)
            if not isinstance(replay_episodes, Omitted)
            else OMITTED,
            saved_options,
            "replay_episodes",
            (),
        ),
        "save_replays": option(save_replays, saved_options, "save_replays", 0),
    }
    specs = tuple(episodes)
    # The configs say the mode. Only a non-TDM pass records it, so every
    # explicit pass saved before this key still matches.
    if specs and (task := _played_task(specs)) != "tdm":
        options["task"] = task
    selected = capture_ids(
        [s.episode_id for s in specs],
        options["replay_episodes"],
        options["save_replays"],
    )
    contract: dict[str, object] | None = (
        None
        if saved is not None and previous_contract is None
        else {
            "version": 1,
            "schedule_kind": "explicit",
            "options": options,
            "episode_ids": [s.episode_id for s in specs],
            "map_selection": "explicit",
            "spawn_mode": "explicit",
        }
    )
    return _run_evaluation(
        system,
        opponent,
        specs,
        seed=options["seed"],
        num_envs=num_envs,
        keep_batch_size=keep_batch_size,
        metrics=options["metrics"],
        full_metrics_episodes=options["full_metrics_episodes"],
        replay_episodes=selected,
        output_dir=output_dir,
        resume_from=resume_from,
        writer=writer,
        phase=phase,
        pass_id=pass_id,
        chunk_size=chunk_size,
        run_id=run_id,
        contract=contract,
        saved=saved,
        registered_maps=registered_maps,
    )


def evaluate(
    system: System | Policy | str,
    opponent: System | Policy | str,
    *,
    num_episodes: int,
    maps: Iterable[MapInput] | None = None,
    spawn_mode: str | Omitted = OMITTED,
    system_roster: Sequence[AgentClassName] | None | Omitted = OMITTED,
    opponent_roster: Sequence[AgentClassName] | None | Omitted = OMITTED,
    seed: int | Omitted = OMITTED,
    num_envs: int = 128,
    keep_batch_size: bool = False,
    metrics: MetricMode | Omitted = OMITTED,
    full_metrics_episodes: Iterable[int] | Omitted = OMITTED,
    replay_episodes: Iterable[int] | Omitted = OMITTED,
    save_replays: int | Omitted = OMITTED,
    output_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    writer: RunWriter | None = None,
    score_threshold: int | Omitted = OMITTED,
    max_steps: int | Omitted = OMITTED,
    red_zone_depth: float | Omitted = OMITTED,
    task: TaskName | Omitted = OMITTED,
    phase: str = "evaluation",
    pass_id: str = "1",
    chunk_size: int = 16,
) -> EvaluationResult:
    """Evaluate a frozen researcher method against an opponent with ready defaults.

    Parameters
    ----------
    system, opponent : System | Policy | str
        Team A and Team B methods, kept on those teams throughout the pass.
        Accept shared/independent adapters, recurrent JAX methods, host methods
        and any reference string load_method takes: a built-in name, a saved
        actor folder, a portable model file, a released model name such as
        ``"MARL-BattleGrounds/tdm-season-0-qmix@final"`` (downloaded once into
        the Hugging Face cache) or a ``module:function`` factory. Numerical
        values are snapshotted once; each game gets fresh memory. Opaque
        provider sessions cannot be numerically frozen.
    num_episodes : int
        Positive total game count, excluding bool, within int32 IDs. Paired mode
        needs an even count. This is not a per-map or per-opponent budget.
    maps : iterable of int | TDMMapInfo | EnvConfig | None, default=None
        Ordered map choices, including repeats or exact custom sources. Omission
        selects validation maps only for phase='validation' and test maps only
        for phase='evaluation'. Other new phases require explicit maps. Empty
        selections fail. Resume first uses saved map/config content, not today's
        catalog. Explicit maps must match the saved scientific conditions.
    spawn_mode : {'paired', 'default', 'swapped'}, default='paired'
        Paired games use one source, equal declared seeds and opposite complete
        spawn banks. Maps cycle by pair. Fixed modes cycle by game and permit odd
        budgets. Teams, slots, rosters, directions and action meanings never swap.
        Only requested configurations are validated. Game lengths can differ.
    system_roster, opponent_roster : sequence of class names | None, default=None
        Ordered active classes for map construction; None uses canonical 5v5.
        Exact EnvConfig sources retain their layouts. Explicit conflicting roster
        or nondefault rule overrides fail. Repeated classes are separate agents.
    seed : int, default=0
        uint32 root; scheduled seed IDs and local decisions determine each stream.
    num_envs : int, default=128
        Positive maximum execution batch, bounded by pending games. Placement
        and chunk size do not change schedule identity or episode random streams.
    keep_batch_size : bool, default=False
        Keep num_envs lanes when fewer games remain, including on resume. Extra
        lanes have valid=False before System initialization and produce no
        games, transitions or records. Host methods must respect that mask.
        Useful for reusing a compiled batch shape across validation checkpoints.
    metrics : {'priority', 'full', 'none'}, default='priority'
        Default measurement level. Required lengths, scores and outcomes remain
        available under none without implying that priority measurements exist.
        Full columns follow the task: Capture the Flag games save their own
        list ("marlbg.ctf.scalar"), Team Deathmatch games "marlbg.tdm.scalar".
        A saved run keeps one list, so full metrics for games whose task saves
        another schema than the run recorded are refused before any game.
    full_metrics_episodes, replay_episodes : iterable of int, default=()
        Optional scheduled IDs. Selected full records include priority values
        even under none. Replays are independent of metric mode and file output.
    save_replays : int, default=0
        First N scheduled games to capture. Nonempty explicit replay IDs and this
        shorthand must agree. Zero leaves only the explicit selection active.
        Every replay records each team's name and, for each champion, the
        name of the method that plays it, exactly as given (a ``team(...)``
        of several methods names each member's champions); the Replay
        Viewer shows these names.
    output_dir, resume_from : str | Path | None, default=None
        New-run parent or exact existing run, respectively. Use at most one.
        No output options create no files. Resume skips durable completed games.
    writer : RunWriter | None, default=None
        Caller-owned writer, mutually exclusive with both path options. Conditions
        are checked before pass changes. The writer is flushed but left open.
    score_threshold, max_steps : int, default=the task's winning score / 300
        Rules for map-built configurations. The winning score counts TDM points
        (default 20) or CTF captures (default 3). Explicit custom configurations
        retain exact values; conflicting nondefault overrides are errors.
    red_zone_depth : float, default=5.0 in "tdm", 0.0 in "ctf"
        Red Zone depth in map units for map-built configurations. When an
        agent dies inside its own team's Red Zone (the strip this deep at its
        own spawn edge), the enemy team gets 2 points instead of 1; it is
        still one kill and one death. 0.0 keeps one point per death. Must be
        a Python float (6.0, not 6). Omit it for the default; on resume an
        omitted depth inherits the saved pass. A supplied value, even 5.0, is
        never ignored: it must have the same float32 value as every exact
        EnvConfig in maps and as the saved pass, or the call raises before
        any game or file change. The pass records the resolved value as
        options["red_zone_depth"], and that value describes map-built games
        only: an exact EnvConfig plays at its own
        team_deathmatch_red_zone_depth, which its saved configuration holds.
        For example, a pass whose only map is an exact config at depth 0.0
        records 5.0 when this is omitted. Resume such a pass with this
        omitted: 0.0 differs from the saved pass and 5.0 conflicts with the
        source. A pass saved before the Red Zone rule cannot be resumed at
        all, whatever maps and red_zone_depth are; its results stay readable.
        Capture the Flag has no Red Zone: under ``"ctf"`` the depth must be
        omitted or exactly 0.0, and the pass records 0.0.
    task : {"tdm", "ctf"}, default="tdm"
        Only "tdm" can be played in this release.
        The mode every game plays, the same names make takes: map IDs are
        built in this mode and from its own map listing, and exact EnvConfig
        entries must be in it. On resume an omitted task inherits the saved
        pass, and a different task raises. A "ctf" pass records
        options["task"]; a "tdm" pass records no task key, exactly as passes
        saved before this setting, so they still resume unchanged.
    phase, pass_id : str, default='evaluation' / '1'
        Nonempty saved pass identity. Exact phase names govern new automatic map
        selection. Use distinct pass IDs for repeated validation checkpoints.
    chunk_size : int, default=16
        Positive steps per execution chunk. Finished lanes remain terminal until
        refill, and padding is excluded from real transition counts.

    Returns
    -------
    EvaluationResult
        Legacy fields and uniform scoped table access, completion status and replay
        paths. Saved/resumed views include prior durable games. table allocates
        the requested table; iter_table reads bounded row chunks.

    Raises
    ------
    ValueError, TypeError
        Conditions, methods, captures or saved assertions conflict, including a
        red_zone_depth that is not a Python float (TypeError) or that differs
        from an exact source or the saved pass (ValueError), and a resume of
        a pass saved before the Red Zone rule (ValueError "This pass was saved
        before the Red Zone rule. ..."). Also ValueError for an unknown task,
        an exact config in another mode ("... which task 'tdm' does not play;
        pass task='ctf'"), a CTF depth other than 0.0, and full metrics into a
        run of the other task's metric schema ("...; start a new run for these
        games"). Scientific validation occurs before new files, writer recovery
        or pass changes.
    RuntimeError, OSError
        Execution, provider or recording fails. Earlier durable chunks remain
        valid; no fake actions, retry or provider rollback is performed.

    Notes
    -----
    Only omitted scientific arguments inherit saved values. An explicit default
    such as seed=0 or metrics='priority' is an equality assertion on resume.
    The signature uses a private omission marker to preserve this distinction.
    Numerical parameters stay dynamic under compiled chunk execution. Host methods
    cross their documented input boundary. This host helper never trains or edits
    the caller's training state, RNG or memory. Use evaluate_episodes for exact
    authored starts, including a single condition without any comparison claim.
    The Red Zone depth is an ordinary config value, so changing it reuses the
    same compiled chunk program.

    Examples
    --------
    A short CPU-sized pass on one test map with a deeper Red Zone:

    >>> import marl_battlegrounds as marl_bgs
    >>> result = marl_bgs.evaluate(
    ...     "random", "tdm-alpha-v2", num_episodes=2, maps=[47],
    ...     num_envs=2, max_steps=16, red_zone_depth=6.0,
    ... )
    >>> result.metadata["evaluation_contract"]["options"]["red_zone_depth"]
    6.0
    """
    request = _generated_evaluation_request(
        system=system,
        opponent=opponent,
        num_episodes=num_episodes,
        maps=maps,
        spawn_mode=spawn_mode,
        system_roster=system_roster,
        opponent_roster=opponent_roster,
        seed=seed,
        num_envs=num_envs,
        keep_batch_size=keep_batch_size,
        metrics=metrics,
        full_metrics_episodes=full_metrics_episodes,
        replay_episodes=replay_episodes,
        save_replays=save_replays,
        output_dir=output_dir,
        resume_from=resume_from,
        writer=writer,
        score_threshold=score_threshold,
        max_steps=max_steps,
        red_zone_depth=red_zone_depth,
        task=task,
        phase=phase,
        pass_id=pass_id,
        chunk_size=chunk_size,
    )
    return _run_evaluation(
        request.pop("team_a"),
        request.pop("team_b"),
        request.pop("episodes"),
        **request,
    )


def _generated_evaluation_request(
    system: System | Policy | str,
    opponent: System | Policy | str,
    *,
    num_episodes: int,
    maps: Iterable[MapInput] | None = None,
    spawn_mode: str | Omitted = OMITTED,
    system_roster: Sequence[AgentClassName] | None | Omitted = OMITTED,
    opponent_roster: Sequence[AgentClassName] | None | Omitted = OMITTED,
    seed: int | Omitted = OMITTED,
    num_envs: int = 128,
    keep_batch_size: bool = False,
    metrics: MetricMode | Omitted = OMITTED,
    full_metrics_episodes: Iterable[int] | Omitted = OMITTED,
    replay_episodes: Iterable[int] | Omitted = OMITTED,
    save_replays: int | Omitted = OMITTED,
    output_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    writer: RunWriter | None = None,
    score_threshold: int | Omitted = OMITTED,
    max_steps: int | Omitted = OMITTED,
    red_zone_depth: float | Omitted = OMITTED,
    task: TaskName | Omitted = OMITTED,
    phase: str = "evaluation",
    pass_id: str = "1",
    chunk_size: int = 16,
) -> dict[str, Any]:
    """Resolve evaluate's arguments without starting games or changing files.

    Arguments, defaults and validation errors match evaluate. Return keyword
    arguments for the shared executor, including the exact saved pass when
    resuming. The same resolver serves normal execution and read-only checks.
    The resolved depth is recorded as options["red_zone_depth"] in the pass
    contract. A supplied red_zone_depth (not OMITTED) is also checked against
    every exact source config: new ones from maps and, on resume, saved ones.
    A saved pass from before the Red Zone rule is refused first, before any
    option, map or source is resolved. The task is resolved before the other
    options, because the winning score's and the depth's defaults are the
    task's (DEFAULT_SCORE_THRESHOLDS, DEFAULT_RED_ZONE_DEPTHS). A missing
    saved task reads as "tdm", and options["task"] is written only for other
    tasks: the writer compares a resumed pass's saved details whole and the
    training verifiers compare saved options with !=, so a key added to TDM
    passes would refuse every pass saved before it.
    """
    count = positive_int(num_episodes, "num_episodes")
    if count > np.iinfo(np.int32).max:
        raise ValueError("num_episodes must fit positive int32 IDs")
    saved = read_saved_pass(resume_from, writer, phase, pass_id)
    if saved is not None:
        refuse_pass_saved_before_red_zone(saved)
    details = None if saved is None else saved[1]["details"]
    old_contract = None if details is None else details.get("evaluation_contract")
    old = (
        None
        if details is None
        else (old_contract["options"] if old_contract else details)
    )
    task = check_task_name(option(task, old, "task", "tdm", missing="tdm"))
    supplied = {
        "spawn_mode": spawn_mode,
        "system_roster": system_roster,
        "opponent_roster": opponent_roster,
        "seed": seed,
        "metrics": metrics,
        "full_metrics_episodes": tuple(full_metrics_episodes)
        if not isinstance(full_metrics_episodes, Omitted)
        else OMITTED,
        "replay_episodes": tuple(replay_episodes)
        if not isinstance(replay_episodes, Omitted)
        else OMITTED,
        "save_replays": save_replays,
        "score_threshold": score_threshold,
        "max_steps": max_steps,
    }
    defaults = dict(
        spawn_mode="paired",
        system_roster=None,
        opponent_roster=None,
        seed=0,
        metrics="priority",
        full_metrics_episodes=(),
        replay_episodes=(),
        save_replays=0,
        score_threshold=DEFAULT_SCORE_THRESHOLDS[task],
        max_steps=300,
    )
    options = {
        name: option(value, old, name, defaults[name])
        for name, value in supplied.items()
    }
    # The depth has its own resolver: a pass saved before the Red Zone rule
    # reads as 0.0, and below a supplied value (even the default 5.0) is also
    # checked against every exact source config.
    options["red_zone_depth"] = red_zone_depth_option(red_zone_depth, old, task=task)
    if task != "tdm":
        options["task"] = task
    legacy = saved is not None and old_contract is None
    mode = (
        "default"
        if legacy and isinstance(spawn_mode, Omitted)
        else options["spawn_mode"]
    )
    if mode not in ("paired", "default", "swapped"):
        raise ValueError("spawn_mode must be paired, default or swapped")
    if mode == "paired" and count % 2:
        raise ValueError("paired spawn locations require an even total game count")
    if saved is not None and count != (details or {}).get("num_episodes"):
        raise ValueError("num_episodes differs from the saved schedule")
    sources = None
    if saved is not None and maps is None:
        specs = saved_specs(saved)
        for spec in specs:
            if spec.map_id is None:
                _check_source_red_zone_depth(spec.env_config, red_zone_depth)
    else:
        choices = tuple(default_maps(phase, task) if maps is None else maps)
        if not choices:
            raise ValueError("maps must contain at least one map or configuration")
        sources = normalize_episode_specs(
            choices,
            len(choices),
            roster_default(options["system_roster"], 0),
            roster_default(options["opponent_roster"], 1),
            options["score_threshold"],
            options["max_steps"],
            red_zone_depth=options["red_zone_depth"],
            task=task,
        )
        for source in sources:
            if source.map_id is None:
                check_config_task(task, int(source.env_config.task_mode))
                _check_source_overrides(
                    source.env_config, options, red_zone_depth=red_zone_depth
                )
        exchanged: dict[int, EnvConfig] = {}
        schedule_rows: list[EpisodeSpec] = []
        for index in range(count):
            source = sources[(index // 2 if mode == "paired" else index) % len(sources)]
            choice = index % 2 if mode == "paired" else int(mode == "swapped")
            resolved = source.env_config
            if choice:
                key = id(source.env_config)
                if key not in exchanged:
                    exchanged[key] = _swap_spawn_banks(source.env_config)
                resolved = exchanged[key]
            pads = np.asarray(source.env_config.team_spawn_pad_positions)
            ambiguous = np.array_equal(pads[0], pads[1])
            schedule_rows.append(
                EpisodeSpec(
                    index + 1,
                    resolved,
                    source.map_id,
                    index // 2 + 1 if mode == "paired" else index + 1,
                    source_config=None if legacy else source.env_config,
                    spawn_locations=None if legacy or ambiguous else choice,
                    paired_comparison_key=f"pair-{index // 2 + 1}"
                    if mode == "paired"
                    else None,
                )
            )
        specs = tuple(schedule_rows)
    selected = capture_ids(
        [s.episode_id for s in specs],
        options["replay_episodes"],
        options["save_replays"],
    )
    contract: dict[str, object] | None = (
        None
        if legacy
        else {
            "version": 1,
            "schedule_kind": "generated",
            "options": options,
            "episode_ids": [s.episode_id for s in specs],
            "spawn_mode": mode,
            "map_selection": old_contract["map_selection"]
            if old_contract
            else "automatic"
            if maps is None
            else "explicit",
            **(
                {"source_choices": old_contract["source_choices"]}
                if old_contract and "source_choices" in old_contract
                else {}
            ),
        }
    )
    return dict(
        team_a=system,
        team_b=opponent,
        episodes=specs,
        seed=options["seed"],
        num_envs=num_envs,
        keep_batch_size=keep_batch_size,
        metrics=options["metrics"],
        full_metrics_episodes=options["full_metrics_episodes"],
        replay_episodes=selected,
        output_dir=output_dir,
        resume_from=resume_from,
        writer=writer,
        phase=phase,
        pass_id=pass_id,
        chunk_size=chunk_size,
        contract=contract,
        saved=saved,
        source_choices=None if legacy else sources,
    )


def _verify_evaluation(  # pyright: ignore[reportUnusedFunction] - Shared private training preflight.
    system: System | Policy | str,
    opponent: System | Policy | str,
    **options: Any,  # noqa: ANN401 - Reuse evaluate's complete keyword contract.
) -> None:
    """Check an existing generated evaluation pass without recovering its files.

    system, opponent and options follow evaluate, including required num_episodes.
    Supply resume_from and the exact phase/pass ID, plus scientific settings to
    assert. Missing passes or changed methods, roots, conditions or output choices
    raise ValueError. This reads saved files and freezes numerical method values,
    but creates no writer, calls no initializer/action and changes no file.
    """
    request = _generated_evaluation_request(system, opponent, **options)
    if request["saved"] is None or request["resume_from"] is None:
        raise ValueError(
            "Read-only evaluation verification needs an existing saved pass"
        )
    _run_evaluation(**request, _verify_only=True)


def _check_source_overrides(
    config: EnvConfig,
    options: Mapping[str, object],
    *,
    red_zone_depth: float | Omitted,
) -> None:
    """Reject explicit roster, rule and Red Zone conflicts with an exact source.

    Parameters
    ----------
    config : EnvConfig
        One exact scalar source config taken from evaluate's maps.
    options : Mapping[str, object]
        Resolved evaluate options. A non-None roster must equal the config's
        class order; a score_threshold or max_steps other than its default
        (the config's task's winning score, 20 or 3, and 300) must equal the
        config's value. The winning score is read from the config's own mode
        (score_threshold_for_mode), for example capture_the_flag_score_threshold.
    red_zone_depth : float or Omitted
        The caller's own red_zone_depth, before saved or default values are
        applied. Unlike the rules above, a supplied value is checked even
        when it equals the default 5.0; OMITTED checks nothing.

    Raises
    ------
    ValueError
        "<name> conflicts with the exact source configuration", naming the
        first conflicting option.

    Notes
    -----
    Host setup only; nothing is executed or written.
    """
    for team, name in enumerate(("system_roster", "opponent_roster")):
        roster = options[name]
        if roster is not None:
            requested = list(
                _roster_ids(cast(Sequence[AgentClassName], roster), name=name)
            )
            actual = np.asarray(config.agent_profile.class_ids)[
                team * 5 : (team + 1) * 5
            ]
            if requested != list(actual):
                raise ValueError(
                    f"{name} conflicts with the exact source configuration"
                )
    mode = int(config.task_mode)
    task = cast(TaskName, task_for_mode(mode))
    for option_name, actual, default in (
        (
            "score_threshold",
            int(score_threshold_for_mode(config, mode)),
            DEFAULT_SCORE_THRESHOLDS[task],
        ),
        ("max_steps", config.max_steps, 300),
    ):
        value = options[option_name]
        if value != default and value != actual:
            raise ValueError(
                f"{option_name} conflicts with the exact source configuration"
            )
    _check_source_red_zone_depth(config, red_zone_depth)


def _check_source_red_zone_depth(
    config: EnvConfig, red_zone_depth: float | Omitted
) -> None:
    """Reject a supplied Red Zone depth that differs from an exact source config.

    config is one exact scalar source config, new or restored from a saved
    pass. red_zone_depth is the caller's own value: OMITTED checks nothing;
    a supplied float must have the same float32 value as the config's
    team_deathmatch_red_zone_depth (evaluation_conditions.same_float32), or
    ValueError "red_zone_depth conflicts with the exact source configuration"
    is raised. An equal value, such as 5.0 against a 5.0 source, is accepted.
    Host setup only; nothing is executed or written.
    """
    if not isinstance(red_zone_depth, Omitted) and not same_float32(
        red_zone_depth, float(config.team_deathmatch_red_zone_depth)
    ):
        raise ValueError("red_zone_depth conflicts with the exact source configuration")
