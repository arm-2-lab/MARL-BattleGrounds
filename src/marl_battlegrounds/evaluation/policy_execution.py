"""Apply Policies and Systems through each actor's permitted view.

Policy stores a method and its explicit parameters and memory. apply_policies
redacts shared sources, calls both teams from one decision epoch and assembles
their joint action. It does not change game state or choose a learning method.
The JAX path batches actors; the host path makes synchronous Python calls and
copies permitted inputs to the host. Recording identities use real callables,
not policy names alone.

System adds batched method calls, explicit recurrent memory and optional learning
outputs above the same input/action authorities. init_systems prepares memory;
apply_systems handles reset generations and returns submitted actions without
advancing the game. Generic host Systems keep opaque memory outside JAX, while
their JAX opponents remain batched. Privileged training state stays separate.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from numbers import Integral
from types import MethodType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer

from marl_battlegrounds.core.types import AGENT_FEATURE_CLASS_ID, Action, ActionMask
from marl_battlegrounds.evaluation.host_evidence import team_scope
from marl_battlegrounds.evaluation.models import canonical_digest_sha256
from marl_battlegrounds.modes.team_deathmatch.bots.alpha import (
    reactive_tdm_alpha_controller_descriptor,
    reactive_tdm_alpha_policy,
)
from marl_battlegrounds.modes.team_deathmatch.bots.beta import (
    reactive_tdm_beta_controller_descriptor,
    reactive_tdm_beta_policy,
)
from marl_battlegrounds.modes.team_deathmatch.bots.fast_bots import (
    FAST_TDM_BOT_NAMES,
    fast_tdm_alpha_controller_descriptor,
    fast_tdm_alpha_policy,
    fast_tdm_beta_controller_descriptor,
    fast_tdm_beta_policy,
    fast_tdm_delta_controller_descriptor,
    fast_tdm_delta_policy,
    fast_tdm_gamma_controller_descriptor,
    fast_tdm_gamma_policy,
)
from marl_battlegrounds.modes.team_deathmatch.bots.gamma import (
    reactive_tdm_gamma_controller_descriptor,
    reactive_tdm_gamma_policy,
)

# Private System adapter fields are shared only by their owning module's helpers.
# pyright: reportPrivateUsage=false
from marl_battlegrounds.policies import (
    BUILTIN_POLICY_NAMES as BUILTIN_POLICY_NAMES,
)
from marl_battlegrounds.policies.actor import (
    ActorAction,
    build_joint_action_from_actor_actions,
)
from marl_battlegrounds.policies.fast_navigation import (
    FastNavigationTables,
    load_installed_tdm_navigation_tables,
)
from marl_battlegrounds.policies.input import (
    ActorInput,
    Observations,
    build_team_actor_input,
)
from marl_battlegrounds.policies.random_valid import random_policy
from marl_battlegrounds.policies.shared_obs import SharedObsPolicy

if TYPE_CHECKING:
    from marl_battlegrounds.environment import EnvironmentState

# Policies may use any ordinary array PyTree, including an empty tuple for a
# stateless controller. The tree structure and leaf shapes remain fixed in scan.
type PolicyTree = Any
type PolicyApply = Callable[
    [PolicyTree, PolicyTree, ActorInput, ActionMask, Array],
    tuple[ActorAction, PolicyTree],
]
type PolicyExecution = Literal["jax", "host"]


def _array_row(value: Array, *, index: int) -> Array:
    """Select one numerical leading-axis row without converting or copying it."""
    return value[index]


def _actor_column(value: Array, *, index: int) -> Array:
    """Select one actor from each environment; preserve later feature axes."""
    return value[:, index]


def _stack_arrays(*values: Array) -> Array:
    """Restore a leading batch axis after ordered numerical callback results."""
    return jnp.stack(values)


@dataclass(frozen=True, eq=False)
class Policy:
    """A scalar actor function with explicit variables and episode-local memory.

    ``apply(variables, carry, actor_input, action_mask, key)`` returns an
    ``ActorAction`` and next carry. It must be pure and honor the supplied RNG.
    Variables are dynamic inputs, never static JIT arguments. Evaluation freezes
    their current value; ``checkpoint`` records an identity supplied by the caller
    and stays absent when no checkpoint identity is known.

    Use ``execution='host'`` for a non-JAX provider. Its synchronous calls have the
    same decision barrier and propagate errors, including provider timeouts.
    Such providers incur per-step host/device transfers; the default JAX path
    applies actors and environments in compiled batches.

    Parameters
    ----------
    name : str
        Nonempty policy label used in tables and recorded passes.
    apply : PolicyApply
        Callable taking variables, one actor's memory, ActorInput, its
        ActionMask and a JAX key. Return (ActorAction, next_memory); each action
        head is a scalar int32. The actor input is already redacted.
    variables : PolicyTree
        Numerical parameter tree, default (). The evaluator snapshots
        mutable NumPy leaves once. This class itself stores the supplied value.
    initial_carry : PolicyTree
        One actor's initial memory tree, default (). Evaluation
        broadcasts it over environments and the five actors on this team.
    checkpoint : str | None
        Optional caller-supplied checkpoint label; default None.
    execution : PolicyExecution
        "jax" by default, or "host" for Python/external methods. JAX
        callables must support tracing and fixed memory shapes.

    Raises
    ------
    TypeError
        apply is not callable.
    ValueError
        name is blank or execution is not "jax" or "host".

    The descriptor is frozen; referenced mutable objects are not made immutable
    by constructing it. The callable owns its method and may use only what its
    team can see, including in any memory or predictions it keeps.
    """

    name: str
    apply: PolicyApply
    variables: PolicyTree = ()
    initial_carry: PolicyTree = ()
    checkpoint: str | None = None
    execution: PolicyExecution = "jax"

    def __post_init__(self) -> None:
        """Reject an empty label, a non-callable method or an unknown execution mode."""
        if not isinstance(cast(object, self.name), str) or not self.name.strip():
            raise ValueError("policy name must be a nonempty string")
        if not callable(self.apply):
            raise TypeError("policy apply must be callable")
        if self.execution not in ("jax", "host"):
            raise ValueError("policy execution must be 'jax' or 'host'")


def _random_apply(
    variables: PolicyTree,
    carry: PolicyTree,
    actor: ActorInput,
    mask: ActionMask,
    key: Array,
) -> tuple[ActorAction, PolicyTree]:
    """Apply the existing random controller and return the actor memory unchanged."""
    del variables
    # Preserve the original NoSharedObs callable's three-argument input boundary.
    return random_policy(actor.observation, mask, key), carry


def _shared_apply(function: SharedObsPolicy) -> PolicyApply:
    """Adapt an existing shared-observation controller to the Policy call signature."""

    def apply(
        variables: PolicyTree,
        carry: PolicyTree,
        actor: ActorInput,
        mask: ActionMask,
        key: Array,
    ) -> tuple[ActorAction, PolicyTree]:
        """Pass this actor's observation and permitted source bank to the controller."""
        del variables
        return function(
            actor.observation,
            mask,
            key,
            actor.source_bank,
            actor.source_availability,
        ), carry

    return apply


def _fast_shared_apply(
    function: Callable[
        [
            FastNavigationTables,
            Any,
            ActionMask,
            Array,
            Any,
            Array,
        ],
        ActorAction,
    ],
) -> PolicyApply:
    """Adapt a table-backed shared-observation bot to the Policy call signature."""

    def apply(
        variables: PolicyTree,
        carry: PolicyTree,
        actor: ActorInput,
        mask: ActionMask,
        key: Array,
    ) -> tuple[ActorAction, PolicyTree]:
        """Pass the dynamic navigation tables and actor view to the controller."""
        if not isinstance(variables, FastNavigationTables):
            raise TypeError(
                "fast TDM policies require FastNavigationTables in Policy.variables"
            )
        return function(
            variables,
            actor.observation,
            mask,
            key,
            actor.source_bank,
            actor.source_availability,
        ), carry

    return apply


_CONTROLLERS: dict[str, PolicyApply] = dict(
    zip(
        BUILTIN_POLICY_NAMES,
        (
            _random_apply,
            _shared_apply(reactive_tdm_alpha_policy),
            _shared_apply(reactive_tdm_beta_policy),
            _shared_apply(reactive_tdm_gamma_policy),
            _fast_shared_apply(fast_tdm_alpha_policy),
            _fast_shared_apply(fast_tdm_beta_policy),
            _fast_shared_apply(fast_tdm_gamma_policy),
            _fast_shared_apply(fast_tdm_delta_policy),
        ),
        strict=True,
    )
)


def builtin_controller_apply(name: str) -> PolicyApply:
    """Return the registered ``PolicyApply`` callable for a built-in policy name.

    Parameters
    ----------
    name : str
        Registered built-in policy name from ``BUILTIN_POLICY_NAMES``.

    Returns
    -------
    PolicyApply
        The exact registered callable without loading navigation tables from
        disk.

    Raises
    ------
    ValueError
        ``name`` does not identify a registered built-in controller.
    """
    if name not in _CONTROLLERS:
        raise ValueError(f"unknown policy {name!r}; choose {', '.join(_CONTROLLERS)}")
    return _CONTROLLERS[name]


_DEPRECATED_POLICY_REPLACEMENTS: dict[str, str] = {
    "tdm-alpha": "tdm-alpha-v2",
    "tdm-beta": "tdm-beta-v2",
    "tdm-gamma": "tdm-gamma-v2",
}
_WARNED_DEPRECATED_POLICIES: set[str] = set()
_SUPPRESS_DEPRECATED_POLICY_WARNINGS: ContextVar[bool] = ContextVar(
    "_SUPPRESS_DEPRECATED_POLICY_WARNINGS",
    default=False,
)


@contextmanager
def without_deprecated_policy_warnings() -> Generator[None]:
    """Suppress deprecated built-in policy warnings within a dynamic scope.

    Yields
    ------
    None
        Inside this context, resolving ``"tdm-alpha"``, ``"tdm-beta"`` or
        ``"tdm-gamma"`` through ``policy()`` or ``load_method()`` emits no
        ``FutureWarning`` and does not mark the name as already warned.

    Notes
    -----
    Intended for internal callers that legitimately load deprecated built-in
    controllers on behalf of the benchmark, such as resuming saved historical
    runs or playing the packaged scenarios whose verified winning lines run
    against ``"tdm-alpha"`` and ``"tdm-beta"``. Nested scopes restore the prior
    suppression state on normal or exceptional exit.
    """
    token = _SUPPRESS_DEPRECATED_POLICY_WARNINGS.set(True)
    try:
        yield
    finally:
        _SUPPRESS_DEPRECATED_POLICY_WARNINGS.reset(token)


def _deprecated_policy_warning_message(name: str, replacement: str) -> str:
    """Build the deprecation warning text for one legacy scripted policy."""
    return (
        f"Built-in policy {name!r} is deprecated and kept only to reproduce "
        "earlier experiments and the packaged scenarios (whose verified winning "
        f"lines play against 'tdm-alpha' and 'tdm-beta'). Do not choose "
        f"{name!r} for new work; use {replacement!r} instead (or one of the "
        "other newer scripted controllers: 'tdm-alpha-v2', 'tdm-beta-v2', "
        "'tdm-gamma-v2', 'tdm-delta'), which find their way around obstacles "
        "better."
    )


def _warn_deprecated_policy(name: str, *, stacklevel: int) -> None:
    """Emit one FutureWarning per process for a deprecated built-in policy."""
    replacement = _DEPRECATED_POLICY_REPLACEMENTS.get(name)
    if (
        replacement is None
        or _SUPPRESS_DEPRECATED_POLICY_WARNINGS.get()
        or name in _WARNED_DEPRECATED_POLICIES
    ):
        return
    _WARNED_DEPRECATED_POLICIES.add(name)
    warnings.warn(
        _deprecated_policy_warning_message(name, replacement),
        FutureWarning,
        stacklevel=stacklevel,
    )


def _policy(name: str, *, warn: bool = True, stacklevel: int = 2) -> Policy:
    """Return a built-in controller adapter with optional deprecation warning.

    Parameters
    ----------
    name : str
        Registered built-in policy name from ``BUILTIN_POLICY_NAMES``.
    warn : bool, default=True
        When True, emit a one-time ``FutureWarning`` for deprecated built-in
        names unless suppressed by ``without_deprecated_policy_warnings()``.
        Internal resume and scenario loaders pass ``warn=False`` so they stay
        silent without marking the name as warned for later user calls.
    stacklevel : int, default=2
        Warning stack depth relative to this function.

    Returns
    -------
    Policy
        The built-in ``Policy`` adapter for ``name``.

    Raises
    ------
    ValueError
        ``name`` does not identify a registered controller.
    """
    apply = builtin_controller_apply(name)
    if warn:
        _warn_deprecated_policy(name, stacklevel=stacklevel + 1)
    if name in FAST_TDM_BOT_NAMES:
        return Policy(
            name=name,
            apply=apply,
            variables=load_installed_tdm_navigation_tables(),
        )
    return Policy(name=name, apply=apply)


def policy(name: str) -> Policy:
    """Return an adapter for one built-in controller.

    Parameters
    ----------
    name : str
        Recommended built-in controllers for new Team Deathmatch work:
        ``"tdm-alpha-v2"``, ``"tdm-beta-v2"``, ``"tdm-gamma-v2"``,
        ``"tdm-delta"`` (and ``"random"`` for uniform legal actions). The four
        newer scripted controllers find their way around obstacles better than
        the earlier trio.

        Deprecated built-in names: ``"tdm-alpha"`` (use ``"tdm-alpha-v2"``),
        ``"tdm-beta"`` (use ``"tdm-beta-v2"``) and ``"tdm-gamma"`` (use
        ``"tdm-gamma-v2"``). Do not choose these three for new work; they
        remain only to reproduce earlier experiments and the eight packaged
        scenarios (whose verified winning lines play against ``"tdm-alpha"``
        and ``"tdm-beta"``).

    Returns
    -------
    Policy
        A JAX ``Policy`` with the supplied name and empty episode memory.
        ``"tdm-alpha-v2"``, ``"tdm-beta-v2"``, ``"tdm-gamma-v2"`` and
        ``"tdm-delta"`` carry shared ``FastNavigationTables`` for the 52
        installed Team Deathmatch maps loaded from a content-hashed disk cache;
        ``"random"`` and the deprecated ``"tdm-alpha"``, ``"tdm-beta"`` and
        ``"tdm-gamma"`` carry empty variables ``()``.

    Raises
    ------
    ValueError
        ``name`` does not identify a registered controller.

    Warns
    -----
    FutureWarning
        Emitted once per process the first time ``"tdm-alpha"``, ``"tdm-beta"``
        or ``"tdm-gamma"`` is requested.

    Notes
    -----
    This host lookup does not run an environment or load a learned checkpoint.
    The very first call on a machine for any v2 or DELTA bot builds the 52-map
    navigation tables on the host (up to a few minutes, announced by one line on
    standard error; ~18 MiB saved to the user cache directory); later calls and
    processes load the verified ``.npz`` archive in milliseconds and share it in
    memory. For custom map sets, use ``make_fast_tdm_policy`` from
    ``marl_battlegrounds.modes.team_deathmatch.bots.fast_bots``.
    """
    return _policy(name, warn=True, stacklevel=3)


def controller_identity(team: Policy) -> dict[str, object] | None:
    """Return verified rule metadata for a registered scripted controller.

    Parameters
    ----------
    team : Policy
        Policy whose callable is checked by object identity.

    Returns
    -------
    dict[str, object] | None
        A fresh dict with identifier, version and canonical_digest for any
        exact registered scripted controller (``tdm-alpha``, ``tdm-beta``,
        ``tdm-gamma``, ``tdm-alpha-v2``, ``tdm-beta-v2``, ``tdm-gamma-v2`` or
        ``tdm-delta``); otherwise None. A matching policy name alone does not
        establish identity. Each controller's identity is its own descriptor;
        recorded ancestry is not an execution identity.

    This host metadata lookup does not execute the policy or hash its variables.
    """
    for name, describe in (
        ("tdm-alpha", reactive_tdm_alpha_controller_descriptor),
        ("tdm-beta", reactive_tdm_beta_controller_descriptor),
        ("tdm-gamma", reactive_tdm_gamma_controller_descriptor),
        ("tdm-alpha-v2", fast_tdm_alpha_controller_descriptor),
        ("tdm-beta-v2", fast_tdm_beta_controller_descriptor),
        ("tdm-gamma-v2", fast_tdm_gamma_controller_descriptor),
        ("tdm-delta", fast_tdm_delta_controller_descriptor),
    ):
        if team.apply is _CONTROLLERS[name]:
            descriptor = describe()
            return {
                "identifier": descriptor["policy_id"],
                "version": descriptor["version"],
                "canonical_digest": canonical_digest_sha256(descriptor),
            }
    return None


def freeze_variables(variables: PolicyTree) -> PolicyTree:
    """Convert a numerical tree to JAX arrays, copying mutable NumPy leaves.

    Parameters
    ----------
    variables : PolicyTree
        Parameter or memory PyTree. Empty trees are allowed; every
        leaf must be accepted by jnp.asarray.

    Returns
    -------
    PolicyTree
        The same tree structure with JAX array leaves. NumPy arrays are copied so
        later caller edits cannot change the snapshot. Existing JAX leaves need
        no forced copy; Python scalars follow JAX's current dtype settings.

    Raises
    ------
    TypeError
        A leaf cannot be converted to a numerical JAX array.

    Call once at the host setup boundary. Transfers may occur here; no input
    container is edited and this does not freeze arbitrary external state.
    """

    def freeze(value: object) -> Array:
        """Copy mutable NumPy storage; otherwise use JAX's normal array conversion."""
        if isinstance(value, np.ndarray):
            return jnp.array(value, copy=True)
        return jnp.asarray(value)

    return jax.tree.map(freeze, variables)


def initial_policy_carry(initial_carry: PolicyTree, num_envs: int) -> PolicyTree:
    """Give every lane and team actor its own view of initial memory.

    Parameters
    ----------
    initial_carry : PolicyTree
        One actor's numerical memory tree; () means no memory.
    num_envs : int
        Positive environment count B, checked by the caller.

    Returns
    -------
    PolicyTree
        The same tree with each original leaf shape S expanded to (B, 5, *S).
        Mutable NumPy inputs are snapshotted first. Updating returned carry later
        does not change this template or another actor's carry.

    Use during host setup; broadcasting is numerical and can also be traced.
    """

    def broadcast(value: object) -> Array:
        """Add environment and five-actor axes while preserving each memory leaf's
        shape.
        """
        array = jnp.asarray(value)
        return jnp.broadcast_to(array, (num_envs, 5, *array.shape))

    return jax.tree.map(broadcast, freeze_variables(initial_carry))


def select_policy_carry(
    mask: Array, selected: PolicyTree, other: PolicyTree
) -> PolicyTree:
    """Choose complete memory rows without changing the input trees.

    Parameters
    ----------
    mask : Array
        Boolean leading-axis mask, normally (B,) or scalar for one lane.
    selected : PolicyTree
        Memory tree to use where mask is True.
    other : PolicyTree
        Same structure, shapes and dtypes as selected; used elsewhere.

    Returns
    -------
    PolicyTree
        A new tree selected with jnp.where. The mask broadcasts across remaining
        actor and memory axes, so all actors in a selected lane reset together.

    This pure numerical helper supports jit/vmap/scan. Callers must supply
    compatible shapes; it performs no host validation.
    """

    def choose(new: Array, old: Array) -> Array:
        """Broadcast the lane mask across the remaining memory axes before selecting."""
        shape = (*mask.shape, *((1,) * (new.ndim - mask.ndim)))
        return jnp.where(mask.reshape(shape), new, old)

    return jax.tree.map(choose, selected, other)


def _checked_action(action: object) -> ActorAction:
    """Require three scalar int32 action heads; leave value-domain decisions to Core."""
    if not isinstance(action, ActorAction):
        raise TypeError("policy apply must return (ActorAction, next_carry)")
    arrays = tuple(jnp.asarray(value) for value in action)
    if any(value.shape != () or value.dtype != jnp.int32 for value in arrays):
        raise TypeError("each policy action component must be an int32 scalar")
    # Out-of-domain integer choices remain Core's responsibility and can be
    # diagnosed through action-acceptance metrics; do not silently repair them.
    return ActorAction(*arrays)


def apply_policies(
    apply_a: PolicyApply,
    apply_b: PolicyApply,
    variables_a: PolicyTree,
    variables_b: PolicyTree,
    carry_a: PolicyTree,
    carry_b: PolicyTree,
    observations: Observations,
    action_mask: ActionMask,
    actor_keys: Array,
    *,
    execution_a: PolicyExecution = "jax",
    execution_b: PolicyExecution = "jax",
) -> tuple[Action, PolicyTree, PolicyTree]:
    """Apply both teams from one epoch, returning one complete joint action.

    This function accepts one environment with ten actor rows. External ``vmap``
    adds the environment axis. It derives transient source banks once per team, then
    redacts immediately before each policy receives its scalar ``ActorInput``.

    Parameters
    ----------
    apply_a : PolicyApply
        Team A scalar PolicyApply callable.
    apply_b : PolicyApply
        Team B scalar PolicyApply callable.
    variables_a : PolicyTree
        Team A parameter tree, shared by its five calls.
    variables_b : PolicyTree
        Team B parameter tree, shared by its five calls.
    carry_a : PolicyTree
        Team A memory tree with leading actor axis (5,).
    carry_b : PolicyTree
        Team B memory tree with leading actor axis (5,).
    observations : Observations
        One environment's compact Observations, with ten actor rows
        and a (10, 10) source-availability matrix for this decision epoch.
    action_mask : ActionMask
        Joint masks with ten actor rows from the same epoch.
    actor_keys : Array
        Ten typed JAX keys, or legacy uint32 keys shaped (10, 2).
    execution_a : PolicyExecution
        "jax" by default; "host" uses five Python actor calls.
    execution_b : PolicyExecution
        Same mode choice for Team B.

    Returns
    -------
    tuple[Action, PolicyTree, PolicyTree]
        (joint_action, next_carry_a, next_carry_b). Each Action head is int32 (10,)
        in global Team A then Team B order. Memory keeps its actor axis and tree
        layout; JAX/scan callers must keep leaf shapes and dtypes fixed.

    Raises
    ------
    TypeError
        A policy result is not ActorAction, or an action head is not
        a scalar int32. Policy exceptions propagate unchanged.

    Both teams choose from the supplied pre-step epoch. Calls do not mutate the
    inputs or advance the game. JAX mode supports outer jit/vmap; host mode copies
    each actor's permitted input and mask to the host and must run outside jit.
    Variables, memory and keys retain their supplied representation at that host
    call; providers may need their own conversion. Values outside legal action
    domains are not silently repaired here; Core owns accepted-action behavior.
    """

    def team(
        start: int,
        apply: PolicyApply,
        variables: PolicyTree,
        carry: PolicyTree,
        execution: PolicyExecution,
    ) -> tuple[ActorAction, PolicyTree]:
        """Prepare one team's permitted views and preserve scalar Policy calls."""
        actors = build_team_actor_input(observations, start // 5)

        def take_team(value: Array) -> Array:
            """Read this team's five current mask rows in simulator slot order."""
            return value[start : start + 5]

        masks = jax.tree.map(take_team, action_mask)
        return _apply_actor_rows(
            apply,
            variables,
            carry,
            actors,
            masks,
            actor_keys[start : start + 5],
            execution=execution,
        )

    action_a, next_a = team(0, apply_a, variables_a, carry_a, execution_a)
    action_b, next_b = team(5, apply_b, variables_b, carry_b, execution_b)
    return build_joint_action_from_actor_actions(action_a, action_b), next_a, next_b


def _apply_actor_rows(
    apply: PolicyApply,
    variables: PolicyTree,
    memory: PolicyTree,
    actors: ActorInput,
    masks: ActionMask,
    keys: Array,
    *,
    execution: PolicyExecution,
    valid: Array | None = None,
) -> tuple[ActorAction, PolicyTree]:
    """Apply scalar callbacks on a known row axis, retaining unowned memory.

    JAX batches rows; host mode skips invalid rows before calling the Policy.
    Only actor inputs and masks cross a host boundary. Variables, memory and
    physical-slot keys keep their representation. None for valid keeps the
    original scalar Policy path. Ownership never changes observation rows.
    """

    def one(
        carry: PolicyTree, actor: ActorInput, mask: ActionMask, key: Array
    ) -> tuple[ActorAction, PolicyTree]:
        """Call one scalar Policy and check its action structure."""
        if execution == "host":
            actor, mask = jax.device_get((actor, mask))
        action, updated = apply(variables, carry, actor, mask, key)
        return _checked_action(action), updated

    def skip(
        carry: PolicyTree, actor: ActorInput, mask: ActionMask, key: Array
    ) -> tuple[ActorAction, PolicyTree]:
        """Leave an unowned row's memory unchanged without choosing an action."""
        del actor, mask, key
        return ActorAction(*(jnp.array(0, jnp.int32) for _ in range(3))), carry

    if execution == "jax":
        if valid is None:
            return jax.vmap(one)(memory, actors, masks, keys)

        def selected(
            carry: PolicyTree,
            actor: ActorInput,
            mask: ActionMask,
            key: Array,
            owned: Array,
        ) -> tuple[ActorAction, PolicyTree]:
            """Preserve known Policy memory when its physical row is not owned."""
            return cast(
                tuple[ActorAction, PolicyTree],
                jax.lax.cond(owned, one, skip, carry, actor, mask, key),
            )

        return jax.vmap(selected)(memory, actors, masks, keys, valid)
    rows = []
    for index in range(keys.shape[0]):
        row = jax.tree.map(
            partial(_array_row, index=index), (memory, actors, masks, keys)
        )
        rows.append(one(*row) if valid is None or valid[index] else skip(*row))
    return cast(tuple[ActorAction, PolicyTree], jax.tree.map(_stack_arrays, *rows))


def _apply_owned_policy_rows(
    apply: PolicyApply,
    variables: PolicyTree,
    memory: PolicyTree,
    actors: ActorInput,
    masks: ActionMask,
    keys: Array,
    valid: Array,
) -> tuple[ActorAction, PolicyTree]:
    """Skip a wholly unowned physical Policy column before batched model work."""

    def selected(_: None) -> tuple[ActorAction, PolicyTree]:
        """Keep the established leading-lane batch for owned Policy rows."""
        return _apply_actor_rows(
            apply, variables, memory, actors, masks, keys, execution="jax", valid=valid
        )

    def unused(_: None) -> tuple[ActorAction, PolicyTree]:
        """Preserve this physical slot's memory without a model call."""
        return ActorAction(
            *(jnp.zeros(valid.shape, jnp.int32) for _ in range(3))
        ), memory

    return cast(
        tuple[ActorAction, PolicyTree],
        jax.lax.cond(jnp.any(valid), selected, unused, None),
    )


class SystemInput(NamedTuple):
    """One team's separate actor views at a single decision.

    Attributes
    ----------
    actors : ActorInput
        Permitted inputs with leading axes (B, 5). They hold only what the
        team can see, so a method may use any row to choose any actor's
        action.
    action_mask : ActionMask
        Boolean move, target, Ultimate and joint masks shaped (B,5,9),
        (B,5,11), (B,5,2) and (B,5,11,2).
    active_mask : Array
        Boolean (B,5) roster membership, including currently dead members.
    episode_start : Array
        Boolean (B,) first-decision markers. Death does not start a new episode.
    valid : Array
        Boolean (B,) live decisions, or selected lanes during initialization.
        False lanes are padding and must not update method-owned memory.
    controlled_mask : Array | None
        Optional Boolean (B,5) action ownership. None means every active slot.
        Actor rows and physical activity remain unchanged; ownership adds no
        input. This trailing field changes tuple unpacking.

    Notes
    -----
    B is present even for scalar environments. No team ID, global slot, config
    or privileged state is delivered. Arrays are JAX values for JAX methods and
    NumPy values for host methods. Masks describe this same pre-step epoch.
    """

    actors: ActorInput
    action_mask: ActionMask
    active_mask: Array
    episode_start: Array
    valid: Array
    controlled_mask: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SystemOutput:
    """Return an action, next memory and optional learning values from one call.

    Parameters
    ----------
    actions : ActorAction
        Three int32 arrays shaped (B,5), describing submitted actions.
    next_memory : Any
        Updated method-owned memory. Keep invalid lanes unchanged.
    learning_outputs : Any, keyword-only
        Already-computed learner values; default (). JAX trees, shapes and
        dtypes stay fixed per callable. Teams may return different structures.
    policy_ids : Array | None, keyword-only
        Optional int32 (B,5) indices into this System's components; -1 means
        unreported. Default None supplies all -1 values.

    Notes
    -----
    This frozen record is a JAX PyTree. Values pass through without copies,
    gradient changes or automatic recording. Host methods own the lifetime of
    returned objects: later calls must not overwrite retained learning values.
    An action's probability describes its submitted action, even if Core later
    rejects that action. A bare third tuple result always means policy IDs.
    """

    actions: ActorAction
    next_memory: PolicyTree
    learning_outputs: PolicyTree = field(default=(), kw_only=True)
    policy_ids: Array | None = field(default=None, kw_only=True)


class PolicyTrace(NamedTuple):
    """Identify the decision that supplied a joint action, without learner data.

    episode_id and decision_step are int32 (B,); valid is Boolean (B,).
    policy_ids is int32 (B,10), with fixed Team A then Team B ownership and
    per-team component indices. -1 means unreported. Initial and padding traces
    are invalid. This numerical record is not an automatic writer interface.
    """

    episode_id: Array
    decision_step: Array
    valid: Array
    policy_ids: Array


class SystemState(NamedTuple):
    """Carry both methods' memories and their environment reset bindings.

    team_a and team_b are independent method-owned memory trees or host values.
    episode_id and reset_generation are int32 (B,) bindings. init_key holds the
    original root or aligned lane roots supplied to init_systems. policy_trace
    describes the last submitted action, initially invalid. adapter_templates
    holds two small numerical initial-memory templates; keeping these dynamic
    avoids capturing arrays in static adapter functions. Generic methods use ().

    Obtain this record through init_systems and carry each returned successor.
    JAX methods use fixed-shape PyTrees. Host objects must stay outside jit.
    A new unrelated environment context requires new initialization; this record
    cannot detect a discarded execution branch. No learning outputs are stored.
    """

    team_a: PolicyTree
    team_b: PolicyTree
    episode_id: Array
    reset_generation: Array
    init_key: Array
    policy_trace: PolicyTrace
    adapter_templates: tuple[PolicyTree, PolicyTree] = ((), ())


class SystemStepData(NamedTuple):
    """Expose one team's submitted action and reward for an explicit step.

    actions contains int32 (B,5) heads. rewards is float32 (B,5), retaining
    Core's per-agent reward vector. active_mask is Boolean (B,5) roster activity;
    episode_id is int32 (B,) from before the step; advanced is Boolean (B,).
    Terminal steps advance, later padding does not. Scalar games retain B=1.
    Rewards are not aggregated and actions are not replaced by accepted actions.
    """

    actions: ActorAction
    rewards: Array
    active_mask: Array
    episode_id: Array
    advanced: Array


type SystemApply = Callable[[PolicyTree, PolicyTree, SystemInput, Array], Any]
type SystemInit = Callable[[PolicyTree, SystemInput, Array], PolicyTree]
type SystemReset = Callable[[PolicyTree, PolicyTree, Array], PolicyTree]


@dataclass(frozen=True, eq=False)
class _SystemExecution:
    """Hash only stable callables and adapter layout, never numerical values.

    This private descriptor keys mixed-path JAX compilation. Names, checkpoint
    labels, parameter values and initial-memory templates are intentionally absent.
    """

    apply: SystemApply
    init: SystemInit | None
    reset: SystemReset | None
    execution: PolicyExecution
    policies: tuple[PolicyApply, ...] = ()
    shared: bool = False
    component_count: int = 0

    def _key(self) -> tuple[object, ...]:
        """Compare rebuilt compositions by their static layout, not owner address.

        Python bound methods use their owner's identity. Our immutable composition
        owner contains only static call structure, so include its value once
        beside its hook functions. Other methods keep ordinary callable identity.
        Numerical values remain outside this descriptor.
        """
        callbacks: tuple[object, ...] = (self.apply, self.init, self.reset)
        owner = getattr(self.apply, "__self__", None)
        if isinstance(self.apply, MethodType) and isinstance(owner, _Composition):
            callbacks = (
                owner,
                *(
                    callback.__func__
                    if isinstance(callback, MethodType) and callback.__self__ is owner
                    else callback
                    for callback in callbacks
                ),
            )
        return (
            *callbacks,
            self.execution,
            self.policies,
            self.shared,
            self.component_count,
        )

    def __hash__(self) -> int:
        """Hash only the call structure used by the compiled program."""
        return hash(self._key())

    def __eq__(self, other: object) -> bool:
        """Match equal call structures while leaving numerical weights dynamic."""
        if not isinstance(other, _SystemExecution):
            return NotImplemented
        return self._key() == other._key()


@dataclass(frozen=True, eq=False)
class System:
    """Describe a method that acts for one team from permitted actor inputs.

    Parameters
    ----------
    name : str
        Nonempty display name. It does not establish a controller's identity.
    apply : callable
        apply(variables, memory, inputs, keys) returns (actions, next_memory),
        (actions, next_memory, policy_ids), or SystemOutput. Call once per
        decision; actions are ActorAction int32 (B,5). Keys are JAX (B,) typed
        keys or legacy (B,2), including at a host boundary.
    variables : Any
        Method parameters, default (). Pass changing arrays through explicit
        variables_a/b arguments inside compiled training functions.
    init : callable | None
        Optional init(variables, inputs, keys) returning fresh memory without
        choosing an action. None means (). inputs.valid selects new lanes.
    reset_memory : callable | None
        Optional reset_memory(memory, fresh_memory, reset_mask). Preserve all
        unselected lanes. Defaults select leading-B JAX leaves or host list
        entries. Empty memory is supported. Other layouts require this hook.
    execution : {"jax", "host"}
        Default "jax" requires pure fixed-shape functions. "host" receives
        NumPy inputs and may keep opaque Python memory outside compiled loops.
    components : tuple[dict, ...] | None
        Optional ordered JSON-compatible identities with nonempty name and
        optional version, code_digest, checkpoint and parameters_digest.
        IDs returned by apply index this table; None permits only -1 IDs. With
        two or more entries the System has members: saved evaluations record
        which member controlled each slot of every game (``policy_assignments``).
    checkpoint : str | None
        Optional caller-supplied checkpoint identity; default None.
    resource_scope : callable | None
        Optional host-side factory called with a Boolean recording flag. Validate
        recording requirements immediately, then return a context manager that
        acquires and releases runner-owned resources on entry/exit. The factory
        must not acquire resources or make requests. None is the default. The
        runner enters only for pending work, outside compiled execution. Nested
        scopes must share ownership safely; supplied resources stay caller-owned.
        A resource scope must not change the method's scientific settings.

    Notes
    -----
    Every component influencing an action may use only what the team can see.
    A team function is not a security sandbox. Predicting hidden facts
    from allowed inputs is permitted; reading privileged state is separate.
    Memory for invalid lanes must remain unchanged, including custom layouts.
    This descriptor is frozen; referenced parameters and host objects are not.
    It is not a static container for changing weights and not a learner.

    Raises
    ------
    TypeError
        A method/hook is not callable or a component table is malformed.
    ValueError
        The name, execution mode or component identity is invalid.
    """

    name: str
    apply: SystemApply
    variables: PolicyTree = ()
    init: SystemInit | None = None
    reset_memory: SystemReset | None = None
    execution: PolicyExecution = "jax"
    components: tuple[dict[str, Any], ...] | None = None
    checkpoint: str | None = None
    resource_scope: Callable[[bool], AbstractContextManager[None]] | None = None
    _policies: tuple[Policy, ...] = field(default=(), init=False, repr=False)
    _shared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate host descriptor structure without executing a method."""
        if not isinstance(cast(object, self.name), str) or not self.name.strip():
            raise ValueError("system name must be a nonempty string")
        if not callable(self.apply):
            raise TypeError("system apply must be callable")
        if any(
            hook is not None and not callable(hook)
            for hook in (self.init, self.reset_memory, self.resource_scope)
        ):
            raise TypeError("system init and reset_memory must be callable or None")
        if self.execution not in ("jax", "host"):
            raise ValueError("system execution must be 'jax' or 'host'")
        if self.components is not None:
            if not isinstance(cast(object, self.components), tuple):
                raise TypeError("system components must be an ordered tuple")
            allowed = {
                "name",
                "version",
                "code_digest",
                "checkpoint",
                "parameters_digest",
            }
            for component in self.components:
                if (
                    not isinstance(cast(object, component), dict)
                    or not component.keys() <= allowed
                    or not isinstance(component.get("name"), str)
                    or not component["name"].strip()
                ):
                    raise ValueError(
                        "each component needs a nonempty name and known identity fields"
                    )
                canonical_digest_sha256(component)


def _execution(system: System) -> _SystemExecution:
    """Extract static callable structure, leaving all numerical values dynamic."""
    return _SystemExecution(
        system.apply,
        system.init,
        system.reset_memory,
        system.execution,
        tuple(policy.apply for policy in system._policies),
        system._shared,
        len(system.components or ()),
    )


def _adapter_marker(
    variables: PolicyTree, memory: PolicyTree, inputs: SystemInput, keys: Array
) -> SystemOutput:
    """Reject direct adapter callbacks; init_systems/apply_systems own their layout."""
    del variables, memory, inputs, keys
    raise TypeError("use apply_systems to execute a Policy adapter")


def shared_policy(policy: Policy) -> System:
    """Adapt one scalar Policy across a team's five capacity slots.

    Parameters
    ----------
    policy : Policy
        Existing scalar policy with one parameter and initial-memory tree.

    Returns
    -------
    System
        Shared parameters, independent memory shaped (B,5,*leaf_shape), and
        component ID zero for active actors. JAX batches both lane and actor
        axes; host compatibility uses scalar calls. No action is chosen here.
        The initial memory template is copied during init_systems, not captured
        in a new callable. Apply through apply_systems, not the marker callback.

    Raises
    ------
    TypeError
        policy is not a Policy, or its copied component identity cannot be
        represented as JSON-compatible metadata.

    Notes
    -----
    Construction keeps the original variables and Policy reference; it does
    not copy weights or change the scalar callback. Each actor receives only
    its own permitted inputs and memory. The adapter applies to either fixed
    team and supports all valid roster sizes without a per-agent Policy list.
    """
    if not isinstance(cast(object, policy), Policy):
        raise TypeError("shared_policy requires a Policy")
    result = System(
        policy.name,
        _adapter_marker,
        variables=policy.variables,
        execution=policy.execution,
        components=(
            {
                "name": policy.name,
                **({"checkpoint": policy.checkpoint} if policy.checkpoint else {}),
            },
        ),
        checkpoint=policy.checkpoint,
    )
    object.__setattr__(result, "_policies", (policy,))
    object.__setattr__(result, "_shared", True)
    return result


def independent_policies(policies: Sequence[Policy]) -> System:
    """Bind 1-5 scalar Policies to active team slots in supplied order.

    Parameters
    ----------
    policies : sequence[Policy]
        One Policy for each active roster slot. Repeated classes remain distinct
        actors. All entries must use the same execution mode; parameter and
        memory trees may differ. Inputs are retained as an immutable tuple.

    Returns
    -------
    System
        A method with tuple parameters and tuple memory entries whose leaves
        have shape (B,*actor_memory_shape). Its roster must match in every
        participating lane. No class-based sorting or agent movement occurs.

    Raises
    ------
    ValueError
        Count is outside 1-5 or execution modes differ.
    TypeError
        An entry is not a Policy. Concrete incompatible rosters fail at setup;
        compiled callers must keep that roster precondition true.
    """
    entries = tuple(policies)
    if not 1 <= len(entries) <= 5:
        raise ValueError("independent_policies requires between one and five Policies")
    if any(not isinstance(cast(object, item), Policy) for item in entries):
        raise TypeError("independent_policies entries must be Policies")
    if len({item.execution for item in entries}) != 1:
        raise ValueError("independent Policies must use the same execution mode")
    result = System(
        " / ".join(item.name for item in entries),
        _adapter_marker,
        variables=tuple(item.variables for item in entries),
        execution=entries[0].execution,
        components=tuple(
            {
                "name": item.name,
                **({"checkpoint": item.checkpoint} if item.checkpoint else {}),
            }
            for item in entries
        ),
    )
    object.__setattr__(result, "_policies", entries)
    return result


class _CompositionVariables(NamedTuple):
    """Keep member parameters, pool shares, selectors and templates dynamic.

    members and templates retain one separate tree per member. weights is a
    normalized float32 vector of a pool's member shares or a team's layout
    shares, or empty for a team with one layout. slots is a Boolean
    (members,10) table: five physical positions followed by five class
    selectors; a team with several layouts holds one such table per layout,
    (layouts,members,10). Replace members or weights with same-shaped values
    to reuse compiled work. choices is an optional int32 (B,) game-start
    assignment of pool members or team layouts, supplied by training. None
    keeps ordinary sampling. Concrete choices are checked at initialization; a
    compiled caller must supply valid indices for every valid fresh game.
    """

    members: tuple[PolicyTree, ...]
    weights: Array
    slots: Array
    templates: tuple[PolicyTree, ...]
    choices: Array | None = None


class _CompositionMemory(NamedTuple):
    """Retain each game's pool member or team layout and every member's memory."""

    choice: Array
    members: tuple[PolicyTree, ...]


def _controlled(inputs: SystemInput) -> Array:
    """Resolve optional ownership without changing physical roster activity."""
    supplied = inputs.controlled_mask
    if supplied is None:
        return inputs.active_mask
    if supplied.shape != inputs.active_mask.shape or supplied.dtype != jnp.bool_:
        raise ValueError("controlled_mask must be Boolean (B,5)")
    return supplied & inputs.active_mask


def _composition(execution: _SystemExecution) -> _Composition | None:
    """Recognize the ordinary bound callback to preserve nested adapter keys."""
    owner = getattr(execution.apply, "__self__", None)
    return owner if isinstance(owner, _Composition) else None


# ASCII "MEMB": fixed PRNG domain folded into non-zero pool member indices.
_MEMBER_KEY_DOMAIN = 0x4D454D42


def _member_keys(keys: Array, index: int) -> Array:
    """Keep member zero's keys; fold the MEMB domain and index for later members."""
    if index == 0:
        return keys

    def tagged(key: Array) -> Array:
        """Keep one fixed domain for the additional generic member streams."""
        return jax.random.fold_in(jax.random.fold_in(key, _MEMBER_KEY_DOMAIN), index)

    return jax.vmap(tagged)(keys)


def _slot_keys(keys: Array) -> Array:
    """Keep physical slot streams independent of a team's member grouping."""

    def slots(key: Array) -> Array:
        """Fold physical indices without changing the root key representation."""
        return jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
            key, jnp.arange(5, dtype=jnp.uint32)
        )

    return jax.vmap(slots)(keys)


@dataclass(frozen=True)
class _Composition:
    """Share the System executor across a fixed member layout.

    Only callables and component offsets are static. Numerical parameters,
    selectors, shares, templates, choices and memories remain explicit values.
    A host composition transfers only each host child's permitted inputs; JAX
    children keep a compiled batched path. In a pool that has whole teams
    with learner outputs dropped, or at least _TEAM_POOL_MIN_MEMBERS members,
    a JAX member that acts game by game (a Policy adapter or a built-in actor
    declared lane-independent) runs only on its own games: _partition_pool_games
    partitions the batch once, homogeneous groups of row-safe members with
    matching static structure and array specs run through one compiled
    _compact_jax_pool_group call (skipping idle members and optionally batching
    waves of active tiles with jax.vmap), and singleton row-safe members run
    through _compact_jax_pool_member. Actions, policy IDs and memory rows
    scatter directly into the shared outputs and unchanged memory layout. Other
    members get the full batch with their games marked valid. Member memory is
    never repacked between calls.
    """

    members: tuple[_SystemExecution, ...]
    pooled: bool
    offsets: tuple[int, ...]
    fallback_ids: tuple[int, ...]

    def masks(
        self, variables: _CompositionVariables, inputs: SystemInput, choice: Array
    ) -> tuple[Array, ...]:
        """Resolve class names against each current roster and check team coverage.

        choice holds each game's pool member or, for a team with several
        layouts, its layout index. Coverage concerns incoming owned active
        slots in valid lanes only. Concrete invalid layouts fail before action
        selection. Compiled callers retain this precondition when changing
        selector or roster values.
        """
        owned = _controlled(inputs)
        if self.pooled:
            return tuple(
                owned & (choice == index)[:, None] for index in range(len(self.members))
            )
        classes = inputs.actors.observation.self_features[
            ..., AGENT_FEATURE_CLASS_ID
        ].astype(jnp.int32)
        # A row is one member's (10,) selector, or (B, 10) with layouts.
        rows = (
            tuple(variables.slots[choice, index] for index in range(len(self.members)))
            if variables.slots.ndim == 3
            else variables.slots
        )
        selections = tuple(
            owned
            & (
                row[..., :5]
                | jnp.any(
                    row[..., None, 5:] & (classes[..., None] == jnp.arange(1, 6)),
                    axis=-1,
                )
            )
            for row in rows
        )
        coverage = jnp.sum(jnp.stack(selections), axis=0)
        if not isinstance(coverage, Tracer):
            required = np.asarray(owned) & np.asarray(inputs.valid)[:, None]
            if np.any(np.asarray(coverage)[required] != 1):
                raise ValueError(
                    "team slots must cover each controlled active slot exactly once"
                )
        return selections

    def init(
        self, variables: _CompositionVariables, inputs: SystemInput, keys: Array
    ) -> _CompositionMemory:
        """Choose pool members or team layouts for fresh games, then init members."""
        layouts = not self.pooled and variables.slots.ndim == 3
        count = len(self.members) if self.pooled else variables.slots.shape[0]
        if (self.pooled or layouts) and variables.choices is not None:
            choice = variables.choices
            if choice.shape != inputs.valid.shape or choice.dtype != jnp.int32:
                raise ValueError("Game-start choices must be int32 (B,)")
            if not isinstance(choice, Tracer) and not isinstance(inputs.valid, Tracer):
                selected = np.asarray(choice)[np.asarray(inputs.valid)]
                if np.any((selected < 0) | (selected >= count)):
                    raise ValueError(
                        "Game-start choice is outside its "
                        + ("members" if self.pooled else "layouts")
                    )
        elif (self.pooled and count > 1) or layouts:
            if not isinstance(variables.weights, Tracer):
                _check_weights(variables.weights)
            # Pools draw in the POOL domain, team layouts in the SLOT domain.
            domain = 0x504F4F4C if self.pooled else 0x534C4F54

            def choose(key: Array) -> Array:
                """Choose from shares in the composition's own key domain."""
                return jax.random.categorical(
                    jax.random.fold_in(key, domain), jnp.log(variables.weights)
                )

            choice = jax.vmap(choose)(keys).astype(jnp.int32)
        else:
            choice = jnp.zeros(inputs.valid.shape, jnp.int32)
        choice = cast(Array, choice)
        memories: list[PolicyTree] = []
        for index, (execution, owned) in enumerate(
            zip(self.members, self.masks(variables, inputs, choice), strict=True)
        ):
            child = inputs._replace(
                controlled_mask=owned, valid=inputs.valid & jnp.any(owned, axis=1)
            )
            _validate_adapter_roster(
                execution, child.active_mask, controlled=owned, valid=child.valid
            )
            if execution.execution == "host" and _composition(execution) is None:
                child = jax.device_get(child)
            memories.append(
                _initial_memory(
                    execution,
                    variables.members[index],
                    variables.templates[index],
                    child,
                    _member_keys(keys, index),
                )
            )
        return _CompositionMemory(choice, tuple(memories))

    def reset(
        self, memory: _CompositionMemory, fresh: _CompositionMemory, reset_mask: Array
    ) -> _CompositionMemory:
        """Delegate each opaque memory reset to its existing hook without slicing."""
        updated: list[PolicyTree] = []
        for execution, old, new in zip(
            self.members, memory.members, fresh.members, strict=True
        ):
            mask = (
                cast(Array, np.asarray(reset_mask))
                if execution.execution == "host"
                else reset_mask
            )
            updated.append(
                execution.reset(old, new, mask)
                if execution.reset is not None
                else _default_reset(
                    old,
                    new,
                    mask,
                    host=execution.execution == "host" and not execution.policies,
                )
            )
        return _CompositionMemory(
            jnp.where(reset_mask, fresh.choice, memory.choice), tuple(updated)
        )

    def apply(
        self,
        variables: _CompositionVariables,
        memory: _CompositionMemory,
        inputs: SystemInput,
        keys: Array,
    ) -> SystemOutput:
        """Apply a composition as an ordinary System callback with full input axes."""
        return self.run(variables, memory, inputs, keys)

    def run(
        self,
        variables: _CompositionVariables,
        memory: _CompositionMemory,
        inputs: SystemInput,
        keys: Array,
        *,
        actor_keys: Array | None = None,
        keep_learning_outputs: bool = True,
        owns_whole_team: bool = True,
    ) -> SystemOutput:
        """Reuse child execution and combine only each child's owned actions.

        Each member takes one of three routes. A host member goes through
        _host_apply. A JAX member of a pool goes through _partition_pool_games
        and the own-games route when _row_safe accepts it and the pool either
        has whole teams with learner outputs dropped (owns_whole_team True,
        keep_learning_outputs False) or has at least _TEAM_POOL_MIN_MEMBERS
        members, such as a large pool of fixed partners inside a team. That
        route partitions valid games once by member choice, groups homogeneous
        row-safe members that share the same static execution and array
        parameter/template/memory specs into one compiled
        _compact_jax_pool_group call (while singletons use
        _compact_jax_pool_member), skips idle members without folding keys or
        merging buffers, runs each active member on its own games only, and
        scatters results directly into the shared action and policy-ID
        accumulators. When learner outputs are kept, it writes each member's
        outputs into full-batch zeros on that member's own games, so other
        games read zero; a member whose learner outputs do not all lead with
        the game axis B keeps the full batch. Every other JAX member gets the
        full batch through _composed_jax_apply, which skips unowned Policy
        columns. Each member keeps its own keys, memory layout and output
        shapes, and only its owned slots in valid games are merged into the
        team result. Only a pool takes the own-games route, because the route
        reads memory.choice as a member index.

        owns_whole_team is a static speed hint, never a correctness rule: True
        says each game's incoming controlled slots are the whole active team,
        as for apply_systems, evaluation and training opponents. A team
        passes False to its members, because a team splits slots between
        them; a pool passes its own value on, because a pool member owns
        what the pool owns in its games.
        """
        if actor_keys is None:
            actor_keys = _slot_keys(keys)
        actions = ActorAction(
            *(jnp.zeros(inputs.active_mask.shape, jnp.int32) for _ in range(3))
        )
        ids = jnp.full(inputs.active_mask.shape, -1, jnp.int32)
        memories: list[PolicyTree] = [()] * len(self.members)
        learning: list[PolicyTree] = [()] * len(self.members)
        whole_teams = self.pooled and owns_whole_team
        size = inputs.valid.shape[0]
        own_games = self.pooled and (
            (owns_whole_team and not keep_learning_outputs)
            or len(self.members) >= _TEAM_POOL_MIN_MEMBERS
        )
        row_safe_flags = (
            tuple(
                _row_safe(execution, member_memory, size)
                for execution, member_memory in zip(
                    self.members, memory.members, strict=True
                )
            )
            if own_games
            else (False,) * len(self.members)
        )
        use_partition = any(row_safe_flags)
        owned_team: Array | None = None
        padded_games: Array | None = None
        starts: Array | None = None
        counts: Array | None = None
        member_masks: tuple[Array, ...] | None = None
        if use_partition:
            owned_team = _controlled(inputs)
            padded_games, starts, counts = _partition_pool_games(
                inputs.valid, owned_team, memory.choice, len(self.members)
            )
        else:
            member_masks = self.masks(variables, inputs, memory.choice)
        concrete_valid = not isinstance(inputs.valid, Tracer)
        handled = [False] * len(self.members)
        fallback_full = [False] * len(self.members)
        if use_partition:
            assert (
                owned_team is not None
                and padded_games is not None
                and starts is not None
                and counts is not None
            )
            groups: dict[tuple[Any, ...], list[int]] = {}
            for index, (execution, is_row_safe) in enumerate(
                zip(self.members, row_safe_flags, strict=True)
            ):
                if not is_row_safe:
                    continue
                key = _pool_group_key(
                    execution,
                    variables.members[index],
                    variables.templates[index],
                    memory.members[index],
                )
                if key is not None:
                    groups.setdefault(key, []).append(index)
            tile_cap = _pool_chunk_capacity(size)
            for idxs in groups.values():
                if len(idxs) < 2:
                    continue
                first = idxs[0]
                execution = self.members[first]
                group_learning: PolicyTree | None = None
                if keep_learning_outputs:
                    proto = _game_axis_learning_zeros(
                        execution,
                        variables.members[first],
                        variables.templates[first],
                        memory.members[first],
                        inputs,
                        _member_keys(keys, first),
                        actor_keys,
                    )
                    if proto is None:
                        for pool_index in idxs:
                            fallback_full[pool_index] = True
                        continue

                    def _group_zeros(
                        leaf: Array, group_count: int = len(idxs)
                    ) -> Array:
                        """Allocate stacked full-batch zero learner outputs."""
                        return jnp.zeros((group_count, *leaf.shape), leaf.dtype)

                    group_learning = jax.tree.map(_group_zeros, proto)
                if concrete_valid:
                    for pool_index in idxs:
                        owned = owned_team & (memory.choice == pool_index)[:, None]
                        _validate_adapter_roster(
                            execution,
                            inputs.active_mask,
                            controlled=owned,
                            valid=inputs.valid & jnp.any(owned, axis=1),
                        )

                def _stack_group(*leaves: Array) -> Array:
                    """Stack one parameter, template or memory leaf along axis 0."""
                    return jnp.stack(leaves, axis=0)

                group_vars = jax.tree.map(
                    _stack_group,
                    *(variables.members[pool_index] for pool_index in idxs),
                )
                group_templates = jax.tree.map(
                    _stack_group,
                    *(variables.templates[pool_index] for pool_index in idxs),
                )
                group_memory = jax.tree.map(
                    _stack_group,
                    *(memory.members[pool_index] for pool_index in idxs),
                )
                group_indices = jnp.asarray(idxs, jnp.int32)
                group_offsets = jnp.asarray(
                    [self.offsets[pool_index] for pool_index in idxs], jnp.int32
                )
                group_fallbacks = jnp.asarray(
                    [self.fallback_ids[pool_index] for pool_index in idxs], jnp.int32
                )
                actions, ids, group_learning, next_group_memory = cast(
                    tuple[ActorAction, Array, PolicyTree | None, PolicyTree],
                    _compact_jax_pool_group(
                        execution,
                        group_vars,
                        group_templates,
                        group_memory,
                        inputs,
                        owned_team,
                        keys,
                        actor_keys,
                        padded_games,
                        starts[group_indices],
                        counts[group_indices],
                        group_indices,
                        group_offsets,
                        group_fallbacks,
                        actions,
                        ids,
                        group_learning,
                        _POOL_GROUP_WAVE_WIDTH,
                        tile_cap,
                    ),
                )
                for local_index, pool_index in enumerate(idxs):

                    def _unstack_row(leaf: Array, row: int = local_index) -> Array:
                        """Extract one member's leading slice from a group tree."""
                        return leaf[row]

                    memories[pool_index] = jax.tree.map(_unstack_row, next_group_memory)
                    learning[pool_index] = (
                        None
                        if group_learning is None
                        else jax.tree.map(_unstack_row, group_learning)
                    )
                    handled[pool_index] = True
        for index, (execution, is_row_safe) in enumerate(
            zip(self.members, row_safe_flags, strict=True)
        ):
            if handled[index]:
                continue
            if fallback_full[index]:
                is_row_safe = False
            kept: PolicyTree | None = None
            if is_row_safe and keep_learning_outputs:
                kept = _game_axis_learning_zeros(
                    execution,
                    variables.members[index],
                    variables.templates[index],
                    memory.members[index],
                    inputs,
                    _member_keys(keys, index),
                    actor_keys,
                )
                is_row_safe = kept is not None
            if is_row_safe:
                assert (
                    owned_team is not None
                    and padded_games is not None
                    and starts is not None
                    and counts is not None
                )
                if concrete_valid:
                    owned = owned_team & (memory.choice == index)[:, None]
                    _validate_adapter_roster(
                        execution,
                        inputs.active_mask,
                        controlled=owned,
                        valid=inputs.valid & jnp.any(owned, axis=1),
                    )
                actions, ids, kept, next_memory = cast(
                    tuple[ActorAction, Array, PolicyTree | None, PolicyTree],
                    _compact_jax_pool_member(
                        execution,
                        variables.members[index],
                        variables.templates[index],
                        memory.members[index],
                        inputs,
                        owned_team,
                        keys,
                        actor_keys,
                        padded_games,
                        starts[index],
                        counts[index],
                        actions,
                        ids,
                        kept,
                        index,
                        self.offsets[index],
                        self.fallback_ids[index],
                    ),
                )
                memories[index] = next_memory
                learning[index] = kept
                continue
            owned = (
                owned_team & (memory.choice == index)[:, None]
                if owned_team is not None
                else cast(tuple[Array, ...], member_masks)[index]
            )
            child = inputs._replace(
                controlled_mask=owned, valid=inputs.valid & jnp.any(owned, axis=1)
            )
            _validate_adapter_roster(
                execution, child.active_mask, controlled=owned, valid=child.valid
            )
            child_keys = _member_keys(keys, index)
            if execution.execution == "host":
                output = _host_apply(
                    execution,
                    variables.members[index],
                    variables.templates[index],
                    memory.members[index],
                    child,
                    child_keys,
                    child_keys,
                    jnp.zeros_like(inputs.valid),
                    actor_keys=actor_keys,
                    keep_learning_outputs=keep_learning_outputs,
                    owns_whole_team=whole_teams,
                )
            else:
                output = cast(
                    SystemOutput,
                    _composed_jax_apply(
                        execution,
                        variables.members[index],
                        variables.templates[index],
                        memory.members[index],
                        child,
                        child_keys,
                        actor_keys,
                        keep_learning_outputs=keep_learning_outputs,
                        owns_whole_team=whole_teams,
                    ),
                )
            retained = owned & inputs.valid[:, None]
            actions = ActorAction(
                *(
                    jnp.where(retained, new, old)
                    for old, new in zip(actions, output.actions, strict=True)
                )
            )
            reported = cast(Array, output.policy_ids)
            child_ids = jnp.where(
                reported >= 0,
                reported + self.offsets[index],
                self.fallback_ids[index],
            )
            ids = jnp.where(retained, child_ids, ids)
            memories[index] = output.next_memory
            learning[index] = output.learning_outputs
        return SystemOutput(
            actions,
            _CompositionMemory(memory.choice, tuple(memories)),
            learning_outputs=tuple(learning) if keep_learning_outputs else (),
            policy_ids=ids,
        )


_LANE_INDEPENDENT = "_marl_lane_independent"


def _declare_lane_independent[Apply: SystemApply](  # pyright: ignore[reportUnusedFunction]
    apply: Apply,
) -> Apply:
    """Mark a built-in System apply hook whose games never affect each other.

    Parameters
    ----------
    apply : SystemApply
        A System apply hook with no reset hook, whose memory leaves all lead
        with the game axis B, and whose result for one game depends only on
        that game's inputs, memory row and key row. Running it on any subset
        of games must give each game the same actions and next memory as the
        full batch, up to floating-point rounding of batched arithmetic.

    Returns
    -------
    SystemApply
        The same function object, now carrying the marker. Recorded method
        identity reads code, closure and defaults, not function attributes,
        so saved identities do not change.

    Notes
    -----
    Host-only and idempotent. Only built-in learner actor factories use it.
    The marker stores the hook itself, and _is_lane_independent accepts it
    only on that same object. A wrapper made with functools.wraps or jax.jit
    copies the attribute but is a different object, so it keeps the full
    batch; a wrapper that keeps the contract must declare itself. Two places
    read the marker through _is_lane_independent: pools may run a marked
    member on its own games alone (_row_safe, _compact_jax_pool_member), its
    learner outputs never kept on that route; and a training opponent bank
    may apply a marked actor to every past copy's games at once
    (training/opponents.py). An unmarked generic System keeps the full batch,
    because the System contract lets a method look across games.
    """
    setattr(apply, _LANE_INDEPENDENT, apply)
    return apply


def _is_lane_independent(apply: object) -> bool:
    """Say whether this very apply hook was declared lane-independent.

    True only when _declare_lane_independent marked this same object; a copy
    of the attribute on a wrapper does not count. Host-only; reads one
    attribute.
    """
    return getattr(apply, _LANE_INDEPENDENT, None) is apply


def _row_safe(execution: _SystemExecution, memory: PolicyTree, size: int) -> bool:
    """Say whether one JAX pool member may run on a subset of its games.

    Parameters
    ----------
    execution : _SystemExecution
        Static call structure of the member.
    memory : PolicyTree
        The member's current memory tree, concrete or traced.
    size : int
        Static number of games B.

    Returns
    -------
    bool
        True for JAX Policy adapters, which act per actor by contract, and for
        generic JAX members whose own apply hook was declared lane-independent
        (not a wrapper that copied the marker), that have no custom reset hook
        and whose memory leaves all lead with B. False for host members,
        nested compositions and all other Systems.
    """
    if execution.execution != "jax":
        return False
    if execution.policies:
        return True
    if execution.reset is not None or not _is_lane_independent(execution.apply):
        return False
    return all(
        tuple(getattr(leaf, "shape", ()))[:1] == (size,)
        for leaf in jax.tree.leaves(memory)
    )


def _gather_rows(tree: PolicyTree, index: Array, size: int) -> PolicyTree:
    """Take the game rows named by index from every leading-B leaf of a tree.

    Parameters
    ----------
    tree : PolicyTree
        Pytree whose leaves all have leading axis B; typed key arrays and None
        subtrees work too.
    index : Array
        Int32 (C,) game numbers. Entries equal to size mark unused slots.
    size : int
        Static B.

    Returns
    -------
    PolicyTree
        The same tree with leading axis C. Unused slots read game B - 1; the
        caller marks them invalid. Pure; no host transfer.
    """
    safe = jnp.minimum(index, size - 1)

    def take(leaf: Array) -> Array:
        """Read the selected rows of one leaf."""
        return leaf[safe]

    return jax.tree.map(take, tree)


def _scatter_rows(full: PolicyTree, part: PolicyTree, index: Array) -> PolicyTree:
    """Write the rows of part back into full at index; unused slots are dropped.

    Parameters
    ----------
    full : PolicyTree
        Pytree with leading-B leaves.
    part : PolicyTree
        The same tree structure with leading-C leaves of matching dtypes.
    index : Array
        Int32 (C,) target games; entries equal to B are out of range.

    Returns
    -------
    PolicyTree
        full with the indexed rows replaced. Out-of-range entries are dropped,
        so padding never overwrites a real game. Pure.
    """

    def put(whole: Array, rows: Array) -> Array:
        """Place one leaf's rows."""
        return whole.at[index].set(rows, mode="drop")

    return jax.tree.map(put, full, part)


def _pool_chunk_capacity(size: int) -> int:
    """Return how many games one compact pool-member call holds.

    Parameters
    ----------
    size : int
        Static number of games B, positive.

    Returns
    -------
    int
        ceil(size / 16), at least 1: 48 games at B=768, 32 at B=512 and 64
        at B=1024. A pool member with a small share makes one call on that
        many rows; one with more games runs several such groups in one
        compiled loop.
    """
    return max(1, -(-size // 16))


# The fewest members for which a pool takes the own-games route even inside a
# team or with learner outputs kept. Below it, one full-batch call per member
# is cheaper than partitioning and gathering the games. Measured on an RTX 5090
# at 512 games, median per step: 4 members 1.1 ms own-games against 0.95 ms
# full batch; 8 members 1.6 against 2.2 ms; 40 members 4.4 against 12.3 ms.
_TEAM_POOL_MIN_MEMBERS = 8

# Maximum active tiles batched per wave inside _compact_jax_pool_group.
# Measured on an RTX 5090 at 512 games on 40 partners + 260 opponents:
# V=20 cuts steady step time from 0.691 s (V=1) to 0.615 s/update while
# keeping cold compile at 195 s and host peak memory at 14.9 GB.
_POOL_GROUP_WAVE_WIDTH = 20


def _tree_array_spec(
    tree: PolicyTree,
) -> tuple[Any, tuple[tuple[tuple[int, ...], Any], ...]] | None:
    """Return a hashable structure and ``(shape, dtype)`` spec for array trees.

    Parameters
    ----------
    tree : PolicyTree
        Arbitrary JAX PyTree of array leaves (or an empty container such as
        ``()``).

    Returns
    -------
    tuple[Any, tuple[tuple[tuple[int, ...], Any], ...]] or None
        ``(treedef, leaf_specs)`` when every leaf exposes array ``shape`` and
        ``dtype`` attributes, or None when any leaf is a non-array Python
        object so the caller can keep the member on the singleton route.
    """
    leaves = jax.tree.leaves(tree)
    treedef = cast(Any, jax.tree.structure(tree))
    specs: list[tuple[tuple[int, ...], Any]] = []
    for leaf in leaves:
        shape = getattr(leaf, "shape", None)
        dtype = getattr(leaf, "dtype", None)
        if not isinstance(shape, tuple) or dtype is None:
            return None
        specs.append((cast(tuple[int, ...], shape), dtype))
    return treedef, tuple(specs)


def _pool_group_key(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    memory: PolicyTree,
) -> tuple[Any, ...] | None:
    """Build a static compatibility key for grouping homogeneous pool members.

    Parameters
    ----------
    execution : _SystemExecution
        Static call structure of a row-safe JAX pool member.
    variables, template, memory : PolicyTree
        Member parameter, adapter-template and ``(B, ...)`` memory trees.

    Returns
    -------
    tuple[Any, ...] or None
        Hashable grouping key when ``variables``, ``template`` and ``memory``
        all have array-only leaves, or None when any leaf cannot be stacked.
    """
    v_spec = _tree_array_spec(variables)
    t_spec = _tree_array_spec(template)
    m_spec = _tree_array_spec(memory)
    if v_spec is None or t_spec is None or m_spec is None:
        return None
    return (execution, v_spec, t_spec, m_spec)


def _dynamic_member_keys(keys: Array, member_index: Array) -> Array:
    """Fold the MEMB domain and a traced member index, preserving member zero.

    Parameters
    ----------
    keys : Array
        ``(C,)`` typed PRNG keys or ``(C, 2)`` legacy uint32 keys.
    member_index : Array
        Int32 scalar pool member index.

    Returns
    -------
    Array
        Keys matching ``_member_keys(keys, int(member_index))`` bit-for-bit:
        unchanged when ``member_index == 0``, otherwise folded with the fixed
        ``MEMB`` domain and ``member_index``. Pure JAX.
    """

    def tagged(key: Array) -> Array:
        """Fold the fixed member domain and traced member index into one key."""
        return jax.random.fold_in(
            jax.random.fold_in(key, _MEMBER_KEY_DOMAIN), member_index
        )

    return jnp.where(member_index == 0, keys, jax.vmap(tagged)(keys))


def _partition_pool_games(
    valid: Array, owned_team: Array, choice: Array, num_members: int
) -> tuple[Array, Array, Array]:
    """Partition valid pool games by member index once in ascending game order.

    Parameters
    ----------
    valid : Array
        Boolean ``(B,)`` incoming valid-game flags for the pool.
    owned_team : Array
        Boolean ``(B, 5)`` active controlled team slots for the pool.
    choice : Array
        Int32 ``(B,)`` pool member index assigned to each game.
    num_members : int
        Static number of members ``M`` in the pool.

    Returns
    -------
    tuple[Array, Array, Array]
        ``(padded_games, starts, counts)`` where ``padded_games`` is int32
        ``(B + capacity,)`` holding games stably sorted by ``choice`` (padded
        with sentinel ``B``), ``starts`` is int32 ``(M,)`` starting offsets in
        ``padded_games``, and ``counts`` is int32 ``(M,)`` valid game counts
        per member.

    Notes
    -----
    Replaces per-member ``jnp.nonzero`` and ``jnp.sum`` scans with one stable
    sort and one ``bincount`` over the whole pool, preserving the exact ascending
    game order of each member's rows. Pure JAX; inputs are unchanged.
    """
    size = valid.shape[0]
    capacity = _pool_chunk_capacity(size)
    team_valid = valid & jnp.any(owned_team, axis=1)
    valid_member = team_valid & (choice >= 0) & (choice < num_members)
    active_choice = jnp.where(valid_member, choice, num_members)
    sorted_games = jnp.argsort(active_choice, stable=True).astype(jnp.int32)
    padded_games = jnp.concatenate(
        [sorted_games, jnp.full((capacity,), size, jnp.int32)]
    )
    counts = jnp.bincount(active_choice, length=num_members + 1)[:num_members].astype(
        jnp.int32
    )
    starts = (jnp.cumsum(counts) - counts).astype(jnp.int32)
    return padded_games, starts, counts


@partial(jax.jit, static_argnums=(0, 14, 15, 16))
def _compact_jax_pool_member(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    memory: PolicyTree,
    inputs: SystemInput,
    owned_team: Array,
    keys: Array,
    actor_keys: Array,
    padded_games: Array,
    start: Array,
    count: Array,
    actions: ActorAction,
    ids: Array,
    learning: PolicyTree | None,
    member_index: int,
    offset: int,
    fallback_id: int,
) -> tuple[ActorAction, Array, PolicyTree | None, PolicyTree]:
    """Run one row-safe pool member on its games directly into shared outputs.

    Parameters
    ----------
    execution : _SystemExecution
        Static call structure; ``_row_safe`` must be True.
    variables, template, memory : PolicyTree
        Member parameters, adapter template and full ``(B, ...)`` memory.
    inputs : SystemInput
        Full-batch pool inputs.
    owned_team : Array
        Boolean ``(B, 5)`` pool-owned active slots.
    keys : Array
        ``(B,)`` pool-level game keys before per-member domain folding.
    actor_keys : Array
        ``(B, 5)`` physical-slot keys shared by members.
    padded_games : Array
        Int32 ``(B + capacity,)`` stably sorted game indices from
        ``_partition_pool_games``, padded with sentinel ``B``.
    start, count : Array
        Int32 scalars giving this member's slice start and game count in
        ``padded_games``.
    actions : ActorAction
        Shared full-batch ``(B, 5)`` int32 action accumulator updated in place
        at this member's game indices.
    ids : Array
        Shared full-batch ``(B, 5)`` int32 policy-ID accumulator updated at
        this member's game indices.
    learning : PolicyTree or None
        None drops the member's learner outputs inside the compiled call.
        Otherwise the member's full-batch learner outputs as zeros, every leaf
        leading with B (``_game_axis_learning_zeros``); each group's outputs
        are written into this member's game rows, and other rows stay zero.
    member_index, offset, fallback_id : int
        Static member index (for ``_member_keys`` folding), policy-ID offset
        and fallback ID.

    Returns
    -------
    tuple[ActorAction, Array, PolicyTree or None, PolicyTree]
        Updated ``(actions, ids, learning, next_memory)``. When
        ``count == 0``, the group loop runs zero iterations and returns all
        four unchanged without folding keys, allocating zero buffers, or
        merging full-batch arrays.

    Notes
    -----
    Folds ``_member_keys`` only on the gathered ``(capacity,)`` rows and
    scatters masked actions and offset policy IDs directly into the shared
    accumulators, eliminating per-member zero buffers and full-batch merges.
    Pure JAX; inputs are unchanged.
    """
    size = inputs.valid.shape[0]
    capacity = _pool_chunk_capacity(size)
    no_reset = jnp.zeros((capacity,), jnp.bool_)
    offsets = jnp.arange(capacity, dtype=jnp.int32)

    def group(
        number: Array, carry: tuple[ActorAction, Array, PolicyTree | None, PolicyTree]
    ) -> tuple[ActorAction, Array, PolicyTree | None, PolicyTree]:
        """Run one member group and scatter directly into shared buffers."""
        acc_actions, acc_ids, acc_learning, acc_memory = carry
        group_offset = number * capacity
        raw_index = jax.lax.dynamic_slice_in_dim(
            padded_games, start + group_offset, capacity
        )
        in_member = (group_offset + offsets) < count
        index = jnp.where(in_member, raw_index, size)
        row_owned = jnp.where(
            in_member[:, None], _gather_rows(owned_team, index, size), False
        )
        rows = cast(SystemInput, _gather_rows(inputs, index, size))
        rows = rows._replace(controlled_mask=row_owned, valid=in_member)
        row_keys = _member_keys(_gather_rows(keys, index, size), member_index)
        output = _jax_apply(
            execution,
            variables,
            template,
            _gather_rows(acc_memory, index, size),
            rows,
            row_keys,
            row_keys,
            no_reset,
            actor_keys=_gather_rows(actor_keys, index, size),
            keep_learning_outputs=acc_learning is not None,
        )
        reported = (
            jnp.full((capacity, 5), -1, jnp.int32)
            if output.policy_ids is None
            else jnp.asarray(output.policy_ids, jnp.int32)
        )
        child_ids = jnp.where(reported >= 0, reported + offset, fallback_id)
        masked_actions = ActorAction(
            *(
                jnp.where(row_owned, jnp.asarray(new, jnp.int32), 0)
                for new in output.actions
            )
        )
        masked_ids = jnp.where(row_owned, child_ids, -1)
        return (
            ActorAction(
                *(
                    _scatter_rows(old, new, index)
                    for old, new in zip(acc_actions, masked_actions, strict=True)
                )
            ),
            _scatter_rows(acc_ids, masked_ids, index),
            None
            if acc_learning is None
            else _scatter_rows(acc_learning, output.learning_outputs, index),
            _scatter_rows(acc_memory, output.next_memory, index),
        )

    return cast(
        tuple[ActorAction, Array, PolicyTree | None, PolicyTree],
        jax.lax.fori_loop(
            0, -(-count // capacity), group, (actions, ids, learning, memory)
        ),
    )


@partial(jax.jit, static_argnums=(0, 17, 18))
def _compact_jax_pool_group(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    memory: PolicyTree,
    inputs: SystemInput,
    owned_team: Array,
    keys: Array,
    actor_keys: Array,
    padded_games: Array,
    group_starts: Array,
    group_counts: Array,
    member_indices: Array,
    offsets: Array,
    fallback_ids: Array,
    actions: ActorAction,
    ids: Array,
    learning: PolicyTree | None,
    wave_width: int,
    tile_cap: int,
) -> tuple[ActorAction, Array, PolicyTree | None, PolicyTree]:
    """Run one homogeneous group of row-safe pool members in one compiled body.

    Parameters
    ----------
    execution : _SystemExecution
        Shared static call structure for every member in the group;
        ``_row_safe`` must be True for all members.
    variables, template, memory : PolicyTree
        Group-stacked parameter ``(G, ...)``, adapter-template ``(G, ...)``
        and memory ``(G, B, ...)`` PyTrees.
    inputs : SystemInput
        Full-batch ``(B, ...)`` pool inputs.
    owned_team : Array
        Boolean ``(B, 5)`` pool-owned active slots.
    keys : Array
        ``(B,)`` typed or ``(B, 2)`` legacy pool game keys before per-member
        domain folding.
    actor_keys : Array
        ``(B, 5)`` or ``(B, 5, 2)`` physical-slot keys shared by members.
    padded_games : Array
        Int32 ``(B + capacity,)`` stably sorted game indices from
        ``_partition_pool_games``, padded with sentinel ``B``.
    group_starts, group_counts : Array
        Int32 ``(G,)`` slice starts and active game counts in ``padded_games``
        for each member in this group.
    member_indices, offsets, fallback_ids : Array
        Int32 ``(G,)`` original pool indices (for ``_dynamic_member_keys``),
        policy-ID offsets and fallback IDs for each member in this group.
    actions : ActorAction
        Shared full-batch ``(B, 5)`` int32 action accumulators updated in place
        at active games of this group.
    ids : Array
        Shared full-batch ``(B, 5)`` int32 policy-ID accumulator updated at
        active games of this group.
    learning : PolicyTree or None
        None drops learner outputs inside the compiled call; otherwise stacked
        ``(G, B, ...)`` full-batch zero arrays updated at each member's owned
        games.
    wave_width : int
        Static maximum number of active tiles batched in parallel per
        ``jax.vmap`` wave, positive.
    tile_cap : int
        Static number of games per tile, equal to ``_pool_chunk_capacity(B)``.

    Returns
    -------
    tuple[ActorAction, Array, PolicyTree or None, PolicyTree]
        Updated ``(actions, ids, learning, next_memory)``. When every member in
        the group has ``count == 0``, the loop runs zero iterations and returns
        all four accumulators unchanged.

    Notes
    -----
    Builds a dense vectorized worklist of active ``(member, slice)`` tiles via
    cumulative tile counts and ``jnp.searchsorted`` so idle members emit zero
    tiles. The worklist length is bounded mathematically by
    ``A_max + (B - A_max) // tile_cap`` with ``A_max = min(G, B)``, so no game
    distribution can overflow. Because ``padded_games`` assigns each valid game
    to at most one member and tile slices are disjoint, all valid scatter
    targets inside a wave are disjoint and sentinel ``B`` padding rows are
    safely ignored via ``mode="drop"``. Pure JAX; inputs are unchanged.
    """
    size = inputs.valid.shape[0]
    group_size = group_counts.shape[0]
    no_reset = jnp.zeros((tile_cap,), jnp.bool_)
    tile_offsets = jnp.arange(tile_cap, dtype=jnp.int32)

    a_max = min(group_size, size)
    max_tiles = a_max + (size - a_max) // tile_cap
    n_tiles = (group_counts + tile_cap - 1) // tile_cap
    tile_ends = jnp.cumsum(n_tiles)
    total_tiles = tile_ends[-1]
    tile_starts_k = tile_ends - n_tiles

    batch_tiles = max(1, min(wave_width, group_size, max_tiles))
    work_len = max_tiles + batch_tiles
    tile_ids = jnp.arange(work_len, dtype=jnp.int32)
    raw_k = jnp.searchsorted(tile_ends, tile_ids, side="right").astype(jnp.int32)
    tile_valid = tile_ids < total_tiles
    safe_k = jnp.minimum(raw_k, group_size - 1)
    chunk_in_k = tile_ids - tile_starts_k[safe_k]
    tile_slice_start = jnp.where(
        tile_valid, group_starts[safe_k] + chunk_in_k * tile_cap, size
    )
    tile_count = jnp.where(
        tile_valid,
        jnp.clip(group_counts[safe_k] - chunk_in_k * tile_cap, 0, tile_cap),
        0,
    )

    def one_tile(
        local_k: Array,
        slice_start: Array,
        count: Array,
        member_index: Array,
        offset: Array,
        fallback_id: Array,
        cur_memory: PolicyTree,
    ) -> tuple[Array, ActorAction, Array, PolicyTree, PolicyTree]:
        """Run one ``(member, tile)`` slice and return masked outputs."""
        raw_index = jax.lax.dynamic_slice_in_dim(padded_games, slice_start, tile_cap)
        in_member = tile_offsets < count
        index = jnp.where(in_member, raw_index, size)
        row_owned = jnp.where(
            in_member[:, None], _gather_rows(owned_team, index, size), False
        )
        rows = cast(SystemInput, _gather_rows(inputs, index, size))._replace(
            controlled_mask=row_owned, valid=in_member
        )
        row_keys = _dynamic_member_keys(
            cast(Array, _gather_rows(keys, index, size)), member_index
        )
        safe_index = jnp.minimum(index, size - 1)

        def take_member(leaf: Array) -> Array:
            """Read one member's weights or template slice from a group tree."""
            return leaf[local_k]

        def take_memory(leaf: Array) -> Array:
            """Read one member's gathered tile rows from a group memory tree."""
            return leaf[local_k, safe_index]

        member_vars = jax.tree.map(take_member, variables)
        member_template = jax.tree.map(take_member, template)
        member_memory = jax.tree.map(take_memory, cur_memory)
        output = _jax_apply(
            execution,
            member_vars,
            member_template,
            member_memory,
            rows,
            row_keys,
            row_keys,
            no_reset,
            actor_keys=_gather_rows(actor_keys, index, size),
            keep_learning_outputs=learning is not None,
        )
        reported = (
            jnp.full((tile_cap, 5), -1, jnp.int32)
            if output.policy_ids is None
            else jnp.asarray(output.policy_ids, jnp.int32)
        )
        child_ids = jnp.where(reported >= 0, reported + offset, fallback_id)
        masked_actions = ActorAction(
            *(
                jnp.where(row_owned, jnp.asarray(new, jnp.int32), 0)
                for new in output.actions
            )
        )
        masked_ids = jnp.where(row_owned, child_ids, -1)
        return (
            index,
            masked_actions,
            masked_ids,
            output.learning_outputs,
            output.next_memory,
        )

    def wave_step(
        wave: Array,
        carry: tuple[ActorAction, Array, PolicyTree | None, PolicyTree],
    ) -> tuple[ActorAction, Array, PolicyTree | None, PolicyTree]:
        """Run one wave of ``batch_tiles`` active tiles via ``jax.vmap``."""
        acc_actions, acc_ids, acc_learning, acc_memory = carry
        base = wave * batch_tiles
        wk = jax.lax.dynamic_slice_in_dim(safe_k, base, batch_tiles)
        ws = jax.lax.dynamic_slice_in_dim(tile_slice_start, base, batch_tiles)
        wc = jax.lax.dynamic_slice_in_dim(tile_count, base, batch_tiles)
        w_index, w_actions, w_ids, w_learning, w_memory = jax.vmap(
            one_tile, in_axes=(0, 0, 0, 0, 0, 0, None)
        )(wk, ws, wc, member_indices[wk], offsets[wk], fallback_ids[wk], acc_memory)
        flat_index = w_index.reshape(-1)
        flat_k = jnp.repeat(wk, tile_cap)

        def put_wave(whole: Array, rows: Array) -> Array:
            """Scatter wave ``(V, tile_cap, ...)`` rows into ``(G, B, ...)``."""
            return whole.at[flat_k, flat_index].set(
                rows.reshape((-1, *whole.shape[2:])), mode="drop"
            )

        return (
            ActorAction(
                *(
                    old.at[flat_index].set(new.reshape((-1, 5)), mode="drop")
                    for old, new in zip(acc_actions, w_actions, strict=True)
                )
            ),
            acc_ids.at[flat_index].set(w_ids.reshape((-1, 5)), mode="drop"),
            None
            if acc_learning is None
            else jax.tree.map(put_wave, acc_learning, w_learning),
            jax.tree.map(put_wave, acc_memory, w_memory),
        )

    n_waves = (total_tiles + batch_tiles - 1) // batch_tiles
    return cast(
        tuple[ActorAction, Array, PolicyTree | None, PolicyTree],
        jax.lax.fori_loop(0, n_waves, wave_step, (actions, ids, learning, memory)),
    )


def _game_axis_learning_zeros(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    memory: PolicyTree,
    inputs: SystemInput,
    keys: Array,
    actor_keys: Array,
) -> PolicyTree | None:
    """Make zero learner outputs for a pool member's full batch, if all are per game.

    Parameters
    ----------
    execution : _SystemExecution
        Static call structure of a JAX pool member.
    variables, template, memory : PolicyTree
        Member parameters, adapter template and full ``(B, ...)`` memory.
    inputs : SystemInput
        Full-batch pool inputs.
    keys : Array
        ``(B,)`` member game keys, already folded by ``_member_keys``.
    actor_keys : Array
        ``(B, 5)`` physical-slot keys shared by members.

    Returns
    -------
    PolicyTree or None
        Zeros shaped like the learner outputs of one full-batch member call,
        or None when any leaf does not lead with the game axis B, so the
        member keeps the full-batch route. A Policy member gives () untraced,
        because Policy adapters return no learner outputs.

    Notes
    -----
    Shapes come from ``jax.eval_shape``: the member is traced once and does no
    numerical work, as in ``_composed_jax_apply``'s skip branch.
    """
    if execution.policies:
        return ()
    size = inputs.valid.shape[0]

    def outputs() -> PolicyTree:
        """Trace the member's learner outputs on the full batch."""
        return _jax_apply(
            execution,
            variables,
            template,
            memory,
            inputs,
            keys,
            keys,
            jnp.zeros_like(inputs.valid),
            actor_keys=actor_keys,
        ).learning_outputs

    shapes = jax.eval_shape(outputs)
    if any(leaf.shape[:1] != (size,) for leaf in jax.tree.leaves(shapes)):
        return None

    def zero(leaf: jax.ShapeDtypeStruct) -> Array:
        """Allocate one zero learner-output leaf."""
        return jnp.zeros(leaf.shape, leaf.dtype)

    return jax.tree.map(zero, shapes)


@partial(
    jax.jit,
    static_argnums=0,
    static_argnames=("keep_learning_outputs", "owns_whole_team"),
)
def _composed_jax_apply(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    memory: PolicyTree,
    inputs: SystemInput,
    keys: Array,
    actor_keys: Array,
    *,
    keep_learning_outputs: bool,
    owns_whole_team: bool = True,
) -> SystemOutput:
    """Skip unassigned JAX members while retaining a fixed learner-output shape.

    Shape tracing happens only when compiling a new member structure and only
    when learner values are kept; with keep_learning_outputs False the skipped
    branch returns () and no extra shape-only trace runs. When the member is a
    nested partitioned pool whose own members are all row-safe, it skips idle
    members inside its own loop without an outer ``lax.cond``, allowing XLA to
    hoist stacked group parameters out of enclosing rollout scans while
    preserving identical all-False padding outputs. It does not call host
    providers or execute numerical action work. This same compiled boundary
    keeps JAX members batched inside mixed host compositions.
    owns_whole_team is the static hint passed on to a nested composition's
    run (see _Composition.run); it does not change this member's own route.
    """

    def apply(_: None) -> SystemOutput:
        """Apply one member through the shared numerical execution owner."""
        return _jax_apply(
            execution,
            variables,
            template,
            memory,
            inputs,
            keys,
            keys,
            jnp.zeros_like(inputs.valid),
            actor_keys=actor_keys,
            keep_learning_outputs=keep_learning_outputs,
            sparse_policies=True,
            owns_whole_team=owns_whole_team,
        )

    # A partitioned pool whose members are all row-safe already skips every
    # idle member (zero loop iterations when valid is all False) and returns
    # identical padding outputs, so bypassing lax.cond lets XLA hoist stacked
    # group parameters out of an enclosing rollout scan.
    owner = _composition(execution)
    size = inputs.valid.shape[0]
    if (
        owner is not None
        and owner.pooled
        and (
            (owns_whole_team and not keep_learning_outputs)
            or len(owner.members) >= _TEAM_POOL_MIN_MEMBERS
        )
        and isinstance(memory, _CompositionMemory)
        and all(
            _row_safe(member, member_memory, size)
            for member, member_memory in zip(owner.members, memory.members, strict=True)
        )
    ):
        return apply(None)

    # Dropped learner values need no extra shape-only trace of the member.
    shape = jax.eval_shape(apply, None) if keep_learning_outputs else None

    def skip(_: None) -> SystemOutput:
        """Keep memory and replace unused learner arrays with fixed-shape zeros."""
        padding = _padding_output(memory, inputs.valid.shape[0])

        def zero(leaf: jax.ShapeDtypeStruct) -> Array:
            """Allocate only the fixed learner output needed by the skipped branch."""
            return jnp.zeros(leaf.shape, leaf.dtype)

        learning = () if shape is None else jax.tree.map(zero, shape.learning_outputs)
        return SystemOutput(
            padding.actions,
            memory,
            learning_outputs=learning,
            policy_ids=padding.policy_ids,
        )

    return cast(SystemOutput, jax.lax.cond(jnp.any(inputs.valid), apply, skip, None))


def _resolve_member(member: System | Policy | str) -> System:
    """Use the shared method loader and adapt scalar Policies without new wrappers."""
    if isinstance(member, str):
        from marl_battlegrounds._method_loading import load_method

        member = load_method(member)
    if isinstance(member, Policy):
        return shared_policy(member)
    if not isinstance(cast(object, member), System):
        raise TypeError(
            "team and pool members must be Systems, Policies or method references"
        )
    return member


def _check_weights(weights: PolicyTree) -> np.ndarray:
    """Require finite nonnegative pool or layout shares with a positive total."""
    values = np.asarray(weights, dtype=np.float64)
    if (
        values.ndim != 1
        or not len(values)
        or not np.all(np.isfinite(values))
        or np.any(values < 0)
        or not np.isfinite(values.sum())
        or values.sum() <= 0
    ):
        raise ValueError("shares must be finite, nonnegative and have a positive total")
    return values


def _build_composition(
    members: tuple[System, ...], *, pooled: bool, weights: Array, slots: Array
) -> System:
    """Build ordinary System hooks and record each known member/component identity."""
    from marl_battlegrounds.evaluation.recording_identity import (
        _callable_evidence,  # pyright: ignore[reportPrivateUsage]
    )

    components: list[dict[str, Any]] = []
    offsets: list[int] = []
    fallback_ids: list[int] = []
    for member in members:
        if member._policies or _composition(_execution(member)) is not None:
            fallback_ids.append(-1)
        else:
            fallback_ids.append(len(components))
            components.append(
                {
                    "name": member.name,
                    "code_digest": canonical_digest_sha256(
                        {
                            "apply": _callable_evidence(member.apply),
                            "init": _callable_evidence(member.init),
                            "reset": _callable_evidence(member.reset_memory),
                        }
                    ),
                    **({"checkpoint": member.checkpoint} if member.checkpoint else {}),
                }
            )
        offsets.append(len(components))
        for index, component in enumerate(member.components or ()):
            identity = dict(component)
            if member._policies:
                identity.setdefault(
                    "code_digest",
                    canonical_digest_sha256(
                        {"apply": _callable_evidence(member._policies[index].apply)}
                    ),
                )
            components.append(identity)
    owner = _Composition(
        tuple(_execution(member) for member in members),
        pooled,
        tuple(offsets),
        tuple(fallback_ids),
    )
    factories = tuple(
        member.resource_scope for member in members if member.resource_scope is not None
    )

    def scope(recording: bool) -> AbstractContextManager[None]:
        """Validate child recording requirements before acquiring any resources."""
        scopes = tuple(factory(recording) for factory in factories)

        @contextmanager
        def opened() -> Generator[None]:
            """Close every entered child scope, including when a later child fails."""
            with ExitStack() as stack:
                for child_scope in scopes:
                    stack.enter_context(child_scope)
                yield

        return opened()

    return System(
        ("Pool: " if pooled else "Team: ")
        + " / ".join(member.name for member in members),
        owner.apply,
        variables=_CompositionVariables(
            tuple(member.variables for member in members),
            weights,
            slots,
            tuple(_adapter_template(member) for member in members),
        ),
        init=owner.init,
        reset_memory=owner.reset,
        execution="host"
        if any(member.execution == "host" for member in members)
        else "jax",
        components=tuple(components),
        resource_scope=scope if factories else None,
    )


# One team member's slots: physical slots 0 to 4, class names, or a mix.
type _SlotSelector = Sequence[int | str] | int | str


def _slot_table(slots: Sequence[_SlotSelector], count: int) -> np.ndarray:
    """Return one layout as a (count, 10) table: five slots, then five classes."""
    if len(slots) != count:
        raise ValueError("slots needs one selector per team member")
    names = {"mage": 5, "warrior": 6, "hunter": 7, "rogue": 8, "priest": 9}
    table = np.zeros((count, 10), np.bool_)
    for index, selection in enumerate(slots):
        entries = cast(
            Sequence[int | str],
            [selection] if isinstance(selection, (str, Integral)) else selection,
        )
        for entry in entries:
            if isinstance(entry, str) and entry.casefold() in names:
                table[index, names[entry.casefold()]] = True
            elif (
                isinstance(entry, Integral)
                and not isinstance(cast(object, entry), bool)
                and 0 <= int(entry) < 5
            ):
                table[index, int(entry)] = True
            else:
                raise ValueError("slots must be integers 0..4 or known class names")
    return table


def team[Layout: tuple[_SlotSelector, ...]](
    *members: System | Policy | str,
    slots: Sequence[_SlotSelector] | Mapping[Layout, float] | None = None,
) -> System:
    """Combine methods into one ordinary System with explicit action ownership.

    Parameters
    ----------
    *members : System | Policy | str
        Methods or shared-loader references. One member defaults to every slot;
        five default to slots 0 through 4. Other counts require slots.
    slots : sequence[sequence[int | str] | int | str] | mapping | None
        One selector per member. Integers name physical slots 0 through 4.
        Class names Mage, Warrior, Hunter, Rogue and Priest select every matching
        actor in the current roster. Mixing integers and names is supported.
        Every incoming controlled active slot must have exactly one owner.
        A mapping from layouts (tuples of such selectors) to finite
        nonnegative shares with a positive total draws one layout per game,
        as pool draws one member: ``{((0,), (1, 2, 3, 4)): 1.0,
        ((0, 1), (2, 3, 4)): 1.0}`` gives the first member slot 0 in about
        half the games and slots 0 and 1 in the rest. Shares are normalized
        once here. A mapping with one layout is the same team as its
        sequence.

    Returns
    -------
    System
        An ordinary JAX or host System usable in raw loops, evaluation and
        tournaments. variables.members and memory.members keep separate trees.
        learning_outputs is a tuple in member order. All actor rows and physical
        roster masks remain intact; controlled_mask limits retained actions.
        With several layouts, variables.slots is a (layouts, members, 10)
        table, variables.weights holds the normalized shares and memory.choice
        holds each game's layout index.

    Notes
    -----
    Owning a slot grants no extra information: every member receives the same
    team inputs, which hold only what the team can see. Only controlled_mask
    and valid differ, marking the slots and games the member acts for. Each
    member keeps its own memory. Custom memory keeps its existing reset hook.
    Member zero retains initialization/action keys; later generic
    members fold the fixed MEMB domain and index. Scalar Policy adapters always
    retain physical-slot keys, including evaluator-supplied keys.
    Layouts are drawn at game start in the SLOT initialization-key domain and
    kept until the game resets; variables.choices (int32, one per game)
    replaces the draw, as for pool. Concrete coverage is checked at
    initialization/application for every layout; compiled callers
    must preserve coverage when changing roster or selector values. Saved
    evaluations record each slot's member in every game
    (``load_results(...).table("policy_assignments")``), so each game's layout
    can be read from the record.

    Raises
    ------
    TypeError
        A member or slot selector has an unsupported type.
    ValueError
        Members/selectors are empty, their counts differ, a slot is invalid,
        or layout shares are empty, negative, nonfinite or sum to zero.
        Overlap and missing coverage fail when the current roster is available.
    """
    if not members:
        raise ValueError("team requires at least one member")
    if isinstance(slots, Mapping):
        shares = _check_weights(list(slots.values()))
        tables = np.stack([_slot_table(layout, len(members)) for layout in slots])
    else:
        if slots is None:
            if len(members) == 1:
                slots = [list(range(5))]
            elif len(members) == 5:
                slots = list(range(5))
            else:
                raise ValueError(
                    "teams with two, three or four members need explicit slots"
                )
        shares = np.ones(1)
        tables = _slot_table(slots, len(members))[None]
    return _build_composition(
        tuple(_resolve_member(member) for member in members),
        pooled=False,
        weights=jnp.asarray(shares / shares.sum(), jnp.float32)
        if len(tables) > 1
        else jnp.zeros(0, jnp.float32),
        slots=jnp.asarray(tables if len(tables) > 1 else tables[0]),
    )


def pool[Member: System | Policy | str](
    member_weights: Mapping[Member, float],
) -> System:
    """Choose one weighted System per game and keep it until that game's reset.

    Parameters
    ----------
    member_weights : mapping[System | Policy | str, float]
        Ordered members and finite nonnegative shares with a positive total.
        Live Systems and Policies are identity-hashable, even with array weights.
        Strings use the shared method loader. Ordered training stages are not
        accepted here. Shares are normalized once during construction.

    Returns
    -------
    System
        An ordinary System with separate variables.members and memory.members.
        variables.weights contains dynamic normalized shares. Replacing shares
        affects only later game choices; memory.choice keeps current choices.
        Same-shaped numerical updates reuse compiled execution. Membership or
        method structure changes may require a new compiled program.

    Notes
    -----
    Sampling uses the POOL initialization-key domain. A singleton preserves its
    member's keys. Generic member key tags and information rights follow team.
    Resources use each member's existing scope and memory reset hook. Members
    with no assigned valid games do no action/provider work. When the pool
    controls whole teams and learner outputs are dropped (training opponents
    and evaluate do both), JAX Policy members and built-in learner actors run
    on their own games only, in groups of ceil(B / 16), so a small share costs
    about its share of the batch. A pool of 8 or more members takes the same
    route inside a team or with learner outputs kept, as a large pool of fixed
    partners does; each member's learner outputs then read zero on games it
    did not play. Smaller pools inside a team keep the full-batch route, which
    skips unowned Policy slots and, below 8 members, costs no more per step
    than splitting the games. A mixture
    evaluation does not promise paired member draws across spawn ends: evaluate
    each fixed member separately when paired per-member results are needed.
    Saved evaluations record the member drawn for every game
    (``load_results(...).table("policy_assignments")`` and the ``member``
    column of ``system_metrics(by="game")``). A pool with one member has nothing
    to record.

    Raises
    ------
    TypeError
        Input is not a mapping, or a member cannot be loaded as a System/Policy.
    ValueError
        Shares are empty, negative, nonfinite or sum to zero.
    """
    if not isinstance(cast(object, member_weights), Mapping):
        raise TypeError("pool requires a mapping of members to shares")
    weights = _check_weights(list(member_weights.values()))
    return _build_composition(
        tuple(_resolve_member(member) for member in member_weights),
        pooled=True,
        weights=jnp.asarray(weights / weights.sum(), jnp.float32),
        slots=jnp.zeros((len(weights), 10), jnp.bool_),
    )


def _team_index(team: int) -> int:
    """Require a static integer role 0/1; booleans are not routing identifiers."""
    if isinstance(team, bool) or not isinstance(team, Integral) or team not in (0, 1):
        raise ValueError("team must be the integer 0 or 1")
    return int(team)


def _batched(value: PolicyTree, native: bool) -> PolicyTree:
    """Add one lane axis to scalar numerical values; native values are unchanged."""

    def expand(leaf: Array) -> Array:
        """Give a scalar game's numerical leaf one leading environment axis."""
        return jnp.expand_dims(leaf, 0)

    return value if native else jax.tree.map(expand, value)


def system_inputs(
    observations: Observations, state: EnvironmentState, *, team: int = 0
) -> SystemInput:
    """Prepare one team's exact permitted inputs for env.policy_inputs.

    observations and state must describe the same pre-step epoch. team is a
    static 0/1 routing choice. Return a SystemInput with leading B even for a
    scalar game. Supplied source restrictions and Core masks remain unchanged.
    No opposite-team bank, privileged state, host transfer or history is built.
    """
    team = _team_index(team)
    native = state.episode_id.ndim != 0
    return cast(
        SystemInput,
        _prepare_system_inputs(
            _batched(observations, native),
            _batched(state.action_mask, native),
            _batched(state.config.agent_profile.active_mask, native),
            _batched(state.episode_start, native),
            _batched(~state.done.done, native),
            team=team,
        ),
    )


@jax.jit(static_argnames=("team",))
def _prepare_system_inputs(
    observations: Observations,
    masks: ActionMask,
    active: Array,
    starts: Array,
    valid: Array,
    *,
    team: int,
) -> SystemInput:
    """Fuse numerical input preparation for compiled and mixed host loops.

    All arguments already include B. Only team is static. Keep the needed
    compact fields dynamic without capturing the full environment or weights.
    This prevents separate eager kernels for every redaction/assembly operation.
    """
    actors = jax.vmap(build_team_actor_input, in_axes=(0, None))(observations, team)
    start = team * 5

    def take_team(value: Array) -> Array:
        """Select only this team's actor columns from a native mask."""
        return value[:, start : start + 5]

    return SystemInput(
        actors,
        jax.tree.map(take_team, masks),
        active[:, start : start + 5],
        starts,
        valid,
        active[:, start : start + 5],
    )


def _require_int32(values: tuple[object, ...], name: str) -> None:
    """Reject non-int32 source arrays before JAX can narrow their values.

    NumPy int64/uint64 inputs must not become apparently valid actions or IDs
    when JAX x64 is disabled. Traced arrays expose dtype without a host read.
    """
    if any(getattr(value, "dtype", None) != np.dtype("int32") for value in values):
        raise TypeError(f"{name} must contain int32 arrays")


def join_system_actions(a: ActorAction, b: ActorAction, *, batched: bool) -> Action:
    """Join checked team heads without changing their submitted values.

    For native execution, a/b each contain int32 (B,5) arrays of equal shape.
    Scalar execution also accepts (5,) or (1,5), returning (10,). Native output
    remains (B,10), including B=1. Core alone decides whether values are legal.
    TypeError reports wrong records, shapes or dtypes. No input is changed.
    """
    normalized: list[ActorAction] = []
    for item in (a, b):
        if not isinstance(cast(object, item), ActorAction):
            raise TypeError("team actions must be ActorAction")
        _require_int32(tuple(item), "team action heads")
        arrays = tuple(jnp.asarray(value) for value in item)
        if not batched:
            arrays = tuple(
                value[0] if value.shape == (1, 5) else value for value in arrays
            )
        shape = arrays[0].shape
        expected = len(shape) == 2 and shape[1] == 5 if batched else shape == (5,)
        if not expected or any(
            value.shape != shape or value.dtype != jnp.int32 for value in arrays
        ):
            raise TypeError(
                "team action heads must be matching int32 (B,5) or scalar (5,) arrays"
            )
        normalized.append(ActorAction(*arrays))
    if normalized[0].move.shape != normalized[1].move.shape:
        raise TypeError("both teams must have the same action batch shape")
    if batched:
        return jax.vmap(build_joint_action_from_actor_actions)(*normalized)
    return build_joint_action_from_actor_actions(*normalized)


def system_step_data(
    before_state: EnvironmentState,
    actions: Action,
    step_result: tuple[Any, ...],
    *,
    system: int = 0,
) -> SystemStepData:
    """Project an explicit environment step onto one team's learning data.

    Parameters
    ----------
    before_state : EnvironmentState
        Exact state supplied to step, before any later reset.
    actions : Action
        Joint action submitted to that step; values are not replaced by Core's
        accepted action. Probabilities from SystemOutput refer to these values.
    step_result : tuple
        Complete (observations, state, reward, done, info) returned by that step.
        The caller must keep this result paired with its before_state/actions.
    system : int
        Team 0 (default) or 1. This selects reward ownership, not a model ID.

    Returns
    -------
    SystemStepData
        Batched action, reward, roster activity, pre-step ID and advancement.
        Core-derived result validity includes terminal transitions and excludes
        padding, even when AutoReset returns a fresh state. Rewards retain all
        five per-agent entries.

    Raises
    ------
    ValueError
        system is not 0/1 or the result is not the complete five-part tuple.
    """
    from marl_battlegrounds.environment import episode_advanced

    team = _team_index(system)
    if not isinstance(cast(object, step_result), tuple) or len(step_result) != 5:
        raise ValueError(
            "step_result must be the complete five-part environment result"
        )
    native = before_state.episode_id.ndim != 0
    start = team * 5
    submitted = _batched(actions, native)
    reward = _batched(step_result[2].rewards, native)
    return SystemStepData(
        ActorAction(*(value[:, start : start + 5] for value in submitted)),
        reward[:, start : start + 5],
        _batched(before_state.config.agent_profile.active_mask, native)[
            :, start : start + 5
        ],
        _batched(before_state.episode_id, native),
        _batched(episode_advanced(step_result[4]), native),
    )


def _lane_roots(key: Array, episode_ids: Array, *, fold_explicit: bool) -> Array:
    """Normalize supported typed/legacy roots without losing their PRNG type.

    A scalar root folds episode IDs. B supplied roots retain lane order; init
    additionally folds current IDs so later resets can use saved lane roots.
    Shape checks use key representation metadata, never transfer numerical bits.
    """
    # Keep the existing JAX dtype predicate; its module omits a typing re-export.
    typed = jax.dtypes.issubdtype(  # pyright: ignore[reportPrivateImportUsage]
        key.dtype, jax.dtypes.prng_key
    )
    batch_shape = key.shape if typed else key.shape[:-1]
    if not typed and (key.dtype != jnp.uint32 or key.shape[-1:] != (2,)):
        raise ValueError("key must be a supported typed JAX key or uint32 legacy key")
    if batch_shape == ():
        return jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, episode_ids)
    if batch_shape != episode_ids.shape:
        raise ValueError("key must be one root or one key per environment")
    return jax.vmap(jax.random.fold_in)(key, episode_ids) if fold_explicit else key


def _tag_team(keys: Array, tag: int, team: int) -> Array:
    """Separate action/initialization domains and fixed team roles numerically."""

    def fold(key: Array) -> Array:
        """Fold the fixed domain first, then the assigned team, into one key."""
        return jax.random.fold_in(jax.random.fold_in(key, tag), team)

    return jax.vmap(fold)(keys)


def _action_keys(key: Array, episode_ids: Array, team: int) -> Array:
    """Use fresh caller action roots, episode normalization and a fixed team domain."""
    return _tag_team(
        _lane_roots(key, episode_ids, fold_explicit=False), 0x53414354, team
    )


def _initialization_keys(key: Array, episode_ids: Array, team: int) -> Array:
    """Derive fresh-memory keys from saved roots and IDs, not reset generations."""
    return _tag_team(
        _lane_roots(key, episode_ids, fold_explicit=True), 0x53494E49, team
    )


# Host orchestration reuses these small numerical programs instead of launching
# each fold operation separately. An outer compiled rollout can compose them.
_action_keys = cast(Callable[..., Array], jax.jit(_action_keys, static_argnums=2))
_initialization_keys = cast(
    Callable[..., Array],
    jax.jit(_initialization_keys, static_argnums=2),
)


def _adapter_template(system: System) -> PolicyTree:
    """Snapshot scalar Policy memory templates as dynamic numerical setup data."""
    if not system._policies:
        return ()
    templates = tuple(
        freeze_variables(policy.initial_carry) for policy in system._policies
    )
    return templates[0] if system._shared else templates


def _initial_memory(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    inputs: SystemInput,
    keys: Array,
) -> PolicyTree:
    """Prepare selected episode memory without sampling actions.

    Generic init receives a full stable batch and valid marks selected lanes.
    Adapter templates broadcast numerically; no per-step snapshot or hashing is
    involved. Host initializers must avoid sessions for unselected lanes.
    """
    count = inputs.valid.shape[0]
    if execution.policies:
        if execution.shared:

            def shared(leaf: Array) -> Array:
                """Give every lane and actor an independent scalar memory row."""
                return jnp.broadcast_to(leaf, (count, 5, *leaf.shape))

            return jax.tree.map(shared, template)

        def independent(leaf: Array) -> Array:
            """Give each lane a row from this actor's distinct memory template."""
            return jnp.broadcast_to(leaf, (count, *leaf.shape))

        return tuple(jax.tree.map(independent, tree) for tree in template)
    if execution.init is None:
        return ()
    return execution.init(variables, inputs, keys)


def _validate_adapter_roster(
    execution: _SystemExecution,
    active: Array,
    *,
    controlled: Array | None = None,
    valid: Array | None = None,
) -> None:
    """Require independent Policies to cover their owned physical slots.

    active and optional controlled are Boolean masks ending in five slots.
    Without controlled, active must match the adapter's complete prefix roster.
    With controlled, only those owned slots must have a Policy; gaps are allowed.
    The caller has already intersected controlled with physical activity. valid
    optionally selects the game lanes to check; invalid lanes are ignored.

    Incompatible concrete masks raise ValueError before any action. Traced masks
    obey the same precondition without callbacks. Host validation reuses NumPy
    masks already delivered. Generic Systems and shared Policies need no check.
    """
    if (
        execution.policies
        and not execution.shared
        and not any(isinstance(value, Tracer) for value in (active, controlled, valid))
    ):
        expected = np.arange(5) < len(execution.policies)
        owned = np.asarray(active if controlled is None else controlled)
        selected = (
            np.ones(owned.shape[:-1], np.bool_) if valid is None else np.asarray(valid)
        )
        incompatible = (
            (np.asarray(active) != expected)
            if controlled is None
            else (owned & ~expected)
        )
        if np.any(incompatible & np.asarray(selected)[..., None]):
            raise ValueError(
                "independent_policies length must match the active prefix roster"
            )


def _empty_trace(ids: Array) -> PolicyTrace:
    """Make the fixed trace shape invalid before any method chooses an action."""
    return PolicyTrace(
        ids,
        jnp.zeros_like(ids),
        jnp.zeros(ids.shape, jnp.bool_),
        jnp.full((ids.shape[0], 10), -1, jnp.int32),
    )


def init_systems(
    a: System,
    b: System,
    observations: Observations,
    state: EnvironmentState,
    key: Array,
    *,
    variables_a: PolicyTree = None,
    variables_b: PolicyTree = None,
) -> SystemState:
    """Initialize two methods without choosing an action.

    Parameters
    ----------
    a, b : System
        Fixed Team A and Team B methods. Each actor keeps its own information
        rights even when the method returns all five team actions together.
    observations : Observations
        Permitted compact inputs from the same epoch as state.
    state : EnvironmentState
        Current scalar or native state. A wholly new context needs this call.
    key : Array
        One typed JAX root shaped (), legacy uint32 root shaped (2,), or B
        lane roots shaped (B,) typed or (B, 2) legacy. Scalar games use B=1.
        Retained unchanged; memory keys fold episode ID, a fixed initialization
        tag and team, including for explicit lane roots. Reused IDs may repeat
        randomness while still creating fresh memory after a later reset.
    variables_a, variables_b : Any | None
        Explicit dynamic parameters; default None uses the matching descriptor's
        variables. Pass changing weights explicitly inside compiled functions.

    Returns
    -------
    SystemState
        Both memories, lifecycle bindings, saved roots and an invalid trace.
        JAX values can enter scan; opaque host memory stays in host loops.
        No apply function, action sampler or recording writer is called.

    Raises
    ------
    ValueError
        Key representation or lane count is unsupported, or a concrete
        independent-adapter roster does not match its Policy list.
    TypeError
        JAX rejects a malformed key or a non-numerical adapter memory template.
        Exceptions raised by a method's initializer propagate unchanged.

    Notes
    -----
    Generic host inputs become NumPy, while keys retain their JAX representation.
    Initializers receive valid=False for padding and must not create sessions
    there. JAX initializers keep fixed array structures; custom memory layouts
    need a matching reset_memory hook for later selected resets. This call does
    not invoke that reset hook. Adapter memory templates are snapshotted here;
    generic method parameters and host objects are not automatically copied.
    Save the returned state and pass each successor to apply_systems. A new
    unrelated environment context requires a new call instead of reusing it.
    """
    return _init_system_pair(
        _execution(a),
        _execution(b),
        a.variables if variables_a is None else variables_a,
        b.variables if variables_b is None else variables_b,
        (_adapter_template(a), _adapter_template(b)),
        observations,
        state,
        key,
    )


def _init_system_pair(
    execution_a: _SystemExecution,
    execution_b: _SystemExecution,
    variables_a: PolicyTree,
    variables_b: PolicyTree,
    templates: tuple[PolicyTree, PolicyTree],
    observations: Observations,
    state: EnvironmentState,
    init_roots: Array,
) -> SystemState:
    """Initialize a pair using stable call structure and explicit setup values.

    Parameters
    ----------
    execution_a, execution_b : _SystemExecution
        Fixed callables and adapter layout for Team A and Team B. These small
        descriptors may be static JAX arguments; parameter values must not be.
    variables_a, variables_b : Any
        Each method's dynamic parameters. Opaque host values stay outside jit.
    templates : tuple[Any, Any]
        Already prepared numerical adapter templates, or () for generic teams.
    observations : Observations
        Permitted compact inputs at the same epoch as state.
    state : EnvironmentState
        Scalar or native state; each method receives a leading batch dimension.
    init_roots : Array
        Supported typed or legacy root, or B lane roots. Initialization folds
        episode IDs and the existing initialization/team domains. The evaluator
        supplies its separately scheduled stream-3 lane roots here.

    Returns
    -------
    SystemState
        Independent fresh memories, lifecycle bindings, original roots and an
        invalid trace. No action method is called. Carry this returned state.

    Raises
    ------
    ValueError
        Key shape or a concrete independent-adapter roster is invalid.
    TypeError
        A method initializer or JAX rejects incompatible numerical structure.

    Notes
    -----
    This is the shared lower initialization authority for raw calls and runners.
    Host inputs alone become NumPy; opaque sessions are neither copied nor saved.
    No descriptors, templates or parameter snapshots are constructed in this call.
    """
    ids = _batched(state.episode_id, state.episode_id.ndim != 0)
    memories: list[PolicyTree] = []
    for team, (execution, variables) in enumerate(
        ((execution_a, variables_a), (execution_b, variables_b))
    ):
        inputs = system_inputs(observations, state, team=team)
        _validate_adapter_roster(execution, inputs.active_mask)
        if execution.execution == "host" and _composition(execution) is None:
            inputs = jax.device_get(inputs)
        memories.append(
            _initial_memory(
                execution,
                variables,
                templates[team],
                inputs,
                _initialization_keys(init_roots, ids, team),
            )
        )
    return SystemState(
        memories[0],
        memories[1],
        ids,
        _batched(state.reset_generation, state.episode_id.ndim != 0),
        init_roots,
        _empty_trace(ids),
        templates,
    )


def _default_reset(
    memory: PolicyTree, fresh: PolicyTree, mask: Array, *, host: bool
) -> PolicyTree:
    """Select default memory layouts; never treat opaque host objects as arrays."""
    if isinstance(memory, tuple) and len(cast(tuple[PolicyTree, ...], memory)) == 0:
        if jax.tree.structure(memory) != jax.tree.structure(fresh):
            raise TypeError("memory must keep the structure established by init")
        return cast(PolicyTree, memory)
    if host:
        if (
            not isinstance(memory, list)
            or not isinstance(fresh, list)
            or len(cast(list[PolicyTree], memory)) != len(mask)
            or len(cast(list[PolicyTree], fresh)) != len(mask)
        ):
            raise TypeError("host memory needs a length-B list or custom reset_memory")
        return [
            new if bool(selected) else old
            for new, old, selected in zip(
                cast(list[PolicyTree], fresh),
                cast(list[PolicyTree], memory),
                mask,
                strict=True,
            )
        ]
    if jax.tree.structure(memory) != jax.tree.structure(fresh):
        raise TypeError("fresh memory must keep the current memory tree structure")
    for old, new in zip(jax.tree.leaves(memory), jax.tree.leaves(fresh), strict=True):
        if (
            not hasattr(old, "shape")
            or not old.shape
            or old.shape[0] != mask.shape[0]
            or old.shape != new.shape
            or old.dtype != new.dtype
        ):
            raise TypeError(
                "default JAX reset requires matching leading-B memory leaves"
            )
    return select_policy_carry(mask, fresh, memory)


def _reset_for_decision(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    memory: PolicyTree,
    inputs: SystemInput,
    keys: Array,
    reset_mask: Array,
) -> PolicyTree:
    """Reset only selected generations, skipping initialization when none changed."""

    def reset(old: PolicyTree) -> PolicyTree:
        """Create selected fresh states and merge them with continuing memories."""
        selected = inputs._replace(valid=reset_mask)
        fresh = _initial_memory(execution, variables, template, selected, keys)
        if execution.reset is not None:
            return execution.reset(old, fresh, reset_mask)
        return _default_reset(
            old,
            fresh,
            reset_mask,
            host=execution.execution == "host" and not execution.policies,
        )

    if execution.execution == "host":
        return reset(memory) if np.any(reset_mask) else memory

    def unchanged(old: PolicyTree) -> PolicyTree:
        """Leave the existing memory untouched when no reset was selected."""
        return old

    return cast(PolicyTree, jax.lax.cond(jnp.any(reset_mask), reset, unchanged, memory))


def _adapter_actions(
    execution: _SystemExecution,
    variables: PolicyTree,
    memory: PolicyTree,
    inputs: SystemInput,
    keys: Array,
    *,
    actor_keys: Array | None = None,
    sparse: bool = False,
) -> SystemOutput:
    """Apply Policies at fixed physical slots, retaining variables, memory and keys.

    Optional actor_keys are exact evaluator-supplied slot keys. Otherwise fold
    physical indices into team keys. The control mask selects actions and known
    memory updates; it never packs rows or changes the real active roster.
    sparse enables runtime column skipping for composition. Ordinary shared
    adapters keep their original fully batched compilation path.
    """
    owned = _controlled(inputs) & inputs.valid[:, None]
    if actor_keys is None:
        actor_keys = _slot_keys(keys)
    if execution.shared:

        def lane(
            carry: PolicyTree,
            actors: ActorInput,
            masks: ActionMask,
            lane_keys: Array,
            selected: Array,
        ) -> tuple[ActorAction, PolicyTree]:
            """Apply one shared Policy to separate physical actor rows."""
            return _apply_actor_rows(
                execution.policies[0],
                variables,
                carry,
                actors,
                masks,
                lane_keys,
                execution=execution.execution,
                valid=selected,
            )

        if execution.execution == "jax":

            def full(_: None) -> tuple[ActorAction, PolicyTree]:
                """Keep one batched actor/lane call for whole-team shared control."""
                return jax.vmap(lane)(
                    memory, inputs.actors, inputs.action_mask, actor_keys, owned
                )

            def partial_columns(_: None) -> tuple[ActorAction, PolicyTree]:
                """Visit fixed columns and skip model work for unowned columns."""
                columns: list[tuple[ActorAction, PolicyTree]] = []
                for index in range(5):
                    column_memory, actor, mask = jax.tree.map(
                        partial(_actor_column, index=index),
                        (memory, inputs.actors, inputs.action_mask),
                    )
                    columns.append(
                        _apply_owned_policy_rows(
                            execution.policies[0],
                            variables,
                            column_memory,
                            actor,
                            mask,
                            actor_keys[:, index],
                            owned[:, index],
                        )
                    )

                def assemble(*leaves: Array) -> Array:
                    """Restore the original (B,5,...) known Policy layout."""
                    return jnp.stack(leaves, axis=1)

                return cast(
                    tuple[ActorAction, PolicyTree], jax.tree.map(assemble, *columns)
                )

            whole_team = jnp.all(
                owned == (inputs.active_mask & jnp.any(owned, axis=1)[:, None])
            )
            actions, updated = (
                cast(
                    tuple[ActorAction, PolicyTree],
                    jax.lax.cond(whole_team, full, partial_columns, None),
                )
                if sparse
                else full(None)
            )
        else:
            rows = [
                lane(
                    *jax.tree.map(
                        partial(_array_row, index=index),
                        (memory, inputs.actors, inputs.action_mask, actor_keys, owned),
                    )
                )
                for index in range(inputs.valid.shape[0])
            ]
            actions, updated = jax.tree.map(_stack_arrays, *rows)
        ids = jnp.where(owned, 0, -1).astype(jnp.int32)
    else:
        heads: list[ActorAction] = []
        carries: list[PolicyTree] = []
        for index, apply in enumerate(execution.policies):
            actor = jax.tree.map(partial(_actor_column, index=index), inputs.actors)
            mask = jax.tree.map(partial(_actor_column, index=index), inputs.action_mask)
            if execution.execution == "jax":
                action, carry = _apply_owned_policy_rows(
                    apply,
                    variables[index],
                    memory[index],
                    actor,
                    mask,
                    actor_keys[:, index],
                    owned[:, index],
                )
            else:
                action, carry = _apply_actor_rows(
                    apply,
                    variables[index],
                    memory[index],
                    actor,
                    mask,
                    actor_keys[:, index],
                    execution="host",
                    valid=owned[:, index],
                )
            heads.append(action)
            carries.append(carry)
        actions = ActorAction(
            *(
                jnp.pad(
                    jnp.stack([head[index] for head in heads], axis=1),
                    ((0, 0), (0, 5 - len(heads))),
                )
                for index in range(3)
            )
        )
        updated = tuple(carries)
        ids = jnp.where(owned, jnp.arange(5), -1).astype(jnp.int32)
    return SystemOutput(
        ActorAction(*(jnp.where(owned, value, 0) for value in actions)),
        updated,
        policy_ids=ids,
    )


def _normal_output(
    result: PolicyTree, count: int, *, component_count: int, check_ids: bool
) -> SystemOutput:
    """Normalize accepted method results without guessing a bare third value."""
    if isinstance(result, SystemOutput):
        output = result
    elif isinstance(result, tuple) and len(cast(tuple[PolicyTree, ...], result)) in (
        2,
        3,
    ):
        parts = cast(tuple[PolicyTree, ...], result)
        output = SystemOutput(
            parts[0], parts[1], policy_ids=parts[2] if len(parts) == 3 else None
        )
    else:
        raise TypeError(
            "system apply must return two values, three values with policy IDs, "
            "or SystemOutput"
        )
    if not isinstance(cast(object, output.actions), ActorAction):
        raise TypeError("system actions must be ActorAction")
    _require_int32(tuple(output.actions), "system action heads")
    heads = tuple(jnp.asarray(value) for value in output.actions)
    if any(value.shape != (count, 5) or value.dtype != jnp.int32 for value in heads):
        raise TypeError("system action heads must be int32 (B,5)")
    if output.policy_ids is not None:
        _require_int32((output.policy_ids,), "policy_ids")
    if (
        check_ids
        and output.policy_ids is not None
        and not isinstance(output.policy_ids, Tracer)
    ):
        choices = np.asarray(output.policy_ids)
        if np.any((choices < -1) | (choices >= component_count)):
            raise ValueError("policy_ids must be -1 or index a declared component")
    ids = (
        jnp.full((count, 5), -1, jnp.int32)
        if output.policy_ids is None
        else jnp.asarray(output.policy_ids)
    )
    if ids.shape != (count, 5) or ids.dtype != jnp.int32:
        raise TypeError("policy_ids must be int32 (B,5)")
    return SystemOutput(
        ActorAction(*heads),
        output.next_memory,
        learning_outputs=output.learning_outputs,
        policy_ids=ids,
    )


def _preserve_padding(
    execution: _SystemExecution, old: PolicyTree, new: PolicyTree, valid: Array
) -> PolicyTree:
    """Protect known memory layouts without invoking a custom reset hook.

    Custom-layout methods own invalid-lane preservation. This function cannot
    undo mutation inside an opaque object and does not claim to be a sandbox.
    """
    if execution.reset is not None:
        return new
    return _default_reset(
        old, new, valid, host=execution.execution == "host" and not execution.policies
    )


def _jax_apply(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    memory: PolicyTree,
    inputs: SystemInput,
    keys: Array,
    init_keys: Array,
    reset_mask: Array,
    *,
    actor_keys: Array | None = None,
    keep_learning_outputs: bool = True,
    sparse_policies: bool = False,
    owns_whole_team: bool = True,
) -> SystemOutput:
    """Apply one numerical team, with selected reset and no host callbacks.

    execution fixes call structure; all numerical arguments stay dynamic.
    Optional actor_keys preserves an evaluator's exact (B,5) typed or (B,5,2)
    legacy adapter draws. Generic methods use keys unchanged. The static
    keep_learning_outputs flag defaults to True; False drops unused learner
    values inside the compiled call, without another method invocation.
    sparse_policies enables known-column skipping for composed Policy members.
    owns_whole_team, default True, is the static hint passed to a
    composition's run: True when each game's incoming controlled slots are
    the whole active team. It only chooses faster routes, never results.
    """
    memory = _reset_for_decision(
        execution, variables, template, memory, inputs, init_keys, reset_mask
    )
    result = (
        _adapter_actions(
            execution,
            variables,
            memory,
            inputs,
            keys,
            actor_keys=actor_keys,
            sparse=sparse_policies,
        )
        if execution.policies
        else owner.run(
            variables,
            memory,
            inputs,
            keys,
            actor_keys=actor_keys,
            keep_learning_outputs=keep_learning_outputs,
            owns_whole_team=owns_whole_team,
        )
        if (owner := _composition(execution)) is not None
        else execution.apply(variables, memory, inputs, keys)
    )
    output = _normal_output(
        result,
        inputs.valid.shape[0],
        component_count=execution.component_count,
        check_ids=not execution.policies,
    )
    return SystemOutput(
        output.actions,
        _preserve_padding(execution, memory, output.next_memory, inputs.valid),
        learning_outputs=output.learning_outputs if keep_learning_outputs else (),
        policy_ids=output.policy_ids,
    )


@partial(
    jax.jit,
    static_argnums=0,
    static_argnames=("team", "keep_learning_outputs"),
)
def _mixed_jax_apply(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    memory: PolicyTree,
    observations: Observations,
    masks: ActionMask,
    active: Array,
    starts: Array,
    valid: Array,
    episode_ids: Array,
    key: Array,
    init_key: Array,
    reset_mask: Array,
    *,
    team: int,
    actor_keys: Array | None = None,
    keep_learning_outputs: bool = True,
) -> SystemOutput:
    """Prepare and apply the JAX team in one mixed-loop device call.

    execution and team are fixed call structure. All other values stay dynamic.
    observations/masks/active describe the same full B-lane decision; starts,
    valid, episode_ids and reset_mask have shape (B,). key and init_key retain
    the public root-or-B-key representation. variables, template and memory are
    the team's numerical trees, with their existing fixed shapes and dtypes.

    Reuse the input, RNG and method authorities inside one compiled boundary.
    Derive initialization keys only when an initializer exists and a live lane
    reset. Return one SystemOutput without reading device data on the host.
    Concrete independent-roster validation belongs to the caller before this
    helper; compiled numerical ID ranges retain their existing precondition.
    Optional actor_keys bypasses adapter key derivation only. False for the static
    keep_learning_outputs flag removes learner values before returning from jit.
    """
    inputs = cast(
        SystemInput,
        _prepare_system_inputs(observations, masks, active, starts, valid, team=team),
    )
    action_keys = (
        actor_keys[:, 0]
        if actor_keys is not None and execution.policies
        else _action_keys(key, episode_ids, team)
    )
    init_keys = action_keys
    if execution.init is not None:

        def fresh_keys(_: None) -> Array:
            """Fold the saved initialization root only for selected new episodes."""
            return _initialization_keys(init_key, episode_ids, team)

        def unused_keys(_: None) -> Array:
            """Keep saved-key type and shape without deriving unused randomness."""
            suffix = () if jnp.issubdtype(init_key.dtype, jax.dtypes.prng_key) else (2,)
            return jnp.broadcast_to(init_key, (*episode_ids.shape, *suffix))

        init_keys = cast(
            Array,
            jax.lax.cond(jnp.any(reset_mask), fresh_keys, unused_keys, operand=None),
        )
    return _jax_apply(
        execution,
        variables,
        template,
        memory,
        inputs,
        action_keys,
        init_keys,
        reset_mask,
        actor_keys=actor_keys,
        keep_learning_outputs=keep_learning_outputs,
    )


def _padding_output(memory: PolicyTree, count: int) -> SystemOutput:
    """Return a host no-call result with unchanged memory and invalid component IDs."""
    zero = jnp.zeros((count, 5), jnp.int32)
    return SystemOutput(
        ActorAction(zero, zero, zero),
        memory,
        policy_ids=jnp.full((count, 5), -1, jnp.int32),
    )


def _host_apply(
    execution: _SystemExecution,
    variables: PolicyTree,
    template: PolicyTree,
    memory: PolicyTree,
    inputs: SystemInput,
    keys: Array,
    init_keys: Array,
    reset_mask: Array,
    *,
    actor_keys: Array | None = None,
    keep_learning_outputs: bool = True,
    owns_whole_team: bool = True,
) -> SystemOutput:
    """Transfer only the host team's inputs and keep its full lane order.

    Optional actor_keys supplies exact legacy adapter draws without changing key
    representation. keep_learning_outputs=False releases unused host learner
    values after the one method call; it never converts or serializes them.
    owns_whole_team is the static hint passed to a composition's run (see
    _Composition.run). The remaining arguments follow the shared numerical
    team's call contract.
    """
    if _composition(execution) is None:
        inputs, selected = jax.device_get((inputs, reset_mask))
    else:
        selected = jax.device_get(reset_mask)
    _validate_adapter_roster(
        execution,
        inputs.active_mask,
        controlled=_controlled(inputs),
        valid=inputs.valid,
    )
    memory = _reset_for_decision(
        execution, variables, template, memory, inputs, init_keys, selected
    )
    if not np.any(inputs.valid):
        return _padding_output(memory, len(inputs.valid))
    result = (
        _adapter_actions(
            execution, variables, memory, inputs, keys, actor_keys=actor_keys
        )
        if execution.policies
        else owner.run(
            variables,
            memory,
            inputs,
            keys,
            actor_keys=actor_keys,
            keep_learning_outputs=keep_learning_outputs,
            owns_whole_team=owns_whole_team,
        )
        if (owner := _composition(execution)) is not None
        else execution.apply(variables, memory, inputs, keys)
    )
    output = _normal_output(
        result,
        inputs.valid.shape[0],
        component_count=execution.component_count,
        check_ids=not execution.policies,
    )
    return SystemOutput(
        output.actions,
        _preserve_padding(execution, memory, output.next_memory, inputs.valid),
        learning_outputs=output.learning_outputs if keep_learning_outputs else (),
        policy_ids=output.policy_ids,
    )


def apply_systems(
    a: System,
    b: System,
    memory: SystemState,
    observations: Observations,
    state: EnvironmentState,
    key: Array,
    *,
    variables_a: PolicyTree = None,
    variables_b: PolicyTree = None,
) -> tuple[Action, SystemState, tuple[PolicyTree, PolicyTree]]:
    """Choose both teams' actions once and pass learning values to the caller.

    Parameters
    ----------
    a, b : System
        Fixed Team A/B descriptors used to initialize this memory.
    memory : SystemState
        Latest returned memory from the same environment context.
    observations : Observations
        Compact permitted inputs matching state at the current decision.
    state : EnvironmentState
        Scalar/native pre-step state. Reset generations trigger selected fresh
        memory; deaths, respawns and recording ID changes alone do not.
    key : Array
        Fresh typed/legacy root or B lane action keys for this decision. Roots
        fold episode IDs; explicit lane keys retain their mapping. Both then
        fold a fixed action tag and team. No local step is additionally folded.
        Initialization uses the separately saved roots, never these action keys.
    variables_a, variables_b : Any | None
        Explicit parameters override descriptor values. Pass changing weights
        here inside jit; callables and numerical tree structures stay stable.

    Returns
    -------
    tuple[Action, SystemState, tuple[Any, Any]]
        Joint submitted action, successor memory/trace, and separate Team A/B
        learning outputs. Absent outputs are (). Outputs are not copied, saved,
        placed in recurrent memory or obtained with another method call.
        Scalar actions have (10,) heads; native actions have (B,10).

    Raises
    ------
    TypeError
        Action/result structure or memory reset layout is invalid.
    ValueError
        Concrete component IDs or independent roster layouts are invalid.
        Numeric ranges inside compiled execution remain caller preconditions;
        invalid IDs are preserved for later publication checks, never repaired.

    Notes
    -----
    JAX systems compose with jit/scan without host callbacks. Mixed execution
    runs outside jit: the host gets one stable NumPy batch and JAX keys, while
    its opponent stays compiled and batched. All-invalid host calls are skipped.
    Exceptions propagate before the caller can step the environment. Opaque
    external mutations cannot be rolled back by this helper. A returned action
    does not itself advance the environment.
    """
    return _apply_system_pair(
        _execution(a),
        _execution(b),
        a.variables if variables_a is None else variables_a,
        b.variables if variables_b is None else variables_b,
        memory,
        observations,
        state,
        key,
    )


def _apply_system_pair(
    execution_a: _SystemExecution,
    execution_b: _SystemExecution,
    variables_a: PolicyTree,
    variables_b: PolicyTree,
    memory: SystemState,
    observations: Observations,
    state: EnvironmentState,
    action_roots: Array,
    *,
    actor_keys: Array | None = None,
    keep_learning_outputs: bool = True,
) -> tuple[Action, SystemState, tuple[PolicyTree, PolicyTree]]:
    """Share one method application authority between raw calls and evaluation.

    Parameters
    ----------
    execution_a, execution_b : _SystemExecution
        Fixed callables and adapter layout for Team A/B. Keep these descriptors
        static under jit; their changing numerical values are separate inputs.
    variables_a, variables_b : Any
        Each method's explicit parameters. Opaque host values stay outside jit.
    memory : SystemState
        Latest memories, saved initialization roots and reset bindings. The
        evaluator replaces selected lane roots before applying after refill.
    observations : Observations
        Compact permitted inputs from the same decision epoch as state.
    state : EnvironmentState
        Scalar or native state. New reset generations reset only selected live
        memories. Finished lanes preserve memory and have invalid traces.
    action_roots : Array
        Typed/legacy root or B lane roots. Generic methods use the existing
        System action/team domains. Evaluation supplies scheduled stream-2 roots.
    actor_keys : Array | None
        Optional exact legacy global-slot keys, typed (B,10) or uint32 (B,10,2).
        Policy adapters use their five keys unchanged. Generic methods ignore
        this argument. None retains the raw System adapter key rules.
    keep_learning_outputs : bool
        Static True by default. False returns ((), ()) and removes learner data
        inside mixed JAX application before it leaves that compiled boundary.

    Returns
    -------
    tuple[Action, SystemState, tuple[Any, Any]]
        Submitted joint actions, successor memories/trace and separate optional
        learner values. No environment step, extra method call or I/O occurs.

    Raises
    ------
    ValueError
        Key shapes, memory lane count, component IDs or concrete adapter rosters
        are invalid. Compiled numerical ID ranges remain caller preconditions.
    TypeError
        An action/result/memory structure or key dtype is unsupported.

    Notes
    -----
    Pure JAX pairs compose with jit/scan. Mixed pairs run on the host; generic
    host methods receive one stable permitted batch while JAX remains batched.
    Initializers choose no actions. Provider exceptions propagate without a
    fabricated action or any promise to undo the provider's own mutable state.
    """
    native = state.episode_id.ndim != 0
    ids = _batched(state.episode_id, native)
    if actor_keys is not None:
        typed = jax.dtypes.issubdtype(  # pyright: ignore[reportPrivateImportUsage]
            actor_keys.dtype, jax.dtypes.prng_key
        )
        expected = (ids.shape[0], 10) if typed else (ids.shape[0], 10, 2)
        if actor_keys.shape != expected or (
            not typed and actor_keys.dtype != jnp.uint32
        ):
            raise ValueError(
                "actor_keys must contain one supported key per global slot"
            )
    generations = _batched(state.reset_generation, native)
    if memory.episode_id.shape != ids.shape:
        raise ValueError("SystemState and environment must have the same lane count")
    valid = _batched(~state.done.done, native)
    reset = (generations != memory.reset_generation) & valid
    outputs: list[SystemOutput] = []
    mixed = execution_a.execution == "host" or execution_b.execution == "host"
    # One small host check can skip every expanded input/ID transfer on padding.
    if mixed:
        host_valid, host_reset = jax.device_get((valid, reset))
        host_has_work = bool(np.any(host_valid))
        needs_initialization = bool(np.any(host_reset))
    else:
        host_has_work = True
        needs_initialization = True
    for team, (execution, old, variables) in enumerate(
        (
            (execution_a, memory.team_a, variables_a),
            (execution_b, memory.team_b, variables_b),
        )
    ):
        if execution.execution == "host" and not host_has_work:
            outputs.append(_padding_output(old, ids.shape[0]))
            continue
        team_actor_keys = (
            actor_keys[:, team * 5 : team * 5 + 5]
            if actor_keys is not None
            and (execution.policies or _composition(execution) is not None)
            else None
        )
        if mixed and execution.execution == "jax":
            active = _batched(state.config.agent_profile.active_mask, native)
            if needs_initialization:
                _validate_adapter_roster(execution, active[:, team * 5 : team * 5 + 5])
            outputs.append(
                cast(
                    SystemOutput,
                    _mixed_jax_apply(
                        execution,
                        variables,
                        memory.adapter_templates[team],
                        old,
                        _batched(observations, native),
                        _batched(state.action_mask, native),
                        active,
                        _batched(state.episode_start, native),
                        valid,
                        ids,
                        action_roots,
                        memory.init_key,
                        reset,
                        team=team,
                        actor_keys=team_actor_keys,
                        keep_learning_outputs=keep_learning_outputs,
                    ),
                )
            )
            continue
        inputs = system_inputs(observations, state, team=team)
        if execution.execution == "jax":
            _validate_adapter_roster(execution, inputs.active_mask)
        function = _host_apply if execution.execution == "host" else _jax_apply
        action_keys = (
            team_actor_keys[:, 0]
            if team_actor_keys is not None and execution.policies
            else _action_keys(action_roots, ids, team)
        )
        # Adapters broadcast stored templates; they never consume init RNG.
        # On mixed steps without resets, the unused argument can reuse keys.
        init_keys = (
            _initialization_keys(memory.init_key, ids, team)
            if execution.init is not None and needs_initialization
            else action_keys
        )
        with team_scope(team) if execution.execution == "host" else nullcontext():
            output = function(
                execution,
                variables,
                memory.adapter_templates[team],
                old,
                inputs,
                action_keys,
                init_keys,
                reset,
                actor_keys=team_actor_keys,
                keep_learning_outputs=keep_learning_outputs,
            )
        outputs.append(output)
    valid = _batched(~state.done.done, native)
    trace = PolicyTrace(
        ids,
        _batched(state.core_state.step_count - state.initial_step_count, native),
        valid,
        jnp.concatenate(
            (cast(Array, outputs[0].policy_ids), cast(Array, outputs[1].policy_ids)),
            axis=1,
        ),
    )
    updated = SystemState(
        outputs[0].next_memory,
        outputs[1].next_memory,
        ids,
        generations,
        memory.init_key,
        trace,
        memory.adapter_templates,
    )
    return (
        join_system_actions(outputs[0].actions, outputs[1].actions, batched=native),
        updated,
        (outputs[0].learning_outputs, outputs[1].learning_outputs),
    )


def apply_policy_batch(
    apply_a: PolicyApply,
    apply_b: PolicyApply,
    variables_a: PolicyTree,
    variables_b: PolicyTree,
    carry_a: PolicyTree,
    carry_b: PolicyTree,
    observations: Observations,
    action_mask: ActionMask,
    actor_keys: Array,
    valid: Array,
    *,
    execution_a: PolicyExecution = "jax",
    execution_b: PolicyExecution = "jax",
) -> tuple[Action, PolicyTree, PolicyTree]:
    """Apply existing Policies over B lanes with their explicit actor keys.

    Parameters
    ----------
    apply_a, apply_b : PolicyApply
        Team A and Team B scalar callbacks. Each receives variables, one actor's
        memory, permitted ActorInput, ActionMask and its supplied random key.
        It returns (ActorAction, next_memory).
    variables_a, variables_b : Any
        Separate team parameter trees, shared across their actor calls. These
        are dynamic numerical inputs on the compiled path, without a B axis
        added by this helper. Callers own any evaluation snapshot.
    carry_a, carry_b : Any
        Team memory trees with leading axes (B, 5). Remaining leaf shapes and
        dtypes stay fixed for a compiled callback. Empty tuples are supported.
    observations : Observations
        Compact inputs for B games at one decision. Observation leaves lead
        with (B, 10); source permissions have shape (B, 10, 10).
    action_mask : ActionMask
        Core's masks from that same decision, with leading axes (B, 10).
    actor_keys : Array
        Supplied typed keys shaped (B, 10), or legacy uint32 keys (B, 10, 2).
        Global slot order is Team A then Team B. No keys are split or remapped.
    valid : Array
        Boolean (B,) live-game flags. False lanes keep their original memory.
    execution_a, execution_b : {"jax", "host"}
        Defaults are "jax". Two JAX Policies run in compiled-compatible
        batches. Either "host" selects the legacy ordered scalar callback path,
        which must stay outside jit and transfers permitted inputs to the host.

    Returns
    -------
    tuple[Action, Any, Any]
        Joint submitted Action with int32 (B, 10) fields, then updated Team A
        and Team B memory trees. Memory layouts remain unchanged. On the host
        path, finished lanes have zero actions and make no callback requests.
        The compiled path may compute padded actions; its caller must ignore
        them and retain the live-game mask.

    Raises
    ------
    TypeError
        A callback returns malformed scalar ActorAction fields. Callback errors
        propagate unchanged; no environment transition is performed here.

    Notes
    -----
    Both teams receive the same pre-step epoch. The legacy host path visits
    ascending live lanes, then Team A actors 0-4 and Team B actors 5-9. Keep
    this order for existing providers with observable call side effects.

    This compatibility route keeps existing callback counts, keys and result
    shapes. It creates no SystemState, traces or initialization keys. Generic
    host Systems use their separate one-full-batch method contract.
    """
    if execution_a == execution_b == "jax":
        action, next_a, next_b = jax.vmap(
            apply_policies, in_axes=(None, None, None, None, 0, 0, 0, 0, 0)
        )(
            apply_a,
            apply_b,
            variables_a,
            variables_b,
            carry_a,
            carry_b,
            observations,
            action_mask,
            actor_keys,
        )
        return (
            action,
            select_policy_carry(valid, next_a, carry_a),
            select_policy_carry(valid, next_b, carry_b),
        )
    rows: list[tuple[Action, PolicyTree, PolicyTree]] = []
    for index, live in enumerate(np.asarray(valid)):

        def row(value: Array, index: int = index) -> Array:
            """Read one numerical Policy lane; opaque Systems never use this."""
            return value[index]

        memory_a, memory_b = jax.tree.map(row, (carry_a, carry_b))
        if live:
            rows.append(
                apply_policies(
                    apply_a,
                    apply_b,
                    variables_a,
                    variables_b,
                    memory_a,
                    memory_b,
                    jax.tree.map(row, observations),
                    jax.tree.map(row, action_mask),
                    actor_keys[index],
                    execution_a=execution_a,
                    execution_b=execution_b,
                )
            )
        else:
            rows.append(
                (
                    Action(*(jnp.zeros(10, jnp.int32) for _ in range(3))),
                    memory_a,
                    memory_b,
                )
            )

    def stack(*values: Array) -> Array:
        """Restore numerical environment axes after ordered scalar host calls."""
        return jnp.stack(values)

    return cast(tuple[Action, PolicyTree, PolicyTree], jax.tree.map(stack, *rows))
