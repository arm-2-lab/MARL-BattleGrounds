"""Discover packaged content and prepare exact episode configurations.

Use list_tdm_maps and list_tdm_scenarios for the installed catalog, the config
factories for ordinary matches (one per mode, and make_standard_config, which
picks a task's own), and load_tdm_scenario for an exact authored start.
maps_for_task, TASK_MODES and task_for_mode say which listing and Core mode
each task name has, and check_config_task is the one rule for which configs a
task plays. balanced_spawn_configs prepares both complete spawn-bank choices without
changing team identity, roster order or any other game rule.

Map loading and physical validation happen during host setup. Prepared numerical
configurations can then be selected inside compiled JAX loops. This module does
not choose training distributions, draw random seeds or run games. Core owns
physical validity and simulation rules.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from operator import itemgetter
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer

from marl_battlegrounds._config_checks import run_config_check
from marl_battlegrounds._task_settings import (
    DEFAULT_CTF_DROPPED_FLAG_AUTO_RETURN_STEPS,
    DEFAULT_CTF_FLAG_CAPTURE_DISTANCE,
    DEFAULT_CTF_FLAG_HOME_POSITIONS,
    DEFAULT_CTF_FLAG_INTERACTION_DISTANCE,
    DEFAULT_CTF_SCORE_THRESHOLD,
    DEFAULT_KOTH_EMPTY_HILL_OWNERSHIP_STEPS,
    DEFAULT_KOTH_HILL_CENTERS,
    DEFAULT_KOTH_HILL_POINTS_PER_STEP,
    DEFAULT_KOTH_HILL_RADIUS,
    DEFAULT_KOTH_SCORE_THRESHOLD,
    DEFAULT_KOTH_THREE_HILL_SWEEP_BONUS_POINTS_PER_STEP,
    DEFAULT_ONE_HILL_KOTH_SCORE_THRESHOLD,
    DEFAULT_SCORE_THRESHOLDS,
    DEFAULT_TDM_SCORE_THRESHOLD,
    TaskName,
    check_mode_released,
    check_task_name,
)
from marl_battlegrounds._task_settings import (
    DEFAULT_TDM_RED_ZONE_DEPTH as DEFAULT_TDM_RED_ZONE_DEPTH,
)
from marl_battlegrounds._task_settings import (
    SPAWN_EXCHANGE_FIELDS as SPAWN_EXCHANGE_FIELDS,
)
from marl_battlegrounds._task_settings import (
    TASK_MODES as TASK_MODES,
)
from marl_battlegrounds._task_settings import (
    AgentClassName as AgentClassName,
)
from marl_battlegrounds._task_settings import (
    _validate_roster as _validate_roster,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds._task_settings import (
    canonical_tournament_rosters as canonical_tournament_rosters,
)
from marl_battlegrounds._task_settings import (
    task_for_mode as task_for_mode,
)
from marl_battlegrounds.core.config import (
    CANONICAL_PRODUCT_MOVEMENT_SCALE,
    neutral_objective_fields,
    resolve_agent_profile,
    validate_env_config,
    validate_product_env_config,
    validate_scenario_initial_state,
)
from marl_battlegrounds.core.types import (
    ENVIRONMENT_DIMENSIONS,
    HUNTER_CLASS_ID,
    MAGE_CLASS_ID,
    MAX_AGENT_SLOTS,
    MAX_AGENTS_PER_TEAM,
    MAX_HILL_SLOTS,
    MAX_OBSTACLE_SLOTS,
    NEUTRAL_CLASS_ID,
    NUM_CLASSES,
    NUM_TEAMS,
    OBSTACLE_FEATURES,
    PRIEST_CLASS_ID,
    ROGUE_CLASS_ID,
    TASK_MODE_CTF,
    TASK_MODE_KOTH,
    TASK_MODE_TDM,
    WARRIOR_CLASS_ID,
    EnvConfig,
    EnvState,
    ResolvedAgentProfile,
)
from marl_battlegrounds.evaluation.catalog import build_resolved_env_config_v2
from marl_battlegrounds.evaluation.models import canonical_digest_sha256
from marl_battlegrounds.modes.capture_the_flag import _assets as ctf_assets
from marl_battlegrounds.modes.team_deathmatch._assets import (
    MapGeometry,
    ScenarioContent,
    TDMAssetSource,
    TDMMapInfo,
    TDMScenarioInfo,
    asset_manifest,
    current_map_id,
    map_geometry,
    scenario_content,
)

_CLASS_IDS: dict[AgentClassName, int] = {
    "mage": MAGE_CLASS_ID,
    "warrior": WARRIOR_CLASS_ID,
    "hunter": HUNTER_CLASS_ID,
    "rogue": ROGUE_CLASS_ID,
    "priest": PRIEST_CLASS_ID,
}
CANONICAL_TDM_EVALUATION_MAP_IDS = (47, 48, 49, 50, 51)
# These describe Core's array layout only; Core still owns value/geometry checks.
_CONFIG_ARRAY_SHAPES = {
    "obstacles": (MAX_OBSTACLE_SLOTS, OBSTACLE_FEATURES),
    "team_spawn_pad_positions": (
        NUM_TEAMS,
        MAX_AGENTS_PER_TEAM,
        ENVIRONMENT_DIMENSIONS,
    ),
    "team_respawn_wave_period_step_count": (NUM_TEAMS,),
    "capture_the_flag_flag_home_positions": (NUM_TEAMS, ENVIRONMENT_DIMENSIONS),
    "king_of_the_hills_hill_positions": (MAX_HILL_SLOTS, ENVIRONMENT_DIMENSIONS),
    "king_of_the_hills_hill_radii": (MAX_HILL_SLOTS,),
}


@dataclass(frozen=True)
class TDMScenario:
    """Hold one packaged scenario's exact start and source details.

    Attributes
    ----------
    info : TDMScenarioInfo
        Catalog entry containing the scenario ID, name, source identities, team
        roster and expected remaining horizon.
    config : EnvConfig
        Exact resolved scalar configuration for the authored start, including
        its recorded Red Zone depth (5.0 for all eight installed scenarios, so
        a death inside the victim's own Red Zone gives 2 points).
    initial_state : EnvState
        Authored scalar state, including its original step count, positions,
        scores, health and history.
    notes : str
        Authored explanation stored with the scenario.

    Notes
    -----
    load_tdm_scenario validates the configuration, initial state and recorded
    digests. This frozen record does not itself run a game. Pass it as
    env.reset(key, scenario=scenario), or use Core's initialize_scenario_state
    to obtain a validated state/observation/mask snapshot. The config and start
    must remain paired.
    """

    info: TDMScenarioInfo
    config: EnvConfig
    initial_state: EnvState
    notes: str


def list_tdm_maps() -> tuple[TDMMapInfo, ...]:
    """Return the installed map catalog in public ID order.

    Returns
    -------
    tuple[TDMMapInfo, ...]
        The 52 catalog entries: curriculum and other training maps, then
        validation and test maps. Each entry includes source and content identity.

    Notes
    -----
    The package manifest is read and validated once per process, then cached.
    This does not create configurations or load mutable DevClient drafts.
    Package read or validation errors propagate to the caller.
    """
    return asset_manifest().maps


def list_ctf_maps() -> tuple[TDMMapInfo, ...]:
    """Return the Capture the Flag map catalog in public ID order.

    Returns
    -------
    tuple[TDMMapInfo, ...]
        The 52 entries of Capture the Flag's own catalog, named
        "ctf_map_id_<id>_<words>_<split>" and split as in Team Deathmatch:
        curriculum and other training maps, then validation 42-46 and test
        47-51. Their maps were copied from Team Deathmatch's on 7 November
        2026, and Capture the Flag owns them from then on.

    Notes
    -----
    Reads Capture the Flag's own cached, validated package manifest; package
    errors propagate. Raises ValueError until the mode is released
    (check_mode_released).
    """
    check_mode_released(TASK_MODES["ctf"])
    return ctf_assets.asset_manifest().maps


def maps_for_task(task: TaskName) -> tuple[TDMMapInfo, ...]:
    """Return one mode's map catalog, for code that serves every mode.

    Parameters
    ----------
    task : TaskName
        ``"tdm"`` or ``"ctf"``, the names make accepts.

    Returns
    -------
    tuple[TDMMapInfo, ...]
        list_tdm_maps() or list_ctf_maps(): 52 entries in public ID order,
        training maps, then validation and test maps.

    Raises
    ------
    ValueError
        task is not a supported task name, or its mode is not released yet.

    Notes
    -----
    The one place that knows which listing belongs to which mode. Host-only.
    """
    check_task_name(task)
    if task == "tdm":
        return list_tdm_maps()
    if task == "ctf":
        return list_ctf_maps()


def check_config_task(
    task: TaskName, config_task_mode: int, *, neutral: bool = False
) -> None:
    """Refuse a config whose mode the task does not play.

    Parameters
    ----------
    task : TaskName
        The task the caller asked for, ``"tdm"`` or ``"ctf"``.
    config_task_mode : int
        The config's EnvConfig.task_mode, as a host integer.
    neutral : bool, default=False
        Also accept the neutral mode 0. make's ``"tdm"`` handle built from an
        env_config plays neutral configs; evaluate does not, because it builds
        its handle without a config.

    Raises
    ------
    ValueError
        The mode is not the task's, for example "env_config has task_mode 3,
        which task 'tdm' does not play; pass task='ctf'". The last clause
        names the task that plays the mode, when one does. A mode that is not
        released yet is refused first (check_mode_released).

    Notes
    -----
    The one rule for make, evaluate and evaluate_episodes. Host-only.
    """
    check_mode_released(config_task_mode)
    if config_task_mode == TASK_MODES[task] or (neutral and config_task_mode == 0):
        return
    other = task_for_mode(config_task_mode)
    raise ValueError(
        f"env_config has task_mode {config_task_mode}, which task {task!r} does "
        "not play" + (f"; pass task={other!r}" if other is not None else "")
    )


def list_tdm_scenarios() -> tuple[TDMScenarioInfo, ...]:
    """Return the eight installed scenario entries in numeric ID order.

    Returns
    -------
    tuple[TDMScenarioInfo, ...]
        Immutable catalog entries with names, source identities, rosters and
        remaining horizons. To obtain the actual start, call load_tdm_scenario.

    Notes
    -----
    The manifest is cached after its first successful load. This discovery call
    does not play scenarios or read the user's authoring store. Package read
    or validation errors propagate.
    """
    return asset_manifest().scenarios


def scenarios_for_task(task: TaskName) -> tuple[TDMScenarioInfo, ...]:
    """Return one mode's scenario catalog, for code that serves every mode.

    Parameters
    ----------
    task : TaskName
        ``"tdm"`` or ``"ctf"``, the names make accepts.

    Returns
    -------
    tuple[TDMScenarioInfo, ...]
        list_tdm_scenarios() for ``"tdm"``, its eight scenarios in numeric ID
        order. An empty tuple for ``"ctf"``: Capture the Flag has no scenarios
        until its own arrive.

    Raises
    ------
    ValueError
        task is not a supported task name, or its mode is not released yet.

    Notes
    -----
    The one place that knows which scenarios belong to which mode, the twin of
    maps_for_task. Training keeps every scenario listed here out of its
    content, so a mode's protected starts are never trained on. Host-only.
    """
    check_task_name(task)
    if task == "tdm":
        return list_tdm_scenarios()
    if task == "ctf":
        return ()


def _config_has_batch(env_config: EnvConfig, num_envs: int | None) -> bool:
    """Check every configuration leaf's scalar or native-batch shape.

    env_config must be exactly EnvConfig with a ResolvedAgentProfile. num_envs
    is the expected native size, or None for scalar execution. Return whether the
    active mask has a native axis. Wrong tuple types raise TypeError; inconsistent
    leaf shapes raise ValueError. Only shapes are inspected, so ordinary numerical
    values can remain dynamic inside JAX. This does not validate physical values.
    """
    if type(env_config) is not EnvConfig:
        raise TypeError("env_config must be an EnvConfig")
    if type(env_config.agent_profile) is not ResolvedAgentProfile:
        raise TypeError("env_config.agent_profile must be a ResolvedAgentProfile")
    active_shape = jnp.shape(env_config.agent_profile.active_mask)
    batched = len(active_shape) == 2
    prefix = (num_envs,) if batched and num_envs is not None else ()
    for name, value in zip(env_config._fields, env_config, strict=True):
        if name == "agent_profile":
            fields = zip(
                env_config.agent_profile._fields, env_config.agent_profile, strict=True
            )
            for field_name, field_value in fields:
                if jnp.shape(field_value) != (*prefix, MAX_AGENT_SLOTS):
                    raise ValueError(
                        f"env_config.agent_profile.{field_name} has an inconsistent "
                        "scalar or batch shape"
                    )
        elif jnp.shape(cast(int | float | Array, value)) != (
            *prefix,
            *_CONFIG_ARRAY_SHAPES.get(name, ()),
        ):
            raise ValueError(
                f"env_config.{name} has an inconsistent scalar or batch shape"
            )
    return batched


def _swap_spawn_banks(env_config: EnvConfig) -> EnvConfig:
    """Exchange the two teams' spawn ends in a scalar or batched config.

    env_config has validated leaf shapes. Return an EnvConfig in which every
    field named in SPAWN_EXCHANGE_FIELDS has its team axis reversed: all ten
    pads move between teams, including inactive slots and later respawn
    locations, and so do the two Capture the Flag flag homes. Every other field
    is unchanged. Applying this twice restores the original order; it is not an
    idempotent reset.
    """

    def reversed_teams(name: str) -> Array:
        """Return one field with its team axis, one game's first axis, reversed."""
        value = getattr(env_config, name)
        team_axis = jnp.ndim(value) - len(_CONFIG_ARRAY_SHAPES[name])
        return value[(slice(None),) * team_axis + (slice(None, None, -1),)]

    return env_config._replace(
        **{name: reversed_teams(name) for name in SPAWN_EXCHANGE_FIELDS}
    )


def _validate_config_choices(
    env_config: EnvConfig, *, batched: bool, both_spawn_choices: bool
) -> None:
    """Validate each distinct concrete source and each requested spawn-bank choice.

    Parameters
    ----------
    env_config : EnvConfig
        A scalar configuration or a batch whose leaf shapes were already checked.
    batched : bool
        Whether each leaf starts with the native batch axis.
    both_spawn_choices : bool
        If True, validate both the supplied and complete exchanged banks. If
        False, validate only the supplied values.

    Returns
    -------
    None
        All requested concrete configurations pass Core's generic validator.

    Raises
    ------
    TypeError, ValueError
        Array dtype conversion would change a dtype, or Core rejects a requested
        configuration. An exchanged-bank failure identifies its source row.

    Notes
    -----
    Tracer inputs are skipped: compiled callers must select from a pool validated
    during setup. Concrete inputs are copied to the host once, and identical rows
    are checked once. A Core check that already passed for byte-identical values
    earlier in this process is not repeated (marl_battlegrounds._config_checks);
    a failure is never remembered. Validation prefers CPU vectors for Core's host
    checks; a CUDA-only installation uses its available device. No new physical
    validator or per-step host callback is introduced.
    """
    if any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves(env_config)):
        return
    host_config = jax.tree.map(np.asarray, jax.device_get(env_config))
    try:
        validation_device = cast(Any, jax.local_devices(backend="cpu")[0])
    except RuntimeError:
        # JAX_PLATFORMS=cuda can disable the CPU backend entirely.
        validation_device = cast(Any, jax.local_devices()[0])

    def validation_value(value: object) -> object:
        """Prepare one concrete leaf for Core's existing host validator.

        Scalar leaves become Python values. Array leaves move to the selected
        validation device without changing dtype; an unsupported conversion raises
        TypeError. The enclosing setup call owns the device and validated shape.
        """
        host_value = np.asarray(value)
        if host_value.ndim == 0:
            return host_value.item()
        array = jax.device_put(host_value, validation_device)
        if array.dtype != host_value.dtype:
            raise TypeError(
                "env_config array dtype must be supported without conversion"
            )
        return array

    checked: set[tuple[tuple[str, tuple[int, ...], bytes], ...]] = set()
    count = env_config.agent_profile.active_mask.shape[0] if batched else 1
    for index in range(count):
        source = (
            jax.tree.map(itemgetter(index), host_config) if batched else host_config
        )
        identity = tuple(
            (value.dtype.str, value.shape, value.tobytes())
            for value in jax.tree.leaves(source)
        )
        if identity in checked:
            continue
        checked.add(identity)
        # Core's own check refuses a mode that is not an integer.
        if source.task_mode.dtype.kind in "iu":
            check_mode_released(int(source.task_mode))
        # Core requires Python scalars and JAX vectors. CPU vectors let its host
        # checks read values without sending each batch row back from the GPU.
        # A caller may capture a concrete config in a compiled reset closure.
        # Its validation stays in setup rather than tracing Core's host checks.
        with jax.ensure_compile_time_eval(), jax.default_device(validation_device):
            source = jax.tree.map(validation_value, source)
            run_config_check(validate_env_config, source)
            if both_spawn_choices:
                try:
                    run_config_check(validate_env_config, _swap_spawn_banks(source))
                except (TypeError, ValueError) as error:
                    raise type(error)(
                        f"swapped spawn locations in source {index}: {error}"
                    ) from error


def _config_arrays(
    env_config: EnvConfig, *, num_envs: int | None, batched: bool
) -> EnvConfig:
    """Return strongly typed JAX leaves with the requested native axis.

    env_config already has checked shapes. num_envs is None for scalar execution
    or the target positive batch size; batched says whether that axis is already
    present. Convert leaves without changing values. Add an axis only for a scalar
    source entering native execution. The returned configuration does not change
    spawn order or mutate the input.
    """

    def array(value: object) -> Array:
        """Convert one leaf to a JAX array while making its inferred dtype explicit."""
        result = jnp.asarray(value)
        return jnp.asarray(result, dtype=result.dtype)

    arrays = jax.tree.map(array, env_config)
    if num_envs is None or batched:
        return arrays

    def broadcast(value: Array) -> Array:
        """Add the requested native axis without changing the source leaf's values."""
        return jnp.broadcast_to(value, (num_envs, *value.shape))

    return jax.tree.map(broadcast, arrays)


def prepare_exact_env_config(
    env_config: EnvConfig, *, num_envs: int | None
) -> EnvConfig:
    """Validate and prepare exact configuration values for reset.

    Parameters
    ----------
    env_config : EnvConfig
        One resolved ``EnvConfig``, or a native batch with the same
        leading size on every leaf. A single game's spawn pads have shape
        ``(2, 5, 2)``. Custom values accepted by Core's generic validator,
        including movement scale, remain supported. The input is unchanged.
    num_envs : int | None
        Required keyword. ``None`` selects scalar execution; a positive
        integer selects that batch size, including odd sizes. A single config
        broadcasts to the batch. An existing batch must match this size.
        Keep this argument fixed while building a compiled program.

    Returns
    -------
    EnvConfig
        An ``EnvConfig`` whose leaves are JAX arrays with explicit dtypes and,
        for native execution, a leading ``num_envs`` axis. Every value and spawn
        bank stays in its supplied order. Only this exact configuration is
        validated; an unused exchanged bank choice need not be valid.

    Raises
    ------
    TypeError
        A config type or dtype fails the setup or Core contract.
    ValueError
        The batch size, a leaf shape or a Core value is invalid, or a game mode is
        not released yet (check_mode_released).

    Notes
    -----
    Concrete inputs use Core's host validator once per distinct source. Compiled
    callers must supply previously validated dynamic configs; captured constants
    can be checked while building the program. No host callback runs inside the
    compiled numerical path. This helper changes no input arrays in place.
    """
    if num_envs is not None and (
        isinstance(num_envs, bool)
        or not isinstance(num_envs, Integral)
        or num_envs <= 0
    ):
        raise ValueError("num_envs must be a positive integer or None")
    batched = _config_has_batch(env_config, num_envs)
    _validate_config_choices(env_config, batched=batched, both_spawn_choices=False)
    return _config_arrays(env_config, num_envs=num_envs, batched=batched)


def balanced_spawn_configs(env_config: EnvConfig, *, num_envs: int) -> EnvConfig:
    """Prepare an even batch with source and exchanged spawn locations.

    Parameters
    ----------
    env_config : EnvConfig
        One source ``EnvConfig`` or a full batch of selected sources.
        Each game's spawn pads have shape ``(2, 5, 2)``. Native source leaves
        must all start with ``num_envs``. Sources and their arrays are unchanged.
    num_envs : int
        Required positive even integer. There is no implicit batch size.
        Keep this argument fixed while building a compiled program.

    Returns
    -------
    EnvConfig
        An ``EnvConfig`` with JAX array leaves and one leading ``num_envs`` axis.
        The first half of lanes keep their source's complete ordered spawn banks;
        the second half exchange those two banks, and with them the two Capture
        the Flag flag homes (SPAWN_EXCHANGE_FIELDS). All ten pad rows
        participate, including inactive slots. Rosters, rules, obstacles and
        other values stay unchanged. The helper uses the supplied sources; it
        does not select maps.

    Raises
    ------
    TypeError
        A config type or dtype fails the setup or Core contract.
    ValueError
        The batch size or a leaf shape is invalid, a game mode is not released yet
        (check_mode_released), or Core rejects either the source order or its
        exchanged bank order.

    Notes
    -----
    Concrete setup validates both choices for each distinct source through Core.
    Inside jit, select only from a source pool whose two choices were validated
    on the host. Captured constants can be checked while building the program;
    the compiled path has no host callbacks. This is source preparation, not an
    idempotent reset: passing prepared output back exchanges its second half
    again. Reset consumes the prepared values directly. Use exact preparation
    when only one valid bank choice is wanted.
    """
    if (
        isinstance(num_envs, bool)
        or not isinstance(num_envs, Integral)
        or num_envs <= 0
        or num_envs % 2
    ):
        raise ValueError("num_envs must be a positive even integer")
    batched = _config_has_batch(env_config, num_envs)
    _validate_config_choices(env_config, batched=batched, both_spawn_choices=True)
    arrays = _config_arrays(env_config, num_envs=num_envs, batched=batched)
    exchanged_lane = jnp.arange(num_envs) >= num_envs // 2

    def choose(source: Array, exchanged: Array) -> Array:
        """Keep a source leaf in the first half and its exchange in the second."""
        lane = exchanged_lane.reshape((num_envs,) + (1,) * (source.ndim - 1))
        return jnp.where(lane, exchanged, source)

    return jax.tree.map(choose, arrays, _swap_spawn_banks(arrays))


def spawn_locations_for_source(
    env_config: EnvConfig, source_config: EnvConfig
) -> tuple[Array, Array]:
    """Check whether resolved configurations use a declared source's spawn banks.

    Parameters
    ----------
    env_config : EnvConfig
        A resolved scalar ``EnvConfig`` or a native batch. Each game's
        pads have shape ``(2, 5, 2)``. All leaves must use the same batch layout.
    source_config : EnvConfig
        The declared source, with unchanged rules, roster and
        geometry. It may be scalar for a scalar or native resolved config,
        or a full batch matching the resolved batch. Its supplied bank order
        defines choice 0, even when that source was itself exchanged earlier.

    Returns
    -------
    tuple[Array, Array]
        ``(matches_source, spawn_choice)`` as Boolean and int32 JAX arrays. Both
        have shape ``()`` for a scalar config or ``(B,)`` for a native batch.
        A match requires every leaf to equal the source's, either as supplied
        or after one complete exchange, which reverses the team axis of every
        field in SPAWN_EXCHANGE_FIELDS (all ten pads and the two Capture the
        Flag flag homes). Choices are 0 for source order, 1 for exchanged
        order, and -1 for no match or for a source whose exchange changes
        nothing. ``matches_source`` distinguishes an invalid relationship from
        a valid but indistinguishable one. No configuration is modified.

    Raises
    ------
    TypeError
        A supplied configuration does not have the required tuple type.
    ValueError
        A leaf shape or the source/resolved batch layouts disagree.

    Notes
    -----
    This internal numerical helper supports jit and reads no host values. Callers
    must validate physical configurations separately through Core. A source match
    alone establishes neither physical validity nor recorded map provenance.
    """
    active_shape = jnp.shape(env_config.agent_profile.active_mask)
    num_envs = active_shape[0] if len(active_shape) == 2 else None
    batched = _config_has_batch(env_config, num_envs)
    _config_has_batch(source_config, num_envs)
    prefix = active_shape[:1] if batched else ()

    def equals(choice: EnvConfig) -> Array:
        """Return, per game, whether every leaf of env_config equals choice's."""
        equal_games = jnp.ones(prefix, dtype=jnp.bool_)
        for value, source in zip(
            jax.tree.leaves(env_config), jax.tree.leaves(choice), strict=True
        ):
            equal = jnp.asarray(value) == jnp.asarray(source)
            equal_games &= jnp.all(equal, axis=tuple(range(int(batched), equal.ndim)))
        return equal_games

    source_order = equals(source_config)
    exchanged_order = equals(_swap_spawn_banks(source_config))
    matches_source = source_order | exchanged_order
    spawn_choice = jnp.where(
        matches_source & (source_order ^ exchanged_order),
        jnp.where(source_order, 0, 1),
        -1,
    ).astype(jnp.int32)
    return matches_source, spawn_choice


def _source_config_with_class_ids(  # pyright: ignore[reportUnusedFunction]
    source: EnvConfig, source_class_ids: Array
) -> tuple[EnvConfig, Array]:
    """Rebuild a declared source roster from Core's class catalog.

    Parameters
    ----------
    source : EnvConfig
        Scalar source or native batch. Its profile sets the expected lane shape.
        Physical validation belongs to setup; this helper changes no other field.
    source_class_ids : integer array
        Same-leading-shape ten-slot declaration. Each team's nonzero classes
        1..5 must precede zero padding. Repeated classes and empty teams are
        allowed. Ten -1 values retain the complete original profile, including
        its capability values. This helper does not broadcast declarations.

    Returns
    -------
    tuple[EnvConfig, Array]
        Rebuilt source and Boolean validity with the source's lane shape.
        Inputs stay unchanged. A malformed traced row retains the original
        profile and returns False; the caller must keep that failure evidence.

    Raises
    ------
    TypeError
        Source types or declaration integer dtype are invalid.
    ValueError
        Shapes differ or a concrete row has invalid classes or padding. Values
        are checked before int32 narrowing and before catalog indexing.

    Notes
    -----
    Supports jit and external vmap. It uses Core's resolver, not copied class
    tables. Training's no-duplicate, canonical order and Priest rules belong to
    the sampler; generic recording declarations need only compact valid rows.
    """
    shape = jnp.shape(source.agent_profile.active_mask)
    batch = shape[0] if len(shape) == 2 else None
    _config_has_batch(source, batch)
    if isinstance(source_class_ids, Tracer):
        values = cast(Array, source_class_ids)
        if not jnp.issubdtype(values.dtype, jnp.integer) or jnp.issubdtype(
            values.dtype, jnp.bool_
        ):
            raise TypeError("source_class_ids must contain integers")
    else:
        raw = np.asarray(source_class_ids)
        if raw.dtype.kind not in "iu":
            raise TypeError("source_class_ids must contain integers")
        if raw.shape != shape:
            raise ValueError(f"source_class_ids must have shape {shape}")
        sentinel = np.all(raw == -1, axis=-1) if raw.dtype.kind == "i" else False
        teams = raw.reshape((*shape[:-1], NUM_TEAMS, MAX_AGENTS_PER_TEAM))
        active = teams > 0
        compact = np.all(
            active == (np.arange(MAX_AGENTS_PER_TEAM) < active.sum(-1)[..., None]),
            axis=(-2, -1),
        )
        in_range = np.all(raw < NUM_CLASSES, axis=-1)
        if raw.dtype.kind == "i":
            in_range &= np.all(raw >= NEUTRAL_CLASS_ID, axis=-1)
        if not np.all(sentinel | (in_range & compact)):
            raise ValueError(
                "source_class_ids require compact classes 0..5 or ten -1 values"
            )
        values = jnp.asarray(raw.astype(np.int32))
    if values.shape != shape:
        raise ValueError(f"source_class_ids must have shape {shape}")
    sentinel = (
        jnp.all(values == -1, axis=-1)
        if jnp.issubdtype(values.dtype, jnp.signedinteger)
        else jnp.zeros(shape[:-1], dtype=jnp.bool_)
    )
    teams = values.reshape((*shape[:-1], NUM_TEAMS, MAX_AGENTS_PER_TEAM))
    active = teams > 0
    sizes = jnp.sum(active, axis=-1, dtype=jnp.int32)
    compact = jnp.all(
        active == (jnp.arange(MAX_AGENTS_PER_TEAM) < sizes[..., None]),
        axis=(-2, -1),
    )
    valid = sentinel | (
        jnp.all((values >= NEUTRAL_CLASS_ID) & (values < NUM_CLASSES), axis=-1)
        & compact
    )
    replace_profile = valid & ~sentinel
    safe = jnp.where(replace_profile[..., None], values, 0).astype(jnp.int32)
    sizes = jnp.where(replace_profile[..., None], sizes, 0)
    profile = (
        resolve_agent_profile(safe, sizes)
        if batch is None
        else jax.vmap(resolve_agent_profile)(safe, sizes)
    )

    def choose_profile(new: Array, old: Array) -> Array:
        """Retain original profile rows for absent or invalid declarations."""
        return jnp.where(replace_profile[..., None], new, old)

    profile = jax.tree.map(choose_profile, profile, source.agent_profile)
    return source._replace(agent_profile=profile), valid


def _map_info(map_id: int, task: TaskName) -> TDMMapInfo:
    """Return one task's current catalog entry for a plain Python map ID.

    map_id must be an int from 0 through 51; booleans and non-integers are rejected
    with ValueError. task picks the catalog (maps_for_task), which owns names and
    source identities.
    """
    entries = maps_for_task(task)
    if type(map_id) is not int or not 0 <= map_id < len(entries):
        raise ValueError("map_id must be an approved integer from 0 through 51")
    return entries[map_id]


def listed_map_id(info: TDMMapInfo, task: TaskName) -> int:
    """Return the ID of an entry taken from one task's map listing.

    Parameters
    ----------
    info : TDMMapInfo
        An entry from maps_for_task(task), list_tdm_maps or list_ctf_maps.
    task : TaskName
        ``"tdm"`` or ``"ctf"``; the entry must be that listing's current one.

    Returns
    -------
    int
        The entry's public ID.

    Raises
    ------
    ValueError
        Any field differs from the task's current entry; the message names the
        listing to choose again from. A Team Deathmatch entry is not a Capture
        the Flag entry, because their names differ. Also raised when task is not a
        task name or its mode is not released yet.
    """
    check_task_name(task)
    return (current_map_id if task == "tdm" else ctf_assets.current_map_id)(info)


def _roster_ids(roster: Sequence[AgentClassName], *, name: str) -> tuple[int, ...]:
    """Convert ordered class names to five team-local class IDs.

    roster is a non-string sequence of one through five supported class names.
    Repeated classes remain separate agents in their supplied order. Append
    NEUTRAL_CLASS_ID for unused slots. name identifies the team in errors.
    Unsupported containers raise TypeError; invalid length or class names raise
    ValueError. No placement or class-based reordering happens here.
    """
    _validate_roster(roster, name=name)
    return tuple(_CLASS_IDS[value] for value in roster) + (NEUTRAL_CLASS_ID,) * (
        MAX_AGENTS_PER_TEAM - len(roster)
    )


def _make_config(
    geometry: MapGeometry,
    class_ids: tuple[int, ...],
    team_sizes: tuple[int, int],
    *,
    rules: dict[str, Any],
    max_steps: int,
    movement_scale: float = float(CANONICAL_PRODUCT_MOVEMENT_SCALE),
    shield_duration: int = 3,
    shield_speed: float = 2.0,
    wave_periods: tuple[int, int] = (5, 5),
) -> EnvConfig:
    """Combine map geometry, resolved roster choices and one mode's rules.

    Parameters
    ----------
    geometry : MapGeometry
        Loaded map bounds, obstacles and both complete ordered spawn banks.
    class_ids : tuple[int, ...]
        Ten class IDs in Team A then Team B order, including inactive padding.
    team_sizes : tuple[int, int]
        Active counts for Team A and Team B.
    rules : dict[str, Any]
        The mode's own EnvConfig fields, from _team_deathmatch_rules,
        _capture_the_flag_rules or _king_of_the_hills_rules: task_mode, the
        Team Deathmatch threshold and Red Zone depth, and any Capture the Flag
        or King of the Hills settings. Every Capture the Flag and King of the
        Hills field it leaves out takes its neutral value.
    max_steps : int
        Required episode step limit.
    movement_scale : float, optional
        Ordinary movement multiplier. Defaults to CANONICAL_PRODUCT_MOVEMENT_SCALE;
        the product validator requires that calibrated value.
    shield_duration : int, default=3
        Configured spawn-shield duration in transitions.
    shield_speed : float, default=2.0
        Movement speed while a shield is active, in world units per transition.
    wave_periods : tuple[int, int], default=(5, 5)
        Respawn-wave periods for Team A and Team B, in transitions.

    Returns
    -------
    EnvConfig
        A scalar configuration in the rules' mode, with resolved class facts
        and float32/int32 arrays. Objective settings the rules leave out hold
        their neutral values (neutral_objective_fields).

    Raises
    ------
    ValueError
        The rules' mode is not released yet (check_mode_released).

    Notes
    -----
    resolve_agent_profile and validate_product_env_config own roster and physical
    checks; their errors propagate. No scenario start or random key is created.
    Ordinary Core reset and later respawns use the supplied pad order.
    """
    check_mode_released(rules["task_mode"])
    config = EnvConfig(
        **{**neutral_objective_fields(EnvConfig), **rules},
        max_steps=max_steps,
        map_width=geometry.map_width,
        map_height=geometry.map_height,
        obstacles=jnp.asarray(geometry.obstacles, dtype=jnp.float32),
        agent_profile=resolve_agent_profile(
            jnp.asarray(class_ids, dtype=jnp.int32),
            jnp.asarray(team_sizes, dtype=jnp.int32),
        ),
        ordinary_movement_distance_scale=movement_scale,
        team_spawn_pad_positions=jnp.asarray(
            geometry.team_spawn_pad_positions, dtype=jnp.float32
        ),
        spawn_shield_duration_steps=shield_duration,
        spawn_shield_movement_speed=shield_speed,
        team_respawn_wave_period_step_count=jnp.asarray(wave_periods, dtype=jnp.int32),
    )
    run_config_check(validate_product_env_config, config)
    return config


def _team_deathmatch_rules(
    score_threshold: int, red_zone_depth: float
) -> dict[str, Any]:
    """Return a Team Deathmatch config's own fields for _make_config.

    score_threshold is the winning score; red_zone_depth is in map units (0.0
    keeps one point per death). Core's validators check both later.
    """
    return {
        "task_mode": TASK_MODE_TDM,
        "team_deathmatch_score_threshold": score_threshold,
        "team_deathmatch_red_zone_depth": red_zone_depth,
    }


def _capture_the_flag_rules(
    *,
    score_threshold: int,
    flag_interaction_distance: float,
    flag_capture_distance: float,
    dropped_flag_auto_return_steps: int,
) -> dict[str, Any]:
    """Return a Capture the Flag config's own fields for _make_config.

    The Team Deathmatch threshold and Red Zone depth are 0, their neutral
    values outside Team Deathmatch. The flag homes are the fixed spawn centers
    (DEFAULT_CTF_FLAG_HOME_POSITIONS). Distances are in map units and the
    countdown in ticks; Core's validators check every value later.
    """
    return {
        "task_mode": TASK_MODE_CTF,
        "team_deathmatch_score_threshold": 0,
        "team_deathmatch_red_zone_depth": 0.0,
        "capture_the_flag_score_threshold": score_threshold,
        "capture_the_flag_flag_home_positions": jnp.asarray(
            DEFAULT_CTF_FLAG_HOME_POSITIONS, dtype=jnp.float32
        ),
        "capture_the_flag_flag_interaction_distance": flag_interaction_distance,
        "capture_the_flag_flag_capture_distance": flag_capture_distance,
        "capture_the_flag_dropped_flag_auto_return_steps": (
            dropped_flag_auto_return_steps
        ),
    }


def _king_of_the_hills_rules(
    *,
    hill_centers: Sequence[tuple[float, float] | None],
    score_threshold: int,
    hill_radius: float,
    hill_points_per_step: int,
    three_hill_sweep_bonus_points_per_step: int,
    empty_hill_ownership_steps: int,
) -> dict[str, Any]:
    """Return a King of the Hills config's own fields for _make_config.

    hill_centers has one entry per hill slot, an [x, y] center or None for an
    unused slot, which gets center (0, 0) and radius 0; every used hill gets
    hill_radius. The Team Deathmatch threshold and Red Zone depth are 0, their
    neutral values outside Team Deathmatch. Core's validators check every
    value later, including the number of slots.
    """
    return {
        "task_mode": TASK_MODE_KOTH,
        "team_deathmatch_score_threshold": 0,
        "team_deathmatch_red_zone_depth": 0.0,
        "king_of_the_hills_score_threshold": score_threshold,
        "king_of_the_hills_hill_positions": jnp.asarray(
            [(0.0, 0.0) if center is None else center for center in hill_centers],
            dtype=jnp.float32,
        ),
        "king_of_the_hills_hill_radii": jnp.asarray(
            [0.0 if center is None else hill_radius for center in hill_centers],
            dtype=jnp.float32,
        ),
        "king_of_the_hills_hill_points_per_step": hill_points_per_step,
        "king_of_the_hills_three_hill_sweep_bonus_points_per_step": (
            three_hill_sweep_bonus_points_per_step
        ),
        "king_of_the_hills_empty_hill_ownership_steps": empty_hill_ownership_steps,
    }


def make_standard_team_deathmatch_config(
    *,
    map_id: int,
    team_a_roster: Sequence[AgentClassName],
    team_b_roster: Sequence[AgentClassName],
    score_threshold: int = DEFAULT_TDM_SCORE_THRESHOLD,
    max_steps: int = 300,
    red_zone_depth: float = DEFAULT_TDM_RED_ZONE_DEPTH,
) -> EnvConfig:
    """Build TDM on an installed map with the supplied roster order.

    Parameters
    ----------
    map_id : int
        Installed map ID from 0 through 51. Use list_tdm_maps to inspect choices.
    team_a_roster, team_b_roster : sequence of str
        Each team's ordered one-to-five class names: mage, warrior, hunter,
        rogue or priest. Repeated classes are separate agents. Teams may have
        different sizes. A string alone is not a roster sequence.
    score_threshold : int, default=20
        Winning score threshold, subject to Core's TDM bounds.
    max_steps : int, default=300
        Episode step limit, subject to Core's valid range.
    red_zone_depth : float, default=DEFAULT_TDM_RED_ZONE_DEPTH (5.0)
        How far each team's Red Zone reaches in from its own spawn edge, in
        map units. When an agent dies inside its own team's Red Zone, the
        enemy team gets 2 points instead of 1; it is still one kill and one
        death. 0.0 turns the rule off. Must be a Python float that Core
        accepts (at most the map width after float32 conversion).

    Returns
    -------
    EnvConfig
        Scalar configuration with exact source spawn banks. Supplied class order
        fills each team's first slots; remaining slots are inactive. Movement uses
        the product calibration, respawn waves use five transitions, and the
        configured spawn shield lasts three transitions.

    Raises
    ------
    TypeError
        A roster container or configuration scalar has an unsupported type.
    ValueError
        A map ID, roster entry/size, rule value or requested configuration fails
        its existing catalog or Core check.

    Notes
    -----
    This host factory does not balance spawn locations by itself. Use make's
    ready-environment path or balanced_spawn_configs when both banks are wanted.
    It does not run games, draw randomness or modify the installed assets.
    """
    ids = _roster_ids(team_a_roster, name="team_a_roster") + _roster_ids(
        team_b_roster, name="team_b_roster"
    )
    return _make_config(
        map_geometry(_map_info(map_id, "tdm")),
        ids,
        (len(team_a_roster), len(team_b_roster)),
        rules=_team_deathmatch_rules(score_threshold, red_zone_depth),
        max_steps=max_steps,
    )


def make_standard_capture_the_flag_config(
    *,
    map_id: int,
    team_a_roster: Sequence[AgentClassName],
    team_b_roster: Sequence[AgentClassName],
    score_threshold: int = DEFAULT_CTF_SCORE_THRESHOLD,
    max_steps: int = 300,
    flag_interaction_distance: float = DEFAULT_CTF_FLAG_INTERACTION_DISTANCE,
    flag_capture_distance: float = DEFAULT_CTF_FLAG_CAPTURE_DISTANCE,
    dropped_flag_auto_return_steps: int = DEFAULT_CTF_DROPPED_FLAG_AUTO_RETURN_STEPS,
) -> EnvConfig:
    """Build Capture the Flag on an installed map with the supplied roster order.

    Parameters
    ----------
    map_id : int
        Map ID from 0 through 51. Use list_ctf_maps to inspect choices.
    team_a_roster, team_b_roster : sequence of str
        Each team's ordered one-to-five class names, as in
        make_standard_team_deathmatch_config.
    score_threshold : int, default=3
        Captures a team needs to win (DEFAULT_CTF_SCORE_THRESHOLD), subject to
        Core's bounds.
    max_steps : int, default=300
        Episode step limit, subject to Core's valid range. Reaching it without
        a winner is a draw.
    flag_interaction_distance : float, default=0.75
        Largest distance, in map units, from an agent's center to a flag for a
        pickup or a return (DEFAULT_CTF_FLAG_INTERACTION_DISTANCE).
    flag_capture_distance : float, default=0.75
        Largest distance, in map units, from a carrier's center to its own
        flag's home for a capture (DEFAULT_CTF_FLAG_CAPTURE_DISTANCE).
    dropped_flag_auto_return_steps : int, default=30
        Ticks a dropped flag waits before it goes home by itself
        (DEFAULT_CTF_DROPPED_FLAG_AUTO_RETURN_STEPS).

    Returns
    -------
    EnvConfig
        Scalar configuration with exact source spawn banks. Each flag home is
        its team's spawn center (DEFAULT_CTF_FLAG_HOME_POSITIONS), the same on
        every map. The Team Deathmatch threshold and Red Zone depth are 0.
        Rosters, movement, waves and the spawn shield are as in
        make_standard_team_deathmatch_config.

    Raises
    ------
    TypeError
        A roster container or configuration scalar has an unsupported type.
    ValueError
        The mode is not released yet (check_mode_released), or a map ID, roster
        entry/size, rule value or requested configuration fails its existing
        catalog or Core check.

    Notes
    -----
    Like the Team Deathmatch factory, this does not balance spawn locations;
    the spawn exchange (balanced_spawn_configs) also swaps the flag homes. It
    does not run games, draw randomness or modify the installed assets.
    """
    check_mode_released(TASK_MODES["ctf"])
    ids = _roster_ids(team_a_roster, name="team_a_roster") + _roster_ids(
        team_b_roster, name="team_b_roster"
    )
    return _make_config(
        ctf_assets.map_geometry(_map_info(map_id, "ctf")),
        ids,
        (len(team_a_roster), len(team_b_roster)),
        rules=_capture_the_flag_rules(
            score_threshold=score_threshold,
            flag_interaction_distance=flag_interaction_distance,
            flag_capture_distance=flag_capture_distance,
            dropped_flag_auto_return_steps=dropped_flag_auto_return_steps,
        ),
        max_steps=max_steps,
    )


def make_standard_king_of_the_hills_config(
    *,
    map_id: int,
    team_a_roster: Sequence[AgentClassName],
    team_b_roster: Sequence[AgentClassName],
    hill_centers: Sequence[tuple[float, float] | None] = DEFAULT_KOTH_HILL_CENTERS,
    score_threshold: int | None = None,
    max_steps: int = 300,
    hill_radius: float = DEFAULT_KOTH_HILL_RADIUS,
    hill_points_per_step: int = DEFAULT_KOTH_HILL_POINTS_PER_STEP,
    three_hill_sweep_bonus_points_per_step: int = (
        DEFAULT_KOTH_THREE_HILL_SWEEP_BONUS_POINTS_PER_STEP
    ),
    empty_hill_ownership_steps: int = DEFAULT_KOTH_EMPTY_HILL_OWNERSHIP_STEPS,
) -> EnvConfig:
    """Build King of the Hills on an installed Team Deathmatch map, for tests.

    King of the Hills has no task name or maps of its own yet, so make
    refuses it; Core and the clients test the mode with this builder.

    Parameters
    ----------
    map_id : int
        Map ID from 0 through 51 in the Team Deathmatch listing
        (list_tdm_maps). Its obstacles and spawn banks are used unchanged.
    team_a_roster, team_b_roster : sequence of str
        Each team's ordered one-to-five class names, as in
        make_standard_team_deathmatch_config.
    hill_centers : sequence of (float, float) or None, optional
        One entry per hill slot, three in all, each an [x, y] center in map
        units or None for an unused slot. Slot 0 holds the hill left of the
        midline, slot 1 the hill exactly on it and slot 2 the hill right of
        it. The default, DEFAULT_KOTH_HILL_CENTERS, is (5, 5), (10, 5) and
        (15, 5). For example, (None, (10.0, 5.0), None) is one midline hill.
    score_threshold : int or None, default=None
        Points a team needs to win. None gives 100 with three hills
        (DEFAULT_KOTH_SCORE_THRESHOLD) and 50 with fewer
        (DEFAULT_ONE_HILL_KOTH_SCORE_THRESHOLD).
    max_steps : int, default=300
        Episode step limit, subject to Core's valid range. Reaching it without
        a winner is a draw.
    hill_radius : float, default=1.25
        Every used hill's radius in map units (DEFAULT_KOTH_HILL_RADIUS).
    hill_points_per_step : int, default=1
        Points per tick for each owned hill with no enemy on it
        (DEFAULT_KOTH_HILL_POINTS_PER_STEP).
    three_hill_sweep_bonus_points_per_step : int, default=3
        Extra points per tick while one team owns all three hills that way
        (DEFAULT_KOTH_THREE_HILL_SWEEP_BONUS_POINTS_PER_STEP).
    empty_hill_ownership_steps : int, default=0
        Empty ticks in a row a hill stays its owner's before it turns neutral
        (DEFAULT_KOTH_EMPTY_HILL_OWNERSHIP_STEPS).

    Returns
    -------
    EnvConfig
        Scalar configuration with task_mode 2 and exact source spawn banks.
        Unused hill slots are all zero. The Team Deathmatch threshold, the Red
        Zone depth and every Capture the Flag setting are 0. Rosters,
        movement, waves and the spawn shield are as in
        make_standard_team_deathmatch_config.

    Raises
    ------
    TypeError
        A roster container or configuration scalar has an unsupported type.
    ValueError
        The mode is not released yet (check_mode_released), or a map ID, roster
        entry/size or rule value fails its catalog or Core check, for example a
        hill in the wrong slot or over a spawn pad.

    Notes
    -----
    Hills stay where they are when the spawn banks are exchanged; which hill
    is nearest a team follows from its pads. Like the other factories, this
    does not balance spawn locations, run games, draw randomness or modify
    the installed assets.
    """
    check_mode_released(TASK_MODE_KOTH)
    ids = _roster_ids(team_a_roster, name="team_a_roster") + _roster_ids(
        team_b_roster, name="team_b_roster"
    )
    if score_threshold is None:
        three_hills = all(center is not None for center in hill_centers)
        score_threshold = (
            DEFAULT_KOTH_SCORE_THRESHOLD
            if three_hills
            else DEFAULT_ONE_HILL_KOTH_SCORE_THRESHOLD
        )
    return _make_config(
        map_geometry(_map_info(map_id, "tdm")),
        ids,
        (len(team_a_roster), len(team_b_roster)),
        rules=_king_of_the_hills_rules(
            hill_centers=hill_centers,
            score_threshold=score_threshold,
            hill_radius=hill_radius,
            hill_points_per_step=hill_points_per_step,
            three_hill_sweep_bonus_points_per_step=three_hill_sweep_bonus_points_per_step,
            empty_hill_ownership_steps=empty_hill_ownership_steps,
        ),
        max_steps=max_steps,
    )


def make_standard_config(
    task: TaskName,
    *,
    map_id: int,
    team_a_roster: Sequence[AgentClassName],
    team_b_roster: Sequence[AgentClassName],
    score_threshold: int | None = None,
    max_steps: int = 300,
    red_zone_depth: float | None = None,
) -> EnvConfig:
    """Build one task's standard game on an installed map.

    Parameters
    ----------
    task : TaskName
        ``"tdm"`` or ``"ctf"``; picks the task's own factory.
    map_id : int
        Map ID from 0 through 51 in the task's listing (maps_for_task).
    team_a_roster, team_b_roster : sequence of str
        Each team's ordered one-to-five class names.
    score_threshold : int | None, default=None
        Score a team needs to win: TDM points or CTF captures. None uses the
        task's default (DEFAULT_SCORE_THRESHOLDS: 20 or 3).
    max_steps : int, default=300
        Episode step limit; reaching it without a winner is a draw.
    red_zone_depth : float | None, default=None
        TDM's Red Zone depth in map units; None uses 5.0. CTF has no Red Zone,
        so it accepts only None or exactly 0.0 (a Python float, not -0.0).

    Returns
    -------
    EnvConfig
        The config make_standard_team_deathmatch_config or
        make_standard_capture_the_flag_config builds, with each task's other
        settings at their defaults.

    Raises
    ------
    ValueError
        task is not a task name or its mode is not released yet, a CTF
        red_zone_depth is not exactly 0.0, or the factory refuses a map, roster or
        rule.
    TypeError
        The factory refuses an argument's type.

    Notes
    -----
    The one dispatcher from a task name to its factory, shared by make and
    evaluation. Host-only.
    """
    check_task_name(task)
    threshold = (
        DEFAULT_SCORE_THRESHOLDS[task] if score_threshold is None else score_threshold
    )
    if task == "ctf":
        if red_zone_depth is not None and (
            type(red_zone_depth) is not float
            or red_zone_depth != 0.0
            or math.copysign(1.0, red_zone_depth) < 0
        ):
            raise ValueError(
                "red_zone_depth is a Team Deathmatch rule; ctf takes only 0.0"
            )
        return make_standard_capture_the_flag_config(
            map_id=map_id,
            team_a_roster=team_a_roster,
            team_b_roster=team_b_roster,
            score_threshold=threshold,
            max_steps=max_steps,
        )
    return make_standard_team_deathmatch_config(
        map_id=map_id,
        team_a_roster=team_a_roster,
        team_b_roster=team_b_roster,
        score_threshold=threshold,
        max_steps=max_steps,
        red_zone_depth=(
            DEFAULT_TDM_RED_ZONE_DEPTH if red_zone_depth is None else red_zone_depth
        ),
    )


def make_canonical_team_deathmatch_evaluation_config(
    *, map_id: int, red_zone_depth: float = DEFAULT_TDM_RED_ZONE_DEPTH
) -> EnvConfig:
    """Build the fixed mirrored 5v5 setup on an installed test map.

    Parameters
    ----------
    map_id : int
        One of the held-out test map IDs 47 through 51.
    red_zone_depth : float, default=DEFAULT_TDM_RED_ZONE_DEPTH (5.0)
        Red Zone depth in map units; 0.0 keeps one point per death. Official
        canonical releases keep the rules recorded in their snapshots; this
        factory does not change them.

    Returns
    -------
    EnvConfig
        Scalar TDM configuration with mage, warrior, hunter, rogue and priest
        in each team's supplied canonical order, score threshold 20, the
        given Red Zone depth and a 300-transition limit. Uses the source map's
        complete ordered banks.

    Raises
    ------
    ValueError
        map_id is not a plain Python int identifying an allowed test map, or
        existing configuration validation rejects the setup.

    Notes
    -----
    canonical_tournament_rosters owns the shared roster definition. This factory
    does not create a paired schedule, exchange banks or qualify an official run.
    """
    _map_info(map_id, "tdm")
    if map_id not in CANONICAL_TDM_EVALUATION_MAP_IDS:
        raise ValueError(
            "canonical evaluation map_id must be one of "
            f"{CANONICAL_TDM_EVALUATION_MAP_IDS}"
        )
    team_a, team_b = canonical_tournament_rosters()
    return make_standard_team_deathmatch_config(
        map_id=map_id,
        team_a_roster=team_a,
        team_b_roster=team_b,
        red_zone_depth=red_zone_depth,
    )


def _initial_state_digest(state: EnvState, task_mode: int) -> str:
    """Hash all authored state leaves with their dtype, shape and values.

    state is a concrete scalar EnvState and task_mode its config's mode. A Team
    Deathmatch start hashes the dev-resolved-initial-state@1 payload over the
    fields that existed before Capture the Flag and King of the Hills, which
    are always neutral there, so the installed scenarios keep their recorded
    digests. Any other mode's start hashes the @2 payload over every field, so
    an edited flag or hill fails the check. Read the arrays on the host and
    return a SHA-256 hex digest. This may synchronize device work and belongs
    at the loading boundary, not inside a compiled rollout.
    """
    objective_fields = (
        neutral_objective_fields(EnvState) if task_mode == TASK_MODE_TDM else {}
    )
    version = 1 if task_mode == TASK_MODE_TDM else 2
    payload: dict[str, object] = {"schema": f"dev-resolved-initial-state@{version}"}
    for field_name, value in zip(state._fields, state, strict=True):
        if field_name in objective_fields:
            continue
        host = np.asarray(value)
        payload[field_name] = {
            "dtype": str(host.dtype),
            "shape": list(host.shape),
            "values": host.tolist(),
        }
    return canonical_digest_sha256(payload)


def load_tdm_scenario(scenario_id: int) -> TDMScenario:
    """Load and validate one exact packaged scenario start.

    Parameters
    ----------
    scenario_id : int
        Plain Python integer from 1 through 8. Booleans are not accepted.

    Returns
    -------
    TDMScenario
        Matching catalog entry, resolved configuration, authored initial state
        and notes. Authored positions, health, scores and starting step are
        retained. The configuration plays at the scenario's recorded Red Zone
        depth (5.0 for every installed scenario).

    Raises
    ------
    ValueError
        The ID is invalid, configuration/state/horizon disagrees with the package
        identity, or existing scenario validation rejects the authored start.
    TypeError
        A packaged configuration fails Core's type requirements.

    Notes
    -----
    This host operation reads installed package resources and checks their byte
    and semantic identities. File-reading and schema-validation errors propagate.
    It does not open mutable DevClient saves, advance a game or resample a start.
    Prepare the result before entering jit; use the public reset scenario argument
    or Core's scenario initializer to obtain matching decision inputs.
    """
    if type(scenario_id) is not int or not 1 <= scenario_id <= 8:
        raise ValueError("scenario_id must be an approved integer from 1 through 8")
    info = list_tdm_scenarios()[scenario_id - 1]
    content = scenario_content(info)
    return _load_tdm_scenario(info, content)


def _load_tdm_scenario(info: TDMScenarioInfo, content: ScenarioContent) -> TDMScenario:
    """Resolve one scenario whose installed bytes were already verified.

    info is its current catalog entry; content comes from scenario_content(info).
    This shared host path performs the public loader's exact configuration,
    state and horizon checks without reading those bytes again: it rebuilds
    the config at the record's Red Zone depth and requires the resolved config
    V2 digest to equal the recorded one. Return the validated TDMScenario.
    Validation errors propagate; no episode is advanced.
    Internal setup callers own the byte verification and must keep this pair.
    """
    resolved = content.configuration
    geometry = MapGeometry(
        map_width=resolved.map_width,
        map_height=resolved.map_height,
        obstacles=tuple(
            (
                float(row.obstacle_type_id),
                row.x,
                row.y,
                row.radius,
                row.width,
                row.height,
                row.theta,
                float(row.is_active),
            )
            for row in resolved.obstacle_slots
        ),
        team_spawn_pad_positions=resolved.team_spawn_pad_positions,
    )
    config = _make_config(
        geometry,
        info.class_ids,
        info.team_sizes,
        rules=_team_deathmatch_rules(
            resolved.team_deathmatch_score_threshold,
            resolved.team_deathmatch_red_zone_depth,
        ),
        max_steps=resolved.maximum_episode_steps,
        movement_scale=resolved.ordinary_movement_distance_scale,
        shield_duration=resolved.spawn_shield_duration_steps,
        shield_speed=resolved.spawn_shield_movement_speed,
        wave_periods=cast(tuple[int, int], resolved.team_respawn_wave_period_steps),
    )
    if (
        build_resolved_env_config_v2(config) != resolved
        or resolved.canonical_digest_sha256 != info.resolved_configuration_digest
    ):
        raise ValueError(
            "packaged scenario configuration disagrees with live mechanics"
        )
    snapshot = content.initial_snapshot.model_dump()
    snapshot.pop("schema_id")
    snapshot.pop("schema_version")
    snapshot["step_count"] = content.step_count
    float_fields = {"agent_positions", "current_health"}
    bool_fields = {"alive_mask", "has_previous_timestep_joint_action"}
    # Authored Team Deathmatch snapshots predate the objective fields, which
    # start neutral.
    state_values: dict[str, Array] = neutral_objective_fields(EnvState)
    for field_name in EnvState._fields:
        if field_name in state_values:
            continue
        dtype = (
            jnp.float32
            if field_name in float_fields
            else jnp.bool_
            if field_name in bool_fields
            else jnp.int32
        )
        state_values[field_name] = jnp.asarray(snapshot[field_name], dtype=dtype)
    state = EnvState(**state_values)
    validate_scenario_initial_state(config, state)
    if _initial_state_digest(state, config.task_mode) != (
        info.resolved_initial_state_digest
    ):
        raise ValueError("packaged scenario initial-state digest mismatch")
    if config.max_steps - int(state.step_count) != info.horizon:
        raise ValueError("packaged scenario horizon disagrees with its manifest")
    return TDMScenario(
        info=info, config=config, initial_state=state, notes=content.notes
    )


__all__ = [
    "CANONICAL_TDM_EVALUATION_MAP_IDS",
    "AgentClassName",
    "TDMAssetSource",
    "TDMMapInfo",
    "TDMScenario",
    "TDMScenarioInfo",
    "balanced_spawn_configs",
    "canonical_tournament_rosters",
    "list_tdm_maps",
    "list_tdm_scenarios",
    "load_tdm_scenario",
    "make_canonical_team_deathmatch_evaluation_config",
    "make_standard_team_deathmatch_config",
]
