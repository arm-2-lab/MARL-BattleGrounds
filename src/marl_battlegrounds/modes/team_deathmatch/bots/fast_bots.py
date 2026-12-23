"""Provide four fast corner-graph Team Deathmatch scripted bots.

``tdm-alpha-v2``, ``tdm-beta-v2``, ``tdm-gamma-v2`` and ``tdm-delta`` reuse the
exact class combat, spacing, Trap-hold, Trap-order and Rogue-pursuit rules of
``tdm-alpha``, ``tdm-beta`` and ``tdm-gamma`` while replacing local steering
with the precomputed corner visibility graph and eight-direction movement
stepper in ``marl_battlegrounds.policies.fast_navigation``. ``tdm-delta`` adds
Mage "Burst on a Go": a Mage activates Burst on the tick after it and at least
one visible teammate both landed a Basic attack on the same living, non-Trapped
enemy.

Use these four controllers for new Team Deathmatch experiments: they find their
way around obstacles better than ``tdm-alpha``, ``tdm-beta`` and ``tdm-gamma``,
which are deprecated and stay unchanged only to reproduce earlier experiments
and the packaged scenarios. ``policy(name)`` loads shared tables for all 52
installed Team Deathmatch maps from a content-hashed disk cache;
``make_fast_tdm_policy`` builds a ``Policy`` for custom ``EnvConfig`` maps
while preserving exact controller identity.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp
from jax import Array

from marl_battlegrounds.core.types import (
    MAX_AGENTS_PER_TEAM,
    ActionMask,
    EnvConfig,
    Observation,
)
from marl_battlegrounds.modes.team_deathmatch.bots.alpha import (
    _tdm_alpha_policy,  # pyright: ignore[reportPrivateUsage]
    reactive_tdm_alpha_controller_descriptor,
)
from marl_battlegrounds.modes.team_deathmatch.bots.beta import (
    _tdm_beta_policy,  # pyright: ignore[reportPrivateUsage]
    reactive_tdm_beta_controller_descriptor,
)
from marl_battlegrounds.modes.team_deathmatch.bots.gamma import (
    _tdm_gamma_policy,  # pyright: ignore[reportPrivateUsage]
    reactive_tdm_gamma_controller_descriptor,
)
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.fast_navigation import (
    CANDIDATES_PER_CELL,
    FastNavigationTables,
    choose_fast_move,
    load_fast_navigation_tables,
)
from marl_battlegrounds.policies.shared_obs import SharedObsSensorSourceBankV2

if TYPE_CHECKING:
    from marl_battlegrounds.evaluation.policy_execution import Policy

FAST_TDM_BOT_NAMES = (
    "tdm-alpha-v2",
    "tdm-beta-v2",
    "tdm-gamma-v2",
    "tdm-delta",
)
"""Registered names of the four corner-graph Team Deathmatch bots."""

_FAST_NAVIGATION_RULE = {
    "graph": (
        "corner visibility graph over static obstacles with float16 all-pairs "
        "walk lengths and a 0.25-unit Pareto candidate grid"
    ),
    "lookup": "content-keyed match on observed map_obstacle_features; no map ID",
    "candidates_per_cell": CANDIDATES_PER_CELL,
    "approach": (
        "direct line check, else continuous-origin verified corner-graph "
        "route with one-segment string-pulling, forward-only observed-teammate "
        "screening (dot >= 0.65), and sight-preserving eight-direction stepping"
    ),
    "retreat": (
        "distance-increasing move, else obstacle-tangent slide toward the "
        "center-most valid graph node, else Stay in a dead corner"
    ),
    "fallback": (
        "direct eight-direction swept-segment stepper when map obstacles are "
        "absent from the loaded navigation tables"
    ),
}

_ROGUE_BODY_BYPASS_RULE = (
    "eight-direction segment-to-disc screening against observed living "
    "non-prey bodies (including sideways steps with dot >= -0.05) when "
    "pursuing a Rogue prey target"
)


def _navigation_rule(*, include_rogue_bypass: bool) -> dict[str, object]:
    """Return a fresh navigation rule summary for one fast TDM descriptor."""
    rule: dict[str, object] = dict(_FAST_NAVIGATION_RULE)
    if include_rogue_bypass:
        rule["body_bypass"] = _ROGUE_BODY_BYPASS_RULE
    return rule


def fast_tdm_alpha_controller_descriptor() -> dict[str, object]:
    """Return fresh versioned rule data describing ``tdm-alpha-v2``.

    Returns
    -------
    dict[str, object]
        Policy identity, version, navigation rule summary and inherited ALPHA
        combat rules. Nested containers are freshly constructed per call.

    Notes
    -----
    Recording code hashes this descriptor as ``controller_identity``. It is
    descriptive metadata, not a configurable controller.
    """
    return {
        "policy_id": "fast-team-deathmatch-alpha-controller",
        "version": 1,
        "information": (
            "same-epoch SharedObs, observed map_obstacle_features and "
            "recipient exact masks"
        ),
        "execution": "deterministic; actor key ignored; no memory",
        "inherited_controller": reactive_tdm_alpha_controller_descriptor(),
        "combat_and_spacing": "identical to tdm-alpha",
        "navigation": _navigation_rule(include_rogue_bypass=False),
    }


def fast_tdm_beta_controller_descriptor() -> dict[str, object]:
    """Return fresh versioned rule data describing ``tdm-beta-v2``.

    Returns
    -------
    dict[str, object]
        Policy identity, version, navigation rule summary and inherited BETA
        combat rules. Nested containers are freshly constructed per call.

    Notes
    -----
    Recording code hashes this descriptor as ``controller_identity``. It is
    descriptive metadata, not a configurable controller.
    """
    return {
        "policy_id": "fast-team-deathmatch-beta-controller",
        "version": 1,
        "information": (
            "same-epoch SharedObs, observed map_obstacle_features and "
            "recipient exact masks"
        ),
        "execution": "deterministic; actor key ignored; no memory",
        "inherited_controller": reactive_tdm_beta_controller_descriptor(),
        "combat_and_spacing": "identical to tdm-beta",
        "navigation": _navigation_rule(include_rogue_bypass=True),
    }


def fast_tdm_gamma_controller_descriptor() -> dict[str, object]:
    """Return fresh versioned rule data describing ``tdm-gamma-v2``.

    Returns
    -------
    dict[str, object]
        Policy identity, version, navigation rule summary and inherited GAMMA
        combat, Trap-hold, Trap-order and spawn-search rules. Nested containers
        are freshly constructed per call.

    Notes
    -----
    Recording code hashes this descriptor as ``controller_identity``. It is
    descriptive metadata, not a configurable controller.
    """
    return {
        "policy_id": "fast-team-deathmatch-gamma-controller",
        "version": 1,
        "information": (
            "same-epoch SharedObs, own status, map size, observed "
            "map_obstacle_features, opposing spawn pads, own spawn shield and "
            "recipient exact masks"
        ),
        "execution": "deterministic; actor key ignored; no memory",
        "inherited_controller": reactive_tdm_gamma_controller_descriptor(),
        "combat_and_spacing": "identical to tdm-gamma",
        "navigation": _navigation_rule(include_rogue_bypass=True),
    }


def fast_tdm_delta_controller_descriptor() -> dict[str, object]:
    """Return fresh versioned rule data describing ``tdm-delta``.

    Returns
    -------
    dict[str, object]
        Policy identity, version, navigation rule summary, Mage "Burst on a Go"
        rule and inherited GAMMA rules. Nested containers are freshly
        constructed per call.

    Notes
    -----
    Recording code hashes this descriptor as ``controller_identity``. It is
    descriptive metadata, not a configurable controller.
    """
    return {
        "policy_id": "fast-team-deathmatch-delta-controller",
        "version": 1,
        "information": (
            "same-epoch SharedObs, own status, map size, observed "
            "map_obstacle_features, opposing spawn pads, own spawn shield, "
            "permitted previous_timestep_actions and recipient exact masks"
        ),
        "execution": "deterministic; actor key ignored; no memory",
        "inherited_controller": reactive_tdm_gamma_controller_descriptor(),
        "combat_and_spacing": (
            "identical to tdm-gamma except Mage Burst is triggered by "
            "co-Basic focus fire on the previous tick"
        ),
        "mage_burst_on_a_go": {
            "rule": (
                "activate legal Mage Burst on tick t+1 when on tick t this "
                "Mage and at least one other visible teammate both performed "
                "an accepted Basic attack on the same enemy row k, and enemy "
                "k is still alive, visible and eligible for damage under the "
                "GAMMA Trap-hold rule (<= 1 Trap tick)"
            ),
            "replaces": "GAMMA's unconditional Mage Burst on any legal Basic target",
            "reset_tick": "never triggers when no previous transition exists",
        },
        "navigation": _navigation_rule(include_rogue_bypass=True),
    }


def _delta_mage_burst(
    observation: Observation,
    joint: Array,
    damage_living: Array,
    basic_pool: Array,
) -> Array:
    """Decide whether a DELTA Mage casts Burst from previous-tick co-Basic fire.

    Parameters
    ----------
    observation : Observation
        One actor's current permitted observation containing visibility-masked
        ``previous_timestep_actions``.
    joint : Array
        Boolean ``(11, 2)`` target/Ultimate legality mask for this actor.
    damage_living : Array
        Boolean ``(5,)`` mask of visible living enemies with at most
        ``TRAP_DAMAGE_MAX_TICKS`` Trap ticks remaining.
    basic_pool : Array
        Boolean ``(5,)`` mask of currently shootable damage-eligible enemies
        (unused because DELTA triggers on previous-tick co-Basic focus fire).

    Returns
    -------
    Array
        Scalar Boolean ``True`` when Mage Burst is legal (``joint[0, 1]``) and
        at least one enemy in ``damage_living`` was Basic-attacked on the
        previous tick by both this Mage and at least one other visible ally.
    """
    del basic_pool
    prev = observation.previous_timestep_actions
    ally_basic_enemy = (
        prev.ally_previous_timestep_select_target_actions_one_hot[:, 6:11] > 0.5
    ) & (prev.ally_previous_timestep_use_ultimate_actions_one_hot[:, 0:1] > 0.5)
    self_row = observation.self_ally_index
    self_basic = ally_basic_enemy[self_row]
    other_ally = jnp.arange(MAX_AGENTS_PER_TEAM) != self_row
    other_ally_basic = jnp.any(ally_basic_enemy & other_ally[:, None], axis=0)
    co_basicked = self_basic & other_ally_basic
    return joint[0, 1] & jnp.any(co_basicked & damage_living)


def fast_tdm_alpha_policy(
    tables: FastNavigationTables,
    recipient_observation: Observation,
    recipient_action_mask: ActionMask,
    actor_key: Array,
    source_bank: SharedObsSensorSourceBankV2,
    recipient_source_availability: Array,
) -> ActorAction:
    """Choose one ``tdm-alpha-v2`` action using precomputed corner-graph tables.

    Parameters
    ----------
    tables : FastNavigationTables
        Dynamic PyTree of precomputed corner-graph tables passed through
        ``Policy.variables``.
    recipient_observation : Observation
        One actor's current permitted observation.
    recipient_action_mask : ActionMask
        Exact action mask for the same actor and decision.
    actor_key : Array
        JAX random key accepted for the common policy interface. Ignored.
    source_bank : SharedObsSensorSourceBankV2
        Own-team five-source sensor bank cleared for this recipient.
    recipient_source_availability : Array
        Boolean ``(5,)`` permission mask in the bank's source order.

    Returns
    -------
    ActorAction
        Scalar int32 movement, target and Ultimate choices. Combat, spacing and
        Priest logic match ``reactive_tdm_alpha_policy``; movement uses
        ``choose_fast_move``.
    """
    return _tdm_alpha_policy(
        recipient_observation,
        recipient_action_mask,
        actor_key,
        source_bank,
        recipient_source_availability,
        move_fn=partial(choose_fast_move, tables),
    )


def fast_tdm_beta_policy(
    tables: FastNavigationTables,
    recipient_observation: Observation,
    recipient_action_mask: ActionMask,
    actor_key: Array,
    source_bank: SharedObsSensorSourceBankV2,
    recipient_source_availability: Array,
) -> ActorAction:
    """Choose one ``tdm-beta-v2`` action using precomputed corner-graph tables.

    Parameters
    ----------
    tables : FastNavigationTables
        Dynamic PyTree of precomputed corner-graph tables passed through
        ``Policy.variables``.
    recipient_observation : Observation
        One actor's current permitted observation.
    recipient_action_mask : ActionMask
        Exact action mask for the same actor and decision.
    actor_key : Array
        JAX random key accepted for the common policy interface. Ignored.
    source_bank : SharedObsSensorSourceBankV2
        Own-team five-source sensor bank cleared for this recipient.
    recipient_source_availability : Array
        Boolean ``(5,)`` permission mask in the bank's source order.

    Returns
    -------
    ActorAction
        Scalar int32 movement, target and Ultimate choices. Combat and Rogue
        prey priority match ``reactive_tdm_beta_policy``; movement uses one
        fused ``choose_fast_move`` pass per actor.
    """
    return _tdm_beta_policy(
        recipient_observation,
        recipient_action_mask,
        actor_key,
        source_bank,
        recipient_source_availability,
        unified_move_fn=partial(choose_fast_move, tables),
    )


def fast_tdm_gamma_policy(
    tables: FastNavigationTables,
    recipient_observation: Observation,
    recipient_action_mask: ActionMask,
    actor_key: Array,
    source_bank: SharedObsSensorSourceBankV2,
    recipient_source_availability: Array,
) -> ActorAction:
    """Choose one ``tdm-gamma-v2`` action using precomputed corner-graph tables.

    Parameters
    ----------
    tables : FastNavigationTables
        Dynamic PyTree of precomputed corner-graph tables passed through
        ``Policy.variables``.
    recipient_observation : Observation
        One actor's current permitted observation.
    recipient_action_mask : ActionMask
        Exact action mask for the same actor and decision.
    actor_key : Array
        JAX random key accepted for the common policy interface. Ignored.
    source_bank : SharedObsSensorSourceBankV2
        Own-team five-source sensor bank cleared for this recipient.
    recipient_source_availability : Array
        Boolean ``(5,)`` permission mask in the bank's source order.

    Returns
    -------
    ActorAction
        Scalar int32 movement, target and Ultimate choices. Combat, Trap hold,
        Hunter Trap order and opposing-spawn search match
        ``reactive_tdm_gamma_policy``; movement uses one fused
        ``choose_fast_move`` pass per actor.
    """
    return _tdm_gamma_policy(
        recipient_observation,
        recipient_action_mask,
        actor_key,
        source_bank,
        recipient_source_availability,
        unified_move_fn=partial(choose_fast_move, tables),
    )


def fast_tdm_delta_policy(
    tables: FastNavigationTables,
    recipient_observation: Observation,
    recipient_action_mask: ActionMask,
    actor_key: Array,
    source_bank: SharedObsSensorSourceBankV2,
    recipient_source_availability: Array,
) -> ActorAction:
    """Choose one ``tdm-delta`` action using corner-graph routing and Burst on a Go.

    Parameters
    ----------
    tables : FastNavigationTables
        Dynamic PyTree of precomputed corner-graph tables passed through
        ``Policy.variables``.
    recipient_observation : Observation
        One actor's current permitted observation.
    recipient_action_mask : ActionMask
        Exact action mask for the same actor and decision.
    actor_key : Array
        JAX random key accepted for the common policy interface. Ignored.
    source_bank : SharedObsSensorSourceBankV2
        Own-team five-source sensor bank cleared for this recipient.
    recipient_source_availability : Array
        Boolean ``(5,)`` permission mask in the bank's source order.

    Returns
    -------
    ActorAction
        Scalar int32 movement, target and Ultimate choices. Inherits all
        ``tdm-gamma-v2`` rules and replaces GAMMA's Mage Burst rule with
        ``_delta_mage_burst``.
    """
    return _tdm_gamma_policy(
        recipient_observation,
        recipient_action_mask,
        actor_key,
        source_bank,
        recipient_source_availability,
        unified_move_fn=partial(choose_fast_move, tables),
        mage_ultimate_fn=_delta_mage_burst,
    )


def make_fast_tdm_policy(
    name: str,
    configs: Sequence[EnvConfig],
    *,
    cache_dir: Path | None = None,
) -> Policy:
    """Build a fast TDM ``Policy`` carrying navigation tables for custom maps.

    Parameters
    ----------
    name : str
        One of ``"tdm-alpha-v2"``, ``"tdm-beta-v2"``, ``"tdm-gamma-v2"`` or
        ``"tdm-delta"``.
    configs : Sequence[EnvConfig]
        Non-empty sequence of map configurations whose static obstacle layouts
        are indexed into the policy's ``FastNavigationTables`` variables.
    cache_dir : pathlib.Path or None, default=None
        Optional disk cache directory forwarded to
        ``load_fast_navigation_tables``.

    Returns
    -------
    Policy
        Stateless JAX ``Policy`` whose ``apply`` is the exact registered
        built-in callable for ``name`` (preserving ``controller_identity`` and
        sampling evidence) and whose ``variables`` hold the compiled tables.

    Raises
    ------
    ValueError
        ``name`` is not one of ``FAST_TDM_BOT_NAMES`` or ``configs`` is empty.

    Notes
    -----
    Host-only setup helper. For the 52 installed Team Deathmatch maps, calling
    ``policy(name)`` already loads the shared cached tables automatically.
    """
    from marl_battlegrounds.evaluation.policy_execution import (
        Policy,
        builtin_controller_apply,
    )

    if name not in FAST_TDM_BOT_NAMES:
        raise ValueError(
            f"unknown fast TDM bot {name!r}; choose {', '.join(FAST_TDM_BOT_NAMES)}"
        )
    tables = load_fast_navigation_tables(configs, cache_dir=cache_dir)
    return Policy(name=name, apply=builtin_controller_apply(name), variables=tables)
