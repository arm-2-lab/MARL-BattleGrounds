"""Run ALPHA with specialized Rogue pursuit and observed-body bypass choices.

Deprecated for new work: do not choose ``"tdm-beta"`` for new experiments. Use
``"tdm-beta-v2"`` instead (or one of ``"tdm-alpha-v2"``, ``"tdm-gamma-v2"`` and
``"tdm-delta"`` in ``fast_bots.py``), which find their way around obstacles
better. ``"tdm-beta"`` remains unchanged only to reproduce earlier experiments
and the packaged scenarios whose verified winning lines play against it.

BETA's Rogues pursue a visible living Priest first, otherwise a Mage, otherwise
a Hunter. The movement helper checks observed stationary bodies and wall ends.
Combat chooses legal enemies within Basic radius independently of that pursuit.
Other classes retain ALPHA behavior. These are diagnostic controller rules,
not trained behavior or a general path-planning guarantee.
"""

from typing import Protocol

import jax.numpy as jnp
from jax import Array

from marl_battlegrounds.core.types import (
    AGENT_FEATURE_BASIC_INTERACTION_RADIUS,
    AGENT_FEATURE_CLASS_ID,
    HUNTER_CLASS_ID,
    MAGE_CLASS_ID,
    MAX_AGENTS_PER_TEAM,
    PRIEST_CLASS_ID,
    ROGUE_CLASS_ID,
    ActionMask,
    Observation,
)
from marl_battlegrounds.modes.team_deathmatch.bots.alpha import (
    _alpha_intent_and_combat,  # pyright: ignore[reportPrivateUsage]
    reactive_tdm_alpha_controller_descriptor,
)
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.reactive_common import (
    BYPASS_MINIMUM_CONTACT_ANGLE_DEGREES,
    MINIMUM_MOVEMENT_FRACTION,
    _body_aware_move,  # pyright: ignore[reportPrivateUsage]
    centers,
    lowest_health_row,
    refine_movement,
)
from marl_battlegrounds.policies.shared_obs import SharedObsSensorSourceBankV2


def reactive_tdm_beta_controller_descriptor() -> dict[str, object]:
    """Return fresh versioned rule data describing BETA and its inherited rules.

    Returns
    -------
    dict[str, object]
        BETA's identity, version, Rogue rules and movement assumptions, together
        with a fresh ALPHA descriptor for inherited behavior.

    Notes
    -----
    The data identifies controller behavior in recordings. Returning it does not
    change policy settings, download models or qualify an official entrant.
    """
    return {
        "policy_id": "scenario-5-pressure-controller",
        "version": 5,
        "information": "same-epoch SharedObs and recipient exact masks",
        "execution": "deterministic; actor key ignored",
        "inherited_controller": reactive_tdm_alpha_controller_descriptor(),
        "classes": "non-Rogues delegate unchanged to Reactive TDM",
        "candidates": "observed active living positive-health enemies",
        "pursuit": (
            "observed living enemy Priest first, else Mage, else Hunter; "
            "lowest current HP within class then global slot; recompute every decision"
        ),
        "combat": (
            "within Basic radius: lowest-HP legal Ultimate enemy else lowest-HP "
            "legal Basic enemy else no-combat; independent of pursuit"
        ),
        "ties": (
            "health then global slot; active preferred wall moves: phase alignment, "
            "endpoint distance, movement action ID; otherwise endpoint distance "
            "then movement action ID"
        ),
        "movement": {
            "projection": "existing static obstacle/bounds geometry; no body pairs",
            "minimum_stride_fraction_inclusive": MINIMUM_MOVEMENT_FRACTION,
            "blockers": "observed living allies/enemies excluding self and prey",
            "contact": "clear segment or glancing first contact at physical radius sum",
            "minimum_contact_angle_degrees": BYPASS_MINIMUM_CONTACT_ANGLE_DEGREES,
            "overlap_escape": (
                "existing geometry tolerance counts as contact; deeper overlap "
                "must never deepen and must finish farther away"
            ),
            "selection": (
                "outside wall steering: closest admissible moving endpoint to prey; "
                "active wall steering: useful phase progress preserving end "
                "clearance, ranked by alignment then prey distance then action ID; "
                "with a fitting end but no preferred move, restore all original "
                "body-admissible moves ranked by prey distance, including during "
                "corner crossing; no escape when neither end fits; no preference "
                "for contact-free detours; detours may retreat; screening unchanged"
            ),
            "wall_steering": (
                "nearby vertical-wall and projected-candidate strips; exclude "
                "same-physical-end goals and far-face-cleared groups before nearest "
                "anchor selection; group only directly overlapping body-expanded "
                "vertical walls, not transitive closure; exit East for prey at or "
                "beyond expanded East face within geometry tolerance, else West; "
                "prefer fitting SOUTH, else NORTH, avoiding occupied boundary-width "
                "passages unless an admissible South corner move exists; if both "
                "occupied retain boundary-fitting preference; turn horizontally "
                "on clearance or admissible phase progress; release beyond far face"
            ),
            "assumption": "other observed bodies stationary; no action prediction",
            "search": "eight directions only; no lookahead or route memory",
        },
        "fallbacks": (
            "no Priest, Mage or Hunter: unchanged Reactive TDM Rogue movement toward "
            "nearest enemy or map center, without body screening; "
            "no useful safe move: Stay; "
            "dead/inactive: no-op"
        ),
        "action_priority": "Ultimate replaces Basic; exact masks override preferences",
    }


class _UnifiedMoveSelector(Protocol):
    """Callable matching ``choose_fast_move`` with optional custom body screening."""

    def __call__(
        self,
        observation: Observation,
        action_mask: ActionMask,
        direction: Array,
        /,
        *,
        approach: bool | Array = ...,
        body_features: Array | None = ...,
        body_mask: Array | None = ...,
        use_custom_bodies: bool | Array = ...,
    ) -> Array:
        """Choose one movement action ID in a single routing pass."""
        ...


def _tdm_beta_policy(
    recipient_observation: Observation,
    recipient_action_mask: ActionMask,
    actor_key: Array,
    source_bank: SharedObsSensorSourceBankV2,
    recipient_source_availability: Array,
    *,
    unified_move_fn: _UnifiedMoveSelector | None = None,
) -> ActorAction:
    """Run BETA rules with either legacy two-pass or unified corner-graph movement."""
    del actor_key
    decision = _alpha_intent_and_combat(
        recipient_observation,
        recipient_action_mask,
        source_bank,
        recipient_source_availability,
    )
    own = recipient_observation.self_features
    enemies = decision.enemies
    enemy_living = decision.enemy_living
    priests = enemy_living & (enemies[:, AGENT_FEATURE_CLASS_ID] == PRIEST_CLASS_ID)
    mages = enemy_living & (enemies[:, AGENT_FEATURE_CLASS_ID] == MAGE_CLASS_ID)
    hunters = enemy_living & (enemies[:, AGENT_FEATURE_CLASS_ID] == HUNTER_CLASS_ID)
    prey_candidates = jnp.where(
        jnp.any(priests), priests, jnp.where(jnp.any(mages), mages, hunters)
    )
    prey_row = lowest_health_row(enemies, prey_candidates)
    body_mask = jnp.concatenate((decision.ally_living, enemy_living))
    body_mask = body_mask.at[recipient_observation.self_ally_index].set(False)
    body_mask = body_mask.at[MAX_AGENTS_PER_TEAM + prey_row].set(False)
    participating_rogue = (
        own[AGENT_FEATURE_CLASS_ID] == ROGUE_CLASS_ID
    ) & decision.participating
    use_pursuit = participating_rogue & jnp.any(prey_candidates)
    body_features = jnp.concatenate((decision.allies, enemies))

    if unified_move_fn is not None:
        pursuit_direction = centers(enemies[prey_row]) - centers(own)
        merged_move = unified_move_fn(
            recipient_observation,
            recipient_action_mask,
            jnp.where(use_pursuit, pursuit_direction, decision.direction),
            approach=jnp.where(use_pursuit, True, decision.approach),
            body_features=body_features,
            body_mask=body_mask,
            use_custom_bodies=use_pursuit,
        )
        final_move = jnp.where(decision.participating, merged_move, 0)
    else:
        alpha_move = jnp.where(
            decision.participating,
            refine_movement(
                recipient_observation,
                recipient_action_mask,
                decision.direction,
                approach=decision.approach,
            ),
            0,
        )
        pursuit_move = _body_aware_move(
            recipient_observation,
            recipient_action_mask,
            centers(enemies[prey_row]),
            body_features,
            body_mask,
        )
        final_move = jnp.where(use_pursuit, pursuit_move, alpha_move)

    distances_squared = jnp.sum(jnp.square(centers(enemies) - centers(own)), axis=-1)
    within_basic = distances_squared <= jnp.square(
        own[AGENT_FEATURE_BASIC_INTERACTION_RADIUS]
    )
    joint = recipient_action_mask.select_target_use_ultimate_joint_mask
    basic = enemy_living & within_basic & joint[6:11, 0]
    ultimate = enemy_living & within_basic & joint[6:11, 1]
    use_ultimate = jnp.any(ultimate)
    combat_row = lowest_health_row(enemies, jnp.where(use_ultimate, ultimate, basic))
    target = jnp.where(use_ultimate | jnp.any(basic), combat_row + 6, 0)
    return ActorAction(
        final_move.astype(jnp.int32),
        jnp.where(
            participating_rogue,
            target,
            jnp.where(decision.participating, decision.target, 0),
        ).astype(jnp.int32),
        jnp.where(
            participating_rogue,
            use_ultimate,
            decision.participating & decision.use_ultimate,
        ).astype(jnp.int32),
    )


def reactive_tdm_beta_policy(
    recipient_observation: Observation,
    recipient_action_mask: ActionMask,
    actor_key: Array,
    source_bank: SharedObsSensorSourceBankV2,
    recipient_source_availability: Array,
) -> ActorAction:
    """Choose ALPHA actions with BETA's specialized Rogue decisions.

    Parameters
    ----------
    recipient_observation : Observation
        One actor's current permitted observation.
    recipient_action_mask : ActionMask
        Its exact mask for the same decision.
    actor_key : Array
        JAX key accepted for the common interface. ALPHA and BETA ignore it.
    source_bank : SharedObsSensorSourceBankV2
        Own-team bank with five sources, cleared for this recipient before delivery.
    recipient_source_availability : Array
        Boolean (5,) source-permission row in the bank's order.

    Returns
    -------
    ActorAction
        Three scalar int32 choices. Non-Rogues keep ALPHA's action. A participating
        Rogue uses BETA combat and, when a preferred prey class is visible, BETA
        pursuit. Dead or inactive actors keep ALPHA's no-op.

    Notes
    -----
    Deprecated for new work: prefer ``policy("tdm-beta-v2")`` (or
    ``"tdm-alpha-v2"``, ``"tdm-gamma-v2"``, ``"tdm-delta"``), which find their
    way around obstacles better. ``"tdm-beta"`` stays unchanged only to
    reproduce earlier experiments and the packaged scenarios.

    Preferred prey order is Priest, Mage, then Hunter; lowest current health and
    then row order resolve ties within that class. Rogue combat independently
    chooses legal enemies within Basic radius, preferring Ultimate when available.
    Without preferred prey, movement falls back to ALPHA. The policy does not
    predict other actors' actions, keep memory or consume random draws.
    """
    return _tdm_beta_policy(
        recipient_observation,
        recipient_action_mask,
        actor_key,
        source_bank,
        recipient_source_availability,
    )
