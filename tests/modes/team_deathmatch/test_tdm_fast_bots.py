"""Verify fast corner-graph TDM bots, registrations, legacy parity and DELTA Burst.

Contracts checked:
- Legacy tdm-alpha, tdm-beta and tdm-gamma keep exact public signatures,
  controller_identity digests and empty variables.
- tdm-alpha-v2, tdm-beta-v2, tdm-gamma-v2 and tdm-delta register in policy(),
  controller_identity(), BUILTIN_POLICY_NAMES and method_sampling_fact(), and
  make_fast_tdm_policy preserves exact callable identity for custom maps.
- Combat targeting and Ultimates of v2 bots match legacy bots on identical
  observations across all five classes (including Trap hold and Trap order),
  and tdm-delta matches tdm-gamma-v2 identically for all non-Mage classes.
- tdm-delta Mage "Burst on a Go" replaces GAMMA's Mage Burst rule: never fires
  at reset, on solo Mage Basic, on ally Ultimate, on split targets, on dead or
  2+-tick Trapped enemies, or on hidden allies, and fires on tick t+1 for both
  Team A and Team B when a visible ally co-Basicked a living damageable enemy.
- Unseen obstacle layouts (known_map=False) keep every v2 bot action inside the
  action mask and still move toward a visible enemy.
- Rogue pursuit respects shared visibility (hidden blockers do not affect moves)
  and navigates Map 42 5-Mage without stalling in the corner wedge.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from marl_battlegrounds.core import env as core
from marl_battlegrounds.core.types import (
    TEAM_A_ID,
    TEAM_B_ID,
    ActionMask,
    EnvConfig,
    EnvState,
    Observation,
)
from marl_battlegrounds.evaluation._recording.sampling_evidence import (
    method_sampling_fact,
)
from marl_battlegrounds.evaluation.policy_execution import (
    apply_policies,
    builtin_controller_apply,
    controller_identity,
    policy,
)
from marl_battlegrounds.modes.team_deathmatch.bots.alpha import (
    reactive_tdm_alpha_policy,
)
from marl_battlegrounds.modes.team_deathmatch.bots.beta import (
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
    make_fast_tdm_policy,
)
from marl_battlegrounds.modes.team_deathmatch.bots.gamma import (
    reactive_tdm_gamma_policy,
)
from marl_battlegrounds.policies import BUILTIN_POLICY_NAMES
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.fast_navigation import (
    FastNavigationTables,
    build_fast_navigation_tables,
    find_map,
)
from marl_battlegrounds.policies.input import build_observations
from marl_battlegrounds.policies.shared_obs import (
    build_shared_obs_sensor_source_bank,
    execute_shared_obs_team_policy,
)
from marl_battlegrounds.tasks import (
    AgentClassName,
    make_standard_team_deathmatch_config,
)

_CANONICAL_ROSTER: tuple[AgentClassName, ...] = (
    "mage",
    "warrior",
    "hunter",
    "rogue",
    "priest",
)


def _tdm_config(
    map_id: int = 42,
    *,
    roster: tuple[AgentClassName, ...] = _CANONICAL_ROSTER,
) -> EnvConfig:
    return make_standard_team_deathmatch_config(
        map_id=map_id, team_a_roster=roster, team_b_roster=roster
    )


_EXECUTE_SHARED = cast(
    Callable[..., ActorAction],
    execute_shared_obs_team_policy,
)


def _step_obs(
    cfg: EnvConfig,
    *,
    positions: np.ndarray | None = None,
    trap_ticks: np.ndarray | None = None,
    health: np.ndarray | None = None,
    alive: np.ndarray | None = None,
    prev_target: np.ndarray | None = None,
    prev_ult: np.ndarray | None = None,
    has_prev: bool = False,
) -> tuple[EnvState, Observation, ActionMask]:
    state, _, _, _ = core.reset(cfg, jax.random.key(0))
    updates: dict[str, Array] = {}
    if positions is not None:
        updates["agent_positions"] = jnp.asarray(positions, dtype=jnp.float32)
    if trap_ticks is not None:
        stuns = np.asarray(state.stun_durations, dtype=np.int32).copy()
        stuns[:, 1] = trap_ticks
        updates["stun_durations"] = jnp.asarray(stuns, dtype=jnp.int32)
    if health is not None:
        clamped = jnp.minimum(
            jnp.asarray(health, dtype=jnp.float32),
            cfg.agent_profile.max_health,
        )
        updates["current_health"] = clamped
    if alive is not None:
        updates["alive_mask"] = jnp.asarray(alive, dtype=jnp.bool_)
        if health is None:
            updates["current_health"] = jnp.where(
                updates["alive_mask"], state.current_health, 0.0
            )
    if prev_target is not None:
        updates["previous_timestep_select_target_actions"] = jnp.asarray(
            prev_target, dtype=jnp.int32
        )
    if prev_ult is not None:
        updates["previous_timestep_use_ultimate_actions"] = jnp.asarray(
            prev_ult, dtype=jnp.int32
        )
    if has_prev:
        updates["has_previous_timestep_joint_action"] = jnp.asarray(True)
    # Clear spawn shields so combat and Ultimates are legal immediately.
    updates["spawn_shield_durations"] = jnp.zeros(10, dtype=jnp.int32)
    state = state._replace(**updates)
    return core.initialize_scenario_state(state, cfg)[:3]


def test_registrations_identities_and_legacy_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_params = [
        "recipient_observation",
        "recipient_action_mask",
        "actor_key",
        "source_bank",
        "recipient_source_availability",
    ]
    for legacy_fn in (
        reactive_tdm_alpha_policy,
        reactive_tdm_beta_policy,
        reactive_tdm_gamma_policy,
    ):
        assert list(inspect.signature(legacy_fn).parameters) == expected_params

    expected_legacy = {
        "tdm-alpha": (
            "reactive-team-deathmatch-controller",
            3,
            "1b22a5f008d628733e23ce78c6acacc7b490d6e3a58b2b4acef1d38bde20c5a5",
        ),
        "tdm-beta": (
            "scenario-5-pressure-controller",
            5,
            "527cd69a91bc9a5eda926afa461fc1a8b8e351eb96adf6e431ebd33187576f7a",
        ),
        "tdm-gamma": (
            "reactive-team-deathmatch-gamma-controller",
            2,
            "fd00451ee85a5b6a839b1490d38eb8e7782b1e370f689025a19091cb99354842",
        ),
    }
    for name, (identifier, version, digest) in expected_legacy.items():
        pol = policy(name)
        assert pol.variables == ()
        assert controller_identity(pol) == {
            "identifier": identifier,
            "version": version,
            "canonical_digest": digest,
        }
        assert method_sampling_fact(pol)["determinism"] == "deterministic"

    # Descriptor navigation accuracy: Rogue body_bypass only on beta-v2/gamma-v2/delta.
    alpha_nav = cast(
        dict[str, object], fast_tdm_alpha_controller_descriptor()["navigation"]
    )
    assert "body_bypass" not in alpha_nav
    for desc_fn in (
        fast_tdm_beta_controller_descriptor,
        fast_tdm_gamma_controller_descriptor,
        fast_tdm_delta_controller_descriptor,
    ):
        nav = cast(dict[str, object], desc_fn()["navigation"])
        assert "body_bypass" in nav

    cfg = _tdm_config(0)
    stub_tables = build_fast_navigation_tables([cfg])
    monkeypatch.setattr(
        "marl_battlegrounds.evaluation.policy_execution.load_installed_tdm_navigation_tables",
        lambda: stub_tables,
    )
    seen_digests: set[str] = set()
    for name in FAST_TDM_BOT_NAMES:
        assert name in BUILTIN_POLICY_NAMES
        registered = policy(name)
        custom = make_fast_tdm_policy(name, [cfg], cache_dir=tmp_path)
        assert registered.variables is stub_tables
        assert registered.apply is custom.apply
        assert isinstance(custom.variables, FastNavigationTables)
        ident = controller_identity(registered)
        assert ident is not None
        assert controller_identity(custom) == ident
        assert ident["version"] == 1
        digest = str(ident["canonical_digest"])
        assert digest not in seen_digests
        seen_digests.add(digest)
        assert method_sampling_fact(registered)["determinism"] == "deterministic"
        assert method_sampling_fact(custom)["determinism"] == "deterministic"

        with pytest.raises(TypeError, match="FastNavigationTables"):
            _, obs, mask = _step_obs(cfg)
            obs_all = build_observations(obs, cfg)
            keys = jax.random.split(jax.random.key(1), 10)
            apply_policies(
                custom.apply, custom.apply, (), (), (), (), obs_all, mask, keys
            )

    with pytest.raises(ValueError, match="unknown fast TDM bot"):
        make_fast_tdm_policy("tdm-gamma", [cfg], cache_dir=tmp_path)


def test_v2_bots_match_legacy_combat_and_trap_rules() -> None:
    cfg = _tdm_config(0, roster=_CANONICAL_ROSTER)
    tables = build_fast_navigation_tables([cfg])
    positions = np.array(
        [
            [6.0, 5.0],
            [7.5, 5.0],
            [6.0, 6.5],
            [7.5, 3.5],
            [6.0, 3.5],
            [9.0, 5.0],
            [10.5, 6.5],
            [10.5, 3.5],
            [9.0, 3.5],
            [10.5, 5.0],
        ],
        dtype=np.float32,
    )
    trap_ticks = np.array([0, 0, 0, 0, 0, 2, 0, 1, 0, 0], dtype=np.int32)
    health = np.array(
        [100.0, 100.0, 100.0, 100.0, 25.0, 20.0, 35.0, 50.0, 60.0, 80.0],
        dtype=np.float32,
    )
    _, obs, mask = _step_obs(
        cfg, positions=positions, trap_ticks=trap_ticks, health=health
    )
    bank = build_shared_obs_sensor_source_bank(obs)
    avail = build_observations(obs, cfg).source_availability
    keys = jax.random.split(jax.random.key(5), 10)

    pairs = [
        (reactive_tdm_alpha_policy, fast_tdm_alpha_policy),
        (reactive_tdm_beta_policy, fast_tdm_beta_policy),
        (reactive_tdm_gamma_policy, fast_tdm_gamma_policy),
    ]
    for legacy_fn, fast_fn in pairs:
        for team_id in (TEAM_A_ID, TEAM_B_ID):
            old_act = _EXECUTE_SHARED(obs, mask, keys, bank, avail, legacy_fn, team_id)
            new_act = _EXECUTE_SHARED(
                obs, mask, keys, bank, avail, partial(fast_fn, tables), team_id
            )
            np.testing.assert_array_equal(
                np.asarray(new_act.select_target), np.asarray(old_act.select_target)
            )
            np.testing.assert_array_equal(
                np.asarray(new_act.use_ultimate), np.asarray(old_act.use_ultimate)
            )

    # Non-Mage slots (1..4) in tdm-delta match tdm-gamma-v2 identically on both teams.
    for team_id in (TEAM_A_ID, TEAM_B_ID):
        gamma_act = _EXECUTE_SHARED(
            obs,
            mask,
            keys,
            bank,
            avail,
            partial(fast_tdm_gamma_policy, tables),
            team_id,
        )
        delta_act = _EXECUTE_SHARED(
            obs,
            mask,
            keys,
            bank,
            avail,
            partial(fast_tdm_delta_policy, tables),
            team_id,
        )
        np.testing.assert_array_equal(
            np.asarray(delta_act.move)[1:], np.asarray(gamma_act.move)[1:]
        )
        np.testing.assert_array_equal(
            np.asarray(delta_act.select_target)[1:],
            np.asarray(gamma_act.select_target)[1:],
        )
        np.testing.assert_array_equal(
            np.asarray(delta_act.use_ultimate)[1:],
            np.asarray(gamma_act.use_ultimate)[1:],
        )


def test_delta_mage_burst_on_a_go_edge_cases_both_teams() -> None:
    cfg = _tdm_config(0, roster=_CANONICAL_ROSTER)
    tables = build_fast_navigation_tables([cfg])
    close_positions = np.array(
        [
            [6.0, 5.0],
            [7.5, 5.0],
            [6.0, 6.5],
            [7.5, 3.5],
            [6.0, 3.5],
            [9.0, 5.0],
            [10.5, 6.5],
            [10.5, 3.5],
            [9.0, 3.5],
            [10.5, 5.0],
        ],
        dtype=np.float32,
    )
    keys = jax.random.split(jax.random.key(9), 10)
    delta_bound = partial(fast_tdm_delta_policy, tables)

    def eval_mage(
        *,
        team_id: int,
        prev_target: np.ndarray,
        prev_ult: np.ndarray,
        has_prev: bool,
        trap_ticks: np.ndarray | None = None,
        health: np.ndarray | None = None,
        alive: np.ndarray | None = None,
        positions: np.ndarray = close_positions,
    ) -> tuple[int, int]:
        _, obs, mask = _step_obs(
            cfg,
            positions=positions,
            trap_ticks=trap_ticks,
            health=health,
            alive=alive,
            prev_target=prev_target,
            prev_ult=prev_ult,
            has_prev=has_prev,
        )
        bank = build_shared_obs_sensor_source_bank(obs)
        avail = build_observations(obs, cfg).source_availability
        act = _EXECUTE_SHARED(
            obs,
            mask,
            keys,
            bank,
            avail,
            delta_bound,
            team_id,
        )
        return int(act.select_target[0]), int(act.use_ultimate[0])

    # Check both Team A (slot 0 Mage, enemy row 0 = global 5, actor-relative target 6)
    # and Team B (slot 5 Mage, enemy row 0 = global 0, actor-relative target 6).
    for team_id in (TEAM_A_ID, TEAM_B_ID):
        base = 0 if team_id == TEAM_A_ID else 5
        opp = 5 if team_id == TEAM_A_ID else 0
        zeros = np.zeros(10, dtype=np.int32)

        # 1. Tick 0 (no previous transition): must NOT Burst even with legal Basic
        assert (
            eval_mage(
                team_id=team_id, prev_target=zeros, prev_ult=zeros, has_prev=False
            )[1]
            == 0
        )

        # 2. Solo Mage Basic on enemy 0: must NOT Burst
        pt = zeros.copy()
        pt[base] = 6
        assert (
            eval_mage(team_id=team_id, prev_target=pt, prev_ult=zeros, has_prev=True)[1]
            == 0
        )

        # 3. Ally used Ultimate (not Basic) on enemy 0: must NOT Burst
        pt_co = zeros.copy()
        pt_co[base] = 6
        pt_co[base + 1] = 6
        pu_ally_ult = zeros.copy()
        pu_ally_ult[base + 1] = 1
        assert (
            eval_mage(
                team_id=team_id, prev_target=pt_co, prev_ult=pu_ally_ult, has_prev=True
            )[1]
            == 0
        )

        # 4. Split targets (Mage on enemy 0, ally on enemy 1): must NOT Burst
        pt_split = zeros.copy()
        pt_split[base] = 6
        pt_split[base + 1] = 7
        assert (
            eval_mage(
                team_id=team_id, prev_target=pt_split, prev_ult=zeros, has_prev=True
            )[1]
            == 0
        )

        # 5. Co-Basic on enemy 0, enemy 0 now dead: must NOT Burst
        hp_dead = np.full(10, 100.0, dtype=np.float32)
        hp_dead[opp] = 0.0
        al_dead = np.ones(10, dtype=bool)
        al_dead[opp] = False
        assert (
            eval_mage(
                team_id=team_id,
                prev_target=pt_co,
                prev_ult=zeros,
                has_prev=True,
                health=hp_dead,
                alive=al_dead,
            )[1]
            == 0
        )

        # 6. Co-Basic on enemy 0, enemy 0 now has 2 Hunter Trap ticks: must NOT Burst
        trapped2 = np.zeros(10, dtype=np.int32)
        trapped2[opp] = 2
        assert (
            eval_mage(
                team_id=team_id,
                prev_target=pt_co,
                prev_ult=zeros,
                has_prev=True,
                trap_ticks=trapped2,
            )[1]
            == 0
        )

        # 7. Co-Basic on living enemy 0 with 0 or 1 Trap ticks: MUST Burst (0, 1)
        assert eval_mage(
            team_id=team_id, prev_target=pt_co, prev_ult=zeros, has_prev=True
        ) == (0, 1)
        trapped1 = np.zeros(10, dtype=np.int32)
        trapped1[opp] = 1
        assert eval_mage(
            team_id=team_id,
            prev_target=pt_co,
            prev_ult=zeros,
            has_prev=True,
            trap_ticks=trapped1,
        ) == (0, 1)

        # 8. Co-Basic by an ally far outside visibility (no LOS/range): must NOT Burst
        far_pos = close_positions.copy()
        far_pos[base + 1] = [1.0 if team_id == TEAM_A_ID else 19.0, 1.0]
        far_pos[base] = [18.5 if team_id == TEAM_A_ID else 1.5, 9.0]
        far_pos[opp] = [17.0 if team_id == TEAM_A_ID else 3.0, 9.0]
        assert (
            eval_mage(
                team_id=team_id,
                prev_target=pt_co,
                prev_ult=zeros,
                has_prev=True,
                positions=far_pos,
            )[1]
            == 0
        )


def test_rogue_body_bypass_respects_visibility_and_map42_5mage_has_no_wedge_stall(
    tmp_path: Path,
) -> None:
    cfg0 = _tdm_config(0, roster=("rogue", "warrior", "hunter", "mage", "priest"))
    tables0 = build_fast_navigation_tables([cfg0])
    # Place Rogue at (6.0, 5.0), enemy Priest at (9.0, 5.0), and an invisible
    # far enemy at two different spots outside sight: Rogue move must stay identical.
    base_pos = np.array(
        [
            [6.0, 5.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [1.0, 3.0],
            [1.0, 4.0],
            [19.0, 9.0],
            [19.0, 8.0],
            [19.0, 7.0],
            [19.0, 6.0],
            [9.0, 5.0],
        ],
        dtype=np.float32,
    )
    keys = jax.random.split(jax.random.key(3), 10)
    pos_a = base_pos.copy()
    pos_b = base_pos.copy()
    pos_b[5] = [18.0, 1.0]
    moves = []
    for pos in (pos_a, pos_b):
        _, obs, mask = _step_obs(cfg0, positions=pos)
        bank = build_shared_obs_sensor_source_bank(obs)
        avail = build_observations(obs, cfg0).source_availability
        act = _EXECUTE_SHARED(
            obs,
            mask,
            keys,
            bank,
            avail,
            partial(fast_tdm_beta_policy, tables0),
            TEAM_A_ID,
        )
        moves.append(int(act.move[0]))
    assert moves[0] == moves[1]

    # Live Map 42 5-Mage rollout: Team B slot 9 leaves spawn without wedging.
    cfg42 = _tdm_config(42, roster=("mage", "mage", "mage", "mage", "mage"))
    delta_pol = make_fast_tdm_policy("tdm-delta", [cfg42], cache_dir=tmp_path)

    def _rollout(vars_tree: FastNavigationTables) -> Array:
        state, obs, mask, _ = core.reset(cfg42, jax.random.key(0))

        def step(
            carry: tuple[EnvState, Observation, ActionMask, Array], _unused: None
        ) -> tuple[tuple[EnvState, Observation, ActionMask, Array], Array]:
            st, ob, mk, key = carry
            key, act_key, env_key = jax.random.split(key, 3)
            joint_act, _, _ = apply_policies(
                delta_pol.apply,
                delta_pol.apply,
                vars_tree,
                vars_tree,
                (),
                (),
                build_observations(ob, cfg42),
                mk,
                jax.random.split(act_key, 10),
            )
            nxt, nxt_obs, _, _, nxt_mask, _ = core.step(
                cfg42, st, mk, joint_act, env_key
            )
            return (nxt, nxt_obs, nxt_mask, key), st.agent_positions[9]

        _, pos_hist = jax.lax.scan(
            step, (state, obs, mask, jax.random.key(1)), None, length=40
        )
        return pos_hist

    rollout = cast(Callable[[FastNavigationTables], Array], jax.jit(_rollout))
    slot9_positions = np.asarray(
        rollout(cast(FastNavigationTables, delta_pol.variables))
    )
    travel = float(np.linalg.norm(slot9_positions[-1] - slot9_positions[0]))
    assert travel > 3.0, (
        f"Slot 9 failed to navigate away from Map 42 spawn (travel={travel:.2f})"
    )


def test_v2_bot_on_unseen_map_stays_legal_and_moves_toward_visible_enemy() -> None:
    cfg_known = _tdm_config(42, roster=_CANONICAL_ROSTER)
    tables_only_42 = build_fast_navigation_tables([cfg_known])

    # Build a custom obstacle layout absent from tables_only_42 (known_map == False).
    cfg_unseen = _tdm_config(0, roster=_CANONICAL_ROSTER)
    obstacles = cfg_unseen.obstacles.at[0].set(
        jnp.asarray([1.0, 10.0, 9.0, 0.5, 0.0, 0.0, 0.0, 1.0], dtype=jnp.float32)
    )
    cfg_unseen = cfg_unseen._replace(obstacles=obstacles)
    _, known = find_map(tables_only_42, cfg_unseen.obstacles)
    assert not bool(known)

    # Place Team A Warrior (slot 1) at (6.0, 5.0) with a visible enemy at (9.5, 5.0).
    positions = np.array(
        [
            [2.0, 2.0],
            [6.0, 5.0],
            [2.0, 8.0],
            [2.0, 4.0],
            [2.0, 6.0],
            [9.5, 5.0],
            [18.0, 2.0],
            [18.0, 8.0],
            [18.0, 4.0],
            [18.0, 6.0],
        ],
        dtype=np.float32,
    )
    state, obs, mask = _step_obs(cfg_unseen, positions=positions)
    start_dist = float(
        np.linalg.norm(
            np.asarray(state.agent_positions[5]) - np.asarray(state.agent_positions[1])
        )
    )
    apply_fn = builtin_controller_apply("tdm-gamma-v2")
    key = jax.random.key(7)
    for _ in range(5):
        key, act_key, env_key = jax.random.split(key, 3)
        joint_act, _, _ = apply_policies(
            apply_fn,
            apply_fn,
            tables_only_42,
            tables_only_42,
            (),
            (),
            build_observations(obs, cfg_unseen),
            mask,
            jax.random.split(act_key, 10),
        )
        moves = np.asarray(joint_act.move)
        targets = np.asarray(joint_act.select_target)
        ults = np.asarray(joint_act.use_ultimate)
        move_mask = np.asarray(mask.move_mask)
        joint_mask = np.asarray(mask.select_target_use_ultimate_joint_mask)
        for i in range(10):
            assert bool(move_mask[i, moves[i]])
            assert bool(joint_mask[i, targets[i], ults[i]])
        state, obs, _, _, mask, _ = core.step(
            cfg_unseen, state, mask, joint_act, env_key
        )
    end_dist = float(
        np.linalg.norm(
            np.asarray(state.agent_positions[5]) - np.asarray(state.agent_positions[1])
        )
    )
    assert end_dist < start_dist - 0.5
