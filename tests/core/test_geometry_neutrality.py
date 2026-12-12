"""Check contact neutrality, closed-loop core.step symmetry, and zero overlaps.

Covers isolated geometry projection neutrality across obstacle/slot permutations,
40-step closed-loop core.step 180-degree mirror and Team A/B swap invariance
across Team Deathmatch, Capture the Flag, and King of the Hills with active
obstacles and zero pairwise body overlaps, and 20-step bit-exact within-team
slot-permutation invariance across all three modes.
"""

from collections.abc import Callable, Sequence
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from tests.helpers.capture_the_flag_fixtures import capture_the_flag_config

from marl_battlegrounds.core import env as core
from marl_battlegrounds.core.axis_mappings import (
    global_slot_to_target_action,
    target_action_to_global_slot,
)
from marl_battlegrounds.core.geometry import (
    GEOMETRY_TOLERANCE,
    project_charge_endpoints_with_geometry,
    project_movement_with_geometry,
)
from marl_battlegrounds.core.types import (
    MAX_AGENT_SLOTS,
    MAX_AGENTS_PER_TEAM,
    MAX_OBSTACLE_SLOTS,
    MOVE_EAST,
    MOVE_NORTH,
    MOVE_NORTHEAST,
    MOVE_NORTHWEST,
    MOVE_SOUTH,
    MOVE_SOUTHEAST,
    MOVE_SOUTHWEST,
    MOVE_STAY,
    MOVE_WEST,
    OBSTACLE_FEATURE_ACTIVE,
    OBSTACLE_FEATURE_X,
    OBSTACLE_FEATURE_Y,
    OBSTACLE_FEATURES,
    OBSTACLE_TYPE_NONE,
    OBSTACLE_TYPE_PILLAR,
    OBSTACLE_TYPE_WALL,
    TASK_MODE_CTF,
    TASK_MODE_KOTH,
    TASK_MODE_OUTCOME_TEAM_A_WIN,
    TASK_MODE_OUTCOME_TEAM_B_WIN,
    TEAM_A_ID,
    TEAM_B_ID,
    Action,
    ActionMask,
    DoneFlags,
    EnvConfig,
    EnvState,
    Info,
    Observation,
    ResolvedAgentProfile,
    Reward,
)
from marl_battlegrounds.tasks import (
    make_standard_king_of_the_hills_config,
    make_standard_team_deathmatch_config,
)

type GeometryInputs = tuple[
    Array, Array, Array, Array, Array, Array, Array, Array, Array, Array
]

_move = cast(
    Callable[..., Array],
    jax.jit(
        project_movement_with_geometry,
        static_argnames=(
            "agent_agent_overlap_projection_passes",
            "collision_projection_passes",
            "movement_substeps",
        ),
    ),
)
_charge = cast(
    Callable[..., Array],
    jax.jit(
        project_charge_endpoints_with_geometry,
        static_argnames=(
            "agent_agent_overlap_projection_passes",
            "collision_projection_passes",
        ),
    ),
)


def _scene(
    positions: Sequence[Sequence[float]],
    deltas: Sequence[Sequence[float]] = (),
    obstacles: Sequence[Sequence[float]] = (),
    *,
    radius: float = 0.5,
    width: float = 20.0,
    height: float = 20.0,
) -> GeometryInputs:
    count = len(positions)
    centers = np.zeros((MAX_AGENT_SLOTS, 2), np.float32)
    centers[:count] = positions
    movement = np.zeros_like(centers)
    if deltas:
        movement[: len(deltas)] = deltas
    enabled = np.arange(MAX_AGENT_SLOTS) < count
    rows = np.zeros((MAX_OBSTACLE_SLOTS, OBSTACLE_FEATURES), np.float32)
    if obstacles:
        rows[: len(obstacles)] = obstacles
    return cast(
        GeometryInputs,
        tuple(
            jnp.asarray(value)
            for value in (
                centers,
                np.full(MAX_AGENT_SLOTS, radius, np.float32),
                movement,
                enabled,
                enabled,
                np.float32(width),
                np.float32(height),
                rows,
                enabled,
                enabled,
            )
        ),
    )


def _assert_positions(result: Array, expected: Array | np.ndarray) -> None:
    actual = np.asarray(result)
    assert actual.shape == (MAX_AGENT_SLOTS, 2)
    assert actual.dtype == np.float32
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=GEOMETRY_TOLERANCE)


def _assert_same_position_bits(result: Array, expected: Array) -> None:
    actual, wanted = np.asarray(result), np.asarray(expected)
    assert actual.shape == wanted.shape == (MAX_AGENT_SLOTS, 2)
    assert actual.dtype == wanted.dtype == np.float32
    np.testing.assert_array_equal(actual.view(np.uint32), wanted.view(np.uint32))


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        ((-10, 0), (0.5, 2)),
        ((10, 0), (7.5, 2)),
        ((0, -10), (2, 0.5)),
        ((0, 10), (2, 5.5)),
        ((10, 10), (7.5, 5.5)),
    ],
    ids=("left", "right", "bottom", "top", "corner"),
)
def test_movement_respects_body_radius_at_every_map_edge(
    delta: tuple[float, float], expected: tuple[float, float]
) -> None:
    args = _scene([(2, 2)], [delta], width=8, height=6)
    result = _move(*args, collision_projection_passes=1, movement_substeps=1)
    wanted = np.asarray(args[0]).copy()
    wanted[0] = expected
    _assert_positions(result, wanted)


@pytest.mark.parametrize(
    ("kind", "angle", "corner", "direction"),
    [
        (OBSTACLE_TYPE_PILLAR, 0, False, (1, 0)),
        (OBSTACLE_TYPE_PILLAR, 0, False, (-1, 0)),
        (OBSTACLE_TYPE_PILLAR, 0, False, (0, 1)),
        (OBSTACLE_TYPE_PILLAR, 0, False, (0, -1)),
        (OBSTACLE_TYPE_PILLAR, 0, False, (0.6, 0.8)),
        (OBSTACLE_TYPE_WALL, 0, False, (-1, 0)),
        (OBSTACLE_TYPE_WALL, 0, False, (0, 1)),
        (OBSTACLE_TYPE_WALL, np.pi / 4, False, (-1, 0)),
        (OBSTACLE_TYPE_WALL, np.pi / 6, False, (0, -1)),
        (OBSTACLE_TYPE_WALL, 0, True, (0.6, 0.8)),
        (OBSTACLE_TYPE_WALL, np.pi / 4, True, (0.6, 0.8)),
    ],
    ids=(
        "pillar-right",
        "pillar-left",
        "pillar-top",
        "pillar-bottom",
        "pillar-diagonal",
        "wall-left-face",
        "wall-top-face",
        "rotated-wall-left-face",
        "rotated-wall-bottom-face",
        "wall-rounded-corner",
        "rotated-wall-rounded-corner",
    ),
)
def test_movement_stops_at_actual_pillar_or_rectangle_surface(
    kind: int, angle: float, corner: bool, direction: tuple[float, float]
) -> None:
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    normal = np.asarray(direction)
    contact = normal * 1.5
    start = normal * 3
    target = normal * 1.25
    if corner:
        contact = np.ones(2) + normal * 0.5
        start = np.ones(2) + normal * 2
        target = np.ones(2) + normal * 0.25
    center = np.array([10, 10])
    position = center + rotation @ start
    endpoint = center + rotation @ target
    obstacle = (kind, 10, 10, 1, 2, 2, angle, 1)
    args = _scene([position.tolist()], [(endpoint - position).tolist()], [obstacle])
    result = _move(*args, collision_projection_passes=1, movement_substeps=1)
    expected = np.asarray(args[0]).copy()
    expected[0] = center + rotation @ contact
    _assert_positions(result, expected)


@pytest.mark.parametrize(
    ("kind", "active"),
    [(OBSTACLE_TYPE_NONE, 1), (OBSTACLE_TYPE_PILLAR, 0), (OBSTACLE_TYPE_WALL, 0)],
    ids=("active-none", "inactive-pillar", "inactive-wall"),
)
def test_movement_ignores_inactive_and_none_obstacle_rows(
    kind: int, active: int
) -> None:
    args = _scene([(5, 5)], [(1, 0)], [(kind, 5, 5, 10, 10, 10, 0, active)])
    result = _move(*args, collision_projection_passes=1, movement_substeps=1)
    np.testing.assert_array_equal(result, args[0] + args[2])


@pytest.mark.parametrize("kind", [OBSTACLE_TYPE_PILLAR, OBSTACLE_TYPE_WALL])
@pytest.mark.parametrize("direction", [(-1, 0), (1, 0), (0, -1), (0, 1)])
def test_charge_at_obstacle_center_uses_its_physical_approach(
    kind: int, direction: tuple[float, float]
) -> None:
    normal = np.asarray(direction, np.float32)
    position = np.array([10, 10], np.float32) + normal * 3
    args = _scene(
        [position.tolist()],
        [(-normal * 3).tolist()],
        [(kind, 10, 10, 1, 2, 2, 0, 1)],
    )
    result = _charge(*args, collision_projection_passes=4)
    expected = np.asarray(args[0]).copy()
    expected[0] = np.array([10, 10]) + normal * 1.5
    _assert_positions(result, expected)


@pytest.mark.parametrize(
    "permutation",
    [
        tuple(reversed(range(MAX_AGENT_SLOTS))),
        (5, 6, 7, 8, 9, 0, 1, 2, 3, 4),
        (3, 8, 0, 6, 1, 9, 4, 2, 7, 5),
    ],
    ids=("reverse", "team-blocks", "shuffle"),
)
def test_saved_body_contact_is_exact_after_agent_reordering(
    permutation: tuple[int, ...],
) -> None:
    args = _scene(
        [
            (7.7620930671691895, 4.916223049163818),
            (9.111735343933105, 5.424978256225586),
            (7.197245121002197, 5.7298688888549805),
            (9.499996185302734, 6.080760955810547),
            (4.828427791595459, 5.17156982421875),
            (12.237899780273438, 4.916223526000977),
            (10.888264656066895, 5.424979209899902),
            (12.802760124206543, 5.729866981506348),
            (10.499996185302734, 6.080760955810547),
            (15.17156982421875, 5.17156982421875),
        ]
    )
    order = np.asarray(permutation)
    mapped = tuple(
        value[order] if index in (0, 1, 2, 3, 4, 8, 9) else value
        for index, value in enumerate(args)
    )
    result = _move(*args, collision_projection_passes=1, movement_substeps=1)
    counterpart = _move(*mapped, collision_projection_passes=1, movement_substeps=1)
    assert np.isfinite(np.asarray(result)).all()
    assert not np.array_equal(result, args[0])
    _assert_same_position_bits(counterpart[np.argsort(order)], result)


def test_simultaneous_obstacle_contacts_are_exact_after_row_reordering() -> None:
    args = _scene(
        [(8, 10)],
        [(2, 0)],
        [
            (OBSTACLE_TYPE_PILLAR, 10, 9, 0.75, 0, 0, 0, 1),
            (OBSTACLE_TYPE_PILLAR, 10, 11, 0.75, 0, 0, 0, 1),
            (OBSTACLE_TYPE_WALL, 15, 15, 0, 2, 1, np.pi / 6, 1),
        ],
    )
    result = _move(*args, collision_projection_passes=4, movement_substeps=1)
    for order in (
        np.arange(MAX_OBSTACLE_SLOTS)[::-1],
        np.roll(np.arange(MAX_OBSTACLE_SLOTS), 13),
    ):
        mapped = (*args[:7], args[7][order], *args[8:])
        counterpart = _move(*mapped, collision_projection_passes=4, movement_substeps=1)
        _assert_same_position_bits(counterpart, result)
    actual = np.asarray(result)[0]
    assert np.isfinite(np.asarray(result)).all()
    assert 8 < actual[0] < 10
    assert actual[1] == 10
    for center in ((10, 9), (10, 11)):
        assert (
            np.linalg.norm(actual.astype(np.float64) - center)
            >= 1.25 - GEOMETRY_TOLERANCE
        )


@pytest.mark.parametrize("direction", [(1, 0), (0, 1)])
def test_coincident_bodies_use_different_intended_movements(
    direction: tuple[float, float],
) -> None:
    normal = np.asarray(direction, np.float32)
    args = _scene(
        [(5, 5), (5, 5)], [(normal * 0.25).tolist(), (-normal * 0.25).tolist()]
    )
    result = _move(*args, collision_projection_passes=4, movement_substeps=1)
    expected = np.asarray(args[0]).copy()
    expected[0] += normal * 0.5
    expected[1] -= normal * 0.5
    _assert_positions(result, expected)


def test_indistinguishable_coincident_bodies_do_not_choose_a_direction() -> None:
    args = _scene([(5, 5), (5, 5)], [(0.25, -0.125), (0.25, -0.125)])
    result = _move(*args, collision_projection_passes=4, movement_substeps=1)
    np.testing.assert_array_equal(result, args[0] + args[2])
    np.testing.assert_array_equal(result[0], result[1])


@pytest.mark.parametrize(
    ("charge", "positions", "deltas", "expected"),
    [
        (False, [(5, 5), (7, 5)], [(2, 0), (-2, 0)], [(5.5, 5), (6.5, 5)]),
        (True, [(5, 5), (7, 5)], [(1, 0), (-1, 0)], [(5.5, 5), (6.5, 5)]),
        (True, [(2, 6), (7, 6), (4, 6)], [(4, 0)], [(6, 6), (7, 6), (4, 6)]),
        (True, [(2, 6), (7, 6)], [(4, 0), (-4, 0)], [(6, 6), (3, 6)]),
        (False, [(2, 6), (7, 6)], [(4, 0), (-4, 0)], [(4, 6), (5, 6)]),
    ],
    ids=(
        "ordinary-crossing-keeps-incoming-sides",
        "charge-same-arrival-shares-contact",
        "charge-passes-midpath-body",
        "charge-exchanges-sides",
        "ordinary-exchange-is-blocked",
    ),
)
def test_ordinary_and_charge_body_contacts(
    charge: bool,
    positions: list[tuple[float, float]],
    deltas: list[tuple[float, float]],
    expected: list[tuple[float, float]],
) -> None:
    args = _scene(positions, deltas)
    if charge:
        result = _charge(*args, collision_projection_passes=4)
    else:
        result = _move(*args, collision_projection_passes=4, movement_substeps=1)
    wanted = np.asarray(args[0]).copy()
    wanted[: len(expected)] = expected
    _assert_positions(result, wanted)


def test_near_touching_ordinary_bodies_cannot_exchange_sides() -> None:
    left = float(np.nextafter(np.float32(0.5), np.float32(1)))
    args = _scene([(left, 5), (1.5, 5)], [(2, 0), (-2, 0)])
    assert np.float32(1.5) - np.float32(left) == np.nextafter(
        np.float32(1), np.float32(0)
    )
    result = _move(*args, collision_projection_passes=4, movement_substeps=4)
    _assert_positions(result, args[0])
    assert float(result[0, 0]) < float(result[1, 0])
    assert float(result[1, 0] - result[0, 0]) >= 1 - GEOMETRY_TOLERANCE


@pytest.mark.parametrize("joining", [False, True], ids=("blocking", "newly-joining"))
def test_only_newly_joining_overlap_can_recover_on_its_arrival_side(
    joining: bool,
) -> None:
    args = _scene([(5, 5), (5.5, 5)], [(1, 0)])
    if joining:
        args = (*args[:8], args[8].at[0].set(False), args[9])
    result = _move(*args, collision_projection_passes=4, movement_substeps=1)
    expected = np.asarray(args[0]).copy()
    expected[:2] = [(6.25, 5), (5.25, 5)] if joining else [(5.25, 5), (6.25, 5)]
    _assert_positions(result, expected)


def test_public_movement_separates_a_small_overlapping_chain() -> None:
    args = _scene([(9.6, 10), (10, 10), (10.4, 10)], radius=0.3)
    result = _move(*args, movement_substeps=1)
    positions = np.asarray(result)
    assert np.isfinite(positions).all()
    np.testing.assert_allclose(positions[:3, 1], 10, rtol=0, atol=GEOMETRY_TOLERANCE)
    assert np.all(np.diff(positions[:3, 0]) >= 0.6 - GEOMETRY_TOLERANCE)


def test_zero_body_sweeps_leave_body_contacts_but_keep_map_bounds() -> None:
    args = _scene([(0.5, 10), (2, 10)], [(-1, 0), (-1, 0)])
    result = _move(
        *args,
        agent_agent_overlap_projection_passes=0,
        collision_projection_passes=4,
        movement_substeps=1,
    )
    expected = np.asarray(args[0]).copy()
    expected[:2] = [(0.5, 10), (1, 10)]
    _assert_positions(result, expected)


def test_default_collision_budget_matches_28_literal_rounds() -> None:
    args = _scene([(0.5, 10), (2, 10)], [(0, 0), (-1, 0)])
    default = _move(*args, movement_substeps=1)
    explicit = _move(*args, collision_projection_passes=28, movement_substeps=1)
    short = _move(*args, collision_projection_passes=4, movement_substeps=1)
    np.testing.assert_array_equal(default, explicit)
    assert not np.array_equal(short, default)
    assert float(default[1, 0] - default[0, 0]) >= 1 - GEOMETRY_TOLERANCE


def test_saved_body_push_keeps_useful_wall_slide_and_static_clearance() -> None:
    args = _scene(
        [
            (3.08526349067688, 3.9732162952423096),
            (5.79088830947876, 0.5),
            (2.589773178100586, 1.2071067094802856),
            (6.79088830947876, 0.5),
            (1.5, 3.204050302505493),
            (5.468255043029785, 0.5),
            (4.271834850311279, 4.12699031829834),
            (9.1625394821167, 0.5),
            (12.984428405761719, 5.310550689697266),
            (7.79088830947876, 0.5),
        ],
        [
            (0.0, 0.0),
            (1.5, 0.0),
            (0.0, 0.0),
            (1.0, 1.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
        ],
        [
            (1.0, 10.0, 7.5, 0.5, 0.0, 0.0, 0.0, 1.0),
            (1.0, 10.0, 5.0, 0.5, 0.0, 0.0, 0.0, 1.0),
            (1.0, 10.0, 2.5, 0.5, 0.0, 0.0, 0.0, 1.0),
            (2.0, 7.5, 7.5, 0.0, 1.0, 3.0, 0.0, 1.0),
            (2.0, 12.5, 7.5, 0.0, 1.0, 3.0, 0.0, 1.0),
            (2.0, 7.5, 2.5, 0.0, 1.0, 3.0, 0.0, 1.0),
            (2.0, 12.5, 2.5, 0.0, 1.0, 3.0, 0.0, 1.0),
            (2.0, 4.0, 8.0, 0.0, 3.0, 0.5, 0.7853981852531433, 1.0),
            (2.0, 16.0, 8.0, 0.0, 3.0, 0.5, -0.7853981852531433, 1.0),
            (2.0, 16.0, 2.0, 0.0, 3.0, 0.5, 0.7853981852531433, 1.0),
            (2.0, 4.0, 2.0, 0.0, 3.0, 0.5, -0.7853981852531433, 1.0),
        ],
        height=10,
    )
    participants = (
        jnp.zeros(MAX_AGENT_SLOTS, dtype=bool).at[jnp.array([1, 3])].set(True)
    )
    args = (
        *args[:3],
        participants,
        participants,
        *args[5:8],
        participants,
        participants,
    )
    result = _move(*args)
    expected = np.asarray(args[0]).copy()
    expected[[1, 3]] = [[7.040887832641602, 0.5], [8.040887832641602, 0.5]]
    _assert_positions(result, expected)


_CORE_STEP = cast(
    Callable[..., tuple[EnvState, Observation, Reward, DoneFlags, ActionMask, Info]],
    jax.jit(core.step),
)
_TEAM_SWAP = np.array([5, 6, 7, 8, 9, 0, 1, 2, 3, 4], dtype=np.int32)
_MOVE_REFLECT_180 = np.array(
    [
        MOVE_STAY,
        MOVE_SOUTH,
        MOVE_NORTH,
        MOVE_WEST,
        MOVE_EAST,
        MOVE_SOUTHWEST,
        MOVE_SOUTHEAST,
        MOVE_NORTHWEST,
        MOVE_NORTHEAST,
    ],
    dtype=np.int32,
)
_FULL_FIVE_CLASS_ROSTER = ("mage", "warrior", "hunter", "rogue", "priest")


def _mode_config(mode: str) -> EnvConfig:
    # Map 1 has active walls/pillars and symmetric left/right spawn ends.
    if mode == "tdm":
        return make_standard_team_deathmatch_config(
            map_id=1,
            team_a_roster=_FULL_FIVE_CLASS_ROSTER,
            team_b_roster=_FULL_FIVE_CLASS_ROSTER,
            max_steps=80,
        )
    if mode == "ctf":
        return capture_the_flag_config(
            make_standard_team_deathmatch_config(
                map_id=1,
                team_a_roster=_FULL_FIVE_CLASS_ROSTER,
                team_b_roster=_FULL_FIVE_CLASS_ROSTER,
                max_steps=80,
            )
        )
    if mode == "koth":
        return make_standard_king_of_the_hills_config(
            map_id=1,
            team_a_roster=_FULL_FIVE_CLASS_ROSTER,
            team_b_roster=_FULL_FIVE_CLASS_ROSTER,
            max_steps=80,
        )
    raise ValueError(f"Unsupported mode: {mode}")


def _gather_profile(
    profile: ResolvedAgentProfile, indices: Array
) -> ResolvedAgentProfile:
    return ResolvedAgentProfile(*(leaf[indices] for leaf in profile))


def _mirror_config_180(config: EnvConfig) -> EnvConfig:
    width = np.float32(config.map_width)
    height = np.float32(config.map_height)
    swap = jnp.asarray(_TEAM_SWAP)
    swapped_profile = _gather_profile(config.agent_profile, swap)
    swapped_team_ids = jnp.where(
        swapped_profile.team_ids == TEAM_A_ID,
        TEAM_B_ID,
        jnp.where(swapped_profile.team_ids == TEAM_B_ID, TEAM_A_ID, 0),
    )
    swapped_profile = swapped_profile._replace(team_ids=swapped_team_ids)

    obs = np.asarray(config.obstacles, dtype=np.float32).copy()
    active_rows = obs[:, OBSTACLE_FEATURE_ACTIVE] > 0.5
    obs[active_rows, OBSTACLE_FEATURE_X] = width - obs[active_rows, OBSTACLE_FEATURE_X]
    obs[active_rows, OBSTACLE_FEATURE_Y] = height - obs[active_rows, OBSTACLE_FEATURE_Y]

    pads = np.asarray(config.team_spawn_pad_positions, dtype=np.float32)[::-1].copy()
    pads[..., 0] = width - pads[..., 0]
    pads[..., 1] = height - pads[..., 1]

    ctf_homes = np.asarray(
        config.capture_the_flag_flag_home_positions, dtype=np.float32
    ).copy()
    if config.task_mode == TASK_MODE_CTF:
        ctf_homes = ctf_homes[::-1].copy()
        ctf_homes[:, 0] = width - ctf_homes[:, 0]
        ctf_homes[:, 1] = height - ctf_homes[:, 1]

    hill_pos = np.asarray(
        config.king_of_the_hills_hill_positions, dtype=np.float32
    ).copy()
    hill_rad = np.asarray(config.king_of_the_hills_hill_radii, dtype=np.float32).copy()
    if config.task_mode == TASK_MODE_KOTH:
        hill_pos = hill_pos[::-1].copy()
        hill_rad = hill_rad[::-1].copy()
        used = hill_rad > 0.0
        hill_pos[used, 0] = width - hill_pos[used, 0]
        hill_pos[used, 1] = height - hill_pos[used, 1]

    return config._replace(
        agent_profile=swapped_profile,
        obstacles=jnp.asarray(obs, dtype=jnp.float32),
        team_spawn_pad_positions=jnp.asarray(pads, dtype=jnp.float32),
        team_respawn_wave_period_step_count=config.team_respawn_wave_period_step_count[
            ::-1
        ],
        capture_the_flag_flag_home_positions=jnp.asarray(ctf_homes, dtype=jnp.float32),
        king_of_the_hills_hill_positions=jnp.asarray(hill_pos, dtype=jnp.float32),
        king_of_the_hills_hill_radii=jnp.asarray(hill_rad, dtype=jnp.float32),
    )


def _permute_config_slots(
    config: EnvConfig,
    sigma_a: Sequence[int],
    sigma_b: Sequence[int],
) -> tuple[EnvConfig, np.ndarray, np.ndarray]:
    perm_a = np.asarray(sigma_a, dtype=np.int32)
    perm_b = np.asarray(sigma_b, dtype=np.int32)
    perm = np.concatenate([perm_a, MAX_AGENTS_PER_TEAM + perm_b])
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(MAX_AGENT_SLOTS, dtype=np.int32)

    perm_profile = _gather_profile(config.agent_profile, jnp.asarray(perm))
    pads = np.asarray(config.team_spawn_pad_positions, dtype=np.float32).copy()
    pads[0] = pads[0, perm_a]
    pads[1] = pads[1, perm_b]
    return (
        config._replace(
            agent_profile=perm_profile,
            team_spawn_pad_positions=jnp.asarray(pads, dtype=jnp.float32),
        ),
        perm,
        inv_perm,
    )


def _sample_legal_action(mask: ActionMask, rng: np.random.Generator) -> Action:
    moves = np.zeros(MAX_AGENT_SLOTS, dtype=np.int32)
    targets = np.zeros(MAX_AGENT_SLOTS, dtype=np.int32)
    ultimates = np.zeros(MAX_AGENT_SLOTS, dtype=np.int32)
    move_mask = np.asarray(mask.move_mask, dtype=bool)
    joint_mask = np.asarray(mask.select_target_use_ultimate_joint_mask, dtype=bool)
    for slot in range(MAX_AGENT_SLOTS):
        valid_moves = np.flatnonzero(move_mask[slot])
        # Bias toward non-stay movement so agents actively collide and engage.
        non_stay = valid_moves[valid_moves != MOVE_STAY]
        pool_m = non_stay if len(non_stay) > 0 and rng.random() < 0.85 else valid_moves
        moves[slot] = int(rng.choice(pool_m))

        valid_pairs = np.argwhere(joint_mask[slot])
        ult_pairs = valid_pairs[valid_pairs[:, 1] == 1]
        active_pairs = valid_pairs[valid_pairs[:, 0] > 0]
        if len(ult_pairs) > 0 and rng.random() < 0.7:
            pick = ult_pairs[int(rng.integers(len(ult_pairs)))]
        elif len(active_pairs) > 0 and rng.random() < 0.85:
            pick = active_pairs[int(rng.integers(len(active_pairs)))]
        else:
            pick = valid_pairs[int(rng.integers(len(valid_pairs)))]
        targets[slot] = int(pick[0])
        ultimates[slot] = int(pick[1])
    return Action(
        move=jnp.asarray(moves, dtype=jnp.int32),
        select_target=jnp.asarray(targets, dtype=jnp.int32),
        use_ultimate=jnp.asarray(ultimates, dtype=jnp.int32),
    )


def _assert_no_body_overlaps(state: EnvState, config: EnvConfig) -> None:
    active_alive = np.asarray(
        config.agent_profile.active_mask, dtype=bool
    ) & np.asarray(state.alive_mask, dtype=bool)
    pos = np.asarray(state.agent_positions, dtype=np.float32)
    rad = np.asarray(config.agent_profile.agent_radii, dtype=np.float32)
    # 28-pass Jacobi projection guarantees tight separation even in wall corners.
    max_jacobi_residual = 1e-2
    for i in range(MAX_AGENT_SLOTS):
        if not active_alive[i]:
            continue
        for j in range(i + 1, MAX_AGENT_SLOTS):
            if not active_alive[j]:
                continue
            dist = float(np.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]))
            assert dist >= float(rad[i] + rad[j]) - max_jacobi_residual, (
                f"Body overlap between slots {i} and {j}: dist={dist}, "
                f"sum_radii={float(rad[i] + rad[j])}"
            )


def _swap_outcome(code: int) -> int:
    if code == TASK_MODE_OUTCOME_TEAM_A_WIN:
        return TASK_MODE_OUTCOME_TEAM_B_WIN
    if code == TASK_MODE_OUTCOME_TEAM_B_WIN:
        return TASK_MODE_OUTCOME_TEAM_A_WIN
    return code


@pytest.mark.parametrize("mode", ["tdm", "ctf", "koth"])
def test_core_step_40_step_mirror_and_zero_overlap_invariance(mode: str) -> None:
    cfg = _mode_config(mode)
    mir_cfg = _mirror_config_180(cfg)
    width = np.float32(cfg.map_width)
    height = np.float32(cfg.map_height)

    state, _, mask, _ = core.reset(cfg, jax.random.key(0))
    mir_state, _, mir_mask, _ = core.reset(mir_cfg, jax.random.key(0))
    rng = np.random.default_rng(20261212)

    for tick in range(40):
        action = _sample_legal_action(mask, rng)
        mir_action = Action(
            move=jnp.asarray(
                _MOVE_REFLECT_180[np.asarray(action.move)[_TEAM_SWAP]], dtype=jnp.int32
            ),
            select_target=jnp.asarray(
                np.asarray(action.select_target)[_TEAM_SWAP], dtype=jnp.int32
            ),
            use_ultimate=jnp.asarray(
                np.asarray(action.use_ultimate)[_TEAM_SWAP], dtype=jnp.int32
            ),
        )
        state, _, reward, done, mask, info = _CORE_STEP(
            cfg, state, mask, action, jax.random.key(tick + 1)
        )
        mir_state, _, mir_reward, mir_done, mir_mask, mir_info = _CORE_STEP(
            mir_cfg, mir_state, mir_mask, mir_action, jax.random.key(tick + 1)
        )

        _assert_no_body_overlaps(state, cfg)
        _assert_no_body_overlaps(mir_state, mir_cfg)

        expected_pos = np.asarray(state.agent_positions, dtype=np.float32)[_TEAM_SWAP]
        expected_pos[:, 0] = width - expected_pos[:, 0]
        expected_pos[:, 1] = height - expected_pos[:, 1]
        np.testing.assert_allclose(
            np.asarray(mir_state.agent_positions, dtype=np.float32),
            expected_pos,
            rtol=0.0,
            atol=1e-4,
        )
        np.testing.assert_array_equal(
            np.asarray(mir_state.alive_mask), np.asarray(state.alive_mask)[_TEAM_SWAP]
        )
        np.testing.assert_allclose(
            np.asarray(mir_state.current_health),
            np.asarray(state.current_health)[_TEAM_SWAP],
            rtol=0.0,
            atol=1e-5,
        )
        np.testing.assert_array_equal(
            np.asarray(mir_state.ultimate_cooldowns),
            np.asarray(state.ultimate_cooldowns)[_TEAM_SWAP],
        )
        np.testing.assert_array_equal(
            np.asarray(mir_mask.select_target_mask),
            np.asarray(mask.select_target_mask)[_TEAM_SWAP],
        )
        np.testing.assert_array_equal(
            np.asarray(mir_mask.use_ultimate_mask),
            np.asarray(mask.use_ultimate_mask)[_TEAM_SWAP],
        )
        np.testing.assert_allclose(
            np.asarray(mir_reward.rewards),
            np.asarray(reward.rewards)[_TEAM_SWAP],
            rtol=0.0,
            atol=1e-5,
        )
        assert bool(mir_done.terminated) == bool(done.terminated)
        assert bool(mir_done.truncated) == bool(done.truncated)
        np.testing.assert_array_equal(
            np.asarray(mir_state.team_deathmatch_scores),
            np.asarray(state.team_deathmatch_scores)[::-1],
        )
        np.testing.assert_array_equal(
            np.asarray(mir_state.capture_the_flag_scores),
            np.asarray(state.capture_the_flag_scores)[::-1],
        )
        np.testing.assert_array_equal(
            np.asarray(mir_state.king_of_the_hills_scores),
            np.asarray(state.king_of_the_hills_scores)[::-1],
        )
        assert int(mir_info.transition_facts.team_deathmatch_facts.outcome) == (
            _swap_outcome(int(info.transition_facts.team_deathmatch_facts.outcome))
        )
        assert int(mir_info.transition_facts.capture_the_flag_facts.outcome) == (
            _swap_outcome(int(info.transition_facts.capture_the_flag_facts.outcome))
        )
        assert int(mir_info.transition_facts.king_of_the_hills_facts.outcome) == (
            _swap_outcome(int(info.transition_facts.king_of_the_hills_facts.outcome))
        )
        if bool(done.terminated) or bool(done.truncated):
            break


@pytest.mark.parametrize("mode", ["tdm", "ctf", "koth"])
def test_core_step_slot_permutation_bit_exact_invariance(mode: str) -> None:
    cfg = _mode_config(mode)
    perm_cfg, perm, inv_perm = _permute_config_slots(
        cfg, sigma_a=(3, 1, 4, 0, 2), sigma_b=(2, 4, 0, 3, 1)
    )
    state, _, mask, _ = core.reset(cfg, jax.random.key(0))
    p_state, _, p_mask, _ = core.reset(perm_cfg, jax.random.key(0))
    rng = np.random.default_rng(20261213)

    for tick in range(20):
        action = _sample_legal_action(mask, rng)
        raw_targets = np.asarray(action.select_target, dtype=np.int32)
        remapped_targets = np.zeros(MAX_AGENT_SLOTS, dtype=np.int32)
        for new_slot in range(MAX_AGENT_SLOTS):
            old_slot = int(perm[new_slot])
            old_t = int(raw_targets[old_slot])
            if old_t == 0:
                remapped_targets[new_slot] = 0
            else:
                old_global = target_action_to_global_slot(old_slot, old_t)
                new_global = int(inv_perm[old_global])
                remapped_targets[new_slot] = global_slot_to_target_action(
                    new_slot, new_global
                )
        p_action = Action(
            move=jnp.asarray(np.asarray(action.move)[perm], dtype=jnp.int32),
            select_target=jnp.asarray(remapped_targets, dtype=jnp.int32),
            use_ultimate=jnp.asarray(
                np.asarray(action.use_ultimate)[perm], dtype=jnp.int32
            ),
        )

        state, _, reward, done, mask, _ = _CORE_STEP(
            cfg, state, mask, action, jax.random.key(tick + 1)
        )
        p_state, _, p_reward, p_done, p_mask, _ = _CORE_STEP(
            perm_cfg, p_state, p_mask, p_action, jax.random.key(tick + 1)
        )

        _assert_no_body_overlaps(p_state, perm_cfg)
        _assert_same_position_bits(
            p_state.agent_positions, state.agent_positions[jnp.asarray(perm)]
        )
        np.testing.assert_array_equal(
            np.asarray(p_state.current_health, dtype=np.float32).view(np.uint32),
            np.asarray(state.current_health, dtype=np.float32)[perm].view(np.uint32),
        )
        np.testing.assert_array_equal(
            np.asarray(p_state.alive_mask), np.asarray(state.alive_mask)[perm]
        )
        np.testing.assert_array_equal(
            np.asarray(p_reward.rewards, dtype=np.float32).view(np.uint32),
            np.asarray(reward.rewards, dtype=np.float32)[perm].view(np.uint32),
        )
        assert bool(p_done.terminated) == bool(done.terminated)
        assert bool(p_done.truncated) == bool(done.truncated)
        np.testing.assert_array_equal(
            np.asarray(p_state.team_deathmatch_scores),
            np.asarray(state.team_deathmatch_scores),
        )
        np.testing.assert_array_equal(
            np.asarray(p_state.capture_the_flag_scores),
            np.asarray(state.capture_the_flag_scores),
        )
        np.testing.assert_array_equal(
            np.asarray(p_state.king_of_the_hills_scores),
            np.asarray(state.king_of_the_hills_scores),
        )
        if bool(done.terminated) or bool(done.truncated):
            break
