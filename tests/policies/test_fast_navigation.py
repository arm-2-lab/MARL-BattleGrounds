"""Contracts checked for policies.fast_navigation:
- build_fast_navigation_tables validates inputs (empty configs, candidate count,
  mismatched sizes, duplicate obstacle tables) and stores purely numeric array
  leaves compatible with freeze_variables, with float16 walks by default.
- empty_fast_navigation_tables never matches any map, including an obstacle-free
  map, while real obstacle-free maps match inside built tables with center_nodes
  equal to -1.
- load_fast_navigation_tables caches atomically by content hash, reloads
  bit-identical arrays on hit, rebuilds and saves again over a damaged archive, says
  on standard error that it builds, and gives the built tables with one warning when
  the folder cannot be written.
- find_map matches strictly by observed obstacle content (zero map-ID lookup)
  and rejects perturbed or unseen obstacle tables.
- route and choose_fast_move navigate around rotated walls, wedges and central
  pillars without corner-wedging, respect action_mask.move_mask and zero-intent
  Stay requests, escape blocked retreats via the map's nearest graph node to
  center, and fall back cleanly on unseen maps.
- choose_fast_body_move routes around observed stationary bodies masked by
  body_mask, ignores unmasked rows, and escapes existing overlap without
  deepening it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marl_battlegrounds.core.axis_mappings import (
    UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY,
)
from marl_battlegrounds.core.env import reset as core_reset
from marl_battlegrounds.core.geometry import project_movement_with_geometry
from marl_battlegrounds.core.types import (
    AGENT_FEATURE_EFFECTIVE_MOVEMENT_SPEED,
    AGENT_FEATURE_RADIUS,
    AGENT_FEATURE_X,
    AGENT_FEATURE_Y,
    CONTEXT_FEATURE_MAP_HEIGHT,
    CONTEXT_FEATURE_MAP_WIDTH,
    MAX_AGENT_SLOTS,
    OBSTACLE_TYPE_PILLAR,
    OBSTACLE_TYPE_WALL,
    ActionMask,
    EnvConfig,
    Observation,
)
from marl_battlegrounds.environment import make
from marl_battlegrounds.evaluation.policy_execution import freeze_variables
from marl_battlegrounds.policies.fast_navigation import (
    FastNavigationTables,
    build_fast_navigation_tables,
    choose_fast_body_move,
    choose_fast_move,
    empty_fast_navigation_tables,
    fast_navigation_tables_identity,
    find_map,
    load_fast_navigation_tables,
    route,
)
from marl_battlegrounds.policies.route_field import BODY_RADIUS


def _base_config_and_obs() -> tuple[EnvConfig, Observation, ActionMask]:
    env = make("tdm", map_id=0, balance_spawn_locations=False)
    cfg = env._default_config  # pyright: ignore[reportPrivateUsage]
    assert cfg is not None
    _, obs_batch, mask_batch, _ = core_reset(cfg, jax.random.PRNGKey(0))

    def _first(leaf: jax.Array) -> jax.Array:
        return leaf[0]

    obs = jax.tree.map(_first, obs_batch)
    mask = jax.tree.map(_first, mask_batch)
    return cfg, obs, mask


def _config_with_obstacles(base: EnvConfig, rows: list[list[float]]) -> EnvConfig:
    obs = np.zeros((32, 8), dtype=np.float32)
    for idx, row in enumerate(rows):
        obs[idx] = row
    return base._replace(obstacles=jnp.asarray(obs, dtype=jnp.float32))


def _actor_obs(
    base_obs: Observation,
    base_mask: ActionMask,
    origin: tuple[float, float] | np.ndarray,
    obstacles: jax.Array,
    *,
    speed: float = 0.35,
    move_mask: jax.Array | None = None,
) -> tuple[Observation, ActionMask]:
    sf = (
        base_obs.self_features.at[AGENT_FEATURE_X]
        .set(float(origin[0]))
        .at[AGENT_FEATURE_Y]
        .set(float(origin[1]))
        .at[AGENT_FEATURE_RADIUS]
        .set(BODY_RADIUS)
        .at[AGENT_FEATURE_EFFECTIVE_MOVEMENT_SPEED]
        .set(speed)
    )
    ctx = (
        base_obs.context_features.at[CONTEXT_FEATURE_MAP_WIDTH]
        .set(20.0)
        .at[CONTEXT_FEATURE_MAP_HEIGHT]
        .set(10.0)
    )
    obs = base_obs._replace(
        self_features=sf, context_features=ctx, map_obstacle_features=obstacles
    )
    resolved_mask = jnp.ones((9,), dtype=jnp.bool_) if move_mask is None else move_mask
    return obs, base_mask._replace(move_mask=resolved_mask)


@jax.jit
def _step_core_jax(
    pos: jax.Array, move_id: jax.Array, speed: jax.Array, obstacles: jax.Array
) -> jax.Array:
    dirs = UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY
    delta = dirs[move_id] * speed
    positions = jnp.zeros((MAX_AGENT_SLOTS, 2), dtype=jnp.float32).at[0].set(pos)
    deltas = jnp.zeros((MAX_AGENT_SLOTS, 2), dtype=jnp.float32).at[0].set(delta)
    radii = jnp.full((MAX_AGENT_SLOTS,), BODY_RADIUS, dtype=jnp.float32)
    active = jnp.zeros((MAX_AGENT_SLOTS,), dtype=jnp.bool_).at[0].set(True)
    no_bodies = jnp.zeros((MAX_AGENT_SLOTS,), dtype=jnp.bool_)
    projected = project_movement_with_geometry(
        positions,
        radii,
        deltas,
        active,
        active,
        20.0,
        10.0,
        obstacles,
        no_bodies,
        no_bodies,
        agent_agent_overlap_projection_passes=0,
        collision_projection_passes=4,
    )
    return projected[0]


def _step_core(
    pos: np.ndarray, move_id: int, speed: float, obstacles: jax.Array
) -> np.ndarray:
    out = cast(
        jax.Array,
        _step_core_jax(
            jnp.asarray(pos, dtype=jnp.float32),
            jnp.int32(move_id),
            jnp.float32(speed),
            obstacles,
        ),
    )
    return np.asarray(out, dtype=np.float32)


def test_build_validation_and_freeze_variables() -> None:
    base, _, _ = _base_config_and_obs()
    empty = _config_with_obstacles(base, [])
    pillar = _config_with_obstacles(
        base, [[OBSTACLE_TYPE_PILLAR, 10.0, 5.0, 1.5, 0.0, 0.0, 0.0, 1.0]]
    )

    with pytest.raises(ValueError, match="at least one map"):
        build_fast_navigation_tables([])
    with pytest.raises(ValueError, match="candidates_per_cell"):
        build_fast_navigation_tables([pillar], candidates_per_cell=0)
    with pytest.raises(ValueError, match="share an obstacle table"):
        build_fast_navigation_tables([pillar, pillar])
    with pytest.raises(ValueError, match="one size"):
        build_fast_navigation_tables([pillar, pillar._replace(map_width=24.0)])
    with pytest.raises(ValueError, match="candidates_per_cell"):
        empty_fast_navigation_tables(candidates_per_cell=0)
    with pytest.raises(ValueError, match="whole multiples"):
        empty_fast_navigation_tables(map_width=20.1)

    tables = build_fast_navigation_tables([empty, pillar])
    assert tables.walks.dtype == jnp.float16
    assert int(tables.center_nodes[0]) == -1
    assert int(tables.center_nodes[1]) >= 0
    frozen = freeze_variables(tables)
    assert len(jax.tree.leaves(frozen)) == len(jax.tree.leaves(tables))


def test_find_map_handles_obstacle_free_maps_and_sentinel() -> None:
    base, _, _ = _base_config_and_obs()
    empty = _config_with_obstacles(base, [])
    pillar = _config_with_obstacles(
        base, [[OBSTACLE_TYPE_PILLAR, 10.0, 5.0, 1.5, 0.0, 0.0, 0.0, 1.0]]
    )
    unseen = _config_with_obstacles(
        base, [[OBSTACLE_TYPE_PILLAR, 6.0, 5.0, 1.0, 0.0, 0.0, 0.0, 1.0]]
    )

    tables = build_fast_navigation_tables([empty, pillar])
    sentinel = empty_fast_navigation_tables()

    row0, known0 = find_map(tables, empty.obstacles)
    row1, known1 = find_map(tables, pillar.obstacles)
    _, known_unseen = find_map(tables, unseen.obstacles)
    _, known_sentinel_empty = find_map(sentinel, empty.obstacles)
    _, known_sentinel_pillar = find_map(sentinel, pillar.obstacles)

    assert bool(known0) and int(row0) == 0
    assert bool(known1) and int(row1) == 1
    assert not bool(known_unseen)
    assert not bool(known_sentinel_empty)
    assert not bool(known_sentinel_pillar)


def test_disk_cache_round_trip_and_rebuild_of_a_damaged_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, _, _ = _base_config_and_obs()
    pillar = _config_with_obstacles(
        base, [[OBSTACLE_TYPE_PILLAR, 10.0, 5.0, 1.5, 0.0, 0.0, 0.0, 1.0]]
    )
    first = load_fast_navigation_tables([pillar], cache_dir=tmp_path)
    archive = tmp_path / f"{fast_navigation_tables_identity([pillar])}.npz"
    assert "once" in capsys.readouterr().err
    whole = archive.read_bytes()

    def loads_the_same() -> None:
        again = load_fast_navigation_tables([pillar], cache_dir=tmp_path)
        for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(again), strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    loads_the_same()
    assert capsys.readouterr().err == ""
    with np.load(archive) as stored:
        payload = {k: stored[k].copy() for k in stored.files}
    payload["center_nodes"] = payload["center_nodes"] + np.int16(1)
    np.savez(archive, **payload)  # pyright: ignore[reportArgumentType]
    changed = archive.read_bytes()
    del payload["walks"]
    np.savez(archive, **payload)  # pyright: ignore[reportArgumentType]
    np.save(tmp_path / "one.npy", np.zeros(2))
    array = (tmp_path / "one.npy").read_bytes()
    (tmp_path / "one.npy").unlink()
    # A compression method that zipfile does not know, in the central directory.
    at = whole.index(b"PK\x01\x02") + 10
    unknown = whole[:at] + b"\x63\x00" + whole[at + 2 :]
    for damaged in (
        unknown,
        changed,
        archive.read_bytes(),
        whole[:1000],
        b"",
        b"no archive",
        array,
    ):
        archive.write_bytes(damaged)
        loads_the_same()
        assert "once" in capsys.readouterr().err
        loads_the_same()
        assert capsys.readouterr().err == ""
    assert [path.name for path in tmp_path.iterdir()] == [archive.name]


def test_tables_work_without_a_writable_cache_folder(tmp_path: Path) -> None:
    base, _, _ = _base_config_and_obs()
    pillar = _config_with_obstacles(
        base, [[OBSTACLE_TYPE_PILLAR, 10.0, 5.0, 1.5, 0.0, 0.0, 0.0, 1.0]]
    )
    first = load_fast_navigation_tables([pillar], cache_dir=tmp_path / "saved")
    closed = tmp_path / "closed"
    closed.mkdir()
    (tmp_path / "file").write_text("not a folder")
    closed.chmod(0o555)
    try:
        # An administrator may write into any folder, but never below a file.
        folders = [] if os.geteuid() == 0 else [closed, closed / "child"]
        for folder in (*folders, tmp_path / "file" / "child"):
            with pytest.warns(UserWarning, match="could not be saved"):
                tables = load_fast_navigation_tables([pillar], cache_dir=folder)
            for a, b in zip(
                jax.tree.leaves(first), jax.tree.leaves(tables), strict=True
            ):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    finally:
        closed.chmod(0o755)


def test_choose_fast_move_navigates_rotated_wedge_and_pillar_escape() -> None:
    base, base_obs, base_mask = _base_config_and_obs()
    wedge = _config_with_obstacles(
        base,
        [
            [OBSTACLE_TYPE_WALL, 16.0, 8.9, 0.0, 3.0, 0.4, -np.pi / 4.0, 1.0],
            [OBSTACLE_TYPE_WALL, 10.0, 5.0, 0.0, 0.5, 5.0, 0.35, 1.0],
        ],
    )
    center_pillar = _config_with_obstacles(
        base, [[OBSTACLE_TYPE_PILLAR, 10.0, 5.0, 1.5, 0.0, 0.0, 0.0, 1.0]]
    )
    tables = build_fast_navigation_tables([wedge, center_pillar])
    move_jit = jax.jit(choose_fast_move)

    def _run_move(
        obs_in: Observation,
        mask_in: ActionMask,
        direction: jax.Array,
        approach: bool,
        *,
        tbl: FastNavigationTables = tables,
    ) -> int:
        out = cast(
            jax.Array,
            move_jit(tbl, obs_in, mask_in, direction, approach=jnp.bool_(approach)),
        )
        return int(out)

    # Approach from inside the -45 deg wedge to the far corner of the map.
    pos = np.array([17.5, 9.2], dtype=np.float32)
    goal = np.array([3.0, 2.0], dtype=np.float32)
    reached = False
    for _ in range(160):
        if np.linalg.norm(goal - pos) <= 0.6:
            reached = True
            break
        obs, mask = _actor_obs(base_obs, base_mask, pos, wedge.obstacles)
        mid = _run_move(
            obs, mask, jnp.asarray(goal - pos, dtype=jnp.float32), approach=True
        )
        pos = _step_core(pos, mid, 0.35, wedge.obstacles)
    assert reached

    # Retreat flush against a wall slides smoothly along the tangent toward
    # center_node (y ~ 7.2 for the central pillar), while a 90-degree dead
    # corner holds Stay with 0 oscillation.
    pos_wall = np.array([19.5, 9.0], dtype=np.float32)
    start_wall = pos_wall.copy()
    for _ in range(12):
        obs, mask = _actor_obs(base_obs, base_mask, pos_wall, center_pillar.obstacles)
        mid = _run_move(
            obs, mask, jnp.asarray([1.0, 0.0], dtype=jnp.float32), approach=False
        )
        pos_wall = _step_core(pos_wall, mid, 0.35, center_pillar.obstacles)
    assert float(np.linalg.norm(pos_wall - start_wall)) > 1.2

    obs_corner, mask_corner = _actor_obs(
        base_obs, base_mask, (19.5, 9.5), center_pillar.obstacles
    )
    assert (
        _run_move(
            obs_corner,
            mask_corner,
            jnp.asarray([1.0, 1.0], dtype=jnp.float32),
            approach=False,
        )
        == 0
    )

    # Approaching a goal inside a central pillar stops cleanly at the pillar
    # rim rather than repeatedly spamming into the obstacle.
    pos_p = np.array([6.0, 5.0], dtype=np.float32)
    pillar_goal = np.array([10.0, 5.0], dtype=np.float32)
    moves_p: list[int] = []
    for _ in range(25):
        obs, mask = _actor_obs(base_obs, base_mask, pos_p, center_pillar.obstacles)
        mid = _run_move(
            obs,
            mask,
            jnp.asarray(pillar_goal - pos_p, dtype=jnp.float32),
            approach=True,
        )
        moves_p.append(mid)
        pos_p = _step_core(pos_p, mid, 0.35, center_pillar.obstacles)
    assert moves_p[-1] == 0
    assert float(np.linalg.norm(pillar_goal - pos_p)) < 2.6

    # Zero-intent Stay and move_mask legality.
    obs, mask = _actor_obs(base_obs, base_mask, (5.0, 5.0), wedge.obstacles)
    assert (
        _run_move(obs, mask, jnp.asarray([0.0, 0.0], dtype=jnp.float32), approach=True)
        == 0
    )
    only_south = jnp.zeros((9,), dtype=jnp.bool_).at[0].set(True).at[5].set(True)
    obs_m, mask_m = _actor_obs(
        base_obs, base_mask, (5.0, 5.0), wedge.obstacles, move_mask=only_south
    )
    assert (
        _run_move(
            obs_m, mask_m, jnp.asarray([0.0, 4.0], dtype=jnp.float32), approach=True
        )
        == 5
    )

    # Unseen map fallback navigates straight without crashing (approach and retreat).
    sentinel = empty_fast_navigation_tables()
    obs_u, mask_u = _actor_obs(base_obs, base_mask, (2.0, 5.0), wedge.obstacles)
    r_u = route(
        sentinel,
        jnp.int32(0),
        jnp.bool_(False),
        jnp.asarray([2.0, 5.0], dtype=jnp.float32),
        jnp.asarray([6.0, 5.0], dtype=jnp.float32),
        wedge.obstacles,
        jnp.asarray([20.0, 10.0], dtype=jnp.float32),
    )
    np.testing.assert_allclose(np.asarray(r_u.waypoint), [6.0, 5.0], atol=1e-5)
    move_u = _run_move(
        obs_u,
        mask_u,
        jnp.asarray([4.0, 0.0], dtype=jnp.float32),
        approach=True,
        tbl=sentinel,
    )
    assert move_u != 0
    move_u_retreat = _run_move(
        obs_u,
        mask_u,
        jnp.asarray([-1.0, 0.0], dtype=jnp.float32),
        approach=False,
        tbl=sentinel,
    )
    assert move_u_retreat != 0

    # Odd candidates_per_cell (e.g. K=5) pads cleanly inside chunked scan.
    odd_tables = build_fast_navigation_tables([wedge], candidates_per_cell=5)
    r_odd = route(
        odd_tables,
        jnp.int32(0),
        jnp.bool_(True),
        jnp.asarray([6.0, 5.0], dtype=jnp.float32),
        jnp.asarray([14.0, 5.0], dtype=jnp.float32),
        wedge.obstacles,
        jnp.asarray([20.0, 10.0], dtype=jnp.float32),
    )
    assert np.isfinite(float(r_odd.length))

    # vmap over find_map matches exact layouts and rejects slight perturbations.
    batch_obs = jnp.stack(
        [
            center_pillar.obstacles,
            wedge.obstacles,
            wedge.obstacles.at[0, 1].add(jnp.float32(1e-2)),
        ]
    )

    def _find_one(ob: jax.Array) -> tuple[jax.Array, jax.Array]:
        return find_map(tables, ob)

    rows_v, known_v = jax.vmap(_find_one)(batch_obs)
    np.testing.assert_array_equal(np.asarray(known_v), [True, True, False])
    np.testing.assert_array_equal(np.asarray(rows_v)[:2], [1, 0])


def test_choose_fast_body_move_bypasses_masked_bodies_only() -> None:
    base, base_obs, base_mask = _base_config_and_obs()
    empty = _config_with_obstacles(base, [])
    tables = build_fast_navigation_tables([empty])

    obs, mask = _actor_obs(base_obs, base_mask, (5.0, 5.0), empty.obstacles, speed=0.35)
    goal = jnp.asarray([10.0, 5.0], dtype=jnp.float32)

    # Place a stationary blocker directly East at (6.0, 5.0), radius 0.5.
    bodies = jnp.zeros((10, base_obs.self_features.shape[0]), dtype=jnp.float32)
    bodies = (
        bodies.at[0, AGENT_FEATURE_X]
        .set(6.0)
        .at[0, AGENT_FEATURE_Y]
        .set(5.0)
        .at[0, AGENT_FEATURE_RADIUS]
        .set(0.5)
    )
    masked_on = jnp.zeros((10,), dtype=jnp.bool_).at[0].set(True)
    masked_off = jnp.zeros((10,), dtype=jnp.bool_)

    # With blocker masked ON, East (move 3) collides so the bot sidesteps (NE/SE).
    east_id = int(
        jnp.argmax(
            UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY[1:]
            @ jnp.asarray([1.0, 0.0], dtype=jnp.float32)
        )
        + 1
    )
    move_avoid = int(choose_fast_body_move(tables, obs, mask, goal, bodies, masked_on))
    move_unmasked = int(
        choose_fast_body_move(tables, obs, mask, goal, bodies, masked_off)
    )
    assert move_unmasked == east_id
    assert move_avoid != east_id and move_avoid != 0

    # Existing overlap at (5.6, 5.0): must finish farther from blocker, not deepen.
    bodies_ov = bodies.at[0, AGENT_FEATURE_X].set(5.6)
    move_esc = int(choose_fast_body_move(tables, obs, mask, goal, bodies_ov, masked_on))
    dirs = np.asarray(UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY)
    end = np.array([5.0, 5.0]) + 0.35 * dirs[move_esc]
    assert np.linalg.norm(end - np.array([5.6, 5.0])) > 0.6

    # Deep overlap at (5.1, 5.0) (start_dist=0.1 < step=0.35): East would pass
    # straight through the blocker's center and must NOT be selected as clear.
    bodies_deep = bodies.at[0, AGENT_FEATURE_X].set(5.1)
    move_deep = int(
        choose_fast_body_move(tables, obs, mask, goal, bodies_deep, masked_on)
    )
    assert move_deep != east_id
    end_deep = np.array([5.0, 5.0]) + 0.35 * dirs[move_deep]
    assert np.linalg.norm(end_deep - np.array([5.1, 5.0])) > 0.1

    # Passing only one of body_features or body_mask raises ValueError.
    with pytest.raises(ValueError, match="body_features and body_mask"):
        choose_fast_move(
            tables,
            obs,
            mask,
            jnp.asarray([2.0, 0.0], dtype=jnp.float32),
            approach=True,
            body_features=bodies,
        )
    with pytest.raises(ValueError, match="body_features and body_mask"):
        choose_fast_move(
            tables,
            obs,
            mask,
            jnp.asarray([2.0, 0.0], dtype=jnp.float32),
            approach=True,
            body_mask=masked_on,
        )

    # Two touching teammates at (5.0, 5.0) and (5.0, 6.0): choose_fast_move heading
    # NE toward (7.0, 7.0) must slide East rather than colliding into the ally.
    allies = obs.ally_unit_features
    allies = (
        allies.at[1, AGENT_FEATURE_X]
        .set(5.0)
        .at[1, AGENT_FEATURE_Y]
        .set(6.0)
        .at[1, AGENT_FEATURE_RADIUS]
        .set(0.5)
    )
    obs_ally = obs._replace(
        ally_unit_features=allies,
        ally_visibility_mask=obs.ally_visibility_mask.at[1].set(True),
    )
    move_slide = int(
        choose_fast_move(
            tables,
            obs_ally,
            mask,
            jnp.asarray([2.0, 2.0], dtype=jnp.float32),
            approach=True,
        )
    )
    assert move_slide == east_id
