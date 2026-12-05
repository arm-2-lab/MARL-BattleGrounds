"""Plain JAX operations for core/_lane_solver.py, and solver scenes on the maps.

LaneOps implements WarpOps on float32 and bool arrays of shape (bodies, 32): one body a
row of 32 lanes, lane r holding obstacle row r. Its arithmetic is plain jnp, so callers
run it under jax.disable_jit, where every add, subtract and multiply rounds on its own,
as the kernel's do. Its settle stops each block of two games (20 rows) after the block's
first round that changes none of its bits, as the kernel's blocks do; a stopped block's
later rounds are computed and dropped. crowded_scenes builds the ten solver inputs of
many games: bodies clustered around a point, some exactly on another body's rim or an
obstacle's rim (offsets 0 to 1e-3), where rounding decides contacts; a quarter of the
games piled so tightly that a body has three or more pushes of one sign to sum, and some
pairs sharing one coordinate or both, where a zero difference picks the fallback
direction. probe_scenes builds the bots' move probe: eight bodies at one origin, half of
the origins on an obstacle's rim. lane_form lays games out with _solver_kernel._prepare,
as the kernel receives them, and runs the lane solver on them.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from marl_battlegrounds import tasks
from marl_battlegrounds.core import _lane_solver as lane
from marl_battlegrounds.core._solver_kernel import (
    BODY_FIELDS,
    FLAGS,
    ROW_FIELDS,
    WARPS_A_BLOCK,
    _prepare,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.core.axis_mappings import (
    UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY,
)

ROSTER = ("mage", "warrior", "hunter", "rogue", "priest")
OFFSETS = (0.0, 1e-7, -1e-7, 1e-6, -1e-6, 1e-5, 1e-3)
MOVEMENT = lane.Settings(1, 28, 4, False)
CHARGE = lane.Settings(1, 28, 1, True)
PROBE = lane.Settings(0, 4, 4, False)
type Scene = tuple[np.ndarray, ...]


class LaneOps(lane.WarpOps):
    def add(self, a: lane.Lanes, b: lane.Lanes) -> lane.Lanes:
        return a + b

    def sub(self, a: lane.Lanes, b: lane.Lanes) -> lane.Lanes:
        return a - b

    def mul(self, a: lane.Lanes, b: lane.Lanes) -> lane.Lanes:
        return a * b

    def div(self, a: lane.Lanes, b: lane.Lanes) -> lane.Lanes:
        return a / b

    def sqrt(self, a: lane.Lanes) -> lane.Lanes:
        return jnp.sqrt(a)

    def minimum(self, a: lane.Lanes, b: lane.Lanes) -> lane.Lanes:
        return jnp.minimum(a, b)

    def maximum(self, a: lane.Lanes, b: lane.Lanes) -> lane.Lanes:
        return jnp.maximum(a, b)

    def abs(self, a: lane.Lanes) -> lane.Lanes:
        return jnp.abs(a)

    def select(self, condition: lane.Lanes, a: lane.Lanes, b: lane.Lanes) -> lane.Lanes:
        return jnp.where(condition, a, b)

    def const(self, value: float) -> lane.Lanes:
        return jnp.float32(value)

    def to_float(self, a: lane.Lanes) -> lane.Lanes:
        return jnp.asarray(a, jnp.float32)

    def loop(
        self, count: int, step: Callable[[lane.Lanes], lane.Lanes], carry: lane.Lanes
    ) -> lane.Lanes:
        for _ in range(count):
            carry = step(carry)
        return carry

    def settle(
        self, count: int, step: Callable[[lane.Lanes], lane.Lanes], carry: lane.Lanes
    ) -> lane.Lanes:
        rows = int(np.shape(carry[0])[0])
        block = np.arange(rows) // WARPS_A_BLOCK
        moving = np.ones((rows + WARPS_A_BLOCK - 1) // WARPS_A_BLOCK, dtype=bool)
        for _ in range(count):
            if not moving.any():
                break
            new = step(carry)
            changed = np.zeros_like(moving)
            for old_value, new_value in zip(carry, new, strict=True):
                differ = np.asarray(old_value).view(np.uint32) != np.asarray(
                    new_value
                ).view(np.uint32)
                np.logical_or.at(changed, block, differ.any(axis=-1))
            keep = moving[block][:, None]
            carry = tuple(
                jnp.where(keep, b, a) for a, b in zip(carry, new, strict=True)
            )
            moving &= changed
        return carry

    def reduce_min(self, values: list[lane.Lanes]) -> lane.Lanes:
        return jnp.min(jnp.stack(values), axis=0)

    def shuffle(self, value: lane.Lanes, table: np.ndarray) -> lane.Lanes:
        value = jnp.asarray(value)
        if value.ndim == 0:
            return value
        return jnp.take_along_axis(value, np.broadcast_to(table, value.shape), axis=-1)

    def lane_flag(self, mask: np.ndarray) -> lane.Lanes:
        return jnp.asarray(mask, dtype=bool)

    def partners(self, value: lane.Lanes) -> list[lane.Lanes]:
        own = jnp.asarray(value)[..., 0]
        body = np.arange(own.shape[0])[:, None]
        index = body % lane.BODIES
        later = index <= lane.LANES
        source = np.where(
            lane.LANES < lane.SLOTS, body - index + lane.LANES + later, body
        )
        return [own[source]]

    def slots(self, like: lane.Lanes) -> list[lane.Lanes]:
        index = (np.arange(jnp.shape(like)[0]) % lane.BODIES)[:, None]
        return [jnp.asarray((lane.LANES < lane.SLOTS) & (index <= lane.LANES))]


@functools.cache
def maps() -> tuple[np.ndarray, np.ndarray]:
    configs = [
        tasks.make_standard_team_deathmatch_config(
            map_id=info.map_id, team_a_roster=ROSTER, team_b_roster=ROSTER
        )
        for info in tasks.list_tdm_maps()
    ]
    tables = np.stack([np.asarray(c.obstacles, np.float32) for c in configs])
    sizes = np.asarray([(c.map_width, c.map_height) for c in configs], np.float32)
    return tables, sizes


def _on_rim(
    rng: np.random.Generator, table: np.ndarray, radius: float, offset: float
) -> np.ndarray | None:
    active = np.flatnonzero((table[:, 7] == 1) & np.isin(table[:, 0], (1, 2)))
    if len(active) == 0:
        return None
    kind, x, y, pillar_radius, width, height, theta = table[rng.choice(active), :7]
    phi = rng.uniform(0, 2 * np.pi)
    turn = np.array([np.cos(phi), np.sin(phi)])
    if kind == 1:
        return np.array([x, y]) + (pillar_radius + radius + offset) * turn
    half = np.array([width / 2, height / 2])
    if rng.random() < 0.5:
        axis = int(rng.integers(0, 2))
        local = np.zeros(2)
        local[axis] = rng.choice([-1, 1]) * (half[axis] + radius + offset)
        local[1 - axis] = rng.uniform(-half[1 - axis], half[1 - axis])
    else:
        local = half * rng.choice([-1, 1], 2) + (radius + offset) * turn
    c, s = np.cos(theta), np.sin(theta)
    return np.array([x, y]) + np.array([[c, -s], [s, c]]) @ local


def crowded_scenes(games: int, seed: int) -> Scene:
    tables, sizes = maps()
    rng = np.random.default_rng(seed)
    which = rng.integers(0, len(tables), games)
    table, size = tables[which], sizes[which]
    radii = rng.uniform(0.3, 0.7, (games, 10)).astype(np.float32)
    piled = rng.random(games) < 0.25
    spread = np.where(piled, 0.4, rng.uniform(1.5, 4.0, games))
    centre = rng.random((games, 2)) * (size - 10) + 5
    positions = (
        centre[:, None] + rng.normal(size=(games, 10, 2)) * spread[:, None, None] / 2
    )
    for g in range(games):
        a, b, c, d = rng.choice(10, 4, replace=False)
        if rng.random() < 0.3:
            shared = slice(None) if rng.random() < 0.3 else int(rng.integers(0, 2))
            positions[g, d, shared] = positions[g, c, shared]
        if rng.random() < 0.3:
            gap = radii[g, a] + radii[g, b] + rng.choice(OFFSETS)
            phi = rng.uniform(0, 2 * np.pi)
            positions[g, b] = positions[g, a] + gap * np.array(
                [np.cos(phi), np.sin(phi)]
            )
        if rng.random() < 0.3:
            rim = _on_rim(rng, table[g], float(radii[g, a]), float(rng.choice(OFFSETS)))
            if rim is not None:
                positions[g, a] = rim
    low, high = radii[..., None] + 0.01, size[:, None] - radii[..., None] - 0.01
    positions = np.clip(positions, low, high).astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi, (games, 10))
    speed = rng.uniform(0.0, 1.0, (games, 10)) * (rng.random((games, 10)) < 0.9)
    deltas = np.stack([np.cos(angle), np.sin(angle)], -1) * speed[..., None]
    active = rng.random((games, 10)) < 0.95
    alive = rng.random((games, 10)) < 0.85
    always = active & alive & (rng.random((games, 10)) < 0.5)
    final = always | (active & alive & (rng.random((games, 10)) < 0.5))
    width, height = size[:, 0], size[:, 1]
    deltas = deltas.astype(np.float32)
    return (
        positions,
        radii,
        deltas,
        active,
        alive,
        width,
        height,
        table,
        always,
        final,
    )


def probe_scenes(calls: int, seed: int) -> Scene:
    tables, sizes = maps()
    rng = np.random.default_rng(seed)
    which = rng.integers(0, len(tables), calls)
    table, size = tables[which], sizes[which]
    radius = rng.uniform(0.3, 0.7, calls).astype(np.float32)
    speed = rng.uniform(0.02, 1.0, calls).astype(np.float32)
    origin = rng.random((calls, 2)) * (size - 2 * radius[:, None]) + radius[:, None]
    for i in range(calls // 2, calls):
        rim = _on_rim(rng, table[i], float(radius[i]), float(rng.choice(OFFSETS)))
        if rim is not None:
            origin[i] = rim
    directions = np.asarray(UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY[1:])
    positions = np.broadcast_to(origin[:, None], (calls, 10, 2)).astype(np.float32)
    deltas = np.zeros((calls, 10, 2), np.float32)
    deltas[:, :8] = directions * speed[:, None, None]
    active = np.broadcast_to(np.arange(10) < 8, (calls, 10))
    radii = np.broadcast_to(radius[:, None], (calls, 10))
    none = np.zeros((calls, 10), bool)
    width, height = size[:, 0], size[:, 1]
    return (positions, radii, deltas, active, active, width, height, table, none, none)


def lane_form(scene: Scene, settings: lane.Settings) -> jax.Array:
    body, rows = _prepare(*(jnp.asarray(a) for a in scene))
    lanes = (body.shape[1], lane.WARP)
    value = {
        n: jnp.broadcast_to(body[i][:, None], lanes) for i, n in enumerate(BODY_FIELDS)
    }
    fields = {n: rows[i] for i, n in enumerate(ROW_FIELDS)}
    row = lane.Row(**{n: (v != 0 if n in FLAGS else v) for n, v in fields.items()})
    x, y = lane.project(
        LaneOps(),
        value["x"],
        value["y"],
        value["radius"],
        value["dx"],
        value["dy"],
        value["enabled"] != 0,
        value["always"] != 0,
        value["final"] != 0,
        value["width"],
        value["height"],
        [row],
        settings,
    )
    return jnp.stack([x, y], axis=-1)
