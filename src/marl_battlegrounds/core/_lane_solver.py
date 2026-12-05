"""The contact solver in lane form: geometry.py's arithmetic, one obstacle row a lane.

core/_solver_kernel.py runs this solver inside one Mosaic GPU kernel, and the tests run
it with plain JAX operations (``LaneOps`` in tests/helpers/lane_solver_fixtures.py). It
repeats ``_project_geometry`` in core/geometry.py operation by operation through an
``ops`` object (``WarpOps``), so both give the same bits.

Layout. One game's body is a warp of 32 lanes, and lane r holds obstacle row r. Every
value about the body itself (position, radius, masks) is held, with the same bits, in
all 32 lanes. Reductions over the 32 rows, and over a body's nine partner slots, are
warp shuffles arranged to repeat geometry.py's arithmetic:

- a contact sum (``_sum_contact_corrections``) sorts by a merge-exchange network, one
  pass of disjoint comparators per shuffle, which yields the sorted values ``jnp.sort``
  yields; the two balanced trees are xor butterflies with the lower lane first, which
  adds the same pairs in the same order as ``_balanced_sum``;
- the minimum over rows (``_swept_fraction``) is a butterfly of minimums: the same value
  as ``jnp.min``, where only the sign of a zero result can differ, and no later step
  reads that sign (it is compared with 1 and used after ``max(..., 0)``);
- the AND over rows (``_static_positions_are_valid``) is a butterfly of ANDs.

Rounds stop early. Charge's recovery rounds and every substep's contact rounds run
through ``ops.settle``, which stops after the first round that leaves every value it
holds unchanged bit for bit. Within a substep a round is a pure function of the
positions, so such a round is a fixed point: every later round would return it
unchanged, and stopping there gives the fixed count's bits. The substeps themselves
always all run, because each one moves the bodies.

A body reads its partners through ``ops.partners``: slot s of body i holds body
s + (s >= i) of the same game, as geometry.py's ``_PAIR_INDEX`` orders them. Every pair
value is computed in both bodies' lanes from the same bits, first body minus second,
as geometry.py's pair table computes it once.

Two copies of the arithmetic. XLA's program for geometry.py decides the games' bits,
and rewriting that program would change XLA's fusion and therefore the bits. So this
copy exists beside geometry.py's. tests/core/test_lane_solver.py runs it with plain JAX
operations and requires geometry.py's results bit for bit, so an edit to one copy that
changes results on that test's scenes fails it until the other matches;
tests/core/test_gpu_solver_kernel.py compares the two routes on the card it runs on.
This module imports only JAX and NumPy, draws no randomness and changes no inputs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from marl_battlegrounds.core.geometry import (
    _STATIC_TRAVEL_MARGIN,  # pyright: ignore[reportPrivateUsage]
    GEOMETRY_EPSILON,
)
from marl_battlegrounds.core.types import (
    MAX_AGENT_SLOTS,
)

BODIES = MAX_AGENT_SLOTS
SLOTS = BODIES - 1
WARP = 32
LANES = np.arange(WARP)
# A value the solver computes on: a jax.Array in the tests' plain JAX operations and a
# Mosaic FragmentedArray inside the kernel. The two share no static type.
type Lanes = Any


@dataclass(frozen=True)
class Settings:
    """The solver's static loop controls, as ``_project_geometry`` takes them.

    Attributes
    ----------
    body_passes : int
        Body-separation sweeps per collision round
        (``agent_agent_overlap_projection_passes``); zero skips body contacts, as the
        bots' probe does.
    rounds : int
        Collision rounds per substep (``collision_projection_passes``), at least zero:
        the most a substep runs, since the rounds stop once one changes nothing
        (``WarpOps.settle``). Charge's recovery runs at most as many.
    substeps : int
        Physical increments sharing the call's travel, at least one.
    endpoint : bool
        Charge's endpoint mode: recover a valid arrival first, then resolve contacts in
        one substep with tie directions.
    """

    body_passes: int
    rounds: int
    substeps: int
    endpoint: bool


@dataclass(frozen=True)
class Row:
    """One obstacle row's values, in whatever form the ``ops`` object uses.

    Attributes
    ----------
    cx, cy, cos, sin, hx, hy, radius : Lanes
        Float values: the center, the cosine and sine of its angle (computed by plain
        XLA before the solver, so both routes read the same bits), the half width and
        half height, and a pillar's radius.
    wall, pillar, active : Lanes
        Bool values: the row is a wall, the row is a pillar, and the row is active and
        a known shape (geometry.py's masks, which treat other rows as absent).
    """

    cx: Lanes
    cy: Lanes
    cos: Lanes
    sin: Lanes
    hx: Lanes
    hy: Lanes
    radius: Lanes
    wall: Lanes
    pillar: Lanes
    active: Lanes


def merge_exchange_passes(size: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Return Batcher's merge-exchange sorting network for ``size`` values, as passes.

    Each pass is ``(distance, lows)``: every slot in ``lows`` compares with the slot
    ``distance`` above it, keeping the minimum low and the maximum high. Within a pass
    the comparators are disjoint, so one shuffle applies a pass at once with the result
    of applying its comparators one by one. The network sorts any input ascending,
    signed zeros included (by the 0-1 principle). ``size`` must be at least 2.
    """
    bits = (size - 1).bit_length()
    passes: list[tuple[int, tuple[int, ...]]] = []
    p = 1 << (bits - 1)
    while p > 0:
        q, r, d = 1 << (bits - 1), 0, p
        while True:
            lows = tuple(i for i in range(size - d) if i & p == r)
            if lows:
                passes.append((d, lows))
            if q == p:
                break
            d, q, r = q - p, q >> 1, p
        p >>= 1
    return tuple(passes)


PASSES_ROWS, PASSES_SLOTS = merge_exchange_passes(WARP), merge_exchange_passes(SLOTS)


# The solver, written once over ``ops``. Each function names the geometry.py function
# it repeats and keeps that function's order of operations, argument order included,
# because a minimum or maximum of zeros with different signs can depend on it.


def hypot(ops: WarpOps, x: Lanes, y: Lanes) -> Lanes:
    """Return jax 0.12.1's ``lax.hypot`` (``jnp.hypot``), written out step by step."""
    a1, a2 = ops.abs(x), ops.abs(y)
    m = ops.maximum(a1, a2)
    hi = m >= ops.const(2.0**63)
    lo = m <= ops.const(2.0 ** (63 - 75))
    one = ops.const(1.0)
    inv_scale = ops.select(
        hi, ops.const(2.0**75), ops.select(lo, ops.const(2.0**-75), one)
    )
    scale = ops.select(hi, ops.const(2.0**-75), ops.select(lo, ops.const(2.0**75), one))
    y1, y2 = ops.mul(x, scale), ops.mul(y, scale)
    r = ops.mul(ops.sqrt(ops.add(ops.mul(y1, y1), ops.mul(y2, y2))), inv_scale)
    inf = ops.const(np.inf)
    return ops.select((a1 == inf) | (a2 == inf), inf, r)


def clip(ops: WarpOps, value: Lanes, low: Lanes, high: Lanes) -> Lanes:
    """Return ``jnp.clip(value, low, high)``: the maximum, then the minimum."""
    return ops.minimum(high, ops.maximum(low, value))


def chain(values: list[Lanes], pick: Callable[[Lanes, Lanes], Lanes]) -> Lanes:
    """Reduce a few ``values`` with ``pick``, the first entry first."""
    result = values[0]
    for value in values[1:]:
        result = pick(result, value)
    return result


def unit(ops: WarpOps, x: Lanes, y: Lanes) -> tuple[Lanes, Lanes, Lanes]:
    """Repeat ``_unit``: (x / d, y / d) and the length; d is 1 for a zero vector."""
    length = hypot(ops, x, y)
    divisor = ops.select(length > ops.const(0), length, ops.const(1))
    return ops.div(x, divisor), ops.div(y, divisor), length


def wall_frame(ops: WarpOps, px: Lanes, py: Lanes, row: Row) -> tuple[Lanes, Lanes]:
    """Repeat ``_wall_frame`` for one row: (px, py) in the row's rotated frame."""
    dx, dy = ops.sub(px, row.cx), ops.sub(py, row.cy)
    return to_local(ops, dx, dy, row)


def to_local(ops: WarpOps, dx: Lanes, dy: Lanes, row: Row) -> tuple[Lanes, Lanes]:
    """Rotate a world vector into the row's frame, as geometry.py's delta stacks do."""
    return (
        ops.add(ops.mul(dx, row.cos), ops.mul(dy, row.sin)),
        ops.sub(ops.mul(dy, row.cos), ops.mul(dx, row.sin)),
    )


def to_world(ops: WarpOps, lx: Lanes, ly: Lanes, row: Row) -> tuple[Lanes, Lanes]:
    """Rotate a vector in the row's frame back to world axes (``wall_push``)."""
    return (
        ops.sub(ops.mul(lx, row.cos), ops.mul(ly, row.sin)),
        ops.add(ops.mul(lx, row.sin), ops.mul(ly, row.cos)),
    )


def static_positions_are_valid(
    ops: WarpOps,
    px: Lanes,
    py: Lanes,
    radius: Lanes,
    width: Lanes,
    height: Lanes,
    rows: list[Row],
) -> Lanes:
    """Repeat ``_static_positions_are_valid`` with origin 0.0 (a bool)."""
    eps = ops.const(GEOMETRY_EPSILON)
    shape_valid: list[Lanes] = []
    for row in rows:
        lx, ly = wall_frame(ops, px, py, row)
        ox = ops.sub(lx, clip(ops, lx, -row.hx, row.hx))
        oy = ops.sub(ly, clip(ops, ly, -row.hy, row.hy))
        wall_valid = hypot(ops, ox, oy) >= ops.sub(radius, eps)
        pillar_distance = hypot(ops, ops.sub(px, row.cx), ops.sub(py, row.cy))
        pillar_valid = pillar_distance >= ops.sub(ops.add(radius, row.radius), eps)
        valid = ops.select(row.wall, wall_valid, pillar_valid)
        shape_valid.append(valid | ~row.active)
    low_edge = ops.sub(ops.add(ops.const(0.0), radius), eps)
    bounds = (
        (px >= low_edge)
        & (py >= low_edge)
        & (
            (px <= ops.add(ops.sub(ops.add(ops.const(0.0), width), radius), eps))
            & (py <= ops.add(ops.sub(ops.add(ops.const(0.0), height), radius), eps))
        )
    )
    return bounds & ops.all_rows(shape_valid)


def box_entry(
    ops: WarpOps, sx: Lanes, sy: Lanes, dx: Lanes, dy: Lanes, hx: Lanes, hy: Lanes
) -> Lanes:
    """Repeat ``_box_entry`` for one rectangle; one means no guarded crossing."""
    zero, one = ops.const(0), ops.const(1)
    near: list[Lanes] = []
    far: list[Lanes] = []
    parallel: list[Lanes] = []
    for s, d, h in ((sx, dx, hx), (sy, dy, hy)):
        moving = d != zero
        divisor = ops.select(moving, d, one)
        first = ops.div(ops.sub(-h, s), divisor)
        second = ops.div(ops.sub(h, s), divisor)
        near.append(ops.select(moving, ops.minimum(first, second), ops.const(-np.inf)))
        far.append(ops.select(moving, ops.maximum(first, second), ops.const(np.inf)))
        parallel.append(~moving & (ops.abs(s) >= h))
    entry = ops.maximum(near[0], near[1])
    leave = ops.minimum(far[0], far[1])
    parallel_clear = parallel[0] | parallel[1]
    crossed = ~parallel_clear & (leave > ops.maximum(entry, zero)) & (entry < one)
    entry_t, leave_t = clip(ops, entry, zero, one), clip(ops, leave, zero, one)
    leaving: list[Lanes] = []
    for s, d, h in ((sx, dx, hx), (sy, dy, hy)):
        near_face = ops.sub(h, ops.const(GEOMETRY_EPSILON))
        first_inside = ops.add(s, ops.mul(entry_t, d))
        last_inside = ops.add(s, ops.mul(leave_t, d))
        leaving.append(
            ((first_inside >= near_face) & (last_inside >= near_face))
            | ((-first_inside >= near_face) & (-last_inside >= near_face))
        )
    crossed = crossed & ~(leaving[0] | leaving[1])
    return ops.select(crossed, ops.maximum(entry, zero), one)


def circle_entry(
    ops: WarpOps, sx: Lanes, sy: Lanes, dx: Lanes, dy: Lanes, radius: Lanes
) -> Lanes:
    """Repeat ``_circle_entry`` for one circle; one means no guarded entry."""
    zero, one = ops.const(0), ops.const(1)
    a = ops.add(ops.mul(dx, dx), ops.mul(dy, dy))
    b = ops.add(ops.mul(sx, dx), ops.mul(sy, dy))
    divisor = ops.select(a > zero, a, one)
    cross = ops.sub(ops.mul(sx, dy), ops.mul(sy, dx))
    chord_squared = ops.div(
        ops.sub(ops.mul(ops.mul(radius, radius), a), ops.mul(cross, cross)), divisor
    )
    root = ops.sqrt(ops.div(ops.maximum(chord_squared, zero), divisor))
    middle = ops.div(-b, divisor)
    entry = ops.sub(middle, root)
    leave = ops.add(middle, root)
    crossed = (a > zero) & (chord_squared > zero) & (b < zero)
    crossed = crossed & ((leave > ops.maximum(entry, zero)) & (entry < one))
    ex, ey = ops.add(sx, dx), ops.add(sy, dy)
    nearest_squared = ops.select(
        middle <= zero,
        ops.add(ops.mul(sx, sx), ops.mul(sy, sy)),
        ops.select(
            middle >= one,
            ops.add(ops.mul(ex, ex), ops.mul(ey, ey)),
            ops.div(ops.mul(cross, cross), divisor),
        ),
    )
    inner = ops.maximum(ops.sub(radius, ops.const(GEOMETRY_EPSILON)), zero)
    crossed = crossed & (nearest_squared < ops.mul(inner, inner))
    return ops.select(crossed, ops.maximum(entry, zero), one)


def entry_fraction(
    ops: WarpOps,
    sx: Lanes,
    sy: Lanes,
    ex: Lanes,
    ey: Lanes,
    radius: Lanes,
    row: Row,
    local: tuple[Lanes, Lanes],
) -> Lanes:
    """Repeat ``_obstacle_entry_fractions`` for one row.

    (sx, sy) is the start, (ex, ey) the intended end and ``local`` the start's frame
    for this row (``wall_frame``); return the fraction of travel before first contact.
    """
    lx, ly = local
    wdx, wdy = ops.sub(ex, sx), ops.sub(ey, sy)
    dx, dy = to_local(ops, wdx, wdy, row)
    one, zero = ops.const(1.0), ops.const(0.0)
    horizontal = (
        ops.add(row.hx, ops.mul(radius, one)),
        ops.add(row.hy, ops.mul(radius, zero)),
    )
    vertical = (
        ops.add(row.hx, ops.mul(radius, zero)),
        ops.add(row.hy, ops.mul(radius, one)),
    )
    box_fraction = ops.minimum(
        box_entry(ops, lx, ly, dx, dy, *horizontal),
        box_entry(ops, lx, ly, dx, dy, *vertical),
    )
    corners: list[Lanes] = []
    for sign_x, sign_y in ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)):
        cx, cy = ops.mul(row.hx, ops.const(sign_x)), ops.mul(row.hy, ops.const(sign_y))
        corners.append(
            circle_entry(ops, ops.sub(lx, cx), ops.sub(ly, cy), dx, dy, radius)
        )
    wall_fraction = ops.minimum(box_fraction, ops.reduce_min(corners))
    rx, ry = ops.sub(sx, row.cx), ops.sub(sy, row.cy)
    pillar_fraction = circle_entry(ops, rx, ry, wdx, wdy, ops.add(radius, row.radius))
    ox = ops.sub(lx, clip(ops, lx, -row.hx, row.hx))
    oy = ops.sub(ly, clip(ops, ly, -row.hy, row.hy))
    wall_distance = hypot(ops, ox, oy)
    wall_dot = ops.add(ops.mul(ox, dx), ops.mul(oy, dy))
    wall_escape = (wall_distance > zero) & (wall_distance < radius) & (wall_dot >= zero)
    pillar_distance = hypot(ops, rx, ry)
    pillar_dot = ops.add(ops.mul(rx, wdx), ops.mul(ry, wdy))
    pillar_escape = (
        (pillar_distance > row.radius)
        & (pillar_distance < ops.add(row.radius, radius))
        & (pillar_dot >= zero)
    )
    escape = row.active & ops.select(row.wall, wall_escape, pillar_escape)
    return ops.select(escape, one, ops.select(row.wall, wall_fraction, pillar_fraction))


def swept_fraction(
    ops: WarpOps,
    sx: Lanes,
    sy: Lanes,
    ex: Lanes,
    ey: Lanes,
    radius: Lanes,
    width: Lanes,
    height: Lanes,
    rows: list[Row],
    locals_: list[tuple[Lanes, Lanes]],
) -> Lanes:
    """Repeat ``_swept_fraction`` (origin 0.0); ``locals_``: the start in row frames."""
    one, zero = ops.const(1), ops.const(0)
    fractions = [
        ops.select(
            row.active, entry_fraction(ops, sx, sy, ex, ey, radius, row, local), one
        )
        for row, local in zip(rows, locals_, strict=True)
    ]
    fraction = ops.min_rows(fractions)
    bounds = []
    for s, e, size in ((sx, ex, width), (sy, ey, height)):
        d = ops.sub(e, s)
        moving = d != zero
        divisor = ops.select(moving, d, one)
        forward = ops.div(
            ops.sub(ops.sub(ops.add(ops.const(0.0), size), radius), s), divisor
        )
        backward = ops.div(ops.sub(ops.add(ops.const(0.0), radius), s), divisor)
        bounds.append(ops.select(moving, ops.select(d > zero, forward, backward), one))
    nearest = ops.minimum(bounds[0], bounds[1])
    return clip(ops, ops.minimum(fraction, nearest), zero, one)


def obstacle_corrections(
    ops: WarpOps,
    px: Lanes,
    py: Lanes,
    radius: Lanes,
    rows: list[Row],
    start: tuple[Lanes, Lanes],
    start_locals: list[tuple[Lanes, Lanes]],
) -> tuple[Lanes, Lanes]:
    """Repeat ``_obstacle_corrections``: every active row's summed (x, y) push."""
    zero = ops.const(0)
    faces = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0))
    sx, sy = start
    pushes_x: list[Lanes] = []
    pushes_y: list[Lanes] = []
    for row, (plx, ply) in zip(rows, start_locals, strict=True):
        lx, ly = wall_frame(ops, px, py, row)
        out_x, out_y, distance = unit(
            ops,
            ops.sub(lx, clip(ops, lx, -row.hx, row.hx)),
            ops.sub(ly, clip(ops, ly, -row.hy, row.hy)),
        )
        face_distance = [
            ops.add(row.hx, lx),
            ops.sub(row.hx, lx),
            ops.add(row.hy, ly),
            ops.sub(row.hy, ly),
        ]
        least = chain(face_distance, ops.minimum)
        nearest = [value == least for value in face_distance]
        ax, ay = ops.sub(plx, lx), ops.sub(ply, ly)
        preference = [
            ops.select(
                near,
                ops.add(ops.mul(ax, ops.const(fx)), ops.mul(ay, ops.const(fy))),
                ops.const(-np.inf),
            )
            for near, (fx, fy) in zip(nearest, faces, strict=True)
        ]
        best = chain(preference, ops.maximum)
        chosen = [
            ops.to_float(near & (value == best))
            for near, value in zip(nearest, preference, strict=True)
        ]
        # The chosen terms are only -1, 0 or 1, so every partial sum is exact.
        terms = [
            (ops.mul(c, ops.const(fx)), ops.mul(c, ops.const(fy)))
            for c, (fx, fy) in zip(chosen, faces, strict=True)
        ]
        sum_x = ops.add(
            ops.add(ops.add(terms[0][0], terms[1][0]), terms[2][0]), terms[3][0]
        )
        sum_y = ops.add(
            ops.add(ops.add(terms[0][1], terms[1][1]), terms[2][1]), terms[3][1]
        )
        in_x, in_y, _ = unit(ops, sum_x, sum_y)
        depth = ops.add(
            ops.sub(
                ops.sub(
                    ops.add(
                        ops.mul(row.hx, ops.abs(in_x)), ops.mul(row.hy, ops.abs(in_y))
                    ),
                    ops.mul(lx, in_x),
                ),
                ops.mul(ly, in_y),
            ),
            radius,
        )
        outside = distance > zero
        push_out = ops.maximum(ops.sub(radius, distance), zero)
        push_in = ops.maximum(depth, zero)
        local_x = ops.select(outside, ops.mul(out_x, push_out), ops.mul(in_x, push_in))
        local_y = ops.select(outside, ops.mul(out_y, push_out), ops.mul(in_y, push_in))
        wall_x, wall_y = to_world(ops, local_x, local_y, row)
        n_x, n_y, pillar_distance = unit(ops, ops.sub(px, row.cx), ops.sub(py, row.cy))
        p_x, p_y, _ = unit(ops, ops.sub(sx, row.cx), ops.sub(sy, row.cy))
        has_distance = pillar_distance > zero
        n_x, n_y = (
            ops.select(has_distance, n_x, p_x),
            ops.select(has_distance, n_y, p_y),
        )
        pillar_depth = ops.maximum(
            ops.sub(ops.add(radius, row.radius), pillar_distance), zero
        )
        push_x = ops.select(row.pillar, ops.mul(n_x, pillar_depth), wall_x)
        push_y = ops.select(row.pillar, ops.mul(n_y, pillar_depth), wall_y)
        pushes_x.append(ops.select(row.active, push_x, zero))
        pushes_y.append(ops.select(row.active, push_y, zero))
    return ops.sum_rows(pushes_x), ops.sum_rows(pushes_y)


def slide_corrections(
    ops: WarpOps,
    start: tuple[Lanes, Lanes],
    proposed: tuple[Lanes, Lanes],
    radius: Lanes,
    rows: list[Row],
    start_locals: list[tuple[Lanes, Lanes]],
) -> tuple[Lanes, Lanes]:
    """Repeat ``_slide_corrections``: the summed (x, y) slide along blocking rows."""
    zero, one = ops.const(0), ops.const(1)
    sx, sy = start
    qx, qy = proposed
    dx, dy = ops.sub(qx, sx), ops.sub(qy, sy)
    out_x: list[Lanes] = []
    out_y: list[Lanes] = []
    for row, local in zip(rows, start_locals, strict=True):
        fraction = entry_fraction(ops, sx, sy, qx, qy, radius, row, local)
        lx, ly = local
        ldx, ldy = to_local(ops, dx, dy, row)
        cx, cy = (
            ops.add(lx, ops.mul(fraction, ldx)),
            ops.add(ly, ops.mul(fraction, ldy)),
        )
        lnx, lny, wall_distance = unit(
            ops,
            ops.sub(cx, clip(ops, cx, -row.hx, row.hx)),
            ops.sub(cy, clip(ops, cy, -row.hy, row.hy)),
        )
        wnx, wny = to_world(ops, lnx, lny, row)
        pnx, pny, pillar_distance = unit(
            ops,
            ops.add(ops.sub(sx, row.cx), ops.mul(fraction, dx)),
            ops.add(ops.sub(sy, row.cy), ops.mul(fraction, dy)),
        )
        depth = ops.select(
            row.pillar,
            ops.sub(ops.add(radius, row.radius), pillar_distance),
            ops.sub(radius, wall_distance),
        )
        nx, ny = ops.select(row.pillar, pnx, wnx), ops.select(row.pillar, pny, wny)
        rest = ops.sub(one, fraction)
        rx, ry = ops.mul(rest, dx), ops.mul(rest, dy)
        inward = ops.maximum(
            ops.sub(depth, ops.add(ops.mul(rx, nx), ops.mul(ry, ny))), zero
        )
        blocked = row.active & (fraction < one)
        out_x.append(ops.select(blocked, ops.mul(nx, inward), zero))
        out_y.append(ops.select(blocked, ops.mul(ny, inward), zero))
    return ops.sum_rows(out_x), ops.sum_rows(out_y)


def commit(
    ops: WarpOps,
    start: tuple[Lanes, Lanes],
    proposed: tuple[Lanes, Lanes],
    radius: Lanes,
    enabled: Lanes,
    width: Lanes,
    height: Lanes,
    rows: list[Row],
    start_locals: list[tuple[Lanes, Lanes]],
) -> tuple[Lanes, Lanes]:
    """Repeat ``_commit_static_safe_positions`` (origin 0.0): the committed (x, y)."""
    sx, sy = start
    low = ops.add(ops.const(0.0), radius)
    qx = clip(ops, proposed[0], low, ops.sub(ops.add(ops.const(0.0), width), radius))
    qy = clip(ops, proposed[1], low, ops.sub(ops.add(ops.const(0.0), height), radius))
    fraction = swept_fraction(
        ops, sx, sy, qx, qy, radius, width, height, rows, start_locals
    )
    dx, dy = ops.sub(qx, sx), ops.sub(qy, sy)
    length = hypot(ops, dx, dy)
    margin = ops.const(_STATIC_TRAVEL_MARGIN)
    safe = ops.maximum(
        ops.sub(fraction, ops.div(margin, ops.maximum(length, margin))), ops.const(0)
    )
    whole = fraction >= ops.const(1)
    ax = ops.select(whole, qx, ops.add(sx, ops.mul(safe, dx)))
    ay = ops.select(whole, qy, ops.add(sy, ops.mul(safe, dy)))
    keep = enabled & static_positions_are_valid(
        ops, ax, ay, radius, width, height, rows
    )
    return ops.select(keep, ax, sx), ops.select(keep, ay, sy)


def pair_difference(
    ops: WarpOps, own: Lanes, partners: list[Lanes], later: list[Lanes]
) -> list[Lanes]:
    """Per partner slot, the pair's first body minus its second (then a select)."""
    return [
        ops.select(lt, ops.sub(own, other), ops.sub(other, own))
        for other, lt in zip(partners, later, strict=True)
    ]


def nonzero(ops: WarpOps, x: Lanes, y: Lanes) -> Lanes:
    """Return ``x != 0 or y != 0``, as ``jnp.any(direction != 0, axis=-1)``."""
    zero = ops.const(0)
    return (x != zero) | (y != zero)


def body_start(
    ops: WarpOps,
    radius: Lanes,
    participant: Lanes,
    start: tuple[Lanes, Lanes],
    intended: tuple[Lanes, Lanes],
    later: list[Lanes],
) -> tuple[Lanes, ...]:
    """Return, per slot, the pair values ``_body_corrections`` takes from the start."""
    previous = [
        pair_difference(ops, start[c], ops.partners(start[c]), later) for c in (0, 1)
    ]
    pair_radius = [ops.add(radius, other) for other in ops.partners(radius)]
    previous_distance = [hypot(ops, x, y) for x, y in zip(*previous, strict=True)]
    zero = ops.const(0)
    clearance = [
        ops.maximum(ops.sub(d, r), zero)
        for d, r in zip(previous_distance, pair_radius, strict=True)
    ]
    intent = [
        pair_difference(ops, intended[c], ops.partners(intended[c]), later)
        for c in (0, 1)
    ]
    participating = [participant & other for other in ops.partners(participant)]
    return previous, pair_radius, previous_distance, clearance, intent, participating


def body_corrections(
    ops: WarpOps,
    position: tuple[Lanes, Lanes],
    start_values: tuple[Lanes, ...],
    later: list[Lanes],
    tie: tuple[list[Lanes], list[Lanes]] | None = None,
    recovering: list[Lanes] | None = None,
) -> tuple[Lanes, Lanes]:
    """Repeat ``_body_corrections``: each body's summed (x, y) share of its pairs'."""
    previous, pair_radius, previous_distance, clearance, intent, participating = (
        start_values
    )
    zero, one, half = ops.const(0), ops.const(1), ops.const(0.5)
    difference = [
        pair_difference(ops, position[c], ops.partners(position[c]), later)
        for c in (0, 1)
    ]
    out: tuple[list[Lanes], list[Lanes]] = ([], [])
    for s in range(len(later)):
        dx, dy = difference[0][s], difference[1][s]
        prx, pry = previous[0][s], previous[1][s]
        cx, cy = ops.sub(dx, prx), ops.sub(dy, pry)
        change_distance = hypot(ops, cx, cy)
        fraction = ops.minimum(
            ops.div(
                clearance[s], ops.select(change_distance > zero, change_distance, one)
            ),
            one,
        )
        wx, wy = (
            ops.add(prx, ops.mul(fraction, cx)),
            ops.add(pry, ops.mul(fraction, cy)),
        )
        full = fraction == one
        wx, wy = ops.select(full, dx, wx), ops.select(full, dy, wy)
        for fx, fy in ((prx, pry), (intent[0][s], intent[1][s]), (dx, dy)):
            keep = nonzero(ops, wx, wy)
            wx, wy = ops.select(keep, wx, fx), ops.select(keep, wy, fy)
        if tie is not None:
            keep = nonzero(ops, wx, wy)
            wx, wy = ops.select(keep, wx, tie[0][s]), ops.select(keep, wy, tie[1][s])
        if recovering is not None:
            recover = (
                recovering[s]
                & (previous_distance[s] < pair_radius[s])
                & nonzero(ops, dx, dy)
            )
            wx, wy = ops.select(recover, dx, wx), ops.select(recover, dy, wy)
        nx, ny, length = unit(ops, wx, wy)
        separation = ops.add(ops.mul(nx, dx), ops.mul(ny, dy))
        depth = ops.maximum(ops.sub(pair_radius[s], separation), zero)
        active = participating[s] & (length > zero)
        share = ops.mul(depth, half)
        sign = ops.select(later[s], one, ops.const(-1.0))
        out[0].append(ops.mul(ops.select(active, ops.mul(nx, share), zero), sign))
        out[1].append(ops.mul(ops.select(active, ops.mul(ny, share), zero), sign))
    return ops.sum_slots(out[0]), ops.sum_slots(out[1])


def project(
    ops: WarpOps,
    px: Lanes,
    py: Lanes,
    radius: Lanes,
    dx: Lanes,
    dy: Lanes,
    enabled: Lanes,
    always: Lanes,
    final: Lanes,
    width: Lanes,
    height: Lanes,
    rows: list[Row],
    settings: Settings,
) -> tuple[Lanes, Lanes]:
    """Repeat ``_project_geometry`` for the bodies ``ops`` holds: the final (x, y).

    Parameters
    ----------
    ops : WarpOps
        The operations, each documented on ``WarpOps``. The kernel builds its own in
        ``_solver_kernel._mosaic_ops``; ``LaneOps`` in
        tests/helpers/lane_solver_fixtures.py runs them as plain JAX.
    px, py, radius, dx, dy : Lanes
        Float body values: start position, radius and the call's whole intended travel.
    enabled : Lanes
        Bool: the body is active and alive.
    always, final : Lanes
        Bool body-contact participation before and on the final substep; the final
        mask replaces the earlier one, as in geometry.py.
    width, height : Lanes
        Float map size, origin (0, 0).
    rows : list of Row
        The obstacle rows, in the form ``ops`` reduces over.
    settings : Settings
        The static loop controls.
    """
    zero = ops.const(0)
    count = ops.const(float(settings.substeps))
    step_x = ops.select(enabled, ops.div(dx, count), zero)
    step_y = ops.select(enabled, ops.div(dy, count), zero)
    low = ops.add(ops.const(0.0), radius)
    high_x, high_y = ops.sub(width, radius), ops.sub(height, radius)
    later = ops.slots(px)

    def static_project(
        qx: Lanes,
        qy: Lanes,
        start: tuple[Lanes, Lanes],
        start_locals: list[tuple[Lanes, Lanes]],
    ) -> tuple[Lanes, Lanes]:
        """Repeat ``static_project``: clip, correct, keep disabled bodies."""
        bx, by = clip(ops, qx, low, high_x), clip(ops, qy, low, high_y)
        cx, cy = obstacle_corrections(ops, bx, by, radius, rows, start, start_locals)
        return ops.select(enabled, ops.add(bx, cx), start[0]), ops.select(
            enabled, ops.add(by, cy), start[1]
        )

    def correct_static(
        qx: Lanes,
        qy: Lanes,
        start: tuple[Lanes, Lanes],
        start_locals: list[tuple[Lanes, Lanes]],
    ) -> tuple[Lanes, Lanes]:
        """Repeat ``correct_static``: the projection plus its first-contact slide."""
        cx, cy = static_project(qx, qy, start, start_locals)
        slide_x, slide_y = slide_corrections(
            ops, start, (cx, cy), radius, rows, start_locals
        )
        return ops.add(cx, slide_x), ops.add(cy, slide_y)

    def substep(mask: Lanes) -> Callable[[tuple[Lanes, Lanes]], tuple[Lanes, Lanes]]:
        """Run one physical substep with this participation mask, as ``substep``."""

        def run(carry: tuple[Lanes, Lanes]) -> tuple[Lanes, Lanes]:
            """Move the carried positions one substep and resolve its contacts."""
            cur_x, cur_y = carry
            ix, iy = ops.add(cur_x, step_x), ops.add(cur_y, step_y)
            start = (cur_x, cur_y)
            tie = None
            if settings.endpoint:
                previous_x = pair_difference(ops, cur_x, ops.partners(cur_x), later)
                previous_y = pair_difference(ops, cur_y, ops.partners(cur_y), later)
                delta_x = pair_difference(ops, step_x, ops.partners(step_x), later)
                delta_y = pair_difference(ops, step_y, ops.partners(step_y), later)
                keep = [
                    nonzero(ops, a, b)
                    for a, b in zip(previous_x, previous_y, strict=True)
                ]
                tie = (
                    [
                        ops.select(k, a, b)
                        for k, a, b in zip(keep, previous_x, delta_x, strict=True)
                    ],
                    [
                        ops.select(k, a, b)
                        for k, a, b in zip(keep, previous_y, delta_y, strict=True)
                    ],
                )
                current_locals = [wall_frame(ops, cur_x, cur_y, row) for row in rows]
                rx, ry = ops.settle(
                    settings.rounds,
                    lambda q: static_project(q[0], q[1], start, current_locals),
                    (ix, iy),
                )
                valid = static_positions_are_valid(
                    ops, rx, ry, radius, width, height, rows
                )
                keep_recovered = enabled & valid
                ix, iy = (
                    ops.select(keep_recovered, rx, cur_x),
                    ops.select(keep_recovered, ry, cur_y),
                )
                start = (ix, iy)
            start_locals = [wall_frame(ops, start[0], start[1], row) for row in rows]
            participant = enabled & mask
            recovering = None
            if not settings.endpoint:
                joining = participant & ~always
                recovering = [joining | other for other in ops.partners(joining)]
            initial = commit(
                ops,
                start,
                correct_static(ix, iy, start, start_locals),
                radius,
                enabled,
                width,
                height,
                rows,
                start_locals,
            )
            start_values = (
                body_start(ops, radius, participant, start, (ix, iy), later)
                if settings.body_passes
                else ()
            )

            def separate(position: tuple[Lanes, Lanes]) -> tuple[Lanes, Lanes]:
                """Add one body pass's pair corrections to the positions."""
                bx, by = body_corrections(
                    ops, position, start_values, later, tie, recovering
                )
                return ops.add(position[0], bx), ops.add(position[1], by)

            def round_step(position: tuple[Lanes, Lanes]) -> tuple[Lanes, Lanes]:
                """One round: body passes, static projection and slide, commit."""
                body = ops.loop(settings.body_passes, separate, position)
                corrected = correct_static(body[0], body[1], start, start_locals)
                return commit(
                    ops,
                    start,
                    corrected,
                    radius,
                    enabled,
                    width,
                    height,
                    rows,
                    start_locals,
                )

            x, y = ops.settle(settings.rounds, round_step, initial)
            return ops.select(enabled, x, px), ops.select(enabled, y, py)

        return run

    carry = (px, py)
    if settings.substeps > 1:
        carry = ops.loop(settings.substeps - 1, substep(always), carry)
    return substep(final)(carry)


class WarpOps:
    """The operations the solver runs on, and the reductions built from them.

    The solver above calls only these methods, so one implementation runs it inside the
    kernel (``_solver_kernel._mosaic_ops``) and another as plain JAX in the tests
    (``LaneOps`` in tests/helpers/lane_solver_fixtures.py). Each value holds one
    obstacle row (or partner slot) a lane, 32 lanes a warp; a body's own values are held
    with the same bits in all its lanes. Comparisons, ``&``, ``|``, ``~`` and unary
    minus are the values' own operators, which leave no rounding choice. The methods
    below do choose instructions, so an implementation must give the bits XLA's solver
    gives on the tested cards.

    The reductions over rows and partner slots are built here from ``shuffle`` and
    ``lane_flag``. Every result is held, with the same bits, in all 32 lanes. The
    partner and slot methods return one-value lists, because the slot is the lane:
    ``project`` and ``body_corrections`` then run once per lane.
    """

    def add(self, a: Lanes, b: Lanes) -> Lanes:
        """``a + b`` rounded to float32 on its own, never fused with a multiply."""
        raise NotImplementedError

    def sub(self, a: Lanes, b: Lanes) -> Lanes:
        """``a - b`` rounded to float32 on its own, never fused with a multiply."""
        raise NotImplementedError

    def mul(self, a: Lanes, b: Lanes) -> Lanes:
        """``a * b`` rounded to float32 on its own, never fused with an add."""
        raise NotImplementedError

    def div(self, a: Lanes, b: Lanes) -> Lanes:
        """``a / b`` by the division instruction XLA's solver uses."""
        raise NotImplementedError

    def sqrt(self, a: Lanes) -> Lanes:
        """The square root by XLA's instruction for it (``sqrt.approx.f32``)."""
        raise NotImplementedError

    def minimum(self, a: Lanes, b: Lanes) -> Lanes:
        """``jnp.minimum(a, b)``, the sign of a zero result included."""
        raise NotImplementedError

    def maximum(self, a: Lanes, b: Lanes) -> Lanes:
        """``jnp.maximum(a, b)``, the sign of a zero result included."""
        raise NotImplementedError

    def abs(self, a: Lanes) -> Lanes:
        """``jnp.abs(a)``."""
        raise NotImplementedError

    def select(self, condition: Lanes, a: Lanes, b: Lanes) -> Lanes:
        """``jnp.where(condition, a, b)``."""
        raise NotImplementedError

    def const(self, value: float) -> Lanes:
        """``value`` as float32 in every lane."""
        raise NotImplementedError

    def to_float(self, a: Lanes) -> Lanes:
        """A bool value as float32 0 or 1."""
        raise NotImplementedError

    def loop(self, count: int, step: Callable[[Lanes], Lanes], carry: Lanes) -> Lanes:
        """Apply ``step`` to ``carry`` ``count`` times (static, zero or more)."""
        raise NotImplementedError

    def settle(self, count: int, step: Callable[[Lanes], Lanes], carry: Lanes) -> Lanes:
        """Apply ``step`` at most ``count`` times, until a round changes nothing.

        ``carry`` is a tuple of values. A round changes nothing when every value it
        returns has the bits it was given, in every lane of every body the
        implementation holds (in the kernel, the block's two games). ``step`` must be a
        pure function of ``carry``, so the result equals ``loop``'s bit for bit; NaN
        bits that stay the same count as unchanged.
        """
        raise NotImplementedError

    def reduce_min(self, values: list[Lanes]) -> Lanes:
        """The minimum of a short list, in the order XLA's solver takes it."""
        raise NotImplementedError

    def shuffle(self, value: Lanes, table: np.ndarray) -> Lanes:
        """Each lane reads lane ``table[lane]`` of its own warp, bits unchanged."""
        raise NotImplementedError

    def lane_flag(self, mask: np.ndarray) -> Lanes:
        """A bool value: ``mask[lane]`` for a static (32,) mask."""
        raise NotImplementedError

    def partners(self, value: Lanes) -> list[Lanes]:
        """Lane s (0 to 8) gets partner slot s's value; later lanes their own body's."""
        raise NotImplementedError

    def slots(self, like: Lanes) -> list[Lanes]:
        """Lane s's flag: the body comes first in slot s's pair (False after 8)."""
        raise NotImplementedError

    def _pass(self, value: Lanes, distance: int, lows: tuple[int, ...]) -> Lanes:
        """Apply one pass of disjoint compare-exchanges (low gets min, high max)."""
        low = np.isin(LANES, lows)
        high = np.isin(LANES, np.asarray(lows) + distance)
        other = self.shuffle(
            value,
            np.where(low, LANES + distance, np.where(high, LANES - distance, LANES)),
        )
        return self.select(
            self.lane_flag(low),
            self.minimum(value, other),
            self.select(self.lane_flag(high), self.maximum(other, value), value),
        )

    def _butterfly(
        self, value: Lanes, combine: Callable[[Lanes, Lanes], Lanes], width: int
    ) -> Lanes:
        """Combine lanes below ``width`` at offsets 1, 2, 4..., lower lane first."""
        offset = 1
        while offset < width:
            other = self.shuffle(value, LANES ^ offset)
            first = self.lane_flag((LANES & offset) == 0)
            value = combine(
                self.select(first, value, other), self.select(first, other, value)
            )
            offset *= 2
        return value

    def _contact_sum(
        self,
        value: Lanes,
        passes: tuple[tuple[int, tuple[int, ...]], ...],
        slots: int,
    ) -> Lanes:
        """Repeat ``_sum_contact_corrections`` over the first ``slots`` lanes."""
        for distance, lows in passes:
            value = self._pass(value, distance, lows)
        zero = self.const(0)
        flipped = self.shuffle(value, np.where(slots > LANES, slots - 1 - LANES, LANES))
        positive, negative = self.maximum(value, zero), self.maximum(-flipped, zero)
        width = 1 << (slots - 1).bit_length()
        if slots < WARP:
            inside = self.lane_flag(slots > LANES)
            positive, negative = (
                self.select(inside, positive, zero),
                self.select(inside, negative, zero),
            )
        total = self.sub(
            self._butterfly(positive, self.add, width),
            self._butterfly(negative, self.add, width),
        )
        if width < WARP:
            total = self.shuffle(total, LANES % width)
        return self.select(total == zero, zero, total)

    def all_rows(self, flags: list[Lanes]) -> Lanes:
        """The AND over the 32 rows (``_static_positions_are_valid``'s ``jnp.all``)."""
        [flag] = flags
        return self._butterfly(flag, lambda a, b: a & b, WARP)

    def min_rows(self, values: list[Lanes]) -> Lanes:
        """The minimum over the 32 rows, as ``_swept_fraction``'s ``jnp.min``."""
        [value] = values
        return self._butterfly(value, self.minimum, WARP)

    def sum_rows(self, values: list[Lanes]) -> Lanes:
        """``_sum_contact_corrections`` over the 32 rows."""
        [value] = values
        return self._contact_sum(value, PASSES_ROWS, WARP)

    def sum_slots(self, values: list[Lanes]) -> Lanes:
        """``_sum_contact_corrections`` over the nine partner slots (lanes 0 to 8)."""
        [value] = values
        return self._contact_sum(value, PASSES_SLOTS, SLOTS)
