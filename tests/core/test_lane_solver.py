"""Check that the lane solver repeats geometry.py's plain solver bit for bit.

Contracts: for movement, Charge and the bots' move probe, core/_lane_solver.py run with
plain JAX operations, on games laid out as the GPU kernel receives them, gives
_plain_solver's positions bit for bit, with its collision rounds stopped block by block
at the first round that changes nothing, as the kernel stops them, held the same in all
32 lanes of a body, on scenes with bodies on other bodies' and obstacles' rims. Both run
eagerly, so the processor rounds every add, subtract and multiply on its own, as the
kernel does; an edit to either copy of the arithmetic fails this check until the other
matches. The warp reductions repeat geometry's contact sums, minimum and all bit for bit
on random rows with many terms of one sign and junk in the unused lanes, because a sum's
order moves a correction by one unit in the last place, which a position rarely shows.
The merge-exchange passes sort every 0-1 input (the 0-1 principle) with disjoint
comparators in each pass, and the kernel's layout matches the simulator's sizes.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.helpers import lane_solver_fixtures as fixtures

from marl_battlegrounds.core import _lane_solver as lane
from marl_battlegrounds.core import geometry
from marl_battlegrounds.core.types import MAX_AGENT_SLOTS, MAX_OBSTACLE_SLOTS

lane_ops = fixtures.LaneOps()
CASES = {
    "movement": (fixtures.MOVEMENT, fixtures.crowded_scenes(64, seed=11)),
    "charge": (fixtures.CHARGE, fixtures.crowded_scenes(64, seed=12)),
    "probe": (fixtures.PROBE, fixtures.probe_scenes(96, seed=13)),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_lane_solver_repeats_the_plain_solver_bit_for_bit(name: str) -> None:
    settings, scene = CASES[name]
    arrays = tuple(jnp.asarray(a) for a in scene)

    def plain(*one: jax.Array) -> jax.Array:
        return geometry._plain_solver(  # pyright: ignore[reportPrivateUsage]
            *one,
            agent_agent_overlap_projection_passes=settings.body_passes,
            collision_projection_passes=settings.rounds,
            movement_substeps=settings.substeps,
            endpoint_mode=settings.endpoint,
        )

    with jax.disable_jit():
        want = np.asarray(jax.vmap(plain)(*arrays)).reshape(-1, 2).view(np.uint32)
        got = np.asarray(fixtures.lane_form(scene, settings)).view(np.uint32)
    assert got.shape == (want.shape[0], lane.WARP, 2)
    assert (got == got[:, :1]).all(), "a body's lanes disagree"
    differ = got[:, 0] != want
    assert not differ.any(), f"{int(differ.sum())} of {differ.size} numbers differ"


REDUCTIONS = {
    "sum_rows": lane.WARP,
    "sum_slots": lane.SLOTS,
    "min_rows": lane.WARP,
    "all_rows": lane.WARP,
}


@pytest.mark.parametrize("name", sorted(REDUCTIONS))
def test_warp_reductions_repeat_the_plain_reductions_bit_for_bit(name: str) -> None:
    rng = np.random.default_rng(len(name))
    lanes = rng.normal(size=(4096, lane.WARP)).astype(np.float32)
    lanes *= rng.random(lanes.shape) < 0.7
    values = jnp.asarray(lanes[:, : REDUCTIONS[name]])
    with jax.disable_jit():
        if name == "all_rows":
            values = values < 2.5
            want, got = jnp.all(values, axis=1), lane_ops.all_rows([lanes < 2.5])
        elif name == "min_rows":
            want, got = jnp.min(values, axis=1), lane_ops.min_rows([lanes])
        else:
            want = geometry._sum_contact_corrections(values, axis=1)  # pyright: ignore[reportPrivateUsage]
            got = getattr(lane_ops, name)([lanes])
    got = np.asarray(got)
    assert (got == got[:, :1]).all(), "a row's lanes disagree"
    assert np.asarray(want).tobytes() == got[:, 0].tobytes()


@pytest.mark.parametrize("size", [*range(2, 17), lane.WARP])
def test_merge_exchange_passes_sort_every_zero_one_input(size: int) -> None:
    passes = lane.merge_exchange_passes(size)
    if size <= 16:
        inputs = np.array(list(itertools.product((0, 1), repeat=size)))
    else:
        inputs = np.random.default_rng(size).integers(0, 2, (200_000, size))
    values = inputs.copy()
    for distance, lows in passes:
        low_index = np.asarray(lows)
        high_index = low_index + distance
        assert not set(lows) & set(high_index.tolist()), "a pass's comparators overlap"
        assert high_index.max() < size
        low, high = values[:, low_index], values[:, high_index]
        values[:, low_index] = np.minimum(low, high)
        values[:, high_index] = np.maximum(low, high)
    assert (np.diff(values, axis=1) >= 0).all()
    assert (values.sum(axis=1) == inputs.sum(axis=1)).all()


def test_kernel_layout_matches_the_simulator_sizes() -> None:
    assert lane.BODIES == MAX_AGENT_SLOTS
    assert lane.SLOTS == MAX_AGENT_SLOTS - 1
    assert lane.WARP == MAX_OBSTACLE_SLOTS
    assert lane.merge_exchange_passes(lane.WARP) == lane.PASSES_ROWS
    assert lane.merge_exchange_passes(lane.SLOTS) == lane.PASSES_SLOTS
