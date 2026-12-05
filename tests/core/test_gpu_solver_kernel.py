"""Check on a CUDA card that the solver kernel gives the plain solver's bits.

Contracts: on this card the kernel route equals core/geometry.py's plain solver bit for
bit for movement, Charge and the scripted bots' move probe, at 33 (an odd count, so the
padding runs), 512 and 1024 games, nested as the env nests them (games) and as the bots
do (games, then 10 actors), and again on a second run of the same program (a race
between warps would show as a differing run). Doubling the kernel's geometry tolerance
moves numbers, so the comparison can fail. The public helpers carry one Mosaic GPU call
when kernel_cards() holds and none otherwise, with the plain solver's bits either way;
where it holds, their compiled programs keep no square root, which only the plain
solver computes, so under vmap the platform switch never runs both routes.
With the processor backend on, a call placed on the processor of this machine stages the
route yet lowers without Mosaic and equals the plain solver there. Skipped without a
CUDA device or Mosaic GPU. Only the A40 and the RTX 5090 have passed; a failure on
another card means the kernel's results there differ from the plain solver's.
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import astuple
from typing import Any, cast

import jax
import numpy as np
import pytest
from tests.helpers import lane_solver_fixtures as fixtures

from marl_battlegrounds.core import _lane_solver as lane
from marl_battlegrounds.core import _solver_kernel as kernels
from marl_battlegrounds.core import geometry

type Solve = Callable[..., jax.Array]


def has_cuda() -> bool:
    try:
        return jax.device_count("cuda") > 0
    except RuntimeError:
        return False


pytest.importorskip("jax._src.lib.mosaic_gpu")
pytestmark = pytest.mark.skipif(not has_cuda(), reason="needs a CUDA device")
ACTORS = 10
# A square root instruction in compiled HLO text, such as "f32[32,10]{1,0} sqrt(";
# Mosaic's kernel travels as MLIR bytecode and never matches.
SQUARE_ROOT = re.compile(r"[\]}] r?sqrt\(")


def move(*arrays: Any) -> jax.Array:  # noqa: ANN401
    return geometry.project_movement_with_geometry(*arrays)


def charge(*arrays: Any) -> jax.Array:  # noqa: ANN401
    return geometry.project_charge_endpoints_with_geometry(*arrays)


def probe(*arrays: Any) -> jax.Array:  # noqa: ANN401
    return geometry.project_movement_with_geometry(
        *arrays, agent_agent_overlap_projection_passes=0, collision_projection_passes=4
    )


# Each call's settings, its public helper and how many vmaps nest it in a game step.
CALLS = {
    "movement": (fixtures.MOVEMENT, move, 1),
    "charge": (fixtures.CHARGE, charge, 1),
    "probe": (fixtures.PROBE, probe, 2),
}


def plain(settings: lane.Settings) -> Solve:
    def solve(*arrays: Any) -> jax.Array:  # noqa: ANN401
        return geometry._plain_solver(*arrays, *astuple(settings))  # pyright: ignore[reportPrivateUsage]

    return solve


def kernel(settings: lane.Settings) -> Solve:
    return kernels._kernel_route(geometry._plain_solver, settings)  # pyright: ignore[reportPrivateUsage]


def nest(function: Solve, depth: int) -> Solve:
    for _ in range(depth):
        function = jax.vmap(function)
    return cast(Solve, jax.jit(function))


def lower(function: Solve, depth: int, arrays: Any) -> jax.stages.Lowered:  # noqa: ANN401
    return cast(jax.stages.Wrapped, nest(function, depth)).lower(*arrays)


def compiled(function: Solve, depth: int, arrays: Any) -> str:  # noqa: ANN401
    return lower(function, depth, arrays).compile().as_text() or ""


def scene(name: str, games: int) -> tuple[np.ndarray, ...]:
    if name != "probe":
        return fixtures.crowded_scenes(games, seed=games)
    flat = fixtures.probe_scenes(games * ACTORS, seed=games)
    return tuple(a.reshape(games, ACTORS, *a.shape[1:]) for a in flat)


def assert_same_bits(got: jax.Array, want: jax.Array, case: str) -> None:
    got_bits = np.asarray(got).view(np.uint32)
    want_bits = np.asarray(want).view(np.uint32)
    differ = np.argwhere(got_bits != want_bits)
    assert not len(differ), (
        f"{case}: {len(differ)} of {want_bits.size} numbers differ, first at "
        f"{tuple(differ[0])}: {np.asarray(got)[tuple(differ[0])]} for "
        f"{np.asarray(want)[tuple(differ[0])]}"
    )


@pytest.fixture
def fresh_kernels() -> Iterator[None]:
    caches = (kernels._kernel, kernels.games_solver, kernels._kernel_route)  # pyright: ignore[reportPrivateUsage]
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


@pytest.mark.parametrize("games", [33, 512, 1024])
@pytest.mark.parametrize("name", list(CALLS))
def test_the_kernel_gives_the_plain_solvers_bits(name: str, games: int) -> None:
    settings, _, depth = CALLS[name]
    arrays = scene(name, games)
    want = nest(plain(settings), depth)(*arrays)
    solve = nest(kernel(settings), depth)
    for run in ("first", "second"):
        assert_same_bits(solve(*arrays), want, f"{name}, {games} games, {run} run")


def test_a_planted_change_in_the_kernel_moves_numbers(
    monkeypatch: pytest.MonkeyPatch, fresh_kernels: None
) -> None:
    settings, _, depth = CALLS["probe"]
    arrays = scene("probe", 512)
    want = np.asarray(nest(plain(settings), depth)(*arrays)).view(np.uint32)
    monkeypatch.setattr(lane, "GEOMETRY_EPSILON", 2 * geometry.GEOMETRY_EPSILON)
    got = np.asarray(nest(kernel(settings), depth)(*arrays)).view(np.uint32)
    assert (got != want).any()


@pytest.mark.parametrize("name", list(CALLS))
def test_the_public_helpers_run_the_kernel_alone_on_kernel_cards(name: str) -> None:
    settings, helper, depth = CALLS[name]
    arrays = scene(name, 32)
    program = lower(helper, depth, arrays).as_text()
    assert program.count("custom_call @mosaic_gpu") == int(kernels.kernel_cards())
    assert SQUARE_ROOT.search(compiled(plain(settings), depth, arrays))
    plain_kept = bool(SQUARE_ROOT.search(compiled(helper, depth, arrays)))
    assert plain_kept != kernels.kernel_cards()
    want = nest(plain(settings), depth)(*arrays)
    assert_same_bits(nest(helper, depth)(*arrays), want, f"{name} through its helper")


def test_a_call_placed_on_the_processor_lowers_the_plain_solver() -> None:
    try:
        processor = cast(Any, jax.devices("cpu")[0])
    except RuntimeError:
        pytest.skip("the processor backend is off; run with JAX_PLATFORMS=cuda,cpu")
    settings, helper, depth = CALLS["movement"]
    arrays = jax.device_put(scene("movement", 32), processor)
    staged = str(jax.make_jaxpr(jax.vmap(helper))(*arrays))
    assert ("platform_index" in staged) == kernels.kernel_cards()
    with jax.default_device(processor):
        program = lower(helper, depth, arrays).as_text()
        got = nest(helper, depth)(*arrays)
        want = nest(plain(settings), depth)(*arrays)
    assert "mosaic_gpu" not in program
    assert got.devices() == {processor}
    assert_same_bits(got, want, "movement placed on the processor")
