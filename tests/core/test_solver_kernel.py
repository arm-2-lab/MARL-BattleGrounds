"""Check how core/_solver_kernel.py folds games, differentiates and picks its route.

Contracts: fold_games hands nested vmaps, unbatched arguments, odd counts and zero games
to the games function in one call holding every game, and splits the results back.
games_solver pads an odd count to whole blocks, drops the padding and returns zero games
without a launch. The kernel route returns the games function's positions with the
plain solver's derivatives (jvp, grad, Hessian and grad under vmap), one games call a
batch. A polynomial stand-in takes the plain solver's place there, because the plain
solver's own gradients are NaN; on whole and quarter-unit inputs its every result is
exact, so no compiler fusion can move a bit, and its games function adds 1024, so the
positions show which route made them. route stages the kernel only for the three proven
settings, the simulator's shapes and kinds, inputs on no device but CUDA and cards that
take the kernel; staged on the processor it still returns the plain solver's positions
bit for bit. kernel_cards holds only when JAX has a CUDA backend, Mosaic GPU's bindings
load and every CUDA device has compute capability 8.0 or newer, tested or not. An export
with a symbolic
games count never hands that count to the games solver; with Mosaic GPU installed, a
fixed-count CUDA export carries one kernel call and a symbolic one none. Without Mosaic
GPU, geometry imports and moves bodies.
"""

import functools
import os
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from dataclasses import astuple
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.helpers import lane_solver_fixtures as fixtures

import marl_battlegrounds
from marl_battlegrounds.core import _solver_kernel as kernels
from marl_battlegrounds.core import geometry
from marl_battlegrounds.core._lane_solver import Settings

type Solve = Callable[..., jax.Array]
SCENE = fixtures.crowded_scenes(4, seed=31)
ONE = tuple(jnp.asarray(a[0]) for a in SCENE)


def fold_recorder() -> tuple[Solve, list[int]]:
    counts: list[int] = []

    def solve(a: jax.Array, b: jax.Array) -> jax.Array:
        jax.debug.callback(functools.partial(counts.append, a.shape[0]))
        return a * 2 + b[..., None]

    folded = kernels.fold_games(solve)

    def one(a: jax.Array, b: jax.Array) -> jax.Array:
        return folded(a[None], b[None])[0]

    return one, counts


@pytest.mark.parametrize("batch", [(3, 5), (7,), (0,)])
def test_fold_games_reaches_the_games_function_once_with_every_game(
    batch: tuple[int, ...],
) -> None:
    one, counts = fold_recorder()
    rng = np.random.default_rng(len(batch))
    a = jnp.asarray(rng.normal(size=(*batch, 10, 2)), jnp.float32)
    b = jnp.asarray(rng.normal(size=(*batch, 10)), jnp.float32)
    call = one
    for _ in batch:
        call = jax.vmap(call)
    got = cast(jax.Array, jax.jit(call)(a, b))
    assert counts == [int(np.prod(batch))]
    np.testing.assert_array_equal(got, a * 2 + b[..., None])


def test_fold_games_broadcasts_an_unbatched_argument() -> None:
    one, counts = fold_recorder()
    rng = np.random.default_rng(1)
    a = jnp.asarray(rng.normal(size=(3, 10, 2)), jnp.float32)
    b = jnp.asarray(rng.normal(size=10), jnp.float32)
    got = cast(jax.Array, jax.jit(jax.vmap(one, in_axes=(0, None)))(a, b))
    assert counts == [3]
    np.testing.assert_array_equal(got, a * 2 + b[:, None])


def test_games_solver_pads_to_whole_blocks_and_drops_the_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocks: list[int] = []
    x, y = kernels.BODY_FIELDS.index("x"), kernels.BODY_FIELDS.index("y")

    def kernel(count: int, settings: Settings) -> Callable[..., tuple[jax.Array, ...]]:
        blocks.append(count)

        def run(body: jax.Array, rows: jax.Array) -> tuple[jax.Array, ...]:
            return body[x], body[y]

        return run

    monkeypatch.setattr(kernels, "_kernel", kernel)
    games = tuple(jnp.asarray(a[:3]) for a in SCENE)
    got = kernels.games_solver(fixtures.MOVEMENT)(*games)
    assert blocks == [2]
    np.testing.assert_array_equal(got, games[0])
    empty = kernels.games_solver(fixtures.MOVEMENT)(*(a[:0] for a in games))
    assert empty.shape == (0, kernels.BODIES, 2)
    assert blocks == [2]


def smooth_solver(
    positions: jax.Array,
    radii: jax.Array,
    deltas: jax.Array,
    active: jax.Array,
    alive: jax.Array,
    width: jax.Array,
    *rest: object,
) -> jax.Array:
    moved = positions + deltas * jnp.where(active & alive, 1.0, 0.5)[:, None]
    return moved * moved * radii[:, None] + moved


def smooth(*arrays: jax.Array) -> jax.Array:
    return smooth_solver(*arrays, *astuple(fixtures.MOVEMENT))


def quarter_units(scene: fixtures.Scene) -> tuple[jax.Array, ...]:
    positions, radii, deltas, *rest = scene
    quantized = np.round(positions), np.round(radii * 4) / 4, np.round(deltas * 2) / 2
    return tuple(jnp.asarray(a) for a in (*quantized, *rest))


@pytest.fixture
def kernel_route(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Solve, list[int]]]:
    counts: list[int] = []

    def games_solver(settings: Settings) -> Solve:
        def solve(*arrays: jax.Array) -> jax.Array:
            jax.debug.callback(functools.partial(counts.append, arrays[0].shape[0]))
            return jax.vmap(smooth)(*arrays) + 1024

        return solve

    monkeypatch.setattr(kernels, "games_solver", games_solver)
    kernels._kernel_route.cache_clear()  # pyright: ignore[reportPrivateUsage]
    yield kernels._kernel_route(smooth_solver, fixtures.MOVEMENT), counts  # pyright: ignore[reportPrivateUsage]
    kernels._kernel_route.cache_clear()  # pyright: ignore[reportPrivateUsage]


def derivative(name: str, call: Solve, *games: jax.Array) -> Any:  # noqa: ANN401
    positions, radii, deltas, *rest = games

    def move(p: jax.Array, d: jax.Array) -> jax.Array:
        return call(p, radii, d, *rest)

    def loss(p: jax.Array, d: jax.Array) -> jax.Array:
        return move(p, d).sum()

    transforms: dict[str, Callable[[jax.Array, jax.Array], Any]] = {
        "jvp": lambda p, d: jax.jvp(move, (p, d), (d, p)),
        "grad": jax.grad(loss, argnums=(0, 1)),
        "hessian": jax.hessian(loss),
    }
    if name in transforms:
        return transforms[name](positions, deltas)

    def one_game(*game: jax.Array) -> Any:  # noqa: ANN401
        return derivative("grad", call, *game)

    return jax.vmap(one_game)(*games)


@pytest.mark.parametrize("name", ["jvp", "grad", "hessian", "grad under vmap"])
def test_kernel_route_gives_the_games_positions_and_the_plain_derivatives(
    name: str, kernel_route: tuple[Solve, list[int]]
) -> None:
    kernel, counts = kernel_route
    games = quarter_units(SCENE)
    one = tuple(a[0] for a in games)
    forward = cast(jax.Array, jax.jit(kernel)(*one))
    np.testing.assert_array_equal(forward, smooth(*one) + 1024)
    counts.clear()
    used = games if name == "grad under vmap" else one
    got = cast(Any, jax.jit(functools.partial(derivative, name, kernel))(*used))
    want = cast(Any, jax.jit(functools.partial(derivative, name, smooth))(*used))
    if name == "jvp":
        want = (want[0] + 1024, want[1])
    for got_leaf, want_leaf in zip(
        jax.tree.leaves(got), jax.tree.leaves(want), strict=True
    ):
        assert (np.asarray(want_leaf) != 0).any()
        np.testing.assert_array_equal(got_leaf, want_leaf)
    assert counts and set(counts) == {len(SCENE[0]) if name == "grad under vmap" else 1}


def plain(settings: Settings) -> Solve:
    def solve(*arrays: Any) -> jax.Array:  # noqa: ANN401
        return geometry._plain_solver(*arrays, *astuple(settings))  # pyright: ignore[reportPrivateUsage]

    return solve


def move(*arrays: Any) -> jax.Array:  # noqa: ANN401
    return geometry.project_movement_with_geometry(*arrays)


def charge(*arrays: Any) -> jax.Array:  # noqa: ANN401
    return geometry.project_charge_endpoints_with_geometry(*arrays)


def probe(*arrays: Any) -> jax.Array:  # noqa: ANN401
    return geometry.project_movement_with_geometry(
        *arrays, agent_agent_overlap_projection_passes=0, collision_projection_passes=4
    )


@pytest.fixture
def staged(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Settings]]:
    calls: list[Settings] = []

    def kernel_route(solver: Solve, settings: Settings) -> Solve:
        calls.append(settings)

        def marker(*arrays: jax.Array) -> jax.Array:
            return jnp.full((kernels.BODIES, 2), jnp.nan, jnp.float32)

        return marker

    monkeypatch.setattr(kernels, "kernel_cards", lambda: True)
    monkeypatch.setattr(kernels, "_kernel_route", kernel_route)
    # Every jax.jit of the same function shares one staging cache, so a cached
    # program would skip route() and leave calls empty whatever route decides.
    jax.clear_caches()
    yield calls
    jax.clear_caches()


def test_the_simulator_and_the_bots_stage_the_kernel_with_the_proven_settings_only(
    staged: list[Settings],
) -> None:
    calls = [(move, fixtures.MOVEMENT), (charge, fixtures.CHARGE)]
    calls.append((probe, fixtures.PROBE))
    for helper, settings in calls:
        got = cast(jax.Array, jax.jit(helper)(*ONE))
        want = cast(jax.Array, jax.jit(plain(settings))(*ONE))
        np.testing.assert_array_equal(got, want)
    assert staged == [settings for _, settings in calls]
    assert set(staged) == kernels.PROVEN_SETTINGS


def three_rounds(*arrays: Any) -> jax.Array:  # noqa: ANN401
    return geometry.project_movement_with_geometry(
        *arrays, agent_agent_overlap_projection_passes=0, collision_projection_passes=3
    )


REFUSALS = ["eager", "unproven settings", "shape", "kind", "cards without the kernel"]


@pytest.mark.parametrize("case", REFUSALS)
def test_route_runs_the_plain_solver_outside_the_kernel_case(
    case: str, staged: list[Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    arrays, helper, settings = list(ONE), move, fixtures.MOVEMENT
    if case == "unproven settings":
        helper, settings = three_rounds, Settings(0, 3, 4, False)
    elif case == "shape":
        arrays[7] = arrays[7][:16]
    elif case == "kind":
        arrays[1] = arrays[1].astype(jnp.float16)
    elif case == "cards without the kernel":
        monkeypatch.setattr(kernels, "kernel_cards", lambda: False)
    call = cast(Solve, helper if case == "eager" else jax.jit(helper))
    np.testing.assert_array_equal(call(*arrays), plain(settings)(*arrays))
    assert staged == []


# Each case: the CUDA cards' compute capabilities (None: no CUDA backend), whether
# Mosaic GPU's bindings load, and whether the kernel may be staged.
GATES: dict[str, tuple[list[str] | None, bool, bool]] = {
    "the oldest card": (["8.0"], True, True),
    "untested newer cards": (["8.9", "9.0", "10.0", "12.0"], True, True),
    "an older card": (["7.5"], True, False),
    "mixed cards": (["12.0", "7.5"], True, False),
    "no CUDA backend": (None, True, False),
    "no Mosaic bindings": (["12.0"], False, False),
}


@pytest.mark.parametrize("case", list(GATES))
def test_kernel_cards_needs_cuda_mosaic_and_capability_8_or_newer(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cards, bindings, want = GATES[case]

    def devices(backend: str) -> list[types.SimpleNamespace]:
        if cards is None or backend != "cuda":
            raise RuntimeError(f"Unknown backend {backend}")
        return [types.SimpleNamespace(compute_capability=card) for card in cards]

    monkeypatch.setattr(jax, "devices", devices)
    # None in sys.modules makes the import raise ModuleNotFoundError.
    fake = types.ModuleType("jax._src.lib.mosaic_gpu") if bindings else None
    monkeypatch.setitem(sys.modules, "jax._src.lib.mosaic_gpu", fake)
    assert kernels.kernel_cards.__wrapped__() is want


def export(games: int | str) -> str:
    count = jax.export.symbolic_shape(games)[0] if isinstance(games, str) else games
    specs = [
        jax.ShapeDtypeStruct((count, *shape), kind)
        for shape, kind in zip(kernels._SHAPES, kernels._KINDS, strict=True)  # pyright: ignore[reportPrivateUsage]
    ]
    exported = jax.export.export(jax.jit(jax.vmap(move)), platforms=["cuda"])(*specs)
    return exported.mlir_module()


def test_a_symbolic_export_never_hands_its_count_to_the_games_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts: list[object] = []

    def games_solver(settings: Settings) -> Solve:
        def solve(*arrays: jax.Array) -> jax.Array:
            counts.append(arrays[0].shape[0])
            return jax.vmap(plain(settings))(*arrays)

        return solve

    monkeypatch.setattr(kernels, "games_solver", games_solver)
    monkeypatch.setattr(kernels, "kernel_cards", lambda: True)
    kernels._kernel_route.cache_clear()  # pyright: ignore[reportPrivateUsage]
    try:
        export("g")
        assert all(type(c) is int for c in counts)
        export(4)
    finally:
        kernels._kernel_route.cache_clear()  # pyright: ignore[reportPrivateUsage]
    assert 4 in counts


def test_a_cuda_export_carries_one_kernel_call_for_a_fixed_count_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("jax._src.lib.mosaic_gpu")
    monkeypatch.setattr(kernels, "kernel_cards", lambda: True)
    kernels._kernel_route.cache_clear()  # pyright: ignore[reportPrivateUsage]
    try:
        fixed, symbolic = export(4), export("g")
    finally:
        kernels._kernel_route.cache_clear()  # pyright: ignore[reportPrivateUsage]
    assert fixed.count("custom_call @mosaic_gpu") == 1
    assert symbolic.count("custom_call @mosaic_gpu") == 0


WITHOUT_MOSAIC = """
import importlib.abc
import sys

MISSING = (
    "jax.experimental.mosaic",
    "jax.experimental.pallas",
    "jax._src.lib.mosaic_gpu",
)


class Missing(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.startswith(MISSING):
            raise ModuleNotFoundError(name)
        return None


sys.meta_path.insert(0, Missing())
import jax
import jax.numpy as jnp
import numpy as np
from tests.helpers import lane_solver_fixtures as fixtures
from marl_battlegrounds.core import geometry

one = [jnp.asarray(a[0]) for a in fixtures.crowded_scenes(1, seed=5)]
move = geometry.project_movement_with_geometry
for call in (move, jax.jit(move)):
    assert np.isfinite(np.asarray(call(*one))).all()
print("moved")
"""


def test_geometry_moves_bodies_without_mosaic_gpu() -> None:
    source = Path(marl_battlegrounds.__file__).parents[1]
    root = Path(__file__).parents[2]
    path = os.pathsep.join([str(source), str(root)])
    result = subprocess.run(
        [sys.executable, "-c", WITHOUT_MOSAIC],
        env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": path},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("moved")
