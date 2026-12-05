"""Check the GRU's whole-sequence path against the one-step Flax path.

ScannedRNN (MAPPO, IPPO, HAPPO's dense route, 128 wide) and QMIX's
QMIXScannedGRU (256 wide) run Flax's GRUCell one step at a time (_flax_gru_scan)
for a one-step call and at initialization, and _hoisted_gru_scan (every input
product at once, then the hidden scan) for a longer sequence. Against a
reference module that runs Flax's own scan over its GRUCell: starting weights
and one-step memory and outputs are equal bit for bit. Against _flax_gru_scan
over the same sequence: memory, outputs and the gradients of a scalar loss with
respect to weights, starting memory and inputs agree within 1e-12 of each
leaf's largest value in float64 and 1e-5 in float32, at lengths 2, 32 and 132,
with resets at the first step and inside the sequence, invalid rows inside it
and a slot that is never valid (an absent agent); so do a forward-mode product
(jvp) and a second derivative in float64. These equalities bind _gru_gates to
the installed Flax's GRUCell equations.
"""

import functools
from collections.abc import Callable
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import DTypeLike

from marl_battlegrounds.baselines.ppo import (
    ScannedRNN,
    _flax_gru_scan,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.baselines.qmix import QMIXScannedGRU


class _FlaxScan(nn.Module):
    # Flax's own scan over its GRUCell, the reference for both paths.
    size: int

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(
        self, carry: Array, inputs: tuple[Array, Array, Array]
    ) -> tuple[Array, Array]:
        features, resets, valid = inputs
        before = jnp.where((resets & valid)[..., None], 0.0, carry)
        updated, output = cast(
            tuple[Array, Array],
            nn.GRUCell(features=self.size, name="GRUCell_1")(before, features),
        )
        return jnp.where(valid[..., None], updated, carry), jnp.where(
            valid[..., None], output, 0.0
        )


class _Stepwise(nn.Module):
    # The same weights through the one-step path over every step.
    size: int

    @nn.compact
    def __call__(
        self, carry: Array, inputs: tuple[Array, Array, Array]
    ) -> tuple[Array, Array]:
        cell = nn.GRUCell(features=self.size, name="GRUCell_1")
        return _flax_gru_scan(cell, carry, inputs)


type Tree = Any
type Apply = Callable[[Tree, Array, tuple[Array, Array, Array]], tuple[Array, Array]]
MODULES: dict[int, type[nn.Module]] = {128: ScannedRNN, 256: QMIXScannedGRU}


def _paths(size: int) -> tuple[Apply, Apply]:
    # The module's own call (sequence path above one step) and the step path.
    return cast(Apply, MODULES[size]().apply), cast(Apply, _Stepwise(size).apply)


def _rows(
    size: int, length: int, dtype: DTypeLike
) -> tuple[Array, Array, Array, Array]:
    keys = jax.random.split(jax.random.key(size + length), 4)
    features = jax.random.normal(keys[0], (length, 3, 5, size), dtype)
    carry = jax.random.normal(keys[1], (3, 5, size), dtype)
    resets = jax.random.uniform(keys[2], (length, 3, 5)) < 0.15
    resets = resets.at[0].set(True)
    valid = jax.random.uniform(keys[3], (length, 3, 5)) < 0.8
    valid = valid.at[:, 2, 4].set(False)  # a slot that never plays
    return carry, features, resets, valid


def _init(size: int, dtype: DTypeLike = jnp.float32) -> Tree:
    carry, features, resets, valid = _rows(size, 1, jnp.float32)
    params = MODULES[size]().init(jax.random.key(4), carry, (features, resets, valid))

    def cast_leaf(leaf: Array) -> Array:
        return leaf.astype(dtype)

    return jax.tree.map(cast_leaf, params)


@pytest.mark.parametrize("size", [128, 256])
def test_one_step_and_starting_weights_equal_flax_bit_for_bit(size: int) -> None:
    carry, features, resets, valid = _rows(size, 1, jnp.float32)
    params = _init(size)
    reference = _FlaxScan(size).init(
        jax.random.key(4), carry, (features, resets, valid)
    )
    for new, old in zip(
        jax.tree.leaves(params), jax.tree.leaves(reference), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(new), np.asarray(old))
    rows = (features, resets, valid)
    now = cast(Apply, jax.jit(_paths(size)[0]))(params, carry, rows)
    expected = cast(Apply, jax.jit(cast(Apply, _FlaxScan(size).apply)))(
        params, carry, rows
    )
    for new, old in zip(jax.tree.leaves(now), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(new), np.asarray(old))


def _loss(
    apply: Apply, params: Tree, carry: Array, features: Array, rows: tuple[Array, Array]
) -> Array:
    memory, output = apply(params, carry, (features, *rows))
    weights = jnp.linspace(-1.0, 1.0, output.size).reshape(output.shape)
    return jnp.sum(output * weights) + 0.5 * jnp.sum(memory**2)


def _close(actual: Tree, expected: Tree, bar: float) -> None:
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        got, want = np.asarray(a), np.asarray(b)
        assert np.abs(got - want).max() <= bar * max(np.abs(want).max(), 1e-30)


@pytest.mark.parametrize("size", [128, 256])
@pytest.mark.parametrize("length", [2, 32, 132])
@pytest.mark.parametrize(("dtype", "bar"), [(jnp.float64, 1e-12), (jnp.float32, 1e-5)])
def test_the_sequence_path_equals_the_step_path(
    size: int, length: int, dtype: DTypeLike, bar: float
) -> None:
    with jax.enable_x64(dtype == jnp.float64):
        carry, features, resets, valid = _rows(size, length, dtype)
        params = _init(size, dtype)
        rows = (resets, valid)
        new, old = _paths(size)
        _close(
            jax.jit(new)(params, carry, (features, *rows)),
            jax.jit(old)(params, carry, (features, *rows)),
            bar,
        )

        def gradient(apply: Apply) -> Tree:
            loss = functools.partial(_loss, apply)
            grad = cast(Callable[..., Tree], jax.grad(loss, argnums=(0, 1, 2)))
            return grad(params, carry, features, rows)

        _close(
            jax.jit(functools.partial(gradient, new))(),
            jax.jit(functools.partial(gradient, old))(),
            bar,
        )


@pytest.mark.parametrize("size", [128, 256])
def test_forward_mode_and_second_derivatives_agree_in_float64(size: int) -> None:
    with jax.enable_x64(True):
        carry, features, resets, valid = _rows(size, 32, jnp.float64)
        params = _init(size, jnp.float64)
        rows = (resets, valid)

        def ones(leaf: Array) -> Array:
            return jnp.ones_like(leaf)

        tangent = jax.tree.map(ones, params)
        new, old = _paths(size)

        def forward(apply: Apply) -> tuple[Array, Array]:
            def loss(p: Tree) -> Array:
                return _loss(apply, p, carry, features, rows)

            return jax.jvp(loss, (params,), (tangent,))

        def hessian_vector(apply: Apply) -> Tree:
            def loss(p: Tree) -> Array:
                return _loss(apply, p, carry, features, rows)

            grad = cast(Callable[[Tree], Tree], jax.grad(loss))
            return jax.jvp(grad, (params,), (tangent,))[1]

        for derivative in (forward, hessian_vector):
            _close(
                jax.jit(functools.partial(derivative, new))(),
                jax.jit(functools.partial(derivative, old))(),
                1e-12,
            )
