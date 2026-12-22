"""Check that a centralized critic reads one physical row per game.

A game's five critic rows are copies of one physical view. Contracts, all up to
float32 rounding against a critic that reads five written-out copies: rollout and
final values with one game memory, with the model's joined blocks and with HyperMARL,
where the five slots keep their own values; the joint actor and critic loss and its
gradients, for five different critic memories and for a group with no samples; and the
separate critic pass of the other sharing modes. Batches of one game and rollouts with
no valid step keep their memory. The first critic layer sees one row per game when
values are computed and in every minibatch of a real update.
"""

# pyright: reportPrivateUsage=false
import functools
import operator
from collections.abc import Iterator
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.extend.core import Jaxpr, subjaxprs
from tests.baselines.test_baseline_ppo import (
    numerical_batch,  # noqa: F401  # pyright: ignore[reportUnusedImport]
)
from tests.helpers.training_learner_helpers import scanner

from marl_battlegrounds.baselines import ppo
from marl_battlegrounds.baselines.agent_models.interface import JoinedSizes
from marl_battlegrounds.baselines.config import HyperMARLConfig, PPOConfig
from marl_battlegrounds.training import make_training_schedule, prepare_training_content
from marl_battlegrounds.training.learner import (
    _ppo_state,
    build_ppo_batch,
    init_learner,
)

type Numerical = tuple[ppo.PPOTrainState, ppo.PPOMinibatch, PPOConfig]

WIDTH = 920
HYPER = HyperMARLConfig(enabled=True, hypernet_hidden_dims=(8,))


def _close(actual: ppo.Tree, expected: ppo.Tree) -> None:
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for left, right in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert left.shape == right.shape and left.dtype == right.dtype
        np.testing.assert_allclose(left, right, atol=2e-6, rtol=2e-5)


def _dots(jaxpr: Jaxpr) -> Iterator[tuple[int, ...]]:
    for equation in jaxpr.eqns:
        if equation.primitive.name == "dot_general":
            yield cast(Any, equation.invars[0].aval).shape
    for inner in subjaxprs(jaxpr):
        yield from _dots(inner)


def _dots_of(width: int, function: Any, *arguments: Any) -> list[tuple[int, ...]]:  # noqa: ANN401
    traced = jax.make_jaxpr(function)(*arguments)
    return [shape for shape in _dots(traced.jaxpr) if shape[-1] == width]


@functools.cache
def _critic(kind: str) -> ppo.Tree:
    config = PPOConfig(hypermarl=HYPER) if kind == "hypermarl" else PPOConfig()
    sizes = JoinedSizes("agent_model", 7, 7) if kind == "joined" else None
    return ppo.initialize_ppo(
        jax.random.key(3), config, joined_sizes=sizes
    ).critic_params


@pytest.mark.parametrize("kind", ("plain", "joined", "hypermarl"))
@pytest.mark.parametrize("steps, games", ((4, 3), (1, 1)))
def test_values_match_five_written_out_rows(kind: str, steps: int, games: int) -> None:
    rng = np.random.default_rng(steps)
    shape = (steps, games, 5)
    features = jnp.asarray(rng.normal(size=(steps, games, WIDTH)), jnp.float32)
    memory = jnp.asarray(rng.normal(0, 0.1, (games, 1, 128)), jnp.float32)
    memory = jnp.broadcast_to(memory, (games, 5, 128))
    starts = jnp.asarray(rng.random((steps, games)) < 0.3)
    valid = jnp.asarray(rng.random((steps, games)) < 0.7).at[0].set(True)
    joined = (
        {"agent_model": jnp.asarray(rng.normal(size=(*shape, 7)), jnp.float32)}
        if kind == "joined"
        else None
    )
    hyper = HYPER if kind == "hypermarl" else None
    classes = jnp.broadcast_to(jnp.arange(5), shape) if hyper else None
    actual = ppo._critic_network_values(
        _critic(kind),
        memory,
        features,
        starts,
        valid,
        joined=joined,
        hypermarl=hyper,
        class_ids=classes,
    )
    expected = ppo.RecurrentValueNet(hypermarl=hyper).apply(
        _critic(kind),
        memory,
        jnp.broadcast_to(features[:, :, None], (*shape, WIDTH)),
        jnp.broadcast_to(starts[..., None], shape),
        jnp.broadcast_to(valid[..., None], shape),
        joined=joined,
        class_ids=classes,
    )
    _close(actual, expected)
    assert actual[0].shape == (games, 5, 128) and actual[1].shape == shape
    spread = np.ptp(np.asarray(actual[1]), axis=-1).max()
    assert (spread > 1e-4) == (kind != "plain")


def test_values_keep_a_game_memory_when_no_step_is_valid() -> None:
    memory = jnp.broadcast_to(jnp.linspace(-1, 1, 128), (2, 5, 128))
    flags = jnp.zeros((3, 2), bool)
    final, _ = ppo._critic_network_values(
        _critic("plain"), memory, jnp.ones((3, 2, WIDTH)), ~flags, flags
    )
    np.testing.assert_array_equal(final, memory)


def test_a_rollout_critic_reads_one_row_per_game() -> None:
    flags = jnp.zeros((4, 3), bool)
    shapes = _dots_of(
        WIDTH,
        ppo._critic_network_values,
        _critic("plain"),
        jnp.zeros((3, 5, 128)),
        jnp.zeros((4, 3, WIDTH)),
        flags,
        ~flags,
    )
    assert shapes == [(4, 3, WIDTH)]


def _compact(batch: ppo.PPOMinibatch) -> tuple[ppo.PPOMinibatch, ppo.PPOMinibatch]:
    physical = batch.critic_features[..., 0, :]
    memory = jax.random.normal(jax.random.key(8), batch.critic_memory.shape) * 0.1
    # The first group misses a game's samples and the second has none at all.
    empty = jnp.zeros_like(batch.critic_samples[1])
    one = batch._replace(
        critic_features=physical,
        critic_memory=memory,
        critic_samples=batch.critic_samples.at[0, :, 1].set(False).at[1].set(empty),
        actor_samples=batch.actor_samples.at[1].set(empty),
    )
    copies = jnp.broadcast_to(physical[..., None, :], batch.critic_features.shape)
    return one, one._replace(critic_features=copies)


@pytest.mark.parametrize("input_scale", (1.0, 0.01))
def test_joint_loss_matches_five_written_out_rows(
    numerical_batch: Numerical,  # noqa: F811
    input_scale: float,
) -> None:
    state, batch, config = numerical_batch
    one, copies = _compact(batch)
    loss = jax.value_and_grad(
        functools.partial(
            ppo._joint_recurrent_loss_with_metrics,
            config=PPOConfig(
                rollout_length=config.rollout_length,
                value_normalization=False,
                input_scale=input_scale,
            ),
            method="mappo",
        ),
        has_aux=True,
    )
    both = (state.actor_params, state.critic_params)
    grouped = jax.vmap(loss, in_axes=(None, 0))
    result = grouped(both, one)
    _close(result, grouped(both, copies))
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(result))
    assert all(not np.any(leaf[1]) for leaf in jax.tree.leaves(result[1][1]))
    first = jax.tree.map(operator.itemgetter(0), one)
    shape = first.critic_features.shape
    assert _dots_of(shape[-1], loss, both, first) == [shape]


def test_the_separate_critic_pass_matches_five_written_out_rows(
    numerical_batch: Numerical,  # noqa: F811
) -> None:
    state, batch, config = numerical_batch

    def loss(params: ppo.Tree, group: ppo.PPOMinibatch) -> Array:
        return ppo._critic_loss(params, group, config)

    one, copies = _compact(batch)
    grouped = jax.vmap(jax.value_and_grad(loss), in_axes=(None, 0))
    _close(grouped(state.critic_params, one), grouped(state.critic_params, copies))


def test_a_real_update_reads_one_physical_row_per_game() -> None:
    settings = PPOConfig(rollout_length=4, minibatches=2, groups=1, epochs=1)
    collection, state = init_learner(
        schedule=make_training_schedule(total_env_steps=16, num_envs=4),
        seed=21,
        ppo=settings,
        prepared=prepare_training_content(),
        metrics="none",
    )
    _, rollout = scanner(collection, settings.rollout_length)(state.carry)
    batch, _ = build_ppo_batch(state, rollout, ppo=settings)
    update = functools.partial(ppo.update_ppo, config=settings, method="mappo")
    shapes = _dots_of(WIDTH, update, _ppo_state(state), batch, jax.random.key(5))
    assert shapes and all(shape[-3:] == (4, 2, WIDTH) for shape in shapes)
