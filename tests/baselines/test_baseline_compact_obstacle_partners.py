"""Check obstacle mirror partners matched from compact rows against per-actor ones.

_compact_obstacle_partners reads the first roster row of the stored compact
observations. On a reset of each of the 52 maps, with both spawn ends, its one
result equals team_obstacle_partners of Team A's and of Team B's expanded
actors at every slot, bit for bit; so does a padded 2v2 roster. A stored
rollout whose map changes between steps (map 3 at step 0, map 47 at step 1,
map 17 at step 2, whose partner rows all differ) gets each step's own
partners, not step 0's.
The PPO update's reflection (_reflected_minibatch), given the picked rows'
compact partners, returns the same reflected view, categorical mask and mapped
actions as the per-minibatch computation on recurrent (G,T,E,5) and
feedforward (G,Q,5) leading axes.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from tests.helpers.evaluation_fixtures import evaluation_env_config

from marl_battlegrounds.baselines.actions import (
    categorical_action_mask,
    mirror_action_indices,
)
from marl_battlegrounds.baselines.inputs import (
    _compact_obstacle_partners,  # pyright: ignore[reportPrivateUsage]
    spawn_frame_flag,
    team_obstacle_partners,
)
from marl_battlegrounds.baselines.ppo import (
    _reflected_minibatch,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.core.types import ActionMask
from marl_battlegrounds.environment import EnvironmentState, make
from marl_battlegrounds.evaluation.policy_execution import system_inputs
from marl_battlegrounds.policies.input import (
    ActorInput,
    Observations,
    build_team_actor_input,
    mirror_team_view,
)
from marl_battlegrounds.tasks import balanced_spawn_configs


def _reset(map_id: int, seed: int) -> tuple[Observations, EnvironmentState]:
    env = make("tdm", map_id=map_id, num_envs=2, balance_spawn_locations=True)
    return env.reset(jax.random.key(seed))


def _expanded(observations: Observations, team: int) -> Array:
    return team_obstacle_partners(
        jax.vmap(build_team_actor_input, in_axes=(0, None))(observations, team)
    )


def _same(actual: Array, expected: Array) -> None:
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_compact_partners_equal_both_expanded_teams_on_every_map() -> None:
    for map_id in range(52):
        observations, _ = _reset(map_id, map_id)
        compact = _compact_obstacle_partners(observations)
        assert compact.shape == (2, 32)
        for team in (0, 1):
            per_slot = _expanded(observations, team)
            for slot in range(5):
                _same(compact, per_slot[:, slot])


def test_compact_partners_equal_the_expanded_team_on_a_padded_roster() -> None:
    config = balanced_spawn_configs(
        evaluation_env_config(team_sizes=(2, 2)), num_envs=2
    )
    observations, _ = make("tdm", env_config=config, num_envs=2).reset(
        jax.random.key(11)
    )
    compact = _compact_obstacle_partners(observations)
    for team in (0, 1):
        per_slot = _expanded(observations, team)
        for slot in range(5):
            _same(compact, per_slot[:, slot])


def _stack(*rows: Array) -> Array:
    return jnp.stack(rows)


def _step(observations: Observations, step: int) -> Observations:
    def take(leaf: Array) -> Array:
        return leaf[step]

    return jax.tree.map(take, observations)


def _rollout() -> tuple[Observations, list[EnvironmentState]]:
    resets = [_reset(map_id, 7) for map_id in (3, 47, 17)]
    stacked = jax.tree.map(_stack, *[r[0] for r in resets])
    return stacked, [r[1] for r in resets]


def test_a_map_change_inside_a_rollout_keeps_each_steps_own_partners() -> None:
    observations, _ = _rollout()
    compact = _compact_obstacle_partners(observations)
    assert compact.shape == (3, 2, 32)
    for step in range(3):
        _same(compact[step], _expanded(_step(observations, step), 0)[:, 0])
    # The three maps' partners differ, so a step reading another's fails.
    for a, b in ((0, 1), (1, 2), (0, 2)):
        assert not np.array_equal(np.asarray(compact[a]), np.asarray(compact[b]))


def _per_minibatch_reflection(
    actors: ActorInput, mask: ActionMask, actions: Array
) -> tuple[ActorInput, Array, Array]:
    flag = spawn_frame_flag(actors, "left")
    view, frame_mask = mirror_team_view(
        actors, mask, flag, obstacle_partners=team_obstacle_partners(actors)
    )
    return (
        view,
        categorical_action_mask(frame_mask),
        mirror_action_indices(actions, flag),
    )


@pytest.mark.parametrize("recurrent", [True, False])
def test_the_update_reflection_with_compact_partners_equals_the_per_minibatch_one(
    recurrent: bool,
) -> None:
    observations, states = _rollout()
    masks = jax.tree.map(
        _stack,
        *[
            system_inputs(_step(observations, step), state, team=0).action_mask
            for step, state in enumerate(states)
        ],
    )
    partners = _compact_obstacle_partners(observations)
    # Two gradient groups picking games in another order: (G,T,E,5) and (G,Q,5).
    if recurrent:

        def pick(value: Array) -> Array:
            return jnp.swapaxes(jnp.take(value, jnp.array([[1], [0]]), axis=1), 0, 1)
    else:

        def pick(value: Array) -> Array:
            return value[jnp.array([[2, 0], [1, 2]]), jnp.array([[1, 0], [0, 1]])]

    compact = jax.tree.map(pick, observations)
    expand = build_team_actor_input
    for _ in range(3 if recurrent else 2):
        expand = jax.vmap(expand, in_axes=(0, None))
    actors = expand(compact, 0)
    mask = jax.tree.map(pick, masks)
    actions = jnp.broadcast_to(
        jnp.arange(5, dtype=jnp.int32) * 37, mask.move_mask.shape[:-1]
    )
    compact_route = _reflected_minibatch(actors, mask, actions, "left", pick(partners))
    per_minibatch = _per_minibatch_reflection(actors, mask, actions)
    for actual, expected in zip(
        jax.tree.leaves(compact_route), jax.tree.leaves(per_minibatch), strict=True
    ):
        _same(actual, expected)
