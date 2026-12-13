"""Checks LIAM's predator-prey port (predator_prey.py).

Run in .venv-outside, outside the two-stage gate::

    JAX_PLATFORMS=cpu UV_PROJECT_ENVIRONMENT=.venv-outside uv run --no-sync \\
        pytest scripts/paper_experiments/outside_environments/tests

Contracts checked:

- The teams: Team A is the prey (observations 14 wide, 5 actions), Team B the three
  predators (16 wide, 5 actions each), and the global state joins all four (62).
- Actions keep LIAM's meaning (1 is +x, 2 is -x, 3 is +y, 4 is -y), and one push
  from rest in open space gives the fork's physics: velocity first, from a force of
  mass times acceleration squared, capped at the top speed, then the move.
- The walls push back an agent at rest that overlaps them, not one past their ends
  (the open corners), and a full-speed push passes through them, on the same path
  as in LIAM's fork.
- Rewards follow LIAM's touch rule (closer than 0.28) for one and for several
  touches, the border penalty, and the predators' shared distance term; the
  evaluation reward removes only the border penalty.
- The prey sees an entity only within 0.5 on both axes (else -5, -5); a predator
  sees everything, with the other agents in order and the prey's velocity last.
- Every episode ends on step 50, with every done flag set together.
- The four chasers pick LIAM's actions, ties included, and ``after_pred`` picks
  each of the other two predators.
- The six trained predators, read from ``liam/predators.npz``, give the outputs LIAM's
  own PyTorch networks give (``fixtures/liam/predators_reference.npz``, written by
  LIAM's classes from its weight files): the IA2C action chances and the MADDPG
  outputs and greedy actions.
- The fixed teams: each predator plays the policy LIAM's team table gives its place,
  a team is drawn at the first step and after every episode end and kept in between,
  and every draw is one of the ten teams; it runs compiled through whole episodes.
"""

from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.mpe.simple import State
from scripts.paper_experiments.outside_environments.predator_prey import (
    POLICIES,
    TEAMS,
    PredatorPreyMPE,
    chaser_actions,
    evaluation_reward,
    liam_predators,
    load_predator_networks,
    make_predator_prey,
    network_actions,
    network_logits,
    predator_actions,
)
from scripts.paper_experiments.outside_environments.two_team import (
    TeamStep,
    TwoTeamState,
)

type GameStep = tuple[object, State, object, object, object]

_GAME = PredatorPreyMPE()
_GAME_STEP = jax.jit(_GAME.step_env)
_STAY = {"adversary_0": 0, "adversary_1": 0, "adversary_2": 0, "agent_0": 0}


def _play(state: State, actions: dict[str, int]) -> State:
    joint = {name: jnp.int32(action) for name, action in actions.items()}
    return cast(GameStep, _GAME_STEP(jax.random.PRNGKey(0), state, joint))[1]


def _state(
    positions: list[tuple[float, float]], velocities: np.ndarray | None = None
) -> State:
    p_pos = jnp.array(positions, jnp.float32)
    p_vel = (
        jnp.zeros((6, 2))
        if velocities is None
        else jnp.asarray(velocities, jnp.float32)
    )
    return State(
        p_pos=p_pos,
        p_vel=p_vel,
        c=jnp.zeros((4, 2)),
        done=jnp.array(False),
        step=jnp.array(0),
    )


# Predators and prey far apart and far from the obstacles and walls; obstacles last.
_APART = [(-0.6, -0.6), (-0.6, 0.6), (0.6, -0.6), (0.0, 0.0), (0.6, 0.6), (-0.2, 0.9)]


def test_teams_widths_and_action_counts() -> None:
    env = make_predator_prey()
    assert env.team_a == ("agent_0",)
    assert env.team_b == ("adversary_0", "adversary_1", "adversary_2")
    assert (env.width_a, env.width_b) == (14, 16)
    assert env.action_counts_a == (5,)
    assert env.action_counts_b == (5, 5, 5)
    team_step, _ = env.reset(jax.random.PRNGKey(0))
    assert team_step.state_a.shape == (62,)


def test_one_push_from_rest_follows_the_forks_physics_and_liams_actions() -> None:
    # Predator speed after one push: 3 * 3 * 0.1 = 0.9 (under its top speed of 1.0);
    # the prey's 4 * 4 * 0.1 = 1.6 is capped at 1.3. Each moves 0.1 times that.
    for action, direction in [(1, (1, 0)), (2, (-1, 0)), (3, (0, 1)), (4, (0, -1))]:
        state = _play(_state(_APART), dict.fromkeys(_STAY, action))
        expected = np.array(direction, np.float32)
        np.testing.assert_allclose(state.p_vel[0], 0.9 * expected, atol=1e-6)
        np.testing.assert_allclose(state.p_vel[3], 1.3 * expected, atol=1e-6)
        np.testing.assert_allclose(
            state.p_pos[0], np.array(_APART[0]) + 0.09 * expected, atol=1e-6
        )
        np.testing.assert_allclose(state.p_pos[4:], np.array(_APART[4:]), atol=0)


def test_walls_push_back_slow_agents_and_leak_at_full_speed() -> None:
    # At rest overlapping the wall at x = 1.3, mid-wall, the agent is pushed back; past
    # the wall's end (y beyond 1 + 0.07) the corner is open and nothing pushes it.
    for start_y, pushed in [(0.0, True), (1.2, False)]:
        positions = list(_APART)
        positions[0] = (1.2, start_y)
        state = _play(_state(positions), _STAY)
        assert (float(state.p_vel[0, 0]) < 0) == pushed
    # Pushing at full speed from x = 1.0, the predator passes through, on the same path
    # as in LIAM's fork (that fork's positions after each of the first six steps).
    positions = list(_APART)
    positions[0] = (1.0, 0.0)
    state = _state(positions)
    path: list[float] = []
    for _ in range(6):
        state = _play(state, dict(_STAY, adversary_0=1))
        path.append(float(state.p_pos[0, 0]))
    np.testing.assert_allclose(path, [1.09, 1.19, 1.29, 1.345, 1.445, 1.545], atol=1e-3)


def test_touch_border_and_distance_rewards() -> None:
    near, far = 0.27, 0.29  # the touch distance is 0.28
    cases = [
        # (predator positions, prey position, prey reward, touch part of a predator's)
        ([(near, 0.0), (-0.8, -0.8), (-0.8, 0.8)], (0.0, 0.0), 1.0, -1.0),
        ([(far, 0.0), (-0.8, -0.8), (-0.8, 0.8)], (0.0, 0.0), 0.0, 0.0),
        ([(near, 0.0), (-near, 0.0), (-0.8, 0.8)], (0.0, 0.0), -1.0, 1.0),
        ([(0.0, 0.4), (-0.8, -0.8), (-0.8, 0.8)], (0.995, 0.0), -10.0, 0.0),
    ]
    for predators, prey, prey_reward, touch_part in cases:
        state = _state([*predators, prey, (0.5, -0.9), (-0.5, 0.95)])
        rewards = _GAME.rewards(state)
        distances = np.linalg.norm(np.array(predators) - np.array(prey), axis=1)
        np.testing.assert_allclose(rewards["agent_0"], prey_reward, atol=1e-6)
        for name in _GAME.adversaries:
            np.testing.assert_allclose(
                rewards[name], -0.1 * distances.sum() + touch_part, atol=1e-5
            )
    rewards = jnp.array([-11.0, -10.0, -9.0, -1.0, 0.0, 1.0])
    np.testing.assert_array_equal(
        evaluation_reward(rewards), [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0]
    )


def test_the_prey_sees_only_nearby_entities_and_predators_see_all() -> None:
    positions = [
        (0.3, 0.2),
        (0.3, 0.6),
        (-0.6, 0.0),
        (0.0, 0.0),
        (0.4, -0.4),
        (0.7, 0.0),
    ]
    velocities = np.zeros((6, 2))
    velocities[3] = (0.5, -0.25)
    obs = cast(dict[str, jax.Array], _GAME.get_obs(_state(positions, velocities)))
    np.testing.assert_allclose(
        obs["agent_0"],
        # velocity, position, obstacle 0 (seen), obstacle 1 (0.7 away on x),
        # predator 0 (seen), predator 1 (0.6 away on y), predator 2 (0.6 away on x)
        [0.5, -0.25, 0.0, 0.0, 0.4, -0.4, -5, -5, 0.3, 0.2, -5, -5, -5, -5],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        obs["adversary_1"],
        # velocity, position, both obstacles, predators 0 and 2, the prey,
        # then the prey's velocity
        np.concatenate(
            [
                [0, 0, 0.3, 0.6],
                [0.1, -1.0, 0.4, -0.6],
                [0.0, -0.4, -0.9, -0.6, -0.3, -0.6],
                [0.5, -0.25],
            ]
        ),
        atol=1e-6,
    )


def test_every_episode_ends_on_step_fifty() -> None:
    env = make_predator_prey()
    step = jax.jit(env.step)
    _, state = env.reset(jax.random.PRNGKey(0))
    ends: list[int] = []
    key = jax.random.PRNGKey(1)
    for t in range(1, 101):
        key, key_a, key_b, key_step = jax.random.split(key, 4)
        actions_a = jax.random.randint(key_a, (1,), 0, 5)
        actions_b = jax.random.randint(key_b, (3,), 0, 5)
        team_step, state = cast(
            tuple[TeamStep, TwoTeamState], step(key_step, state, actions_a, actions_b)
        )
        if bool(team_step.done):
            assert bool(team_step.agent_done_a.all()) and bool(
                team_step.agent_done_b.all()
            )
            assert int(team_step.result.length) == 50
            ends.append(t)
    assert ends == [50, 100]


def test_chasers_pick_liams_actions() -> None:
    def chasers(others: list[float], key: int = 0) -> list[int]:
        obs = jnp.zeros(16).at[8:14].set(jnp.array(others))
        return np.asarray(chaser_actions(obs, jax.random.PRNGKey(key))).tolist()

    # Others: predator (8, 9), predator (10, 11), prey (12, 13). after_prey breaks a
    # tie toward y; after_agent_far takes the largest coordinate; after_agent_close
    # the nearest agent (ties toward x).
    assert chasers([0.9, 0.1, -0.2, -0.3, 0.5, -0.5])[:3] == [4, 1, 4]
    assert chasers([0.9, 0.1, -0.8, 0.2, 0.3, 0.3])[:3] == [3, 1, 1]
    assert chasers([0.1, 0.9, -0.95, 0.0, 0.0, 0.3])[:3] == [3, 2, 3]
    after_pred = {chasers([0.5, 0.0, 0.0, -0.5, 0.3, 0.3], key)[3] for key in range(20)}
    assert after_pred == {1, 4}


_REFERENCE = Path(__file__).parent / "fixtures" / "liam" / "predators_reference.npz"


def test_trained_predators_match_liams_own_networks() -> None:
    params = load_predator_networks()
    with np.load(_REFERENCE) as reference:
        logits = np.asarray(
            jax.vmap(network_logits, (None, 0))(params, reference["obs"])
        )
        for i in range(3):
            np.testing.assert_allclose(
                jax.nn.softmax(logits[:, i]), reference[f"ia2c_{i}.probs"], atol=1e-5
            )
            np.testing.assert_allclose(
                logits[:, 3 + i], reference[f"maddpg_{i}.logits"], atol=1e-4
            )
            np.testing.assert_array_equal(
                logits[:, 3 + i].argmax(1), reference[f"maddpg_{i}.actions"]
            )


def test_fixed_teams_play_their_policies_and_redraw_each_episode() -> None:
    params = load_predator_networks()
    env = make_predator_prey()
    team_step, _ = env.reset(jax.random.PRNGKey(0))
    obs_b, key = team_step.obs_b, jax.random.PRNGKey(2)
    deterministic = {
        name for name in POLICIES if name != "after_pred" and "ia2c" not in name
    }
    for team, places in enumerate(TEAMS):
        actions = predator_actions(params, jnp.int32(team), obs_b, key)
        for j, policy in enumerate(places):
            if POLICIES[policy] not in deterministic:
                continue
            every = jnp.concatenate(
                [chaser_actions(obs_b[j], key), network_actions(params, obs_b[j], key)]
            )
            assert int(actions[j]) == int(every[policy])

    opponent = liam_predators()
    act = jax.jit(opponent.act)
    step = jax.jit(env.step)
    team_step, state = env.reset(jax.random.PRNGKey(3))
    carry = opponent.init_carry
    drawn: list[int] = []
    key = jax.random.PRNGKey(4)
    for t in range(150):
        key, key_b, key_a, key_step = jax.random.split(key, 4)
        before = int(carry)
        actions_b, carry = cast(
            tuple[jax.Array, jax.Array],
            act(
                params, carry, team_step.obs_b, team_step.avail_b, team_step.done, key_b
            ),
        )
        if t == 0 or bool(team_step.done):
            drawn.append(int(carry))
        else:
            assert int(carry) == before
        actions_a = jax.random.randint(key_a, (1,), 0, 5)
        team_step, state = cast(
            tuple[TeamStep, TwoTeamState], step(key_step, state, actions_a, actions_b)
        )
    assert len(drawn) == 3 and all(0 <= team < 10 for team in drawn)


def test_wall_force_on_exact_centerline_is_finite_zero() -> None:
    from scripts.paper_experiments.outside_environments.predator_prey import (
        PredatorPreyMPE,
    )

    game = PredatorPreyMPE()
    on_wall = jnp.array(
        [[1.3, 0.0], [-1.3, 0.0], [0.0, 1.3], [0.0, -1.3]], dtype=jnp.float32
    )
    forces = game._wall_force(on_wall)  # pyright: ignore[reportPrivateUsage]
    assert bool(jnp.all(jnp.isfinite(forces)))
    np.testing.assert_allclose(np.asarray(forces), 0.0, atol=0.0)
