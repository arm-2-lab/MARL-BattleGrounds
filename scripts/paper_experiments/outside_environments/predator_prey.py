"""LIAM's predator-prey as a two-team game: one prey against three fixed predators.

This module owns the paper's port of the predator-prey game that LIAM (Papoudakis,
Christianos and Albrecht, NeurIPS 2021) trains on, from github.com/uoe-agents/LIAM at
commit 8545b9e4 (MIT license). The rules come from ``multi_agent_env/predator_prey.py``,
the 50-step episodes from ``predator_prey/run_tests.py``, and the four hand-written
chasers from ``predator_prey/pretrained_predators.py``. LIAM's game runs on a fork of
the particle games, github.com/shariqiqbal2810/multiagent-particle-envs at commit
a3ccb438 (MIT license), and this port follows that fork's physics.

Team A is the prey, the one agent LIAM trains. Team B is the three predators. In LIAM
they never learn: each episode, one of LIAM's ten fixed predator teams is drawn with
equal chance, and its three policies chase the prey. The policies are LIAM's four
hand-written chasers and six trained networks (three IA2C and three MADDPG). The
networks' weights are in ``liam/predators.npz``, converted once from LIAM's PyTorch
files; ``liam/LICENSE`` is LIAM's license, which covers them.

The rules:

- Three predators and one prey, each of radius 0.07, and two fixed obstacles of
  radius 0.2. Every agent and obstacle starts at a uniform random point in
  [-0.9, 0.9] on each axis, and the agents start at rest.
- Predators accelerate at 3 and reach at most speed 1.0; the prey accelerates at 4
  and reaches at most 1.3.
- A predator touches the prey when their centers are closer than 0.28 (twice the
  sum of their radii, LIAM's rule for rewards, wider than the physical contact).
- The prey gets +1 on a step where exactly one predator touches it, -1 where two or
  three do, and a further -10 whenever it is beyond 0.99 on either axis. Each
  predator gets -0.1 times the summed distance from every predator to the prey,
  then -1 where exactly one predator touches and +1 where several do.
- The prey sees its own velocity and position, then each obstacle and each predator
  as a position relative to itself, but only inside a square reaching 0.5 each way;
  anything outside reads (-5, -5). Its observation is 14 wide. A predator sees its
  own velocity and position, both obstacles, the other two predators and the prey
  as relative positions, then the prey's velocity, with no limit: 16 wide.
- Episodes last 50 steps. There is no win or loss; the game is scored by return.

Where it departs from JaxMARL's particle games, because LIAM's fork does:

- Actions keep LIAM's meaning: 0 stays, 1 pushes toward +x, 2 toward -x, 3 toward
  +y and 4 toward -y. JaxMARL's integer actions use the opposite sign on each axis.
- A push's force is mass times acceleration times acceleration. The fork scales the
  action by the acceleration and then again by mass times acceleration, where
  JaxMARL scales once, so here an agent reaches its top speed in about one step.
- Each step updates the velocity first and then moves with the new velocity.
  JaxMARL moves with the old velocity first.
- Four walls stand at 1.3 from the center, each 0.1 thick and spanning -1 to 1
  along its side. The corners between them are open. A wall pushes back only
  through the fork's soft contact force, so it stops a slow agent, but an agent
  moving at full speed passes through it within two steps, as in the fork. What
  keeps the prey inside is its border penalty, not the walls.

Main entry points:

- ``PredatorPreyMPE``: the game, as a JaxMARL ``MultiAgentEnv``.
- ``make_predator_prey``: the game as a ``TwoTeamEnv``, the prey as Team A.
- ``chaser_actions``: what LIAM's four hand-written chasers do for one predator, in
  the order ``CHASERS`` names them.
- ``liam_predators`` and ``load_predator_networks``: LIAM's ten fixed predator teams
  as Team B's ``Opponent``, and the networks' weights it takes as ``params``;
  ``predator_actions``, ``network_actions`` and ``network_logits`` are its parts.
- ``evaluation_reward``: the prey's reward as LIAM's evaluation reports it.

Who uses it: the learners and run scripts in this folder, in ``.venv-outside``.
Everything here is pure JAX and works under ``jax.jit`` and ``jax.vmap``.
"""

from functools import partial
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.mpe.default_params import (
    ADVERSARY_COLOUR,
    AGENT_COLOUR,
    CONTACT_FORCE,
    CONTACT_MARGIN,
    DAMPING,
    DISCRETE_ACT,
    DT,
    OBS_COLOUR,
)
from jaxmarl.environments.mpe.simple import SimpleMPE, State
from jaxmarl.environments.multi_agent_env import Actions, Rewards
from jaxmarl.environments.spaces import Box
from scripts.paper_experiments.outside_environments.two_team import (
    Observations,
    Opponent,
    TwoTeamEnv,
)

_PREDATORS = 3
_AGENTS = _PREDATORS + 1
"""The predators, then the prey, whose index is ``_PREDATORS``."""
_RADII = jnp.array([0.07] * _AGENTS + [0.2, 0.2])
"""Every entity's radius: the four agents, then the two obstacles."""
_ACCEL = jnp.array([3.0] * _PREDATORS + [4.0])
_TOP_SPEED = jnp.array([1.0] * _PREDATORS + [1.3])
_MASS = 1.0
"""Every agent's mass, the fork's default."""
_START = 0.9
"""Agents and obstacles start uniformly in [-_START, _START] on each axis."""
_SIGHT = 0.5
"""The prey sees an entity only while it is within this distance on both axes."""
_UNSEEN = -5.0
_BORDER = 0.99
"""The prey is penalized while it is beyond this on either axis."""
_BORDER_PENALTY = 10.0
_WALLS = ((1, -1.3), (1, 1.3), (0, -1.3), (0, 1.3))
"""Each wall as (the axis it blocks, its position on that axis): two walls across y
(horizontal) and two across x (vertical)."""
_WALL_END = 1.0
"""Each wall spans [-_WALL_END, _WALL_END] along its own side."""
_WALL_WIDTH = 0.1

CHASERS = ("after_prey", "after_agent_far", "after_agent_close", "after_pred")
"""LIAM's four hand-written chasers, in the order ``chaser_actions`` returns them
(their order in LIAM's ``pretrained_predators.py``)."""

NETWORKS = ("ia2c_0", "ia2c_1", "ia2c_2", "maddpg_0", "maddpg_1", "maddpg_2")
"""LIAM's six trained predators, in the order ``network_actions`` returns them."""

POLICIES = CHASERS + NETWORKS
"""LIAM's ten predator policies, numbered as ``TEAMS`` numbers them."""

TEAMS = (
    (1, 8, 0),
    (2, 5, 8),
    (3, 0, 1),
    (8, 8, 9),
    (6, 0, 1),
    (7, 3, 4),
    (7, 1, 2),
    (3, 7, 3),
    (9, 3, 5),
    (0, 4, 6),
)
"""LIAM's ten fixed predator teams: row ``t`` gives, for ``adversary_0`` to
``adversary_2``, the index in ``POLICIES`` of the policy that plays it (LIAM's
``index`` table). A policy can play two places in one team (team 3 has two copies of
``maddpg_1``)."""

_NETWORK_FILE = Path(__file__).with_name("liam") / "predators.npz"


class PredatorPreyMPE(SimpleMPE):
    """LIAM's predator-prey, as a JaxMARL particle game.

    Agents are ``adversary_0``, ``adversary_1`` and ``adversary_2`` (the predators)
    and then ``agent_0`` (the prey), as in LIAM, which lists the predators first.
    Every agent has 5 discrete actions with LIAM's meaning (see the module
    docstring); observations are 16 wide for a predator and 14 for the prey.
    Episodes end after 50 steps, with every agent's done flag set together; nothing
    dies. The rules, and where they depart from JaxMARL's particle games, are in the
    module docstring.

    It takes no arguments: the game's settings are LIAM's, fixed in this module.

    Attributes
    ----------
    adversaries
        The predators' names, in order.
    good_agents
        The prey's name, in a one-item list.

    Notes
    -----
    It reuses ``SimpleMPE``'s ``step_env`` and its contact force between agents and
    obstacles, and ``MultiAgentEnv.step`` with its auto-reset. This class replaces
    the action decoding (``set_actions``), the world step (forces, walls and
    integration), the start positions, the observations and the rewards. As in
    JaxMARL's other particle games, ``reset``, ``step``, ``step_env`` and ``get_obs``
    each compile on their first call.
    """

    def __init__(self) -> None:
        self.adversaries = [f"adversary_{i}" for i in range(_PREDATORS)]
        self.good_agents = ["agent_0"]
        agents = self.adversaries + self.good_agents
        observation_spaces = {
            name: Box(-jnp.inf, jnp.inf, (16,)) for name in self.adversaries
        }
        observation_spaces["agent_0"] = Box(-jnp.inf, jnp.inf, (14,))
        super().__init__(
            num_agents=_AGENTS,
            agents=agents,
            num_landmarks=2,
            landmarks=["landmark 0", "landmark 1"],
            action_type=DISCRETE_ACT,
            observation_spaces=observation_spaces,
            colour=[ADVERSARY_COLOUR] * _PREDATORS + [AGENT_COLOUR] + [OBS_COLOUR] * 2,
            dim_c=2,
            max_steps=50,
            rad=_RADII,
            accel=_ACCEL,
            max_speed=jnp.concatenate([_TOP_SPEED, jnp.zeros(2)]),
            collide=jnp.full((_AGENTS + 2,), True),
        )

    @partial(jax.jit, static_argnums=[0])
    def reset(self, key: jax.Array) -> tuple[Observations, State]:
        """Start an episode: every agent and obstacle at a uniform random point in
        [-0.9, 0.9] on each axis, and every agent at rest.

        Parameters
        ----------
        key
            The random key; split once, for the agents and for the obstacles, as
            ``SimpleMPE.reset`` splits it.

        Returns
        -------
        tuple
            ``(obs, state)``: each agent's observation keyed by name, and the state at
            step 0.
        """
        key_agents, key_obstacles = jax.random.split(key)
        p_pos = jnp.concatenate(
            [
                jax.random.uniform(
                    key_agents, (_AGENTS, 2), minval=-_START, maxval=_START
                ),
                jax.random.uniform(
                    key_obstacles, (2, 2), minval=-_START, maxval=_START
                ),
            ]
        )
        state = State(
            p_pos=p_pos,
            p_vel=jnp.zeros((_AGENTS + 2, 2)),
            c=jnp.zeros((_AGENTS, 2)),
            done=jnp.array(False),
            step=jnp.array(0),
        )
        return cast(Observations, self.get_obs(state)), state

    def set_actions(self, actions: Actions) -> tuple[jax.Array, jax.Array]:
        """Turn each agent's action into its push, in LIAM's meaning.

        Parameters
        ----------
        actions
            One integer action in [0, 5) per agent name: 0 stays, 1 is +x, 2 is -x,
            3 is +y and 4 is -y.

        Returns
        -------
        tuple
            ``(u, c)``: ``u`` of shape ``(4, 2)``, each agent's unit direction times
            its acceleration, in ``self.agents`` order; ``c`` of shape ``(4, 2)``,
            zeros, because no agent talks.
        """
        names = self.adversaries + self.good_agents
        action = jnp.array([actions[name] for name in names]).reshape(_AGENTS)
        pressed = jax.nn.one_hot(action, 5)
        direction = jnp.stack(
            [pressed[:, 1] - pressed[:, 2], pressed[:, 3] - pressed[:, 4]], axis=1
        )
        return direction * _ACCEL[:, None], jnp.zeros((_AGENTS, 2))

    def _world_step(
        self, key: jax.Array, state: State, u: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Move every agent one step under the fork's physics.

        The force on an agent is its push times its mass and acceleration, plus the
        contact forces from other agents, obstacles and walls. The velocity is damped,
        takes the force, and is capped at the agent's top speed; then the agent moves
        with that new velocity. Obstacles never move. ``state`` is the state before
        the step and ``u`` the pushes from ``set_actions``, shape ``(4, 2)``. ``key``
        is unused: there is no motor noise.

        Returns
        -------
        tuple
            ``(p_pos, p_vel)``, each of shape ``(6, 2)``: agents, then obstacles.
        """
        push = _MASS * _ACCEL[:, None] * u
        contact = self._apply_environment_force(
            jnp.concatenate([push, jnp.zeros((self.num_landmarks, 2))]), state
        )
        force = jnp.asarray(contact)[:_AGENTS] + self._wall_force(state.p_pos[:_AGENTS])
        p_vel = state.p_vel[:_AGENTS] * (1 - DAMPING) + force / _MASS * DT
        speed = jnp.sqrt(jnp.square(p_vel[:, 0]) + jnp.square(p_vel[:, 1]))[:, None]
        top = _TOP_SPEED[:, None]
        p_vel = jnp.where(speed > top, p_vel / speed * top, p_vel)
        return (
            state.p_pos.at[:_AGENTS].add(p_vel * DT),
            state.p_vel.at[:_AGENTS].set(p_vel),
        )

    def _wall_force(self, p_pos: jax.Array) -> jax.Array:
        """Return the walls' push on each agent, shape ``(4, 2)``, from its position.

        The fork's rule: a wall pushes an entity that overlaps it, through the same
        soft contact as two entities. Past a wall's end the overlap shrinks with the
        part of the entity still beside the wall, and the push turns toward that end;
        beyond the end by more than its radius, the wall does not touch it.
        """
        radius = _RADII[:_AGENTS]
        forces = jnp.zeros_like(p_pos)
        for blocked, position in _WALLS:
            side = 1 - blocked
            along = p_pos[:, side]
            past_end = along - jnp.clip(along, -_WALL_END, _WALL_END)
            theta = jnp.arcsin(jnp.clip(past_end / radius, -1.0, 1.0))
            dist_min = jnp.cos(theta) * radius + 0.5 * _WALL_WIDTH
            delta = p_pos[:, blocked] - position
            gap = jnp.abs(delta) - dist_min
            penetration = jnp.logaddexp(0.0, -gap / CONTACT_MARGIN) * CONTACT_MARGIN
            magnitude = CONTACT_FORCE * delta / jnp.abs(delta) * penetration
            wall = jnp.zeros_like(p_pos)
            wall = wall.at[:, blocked].set(jnp.cos(theta) * magnitude)
            wall = wall.at[:, side].set(jnp.sin(theta) * jnp.abs(magnitude))
            touches = jnp.abs(along) <= _WALL_END + radius
            forces = forces + jnp.where(touches[:, None], wall, 0.0)
        return forces

    @partial(jax.jit, static_argnums=[0])
    def get_obs(self, state: State) -> Observations:
        """Return each agent's observation, keyed by name (layouts in the class
        docstring and the module docstring)."""
        prey = _PREDATORS
        # relative[i, j] is entity j's position minus entity i's.
        relative = state.p_pos[None, :, :] - state.p_pos[:, None, :]
        obstacles = slice(_AGENTS, None)
        seen = relative[prey]
        unseen = jnp.any(jnp.abs(seen) > _SIGHT, axis=1, keepdims=True)
        seen = jnp.where(unseen, _UNSEEN, seen)
        obs = {
            "agent_0": jnp.concatenate(
                [
                    state.p_vel[prey],
                    state.p_pos[prey],
                    seen[obstacles].ravel(),
                    seen[:prey].ravel(),
                ]
            )
        }
        for i, name in enumerate(self.adversaries):
            others = [j for j in range(_AGENTS) if j != i]
            obs[name] = jnp.concatenate(
                [
                    state.p_vel[i],
                    state.p_pos[i],
                    relative[i, obstacles].ravel(),
                    relative[i, others].ravel(),
                    state.p_vel[prey],
                ]
            )
        return obs

    def rewards(self, state: State) -> Rewards:
        """Return each agent's reward for the step that led to ``state`` (the rules
        in the module docstring), keyed by name."""
        prey = _PREDATORS
        offset = state.p_pos[:prey] - state.p_pos[prey]
        distance = jnp.sqrt(jnp.sum(jnp.square(offset), axis=1))
        touching = jnp.sum(distance < 2 * _RADII[:prey] + 2 * _RADII[prey])
        touch = jnp.where(touching == 1, 1.0, jnp.where(touching > 1, -1.0, 0.0))
        beyond = jnp.any(jnp.abs(state.p_pos[prey]) > _BORDER)
        rewards = {"agent_0": touch - _BORDER_PENALTY * beyond}
        # The predators' touch reward is the prey's with its sign flipped: -1 for one
        # touch, +1 for several, as LIAM writes it.
        predator = -0.1 * jnp.sum(distance) - touch
        rewards.update({name: predator for name in self.adversaries})
        return rewards


def make_predator_prey() -> TwoTeamEnv:
    """Build LIAM's predator-prey with the prey as Team A and the predators as Team B.

    Returns
    -------
    TwoTeamEnv
        Team A is ``agent_0``, the prey: observations 14 wide, 5 actions. Team B is
        ``adversary_0``, ``adversary_1`` and ``adversary_2``: observations 16 wide,
        5 actions each. The global state joins every agent's observation (62 wide);
        no agent dies, and the game has no win or loss.

    See Also
    --------
    liam_predators : LIAM's ten fixed predator teams, which drive Team B.

    Examples
    --------
    >>> import jax
    >>> env = make_predator_prey()
    >>> team_step, state = env.reset(jax.random.PRNGKey(0))
    >>> team_step.obs_a.shape, team_step.obs_b.shape, team_step.state_a.shape
    ((1, 14), (3, 16), (62,))
    """
    env = PredatorPreyMPE()
    return TwoTeamEnv(env, env.good_agents, env.adversaries)


def _push_toward(offset: jax.Array, *, ties_along_x: bool) -> jax.Array:
    """Return the action that pushes along ``offset``'s larger axis, toward it.

    ``offset`` is a ``(2,)`` relative position. 1 or 2 move along x (+x or -x), 3 or
    4 along y, with 0 counted as positive. When both axes are equal in size,
    ``ties_along_x`` picks x; otherwise y.
    """
    along_x = (
        jnp.abs(offset[0]) >= jnp.abs(offset[1])
        if ties_along_x
        else jnp.abs(offset[0]) > jnp.abs(offset[1])
    )
    return jnp.where(
        along_x,
        jnp.where(offset[0] >= 0, 1, 2),
        jnp.where(offset[1] >= 0, 3, 4),
    ).astype(jnp.int32)


def chaser_actions(obs: jax.Array, key: jax.Array) -> jax.Array:
    """Return what each of LIAM's four hand-written chasers does for one predator.

    Parameters
    ----------
    obs
        One predator's observation, shape ``(16,)``. Positions 8 to 11 hold the two
        other predators and 12 to 13 the prey, each relative to this predator.
    key
        A random key, used only by ``after_pred``.

    Returns
    -------
    jax.Array
        Shape ``(4,)``, int32, one action per chaser in ``CHASERS`` order, each in
        LIAM's meaning (1 is +x, 2 is -x, 3 is +y, 4 is -y; a chaser never stays):

        - ``after_prey``: toward the prey along its larger axis (equal axes go to y).
        - ``after_agent_far``: along the single largest coordinate among the other
          three agents' relative positions (the first such on ties), toward it.
        - ``after_agent_close``: toward the nearest of the other three agents (the
          first on ties), along its larger axis (equal axes go to x).
        - ``after_pred``: toward one of the other two predators, drawn with equal
          chance at every call, along its larger axis (equal axes go to x).
    """
    others = obs[8:14]
    largest = jnp.argmax(jnp.abs(others))
    value = others[largest]
    far = jnp.where(
        largest % 2 == 0, jnp.where(value >= 0, 1, 2), jnp.where(value >= 0, 3, 4)
    )
    offsets = others.reshape(3, 2)
    nearest = offsets[jnp.argmin(jnp.sum(jnp.square(offsets), axis=1))]
    predator = jnp.where(jax.random.bernoulli(key), obs[10:12], obs[8:10])
    return jnp.stack(
        [
            _push_toward(obs[12:14], ties_along_x=False),
            far.astype(jnp.int32),
            _push_toward(nearest, ties_along_x=True),
            _push_toward(predator, ties_along_x=True),
        ]
    )


def load_predator_networks(path: Path = _NETWORK_FILE) -> dict[str, jax.Array]:
    """Read the six trained predators' weights, for ``liam_predators``'s ``params``.

    Parameters
    ----------
    path
        The weights file; by default ``liam/predators.npz`` beside this module, which
        holds LIAM's six networks converted from its PyTorch files.

    Returns
    -------
    dict[str, jax.Array]
        Float32 arrays keyed like PyTorch's state dictionaries, prefixed by the
        network's name in ``NETWORKS``: for example ``"ia2c_0.fc1.weight"`` of shape
        ``(64, 16)``, in PyTorch's layout (a layer computes ``x @ W.T + b``). Each
        MADDPG network also holds its input normalization's eval statistics
        (``in_fn.running_mean``, ``in_fn.running_var``, ``in_fn.weight``,
        ``in_fn.bias`` and ``in_fn.eps``). Reading happens on the host, once; pass the
        result to compiled code as an argument.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """
    with np.load(path) as data:
        return {name: jnp.asarray(data[name]) for name in data.files}


def _dense(params: dict[str, jax.Array], layer: str, x: jax.Array) -> jax.Array:
    """Apply one PyTorch-layout linear layer: ``x @ weight.T + bias``."""
    return x @ params[f"{layer}.weight"].T + params[f"{layer}.bias"]


def network_logits(params: dict[str, jax.Array], obs: jax.Array) -> jax.Array:
    """Return the raw outputs of LIAM's six trained predators for one predator.

    Parameters
    ----------
    params
        The weights from ``load_predator_networks``.
    obs
        One predator's observation, shape ``(16,)``.

    Returns
    -------
    jax.Array
        Shape ``(6, 5)``, float32: one row per network in ``NETWORKS`` order, one
        column per action. Each IA2C network runs 16 to 64 to 64 to 5 with ReLU, and
        its row is the input to its softmax. Each MADDPG network first normalizes the
        observation with its saved statistics (PyTorch's BatchNorm in eval mode), then
        runs the same shape.
    """
    rows: list[jax.Array] = []
    for net in NETWORKS:
        x = obs
        if net.startswith("maddpg"):
            mean = params[f"{net}.in_fn.running_mean"]
            spread = jnp.sqrt(
                params[f"{net}.in_fn.running_var"] + params[f"{net}.in_fn.eps"]
            )
            x = (x - mean) / spread * params[f"{net}.in_fn.weight"] + params[
                f"{net}.in_fn.bias"
            ]
        x = jax.nn.relu(_dense(params, f"{net}.fc1", x))
        x = jax.nn.relu(_dense(params, f"{net}.fc2", x))
        rows.append(
            _dense(
                params, f"{net}.policy" if net.startswith("ia2c") else f"{net}.fc3", x
            )
        )
    return jnp.stack(rows)


def network_actions(
    params: dict[str, jax.Array], obs: jax.Array, key: jax.Array
) -> jax.Array:
    """Return what each of LIAM's six trained predators does for one predator.

    Parameters
    ----------
    params
        The weights from ``load_predator_networks``.
    obs
        One predator's observation, shape ``(16,)``.
    key
        A random key, used by the three IA2C networks, which sample.

    Returns
    -------
    jax.Array
        Shape ``(6,)``, int32, one action per network in ``NETWORKS`` order, in LIAM's
        meaning: each IA2C network samples from the softmax of its outputs, as LIAM's
        does, and each MADDPG network takes its largest output (``network_logits``).
    """
    logits = network_logits(params, obs)
    sampled = jax.random.categorical(key, logits[:3], axis=-1)
    return jnp.concatenate([sampled, jnp.argmax(logits[3:], axis=-1)]).astype(jnp.int32)


def predator_actions(
    params: dict[str, jax.Array], team: jax.Array, obs_b: jax.Array, key: jax.Array
) -> jax.Array:
    """Return the three predators' actions when fixed team ``team`` plays.

    Parameters
    ----------
    params
        The weights from ``load_predator_networks``.
    team
        A scalar int in [0, 10): the row of ``TEAMS`` that plays.
    obs_b
        The predators' observations, shape ``(3, 16)`` (``TeamStep.obs_b``).
    key
        A random key; each predator gets its own part.

    Returns
    -------
    jax.Array
        Shape ``(3,)``, int32: each predator's action from the policy ``TEAMS`` gives
        its place, in LIAM's meaning.

    Notes
    -----
    It runs all ten policies for every predator and keeps the three the team plays, so
    one compiled program serves every team and ``team`` stays an ordinary value. The
    extra work each step is six small networks (16 to 64 to 64 to 5) per predator.
    """

    def every_policy(obs: jax.Array, key: jax.Array) -> jax.Array:
        key_chasers, key_networks = jax.random.split(key)
        return jnp.concatenate(
            [
                chaser_actions(obs, key_chasers),
                network_actions(params, obs, key_networks),
            ]
        )

    choices = jax.vmap(every_policy)(obs_b, jax.random.split(key, _PREDATORS))
    played = jnp.asarray(TEAMS, jnp.int32)[team]
    return choices[jnp.arange(_PREDATORS), played]


def liam_predators() -> Opponent:
    """Return LIAM's ten fixed predator teams as Team B's ``Opponent``.

    At the start of every episode, ``act`` draws one of the ten teams in ``TEAMS``
    with equal chance, as LIAM's training and evaluation do, and that team plays the
    whole episode. ``act``'s ``params`` are the weights from
    ``load_predator_networks``; its carry is the team now playing (a scalar int32,
    -1 before the first draw).

    Returns
    -------
    Opponent
        For ``make_predator_prey``'s Team B. ``act(params, carry, obs_b, avail_b,
        done, key)`` draws a new team when ``done`` is true or nothing has been drawn
        yet, then returns ``(predator_actions(...), team)``. ``avail_b`` is unused:
        every action is always available.

    Examples
    --------
    >>> import jax
    >>> env = make_predator_prey()
    >>> opponent, params = liam_predators(), load_predator_networks()
    >>> team_step, state = env.reset(jax.random.PRNGKey(0))
    >>> actions_b, team = opponent.act(
    ...     params, opponent.init_carry, team_step.obs_b, team_step.avail_b,
    ...     team_step.done, jax.random.PRNGKey(1),
    ... )
    >>> actions_b.shape, 0 <= int(team) < 10
    ((3,), True)
    """

    def act(
        params: dict[str, jax.Array],
        carry: jax.Array,
        obs_b: jax.Array,
        avail_b: jax.Array,
        done: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        key_team, key_actions = jax.random.split(key)
        drawn = jax.random.randint(key_team, (), 0, len(TEAMS), jnp.int32)
        team = jnp.where(done | (carry < 0), drawn, carry)
        return predator_actions(params, team, obs_b, key_actions), team

    return Opponent(act=act, init_carry=jnp.int32(-1))


def evaluation_reward(reward: jax.Array) -> jax.Array:
    """Return the prey's reward as LIAM's evaluation reports it: without the border
    penalty.

    LIAM trains the prey on the full reward but scores it with 10 added to any
    reward below -2, which removes the -10 border penalty and nothing else (the prey's
    other rewards are -1, 0 and +1). Sum it over an episode for LIAM's episode score.

    Parameters
    ----------
    reward
        The prey's reward, any shape (``TeamStep.reward_a``, for example).

    Returns
    -------
    jax.Array
        The same shape and dtype, with LIAM's rule applied element by element.
    """
    return jnp.where(reward < -2, reward + _BORDER_PENALTY, reward)
