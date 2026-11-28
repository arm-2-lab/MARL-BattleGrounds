"""JaxMARL's CTRolloutManager calls, served from Team A of a TwoTeamEnv.

JaxMARL's Q-learning scripts (QLearning/qmix_rnn.py and QLearning/pqn_vdn_rnn.py)
drive their games through jaxmarl.wrappers.baselines.CTRolloutManager. That wrapper
batches games, builds each agent's network input, and adds the global state and the
global reward under "__all__". TeamRolloutManager gives the hosts the same calls with
the same results, read from TwoTeamEnv (two_team.py) instead of a JaxMARL game, so the
hosts keep the published scripts' code. Like CTRolloutManager it:

- splits each key into one per game, in the same order;
- gives each agent's observation padded to the team's widest, then a one-hot agent ID,
  and zeroes an agent's whole input after it is done while the episode goes on;
- returns dictionaries keyed by Team A's agent names, plus "__all__" for the global
  state (TeamStep.state_a), the global reward (TeamStep.team_reward_a) and the
  episode's end (TeamStep.done).

Two things differ. Team B, when it has agents, acts through an Opponent inside
batch_step. And infos holds the episode totals from TeamStep.result under the log
wrappers' names: "returned_episode", "returned_episode_returns" and
"returned_episode_lengths", plus "returned_won_episode" in a game with a win rule.
Each is (games, agents). Unlike JaxMARL's log wrappers, the totals are only
meaningful where "returned_episode" is true, and returns are not multiplied by the
team size.

Who uses it: hosts/qmix_rnn.py and hosts/pqn_vdn_rnn.py, in .venv-outside.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from scripts.paper_experiments.outside_environments.two_team import (
    Opponent,
    TeamStep,
    TwoTeamEnv,
    TwoTeamState,
)


class RolloutState(NamedTuple):
    """What batch_step needs from the previous call, every field batched over games."""

    game: TwoTeamState
    """The games' own states."""

    last: TeamStep
    """The step the games returned last: Team A's masks and Team B's inputs."""

    opponent_carry: Any
    """Team B's memory, one per game; () when Team B is empty."""


class TeamRolloutManager:
    """Batched games with CTRolloutManager's calls, for one learning side, Team A.

    Parameters
    ----------
    env
        The game. Team A learns; Team B, if it has agents, is driven by opponent.
    batch_size
        The number of games played side by side.
    opponent
        Drives Team B. It must be None exactly when Team B is empty.
    opponent_params
        The opponent's weights (None for a scripted enemy). Inside a jitted training
        function they are a traced value, so new weights reuse the compiled program.

    Attributes
    ----------
    agents
        Team A's agent names, in team order: the keys of every dictionary returned.
    num_agents
        The size of Team A.
    max_action_space
        The number of actions every agent's input picks among: Team A's largest
        action count. Actions past an agent's own count are never available.
    obs_size
        The width of each agent's network input: Team A's widest observation plus
        the one-hot agent ID.

    Raises
    ------
    ValueError
        If an opponent is given for an empty Team B, or none for a Team B that has
        agents.
    """

    def __init__(
        self,
        env: TwoTeamEnv,
        batch_size: int,
        opponent: Opponent | None = None,
        opponent_params: Any = None,
    ) -> None:
        if (opponent is None) != (len(env.team_b) == 0):
            raise ValueError(
                "Pass an opponent exactly when Team B has agents: Team B is "
                f"{env.team_b}, opponent is {opponent}."
            )
        self.env = env
        self.batch_size = batch_size
        self.opponent = opponent
        self.opponent_params = opponent_params
        self.agents = list(env.team_a)
        self.num_agents = len(self.agents)
        self.max_action_space = env.actions_a
        self.obs_size = env.width_a + self.num_agents

    def batch_reset(self, key: jax.Array) -> tuple[dict[str, jax.Array], RolloutState]:
        """Start batch_size games, each from its own key split from key.

        Returns the observations, as batch_step returns them, and the state to pass to
        batch_step.
        """
        keys = jax.random.split(key, self.batch_size)
        step, game = jax.vmap(self.env.reset)(keys)
        carry = (
            ()
            if self.opponent is None
            else jax.tree.map(
                lambda x: jnp.broadcast_to(x, (self.batch_size, *jnp.shape(x))),
                self.opponent.init_carry,
            )
        )
        return self._observations(step, after_reset=True), RolloutState(
            game, step, carry
        )

    def batch_step(
        self, key: jax.Array, state: RolloutState, actions: dict[str, jax.Array]
    ) -> tuple[
        dict[str, jax.Array],
        RolloutState,
        dict[str, jax.Array],
        dict[str, jax.Array],
        dict[str, jax.Array],
    ]:
        """Play one step of every game; a finished game resets itself.

        Parameters
        ----------
        key
            A fresh key. With an empty Team B it is split into one key per game, as
            CTRolloutManager splits it; with an opponent, a key for the opponent is
            split off first.
        state
            The state the previous batch_reset or batch_step returned.
        actions
            One (batch_size,) int array per Team A agent name.

        Returns
        -------
        tuple
            (obs, state, rewards, dones, infos), each a dictionary keyed by Team A's
            agent names. obs holds each agent's network input, (batch_size,
            obs_size), and "__all__" the global state. rewards and dones hold each
            agent's own reward and done flag, and "__all__" the team's reward and
            the episode's end. infos holds the episode totals described in the
            module docstring.
        """
        carry = state.opponent_carry
        if self.opponent is None:
            actions_b = jnp.zeros((self.batch_size, 0), jnp.int32)
        else:
            key, key_b = jax.random.split(key)
            actions_b, carry = jax.vmap(
                self.opponent.act, in_axes=(None, 0, 0, 0, 0, 0)
            )(
                self.opponent_params,
                carry,
                state.last.obs_b,
                state.last.avail_b,
                state.last.done,
                jax.random.split(key_b, self.batch_size),
            )
        keys = jax.random.split(key, self.batch_size)
        actions_a = jnp.stack([actions[agent] for agent in self.agents], axis=1)
        step, game = jax.vmap(self.env.step)(keys, state.game, actions_a, actions_b)

        rewards = self._per_agent(step.reward_a)
        rewards["__all__"] = step.team_reward_a
        dones = self._per_agent(step.agent_done_a)
        dones["__all__"] = step.done
        ended = jnp.broadcast_to(step.done[:, None], step.reward_a.shape)
        infos = {
            "returned_episode": ended,
            "returned_episode_returns": step.result.return_a,
            "returned_episode_lengths": jnp.broadcast_to(
                step.result.length[:, None], ended.shape
            ),
        }
        if self.env.has_outcome:
            infos["returned_won_episode"] = jnp.broadcast_to(
                (step.result.outcome == 1)[:, None], ended.shape
            )
        obs = self._observations(step, after_reset=False)
        return obs, RolloutState(game, step, carry), rewards, dones, infos

    def get_valid_actions(self, state: RolloutState) -> dict[str, jax.Array]:
        """Each Team A agent's available actions now, (batch_size, max_action_space),
        bool."""
        return self._per_agent(state.last.avail_a)

    def batch_sample(self, key: jax.Array, agent: str) -> jax.Array:
        """One uniformly random action per game for agent, as Discrete.sample draws
        it, (batch_size,), int. It ignores availability, like CTRolloutManager's."""
        count = self.env.action_counts_a[self.agents.index(agent)]
        keys = jax.random.split(key, self.batch_size)
        sample = jax.vmap(lambda k: jax.random.randint(k, (), 0, count))(keys)
        return sample.astype(int)

    def _per_agent(self, x: jax.Array) -> dict[str, jax.Array]:
        """Split a (games, agents, ...) array into one (games, ...) array per name."""
        return {agent: x[:, i] for i, agent in enumerate(self.agents)}

    def _observations(
        self, step: TeamStep, *, after_reset: bool
    ) -> dict[str, jax.Array]:
        """Each agent's network input, then "__all__": the global state.

        The input is the padded observation followed by the agent's one-hot ID. After
        a step (not a reset), an agent that is done while its episode goes on gets
        an all-zero input, as CTRolloutManager gives it.
        """
        one_hot = jnp.broadcast_to(
            jnp.eye(self.num_agents),
            (step.obs_a.shape[0], self.num_agents, self.num_agents),
        )
        inputs = jnp.concatenate((step.obs_a, one_hot), axis=-1)
        if not after_reset:
            gone = step.agent_done_a & ~step.done[:, None]
            inputs = jnp.where(gone[..., None], 0.0, inputs)
        obs = self._per_agent(inputs)
        obs["__all__"] = step.state_a
        return obs
