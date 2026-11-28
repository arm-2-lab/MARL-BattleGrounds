"""
Based on PureJaxRL Implementation of IPPO, with changes to give a centralised critic.

Recurrent MAPPO, JaxMARL's reference learner, training Team A of a two-team game.

Copied from JaxMARL's baselines/MAPPO/mappo_rnn_smax.py at commit
200a9bd6df9217e7b30fc1e65337ad11c9de0f51 (Apache License 2.0, see LICENSE in this
folder) and changed in two ways only:

1. It reads the game through TwoTeamEnv (two_team.py) instead of a JaxMARL game and
   its SMAXWorldStateWrapper and SMAXLogWrapper. Team A's arrays replace the game's
   per-agent dictionaries, each agent's own done flag (TeamStep.agent_done_a) replaces
   the game's dones, the critic reads TeamStep.state_a (critic_input in make_train,
   as the wrapper built it), and the per-update numbers come from TeamStep.result and
   are returned, instead of sent to Weights & Biases.
2. Team B acts through an optional Opponent. With no opponent (an empty Team B, as in
   JaxMARL's HeuristicEnemySMAX), the random keys are the published script's.

The published SMAX script masks unavailable actions, which JaxMARL's particle-game
script (mappo_rnn_mpe.py) does not, and its critic reads the game's world state with
a one-hot agent ID (OBS_WITH_AGENT_ID), where the particle script's critic reads
every agent's observation joined, with no ID. Both are this learner: TwoTeamEnv's
state_a is the world state in SMAX and the joined observations in the particle
games, and a settings file without OBS_WITH_AGENT_ID adds no ID. In the particle
games every one of an agent's own actions is available, so the mask changes no
logit there. Where a team's agents have different action counts (simple world comm),
the padded actions are masked out. Each game's published settings are the YAML
files in config/, copied unchanged.

Who uses it: the run scripts in this folder, in .venv-outside. Entry point:
make_train(config, env, opponent).
"""

import functools
from typing import Dict, NamedTuple, Sequence

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from scripts.paper_experiments.outside_environments.two_team import (
    Opponent,
    TwoTeamEnv,
)


class ScannedRNN(nn.Module):
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Applies the module."""
        rnn_state = carry
        ins, resets = x
        # print('ins', ins)
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(ins.shape[0], ins.shape[1]),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        # Use a dummy key since the default state init fn is just zeros.
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


class ActorRNN(nn.Module):
    action_dim: Sequence[int]
    config: Dict

    @nn.compact
    def __call__(self, hidden, x):
        obs, dones, avail_actions = x
        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(obs)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)

        actor_mean = nn.Dense(
            self.config["GRU_HIDDEN_DIM"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        unavail_actions = 1 - avail_actions
        action_logits = actor_mean - (unavail_actions * 1e10)

        pi = distrax.Categorical(logits=action_logits)

        return hidden, pi


class CriticRNN(nn.Module):
    config: Dict

    @nn.compact
    def __call__(self, hidden, x):
        world_state, dones = x
        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(world_state)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)

        critic = nn.Dense(
            self.config["GRU_HIDDEN_DIM"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return hidden, jnp.squeeze(critic, axis=-1)


class Transition(NamedTuple):
    global_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    world_state: jnp.ndarray
    info: jnp.ndarray
    avail_actions: jnp.ndarray


def batchify(x: jnp.ndarray, num_actors):
    """Turn one Team A field, (games, agents, ...), into rows of actors.

    The rows are agent-major, as JaxMARL's batchify stacks them: actor
    agent * games + game. Trailing axes are flattened into one, so the result is
    (num_actors, -1).
    """
    return jnp.swapaxes(x, 0, 1).reshape((num_actors, -1))


def unbatchify(x: jnp.ndarray, num_envs, num_agents):
    """Turn one action per actor back into Team A's actions, (games, agents)."""
    return jnp.swapaxes(x.reshape((num_agents, num_envs)), 0, 1)


def make_train(config, env: TwoTeamEnv, opponent: Opponent | None = None):
    """Build JaxMARL's recurrent MAPPO training function for Team A of one game.

    Parameters
    ----------
    config
        The learner's settings, JaxMARL's names and meanings: a dict from one of the
        YAML files in config/ (LR, NUM_ENVS, NUM_STEPS, TOTAL_TIMESTEPS and the rest).
        OBS_WITH_AGENT_ID, when present and true, adds each agent's one-hot ID to
        its critic's input; it is absent, so false, in the particle-game file. The
        game keys (ENV_NAME, MAP_NAME, ENV_KWARGS) and the Weights & Biases keys are
        not read here. make_train adds NUM_ACTORS, NUM_UPDATES and MINIBATCH_SIZE to
        it, and divides CLIP_EPS by Team A's size when SCALE_CLIP_EPS is true, as the
        published script does.
    env
        The game, with Team A as the learning side. One actor network, shared by
        every Team A agent, reads env.width_a observations and picks among
        env.actions_a actions; one critic, also shared, reads TeamStep.state_a.
    opponent
        Drives Team B. It must be None exactly when Team B is empty.

    Returns
    -------
    callable
        train(rng, opponent_params=None), JaxMARL's training function. It runs
        NUM_UPDATES updates and returns {"runner_state": ..., "metrics": ...}.
        runner_state is ((train_states, env_state, last_step, last_done,
        opponent_carry, hstates, rng), update_steps), where train_states is
        (actor, critic) and train_states[0].params are the trained actor's weights.
        metrics holds one value per update, shape (NUM_UPDATES,): episodes (the
        episodes that ended in the update), returns (their mean return, averaged
        over Team A's agents), episode_length, env_step (game steps so far, summed
        over the games, at the update's start), the loss numbers JaxMARL logs, and,
        in a game with a win rule, win_rate and draw_rate (a draw counts as no win).
        An update in which no episode ended reports 0 for the means.
        opponent_params are the opponent's weights (None for a scripted enemy); they
        are an argument, so new weights reuse the compiled program. Wrap train in
        jax.jit; jax.vmap over rng trains several seeds at once.

    Raises
    ------
    ValueError
        If an opponent is given for an empty Team B, or none for a Team B that has
        agents.
    """
    if (opponent is None) != (len(env.team_b) == 0):
        raise ValueError(
            "Pass an opponent exactly when Team B has agents: Team B is "
            f"{env.team_b}, opponent is {opponent}."
        )
    num_agents = len(env.team_a)
    obs_with_agent_id = config.get("OBS_WITH_AGENT_ID", False)
    state_width = jax.eval_shape(env.reset, jax.random.PRNGKey(0))[0].state_a.shape[0]
    config["NUM_ACTORS"] = num_agents * config["NUM_ENVS"]
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    config["CLIP_EPS"] = (
        config["CLIP_EPS"] / num_agents
        if config["SCALE_CLIP_EPS"]
        else config["CLIP_EPS"]
    )

    def critic_input(team_step):
        """Each actor's critic input, (NUM_ACTORS, width), as JaxMARL's world-state
        wrappers build it: Team A's global state, the same for every agent of a game,
        then the agent's one-hot ID when OBS_WITH_AGENT_ID is true."""
        world_state = jnp.repeat(team_step.state_a[:, None], num_agents, axis=1)
        if obs_with_agent_id:
            one_hot = jnp.broadcast_to(
                jnp.eye(num_agents), (world_state.shape[0], num_agents, num_agents)
            )
            world_state = jnp.concatenate((world_state, one_hot), axis=2)
        return batchify(world_state, config["NUM_ACTORS"])

    def linear_schedule(count):
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["NUM_UPDATES"]
        )
        return config["LR"] * frac

    def train(rng, opponent_params=None):
        # INIT NETWORK
        actor_network = ActorRNN(env.actions_a, config=config)
        critic_network = CriticRNN(config=config)
        rng, _rng_actor, _rng_critic = jax.random.split(rng, 3)
        ac_init_x = (
            jnp.zeros((1, config["NUM_ENVS"], env.width_a)),
            jnp.zeros((1, config["NUM_ENVS"])),
            jnp.zeros((1, config["NUM_ENVS"], env.actions_a)),
        )
        ac_init_hstate = ScannedRNN.initialize_carry(
            config["NUM_ENVS"], config["GRU_HIDDEN_DIM"]
        )
        actor_network_params = actor_network.init(_rng_actor, ac_init_hstate, ac_init_x)
        cr_init_x = (
            jnp.zeros(
                (
                    1,
                    config["NUM_ENVS"],
                    state_width + (num_agents if obs_with_agent_id else 0),
                )
            ),
            jnp.zeros((1, config["NUM_ENVS"])),
        )
        cr_init_hstate = ScannedRNN.initialize_carry(
            config["NUM_ENVS"], config["GRU_HIDDEN_DIM"]
        )
        critic_network_params = critic_network.init(
            _rng_critic, cr_init_hstate, cr_init_x
        )

        if config["ANNEAL_LR"]:
            actor_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
            critic_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            actor_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )
            critic_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )
        actor_train_state = TrainState.create(
            apply_fn=actor_network.apply,
            params=actor_network_params,
            tx=actor_tx,
        )
        critic_train_state = TrainState.create(
            apply_fn=critic_network.apply,
            params=critic_network_params,
            tx=critic_tx,
        )

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
        ac_init_hstate = ScannedRNN.initialize_carry(config["NUM_ACTORS"], 128)
        cr_init_hstate = ScannedRNN.initialize_carry(config["NUM_ACTORS"], 128)
        # Team B's memory, one per game; () when Team B is empty.
        opponent_carry = (
            ()
            if opponent is None
            else jax.tree.map(
                lambda x: jnp.broadcast_to(x, (config["NUM_ENVS"], *jnp.shape(x))),
                opponent.init_carry,
            )
        )

        # TRAIN LOOP
        def _update_step(update_runner_state, unused):
            # COLLECT TRAJECTORIES
            runner_state, update_steps = update_runner_state

            def _env_step(runner_state, unused):
                (
                    train_states,
                    env_state,
                    last_obs,
                    last_done,
                    opponent_carry,
                    hstates,
                    rng,
                ) = runner_state

                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                avail_actions = jax.lax.stop_gradient(
                    batchify(last_obs.avail_a, config["NUM_ACTORS"])
                )
                obs_batch = batchify(last_obs.obs_a, config["NUM_ACTORS"])
                ac_in = (
                    obs_batch[np.newaxis, :],
                    last_done[np.newaxis, :],
                    avail_actions,
                )
                # print('env step ac in', ac_in)
                ac_hstate, pi = actor_network.apply(
                    train_states[0].params, hstates[0], ac_in
                )
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                env_act = unbatchify(action, config["NUM_ENVS"], num_agents)

                # VALUE
                world_state = critic_input(last_obs)

                cr_in = (
                    world_state[None, :],
                    last_done[np.newaxis, :],
                )
                cr_hstate, value = critic_network.apply(
                    train_states[1].params, hstates[1], cr_in
                )

                # TEAM B: an empty team takes no actions; an opponent acts on what
                # its team saw, and only then draws a key, so the keys above match
                # the published script's.
                if opponent is None:
                    actions_b = jnp.zeros((config["NUM_ENVS"], 0), jnp.int32)
                else:
                    rng, _rng = jax.random.split(rng)
                    actions_b, opponent_carry = jax.vmap(
                        opponent.act, in_axes=(None, 0, 0, 0, 0, 0)
                    )(
                        opponent_params,
                        opponent_carry,
                        last_obs.obs_b,
                        last_obs.avail_b,
                        last_obs.done,
                        jax.random.split(_rng, config["NUM_ENVS"]),
                    )

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state = jax.vmap(env.step, in_axes=(0, 0, 0, 0))(
                    rng_step, env_state, env_act, actions_b
                )
                # Episode totals, one entry per actor as JaxMARL's log wrapper keeps
                # them: an episode counts once for each Team A agent.
                info = {
                    "episode_done": jnp.tile(obsv.done, num_agents),
                    "return": batchify(
                        obsv.result.return_a, config["NUM_ACTORS"]
                    ).squeeze(),
                    "length": jnp.tile(obsv.result.length, num_agents),
                    "outcome": jnp.tile(obsv.result.outcome, num_agents),
                }
                done_batch = batchify(obsv.agent_done_a, config["NUM_ACTORS"]).squeeze()
                transition = Transition(
                    jnp.tile(obsv.done, num_agents),
                    last_done,
                    action.squeeze(),
                    value.squeeze(),
                    batchify(obsv.reward_a, config["NUM_ACTORS"]).squeeze(),
                    log_prob.squeeze(),
                    obs_batch,
                    world_state,
                    info,
                    avail_actions,
                )
                runner_state = (
                    train_states,
                    env_state,
                    obsv,
                    done_batch,
                    opponent_carry,
                    (ac_hstate, cr_hstate),
                    rng,
                )
                return runner_state, transition

            initial_hstates = runner_state[-2]
            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )

            # CALCULATE ADVANTAGE
            (
                train_states,
                env_state,
                last_obs,
                last_done,
                opponent_carry,
                hstates,
                rng,
            ) = runner_state

            last_world_state = critic_input(last_obs)

            cr_in = (
                last_world_state[None, :],
                last_done[np.newaxis, :],
            )
            _, last_val = critic_network.apply(
                train_states[1].params, hstates[1], cr_in
            )
            last_val = last_val.squeeze()

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = (
                        transition.global_done,
                        transition.value,
                        transition.reward,
                    )
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = (
                        delta
                        + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_states, batch_info):
                    actor_train_state, critic_train_state = train_states
                    ac_init_hstate, cr_init_hstate, traj_batch, advantages, targets = (
                        batch_info
                    )

                    def _actor_loss_fn(actor_params, init_hstate, traj_batch, gae):
                        # RERUN NETWORK
                        _, pi = actor_network.apply(
                            actor_params,
                            init_hstate.squeeze(),
                            (traj_batch.obs, traj_batch.done, traj_batch.avail_actions),
                        )
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE ACTOR LOSS
                        logratio = log_prob - traj_batch.log_prob
                        ratio = jnp.exp(logratio)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * gae
                        )
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()

                        # debug
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clip_frac = jnp.mean(jnp.abs(ratio - 1) > config["CLIP_EPS"])

                        actor_loss = loss_actor - config["ENT_COEF"] * entropy

                        return actor_loss, (
                            loss_actor,
                            entropy,
                            ratio,
                            approx_kl,
                            clip_frac,
                        )

                    def _critic_loss_fn(
                        critic_params, init_hstate, traj_batch, targets
                    ):
                        # RERUN NETWORK
                        _, value = critic_network.apply(
                            critic_params,
                            init_hstate.squeeze(),
                            (traj_batch.world_state, traj_batch.done),
                        )

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = (
                            0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                        )
                        critic_loss = config["VF_COEF"] * value_loss
                        return critic_loss, (value_loss)

                    actor_grad_fn = jax.value_and_grad(_actor_loss_fn, has_aux=True)
                    actor_loss, actor_grads = actor_grad_fn(
                        actor_train_state.params, ac_init_hstate, traj_batch, advantages
                    )
                    critic_grad_fn = jax.value_and_grad(_critic_loss_fn, has_aux=True)
                    critic_loss, critic_grads = critic_grad_fn(
                        critic_train_state.params, cr_init_hstate, traj_batch, targets
                    )

                    actor_train_state = actor_train_state.apply_gradients(
                        grads=actor_grads
                    )
                    critic_train_state = critic_train_state.apply_gradients(
                        grads=critic_grads
                    )

                    total_loss = actor_loss[0] + critic_loss[0]
                    loss_info = {
                        "total_loss": total_loss,
                        "actor_loss": actor_loss[0],
                        "value_loss": critic_loss[0],
                        "entropy": actor_loss[1][1],
                        "ratio": actor_loss[1][2],
                        "approx_kl": actor_loss[1][3],
                        "clip_frac": actor_loss[1][4],
                    }

                    return (actor_train_state, critic_train_state), loss_info

                (
                    train_states,
                    init_hstates,
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                ) = update_state
                rng, _rng = jax.random.split(rng)

                init_hstates = jax.tree.map(
                    lambda x: jnp.reshape(x, (1, config["NUM_ACTORS"], -1)),
                    init_hstates,
                )

                batch = (
                    init_hstates[0],
                    init_hstates[1],
                    traj_batch,
                    advantages.squeeze(),
                    targets.squeeze(),
                )
                permutation = jax.random.permutation(_rng, config["NUM_ACTORS"])

                shuffled_batch = jax.tree.map(
                    lambda x: jnp.take(x, permutation, axis=1), batch
                )

                minibatches = jax.tree.map(
                    lambda x: jnp.swapaxes(
                        jnp.reshape(
                            x,
                            [x.shape[0], config["NUM_MINIBATCHES"], -1]
                            + list(x.shape[2:]),
                        ),
                        1,
                        0,
                    ),
                    shuffled_batch,
                )

                # train_states = (actor_train_state, critic_train_state)
                train_states, loss_info = jax.lax.scan(
                    _update_minbatch, train_states, minibatches
                )
                update_state = (
                    train_states,
                    jax.tree.map(lambda x: x.squeeze(), init_hstates),
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                )
                return update_state, loss_info

            update_state = (
                train_states,
                initial_hstates,
                traj_batch,
                advantages,
                targets,
                rng,
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            loss_info["ratio_0"] = loss_info["ratio"].at[0, 0].get()
            loss_info = jax.tree.map(lambda x: x.mean(), loss_info)

            train_states = update_state[0]
            metric = dict(loss_info)

            # The episodes that ended in this update, from TeamStep.result.
            info = traj_batch.info  # each (NUM_STEPS, NUM_ACTORS)
            ended = info["episode_done"]
            entries = ended.sum()

            def mean_over_ended(x):
                return jnp.where(ended, x, 0).sum() / jnp.maximum(entries, 1)

            metric["episodes"] = entries // num_agents
            metric["returns"] = mean_over_ended(info["return"])
            metric["episode_length"] = mean_over_ended(info["length"])
            if env.has_outcome:
                metric["win_rate"] = mean_over_ended(info["outcome"] == 1)
                metric["draw_rate"] = mean_over_ended(info["outcome"] == 0)
            metric["env_step"] = update_steps * config["NUM_ENVS"] * config["NUM_STEPS"]

            rng = update_state[-1]
            update_steps = update_steps + 1
            runner_state = (
                train_states,
                env_state,
                last_obs,
                last_done,
                opponent_carry,
                hstates,
                rng,
            )
            return (runner_state, update_steps), metric

        rng, _rng = jax.random.split(rng)
        # last_obs (obsv) is the TeamStep the game returned last; last_done holds
        # each actor's own done flag from that step, which resets its memories.
        runner_state = (
            (actor_train_state, critic_train_state),
            env_state,
            obsv,
            jnp.zeros((config["NUM_ACTORS"]), dtype=bool),
            opponent_carry,
            (ac_init_hstate, cr_init_hstate),
            _rng,
        )
        runner_state, metric = jax.lax.scan(
            _update_step, (runner_state, 0), None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metric}

    return train
