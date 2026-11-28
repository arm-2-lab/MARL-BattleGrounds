"""
Based on PureJaxRL Implementation of PPO

Recurrent IPPO, JaxMARL's reference learner, training Team A of a two-team game.

Copied from JaxMARL's baselines/IPPO/ippo_rnn_smax.py at commit
200a9bd6df9217e7b30fc1e65337ad11c9de0f51 (Apache License 2.0, see LICENSE in this
folder) and changed in two ways only:

1. It reads the game through TwoTeamEnv (two_team.py) instead of a JaxMARL game and
   its SMAXLogWrapper. Team A's arrays replace the game's per-agent dictionaries,
   each agent's own done flag (TeamStep.agent_done_a) replaces the game's dones, and
   the per-update numbers come from TeamStep.result and are returned, instead of sent
   to Weights & Biases.
2. Team B acts through an optional Opponent. With no opponent (an empty Team B, as in
   JaxMARL's HeuristicEnemySMAX), the random keys are the published script's.

The published SMAX script masks unavailable actions, which JaxMARL's particle-game
script (ippo_rnn_mpe.py) does not; otherwise the two are the same learner. In the
particle games every one of an agent's own actions is available, so the mask changes
no logit there. Where a team's agents have different action counts (simple world
comm), the padded actions are masked out. Each game's published settings are the
YAML files in config/, copied unchanged.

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
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(*rnn_state.shape),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        # Use a dummy key since the default state init fn is just zeros.
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


class ActorCriticRNN(nn.Module):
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

        critic = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return hidden, pi, jnp.squeeze(critic, axis=-1)


class Transition(NamedTuple):
    global_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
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
    """Build JaxMARL's recurrent IPPO training function for Team A of one game.

    Parameters
    ----------
    config
        The learner's settings, JaxMARL's names and meanings: a dict from one of the
        YAML files in config/ (LR, NUM_ENVS, NUM_STEPS, TOTAL_TIMESTEPS and the rest).
        The game keys (ENV_NAME, MAP_NAME, ENV_KWARGS) and the Weights & Biases keys
        are not read here. make_train adds NUM_ACTORS, NUM_UPDATES and MINIBATCH_SIZE
        to it, and divides CLIP_EPS by Team A's size when SCALE_CLIP_EPS is true, as
        the published script does.
    env
        The game, with Team A as the learning side. One network, shared by every
        Team A agent, reads env.width_a observations and picks among env.actions_a
        actions.
    opponent
        Drives Team B. It must be None exactly when Team B is empty.

    Returns
    -------
    callable
        train(rng, opponent_params=None), JaxMARL's training function. It runs
        NUM_UPDATES updates and returns {"runner_state": ..., "metrics": ...}.
        runner_state is ((train_state, env_state, last_step, last_done,
        opponent_carry, hstate, rng), update_steps), and train_state.params are the
        trained weights. metrics holds one value per update, shape (NUM_UPDATES,):
        episodes (the episodes that ended in the update), returns (their mean
        return, averaged over Team A's agents), episode_length, env_step (game steps
        so far, summed over the games, at the update's start), the loss numbers
        JaxMARL logs, and, in a game with a win rule, win_rate and draw_rate (a draw
        counts as no win). An update in which no episode ended reports 0 for the
        means. opponent_params are the opponent's weights (None for a scripted
        enemy); they are an argument, so new weights reuse the compiled program.
        Wrap train in jax.jit; jax.vmap over rng trains several seeds at once.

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

    def linear_schedule(count):
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["NUM_UPDATES"]
        )
        return config["LR"] * frac

    def train(rng, opponent_params=None):
        # INIT NETWORK
        network = ActorCriticRNN(env.actions_a, config=config)
        rng, _rng = jax.random.split(rng)
        init_x = (
            jnp.zeros((1, config["NUM_ENVS"], env.width_a)),
            jnp.zeros((1, config["NUM_ENVS"])),
            jnp.zeros((1, config["NUM_ENVS"], env.actions_a)),
        )
        init_hstate = ScannedRNN.initialize_carry(
            config["NUM_ENVS"], config["GRU_HIDDEN_DIM"]
        )
        network_params = network.init(_rng, init_hstate, init_x)
        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
        init_hstate = ScannedRNN.initialize_carry(
            config["NUM_ACTORS"], config["GRU_HIDDEN_DIM"]
        )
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
                    train_state,
                    env_state,
                    last_obs,
                    last_done,
                    opponent_carry,
                    hstate,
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
                hstate, pi, value = network.apply(train_state.params, hstate, ac_in)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                env_act = unbatchify(action, config["NUM_ENVS"], num_agents)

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
                    info,
                    avail_actions,
                )
                runner_state = (
                    train_state,
                    env_state,
                    obsv,
                    done_batch,
                    opponent_carry,
                    hstate,
                    rng,
                )
                return runner_state, transition

            init_hstate = runner_state[-2]
            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )

            # CALCULATE ADVANTAGE
            (
                train_state,
                env_state,
                last_obs,
                last_done,
                opponent_carry,
                hstate,
                rng,
            ) = runner_state
            last_obs_batch = batchify(last_obs.obs_a, config["NUM_ACTORS"])
            avail_actions = jnp.ones((config["NUM_ACTORS"], env.actions_a))
            ac_in = (
                last_obs_batch[np.newaxis, :],
                last_done[np.newaxis, :],
                avail_actions,
            )
            _, _, last_val = network.apply(train_state.params, hstate, ac_in)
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
                def _update_minbatch(train_state, batch_info):
                    init_hstate, traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, init_hstate, traj_batch, gae, targets):
                        # RERUN NETWORK
                        _, pi, value = network.apply(
                            params,
                            init_hstate.squeeze(),
                            (traj_batch.obs, traj_batch.done, traj_batch.avail_actions),
                        )
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = (
                            0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                        )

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

                        total_loss = (
                            loss_actor
                            + config["VF_COEF"] * value_loss
                            - config["ENT_COEF"] * entropy
                        )
                        return total_loss, (
                            value_loss,
                            loss_actor,
                            entropy,
                            ratio,
                            approx_kl,
                            clip_frac,
                        )

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(
                        train_state.params, init_hstate, traj_batch, advantages, targets
                    )
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                (
                    train_state,
                    init_hstate,
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                ) = update_state
                rng, _rng = jax.random.split(rng)

                # adding an additional "fake" dimensionality to perform minibatching correctly
                init_hstate = jnp.reshape(init_hstate, (1, config["NUM_ACTORS"], -1))
                batch = (
                    init_hstate,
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

                train_state, total_loss = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                update_state = (
                    train_state,
                    init_hstate.squeeze(),
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                )
                return update_state, total_loss

            update_state = (
                train_state,
                init_hstate,
                traj_batch,
                advantages,
                targets,
                rng,
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]

            ratio_0 = loss_info[1][3].at[0, 0].get().mean()
            loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
            metric = {
                "total_loss": loss_info[0],
                "value_loss": loss_info[1][0],
                "actor_loss": loss_info[1][1],
                "entropy": loss_info[1][2],
                "ratio": loss_info[1][3],
                "ratio_0": ratio_0,
                "approx_kl": loss_info[1][4],
                "clip_frac": loss_info[1][5],
            }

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
                train_state,
                env_state,
                last_obs,
                last_done,
                opponent_carry,
                hstate,
                rng,
            )
            return (runner_state, update_steps), metric

        rng, _rng = jax.random.split(rng)
        # last_obs (obsv) is the TeamStep the game returned last; last_done holds
        # each actor's own done flag from that step, which resets its memory.
        runner_state = (
            train_state,
            env_state,
            obsv,
            jnp.zeros((config["NUM_ACTORS"]), dtype=bool),
            opponent_carry,
            init_hstate,
            _rng,
        )
        runner_state, metric = jax.lax.scan(
            _update_step, (runner_state, 0), None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metric}

    return train
