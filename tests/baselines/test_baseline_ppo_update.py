"""Compare compact BG rollout updates and joint recurrent gradients against references.

This CPU test expands permitted features only for its independent source
reference. Production receives compact observations and per-game critic inputs.
The fixed synthetic rollout includes two groups, two minibatches, four epochs,
an internal reset and a continuing final bootstrap, at the current widths of
5,165 actor features and 920 physical-state features. A second fast float64
parity test verifies that the joint recurrent actor/critic scan matches the
separate actor and critic loss/gradient paths within 1e-12 across standard,
agent-specific, oracle-handed, T == 1 and empty-group minibatches. It is no
learning trial.
"""

# The extracted donor namespace has runtime types, not importable annotations.
# pyright: reportUnknownLambdaType=false
import functools
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax import Array
from tests.baseline_donor_reference import build_same_stack_reference
from tests.helpers.evaluation_fixtures import evaluation_env_config

from marl_battlegrounds.baselines.actions import categorical_action_mask, decode_actions
from marl_battlegrounds.baselines.inputs import (
    encode_actor_inputs,
    encode_training_state,
)
from marl_battlegrounds.baselines.ppo import (
    HIDDEN_SIZE,
    NUM_ACTIONS,
    PPOBatch,
    PPOConfig,
    PPOMetrics,
    PPOMinibatch,
    PPOTrainState,
    RecurrentActor,
    RecurrentValueNet,
    _actor_loss_with_metrics,  # pyright: ignore[reportPrivateUsage]
    _critic_loss_with_metrics,  # pyright: ignore[reportPrivateUsage]
    _joint_recurrent_loss_with_metrics,  # pyright: ignore[reportPrivateUsage]
    initialize_ppo,
    update_minibatch,
    update_recurrent_ppo,
)
from marl_battlegrounds.core.types import ActionMask
from marl_battlegrounds.environment import make
from marl_battlegrounds.policies.input import Observations


def _compare_trees(actual: Any, expected: Any) -> float:  # noqa: ANN401
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    maximum = 0.0
    for left, right in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert left.shape == right.shape and left.dtype == right.dtype
        if np.issubdtype(left.dtype, np.integer):
            np.testing.assert_array_equal(left, right)
        else:
            np.testing.assert_allclose(left, right, atol=2e-6, rtol=2e-6)
        maximum = max(maximum, float(np.max(np.abs(np.asarray(left) - right))))
    return maximum


def test_compact_whole_sequence_update_matches_original_grouped_epochs() -> None:
    length, games, groups = 4, 8, 2
    config = PPOConfig(rollout_length=length, value_normalization=False)
    learner = initialize_ppo(jax.random.key(101), config)
    env = make(
        "tdm",
        env_config=evaluation_env_config(team_sizes=(5, 5)),
        num_envs=games,
        metrics="none",
    )
    observations, state = env.reset(jax.random.key(102))

    def repeat(value: Array) -> Array:
        return jnp.broadcast_to(value, (length, *value.shape))

    # Move each lane differently before collection so the input-routing proof
    # can detect a wrong game or time row. Stored carries/rewards below remain
    # synthetic fixed learner inputs, not a training run.
    observations, state, *_ = env.step(
        jax.random.key(110), state, env.sample_actions(jax.random.key(111), state)
    )
    snapshots: list[Observations] = []
    physical_rows: list[Array] = []
    actor_rows: list[Array] = []
    mask_rows: list[ActionMask] = []
    start_rows: list[Array] = []
    action_rows: list[Array] = []
    for timestep in range(length):
        if timestep == 2:
            observations, state = env.reset(
                jax.random.key(112),
                state=state,
                reset_mask=jnp.arange(games) == 0,
            )
        inputs = env.policy_inputs(observations, state)
        legal = np.asarray(categorical_action_mask(inputs.action_mask))
        choices = np.empty((games, 5), np.int32)
        for game, actor_row in np.ndindex(games, 5):
            candidates = np.flatnonzero(legal[game, actor_row])
            choices[game, actor_row] = candidates[
                (timestep * 13 + game * 7 + actor_row * 3) % len(candidates)
            ]
        snapshots.append(observations)
        physical_rows.append(encode_training_state(state.core_state, state.config))
        actor_rows.append(encode_actor_inputs(inputs.actors))
        mask_rows.append(inputs.action_mask)
        start_rows.append(inputs.episode_start)
        action_rows.append(jnp.asarray(choices))
        opponent = env.policy_inputs(observations, state, team=1)
        zero = jnp.zeros(opponent.active_mask.shape, jnp.int32)
        native = env.join_actions(
            decode_actions(jnp.asarray(choices)), decode_actions(zero)
        )
        observations, state, *_ = env.step(
            jax.random.key(120 + timestep), state, native
        )

    def stack(*values: Array) -> Array:
        return jnp.stack(values)

    compact = jax.tree.map(stack, *snapshots)
    masks = jax.tree.map(stack, *mask_rows)
    physical = jnp.stack(physical_rows)
    expanded = jnp.stack(actor_rows)
    starts = jnp.stack(start_rows)
    # The authored reset is the one synthetic ending in this numerical case.
    ended = jnp.zeros_like(starts).at[1, 0].set(True)
    shape = (length, games, 5)
    rng = np.random.default_rng(731)
    actor_memory = jnp.asarray(rng.normal(0, 0.1, (games, 5, 128)), jnp.float32)
    critic_memory = jnp.asarray(rng.normal(0, 0.1, (games, 5, 128)), jnp.float32)
    rewards = jnp.asarray(rng.normal(0, 0.2, shape), jnp.float32)
    actions = jnp.stack(action_rows)
    assert not np.array_equal(expanded[0, 0], expanded[0, 1])
    assert not np.array_equal(expanded[0], expanded[1])
    assert not np.array_equal(physical[0, 0], physical[0, 1])
    assert not np.array_equal(physical[0], physical[1])
    assert np.unique(actions).size > 1
    final_values = jnp.asarray(rng.normal(0, 0.1, (games, 5)), jnp.float32)

    ns = build_same_stack_reference()
    torso = ns["MLPTorso"]
    actor = ns["RecurrentActor"](
        torso((128,)), torso((128,)), ns["DiscreteActionHead"](198)
    )
    critic = ns["RecurrentValueNet"](
        torso((128,)), torso((128,)), centralised_critic=True
    )
    reference_observation = ns["ObservationGlobalState"](
        expanded,
        categorical_action_mask(masks),
        jnp.broadcast_to(physical[..., None, :], (*shape, 920)),
    )
    actor_starts = jnp.broadcast_to(starts[..., None], shape)
    _, distribution = actor.apply(
        learner.actor_params, actor_memory, (reference_observation, actor_starts)
    )
    _, values = critic.apply(
        learner.critic_params, critic_memory, (reference_observation, actor_starts)
    )
    old_logs = distribution.log_prob(actions) + jnp.asarray(
        rng.normal(0, 0.25, shape), jnp.float32
    )
    old_values = values + jnp.asarray(rng.normal(0, 0.3, shape), jnp.float32)
    batch = PPOBatch(
        compact,
        physical,
        masks,
        actions,
        old_logs,
        old_values,
        rewards,
        ended,
        starts,
        jnp.ones_like(starts),
        jnp.ones(shape, bool),
        jnp.ones(shape, bool),
        final_values,
        actor_memory,
        critic_memory,
    )

    def grouped(value: Array) -> Array:
        return value.reshape(
            length, groups, games // groups, *value.shape[2:]
        ).swapaxes(0, 1)

    memories = ns["HiddenStates"](repeat(actor_memory), repeat(critic_memory))
    trajectory = ns["RNNPPOTransition"](
        actor_starts,
        actions,
        old_values,
        rewards,
        old_logs,
        reference_observation,
        memories,
    )
    trajectory = jax.tree.map(grouped, trajectory)
    bootstrap = final_values.reshape(groups, games // groups, 5)
    final_done = jnp.zeros_like(bootstrap, bool)
    advantages, targets = jax.vmap(ns["calculate_gae"], in_axes=(0, 0, 0, None, None))(
        trajectory, bootstrap, final_done, config.gamma, config.gae_lambda
    )
    ns["config"] = SimpleNamespace(
        system=SimpleNamespace(
            rollout_length=length,
            recurrent_chunk_size=length,
            num_minibatches=2,
            clip_eps=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
        ),
        arch=SimpleNamespace(num_envs=games // groups),
    )
    ns["actor_apply_fn"], ns["critic_apply_fn"] = actor.apply, critic.apply
    optimizer = optax.chain(
        optax.clip_by_global_norm(0.5), optax.adam(0.00025, eps=1e-5)
    )
    ns["actor_update_fn"] = ns["critic_update_fn"] = optimizer.update
    params = ns["Params"](learner.actor_params, learner.critic_params)
    opt_states = ns["OptStates"](learner.actor_opt_state, learner.critic_opt_state)

    def copies(value: Array) -> Array:
        return jnp.broadcast_to(value, (1, groups, *value.shape))

    def add_device(value: Array) -> Array:
        return value[None]

    def remove_device_group(value: Array) -> Array:
        return value[0, 0]

    @jax.jit
    def update(
        s: PPOTrainState, b: PPOBatch, k: Array
    ) -> tuple[PPOTrainState, PPOMetrics]:
        return update_recurrent_ppo(s, b, k, config)

    key = jax.random.key(103)
    reference_state = (
        jax.tree.map(copies, params),
        jax.tree.map(copies, opt_states),
        jax.tree.map(add_device, trajectory),
        advantages[None],
        targets[None],
        jax.random.split(key, groups)[None],
    )
    epoch = jax.vmap(
        jax.vmap(ns["_update_epoch"], in_axes=(0, None), axis_name="batch"),
        in_axes=(0, None),
        axis_name="device",
    )
    reference, losses = jax.lax.scan(epoch, reference_state, None, length=4)
    actual, metrics = cast(
        tuple[PPOTrainState, PPOMetrics], update(learner, batch, key)
    )
    expected_params = jax.tree.map(remove_device_group, reference[0])
    expected_opt = jax.tree.map(remove_device_group, reference[1])
    maximum = max(
        _compare_trees(actual.actor_params, expected_params.actor_params),
        _compare_trees(actual.critic_params, expected_params.critic_params),
        _compare_trees(actual.actor_opt_state, expected_opt.actor_opt_state),
        _compare_trees(actual.critic_opt_state, expected_opt.critic_opt_state),
    )
    for label in ("actor_loss", "entropy", "value_loss"):
        np.testing.assert_allclose(
            getattr(metrics, label), losses[label][:, 0, 0], atol=2e-6, rtol=2e-6
        )
    np.testing.assert_array_equal(metrics.actor_samples, np.full((4, 2), 80))
    print(f"Compact versus donor maximum parameter/Adam error: {maximum:.9g}")


def test_joint_recurrent_gradients_match_separate_in_float64() -> None:
    def cast_float(dtype: Any) -> Any:  # noqa: ANN401
        def convert(value: Any) -> Any:  # noqa: ANN401
            if isinstance(value, Array) and jnp.issubdtype(value.dtype, jnp.floating):
                return value.astype(dtype)
            return value

        return convert

    def assert_close_tree(
        actual: Any,  # noqa: ANN401
        expected: Any,  # noqa: ANN401
        *,
        tol: float = 1e-12,
    ) -> None:
        assert jax.tree.structure(actual) == jax.tree.structure(expected)
        for left, right in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_allclose(
                np.asarray(left), np.asarray(right), atol=tol, rtol=tol
            )

    def make_case(
        seed: int,
        *,
        method: str,
        length: int,
        agent_specific_state: bool,
        with_handed: bool,
        input_scale: float,
        dtype: Any = jnp.float64,  # noqa: ANN401
        actor_mask_mode: str = "all",
        critic_mask_mode: str = "all",
    ) -> tuple[PPOConfig, Any, Any, PPOMinibatch]:
        groups, envs, slots, actor_width, critic_width = 2, 2, 5, 12, 8
        config = PPOConfig(
            groups=groups,
            rollout_length=length,
            agent_specific_state=agent_specific_state,
            input_scale=input_scale,
            value_normalization=False,
        )
        keys = jax.random.split(jax.random.key(seed), 16)
        actor_in = jax.random.normal(
            keys[0], (groups, length, envs, slots, actor_width), dtype
        )
        critic_shape = (
            (groups, length, envs, critic_width)
            if agent_specific_state
            else (groups, length, envs, slots, critic_width)
        )
        critic_in = jax.random.normal(keys[1], critic_shape, dtype)
        handed = (
            jax.random.normal(keys[2], (groups, length, envs, slots, 6), dtype)
            if with_handed
            else None
        )
        actor_mem = jax.random.normal(
            keys[3], (groups, envs, slots, HIDDEN_SIZE), dtype
        )
        critic_mem = jax.random.normal(
            keys[4], (groups, envs, slots, HIDDEN_SIZE), dtype
        )
        resets = jax.random.bernoulli(keys[5], 0.25, (groups, length, envs, slots))
        valid = jax.random.bernoulli(keys[6], 0.85, (groups, length, envs, slots))
        valid = valid.at[:, 0, 0, 0].set(True)
        action_mask = jax.random.bernoulli(
            keys[7], 0.4, (groups, length, envs, slots, NUM_ACTIONS)
        )
        action_mask = action_mask.at[..., 0].set(True)
        actions = jnp.zeros((groups, length, envs, slots), jnp.int32)
        old_log_prob = -jnp.abs(
            jax.random.normal(keys[8], (groups, length, envs, slots), dtype)
        )
        old_values = jax.random.normal(keys[9], (groups, length, envs, slots), dtype)
        advantages = jax.random.normal(keys[10], (groups, length, envs, slots), dtype)
        targets = jax.random.normal(keys[11], (groups, length, envs, slots), dtype)
        if actor_mask_mode == "group0":
            actor_samples = valid.at[1].set(False)
        elif actor_mask_mode == "none":
            actor_samples = jnp.zeros_like(valid)
        else:
            actor_samples = valid
        if critic_mask_mode == "group1":
            critic_samples = valid.at[0].set(False)
        elif critic_mask_mode == "none":
            critic_samples = jnp.zeros_like(valid)
        else:
            critic_samples = valid

        actor_params = jax.tree.map(
            cast_float(dtype),
            RecurrentActor(input_scale=input_scale).init(
                keys[12],
                actor_mem[0],
                actor_in[0],
                resets[0],
                valid[0],
                handed=None if handed is None else handed[0],
            ),
        )
        if handed is not None:
            handed_key = jax.random.key(seed + 100)
            post = dict(actor_params["params"]["post_torso"])
            handed_layer = dict(post["handed"])
            handed_layer["kernel"] = jax.random.normal(
                handed_key, handed_layer["kernel"].shape, dtype
            )
            post["handed"] = handed_layer
            actor_params = {"params": {**actor_params["params"], "post_torso": post}}
        critic_params = jax.tree.map(
            cast_float(dtype),
            RecurrentValueNet(input_scale=input_scale).init(
                keys[13],
                critic_mem[0],
                critic_in[0],
                resets[0],
                valid[0],
                actor_in[0] if agent_specific_state else None,
            ),
        )
        batch = PPOMinibatch(
            actor_features=actor_in,
            critic_features=critic_in,
            action_mask=action_mask,
            actions=actions,
            old_log_prob=old_log_prob,
            old_values=old_values,
            advantages=advantages,
            targets=targets,
            episode_start=resets,
            valid=valid,
            actor_samples=actor_samples,
            critic_samples=critic_samples,
            actor_memory=actor_mem,
            critic_memory=critic_mem,
            handed=handed,
        )
        return config, actor_params, critic_params, batch

    with jax.enable_x64():
        cases = (
            (201, "mappo", 4, False, False, 0.5, "all", "all"),
            (202, "mappo", 4, True, False, 1.0, "all", "all"),
            (203, "ippo", 4, False, True, 1.0, "all", "all"),
            (204, "mappo", 4, True, False, 1.0, "group0", "group1"),
        )
        for (
            seed,
            method,
            length,
            agent_specific_state,
            with_handed,
            input_scale,
            actor_mode,
            critic_mode,
        ) in cases:
            config, actor_params, critic_params, batch = make_case(
                seed,
                method=method,
                length=length,
                agent_specific_state=agent_specific_state,
                with_handed=with_handed,
                input_scale=input_scale,
                actor_mask_mode=actor_mode,
                critic_mask_mode=critic_mode,
            )

            def scaled_critic(
                params: Any,  # noqa: ANN401
                group: PPOMinibatch,
                cfg: PPOConfig = config,
                m: str = method,
            ) -> tuple[Array, tuple[Array, tuple[Array, Array, Array]]]:
                v_loss, diag = _critic_loss_with_metrics(params, group, cfg, method=m)
                return cfg.value_coefficient * v_loss, (v_loss, diag)

            (exp_aloss, exp_adiag), exp_agrads = jax.vmap(
                jax.value_and_grad(
                    functools.partial(_actor_loss_with_metrics, method=method),
                    has_aux=True,
                ),
                in_axes=(None, 0, None),
            )(actor_params, batch, config)
            (_, (exp_vloss, exp_cdiag)), exp_cgrads = jax.vmap(
                jax.value_and_grad(scaled_critic, has_aux=True), in_axes=(None, 0)
            )(critic_params, batch)
            (
                (_, (act_aloss, act_adiag, act_vloss, act_cdiag)),
                (
                    act_agrads,
                    act_cgrads,
                ),
            ) = jax.vmap(
                jax.value_and_grad(
                    functools.partial(
                        _joint_recurrent_loss_with_metrics,
                        config=config,
                        method=method,
                    ),
                    has_aux=True,
                ),
                in_axes=(None, 0),
            )((actor_params, critic_params), batch)
            assert_close_tree(act_aloss, exp_aloss)
            assert_close_tree(act_adiag, exp_adiag)
            assert_close_tree(act_vloss, exp_vloss)
            assert_close_tree(act_cdiag, exp_cdiag)
            assert_close_tree(act_agrads, exp_agrads)
            assert_close_tree(act_cgrads, exp_cgrads)

        optimizer = optax.chain(
            optax.clip_by_global_norm(0.5), optax.adam(0.00025, eps=1e-5)
        )
    for seed, length, actor_mode, critic_mode in (
        (205, 1, "all", "all"),
        (206, 4, "none", "all"),
        (207, 4, "all", "none"),
    ):
        config, actor_params, critic_params, batch = make_case(
            seed,
            method="mappo",
            length=length,
            agent_specific_state=False,
            with_handed=False,
            input_scale=1.0,
            dtype=jnp.float32,
            actor_mask_mode=actor_mode,
            critic_mask_mode=critic_mode,
        )
        state = PPOTrainState(
            actor_params=actor_params,
            critic_params=critic_params,
            actor_opt_state=optimizer.init(actor_params),
            critic_opt_state=optimizer.init(critic_params),
        )
        updated, step_metrics = update_minibatch(state, batch, config, method="mappo")
        if actor_mode == "none":
            assert_close_tree(updated.actor_params, state.actor_params, tol=0.0)
            assert_close_tree(updated.actor_opt_state, state.actor_opt_state, tol=0.0)
            assert float(step_metrics.actor_samples) == 0.0
        if critic_mode == "none":
            assert_close_tree(updated.critic_params, state.critic_params, tol=0.0)
            assert_close_tree(updated.critic_opt_state, state.critic_opt_state, tol=0.0)
            assert float(step_metrics.critic_samples) == 0.0
        if length == 1:
            assert float(step_metrics.actor_samples) > 0.0
            assert float(step_metrics.critic_samples) > 0.0
