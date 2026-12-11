"""Check recurrent PQN-IQL targets, zero cross-agent coupling, masking and workflows.

Per-slot Q(lambda) targets must match an independent NumPy reference across
lambda values with asymmetric per-agent rewards, episode ends and padding,
including the exact T=2 scan boundary where starts_bootstrap yields exact
1-step TD targets independent of td_lambda. Under normalization="all_layer_norm",
perturbing one agent slot's features must produce exact 0.0 change in every
other slot's Q-values and next memory during both train=True and train=False
(shared and grouped), and batch_stats must remain empty. Under
normalization="layer_norm", inference (train=False) must have exact 0.0
cross-agent forward coupling and the PQN-IQL loss gradient must have exact 0.0
cross-agent mixing, unlike PQN-VDN. Dead-agent neutral-only masking, episode-end
bootstrap cutting and episode-start GRU memory reset must hold exactly. With one
active slot per game, PQN-IQL must match PQN-VDN bit-for-bit across loss,
metrics, parameters, statistics and optimizer state for both all_layer_norm and
layer_norm. Illegal action values and unowned learner_active slots must not
enter targets, loss or gradients. Batch validation must enforce (C, D, 5)
rewards for PQN-IQL and (C, D) for PQN-VDN. End-to-end training with per-agent
combat_support_reward must save, load, export to a portable model with exact
evaluation parity, extend cleanly, and refuse cross-method restore as pqn_vdn
under both all_layer_norm and layer_norm.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from marl_battlegrounds import evaluate
from marl_battlegrounds.baselines.actions import NUM_ACTIONS
from marl_battlegrounds.baselines.config import PQNConfig
from marl_battlegrounds.baselines.inputs import ACTOR_FEATURE_SIZE
from marl_battlegrounds.baselines.pqn import (
    PQN_HIDDEN_SIZE,
    PQNBatch,
    PQNNetwork,
    _minibatch_loss,  # pyright: ignore[reportPrivateUsage]
    initialize_pqn,
    lambda_returns,
    update_pqn,
)
from marl_battlegrounds.baselines.qmix import TEAM_SLOTS
from marl_battlegrounds.portable_models import export_model, load_portable_model
from marl_battlegrounds.training import (
    TrainConfig,
    extend_training,
    load_system,
    train,
)
from marl_battlegrounds.training.checkpoints import (
    checkpoint_schemas,
    read_checkpoint_details,
)


def _numpy_lambda_returns(
    rewards: NDArray[np.float32],
    ended: NDArray[np.bool_],
    next_value: NDArray[np.float32],
    valid: NDArray[np.bool_],
    *,
    gamma: float,
    td_lambda: float,
) -> NDArray[np.float32]:
    steps = rewards.shape[0]
    out: NDArray[np.float32] = np.zeros(
        (steps - 1, *rewards.shape[1:]), dtype=np.float32
    )
    later: NDArray[np.float32] = next_value[-1].astype(np.float32).copy()
    for t in range(steps - 2, -1, -1):
        succ_valid = valid[t + 1]
        after_valid = valid[t + 2] if t + 2 < steps else np.zeros_like(succ_valid)
        start = ~(succ_valid & after_valid)
        later = np.asarray(np.where(start, next_value[t + 1], later), dtype=np.float32)
        done = ended[t].astype(np.float32)
        target = np.asarray(
            rewards[t]
            + gamma * (1.0 - done) * next_value[t + 1]
            + gamma * td_lambda * (later - next_value[t + 1]),
            dtype=np.float32,
        )
        target = np.asarray((1.0 - done) * target + done * rewards[t], dtype=np.float32)
        out[t] = target
        later = target
    return out


def _synthetic_batch(
    seed: int = 0,
    *,
    steps: int = 6,
    games: int = 2,
    active_slots: tuple[int, ...] = (0, 1, 2, 3, 4),
    independent: bool = True,
    learner_slots: tuple[int, ...] | None = None,
) -> PQNBatch:
    rng = np.random.default_rng(seed)
    features = rng.normal(
        0.0, 0.5, size=(steps, games, TEAM_SLOTS, ACTOR_FEATURE_SIZE)
    ).astype(np.float32)
    mask = np.zeros((steps, games, TEAM_SLOTS, NUM_ACTIONS), dtype=bool)
    mask[..., :8] = True
    actions = rng.integers(0, 8, size=(steps, games, TEAM_SLOTS), dtype=np.int32)
    active = np.zeros((steps, games, TEAM_SLOTS), dtype=bool)
    for slot in active_slots:
        active[..., slot] = True
    per_slot_rewards = rng.normal(0.0, 1.0, size=(steps, games, TEAM_SLOTS)).astype(
        np.float32
    )
    per_slot_rewards = np.where(active, per_slot_rewards, 0.0)
    rewards: NDArray[np.float32]
    if independent:
        rewards = np.asarray(per_slot_rewards, dtype=np.float32)
    else:
        rewards = np.asarray(per_slot_rewards.sum(axis=-1), dtype=np.float32)
    valid = np.ones((steps, games), dtype=bool)
    if steps >= 3 and games >= 2:
        valid[-1, 1] = False
    episode_start = np.zeros((steps, games), dtype=bool)
    episode_start[0, :] = True
    ended = np.zeros((steps, games), dtype=bool)
    if steps >= 4:
        ended[2, 0] = True
        episode_start[3, 0] = True
    initial_memory = np.zeros((games, TEAM_SLOTS, PQN_HIDDEN_SIZE), dtype=np.float32)
    learner_active = None
    if learner_slots is not None:
        la = np.zeros((steps, games, TEAM_SLOTS), dtype=bool)
        for slot in learner_slots:
            la[..., slot] = True
        learner_active = jnp.asarray(la)
    return PQNBatch(
        actor_features=jnp.asarray(features),
        action_mask=jnp.asarray(mask),
        actions=jnp.asarray(actions),
        rewards=jnp.asarray(rewards),
        episode_start=jnp.asarray(episode_start),
        ended=jnp.asarray(ended),
        valid=jnp.asarray(valid),
        active=jnp.asarray(active),
        initial_memory=jnp.asarray(initial_memory),
        learner_active=learner_active,
    )


@pytest.mark.parametrize("td_lambda", [0.0, 0.3, 0.85, 1.0])
def test_pqn_iql_analytic_t2_boundary_and_multistep_lambda_returns(
    td_lambda: float,
) -> None:
    pqn = PQNConfig(
        rollout_length=4,
        memory_window=2,
        epochs=1,
        num_minibatches=2,
        gamma=0.95,
        td_lambda=td_lambda,
        reward_scale=3.0,
        normalization="all_layer_norm",
    )
    state = initialize_pqn(jax.random.key(7), pqn=pqn, planned_learning_blocks=10)
    assert state.network.batch_stats == {}

    # Exact T=2 scan-boundary check: 1 TD pair per game (1 ongoing, 1 terminal).
    t2_batch = _synthetic_batch(seed=41, steps=2, games=2, independent=True)
    t2_batch = t2_batch._replace(
        ended=jnp.asarray([[False, True], [False, False]], dtype=jnp.bool_)
    )
    (_, t2_values), _ = PQNNetwork(
        input_scale=pqn.input_scale, normalization=pqn.normalization
    ).apply(
        {"params": state.network.params, "batch_stats": state.network.batch_stats},
        t2_batch.initial_memory,
        t2_batch.actor_features,
        t2_batch.valid & t2_batch.episode_start,
        t2_batch.valid,
        t2_batch.active,
        train=True,
        mutable=["batch_stats"],
    )
    t2_q = np.asarray(cast(jax.Array, t2_values), dtype=np.float32)
    t2_best_1 = np.max(
        np.where(np.asarray(t2_batch.action_mask[1]), t2_q[1], -np.inf), axis=-1
    )
    t2_r0 = np.asarray(t2_batch.rewards[0], dtype=np.float32) * pqn.reward_scale
    t2_done0 = np.asarray(t2_batch.ended[0], dtype=np.float32)[:, None]
    t2_expected_targets = t2_r0 + pqn.gamma * (1.0 - t2_done0) * t2_best_1
    t2_chosen0 = np.take_along_axis(
        t2_q[0], np.asarray(t2_batch.actions[0])[..., None], axis=-1
    )[..., 0]
    t2_expected_loss = float(
        np.mean(np.square(t2_chosen0 - t2_expected_targets), dtype=np.float64)
    )
    t2_loss, (_, t2_mq, t2_mt) = _minibatch_loss(
        state.network.params,
        state.network.batch_stats,
        t2_batch,
        pqn,
        independent=True,
    )
    assert np.isclose(float(t2_loss), t2_expected_loss, rtol=1e-5, atol=1e-5)
    assert np.isclose(
        float(t2_mq), float(np.mean(t2_chosen0, dtype=np.float64)), rtol=1e-5, atol=1e-5
    )
    assert np.isclose(
        float(t2_mt),
        float(np.mean(t2_expected_targets, dtype=np.float64)),
        rtol=1e-5,
        atol=1e-5,
    )

    # Multi-step analytic Q(lambda) check with mid-sequence end and padding.
    batch = _synthetic_batch(seed=11, steps=6, games=2, independent=True)
    (_, values), _ = PQNNetwork(
        input_scale=pqn.input_scale, normalization=pqn.normalization
    ).apply(
        {"params": state.network.params, "batch_stats": state.network.batch_stats},
        batch.initial_memory,
        jnp.where(batch.valid[..., None, None], batch.actor_features, 0.0),
        batch.valid & batch.episode_start,
        batch.valid,
        batch.active,
        train=True,
        mutable=["batch_stats"],
    )
    values_arr = cast(jax.Array, values)
    values_np = np.asarray(values_arr, dtype=np.float32)
    mask_np = np.asarray(batch.action_mask, dtype=np.bool_)
    valid_np = np.asarray(batch.valid, dtype=np.bool_)
    active_np = np.asarray(batch.active, dtype=np.bool_)
    ended_np = np.asarray(batch.ended, dtype=np.bool_)
    live_np = valid_np[..., None] & active_np
    masked_values = np.where(mask_np, values_np, -np.inf)
    best_np = np.asarray(
        np.where(live_np, np.max(masked_values, axis=-1), 0.0), dtype=np.float32
    )
    scaled_rewards = np.asarray(
        np.where(live_np, np.asarray(batch.rewards) * pqn.reward_scale, 0.0),
        dtype=np.float32,
    )
    expected_targets = _numpy_lambda_returns(
        scaled_rewards,
        np.asarray(np.broadcast_to((valid_np & ended_np)[..., None], live_np.shape)),
        best_np,
        np.asarray(np.broadcast_to(valid_np[..., None], live_np.shape)),
        gamma=pqn.gamma,
        td_lambda=pqn.td_lambda,
    )
    actions_np = np.asarray(batch.actions)
    chosen_np = np.take_along_axis(values_np, actions_np[..., None], axis=-1)[..., 0][
        :-1
    ]
    pair_np = valid_np[:-1] & valid_np[1:]
    slot_pair = pair_np[..., None] & active_np[:-1]
    expected_loss = float(
        np.sum(np.where(slot_pair, (chosen_np - expected_targets) ** 2, 0.0))
        / np.sum(slot_pair)
    )
    expected_mean_q = float(
        np.sum(np.where(slot_pair, chosen_np, 0.0)) / np.sum(slot_pair)
    )
    expected_mean_t = float(
        np.sum(np.where(slot_pair, expected_targets, 0.0)) / np.sum(slot_pair)
    )

    loss, (_, mean_q, mean_t) = _minibatch_loss(
        state.network.params,
        state.network.batch_stats,
        batch,
        pqn,
        independent=True,
    )
    assert np.isclose(float(loss), expected_loss, rtol=1e-5, atol=1e-5)
    assert np.isclose(float(mean_q), expected_mean_q, rtol=1e-5, atol=1e-5)
    assert np.isclose(float(mean_t), expected_mean_t, rtol=1e-5, atol=1e-5)

    def iql_loss_wrt_q(q_values: jax.Array, rew: jax.Array) -> jax.Array:
        stopped = jax.lax.stop_gradient(q_values)
        best = jnp.where(
            batch.valid[..., None] & batch.active,
            jnp.max(jnp.where(batch.action_mask, stopped, -jnp.inf), axis=-1),
            0.0,
        )
        t = jax.lax.stop_gradient(
            lambda_returns(
                rew,
                jnp.broadcast_to((batch.valid & batch.ended)[..., None], best.shape),
                best,
                jnp.broadcast_to(batch.valid[..., None], best.shape),
                gamma=pqn.gamma,
                td_lambda=pqn.td_lambda,
            )
        )
        c = jnp.take_along_axis(q_values, batch.actions[..., None], axis=-1)[..., 0][
            :-1
        ]
        sp = (batch.valid[:-1] & batch.valid[1:])[..., None] & batch.active[:-1]
        return jnp.sum(jnp.where(sp, jnp.square(c - t), 0.0)) / jnp.sum(sp)

    def vdn_loss_wrt_q(q_values: jax.Array, rew: jax.Array) -> jax.Array:
        stopped = jax.lax.stop_gradient(q_values)
        live = batch.valid[..., None] & batch.active
        best = jnp.sum(
            jnp.where(
                live,
                jnp.max(jnp.where(batch.action_mask, stopped, -jnp.inf), axis=-1),
                0.0,
            ),
            axis=-1,
        )
        t = jax.lax.stop_gradient(
            lambda_returns(
                jnp.sum(rew, axis=-1),
                batch.valid & batch.ended,
                best,
                batch.valid,
                gamma=pqn.gamma,
                td_lambda=pqn.td_lambda,
            )
        )
        c = jnp.sum(
            jnp.where(
                live,
                jnp.take_along_axis(q_values, batch.actions[..., None], axis=-1)[
                    ..., 0
                ],
                0.0,
            ),
            axis=-1,
        )[:-1]
        p = batch.valid[:-1] & batch.valid[1:]
        return jnp.sum(jnp.where(p, jnp.square(c - t), 0.0)) / jnp.sum(p)

    perturbed_q = values_arr.at[:, :, 1, :].add(50.0)
    perturbed_r = batch.rewards.at[:, :, 1].add(25.0)
    g_iql_base = cast(jax.Array, jax.grad(iql_loss_wrt_q)(values_arr, batch.rewards))
    g_iql_pert = cast(jax.Array, jax.grad(iql_loss_wrt_q)(perturbed_q, perturbed_r))
    iql_diff = jnp.max(jnp.abs(g_iql_base[:, :, 0, :] - g_iql_pert[:, :, 0, :]))
    assert float(iql_diff) == 0.0

    g_vdn_base = cast(jax.Array, jax.grad(vdn_loss_wrt_q)(values_arr, batch.rewards))
    g_vdn_pert = cast(jax.Array, jax.grad(vdn_loss_wrt_q)(perturbed_q, perturbed_r))
    vdn_diff = jnp.max(jnp.abs(g_vdn_base[:, :, 0, :] - g_vdn_pert[:, :, 0, :]))
    assert float(vdn_diff) > 1.0


@pytest.mark.parametrize("parameter_sharing", ["all", "none"])
@pytest.mark.parametrize("train_flag", [False, True])
def test_all_layer_norm_zero_cross_agent_forward_coupling(
    parameter_sharing: str, train_flag: bool
) -> None:
    pqn = PQNConfig(
        rollout_length=4,
        memory_window=2,
        epochs=1,
        num_minibatches=2,
        parameter_sharing=parameter_sharing,
        normalization="all_layer_norm",
    )
    state = initialize_pqn(jax.random.key(13), pqn=pqn, planned_learning_blocks=8)
    assert state.network.batch_stats == {}
    batch = _synthetic_batch(seed=17, steps=4, games=2, independent=True)
    actor_group = (
        None
        if parameter_sharing == "all"
        else jnp.broadcast_to(jnp.arange(TEAM_SLOTS, dtype=jnp.int32), (4, 2, 5))
    )
    perturbed_features = batch.actor_features.at[:, :, 1, :].add(123.0)

    def run_net(feats: jax.Array) -> tuple[jax.Array, jax.Array]:
        out = PQNNetwork(
            input_scale=pqn.input_scale, normalization=pqn.normalization
        ).apply(
            {"params": state.network.params, "batch_stats": state.network.batch_stats},
            batch.initial_memory,
            feats,
            batch.episode_start,
            batch.valid,
            batch.active,
            train=train_flag,
            actor_group=actor_group,
            mutable=["batch_stats"] if train_flag else False,
        )
        result = out[0] if train_flag else out
        return cast(tuple[jax.Array, jax.Array], result)

    carry_a, q_a = run_net(batch.actor_features)
    carry_b, q_b = run_net(perturbed_features)
    for other in (0, 2, 3, 4):
        assert float(jnp.max(jnp.abs(q_a[:, :, other, :] - q_b[:, :, other, :]))) == 0.0
        assert (
            float(jnp.max(jnp.abs(carry_a[:, other, :] - carry_b[:, other, :]))) == 0.0
        )
    assert float(jnp.max(jnp.abs(q_a[:, :, 1, :] - q_b[:, :, 1, :]))) > 0.0


def test_dead_agent_neutral_mask_and_episode_reset_isolation() -> None:
    pqn = PQNConfig(
        rollout_length=4,
        memory_window=2,
        epochs=1,
        num_minibatches=2,
        gamma=0.99,
        td_lambda=0.85,
        normalization="all_layer_norm",
    )
    state = initialize_pqn(jax.random.key(29), pqn=pqn, planned_learning_blocks=8)
    batch = _synthetic_batch(seed=31, steps=4, games=2, independent=True)
    # Slot 2 is dead on step 1 (only neutral action 0 legal, action=0); episode
    # ends on step 1 and restarts at step 2 with episode_start=True.
    dead_mask = batch.action_mask.at[1, :, 2, :].set(False).at[1, :, 2, 0].set(True)
    dead_actions = batch.actions.at[1, :, 2].set(0)
    ended = jnp.zeros((4, 2), dtype=jnp.bool_).at[1, :].set(True)
    ep_start = jnp.zeros((4, 2), dtype=jnp.bool_).at[0, :].set(True).at[2, :].set(True)
    batch = batch._replace(
        action_mask=dead_mask,
        actions=dead_actions,
        ended=ended,
        episode_start=ep_start,
    )

    # Perturbing pre-reset features (steps 0..1) must have 0.0 effect on post-reset
    # Q-values (steps 2..3) because episode_start[2]=True resets GRU carry to 0.
    alt_features = batch.actor_features.at[:2].add(77.0)
    _, q_a = cast(
        tuple[jax.Array, jax.Array],
        PQNNetwork(normalization="all_layer_norm").apply(
            {"params": state.network.params, "batch_stats": state.network.batch_stats},
            batch.initial_memory,
            batch.actor_features,
            batch.episode_start,
            batch.valid,
            batch.active,
            train=False,
        ),
    )
    _, q_b = cast(
        tuple[jax.Array, jax.Array],
        PQNNetwork(normalization="all_layer_norm").apply(
            {"params": state.network.params, "batch_stats": state.network.batch_stats},
            batch.initial_memory,
            alt_features,
            batch.episode_start,
            batch.valid,
            batch.active,
            train=False,
        ),
    )
    assert float(jnp.max(jnp.abs(q_a[2:] - q_b[2:]))) == 0.0

    # Because ended[1]=True, perturbing post-reset rewards (steps 2..3) must leave
    # step 0 and step 1 lambda-return targets completely unchanged.
    best = jnp.where(
        batch.valid[..., None] & batch.active,
        jnp.max(jnp.where(batch.action_mask, q_a, -jnp.inf), axis=-1),
        0.0,
    )
    t_a = lambda_returns(
        batch.rewards,
        jnp.broadcast_to((batch.valid & batch.ended)[..., None], best.shape),
        best,
        jnp.broadcast_to(batch.valid[..., None], best.shape),
        gamma=pqn.gamma,
        td_lambda=pqn.td_lambda,
    )
    t_b = lambda_returns(
        batch.rewards.at[2:].add(500.0),
        jnp.broadcast_to((batch.valid & batch.ended)[..., None], best.shape),
        best.at[2:].add(500.0),
        jnp.broadcast_to(batch.valid[..., None], best.shape),
        gamma=pqn.gamma,
        td_lambda=pqn.td_lambda,
    )
    assert float(jnp.max(jnp.abs(t_a[:2] - t_b[:2]))) == 0.0
    # Dead slot 2 at step 1 only has action 0 legal -> best == q_a[..., 0].
    np.testing.assert_array_equal(
        np.asarray(best[1, :, 2]), np.asarray(q_a[1, :, 2, 0])
    )


@pytest.mark.parametrize("normalization", ["all_layer_norm", "layer_norm"])
@pytest.mark.parametrize("slot", [0, 3])
def test_pqn_iql_single_active_slot_matches_pqn_vdn_bit_for_bit(
    normalization: str, slot: int
) -> None:
    pqn = PQNConfig(
        rollout_length=4,
        memory_window=2,
        epochs=1,
        num_minibatches=2,
        reward_scale=10.0,
        normalization=normalization,
    )
    state = initialize_pqn(jax.random.key(3), pqn=pqn, planned_learning_blocks=8)
    batch_iql = _synthetic_batch(seed=5, active_slots=(slot,), independent=True)
    batch_vdn = _synthetic_batch(seed=5, active_slots=(slot,), independent=False)

    out_iql, metrics_iql = update_pqn(
        state, batch_iql, pqn=pqn, planned_learning_blocks=8, independent=True
    )
    out_vdn, metrics_vdn = update_pqn(
        state, batch_vdn, pqn=pqn, planned_learning_blocks=8, independent=False
    )

    for a, b in zip(
        jax.tree.leaves(metrics_iql), jax.tree.leaves(metrics_vdn), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for a, b in zip(jax.tree.leaves(out_iql), jax.tree.leaves(out_vdn), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_pqn_iql_legal_action_masking_and_learner_active_ownership() -> None:
    pqn = PQNConfig(
        rollout_length=4,
        memory_window=2,
        epochs=1,
        num_minibatches=2,
        normalization="all_layer_norm",
    )
    state = initialize_pqn(jax.random.key(19), pqn=pqn, planned_learning_blocks=8)
    batch_base = _synthetic_batch(
        seed=23, active_slots=(0, 1, 2, 3, 4), learner_slots=(0, 2), independent=True
    )
    altered_features = batch_base.actor_features.at[:, :, [1, 3, 4], :].set(999.0)
    altered_rewards = batch_base.rewards.at[:, :, [1, 3, 4]].set(1e4)
    altered_actions = batch_base.actions.at[:, :, [1, 3, 4]].set(7)
    batch_pert = batch_base._replace(
        actor_features=altered_features,
        rewards=altered_rewards,
        actions=altered_actions,
    )

    out_base, m_base = update_pqn(
        state, batch_base, pqn=pqn, planned_learning_blocks=8, independent=True
    )
    out_pert, m_pert = update_pqn(
        state, batch_pert, pqn=pqn, planned_learning_blocks=8, independent=True
    )
    for a, b in zip(jax.tree.leaves(m_base), jax.tree.leaves(m_pert), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for a, b in zip(jax.tree.leaves(out_base), jax.tree.leaves(out_pert), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    biased_params = dict(state.network.params)
    dense2 = dict(biased_params["Dense_2"])
    dense2["bias"] = dense2["bias"].at[8:].set(1e6)
    biased_params["Dense_2"] = dense2
    loss_clean, (_, mq_clean, mt_clean) = _minibatch_loss(
        state.network.params,
        state.network.batch_stats,
        batch_base,
        pqn,
        independent=True,
    )
    loss_illegal, (_, mq_illegal, mt_illegal) = _minibatch_loss(
        biased_params,
        state.network.batch_stats,
        batch_base,
        pqn,
        independent=True,
    )
    assert float(loss_clean) == float(loss_illegal)
    assert float(mq_clean) == float(mq_illegal)
    assert float(mt_clean) == float(mt_illegal)


def test_pqn_iql_batch_shape_validation() -> None:
    pqn = PQNConfig(rollout_length=4, memory_window=2, epochs=1, num_minibatches=2)
    state = initialize_pqn(jax.random.key(0), pqn=pqn, planned_learning_blocks=4)
    batch_2d = _synthetic_batch(seed=1, independent=False)
    batch_3d = _synthetic_batch(seed=1, independent=True)

    with pytest.raises(ValueError, match=r"PQNBatch\.rewards"):
        update_pqn(
            state, batch_2d, pqn=pqn, planned_learning_blocks=4, independent=True
        )
    with pytest.raises(ValueError, match=r"PQNBatch\.rewards"):
        update_pqn(
            state, batch_3d, pqn=pqn, planned_learning_blocks=4, independent=False
        )


@pytest.mark.parametrize("normalization", ["all_layer_norm", "layer_norm"])
def test_pqn_iql_train_load_portable_resume_and_extend(
    tmp_path: Path, normalization: str
) -> None:
    pqn_cfg = PQNConfig(
        rollout_length=4,
        memory_window=2,
        epochs=1,
        num_minibatches=2,
        reward_scale=10.0,
        normalization=normalization,
    )
    cfg = TrainConfig(
        seed=20261201,
        method="pqn_iql",
        num_envs=4,
        total_env_steps=4 * 14,
        curriculum=False,
        reward="marl_battlegrounds.training.reward_recipes:combat_support_reward",
        opponents=("tdm-alpha",),
        keep_past=0,
        validation_maps=(42,),
        validation_fractions=(1.0,),
        routine_seed_pairs=1,
        confirmation_seed_pairs=1,
        checkpoint_env_steps=(4 * 10, 4 * 14),
        checkpoint_interval_updates=1000,
        retain_all_actors=True,
        pqn=pqn_cfg,
    )
    run_dir = tmp_path / f"run_iql_{normalization}"
    result = train(cfg, output_dir=run_dir)
    assert result.status == "complete"

    details = read_checkpoint_details(result.final_checkpoint)
    assert details["schemas"] == checkpoint_schemas("pqn_iql")
    assert details["schemas"]["model"] == "recurrent_pqn_iql_512"

    actor_details = read_checkpoint_details(result.final_actor)
    assert actor_details["schemas"] == checkpoint_schemas("pqn_iql")
    assert actor_details["normalization"] == normalization

    system = load_system(result.final_actor)
    assert system.name.startswith("PQN-IQL")
    eval_res = evaluate(
        system,
        "tdm-alpha",
        num_episodes=2,
        maps=(42,),
        num_envs=2,
        seed=7,
    )
    assert len(eval_res.episodes) == 2

    portable_path = tmp_path / f"pqn_iql_{normalization}.mbgs"
    export_model(result.final_actor, portable_path)
    portable_system = load_portable_model(portable_path)
    eval_portable = evaluate(
        portable_system,
        "tdm-alpha",
        num_episodes=2,
        maps=(42,),
        num_envs=2,
        seed=7,
    )
    assert [
        (ep.outcome, ep.team_a_score, ep.team_b_score, ep.episode_length)
        for ep in eval_portable.episodes
    ] == [
        (ep.outcome, ep.team_a_score, ep.team_b_score, ep.episode_length)
        for ep in eval_res.episodes
    ]

    child_dir = tmp_path / f"run_iql_continued_{normalization}"
    continued = extend_training(
        result.final_checkpoint,
        output_dir=child_dir,
        additional_env_steps=4 * 4,
        changes={"learning_rate": {"kind": "constant", "q_lr": 2.5e-4}},
    )
    assert continued.status == "complete"
    assert continued.completed_env_steps == 4 * 18

    wrong_cfg = TrainConfig(
        seed=cfg.seed,
        method="pqn_vdn",
        num_envs=cfg.num_envs,
        total_env_steps=cfg.total_env_steps,
        curriculum=False,
        opponents=("tdm-alpha",),
        keep_past=0,
        validation_maps=(42,),
        validation_fractions=(1.0,),
        routine_seed_pairs=1,
        confirmation_seed_pairs=1,
        checkpoint_env_steps=(4 * 14,),
        checkpoint_interval_updates=1000,
        pqn=pqn_cfg,
    )
    with pytest.raises(ValueError, match=r"method|schema|config|differ"):
        train(wrong_cfg, resume_from=result.final_checkpoint)
