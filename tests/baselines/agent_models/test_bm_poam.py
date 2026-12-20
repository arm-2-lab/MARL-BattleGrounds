"""Unit, upstream parity, HLO, and code-mutation tests for BM-POAM and SM-POAM.

Verifies environment-free ``marl_battlegrounds.baselines.agent_models.bm_poam``
against frozen float64 outputs produced by unmodified upstream PyTorch methods
(``td_lambda_truncated``, ``shape_rewards``, ``gae_target_truncated``,
``shapley_target_truncated``, ``critic_update``, and ``PramScheduler``); checks
exact float64 values of ``boundary_mode="bootstrap_last"`` at truncating horizons
``m in {1, 4, 7} < T`` against a plain NumPy reference loop with interior
``ended`` and invalid rows, as well as ``horizon_m=T`` reduction to
``marl_battlegrounds.baselines.ppo.calculate_gae``; verifies ``valid`` rejection
under ``boundary_mode="zero"``; verifies mid-chunk episode-reset isolation in
both ``compute_truncated_td_lambda_returns`` and ``shape_other_agent_rewards``;
verifies ``annealed_coefficient`` feeding ``shape_other_agent_rewards`` inside
``jax.jit``; compares padded shaped rewards with a NumPy loop over the real
steps, with moments guarded at zero and one real value, checks that float32 values
stay float32 in x64 mode and that no four-dimensional array is built; verifies
the refused ``exp`` schedule that ends at 0, the traced value-clipping radius, and
the refused ``valid`` masks and radii (a Python bool is no radius);
checks non-vacuous compiled-HLO elimination via one shared entry
point; verifies zero imports from ``marl_battlegrounds.core``; and runs real
``monkeypatch`` code mutations verifying parity failures >= 100x.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marl_battlegrounds.baselines.agent_models import bm_poam
from marl_battlegrounds.baselines.agent_models.bm_poam import (
    BMPOAMConfig,
    annealed_coefficient,
    compute_shapley_efficiency_targets,
    compute_truncated_td_lambda_returns,
    shape_other_agent_rewards,
    shapley_efficiency_value_loss,
    truncated_td_lambda_weights,
    validate_bm_poam_config,
)
from marl_battlegrounds.baselines.ppo import calculate_gae

_ORACLE_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "agent_models"
    / "bm_poam_upstream_oracle.npz"
)


def _load_oracle() -> dict[str, np.ndarray]:
    with np.load(_ORACLE_PATH) as npz:
        return {k: np.asarray(npz[k]) for k in npz.files}


def _to_tbm(arr: np.ndarray) -> np.ndarray:
    return np.swapaxes(arr, 0, 1)


def _oracle_tbm_inputs(
    oracle: Mapping[str, np.ndarray],
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    rewards = _to_tbm(oracle["rewards_btm"])
    team_rewards = _to_tbm(oracle["team_rewards_bt1"])
    values = _to_tbm(oracle["values_bt1m"])
    mask = _to_tbm(oracle["mask_bt1m"])
    return rewards, team_rewards, values[:-1], values[-1], mask[:-1], mask[-1], mask


def _numpy_bootstrap_last_reference(
    rewards: np.ndarray,
    values: np.ndarray,
    ended: np.ndarray,
    final_values: np.ndarray,
    valid: np.ndarray,
    *,
    gamma: float,
    gae_lambda: float,
    horizon_m: int,
    reverse_geometric_distr: bool,
) -> tuple[np.ndarray, np.ndarray]:
    steps, bs, agents = values.shape
    lam = float(gae_lambda)
    powers = np.array([lam**k for k in range(horizon_m)], dtype=np.float64)
    w = (
        np.array([1.0], dtype=np.float64)
        if horizon_m == 1
        else np.concatenate([(1.0 - lam) * powers[:-1], powers[-1:]])
    )
    if reverse_geometric_distr:
        w = w[::-1]

    adv_out = np.zeros_like(values, dtype=np.float64)
    targ_out = np.zeros_like(values, dtype=np.float64)

    for b in range(bs):
        for a in range(agents):
            live_idx = [t for t in range(steps) if valid[t, b, a]]
            l_len = len(live_idx)
            r_seq = [float(rewards[t, b, a]) for t in live_idx]
            v_seq = [float(values[t, b, a]) for t in live_idx] + [
                float(final_values[b, a])
            ]
            e_seq = [bool(ended[t, b, a]) for t in live_idx]
            for pos, orig_t in enumerate(live_idx):
                g_lam = 0.0
                for k in range(1, horizon_m + 1):
                    r_sum = 0.0
                    cont = 1.0
                    g_pow = 1.0
                    last_step = min(k, l_len - pos)
                    for j in range(last_step):
                        r_sum += g_pow * cont * r_seq[pos + j]
                        g_pow *= gamma
                        if e_seq[pos + j]:
                            cont = 0.0
                            break
                    boot_v = v_seq[min(pos + k, l_len)]
                    g_k = r_sum + g_pow * cont * boot_v
                    g_lam += w[k - 1] * g_k
                targ_out[orig_t, b, a] = g_lam
                adv_out[orig_t, b, a] = g_lam - values[orig_t, b, a]
    return adv_out, targ_out


def test_config_validation_and_enabled_property() -> None:
    cfg = BMPOAMConfig()
    validate_bm_poam_config(cfg)
    assert not cfg.enabled
    assert BMPOAMConfig(truncated_td_lambda=True).enabled
    assert BMPOAMConfig(shaped_reward_coef=0.1).enabled
    assert BMPOAMConfig(shapley_loss_coef=0.02).enabled

    with pytest.raises(ValueError, match="horizon_m"):
        validate_bm_poam_config(BMPOAMConfig(horizon_m=0))
    with pytest.raises(ValueError, match="horizon_m"):
        validate_bm_poam_config(BMPOAMConfig(horizon_m=True))
    with pytest.raises(ValueError, match="boundary_mode"):
        validate_bm_poam_config(BMPOAMConfig(boundary_mode=cast(Any, "bad")))
    with pytest.raises(ValueError, match="shaped_reward_coef"):
        validate_bm_poam_config(BMPOAMConfig(shaped_reward_coef=-0.1))
    with pytest.raises(ValueError, match="shapley_loss_coef"):
        validate_bm_poam_config(BMPOAMConfig(shapley_loss_coef=float("nan")))
    with pytest.raises(ValueError, match="huber_delta"):
        validate_bm_poam_config(BMPOAMConfig(huber_delta=0.0))


@pytest.mark.parametrize("horizon_m", [1, 4, 31])
@pytest.mark.parametrize("reverse_geometric_distr", [False, True])
def test_truncated_weights_sum_to_one(
    horizon_m: int, reverse_geometric_distr: bool
) -> None:
    with jax.enable_x64(True):
        w = truncated_td_lambda_weights(
            horizon_m,
            0.95,
            reverse_geometric_distr=reverse_geometric_distr,
            dtype=jnp.float64,
        )
        assert w.shape == (horizon_m,)
        assert abs(float(jnp.sum(w)) - 1.0) <= 1e-14


@pytest.mark.parametrize(
    ("reverse", "key"),
    [(False, "ttd_rev_0"), (True, "ttd_rev_1")],
)
def test_upstream_pytorch_ttd_zero_padded_parity_float64(
    reverse: bool, key: str
) -> None:
    oracle = _load_oracle()
    rewards, _team_r, v_cur, v_final, m_cur, m_final, _mask = _oracle_tbm_inputs(oracle)
    r_masked = rewards * m_cur
    v_cur_masked = v_cur * m_cur
    v_final_masked = v_final * m_final
    no_end = np.zeros(v_cur.shape[:2], dtype=bool)
    expected = _to_tbm(oracle[key])

    with jax.enable_x64(True):
        adv, targets = compute_truncated_td_lambda_returns(
            jnp.asarray(r_masked, dtype=jnp.float64),
            jnp.asarray(v_cur_masked, dtype=jnp.float64),
            jnp.asarray(no_end, dtype=jnp.bool_),
            jnp.asarray(v_final_masked, dtype=jnp.float64),
            gamma=float(oracle["gamma"]),
            gae_lambda=float(oracle["gae_lambda"]),
            horizon_m=int(oracle["horizon_m"]),
            reverse_geometric_distr=reverse,
            boundary_mode="zero",
        )
        assert float(np.max(np.abs(np.asarray(targets) - expected))) <= 1e-12
        assert (
            float(np.max(np.abs(np.asarray(adv) - (expected - v_cur_masked)))) <= 1e-12
        )


def test_zero_mode_refuses_valid_mask() -> None:
    with jax.enable_x64(True):
        zeros = jnp.zeros((4, 2, 3), dtype=jnp.float64)
        ended = jnp.zeros((4, 2), dtype=jnp.bool_)
        final_v = jnp.zeros((2, 3), dtype=jnp.float64)
        valid = jnp.ones((4, 2, 3), dtype=jnp.bool_)
        with pytest.raises(ValueError, match="boundary_mode='zero'"):
            compute_truncated_td_lambda_returns(
                zeros,
                zeros,
                ended,
                final_v,
                valid=valid,
                horizon_m=2,
                boundary_mode="zero",
            )


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("average", [False, True])
def test_upstream_pytorch_shape_rewards_parity_float64(
    standardize: bool, average: bool
) -> None:
    oracle = _load_oracle()
    _rewards, team_r, v_cur, v_final, m_cur, m_final, _mask = _oracle_tbm_inputs(oracle)
    no_end = np.zeros(v_cur.shape[:2], dtype=bool)
    key = f"shaped_std{int(standardize)}_avg{int(average)}"
    expected = _to_tbm(oracle[key])

    with jax.enable_x64(True):
        got = shape_other_agent_rewards(
            jnp.asarray(team_r, dtype=jnp.float64),
            jnp.asarray(v_cur, dtype=jnp.float64),
            jnp.asarray(no_end, dtype=jnp.bool_),
            jnp.asarray(v_final, dtype=jnp.float64),
            jnp.asarray(m_cur, dtype=jnp.float64),
            jnp.asarray(m_final, dtype=jnp.float64),
            gamma=float(oracle["gamma"]),
            shaped_reward_coef=float(oracle["shaped_reward_coef"]),
            standardize_values=standardize,
            average_value_diff=average,
        )
        assert float(np.max(np.abs(np.asarray(got) - expected))) <= 1e-12


def test_shape_rewards_episode_end_isolation_and_jit_annealing() -> None:
    rng = np.random.default_rng(123)
    steps, bs, agents = 8, 2, 4
    rewards = rng.normal(0.0, 1.0, size=(steps, bs, agents)).astype(np.float64)
    values = rng.normal(0.0, 1.0, size=(steps, bs, agents)).astype(np.float64)
    final_values = rng.normal(0.0, 1.0, size=(bs, agents)).astype(np.float64)
    mask = np.ones((steps, bs, agents), dtype=np.float64)
    final_mask = np.ones((bs, agents), dtype=np.float64)
    ended = np.zeros((steps, bs), dtype=bool)
    ended[3, :] = True

    values_pert = values.copy()
    values_pert[4:] += 50.0
    final_pert = final_values - 30.0

    with jax.enable_x64(True):
        r_j = jnp.asarray(rewards)
        e_j = jnp.asarray(ended)
        m_j = jnp.asarray(mask)
        fm_j = jnp.asarray(final_mask)

        shaped_a = shape_other_agent_rewards(
            r_j,
            jnp.asarray(values),
            e_j,
            jnp.asarray(final_values),
            m_j,
            fm_j,
            gamma=0.99,
            shaped_reward_coef=0.25,
        )
        shaped_b = shape_other_agent_rewards(
            r_j,
            jnp.asarray(values_pert),
            e_j,
            jnp.asarray(final_pert),
            m_j,
            fm_j,
            gamma=0.99,
            shaped_reward_coef=0.25,
        )
        np.testing.assert_array_equal(
            np.asarray(shaped_a[:4]), np.asarray(shaped_b[:4])
        )

        # Annealed array coefficient feeds shape_other_agent_rewards inside jit.
        @jax.jit
        def _jit_shaped(progress: jax.Array) -> jax.Array:
            alpha = annealed_coefficient(
                progress, 0.5, 0.1, schedule="cosine", dtype=jnp.float64
            )
            return shape_other_agent_rewards(
                r_j,
                jnp.asarray(values),
                e_j,
                jnp.asarray(final_values),
                m_j,
                fm_j,
                gamma=0.99,
                shaped_reward_coef=alpha,
            )

        out_jit = cast(jax.Array, _jit_shaped(jnp.asarray(0.5, dtype=jnp.float64)))
        out_ref = shape_other_agent_rewards(
            r_j,
            jnp.asarray(values),
            e_j,
            jnp.asarray(final_values),
            m_j,
            fm_j,
            gamma=0.99,
            shaped_reward_coef=0.3,
        )
        assert float(np.max(np.abs(np.asarray(out_jit - out_ref)))) <= 1e-14


def test_upstream_pytorch_gae_and_shapley_targets_parity_float64() -> None:
    oracle = _load_oracle()
    _rewards, team_r, v_cur, v_final, m_cur, m_final, _mask = _oracle_tbm_inputs(oracle)
    no_end = np.zeros(v_cur.shape[:2], dtype=bool)
    expected_gae = _to_tbm(oracle["gae_target_truncated"])
    expected_shaped = _to_tbm(oracle["gae_target_shaped_rewards"])
    expected_shapley = _to_tbm(oracle["shapley_target_truncated"])

    with jax.enable_x64(True):
        shaped_r = shape_other_agent_rewards(
            jnp.asarray(team_r, dtype=jnp.float64),
            jnp.asarray(v_cur, dtype=jnp.float64),
            jnp.asarray(no_end, dtype=jnp.bool_),
            jnp.asarray(v_final, dtype=jnp.float64),
            jnp.asarray(m_cur, dtype=jnp.float64),
            jnp.asarray(m_final, dtype=jnp.float64),
            gamma=float(oracle["gamma"]),
            shaped_reward_coef=float(oracle["shaped_reward_coef"]),
            standardize_values=True,
            average_value_diff=False,
        )
        assert (
            float(np.max(np.abs(np.asarray(shaped_r) * m_cur - expected_shaped)))
            <= 1e-12
        )
        _, gae_targ = compute_truncated_td_lambda_returns(
            shaped_r * jnp.asarray(m_cur, dtype=jnp.float64),
            jnp.asarray(v_cur * m_cur, dtype=jnp.float64),
            jnp.asarray(no_end, dtype=jnp.bool_),
            jnp.asarray(v_final * m_final, dtype=jnp.float64),
            gamma=float(oracle["gamma"]),
            gae_lambda=float(oracle["gae_lambda"]),
            horizon_m=int(oracle["horizon_m"]),
            boundary_mode="zero",
        )
        assert float(np.max(np.abs(np.asarray(gae_targ) - expected_gae))) <= 1e-12

        got_shapley = compute_shapley_efficiency_targets(
            jnp.asarray(team_r, dtype=jnp.float64),
            jnp.asarray(v_cur, dtype=jnp.float64),
            jnp.asarray(no_end, dtype=jnp.bool_),
            jnp.asarray(v_final, dtype=jnp.float64),
            jnp.asarray(m_cur, dtype=jnp.float64),
            jnp.asarray(m_final, dtype=jnp.float64),
            gamma=float(oracle["gamma"]),
            gae_lambda=float(oracle["gae_lambda"]),
            horizon_m=int(oracle["horizon_m"]),
            boundary_mode="zero",
        )
        assert (
            float(np.max(np.abs(np.asarray(got_shapley) - expected_shapley))) <= 1e-12
        )


@pytest.mark.parametrize("clip_v", [False, True])
def test_upstream_pytorch_critic_update_forward_and_grad_float64(clip_v: bool) -> None:
    oracle = _load_oracle()
    tag = f"huber0_clip{int(clip_v)}"
    w_init = oracle["critic_w"]
    b_init = oracle["critic_b"]
    x_feat = oracle["critic_x"]
    old_v = oracle["values_bt1m"][:, :-1, :]
    v_targ = oracle["gae_target_truncated"]
    s_targ = oracle["shapley_target_truncated"]
    mask = oracle["mask_bt1m"][:, :-1, :]
    clip_eps, _huber_d, v_coef, shapley_coef, _clip_g, _lr, _eps = (
        float(v) for v in oracle["critic_hparams"]
    )

    with jax.enable_x64(True):
        x_j = jnp.asarray(x_feat, dtype=jnp.float64)
        old_j = jnp.asarray(old_v, dtype=jnp.float64)
        vt_j = jnp.asarray(v_targ, dtype=jnp.float64)
        st_j = jnp.asarray(s_targ, dtype=jnp.float64)
        m_j = jnp.asarray(mask, dtype=jnp.float64)

        def _total_loss(
            params: tuple[jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            w, b = params
            pred = jnp.squeeze(x_j @ w + b, axis=-1)
            clipped_v = old_j + jnp.clip(pred - old_j, -clip_eps, clip_eps)
            err_u = vt_j - pred
            err_c = vt_j - clipped_v
            v_l = 0.5 * (err_u**2)
            v_lc = 0.5 * (err_c**2)
            v_loss_t = jnp.maximum(v_l, v_lc) if clip_v else v_l
            base_loss = jnp.sum(v_loss_t * m_j) / jnp.maximum(jnp.sum(m_j), 1.0)
            s_loss = shapley_efficiency_value_loss(
                pred,
                old_j,
                st_j,
                m_j,
                clip_epsilon=clip_eps,
                clip_value_loss=clip_v,
                huber_delta=None,
            )
            return v_coef * base_loss + shapley_coef * s_loss, s_loss

        params0 = (
            jnp.asarray(w_init, dtype=jnp.float64),
            jnp.asarray(b_init, dtype=jnp.float64),
        )
        (loss_val, s_val), (grad_w, grad_b) = jax.value_and_grad(
            _total_loss, has_aux=True
        )(params0)

        assert abs(float(loss_val) - float(oracle[f"critic_{tag}_total_loss"])) <= 1e-12
        assert abs(float(s_val) - float(oracle[f"critic_{tag}_shapley_loss"])) <= 1e-12
        w_exp = oracle[f"critic_{tag}_w_grad"]
        b_exp = oracle[f"critic_{tag}_b_grad"]
        w_scale = max(float(np.max(np.abs(w_exp))), 1.0)
        b_scale = max(float(np.max(np.abs(b_exp))), 1.0)
        assert float(np.max(np.abs(np.asarray(grad_w) - w_exp))) <= 1e-12 * w_scale
        assert float(np.max(np.abs(np.asarray(grad_b) - b_exp))) <= 1e-12 * b_scale


def test_symmetric_huber_efficiency_value_loss_and_empty_mask() -> None:
    with jax.enable_x64(True):
        curr = jnp.array([[[2.0, 3.0], [-4.0, -5.0]]], dtype=jnp.float64)
        old = curr
        targ = jnp.array([[[0.0], [0.0]]], dtype=jnp.float64)
        mask = jnp.ones_like(curr)
        loss_pos = shapley_efficiency_value_loss(
            curr, old, targ, mask, clip_epsilon=0.2, huber_delta=2.0
        )
        loss_neg = shapley_efficiency_value_loss(
            -curr, -old, -targ, mask, clip_epsilon=0.2, huber_delta=2.0
        )
        assert abs(float(loss_pos) - float(loss_neg)) <= 1e-14
        expected = 0.5 * (2.0 * (5.0 - 1.0) + 2.0 * (9.0 - 1.0))
        assert abs(float(loss_pos) - expected) <= 1e-14

        zero_loss = shapley_efficiency_value_loss(
            curr, old, targ, jnp.zeros_like(curr), clip_epsilon=0.2, huber_delta=2.0
        )
        assert float(zero_loss) == 0.0


@pytest.mark.parametrize("schedule", ["linear", "exp", "cosine"])
def test_upstream_pytorch_pram_scheduler_parity_float64(schedule: str) -> None:
    oracle = _load_oracle()
    epochs = oracle["sched_epochs"]
    expected = oracle[f"sched_{schedule}"]
    sched_lit: Any = schedule

    with jax.enable_x64(True):

        def _eval_sched(p: jax.Array) -> jax.Array:
            return annealed_coefficient(
                p, 0.8, 0.1, schedule=sched_lit, dtype=jnp.float64
            )

        got = cast(
            jax.Array,
            jax.jit(_eval_sched)(jnp.asarray(epochs / 100.0, dtype=jnp.float64)),
        )
        assert float(np.max(np.abs(np.asarray(got) - expected))) <= 1e-12


@pytest.mark.parametrize("horizon_m", [1, 4, 7])
@pytest.mark.parametrize("reverse_geometric_distr", [False, True])
def test_bootstrap_last_truncating_horizons_match_numpy_reference(
    horizon_m: int, reverse_geometric_distr: bool
) -> None:
    rng = np.random.default_rng(20261208 + horizon_m)
    steps, bs, agents = 10, 3, 4
    rewards = rng.normal(0.0, 1.0, size=(steps, bs, agents)).astype(np.float64)
    values = rng.normal(0.0, 1.0, size=(steps, bs, agents)).astype(np.float64)
    final_values = rng.normal(0.0, 1.0, size=(bs, agents)).astype(np.float64)
    ended = np.zeros((steps, bs, agents), dtype=bool)
    ended[4, 0, :] = True
    ended[7, 1, :] = True
    ended[2, 2, :] = True

    valid = np.ones((steps, bs, agents), dtype=bool)
    valid[3, 0, 1] = False
    valid[5:7, 1, 2] = False
    valid[2, 2, 0] = False  # invalid row that also carries ended=True
    valid[:, 2, 3] = False  # entirely invalid agent lane

    ref_adv, ref_targ = _numpy_bootstrap_last_reference(
        rewards,
        values,
        ended,
        final_values,
        valid,
        gamma=0.97,
        gae_lambda=0.88,
        horizon_m=horizon_m,
        reverse_geometric_distr=reverse_geometric_distr,
    )

    with jax.enable_x64(True):
        got_adv, got_targ = compute_truncated_td_lambda_returns(
            jnp.asarray(rewards, dtype=jnp.float64),
            jnp.asarray(values, dtype=jnp.float64),
            jnp.asarray(ended, dtype=jnp.bool_),
            jnp.asarray(final_values, dtype=jnp.float64),
            valid=jnp.asarray(valid, dtype=jnp.bool_),
            gamma=0.97,
            gae_lambda=0.88,
            horizon_m=horizon_m,
            reverse_geometric_distr=reverse_geometric_distr,
            boundary_mode="bootstrap_last",
        )
        assert float(np.max(np.abs(np.asarray(got_adv) - ref_adv))) <= 1e-12
        assert float(np.max(np.abs(np.asarray(got_targ) - ref_targ))) <= 1e-12
        assert np.all(np.asarray(got_adv)[~valid] == 0.0)
        assert np.all(np.asarray(got_targ)[~valid] == 0.0)


def test_bootstrap_last_matches_ppo_calculate_gae_with_invalid_gaps() -> None:
    rng = np.random.default_rng(7)
    steps, bs, agents = 12, 3, 5
    rewards = rng.normal(0.0, 1.0, size=(steps, bs, agents)).astype(np.float64)
    values = rng.normal(0.0, 1.0, size=(steps, bs, agents)).astype(np.float64)
    final_values = rng.normal(0.0, 1.0, size=(bs, agents)).astype(np.float64)
    ended = np.zeros((steps, bs), dtype=bool)
    ended[3, 0] = True
    ended[8, 1] = True
    valid = np.ones((steps, bs, agents), dtype=bool)
    valid[2:4, 0, 1] = False
    valid[5:7, 1, 2] = False
    valid[:, 2, 4] = False

    with jax.enable_x64(True):
        gae_adv, gae_targ = calculate_gae(
            jnp.asarray(rewards),
            jnp.asarray(values),
            jnp.asarray(ended),
            jnp.asarray(final_values),
            valid=jnp.asarray(valid),
            gamma=0.99,
            gae_lambda=0.95,
        )
        bm_adv, bm_targ = compute_truncated_td_lambda_returns(
            jnp.asarray(rewards),
            jnp.asarray(values),
            jnp.asarray(ended),
            jnp.asarray(final_values),
            valid=jnp.asarray(valid),
            gamma=0.99,
            gae_lambda=0.95,
            horizon_m=steps,
            boundary_mode="bootstrap_last",
        )
        assert float(np.max(np.abs(np.asarray(bm_adv) - np.asarray(gae_adv)))) <= 1e-6
        assert float(np.max(np.abs(np.asarray(bm_targ) - np.asarray(gae_targ)))) <= 1e-6


def test_mid_chunk_episode_reset_isolation_zero_leakage() -> None:
    rng = np.random.default_rng(42)
    steps, bs, agents = 10, 2, 3
    rewards = rng.normal(0.0, 1.0, size=(steps, bs, agents)).astype(np.float64)
    values = rng.normal(0.0, 1.0, size=(steps, bs, agents)).astype(np.float64)
    final_values = rng.normal(0.0, 1.0, size=(bs, agents)).astype(np.float64)
    ended = np.zeros((steps, bs), dtype=bool)
    ended[4, :] = True

    rewards_pert = rewards.copy()
    values_pert = values.copy()
    rewards_pert[5:] += 100.0
    values_pert[5:] -= 50.0
    final_pert = final_values + 75.0

    for mode in ("bootstrap_last", "zero"):
        mode_lit: Any = mode
        with jax.enable_x64(True):
            adv_a, targ_a = compute_truncated_td_lambda_returns(
                jnp.asarray(rewards),
                jnp.asarray(values),
                jnp.asarray(ended),
                jnp.asarray(final_values),
                gamma=0.99,
                gae_lambda=0.85,
                horizon_m=4,
                boundary_mode=mode_lit,
            )
            adv_b, targ_b = compute_truncated_td_lambda_returns(
                jnp.asarray(rewards_pert),
                jnp.asarray(values_pert),
                jnp.asarray(ended),
                jnp.asarray(final_pert),
                gamma=0.99,
                gae_lambda=0.85,
                horizon_m=4,
                boundary_mode=mode_lit,
            )
            assert np.array_equal(np.asarray(adv_a[:5]), np.asarray(adv_b[:5]))
            assert np.array_equal(np.asarray(targ_a[:5]), np.asarray(targ_b[:5]))


def test_hlo_named_scope_elimination_through_shared_entry_point() -> None:
    def _dispatch(
        config: BMPOAMConfig,
        r: jax.Array,
        v: jax.Array,
        e: jax.Array,
        vf: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        if config.truncated_td_lambda:
            return compute_truncated_td_lambda_returns(
                r,
                v,
                e,
                vf,
                gamma=0.99,
                gae_lambda=0.95,
                horizon_m=config.horizon_m,
            )
        return calculate_gae(r, v, e, vf, gamma=0.99, gae_lambda=0.95)

    r = jnp.ones((8, 4, 5), dtype=jnp.float32)
    v = jnp.ones((8, 4, 5), dtype=jnp.float32)
    e = jnp.zeros((8, 4), dtype=jnp.bool_)
    vf = jnp.ones((4, 5), dtype=jnp.float32)

    enabled_cfg = BMPOAMConfig(truncated_td_lambda=True, horizon_m=4)
    disabled_cfg = BMPOAMConfig(truncated_td_lambda=False, horizon_m=4)

    def _run_enabled(
        a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return _dispatch(enabled_cfg, a, b, c, d)

    def _run_disabled(
        a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return _dispatch(disabled_cfg, a, b, c, d)

    enabled_hlo = jax.jit(_run_enabled).lower(r, v, e, vf).compile().as_text()
    disabled_hlo = jax.jit(_run_disabled).lower(r, v, e, vf).compile().as_text()
    assert enabled_hlo is not None and disabled_hlo is not None
    assert "/bm_poam/" in enabled_hlo
    assert "/bm_poam/" not in disabled_hlo


def test_code_level_monkeypatch_mutations_fail_parity_by_100x(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oracle = _load_oracle()
    rewards, team_r, v_cur, v_final, m_cur, m_final, _mask = _oracle_tbm_inputs(oracle)
    no_end = np.zeros(v_cur.shape[:2], dtype=bool)
    gamma = float(oracle["gamma"])
    lam = float(oracle["gae_lambda"])
    m_hor = int(oracle["horizon_m"])
    expected_rev0 = _to_tbm(oracle["ttd_rev_0"])
    expected_rev1 = _to_tbm(oracle["ttd_rev_1"])
    expected_std = _to_tbm(oracle["shaped_std1_avg0"])
    orig_weights = bm_poam.truncated_td_lambda_weights

    with jax.enable_x64(True):
        r_j = jnp.asarray(rewards * m_cur, dtype=jnp.float64)
        tr_j = jnp.asarray(team_r, dtype=jnp.float64)
        v_j = jnp.asarray(v_cur * m_cur, dtype=jnp.float64)
        v_raw = jnp.asarray(v_cur, dtype=jnp.float64)
        e_j = jnp.asarray(no_end, dtype=jnp.bool_)
        vf_j = jnp.asarray(v_final * m_final, dtype=jnp.float64)
        vf_raw = jnp.asarray(v_final, dtype=jnp.float64)
        mc_j = jnp.asarray(m_cur, dtype=jnp.float64)
        mf_j = jnp.asarray(m_final, dtype=jnp.float64)

        # M1: mutate truncated_td_lambda_weights to shift horizon m -> m - 1.
        def _mut_m1(
            hm: int,
            gl: float,
            *,
            reverse_geometric_distr: bool = False,
            dtype: jax.typing.DTypeLike = jnp.float32,
        ) -> jax.Array:
            return orig_weights(
                hm - 1,
                gl,
                reverse_geometric_distr=reverse_geometric_distr,
                dtype=dtype,
            )

        monkeypatch.setattr(bm_poam, "truncated_td_lambda_weights", _mut_m1)
        _, targ_m1 = compute_truncated_td_lambda_returns(
            r_j,
            v_j,
            e_j,
            vf_j,
            gamma=gamma,
            gae_lambda=lam,
            horizon_m=m_hor,
            boundary_mode="zero",
        )
        assert float(np.max(np.abs(np.asarray(targ_m1) - expected_rev0))) >= 100 * 1e-6

        # M2: mutate truncated_td_lambda_weights to ignore reverse_geometric_distr.
        def _mut_m2(
            hm: int,
            gl: float,
            *,
            reverse_geometric_distr: bool = False,
            dtype: jax.typing.DTypeLike = jnp.float32,
        ) -> jax.Array:
            del reverse_geometric_distr
            return orig_weights(hm, gl, reverse_geometric_distr=False, dtype=dtype)

        monkeypatch.setattr(bm_poam, "truncated_td_lambda_weights", _mut_m2)
        _, targ_m2 = compute_truncated_td_lambda_returns(
            r_j,
            v_j,
            e_j,
            vf_j,
            gamma=gamma,
            gae_lambda=lam,
            horizon_m=m_hor,
            reverse_geometric_distr=True,
            boundary_mode="zero",
        )
        assert float(np.max(np.abs(np.asarray(targ_m2) - expected_rev1))) >= 100 * 1e-6
        monkeypatch.setattr(bm_poam, "truncated_td_lambda_weights", orig_weights)

        # M3: undo the ddof=1 divisor inside shape_other_agent_rewards.
        orig_sqrt = jnp.sqrt
        copies = v_cur.size * v_cur.shape[-1]

        def _mut_sqrt(variance: jax.Array) -> jax.Array:
            return orig_sqrt(variance * (copies - 1) / copies)

        monkeypatch.setattr(bm_poam.jnp, "sqrt", _mut_sqrt)
        shaped_m3 = shape_other_agent_rewards(
            tr_j,
            v_raw,
            e_j,
            vf_raw,
            mc_j,
            mf_j,
            gamma=gamma,
            shaped_reward_coef=float(oracle["shaped_reward_coef"]),
            standardize_values=True,
            average_value_diff=False,
        )
        assert float(np.max(np.abs(np.asarray(shaped_m3) - expected_std))) >= 100 * 1e-6
        monkeypatch.setattr(bm_poam.jnp, "sqrt", orig_sqrt)

        # M4: mutate _expand_mask to ignore ended in shape_other_agent_rewards.
        orig_expand = bm_poam._expand_mask  # pyright: ignore[reportPrivateUsage]

        def _mut_expand(mask: jax.Array, shape: tuple[int, ...]) -> jax.Array:
            del mask
            return jnp.zeros(shape, dtype=jnp.bool_)

        monkeypatch.setattr(bm_poam, "_expand_mask", _mut_expand)
        end_mid = jnp.zeros(v_cur.shape[:2], dtype=jnp.bool_).at[2, :].set(True)
        v_pert = v_raw.at[3:].add(20.0)
        s_a = shape_other_agent_rewards(
            tr_j,
            v_raw,
            end_mid,
            vf_raw,
            mc_j,
            mf_j,
            gamma=gamma,
            shaped_reward_coef=0.5,
        )
        s_b = shape_other_agent_rewards(
            tr_j,
            v_pert,
            end_mid,
            vf_raw,
            mc_j,
            mf_j,
            gamma=gamma,
            shaped_reward_coef=0.5,
        )
        assert float(np.max(np.abs(np.asarray(s_a[2] - s_b[2])))) >= 100 * 1e-6
        monkeypatch.setattr(bm_poam, "_expand_mask", orig_expand)


def _numpy_shaped_rewards(
    rewards: np.ndarray,
    values: np.ndarray,
    ended: np.ndarray,
    final_values: np.ndarray,
    mask: np.ndarray,
    final_mask: np.ndarray,
    valid: np.ndarray,
    *,
    gamma: float,
    coef: float,
    standardize: bool,
    average: bool,
) -> np.ndarray:
    steps, games, agents = values.shape
    after = np.full((steps, games), steps)
    for t in range(steps):
        for b in range(games):
            later = [u for u in range(t + 1, steps) if valid[u, b]]
            after[t, b] = later[0] if later else steps
    all_values = np.concatenate([values, final_values[None]])
    all_masks = np.concatenate([mask, final_mask[None]]).astype(np.float64)
    now, succ = values, all_values[after, np.arange(games)]
    if standardize:
        moments: list[np.ndarray] = []
        for x in (now, succ):
            copies = np.repeat(x[valid], agents)
            spread = copies.std(ddof=1) if copies.size > 1 else 0.0
            moments.append((x - copies.mean()) / (spread + 1e-5))
        now, succ = moments
    out = np.zeros_like(values)
    for i in range(agents):
        others = [j for j in range(agents) if j != i]
        held = (now * mask)[..., others].sum(-1)
        next_held = (succ * all_masks[after, np.arange(games)])[..., others].sum(-1)
        diff = held - gamma * (1.0 - ended) * next_held
        out[..., i] = rewards[..., 0] + coef * diff / (agents if average else 1)
    return out


def _padded_rollout() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    steps, games, agents = 6, 4, 3
    valid = np.ones((steps, games), dtype=bool)
    valid[4:, 1] = False  # padded after its fourth step
    valid[2:4, 2] = False  # a gap between two real stretches
    valid[1:, 3] = False  # one real step
    ended = np.zeros((steps, games), dtype=bool)
    ended[2, 0] = True
    return {
        "rewards": rng.normal(size=(steps, games, 1)),
        "values": rng.normal(size=(steps, games, agents)),
        "ended": ended,
        "final_values": rng.normal(size=(games, agents)),
        "mask": rng.random((steps, games, agents)) > 0.2,
        "final_mask": np.ones((games, agents), dtype=bool),
        "valid": valid,
    }


def _shaped(
    data: Mapping[str, np.ndarray], *, standardize: bool = False, average: bool = False
) -> jax.Array:
    fields = ("rewards", "values", "ended", "final_values", "mask", "final_mask")
    return shape_other_agent_rewards(
        *(jnp.asarray(data[name]) for name in fields),
        valid=jnp.asarray(data["valid"]),
        gamma=0.9,
        shaped_reward_coef=0.5,
        standardize_values=standardize,
        average_value_diff=average,
    )


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("average", [False, True])
@pytest.mark.parametrize("x64", [False, True])
def test_padded_shaped_rewards_match_a_loop_over_real_steps(
    standardize: bool, average: bool, x64: bool
) -> None:
    data = _padded_rollout()
    valid = data["valid"]
    expected = _numpy_shaped_rewards(
        **data, gamma=0.9, coef=0.5, standardize=standardize, average=average
    )
    with jax.enable_x64(x64):
        got = np.asarray(_shaped(data, standardize=standardize, average=average))
        np.testing.assert_allclose(
            got[valid], expected[valid], rtol=0, atol=1e-12 if x64 else 1e-5
        )
        moved = {name: value.copy() for name, value in data.items()}
        for name in ("rewards", "values"):
            moved[name][~valid] = 1e6
        moved["mask"][~valid] = True
        again = np.asarray(_shaped(moved, standardize=standardize, average=average))
        np.testing.assert_array_equal(again[valid], got[valid])


@pytest.mark.parametrize("standardize", [False, True])
def test_full_rollout_gives_the_same_rewards_with_and_without_valid(
    standardize: bool,
) -> None:
    data = _padded_rollout()
    data["valid"] = np.ones_like(data["valid"])
    with jax.enable_x64(True):
        fields = ("rewards", "values", "ended", "final_values", "mask", "final_mask")
        without = shape_other_agent_rewards(
            *(jnp.asarray(data[name]) for name in fields),
            gamma=0.9,
            shaped_reward_coef=0.5,
            standardize_values=standardize,
        )
        np.testing.assert_allclose(
            np.asarray(_shaped(data, standardize=standardize)),
            np.asarray(without),
            rtol=0,
            atol=1e-12,
        )


@pytest.mark.parametrize("agents", [1, 3])
@pytest.mark.parametrize("real_steps", [0, 1])
def test_standardized_shaping_stays_finite_with_at_most_one_real_step(
    agents: int, real_steps: int
) -> None:
    data = _padded_rollout()
    data["values"] = data["values"][..., :agents]
    data["final_values"] = data["final_values"][..., :agents]
    data["mask"] = data["mask"][..., :agents]
    data["final_mask"] = data["final_mask"][..., :agents]
    data["valid"] = np.zeros_like(data["valid"])
    data["valid"][:real_steps, 0] = True
    got = np.asarray(_shaped(data, standardize=True))
    assert np.isfinite(got).all()
    if agents == 1:
        np.testing.assert_allclose(got, data["rewards"], atol=1e-6)


def test_shaping_keeps_32_bit_values_32_bit_in_x64_mode() -> None:
    data = {
        name: x.astype(np.float32) if x.dtype == np.float64 else x
        for name, x in _padded_rollout().items()
    }
    assert data["values"].dtype == data["rewards"].dtype == np.float32
    shaped: list[np.ndarray] = []
    for x64 in (False, True):
        with jax.enable_x64(x64):
            shaped.append(np.asarray(_shaped(data, standardize=True, average=True)))
    assert shaped[0].dtype == shaped[1].dtype == np.float32
    np.testing.assert_allclose(shaped[0], shaped[1], rtol=0, atol=1e-6)


def test_shaping_builds_no_four_dimensional_array_and_checks_valid() -> None:
    data = _padded_rollout()

    def shaped(values: jax.Array) -> jax.Array:
        return _shaped({**data, "values": cast(Any, values)}, standardize=True)

    jaxpr = str(jax.make_jaxpr(shaped)(jnp.asarray(data["values"], jnp.float32)))
    assert "[6,4,3]" in jaxpr
    assert "[6,4,3,3]" not in jaxpr
    whole, real = data["valid"], data["valid"].astype(np.float32)
    for wrong in (whole[:-1], whole[..., None], real, real.astype(np.int32)):
        with pytest.raises(ValueError, match="valid must be Boolean with shape"):
            _shaped({**data, "valid": wrong})


def test_exp_schedule_refuses_an_end_of_zero() -> None:
    with pytest.raises(ValueError, match="'exp' needs end > 0"):
        annealed_coefficient(0.5, start=0.5, end=0.0, schedule="exp")
    for start, schedule in ((0.0, "exp"), (0.5, "linear"), (0.5, "cosine")):
        last = annealed_coefficient(
            1.0, start=start, end=0.0, schedule=cast(Any, schedule)
        )
        assert float(last) == pytest.approx(0.0, abs=1e-6)


def test_efficiency_loss_takes_a_traced_clip_radius_and_checks_a_number() -> None:
    current = jnp.array([[1.0, 2.0], [0.5, -1.0]])
    old = jnp.zeros_like(current)
    targets = jnp.zeros((2, 1))
    mask = jnp.ones_like(current, dtype=jnp.bool_)

    def loss(radius: float | jax.Array) -> jax.Array:
        return shapley_efficiency_value_loss(
            current, old, targets, mask, clip_epsilon=radius
        )

    traced = cast(jax.Array, jax.jit(loss)(jnp.float32(0.3)))
    assert float(traced) == pytest.approx(float(loss(0.3)))
    for radius in (-0.1, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="clip_epsilon"):
            loss(radius)


def test_module_has_zero_core_imports() -> None:
    tree = ast.parse(inspect.getsource(bm_poam))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("marl_battlegrounds.core")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("marl_battlegrounds.core")
