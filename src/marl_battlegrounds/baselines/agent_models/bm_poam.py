# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from hsvgbkhgbv/axiomatic-rl-naht for MARL-BGs, with changes.
# See docs/method_sources.md in the source repository for source identities
# and deliberate changes.
"""Pure-JAX Banzhaf Machine (BM-POAM) and optional Shapley Machine (SM-POAM) core.

Implements truncated ``TTD(lambda, m)`` return and advantage estimation, optional
other-agent potential reward shaping, optional team-sum Efficiency value targets
and critic loss, and coefficient annealing schedules. Derived from the official
Apache-2.0 reference implementation in ``hsvgbkhgbv/axiomatic-rl-naht`` at commit
``929ada56a62ea630b8d4f2d14cee3481568af97e`` (``src/learners/poam_shapley_learner.py``).

All functions here are environment-free pure JAX (zero imports from
``marl_battlegrounds.core``) and operate on time-major ``(T, B, M)`` arrays,
matching ``marl_battlegrounds.baselines.ppo.calculate_gae`` and external NAHT
training loops.

Deliberate departures from upstream PyTorch ``poam_shapley_learner.py``:
1. ``boundary_mode="bootstrap_last"`` clamps continuing chunk horizons at the
   chunk-end bootstrap value ``final_values`` and skips invalid ``valid=False``
   rows (matching ``ppo.calculate_gae``), while ``boundary_mode="zero"`` preserves
   upstream zero-padding for pre-masked full-episode parity checks.
2. Mid-chunk episode endings (``ended``) reset continuation in both return
   estimation and other-agent reward shaping so rewards and values never leak
   across auto-reset episode boundaries.
3. Truncated ``TTD(lambda, m)`` uses a reverse telescoping scan (``bootstrap_last``)
   or horizon scan (``zero``) instead of allocating a 4D ``(B, T, m, M)`` unfold
   tensor, reducing scratch memory while preserving exact mathematical values.
4. Optional Huber Efficiency value loss is symmetric in ``|error|`` (fixing an
   asymmetry in upstream ``mappo_util.huber_loss`` where negative errors
   ``e < -d`` were zeroed; shipped upstream configs disable Huber loss).
5. ``standardize_shaped_values`` is exposed as an explicit flag independent of
   critic value normalization, and ``shapley_efficiency_value_loss`` guards
   empty masks with ``max(sum(mask), 1)`` instead of dividing by zero.
"""

from __future__ import annotations

import math
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike

from marl_battlegrounds.baselines.agent_models.config import (
    BMPOAMConfig as BMPOAMConfig,
)
from marl_battlegrounds.baselines.agent_models.config import (
    BoundaryMode as BoundaryMode,
)
from marl_battlegrounds.baselines.agent_models.config import (
    validate_bm_poam_config as validate_bm_poam_config,
)

AnnealSchedule = Literal["linear", "exp", "cosine"]


def truncated_td_lambda_weights(
    horizon_m: int,
    gae_lambda: float,
    *,
    reverse_geometric_distr: bool = False,
    dtype: DTypeLike = jnp.float32,
) -> Array:
    """Build normalized horizon weights ``w_1..w_m`` for truncated ``TTD(lambda, m)``.

    Parameters
    ----------
    horizon_m : int
        Static positive integer truncation horizon ``m >= 1``.
    gae_lambda : float
        Mixing weight in ``[0, 1]``.
    reverse_geometric_distr : bool, default=False
        When ``True``, reverse the weight order along the horizon axis.
    dtype : DTypeLike, default=jnp.float32
        Floating-point dtype of the returned weight vector.

    Returns
    -------
    Array
        1D array of shape ``(horizon_m,)`` summing to ``1.0`` where
        ``w[k - 1] = (1 - lambda) * lambda**(k - 1)`` for ``1 <= k < m`` and
        ``w[m - 1] = lambda**(m - 1)`` before optional reversal.

    Raises
    ------
    ValueError
        If ``horizon_m < 1`` or ``gae_lambda`` is outside ``[0, 1]``.

    Notes
    -----
    Pure JAX; inputs are unchanged and work stays on device.
    """
    if isinstance(horizon_m, bool) or horizon_m < 1:
        raise ValueError(f"horizon_m must be an integer >= 1, got {horizon_m!r}")
    if not math.isfinite(gae_lambda) or not (0.0 <= gae_lambda <= 1.0):
        raise ValueError(f"gae_lambda must lie in [0, 1], got {gae_lambda!r}")
    with jax.named_scope("bm_poam"):
        lam = jnp.asarray(gae_lambda, dtype=dtype)
        powers = lam ** jnp.arange(horizon_m, dtype=dtype)
        weights = jnp.concatenate(
            [(jnp.asarray(1.0, dtype=dtype) - lam) * powers[:-1], powers[-1:]]
        )
        if reverse_geometric_distr:
            weights = weights[::-1]
        return weights


def annealed_coefficient(
    progress: Array | float,
    start: float,
    end: float,
    *,
    schedule: AnnealSchedule = "cosine",
    dtype: DTypeLike = jnp.float32,
) -> Array:
    """Evaluate upstream ``PramScheduler`` at normalized training progress.

    Parameters
    ----------
    progress : Array or float
        Training progress ``step / max_steps``. Values outside ``[0, 1]`` are
        clamped to ``[0, 1]``.
    start : float
        Coefficient value at ``progress = 0``, in ``[0, 1]``.
    end : float
        Coefficient value at ``progress = 1``, in ``[0, 1]``.
    schedule : {"linear", "exp", "cosine"}, default="cosine"
        Annealing curve matching upstream ``PramScheduler``. When
        ``schedule="exp"`` and ``start == 0``, falls back to linear interpolation.
        ``"exp"`` cannot end at 0 from a positive ``start``: the coefficient would
        drop to 0 at the first step.
    dtype : DTypeLike, default=jnp.float32
        Floating-point dtype of the returned scalar array.

    Returns
    -------
    Array
        Scalar array holding the annealed coefficient value. Can be passed
        directly as ``shaped_reward_coef`` to ``shape_other_agent_rewards``
        inside ``jax.jit``.

    Raises
    ------
    ValueError
        If ``start`` or ``end`` is outside ``[0, 1]``, ``schedule`` is invalid, or
        ``schedule="exp"`` goes from a positive ``start`` to ``end == 0``.

    Notes
    -----
    Pure JAX; supports ``jit`` and changes no inputs.
    """
    if not (math.isfinite(start) and 0.0 <= start <= 1.0):
        raise ValueError(f"start must lie in [0, 1], got {start!r}")
    if not (math.isfinite(end) and 0.0 <= end <= 1.0):
        raise ValueError(f"end must lie in [0, 1], got {end!r}")
    if schedule not in ("linear", "exp", "cosine"):
        raise ValueError(
            f"schedule must be 'linear', 'exp', or 'cosine', got {schedule!r}"
        )
    if schedule == "exp" and start > 0.0 and end == 0.0:
        raise ValueError("schedule 'exp' needs end > 0; use 'linear' or 'cosine'")
    with jax.named_scope("bm_poam"):
        t = jnp.clip(
            jnp.asarray(progress, dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
        )
        l0 = jnp.asarray(start, dtype=dtype)
        l1 = jnp.asarray(end, dtype=dtype)
        if schedule == "linear" or (schedule == "exp" and start == 0.0):
            return l0 + (l1 - l0) * t
        if schedule == "exp":
            return l0 * ((l1 / l0) ** t)
        return l1 + jnp.asarray(0.5, dtype=dtype) * (l0 - l1) * (
            jnp.asarray(1.0, dtype=dtype)
            + jnp.cos(jnp.asarray(math.pi, dtype=dtype) * t)
        )


def _expand_mask(mask: Array, target_shape: tuple[int, ...]) -> Array:
    """Broadcast a ``(T, B)`` or ``(T, B, M)`` boolean mask to ``target_shape``."""
    if mask.ndim == len(target_shape) - 1:
        mask = mask[..., None]
    if mask.ndim != len(target_shape):
        raise ValueError(
            f"mask shape {mask.shape} cannot broadcast to target shape {target_shape}"
        )
    return jnp.broadcast_to(mask.astype(jnp.bool_), target_shape)


def shape_other_agent_rewards(
    rewards: Array,
    values: Array,
    ended: Array,
    final_values: Array,
    value_mask: Array,
    final_mask: Array,
    *,
    gamma: float,
    shaped_reward_coef: float | Array,
    standardize_values: bool = False,
    average_value_diff: bool = False,
    valid: Array | None = None,
) -> Array:
    """Add SM-POAM's other-agent potential difference to each agent's reward.

    Matches upstream ``POAMShapleyLearner.shape_rewards`` (lines 586-605) with
    episode-boundary isolation via ``ended``. For each agent ``i``, adds
    ``alpha * (sum_{j != i} m_{t,j} V_{t,j} - gamma * (1 - ended_t) *
    sum_{j != i} m_{t+1,j} V_{t+1,j})``, with optional standardization and
    optional division by ``M``. The sign is upstream's; it is the opposite of
    potential-based reward shaping, ``gamma * V_{t+1} - V_t``.

    Parameters
    ----------
    rewards : Array
        Floating ``(T, B, M)`` or ``(T, B, 1)`` rollout rewards.
    values : Array
        Floating ``(T, B, M)`` critic values at steps ``0..T-1``.
    ended : Array
        Boolean ``(T, B)`` or ``(T, B, M)`` episode-termination flags after
        each transition. Multiplies the successor potential term by
        ``(1 - ended)`` so ending steps never read the next episode's values.
    final_values : Array
        Floating ``(B, M)`` critic values at step ``T``.
    value_mask : Array
        Boolean or floating ``(T, B, M)`` active/valid mask at steps ``0..T-1``.
    final_mask : Array
        Boolean or floating ``(B, M)`` active/valid mask at step ``T``.
    gamma : float
        Reward discount factor in ``[0, 1]``.
    shaped_reward_coef : float or Array
        Nonnegative shaping weight ``alpha`` (scalar float or scalar JAX array,
        such as the output of ``annealed_coefficient`` inside ``jax.jit``).
        When passed as Python ``0.0``, returns ``rewards`` broadcast to
        ``(T, B, M)`` without tracing shaping operations.
    standardize_values : bool, default=False
        When ``True``, standardize the values at ``t`` and at ``t + 1``, each over
        all real steps, games and agents, with the sample standard deviation
        (``ddof=1``) plus ``1e-5``. Each value counts ``M`` times, as in upstream's
        ``torch.std_mean`` over ``(T, B, M, M)``.
    average_value_diff : bool, default=False
        When ``True``, take the mean over the ``M``-sized other-agent axis
        (dividing by ``M`` with diagonal zeroed, matching upstream ``.mean(dim=3)``).
    valid : Array or None, default=None
        Boolean ``(T, B)`` real steps of a padded rollout. A step's successor is then
        its game's next real step, or ``final_values`` after the last one, and
        padding enters no statistic. The result at padding rows has no meaning.
        ``None`` means that every row is real.

    Returns
    -------
    Array
        Shaped rewards of shape ``(T, B, M)`` and dtype matching ``values``.

    Raises
    ------
    ValueError
        If input ranks or leading dimensions do not match, ``valid`` is not
        Boolean ``(T, B)``, or a Python ``shaped_reward_coef`` is a bool, negative or
        non-finite.

    Notes
    -----
    Pure JAX; inputs are unchanged and no host transfer occurs.
    """
    if values.ndim != 3:
        raise ValueError(f"values must have shape (T, B, M), got {values.shape}")
    if final_values.shape != values.shape[1:]:
        raise ValueError(
            f"final_values shape {final_values.shape} "
            f"must match (B, M)={values.shape[1:]}"
        )
    if valid is not None and (
        valid.shape != values.shape[:2] or valid.dtype != jnp.bool_
    ):
        raise ValueError(
            f"valid must be Boolean with shape (T, B)={values.shape[:2]}, "
            f"got {valid.dtype} {valid.shape}"
        )
    if isinstance(shaped_reward_coef, (int, float)):
        if (
            isinstance(shaped_reward_coef, bool)
            or not math.isfinite(shaped_reward_coef)
            or shaped_reward_coef < 0.0
        ):
            raise ValueError(
                "shaped_reward_coef must be finite and >= 0, "
                f"got {shaped_reward_coef!r}"
            )
        if shaped_reward_coef == 0.0:
            return jnp.broadcast_to(rewards.astype(values.dtype), values.shape)

    with jax.named_scope("bm_poam"):
        dtype = values.dtype
        length, _, num_agents = values.shape
        cont = (~_expand_mask(ended, values.shape)).astype(dtype)
        mask = value_mask.astype(dtype)
        all_values = jnp.concatenate([values, final_values[None]])
        all_masks = jnp.concatenate([mask, final_mask.astype(dtype)[None]])
        if valid is None:
            real, count = None, values.size
            next_values, next_mask = all_values[1:], all_masks[1:]
        else:
            real, count = valid[..., None], num_agents * jnp.sum(valid)
            # Row of each step's next real step; row T holds the final values.
            rows = jnp.where(valid, jnp.arange(length)[:, None], length)
            rows = jnp.concatenate([rows, jnp.full_like(rows[:1], length)])
            following = jax.lax.cummin(rows, axis=0, reverse=True)[1:, :, None]
            next_values = jnp.take_along_axis(all_values, following, axis=0)
            next_mask = jnp.take_along_axis(all_masks, following, axis=0)

        def standardize(x: Array) -> Array:
            """Standardize as if each real value appeared ``M`` times."""
            x = x - jnp.sum(x, where=real) / jnp.maximum(count, 1)
            squares = num_agents * jnp.sum(jnp.square(x), where=real)
            variance = squares / jnp.maximum(num_agents * count - 1, 1)
            return x / (jnp.sqrt(variance) + jnp.asarray(1e-5, dtype=dtype))

        def others(x: Array, present: Array) -> Array:
            """Sum the present teammates of each agent, itself left out."""
            x = x * present
            return jnp.sum(x, axis=-1, keepdims=True) - x

        if standardize_values:
            values, next_values = standardize(values), standardize(next_values)
        diff = others(values, mask) - jnp.asarray(gamma, dtype=dtype) * cont * others(
            next_values, next_mask
        )
        if average_value_diff:
            diff = diff / num_agents
        base = jnp.broadcast_to(rewards.astype(dtype), values.shape)
        return base + jnp.asarray(shaped_reward_coef, dtype=dtype) * diff


def _ttd_bootstrap_last(
    rewards: Array,
    values: Array,
    endings: Array,
    final_values: Array,
    live: Array,
    *,
    gamma: float,
    weights: Array,
) -> tuple[Array, Array]:
    """Reverse telescoping scan for ``boundary_mode='bootstrap_last'``.

    Carries the next ``m - 1`` valid ``(delta, continuation)`` entries unchanged
    across ``live=False`` rows so invalid rows are skipped identically to
    ``ppo.calculate_gae``, while truncating the weighted TD-error sum at ``m``
    valid steps. Handles ``horizon_m == 1`` with zero special-case branching.
    """
    dtype = values.dtype
    horizon_m = int(weights.shape[0])
    tail_weights = jnp.cumsum(weights[::-1])[::-1]
    gamma_arr = jnp.asarray(gamma, dtype=dtype)
    step_weights = tail_weights * (gamma_arr ** jnp.arange(horizon_m, dtype=dtype))
    zero_val = jnp.asarray(0.0, dtype=dtype)
    one_val = jnp.asarray(1.0, dtype=dtype)

    init_win_delta = jnp.zeros((horizon_m - 1, *final_values.shape), dtype=dtype)
    init_win_cont = jnp.zeros((horizon_m - 1, *final_values.shape), dtype=dtype)

    def backward(
        carry: tuple[Array, Array, Array], row: tuple[Array, Array, Array, Array]
    ) -> tuple[tuple[Array, Array, Array], Array]:
        """Accumulate one reverse timestep of the ``m``-step TD-error window."""
        next_value, win_delta, win_cont = carry
        reward, value, end, present = row
        cont = (~end).astype(dtype)
        delta = reward + gamma_arr * next_value * cont - value
        all_deltas = jnp.concatenate([delta[None], win_delta], axis=0)
        all_conts = jnp.concatenate(
            [jnp.full_like(cont, one_val)[None], cont[None], win_cont], axis=0
        )[:horizon_m]
        cum_cont = jnp.cumprod(all_conts, axis=0)
        candidate = jnp.sum(step_weights[:, None, None] * cum_cont * all_deltas, axis=0)
        new_win_delta = all_deltas[: horizon_m - 1]
        new_win_cont = jnp.concatenate([cont[None], win_cont], axis=0)[: horizon_m - 1]
        next_carry = (
            jnp.where(present, value, next_value),
            jnp.where(present[None], new_win_delta, win_delta),
            jnp.where(present[None], new_win_cont, win_cont),
        )
        return next_carry, jnp.where(present, candidate, zero_val)

    _, advantages = jax.lax.scan(
        backward,
        (final_values, init_win_delta, init_win_cont),
        (rewards, values, endings, live),
        reverse=True,
    )
    return advantages, jnp.where(live, advantages + values, zero_val)


def _ttd_zero_padded(
    rewards: Array,
    values: Array,
    endings: Array,
    final_values: Array,
    *,
    gamma: float,
    weights: Array,
) -> tuple[Array, Array]:
    """Horizon scan for pre-masked ``boundary_mode='zero'`` matching upstream TTD."""
    dtype = values.dtype
    steps = rewards.shape[0]
    horizon_m = int(weights.shape[0])
    gamma_arr = jnp.asarray(gamma, dtype=dtype)
    zero_val = jnp.asarray(0.0, dtype=dtype)

    all_values = jnp.concatenate([values, final_values[None]], axis=0)
    t_idx = jnp.arange(steps, dtype=jnp.int32)

    def horizon_step(
        carry: tuple[Array, Array, Array], j_and_w: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array, Array], None]:
        """Accumulate the ``(j + 1)``-step zero-padded return into ``g_lambda``."""
        g_lambda, r_cum, cont_prod = carry
        j, w_j = j_and_w
        idx_r = t_idx + j
        in_r = (idx_r < steps)[:, None, None]
        safe_r = jnp.minimum(idx_r, steps - 1)
        r_j = jnp.where(in_r, rewards[safe_r], zero_val)
        r_cum = r_cum + (gamma_arr**j) * cont_prod * r_j

        end_j = jnp.where(in_r, endings[safe_r], True)
        cont_prod = cont_prod * (~end_j).astype(dtype)

        k = j + jnp.int32(1)
        idx_v = t_idx + k
        in_v = (idx_v <= steps)[:, None, None]
        v_k = jnp.where(in_v, all_values[jnp.minimum(idx_v, steps)], zero_val)
        g_k = r_cum + (gamma_arr**k) * cont_prod * v_k
        g_lambda = g_lambda + w_j * g_k
        return (g_lambda, r_cum, cont_prod), None

    init_carry = (
        jnp.zeros_like(values),
        jnp.zeros_like(values),
        jnp.ones_like(values),
    )
    (targets, _, _), _ = jax.lax.scan(
        horizon_step,
        init_carry,
        (jnp.arange(horizon_m, dtype=jnp.int32), weights),
        unroll=min(horizon_m, 16),
    )
    advantages = targets - values
    return advantages, targets


def compute_truncated_td_lambda_returns(
    rewards: Array,
    values: Array,
    ended: Array,
    final_values: Array,
    *,
    valid: Array | None = None,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    horizon_m: int = 31,
    reverse_geometric_distr: bool = False,
    boundary_mode: BoundaryMode = "bootstrap_last",
) -> tuple[Array, Array]:
    """Compute BM-POAM truncated ``TTD(lambda, m)`` advantages and value targets.

    Parameters
    ----------
    rewards : Array
        Floating ``(T, B, M)`` per-step rewards.
    values : Array
        Floating ``(T, B, M)`` critic predictions at steps ``0..T-1``.
    ended : Array
        Boolean ``(T, B)`` or ``(T, B, M)`` true episode-termination flags after
        each transition. Stops reward and value propagation across episode ends.
    final_values : Array
        Floating ``(B, M)`` critic predictions at the step-``T`` successor.
    valid : Array or None, default=None
        Optional boolean ``(T, B)`` or ``(T, B, M)`` real-transition mask,
        supported only with ``boundary_mode="bootstrap_last"``. ``None`` treats
        every entry as valid. In ``"bootstrap_last"`` mode, ``False`` rows are
        skipped and their ``ended`` flag is ignored while the carried successor
        and valid TD-error window pass through unchanged, matching
        ``marl_battlegrounds.baselines.ppo.calculate_gae`` when
        ``horizon_m >= T``. With ``boundary_mode="zero"``, callers must
        pre-mask inputs and pass ``valid=None``.
    gamma : float, default=0.99
        Reward discount factor in ``[0, 1]``.
    gae_lambda : float, default=0.95
        Truncated-lambda mixing weight in ``[0, 1]``.
    horizon_m : int, default=31
        Static positive integer truncation horizon ``m >= 1``.
    reverse_geometric_distr : bool, default=False
        When ``True``, reverse the truncated geometric weight vector.
    boundary_mode : {"bootstrap_last", "zero"}, default="bootstrap_last"
        ``"bootstrap_last"`` clamps continuing chunks at ``final_values``;
        ``"zero"`` zero-pads future rewards and values past step ``T`` to match
        upstream pre-masked full-episode ``td_lambda_truncated``.

    Returns
    -------
    tuple[Array, Array]
        ``(advantages, targets)``, both of shape ``(T, B, M)`` and dtype
        matching ``values``. Invalid rows in ``"bootstrap_last"`` mode are
        strictly zero.

    Raises
    ------
    ValueError
        If shapes or scalar hyperparameters are invalid, or if ``valid`` is
        passed with ``boundary_mode="zero"``.

    Notes
    -----
    Pure JAX; supports ``jit`` and preserves input dtype (``float32`` or
    ``float64``). Inputs are unchanged and no host transfer or random draw occurs.
    """
    if values.ndim != 3:
        raise ValueError(f"values must have shape (T, B, M), got {values.shape}")
    if rewards.shape != values.shape:
        raise ValueError(
            f"rewards shape {rewards.shape} must match values shape {values.shape}"
        )
    if final_values.shape != values.shape[1:]:
        raise ValueError(
            f"final_values shape {final_values.shape} "
            f"must match (B, M)={values.shape[1:]}"
        )
    if not math.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must lie in [0, 1], got {gamma!r}")
    if boundary_mode not in ("bootstrap_last", "zero"):
        raise ValueError(
            f"boundary_mode must be 'bootstrap_last' or 'zero', got {boundary_mode!r}"
        )
    if boundary_mode == "zero" and valid is not None:
        raise ValueError(
            "valid is not supported with boundary_mode='zero'; pre-mask inputs "
            "before calling or use boundary_mode='bootstrap_last'."
        )

    with jax.named_scope("bm_poam"):
        dtype = values.dtype
        weights = truncated_td_lambda_weights(
            horizon_m,
            gae_lambda,
            reverse_geometric_distr=reverse_geometric_distr,
            dtype=dtype,
        )
        endings = _expand_mask(ended, values.shape)
        r = rewards.astype(dtype)
        v_final = final_values.astype(dtype)
        if boundary_mode == "bootstrap_last":
            live = (
                jnp.ones(values.shape, dtype=jnp.bool_)
                if valid is None
                else _expand_mask(valid, values.shape)
            )
            return _ttd_bootstrap_last(
                r, values, endings, v_final, live, gamma=gamma, weights=weights
            )
        return _ttd_zero_padded(
            r, values, endings, v_final, gamma=gamma, weights=weights
        )


def compute_shapley_efficiency_targets(
    team_rewards: Array,
    values: Array,
    ended: Array,
    final_values: Array,
    value_mask: Array,
    final_mask: Array,
    *,
    valid: Array | None = None,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    horizon_m: int = 31,
    reverse_geometric_distr: bool = False,
    boundary_mode: BoundaryMode = "bootstrap_last",
) -> Array:
    """Compute SM-POAM team-sum Efficiency value targets over unshaped team rewards.

    Matches upstream ``POAMShapleyLearner.shapley_target_truncated`` (lines
    646-648): sums masked per-agent values across the agent axis into shape
    ``(T, B, 1)`` and computes truncated ``TTD(lambda, m)`` targets against the
    unshaped team reward ``team_rewards``.

    Parameters
    ----------
    team_rewards : Array
        Floating ``(T, B, 1)`` or ``(T, B)`` unshaped global team rewards.
    values : Array
        Floating ``(T, B, M)`` per-agent critic values at steps ``0..T-1``.
    ended : Array
        Boolean ``(T, B)`` or ``(T, B, 1)`` episode-termination flags.
    final_values : Array
        Floating ``(B, M)`` per-agent critic values at step ``T``.
    value_mask : Array
        Boolean or floating ``(T, B, M)`` mask selecting agents included in the
        team value sum at steps ``0..T-1``.
    final_mask : Array
        Boolean or floating ``(B, M)`` mask selecting agents included in the
        team value sum at step ``T``.
    valid : Array or None, default=None
        Optional boolean ``(T, B)`` or ``(T, B, 1)`` real-transition mask
        (supported only with ``boundary_mode="bootstrap_last"``; pre-mask inputs
        and pass ``valid=None`` with ``boundary_mode="zero"``).
    gamma : float, default=0.99
        Reward discount factor in ``[0, 1]``.
    gae_lambda : float, default=0.95
        Truncated-lambda mixing weight in ``[0, 1]``.
    horizon_m : int, default=31
        Static positive integer truncation horizon ``m >= 1``.
    reverse_geometric_distr : bool, default=False
        When ``True``, reverse the truncated geometric weight vector.
    boundary_mode : {"bootstrap_last", "zero"}, default="bootstrap_last"
        Chunk-boundary behavior passed to ``compute_truncated_td_lambda_returns``.

    Returns
    -------
    Array
        Team-sum Efficiency targets of shape ``(T, B, 1)`` and dtype matching
        ``values``.

    Raises
    ------
    ValueError
        If input ranks or shapes are incompatible, or ``valid`` is passed with
        ``boundary_mode="zero"``.

    Notes
    -----
    Pure JAX; inputs are unchanged.
    """
    if values.ndim != 3:
        raise ValueError(f"values must have shape (T, B, M), got {values.shape}")
    if final_values.shape != values.shape[1:]:
        raise ValueError(
            f"final_values shape {final_values.shape} "
            f"must match (B, M)={values.shape[1:]}"
        )
    if team_rewards.ndim == 2:
        team_rewards = team_rewards[..., None]
    if team_rewards.shape != (*values.shape[:2], 1):
        raise ValueError(
            f"team_rewards shape {team_rewards.shape} must match "
            f"({values.shape[0]}, {values.shape[1]}, 1)"
        )
    with jax.named_scope("bm_poam"):
        dtype = values.dtype
        sum_values = jnp.sum(values * value_mask.astype(dtype), axis=-1, keepdims=True)
        sum_final = jnp.sum(
            final_values.astype(dtype) * final_mask.astype(dtype),
            axis=-1,
            keepdims=True,
        )
        _, targets = compute_truncated_td_lambda_returns(
            team_rewards.astype(dtype),
            sum_values,
            ended,
            sum_final,
            valid=valid,
            gamma=gamma,
            gae_lambda=gae_lambda,
            horizon_m=horizon_m,
            reverse_geometric_distr=reverse_geometric_distr,
            boundary_mode=boundary_mode,
        )
        return targets


def _huber_loss(error: Array, delta: float) -> Array:
    """Compute symmetric Huber loss elementwise for threshold ``delta``."""
    dtype = error.dtype
    d = jnp.asarray(delta, dtype=dtype)
    abs_e = jnp.abs(error)
    small = (abs_e <= d).astype(dtype)
    return small * (error**2) / jnp.asarray(2.0, dtype=dtype) + (
        jnp.asarray(1.0, dtype=dtype) - small
    ) * d * (abs_e - d / jnp.asarray(2.0, dtype=dtype))


def shapley_efficiency_value_loss(
    curr_values: Array,
    old_values: Array,
    shapley_targets: Array,
    mask: Array,
    *,
    clip_epsilon: float | Array,
    clip_value_loss: bool = True,
    huber_delta: float | None = None,
) -> Array:
    """Compute SM-POAM's unweighted Efficiency value loss over summed critic values.

    Matches upstream ``POAMShapleyLearner.critic_update`` (lines 515-547): sums
    ``curr_values`` and ``old_values`` across the agent axis ``-1``, optionally
    applies value clipping and symmetric Huber loss, broadcasts the ``(..., 1)``
    error against ``mask`` ``(..., M)``, and normalizes by ``max(sum(mask), 1)``.
    Callers multiply by ``shapley_loss_coef`` before adding to the critic loss.

    Parameters
    ----------
    curr_values : Array
        Floating ``(..., M)`` current critic predictions.
    old_values : Array
        Floating ``(..., M)`` rollout-time critic predictions used for clipping.
    shapley_targets : Array
        Floating ``(..., 1)`` team-sum Efficiency value targets.
    mask : Array
        Boolean or floating ``(..., M)`` critic mask.
    clip_epsilon : float or Array
        Nonnegative PPO value-clipping radius ``eps_clip``, in the units of
        ``curr_values``. A scalar array, such as a radius scaled by running value
        statistics, is used unchecked.
    clip_value_loss : bool, default=True
        When ``True``, take the elementwise maximum of unclipped and clipped
        losses.
    huber_delta : float or None, default=None
        Positive symmetric Huber threshold, or ``None`` for half-squared error
        ``0.5 * error**2``.

    Returns
    -------
    Array
        Scalar loss in ``curr_values.dtype`` (``0.0`` when ``mask`` is empty).

    Raises
    ------
    ValueError
        If input shapes do not match, a Python ``clip_epsilon`` is a bool, negative
        or non-finite, or ``huber_delta`` is non-positive.

    Notes
    -----
    Pure JAX; inputs are unchanged.
    """
    if curr_values.shape != old_values.shape:
        raise ValueError(
            f"curr_values shape {curr_values.shape} "
            f"must match old_values {old_values.shape}"
        )
    if shapley_targets.shape != (*curr_values.shape[:-1], 1):
        raise ValueError(
            f"shapley_targets shape {shapley_targets.shape} must match "
            f"{(*curr_values.shape[:-1], 1)}"
        )
    if mask.shape != curr_values.shape:
        raise ValueError(
            f"mask shape {mask.shape} must match curr_values shape {curr_values.shape}"
        )
    if isinstance(clip_epsilon, (int, float)) and (
        isinstance(clip_epsilon, bool)
        or not math.isfinite(clip_epsilon)
        or clip_epsilon < 0.0
    ):
        raise ValueError(f"clip_epsilon must be finite and >= 0, got {clip_epsilon!r}")
    if huber_delta is not None and (
        not math.isfinite(huber_delta) or huber_delta <= 0.0
    ):
        raise ValueError(
            f"huber_delta must be None or positive finite, got {huber_delta!r}"
        )

    with jax.named_scope("bm_poam"):
        dtype = curr_values.dtype
        eps = jnp.asarray(clip_epsilon, dtype=dtype)
        curr_sum = jnp.sum(curr_values, axis=-1, keepdims=True)
        old_sum = jnp.sum(old_values.astype(dtype), axis=-1, keepdims=True)
        clipped_sum = old_sum + jnp.clip(curr_sum - old_sum, -eps, eps)

        err = shapley_targets.astype(dtype) - curr_sum
        clipped_err = shapley_targets.astype(dtype) - clipped_sum
        if huber_delta is not None:
            loss = _huber_loss(err, huber_delta)
            clipped_loss = _huber_loss(clipped_err, huber_delta)
        else:
            half = jnp.asarray(0.5, dtype=dtype)
            loss = (err**2) * half
            clipped_loss = (clipped_err**2) * half
        if clip_value_loss:
            loss = jnp.maximum(loss, clipped_loss)

        m = mask.astype(dtype)
        denom = jnp.maximum(jnp.sum(m), jnp.asarray(1.0, dtype=dtype))
        return jnp.sum(loss * m) / denom
