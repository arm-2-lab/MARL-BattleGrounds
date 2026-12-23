# Adapted from carolinewang01/naht for MARL-BGs, under the
# following MIT terms.
# See docs/method_sources.md in the source repository for source identities
# and deliberate changes.
#
# MIT License
#
# Copyright (c) 2024 Caroline Wang
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Environment-free POAM encoder-decoder core in pure JAX/Flax.

Implements the teammate-modeling encoder, observation/action decoder, gradient
stop boundary, and self-supervised encoder-decoder loss of POAM (Policy
Optimization with Agent Modeling, Wang et al., NeurIPS 2024), ported from
``carolinewang01/naht`` at commit ``75994420`` (MIT License).

This module has no imports from ``marl_battlegrounds.core`` and works across
any multi-agent environment (discrete single-head or factored multi-head
actions). Deliberate departures from the upstream PyTorch implementation are
explicitly configurable:

- ``obs_loss_weight`` scales the observation reconstruction loss relative to
  the action prediction loss (``1.0`` reproduces upstream sum-over-features MSE
  verbatim; suites with wide observation targets such as 1,480-d TDM can scale
  it proportionally).
- ``strict_upstream_act_mask`` toggles between reproducing upstream
  ``poam_learner.py`` line 293 verbatim (``True``, masking action loss by
  target agent trainability) and clean NAHT teammate masking (``False``,
  passing explicit ``obs_mask`` and ``act_mask`` over trainable modeler ``i``
  and alive target ``j``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
import optax  # pyright: ignore[reportMissingTypeStubs]
from flax import linen as nn  # pyright: ignore[reportMissingTypeStubs]
from jax import Array
from jax.typing import DTypeLike

from marl_battlegrounds.baselines.agent_models.config import (
    POAMConfig,
    validate_poam_config,
)
from marl_battlegrounds.baselines.agent_models.interface import (
    MARL_BGS_SIZES,
    AgentModelBase,
    GameSizes,
    JoinedSizes,
    ModelParams,
    ModelRows,
    clipped_adam,
)

type Tree = Any


def _check_positive_int(value: int, name: str, *, minimum: int = 1) -> None:
    """Validate that an integer setting is a plain Python int >= minimum."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def off_diagonal_indices(num_agents: int) -> Array:
    """Build the ``(M, M - 1)`` table of other-agent indices in ascending order.

    Parameters
    ----------
    num_agents : int
        Number of agents ``M >= 2`` on the team.

    Returns
    -------
    Array
        Int32 ``(M, M - 1)`` where row ``i`` holds ``[0, ..., i-1, i+1, ..., M-1]``.

    Raises
    ------
    ValueError
        ``num_agents < 2``.
    """
    _check_positive_int(num_agents, "num_agents", minimum=2)
    rows = [
        [other for other in range(num_agents) if other != agent]
        for agent in range(num_agents)
    ]
    return jnp.asarray(rows, dtype=jnp.int32)


def detach_poam_embeddings(embeddings: Array) -> Array:
    """Stop policy and value gradients from flowing back into the POAM encoder.

    Parameters
    ----------
    embeddings : Array
        Encoder embeddings of any floating-point shape ``(..., embed_dim)``.

    Returns
    -------
    Array
        The same values wrapped in ``jax.lax.stop_gradient``, matching
        ``embeddings.detach()`` in upstream ``RNNPOAMAgent.forward`` and
        ``POAMCritic.forward``.
    """
    return jax.lax.stop_gradient(embeddings)


def build_encoder_inputs(
    obs: Array,
    actions_onehot: Array,
    episode_start: Array | None = None,
    *,
    time_major: bool = False,
) -> Array:
    """Build POAM encoder inputs ``concat([obs_t, last_act_t])`` per agent.

    Parameters
    ----------
    obs : Array
        Own observations shaped ``(B, T, M, obs_dim)`` when ``time_major=False``
        or ``(T, B, M, obs_dim)`` when ``time_major=True``.
    actions_onehot : Array
        Own one-hot actions matching ``obs`` on its leading three axes, shaped
        ``(..., act_dim)``. Only each agent's own previous action enters its
        input; no teammate action is read.
    episode_start : Array or None, default=None
        Optional boolean reset flags shaped ``(B, T)`` or ``(B, T, M)`` (or
        ``(T, B)`` / ``(T, B, M)`` when ``time_major=True``). Where True, the
        previous action is zeroed so actions never leak across episode
        boundaries.
    time_major : bool, default=False
        Whether axis 0 (True) or axis 1 (False) is time ``T``.

    Returns
    -------
    Array
        Concatenated ``[obs_t, prev_action_t]`` with last axis
        ``obs_dim + act_dim`` and the same leading axes as ``obs``.

    Raises
    ------
    ValueError
        Input rank is not 4 or leading axes disagree.
    """
    if obs.ndim != 4 or actions_onehot.ndim != 4:
        raise ValueError("obs and actions_onehot must have rank 4")
    if obs.shape[:3] != actions_onehot.shape[:3]:
        raise ValueError(
            f"obs leading shape {obs.shape[:3]} "
            f"!= actions_onehot {actions_onehot.shape[:3]}"
        )
    time_axis = 0 if time_major else 1
    zero_first = jnp.zeros_like(
        jax.lax.slice_in_dim(actions_onehot, 0, 1, axis=time_axis)
    )
    prev_rest = jax.lax.slice_in_dim(
        actions_onehot, 0, actions_onehot.shape[time_axis] - 1, axis=time_axis
    )
    last_act = jnp.concatenate((zero_first, prev_rest), axis=time_axis)
    if episode_start is not None:
        reset_mask = jnp.asarray(episode_start, dtype=jnp.bool_)
        while reset_mask.ndim < last_act.ndim:
            reset_mask = reset_mask[..., None]
        last_act = jnp.where(reset_mask, jnp.zeros_like(last_act), last_act)
    return jnp.concatenate((obs, last_act), axis=-1)


def build_decoder_inputs(embeddings: Array) -> Array:
    """Tile embeddings over teammates ``j != i`` and append one-hot slot ID ``j``.

    Parameters
    ----------
    embeddings : Array
        Encoder embeddings shaped ``(..., M, embed_dim)`` with ``M >= 2``.

    Returns
    -------
    Array
        Decoder inputs shaped ``(..., M, M - 1, embed_dim + M)``, matching
        upstream ``build_decoder_inputs`` in ``encoder_decoder.py``.

    Notes
    -----
    The appended one-hot teammate ID is strictly training-only inside the
    decoder and never enters execution policies.
    """
    num_agents = embeddings.shape[-2]
    other = off_diagonal_indices(num_agents)  # (M, M - 1)
    repeated = jnp.broadcast_to(
        embeddings[..., :, None, :],
        (*embeddings.shape[:-1], num_agents - 1, embeddings.shape[-1]),
    )
    eye = jnp.eye(num_agents, dtype=embeddings.dtype)
    other_ids = eye[other]  # (M, M - 1, M)
    other_ids = jnp.broadcast_to(
        other_ids, (*embeddings.shape[:-2], num_agents, num_agents - 1, num_agents)
    )
    return jnp.concatenate((repeated, other_ids), axis=-1)


def build_decoder_targets(
    obs: Array,
    actions: Array,
    mask: Array | None = None,
) -> tuple[Array, Array, Array | None]:
    """Gather other agents' ``j != i`` observations, actions, and optional mask.

    Parameters
    ----------
    obs : Array
        Per-agent target observations shaped ``(..., M, obs_target_dim)``.
    actions : Array
        Per-agent target actions shaped ``(..., M)`` (scalar discrete index),
        ``(..., M, act_dim)`` (one-hot), or ``(..., M, num_heads)`` (factored
        integer action heads).
    mask : Array or None, default=None
        Optional per-agent validity/trainability mask shaped ``(..., M)`` or
        ``(..., M, 1)``.

    Returns
    -------
    tuple[Array, Array, Array or None]
        ``(obs_targets, act_targets, mask_targets)`` where:
        - ``obs_targets`` has shape ``(..., M, M - 1, obs_target_dim)``,
        - ``act_targets`` has shape ``(..., M, M - 1, *act_tail)``,
        - ``mask_targets`` is None or shaped ``(..., M, M - 1, 1)``.
    """
    num_agents = obs.shape[-2]
    other = off_diagonal_indices(num_agents)  # (M, M - 1)
    obs_targ = jnp.take(obs, other, axis=-2)
    act_agent_axis = obs.ndim - 2
    act_targ = jnp.take(actions, other, axis=act_agent_axis)
    mask_targ: Array | None = None
    if mask is not None:
        m = mask[..., 0] if mask.ndim == obs.ndim and mask.shape[-1] == 1 else mask
        mask_targ = jnp.take(m, other, axis=-1)[..., None]
    return obs_targ, act_targ, mask_targ


class POAMEncoder(nn.Module):
    """POAM recurrent encoder returning post-MLP hidden carry and embeddings.

    Parameters
    ----------
    ed_hidden_dim : int, default=64
        Width of the GRU state and post-GRU hidden layers.
    embed_dim : int, default=64
        Width of the output embedding vector.
    n_ed_hidden_layers : int, default=1
        Number of post-GRU ``Linear + ReLU`` layers.
    use_orthogonal_init : bool, default=True
        Use orthogonal initialization (gain 1.0) on GRU kernels when True, or
        Glorot uniform when False.
    encoder_gain : float, default=0.01
        Orthogonal gain for the post-GRU and embedding linear layers.
    dtype : DTypeLike, default=jnp.float32
        Computation dtype (set to ``jnp.float64`` for parity verification).
    param_dtype : DTypeLike, default=jnp.float32
        Parameter storage dtype.

    Notes
    -----
    Matches ``carolinewang01/naht`` ``Encoder`` (``encoder_decoder.py:8-51``)
    verbatim, including PyTorch's two-bias GRU gate equations ``[r, z, n]`` and
    feeding the post-``fc_list`` ReLU activation ``h_out`` forward as the next
    timestep's recurrent carry.
    """

    ed_hidden_dim: int = 64
    embed_dim: int = 64
    n_ed_hidden_layers: int = 1
    use_orthogonal_init: bool = True
    encoder_gain: float = 0.01
    dtype: DTypeLike = jnp.float32
    param_dtype: DTypeLike = jnp.float32

    def setup(self) -> None:
        """Create post-GRU hidden layers and the final embedding projection."""
        lin_init = nn.initializers.orthogonal(scale=self.encoder_gain)
        self.fc_layers = [
            nn.Dense(
                self.ed_hidden_dim,
                kernel_init=lin_init,
                bias_init=nn.initializers.zeros,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name=f"fc_{i}",
            )
            for i in range(self.n_ed_hidden_layers)
        ]
        self.embedding = nn.Dense(
            self.embed_dim,
            kernel_init=lin_init,
            bias_init=nn.initializers.zeros,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            name="embedding",
        )

    @nn.compact
    def _gru_params(self, input_dim: int) -> tuple[Array, Array, Array, Array]:
        """Return PyTorch-layout GRU weights and biases ``[r, z, n]``."""
        rnn_init = (
            nn.initializers.orthogonal(scale=1.0)
            if self.use_orthogonal_init
            else nn.initializers.glorot_uniform()
        )
        width = 3 * self.ed_hidden_dim
        w_ih = self.param(
            "gru_weight_ih", rnn_init, (input_dim, width), self.param_dtype
        )
        w_hh = self.param(
            "gru_weight_hh", rnn_init, (self.ed_hidden_dim, width), self.param_dtype
        )
        b_ih = self.param(
            "gru_bias_ih", nn.initializers.zeros, (width,), self.param_dtype
        )
        b_hh = self.param(
            "gru_bias_hh", nn.initializers.zeros, (width,), self.param_dtype
        )
        return (
            jnp.asarray(w_ih, self.dtype),
            jnp.asarray(w_hh, self.dtype),
            jnp.asarray(b_ih, self.dtype),
            jnp.asarray(b_hh, self.dtype),
        )

    def _step_from_inward(
        self,
        inward: Array,
        hidden: Array,
        w_hh: Array,
        b_hh: Array,
    ) -> tuple[Array, Array]:
        """Run one GRU + post-GRU MLP step from precomputed ``x @ w_ih + b_ih``."""
        outward = jnp.asarray(hidden, self.dtype) @ w_hh + b_hh
        r_in, z_in, n_in = jnp.split(inward, 3, axis=-1)
        r_out, z_out, n_out = jnp.split(outward, 3, axis=-1)
        reset_gate = jax.nn.sigmoid(r_in + r_out)
        update_gate = jax.nn.sigmoid(z_in + z_out)
        new_gate = jnp.tanh(n_in + reset_gate * n_out)
        h_out = (1.0 - update_gate) * new_gate + update_gate * jnp.asarray(
            hidden, self.dtype
        )
        for layer in self.fc_layers:
            h_out = nn.relu(layer(h_out))
        emb = self.embedding(h_out)
        return emb, h_out

    def __call__(self, x: Array, hidden: Array) -> tuple[Array, Array]:
        """Advance the encoder by one timestep.

        Parameters
        ----------
        x : Array
            Single-step encoder inputs ``(..., input_dim)``.
        hidden : Array
            Previous carry ``(..., ed_hidden_dim)``.

        Returns
        -------
        tuple[Array, Array]
            ``(embedding, h_out)`` shaped ``(..., embed_dim)`` and
            ``(..., ed_hidden_dim)``, where ``h_out`` is the post-ReLU carry.
        """
        x_cast = jnp.asarray(x, self.dtype)
        w_ih, w_hh, b_ih, b_hh = self._gru_params(x_cast.shape[-1])
        inward = x_cast @ w_ih + b_ih
        return self._step_from_inward(inward, hidden, w_hh, b_hh)

    def forward_all(
        self,
        x: Array,
        initial_hidden: Array | None = None,
        resets: Array | None = None,
        valid: Array | None = None,
        *,
        time_major: bool = False,
    ) -> tuple[Array, Array]:
        """Run the encoder over a full sequence with a hoisted input GEMM.

        Parameters
        ----------
        x : Array
            Sequence inputs shaped ``(B, T, M, input_dim)`` when
            ``time_major=False`` or ``(T, B, M, input_dim)`` when
            ``time_major=True``.
        initial_hidden : Array or None, default=None
            Optional initial carry shaped ``(B, M, ed_hidden_dim)``. Defaults
            to zeros.
        resets : Array or None, default=None
            Optional boolean episode-start mask shaped ``(B, T)`` or
            ``(B, T, M)`` (or time-major). Where True, carry resets to zero
            before computing that step.
        valid : Array or None, default=None
            Optional boolean valid-step mask matching ``resets``. Invalid
            steps preserve the previous carry and emit zero embeddings.
        time_major : bool, default=False
            Whether axis 0 (True) or axis 1 (False) is time ``T``.

        Returns
        -------
        tuple[Array, Array]
            ``(embeddings, final_hidden)`` where ``embeddings`` matches ``x``
            on its leading three axes with trailing ``embed_dim``, and
            ``final_hidden`` has shape ``(B, M, ed_hidden_dim)``.
        """
        x_tm = jnp.asarray(x if time_major else jnp.swapaxes(x, 0, 1), self.dtype)
        t_len = x_tm.shape[0]
        middle = x_tm.shape[1:-1]
        input_dim = x_tm.shape[-1]
        h0 = (
            jnp.zeros((*middle, self.ed_hidden_dim), dtype=self.dtype)
            if initial_hidden is None
            else jnp.asarray(initial_hidden, self.dtype)
        )

        def _norm_mask(mask: Array | None, default_val: bool) -> Array:
            if mask is None:
                return jnp.full((t_len, *middle), default_val, jnp.bool_)
            m = jnp.asarray(mask, jnp.bool_)
            if not time_major:
                m = jnp.swapaxes(m, 0, 1)
            while m.ndim < 1 + len(middle):
                m = m[..., None]
            return jnp.broadcast_to(m, (t_len, *middle))

        resets_tm = _norm_mask(resets, False)
        valid_tm = _norm_mask(valid, True)

        w_ih, w_hh, b_ih, b_hh = self._gru_params(input_dim)
        # Hoist the wide input projection out of lax.scan across all T steps.
        inward_all = x_tm @ w_ih + b_ih

        def scan_step(
            carry: Array, row: tuple[Array, Array, Array]
        ) -> tuple[Array, Array]:
            inward_t, reset_t, valid_t = row
            reset_flag = (reset_t & valid_t)[..., None]
            h_in = jnp.where(reset_flag, jnp.zeros_like(carry), carry)
            emb_t, h_new = self._step_from_inward(inward_t, h_in, w_hh, b_hh)
            v_flag = valid_t[..., None]
            h_next = jnp.where(v_flag, h_new, carry)
            emb_out = jnp.where(v_flag, emb_t, jnp.zeros_like(emb_t))
            return h_next, emb_out

        final_h, embs_tm = jax.lax.scan(
            scan_step, h0, (inward_all, resets_tm, valid_tm)
        )
        embs = embs_tm if time_major else jnp.swapaxes(embs_tm, 0, 1)
        return embs, final_h


class POAMDecoder(nn.Module):
    """POAM dual-branch decoder predicting teammate observations and actions.

    Parameters
    ----------
    obs_target_dim : int
        Dimensionality of each teammate's target observation vector.
    act_head_dims : tuple[int, ...]
        Action head sizes. Single-head discrete environments use ``(act_dim,)``;
        factored action spaces (such as MARL-BGs TDM) use ``(9, 11, 2)``.
    ed_hidden_dim : int, default=64
        Hidden width of both decoder branches.
    n_ed_hidden_layers : int, default=1
        Number of hidden layers after the input layer in each branch.
    ed_bce_loss : bool, default=False
        Apply sigmoid to observation predictions when True.
    decoder_gain : float, default=0.01
        Orthogonal initialization gain for every linear layer.
    dtype : DTypeLike, default=jnp.float32
        Computation dtype.
    param_dtype : DTypeLike, default=jnp.float32
        Parameter storage dtype.
    """

    obs_target_dim: int
    act_head_dims: tuple[int, ...]
    ed_hidden_dim: int = 64
    n_ed_hidden_layers: int = 1
    ed_bce_loss: bool = False
    decoder_gain: float = 0.01
    dtype: DTypeLike = jnp.float32
    param_dtype: DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, decoder_inputs: Array) -> tuple[Array, Array]:
        """Predict teammate observations and action logits.

        Parameters
        ----------
        decoder_inputs : Array
            Concatenated ``[e_{t,i}, onehot(j)]`` shaped ``(..., embed_dim + M)``.

        Returns
        -------
        tuple[Array, Array]
            ``(decoded_obs, decoded_act_logits)`` with trailing dimensions
            ``obs_target_dim`` and ``sum(act_head_dims)``.
        """
        x = jnp.asarray(decoder_inputs, self.dtype)
        init = nn.initializers.orthogonal(scale=self.decoder_gain)

        def _dense(features: int, name: str) -> nn.Dense:
            return nn.Dense(
                features,
                kernel_init=init,
                bias_init=nn.initializers.zeros,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name=name,
            )

        h1 = nn.relu(_dense(self.ed_hidden_dim, "fc1")(x))
        for i in range(self.n_ed_hidden_layers):
            h1 = nn.relu(_dense(self.ed_hidden_dim, f"fc1_{i}")(h1))
        pred_obs = _dense(self.obs_target_dim, "out1")(h1)
        if self.ed_bce_loss:
            pred_obs = jax.nn.sigmoid(pred_obs)

        h2 = nn.relu(_dense(self.ed_hidden_dim, "fc2")(x))
        for i in range(self.n_ed_hidden_layers):
            h2 = nn.relu(_dense(self.ed_hidden_dim, f"fc2_{i}")(h2))
        pred_act_logits = _dense(sum(self.act_head_dims), "out2")(h2)
        return pred_obs, pred_act_logits


def poam_action_nll(
    act_logits: Array,
    act_targets: Array,
    act_head_dims: Sequence[int],
) -> Array:
    """Compute per-entry negative log-likelihood for single- or multi-head actions.

    Parameters
    ----------
    act_logits : Array
        Predicted logits shaped ``(..., sum(act_head_dims))``.
    act_targets : Array
        Target actions. For a single head ``(A,)``, accepts integer labels
        ``(...,)`` or one-hot vectors ``(..., A)``. For multiple heads
        ``(A_0, ..., A_{H-1})``, accepts integer labels shaped ``(..., H)``.
    act_head_dims : sequence[int]
        Sizes of each action head.

    Returns
    -------
    Array
        Negative log-likelihood summed across heads, shaped ``(..., 1)`` with
        the same floating dtype as ``act_logits``.
    """
    dims = tuple(act_head_dims)
    if len(dims) == 1:
        log_probs = jax.nn.log_softmax(act_logits, axis=-1)
        if act_targets.ndim == act_logits.ndim and act_targets.shape[-1] == dims[0]:
            labels = jnp.argmax(act_targets, axis=-1).astype(jnp.int32)
        else:
            labels = jnp.asarray(act_targets, dtype=jnp.int32)
        taken = jnp.take_along_axis(log_probs, labels[..., None], axis=-1)
        return -taken

    if act_targets.shape[-1] != len(dims):
        raise ValueError(
            f"multi-head act_targets trailing dim {act_targets.shape[-1]} "
            f"!= len(act_head_dims) {len(dims)}"
        )
    offset = 0
    total_nll = jnp.zeros((*act_logits.shape[:-1], 1), dtype=act_logits.dtype)
    for head_idx, width in enumerate(dims):
        head_logits = act_logits[..., offset : offset + width]
        head_labels = jnp.asarray(act_targets[..., head_idx], dtype=jnp.int32)
        head_log_probs = jax.nn.log_softmax(head_logits, axis=-1)
        taken = jnp.take_along_axis(head_log_probs, head_labels[..., None], axis=-1)
        total_nll = total_nll - taken
        offset += width
    return total_nll


def build_upstream_ed_masks(
    agent_mask: Array,
    *,
    ed_model_uncontrolled_only: bool = False,
    strict_upstream_act_mask: bool = True,
) -> tuple[Array, Array]:
    """Construct ``(obs_mask, act_mask)`` matching upstream ``poam_learner.py``.

    Parameters
    ----------
    agent_mask : Array
        Float or bool per-agent mask shaped ``(..., M)`` (``ed_mask`` in
        upstream ``poam_learner.py:111-117``).
    ed_model_uncontrolled_only : bool, default=False
        When True, both ``obs_mask`` and ``act_mask`` use ``mask_targ``
        (indexed by modeled teammate ``j != i``).
    strict_upstream_act_mask : bool, default=True
        When True and ``ed_model_uncontrolled_only=False``, reproduces line
        293 of ``poam_learner.py`` verbatim (``act_mask = mask_targ`` while
        ``obs_mask`` repeats modeling agent ``i``'s mask). When False, both
        masks repeat modeling agent ``i``'s mask.

    Returns
    -------
    tuple[Array, Array]
        ``(obs_mask, act_mask)``, each shaped ``(..., M, M - 1, 1)``.
    """
    num_agents = agent_mask.shape[-1]
    other = off_diagonal_indices(num_agents)
    mask_targ = jnp.take(agent_mask, other, axis=-1)[..., None]
    mask_self = jnp.broadcast_to(
        agent_mask[..., :, None, None],
        (*agent_mask.shape, num_agents - 1, 1),
    )
    if ed_model_uncontrolled_only:
        return mask_targ, mask_targ
    if strict_upstream_act_mask:
        return mask_self, mask_targ
    return mask_self, mask_self


def _obs_error_sum(
    decoded_obs: Array, obs_targets: Array, *, ed_bce_loss: bool
) -> Array:
    """Return per-pair observation loss summed across feature dimension."""
    if ed_bce_loss:
        eps = jnp.asarray(
            1e-12 if decoded_obs.dtype == jnp.float64 else 1e-7, decoded_obs.dtype
        )
        p = jnp.clip(decoded_obs, eps, 1.0 - eps)
        bce = -(obs_targets * jnp.log(p) + (1.0 - obs_targets) * jnp.log(1.0 - p))
        return jnp.sum(bce, axis=-1, keepdims=True)
    return jnp.sum(jnp.square(decoded_obs - obs_targets), axis=-1, keepdims=True)


def poam_ed_loss(
    encoder: POAMEncoder,
    decoder: POAMDecoder,
    encoder_params: Tree,
    decoder_params: Tree,
    encoder_inputs: Array,
    obs_targets: Array,
    act_targets: Array,
    *,
    obs_mask: Array,
    act_mask: Array,
    act_head_dims: Sequence[int],
    initial_hidden: Array | None = None,
    resets: Array | None = None,
    valid: Array | None = None,
    time_major: bool = False,
    obs_loss_weight: float = 1.0,
    ed_bce_loss: bool = False,
    chunk_steps: bool = False,
) -> tuple[Array, dict[str, Array]]:
    """Compute POAM's self-supervised encoder-decoder loss and diagnostics.

    Parameters
    ----------
    encoder, decoder : POAMEncoder, POAMDecoder
        Flax modules for encoding own trajectories and decoding teammates.
    encoder_params, decoder_params : Tree
        Flax parameter trees for ``encoder`` and ``decoder``.
    encoder_inputs : Array
        Own ``[obs_t, prev_action_t]`` shaped ``(B, T, M, input_dim)`` or
        ``(T, B, M, input_dim)`` when ``time_major=True``.
    obs_targets : Array
        Detached teammate target observations shaped ``(..., M, M - 1, obs_dim)``.
    act_targets : Array
        Detached teammate target actions shaped ``(..., M, M - 1, ...)``.
    obs_mask, act_mask : Array
        Float or bool masks shaped ``(..., M, M - 1, 1)`` selecting valid
        ``(modeler i, target j)`` pairs for the observation and action losses.
    act_head_dims : sequence[int]
        Action head sizes passed to ``poam_action_nll``.
    initial_hidden : Array or None, default=None
        Optional initial encoder carry ``(B, M, ed_hidden_dim)``.
    resets, valid : Array or None, default=None
        Optional episode-start and valid-step masks for ``encoder.forward_all``.
    time_major : bool, default=False
        Whether axis 0 (True) or axis 1 (False) is time ``T``.
    obs_loss_weight : float, default=1.0
        Weight applied to ``obs_loss`` in ``obs_loss_weight * obs_loss + act_loss``.
    ed_bce_loss : bool, default=False
        Whether observation loss uses binary cross-entropy (True) or MSE (False).
    chunk_steps : bool, default=False
        When True, scan the decoder and loss reduction one timestep at a time
        to avoid materializing ``(T, B, M, M - 1, obs_dim)`` activations in
        VRAM for wide observation targets (mathematically identical sums).

    Returns
    -------
    tuple[Array, dict[str, Array]]
        ``(total_loss, metrics)`` where ``total_loss`` is scalar
        ``obs_loss_weight * obs_loss + act_loss``, and ``metrics`` contains
        ``ed_loss``, ``ed_obs_loss``, ``ed_act_loss``, ``obs_denom``, and
        ``act_denom``. When a mask sums to zero, that term safely evaluates to
        ``0.0`` with zero gradient.
    """
    embeddings, _ = cast(
        tuple[Array, Array],
        encoder.apply(
            encoder_params,
            encoder_inputs,
            initial_hidden=initial_hidden,
            resets=resets,
            valid=valid,
            time_major=time_major,
            method=POAMEncoder.forward_all,
        ),
    )
    dtype = embeddings.dtype
    obs_m = jnp.asarray(obs_mask, dtype=dtype)
    act_m = jnp.asarray(act_mask, dtype=dtype)
    obs_t = jax.lax.stop_gradient(jnp.asarray(obs_targets, dtype=dtype))
    act_t = jax.lax.stop_gradient(act_targets)

    if chunk_steps:
        embs_tm = embeddings if time_major else jnp.swapaxes(embeddings, 0, 1)
        obs_t_tm = obs_t if time_major else jnp.swapaxes(obs_t, 0, 1)
        act_t_tm = act_t if time_major else jnp.swapaxes(act_t, 0, 1)
        obs_m_tm = obs_m if time_major else jnp.swapaxes(obs_m, 0, 1)
        act_m_tm = act_m if time_major else jnp.swapaxes(act_m, 0, 1)

        def step_accum(
            carry: tuple[Array, Array, Array, Array],
            row: tuple[Array, Array, Array, Array, Array],
        ) -> tuple[tuple[Array, Array, Array, Array], None]:
            obs_num, act_num, obs_den, act_den = carry
            emb_s, ot_s, at_s, om_s, am_s = row
            dec_in_s = build_decoder_inputs(emb_s)
            pred_obs_s, pred_act_s = cast(
                tuple[Array, Array], decoder.apply(decoder_params, dec_in_s)
            )
            obs_err_s = _obs_error_sum(pred_obs_s, ot_s, ed_bce_loss=ed_bce_loss)
            act_nll_s = poam_action_nll(pred_act_s, at_s, act_head_dims)
            return (
                obs_num + jnp.sum(obs_err_s * om_s),
                act_num + jnp.sum(act_nll_s * am_s),
                obs_den + jnp.sum(om_s),
                act_den + jnp.sum(am_s),
            ), None

        zero = jnp.asarray(0.0, dtype=dtype)
        (obs_num, act_num, obs_den, act_den), _ = jax.lax.scan(
            step_accum,
            (zero, zero, zero, zero),
            (embs_tm, obs_t_tm, act_t_tm, obs_m_tm, act_m_tm),
        )
    else:
        dec_in = build_decoder_inputs(embeddings)
        pred_obs, pred_act = cast(
            tuple[Array, Array], decoder.apply(decoder_params, dec_in)
        )
        obs_err = _obs_error_sum(pred_obs, obs_t, ed_bce_loss=ed_bce_loss)
        act_nll = poam_action_nll(pred_act, act_t, act_head_dims)
        obs_num = jnp.sum(obs_err * obs_m)
        act_num = jnp.sum(act_nll * act_m)
        obs_den = jnp.sum(obs_m)
        act_den = jnp.sum(act_m)

    obs_loss = jnp.where(obs_den > 0.0, obs_num / jnp.maximum(obs_den, 1.0), 0.0)
    act_loss = jnp.where(act_den > 0.0, act_num / jnp.maximum(act_den, 1.0), 0.0)
    total_loss = jnp.asarray(obs_loss_weight, dtype=dtype) * obs_loss + act_loss
    return total_loss, {
        "ed_loss": total_loss,
        "ed_obs_loss": obs_loss,
        "ed_act_loss": act_loss,
        "obs_denom": obs_den,
        "act_denom": act_den,
    }


def make_poam_ed_optimizer(config: POAMConfig) -> optax.GradientTransformation:
    """Build the production POAM encoder-decoder clipped Adam optimizer.

    Parameters
    ----------
    config : POAMConfig
        Validated POAM configuration supplying ``ed_grad_norm_clip``,
        ``ed_lr``, and ``adam_eps``.

    Returns
    -------
    optax.GradientTransformation
        Chained ``optax.clip_by_global_norm(config.ed_grad_norm_clip)`` and
        ``optax.adam(learning_rate=config.ed_lr, eps=config.adam_eps)``.

    Raises
    ------
    ValueError
        Any field of ``config`` fails ``validate_poam_config``.

    Notes
    -----
    ``optax.clip_by_global_norm`` scales by ``max_norm / global_norm`` when
    ``global_norm > max_norm``, whereas PyTorch's ``clip_grad_norm_`` scales by
    ``max_norm / (global_norm + 1e-6)`` (an ``O(1e-8)`` relative difference on
    clipped steps).
    """
    validate_poam_config(config)
    return clipped_adam(config.ed_lr, config.ed_grad_norm_clip, config.adam_eps)


def poam_param_counts(encoder_params: Tree, decoder_params: Tree) -> dict[str, int]:
    """Count execution-time (encoder) and training-only (decoder) parameters.

    Parameters
    ----------
    encoder_params, decoder_params : Tree
        Flax parameter trees for ``POAMEncoder`` and ``POAMDecoder``.

    Returns
    -------
    dict[str, int]
        Dictionary with keys ``encoder_params``, ``decoder_params``, and
        ``total_ed_params``.
    """
    enc = sum(int(leaf.size) for leaf in jax.tree.leaves(encoder_params))
    dec = sum(int(leaf.size) for leaf in jax.tree.leaves(decoder_params))
    return {
        "encoder_params": enc,
        "decoder_params": dec,
        "total_ed_params": enc + dec,
    }


def _unpack_tdm_factored_actions(actions: Array) -> Array:
    """Decode int32 indices ``0..197`` into ``(..., 3)`` ``(9, 11, 2)`` heads."""
    combat = actions % 22
    return jnp.stack((actions // 22, combat // 2, combat % 2), axis=-1)


@dataclass(frozen=True)
class POAMAgentModel(AgentModelBase):
    """POAM teammate-modeling adapter implementing the ``AgentModel`` protocol.

    Wraps ``POAMEncoder``, ``POAMDecoder``, and ``poam_ed_loss`` so MARL-BGs
    and external NAHT hosts train and execute POAM through the same interface
    as MIX.

    Attributes
    ----------
    config : POAMConfig
        Validated POAM hyperparameters.
    sizes : GameSizes, default=MARL_BGS_SIZES
        Modeled game dimensions (uses ``sizes.team_agents`` for teammate pairs
        and ``sizes.observation`` for per-teammate observation targets).
    factored_act_dims : tuple[int, ...] or None, default=None
        Optional factored action head widths. Defaults to ``(9, 11, 2)`` when
        ``sizes.actions == 198`` (MARL-BGs TDM) and ``(sizes.actions,)``
        otherwise.
    chunk_steps : bool, default=True
        Scan decoder loss over time steps to avoid materializing wide
        ``(T, E, M, M - 1, obs_dim)`` tensors on GPU.
    """

    config: POAMConfig
    sizes: GameSizes = MARL_BGS_SIZES
    factored_act_dims: tuple[int, ...] | None = None
    chunk_steps: bool = True

    @property
    def _act_head_dims(self) -> tuple[int, ...]:
        """Return factored action head dimensions for ``POAMDecoder``."""
        if self.factored_act_dims is not None:
            return self.factored_act_dims
        if self.sizes.actions == 198:
            return (9, 11, 2)
        return (self.sizes.actions,)

    @property
    def learning_rate(self) -> float:
        """Separate Adam learning rate for the POAM encoder and decoder."""
        return self.config.ed_lr

    @property
    def grad_norm_clip(self) -> float:
        """Global L2 gradient-norm clip threshold for the encoder-decoder."""
        return self.config.ed_grad_norm_clip

    @property
    def adam_eps(self) -> float:
        """Adam denominator epsilon matching upstream ``optim_eps = 1e-5``."""
        return self.config.adam_eps

    def epochs(self, host_epochs: int) -> int:
        """Return ``POAMConfig.ed_epochs`` independent of the PPO host's epochs."""
        del host_epochs
        return self.config.ed_epochs

    @property
    def joined_sizes(self) -> JoinedSizes:
        """Detached teammate embedding joined to both actor and critic post-torso."""
        return JoinedSizes("agent_model", self.config.embed_dim, self.config.embed_dim)

    @property
    def parts(self) -> tuple[str, ...]:
        """Per-branch loss metric names logged alongside total ED loss."""
        return ("ed_obs_loss", "ed_act_loss")

    def clip_labels(self) -> ModelParams:
        """Clip encoder and decoder parameters together as one joint ED group."""
        return ModelParams("ed", "ed")

    def _encoder(self) -> POAMEncoder:
        """Build the ``POAMEncoder`` module configured by ``self.config``."""
        return POAMEncoder(
            ed_hidden_dim=self.config.ed_hidden_dim,
            embed_dim=self.config.embed_dim,
            n_ed_hidden_layers=self.config.n_ed_hidden_layers,
            use_orthogonal_init=self.config.use_orthogonal_init,
            encoder_gain=self.config.encoder_gain,
        )

    def _decoder(self) -> POAMDecoder:
        """Build ``POAMDecoder`` configured by ``self.config`` and ``self.sizes``."""
        return POAMDecoder(
            obs_target_dim=self.sizes.observation,
            act_head_dims=self._act_head_dims,
            ed_hidden_dim=self.config.ed_hidden_dim,
            n_ed_hidden_layers=self.config.n_ed_hidden_layers,
            decoder_gain=self.config.decoder_gain,
            ed_bce_loss=self.config.ed_bce_loss,
        )

    def init(self, key: Array, feature_size: int) -> ModelParams:
        """Initialize POAM encoder and decoder weights for width ``feature_size``."""
        k_enc, k_dec = jax.random.split(key)
        team_m = self.sizes.team_agents
        enc_params = self._encoder().init(
            k_enc,
            jnp.zeros((1, feature_size), jnp.float32),
            jnp.zeros((1, self.config.ed_hidden_dim), jnp.float32),
        )
        dec_params = self._decoder().init(
            k_dec,
            jnp.zeros(
                (1, 1, team_m, team_m - 1, self.config.embed_dim + team_m),
                jnp.float32,
            ),
        )
        return ModelParams(enc_params, dec_params)

    def initial_memory(self, shape: tuple[int, ...]) -> Array:
        """Return zero post-FC recurrent carry ``(*shape, ed_hidden_dim)``."""
        return jnp.zeros((*shape, self.config.ed_hidden_dim), jnp.float32)

    def encode(
        self,
        encoder: Tree,
        memory: Tree,
        features: Array,
        resets: Array,
        valid: Array,
    ) -> tuple[Tree, Array]:
        """Run ``POAMEncoder.forward_all`` over time-major ``(T, ..., F)`` sequences."""
        embs, final_h = cast(
            tuple[Array, Array],
            self._encoder().apply(
                encoder,
                features,
                initial_hidden=memory,
                resets=resets,
                valid=valid,
                time_major=True,
                method=POAMEncoder.forward_all,
            ),
        )
        return final_h, embs

    def loss(
        self, params: ModelParams, rows: ModelRows, key: Array
    ) -> tuple[Array, dict[str, Array]]:
        """Compute time-chunked POAM observation + action teammate-modeling loss."""
        del key
        team_m = self.sizes.team_agents
        steps = rows.samples.shape[0]
        off_diag = off_diagonal_indices(team_m)
        obs_team = rows.observations[:steps, :, :team_m, :]
        obs_targets = obs_team[:, :, off_diag, :]
        act_team = rows.actions[:steps, :, :team_m]
        if self._act_head_dims == (9, 11, 2):
            act_targets = _unpack_tdm_factored_actions(act_team)[:, :, off_diag, :]
        else:
            act_targets = act_team[:, :, off_diag]

        trainable_i = rows.samples  # (T, E, M) already valid & owned & alive
        alive_j = rows.present[:steps, :, :team_m][:, :, off_diag]
        if self.config.ed_model_uncontrolled_only:
            uncontrolled_j = alive_j & ~rows.samples[:, :, off_diag]
            obs_mask = (trainable_i[:, :, :, None] & uncontrolled_j)[..., None]
            act_mask = obs_mask
        elif self.config.strict_upstream_act_mask:
            obs_mask = (trainable_i[:, :, :, None] & alive_j)[..., None]
            act_mask = (
                trainable_i[:, :, :, None] & alive_j & rows.samples[:, :, off_diag]
            )[..., None]
        else:
            obs_mask = (trainable_i[:, :, :, None] & alive_j)[..., None]
            act_mask = obs_mask

        total, metrics = poam_ed_loss(
            self._encoder(),
            self._decoder(),
            params.encoder,
            params.decoder,
            rows.features,
            obs_targets,
            act_targets,
            obs_mask=obs_mask,
            act_mask=act_mask,
            act_head_dims=self._act_head_dims,
            initial_hidden=rows.memory,
            resets=rows.resets,
            valid=rows.valid,
            obs_loss_weight=self.config.obs_loss_weight,
            ed_bce_loss=self.config.ed_bce_loss,
            time_major=True,
            chunk_steps=self.chunk_steps,
        )
        return total, {
            "ed_obs_loss": metrics["ed_obs_loss"],
            "ed_act_loss": metrics["ed_act_loss"],
        }
