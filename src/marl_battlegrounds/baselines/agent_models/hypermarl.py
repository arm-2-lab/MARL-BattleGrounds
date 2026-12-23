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
# Adapted from KaleabTessera/HyperMARL for MARL-BGs, with changes.
# See docs/method_sources.md in the source repository for source identities
# and deliberate changes.
"""Environment-free HyperMARL class-deduplicated MLP hypernetwork core.

Implements the ``MLPHyperNetwork`` weight-and-bias generator, per-slice
orthogonal ``hypernet_init`` scaling, optional learned orthogonal
``AgentEmbeddingTable`` (matching ``USE_AGENT_ID_EMBEDDINGS`` in upstream),
identity-column gradient decoupling, and class-deduplicated forward execution
from Tessera et al., "HyperMARL: Adaptive Hypernetworks for Multi-Agent RL"
(arXiv:2412.04233), based on ``KaleabTessera/HyperMARL`` at commit
``fffcae6a`` (Apache-2.0).

This module is pure JAX/Flax with no environment dependencies and never
imports from ``marl_battlegrounds.core``. Hosts supply either fixed legal
per-class capability vectors or use the learned ``AgentEmbeddingTable``
(for exact upstream parity); the module generates post-GRU actor or critic
feedforward layers once per class and applies them without materializing
per-row weight tensors.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.core import Tracer

from marl_battlegrounds.baselines.agent_models.config import (
    _VALID_CAPABILITY_MODES,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.baselines.agent_models.config import (
    CapabilityMode as CapabilityMode,
)
from marl_battlegrounds.baselines.agent_models.config import (
    HyperMARLConfig as HyperMARLConfig,
)
from marl_battlegrounds.baselines.agent_models.config import (
    validate_hypermarl_config as validate_hypermarl_config,
)

HyperNetKind = Literal["actor", "critic"]
HyperMARLActivation = Literal["relu", "tanh"]

_VALID_HYPERNET_KINDS: frozenset[str] = frozenset({"actor", "critic"})
_VALID_ACTIVATIONS: frozenset[str] = frozenset({"relu", "tanh"})
_ACTOR_FINAL_GAIN: float = 0.01
_CRITIC_FINAL_GAIN: float = 1.0


def capability_rms_norm(table: jax.Array | np.ndarray) -> float:
    """Return the root-mean-square L2 norm across rows of a nominal class table.

    Dividing capability vectors by this static constant brings nominal
    ``E[||c||_2^2]`` to ``1.0`` (matching ``hypernet_init``'s unit-norm
    assumption) while preserving linear scaling under continuous capability
    perturbations.

    Parameters
    ----------
    table : jax.Array
        Two-dimensional nominal capability table of shape ``(K, D)``.

    Returns
    -------
    float
        Strictly positive scalar ``sqrt(mean_k ||table[k]||_2^2)``.

    Raises
    ------
    ValueError
        If ``table`` is not a non-empty 2-D finite array or has zero RMS norm.
    """
    arr = jnp.asarray(table, dtype=jnp.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(
            f"table must be a non-empty 2-D array (K, D), got shape {arr.shape}."
        )
    if not bool(jnp.all(jnp.isfinite(arr))):
        raise ValueError("table must contain only finite values.")
    rms = float(jnp.sqrt(jnp.mean(jnp.sum(arr * arr, axis=-1))))
    if not math.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"table must have strictly positive RMS norm, got {rms!r}.")
    return rms


@dataclass(frozen=True)
class UniformRoster:
    """Validated batch-uniform per-slot class assignment for slot-indexed execution.

    Construct via ``validate_uniform_roster`` once at setup on concrete data
    before JIT compilation. Passing a ``UniformRoster`` to
    ``apply_generated_mlp``, ``apply_generated_multihead_mlp``, or
    ``HyperMARLHead`` selects the slot-indexed einsum path, which gathers
    generated weights once per agent slot and does not read ``class_ids`` at
    trace time.

    Attributes
    ----------
    class_ids : tuple[int, ...]
        Class index in ``[0, num_classes)`` for each agent slot along axis
        ``-2`` (length ``M``).
    num_classes : int
        Number of classes ``K`` matching the capability table's leading axis.
    """

    class_ids: tuple[int, ...]
    num_classes: int


def validate_uniform_roster(
    roster_class_ids: Sequence[int],
    num_classes: int,
    *,
    concrete_class_ids: np.ndarray | jax.Array | None = None,
) -> UniformRoster:
    """Validate a host-declared batch-uniform per-slot class roster.

    This check runs once at setup on concrete data before JIT compilation so
    the slot-indexed fast path is never inferred from traced values or called
    with an unvalidated roster.

    Parameters
    ----------
    roster_class_ids : Sequence[int]
        Class index assigned to each slot along the agent axis ``M``.
    num_classes : int
        Total number of rows ``K`` in the capability table.
    concrete_class_ids : np.ndarray or jax.Array or None, default=None
        Optional concrete batch of per-agent class indices of shape
        ``(*batch, M)`` to verify against ``roster_class_ids``. Must not be
        a traced JAX array.

    Returns
    -------
    UniformRoster
        Validated roster token accepted by ``apply_generated_mlp`` and
        ``HyperMARLHead``.

    Raises
    ------
    TypeError
        If ``concrete_class_ids`` is a traced JAX value.
    ValueError
        If ``num_classes < 1``, ``roster_class_ids`` is empty or contains
        out-of-range indices, or ``concrete_class_ids`` does not match
        ``roster_class_ids`` at every batch element and slot.
    """
    if isinstance(num_classes, bool) or num_classes < 1:
        raise ValueError(f"num_classes must be an integer >= 1, got {num_classes!r}.")
    if len(roster_class_ids) == 0:
        raise ValueError("roster_class_ids must be non-empty.")

    validated: list[int] = []
    for idx in roster_class_ids:
        if isinstance(idx, bool):
            raise ValueError(f"roster_class_ids entries must be integers, got {idx!r}.")
        int_idx = int(idx)
        if int_idx < 0 or int_idx >= num_classes:
            raise ValueError(
                f"roster_class_ids entry {int_idx} out of range for "
                f"num_classes={num_classes}."
            )
        validated.append(int_idx)

    roster_tuple = tuple(validated)
    if concrete_class_ids is not None:
        if isinstance(concrete_class_ids, Tracer):
            raise TypeError(
                "validate_uniform_roster must be called once at setup on concrete "
                "class_ids, not on a traced JAX array."
            )
        arr = np.asarray(concrete_class_ids)
        if arr.ndim < 1 or arr.shape[-1] != len(roster_tuple):
            raise ValueError(
                f"concrete_class_ids trailing dimension {arr.shape} does not match "
                f"roster length {len(roster_tuple)}."
            )
        expected = np.broadcast_to(np.asarray(roster_tuple, dtype=arr.dtype), arr.shape)
        if not np.array_equal(arr, expected):
            raise ValueError(
                "concrete_class_ids does not match the declared uniform "
                "roster_class_ids; pass uniform_roster=None to use the "
                "class-scanning path for per-game or shuffled rosters."
            )
    return UniformRoster(class_ids=roster_tuple, num_classes=num_classes)


def hypernet_init(
    gain: float,
    fan_in: int,
    fan_out: int,
) -> Callable[[jax.Array, Sequence[int], jax.typing.DTypeLike], jax.Array]:
    """Build HyperMARL's per-slice orthogonal weight-head initializer.

    Draws ``shape[0]`` independent orthogonal ``(fan_in, fan_out)`` matrices
    scaled by ``gain`` and reshapes the stack to ``(shape[0], fan_in * fan_out)``,
    matching ``MLPHyperNetwork.hypernet_init`` in ``KaleabTessera/HyperMARL``.

    Parameters
    ----------
    gain : float
        Orthogonal scaling factor (``0.01`` for final actor layers, ``1.0``
        for final critic layers, ``sqrt(2)`` for ReLU hidden layers).
    fan_in : int
        Input dimension of the generated target linear layer.
    fan_out : int
        Output dimension of the generated target linear layer.

    Returns
    -------
    Callable[[jax.Array, Sequence[int], jax.typing.DTypeLike], jax.Array]
        Flax-compatible initializer function ``(key, shape, dtype) -> Array``.

    Raises
    ------
    ValueError
        If ``gain`` is not finite and positive, or ``fan_in``/``fan_out``
        are not positive integers.
    """
    if not math.isfinite(gain) or gain <= 0.0:
        raise ValueError(f"gain must be finite and > 0, got {gain!r}.")
    if isinstance(fan_in, bool) or fan_in < 1:
        raise ValueError(f"fan_in must be an integer >= 1, got {fan_in!r}.")
    if isinstance(fan_out, bool) or fan_out < 1:
        raise ValueError(f"fan_out must be an integer >= 1, got {fan_out!r}.")

    def _weight_init(
        key: jax.Array,
        shape: Sequence[int],
        dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> jax.Array:
        """Draw ``shape[0]`` independent orthogonal ``(fan_in, fan_out)`` slices."""
        if len(shape) != 2 or shape[1] != fan_in * fan_out:
            raise ValueError(
                f"Expected weight-head shape (hidden_dim, {fan_in * fan_out}), "
                f"got {tuple(shape)}."
            )
        init = jax.nn.initializers.orthogonal(gain)
        batched_init = jax.vmap(init, in_axes=(0, None, None))
        keys = jax.random.split(key, num=int(shape[0]))
        weights = batched_init(keys, (fan_in, fan_out), dtype)
        return weights.reshape(shape)

    return _weight_init


def strip_identity_columns(
    obs: jax.Array,
    strip_slices: Sequence[tuple[int, int]] = (),
) -> jax.Array:
    """Zero identity columns in observations before the shared trunk.

    Decouples observation-branch gradients from static identity features so
    class specialization is driven through capability-conditioned
    hypernetworks instead of leaking through shared trunk parameters.

    Parameters
    ----------
    obs : jax.Array
        Observation tensor of shape ``(*batch, obs_dim)``.
    strip_slices : Sequence[tuple[int, int]], default=()
        Half-open ``(start, end)`` slices along the trailing feature axis
        to replace with ``0.0``. When empty, ``obs`` is returned untouched.

    Returns
    -------
    jax.Array
        Tensor with the same shape and dtype as ``obs`` where every index
        inside any ``strip_slices`` interval is strictly ``0.0`` and carries
        zero gradient with respect to the input columns.

    Raises
    ------
    ValueError
        If ``obs`` is scalar or any slice falls outside ``[0, obs.shape[-1]]``.
    """
    if not strip_slices:
        return obs
    if obs.ndim < 1:
        raise ValueError(f"obs must have at least 1 dimension, got shape {obs.shape}.")
    obs_dim = obs.shape[-1]
    keep = np.ones((obs_dim,), dtype=bool)
    for start, end in strip_slices:
        if start < 0 or end <= start or end > obs_dim:
            raise ValueError(
                f"strip_slice {(start, end)!r} out of bounds for obs_dim={obs_dim}."
            )
        keep[start:end] = False
    with jax.named_scope("hypermarl_core"):
        keep_mask = jnp.asarray(keep, dtype=jnp.bool_)
        return jnp.where(keep_mask, obs, jnp.zeros((), dtype=obs.dtype))


class AgentEmbeddingTable(nn.Module):
    """Learnable per-class orthogonal embedding table matching upstream HyperMARL.

    Stores a trainable ``(num_classes, embedding_dim)`` matrix initialized
    with ``nn.initializers.orthogonal(init_scale)`` (matching
    ``USE_AGENT_ID_EMBEDDINGS`` in ``ippo_rnn_smax_mlp_hypernets_eval.py``).
    Actor and critic hypernetworks can share one ``AgentEmbeddingTable``
    instance to couple their learned class representations.

    Attributes
    ----------
    num_classes : int
        Number of classes or agents ``K`` in the table.
    embedding_dim : int
        Width of each learned embedding vector.
    init_scale : float, default=sqrt(2)
        Orthogonal initialization gain.
    """

    num_classes: int
    embedding_dim: int
    init_scale: float = math.sqrt(2.0)

    @nn.compact
    def __call__(self, dtype: jax.typing.DTypeLike = jnp.float32) -> jax.Array:
        """Return the trainable ``(num_classes, embedding_dim)`` embedding matrix.

        Parameters
        ----------
        dtype : jax.typing.DTypeLike, default=jnp.float32
            Floating-point dtype for parameter initialization.

        Returns
        -------
        jax.Array
            Embedding table of shape ``(num_classes, embedding_dim)``.

        Raises
        ------
        ValueError
            If ``num_classes < 1``, ``embedding_dim < 1``, or ``init_scale``
            is not finite and positive.
        """
        if isinstance(self.num_classes, bool) or self.num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {self.num_classes!r}.")
        if isinstance(self.embedding_dim, bool) or self.embedding_dim < 1:
            raise ValueError(f"embedding_dim must be >= 1, got {self.embedding_dim!r}.")
        if not math.isfinite(self.init_scale) or self.init_scale <= 0.0:
            raise ValueError(
                f"init_scale must be finite and > 0, got {self.init_scale!r}."
            )
        with jax.named_scope("hypermarl_core"):
            return self.param(
                "agent_embeddings",
                nn.initializers.orthogonal(self.init_scale),
                (self.num_classes, self.embedding_dim),
                dtype,
            )


class MLPHyperNetwork(nn.Module):
    """MLP hypernetwork generating target layer weights and biases.

    For each target layer ``(fan_in, fan_out)`` in ``output_dims``, two
    independent ReLU MLPs map each capability or embedding vector to a
    flattened weight matrix of size ``fan_in * fan_out`` and a bias vector
    of size ``fan_out``. Weight heads use ``hypernet_init`` with gain
    ``0.01`` for final actor layers, ``1.0`` for final critic layers, and
    ``init_scale`` for hidden layers; bias heads initialize both kernel and
    bias to zero.

    Attributes
    ----------
    output_dims : tuple[tuple[int, int], ...]
        Sequence of ``(fan_in, fan_out)`` dimensions for every generated
        target layer.
    hypernet_type : {"actor", "critic"}
        Controls the final-layer gain (``0.01`` for ``"actor"``, ``1.0``
        for ``"critic"``).
    init_scale : float, default=sqrt(2)
        Orthogonal gain for non-final generated layers.
    use_bias : bool, default=True
        Whether dense layers inside the hypernetwork include bias terms.
    hidden_dims : tuple[int, ...], default=(64,)
        Hidden layer widths for each weight and bias generator MLP.
    num_final_heads : int, default=1
        Number of trailing entries in ``output_dims`` treated as parallel
        final output heads (for example ``3`` on a factored 3-head actor).
        Every trailing final head receives the final-layer gain.
    capability_scale : float, default=1.0
        Static positive scalar multiplying ``capabilities`` before the first
        hypernetwork dense layer so fixed capability vectors match
        ``hypernet_init``'s unit-norm calibration without distorting relative
        continuous capability magnitudes.
    """

    output_dims: tuple[tuple[int, int], ...]
    hypernet_type: HyperNetKind
    init_scale: float = math.sqrt(2.0)
    use_bias: bool = True
    hidden_dims: tuple[int, ...] = (64,)
    num_final_heads: int = 1
    capability_scale: float = 1.0

    @nn.compact
    def __call__(
        self, capabilities: jax.Array
    ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        """Generate per-class flattened weight matrices and bias vectors.

        Parameters
        ----------
        capabilities : jax.Array
            Capability or embedding vectors of shape ``(K, capability_dim)``.

        Returns
        -------
        weight_heads : tuple[jax.Array, ...]
            One array of shape ``(K, fan_in * fan_out)`` per entry in
            ``output_dims``.
        bias_heads : tuple[jax.Array, ...]
            One array of shape ``(K, fan_out)`` per entry in
            ``output_dims``.

        Raises
        ------
        ValueError
            If ``output_dims`` is empty, ``hypernet_type`` is invalid, or
            ``num_final_heads`` is outside ``[1, len(output_dims)]``.
        """
        if len(self.output_dims) == 0:
            raise ValueError(
                "output_dims must contain at least one (fan_in, fan_out) layer."
            )
        if self.hypernet_type not in _VALID_HYPERNET_KINDS:
            raise ValueError(
                f"hypernet_type must be one of {sorted(_VALID_HYPERNET_KINDS)}, "
                f"got {self.hypernet_type!r}."
            )
        if self.num_final_heads < 1 or self.num_final_heads > len(self.output_dims):
            raise ValueError(
                f"num_final_heads must be in [1, {len(self.output_dims)}], "
                f"got {self.num_final_heads!r}."
            )
        if not math.isfinite(self.capability_scale) or self.capability_scale <= 0.0:
            raise ValueError(
                "capability_scale must be finite and > 0, got "
                f"{self.capability_scale!r}."
            )

        scaled_caps = (
            capabilities * jnp.asarray(self.capability_scale, dtype=capabilities.dtype)
            if self.capability_scale != 1.0
            else capabilities
        )
        hidden_gain = math.sqrt(2.0)
        final_start = len(self.output_dims) - self.num_final_heads
        weight_heads: list[jax.Array] = []
        bias_heads: list[jax.Array] = []

        with jax.named_scope("hypermarl_core"):
            for i, (fan_in, fan_out) in enumerate(self.output_dims):
                weight_dim = fan_in * fan_out
                bias_dim = fan_out
                is_final_layer = i >= final_start

                if is_final_layer and self.hypernet_type == "actor":
                    gain = _ACTOR_FINAL_GAIN
                elif is_final_layer and self.hypernet_type == "critic":
                    gain = _CRITIC_FINAL_GAIN
                else:
                    gain = self.init_scale

                weight_mlp = scaled_caps
                for hidden_dim in self.hidden_dims:
                    weight_mlp = nn.Dense(
                        hidden_dim,
                        use_bias=self.use_bias,
                        kernel_init=nn.initializers.orthogonal(hidden_gain),
                    )(weight_mlp)
                    weight_mlp = nn.relu(weight_mlp)
                weight_head = nn.Dense(
                    weight_dim,
                    use_bias=self.use_bias,
                    kernel_init=hypernet_init(gain, fan_in, fan_out),
                    bias_init=nn.initializers.zeros,
                )(weight_mlp)

                bias_mlp = scaled_caps
                for hidden_dim in self.hidden_dims:
                    bias_mlp = nn.Dense(
                        hidden_dim,
                        use_bias=self.use_bias,
                        kernel_init=nn.initializers.orthogonal(hidden_gain),
                    )(bias_mlp)
                    bias_mlp = nn.relu(bias_mlp)
                bias_head = nn.Dense(
                    bias_dim,
                    use_bias=self.use_bias,
                    kernel_init=nn.initializers.zeros,
                    bias_init=nn.initializers.zeros,
                )(bias_mlp)

                weight_heads.append(weight_head)
                bias_heads.append(bias_head)

        return tuple(weight_heads), tuple(bias_heads)


def _apply_generated_linear(
    x: jax.Array,
    w_flat: jax.Array,
    b: jax.Array,
    fan_in: int,
    fan_out: int,
    class_ids: jax.Array,
    roster_idx: jax.Array | None,
) -> jax.Array:
    """Apply one generated per-class linear layer without per-row weight gathers."""
    num_classes = w_flat.shape[0]
    w_class = w_flat.reshape((num_classes, fan_in, fan_out))
    b_class = b.reshape((num_classes, fan_out))

    if roster_idx is not None:
        w_slot = w_class[roster_idx]
        b_slot = b_class[roster_idx]
        return jnp.einsum("...si,sij->...sj", x, w_slot) + b_slot

    if num_classes == 1:
        return jnp.matmul(x, w_class[0]) + b_class[0]

    init_out = jnp.zeros((*x.shape[:-1], fan_out), dtype=x.dtype)
    zero = jnp.zeros((), dtype=x.dtype)

    def _accum_class(
        acc: jax.Array,
        item: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, None]:
        """Accumulate class ``k``'s linear projection onto matching rows."""
        k, wk, bk = item
        mask = (class_ids == k)[..., None]
        proj = jnp.matmul(x, wk) + bk
        return acc + jnp.where(mask, proj, zero), None

    step_fn = cast(
        Callable[
            [jax.Array, tuple[jax.Array, jax.Array, jax.Array]],
            tuple[jax.Array, None],
        ],
        jax.checkpoint(_accum_class),
    )
    out, _ = jax.lax.scan(
        step_fn,
        init_out,
        (jnp.arange(num_classes, dtype=class_ids.dtype), w_class, b_class),
    )
    return out


def _prepare_roster_index(
    features: jax.Array,
    weight_heads: Sequence[jax.Array],
    bias_heads: Sequence[jax.Array],
    output_dims: Sequence[tuple[int, int]],
    class_ids: jax.Array,
    uniform_roster: UniformRoster | None,
) -> jax.Array | None:
    """Validate execution shapes and build optional slot-index array."""
    if len(output_dims) == 0:
        raise ValueError("output_dims must be non-empty.")
    if len(weight_heads) != len(output_dims) or len(bias_heads) != len(output_dims):
        raise ValueError(
            "weight_heads, bias_heads, and output_dims must have the same length, "
            f"got {len(weight_heads)}, {len(bias_heads)}, and {len(output_dims)}."
        )
    if features.ndim < 1:
        raise ValueError(
            f"features must have at least 1 dimension, got {features.shape}."
        )
    if class_ids.shape != features.shape[:-1]:
        raise ValueError(
            f"class_ids shape {class_ids.shape} must match features batch shape "
            f"{features.shape[:-1]}."
        )
    if features.shape[-1] != output_dims[0][0]:
        raise ValueError(
            f"features trailing dimension {features.shape[-1]} does not match "
            f"first layer fan_in {output_dims[0][0]}."
        )

    num_classes = weight_heads[0].shape[0]
    if uniform_roster is None:
        return None
    if not isinstance(cast(object, uniform_roster), UniformRoster):
        raise TypeError(
            "uniform_roster must be a UniformRoster returned by "
            f"validate_uniform_roster, got {type(uniform_roster).__name__}."
        )
    if uniform_roster.num_classes != num_classes:
        raise ValueError(
            f"uniform_roster.num_classes ({uniform_roster.num_classes}) does not "
            f"match weight_heads leading dimension ({num_classes})."
        )
    slot_count = len(uniform_roster.class_ids)
    if features.ndim < 2 or features.shape[-2] != slot_count:
        raise ValueError(
            f"UniformRoster length {slot_count} requires features with slot axis "
            f"M={slot_count} at axis -2, got shape {features.shape}."
        )
    return jnp.asarray(uniform_roster.class_ids, dtype=jnp.int32)


def _apply_hidden_stack(
    features: jax.Array,
    weight_heads: Sequence[jax.Array],
    bias_heads: Sequence[jax.Array],
    output_dims: Sequence[tuple[int, int]],
    class_ids: jax.Array,
    roster_idx: jax.Array | None,
    activation: HyperMARLActivation = "relu",
) -> jax.Array:
    """Apply generated hidden layers with the configured hidden activation."""
    if activation not in _VALID_ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {sorted(_VALID_ACTIVATIONS)}, "
            f"got {activation!r}."
        )
    act_fn = jax.nn.tanh if activation == "tanh" else jax.nn.relu
    x = features
    for (fan_in, fan_out), w_flat, b in zip(
        output_dims, weight_heads, bias_heads, strict=True
    ):
        x = act_fn(
            _apply_generated_linear(
                x, w_flat, b, fan_in, fan_out, class_ids, roster_idx
            )
        )
    return x


def apply_generated_mlp(
    features: jax.Array,
    weight_heads: Sequence[jax.Array],
    bias_heads: Sequence[jax.Array],
    output_dims: Sequence[tuple[int, int]],
    class_ids: jax.Array,
    *,
    uniform_roster: UniformRoster | None = None,
    uniform_check: jax.Array | None = None,
    uniform_slot_classes: jax.Array | None = None,
    activation: HyperMARLActivation = "relu",
) -> jax.Array:
    """Apply generated per-class MLP layers to batched agent features.

    Hidden layers apply ``activation`` (``"relu"`` or ``"tanh"``); the final
    layer is linear. When a host supplies a setup-validated ``UniformRoster`` (from
    ``validate_uniform_roster``), gathers ``(M, fan_in, fan_out)`` weights once
    per slot and applies a slot-indexed einsum without scanning over classes.
    When ``uniform_roster`` is ``None`` and ``features.ndim >= 2`` with
    ``K > 1``, checks whether every batch element shares the same in-range
    per-slot class order and dispatches via ``jax.lax.cond`` to the einsum fast
    path (falling back to the checkpointed ``K``-class scan when rosters vary
    across environments or contain out-of-range indices). Callers under
    ``jax.vmap`` may pass an unbatched ``uniform_check`` scalar and
    ``uniform_slot_classes`` vector computed outside ``vmap`` so ``lax.cond``
    is preserved instead of lowered into executing both branches.

    Parameters
    ----------
    features : jax.Array
        Input features of shape ``(*batch, fan_in)``. When ``uniform_roster``
        is given, axis ``-2`` must be the agent slot axis ``M`` matching
        ``len(uniform_roster.class_ids)``.
    weight_heads : Sequence[jax.Array]
        Per-layer flattened weights of shape ``(K, fan_in * fan_out)``.
    bias_heads : Sequence[jax.Array]
        Per-layer biases of shape ``(K, fan_out)``.
    output_dims : Sequence[tuple[int, int]]
        Sequence of ``(fan_in, fan_out)`` dimensions matching
        ``weight_heads`` and ``bias_heads``.
    class_ids : jax.Array
        Integer class index per feature row of shape ``(*batch,)`` in
        ``[0, K)``. Out-of-range indices produce zeros on the class-scanning
        path and are not read when ``uniform_roster`` is supplied.
    uniform_roster : UniformRoster or None, default=None
        Optional validated per-slot roster for batch-uniform environments.
        Leave ``None`` for dynamic or per-game-varying rosters.
    uniform_check : jax.Array or None, default=None
        Optional unbatched boolean scalar indicating that every batch element
        (including any outer ``vmap`` axis) matches ``uniform_slot_classes``.
    uniform_slot_classes : jax.Array or None, default=None
        Optional unbatched int32 ``(M,)`` per-slot class indices paired with
        ``uniform_check``.
    activation : {"relu", "tanh"}, default="relu"
        Nonlinearity applied after every hidden generated layer.

    Returns
    -------
    jax.Array
        Output tensor of shape ``(*batch, output_dims[-1][1])``.

    Raises
    ------
    TypeError
        If ``uniform_roster`` is neither ``None`` nor a ``UniformRoster``.
    ValueError
        If input shapes, layer counts, ``uniform_roster`` dimensions, or
        ``activation`` are invalid.
    """
    return apply_generated_multihead_mlp(
        features,
        weight_heads,
        bias_heads,
        output_dims,
        class_ids,
        num_final_heads=1,
        uniform_roster=uniform_roster,
        uniform_check=uniform_check,
        uniform_slot_classes=uniform_slot_classes,
        activation=activation,
    )[0]


def apply_generated_multihead_mlp(
    features: jax.Array,
    weight_heads: Sequence[jax.Array],
    bias_heads: Sequence[jax.Array],
    output_dims: Sequence[tuple[int, int]],
    class_ids: jax.Array,
    *,
    num_final_heads: int,
    uniform_roster: UniformRoster | None = None,
    uniform_check: jax.Array | None = None,
    uniform_slot_classes: jax.Array | None = None,
    activation: HyperMARLActivation = "relu",
) -> tuple[jax.Array, ...]:
    """Apply generated hidden layers followed by parallel linear output heads.

    Hidden layers apply ``activation`` (``"relu"`` or ``"tanh"``). Intended for
    factored discrete action spaces (such as a 3-head actor
    producing move, ability, and target logits from one generated hidden
    representation), where each head receives its own independent
    ``hypernet_init(gain=0.01)`` generator.

    Parameters
    ----------
    features : jax.Array
        Input features of shape ``(*batch, fan_in)``.
    weight_heads : Sequence[jax.Array]
        Per-layer flattened weights of shape ``(K, fan_in * fan_out)``.
    bias_heads : Sequence[jax.Array]
        Per-layer biases of shape ``(K, fan_out)``.
    output_dims : Sequence[tuple[int, int]]
        Hidden layer dimensions followed by ``num_final_heads`` parallel
        output head dimensions.
    class_ids : jax.Array
        Integer class index per feature row of shape ``(*batch,)`` in
        ``[0, K)``. Out-of-range indices produce zeros on the class-scanning
        path and are not read when ``uniform_roster`` is supplied.
    num_final_heads : int
        Number of trailing entries in ``output_dims`` evaluated in parallel
        from the final hidden activation.
    uniform_roster : UniformRoster or None, default=None
        Optional validated per-slot roster from ``validate_uniform_roster``.
    uniform_check : jax.Array or None, default=None
        Optional unbatched boolean scalar computed outside ``jax.vmap``
        indicating whether ``class_ids`` matches ``uniform_slot_classes`` at
        every outer batch position. Must be paired with
        ``uniform_slot_classes``.
    uniform_slot_classes : jax.Array or None, default=None
        Optional unbatched int32 ``(slot_count,)`` per-slot class indices
        paired with ``uniform_check``.
    activation : {"relu", "tanh"}, default="relu"
        Nonlinearity applied after every hidden generated layer.

    Returns
    -------
    tuple[jax.Array, ...]
        Tuple of ``num_final_heads`` output tensors, each of shape
        ``(*batch, head_out_dim)``.

    Raises
    ------
    TypeError
        If ``uniform_roster`` is neither ``None`` nor a ``UniformRoster``.
    ValueError
        If ``num_final_heads`` is outside ``[1, len(output_dims)]``, only one
        of ``uniform_check`` and ``uniform_slot_classes`` is provided,
        ``uniform_slot_classes`` does not have shape ``(slot_count,)``,
        ``activation`` is invalid, or any head's ``fan_in`` does not match the
        hidden representation width.
    """
    if num_final_heads < 1 or num_final_heads > len(output_dims):
        raise ValueError(
            f"num_final_heads must be in [1, {len(output_dims)}], "
            f"got {num_final_heads!r}."
        )
    if (uniform_check is None) != (uniform_slot_classes is None):
        raise ValueError(
            "uniform_check and uniform_slot_classes must both be provided or both None."
        )
    roster_idx = _prepare_roster_index(
        features, weight_heads, bias_heads, output_dims, class_ids, uniform_roster
    )
    split = len(output_dims) - num_final_heads
    num_classes = weight_heads[0].shape[0]

    def _run_stack(
        feats: jax.Array,
        w_heads: tuple[jax.Array, ...],
        b_heads: tuple[jax.Array, ...],
        cids: jax.Array,
        slot_roster: jax.Array | None,
    ) -> tuple[jax.Array, ...]:
        """Run generated hidden layers followed by all parallel output heads."""
        x = _apply_hidden_stack(
            feats,
            w_heads[:split],
            b_heads[:split],
            output_dims[:split],
            cids,
            slot_roster,
            activation=activation,
        )
        heads: list[jax.Array] = []
        for (fan_in, fan_out), w_flat, b in zip(
            output_dims[split:], w_heads[split:], b_heads[split:], strict=True
        ):
            if x.shape[-1] != fan_in:
                raise ValueError(
                    f"Output head fan_in {fan_in} does not match hidden width "
                    f"{x.shape[-1]}."
                )
            heads.append(
                _apply_generated_linear(
                    x, w_flat, b, fan_in, fan_out, cids, slot_roster
                )
            )
        return tuple(heads)

    w_tuple = tuple(weight_heads)
    b_tuple = tuple(bias_heads)
    with jax.named_scope("hypermarl_core"):
        if (
            roster_idx is None
            and num_classes > 1
            and features.ndim >= 2
            and class_ids.size > 0
        ):
            slot_count = features.shape[-2]
            if uniform_check is not None and uniform_slot_classes is not None:
                if uniform_slot_classes.shape != (slot_count,):
                    raise ValueError(
                        f"uniform_slot_classes must have shape ({slot_count},), "
                        f"got {uniform_slot_classes.shape}."
                    )
                candidate = uniform_slot_classes
                use_fast = uniform_check & jnp.all(
                    (candidate >= 0) & (candidate < num_classes)
                )
            else:
                candidate = class_ids.reshape(-1, slot_count)[0]
                use_fast = jnp.all(class_ids == candidate) & jnp.all(
                    (candidate >= 0) & (candidate < num_classes)
                )

            def _branch_fast(
                args: tuple[
                    jax.Array,
                    tuple[jax.Array, ...],
                    tuple[jax.Array, ...],
                    jax.Array,
                    jax.Array,
                ],
            ) -> tuple[jax.Array, ...]:
                """Evaluate the stack using the slot-indexed uniform-roster path."""
                return _run_stack(args[0], args[1], args[2], args[3], args[4])

            def _branch_scan(
                args: tuple[
                    jax.Array,
                    tuple[jax.Array, ...],
                    tuple[jax.Array, ...],
                    jax.Array,
                    jax.Array,
                ],
            ) -> tuple[jax.Array, ...]:
                """Evaluate the stack using the general per-class scanning path."""
                return _run_stack(args[0], args[1], args[2], args[3], None)

            return cast(
                tuple[jax.Array, ...],
                jax.lax.cond(
                    use_fast,
                    _branch_fast,
                    _branch_scan,
                    (features, w_tuple, b_tuple, class_ids, candidate),
                ),
            )
        return _run_stack(features, w_tuple, b_tuple, class_ids, roster_idx)


class HyperMARLHead(nn.Module):
    """Deep module combining ``MLPHyperNetwork`` with class-deduplicated execution.

    Generates per-class post-GRU weights from either host-supplied
    ``capabilities`` (``capability_mode="fixed"``) or an internal
    ``AgentEmbeddingTable`` (``capability_mode="learned_embeddings"``) and
    applies them to ``features`` for one or more parallel output heads.

    Attributes
    ----------
    output_dims : tuple[tuple[int, int], ...]
        Target layer ``(fan_in, fan_out)`` dimensions.
    hypernet_type : {"actor", "critic"}
        Controls final-layer initialization gain (``0.01`` vs ``1.0``).
    hypernet_hidden_dims : tuple[int, ...], default=(64,)
        Hidden widths for each weight and bias generator MLP.
    init_scale : float, default=sqrt(2)
        Orthogonal gain for non-final generated layers and learned embeddings.
    use_bias : bool, default=True
        Whether hypernetwork dense layers include biases.
    num_final_heads : int, default=1
        Number of trailing entries in ``output_dims`` evaluated in parallel.
    capability_mode : {"fixed", "learned_embeddings"}, default="fixed"
        Conditioning source. When ``"learned_embeddings"`` and
        ``capabilities is None``, creates an internal ``AgentEmbeddingTable``
        of shape ``(num_embeddings, embedding_dim)``.
    num_embeddings : int or None, default=None
        Number of classes ``K`` for internal ``AgentEmbeddingTable`` when
        ``capability_mode="learned_embeddings"``.
    embedding_dim : int, default=4
        Width of each learned embedding row when
        ``capability_mode="learned_embeddings"``.
    capability_scale : float, default=1.0
        Static positive scalar multiplying fixed capability inputs before the
        hypernetwork's first layer. Ignored in ``"learned_embeddings"`` mode.
    activation : {"relu", "tanh"}, default="relu"
        Hidden activation applied between generated target layers.
    """

    output_dims: tuple[tuple[int, int], ...]
    hypernet_type: HyperNetKind
    hypernet_hidden_dims: tuple[int, ...] = (64,)
    init_scale: float = math.sqrt(2.0)
    use_bias: bool = True
    num_final_heads: int = 1
    capability_mode: CapabilityMode = "fixed"
    num_embeddings: int | None = None
    embedding_dim: int = 4
    capability_scale: float = 1.0
    activation: HyperMARLActivation = "relu"

    @nn.compact
    def __call__(
        self,
        features: jax.Array,
        capabilities: jax.Array | None,
        class_ids: jax.Array,
        *,
        uniform_roster: UniformRoster | None = None,
        uniform_check: jax.Array | None = None,
        uniform_slot_classes: jax.Array | None = None,
    ) -> jax.Array | tuple[jax.Array, ...]:
        """Generate per-class weights and run the target feedforward stack.

        Parameters
        ----------
        features : jax.Array
            Post-trunk features of shape ``(*batch, fan_in)``.
        capabilities : jax.Array or None
            Per-class capability vectors of shape ``(K, capability_dim)``
            when ``capability_mode="fixed"`` (or a shared embedding tensor
            produced by an external ``AgentEmbeddingTable``). Pass ``None``
            when ``capability_mode="learned_embeddings"`` to use this
            module's own ``AgentEmbeddingTable``.
        class_ids : jax.Array
            Integer class indices of shape ``(*batch,)`` in ``[0, K)``.
        uniform_roster : UniformRoster or None, default=None
            Optional validated per-slot roster from ``validate_uniform_roster``.
        uniform_check : jax.Array or None, default=None
            Optional unbatched boolean scalar computed outside ``jax.vmap``
            indicating batch-uniform per-slot class order.
        uniform_slot_classes : jax.Array or None, default=None
            Optional unbatched int32 ``(M,)`` per-slot class indices paired
            with ``uniform_check``.

        Returns
        -------
        jax.Array or tuple[jax.Array, ...]
            Single output tensor when ``num_final_heads == 1``, or a tuple
            of ``num_final_heads`` tensors when ``num_final_heads > 1``.

        Raises
        ------
        ValueError
            If ``capabilities`` and ``capability_mode`` are inconsistent.
        """
        if self.capability_mode == "learned_embeddings":
            if capabilities is not None:
                raise ValueError(
                    "Pass capabilities=None when capability_mode='learned_embeddings', "
                    "or use capability_mode='fixed' with an external embedding tensor."
                )
            if self.num_embeddings is None:
                raise ValueError(
                    "num_embeddings must be set when "
                    "capability_mode='learned_embeddings'."
                )
            cond = AgentEmbeddingTable(
                num_classes=self.num_embeddings,
                embedding_dim=self.embedding_dim,
                init_scale=self.init_scale,
                name="embeddings",
            )(dtype=features.dtype)
        elif self.capability_mode == "fixed":
            if capabilities is None:
                raise ValueError(
                    "capabilities must be provided when capability_mode='fixed'."
                )
            cond = capabilities
        else:
            raise ValueError(
                f"capability_mode must be one of {sorted(_VALID_CAPABILITY_MODES)}, "
                f"got {self.capability_mode!r}."
            )

        hypernet = MLPHyperNetwork(
            output_dims=self.output_dims,
            hypernet_type=self.hypernet_type,
            init_scale=self.init_scale,
            use_bias=self.use_bias,
            hidden_dims=self.hypernet_hidden_dims,
            num_final_heads=self.num_final_heads,
            capability_scale=(
                self.capability_scale if self.capability_mode == "fixed" else 1.0
            ),
            name="hypernet",
        )
        weight_heads, bias_heads = hypernet(cond)
        if self.num_final_heads == 1:
            return apply_generated_mlp(
                features,
                weight_heads,
                bias_heads,
                self.output_dims,
                class_ids,
                uniform_roster=uniform_roster,
                uniform_check=uniform_check,
                uniform_slot_classes=uniform_slot_classes,
                activation=self.activation,
            )
        return apply_generated_multihead_mlp(
            features,
            weight_heads,
            bias_heads,
            self.output_dims,
            class_ids,
            num_final_heads=self.num_final_heads,
            uniform_roster=uniform_roster,
            uniform_check=uniform_check,
            uniform_slot_classes=uniform_slot_classes,
            activation=self.activation,
        )


def make_frozen_dense_hypernetwork_params(
    template_params: Mapping[str, Mapping[str, jax.Array]],
    dense_kernels: Sequence[jax.Array],
    dense_biases: Sequence[jax.Array],
    *,
    hidden_depth: int,
) -> dict[str, dict[str, jax.Array]]:
    """Build hypernetwork parameters that emit a fixed shared Dense stack.

    Zeroes every hypernetwork kernel and hidden bias and sets each weight
    and bias output head's bias to the corresponding flattened ``Dense``
    kernel or bias. For any capability table, the hypernetwork then outputs
    the exact shared ``Dense`` parameters, enabling deterministic reduction
    checks against a shared-parameter baseline.

    Parameters
    ----------
    template_params : Mapping[str, Mapping[str, jax.Array]]
        Initialized parameter mapping for ``MLPHyperNetwork`` (the inner
        ``params`` mapping containing ``Dense_0``, ``Dense_1``, ...).
    dense_kernels : Sequence[jax.Array]
        Target ``Dense`` kernels, each of shape ``(fan_in, fan_out)``.
    dense_biases : Sequence[jax.Array]
        Target ``Dense`` biases, each of shape ``(fan_out,)``.
    hidden_depth : int
        Number of hidden layers in ``MLPHyperNetwork.hidden_dims``.

    Returns
    -------
    dict[str, dict[str, jax.Array]]
        New parameter dictionary with the same tree structure as
        ``template_params`` whose output matches ``(dense_kernels, dense_biases)``
        for every capability row.

    Raises
    ------
    ValueError
        If ``dense_kernels`` and ``dense_biases`` differ in length,
        ``hidden_depth < 0``, required output bias terms are missing, or
        output head shapes do not match the supplied Dense parameters.
    """
    if len(dense_kernels) != len(dense_biases) or len(dense_kernels) == 0:
        raise ValueError(
            "dense_kernels and dense_biases must be non-empty and equal length."
        )
    if hidden_depth < 0:
        raise ValueError(f"hidden_depth must be >= 0, got {hidden_depth!r}.")

    frozen: dict[str, dict[str, jax.Array]] = {
        key: {k: jnp.zeros_like(v) for k, v in layer_dict.items()}
        for key, layer_dict in template_params.items()
    }
    stride = 2 * (hidden_depth + 1)

    for layer_idx, (kernel, bias) in enumerate(
        zip(dense_kernels, dense_biases, strict=True)
    ):
        w_head_idx = layer_idx * stride + hidden_depth
        b_head_idx = layer_idx * stride + 2 * hidden_depth + 1
        w_key = f"Dense_{w_head_idx}"
        b_key = f"Dense_{b_head_idx}"
        w_layer = frozen.get(w_key)
        b_layer = frozen.get(b_key)
        if w_layer is None or "bias" not in w_layer:
            raise ValueError(
                f"Expected weight head {w_key!r} with bias enabled (use_bias=True)."
            )
        if b_layer is None or "bias" not in b_layer:
            raise ValueError(
                f"Expected bias head {b_key!r} with bias enabled (use_bias=True)."
            )
        flat_k = kernel.reshape(-1)
        flat_b = bias.reshape(-1)
        if w_layer["bias"].shape != flat_k.shape:
            raise ValueError(
                f"Weight head {w_key!r} bias shape {w_layer['bias'].shape} does not "
                f"match flattened kernel shape {flat_k.shape}."
            )
        if b_layer["bias"].shape != flat_b.shape:
            raise ValueError(
                f"Bias head {b_key!r} bias shape {b_layer['bias'].shape} does not "
                f"match bias shape {flat_b.shape}."
            )
        w_layer["bias"] = flat_k.astype(w_layer["bias"].dtype)
        b_layer["bias"] = flat_b.astype(b_layer["bias"].dtype)

    return frozen
