"""MIX's feature-wise gating module mixing four intention embeddings into one.

Ported from ``sypneiwski/Generalized-Intention-Modeling`` at commit
``0d9ad449`` (MIT License, ``mixers/nd_mixer.py``). Each embedding passes
through its own linear layer and LayerNorm, a shared linear scoring head
assigns softmax weights across embeddings per feature, and the weighted sum
forms the mixed embedding joined to the host policy and critic.

This module has no imports from ``marl_battlegrounds.core``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn  # pyright: ignore[reportMissingTypeStubs]
from jax import Array

from marl_battlegrounds.baselines.agent_models.networks import Linear

EXPERTS = 4
"""Number of intention embeddings mixed by ``MixGate``."""

_NORM_EPSILON = 1e-5


def gate_layer(recurrent: bool) -> str:
    """Return the host actor layer name holding ``MixGate``.

    Parameters
    ----------
    recurrent : bool
        True for recurrent actors (``"post_torso"``), False for feedforward
        actors (``"torso"``).

    Returns
    -------
    str
        Flax submodule name inside the actor parameter tree.
    """
    return "post_torso" if recurrent else "torso"


def mixed(
    parts: Sequence[Array],
    project: Callable[[int, Array], Array],
    normalize: Callable[[int, Array], Array],
    score: Callable[[Array], Array],
) -> Array:
    """Mix a sequence of ``(..., Z)`` embeddings using feature-wise softmax weights.

    Parameters
    ----------
    parts : Sequence[Array]
        Embeddings of identical shape ``(..., Z)``.
    project : Callable[[int, Array], Array]
        Per-expert linear projection ``project(i, part)``.
    normalize : Callable[[int, Array], Array]
        Per-expert LayerNorm ``normalize(i, projected)``.
    score : Callable[[Array], Array]
        Linear scorer mapping concatenated normalized embeddings ``(..., E*Z)``
        to unnormalized feature-wise scores ``(..., E*Z)``.

    Returns
    -------
    Array
        Mixed embedding of shape ``(..., Z)``.
    """
    rows = [normalize(i, project(i, part)) for i, part in enumerate(parts)]
    stacked = jnp.stack(rows, axis=-2)
    joined = stacked.reshape((*stacked.shape[:-2], -1))
    weights = jax.nn.softmax(score(joined).reshape(stacked.shape), axis=-2)
    return jnp.sum(weights * stacked, axis=-2)


class MixGate(nn.Module):
    """Feature-wise gating network mapping ``(..., 4*Z)`` embeddings to ``(..., Z)``."""

    @nn.compact
    def __call__(self, joined: Array) -> Array:
        """Mix four concatenated embeddings along the trailing axis."""
        size = joined.shape[-1] // EXPERTS

        def _project(index: int, part: Array) -> Array:
            return Linear(size, name=f"projection_{index}")(part)

        def _normalize(index: int, part: Array) -> Array:
            return nn.LayerNorm(
                epsilon=_NORM_EPSILON,
                use_fast_variance=False,
                name=f"norm_{index}",
            )(part)

        def _score(flat: Array) -> Array:
            return Linear(EXPERTS * size, name="scores")(flat)

        return mixed(
            jnp.split(joined, EXPERTS, axis=-1),
            _project,
            _normalize,
            _score,
        )
