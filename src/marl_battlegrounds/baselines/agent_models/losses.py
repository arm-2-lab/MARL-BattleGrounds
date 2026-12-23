# The losses follow sypneiwski/Generalized-Intention-Modeling, under the following
# MIT terms.
# See docs/method_sources.md in the source repository for source identities
# and deliberate changes.
#
# MIT License
#
# Copyright (c) 2026 Mateusz Odrowaz-Sypniewski, Jasmine Bayrooti, Ajay Shankar,
# Amanda Prorok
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
"""Shared observation and action modeling losses for MIX.

They give the values of ``sypneiwski/Generalized-Intention-Modeling`` at commit
``0d9ad449`` (MIT License), computed without its wide output arrays.

Both losses sum errors across modeled agents and feature dimensions, then
average over active sample rows. Dimensions (slots, actions, observation width)
are read dynamically from the input arrays so this module has no imports from
``marl_battlegrounds.core``.
"""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp
from jax import Array

from marl_battlegrounds.baselines.agent_models.interface import Tree
from marl_battlegrounds.baselines.agent_models.networks import Decoder


def mean_over(values: Array, samples: Array) -> Array:
    """Sum ``values`` over trailing axes and average over ``samples``.

    Parameters
    ----------
    values : Array
        Per-row values of shape ``(*samples.shape, ...)``.
    samples : Array
        Boolean sample mask.

    Returns
    -------
    Array
        Scalar average over active sample rows, or ``0.0`` when none are active.
    """
    summed = jnp.sum(values, axis=tuple(range(samples.ndim, values.ndim)))
    return jnp.sum(jnp.where(samples, summed, 0.0)) / jnp.maximum(jnp.sum(samples), 1)


def observation_loss(
    decoder: Decoder,
    weights: Tree,
    embeddings: Array,
    observations: Array,
    modeled: Array,
    samples: Array,
) -> Array:
    """Compute half squared error of modeled agents' observations via Gram trick.

    Parameters
    ----------
    decoder : Decoder
        Three-layer ``Decoder`` mapping ``(..., Z)`` to ``(..., S * O)``.
    weights : Tree
        Flax parameter tree for ``decoder``.
    embeddings : Array
        Float32 ``(T, E, A, Z)`` encoder features.
    observations : Array
        Float32 ``(T, E, S, O)`` target observations shared by a game's agents.
    modeled : Array
        Bool ``(T, E, A, S)`` mask of slots each agent predicts.
    samples : Array
        Bool ``(T, E, A)`` mask of active learning rows.

    Returns
    -------
    Array
        Scalar half squared error summed over modeled slots and observation
        features, averaged over active sample rows (``0.0`` when none exist).

    Notes
    -----
    Never materializes the wide ``(T, E, A, S * O)`` output tensor: expands
    ``|W h - y|^2 = <W^T W, sum h h^T> - 2 <W^T y, sum h> + |y|^2`` per slot.
    """
    layer = weights["params"]["layer_2"]
    hidden = cast(Array, decoder.apply(weights, embeddings, method="hidden"))
    ones = jnp.ones((*hidden.shape[:-1], 1), hidden.dtype)
    rows = jnp.concatenate((hidden, ones), axis=-1)
    rows = rows.reshape(-1, *rows.shape[2:])
    steps, agents = rows.shape[:2]
    slots, width = observations.shape[-2:]
    target = observations.reshape(steps, slots, width)
    counted = (modeled & samples[..., None]).reshape(steps, agents, -1)
    counted = counted.astype(rows.dtype)
    by_slot = jnp.concatenate((layer["kernel"], layer["bias"][None])).reshape(
        -1, slots, width
    )
    together = jnp.einsum("nas,nah->nsh", counted, rows)
    spread = jnp.einsum("nas,nah,naj->shj", counted, rows, rows)
    gram = jnp.einsum("hsk,jsk->shj", by_slot, by_slot)
    reading = jnp.einsum("nsk,hsk->nsh", target, by_slot)
    squares = jnp.sum(jnp.square(target), axis=-1) * jnp.sum(counted, axis=1)
    total = jnp.sum(gram * spread) - 2.0 * jnp.sum(reading * together)
    return 0.5 * (total + jnp.sum(squares)) / jnp.maximum(jnp.sum(samples), 1)


def action_loss(logits: Array, actions: Array, modeled: Array, samples: Array) -> Array:
    """Compute cross-entropy of modeled agents' categorical actions.

    Parameters
    ----------
    logits : Array
        Float32 ``(T, E, A, S * N)`` action logits for every slot.
    actions : Array
        Int32 ``(T, E, S)`` taken action indices.
    modeled : Array
        Bool ``(T, E, A, S)`` mask of modeled slots per agent.
    samples : Array
        Bool ``(T, E, A)`` mask of active learning rows.

    Returns
    -------
    Array
        Scalar cross-entropy summed over modeled slots and averaged over
        active sample rows (``0.0`` when none exist).
    """
    slots = actions.shape[-1]
    by_agent = logits.reshape(*samples.shape, slots, logits.shape[-1] // slots)
    taken = jnp.broadcast_to(actions[:, :, None], modeled.shape)
    log_probs = jnp.take_along_axis(
        jax.nn.log_softmax(by_agent, axis=-1), taken[..., None], axis=-1
    )[..., 0]
    return -mean_over(jnp.where(modeled, log_probs, 0.0), samples)
