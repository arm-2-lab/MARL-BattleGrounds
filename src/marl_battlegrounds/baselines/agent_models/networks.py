# The encoder and decoder follow uoe-agents/LIAM, under the following MIT terms.
# See docs/method_sources.md in the source repository for source identities
# and deliberate changes.
#
# MIT License
#
# Copyright (c) 2021 Autonomous Agents Research Group (University of Edinburgh)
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
"""Shared PyTorch-compatible neural layers for agent-modeling baselines.

``Linear``, ``LSTMCell``, and ``GRUCell`` implement PyTorch's gate equations,
two biases per gate, and uniform ``[-1/sqrt(fan_in), 1/sqrt(fan_in)]`` default
initialization. ``RecurrentEncoder`` and ``Decoder`` match the encoder-decoder
architecture that MIX reuses from ``uoe-agents/LIAM`` at commit ``8545b9e4``
(MIT License).

This module has no imports from ``marl_battlegrounds.core``.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import linen as nn  # pyright: ignore[reportMissingTypeStubs]
from jax import Array

from marl_battlegrounds.baselines.agent_models.interface import Tree


def _uniform(inputs: int) -> Callable[[Array, tuple[int, ...]], Array]:
    """Return PyTorch's default uniform initializer within ``+/- 1/sqrt(inputs)``."""

    def draw(key: Array, shape: tuple[int, ...]) -> Array:
        """Draw one weight array."""
        bound = inputs**-0.5
        return jax.random.uniform(key, shape, jnp.float32, -bound, bound)

    return draw


class Linear(nn.Module):
    """Linear layer with PyTorch's default uniform initialization.

    Parameters
    ----------
    size : int
        Output feature width.
    bias : bool, default=True
        Whether to add a learnable bias vector.
    fan_in : int, default=0
        Optional fan-in override for the uniform bound when this layer is one
        slice of a wider projection (``0`` uses ``x.shape[-1]``).
    """

    size: int
    bias: bool = True
    fan_in: int = 0

    @nn.compact
    def __call__(self, x: Array) -> Array:
        """Map ``(..., N)`` inputs to ``(..., size)`` outputs."""
        inputs = x.shape[-1]
        draw = _uniform(self.fan_in or inputs)
        outputs = x @ self.param("kernel", draw, (inputs, self.size))
        return (
            outputs + self.param("bias", draw, (self.size,)) if self.bias else outputs
        )


class _Cell(nn.Module):
    """Base class for PyTorch-exact two-bias recurrent cells."""

    size: int
    gates: int

    @staticmethod
    def step(
        memory: Tree, inward: Array, kernel: Array, bias: Array
    ) -> tuple[Tree, Array]:
        """Advance one step from pre-projected input gates ``inward``."""
        raise NotImplementedError

    @nn.compact
    def weights(self, inputs: int) -> tuple[Array, Array, Array, Array]:
        """Return ``(input_kernel, memory_kernel, input_bias, memory_bias)``."""
        width = self.gates * self.size
        draw = _uniform(self.size)
        shapes = {
            "input_kernel": (inputs, width),
            "memory_kernel": (self.size, width),
            "input_bias": (width,),
            "memory_bias": (width,),
        }
        made = [self.param(name, draw, shape) for name, shape in shapes.items()]
        return made[0], made[1], made[2], made[3]

    def __call__(self, memory: Tree, x: Array) -> tuple[Tree, Array]:
        """Run one step on ``(..., N)`` input ``x``."""
        into, back, b_into, b_back = self.weights(x.shape[-1])
        return self.step(memory, x @ into + b_into, back, b_back)

    def sequence(
        self, memory: Tree, x: Array, resets: Array, valid: Array
    ) -> tuple[Tree, Array]:
        """Scan ``(T, ..., N)`` steps with hoisted input GEMM and reset/valid masks.

        Parameters
        ----------
        memory : Tree
            Initial recurrent state matching ``x.shape[1:-1]``.
        x : Array
            Input sequence of shape ``(T, ..., N)``.
        resets : Array
            Bool ``(T, ...)`` episode-start flags (zero memory on valid resets).
        valid : Array
            Bool ``(T, ...)`` real-step flags (invalid steps preserve memory).

        Returns
        -------
        tuple[Tree, Array]
            Final memory state and ``(T, ..., size)`` hidden outputs.
        """
        into, back, b_into, b_back = self.weights(x.shape[-1])

        def one(old: Tree, row: tuple[Array, Array, Array]) -> tuple[Tree, Array]:
            """Advance one sequence step."""
            inward, starts, real = row

            def fresh(leaf: Array) -> Array:
                """Zero memory at a valid reset."""
                return jnp.where((starts & real)[..., None], 0.0, leaf)

            def keep(new: Array, leaf: Array) -> Array:
                """Preserve prior memory on invalid steps."""
                return jnp.where(real[..., None], new, leaf)

            after, output = self.step(jax.tree.map(fresh, old), inward, back, b_back)
            return jax.tree.map(keep, after, old), output

        return jax.lax.scan(one, memory, (x @ into + b_into, resets, valid))


class LSTMCell(_Cell):
    """PyTorch-exact LSTM cell with ``(cell, hidden)`` memory tuple."""

    gates: int = 4

    @staticmethod
    def step(
        memory: tuple[Array, Array], inward: Array, kernel: Array, bias: Array
    ) -> tuple[tuple[Array, Array], Array]:
        """Run one LSTM step in PyTorch ``(i, f, g, o)`` gate order."""
        cell, hidden = memory
        flat = inward + hidden @ kernel + bias
        i, f, g, o = jnp.split(flat, 4, axis=-1)
        cell = jax.nn.sigmoid(f) * cell + jax.nn.sigmoid(i) * jnp.tanh(g)
        hidden = jax.nn.sigmoid(o) * jnp.tanh(cell)
        return (cell, hidden), hidden


class GRUCell(_Cell):
    """PyTorch-exact GRU cell with ``(r, z, n)`` gate order."""

    gates: int = 3

    @staticmethod
    def step(
        memory: Array, inward: Array, kernel: Array, bias: Array
    ) -> tuple[Array, Array]:
        """Run one GRU step in PyTorch ``(r, z, n)`` gate order."""
        outward = memory @ kernel + bias
        r_in, z_in, n_in = jnp.split(inward, 3, axis=-1)
        r_out, z_out, n_out = jnp.split(outward, 3, axis=-1)
        reset = jax.nn.sigmoid(r_in + r_out)
        update = jax.nn.sigmoid(z_in + z_out)
        new = jnp.tanh(n_in + reset * n_out)
        memory = (1.0 - update) * new + update * memory
        return memory, memory


class RecurrentEncoder(nn.Module):
    """LSTM followed by a ReLU hidden layer and linear embedding projection.

    Parameters
    ----------
    hidden_size : int
        Width of the LSTM cell and intermediate ReLU layer.
    output_size : int
        Output embedding dimension.
    """

    hidden_size: int
    output_size: int

    @nn.compact
    def __call__(
        self,
        memory: tuple[Array, Array],
        features: Array,
        resets: Array,
        valid: Array,
    ) -> tuple[tuple[Array, Array], Array]:
        """Encode ``(T, ..., F)`` sequences with reset and valid masks."""
        cell = LSTMCell(self.hidden_size, name="lstm")
        memory, hidden = cell.sequence(memory, features, resets, valid)
        hidden = nn.relu(Linear(self.hidden_size, name="hidden")(hidden))
        outputs = Linear(self.output_size, name="embedding")(hidden)
        return memory, jnp.where(valid[..., None], outputs, 0.0)


class Decoder(nn.Module):
    """Three-layer MLP decoder (two ReLU hidden layers plus linear output).

    Parameters
    ----------
    hidden_size : int
        Width of both ReLU hidden layers.
    output_size : int
        Final linear output width.

    Notes
    -----
    ``losses.observation_loss`` reads the ``hidden`` method and ``layer_2``
    parameters directly to avoid materializing wide ``(T, E, A, S * O)`` tensors.
    """

    hidden_size: int
    output_size: int

    def setup(self) -> None:
        """Create layers ``layer_0``, ``layer_1``, and ``layer_2``."""
        sizes = (self.hidden_size, self.hidden_size, self.output_size)
        self.layer = [Linear(size) for size in sizes]

    def hidden(self, embedding: Array) -> Array:
        """Map ``(..., Z)`` embeddings to ``(..., hidden_size)`` pre-output features."""
        for layer in self.layer[:2]:
            embedding = nn.relu(layer(embedding))
        return embedding

    def __call__(self, embedding: Array) -> Array:
        """Map ``(..., Z)`` embeddings to ``(..., output_size)`` predictions."""
        return self.layer[2](self.hidden(embedding))
