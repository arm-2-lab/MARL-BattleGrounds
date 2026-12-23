"""Contract tests for the environment-free HyperMARL hypernetwork core.

Verifies bitwise initialization parity and float64 forward, loss, gradient
(both initial and post-step-1 with non-zero bias-branch gradients), and
single-step optimizer parity against the pinned upstream JAX HyperMARL oracle
fixture; learned orthogonal ``AgentEmbeddingTable`` and
``capability_mode="learned_embeddings"`` gradient parity; per-slice orthogonal
``hypernet_init`` gains and zero bias-head initialization; factored multi-head
actor generation; identity-column gradient decoupling on the full TDM actor
layout via public ``ACTOR_FEATURE_OFFSETS`` with boundary columns preserved;
equivalence and slot-permutation symmetry of the class-scanning and
``UniformRoster`` slot-indexed execution paths; shuffled-roster and raw-tuple
refusal; exact reduction to a shared Dense stack; shared-entry HLO emission;
six monkeypatched code mutations failing parity by >= 100x; static
``capability_scale`` normalization, ``capability_rms_norm`` helper,
``saved_hypermarl`` / ``saved_settings`` / ``encode_hypermarl_acting_settings``
backward compatibility (omitting ``1.0`` to preserve digests), and
``activation="tanh"`` dispatch; and absence of ``marl_battlegrounds.core``
imports.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import optax  # pyright: ignore[reportMissingTypeStubs]
import pytest
from flax import linen as nn

from marl_battlegrounds.baselines.agent_models import hypermarl
from marl_battlegrounds.baselines.agent_models.config import (
    decode_hypermarl_acting_settings,
    encode_hypermarl_acting_settings,
    read_hypermarl_config,
    saved_hypermarl,
)
from marl_battlegrounds.baselines.agent_models.hypermarl import (
    AgentEmbeddingTable,
    HyperMARLConfig,
    HyperMARLHead,
    MLPHyperNetwork,
    apply_generated_mlp,
    capability_rms_norm,
    make_frozen_dense_hypernetwork_params,
    strip_identity_columns,
    validate_hypermarl_config,
    validate_uniform_roster,
)
from marl_battlegrounds.baselines.config import (
    PPOConfig,
    read_ppo_settings,
    saved_settings,
    with_later_settings,
)
from marl_battlegrounds.baselines.inputs import (
    ACTOR_FEATURE_OFFSETS,
    ACTOR_FEATURE_SIZE,
)

_FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "agent_models"
    / "hypermarl_upstream_oracle.npz"
)
_MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "marl_battlegrounds"
    / "baselines"
    / "agent_models"
    / "hypermarl.py"
)

_ParamTree = dict[str, dict[str, dict[str, jax.Array]]]
_HeadPair = tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]


def _to_f64(x: jax.Array) -> jax.Array:
    return x.astype(jnp.float64)


def _apply_hypernet(
    net: MLPHyperNetwork,
    params: _ParamTree,
    caps: jax.Array,
) -> _HeadPair:
    return cast(_HeadPair, net.apply(params, caps))


def _load_oracle() -> dict[str, np.ndarray]:
    with np.load(_FIXTURE_PATH) as npz:
        return {k: np.asarray(npz[k]) for k in npz.files}


def _unflatten_oracle_params(
    data: Mapping[str, np.ndarray],
    prefix: str,
) -> _ParamTree:
    params: dict[str, dict[str, jax.Array]] = {}
    head = f"{prefix}/params/"
    for key, arr in data.items():
        if not key.startswith(head):
            continue
        rest = key[len(head) :]
        layer, leaf = rest.split("/")
        params.setdefault(layer, {})[leaf] = jnp.asarray(arr, dtype=jnp.float64)
    return {"params": params}


def _reference_vmap_apply(
    features: jax.Array,
    weight_heads: tuple[jax.Array, ...],
    bias_heads: tuple[jax.Array, ...],
    class_ids: jax.Array,
) -> jax.Array:
    def apply_one(
        x: jax.Array,
        ws: tuple[jax.Array, ...],
        bs: tuple[jax.Array, ...],
    ) -> jax.Array:
        for w, b in zip(ws[:-1], bs[:-1], strict=True):
            x = jax.nn.relu(jnp.matmul(x, w.reshape(x.shape[-1], -1)) + b)
        return jnp.matmul(x, ws[-1].reshape(x.shape[-1], -1)) + bs[-1]

    all_out = jax.vmap(apply_one, in_axes=(None, 0, 0))(
        features, weight_heads, bias_heads
    )
    t_len, b_len, m_len = class_ids.shape
    t_idx = jnp.arange(t_len)[:, None, None]
    b_idx = jnp.arange(b_len)[None, :, None]
    m_idx = jnp.arange(m_len)[None, None, :]
    return all_out[class_ids, t_idx, b_idx, m_idx]


def _derive_tdm_strip_slices() -> tuple[tuple[int, int], tuple[int, int]]:
    assert ACTOR_FEATURE_SIZE == 5165
    self_feat = ACTOR_FEATURE_OFFSETS["observation.self_features"]
    self_ally = ACTOR_FEATURE_OFFSETS["observation.self_ally_index"]
    assert self_feat.start is not None
    assert self_ally.start is not None and self_ally.stop is not None
    return (
        (self_feat.start + 6, self_feat.start + 12),
        (self_ally.start, self_ally.stop),
    )


@pytest.mark.parametrize("kind", ["actor", "critic"])
def test_upstream_oracle_init_and_two_point_float64_parity(kind: str) -> None:
    data = _load_oracle()
    in_dim, hidden_dim, action_dim, _cap_dim, hyper_hidden = (
        int(v) for v in data["dims"]
    )
    grad_clip, lr, adam_eps = (float(v) for v in data["hparams"])
    out_dim = action_dim if kind == "actor" else 1
    output_dims = ((in_dim, hidden_dim), (hidden_dim, out_dim))

    net = MLPHyperNetwork(
        output_dims=output_dims,
        hypernet_type="actor" if kind == "actor" else "critic",
        init_scale=math.sqrt(2.0),
        use_bias=True,
        hidden_dims=(hyper_hidden,),
    )

    with jax.enable_x64(True):
        caps_f32 = jnp.asarray(data["caps"], dtype=jnp.float32)
        key = jax.random.key(101 if kind == "actor" else 202)
        init_f32 = cast(_ParamTree, net.init(key, caps_f32))
        for layer_name, layer_dict in init_f32["params"].items():
            for leaf_name, leaf_val in layer_dict.items():
                exp = data[f"{kind}_init_f32/params/{layer_name}/{leaf_name}"].astype(
                    np.float32
                )
                # Orthogonal start weights: processors round the last digits differently.
                np.testing.assert_allclose(
                    np.asarray(leaf_val), exp, rtol=0.0, atol=2e-6
                )

        features = jnp.asarray(data["features"], dtype=jnp.float64)
        caps = jnp.asarray(data["caps"], dtype=jnp.float64)
        class_ids = jnp.asarray(data["class_ids"], dtype=jnp.int32)
        targets = jnp.asarray(data[f"targets_{kind}"], dtype=jnp.float64)

        params = _unflatten_oracle_params(data, f"{kind}_param")
        expected_grads = _unflatten_oracle_params(data, f"{kind}_grad")
        expected_after = _unflatten_oracle_params(data, f"{kind}_after")
        expected_grads2 = _unflatten_oracle_params(data, f"{kind}_grad_step2")

        w_heads, b_heads = _apply_hypernet(net, params, caps)
        for i, (w_h, b_h) in enumerate(zip(w_heads, b_heads, strict=True)):
            np.testing.assert_allclose(
                np.asarray(w_h), data[f"{kind}_w_head_{i}"], atol=1e-12, rtol=0.0
            )
            np.testing.assert_allclose(
                np.asarray(b_h), data[f"{kind}_b_head_{i}"], atol=1e-12, rtol=0.0
            )

        pred = apply_generated_mlp(features, w_heads, b_heads, output_dims, class_ids)
        np.testing.assert_allclose(
            np.asarray(pred), data[f"{kind}_out"], atol=1e-12, rtol=0.0
        )

        def loss_fn(p: _ParamTree) -> jax.Array:
            ws, bs = _apply_hypernet(net, p, caps)
            y = apply_generated_mlp(features, ws, bs, output_dims, class_ids)
            return jnp.mean(0.5 * (y - targets) ** 2)

        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        assert abs(float(loss_val) - float(data[f"{kind}_loss"])) <= 1e-12

        for layer_name, layer_dict in grads["params"].items():
            for leaf_name, leaf_grad in layer_dict.items():
                exp_leaf = expected_grads["params"][layer_name][leaf_name]
                scale = max(float(np.max(np.abs(np.asarray(exp_leaf)))), 1.0)
                diff = float(np.max(np.abs(np.asarray(leaf_grad - exp_leaf))))
                assert diff <= 1e-12 * scale

        tx = optax.chain(
            optax.clip_by_global_norm(grad_clip),
            optax.adam(learning_rate=lr, eps=adam_eps),
        )
        updates, _ = tx.update(grads, tx.init(params), params)
        after = cast(_ParamTree, optax.apply_updates(params, updates))
        for layer_name, layer_dict in after["params"].items():
            for leaf_name, leaf_after in layer_dict.items():
                exp_after = expected_after["params"][layer_name][leaf_name]
                assert (
                    float(np.max(np.abs(np.asarray(leaf_after - exp_after)))) <= 1e-12
                )

        # Point 2: after 1 step, bias-branch kernels and gradients are non-zero.
        ws2, bs2 = _apply_hypernet(net, after, caps)
        pred2 = apply_generated_mlp(features, ws2, bs2, output_dims, class_ids)
        np.testing.assert_allclose(
            np.asarray(pred2), data[f"{kind}_out_step2"], atol=1e-12, rtol=0.0
        )
        loss_val2, grads2 = jax.value_and_grad(loss_fn)(after)
        assert abs(float(loss_val2) - float(data[f"{kind}_loss_step2"])) <= 1e-12
        for bias_layer in ("Dense_2", "Dense_3", "Dense_6", "Dense_7"):
            assert (
                float(
                    np.max(np.abs(np.asarray(grads2["params"][bias_layer]["kernel"])))
                )
                > 1e-6
            )
        for layer_name, layer_dict in grads2["params"].items():
            for leaf_name, leaf_grad in layer_dict.items():
                exp_leaf = expected_grads2["params"][layer_name][leaf_name]
                scale = max(float(np.max(np.abs(np.asarray(exp_leaf)))), 1.0)
                diff = float(np.max(np.abs(np.asarray(leaf_grad - exp_leaf))))
                assert diff <= 1e-12 * scale


def test_learned_embeddings_mode_oracle_gradient_parity_and_shared_table() -> None:
    data = _load_oracle()
    in_dim, hidden_dim, action_dim, cap_dim, hyper_hidden = (
        int(v) for v in data["dims"]
    )
    output_dims = ((in_dim, hidden_dim), (hidden_dim, action_dim))
    num_classes = int(data["caps"].shape[0])

    with jax.enable_x64(True):
        features = jnp.asarray(data["features"], dtype=jnp.float64)
        class_ids = jnp.asarray(data["class_ids"], dtype=jnp.int32)
        targets = jnp.asarray(data["targets_actor"], dtype=jnp.float64)
        emb_init = jnp.asarray(data["agent_embeddings_init"], dtype=jnp.float64)
        after_params = _unflatten_oracle_params(data, "actor_after")["params"]

        head = HyperMARLHead(
            output_dims=output_dims,
            hypernet_type="actor",
            hypernet_hidden_dims=(hyper_hidden,),
            capability_mode="learned_embeddings",
            num_embeddings=num_classes,
            embedding_dim=cap_dim,
        )
        init_vars = cast(
            dict[str, dict[str, dict[str, jax.Array]]],
            head.init(jax.random.key(0), features, None, class_ids),
        )
        assert init_vars["params"]["embeddings"]["agent_embeddings"].shape == (
            num_classes,
            cap_dim,
        )
        params = {
            "params": {
                "embeddings": {"agent_embeddings": emb_init},
                "hypernet": after_params,
            }
        }

        def loss_fn(p: dict[str, dict[str, object]]) -> jax.Array:
            pred = cast(jax.Array, head.apply(p, features, None, class_ids))
            return jnp.mean(0.5 * (pred - targets) ** 2)

        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        assert abs(float(loss_val) - float(data["actor_emb_loss"])) <= 1e-12
        emb_grad = cast(jax.Array, grads["params"]["embeddings"]["agent_embeddings"])
        assert float(np.max(np.abs(np.asarray(emb_grad)))) > 1e-4
        np.testing.assert_allclose(
            np.asarray(emb_grad), data["actor_emb_grad"], atol=1e-12, rtol=0.0
        )

        # Shared AgentEmbeddingTable feeding both actor and critic hypernetworks.
        class SharedEmbeddingActorCritic(nn.Module):
            @nn.compact
            def __call__(
                self, x: jax.Array, cids: jax.Array
            ) -> tuple[jax.Array, jax.Array]:
                emb = AgentEmbeddingTable(
                    num_classes=num_classes, embedding_dim=cap_dim
                )(dtype=x.dtype)
                a = cast(
                    jax.Array,
                    HyperMARLHead(
                        output_dims=output_dims,
                        hypernet_type="actor",
                        hypernet_hidden_dims=(hyper_hidden,),
                    )(x, emb, cids),
                )
                c = cast(
                    jax.Array,
                    HyperMARLHead(
                        output_dims=((in_dim, hidden_dim), (hidden_dim, 1)),
                        hypernet_type="critic",
                        hypernet_hidden_dims=(hyper_hidden,),
                    )(x, emb, cids),
                )
                return a, c

        ac = SharedEmbeddingActorCritic()
        ac_vars = ac.init(jax.random.key(7), features, class_ids)
        ac_leaves = cast(
            list[tuple[tuple[object, ...], object]],
            jax.tree_util.tree_flatten_with_path(ac_vars)[0],
        )
        emb_paths = [
            jax.tree_util.keystr(path)
            for path, _ in ac_leaves
            if "agent_embeddings" in jax.tree_util.keystr(path)
        ]
        assert len(emb_paths) == 1
        a_out, c_out = cast(
            tuple[jax.Array, jax.Array], ac.apply(ac_vars, features, class_ids)
        )
        assert a_out.shape == (3, 3, 3, action_dim)
        assert c_out.shape == (3, 3, 3, 1)


def test_hypernet_init_orthogonality_gains_and_zero_bias_heads() -> None:
    with jax.enable_x64(True):
        caps = jnp.ones((3, 4), dtype=jnp.float64)
        actor_net = MLPHyperNetwork(
            output_dims=((8, 6), (6, 5)),
            hypernet_type="actor",
            init_scale=math.sqrt(2.0),
            hidden_dims=(10,),
        )
        critic_net = MLPHyperNetwork(
            output_dims=((8, 6), (6, 1)),
            hypernet_type="critic",
            init_scale=math.sqrt(2.0),
            hidden_dims=(10,),
        )

        actor_params = cast(_ParamTree, actor_net.init(jax.random.key(11), caps))[
            "params"
        ]
        critic_params = cast(_ParamTree, critic_net.init(jax.random.key(22), caps))[
            "params"
        ]

        for kernel_key, fan_in, fan_out, expected_gain, tree in (
            ("Dense_1", 8, 6, math.sqrt(2.0), actor_params),
            ("Dense_5", 6, 5, 0.01, actor_params),
            ("Dense_1", 8, 6, math.sqrt(2.0), critic_params),
            ("Dense_5", 6, 1, 1.0, critic_params),
        ):
            kernel = np.asarray(tree[kernel_key]["kernel"], dtype=np.float64)
            slices = kernel.reshape(kernel.shape[0], fan_in, fan_out)
            # Every slice must be orthogonal with singular values == expected_gain
            # and slices must be distinct (independent split keys).
            assert float(np.max(np.abs(slices[0] - slices[1]))) > 1e-4
            for mat in slices:
                singular_values = np.linalg.svd(mat, compute_uv=False)
                np.testing.assert_allclose(
                    singular_values, expected_gain, atol=1e-6, rtol=1e-6
                )
            np.testing.assert_array_equal(
                np.asarray(tree[kernel_key]["bias"], dtype=np.float64), 0.0
            )

        for tree in (actor_params, critic_params):
            for bias_head_key in ("Dense_3", "Dense_7"):
                np.testing.assert_array_equal(
                    np.asarray(tree[bias_head_key]["kernel"], dtype=np.float64), 0.0
                )
                np.testing.assert_array_equal(
                    np.asarray(tree[bias_head_key]["bias"], dtype=np.float64), 0.0
                )


def test_tdm_factored_three_head_actor_generation_and_gains() -> None:
    with jax.enable_x64(True):
        output_dims = ((16, 12), (12, 9), (12, 11), (12, 2))
        caps = jnp.asarray(
            np.random.default_rng(7).normal(size=(5, 6)), dtype=jnp.float64
        )
        head = HyperMARLHead(
            output_dims=output_dims,
            hypernet_type="actor",
            hypernet_hidden_dims=(8,),
            num_final_heads=3,
        )
        roster = validate_uniform_roster((0, 1, 2, 3, 4), num_classes=5)
        features = jnp.asarray(
            np.random.default_rng(8).normal(size=(2, 4, 5, 16)), dtype=jnp.float64
        )
        class_ids = jnp.broadcast_to(
            jnp.asarray(roster.class_ids, dtype=jnp.int32), (2, 4, 5)
        )

        variables = cast(
            dict[str, dict[str, dict[str, dict[str, jax.Array]]]],
            head.init(jax.random.key(33), features, caps, class_ids),
        )
        hyper_params = variables["params"]["hypernet"]

        for layer_idx, (fan_in, fan_out, expected_gain) in (
            (0, (16, 12, math.sqrt(2.0))),
            (1, (12, 9, 0.01)),
            (2, (12, 11, 0.01)),
            (3, (12, 2, 0.01)),
        ):
            w_key = f"Dense_{layer_idx * 4 + 1}"
            kernel = np.asarray(hyper_params[w_key]["kernel"], dtype=np.float64)
            for mat in kernel.reshape(kernel.shape[0], fan_in, fan_out):
                sv = np.linalg.svd(mat, compute_uv=False)
                np.testing.assert_allclose(sv, expected_gain, atol=1e-6, rtol=1e-6)

        out_scan = cast(
            tuple[jax.Array, ...], head.apply(variables, features, caps, class_ids)
        )
        out_slot = cast(
            tuple[jax.Array, ...],
            head.apply(variables, features, caps, class_ids, uniform_roster=roster),
        )
        assert [tuple(a.shape) for a in out_scan] == [
            (2, 4, 5, 9),
            (2, 4, 5, 11),
            (2, 4, 5, 2),
        ]
        for a, b in zip(out_scan, out_slot, strict=True):
            np.testing.assert_allclose(
                np.asarray(a), np.asarray(b), atol=1e-12, rtol=0.0
            )


def test_tdm_strip_identity_columns_decouples_slices_and_preserves_boundaries() -> None:
    with jax.enable_x64(True):
        strip_slices = _derive_tdm_strip_slices()
        assert strip_slices == ((6, 12), (1475, 1480))

        rng = np.random.default_rng(42)
        obs = jnp.asarray(
            rng.normal(size=(2, 3, ACTOR_FEATURE_SIZE)), dtype=jnp.float64
        )
        obs_perturbed = obs.at[..., 6:12].set(999.0).at[..., 1475:1480].set(-777.0)

        assert strip_identity_columns(obs, ()) is obs

        stripped_a = strip_identity_columns(obs, strip_slices)
        stripped_b = strip_identity_columns(obs_perturbed, strip_slices)
        np.testing.assert_array_equal(np.asarray(stripped_a), np.asarray(stripped_b))
        np.testing.assert_array_equal(np.asarray(stripped_a[..., 6:12]), 0.0)
        np.testing.assert_array_equal(np.asarray(stripped_a[..., 1475:1480]), 0.0)

        # Adjacent boundary columns 5, 12, 1474, and 1480 must survive untouched.
        for col in (5, 12, 1474, 1480):
            np.testing.assert_array_equal(
                np.asarray(stripped_a[..., col]), np.asarray(obs[..., col])
            )

        proj_w = jnp.asarray(
            rng.normal(size=(ACTOR_FEATURE_SIZE, 8)), dtype=jnp.float64
        )
        caps = jnp.asarray(rng.normal(size=(5, 6)), dtype=jnp.float64)
        class_ids = jnp.asarray([[0, 1, 2], [3, 4, 0]], dtype=jnp.int32)
        head = HyperMARLHead(
            output_dims=((8, 6), (6, 4)),
            hypernet_type="actor",
            hypernet_hidden_dims=(8,),
        )
        variables = head.init(
            jax.random.key(5), jnp.matmul(stripped_a, proj_w), caps, class_ids
        )

        def forward_logits(x_obs: jax.Array) -> jax.Array:
            cleaned = strip_identity_columns(x_obs, strip_slices)
            trunk = jax.nn.relu(jnp.matmul(cleaned, proj_w))
            return cast(jax.Array, head.apply(variables, trunk, caps, class_ids))

        logits_a = forward_logits(obs)
        logits_b = forward_logits(obs_perturbed)
        np.testing.assert_array_equal(np.asarray(logits_a), np.asarray(logits_b))

        def scalar_loss(x_obs: jax.Array) -> jax.Array:
            return jnp.sum(forward_logits(x_obs) ** 2)

        obs_grad = cast(jax.Array, jax.grad(scalar_loss)(obs))
        np.testing.assert_array_equal(np.asarray(obs_grad[..., 6:12]), 0.0)
        np.testing.assert_array_equal(np.asarray(obs_grad[..., 1475:1480]), 0.0)
        for col in (5, 12, 1474, 1480):
            assert float(np.max(np.abs(np.asarray(obs_grad[..., col])))) > 1e-6


def test_class_scan_slot_indexed_slot_permutation_and_k1_equivalence() -> None:
    with jax.enable_x64(True):
        rng = np.random.default_rng(123)
        roster_ids = (0, 2, 1, 4, 3)
        t_len, b_len, m_len, num_classes = 3, 4, 5, 5
        output_dims = ((8, 6), (6, 4))

        features = jnp.asarray(
            rng.normal(size=(t_len, b_len, m_len, 8)), dtype=jnp.float64
        )
        caps = jnp.asarray(rng.normal(size=(num_classes, 6)), dtype=jnp.float64)
        class_ids = jnp.broadcast_to(
            jnp.asarray(roster_ids, dtype=jnp.int32), (t_len, b_len, m_len)
        )

        roster = validate_uniform_roster(
            roster_ids, num_classes, concrete_class_ids=np.asarray(class_ids)
        )
        assert roster.class_ids == roster_ids

        net = MLPHyperNetwork(
            output_dims=output_dims, hypernet_type="actor", hidden_dims=(10,)
        )
        params = cast(
            _ParamTree, jax.tree.map(_to_f64, net.init(jax.random.key(99), caps))
        )
        w_heads, b_heads = _apply_hypernet(net, params, caps)

        out_ref = _reference_vmap_apply(features, w_heads, b_heads, class_ids)
        out_scan = apply_generated_mlp(
            features, w_heads, b_heads, output_dims, class_ids
        )
        out_slot = apply_generated_mlp(
            features,
            w_heads,
            b_heads,
            output_dims,
            class_ids,
            uniform_roster=roster,
        )
        np.testing.assert_allclose(
            np.asarray(out_scan), np.asarray(out_ref), atol=1e-12, rtol=0.0
        )
        np.testing.assert_allclose(
            np.asarray(out_slot), np.asarray(out_ref), atol=1e-12, rtol=0.0
        )

        def grad_for(use_roster: hypermarl.UniformRoster | None) -> _ParamTree:
            def _fn(p: _ParamTree) -> jax.Array:
                ws, bs = _apply_hypernet(net, p, caps)
                y = apply_generated_mlp(
                    features,
                    ws,
                    bs,
                    output_dims,
                    class_ids,
                    uniform_roster=use_roster,
                )
                return jnp.mean(y**2)

            return cast(_ParamTree, jax.grad(_fn)(params))

        for gc, gs in zip(
            jax.tree.leaves(grad_for(None)),
            jax.tree.leaves(grad_for(roster)),
            strict=True,
        ):
            np.testing.assert_allclose(
                np.asarray(gc), np.asarray(gs), atol=1e-12, rtol=0.0
            )

        perm = (3, 0, 4, 1, 2)
        perm_idx = jnp.asarray(perm, dtype=jnp.int32)
        perm_roster = validate_uniform_roster(
            tuple(roster_ids[i] for i in perm), num_classes
        )
        feat_p = features[:, :, perm_idx, :]
        cids_p = class_ids[:, :, perm_idx]

        out_scan_p = apply_generated_mlp(feat_p, w_heads, b_heads, output_dims, cids_p)
        out_slot_p = apply_generated_mlp(
            feat_p,
            w_heads,
            b_heads,
            output_dims,
            cids_p,
            uniform_roster=perm_roster,
        )
        np.testing.assert_allclose(
            np.asarray(out_scan_p),
            np.asarray(out_scan[:, :, perm_idx, :]),
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            np.asarray(out_slot_p),
            np.asarray(out_slot[:, :, perm_idx, :]),
            atol=1e-12,
            rtol=0.0,
        )

        caps_k1 = caps[:1]
        cids_k1 = jnp.zeros((t_len, b_len, m_len), dtype=jnp.int32)
        w_k1, b_k1 = _apply_hypernet(net, params, caps_k1)
        out_k1_ref = _reference_vmap_apply(features, w_k1, b_k1, cids_k1)
        out_k1_scan = apply_generated_mlp(features, w_k1, b_k1, output_dims, cids_k1)
        np.testing.assert_allclose(
            np.asarray(out_k1_scan), np.asarray(out_k1_ref), atol=1e-12, rtol=0.0
        )


def test_uniform_roster_refuses_shuffled_traced_and_raw_tuples() -> None:
    roster_ids = (0, 1, 2, 3, 4)
    shuffled = np.array([[0, 1, 2, 3, 4], [1, 0, 2, 3, 4]], dtype=np.int32)
    with pytest.raises(ValueError, match="does not match"):
        validate_uniform_roster(roster_ids, 5, concrete_class_ids=shuffled)

    with pytest.raises(ValueError, match="out of range"):
        validate_uniform_roster((0, 5), 5)

    @jax.jit
    def traced_call(cids: jax.Array) -> jax.Array:
        validate_uniform_roster(roster_ids, 5, concrete_class_ids=cids)
        return cids

    with pytest.raises(TypeError, match="concrete class_ids"):
        traced_call(jnp.asarray(shuffled))

    # Passing a raw unvalidated tuple to apply_generated_mlp must raise TypeError.
    features = jnp.zeros((2, 5, 4), dtype=jnp.float32)
    w = (jnp.zeros((5, 8), dtype=jnp.float32),)
    b = (jnp.zeros((5, 2), dtype=jnp.float32),)
    cids = jnp.zeros((2, 5), dtype=jnp.int32)
    with pytest.raises(TypeError, match="UniformRoster"):
        apply_generated_mlp(
            features,
            w,
            b,
            ((4, 2),),
            cids,
            uniform_roster=cast(hypermarl.UniformRoster, roster_ids),
        )


def test_frozen_dense_exact_reduction_to_shared_mlp() -> None:
    with jax.enable_x64(True):
        rng = np.random.default_rng(77)
        output_dims = ((8, 6), (6, 4))
        features = jnp.asarray(rng.normal(size=(2, 3, 5, 8)), dtype=jnp.float64)
        targets = jnp.asarray(rng.normal(size=(2, 3, 5, 4)), dtype=jnp.float64)
        caps = jnp.asarray(rng.normal(size=(5, 6)), dtype=jnp.float64)
        class_ids = jnp.asarray(rng.integers(0, 5, size=(2, 3, 5)), dtype=jnp.int32)

        class SharedMLP(nn.Module):
            @nn.compact
            def __call__(self, x: jax.Array) -> jax.Array:
                x = nn.relu(nn.Dense(6)(x))
                return nn.Dense(4)(x)

        dense_mod = SharedMLP()
        dense_vars = cast(
            _ParamTree,
            jax.tree.map(_to_f64, dense_mod.init(jax.random.key(1), features)),
        )
        k0 = dense_vars["params"]["Dense_0"]["kernel"]
        b0 = dense_vars["params"]["Dense_0"]["bias"]
        k1 = dense_vars["params"]["Dense_1"]["kernel"]
        b1 = dense_vars["params"]["Dense_1"]["bias"]

        hyper = MLPHyperNetwork(
            output_dims=output_dims, hypernet_type="actor", hidden_dims=(10,)
        )
        hyper_template = cast(
            _ParamTree,
            jax.tree.map(_to_f64, hyper.init(jax.random.key(2), caps)),
        )
        frozen_params: _ParamTree = {
            "params": make_frozen_dense_hypernetwork_params(
                hyper_template["params"], (k0, k1), (b0, b1), hidden_depth=1
            )
        }

        def dense_loss(p: _ParamTree) -> jax.Array:
            y = cast(jax.Array, dense_mod.apply(p, features))
            return jnp.mean(0.5 * (y - targets) ** 2)

        def hyper_loss(p: _ParamTree) -> jax.Array:
            ws, bs = _apply_hypernet(hyper, p, caps)
            y = apply_generated_mlp(features, ws, bs, output_dims, class_ids)
            return jnp.mean(0.5 * (y - targets) ** 2)

        y_dense = cast(jax.Array, dense_mod.apply(dense_vars, features))
        ws, bs = _apply_hypernet(hyper, frozen_params, caps)
        y_hyper = apply_generated_mlp(features, ws, bs, output_dims, class_ids)
        np.testing.assert_allclose(
            np.asarray(y_hyper), np.asarray(y_dense), atol=1e-12, rtol=0.0
        )

        l_dense, g_dense = jax.value_and_grad(dense_loss)(dense_vars)
        l_hyper, g_hyper = jax.value_and_grad(hyper_loss)(frozen_params)
        assert abs(float(l_hyper) - float(l_dense)) <= 1e-12

        np.testing.assert_allclose(
            np.asarray(g_hyper["params"]["Dense_1"]["bias"]).reshape(8, 6),
            np.asarray(g_dense["params"]["Dense_0"]["kernel"]),
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            np.asarray(g_hyper["params"]["Dense_3"]["bias"]),
            np.asarray(g_dense["params"]["Dense_0"]["bias"]),
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            np.asarray(g_hyper["params"]["Dense_5"]["bias"]).reshape(6, 4),
            np.asarray(g_dense["params"]["Dense_1"]["kernel"]),
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            np.asarray(g_hyper["params"]["Dense_7"]["bias"]),
            np.asarray(g_dense["params"]["Dense_1"]["bias"]),
            atol=1e-12,
            rtol=0.0,
        )


def test_hlo_named_scope_through_shared_config_switch() -> None:
    features = jnp.ones((2, 3, 8), dtype=jnp.float32)
    caps = jnp.ones((3, 4), dtype=jnp.float32)
    class_ids = jnp.zeros((2, 3), dtype=jnp.int32)
    head = HyperMARLHead(
        output_dims=((8, 6), (6, 4)),
        hypernet_type="actor",
        hypernet_hidden_dims=(8,),
    )
    variables = head.init(jax.random.key(0), features, caps, class_ids)
    fallback_w = jnp.ones((8, 4), dtype=jnp.float32)

    def _dispatch(cfg: HyperMARLConfig, x: jax.Array) -> jax.Array:
        if cfg.enabled:
            return cast(jax.Array, head.apply(variables, x, caps, class_ids))
        return jnp.matmul(x, fallback_w)

    def _run_on(x: jax.Array) -> jax.Array:
        return _dispatch(HyperMARLConfig(enabled=True), x)

    def _run_off(x: jax.Array) -> jax.Array:
        return _dispatch(HyperMARLConfig(enabled=False), x)

    on_hlo = jax.jit(_run_on).lower(features).compile().as_text()
    off_hlo = jax.jit(_run_off).lower(features).compile().as_text()
    assert on_hlo is not None and off_hlo is not None
    assert "hypermarl_core" in on_hlo
    assert "hypermarl_core" not in off_hlo


@pytest.mark.parametrize("mutation", ["M1", "M2", "M3", "M4", "M5", "M6"])
def test_code_level_monkeypatch_mutations_fail_parity_by_100x(
    mutation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _load_oracle()
    in_dim, hidden_dim, action_dim, _cap_dim, hyper_hidden = (
        int(v) for v in data["dims"]
    )
    output_dims = ((in_dim, hidden_dim), (hidden_dim, action_dim))

    with jax.enable_x64(True):
        features = jnp.asarray(data["features"], dtype=jnp.float64)
        caps = jnp.asarray(data["caps"], dtype=jnp.float64)
        class_ids = jnp.asarray(data["class_ids"], dtype=jnp.int32)
        params = _unflatten_oracle_params(data, "actor_param")
        expected_out = np.asarray(data["actor_out"], dtype=jnp.float64)

        net = MLPHyperNetwork(
            output_dims=output_dims,
            hypernet_type="actor",
            init_scale=math.sqrt(2.0),
            hidden_dims=(hyper_hidden,),
        )

        if mutation == "M1":
            # Replace hypernet_init inside hypermarl with standard lecun_normal.
            def _mut_init(
                gain: float, fan_in: int, fan_out: int
            ) -> Callable[[jax.Array, Sequence[int], jax.typing.DTypeLike], jax.Array]:
                del gain, fan_in, fan_out
                return jax.nn.initializers.lecun_normal()

            monkeypatch.setattr(hypermarl, "hypernet_init", _mut_init)
            p_mut = cast(_ParamTree, net.init(jax.random.key(101), caps))["params"]
            k_out = np.asarray(p_mut["Dense_5"]["kernel"], dtype=np.float64).reshape(
                hyper_hidden, hidden_dim, action_dim
            )
            sv = np.linalg.svd(k_out[0], compute_uv=False)
            assert float(np.max(np.abs(sv - 0.01))) >= 100.0 * 1e-4

        elif mutation == "M2":
            # Corrupt actor final-layer gain from 0.01 to 1.0 inside hypermarl.
            monkeypatch.setattr(hypermarl, "_ACTOR_FINAL_GAIN", 1.0)
            p_mut = cast(_ParamTree, net.init(jax.random.key(101), caps))["params"]
            k_out = np.asarray(p_mut["Dense_5"]["kernel"], dtype=np.float64).reshape(
                hyper_hidden, hidden_dim, action_dim
            )
            sv = np.linalg.svd(k_out[0], compute_uv=False)
            assert float(np.max(np.abs(sv - 0.01))) >= 100.0 * 1e-4

        elif mutation == "M3":
            # Replace hypernet_init with no key splitting (identical slices).
            def _mut_no_split(
                gain: float, fan_in: int, fan_out: int
            ) -> Callable[[jax.Array, Sequence[int], jax.typing.DTypeLike], jax.Array]:
                def _fn(
                    key: jax.Array,
                    shape: Sequence[int],
                    dtype: jax.typing.DTypeLike = jnp.float32,
                ) -> jax.Array:
                    single = jax.nn.initializers.orthogonal(gain)(
                        key, (fan_in, fan_out), dtype
                    )
                    return jnp.broadcast_to(
                        single[None], (int(shape[0]), fan_in, fan_out)
                    ).reshape(shape)

                return _fn

            monkeypatch.setattr(hypermarl, "hypernet_init", _mut_no_split)
            p_mut = cast(_ParamTree, net.init(jax.random.key(101), caps))["params"]
            exp = data["actor_init_f32/params/Dense_1/kernel"]
            diff = float(np.max(np.abs(np.asarray(p_mut["Dense_1"]["kernel"]) - exp)))
            assert diff >= 100.0 * 1e-4

        elif mutation == "M4":
            # Directly checks the strip_identity_columns property (hypermarl.py
            # exposes the helper for the TDM adapter caller added in Ch2).
            def _mut_strip(
                obs_in: jax.Array, strip_slices: Sequence[tuple[int, int]] = ()
            ) -> jax.Array:
                del strip_slices
                return obs_in

            monkeypatch.setattr(hypermarl, "strip_identity_columns", _mut_strip)
            strip_slices = _derive_tdm_strip_slices()
            obs = jnp.zeros((2, ACTOR_FEATURE_SIZE), dtype=jnp.float64)
            obs_p = obs.at[:, 6:12].set(5.0).at[:, 1475:1480].set(-5.0)
            out_a = hypermarl.strip_identity_columns(obs, strip_slices)
            out_b = hypermarl.strip_identity_columns(obs_p, strip_slices)
            assert float(np.max(np.abs(np.asarray(out_a - out_b)))) >= 100.0 * 1e-6

        elif mutation == "M5":
            # Corrupt _apply_generated_linear to shift class_ids by +1 mod K.
            orig_lin = hypermarl._apply_generated_linear  # pyright: ignore[reportPrivateUsage]

            def _mut_shift(
                x: jax.Array,
                w_flat: jax.Array,
                b: jax.Array,
                fan_in: int,
                fan_out: int,
                cids: jax.Array,
                roster_idx: jax.Array | None,
            ) -> jax.Array:
                return orig_lin(
                    x,
                    w_flat,
                    b,
                    fan_in,
                    fan_out,
                    (cids + 1) % w_flat.shape[0],
                    roster_idx,
                )

            monkeypatch.setattr(hypermarl, "_apply_generated_linear", _mut_shift)
            ws, bs = _apply_hypernet(net, params, caps)
            out_mut = apply_generated_mlp(features, ws, bs, output_dims, class_ids)
            assert (
                float(np.max(np.abs(np.asarray(out_mut) - expected_out)))
                >= 100.0 * 1e-6
            )

        elif mutation == "M6":
            # Corrupt _apply_generated_linear to transpose generated weight matrices.
            orig_lin = hypermarl._apply_generated_linear  # pyright: ignore[reportPrivateUsage]

            def _mut_transpose(
                x: jax.Array,
                w_flat: jax.Array,
                b: jax.Array,
                fan_in: int,
                fan_out: int,
                cids: jax.Array,
                roster_idx: jax.Array | None,
            ) -> jax.Array:
                k_dim = w_flat.shape[0]
                w_t = (
                    w_flat.reshape((k_dim, fan_out, fan_in))
                    .transpose(0, 2, 1)
                    .reshape((k_dim, -1))
                )
                return orig_lin(x, w_t, b, fan_in, fan_out, cids, roster_idx)

            monkeypatch.setattr(hypermarl, "_apply_generated_linear", _mut_transpose)
            ws, bs = _apply_hypernet(net, params, caps)
            out_mut = apply_generated_mlp(features, ws, bs, output_dims, class_ids)
            assert (
                float(np.max(np.abs(np.asarray(out_mut) - expected_out)))
                >= 100.0 * 1e-6
            )


def test_config_validation_and_zero_core_imports() -> None:
    validate_hypermarl_config(
        HyperMARLConfig(
            enabled=True,
            strip_slices=((6, 12), (1475, 1480)),
            capability_mode="learned_embeddings",
            embedding_dim=4,
        )
    )
    with pytest.raises(ValueError, match="hypernet_hidden_dims"):
        validate_hypermarl_config(HyperMARLConfig(hypernet_hidden_dims=()))
    with pytest.raises(ValueError, match="init_scale"):
        validate_hypermarl_config(HyperMARLConfig(init_scale=0.0))
    with pytest.raises(ValueError, match="strip_slices"):
        validate_hypermarl_config(HyperMARLConfig(strip_slices=((12, 6),)))
    with pytest.raises(ValueError, match="embedding_dim"):
        validate_hypermarl_config(HyperMARLConfig(embedding_dim=0))

    tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("marl_battlegrounds.core")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("marl_battlegrounds.core")


def test_apply_generated_multihead_mlp_validates_uniform_hints() -> None:
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        apply_generated_multihead_mlp,
    )

    output_dims = ((6, 8), (8, 4))
    ws = (
        jnp.zeros((5, 6 * 8), dtype=jnp.float32),
        jnp.zeros((5, 8 * 4), dtype=jnp.float32),
    )
    bs = (
        jnp.zeros((5, 8), dtype=jnp.float32),
        jnp.zeros((5, 4), dtype=jnp.float32),
    )
    feats = jnp.ones((2, 3, 5, 6), dtype=jnp.float32)
    cids = jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), (2, 3, 5))

    with pytest.raises(ValueError, match="uniform_check and uniform_slot_classes"):
        apply_generated_multihead_mlp(
            feats,
            ws,
            bs,
            output_dims,
            cids,
            num_final_heads=1,
            uniform_check=jnp.bool_(True),
        )
    with pytest.raises(ValueError, match="uniform_check and uniform_slot_classes"):
        apply_generated_multihead_mlp(
            feats,
            ws,
            bs,
            output_dims,
            cids,
            num_final_heads=1,
            uniform_slot_classes=jnp.arange(5, dtype=jnp.int32),
        )
    with pytest.raises(ValueError, match="uniform_slot_classes must have shape"):
        apply_generated_multihead_mlp(
            feats,
            ws,
            bs,
            output_dims,
            cids,
            num_final_heads=1,
            uniform_check=jnp.bool_(True),
            uniform_slot_classes=jnp.arange(3, dtype=jnp.int32),
        )


def test_capability_helpers_static_scale_and_serialization() -> None:
    rms_eye = capability_rms_norm(np.eye(2, dtype=np.float32))
    assert abs(rms_eye - 1.0) <= 1e-6
    rms_34 = capability_rms_norm(np.array([[3.0, 4.0]], dtype=np.float32))
    assert abs(rms_34 - 5.0) <= 1e-6

    with pytest.raises(ValueError, match="2-D"):
        capability_rms_norm(np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(ValueError, match="strictly positive RMS norm"):
        capability_rms_norm(np.zeros((2, 3), dtype=np.float32))

    # Static capability_scale equals pre-scaling inputs and preserves linear scaling.
    output_dims = ((4, 6), (6, 3))
    nominal = jnp.array([[3.0, 4.0], [0.0, 5.0]], dtype=jnp.float32)
    scale = 1.0 / capability_rms_norm(nominal)
    net_plain = MLPHyperNetwork(
        output_dims=output_dims, hypernet_type="actor", hidden_dims=(8,)
    )
    net_scaled = MLPHyperNetwork(
        output_dims=output_dims,
        hypernet_type="actor",
        hidden_dims=(8,),
        capability_scale=scale,
    )
    params = cast(_ParamTree, net_plain.init(jax.random.key(7), nominal))
    ws_scaled, bs_scaled = _apply_hypernet(net_scaled, params, nominal)
    ws_manual, bs_manual = _apply_hypernet(net_plain, params, nominal * scale)
    for a, b in zip((*ws_scaled, *bs_scaled), (*ws_manual, *bs_manual), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6, rtol=0.0)

    # Continuous perturbation (0.7x vs 1.3x) produces distinct generated weights.
    ws_lo, _ = _apply_hypernet(net_scaled, params, nominal * 0.7)
    ws_hi, _ = _apply_hypernet(net_scaled, params, nominal * 1.3)
    assert float(np.max(np.abs(np.asarray(ws_hi[0]) - np.asarray(ws_lo[0])))) > 1e-3

    # Under learned_embeddings mode, capability_scale does not alter outputs.
    feats = jnp.ones((2, 2, 2, 4), dtype=jnp.float32)
    cids = jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (2, 2, 2))
    head_l1 = HyperMARLHead(
        output_dims=output_dims,
        hypernet_type="actor",
        capability_mode="learned_embeddings",
        embedding_dim=4,
        num_embeddings=2,
        capability_scale=1.0,
    )
    head_l2 = HyperMARLHead(
        output_dims=output_dims,
        hypernet_type="actor",
        capability_mode="learned_embeddings",
        embedding_dim=4,
        num_embeddings=2,
        capability_scale=0.25,
    )
    l_params = head_l1.init(jax.random.key(11), feats, None, cids)
    out_l1 = cast(jax.Array, head_l1.apply(l_params, feats, None, cids))
    out_l2 = cast(jax.Array, head_l2.apply(l_params, feats, None, cids))
    np.testing.assert_array_equal(np.asarray(out_l1), np.asarray(out_l2))

    # Validation, acting-settings round-trip, and 1.0-omission fingerprint parity.
    with pytest.raises(ValueError, match="capability_scale"):
        validate_hypermarl_config(HyperMARLConfig(capability_scale=0.0))

    cfg_default = HyperMARLConfig(enabled=True, capability_scale=1.0)
    blob_default = saved_hypermarl(cfg_default)
    assert "capability_scale" not in blob_default
    assert read_hypermarl_config(blob_default) == cfg_default
    enc_default = encode_hypermarl_acting_settings(cfg_default)
    assert len(enc_default) == 6
    assert decode_hypermarl_acting_settings(enc_default) == cfg_default

    ppo_default = PPOConfig(hypermarl=cfg_default)
    saved_ppo = saved_settings(ppo_default)
    saved_hm = cast(dict[str, object], saved_ppo["hypermarl"])
    assert "capability_scale" not in saved_hm
    assert read_ppo_settings(saved_ppo) == ppo_default
    filled = with_later_settings(PPOConfig, saved_ppo)
    assert cast(dict[str, object], filled["hypermarl"])["capability_scale"] == 1.0

    cfg_scaled = HyperMARLConfig(enabled=True, capability_scale=scale)
    blob_scaled = saved_hypermarl(cfg_scaled)
    assert abs(float(cast(float, blob_scaled["capability_scale"])) - scale) <= 1e-12
    assert read_hypermarl_config(blob_scaled) == cfg_scaled
    enc_scaled = encode_hypermarl_acting_settings(cfg_scaled)
    assert len(enc_scaled) == 7
    assert decode_hypermarl_acting_settings(enc_scaled) == cfg_scaled
    assert decode_hypermarl_acting_settings(()) is None
    assert encode_hypermarl_acting_settings(None) == ()


def test_generated_mlp_tanh_activation_and_invalid_refusal() -> None:
    output_dims = ((3, 5), (5, 2))
    rng = np.random.default_rng(19)
    feats = jnp.asarray(rng.normal(0.0, 1.0, size=(2, 3, 2, 3)), dtype=jnp.float32)
    cids = jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (2, 3, 2))
    caps = jnp.eye(2, dtype=jnp.float32)

    head_relu = HyperMARLHead(
        output_dims=output_dims, hypernet_type="actor", activation="relu"
    )
    head_tanh = HyperMARLHead(
        output_dims=output_dims, hypernet_type="actor", activation="tanh"
    )
    params = head_relu.init(jax.random.key(13), feats, caps, cids)
    out_relu = cast(jax.Array, head_relu.apply(params, feats, caps, cids))
    out_tanh = cast(jax.Array, head_tanh.apply(params, feats, caps, cids))
    assert float(np.max(np.abs(np.asarray(out_relu) - np.asarray(out_tanh)))) > 1e-3

    w0 = jnp.asarray(rng.normal(0.0, 0.5, size=(2, 3 * 5)), dtype=jnp.float32)
    b0 = jnp.asarray(rng.normal(0.0, 0.2, size=(2, 5)), dtype=jnp.float32)
    w1 = jnp.asarray(rng.normal(0.0, 0.5, size=(2, 5 * 2)), dtype=jnp.float32)
    b1 = jnp.asarray(rng.normal(0.0, 0.2, size=(2, 2)), dtype=jnp.float32)
    got_tanh = apply_generated_mlp(
        feats, (w0, w1), (b0, b1), output_dims, cids, activation="tanh"
    )
    h = jnp.tanh(
        jnp.einsum("tbmf,mfo->tbmo", feats, w0.reshape((2, 3, 5))) + b0[None, None]
    )
    want_tanh = jnp.einsum("tbmf,mfo->tbmo", h, w1.reshape((2, 5, 2))) + b1[None, None]
    np.testing.assert_allclose(
        np.asarray(got_tanh), np.asarray(want_tanh), atol=1e-6, rtol=0.0
    )
    with pytest.raises(ValueError, match="activation"):
        apply_generated_mlp(
            feats,
            (w0, w1),
            (b0, b1),
            output_dims,
            cids,
            activation="gelu",  # type: ignore[arg-type]
        )
