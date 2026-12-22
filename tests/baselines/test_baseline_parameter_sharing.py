"""Check grouped actor models against independent original-network applications.

Small encoded inputs prove routing, physical actor memory, reset-time class
changes, unused groups, QMIX's hard target copy for every group, per-group PPO
advantage standardization and loss denominators, PQN-IQL's per-group loss averages
beside PQN-VDN's single team average, differentiated contractions and PQN's
eligible-only normalization, whose group sums have a fixed order and keep a small
spread around a large mean, at full float32 precision on every device.
Existing donor and registration tests protect the shared path.
Grouped layers compute all five groups and keep each row's own result, on CPU
and GPU alike; these checks prove correctness, including bitwise-identical
grouped dense and PQN normalization forward passes under ``_select_group``, not
GPU cost.
"""

# pyright: reportPrivateUsage=false, reportUnknownLambdaType=false
import dataclasses
import functools
from collections.abc import Callable
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.extend.core import Jaxpr, subjaxprs
from tests.baselines.test_baseline_inputs import _two_lane_reset

from marl_battlegrounds.baselines import ppo, pqn, qmix
from marl_battlegrounds.baselines.actions import (
    categorical_action_mask,
    encode_actions,
    sample_actions,
)
from marl_battlegrounds.core.types import AGENT_FEATURE_CLASS_ID
from marl_battlegrounds.evaluation.policy_execution import SystemOutput, system_inputs
from marl_battlegrounds.evaluation.recording_identity import (
    normalize_system_registration,
)
from marl_battlegrounds.policies.input import ActorInput

type Tree = Any


def _select_group(tree: Tree, group: int) -> Tree:
    def select(value: Array) -> Array:
        return value[group]

    return jax.tree.map(select, tree)


@pytest.fixture(scope="module", params=("ppo", "ff_ppo", "qmix", "pqn"))
def model(request: pytest.FixtureRequest) -> tuple[str, Any, Tree, int]:
    family = str(request.param)
    network, width = {
        "ppo": (ppo.RecurrentActor(), ppo.HIDDEN_SIZE),
        "ff_ppo": (ppo.FeedForwardActor(), 0),
        "qmix": (qmix.RecurrentQNetwork(), qmix.QMIX_HIDDEN_SIZE),
        "pqn": (pqn.PQNNetwork(), pqn.PQN_HIDDEN_SIZE),
    }[family]
    x = jnp.zeros((1, 1, 5, 4), jnp.float32)
    memory = jnp.zeros((1, 5, width), jnp.float32)
    start = jnp.zeros((1, 1, 5), jnp.bool_)
    valid = jnp.ones_like(start)

    def initialize(key: Array) -> Tree:
        if family == "ff_ppo":
            return network.init(key, x)
        if family == "pqn":
            return network.init(key, memory, x, start[..., 0], valid[..., 0], valid)
        return network.init(key, memory, x, start, valid)

    return (
        family,
        network,
        jax.vmap(initialize)(jax.random.split(jax.random.key(75), 5)),
        width,
    )


def test_grouped_models_match_selected_original_networks_and_keep_physical_memory(
    model: tuple[str, Any, Tree, int],
) -> None:
    family, network, variables, width = model
    x = jax.random.normal(jax.random.key(76), (2, 2, 5, 4))
    memory = jax.random.normal(jax.random.key(77), (2, 5, width))
    groups = jnp.asarray(
        [[[0, 0, 1, 2, 4], [2, 1, 1, 0, 0]], [[4, 1, 0, 0, 2], [2, 1, 1, 0, 0]]],
        jnp.int32,
    )
    starts = jnp.zeros(groups.shape, jnp.bool_).at[1, 0].set(True)
    valid = jnp.ones_like(starts).at[1, 1].set(False)
    active = jnp.ones_like(starts).at[:, 0, 4].set(False)
    if family == "ff_ppo":
        actual = cast(
            Array, jax.jit(lambda v: network.apply(v, x, actor_group=groups))(variables)
        )
        expected = jnp.zeros_like(actual)
        for group in range(5):
            selected = _select_group(variables, group)
            expected = jnp.where(
                (groups == group)[..., None], network.apply(selected, x), expected
            )
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
        return

    def apply(
        v: Tree,
        carry: Array,
        inputs: Array,
        reset: Array,
        real: Array,
        present: Array,
        group: Array | None,
    ) -> tuple[Array, Array]:
        if family == "pqn":
            return cast(
                tuple[Array, Array],
                network.apply(
                    v,
                    carry,
                    inputs,
                    reset[..., 0],
                    real[..., 0],
                    present,
                    actor_group=group,
                ),
            )
        return cast(
            tuple[Array, Array],
            network.apply(v, carry, inputs, reset, real, actor_group=group),
        )

    actual_memory, actual = cast(
        tuple[Array, Array],
        jax.jit(apply)(variables, memory, x, starts, valid, active, groups),
    )
    expected_memory = memory
    values: list[Array] = []
    for time in range(2):
        next_memory = jnp.zeros_like(memory)
        expected = jnp.zeros((2, 5, 198), jnp.float32)
        for group in range(5):
            selected = _select_group(variables, group)
            carry, output = apply(
                selected,
                expected_memory,
                x[time : time + 1],
                starts[time : time + 1],
                valid[time : time + 1],
                active[time : time + 1],
                None,
            )
            mask = (groups[time] == group)[..., None]
            next_memory = jnp.where(mask, carry, next_memory)
            expected = jnp.where(mask, output[0], expected)
        expected_memory = next_memory
        values.append(expected)
    np.testing.assert_allclose(actual, jnp.stack(values), atol=3e-6, rtol=3e-5)
    np.testing.assert_allclose(actual_memory, expected_memory, atol=3e-6, rtol=3e-5)
    assert not np.allclose(actual_memory[0, 2], actual_memory[0, 3])


def test_grouped_contraction_gradient_matches_selected_matrices() -> None:
    x = jax.random.normal(jax.random.key(80), (7, 3))
    groups = jnp.asarray([4, 0, 0, 1, 4, 1, 0], jnp.int32)
    params = {
        "kernel": jax.random.normal(jax.random.key(81), (5, 3, 2)),
        "bias": jnp.ones((5, 2)),
    }

    def grouped(value: Tree) -> Array:
        y = ppo._group_dense(x, value, groups)
        return jnp.square(y).sum()

    def reference(value: Tree) -> Array:
        y = jnp.einsum("nf,nfh->nh", x, value["kernel"][groups]) + value["bias"][groups]
        return jnp.square(y).sum()

    actual = cast(tuple[Array, Tree], jax.jit(jax.value_and_grad(grouped))(params))
    expected = jax.value_and_grad(reference)(params)
    for left, right in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_allclose(left, right, atol=1e-5, rtol=2e-5)
    np.testing.assert_array_equal(actual[1]["kernel"][2:4], 0)


def test_pqn_grouped_batchnorm_uses_only_assigned_eligible_rows(
    model: tuple[str, Any, Tree, int],
) -> None:
    family, network, variables, width = model
    if family != "pqn":
        pytest.skip("PQN owns BatchNorm")
    x = jax.random.normal(jax.random.key(82), (2, 2, 5, 4))
    memory = jnp.zeros((2, 5, width), jnp.float32)
    groups = jnp.broadcast_to(
        jnp.asarray([[0, 0, 1, 2, 4], [2, 1, 1, 0, 0]], jnp.int32), (2, 2, 5)
    )
    starts = jnp.zeros((2, 2), jnp.bool_)
    valid = jnp.ones_like(starts)
    active = jnp.ones(groups.shape, jnp.bool_)
    eligible = (groups != 4).at[:, 0, 1].set(False)
    (_, actual), updates = network.apply(
        variables,
        memory,
        x,
        starts,
        valid,
        active,
        actor_group=groups,
        normalization_mask=eligible,
        train=True,
        mutable=["batch_stats"],
    )
    assert np.isfinite(actual).all()
    for group in range(5):
        selected = _select_group(variables, group)
        mask = eligible & (groups == group)
        if np.any(mask):
            _, expected = network.apply(
                selected,
                memory,
                x,
                starts,
                valid,
                mask,
                train=True,
                mutable=["batch_stats"],
            )
            target = expected["batch_stats"]
        else:
            target = selected["batch_stats"]
        got = _select_group(updates["batch_stats"], group)
        for left, right in zip(
            jax.tree.leaves(got), jax.tree.leaves(target), strict=True
        ):
            np.testing.assert_allclose(left, right, atol=2e-6, rtol=3e-5)


def test_pqn_grouped_batchnorm_sums_in_a_fixed_order_and_keeps_small_spreads(
    model: tuple[str, Any, Tree, int],
) -> None:
    family, network, variables, width = model
    if family != "pqn":
        pytest.skip("PQN owns BatchNorm")
    spread = jax.random.normal(jax.random.key(83), (6, 2, 5, 4))
    x = 3000.0 + spread
    groups = jnp.broadcast_to(
        jnp.asarray([[0, 0, 1, 2, 4], [2, 1, 1, 0, 0]], jnp.int32), (6, 2, 5)
    )
    flags = jnp.zeros((6, 2), jnp.bool_)
    eligible = (groups != 4).at[:, 0, 1].set(False)
    # A padding row's junk must reach neither pass of the moments.
    x = jnp.where(eligible[..., None], x, jnp.nan)

    def run(features: Array) -> Tree:
        return network.apply(
            variables,
            jnp.zeros((2, 5, width), jnp.float32),
            features,
            flags,
            ~flags,
            eligible,
            actor_group=groups,
            normalization_mask=eligible,
            train=True,
            mutable=["batch_stats"],
        )[1]["batch_stats"]["BatchNorm_0"]

    updated = run(x)
    before = variables["batch_stats"]["BatchNorm_0"]
    kept = pqn._BATCH_NORM_MOMENTUM
    for group in range(5):
        rows = np.asarray(x, np.float64)[np.asarray(eligible & (groups == group))]
        moments = {"mean": rows.mean(0), "var": rows.var(0)} if len(rows) else {}
        for name, old in before.items():
            want = np.asarray(old[group], np.float64)
            if moments:
                want = kept * want + (1.0 - kept) * moments[name]
            np.testing.assert_allclose(updated[name][group], want, rtol=2e-5)

    # A scatter adds rows in no fixed order on a GPU, so equal runs could differ.
    assert "scatter" not in jax.jit(run).lower(x).as_text()

    # A GPU's default matmul may also shorten its inputs, so each group sum asks for
    # full precision; so do the sums that their gradient adds.
    def total(features: Array) -> Array:
        return network.apply(
            variables,
            jnp.zeros((2, 5, width), jnp.float32),
            features,
            flags,
            ~flags,
            eligible,
            actor_group=groups,
            normalization_mask=eligible,
            train=True,
            mutable=["batch_stats"],
        )[0][1].sum()

    def sums(jaxpr: Jaxpr) -> list[Any]:
        found = [
            equation.params["precision"]
            for equation in jaxpr.eqns
            if equation.primitive.name == "dot_general"
            and {(5, 60), (60, 5)}
            & {cast(Any, value.aval).shape for value in equation.invars}
        ]
        for inner in subjaxprs(jaxpr):
            found.extend(sums(inner))
        return found

    highest = (jax.lax.Precision.HIGHEST,) * 2
    programs = (jax.make_jaxpr(run)(x), jax.make_jaxpr(jax.grad(total))(x))
    for program, least in zip(programs, (3, 6), strict=True):
        found = sums(program.jaxpr)
        assert len(found) >= least
        assert all(precision == highest for precision in found)


@pytest.mark.parametrize("sharing", ("class", "none"))
def test_grouped_factories_route_raw_class_or_physical_slot_and_reuse_compilation(
    model: tuple[str, Any, Tree, int],
    monkeypatch: pytest.MonkeyPatch,
    sharing: str,
) -> None:
    family, network, variables, width = model
    _, observations, state = _two_lane_reset(team_sizes=(3, 2))
    inputs = system_inputs(observations, state, team=0)
    classes = jnp.asarray([[1, 1, 3, 0, 0], [3, 2, 2, 0, 0]], jnp.float32)
    own = inputs.actors.observation._replace(
        self_features=inputs.actors.observation.self_features.at[
            ..., AGENT_FEATURE_CLASS_ID
        ].set(classes)
    )
    inputs = inputs._replace(actors=inputs.actors._replace(observation=own))
    original_encoder = ppo.encode_actor_inputs

    def encode(actors: ActorInput) -> Array:
        return original_encoder(actors)[..., :4]

    monkeypatch.setattr(ppo, "encode_actor_inputs", encode)
    if family == "pqn":
        method_variables = pqn.PQNInferenceVariables(
            variables["params"], variables["batch_stats"]
        )
        system = pqn.make_pqn_system(
            method_variables, parameter_sharing=sharing, spawn_frame="world"
        )
        other = pqn.make_pqn_system(
            method_variables,
            parameter_sharing="none" if sharing == "class" else "class",
            spawn_frame="world",
        )
    elif family == "qmix":
        system = qmix.make_qmix_system(
            variables, parameter_sharing=sharing, spawn_frame="world"
        )
        other = qmix.make_qmix_system(
            variables,
            parameter_sharing="none" if sharing == "class" else "class",
            spawn_frame="world",
        )
    else:
        method = "ff_ippo" if family == "ff_ppo" else "mappo"
        system = ppo.make_ppo_system(
            variables, method=method, parameter_sharing=sharing, spawn_frame="world"
        )
        other = ppo.make_ppo_system(
            variables,
            method=method,
            parameter_sharing="none" if sharing == "class" else "class",
            spawn_frame="world",
        )
    memory = jnp.zeros((2, 5, width), jnp.float32) if width else ()
    keys = jax.random.split(jax.random.key(84), 2)
    traces: list[int] = []

    def apply(values: Tree) -> SystemOutput:
        traces.append(1)
        return cast(SystemOutput, system.apply(values, memory, inputs, keys))

    compiled = jax.jit(apply)
    actual = cast(SystemOutput, compiled(system.variables))
    compiled(jax.tree.map(jnp.copy, system.variables))
    assert traces == [1]
    groups = (
        jnp.clip(classes.astype(jnp.int32) - 1, 0, 4)
        if sharing == "class"
        else jnp.broadcast_to(jnp.arange(5), classes.shape)
    )
    np.testing.assert_array_equal(ppo._actor_groups(inputs.actors, sharing), groups)
    features = encode(inputs.actors)
    starts = jnp.broadcast_to(inputs.episode_start[:, None], groups.shape)
    valid = jnp.broadcast_to(inputs.valid[:, None], groups.shape)
    if family == "ff_ppo":
        logits = network.apply(variables, features, actor_group=groups)
    elif family == "pqn":
        _, values = network.apply(
            variables,
            memory,
            features[None],
            inputs.episode_start[None],
            inputs.valid[None],
            inputs.active_mask[None],
            actor_group=groups[None],
        )
        logits = values[0]
    else:
        _, values = network.apply(
            variables,
            memory,
            features[None],
            starts[None],
            valid[None],
            actor_group=groups[None],
        )
        logits = values[0]
    mask = categorical_action_mask(inputs.action_mask)
    expected = (
        qmix.greedy_actions(logits, mask)
        if family in {"qmix", "pqn"}
        else sample_actions(
            logits, mask, jax.vmap(functools.partial(jax.random.split, num=5))(keys)
        )
    )
    np.testing.assert_array_equal(encode_actions(actual.actions), expected)
    assert (
        normalize_system_registration(system, phase="evaluation")[0]
        != normalize_system_registration(other, phase="evaluation")[0]
    )


@pytest.mark.parametrize("sharing", ("all", "class", "none"))
def test_actor_initializers_keep_shared_shapes_or_add_exactly_five_groups(
    sharing: str,
) -> None:
    for method in ("mappo", "ippo", "ff_mappo", "ff_ippo"):
        state = jax.eval_shape(
            functools.partial(
                ppo.initialize_ppo,
                jax.random.key(86),
                ppo.PPOConfig(parameter_sharing=sharing),
                method=method,
            )
        )
        leaf = state.actor_params["params"][
            "pre_torso" if "ff_" not in method else "torso"
        ]["Dense_0"]["kernel"]
        assert leaf.shape == ((5,) if sharing != "all" else ()) + (5165, 128)
    q = qmix.qmix_actor_template(qmix.QMIXConfig(parameter_sharing=sharing))
    assert q["params"]["pre_torso"]["Dense_0"]["kernel"].shape == (
        (5,) if sharing != "all" else ()
    ) + (5165, 256)
    p = pqn.pqn_actor_template(parameter_sharing=sharing)
    assert p.params["Dense_0"]["kernel"].shape == ((5,) if sharing != "all" else ()) + (
        5165,
        512,
    )
    for config in (ppo.PPOConfig, qmix.QMIXConfig, pqn.PQNConfig):
        with pytest.raises(ValueError, match="parameter_sharing"):
            config(parameter_sharing="bad")


def _actor_parts(state: Tree, family: str) -> tuple[Tree, Tree, Tree]:
    if family == "pqn":
        return state.network.params, state.opt_state, state.network.batch_stats
    if family == "qmix":
        return state.online_q, state.opt_state[0], state.target_q
    return state.actor_params, state.actor_opt_state, ()


def _equal_tree(left: Tree, right: Tree) -> None:
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_array_equal(a, b)


def test_grouped_updates_skip_complete_absent_states_and_start_fresh_groups(
    model: tuple[str, Any, Tree, int],
) -> None:
    family, _, variables, width = model
    state: Tree
    batch: Tree
    update: Callable[..., tuple[Tree, Tree]]
    x = jax.random.normal(jax.random.key(88), (3, 2, 5, 4))
    groups = jnp.broadcast_to(jnp.asarray([0, 0, 1, 3, 4], jnp.int32), (3, 2, 5))
    owned = jnp.zeros(groups.shape, jnp.bool_).at[..., 0].set(True)
    active = jnp.ones_like(owned)
    mask = jnp.ones((*groups.shape, 198), jnp.bool_)
    actions = jnp.zeros(groups.shape, jnp.int32)
    starts = jnp.zeros((3, 2), jnp.bool_).at[0].set(True)
    valid = jnp.ones_like(starts)
    rewards = jnp.asarray([[0.3, -0.1], [0.2, 0.4], [0.0, 0.0]], jnp.float32)
    if family == "pqn":
        config = pqn.PQNConfig(parameter_sharing="class", epochs=1, num_minibatches=1)
        network = pqn.PQNInferenceVariables(
            variables["params"], variables["batch_stats"]
        )
        state = pqn.PQNTrainState(
            network,
            jax.vmap(pqn.pqn_optimizer(config, 10).init)(network.params),
            jnp.int32(0),
        )
        batch = pqn.PQNBatch(
            x,
            mask,
            actions,
            rewards,
            starts,
            jnp.zeros_like(starts),
            valid,
            active,
            jnp.zeros((2, 5, width)),
            groups,
            owned,
        )
        update = functools.partial(
            pqn.update_pqn, pqn=config, planned_learning_blocks=10
        )
    elif family == "qmix":
        config = qmix.QMIXConfig(parameter_sharing="class", update_period=2)
        mixer = qmix.QMixingNetwork().init(
            jax.random.key(89), jnp.zeros((1, 1, 5)), jnp.zeros((1, 1, 4))
        )
        optimizer = qmix._optimizer(config)
        state = qmix.QMIXTrainState(
            variables,
            jax.tree.map(functools.partial(jnp.multiply, 0.9), variables),
            mixer,
            mixer,
            (jax.vmap(optimizer.init)(variables), optimizer.init(mixer)),
            jnp.int32(0),
        )
        swap = functools.partial(jnp.swapaxes, axis1=0, axis2=1)
        batch = qmix.QMIXBatch(
            swap(x),
            swap(mask),
            swap(actions),
            swap(rewards),
            swap(starts),
            jnp.zeros((2, 3), jnp.bool_),
            swap(valid),
            swap(active),
            jax.random.normal(jax.random.key(92), (2, 3, 4)),
            swap(groups),
            swap(owned),
        )
        update = functools.partial(qmix.update_qmix, config=config)
    else:
        config = ppo.PPOConfig(
            parameter_sharing="class", groups=1, value_normalization=False
        )
        recurrent = family == "ppo"
        critic_model = (
            ppo.RecurrentValueNet() if recurrent else ppo.FeedForwardValueNet()
        )
        memory: Tree = jnp.zeros((2, 5, width)) if recurrent else ()
        reset = jnp.broadcast_to(starts[..., None], groups.shape)
        real = jnp.broadcast_to(valid[..., None], groups.shape)
        critic = (
            critic_model.init(jax.random.key(90), memory, x, reset, real)
            if recurrent
            else critic_model.init(jax.random.key(90), x)
        )
        actor_opt, critic_opt = ppo._optimizers(config)
        state = ppo.PPOTrainState(
            variables,
            critic,
            jax.vmap(actor_opt.init)(variables),
            critic_opt.init(critic),
        )
        batch = ppo.PPOMinibatch(
            x[None],
            x[None],
            mask[None],
            actions[None],
            jnp.full((1, 3, 2, 5), -jnp.log(198.0)),
            jnp.zeros((1, 3, 2, 5)),
            jax.random.normal(jax.random.key(91), (1, 3, 2, 5)),
            jnp.zeros((1, 3, 2, 5)),
            reset[None],
            real[None],
            owned[None],
            jnp.zeros((1, 3, 2, 5), jnp.bool_),
            memory[None] if recurrent else (),
            memory[None] if recurrent else (),
            groups[None],
        )
        update = functools.partial(
            ppo.update_minibatch,
            config=config,
            method="mappo" if recurrent else "ff_ippo",
        )
    compiled = cast(Callable[[Tree, Tree], tuple[Tree, Tree]], jax.jit(update))
    initial = state
    for _ in range(3):
        state, _ = compiled(state, batch)
    before_parts = _actor_parts(initial, family)
    after_parts = _actor_parts(state, family)
    if family == "qmix":
        # The last step was a copy step: it reaches the absent groups' targets too.
        _equal_tree(state.target_q, state.online_q)
        before_parts = (*before_parts[:2], initial.online_q)
    for group in (1, 2, 3, 4):
        _equal_tree(
            _select_group(before_parts, group), _select_group(after_parts, group)
        )
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(
            jax.tree.leaves(_select_group(before_parts[0], 0)),
            jax.tree.leaves(_select_group(after_parts[0], 0)),
            strict=True,
        )
    )
    counts = [
        np.asarray(leaf)
        for leaf in jax.tree.leaves(after_parts[1])
        if np.issubdtype(leaf.dtype, np.integer)
    ]
    assert counts and all(value.tolist() == [3, 0, 0, 0, 0] for value in counts)
    field = "actor_samples" if family in {"ppo", "ff_ppo"} else "learner_active"
    new_owned = jnp.zeros_like(getattr(batch, field)).at[..., 3].set(True)
    changed = batch._replace(**{field: new_owned})
    activated, _ = compiled(state, changed)
    fresh_parts = _actor_parts(activated, family)
    counts = [
        np.asarray(leaf)
        for leaf in jax.tree.leaves(fresh_parts[1])
        if np.issubdtype(leaf.dtype, np.integer)
    ]
    assert all(value.tolist() == [3, 0, 0, 1, 0] for value in counts)
    _equal_tree(_select_group(after_parts, 0), _select_group(fresh_parts, 0))
    if family == "pqn":
        assert isinstance(config, pqn.PQNConfig)
        # A newly seen class has fresh RAdam moments but uses the run-wide rate.
        early, _ = compiled(state._replace(optimizer_steps=jnp.int32(0)), changed)
        start = _select_group(state.network.params, 3)
        early_params = _select_group(early.network.params, 3)
        late_params = _select_group(activated.network.params, 3)
        ratio = (0.7 * config.q_lr + 0.3e-10) / config.q_lr
        moving_zero_leaves = 0
        for before, first, later in zip(
            jax.tree.leaves(start),
            jax.tree.leaves(early_params),
            jax.tree.leaves(late_params),
            strict=True,
        ):
            # Zero-initialized biases avoid subtracting tiny steps from 1.0.
            if np.all(np.asarray(before) == 0):
                moving_zero_leaves += int(np.max(np.abs(first)) > 1e-7)
                np.testing.assert_allclose(later, first * ratio, rtol=2e-5, atol=1e-10)
        assert moving_zero_leaves > 0
    elif family == "qmix":
        assert isinstance(config, qmix.QMIXConfig)
        soft, _ = qmix.update_qmix(
            initial, batch, config=dataclasses.replace(config, hard_update=False)
        )
        for group in (1, 2, 3, 4):
            _equal_tree(
                _select_group(initial.target_q, group),
                _select_group(soft.target_q, group),
            )
    else:
        assert isinstance(config, ppo.PPOConfig)
        many = jax.tree.map(functools.partial(jnp.repeat, repeats=3, axis=0), batch)
        many = many._replace(
            actor_samples=many.actor_samples.at[1, ..., 3].set(True).at[2].set(False),
            advantages=many.advantages.at[1].multiply(-2.0),
        )
        many_config = dataclasses.replace(config, groups=3)
        method = "mappo" if family == "ppo" else "ff_ippo"
        gradients = []
        for index in (0, 1):
            group_batch = jax.tree.map(
                functools.partial(jnp.take, indices=index, axis=0), many
            )
            _, gradient = jax.value_and_grad(ppo._actor_loss, has_aux=True)(
                initial.actor_params, group_batch, many_config, method=method
            )
            gradients.append(gradient)

        def mean_gradient(a: Array, b: Array) -> Array:
            return (a + b) * 0.5

        averaged = jax.tree.map(mean_gradient, gradients[0], gradients[1])
        expected_params = initial.actor_params
        expected_opt = initial.actor_opt_state
        optimizer = ppo._optimizers(config)[0]
        # Group 0 appears in gradient groups 0 and 1; group 3 only in gradient group 1.
        expected_group_grads = {
            0: _select_group(averaged, 0),
            3: _select_group(gradients[1], 3),
        }
        for group in (0, 3):
            delta, opt = optimizer.update(
                expected_group_grads[group],
                _select_group(initial.actor_opt_state, group),
                _select_group(initial.actor_params, group),
            )
            params = jax.tree.map(
                jnp.add, _select_group(initial.actor_params, group), delta
            )

            def put(original: Array, value: Array, index: int = group) -> Array:
                return original.at[index].set(value)

            expected_params = jax.tree.map(put, expected_params, params)
            expected_opt = jax.tree.map(put, expected_opt, opt)
        actual, _ = ppo.update_minibatch(initial, many, many_config, method=method)
        for observed, expected in zip(
            jax.tree.leaves((actual.actor_params, actual.actor_opt_state)),
            jax.tree.leaves((expected_params, expected_opt)),
            strict=True,
        ):
            np.testing.assert_allclose(observed, expected, rtol=3e-5, atol=3e-7)
    empty = batch._replace(**{field: jnp.zeros_like(getattr(batch, field))})
    unchanged, _ = compiled(activated, empty)
    _equal_tree(activated, unchanged)
    # Changing the learner's unused partner predictions must not change learning.
    keep = getattr(batch, field)
    poisoned = batch._replace(
        actor_features=jnp.where(keep[..., None], batch.actor_features, 1000.0)
    )
    clean_state, clean_metrics = compiled(initial, batch)
    changed_state, changed_metrics = compiled(initial, poisoned)
    _equal_tree(clean_state, changed_state)
    _equal_tree(clean_metrics, changed_metrics)


def test_grouped_select_matches_indexed_forward_bitwise() -> None:
    key = jax.random.key(91)
    k_val, k_kern, k_bias, k_mean, k_var, k_scale, k_grp = jax.random.split(key, 7)
    values = jax.random.normal(k_val, (4, 3, 5, 8), jnp.float32)
    kernel = jax.random.normal(k_kern, (5, 8, 6), jnp.float32)
    bias = jax.random.normal(k_bias, (5, 6), jnp.float32)
    groups = jax.random.randint(k_grp, (4, 3, 5), 0, 5, jnp.int32)

    actual_dense = ppo._group_dense(values, {"kernel": kernel, "bias": bias}, groups)
    every = jnp.einsum("...f,gfh->...gh", values, kernel)
    legacy_dense = (
        jnp.take_along_axis(every, groups[..., None, None], axis=-2)[..., 0, :]
        + bias[groups]
    )
    np.testing.assert_array_equal(np.asarray(actual_dense), np.asarray(legacy_dense))

    # PQN grouped BatchNorm and LayerNorm affine steps via _select_group vs indexing
    flat = values.reshape(-1, 8)
    flat_g = groups.reshape(-1)
    mean = jax.random.normal(k_mean, (5, 8), jnp.float32)
    variance = jnp.abs(jax.random.normal(k_var, (5, 8), jnp.float32)) + 0.1
    scale = jax.random.normal(k_scale, (5, 8), jnp.float32)
    norm_bias = jax.random.normal(jax.random.key(92), (5, 8), jnp.float32)

    bn_actual = ppo._select_group(
        (flat[..., None, :] - mean)
        * jax.lax.rsqrt(variance + pqn._BATCH_NORM_EPSILON)
        * scale
        + norm_bias,
        flat_g,
    )
    bn_legacy = (flat - mean[flat_g]) * jax.lax.rsqrt(
        variance[flat_g] + pqn._BATCH_NORM_EPSILON
    ) * scale[flat_g] + norm_bias[flat_g]
    np.testing.assert_array_equal(np.asarray(bn_actual), np.asarray(bn_legacy))

    ln_mean = jnp.mean(flat, axis=-1, keepdims=True)
    ln_var = jnp.maximum(
        jnp.mean(flat * flat, axis=-1, keepdims=True) - ln_mean * ln_mean, 0.0
    )
    ln_norm = (flat - ln_mean) * jax.lax.rsqrt(ln_var + pqn._LAYER_NORM_EPSILON)
    ln_actual = ppo._select_group(ln_norm[..., None, :] * scale + norm_bias, flat_g)
    ln_legacy = ln_norm * scale[flat_g] + norm_bias[flat_g]
    np.testing.assert_array_equal(np.asarray(ln_actual), np.asarray(ln_legacy))


@pytest.mark.parametrize(
    ("sharing", "method"),
    [("class", "mappo"), ("class", "ff_ippo"), ("none", "mappo")],
)
def test_grouped_ppo_per_group_advantage_standardization_and_denominator(
    sharing: Literal["class", "none"], method: str
) -> None:
    recurrent = method == "mappo"
    width = 128
    actor_model = ppo.RecurrentActor() if recurrent else ppo.FeedForwardActor()
    critic_model = ppo.RecurrentValueNet() if recurrent else ppo.FeedForwardValueNet()
    x = jax.random.normal(jax.random.key(101), (3, 4, 5, 8), jnp.float32)
    mask = jax.random.uniform(jax.random.key(102), (3, 4, 5, 198)) > 0.35
    mask = mask.at[..., 0].set(True)
    actions = jnp.zeros((3, 4, 5), jnp.int32)
    starts = jnp.zeros((3, 4, 5), jnp.bool_).at[0].set(True)
    real = jnp.ones((3, 4, 5), jnp.bool_)
    memory: Tree = jnp.zeros((4, 5, width)) if recurrent else ()

    def _init_actor(k: Array) -> Tree:
        if recurrent:
            return actor_model.init(
                k, jnp.zeros((1, 5, width)), x[:1, :1], starts[:1, :1], real[:1, :1]
            )
        return actor_model.init(k, x[:1, :1])

    variables = jax.vmap(_init_actor)(jax.random.split(jax.random.key(103), 5))
    critic = (
        critic_model.init(jax.random.key(104), memory, x, starts, real)
        if recurrent
        else critic_model.init(jax.random.key(104), x)
    )
    config = ppo.PPOConfig(
        parameter_sharing=sharing,
        groups=1,
        value_normalization=False,
        entropy_coefficient=0.02,
    )
    actor_opt, critic_opt = ppo._optimizers(config)
    state = ppo.PPOTrainState(
        variables,
        critic,
        jax.vmap(actor_opt.init)(variables),
        critic_opt.init(critic),
    )
    if sharing == "class":
        groups = jnp.broadcast_to(
            jnp.asarray([0, 1, 2, 0, 4], dtype=jnp.int32), (3, 4, 5)
        )
        batch_group: Array | None = groups[None]
    else:
        groups = jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), (3, 4, 5))
        batch_group = None

    base_adv = jax.random.normal(jax.random.key(105), (3, 4, 5), jnp.float32)
    solo_samples = groups == 0
    # Other groups carry huge shifted/scaled advantages and unequal row counts.
    multi_samples = (groups == 0) | (groups == 1) | (groups == 2) | (groups == 4)
    multi_adv = jnp.where(groups == 0, base_adv, base_adv * 1000.0 + 500.0)

    def _make_batch(samples: Array, adv: Array) -> ppo.PPOMinibatch:
        return ppo.PPOMinibatch(
            x[None],
            x[None],
            mask[None],
            actions[None],
            jnp.full((1, 3, 4, 5), -jnp.log(198.0), jnp.float32),
            jnp.zeros((1, 3, 4, 5), jnp.float32),
            adv[None],
            jnp.zeros((1, 3, 4, 5), jnp.float32),
            starts[None],
            real[None],
            samples[None],
            jnp.zeros((1, 3, 4, 5), jnp.bool_),
            memory[None] if recurrent else (),
            memory[None] if recurrent else (),
            batch_group,
        )

    solo_batch = _make_batch(solo_samples, base_adv)
    multi_batch = _make_batch(multi_samples, multi_adv)

    take0 = functools.partial(jnp.take, indices=0, axis=0)
    solo_g_batch: ppo.PPOMinibatch = jax.tree.map(take0, solo_batch)
    multi_g_batch: ppo.PPOMinibatch = jax.tree.map(take0, multi_batch)
    _, solo_grads = jax.value_and_grad(ppo._actor_loss, has_aux=True)(
        state.actor_params, solo_g_batch, config, method=method
    )
    multi_loss, multi_grads = jax.value_and_grad(ppo._actor_loss, has_aux=True)(
        state.actor_params, multi_g_batch, config, method=method
    )

    for a, b in zip(
        jax.tree.leaves(_select_group(solo_grads, 0)),
        jax.tree.leaves(_select_group(multi_grads, 0)),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    # Absent group 3 must receive exact zero gradients.
    for leaf in jax.tree.leaves(_select_group(multi_grads, 3)):
        np.testing.assert_array_equal(np.asarray(leaf), 0.0)

    solo_next, solo_metrics = ppo.update_minibatch(
        state, solo_batch, config, method=method
    )
    multi_next, multi_metrics = ppo.update_minibatch(
        state, multi_batch, config, method=method
    )
    solo_state_0 = _select_group((solo_next.actor_params, solo_next.actor_opt_state), 0)
    multi_state_0 = _select_group(
        (multi_next.actor_params, multi_next.actor_opt_state), 0
    )
    for a, b in zip(
        jax.tree.leaves(solo_state_0),
        jax.tree.leaves(multi_state_0),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)

    # Logged actor_loss is mean over present actor groups (4 present in multi_batch);
    # logged actor_grad_norm is mean per-group global norm across active groups.
    np.testing.assert_allclose(
        float(multi_metrics.actor_loss),
        float(multi_loss[0]) / 4.0,
        rtol=1e-5,
        atol=1e-6,
    )
    expected_gn = np.mean(
        [
            float(
                jnp.sqrt(
                    sum(
                        jnp.sum(jnp.square(leaf))
                        for leaf in jax.tree.leaves(_select_group(multi_grads, gid))
                    )
                )
            )
            for gid in (0, 1, 2, 4)
        ]
    )
    np.testing.assert_allclose(
        float(multi_metrics.actor_grad_norm), expected_gn, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        float(solo_metrics.actor_grad_norm),
        float(
            jnp.sqrt(
                sum(
                    jnp.sum(jnp.square(leaf))
                    for leaf in jax.tree.leaves(_select_group(solo_grads, 0))
                )
            )
        ),
        rtol=1e-5,
        atol=1e-6,
    )

    # Check multi-group scalar objective against an explicit NumPy per-group oracle.
    logits = ppo._actor_logits(state.actor_params, multi_g_batch, config, method=method)
    logp = np.asarray(ppo.action_log_prob(logits, multi_g_batch.action_mask, actions))
    ent = np.asarray(ppo.action_entropy(logits, multi_g_batch.action_mask))
    ratio = np.exp(logp - np.asarray(multi_g_batch.old_log_prob))
    clipped = np.clip(ratio, 1 - config.clip_epsilon, 1 + config.clip_epsilon)
    adv_np = np.asarray(multi_adv)
    groups_np = np.asarray(groups)
    samples_np = np.asarray(multi_samples)
    expected_loss = 0.0
    for gid in range(5):
        m = samples_np & (groups_np == gid)
        if not np.any(m):
            continue
        ag = adv_np[m]
        sg = (ag - ag.mean()) / (ag.std() + 1e-8)
        surr = np.minimum(ratio[m] * sg, clipped[m] * sg)
        expected_loss += -surr.mean() - config.entropy_coefficient * ent[m].mean()
    np.testing.assert_allclose(
        float(multi_loss[0]), expected_loss, rtol=1e-5, atol=1e-6
    )

    # With groups=2, a group present in only one gradient group must not be diluted
    # by the other gradient group even when other groups are active there.
    config_g2 = dataclasses.replace(config, groups=2)
    g2_samples = jnp.stack([multi_samples, multi_samples & (groups != 4)], axis=0)
    g2_batch = ppo.PPOMinibatch(
        jnp.repeat(x[None], 2, axis=0),
        jnp.repeat(x[None], 2, axis=0),
        jnp.repeat(mask[None], 2, axis=0),
        jnp.repeat(actions[None], 2, axis=0),
        jnp.repeat(jnp.full((1, 3, 4, 5), -jnp.log(198.0), jnp.float32), 2, axis=0),
        jnp.zeros((2, 3, 4, 5), jnp.float32),
        jnp.repeat(multi_adv[None], 2, axis=0),
        jnp.zeros((2, 3, 4, 5), jnp.float32),
        jnp.repeat(starts[None], 2, axis=0),
        jnp.repeat(real[None], 2, axis=0),
        g2_samples,
        jnp.zeros((2, 3, 4, 5), jnp.bool_),
        jnp.repeat(memory[None], 2, axis=0) if recurrent else (),
        jnp.repeat(memory[None], 2, axis=0) if recurrent else (),
        None if batch_group is None else jnp.repeat(batch_group, 2, axis=0),
    )
    g2_next, _ = ppo.update_minibatch(state, g2_batch, config_g2, method=method)
    for a, b in zip(
        jax.tree.leaves(
            _select_group((multi_next.actor_params, multi_next.actor_opt_state), 4)
        ),
        jax.tree.leaves(
            _select_group((g2_next.actor_params, g2_next.actor_opt_state), 4)
        ),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def _pqn_group_case(
    sharing: Literal["all", "class", "none"], *, independent: bool
) -> tuple[pqn.PQNConfig, pqn.PQNTrainState, pqn.PQNBatch]:
    config = pqn.PQNConfig(
        parameter_sharing=sharing,
        normalization="all_layer_norm",
        epochs=1,
        num_minibatches=1,
    )
    shape = (4, 2, 5)
    x = jax.random.normal(jax.random.key(101), (*shape, 4))
    starts = jnp.zeros(shape[:2], jnp.bool_).at[0].set(True)
    valid = jnp.ones_like(starts).at[3, 1].set(False)
    memory = jnp.zeros((2, 5, pqn.PQN_HIDDEN_SIZE))
    network = pqn.PQNNetwork(normalization="all_layer_norm")

    def initialize(key: Array) -> Tree:
        return network.init(key, memory, x, starts, valid, jnp.ones(shape, jnp.bool_))

    grouped = sharing != "all"
    variables: Tree = (
        jax.vmap(initialize)(jax.random.split(jax.random.key(102), 5))
        if grouped
        else initialize(jax.random.key(102))
    )
    optimizer = pqn.pqn_optimizer(config, 10)
    params = variables["params"]
    state = pqn.PQNTrainState(
        pqn.PQNInferenceVariables(params, variables.get("batch_stats", {})),
        jax.vmap(optimizer.init)(params) if grouped else optimizer.init(params),
        jnp.int32(0),
    )
    rewards = jax.random.normal(jax.random.key(103), shape)
    # Slot groups are derived when the batch names none.
    classes = jnp.asarray([[0, 0, 0, 1, 3], [1, 0, 0, 0, 3]], jnp.int32)
    batch = pqn.PQNBatch(
        x,
        jnp.ones((*shape, 198), jnp.bool_),
        jnp.zeros(shape, jnp.int32),
        rewards if independent else rewards[..., 0],
        starts,
        jnp.zeros_like(starts),
        valid,
        jnp.ones(shape, jnp.bool_),
        memory,
        jnp.broadcast_to(classes, shape) if sharing == "class" else None,
        # Slot 4 (class 3) is a frozen partner, so its group has no sample.
        jnp.ones(shape, jnp.bool_).at[..., 4].set(False),
    )
    return config, state, batch


def _pqn_owners(batch: pqn.PQNBatch) -> Array:
    if batch.actor_group is not None:
        return batch.actor_group
    return jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), batch.active.shape)


@pytest.mark.parametrize("sharing", ["class", "none"])
def test_pqn_iql_groups_learn_as_if_each_trained_alone(
    sharing: Literal["class", "none"],
) -> None:
    config, state, batch = _pqn_group_case(sharing, independent=True)

    update = cast(
        Callable[..., tuple[pqn.PQNTrainState, pqn.PQNMetrics]],
        jax.jit(
            functools.partial(
                pqn.update_pqn, pqn=config, planned_learning_blocks=10, independent=True
            )
        ),
    )
    together, metrics = update(state, batch)
    absent = 3 if sharing == "class" else 4
    present = [0, 1] if sharing == "class" else [0, 1, 2, 3]
    alone: dict[int, tuple[pqn.PQNTrainState, pqn.PQNMetrics]] = {}
    for group in present:
        mine = cast(Array, batch.learner_active) & (_pqn_owners(batch) == group)
        alone[group] = update(state, batch._replace(learner_active=mine))
        for got, expected in zip(
            jax.tree.leaves(_select_group(together.network.params, group)),
            jax.tree.leaves(_select_group(alone[group][0].network.params, group)),
            strict=True,
        ):
            np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-7)
    _equal_tree(
        _select_group((state.network.params, state.opt_state), absent),
        _select_group((together.network.params, together.opt_state), absent),
    )
    for name in ("loss", "grad_norm"):
        own = [float(getattr(alone[group][1], name)) for group in present]
        assert min(own) > 0.0
        np.testing.assert_allclose(getattr(metrics, name), np.mean(own), rtol=1e-5)


@pytest.mark.parametrize("sharing", ["class", "none"])
@pytest.mark.parametrize("independent", [False, True])
def test_pqn_groups_with_equal_weights_add_up_to_the_shared_gradient(
    sharing: Literal["class", "none"], independent: bool
) -> None:
    config, state, batch = _pqn_group_case("all", independent=independent)
    grouped_config, _, grouped_batch = _pqn_group_case(sharing, independent=independent)
    loss = functools.partial(pqn._minibatch_loss, independent=independent)
    shared_params = state.network.params
    (shared_loss, _), shared = jax.value_and_grad(loss, has_aux=True)(
        shared_params, {}, batch, config
    )

    def repeat(value: Array) -> Array:
        return jnp.broadcast_to(value, (5, *value.shape))

    (grouped_loss, _), grouped = jax.value_and_grad(loss, has_aux=True)(
        jax.tree.map(repeat, shared_params), {}, grouped_batch, grouped_config
    )
    weights = jnp.ones(5)
    if independent:
        # An IQL group holding n of the N samples has the weight n / N.
        owners = _pqn_owners(grouped_batch)
        pair = batch.valid[:-1] & batch.valid[1:]
        used = np.asarray(cast(Array, batch.learner_active)[:-1] & pair[..., None])
        counts = np.bincount(np.asarray(owners[:-1])[used], minlength=5)
        weights = jnp.asarray(counts / counts.sum(), jnp.float32)
    else:
        np.testing.assert_allclose(grouped_loss, shared_loss, rtol=1e-5)
    for got, expected in zip(
        jax.tree.leaves(grouped), jax.tree.leaves(shared), strict=True
    ):
        np.testing.assert_allclose(
            jnp.tensordot(weights, got, axes=1), expected, rtol=2e-4, atol=1e-6
        )
