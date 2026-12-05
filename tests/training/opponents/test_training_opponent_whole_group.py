"""Check that past copies playing a whole group give each lane its per-lane outputs.

make_opponent_system runs a group of frozen-copy lanes in one of two forms.
With no permanent pin and a bank of at most _WHOLE_GROUP_MAX_SLOTS slots,
every past copy plays the whole group and each lane keeps its own copy's row;
otherwise each lane is a length-one call with its own weights. On the processor,
for a small recurrent float actor with random draws, the two forms give equal
actions, policy IDs and integer memory, and float memory and learning outputs
within 1e-6 of each leaf's largest value (the forms batch the products
differently, so the last float32 bits may move), at 1, 5 and 13
games (one to four groups, the last partly filled), keep_past 1, 6 and 12,
some or all lanes on past copies, a partly filled bank whose empty slots hold
NaN, and a permanent pin; so does an actor with no variables, and so does
vectorize_lanes=False against the whole-group form. A traced program takes
the whole-group form exactly when the bank has 2 to 13 slots, no pin, and an
actor whose own apply hook was declared lane-independent; an undeclared actor
(here a functools.wraps copy, which carries the marker but is another object)
keeps the per-lane form. Every built-in learner actor (the six PPO methods,
recurrent MAPPO, QMIX and PQN-VDN) is declared lane-independent, so its past
copies take the whole-group form.
"""

import functools
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from marl_battlegrounds.baselines import ppo, pqn, qmix
from marl_battlegrounds.baselines.methods import PPO_METHODS
from marl_battlegrounds.core.types import ActionMask
from marl_battlegrounds.evaluation.policy_execution import (
    System,
    SystemInput,
    SystemOutput,
    _declare_lane_independent,  # pyright: ignore[reportPrivateUsage]
    _is_lane_independent,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.input import ActorInput
from marl_battlegrounds.training import opponents
from marl_battlegrounds.training.opponents import (
    OpponentHistory,
    init_opponent_history,
    make_opponent_system,
)

type Tree = Any
type Apply = Callable[[OpponentHistory, Tree, SystemInput, Array], SystemOutput]
WIDTH = 6


def _weights(seed: int) -> dict[str, Array]:
    rng = np.random.default_rng(seed)
    return {
        "a": jnp.asarray(rng.normal(size=(WIDTH, 4)), jnp.float32),
        "b": jnp.asarray(rng.normal(size=(4, 4)), jnp.float32),
        "c": jnp.asarray(rng.normal(size=(4, 9)), jnp.float32),
    }


def _draw(key: Array, logits: Array) -> Array:
    return jax.vmap(jax.random.categorical)(jax.random.split(key, 5), logits)


def _apply(
    variables: Tree, memory: Tree, inputs: SystemInput, keys: Array
) -> SystemOutput:
    start = inputs.episode_start[:, None, None]
    valid = inputs.valid[:, None, None]
    hidden = jnp.where(start, 0.0, memory["h"])
    hidden = jnp.tanh(
        cast(Array, inputs.actors) @ variables["a"] + hidden @ variables["b"]
    )
    hidden = jnp.where(valid, hidden, memory["h"])
    moves = jax.vmap(_draw)(keys, hidden @ variables["c"]).astype(jnp.int32)
    zero = jnp.zeros_like(moves)
    return SystemOutput(
        ActorAction(moves, zero, moves % 2),
        {"h": hidden, "n": memory["n"] + inputs.valid.astype(jnp.int32)},
        learning_outputs={"h": hidden},
        policy_ids=zero,
    )


def _init(variables: Tree, inputs: SystemInput, keys: Array) -> Tree:
    del variables, keys
    size = inputs.valid.shape[0]
    return {"h": jnp.zeros((size, 5, 4)), "n": jnp.zeros((size,), jnp.int32)}


def _stateless(
    variables: Tree, memory: Tree, inputs: SystemInput, keys: Array
) -> SystemOutput:
    del variables, inputs

    def moves(key: Array) -> Array:
        return jax.random.randint(key, (5,), 0, 9)

    drawn = jax.vmap(moves)(keys).astype(jnp.int32)
    zero = jnp.zeros_like(drawn)
    return SystemOutput(ActorAction(drawn, zero, zero), memory)


ACTOR = System(
    "Small Actor",
    _declare_lane_independent(_apply),
    variables=_weights(0),
    init=_init,
    components=({"name": "Small Actor"},),
)


def _inputs(rng: np.random.Generator, size: int) -> SystemInput:
    actors = jnp.asarray(rng.normal(size=(size, 5, WIDTH)), jnp.float32)
    active = jnp.asarray(rng.random((size, 5)) > 0.2)
    return SystemInput(
        cast(ActorInput, actors),
        cast(ActionMask, active),
        active,
        jnp.asarray(rng.random(size) < 0.3),
        jnp.asarray(rng.random(size) > 0.25),
        None,
    )


def _stack(*leaves: Array) -> Array:
    return jnp.stack(leaves)


def _history(
    variables: Tree, size: int, keep: int, count: int, lanes: Array, pin: bool
) -> OpponentHistory:
    history = init_opponent_history(
        variables, num_envs=size, keep_past=keep, pin_first_update=pin
    )
    slots = history.captured_ids.shape[0]
    occupied = jnp.arange(slots) < count

    def empty_is_nan(leaf: Array) -> Array:
        return jnp.where(
            occupied.reshape((-1,) + (1,) * (leaf.ndim - 1)), leaf, jnp.nan
        )

    bank = (
        jax.tree.map(_stack, *[_weights(100 + slot) for slot in range(slots)])
        if variables
        else ()
    )
    history = history._replace(
        historical_variables=jax.tree.map(empty_is_nan, bank),
        count=jnp.int32(count),
        eligible=occupied,
        captured_ids=jnp.where(occupied, jnp.arange(slots), -1).astype(jnp.int32),
        next_capture_id=jnp.int32(count),
        lane_snapshot=lanes,
    )
    if pin:
        history = history._replace(
            pinned_variables=_weights(77), pinned_update=jnp.int32(1)
        )
    return history


def _equal(actual: Tree, expected: Tree) -> None:
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for left, right in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert left.dtype == right.dtype
        got, want = np.asarray(left), np.asarray(right)
        if not jnp.issubdtype(want.dtype, jnp.floating):
            np.testing.assert_array_equal(got, want)
        elif want.size:
            scale = max(float(np.abs(want).max()), 1e-30)
            assert float(np.abs(got - want).max()) <= 1e-6 * scale


def _both_forms(
    monkeypatch: pytest.MonkeyPatch,
    actor: System,
    *arguments: Tree,
    vectorize_lanes: bool = True,
) -> tuple[SystemOutput, SystemOutput]:
    whole = cast(Apply, jax.jit(make_opponent_system(actor).apply))(*arguments)
    with monkeypatch.context() as patch:
        patch.setattr(opponents, "_WHOLE_GROUP_MAX_SLOTS", 0)
        other = make_opponent_system(actor, vectorize_lanes=vectorize_lanes)
        per_lane = cast(Apply, jax.jit(other.apply))(*arguments)
    return whole, per_lane


@pytest.mark.parametrize("size", [1, 5, 13])
@pytest.mark.parametrize("keep", [1, 6, 12])
@pytest.mark.parametrize("pin", [False, True])
def test_whole_group_copies_equal_one_copy_per_lane(
    monkeypatch: pytest.MonkeyPatch, size: int, keep: int, pin: bool
) -> None:
    rng = np.random.default_rng(size * 100 + keep * 10 + pin)
    for share in (0.5, 1.0):
        count = max(1, keep - 1)  # a partly filled bank where keep_past allows it
        frozen = rng.random(size) < share
        frozen[0] = True
        lanes = np.where(frozen, rng.integers(-2 if pin else 0, count, size), -1)
        history = _history(
            ACTOR.variables, size, keep, count, jnp.asarray(lanes, jnp.int32), pin
        )
        memory = {
            "h": jnp.asarray(rng.normal(size=(size, 5, 4)), jnp.float32),
            "n": jnp.asarray(rng.integers(0, 9, size), jnp.int32),
        }
        keys = jax.random.split(jax.random.key(int(rng.integers(1 << 30))), size)
        whole, per_lane = _both_forms(
            monkeypatch, ACTOR, history, memory, _inputs(rng, size), keys
        )
        _equal(whole, per_lane)


def test_an_actor_with_no_variables_and_lanes_run_one_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(3)
    lanes = jnp.asarray([0, 1, -1, 0, 1, -1, -1, 0], jnp.int32)
    stateless = System(
        "No Variables",
        _declare_lane_independent(_stateless),
        variables=(),
        components=({"name": "No Variables"},),
    )
    history = _history((), 8, 3, 2, lanes, False)
    keys = jax.random.split(jax.random.key(5), 8)
    _equal(*_both_forms(monkeypatch, stateless, history, (), _inputs(rng, 8), keys))
    history = _history(ACTOR.variables, 8, 3, 2, lanes, False)
    memory = {
        "h": jnp.asarray(rng.normal(size=(8, 5, 4)), jnp.float32),
        "n": jnp.zeros((8,), jnp.int32),
    }
    arguments = (history, memory, _inputs(rng, 8), keys)
    _equal(*_both_forms(monkeypatch, ACTOR, *arguments, vectorize_lanes=False))


def _takes_whole_group(
    monkeypatch: pytest.MonkeyPatch, actor: System, keep: int, pin: bool
) -> bool:
    per_lane_reads: list[int] = []
    choose = opponents._chosen_variables  # pyright: ignore[reportPrivateUsage]

    def counted(history: OpponentHistory, slot: Array) -> Tree:
        per_lane_reads.append(1)
        return choose(history, slot)

    monkeypatch.setattr(opponents, "_chosen_variables", counted)
    rng = np.random.default_rng(keep)
    lanes = jnp.zeros((4,), jnp.int32)
    history = _history(actor.variables, 4, keep, 1, lanes, pin)
    memory = _init((), _inputs(rng, 4), jnp.zeros(()))
    jax.jit(make_opponent_system(actor).apply).lower(
        history, memory, _inputs(rng, 4), jax.random.split(jax.random.key(0), 4)
    )
    return not per_lane_reads


@pytest.mark.parametrize(
    ("keep", "pin", "whole_group"),
    [(1, False, True), (12, False, True), (13, False, False), (12, True, False)],
)
def test_the_guard_picks_the_whole_group_form_only_for_small_banks_without_a_pin(
    monkeypatch: pytest.MonkeyPatch, keep: int, pin: bool, whole_group: bool
) -> None:
    assert _takes_whole_group(monkeypatch, ACTOR, keep, pin) == whole_group


def test_an_actor_not_declared_lane_independent_keeps_the_per_lane_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @functools.wraps(_apply)
    def copied(
        variables: Tree, memory: Tree, inputs: SystemInput, keys: Array
    ) -> SystemOutput:
        return _apply(variables, memory, inputs, keys)

    undeclared = System(
        "Undeclared",
        copied,
        variables=_weights(0),
        init=_init,
        components=({"name": "Undeclared"},),
    )
    assert not _takes_whole_group(monkeypatch, undeclared, 12, False)


def test_built_in_learner_actors_are_declared_lane_independent() -> None:
    actors = [ppo.make_ppo_system({}, method=method) for method in PPO_METHODS]
    actors += [
        ppo.make_recurrent_mappo_system({}),
        qmix.make_qmix_system({}, epsilon=0.0),
        pqn.make_pqn_system(pqn.PQNInferenceVariables({}, {}), epsilon=0.0),
    ]
    assert [
        actor.name for actor in actors if not _is_lane_independent(actor.apply)
    ] == []
