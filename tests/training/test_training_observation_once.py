"""Check that training builds each game's observation once a round.

Every carry a public collection call returns holds the observation and action
mask built from its own state: the scan, the public step, the compiled and
recorded collectors, and the pinned host route without and with a writer. At
four games across a reset round, the host route hands Team B the exact inputs
the scan route builds after the reset, not the stale pre-reset observations,
and both routes produce identical rollouts. A call that advances no real round
(zero length, a spent budget or a frozen failure) returns the observations it
was given. Core's observe equals the observation and mask reset and step
return in Team Deathmatch, Capture the Flag and King of the Hills. In the
compiled programs (the scan, the public step, the host route's decision and
step, and the generic collector's chunk on both writer routes) no build runs
inside Core's reset or step; counting distinct caller frame chains from
collection.py outward, the build runs twice in the scan, the public step and
the recorded chunk (each round and once as the call returns) and once in the
host decision, the host step and the host writer's chunk. The Team Deathmatch
and Capture the Flag programs hold no other mode's objective code.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.training.test_training_collection import (
    _actor,  # pyright: ignore[reportPrivateUsage]
    _synthetic,  # pyright: ignore[reportPrivateUsage]
)

import marl_battlegrounds.collection as recording_collection
import marl_battlegrounds.training.collection as collection_module
from marl_battlegrounds.core import env as core
from marl_battlegrounds.core.types import (
    Action,
    ActionMask,
    EnvConfig,
    EnvState,
    Observation,
)
from marl_battlegrounds.evaluation.policy_execution import (
    System,
    SystemInput,
    system_inputs,
)
from marl_battlegrounds.evaluation.recording_identity import (
    normalize_system_registration,
)
from marl_battlegrounds.evaluation.run_writer import RunWriter
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.random_valid import random_policy
from marl_battlegrounds.tasks import (
    canonical_tournament_rosters,
    make_standard_capture_the_flag_config,
    make_standard_king_of_the_hills_config,
    make_standard_team_deathmatch_config,
)
from marl_battlegrounds.training import (
    PreparedTrainingContent,
    TrainingCarry,
    TrainingCollection,
    advance_training_step,
    collect_training_rollout,
    init_training_collection,
    make_training_schedule,
    prepare_training_content,
    scan_training_rollout,
)

type Tree = Any
type Context = tuple[TrainingCollection, TrainingCarry]
type BuildSite = tuple[tuple[str, str, int], ...]

CORE = Path(core.__file__)
CORE_NAME = "marl_battlegrounds/core/env.py"
COLLECTION_NAME = "marl_battlegrounds/training/collection.py"
CHUNK = recording_collection._compiled_chunk  # pyright: ignore[reportPrivateUsage]


def _jit[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    return cast(Callable[P, R], jax.jit(function))


@pytest.fixture(scope="module")
def prepared() -> PreparedTrainingContent:
    return prepare_training_content()


def _bytes(tree: Tree) -> list[bytes]:
    return [
        np.ascontiguousarray(np.asarray(x)).tobytes() for x in jax.tree.leaves(tree)
    ]


def _holds_own_observations(carry: TrainingCarry) -> None:
    env, state = carry.env, carry.state

    def one(config: EnvConfig, game: EnvState) -> tuple[Observation, ActionMask]:
        return core.observe(env._core_config(config), game)  # pyright: ignore[reportPrivateUsage]

    observation, mask = _jit(jax.vmap(one))(state.config, state.core_state)
    assert _bytes(carry.observations.observation) == _bytes(observation)
    assert _bytes(state.observation) == _bytes(observation)
    assert _bytes(state.action_mask) == _bytes(mask)
    assert _bytes(carry.observations.source_availability) == _bytes(
        state.source_availability
    )


def _host_apply(
    variables: Tree, memory: list[int], inputs: SystemInput, keys: Tree
) -> tuple[ActorAction, list[int]]:
    del variables, keys
    move = np.broadcast_to(
        (np.asarray(memory, np.int32) % 9)[:, None], (len(memory), 5)
    ).astype(np.int32)
    zero = np.zeros_like(move)
    valid = np.asarray(inputs.valid)
    return ActorAction(move, zero, zero), [  # pyright: ignore[reportArgumentType]
        count + int(flag) for count, flag in zip(memory, valid, strict=True)
    ]


def _host_init(variables: Tree, inputs: SystemInput, keys: Tree) -> list[int]:
    del variables, keys
    return [0] * len(np.asarray(inputs.valid))


def _host_context(prepared: PreparedTrainingContent, *, recording: bool) -> Context:
    actor = _actor()
    collection, carry = init_training_collection(
        actor,
        actor.variables,
        schedule=make_training_schedule(
            total_env_steps=12, num_envs=2, early_history_capture=True
        ),
        prepared=prepared,
        metrics="none",
        recording=recording,
        pinned_opponent_share=0.5,
        pinned_opponent=System(
            "Host Counter", _host_apply, init=_host_init, execution="host"
        ),
    )
    history = carry.history._replace(lane_snapshot=jnp.asarray((-1, -2), jnp.int32))
    return _synthetic((collection, carry._replace(history=history)))


def _plain_context(
    prepared: PreparedTrainingContent, *, recording: bool = False
) -> Context:
    actor = _actor()
    return _synthetic(
        init_training_collection(
            actor,
            actor.variables,
            schedule=make_training_schedule(total_env_steps=12, num_envs=2),
            prepared=prepared,
            metrics="none",
            recording=recording,
        )
    )


def _writer(root: Path, collection: TrainingCollection) -> RunWriter:
    policies: dict[str, object] = {
        team: normalize_system_registration(system, phase="training")[1]
        for team, system in (
            ("team_a", collection.actor),
            ("team_b", collection.opponent),
        )
    }
    return RunWriter(output_dir=root, phase="training", policies=policies)


def _collect(context: Context, root: Path | None, blocks: int = 3) -> None:
    collection, carry = context
    writer = None if root is None else _writer(root, collection)
    try:
        for _ in range(blocks):
            carry, rollout = collect_training_rollout(
                collection, carry, length=3, writer=writer
            )
            _holds_own_observations(carry)
            assert _bytes(rollout.final_observations) == _bytes(carry.observations)
    finally:
        if writer is not None:
            writer.close()


def test_scan_and_public_step_return_the_observations_of_their_own_state(
    prepared: PreparedTrainingContent,
) -> None:
    collection, start = _plain_context(prepared)
    scan = _jit(partial(scan_training_rollout, collection, length=3))
    carry = start
    for _ in range(3):
        carry, rollout = scan(carry)
        _holds_own_observations(carry)
        assert _bytes(rollout.final_observations) == _bytes(carry.observations)
    step = _jit(partial(advance_training_step, collection))
    carry = start
    for _ in range(7):
        carry, _ = step(carry)
        _holds_own_observations(carry)


@pytest.mark.parametrize("route", ["compiled", "recorded", "host", "host writer"])
def test_collectors_return_the_observations_of_their_own_state(
    prepared: PreparedTrainingContent, route: str, tmp_path: Path
) -> None:
    recording = route in ("recorded", "host writer")
    context = (
        _host_context(prepared, recording=recording)
        if route.startswith("host")
        else _plain_context(prepared, recording=recording)
    )
    _collect(context, tmp_path if recording else None)


def _jax_apply(
    variables: Tree, memory: jax.Array, inputs: SystemInput, keys: Tree
) -> tuple[ActorAction, jax.Array]:
    del variables, keys
    move = jnp.broadcast_to((memory % 9)[:, None], (memory.shape[0], 5)).astype(
        jnp.int32
    )
    zero = jnp.zeros_like(move)
    return ActorAction(move, zero, zero), memory + inputs.valid.astype(jnp.int32)


def _jax_init(variables: Tree, inputs: SystemInput, keys: Tree) -> jax.Array:
    del variables, keys
    return jnp.zeros(inputs.valid.shape, dtype=jnp.int32)


def test_host_team_b_inputs_match_scan_round_at_four_games(
    prepared: PreparedTrainingContent,
) -> None:
    recorded: list[SystemInput] = []

    def copy_leaf(leaf: Tree) -> np.ndarray[Any, Any]:
        return np.array(leaf, copy=True)

    def recording_host_apply(
        variables: Tree, memory: list[int], inputs: SystemInput, keys: Tree
    ) -> tuple[ActorAction, list[int]]:
        recorded.append(jax.tree.map(copy_leaf, inputs))
        return _host_apply(variables, memory, inputs, keys)

    actor = _actor()
    schedule = make_training_schedule(
        total_env_steps=20, num_envs=4, early_history_capture=True
    )
    lanes = jnp.asarray((-1, -2, -1, -2), jnp.int32)

    def build(opponent: System) -> Context:
        collection, carry = init_training_collection(
            actor,
            actor.variables,
            schedule=schedule,
            prepared=prepared,
            metrics="none",
            recording=False,
            pinned_opponent_share=0.8,
            pinned_opponent=opponent,
        )
        history = carry.history._replace(lane_snapshot=lanes)
        return _synthetic((collection, carry._replace(history=history)), horizon=2)

    host_collection, host_start = build(
        System("Host Counter", recording_host_apply, init=_host_init, execution="host")
    )
    scan_collection, scan_start = build(
        System("JAX Counter", _jax_apply, init=_jax_init, execution="jax")
    )
    scan_after_two, _ = _jit(partial(scan_training_rollout, scan_collection, length=2))(
        scan_start
    )
    assert bool(jnp.all(scan_after_two.state.done.done))
    scan_prepared = _jit(partial(collection_module._prepare_round, scan_collection))(  # pyright: ignore[reportPrivateUsage]
        scan_after_two
    )
    pinned = scan_prepared.history.lane_snapshot == -2
    assert bool(jnp.any(pinned))
    expected = system_inputs(scan_prepared.observations, scan_prepared.state, team=1)
    expected = expected._replace(valid=expected.valid & pinned)
    stale = system_inputs(
        scan_after_two.observations, scan_prepared.state, team=1
    )._replace(valid=expected.valid)
    assert _bytes(expected) != _bytes(stale)

    host_carry, host_rollout = collect_training_rollout(
        host_collection, host_start, length=3
    )
    scan_carry, scan_rollout = _jit(
        partial(scan_training_rollout, scan_collection, length=3)
    )(scan_start)
    assert len(recorded) == 3
    assert _bytes(recorded[2]) == _bytes(expected)
    assert _bytes(host_rollout) == _bytes(scan_rollout)
    assert _bytes(host_carry.observations) == _bytes(scan_carry.observations)
    assert _bytes(host_carry.state.core_state) == _bytes(scan_carry.state.core_state)


def _fill(leaf: jax.Array) -> jax.Array:
    return jnp.zeros_like(leaf) if leaf.dtype == jnp.bool_ else jnp.full_like(leaf, -7)


def _sentinel(carry: TrainingCarry) -> TrainingCarry:
    observation = cast(Observation, jax.tree.map(_fill, carry.state.observation))
    mask = cast(ActionMask, jax.tree.map(_fill, carry.state.action_mask))
    return carry._replace(
        observations=carry.observations._replace(observation=observation),
        state=carry.state._replace(observation=observation, action_mask=mask),
    )


@pytest.mark.parametrize("case", ["zero length", "spent budget", "frozen failure"])
def test_a_call_with_no_real_round_returns_the_observations_it_was_given(
    prepared: PreparedTrainingContent, case: str
) -> None:
    collection, carry = _plain_context(prepared)
    if case == "zero length":
        given = _sentinel(carry)
        returned, _ = _jit(partial(scan_training_rollout, collection, length=0))(given)
    elif case == "spent budget":
        spent, _ = _jit(partial(scan_training_rollout, collection, length=6))(carry)
        given = _sentinel(spent)
        returned, _ = _jit(partial(advance_training_step, collection))(given)
    else:
        failed = carry._replace(
            state=carry.state._replace(
                lifecycle_error=jnp.ones_like(carry.state.lifecycle_error)
            )
        )
        given = _sentinel(failed)
        returned, _ = _jit(partial(scan_training_rollout, collection, length=3))(given)
    assert _bytes(returned.observations) == _bytes(given.observations)
    assert _bytes(returned.state.observation) == _bytes(given.state.observation)
    assert _bytes(returned.state.action_mask) == _bytes(given.state.action_mask)


@pytest.mark.parametrize("task", ["tdm", "ctf", "koth"])
def test_core_observe_equals_what_reset_and_step_return(task: str) -> None:
    team_a, team_b = canonical_tournament_rosters()
    make = {
        "tdm": make_standard_team_deathmatch_config,
        "ctf": make_standard_capture_the_flag_config,
        "koth": make_standard_king_of_the_hills_config,
    }[task]
    config = make(map_id=12, team_a_roster=team_a, team_b_roster=team_b)
    reset = _jit(core.reset)
    observe = _jit(core.observe)

    def act(
        state: EnvState, observation: Observation, mask: ActionMask, key: jax.Array
    ) -> tuple[EnvState, Observation, Tree, Tree, ActionMask, Tree]:
        chosen = jax.vmap(random_policy)(observation, mask, jax.random.split(key, 10))
        return core.step(config, state, mask, Action(*chosen), key)

    step = _jit(act)

    state, observation, mask, _ = reset(config, jax.random.key(3))
    assert _bytes(observe(config, state)) == _bytes((observation, mask))
    for tick in range(40):
        state, observation, _, _, mask, _ = step(
            state, observation, mask, jax.random.key(100 + tick)
        )
        assert _bytes(observe(config, state)) == _bytes((observation, mask))


def _function_lines(path: Path) -> dict[str, tuple[int, int]]:
    tree = ast.parse(path.read_text())
    return {
        node.name: (node.lineno, node.end_lineno or node.lineno)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


def _table(lines: list[str], head: str, pattern: str) -> dict[int, tuple[str, ...]]:
    start = next(index for index, line in enumerate(lines) if line.strip() == head)
    rows: dict[int, tuple[str, ...]] = {}
    for line in lines[start + 1 :]:
        match = re.match(pattern, line.strip())
        if match is None:
            break
        rows[int(match.group(1))] = match.groups()[1:]
    return rows


def _frame_chains(text: str) -> list[list[tuple[str, str, int]]]:
    lines = text.splitlines()
    files = _table(lines, "FileNames", r'(\d+) "(.*)"$')
    names = _table(lines, "FunctionNames", r'(\d+) "(.*)"$')
    locations = _table(
        lines,
        "FileLocations",
        r"(\d+) \{file_name_id=(\d+) function_name_id=(\d+) line=(\d+)",
    )
    frames = _table(
        lines,
        "StackFrames",
        r"(\d+) \{file_location_id=(\d+) parent_frame_id=(\d+)",
    )
    chains: list[list[tuple[str, str, int]]] = []
    for first in {int(x) for x in re.findall(r"stack_frame_id=(\d+)", text)}:
        chain: list[tuple[str, str, int]] = []
        frame = first
        while frame in frames:
            location, parent = frames[frame]
            file_id, name_id, line = locations[int(location)]
            chain.append((files[int(file_id)][0], names[int(name_id)][0], int(line)))
            # XLA prints each parent id plus one, and a printed 1 means no parent.
            parent_frame = int(parent) - 1
            assert parent_frame < frame, "a stack frame's parent must come before it"
            frame = parent_frame
        chains.append(chain)
    return chains


def _build_sites(text: str) -> set[BuildSite]:
    core_lines = _function_lines(CORE)
    body = core_lines["_build_observation_and_action_mask"]
    forbidden = [core_lines["step"], core_lines["reset"]]
    sites: set[BuildSite] = set()
    for chain in _frame_chains(text):
        in_core = [line for file, _, line in chain if file.endswith(CORE_NAME)]
        if not any(body[0] <= line <= body[1] for line in in_core):
            continue
        assert not any(
            low <= line <= high for line in in_core for low, high in forbidden
        ), f"an observation build runs inside Core's reset or step: {sorted(in_core)}"
        first = next(
            index
            for index, (file, _, _) in enumerate(chain)
            if file.endswith(COLLECTION_NAME)
        )
        sites.add(tuple(chain[first:]))
    return sites


def _other_modes(text: str, task: str) -> int:
    others = {"tdm": ("ctf", "koth"), "ctf": ("koth",)}[task]
    handlers = {f"_handle_{mode}_task_mode_features" for mode in others}
    return sum(
        any(name in handlers for _, name, _ in chain) for chain in _frame_chains(text)
    )


def _compiled(function: Tree, *arguments: Tree) -> str:
    return function.lower(*arguments).compile().as_text()


def _shape(leaf: jax.Array) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)


def _spy_chunks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    texts: list[str] = []

    def spy(*arguments: Tree, **options: Tree) -> Callable[..., Tree]:
        program = CHUNK(*arguments, **options)

        def run(*values: Tree) -> Tree:
            if not texts:
                texts.append(_compiled(program, *jax.tree.map(_shape, values)))
            return program(*values)

        return run

    monkeypatch.setattr(recording_collection, "_compiled_chunk", spy)
    return texts


def test_compiled_programs_build_where_training_asks_and_only_there(
    prepared: PreparedTrainingContent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    collection, carry = _plain_context(prepared)
    scan = collection_module._compiled_rollout(collection, 2)  # pyright: ignore[reportPrivateUsage]
    scan_text = _compiled(scan, carry)
    assert len(_build_sites(scan_text)) == 2
    assert _other_modes(scan_text, "tdm") == 0
    step = jax.jit(partial(advance_training_step, collection))
    assert len(_build_sites(_compiled(step, carry))) == 2
    texts = _spy_chunks(monkeypatch)
    _collect(_plain_context(prepared, recording=True), tmp_path / "plain", 1)
    assert len(_build_sites(texts[0])) == 2
    host, start = _host_context(prepared, recording=False)
    decision = collection_module._host_decision_compiled(host)  # pyright: ignore[reportPrivateUsage]
    assert len(_build_sites(_compiled(decision, start))) == 1
    prepared_carry = decision(start)[0]
    host_step = collection_module._host_step_compiled(host)  # pyright: ignore[reportPrivateUsage]
    assert len(_build_sites(_compiled(host_step, prepared_carry))) == 1
    texts = _spy_chunks(monkeypatch)
    _collect(_host_context(prepared, recording=True), tmp_path / "host", 1)
    assert len(_build_sites(texts[0])) == 1


def test_capture_the_flag_scan_holds_no_king_of_the_hills_code() -> None:
    actor = _actor()
    collection, carry = init_training_collection(
        actor,
        actor.variables,
        schedule=make_training_schedule(total_env_steps=4, num_envs=2, task="ctf"),
        prepared=prepare_training_content(task="ctf"),
        metrics="none",
        task="ctf",
    )
    scan = collection_module._compiled_rollout(collection, 2)  # pyright: ignore[reportPrivateUsage]
    text = _compiled(scan, carry)
    assert len(_build_sites(text)) == 2
    assert _other_modes(text, "ctf") == 0
