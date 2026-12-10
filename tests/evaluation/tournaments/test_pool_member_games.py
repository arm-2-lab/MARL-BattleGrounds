"""Check that pool members which act game by game run only on their own games.

A pool gives each game to one member. When the pool controls whole teams and
learner outputs are dropped, JAX Policy adapters and System apply hooks
declared lane-independent take the compact route: their games are gathered
into groups of ceil(B / 16) (padding rows are never written back), run and
written back, and no games means no call. On CPU the compact route must give
exactly the full-batch route's owned actions, policy IDs and next memory with
one partly filled group, one full group, several groups, every game and no
games. A real pool takes the compact route and compiles a Policy member once;
the same pool inside a team, or with learner outputs kept, keeps the per-slot
route while it has fewer than _TEAM_POOL_MIN_MEMBERS members. A pool with at
least that many members takes the compact route inside a team too, with
learner outputs kept or dropped and fixed or per-game slots: it matches the
full-batch route's owned actions, policy IDs and next memory exactly, its
learner outputs equal the full-batch outputs on each member's own games and
read zero elsewhere, and the team around it never takes the pool route.
Only Policies and declared,
reset-free, leading-B members are row-safe; a wrapper that copies the marker
is not. The built-in PPO, QMIX and PQN actor factories declare their hooks.
The one-pass partitioned pool executor must also match the full-batch route
bit-for-bit across active, idle, mixed row-safe/non-row-safe members, invalid
games, inactive slots and out-of-range choices. Homogeneous row-safe members
with matching static call structure and array parameter/template/memory specs
must trace once as a single grouped body, match the full-batch route exactly
across serial (wave_width=1) and vmapped (wave_width>1) modes, custom tile
capacities, multi-tile overflow, zero-active-game batches, typed and legacy
keys with member index 0 inside a group, and clean full-batch fallback when
kept learner outputs do not lead with the game axis.
"""

# pyright: reportPrivateUsage=false
import functools
import itertools
from dataclasses import replace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import marl_battlegrounds as marl_bgs
from marl_battlegrounds.baselines.ppo import make_ppo_system
from marl_battlegrounds.baselines.pqn import make_pqn_system
from marl_battlegrounds.baselines.qmix import make_qmix_system
from marl_battlegrounds.evaluation import policy_execution
from marl_battlegrounds.evaluation.policy_execution import (
    Policy,
    System,
    SystemInput,
    SystemOutput,
    _adapter_template,
    _compact_jax_pool_member,
    _composed_jax_apply,
    _declare_lane_independent,
    _execution,
    _initial_memory,
    _jax_apply,
    _member_keys,
    _partition_pool_games,
    _row_safe,
    _slot_keys,
    policy,
    shared_policy,
    system_inputs,
)
from marl_battlegrounds.policies.actor import ActorAction

type Tree = Any


def _inputs(size: int) -> SystemInput:
    env = marl_bgs.make("tdm", map_id=0, num_envs=size, metrics="none")
    obs, state = env.reset(jax.random.key(17))
    return system_inputs(obs, state, team=1)


def _counting_policy(traces: list[int] | None = None) -> Policy:
    def counting(
        variables: Array, carry: Array, actor: Tree, mask: Tree, key: Array
    ) -> tuple[ActorAction, Array]:
        if traces is not None:
            traces.append(1)
        draw = jax.random.randint(key, (), 0, 7)
        move = ((carry + variables + draw) % 7).astype(jnp.int32)
        return ActorAction(move, jnp.int32(0), draw.astype(jnp.int32)), carry + 1

    return Policy("Counting", counting, jnp.int32(3), initial_carry=jnp.int32(0))


def _policy_member(traces: list[int] | None = None) -> System:
    return shared_policy(_counting_policy(traces))


def _lane_member(reset: bool = False) -> System:
    def lane_apply(
        variables: Array, memory: Array, inputs: SystemInput, keys: Array
    ) -> SystemOutput:
        def draw(key: Array) -> Array:
            return jax.random.randint(key, (5,), 0, 9)

        bits = jax.vmap(draw)(keys)
        move = ((memory + variables + bits) % 9).astype(jnp.int32)
        zero = jnp.zeros_like(move)
        return SystemOutput(
            ActorAction(move, zero, zero),
            memory + inputs.active_mask.astype(jnp.int32),
            learning_outputs={"value": move.astype(jnp.float32)},
        )

    def lane_init(variables: Array, inputs: SystemInput, keys: Array) -> Array:
        return jnp.zeros(inputs.active_mask.shape, jnp.int32)

    def lane_reset(old: Array, fresh: Array, mask: Array) -> Array:
        return jnp.where(mask[:, None], fresh, old)

    return System(
        "Lane",
        _declare_lane_independent(lane_apply),
        jnp.int32(2),
        init=lane_init,
        reset_memory=lane_reset if reset else None,
    )


def _both_routes(
    member: System, size: int, owned_games: np.ndarray
) -> tuple[SystemOutput, SystemOutput, SystemInput]:
    inputs = _inputs(size)
    execution = _execution(member)
    template = _adapter_template(member)
    keys = jax.random.split(jax.random.key(5), size)
    owned = inputs.active_mask & jnp.asarray(owned_games)[:, None]
    child = inputs._replace(
        controlled_mask=owned, valid=inputs.valid & jnp.any(owned, axis=1)
    )
    memory = _initial_memory(execution, member.variables, template, inputs, keys)

    def varied(leaf: Array) -> Array:
        return leaf + jnp.arange(leaf.size, dtype=leaf.dtype).reshape(leaf.shape)

    memory = jax.tree.map(varied, memory)
    slot_keys = _slot_keys(keys)
    full = cast(
        SystemOutput,
        _composed_jax_apply(
            execution,
            member.variables,
            template,
            memory,
            child,
            _member_keys(keys, 0),
            slot_keys,
            keep_learning_outputs=False,
        ),
    )
    padded_games, starts, counts = _partition_pool_games(
        inputs.valid, owned, jnp.zeros(size, jnp.int32), 1
    )
    zero = jnp.zeros((size, 5), jnp.int32)
    actions, ids, _, next_memory = cast(
        tuple[ActorAction, Array, None, Tree],
        _compact_jax_pool_member(
            execution,
            member.variables,
            template,
            memory,
            inputs,
            owned,
            keys,
            slot_keys,
            padded_games,
            starts[0],
            counts[0],
            ActorAction(zero, zero, zero),
            jnp.full((size, 5), -1, jnp.int32),
            None,
            0,
            0,
            -1,
        ),
    )
    compact = SystemOutput(actions, next_memory, policy_ids=ids)
    return full, compact, child


def _games(size: int, owned: tuple[int, ...]) -> np.ndarray:
    games = np.zeros(size, np.bool_)
    games[list(owned)] = True
    return games


@pytest.mark.parametrize("member", ("policy", "lane"))
@pytest.mark.parametrize(
    "size,owned",
    (
        (48, (3, 17)),
        (48, (0, 20, 47)),
        (48, (1, 2, 3, 4, 5, 40)),
        (8, tuple(range(8))),
        (8, ()),
    ),
    ids=(
        "one-group-with-padding",
        "one-full-group",
        "several-groups",
        "every-game",
        "no-games",
    ),
)
def test_compact_route_matches_full_batch_route(
    member: str, size: int, owned: tuple[int, ...]
) -> None:
    method = _policy_member() if member == "policy" else _lane_member()
    full, compact, child = _both_routes(method, size, _games(size, owned))
    retained = np.asarray(cast(Array, child.controlled_mask) & child.valid[:, None])
    for full_head, compact_head in zip(full.actions, compact.actions, strict=True):
        np.testing.assert_array_equal(
            np.asarray(compact_head)[retained], np.asarray(full_head)[retained]
        )
    np.testing.assert_array_equal(
        np.where(retained, np.asarray(compact.policy_ids), -9),
        np.where(retained, np.asarray(full.policy_ids), -9),
    )
    for full_leaf, compact_leaf in zip(
        jax.tree.leaves(full.next_memory),
        jax.tree.leaves(compact.next_memory),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(compact_leaf), np.asarray(full_leaf))
    assert compact.learning_outputs == full.learning_outputs == ()


def _policy_traces(*, inside_team: bool, keep: bool) -> int:
    traces: list[int] = []
    member = _policy_member(traces)
    mixture = marl_bgs.pool({member: 1.0, shared_policy(policy("random")): 1.0})
    system = (
        marl_bgs.team(mixture, "random", slots=[[0, 1, 2], [3, 4]])
        if inside_team
        else mixture
    )
    inputs = _inputs(48)
    keys = jax.random.split(jax.random.key(12), 48)
    execution = _execution(system)
    template = _adapter_template(system)
    memory = _initial_memory(execution, system.variables, template, inputs, keys)

    def trace() -> SystemOutput:
        return _jax_apply(
            execution,
            system.variables,
            template,
            memory,
            inputs,
            keys,
            keys,
            jnp.zeros(48, jnp.bool_),
            keep_learning_outputs=keep,
        )

    jax.make_jaxpr(trace)()
    return len(traces)


def test_whole_team_pool_with_dropped_outputs_takes_the_compact_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(policy_execution, "_TEAM_POOL_MIN_MEMBERS", 3)
    # One whole-team copy in the group loop; the per-slot route traces a
    # whole-team copy and five column copies.
    assert _policy_traces(inside_team=False, keep=False) == 1
    assert _policy_traces(inside_team=True, keep=False) >= 6
    assert _policy_traces(inside_team=False, keep=True) >= 6


def _large_pool(count: int) -> System:
    counting = _counting_policy()
    lane = _lane_member()
    return marl_bgs.pool(
        {
            (
                replace(lane, variables=jnp.int32(index))
                if index % 2
                else shared_policy(counting)
            ): 1.0
            for index in range(count)
        }
    )


@pytest.mark.parametrize(
    "count,keep,layout",
    (
        (2, True, "fixed"),
        (5, False, "per-game"),
        (5, True, "fixed"),
        (5, True, "per-game"),
        (40, True, "per-game"),
    ),
)
def test_large_pool_inside_a_team_matches_the_full_batch_route(
    monkeypatch: pytest.MonkeyPatch, layout: str, count: int, keep: bool
) -> None:
    size = 48
    inputs = _inputs(size)
    rng = np.random.default_rng(count)
    learner = np.zeros((size, 5), np.bool_)
    if layout == "fixed":
        learner[:, 0] = True
    else:
        subsets = [
            list(subset)
            for length in range(1, 5)
            for subset in itertools.combinations(range(5), length)
        ]
        for game, row in enumerate(rng.integers(len(subsets), size=size)):
            learner[game, subsets[int(row)]] = True
    owned = inputs.active_mask & ~jnp.asarray(learner)
    valid = inputs.valid.at[jnp.asarray([4, 30])].set(False) & jnp.any(owned, axis=1)
    inputs = inputs._replace(controlled_mask=owned, valid=valid)
    system = _large_pool(count)
    execution = _execution(system)
    composition = policy_execution._composition(execution)
    assert composition is not None
    keys = jax.random.split(jax.random.key(3), size)
    memory = _initial_memory(
        execution, system.variables, _adapter_template(system), inputs, keys
    )
    choice = jnp.asarray(rng.integers(count, size=size), jnp.int32)
    memory = memory._replace(choice=choice)

    def route(min_members: int) -> SystemOutput:
        monkeypatch.setattr(policy_execution, "_TEAM_POOL_MIN_MEMBERS", min_members)

        def run(mem: Tree, inp: SystemInput, key: Array) -> SystemOutput:
            return composition.run(
                system.variables,
                mem,
                inp,
                key,
                keep_learning_outputs=keep,
                owns_whole_team=False,
            )

        return cast(SystemOutput, jax.jit(run)(memory, inputs, keys))

    full, own = route(count + 1), route(count)
    retained = np.asarray(owned & valid[:, None])
    for full_head, own_head in zip(full.actions, own.actions, strict=True):
        np.testing.assert_array_equal(
            np.asarray(own_head)[retained], np.asarray(full_head)[retained]
        )
    np.testing.assert_array_equal(
        np.where(retained, np.asarray(own.policy_ids), -9),
        np.where(retained, np.asarray(full.policy_ids), -9),
    )
    for full_leaf, own_leaf in zip(
        jax.tree.leaves(full.next_memory), jax.tree.leaves(own.next_memory), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(own_leaf), np.asarray(full_leaf))
    if not keep:
        assert full.learning_outputs == own.learning_outputs == ()
        return
    assert jax.tree.leaves(own.learning_outputs)
    for index, (full_out, own_out) in enumerate(
        zip(full.learning_outputs, own.learning_outputs, strict=True)
    ):
        played = np.asarray(valid & (choice == index))
        for full_leaf, own_leaf in zip(
            jax.tree.leaves(full_out), jax.tree.leaves(own_out), strict=True
        ):
            np.testing.assert_array_equal(
                np.asarray(own_leaf)[played], np.asarray(full_leaf)[played]
            )
            assert not np.any(np.asarray(own_leaf)[~played])


def test_a_team_never_takes_the_pool_route_but_its_large_pool_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The team's two members meet the member rule too, so only being a pool
    # decides which composition takes the route.
    monkeypatch.setattr(policy_execution, "_TEAM_POOL_MIN_MEMBERS", 2)
    learner_traces: list[int] = []
    partner_traces: list[int] = []
    partners = marl_bgs.pool(
        {
            _policy_member(partner_traces): 1.0,
            shared_policy(policy("random")): 1.0,
            shared_policy(policy("random")): 1.0,
        }
    )
    system = marl_bgs.team(
        _policy_member(learner_traces), partners, slots=[[0], [1, 2, 3, 4]]
    )
    inputs = _inputs(48)
    keys = jax.random.split(jax.random.key(12), 48)
    execution = _execution(system)
    template = _adapter_template(system)
    memory = _initial_memory(execution, system.variables, template, inputs, keys)

    def trace() -> SystemOutput:
        return _jax_apply(
            execution,
            system.variables,
            template,
            memory,
            inputs,
            keys,
            keys,
            jnp.zeros(48, jnp.bool_),
        )

    jax.make_jaxpr(trace)()
    # The partner pool runs its Policy member once in the group loop; the team
    # gives its own member the per-slot route (a whole-team copy and columns).
    assert len(partner_traces) == 1
    assert len(learner_traces) >= 6


def test_only_policies_and_declared_leading_batch_members_are_row_safe() -> None:
    inputs = _inputs(4)
    keys = jax.random.split(jax.random.key(9), 4)

    def row_safe(method: System, memory: Tree | None = None) -> bool:
        execution = _execution(method)
        if memory is None:
            memory = _initial_memory(
                execution, method.variables, _adapter_template(method), inputs, keys
            )
        return _row_safe(execution, memory, 4)

    def plain(
        variables: Array, memory: Array, inputs: SystemInput, keys: Array
    ) -> SystemOutput:
        zero = jnp.zeros(inputs.active_mask.shape, jnp.int32)
        return SystemOutput(ActorAction(zero, zero, zero), memory)

    assert row_safe(_policy_member())
    assert row_safe(_lane_member())
    assert not row_safe(_lane_member(reset=True))
    assert not row_safe(_lane_member(), memory=(jnp.zeros((4, 5)), jnp.int32(0)))
    assert not row_safe(System("Plain", plain))
    host = Policy("Host", _policy_member()._policies[0].apply, execution="host")
    assert not row_safe(shared_policy(host), memory=())


def test_wrappers_that_copy_the_marker_keep_the_full_batch() -> None:
    base = make_ppo_system({}, method="mappo")
    memory = jnp.zeros((4, 5, 128), jnp.float32)

    @functools.wraps(base.apply)
    def wrapped(
        variables: Tree, memory: Tree, inputs: SystemInput, keys: Array
    ) -> SystemOutput:
        return base.apply(variables, memory, inputs, keys)

    assert getattr(wrapped, "_marl_lane_independent", None) is base.apply
    assert _row_safe(_execution(base), memory, 4)
    for apply in (wrapped, jax.jit(base.apply)):
        method = System("Wrapped", apply, init=base.init)
        assert not _row_safe(_execution(method), memory, 4)


def test_built_in_actor_factories_declare_lane_independent_hooks() -> None:
    systems = (
        make_ppo_system({}, method="mappo"),
        make_ppo_system({}, method="ff_mappo"),
        make_ppo_system({}, method="mappo", parameter_sharing="class"),
        make_qmix_system({}),
        make_pqn_system({}),  # pyright: ignore[reportArgumentType]
    )
    for system in systems:
        assert getattr(system.apply, "_marl_lane_independent", None) is system.apply


def test_partitioned_pool_matches_full_batch_with_idle_and_mixed_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Six members stay below the member rule, so kept learner outputs keep the
    # full-batch route as the reference.
    monkeypatch.setattr(policy_execution, "_TEAM_POOL_MIN_MEMBERS", 7)
    size = 48
    inputs = _inputs(size)
    valid = jnp.ones(size, jnp.bool_).at[jnp.asarray([2, 19, 47])].set(False)
    active = inputs.active_mask.at[5, 4].set(False).at[12, 0].set(False)
    inputs = inputs._replace(valid=valid, active_mask=active)
    members = (
        _policy_member(),
        _lane_member(),
        _policy_member(),
        _lane_member(),
        _lane_member(reset=True),
        _policy_member(),
    )
    pool_sys = marl_bgs.pool({member: 1.0 for member in members})
    execution = _execution(pool_sys)
    template = _adapter_template(pool_sys)
    keys = jax.random.split(jax.random.key(31), size)
    memory = _initial_memory(execution, pool_sys.variables, template, inputs, keys)
    # Assign active games to members 0, 1, 4, 5; keep members 2 and 3 idle;
    # include out-of-range choices on two games to check sentinel clamping.
    choices = np.full(size, 0, dtype=np.int32)
    choices[1::4] = 1
    choices[2::4] = 4
    choices[3::4] = 5
    choices[7] = -1
    choices[23] = 99
    memory = memory._replace(choice=jnp.asarray(choices, jnp.int32))

    def run_pool(
        mem: object,
        inp: SystemInput,
        key: jax.Array,
        *,
        keep_learning_outputs: bool,
    ) -> SystemOutput:
        return _jax_apply(
            execution,
            pool_sys.variables,
            template,
            mem,
            inp,
            key,
            key,
            jnp.zeros(size, jnp.bool_),
            keep_learning_outputs=keep_learning_outputs,
        )

    full = cast(
        SystemOutput,
        jax.jit(lambda m, inp, k: run_pool(m, inp, k, keep_learning_outputs=True))(  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType]
            memory, inputs, keys
        ),
    )
    partitioned = cast(
        SystemOutput,
        jax.jit(lambda m, inp, k: run_pool(m, inp, k, keep_learning_outputs=False))(  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType]
            memory, inputs, keys
        ),
    )
    for full_head, part_head in zip(full.actions, partitioned.actions, strict=True):
        np.testing.assert_array_equal(np.asarray(part_head), np.asarray(full_head))
    np.testing.assert_array_equal(
        np.asarray(partitioned.policy_ids), np.asarray(full.policy_ids)
    )
    for full_leaf, part_leaf in zip(
        jax.tree.leaves(full.next_memory),
        jax.tree.leaves(partitioned.next_memory),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(part_leaf), np.asarray(full_leaf))
    assert partitioned.learning_outputs == ()


def test_homogeneous_group_traces_once_across_many_members() -> None:
    traces: list[int] = []
    counting = _counting_policy(traces)
    members = {shared_policy(counting): 1.0 for _ in range(20)}
    mixture = marl_bgs.pool(members)
    inputs = _inputs(48)
    keys = jax.random.split(jax.random.key(15), 48)
    execution = _execution(mixture)
    template = _adapter_template(mixture)
    memory = _initial_memory(execution, mixture.variables, template, inputs, keys)

    def trace() -> SystemOutput:
        return _jax_apply(
            execution,
            mixture.variables,
            template,
            memory,
            inputs,
            keys,
            keys,
            jnp.zeros(48, jnp.bool_),
            keep_learning_outputs=False,
        )

    jax.make_jaxpr(trace)()
    assert len(traces) == 1


@pytest.mark.parametrize("wave_width", (1, 4, 20), ids=("v1", "v4", "v20"))
@pytest.mark.parametrize("legacy_keys", (False, True), ids=("typed", "legacy"))
def test_homogeneous_group_matches_full_batch_across_wave_modes(
    monkeypatch: pytest.MonkeyPatch,
    wave_width: int,
    legacy_keys: bool,
) -> None:
    monkeypatch.setattr(policy_execution, "_POOL_GROUP_WAVE_WIDTH", wave_width)
    size = 48
    inputs = _inputs(size)
    valid = jnp.ones(size, jnp.bool_).at[jnp.asarray([3, 19, 47])].set(False)
    active = inputs.active_mask.at[6, 4].set(False)
    inputs = inputs._replace(valid=valid, active_mask=active)
    lane = _lane_member()
    counting = _counting_policy()
    members = [
        *(replace(lane, variables=jnp.int32(i)) for i in range(12)),
        *(shared_policy(counting) for _ in range(8)),
        _lane_member(reset=True),
    ]
    pool_sys = marl_bgs.pool({member: 1.0 for member in members})
    execution = _execution(pool_sys)
    comp = policy_execution._composition(execution)
    assert comp is not None
    template = _adapter_template(pool_sys)
    root = jax.random.PRNGKey(41) if legacy_keys else jax.random.key(41)
    keys = jax.random.split(root, size)
    memory = _initial_memory(execution, pool_sys.variables, template, inputs, keys)
    # Give member 0 (inside group) 14 games (multi-tile overflow), leave
    # several members idle, and include out-of-range choices -1 and 99.
    choices = np.full(size, 0, dtype=np.int32)
    choices[14:26] = np.arange(1, 13, dtype=np.int32) % 12
    choices[26:38] = 12 + (np.arange(12, dtype=np.int32) % 6)
    choices[38:44] = 20
    choices[44] = -1
    choices[45] = 99
    choices[46] = 19
    memory = memory._replace(choice=jnp.asarray(choices, jnp.int32))

    def run(min_members: int, keep: bool) -> SystemOutput:
        monkeypatch.setattr(policy_execution, "_TEAM_POOL_MIN_MEMBERS", min_members)

        def invoke(mem: Tree, inp: SystemInput, key: Array) -> SystemOutput:
            return comp.run(
                pool_sys.variables,
                mem,
                inp,
                key,
                keep_learning_outputs=keep,
                owns_whole_team=False,
            )

        return cast(SystemOutput, jax.jit(invoke)(memory, inputs, keys))

    for keep in (False, True):
        full = run(len(members) + 1, keep)
        grouped = run(len(members), keep)
        for full_head, grp_head in zip(full.actions, grouped.actions, strict=True):
            np.testing.assert_array_equal(np.asarray(grp_head), np.asarray(full_head))
        np.testing.assert_array_equal(
            np.asarray(grouped.policy_ids), np.asarray(full.policy_ids)
        )
        for full_leaf, grp_leaf in zip(
            jax.tree.leaves(full.next_memory),
            jax.tree.leaves(grouped.next_memory),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(grp_leaf), np.asarray(full_leaf))
        if not keep:
            assert grouped.learning_outputs == full.learning_outputs == ()
            continue
        for idx, (full_out, grp_out) in enumerate(
            zip(full.learning_outputs, grouped.learning_outputs, strict=True)
        ):
            played = np.asarray(valid & (memory.choice == idx))
            for full_leaf, grp_leaf in zip(
                jax.tree.leaves(full_out), jax.tree.leaves(grp_out), strict=True
            ):
                if idx < 20:
                    np.testing.assert_array_equal(
                        np.asarray(grp_leaf)[played], np.asarray(full_leaf)[played]
                    )
                    assert not np.any(np.asarray(grp_leaf)[~played])
                else:
                    np.testing.assert_array_equal(
                        np.asarray(grp_leaf), np.asarray(full_leaf)
                    )


@pytest.mark.parametrize("scenario", ("all-one-member", "zero-valid"))
def test_homogeneous_group_extreme_game_distributions(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    monkeypatch.setattr(policy_execution, "_POOL_GROUP_WAVE_WIDTH", 4)
    size = 32
    inputs = _inputs(size)
    if scenario == "zero-valid":
        inputs = inputs._replace(valid=jnp.zeros(size, jnp.bool_))
    lane = _lane_member()
    members = [replace(lane, variables=jnp.int32(i)) for i in range(6)]
    pool_sys = marl_bgs.pool({member: 1.0 for member in members})
    execution = _execution(pool_sys)
    comp = policy_execution._composition(execution)
    assert comp is not None
    template = _adapter_template(pool_sys)
    keys = jax.random.split(jax.random.key(53), size)
    memory = _initial_memory(execution, pool_sys.variables, template, inputs, keys)
    memory = memory._replace(choice=jnp.full(size, 3, jnp.int32))

    def run(min_members: int) -> SystemOutput:
        monkeypatch.setattr(policy_execution, "_TEAM_POOL_MIN_MEMBERS", min_members)

        def invoke(mem: Tree, inp: SystemInput, key: Array) -> SystemOutput:
            return comp.run(
                pool_sys.variables,
                mem,
                inp,
                key,
                keep_learning_outputs=False,
                owns_whole_team=False,
            )

        return cast(SystemOutput, jax.jit(invoke)(memory, inputs, keys))

    full = run(len(members) + 1)
    grouped = run(len(members))
    for full_head, grp_head in zip(full.actions, grouped.actions, strict=True):
        np.testing.assert_array_equal(np.asarray(grp_head), np.asarray(full_head))
    np.testing.assert_array_equal(
        np.asarray(grouped.policy_ids), np.asarray(full.policy_ids)
    )
    for full_leaf, grp_leaf in zip(
        jax.tree.leaves(full.next_memory),
        jax.tree.leaves(grouped.next_memory),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(grp_leaf), np.asarray(full_leaf))


def test_homogeneous_group_non_game_axis_learning_outputs_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def scalar_learning(
        variables: Array, memory: Array, inputs: SystemInput, keys: Array
    ) -> SystemOutput:
        del keys
        move = jnp.broadcast_to(variables, inputs.active_mask.shape).astype(jnp.int32)
        zero = jnp.zeros_like(move)
        return SystemOutput(
            ActorAction(move, zero, zero),
            memory + 1,
            learning_outputs=jnp.asarray(1.0, jnp.float32),
        )

    def init_mem(variables: Array, inputs: SystemInput, keys: Array) -> Array:
        del variables, keys
        return jnp.zeros(inputs.active_mask.shape, jnp.int32)

    apply_fn = _declare_lane_independent(scalar_learning)
    members = [
        System(f"Scalar{i}", apply_fn, jnp.int32(i), init=init_mem) for i in range(4)
    ]
    pool_sys = marl_bgs.pool({member: 1.0 for member in members})
    execution = _execution(pool_sys)
    comp = policy_execution._composition(execution)
    assert comp is not None
    size = 16
    inputs = _inputs(size)
    keys = jax.random.split(jax.random.key(61), size)
    memory = _initial_memory(
        execution, pool_sys.variables, _adapter_template(pool_sys), inputs, keys
    )
    memory = memory._replace(choice=jnp.arange(size, dtype=jnp.int32) % 4)
    monkeypatch.setattr(policy_execution, "_TEAM_POOL_MIN_MEMBERS", 2)

    def invoke(mem: Tree, inp: SystemInput, key: Array) -> SystemOutput:
        return comp.run(
            pool_sys.variables,
            mem,
            inp,
            key,
            keep_learning_outputs=True,
            owns_whole_team=False,
        )

    out = cast(SystemOutput, jax.jit(invoke)(memory, inputs, keys))
    assert len(out.learning_outputs) == 4
    for leaf in out.learning_outputs:
        assert np.asarray(leaf).shape == ()
