"""Check what a continued run refuses, and what a fixed teammate's choice may be.

Contracts: a child curriculum with team sizes that an opponent made of separate policies
cannot fill is refused before a game, for a pool member and for a pinned opponent, also
one outside JAX; a child that grows its teams takes a new opponent of its own team size,
then resumes and extends; a child whose saved validation team is wrong is refused by a
resume and by a second extension; candidates pass from a parent only when both validated
the same teams; QMIX, PQN-VDN and PQN-IQL learn the same from a batch whatever number a
fixed teammate chose; and the settings of a run keep their places by position and
through JSON.
"""

# pyright: reportPrivateUsage=false
import functools
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.baselines import test_baseline_parameter_sharing as sharing
from tests.baselines import test_baseline_qmix as qmix_cases
from tests.helpers.training_continuation_helpers import fixed_source
from tests.training.continuation.test_training_continued_validation import (
    FULL,
    rosters,
    sized,
)

from marl_battlegrounds.baselines import pqn
from marl_battlegrounds.baselines.ppo import PPOConfig
from marl_battlegrounds.evaluation.policy_execution import (
    Policy,
    System,
    independent_policies,
    policy,
)
from marl_battlegrounds.training import extend_training, runner, train
from marl_battlegrounds.training.config import (
    TrainConfig,
    config_from_dict,
    config_to_dict,
)
from marl_battlegrounds.training.validation import validation_conditions

SMALL: dict[str, Any] = {
    "method": "ff_ippo",
    "num_envs": 4,
    "total_env_steps": 8,
    "keep_past": 0,
    "ppo": PPOConfig(rollout_length=2, epochs=1),
    "checkpoint_interval_updates": 1,
    "metrics": "none",
    "verbose": False,
}


def solo() -> System:
    return independent_policies([policy("random")])


def host_solo() -> System:
    act = policy("random").apply
    return independent_policies([Policy("host", act, execution="host")])


def pair() -> System:
    return independent_policies([policy("random"), policy("random")])


@pytest.mark.parametrize("role", ["pool", "pinned", "host"])
def test_a_child_with_teams_its_opponent_cannot_fill_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    fixed_source(monkeypatch, "ff_ippo")
    reference = f"{__name__}:{'host_solo' if role == 'host' else 'solo'}"
    opponent: dict[str, Any] = (
        {"opponents": {"self": 0.5, reference: 0.5}}
        if role == "pool"
        else {"pinned_opponent": reference, "pinned_opponent_share": 0.5}
    )
    parent = train(
        TrainConfig(curriculum=sized(1), **SMALL, **opponent),
        output_dir=tmp_path / "parent",
    )
    with pytest.raises(ValueError, match="needs every Team B"):
        extend_training(
            parent.final_checkpoint,
            additional_env_steps=8,
            output_dir=tmp_path / "child",
            changes={"curriculum": sized(2)},
        )
    same = extend_training(
        parent.final_checkpoint,
        additional_env_steps=8,
        output_dir=tmp_path / "same",
        changes={"curriculum": sized(1)},
    )
    assert same.completed_env_steps == 16


def test_a_child_with_larger_teams_takes_an_opponent_of_its_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed_source(monkeypatch, "ff_ippo")
    parent = train(
        TrainConfig(curriculum=sized(1), **SMALL), output_dir=tmp_path / "parent"
    )
    changes = {
        "curriculum": sized(2),
        "opponents": {"self": 0.5, f"{__name__}:pair": 0.5},
    }
    child = extend_training(
        parent.final_checkpoint,
        additional_env_steps=16,
        output_dir=tmp_path / "child",
        changes=changes,
    )
    assert child.completed_env_steps == 24
    resumed = train(resume_from=tmp_path / "child")
    assert resumed.completed_env_steps == 24
    grandchild = extend_training(
        child.final_checkpoint,
        additional_env_steps=8,
        output_dir=tmp_path / "grandchild",
    )
    assert grandchild.completed_env_steps == 32


def test_a_child_saved_with_a_wrong_team_is_refused_both_ways(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed_source(monkeypatch, "ff_ippo")
    parent = train(
        TrainConfig(curriculum=sized(1), **SMALL), output_dir=tmp_path / "parent"
    )
    setup = runner._validation_setup

    def parents_team(*args: Any) -> Any:  # noqa: ANN401
        found = setup(*args)
        return (found[0], rosters(FULL[:1], FULL[:1]), *found[2:])

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_validation_setup", parents_team)
        child = extend_training(
            parent.final_checkpoint,
            additional_env_steps=8,
            output_dir=tmp_path / "child",
            changes={"curriculum": sized(2)},
        )
    with pytest.raises(ValueError, match="extend its parent again"):
        train(resume_from=tmp_path / "child")
    with pytest.raises(ValueError, match="extend its parent again"):
        extend_training(
            child.final_checkpoint,
            additional_env_steps=8,
            output_dir=tmp_path / "grandchild",
        )


def test_candidates_compare_only_under_the_same_teams() -> None:
    row = {"panel_digest": "p", "map_ids": [42]}
    small = validation_conditions(row | rosters(FULL[:2], FULL[:2]))
    assert validation_conditions(row | rosters(FULL, FULL)) == validation_conditions(
        row
    )
    assert small != validation_conditions(row | rosters(FULL[:4], FULL[:4]))
    assert small != validation_conditions(row)


@pytest.mark.parametrize("choice", [-7, 198, 2**31 - 1])
def test_qmix_ignores_what_a_fixed_teammate_chose(choice: int) -> None:
    batch = qmix_cases._batch(jax.random.key(7))
    owned = jnp.ones(batch.active.shape, bool).at[..., 4].set(False)
    batch = batch._replace(learner_active=owned)
    state = qmix_cases._state(batch)
    other = batch._replace(actions=batch.actions.at[..., 4].set(choice))
    first, second = (
        qmix_cases._update(state, item, config=qmix_cases._SMALL)
        for item in (batch, other)
    )
    jax.tree.map(np.testing.assert_array_equal, first, second)
    mine = batch._replace(actions=batch.actions.at[..., 0].set(0))
    changed = qmix_cases._update(state, mine, config=qmix_cases._SMALL)
    assert float(changed[1].loss) != float(first[1].loss)


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("choice", [-7, 198, 2**31 - 1])
def test_pqn_ignores_what_a_fixed_teammate_chose(
    independent: bool, choice: int
) -> None:
    config, state, batch = sharing._pqn_group_case("class", independent=independent)
    update: Any = jax.jit(
        functools.partial(
            pqn.update_pqn,
            pqn=config,
            planned_learning_blocks=10,
            independent=independent,
        )
    )
    other = batch._replace(actions=batch.actions.at[..., 4].set(choice))
    same = update(state, batch)
    jax.tree.map(np.testing.assert_array_equal, same, update(state, other))
    mine = batch._replace(actions=batch.actions.at[..., 0].set(1))
    changed = update(state, mine)
    assert any(
        not np.array_equal(first, second)
        for first, second in zip(
            jax.tree.leaves(same[0]), jax.tree.leaves(changed[0]), strict=True
        )
    )


def test_settings_keep_their_places() -> None:
    config = TrainConfig(42, "mappo", 64)
    assert (config.seed, config.method, config.num_envs) == (42, "mappo", 64)
    names = list(TrainConfig.__dataclass_fields__)
    assert names[-4:] == [
        "task",
        "validate_training_partners",
        "validation_num_envs",
        "validation_chunk_size",
    ]
    assert config_from_dict(json.loads(json.dumps(config_to_dict(config)))) == config
