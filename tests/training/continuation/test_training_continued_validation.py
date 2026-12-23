"""Check that a continued curriculum validates on the team that it trains.

Contracts: the validation team is the last stage's team for a fresh run, for a child
that adds stages and for a second child, through sizes and through named rosters; a
child that adds no stage keeps its parent's team; a run without a curriculum declares
nothing; a saved child that declared another team is refused with both ways on; and a
real child of a one-agent run, stopped and resumed, saves the two-agent team in every
checkpoint.
"""

# pyright: reportPrivateUsage=false
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tests.helpers.training_continuation_helpers import fixed_source

from marl_battlegrounds.baselines.ppo import PPOConfig
from marl_battlegrounds.tasks import canonical_tournament_rosters
from marl_battlegrounds.training import checkpoints, extend_training, runner, train
from marl_battlegrounds.training.curriculum import (
    TrainingSchedule,
    _make_continuation_schedule,
    make_training_schedule,
)
from marl_battlegrounds.training.runner import TrainConfig

FULL: list[str] = list(canonical_tournament_rosters()[0])
type Stages = Sequence[dict[str, object]]


def sized(*sizes: int) -> Stages:
    return [{"share": 1 / len(sizes), "maps": [0], "team_size": size} for size in sizes]


def parent_of(stages: Stages | bool) -> TrainingSchedule:
    return make_training_schedule(total_env_steps=80, num_envs=2, curriculum=stages)


def child_of(
    parent: TrainingSchedule, rounds: int, stages: Stages | None
) -> TrainingSchedule:
    return _make_continuation_schedule(
        parent,
        completed_rounds=rounds,
        additional_env_steps=80,
        curriculum=stages,
    )


def deployment(
    schedule: TrainingSchedule, saved: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    collection = cast(
        Any,
        SimpleNamespace(
            schedule=schedule,
            learner_slots=None,
            partner_names=(),
            partner_systems=(),
        ),
    )
    if saved is not None:
        saved = {"metadata": {"validation_deployment": saved}}
    return runner._validation_setup(TrainConfig(), collection, None, saved)[1]


def rosters(first: list[str], second: list[str]) -> dict[str, list[str]]:
    return {"system_roster": first, "opponent_roster": second}


def test_each_child_validates_the_team_of_its_last_stage() -> None:
    parent = parent_of(sized(1, 5))
    assert deployment(parent) is None
    child = child_of(parent, 40, sized(2, 4))
    assert deployment(child) == rosters(FULL[:4], FULL[:4])
    assert deployment(child_of(parent_of(sized(1)), 40, sized(1, 5))) is None


def test_a_child_without_new_stages_keeps_its_parents_team() -> None:
    parent = parent_of(sized(5, 1))
    assert deployment(parent) == rosters(FULL[:1], FULL[:1])
    assert deployment(child_of(parent, 40, None)) == rosters(FULL[:1], FULL[:1])
    assert deployment(child_of(parent_of(False), 40, None)) is None


def test_named_rosters_follow_the_child() -> None:
    twins = {"system": ["mage", "mage"], "opponent": ["priest"]}
    child = child_of(
        parent_of(sized(2)), 40, [{"share": 1, "maps": [0], "rosters": twins}]
    )
    assert deployment(child) == rosters(["mage", "mage"], ["priest"])


def test_a_child_saved_with_another_team_is_refused_with_both_ways_on() -> None:
    child = child_of(parent_of(sized(2)), 40, sized(4))
    assert deployment(child, rosters(FULL[:4], FULL[:4])) is not None
    with pytest.raises(ValueError, match=r"extend its parent again.*initial_actor"):
        deployment(child, rosters(FULL[:2], FULL[:2]))


def test_a_real_child_saves_and_resumes_its_own_team(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed_source(monkeypatch, "ff_ippo")
    parent = train(
        TrainConfig(
            method="ff_ippo",
            num_envs=4,
            total_env_steps=8,
            keep_past=0,
            curriculum=sized(1),
            ppo=PPOConfig(rollout_length=2, epochs=1),
            checkpoint_interval_updates=1,
            metrics="none",
            verbose=False,
        ),
        output_dir=tmp_path / "parent",
    )

    def saved(path: Path) -> object:
        details = checkpoints.read_checkpoint_details(path)
        return details["metadata"]["validation_deployment"]

    def stop(_update: dict[str, Any]) -> None:
        raise InterruptedError

    assert saved(parent.final_checkpoint) == rosters(FULL[:1], FULL[:1])
    with pytest.raises(RuntimeError, match="on_update failed"):
        extend_training(
            parent.final_checkpoint,
            additional_env_steps=16,
            output_dir=tmp_path / "child",
            changes={"curriculum": sized(2)},
            on_update=stop,
        )
    resumed = train(resume_from=tmp_path / "child")
    assert resumed.completed_env_steps == 24
    checked = sorted((tmp_path / "child" / "checkpoints").iterdir())
    assert len(checked) >= 2
    assert all(saved(path) == rosters(FULL[:2], FULL[:2]) for path in checked)
