"""Check that nobody can play Capture the Flag or King of the Hills yet.

The rest of the suite plays both modes, because tests/conftest.py sets a private
switch; every check here takes the switch away. Contracts: each name and each ready
config of either mode is refused with the release date by make, reset, evaluate,
evaluate_episodes, training (new, saved and by command), the map lists, a new run
writer, a resumed evaluation and the BattleClient, before a file is written; only the
switch's exact value "1" opens the modes; a wrong name still lists "tdm" alone; Team
Deathmatch and neutral games, training included, work in a process that never had the
switch, and Team Deathmatch's compiled step is the same with it and without it; a
saved Capture the Flag result still loads, and its folder, even an empty one, is not
continued; both config builders and the map list refuse before they read an argument; a
mode number that is no integer stays a TypeError.
"""

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

import marl_battlegrounds as marl_bgs
from marl_battlegrounds import tasks
from marl_battlegrounds._battle_client.setup import prepare_battle_setup
from marl_battlegrounds._task_settings import check_mode_released, check_task_name
from marl_battlegrounds.evaluation.evaluate import EpisodeSpec
from marl_battlegrounds.training import (
    prepare_training_content,
    sample_training_configs,
)
from marl_battlegrounds.training.config import (
    TrainConfig,
    config_from_dict,
    config_to_dict,
)
from marl_battlegrounds.training.curriculum import make_training_schedule
from marl_battlegrounds.training.reward_recipes import ctf_objective_reward

SWITCH = "_MARL_BGS_TEST_UNRELEASED_MODES"
REFUSED = r"is not released yet\. It arrives in March 2027"
ROSTERS: dict[str, Any] = {"team_a_roster": ("mage",), "team_b_roster": ("priest",)}


@pytest.fixture(scope="module")
def configs() -> dict[int, Any]:
    return {
        1: tasks.make_standard_team_deathmatch_config(
            map_id=12, max_steps=2, **ROSTERS
        ),
        2: tasks.make_standard_king_of_the_hills_config(
            map_id=12, max_steps=2, **ROSTERS
        ),
        3: tasks.make_standard_capture_the_flag_config(
            map_id=12, max_steps=2, **ROSTERS
        ),
    }


@pytest.fixture
def locked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SWITCH)


def twice(leaf: Any) -> Any:  # noqa: ANN401
    return np.stack([np.asarray(leaf)] * 2)


def refuses(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match=REFUSED):
        call()


@pytest.mark.parametrize("name", ["ctf", "koth"])
def test_every_public_call_by_name_refuses(
    configs: dict[int, Any],
    locked: None,
    tmp_path: Path,
    name: Any,  # noqa: ANN401
) -> None:
    out = tmp_path / "run"
    games: dict[str, Any] = {"num_episodes": 2, "output_dir": out}
    names = ("bank", "root_key", "reset_generation", "eligible_maps", "team_size")
    unread: dict[str, Any] = dict.fromkeys(names)
    names = ("before", "facts", "after", "progress", "config", "discount")
    facts: dict[str, Any] = dict.fromkeys(names)
    for call in (
        lambda: check_task_name(name),
        lambda: marl_bgs.make(name, map_id=12),
        lambda: marl_bgs.evaluate("random", "random", task=name, **games),
        lambda: TrainConfig(task=name),
        lambda: config_from_dict({**config_to_dict(TrainConfig()), "task": name}),
        lambda: make_training_schedule(total_env_steps=8, num_envs=2, task=name),
        lambda: marl_bgs.RunWriter(out, phase="test", pass_id="one", task=name),
        lambda: prepare_training_content(task=name),
        lambda: sample_training_configs(task=name, **unread),
        lambda: ctf_objective_reward(**facts),
        lambda: tasks.maps_for_task(name),
        lambda: tasks.scenarios_for_task(name),
        lambda: tasks.make_standard_config(name, map_id=12, **ROSTERS),
        lambda: tasks.listed_map_id(tasks.list_tdm_maps()[0], name),
        lambda: prepare_battle_setup(task=name, map_id=12),
        lambda: prepare_battle_setup(task=name, scenario_id=1),
    ):
        refuses(call)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", [2, 3])
def test_every_public_call_with_a_ready_config_refuses(
    configs: dict[int, Any], locked: None, tmp_path: Path, mode: int
) -> None:
    config, out = configs[mode], tmp_path / "run"
    games: dict[str, Any] = {"num_episodes": 2, "output_dir": out}
    spec = EpisodeSpec(1, config, 12, seed_id=1)
    mixed = [EpisodeSpec(2, configs[1], 12, seed_id=2), spec]
    for call in (
        lambda: check_mode_released(mode),
        lambda: marl_bgs.make("tdm", env_config=config),
        lambda: marl_bgs.evaluate("random", "random", maps=[config], **games),
        lambda: marl_bgs.evaluate_episodes("random", "random", [spec], output_dir=out),
        lambda: marl_bgs.evaluate_episodes("random", "random", mixed, output_dir=out),
    ):
        refuses(call)
    env = marl_bgs.make("tdm", map_id=12, balance_spawn_locations=False)
    refuses(lambda: env.reset(jax.random.key(0), config))
    refuses(lambda: marl_bgs.make("tdm", env_config=config, num_envs=1))
    wide = config._replace(task_mode=np.asarray(mode, np.int64))
    refuses(lambda: tasks.prepare_exact_env_config(wide, num_envs=None))
    pair = jax.tree.map(twice, config)
    refuses(lambda: marl_bgs.make("tdm", env_config=pair, num_envs=2))
    refuses(lambda: tasks.prepare_exact_env_config(config, num_envs=None))
    refuses(lambda: tasks.balanced_spawn_configs(config, num_envs=2))
    assert not list(tmp_path.iterdir())


def test_the_builders_and_the_map_list_refuse(locked: None) -> None:
    refuses(lambda: tasks.make_standard_king_of_the_hills_config(map_id=12, **ROSTERS))
    refuses(lambda: tasks.make_standard_capture_the_flag_config(map_id=12, **ROSTERS))
    wrong: dict[str, Any] = {"team_a_roster": (), "team_b_roster": ("nobody",)}
    refuses(lambda: tasks.make_standard_capture_the_flag_config(map_id=99, **wrong))
    refuses(tasks.list_ctf_maps)


@pytest.mark.parametrize("value", [np.inf, np.nan, 2.0, 3.0])
def test_a_mode_that_is_no_integer_stays_a_type_error(
    configs: dict[int, Any],
    locked: None,
    value: float,
) -> None:
    config = configs[1]._replace(task_mode=np.float32(value))
    with pytest.raises(TypeError):
        tasks.prepare_exact_env_config(config, num_envs=None)


@pytest.mark.parametrize("value", ["", "0", "true", "2", " 1"])
def test_only_the_exact_switch_opens_the_modes(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    assert check_task_name("ctf") == "ctf"
    monkeypatch.setenv(SWITCH, value)
    refuses(lambda: check_task_name("ctf"))


def test_a_wrong_name_is_offered_only_what_can_be_played(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match=r"^task must be one of 'tdm', 'ctf', not 'x'"):
        check_task_name("x")
    monkeypatch.delenv(SWITCH)
    with pytest.raises(ValueError, match=r"^task must be 'tdm', not 'x'$"):
        check_task_name("x")


def test_a_saved_capture_the_flag_run_loads_but_does_not_continue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    options: dict[str, Any] = {"task": "ctf", "maps": [12], "max_steps": 1}
    played = marl_bgs.evaluate(
        "random", "random", num_episodes=2, num_envs=2, output_dir=tmp_path, **options
    )
    assert played.run_dir is not None
    monkeypatch.delenv(SWITCH)
    assert marl_bgs.load_results(played.run_dir).status == "complete"
    refuses(
        lambda: marl_bgs.evaluate(
            "random", "random", num_episodes=2, resume_from=played.run_dir
        )
    )


def test_an_empty_capture_the_flag_run_stays_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with marl_bgs.RunWriter(
        tmp_path, phase="test", pass_id="one", task="ctf"
    ) as writer:
        run = writer.run_dir
    before = (run / "run_details.json").read_bytes()
    monkeypatch.delenv(SWITCH)
    refuses(lambda: marl_bgs.RunWriter(resume_from=run, phase="test", pass_id="two"))
    assert (run / "run_details.json").read_bytes() == before


def compiled_step() -> str:
    env = marl_bgs.make("tdm", map_id=12, num_envs=2)
    _, state = env.reset(jax.random.key(0))
    actions = env.sample_actions(jax.random.key(1), state)
    lowered = jax.jit(env.step).lower(jax.random.key(2), state, actions)
    return lowered.as_text()


def test_team_deathmatchs_step_is_the_same_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = compiled_step()
    monkeypatch.delenv(SWITCH)
    assert compiled_step() == before


FRESH = """
import sys
import jax
import marl_battlegrounds as marl_bgs
from marl_battlegrounds.baselines.ppo import PPOConfig
from marl_battlegrounds.training import TrainConfig, train

env = marl_bgs.make("tdm", map_id=12, num_envs=2)
_, state = env.reset(jax.random.key(0))
env.step(jax.random.key(2), state, env.sample_actions(jax.random.key(1), state))
options = {"maps": [12], "num_episodes": 2, "max_steps": 2}
result = marl_bgs.evaluate("random", "tdm-alpha-v2", **options)
assert len(result.episodes) == 2
run = train(
    TrainConfig(
        method="ff_ippo", num_envs=4, total_env_steps=8, keep_past=0, metrics="none",
        ppo=PPOConfig(rollout_length=2, epochs=1), verbose=False,
    ),
    output_dir=sys.argv[1],
)
assert run.completed_env_steps == 8
for call in (lambda: marl_bgs.make("ctf", map_id=12), lambda: TrainConfig(task="ctf")):
    try:
        call()
    except ValueError as error:
        assert "arrives in March 2027" in str(error)
    else:
        raise SystemExit("an unreleased mode started")
"""


def test_a_process_without_the_switch_plays_and_trains_team_deathmatch(
    tmp_path: Path,
) -> None:
    clean = {key: value for key, value in os.environ.items() if key != SWITCH}
    ran = subprocess.run(
        [sys.executable, "-c", FRESH, str(tmp_path / "run")],
        capture_output=True,
        text=True,
        check=False,
        env=clean,
    )
    assert ran.returncode == 0, ran.stderr[-3000:]
    for name in ("tdm", "ctf", "koth"):
        config, out = tmp_path / f"{name}.json", tmp_path / name
        config.write_text(
            json.dumps({**config_to_dict(TrainConfig()), "num_envs": 0, "task": name})
        )
        command = ["train", "--config", str(config), "--output-dir", str(out)]
        refused = subprocess.run(
            [sys.executable, "-m", "marl_battlegrounds", *command],
            capture_output=True,
            text=True,
            check=False,
            env=clean,
            cwd=tmp_path,
        )
        assert refused.returncode == 1
        # num_envs 0 stops the "tdm" run, so the other two stop for their mode.
        assert bool(re.search(REFUSED, refused.stderr)) == (name != "tdm")
        assert not out.exists()
