"""Check backend-free configuration, old aliases and unchanged saved defaults.

Fresh processes keep these checks independent of pytest's numerical fixtures.
The public export list must include every registered lazy helper without
importing those helpers or their optional dependencies.
The JSON fixture was captured before the configuration extraction, for the
six methods that existed then; HAPPO's defaults are recurrent MAPPO's with
its own method name and one actor per class, a custom HAPPO ppo that
shares one actor is refused, and so is class sharing when a curriculum's
system roster repeats a class, which one actor per slot accepts. TarMAC's
defaults are recurrent MAPPO's with its own method name, saved without a
messages key; "mean" is saved and read back, TarMAC refuses grouped actors and
every other method refuses a messages choice. Numerical module aliases are
checked separately, since those modules require training. The default
recovery-save interval later rose from 25 to 400 PPO updates and from 1600 to
16000 optimizer steps for QMIX and PQN-VDN; the fixture keeps the old values.
TrainConfig.task defaults to "tdm" and is left out of the saved config when it
is "tdm", so saved bytes stay unchanged; a saved config without it reads back
as "tdm"; a name that make() does not accept is refused with the accepted
names, and "koth" is told King of the Hills is not released. The Red Zone
depth defaults to the task's: a default config saves 5.0, and a "ctf" config
resolves to 0.0, saves its task and depth and reads back equal, while a "ctf"
depth of 5.0 or the score-threshold curriculum is refused. Learner slot
shares are saved as slots-and-weight rows with sorted subsets and read back
equal; one subset is fixed slots, and bad rows, slots and shares are refused. The 42
settings of version 1.1.0 keep their order, with newer settings after them.
"""

import json
import os
import subprocess
import sys
from dataclasses import fields
from fractions import Fraction
from pathlib import Path

import pytest

from marl_battlegrounds.baselines.config import PPOConfig, PQNConfig, QMIXConfig
from marl_battlegrounds.baselines.methods import TRAINING_METHODS
from marl_battlegrounds.training.config import (
    TrainConfig,
    config_from_dict,
    config_to_dict,
)


def test_every_method_and_full_host_validation_without_numerical_imports() -> None:
    script = """
import sys
from importlib.abc import MetaPathFinder
class NoNumericalImports(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = {'jax', 'jaxlib', 'flax', 'optax', 'flashbax', 'numpy'}
        if fullname.split('.')[0] in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoNumericalImports())
from marl_battlegrounds import training
assert len(training.__all__) == len(set(training.__all__))
assert set(training.__all__) == set(training._OWNERS)
from marl_battlegrounds.training import TrainConfig
from marl_battlegrounds.training.config import config_from_dict, config_to_dict
from marl_battlegrounds.baselines.methods import TRAINING_METHODS
from marl_battlegrounds.baselines import config
from marl_battlegrounds.training.study import _config
from marl_battlegrounds.training.search import declaration
from marl_battlegrounds._task_settings import canonical_tournament_rosters
roster = ("mage", "warrior", "hunter", "rogue", "priest")
assert canonical_tournament_rosters() == (roster, roster)
from pathlib import Path
for method in TRAINING_METHODS:
    c = TrainConfig(method=method, curriculum=[{'share': 1, 'maps': [0, 1],
        'rosters': {'system': ['priest', 'mage'], 'opponent': ['hunter', 'hunter']}}],
        opponents={'self': .6, 'past': .2, 'tdm-alpha': .2},
        partners=['tdm-beta'],
        validation_opponents=('tdm-gamma', '/tmp/actor', 'custom:factory'),
        pinned_opponent=None, history_capture_env_steps=(9600, 19200))
    assert config_from_dict(config_to_dict(c)) == c
    _config({'method': method, 'total_env_steps': 10000000,
             'validation_opponents': ['tdm-alpha', './actor']}, Path('/tmp'), 42)
assert declaration()
for change in ({'num_envs': 3}, {'method': 'unknown'},
               {'ppo': config.PPOConfig(gamma=True)},
               {'validation_opponents': ('relative-actor',)},
               {'opponents': {'self': -1}},
               {'curriculum': [{'share': 1, 'maps': [0],
                 'rosters': {'system': ['unknown'], 'opponent': ['mage']}}]},
               {'shaping_mode': 'unknown'}):
    try:
        TrainConfig(**change)
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError(change)
assert not {'jax', 'flax', 'optax', 'flashbax', 'numpy'} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        text=True,
        capture_output=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )
    assert result.returncode == 0, result.stderr


HISTORICAL_METHODS = ("mappo", "ippo", "ff_mappo", "ff_ippo", "qmix", "pqn_vdn")


@pytest.mark.parametrize("method", HISTORICAL_METHODS)
def test_all_configuration_defaults_match_before_extraction(method: str) -> None:
    fixture = Path(__file__).parents[1] / "fixtures" / "training_config_defaults.json"
    expected = json.loads(fixture.read_text())[method]
    actual = config_to_dict(config_from_dict({"method": method}))
    # Preserve the original fixture; a later opt-in and the later save interval
    # leave every other field intact.
    expected = {
        **expected,
        "retain_all_actors": False,
        "checkpoint_interval_updates": 16000 if method in ("qmix", "pqn_vdn") else 400,
    }
    assert actual == expected
    assert config_to_dict(config_from_dict(actual)) == expected


def test_happo_defaults_are_mappo_with_one_actor_per_class() -> None:
    assert set(TRAINING_METHODS) == {*HISTORICAL_METHODS, "happo", "tarmac", "pqn_iql"}
    mappo = config_to_dict(config_from_dict({"method": "mappo"}))
    happo = config_to_dict(config_from_dict({"method": "happo"}))
    assert happo == {
        **mappo,
        "method": "happo",
        "ppo": {**mappo["ppo"], "parameter_sharing": "class"},
    }
    assert config_from_dict(happo) == config_from_dict({"method": "happo"})
    custom = TrainConfig(method="happo", ppo=PPOConfig(parameter_sharing="none"))
    assert custom.ppo.parameter_sharing == "none"
    with pytest.raises(ValueError, match="one actor group at a time"):
        TrainConfig(method="happo", ppo=PPOConfig(actor_lr=0.0001))
    stage = {
        "share": 1.0,
        "maps": [0],
        "rosters": {"system": ["mage", "mage"], "opponent": ["warrior"]},
    }
    with pytest.raises(ValueError, match="repeats a class"):
        TrainConfig(method="happo", curriculum=[stage])
    TrainConfig(method="happo", curriculum=[stage], ppo=custom.ppo)


def test_tarmac_defaults_are_mappo_and_messages_belong_to_tarmac() -> None:
    mappo = config_to_dict(config_from_dict({"method": "mappo"}))
    tarmac = config_to_dict(config_from_dict({"method": "tarmac"}))
    assert tarmac == {**mappo, "method": "tarmac"}
    assert "messages" not in tarmac["ppo"]
    mean = config_to_dict(TrainConfig(method="tarmac", ppo=PPOConfig(messages="mean")))
    assert mean["ppo"]["messages"] == "mean"
    assert config_from_dict(mean).ppo.messages == "mean"
    with pytest.raises(ValueError, match="parameter_sharing 'all'"):
        TrainConfig(method="tarmac", ppo=PPOConfig(parameter_sharing="class"))
    for method in ("mappo", "happo"):
        with pytest.raises(ValueError, match="Only TarMAC has a messages setting"):
            TrainConfig(
                method=method,
                ppo=PPOConfig(messages="blocked", parameter_sharing="class"),
            )
    with pytest.raises(ValueError, match="messages must be"):
        PPOConfig(messages="none")


def test_old_imports_are_the_same_objects() -> None:
    from marl_battlegrounds import _task_settings, tasks
    from marl_battlegrounds.baselines import config, ppo, pqn, qmix
    from marl_battlegrounds.training import TrainConfig as PublicConfig
    from marl_battlegrounds.training import runner

    assert (
        tasks.canonical_tournament_rosters
        is _task_settings.canonical_tournament_rosters
    )

    assert PublicConfig is runner.TrainConfig is TrainConfig
    assert runner.config_from_dict is config_from_dict
    assert runner.config_to_dict is config_to_dict
    for module, name in ((ppo, "PPO"), (qmix, "QMIX"), (pqn, "PQN")):
        assert getattr(module, name + "Config") is getattr(config, name + "Config")
        assert getattr(module, "DEFAULT_" + name + "_CONFIG") is getattr(
            config, "DEFAULT_" + name + "_CONFIG"
        )
        assert getattr(module, "validate_" + name.lower() + "_batch_size") is getattr(
            config, "validate_" + name.lower() + "_batch_size"
        )
    assert pqn.pqn_planned_learning_blocks is config.pqn_planned_learning_blocks


def test_learner_scalar_validation_keeps_its_existing_differences() -> None:
    assert PPOConfig(actor_lr=True).actor_lr is True
    for constructor in (QMIXConfig, PQNConfig):
        with pytest.raises(ValueError, match="q_lr"):
            constructor(q_lr=True)


@pytest.mark.parametrize("coefficient", [Fraction(1, 100), 2**64])
def test_config_preserves_legacy_scalar_rejection(coefficient: object) -> None:
    from typing import cast

    from marl_battlegrounds.training.shaping import validate_shaping

    with pytest.raises(TypeError, match="real scalar"):
        validate_shaping(discount=0.99, coefficient=cast(float, coefficient))
    with pytest.raises(TypeError, match="real scalar"):
        TrainConfig(shaping_coefficient=cast(float, coefficient))


@pytest.mark.parametrize("coefficient", [0, 1.0, 2**63 - 1, 2**63, 2**64 - 1])
def test_config_preserves_legacy_scalar_integer_boundary(coefficient: float) -> None:
    from marl_battlegrounds.training.shaping import validate_shaping

    validate_shaping(discount=0.99, coefficient=coefficient)
    config = TrainConfig(shaping_coefficient=coefficient)
    assert config_to_dict(config)["shaping_coefficient"] == coefficient


def test_learner_slot_shares_save_as_rows_and_read_back_equal() -> None:
    config = TrainConfig(learner_slots={(1, 0): 1, (2,): 3.0})
    assert config.learner_slots == {(0, 1): 1.0, (2,): 3.0}
    saved = config_to_dict(config)
    assert saved["learner_slots"] == [
        {"slots": [0, 1], "weight": 1.0},
        {"slots": [2], "weight": 3.0},
    ]
    assert config_from_dict(json.loads(json.dumps(saved))) == config
    assert TrainConfig(learner_slots={(2, 0): 5.0}).learner_slots == (0, 2)
    assert config_to_dict(TrainConfig(learner_slots=(2, 0)))["learner_slots"] == [2, 0]
    for bad, message in (
        ({(0, 1): 1.0, (1, 0): 1.0}, "distinct"),
        ({(0,): 1.0, (1, 2): 0.0}, "positive"),
        ({(0,): float("nan"), (1,): 1.0}, "finite"),
        ({(0,): True, (1,): 1.0}, "real numbers"),
        ({(5,): 1.0, (1,): 1.0}, "0 through 4"),
        ([{"slots": [0]}], "slots and weight"),
    ):
        with pytest.raises(ValueError, match=message):
            TrainConfig(learner_slots=bad)  # pyright: ignore[reportArgumentType]


def test_task_defaults_to_tdm_and_is_left_out_of_the_saved_config() -> None:
    saved = config_to_dict(TrainConfig(task="tdm"))
    assert "task" not in saved
    assert config_from_dict(saved).task == "tdm"
    with pytest.raises(
        ValueError,
        match=r"^King of the Hills is not released yet\. It arrives in March 2027",
    ):
        TrainConfig(task="koth")  # pyright: ignore[reportArgumentType]
    assert (
        TrainConfig().red_zone_depth
        == config_to_dict(TrainConfig())["red_zone_depth"]
        == 5.0
    )
    flags = TrainConfig(task="ctf")
    assert flags.red_zone_depth == 0.0
    assert {"task": "ctf", "red_zone_depth": 0.0}.items() <= config_to_dict(
        flags
    ).items()
    assert config_from_dict(config_to_dict(flags)) == flags
    with pytest.raises(ValueError, match="has no Red Zone"):
        TrainConfig(task="ctf", red_zone_depth=5.0)
    with pytest.raises(
        ValueError, match="score_threshold_curriculum is Team Deathmatch"
    ):
        TrainConfig(task="ctf", score_threshold_curriculum=True)


def test_settings_of_version_1_0_4_keep_their_places() -> None:
    names = [item.name for item in fields(TrainConfig)]
    assert names[:42] == [
        "seed",
        "method",
        "num_envs",
        "total_env_steps",
        "curriculum",
        "score_threshold_curriculum",
        "red_zone_depth",
        "shaping",
        "reward",
        "shaping_coefficient",
        "shaping_mode",
        "opponents",
        "learner_slots",
        "partners",
        "validation_partners",
        "validation_partner_labels",
        "keep_past",
        "past_capture_interval",
        "history_capture_env_steps",
        "pinned_opponent_share",
        "pinned_opponent",
        "initial_actor",
        "ppo",
        "qmix",
        "pqn",
        "metrics",
        "recording",
        "retain_all_actors",
        "validation_panel",
        "validation_opponents",
        "slot_diagnostic_actor",
        "validation_fractions",
        "routine_seed_pairs",
        "confirmation_seed_pairs",
        "validation_maps",
        "checkpoint_interval_updates",
        "checkpoint_env_steps",
        "random_diagnostic_seed_pairs",
        "random_initialization_result",
        "slot_diagnostic",
        "purpose",
        "verbose",
    ]
    assert set(names[42:]) == {
        "task",
        "validate_training_partners",
        "validation_num_envs",
        "validation_chunk_size",
    }
