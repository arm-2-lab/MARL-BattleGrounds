"""Check packaged settings and previews against the existing public config API.

The default recipe applies the tuned settings of each method's ten training runs over
the API defaults: learner settings, games, reward, the 250,675,200-step budget with
its 33 check steps, and the runs' past-copy, validation-map, seed-pair, save-interval
and actor-retention settings. The expected values below are written out independently
of the package's table. tuned_config gives the same settings in Python, both equal
each method's launch file in scripts/paper_experiments/tdm_baselines/final/ apart
from its seeds and opponents, and changes keep every other tuned value.
Cover all original fields (plus actor retention, the Q methods' reward_scale,
PQN normalization, TarMAC's messages and message_rounds, PPO's
critic_use_uncontrolled, greedy_eval, agent_model, bm_poam and hypermarl,
and validation_maps, validation_num_envs, validation_chunk_size,
task and validate_training_partners, whose defaults are left out of saved configs),
eight method groups,
complete pool replacement, ordinary Hydra overrides and rejection paths. Each method's
software_check settings file also builds a valid TrainConfig on its own, as the
every-method software check reads it without the method group. Subprocess probes
forbid numerical imports, factory calls and workers. These are software checks,
not learning experiments.
"""

import json
import os
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from marl_battlegrounds.baselines.config import PPOConfig, PQNConfig, QMIXConfig
from marl_battlegrounds.baselines.methods import (
    TRAINING_METHODS,
    TrainingMethod,
    method_settings_field,
)
from marl_battlegrounds.experiments.hydra import resolve_training_config, run_training
from marl_battlegrounds.training.config import (
    TrainConfig,
    config_from_dict,
    config_to_dict,
)
from marl_battlegrounds.training.tuned_recipes import tuned_config

ROOT = Path(__file__).resolve().parents[2]
LAUNCH_FILES = ROOT / "scripts/paper_experiments/tdm_baselines/final"
FIELDS = [
    (record.__name__, item.name)
    for record in (TrainConfig, PPOConfig, QMIXConfig, PQNConfig)
    for item in fields(record)
]


def composed(*overrides: str) -> DictConfig:
    with initialize_config_module(
        config_module="marl_battlegrounds.experiments.configs", version_base="1.3"
    ):
        return compose(config_name="train", overrides=list(overrides))


PPO_SELECTED = {
    "actor_lr": 0.0001,
    "critic_lr": 0.00025,
    "rollout_length": 32,
    "epochs": 10,
    "clip_epsilon": 0.1,
    "gamma": 0.999,
    "input_scale": 0.01,
}
CENTRAL = {**PPO_SELECTED, "agent_specific_state": True}
# Method -> (games, updates between saves, learner settings unlike the API defaults).
SELECTED: dict[str, tuple[int, int, dict[str, Any]]] = {
    "mappo": (512, 25, CENTRAL),
    "ippo": (512, 25, PPO_SELECTED),
    "ff_mappo": (512, 25, {**CENTRAL, "actor_lr": 0.0003}),
    "ff_ippo": (512, 25, PPO_SELECTED),
    "happo": (512, 25, {**CENTRAL, "parameter_sharing": "class"}),
    "tarmac": (512, 25, {**CENTRAL, "message_rounds": 2}),
    "qmix": (
        768,
        1600,
        {
            "rollout_length": 32,
            "buffer_size": 172,
            "epochs": 48,
            "q_lr": 0.0001,
            "hard_update": True,
            "update_period": 128,
            "eps_decay": 2000000,
            "input_scale": 0.01,
        },
    ),
    "pqn_vdn": (
        768,
        1600,
        # 5% of a 40M run's 407 blocks, as a share of a 250M run's 2,549.
        {
            "num_minibatches": 12,
            "eps_decay_fraction": 0.00798352295017654,
            "reward_scale": 10.0,
        },
    ),
    "pqn_iql": (
        768,
        256,
        {
            "num_minibatches": 12,
            "eps_decay_fraction": 0.00798352295017654,
            "reward_scale": 10.0,
            "normalization": "all_layer_norm",
        },
    ),
}
PER_AGENT = "marl_battlegrounds.training.reward_recipes:combat_support_reward"
TEAM = "marl_battlegrounds.training.reward_recipes:combat_support_team_reward"
REWARD = {
    "mappo": PER_AGENT,
    "ippo": PER_AGENT,
    "ff_mappo": PER_AGENT,
    "ff_ippo": PER_AGENT,
    "happo": PER_AGENT,
    "tarmac": PER_AGENT,
    "qmix": TEAM,
    "pqn_vdn": TEAM,
    "pqn_iql": PER_AGENT,
}
# Checks every 1.6% up to 16% of the budget and every 4.2% after it, plus three more
# at 24, 32 and 40%.
PROTOCOL: dict[str, Any] = {
    "seed": 20261201,
    "total_env_steps": 250675200,
    "keep_past": 12,
    "past_capture_interval": 1376256,
    "validation_maps": [42, 43, 44, 45, 46],
    "validation_fractions": [
        *(0.016, 0.032, 0.048, 0.064, 0.08, 0.096, 0.112, 0.128, 0.144, 0.16),
        *(0.202, 0.24, 0.244, 0.286, 0.32, 0.328, 0.37, 0.4, 0.412, 0.454),
        *(0.496, 0.538, 0.58, 0.622, 0.664, 0.706, 0.748, 0.79, 0.832, 0.874),
        *(0.916, 0.958, 1.0),
    ],
    "routine_seed_pairs": 4,
    "confirmation_seed_pairs": 8,
    "retain_all_actors": True,
}


@pytest.mark.parametrize("method", TRAINING_METHODS)
def test_default_recipe_is_the_ten_runs_recipe(
    method: TrainingMethod, tmp_path: Path
) -> None:
    actual = config_to_dict(
        resolve_training_config(composed(f"method={method}"), base_dir=tmp_path)
    )
    # The defaults fixture predates HAPPO, TarMAC and PQN-IQL.
    defaults: dict[str, Any] = json.loads(
        (ROOT / "tests/fixtures/training_config_defaults.json").read_text()
    )[
        "mappo"
        if method in ("happo", "tarmac")
        else ("pqn_vdn" if method == "pqn_iql" else method)
    ]
    defaults = {**defaults, "method": method}
    block = method_settings_field(method)
    games, save_every, settings = SELECTED[method]
    assert actual == {
        **defaults,
        **PROTOCOL,
        "num_envs": games,
        "checkpoint_interval_updates": save_every,
        "reward": REWARD[method],
        block: {**defaults[block], **settings},
    }
    assert config_to_dict(tuned_config(method)) == actual
    study = cast(Any, OmegaConf.load(LAUNCH_FILES / f"{method}.yaml"))
    (launch,) = cast(Any, OmegaConf.to_container(study))["cases"]
    assert launch["seeds"] == list(range(20261201, 20261211))
    launched = config_to_dict(config_from_dict({**launch["config"], "seed": 20261201}))
    assert set(launched.pop("opponents")) > {"self", "past", "tdm-alpha"}
    assert launched == {k: v for k, v in actual.items() if k != "opponents"}


def test_changes_keep_every_other_tuned_value() -> None:
    tuned = tuned_config("happo")
    assert tuned_config("happo", seed=1, num_envs=64) == replace(
        tuned, seed=1, num_envs=64
    )
    some = {"actor_lr": 0.0003}
    assert tuned_config("happo", ppo=some).ppo == replace(tuned.ppo, actor_lr=0.0003)
    assert some == {"actor_lr": 0.0003} and tuned_config("happo") == tuned
    assert tuned_config("mappo", ppo=PPOConfig()).ppo == PPOConfig()
    assert tuned_config("qmix", qmix={}) == tuned_config("qmix")
    pqn = tuned_config("pqn_iql", pqn={"epochs": 2}).pqn
    assert pqn is not None and (pqn.epochs, pqn.num_minibatches) == (2, 12)
    assert TrainConfig(method="happo") != tuned
    wrong: list[tuple[dict[str, Any], type[Exception]]] = [
        ({"sead": 1}, TypeError),
        ({"ppo": {"actor_rate": 1}}, TypeError),
        ({"ppo": {"actor_lr": -1.0}}, ValueError),
        ({"qmix": {}}, ValueError),
    ]
    for changes, error in wrong:
        with pytest.raises(error):
            tuned_config("happo", **changes)
    with pytest.raises(ValueError, match="must be mappo"):
        tuned_config(cast(Any, "sappo"))


@pytest.mark.parametrize(("record", "field"), FIELDS)
def test_every_api_field_is_available(record: str, field: str, tmp_path: Path) -> None:
    blocks = {
        "PPOConfig": ("mappo", "ppo"),
        "QMIXConfig": ("qmix", "qmix"),
        "PQNConfig": ("pqn_vdn", "pqn"),
    }
    method, block = blocks.get(record, ("mappo", None))
    if field in ("messages", "message_rounds"):
        # Only TarMAC's method group lists its message choices.
        method = "tarmac"
    cfg = composed(f"method={method}")
    resolved = resolve_training_config(cfg, base_dir=tmp_path)
    effective = config_to_dict(resolved)
    if block:
        assert field in cfg[block]
        # Saved configs leave later Q settings out at their old value, so read
        # the resolved settings record rather than the saved dictionary.
        assert cfg[block][field] == getattr(getattr(resolved, block), field)
    elif field in ("qmix", "pqn"):
        selected = composed(f"method={'qmix' if field == 'qmix' else 'pqn_vdn'}")
        assert field in selected
    elif field == "validation_maps":
        # The default recipe names all five maps; the API default, which means
        # the same maps, is left out of saved configs.
        assert config_to_dict(resolved)[field] == [42, 43, 44, 45, 46]
        api = resolve_training_config(
            composed(f"method={method}", "recipe=software_check"), base_dir=tmp_path
        )
        assert api.validation_maps is None
        assert field not in config_to_dict(api)
        chosen = resolve_training_config(
            composed("validation_maps=[46,42,43,44]"), base_dir=tmp_path
        )
        assert config_to_dict(chosen)["validation_maps"] == [42, 43, 44, 46]
    elif field in ("validation_num_envs", "validation_chunk_size"):
        # Every recipe leaves validation batch sizes at None, omitted when saved.
        assert cfg[field] is None and getattr(resolved, field) is None
        assert field not in effective
        chosen = resolve_training_config(composed(f"{field}=64"), base_dir=tmp_path)
        assert config_to_dict(chosen)[field] == 64
    elif field == "task":
        # Every recipe trains Team Deathmatch, which saved configs leave out.
        assert cfg[field] == resolved.task == "tdm"
        assert field not in effective
    elif field == "validate_training_partners":
        # Every recipe checks its training partners, which saved configs leave out.
        assert cfg[field] is True and resolved.validate_training_partners is True
        assert field not in effective
    else:
        assert field in cfg
        assert field in effective


def test_original_census_and_generated_presets_do_not_drift() -> None:
    # Original 88 fields, opt-in actor retention, QMIX and PQN reward_scale,
    # PQN normalization, the validation map choice, the task, TarMAC's
    # messages and message_rounds, the MAPPO critic's agent_specific_state,
    # the training-partner check, PPO's critic_use_uncontrolled and greedy_eval,
    # and PPO's optional agent_model, bm_poam and hypermarl settings,
    # plus validation_num_envs and validation_chunk_size.
    assert len(FIELDS) == 105
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "scripts/dev/generate_experiment_configs.py"),
            "--check",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("before", TRAINING_METHODS)
@pytest.mark.parametrize("after", TRAINING_METHODS)
def test_method_switch_keeps_only_selected_settings(
    before: str, after: str, tmp_path: Path
) -> None:
    cfg = composed(f"method={before}", f"method={after}", "recipe=software_check")
    result = resolve_training_config(cfg, base_dir=tmp_path)
    assert result.method == after
    assert set(cfg) & {"ppo", "qmix", "pqn"} == {method_settings_field(after)}
    assert result.total_env_steps == 20480
    assert result.num_envs == 32
    assert result.retain_all_actors is True


@pytest.mark.parametrize("method", TRAINING_METHODS)
def test_software_check_settings_are_valid_without_the_method_group(
    method: str,
) -> None:
    path = ROOT / "src/marl_battlegrounds/experiments/configs/recipe_settings"
    settings = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(path / f"software_check_{method}.yaml")),
    )
    del settings["seed"]
    assert config_from_dict({**settings, "method": method}).method == method


@pytest.mark.parametrize("method", TRAINING_METHODS)
def test_explicit_wrong_method_block_is_rejected(method: str, tmp_path: Path) -> None:
    wrong = "qmix" if method_settings_field(method) == "ppo" else "ppo"
    with pytest.raises(ValueError, match=f"takes no {wrong}"):
        resolve_training_config(
            composed(f"method={method}", f"+{wrong}={{}}"), base_dir=tmp_path
        )


def test_pool_and_curriculum_groups_are_complete_declarations(tmp_path: Path) -> None:
    cfg = composed("pool=scripted", "curriculum_preset=staged", "resources=cpu")
    result = resolve_training_config(cfg, base_dir=tmp_path)
    assert result.opponents == {
        "self": 0.6,
        "past": 0.2,
        "tdm-alpha-v2": 0.05,
        "tdm-beta-v2": 0.05,
        "tdm-gamma-v2": 0.05,
        "tdm-delta": 0.05,
    }
    assert result.curriculum is True
    reset = composed(
        "pool=scripted",
        "pool=none",
        "curriculum_preset=staged",
        "curriculum_preset=none",
        "resources=cpu",
        "resources=inherit",
    )
    clean = resolve_training_config(reset, base_dir=tmp_path)
    assert clean.opponents is None
    assert clean.curriculum is False
    assert reset.resources is None
    with pytest.raises(ValueError, match="either a named pool or inline"):
        resolve_training_config(
            composed("pool=scripted", "opponents={self:1}"), base_dir=tmp_path
        )


def test_nested_settings_interpolation_lists_and_quoted_paths(tmp_path: Path) -> None:
    cfg = composed(
        'validation_panel="inputs/frozen panel.json"',
        "seed=7",
        "ppo.actor_lr=0.0003",
        "ppo.critic_lr=${ppo.actor_lr}",
        "opponents=[self,past,tdm-alpha]",
        "curriculum=[{share:1.0,maps:[0,1],team_size:5}]",
    )
    result = resolve_training_config(cfg, base_dir=tmp_path)
    assert result.validation_panel == str(tmp_path / "inputs/frozen panel.json")
    assert result.ppo.actor_lr == result.ppo.critic_lr == 0.0003
    assert result.opponents == ("self", "past", "tdm-alpha")
    assert result.curriculum is not False
    null = resolve_training_config(composed("validation_panel=null"), base_dir=tmp_path)
    assert null.validation_panel is None


@pytest.mark.parametrize(
    "setting",
    [
        "num_envs=true",
        "+typo=1",
        "ppo.actor_lr=.nan",
        "ppo.gamma=.inf",
        "seed=???",
        "ppo.actor_lr=${missing}",
    ],
)
def test_invalid_settings_fail_before_any_output(setting: str, tmp_path: Path) -> None:
    with pytest.raises((ValueError, TypeError, KeyError, OmegaConfBaseException)):
        run_training(
            composed("preview=true", setting),
            base_dir=tmp_path,
            launch_dir=tmp_path / "launch",
        )
    assert not list(tmp_path.iterdir())


def test_non_string_keys_and_object_values_are_not_coerced(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="string mapping keys"):
        resolve_training_config(cast(Any, {1: "bad"}), base_dir=tmp_path)
    with pytest.raises((TypeError, ValueError)):
        resolve_training_config({"seed": object()}, base_dir=tmp_path)


def test_preview_has_effective_settings_and_exact_paths(tmp_path: Path) -> None:
    cfg = composed(
        "preview=true",
        "method=qmix",
        "recipe=software_check",
        'output_dir="my run"',
        "resources=cpu",
    )
    report = run_training(cfg, base_dir=tmp_path, launch_dir=tmp_path / "launch")
    assert isinstance(report, dict)
    assert report["case_count"] == 1
    assert report["config"]["qmix"]["rollout_length"] == 4
    assert report["total_env_steps"] == 20480
    assert report["output_dir"] == str(tmp_path / "my run")
    assert report["launch_dir"] == str(tmp_path / "launch")
    assert report["resources"] == {"devices": [{"device": "cpu", "max_workers": 1}]}
    assert report["pending_checks"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "arguments",
    [
        ["--help"],
        ["--cfg", "job", "--resolve", "method=qmix"],
        ["preview=true", "method=pqn_vdn", "recipe=software_check"],
    ],
)
def test_public_entry_is_backend_free_and_starts_no_workers(
    tmp_path: Path, arguments: list[str]
) -> None:
    program = r"""import sys, runpy, subprocess
from importlib.abc import MetaPathFinder
class BlockNumerical(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = {'jax', 'jaxlib', 'numpy', 'flax', 'optax', 'flashbax'}
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Numerical import: ' + fullname)
sys.meta_path.insert(0, BlockNumerical())
popen = subprocess.Popen
def forbidden(*args, **kwargs):
    command = args[0] if args else kwargs.get('args')
    if (isinstance(command, (list, tuple)) and len(command) >= 4
            and command[0] == 'git' and command[1] == '-C'
            and command[3] in {'check-ignore', 'ls-files'}):
        return popen(*args, **kwargs)
    raise AssertionError(f'A worker or factory started: {command!r}')
subprocess.Popen = forbidden
sys.argv = ['train', *sys.argv[1:]]
runpy.run_module('marl_battlegrounds.experiments.train', run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", program, *arguments],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if arguments[0] == "preview=true":
        report = json.loads(result.stdout)
        assert not Path(report["output_dir"]).exists()
        assert Path(report["launch_dir"], ".hydra/config.yaml").is_file()
    else:
        assert not list(tmp_path.iterdir())


def test_method_group_disagreement_is_rejected_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hydra.core.hydra_config import HydraConfig

    monkeypatch.setattr(HydraConfig, "initialized", staticmethod(lambda: True))
    selected = OmegaConf.create({"runtime": {"choices": {"method": "qmix"}}})
    monkeypatch.setattr(HydraConfig, "get", staticmethod(lambda: selected))
    with pytest.raises(ValueError, match="selected method group"):
        run_training(
            composed("preview=true"), base_dir=tmp_path, launch_dir=tmp_path / "launch"
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("invalid", [{"random": 99}, "random", True, 1])
def test_validation_opponent_container_rejection_matches_api(
    invalid: object, tmp_path: Path
) -> None:
    from marl_battlegrounds.training.config import config_from_dict

    with pytest.raises(TypeError, match="JSON array"):
        config_from_dict({"validation_opponents": invalid})
    with pytest.raises(TypeError, match="JSON array"):
        resolve_training_config({"validation_opponents": invalid}, base_dir=tmp_path)


def test_factory_reference_stays_a_reference_despite_same_named_folder(
    tmp_path: Path,
) -> None:
    (tmp_path / "custom:factory").mkdir()
    config = resolve_training_config(
        {"validation_opponents": ["custom:factory"]}, base_dir=tmp_path
    )
    assert config.validation_opponents == ("custom:factory",)


@pytest.mark.parametrize("preview", ["true", "false"])
def test_multirun_refuses_the_basic_launcher(tmp_path: Path, preview: str) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "marl_battlegrounds.experiments.train",
            "--multirun",
            "hydra/launcher=basic",
            f"preview={preview}",
            "seed=1,2",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "require the study launcher" in result.stdout + result.stderr
    assert "Launching 2 jobs" not in result.stdout + result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("method", TRAINING_METHODS)
def test_eleven_member_pool_and_exact_validator_keep_ordinary_bindings(
    method: str,
    tmp_path: Path,
) -> None:
    names = (
        *(f"saved-actor-{index}" for index in range(8)),
        "tdm-alpha",
        "tdm-beta",
        "tdm-gamma",
    )
    shares = {"self": 0.6, "past": 0.2, **dict.fromkeys(names, 0.2 / 11)}
    bindings = {name: f"models/{name}" for name in names[:8]}
    value = composed(
        f"method={method}",
        "opponents={"
        + ",".join(f"{key}:{value}" for key, value in shares.items())
        + "}",
        "+runtime.opponents={"
        + ",".join(f"{key}:{value}" for key, value in bindings.items())
        + "}",
        f"+runtime.validation_opponents=[{bindings[names[6]]}]",
        "preview=true",
    )
    result = run_training(
        value,
        base_dir=tmp_path,
        launch_dir=tmp_path / "launch",
    )
    assert isinstance(result, dict)
    assert result["config"]["opponents"] == shares
    assert list(result["config"]["opponents"]) == list(shares)
    assert result["runtime"]["validation_opponents"] == [
        str(tmp_path / bindings[names[6]])
    ]
    assert (
        result["runtime"]["opponents"][names[6]]
        == result["runtime"]["validation_opponents"][0]
    )
    assert not (tmp_path / "launch").exists()
