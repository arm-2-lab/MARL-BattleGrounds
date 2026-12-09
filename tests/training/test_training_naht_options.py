"""Training options for teammate studies: greedy PPO actors and partner validation.

A PPO run with greedy_eval saves actors that keep the greedy choice through
export and load: the actor description says so, the inference digest binds it,
the actor and the learner both load as the deterministic greedy hook that
validation and test play, a re-signed description with a false flag is refused,
and portable format 1, which always samples, refuses it. Non-PPO exports refuse
the flag. validate_training_partners=False
leaves the training partners out of validation, so only the declared partners
are played; it needs at least one, True keeps today's familiar rows and is left
out of saved configs.
"""

# pyright: reportPrivateUsage=false

import json
import shutil
from collections.abc import Iterator
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from tests.helpers.training_continuation_helpers import capture_runs, fixed_source

from marl_battlegrounds.baselines.ppo import PPOConfig
from marl_battlegrounds.evaluation._recording.sampling_evidence import (
    method_sampling_fact,
)
from marl_battlegrounds.portable_models import export_model
from marl_battlegrounds.training import checkpoints, runner
from marl_battlegrounds.training._checkpoint_metadata import (
    _inference_digest,
    _json_bytes,
)
from marl_battlegrounds.training.config import TrainConfig, config_to_dict

CONFIG = TrainConfig(
    method="ff_ippo",
    num_envs=4,
    total_env_steps=24,
    keep_past=0,
    learner_slots=(0, 2),
    partners={"friend": 1.0},
    validation_partners={"unfamiliar_friend": "tdm-beta"},
    validation_partner_labels={"unfamiliar_friend": "held_out"},
    validate_training_partners=False,
    ppo=PPOConfig(rollout_length=2, epochs=1, greedy_eval=True),
    checkpoint_interval_updates=1,
    metrics="none",
    verbose=False,
)


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[runner.TrainResult, Any]]:
    with pytest.MonkeyPatch.context() as patch:
        fixed_source(patch, "ff_ippo")
        starts, _ = capture_runs(patch)
        run = runner.train(
            CONFIG,
            partners={"friend": "random"},
            output_dir=tmp_path_factory.mktemp("naht") / "run",
        )
        yield run, starts[run.run_dir][0]


def test_validation_without_training_partners_plays_only_declared_partners(
    trained: tuple[runner.TrainResult, Any],
) -> None:
    run, collection = trained
    saved = checkpoints.read_checkpoint_details(run.final_checkpoint)
    played = saved["metadata"]["validation_deployment"]["partners"]
    assert [(row["name"], row["label"]) for row in played] == [
        ("unfamiliar_friend", "held_out")
    ]
    assert saved["metadata"]["config"]["validate_training_partners"] is False
    assert "validate_training_partners" not in config_to_dict(
        replace(CONFIG, validate_training_partners=True)
    )
    options, _, _ = runner._validation_setup(
        replace(CONFIG, validate_training_partners=True), collection, None
    )
    assert options["partner_labels"] == {
        "friend": "familiar",
        "unfamiliar_friend": "held_out",
    }
    with pytest.raises(ValueError, match="needs validation_partners"):
        runner._validation_setup(
            replace(CONFIG, validation_partners=None, validation_partner_labels=None),
            collection,
            None,
        )
    with pytest.raises(TypeError, match="validate_training_partners must be bool"):
        TrainConfig(validate_training_partners=1)  # pyright: ignore[reportArgumentType]


def test_greedy_ppo_actor_keeps_its_choice_through_export_and_load(
    trained: tuple[runner.TrainResult, Any], tmp_path: Path
) -> None:
    run, _ = trained
    actor = checkpoints.read_checkpoint_details(run.final_actor)
    assert actor["greedy"] is True
    sampled = {key: value for key, value in actor.items() if key != "greedy"}
    assert _inference_digest(actor) != _inference_digest(sampled)
    for path in (run.final_actor, run.final_checkpoint):
        fact = method_sampling_fact(checkpoints.load_system(path))
        assert fact["determinism"] == "deterministic"
        assert fact["basis"] == "Exact installed greedy PPO actor hook"
    planted = tmp_path / "planted"
    shutil.copytree(run.final_actor, planted)
    description = planted / "actor_details.json"
    description.chmod(0o644)
    details = json.loads(description.read_text())
    details = {key: value for key, value in details.items() if key != "checkpoint_id"}
    details["greedy"] = False
    details["checkpoint_id"] = sha256(_json_bytes(details)).hexdigest()
    description.write_text(json.dumps(details))
    with pytest.raises(ValueError, match="greedy choice"):
        checkpoints.read_checkpoint_details(planted)
    with pytest.raises(ValueError, match="plays its most likely action"):
        export_model(run.final_actor, tmp_path / "actor.mbgm")
    with pytest.raises(ValueError, match="True only for PPO methods"):
        checkpoints.export_system(
            {},
            tmp_path / "qmix",
            metadata={},
            spawn_frame="world",
            method="qmix",
            greedy=True,
        )
