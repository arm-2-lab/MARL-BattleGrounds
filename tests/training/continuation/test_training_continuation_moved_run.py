"""Check a run moved to another folder reads and continues from that folder.

A short CPU FF-IPPO run builds its own panel and is moved to a new folder, so
its old folder no longer exists, as when a researcher downloads a saved run.
Its selection evidence then reads the same as before the move, up to the folder
name, and continuing it checks its saved actors and validation passes inside
the moved folder. The child records the parent's declaration at the moved panel
with the same panel digest. A saved path still counts only when it names the
same place inside the moved folder, as an absolute path.
"""

import json
from pathlib import Path

from marl_battlegrounds.baselines.ppo import PPOConfig
from marl_battlegrounds.training import extend_training, train
from marl_battlegrounds.training._checkpoint_metadata import same_place_inside
from marl_battlegrounds.training._selection_evidence import read_run_evidence
from marl_battlegrounds.training.runner import TrainConfig


def test_a_saved_path_must_name_the_same_place_inside_its_folder() -> None:
    run = Path("/new/run")
    actor = run / "actors" / "a"
    assert same_place_inside(str(actor), actor, run)
    assert same_place_inside("/old/place/run/actors/a", actor, run)
    assert not same_place_inside("/old/place/run/actors/b", actor, run)
    assert not same_place_inside("/old/place/run/other/a", actor, run)
    assert not same_place_inside(None, actor, run)
    assert not same_place_inside("actors/a", actor, run)
    assert not same_place_inside("/old/run/actors/..", run / "actors" / "..", run)
    passed = run / "validation" / "task" / "cell" / "pass"
    assert not same_place_inside("/old/run/validation/other/cell/pass", passed, run)


def test_a_moved_run_reads_and_continues_from_its_new_folder(tmp_path: Path) -> None:
    first = train(
        TrainConfig(
            method="ff_ippo",
            num_envs=4,
            total_env_steps=8,
            keep_past=0,
            seed=812,
            ppo=PPOConfig(rollout_length=2, epochs=1),
            checkpoint_interval_updates=1,
            validation_opponents=("tdm-alpha",),
            validation_maps=(42,),
            validation_fractions=(1.0,),
            routine_seed_pairs=1,
            confirmation_seed_pairs=1,
            metrics="none",
            verbose=False,
        ),
        output_dir=tmp_path / "first",
    )
    original = first.run_dir.absolute()
    saved = json.loads((original / "run_details.json").read_text())
    before = json.dumps(read_run_evidence(original), default=str)
    moved = original.rename(tmp_path / "moved")
    panel = moved / "validation_panel" / "panel.json"

    after = json.dumps(read_run_evidence(moved), default=str)
    assert after.replace(str(original), str(moved)) == before.replace(
        str(original), str(moved)
    )
    assert json.loads(after)["panel_path"] == str(panel)
    pointer = json.loads((moved / "latest_checkpoint.json").read_text())
    child = extend_training(
        moved / pointer["relative_path"],
        additional_env_steps=4,
        output_dir=tmp_path / "child",
    )
    details = json.loads((child.run_dir / "run_details.json").read_text())
    parent = details["continuation"]["parent_validation_declaration"]
    assert parent["panel_path"] == str(panel.absolute())
    assert parent["panel_digest"] == saved["panel_digest"]
    assert details["validation_declaration"]["panel_path"] == str(panel.absolute())
