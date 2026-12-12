"""Check moved runs and relocated parent/child trees read, resume, and analyze.

Contracts checked:
- A moved single run reads identical selection evidence (up to folder name) and
  continues cleanly into a child whose declaration tracks the moved panel.
- A parent run with ``keep_past=2``, ``retain_all_actors=True`` and routine
  validation extended into a sibling child and paused mid-child can have its
  entire enclosing folder moved to a new path (deleting the original), after
  which ``train(resume_from=...)``, confirmation selection across inherited and
  child checkpoints, ``load_run``, ``read_run_evidence``, and ``analyze`` all
  succeed with full SHA-256 verification of relocated parent files and retained
  past copies.
- Symlinked relocation targets are refused, and tampering with or deleting the
  relocated parent still fails closed with ValueError or OSError.
"""

import json
import shutil
from pathlib import Path

import pytest

from marl_battlegrounds.baselines.ppo import PPOConfig
from marl_battlegrounds.training import (
    analyze,
    extend_training,
    load_run,
    runner,
    train,
)
from marl_battlegrounds.training._checkpoint_metadata import (
    rebase_lineage_path,
    relocated_lineage_path,
    same_place_inside,
)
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


def test_relocated_enclosing_parent_child_tree_resumes_loads_and_analyzes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = tmp_path / "study"
    study.mkdir()
    parent_cfg = TrainConfig(
        method="ff_ippo",
        num_envs=4,
        total_env_steps=16,
        keep_past=2,
        retain_all_actors=True,
        history_capture_env_steps=(8,),
        seed=819,
        ppo=PPOConfig(rollout_length=2, epochs=1),
        checkpoint_interval_updates=1,
        validation_opponents=("tdm-alpha",),
        validation_maps=(42,),
        validation_fractions=(0.5, 1.0),
        routine_seed_pairs=1,
        confirmation_seed_pairs=1,
        random_diagnostic_seed_pairs=None,
        metrics="none",
        verbose=False,
    )
    parent = train(parent_cfg, output_dir=study / "parent")
    parent_ptr = json.loads((parent.run_dir / "latest_checkpoint.json").read_text())
    parent_ckpt = parent.run_dir / parent_ptr["relative_path"]

    # Pause child cleanly right after its first post-update checkpoint save.
    original_save = runner._Run.save  # pyright: ignore[reportPrivateUsage]
    paused = False

    class _PauseAfterFirstSaveError(RuntimeError):
        pass

    def _interrupting_save(
        self: runner._Run,  # pyright: ignore[reportPrivateUsage]
        *args: object,
        **kwargs: object,
    ) -> Path:
        nonlocal paused
        result = original_save(self, *args, **kwargs)
        if not paused and self.host["env_steps"] > parent.completed_env_steps:
            paused = True
            raise _PauseAfterFirstSaveError("simulated pause")
        return result

    monkeypatch.setattr(runner._Run, "save", _interrupting_save)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(_PauseAfterFirstSaveError):
        extend_training(
            parent_ckpt,
            additional_env_steps=16,
            output_dir=study / "child",
        )
    monkeypatch.setattr(runner._Run, "save", original_save)  # pyright: ignore[reportPrivateUsage]

    # Move the entire enclosing folder and delete the original path.
    relocated = tmp_path / "relocated"
    shutil.move(str(study), str(relocated))
    assert not study.exists()

    moved_child = relocated / "child"
    moved_parent = relocated / "parent"
    assert any((moved_parent / "past_copies").iterdir())
    child_ptr = json.loads((moved_child / "latest_checkpoint.json").read_text())
    resumed = train(resume_from=moved_child / child_ptr["relative_path"])
    assert resumed.completed_env_steps == 32

    loaded = load_run(moved_child)
    assert loaded.completed_env_steps == 32
    assert loaded.final_actor.exists()
    assert loaded.selected_actor is not None and loaded.selected_actor.exists()

    evidence = read_run_evidence(moved_child)
    assert evidence["status"] == "complete"
    assert len(evidence["records"]) >= 2

    analyzed = analyze([moved_child], output_dir=tmp_path / "analysis_out")
    assert analyzed["complete"] is True
    assert (tmp_path / "analysis_out" / "run_summary.md").is_file()

    # Helper invariants: unresolved paths stay unchanged and symlinks are refused.
    assert relocated_lineage_path("/nonexistent/a/b", anchor=moved_child) == Path(
        "/nonexistent/a/b"
    )
    assert rebase_lineage_path(
        "/nonexistent/outside/x", study / "parent", moved_parent
    ) == Path("/nonexistent/outside/x")
    link_box = tmp_path / "symlink_box"
    link_box.mkdir()
    (link_box / "parent").symlink_to(moved_parent)
    link_anchor = link_box / "child"
    link_anchor.mkdir()
    saved_parent_file = study / "parent" / "run_details.json"
    assert (
        relocated_lineage_path(saved_parent_file, anchor=link_anchor)
        == saved_parent_file
    )

    # Tampering with a pinned relocated parent file must fail SHA-256 verification.
    details_file = moved_parent / "run_details.json"
    original_details = details_file.read_text()
    details_file.write_text(original_details + "\n")
    with pytest.raises(ValueError):
        read_run_evidence(moved_child)
    details_file.write_text(original_details)

    # Deleting the relocated parent must still fail closed with ValueError or OSError.
    shutil.rmtree(moved_parent)
    with pytest.raises((ValueError, OSError)):
        read_run_evidence(moved_child)
