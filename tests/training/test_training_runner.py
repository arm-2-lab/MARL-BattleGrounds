"""Check declared training settings and complete public execution/recovery.

Settings reject invalid counts and unknown fields before backend or file work.
The composed tests below exercise real CPU collection, updates and persistence;
these are engineering checks, not evidence that a short run learned a policy.
The test-only panel path also checks real validation, interruption, selection,
loading and reports while proving validation leaves training results unchanged.
On that path current_choice names the best routine actor past step 0 (by mean
point margin, then earlier steps) and its folder exists while the run is
unfinished; after the resume it equals the run's selected_actor.
Changed execution settings reject before array restoration or recording rewind.
Scaled actor exports survive pending-output recovery; a changed export scale is
rejected before recording or logs change, even when weight bytes still match.
The pinned opponent share is validated with the other settings, round-trips
through the saved config, and reaches the schedule, checkpoint and exposure
records of a real short run. A named pinned_opponent round-trips too, an older
config without the key reads as None, and a name without a positive share or
an empty or non-string name is rejected.
The spawn frame rides the same end-to-end case: a "left" run exports its frame,
a tampered export is rejected as a different identity, the resumed run reports
the frame, and the saved config round-trips with and without the nested key; a
config without the key takes the constructor default "left" for a new run, while
saved_training_config still reads it as "world".
A real run keeps the caller's garbage-collector freeze: objects frozen
before it stay frozen (reference counting may still free a few) and it
adds none; with nothing frozen before, nothing is frozen after.
All four PPO methods use the same recording recovery checks. Method settings
round-trip through JSON and keep their recurrent or feedforward batch rules.
Changing an exported model tag while preserving its actor weights is rejected
before recording or log recovery changes the saved files.
QMIX settings replace PPO settings: a QMIX config resolves qmix and a 16000-step
save interval (PPO keeps 400), saves no ppo block while PPO saves no qmix block,
round-trips through JSON, and rejects nondefault PPO settings, QMIX settings
under PPO, a budget below the replay minimum, an exploration clock that would
overflow int32 and a malformed block. A save
happens when a block's optimizer steps cross a multiple of the interval.
PQN-VDN settings replace PPO settings the same way (a pqn block, a 16000-step
interval, JSON round trip, and refusal of other methods' blocks, a budget
without a learning block and a batch its minibatches do not divide); its
extra save points must lie on its offset boundaries (8,320 transitions is
accepted, 8,192 is not, while PPO and QMIX keep their fixed-block points).
A rejected PQN-VDN block writes one learner_update_rejected event whose
finite values are kept and whose NaN and infinite values are null with a
named marker, then attempt_failed with the same reason, and stops without a
second update or any change to the host counts.
red_zone_depth defaults to 5.0 (also from an empty JSON config), round-trips at
0.0, 6.0 and 20.0 in config version 1, reads a JSON integer 6 as 6.0, and
refuses negative, -0.0, NaN, infinite, subnormal, integer and Boolean values;
a saved config without it reads as 0.0 while a new run from such a file takes
5.0. A depth wider than a map is refused before any file, even a validation
panel, is written. A panel-backed run at 6.0 records the depth in its config,
content binding, validation tasks (schema 4 for a System panel, 3 for a
historical panel) and every saved game configuration. On resume, a config
declaring another depth, and a checkpoint re-signed with the pre-Red-Zone
schemas (with or without a config), are refused before any file or array is
touched and leave no recovery marker.
Live callbacks receive saved finite rows once per block and isolate mutation.
Children forward them; failed callbacks keep the row and allow normal recovery.
A feedforward IPPO run with learner slot shares saves them as rows, declares
validation of every subset at an equal share and resumes bit for bit.
Partner-only matchmaking leaves legacy opponents alone. Matchmaking receives
copies of member records, so editing callback input cannot change saved identity.
An eleven-member software pool covers eight distinct actors and all three bots,
path relocation, recovery, continued training and wrong-input rejection before
any run file changes. Mid-run routine reports render off the training critical
path on a background worker thread, produce final report artifacts identical to
standalone analysis, propagate worker exceptions on the main thread and shut
down the worker pool cleanly. Compiled pure-JAX blocks enqueue collection and
learner update without an intervening host sync, cache opponent member records
between captures, match synchronous execution bit-for-bit and reject a planted
collection error before accepting that block, with an error naming the
lifecycle error that only the collected carry holds. It is not the scientific
pool or a learning experiment.
"""

# Failure injection inspects the private host coordinator, not a public API.
# pyright: reportPrivateUsage=false

import gc
import json
import math
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import pytest

from marl_battlegrounds.training.runner import (
    TrainConfig,
    config_from_dict,
    config_to_dict,
)


def _schema_1_copy(checkpoint: Path) -> Path:
    # Copy a learner checkpoint with the pre-Red-Zone schemas, re-signed.
    import hashlib

    from marl_battlegrounds.training import checkpoints

    details = checkpoints.read_checkpoint_details(checkpoint)
    method = details["metadata"]["config"]["method"]
    details["schemas"] = dict(checkpoints._ACTOR_INPUT_1_SCHEMAS[method])
    del details["checkpoint_id"]
    details["checkpoint_id"] = hashlib.sha256(
        checkpoints._json_bytes(details)
    ).hexdigest()
    historical = checkpoint.with_name(details["checkpoint_id"])
    shutil.copytree(checkpoint, historical)
    (historical / "checkpoint_details.json").write_text(json.dumps(details))
    return historical


@pytest.mark.parametrize(
    ("method", "recording", "input_scale", "spawn_frame"),
    [
        ("mappo", False, 1.0, "world"),
        ("mappo", True, 1.0, "world"),
        ("mappo", False, 0.01, "left"),
        ("ippo", True, 1.0, "world"),
        ("ff_mappo", True, 1.0, "world"),
        ("ff_ippo", True, 1.0, "world"),
    ],
)
def test_public_run_resume_and_final_pending_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: Literal["mappo", "ippo", "ff_mappo", "ff_ippo"],
    recording: bool,
    input_scale: float,
    spawn_frame: str,
) -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import checkpoints, runner

    # Hold source identity fixed while other focused development checks edit files.
    # Separate checkpoint tests assert source mismatch rejection before recovery.
    identity = checkpoints.runtime_identity()
    monkeypatch.setattr(checkpoints, "runtime_identity", lambda: identity)

    def forbidden_estimate(*args: object, **kwargs: object) -> None:
        pytest.fail("Quiet training must skip optional ETA work")

    monkeypatch.setattr(runner, "TrainingSpeedEstimate", forbidden_estimate)
    monkeypatch.setattr(runner._Run, "pending_seconds", forbidden_estimate)
    config = TrainConfig(
        keep_past=0,
        method=method,
        num_envs=4,
        total_env_steps=12,
        seed=710,
        ppo=PPOConfig(
            rollout_length=2, epochs=1, input_scale=input_scale, spawn_frame=spawn_frame
        ),
        checkpoint_interval_updates=1,
        metrics="none",
        recording=recording,
        verbose=False,
    )
    # Under pytest, conftest.py freezes after collection, so this real run sees a
    # caller-frozen heap and checks only that branch; the fake-gc tests in
    # test_training_gc_freeze.py guard the scope's own freeze and unfreeze.
    frozen_before = gc.get_freeze_count()
    baseline = runner.train(config, output_dir=tmp_path / "baseline")
    frozen_after = gc.get_freeze_count()  # frees can only lower the count
    assert (frozen_after > 0) == (frozen_before > 0)
    assert frozen_after <= frozen_before
    from marl_battlegrounds.training._compilation import execution_identity

    details = json.loads((baseline.run_dir / "run_details.json").read_text())
    assert details["execution"] == execution_identity()
    assert details["config"]["method"] == method
    assert baseline.completed_env_steps == 12
    assert baseline.completed_updates == 2
    saved_boundary = checkpoints.read_checkpoint_description(baseline.final_checkpoint)
    saved_host = saved_boundary["metadata"]["host_state"]
    assert len(saved_host["exposure_snapshots"]) == 2
    for kind in ("policy", "value"):
        assert (
            sum(saved_host["ppo_exposure"][f"{kind}_source"])
            == saved_host[f"used_{kind}_samples"]
        )
    from marl_battlegrounds.training.analysis import _exposure_history

    exposure_rows = _exposure_history(baseline.run_dir)
    assert {row["actual_env_steps"] for row in exposure_rows if row["accepted"]} == {
        0,
        12,
    }
    assert (baseline.run_dir / "exposure_history.csv").is_file()
    assert baseline.selected_actor is None
    assert all(path.is_file() for path in baseline.evidence_paths)
    original_report = runner._Run.report

    def interrupt_report(self: runner._Run) -> tuple[Path, ...]:
        raise KeyboardInterrupt("Declared interruption after final training")

    monkeypatch.setattr(runner._Run, "report", interrupt_report)
    destination = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        runner.train(config, output_dir=destination)
    assert "Status: failed" in (destination / "run_summary.md").read_text()
    (destination / "exposure.json").write_text('{"abandoned": true}')
    (destination / "slot_diagnostic.json").write_text('{"abandoned": true}')
    before_rows = (destination / "training_updates.jsonl").read_bytes()
    latest = json.loads((destination / "latest_checkpoint.json").read_text())
    checkpoint = destination / latest["relative_path"]
    monkeypatch.setattr(runner._Run, "report", original_report)
    saved_bytes = {
        path: path.read_bytes() for path in destination.rglob("*") if path.is_file()
    }

    def forbidden_restore(*args: object, **kwargs: object) -> None:
        pytest.fail("Changed execution must reject before numerical restore")

    with monkeypatch.context() as changed:
        changed.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=0")
        changed.setattr(checkpoints, "_restore_arrays", forbidden_restore)
        with pytest.raises(ValueError, match="execution"):
            runner.train(resume_from=checkpoint)
    assert saved_bytes == {
        path: path.read_bytes() for path in destination.rglob("*") if path.is_file()
    }
    assert not (destination / "checkpoint_recovery.json").exists()
    if (method, recording, input_scale) == ("mappo", False, 1.0):
        # Red Zone resume refusals happen before any file or array is touched.
        with monkeypatch.context() as refused:
            refused.setattr(checkpoints, "_restore_arrays", forbidden_restore)
            with pytest.raises(
                ValueError,
                match=r"declares red_zone_depth 6\.0, but the saved run uses 5\.0",
            ):
                runner.train(
                    replace(config, red_zone_depth=6.0), resume_from=checkpoint
                )
            assert saved_bytes == {
                path: path.read_bytes()
                for path in destination.rglob("*")
                if path.is_file()
            }
            historical = _schema_1_copy(checkpoint)
            forged = {
                path: path.read_bytes()
                for path in destination.rglob("*")
                if path.is_file()
            }
            for supplied in (None, config):
                with pytest.raises(ValueError, match="saved before Red Zone"):
                    runner.train(supplied, resume_from=historical)
            assert forged == {
                path: path.read_bytes()
                for path in destination.rglob("*")
                if path.is_file()
            }
            shutil.rmtree(historical)
        assert not (destination / "checkpoint_recovery.json").exists()
    if input_scale != 1.0 or method != "mappo":
        import hashlib

        saved = checkpoints.read_checkpoint_details(checkpoint)
        ancestor_path = Path(
            next(iter(saved["metadata"]["host_state"]["actors"].values()))
        )
        description = ancestor_path / "actor_details.json"
        original_description = description.read_bytes()
        saved_actor = json.loads(original_description)
        assert ("spawn_frame" in saved_actor) == (spawn_frame != "world")
        tampered = [{**saved_actor, "input_scale": 1.0}] if input_scale != 1.0 else []
        if spawn_frame != "world":
            tampered.append(
                {
                    key: value
                    for key, value in saved_actor.items()
                    if key != "spawn_frame"
                }
            )
        if method != "mappo":
            other_method = {
                "ippo": "mappo",
                "ff_mappo": "ff_ippo",
                "ff_ippo": "ff_mappo",
            }[method]
            tampered.append(
                {**saved_actor, "schemas": checkpoints.checkpoint_schemas(other_method)}
            )
        for changed_actor in tampered:
            del changed_actor["checkpoint_id"]
            changed_actor["checkpoint_id"] = hashlib.sha256(
                checkpoints._json_bytes(changed_actor)
            ).hexdigest()
            description.write_text(json.dumps(changed_actor))
            before_mismatch = {
                path: path.read_bytes()
                for path in destination.rglob("*")
                if path.is_file()
            }
            with pytest.raises(ValueError, match="actor identity"):
                runner.train(resume_from=checkpoint)
            assert before_mismatch == {
                path: path.read_bytes()
                for path in destination.rglob("*")
                if path.is_file()
            }
            assert not (destination / "checkpoint_recovery.json").exists()
        description.write_bytes(original_description)
    if recording:
        restore_cursor = runner.restore_log_cursor

        def interrupt_recovery(path: Path, cursor: dict[str, Any]) -> None:
            raise OSError("Declared failure after M8 recording recovery")

        monkeypatch.setattr(runner, "restore_log_cursor", interrupt_recovery)
        with pytest.raises(OSError, match="after M8"):
            runner.train(resume_from=checkpoint)
        marker = json.loads((destination / "checkpoint_recovery.json").read_text())
        assert (
            marker["checkpoint_id"]
            == checkpoints.read_checkpoint_description(checkpoint)["checkpoint_id"]
        )
        assert (destination / "training_updates.jsonl").read_bytes() == before_rows
        monkeypatch.setattr(runner, "restore_log_cursor", restore_cursor)
        finish_recovery = checkpoints.finish_checkpoint_recovery

        def interrupt_clear(
            restored: checkpoints.RestoredCheckpoint, run_dir: Path
        ) -> None:
            status = json.loads((run_dir / "status.json").read_text())
            assert status["status"] == "incomplete"
            assert status["phase"] == "resuming"
            raise OSError("Declared failure before clearing recovery")

        monkeypatch.setattr(checkpoints, "finish_checkpoint_recovery", interrupt_clear)
        with pytest.raises(OSError, match="before clearing"):
            runner.train(resume_from=checkpoint)
        assert (destination / "checkpoint_recovery.json").is_file()
        monkeypatch.setattr(checkpoints, "finish_checkpoint_recovery", finish_recovery)
    restored = runner.train(resume_from=checkpoint)
    assert restored.completed_env_steps == 12
    assert restored.completed_updates == 2
    assert (destination / "training_updates.jsonl").read_bytes() == before_rows
    assert (
        checkpoints.artifact_identity(restored.final_actor)["actor_digest"]
        == checkpoints.artifact_identity(baseline.final_actor)["actor_digest"]
    )
    assert (
        checkpoints.artifact_identity(restored.final_actor)["input_scale"]
        == input_scale
    )
    assert (
        checkpoints.artifact_identity(restored.final_actor)["spawn_frame"]
        == spawn_frame
    )
    assert json.loads((destination / "status.json").read_text())["status"] == "complete"
    assert not (destination / "checkpoint_recovery.json").exists()
    assert json.loads((destination / "slot_diagnostic.json").read_text()) is None
    assert "abandoned" not in json.loads((destination / "exposure.json").read_text())
    archived = list((destination / "attempts").rglob("slot_diagnostic-*.json"))
    assert any(path.read_text() == '{"abandoned": true}' for path in archived)


@pytest.mark.parametrize("system_panel", (False, True))
def test_panel_backed_public_run_resume_selection_and_validation_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    system_panel: bool,
) -> None:
    from importlib import import_module

    import jax

    from marl_battlegrounds import training
    from marl_battlegrounds.baselines.ppo import PPOConfig, initialize_ppo
    from marl_battlegrounds.evaluation._recording.recording_context import (
        capture_recording_provenance,
    )
    from marl_battlegrounds.evaluation.recording_identity import tree_digest
    from marl_battlegrounds.evaluation.results import load_results
    from marl_battlegrounds.training import checkpoints, runner, validation

    identity = checkpoints.runtime_identity()
    monkeypatch.setattr(checkpoints, "runtime_identity", lambda: identity)
    evaluator = import_module("marl_battlegrounds.evaluation.evaluate")
    provenance = capture_recording_provenance()

    def fixed_provenance(**_: object) -> dict[str, object]:
        return provenance

    monkeypatch.setattr(evaluator, "capture_recording_provenance", fixed_provenance)
    # One declared development map keeps this software journey bounded. The
    # shared validation owner still builds and plays both mirrored spawns.
    monkeypatch.setattr(validation, "VALIDATION_MAPS", (42,))
    original_evaluate = evaluator.evaluate
    original_verify = evaluator._verify_evaluation

    def short_horizon(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        return original_evaluate(*args, **kwargs, max_steps=1)

    # Only the fixture's game horizon changes. Evaluation still owns actual games,
    # saved outcomes and their scores; production selection stays untouched.
    monkeypatch.setattr(evaluator, "evaluate", short_horizon)

    def short_verify(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        return original_verify(*args, **kwargs, max_steps=1)

    monkeypatch.setattr(evaluator, "_verify_evaluation", short_verify)
    weights = initialize_ppo(jax.random.key(88)).actor_params
    actors = tuple(
        checkpoints.export_system(
            weights,
            tmp_path / f"panel-actor-{index}",
            metadata={
                "run_id": "untrained-test-panel",
                "seed": 88,
                "env_steps": steps,
                "checkpoint_id": str(index + 1) * 64,
            },
            spawn_frame="world",
        )
        for index, steps in enumerate((4, 8))
    )
    panel = (
        validation.create_panel(
            opponents=("tdm-alpha", "tdm-beta"), output_dir=tmp_path / "panel"
        )
        if system_panel
        else validation.create_panel(
            *actors, output_dir=tmp_path / "panel", test_only=True
        )
    )
    assert panel.qualified == system_panel
    frozen_identities = [checkpoints.artifact_identity(actor) for actor in actors]
    config = TrainConfig(
        keep_past=0,
        num_envs=4,
        total_env_steps=12,
        seed=711,
        # World frame: the selected export's identity is then its raw weight digest.
        ppo=PPOConfig(rollout_length=2, epochs=1, spawn_frame="world"),
        checkpoint_interval_updates=1,
        validation_fractions=(0.5, 1.0),
        routine_seed_pairs=1,
        confirmation_seed_pairs=1,
        metrics="none",
        verbose=False,
        red_zone_depth=6.0,
    )
    baseline = training.train(config, output_dir=tmp_path / "without-panel")
    details = json.loads((baseline.run_dir / "run_details.json").read_text())
    assert details["schemas"] == checkpoints.checkpoint_schemas()
    # The run's depth reaches its saved config and its content binding.
    assert details["config"]["red_zone_depth"] == 6.0
    assert details["content_binding"]["red_zone_depth"] == 6.0
    from marl_battlegrounds.training._compilation import execution_identity

    assert details["execution"] == execution_identity()
    assert details["runtime"]["provenance"]["backend"] == "cpu"
    assert details["runtime"]["provenance"]["batch_shape"] == [4]
    assert details["runtime"]["provenance"]["device"]
    assert details["runtime"]["provenance"]["precision"] in ("float32", "float64")
    assert "JAX_PLATFORMS" in details["runtime"]["declared_environment"]
    original_report = runner._Run.report

    def interrupt_after_final_routine(self: runner._Run) -> tuple[Path, ...]:
        if self.host["env_steps"] == 12:
            assert [row["env_steps"] for row in self.host["routine_results"]] == [
                0,
                8,
                12,
            ]
            assert not self.host["confirmation_results"]
            raise KeyboardInterrupt("Declared report failure after final routine")
        return original_report(self)

    monkeypatch.setattr(runner._Run, "report", interrupt_after_final_routine)
    destination = tmp_path / "with-panel"
    with pytest.raises(KeyboardInterrupt, match="after final routine"):
        training.train(
            replace(config, validation_panel=str(panel.path)), output_dir=destination
        )
    interrupted_results = json.loads(
        (destination / "validation_results.json").read_text()
    )
    assert len(interrupted_results) == 3
    assert all(row["complete"] and row["games"] == 4 for row in interrupted_results)
    # Unfinished: the best routine actor past step 0 by mean point margin, then
    # earlier steps, recomputed here from the saved cells.
    best = min(
        (row for row in interrupted_results if row["env_steps"] > 0),
        key=lambda row: (
            -math.fsum(
                (cell["mean_team_a_score"] - cell["mean_team_b_score"])
                / len(row["cells"])
                for cell in row["cells"]
            ),
            row["env_steps"],
        ),
    )
    choice = training.current_choice(destination)
    assert choice is not None and choice.is_dir()
    assert (
        checkpoints.artifact_identity(choice)["metadata"]["checkpoint_id"]
        == best["checkpoint_id"]
    )
    previous_games = {
        path: path.read_bytes() for path in (destination / "validation").rglob("*.csv")
    }
    assert previous_games
    updates_before = (destination / "training_updates.jsonl").read_bytes()
    pointer = json.loads((destination / "latest_checkpoint.json").read_text())
    checkpoint = destination / pointer["relative_path"]
    monkeypatch.setattr(runner._Run, "report", original_report)
    restored = training.train(resume_from=checkpoint)

    assert restored.completed_env_steps == baseline.completed_env_steps == 12
    assert restored.completed_updates == baseline.completed_updates == 2
    assert (destination / "training_updates.jsonl").read_bytes() == updates_before
    assert all(path.read_bytes() == raw for path, raw in previous_games.items())
    assert [
        checkpoints.artifact_identity(actor) for actor in actors
    ] == frozen_identities
    restored_identity = checkpoints.artifact_identity(restored.final_actor)
    assert (
        restored_identity["actor_digest"]
        == checkpoints.artifact_identity(baseline.final_actor)["actor_digest"]
    )
    baseline_rows = [
        json.loads(line)
        for line in (baseline.run_dir / "training_updates.jsonl")
        .read_text()
        .splitlines()
    ]
    restored_rows = [json.loads(line) for line in updates_before.splitlines()]
    for name in (
        "env_steps",
        "update_index",
        "actor_decisions",
        "used_policy_samples",
        "used_value_samples",
    ):
        assert [row[name] for row in restored_rows] == [
            row[name] for row in baseline_rows
        ]

    results = json.loads((destination / "validation_results.json").read_text())
    assert [(row["purpose"], row["env_steps"]) for row in results] == [
        ("routine", 0),
        ("routine", 8),
        ("routine", 12),
        ("confirmation", 8),
        ("confirmation", 12),
    ]
    assert len({row["task_id"] for row in results}) == 5
    assert all(row["complete"] and row["games"] == 4 for row in results)
    played_games = 0
    pass_paths: set[str] = set()
    for result in results:
        assert result["panel_digest"] == panel.digest
        assert result["score"] == 0.5
        # Validation tasks record the run's depth: schema 4 (System panel) or 3.
        assert result["red_zone_depth"] == 6.0
        assert result["schema_version"] == (4 if system_panel else 3)
        for path in result["pass_paths"]:
            assert path not in pass_paths
            pass_paths.add(path)
            saved = load_results(path, phase="validation")
            assert saved.status == "complete"
            assert {
                content["team_deathmatch_red_zone_depth"]
                for content in saved.metadata["configurations"].values()
            } == {6.0}
            episode_ids = [
                int(value)
                for batch in saved.iter_table("episodes")
                for value in batch["episode_id"]
            ]
            assert len(episode_ids) == len(set(episode_ids)) == 2
            played_games += len(episode_ids)
    assert len(pass_paths) == 10 and played_games == 20
    status = json.loads((destination / "status.json").read_text())
    assert set(status["memory"]) == {
        "process_peak_ram_bytes",
        "jax_allocator",
        "errors",
        "scope",
    }
    events = [
        json.loads(line)
        for line in (destination / "run_events.jsonl").read_text().splitlines()
    ]
    snapshots = [row for row in events if row["event"] == "exposure_snapshot"]
    assert [row["actual_env_steps"] for row in snapshots] == [0, 8, 12]
    assert snapshots[-1]["purposes"] == ["routine_validation", "final"]
    from marl_battlegrounds.training.analysis import _exposure_history

    accepted = _exposure_history(destination)
    assert accepted and all(row["accepted"] for row in accepted)
    assert {row["event_id"] for row in accepted} == {
        row["event_id"] for row in snapshots
    }
    attempts = [row for row in events if row["event"] == "attempt_started"]
    assert len(attempts) == 2
    assert all(row["runtime"]["provenance"]["backend"] == "cpu" for row in attempts)
    terminal = [
        row for row in events if row["event"] in ("attempt_failed", "attempt_complete")
    ]
    assert [row["event"] for row in terminal] == ["attempt_failed", "attempt_complete"]
    assert all(set(row["memory"]) == set(status["memory"]) for row in terminal)
    assert terminal[-1]["memory"] == status["memory"]
    assert restored.selected_actor is not None
    assert training.current_choice(destination) == restored.selected_actor
    selected_identity = checkpoints.artifact_identity(restored.selected_actor)
    selection = json.loads((destination / "selection.json").read_text())
    assert selection["purpose"] == "confirmation"
    assert selection["checkpoint_id"] == selected_identity["metadata"]["checkpoint_id"]
    assert selection["actor_digest"] == selected_identity["actor_digest"]
    loaded = training.load_system(restored.selected_actor)
    assert tree_digest(loaded.variables) == selected_identity["weight_digest"]
    assert all(
        path.is_file() and path.stat().st_size for path in restored.evidence_paths
    )
    report = training.analyze([destination], output_dir=tmp_path / "review")
    assert report["complete"]
    assert report["runs"][0]["validation_checkpoints"] == 5
    assert "Status: complete" in Path(report["artifacts"]["summary"]).read_text()
    assert (
        "not held-out test results" in Path(report["artifacts"]["summary"]).read_text()
    )


@pytest.mark.parametrize(
    "change",
    [
        {"num_envs": True},
        {"num_envs": 2},
        {"total_env_steps": 33},
        {"seed": False},
        {"method": "qdn"},
        {"metrics": "full"},
        {"validation_fractions": (0.5, 0.4, 1.0)},
        {"checkpoint_env_steps": (32,)},
        {"shaping_coefficient": float("nan")},
        {"slot_diagnostic": True},
        {"recording": 1},
        {"pinned_opponent_share": 0.9},
        {"pinned_opponent_share": True},
        {"pinned_opponent_share": float("nan")},
        {"pinned_opponent": "tdm-alpha"},
        {"pinned_opponent": "", "pinned_opponent_share": 0.1},
        *(
            {"pinned_opponent": value, "pinned_opponent_share": 0.1}
            for value in ("actor", ".", "..", "relative/actor")
        ),
        {"pinned_opponent": 3, "pinned_opponent_share": 0.1},
        *(
            {"red_zone_depth": value}
            for value in (-1.0, -0.0, float("nan"), float("inf"), 1e-40, 5, True)
        ),
    ],
)
def test_invalid_config_rejected(change: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        replace(TrainConfig(), **change)


def test_qmix_settings_replace_ppo_and_resolve_their_own_save_interval() -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.baselines.qmix import DEFAULT_QMIX_CONFIG, QMIXConfig
    from marl_battlegrounds.training.runner import _crosses_interval

    ppo_config = TrainConfig()
    assert ppo_config.qmix is None and ppo_config.checkpoint_interval_updates == 400
    ppo_saved = config_to_dict(ppo_config)
    assert "qmix" not in ppo_saved and ppo_saved["checkpoint_interval_updates"] == 400
    qmix_config = TrainConfig(method="qmix")
    assert qmix_config.qmix == DEFAULT_QMIX_CONFIG
    assert qmix_config.checkpoint_interval_updates == 16000
    saved = config_to_dict(qmix_config)
    assert "ppo" not in saved and saved["qmix"]["buffer_size"] == 1000
    assert config_from_dict(json.loads(json.dumps(saved))) == qmix_config
    explicit = TrainConfig(method="qmix", checkpoint_interval_updates=7)
    assert explicit.checkpoint_interval_updates == 7
    for bad in (
        {"method": "qmix", "ppo": PPOConfig(rollout_length=8)},
        {"qmix": QMIXConfig()},
        {"method": "qmix", "num_envs": 2, "total_env_steps": 62},
        {"method": "qmix", "qmix": "default"},
    ):
        with pytest.raises((TypeError, ValueError)):
            TrainConfig(**bad)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="exploration clock"):
        TrainConfig(method="qmix", num_envs=32, qmix=QMIXConfig(eps_decay=2**31 - 1))
    with pytest.raises(ValueError, match="ppo"):
        config_from_dict({**saved, "ppo": {}})
    with pytest.raises(ValueError, match="qmix"):
        config_from_dict({**ppo_saved, "qmix": {}})
    assert _crosses_interval(24, 28, 25) and not _crosses_interval(20, 24, 25)
    assert [_crosses_interval(n - 1, n, 25) for n in (24, 25, 26, 50)] == [
        False,
        True,
        False,
        True,
    ]


def test_pqn_settings_replace_ppo_and_follow_offset_capture_points() -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.baselines.pqn import DEFAULT_PQN_CONFIG, PQNConfig
    from marl_battlegrounds.baselines.qmix import QMIXConfig

    config = TrainConfig(method="pqn_vdn")
    assert config.pqn == DEFAULT_PQN_CONFIG
    assert config.checkpoint_interval_updates == 16000
    saved = config_to_dict(config)
    assert "ppo" not in saved and "qmix" not in saved
    assert saved["pqn"]["memory_window"] == 4
    assert config_from_dict(json.loads(json.dumps(saved))) == config
    assert "pqn" not in config_to_dict(TrainConfig())
    assert "pqn" not in config_to_dict(TrainConfig(method="qmix"))
    explicit = TrainConfig(method="pqn_vdn", checkpoint_interval_updates=7)
    assert explicit.checkpoint_interval_updates == 7
    offsets = TrainConfig(method="pqn_vdn", checkpoint_env_steps=(4224, 8320))
    assert offsets.checkpoint_env_steps == (4224, 8320)
    for steps in ((8192,), (12288,)):
        with pytest.raises(ValueError, match="update boundaries"):
            TrainConfig(method="pqn_vdn", checkpoint_env_steps=steps)
        assert TrainConfig(checkpoint_env_steps=steps).checkpoint_env_steps == steps
        qmix = TrainConfig(method="qmix", checkpoint_env_steps=steps)
        assert qmix.checkpoint_env_steps == steps
    for bad, match in (
        ({"method": "pqn_vdn", "ppo": PPOConfig(rollout_length=8)}, "no PPO"),
        ({"method": "pqn_vdn", "qmix": QMIXConfig()}, "no QMIX"),
        ({"pqn": PQNConfig()}, "PPO run takes no PQN"),
        ({"method": "qmix", "pqn": PQNConfig()}, "QMIX run takes no PQN"),
        (
            {"method": "pqn_vdn", "num_envs": 32, "total_env_steps": 32 * 132},
            "at least",
        ),
        ({"method": "pqn_vdn", "num_envs": 18, "total_env_steps": 18_000}, "divide"),
        ({"method": "pqn_vdn", "pqn": "default"}, "PQNConfig"),
    ):
        with pytest.raises((TypeError, ValueError), match=match):
            TrainConfig(**bad)  # pyright: ignore[reportArgumentType]
    for block in ("ppo", "qmix"):
        with pytest.raises(ValueError, match=block):
            config_from_dict({**saved, block: {}})
    with pytest.raises(ValueError, match="pqn"):
        config_from_dict({**config_to_dict(TrainConfig()), "pqn": {}})


def test_a_rejected_pqn_block_records_its_diagnostics_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jax.numpy as jnp

    from marl_battlegrounds import training
    from marl_battlegrounds.baselines.pqn import PQNConfig
    from marl_battlegrounds.training import pqn_learner, runner

    original = pqn_learner.update_pqn_learner

    def rejected(state: Any, collected: Any, rollout: Any, **settings: Any) -> Any:  # noqa: ANN401
        _, result = original(state, collected, rollout, **settings)
        summary = result.summary._replace(
            task_reward_sum=jnp.float32(jnp.nan),
            shaping_reward_sum=jnp.float32(jnp.inf),
        )
        metrics = result.metrics._replace(
            loss=jnp.asarray([[-jnp.inf, 1.5]], jnp.float32)
        )
        failed = state._replace(failed=jnp.bool_(True), failure_reason=jnp.int32(5))
        return failed, result._replace(
            accepted=jnp.bool_(False),
            failed=jnp.bool_(True),
            failure_reason=jnp.int32(5),
            summary=summary,
            metrics=metrics,
        )

    calls: list[int] = []
    original_init = runner._Run.__init__

    def counting_init(execution: runner._Run, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        original_init(execution, *args, **kwargs)
        updater = execution.updater

        def counted(*values: Any) -> Any:  # noqa: ANN401
            calls.append(1)
            return updater(*values)

        execution.updater = counted

    monkeypatch.setattr(pqn_learner, "update_pqn_learner", rejected)
    monkeypatch.setattr(runner._Run, "__init__", counting_init)
    config = TrainConfig(
        keep_past=0,
        method="pqn_vdn",
        seed=19049151,
        num_envs=4,
        total_env_steps=64,
        pqn=PQNConfig(rollout_length=4, memory_window=2, epochs=1, num_minibatches=2),
        metrics="none",
        verbose=False,
    )
    root = tmp_path / "run"
    with pytest.raises(RuntimeError, match="reason 5"):
        training.train(config, output_dir=root)
    assert calls == [1]
    events = [json.loads(line) for line in (root / "run_events.jsonl").open()]
    names = [event["event"] for event in events]
    position = names.index("learner_update_rejected")
    assert names[position + 1] == "attempt_failed"
    record = events[position]
    assert record["reason"] == 5 and record["generated_transitions"] == 16
    assert record["task_reward_sum"] is None and record["shaping_reward_sum"] is None
    assert record["losses"] == [[None, 1.5]]
    assert record["nonfinite"] == {
        "task_reward_sum": "NaN",
        "shaping_reward_sum": "+Inf",
        "losses[0,0]": "-Inf",
    }
    assert record["steps_performed"] == [[False, False]]
    assert "reason 5" in events[position + 1]["error"]
    status = json.loads((root / "status.json").read_text())
    assert status["env_steps"] == 0 and status["completed_updates"] == 0
    log = root / "training_updates.jsonl"
    assert not log.exists() or not log.read_text()


def test_pinned_share_flows_through_the_public_run_and_its_saved_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import checkpoints, runner

    identity = checkpoints.runtime_identity()
    monkeypatch.setattr(checkpoints, "runtime_identity", lambda: identity)
    config = TrainConfig(
        keep_past=0,
        num_envs=4,
        total_env_steps=16,
        seed=711,
        ppo=PPOConfig(rollout_length=2, epochs=1),
        checkpoint_interval_updates=1,
        metrics="none",
        verbose=False,
        pinned_opponent_share=0.1,
    )
    result = runner.train(config, output_dir=tmp_path / "pinned")
    assert result.completed_updates == 2
    details = json.loads((result.run_dir / "run_details.json").read_text())
    assert details["config"]["pinned_opponent_share"] == 0.1
    assert details["schedule"]["history_thresholds"] == "No explicit capture targets"
    latest = json.loads((result.run_dir / "latest_checkpoint.json").read_text())
    saved = checkpoints.read_checkpoint_details(
        result.run_dir / latest["relative_path"]
    )
    assert saved["collection"]["pinned_opponent_share"] == 0.1
    assert saved["metadata"]["config"]["pinned_opponent_share"] == 0.1
    exposure = json.loads((result.run_dir / "exposure.json").read_text())
    assert len(exposure["steps_by_opponent"]) == 2
    assert len(exposure["starts_by_opponent"]) == 2


def test_config_roundtrip_and_unknown_keys() -> None:
    config = TrainConfig(seed=19041901, checkpoint_env_steps=(524288, 1048576))
    assert config_from_dict(config_to_dict(config)) == config
    pinned = TrainConfig(pinned_opponent_share=0.1)
    assert config_from_dict(config_to_dict(pinned)) == pinned
    assert config_to_dict(pinned)["pinned_opponent_share"] == 0.1
    older = {
        key: value
        for key, value in config_to_dict(config).items()
        if key != "pinned_opponent_share"
    }
    assert config_from_dict(older) == config
    from marl_battlegrounds.baselines.ppo import PPOConfig

    named = TrainConfig(pinned_opponent="tdm-alpha", pinned_opponent_share=0.1)
    assert config_from_dict(config_to_dict(named)) == named
    assert config_to_dict(named)["pinned_opponent"] == "tdm-alpha"
    assert "pinned_opponent" in config_to_dict(config)
    older_named = {
        key: value
        for key, value in config_to_dict(config).items()
        if key != "pinned_opponent"
    }
    assert config_from_dict(older_named) == config
    framed = TrainConfig(ppo=PPOConfig(spawn_frame="left"))
    assert config_from_dict(config_to_dict(framed)) == framed
    assert config_to_dict(framed)["ppo"]["spawn_frame"] == "left"
    without_frame = config_to_dict(config)
    without_frame["ppo"] = {
        key: value
        for key, value in without_frame["ppo"].items()
        if key != "spawn_frame"
    }
    assert config_from_dict(without_frame) == config
    assert config.ppo.spawn_frame == "left"
    # Two rules side by side: a new run from a config without a frame takes the
    # constructor default, while a saved record without one still means "world".
    from marl_battlegrounds.training.checkpoints import saved_training_config

    saved = saved_training_config({"metadata": {"config": without_frame}})
    assert saved["ppo"]["spawn_frame"] == "world"
    with pytest.raises(ValueError, match="Unknown"):
        config_from_dict({"typo": 1})
    with pytest.raises(ValueError, match="schema_version"):
        config_from_dict({"schema_version": 2})


def test_red_zone_depth_roundtrips_and_saved_configs_without_it_read_zero() -> None:
    from marl_battlegrounds.training import checkpoints

    assert TrainConfig().red_zone_depth == config_from_dict({}).red_zone_depth == 5.0
    for depth in (0.0, 6.0, 20.0):
        config = TrainConfig(red_zone_depth=depth)
        saved = config_to_dict(config)
        assert saved["schema_version"] == 1 and saved["red_zone_depth"] == depth
        assert config_from_dict(json.loads(json.dumps(saved))) == config
        assert checkpoints._config_red_zone_depth(saved) == depth
    # JSON has one number type: a hand-written 6 is the depth 6.0.
    assert config_from_dict({"red_zone_depth": 6}).red_zone_depth == 6.0
    with pytest.raises(TypeError):
        config_from_dict({"red_zone_depth": True})
    with pytest.raises(ValueError, match="finite"):
        config_from_dict({"red_zone_depth": 10**400})
    older = {
        key: value
        for key, value in config_to_dict(TrainConfig()).items()
        if key != "red_zone_depth"
    }
    # A new run from an older file takes the default; a saved run keeps 0.0.
    assert config_from_dict(older).red_zone_depth == 5.0
    saved_older = checkpoints.saved_training_config({"metadata": {"config": older}})
    assert saved_older["red_zone_depth"] == 0.0
    assert checkpoints._config_red_zone_depth(older) is None


def test_a_depth_wider_than_a_map_is_refused_before_any_file(tmp_path: Path) -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import runner

    config = TrainConfig(
        keep_past=0,
        num_envs=4,
        total_env_steps=32,
        ppo=PPOConfig(rollout_length=4, epochs=1),
        red_zone_depth=1000.0,
        validation_opponents=("random",),
        verbose=False,
    )
    output = tmp_path / "run"
    output.mkdir()
    # Content preparation checks every map width before a panel is published.
    with pytest.raises(ValueError, match="map_width"):
        runner.train(config, output_dir=output)
    assert not any(output.iterdir())


@pytest.mark.parametrize("method", ("mappo", "ippo", "ff_mappo", "ff_ippo"))
def test_ppo_method_config_roundtrip_and_method_specific_batch_rules(
    method: Literal["mappo", "ippo", "ff_mappo", "ff_ippo"],
) -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig

    config = TrainConfig(
        keep_past=0,
        method=method,
        num_envs=4,
        total_env_steps=32,
        ppo=PPOConfig(rollout_length=4, epochs=1),
    )
    assert config_from_dict(config_to_dict(config)) == config
    assert config_from_dict({}).method == "mappo"
    threshold = replace(config, score_threshold_curriculum=True)
    assert config_from_dict(config_to_dict(threshold)) == threshold
    if method.startswith("ff_"):
        assert replace(config, num_envs=6, total_env_steps=24).num_envs == 6
    else:
        with pytest.raises(ValueError, match=r"divis|batch|games|B"):
            replace(config, num_envs=6, total_env_steps=24)


@pytest.mark.parametrize("retain", (False, True))
def test_retention_preserves_candidates_and_small_ancestry(
    tmp_path: Path, retain: bool
) -> None:
    from tests.training.test_training_progress import (
        _description,
        _exposure_event,
        _saved_host,
    )

    from marl_battlegrounds.training import runner
    from marl_battlegrounds.training._run_io import append_jsonl, exposure_event_digest
    from marl_battlegrounds.training.analysis import _exposure_history

    records: dict[str, Path] = {}
    mapping: dict[str, Any] = {}
    for letter, steps in zip("abcd", (0, 16, 32, 48), strict=True):
        event = _exposure_event(steps, letter)
        event.update(run_id="one-run", boundary_id=f"one-run:{steps}")
        append_jsonl(tmp_path / "run_events.jsonl", event, durable=True)
        mapping[event["boundary_id"]] = {
            "event_id": letter,
            "digest": exposure_event_digest(event),
        }
        host = _saved_host(steps=steps, pending=None)
        host["exposure_snapshots"] = dict(mapping)
        description = _description(tmp_path, host)
        directory = tmp_path / "checkpoints" / description["checkpoint_id"]
        # Retention touches payload directories; these are deliberately tiny
        # placeholders, not a claim of a loadable learner in this host proof.
        for name in ("actor", "state"):
            (directory / name).mkdir()
            (directory / name / "payload").write_bytes(b"saved payload")
        records[letter] = directory
    (tmp_path / "run_details.json").write_text(json.dumps({"run_id": "one-run"}))
    (tmp_path / "status.json").write_text(
        json.dumps(
            {
                "run_id": "one-run",
                "latest_checkpoint": str(records["d"]),
            }
        )
    )
    before = _exposure_history(tmp_path)
    assert len(before) == 4 and all(row["accepted"] for row in before)
    raw = (tmp_path / "run_events.jsonl").read_bytes()
    execution = object.__new__(runner._Run)
    execution.config = TrainConfig(retain_all_actors=retain)
    execution.root = tmp_path
    execution.start = time.monotonic()
    execution.prior_elapsed = 0.0
    execution.created_at = time.time()
    execution.metadata = {"run_id": "one-run", "attempt_id": "test"}
    execution.host = {
        "actors": {record.name: f"actor-{letter}" for letter, record in records.items()}
        if retain
        else {records["a"].name: "actor-a"},
        "routine_results": [{"checkpoint_id": records["a"].name}],
        "recovery_checkpoints": [records["a"].name, records["b"].name],
        "env_steps": 48,
        "training_seconds": 0.0,
    }
    for letter in "cd":
        execution.checkpoint = records[letter]
        execution.checkpoint_id = records[letter].name
        execution.prune_recovery()
    assert (records["a"] / "state").is_dir()
    assert not (records["b"] / "state").exists()
    assert (records["b"] / "checkpoint_details.json").is_file()
    assert all((records[name] / "state").is_dir() for name in "cd")
    assert _exposure_history(tmp_path) == before
    assert (tmp_path / "run_events.jsonl").read_bytes().startswith(raw)


def test_slot_task_keeps_separate_continuation_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marl_battlegrounds.training import runner, validation

    member = validation.PanelMember(
        "Final", tmp_path / "development-final", "digest", "checkpoint", "run", 1, 8
    )
    execution = object.__new__(runner._Run)
    execution.config = TrainConfig()
    execution.root = tmp_path
    execution.start = time.monotonic()
    execution.prior_elapsed = 0.0
    execution.created_at = time.time()
    execution.panel = validation.FrozenPanel(
        tmp_path / "panel.json", "panel", (member,), True
    )
    execution.host = {
        "env_steps": 8,
        "final_actor": "",
        "training_seconds": 0.0,
        "routine_results": [],
        "confirmation_results": [],
    }
    execution.inherited = {"records": []}
    execution.metadata = {"run_id": "run", "attempt_id": "test"}
    destinations: list[Path] = []

    def diagnostic(actor: Path, opponent: Path, **kwargs: object) -> dict[str, Any]:
        assert opponent == member.path
        destination = kwargs["output_dir"]
        assert isinstance(destination, Path)
        destinations.append(destination)
        return {"actor": str(actor), "complete": True}

    def ignore_status(self: runner._Run, phase: str, **facts: object) -> None:
        pass

    monkeypatch.setattr(validation, "run_slot_diagnostic", diagnostic)
    monkeypatch.setattr(runner._Run, "set_status", ignore_status)
    for identity in ("old-final", "resumed-final"):
        execution.host["final_actor"] = str(tmp_path / "actors" / identity)
        execution.run_slot_check()
    assert destinations == [
        tmp_path / "slot_diagnostic" / "old-final",
        tmp_path / "slot_diagnostic" / "resumed-final",
    ]
    selected = json.loads((tmp_path / "slot_diagnostic.json").read_text())["actor"]
    assert selected.endswith("resumed-final")


def test_report_archive_preserves_raw_bytes_and_is_idempotent(tmp_path: Path) -> None:
    from marl_battlegrounds.training.runner import _preserve_reports

    report = tmp_path / "slot_diagnostic.json"
    report.write_bytes(b'{"interrupted":')
    _preserve_reports(tmp_path, "old-attempt")
    _preserve_reports(tmp_path, "old-attempt")
    archived = list((tmp_path / "attempts" / "old-attempt" / "reports").iterdir())
    assert len(archived) == 1
    assert archived[0].read_bytes() == report.read_bytes()


def test_actor_warm_start_and_resume_keep_distinct_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.helpers.training_continuation_helpers import capture_runs
    from tests.helpers.training_learner_helpers import equal

    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import checkpoints, runner

    identity = checkpoints.runtime_identity()
    monkeypatch.setattr(checkpoints, "runtime_identity", lambda: identity)
    starts, ends = capture_runs(monkeypatch)
    config = runner.TrainConfig(
        keep_past=0,
        method="ff_ippo",
        num_envs=4,
        total_env_steps=8,
        ppo=PPOConfig(rollout_length=2, epochs=1),
        metrics="none",
        verbose=False,
    )
    parent = runner.train(config, output_dir=tmp_path / "parent")
    warm = runner.train(
        replace(config, initial_actor=str(parent.final_actor)),
        output_dir=tmp_path / "warm",
    )
    imported = starts[warm.run_dir][1]
    equal(
        imported.carry.history.current_variables,
        ends[parent.run_dir].carry.history.current_variables,
    )
    assert int(imported.completed_updates) == 0
    origin = checkpoints.read_checkpoint_description(warm.final_actor)["metadata"][
        "initial_actor"
    ]
    assert (
        origin["actor_digest"]
        == checkpoints.read_checkpoint_description(parent.final_actor)["actor_digest"]
    )
    assert origin["evidence"]["exposure"] == "none"
    parent.final_actor.rename(parent.final_actor.with_name("moved_source"))
    before = ends[warm.run_dir]
    resumed = runner.train(resume_from=warm.final_checkpoint)
    equal(ends[resumed.run_dir], before)
    for field, value in (
        ("method", "ff_mappo"),
        ("ppo", replace(config.ppo, input_scale=0.5)),
        ("ppo", replace(config.ppo, spawn_frame="world")),
    ):
        invalid = replace(config, initial_actor=str(warm.final_actor), **{field: value})
        destination = tmp_path / f"invalid_{field}"
        with pytest.raises(ValueError, match="Initial actor"):
            runner.train(invalid, output_dir=destination)
        assert not destination.exists()


def test_custom_curriculum_config_round_trip_and_rejection() -> None:
    from marl_battlegrounds.training.runner import (
        TrainConfig,
        config_from_dict,
        config_to_dict,
    )

    stages = [
        {"share": 0.5, "maps": [0], "team_size": 2},
        {"share": 0.5, "maps": [0, 1], "team_size": 5, "score_threshold": 3},
    ]
    config = TrainConfig(curriculum=stages)
    assert config_from_dict(config_to_dict(config)) == config
    stages[0]["share"] = 0.25
    assert not isinstance(config.curriculum, bool)
    assert config.curriculum[0]["share"] == 0.5
    with pytest.raises(ValueError, match="shares"):
        TrainConfig(curriculum=stages)
    with pytest.raises(ValueError, match="Choose"):
        TrainConfig(curriculum=config.curriculum, score_threshold_curriculum=True)


def test_custom_stages_extend_and_resume_with_the_full_source_bank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.helpers.training_continuation_helpers import capture_runs
    from tests.helpers.training_learner_helpers import equal

    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import checkpoints, runner

    identity = checkpoints.runtime_identity()
    monkeypatch.setattr(checkpoints, "runtime_identity", lambda: identity)
    starts, ends = capture_runs(monkeypatch)
    parent = runner.train(
        runner.TrainConfig(
            keep_past=0,
            method="ff_ippo",
            num_envs=4,
            total_env_steps=8,
            ppo=PPOConfig(rollout_length=2, epochs=1),
            metrics="none",
            verbose=False,
            curriculum=[
                {"share": 1.0, "maps": [0], "team_size": 2, "score_threshold": 2}
            ],
        ),
        output_dir=tmp_path / "parent",
    )
    child = runner.extend_training(
        parent.final_checkpoint,
        additional_env_steps=8,
        output_dir=tmp_path / "child",
        changes={
            "curriculum": [
                {"share": 1.0, "maps": [0, 1], "team_size": 3, "score_threshold": 3}
            ]
        },
    )
    collection, initial = starts[child.run_dir]
    assert collection.binding.score_thresholds == (2, 3)
    equal(initial.carry.state, ends[parent.run_dir].carry.state)
    equal(initial.carry.source_indices, ends[parent.run_dir].carry.source_indices)
    before = ends[child.run_dir]
    result = runner.train(resume_from=child.final_checkpoint)
    equal(ends[result.run_dir], before)
    assert starts[result.run_dir][0].binding.score_thresholds == (2, 3)


@pytest.mark.parametrize("method", ["ff_ippo", "qmix", "pqn_vdn"])
def test_live_update_callback_matches_saved_rows_and_isolates_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: Literal["ff_ippo", "qmix", "pqn_vdn"],
) -> None:
    from tests.helpers.training_continuation_helpers import fixed_source

    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.baselines.pqn import PQNConfig
    from marl_battlegrounds.baselines.qmix import QMIXConfig
    from marl_battlegrounds.training import checkpoints, runner

    fixed_source(monkeypatch, method)
    config = TrainConfig(
        keep_past=0,
        method=method,
        num_envs=4,
        total_env_steps=24 if method == "pqn_vdn" else 16,
        ppo=PPOConfig(rollout_length=2, epochs=1)
        if method == "ff_ippo"
        else PPOConfig(),
        qmix=QMIXConfig(
            rollout_length=2,
            buffer_size=4,
            min_buffer_size=2,
            sample_sequence_length=2,
            sample_batch_size=2,
            epochs=1,
            eps_min=1.0,
        )
        if method == "qmix"
        else None,
        pqn=PQNConfig(
            rollout_length=2,
            memory_window=1,
            epochs=1,
            num_minibatches=1,
            lr_linear_decay=False,
            eps_start=1.0,
            eps_finish=1.0,
        )
        if method == "pqn_vdn"
        else None,
        checkpoint_interval_updates=1,
        metrics="none",
        verbose=False,
    )
    root = tmp_path / "run"
    received: list[dict[str, Any]] = []

    def log(row: dict[str, Any]) -> None:
        saved = [json.loads(line) for line in (root / "training_updates.jsonl").open()]
        assert len(saved) == len(received) + 1 and saved[-1] == row
        received.append(json.loads(json.dumps(row, allow_nan=False)))
        row["env_steps"] = -1
        if "used_exposure" in row:
            row["used_exposure"]["by_stage"][0] = -999

    result = runner.train(config, output_dir=root, on_update=log)
    saved = [json.loads(line) for line in (root / "training_updates.jsonl").open()]
    assert received == saved
    assert [row["env_steps"] for row in saved] == (
        [8, 12, 20, 24] if method == "pqn_vdn" else [8, 16]
    )
    details = checkpoints.read_checkpoint_details(result.final_checkpoint)
    assert {row["run_id"] for row in saved} == {details["metadata"]["run_id"]}
    assert result.completed_env_steps == config.total_env_steps
    assert "on_update" not in details["metadata"]["config"]
    if method == "pqn_vdn":
        assert (
            details["metadata"]["host_state"]["used_exposure"]
            == saved[-1]["used_exposure"]
        )
    elif method == "ff_ippo":
        child_rows: list[dict[str, Any]] = []
        child = runner.extend_training(
            result.final_checkpoint,
            additional_env_steps=8,
            output_dir=tmp_path / "child",
            on_update=child_rows.append,
        )
        child_saved = [
            json.loads(line)
            for line in (child.run_dir / "training_updates.jsonl").open()
        ]
        assert child_rows == child_saved and len(child_rows) == 1
        assert child_rows[0]["env_steps"] == 24
        assert child_rows[0]["run_id"] != received[0]["run_id"]


def test_callback_failure_keeps_saved_row_and_resumes_from_normal_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.training_continuation_helpers import fixed_source, latest

    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import checkpoints, runner
    from marl_battlegrounds.training.study import _bound_callback

    receipt = {
        "kind": "factory",
        "reference": "example:logger",
        "kwargs": {"mode": "test"},
    }
    fixed_source(monkeypatch, "ff_ippo")
    config = TrainConfig(
        keep_past=0,
        method="ff_ippo",
        num_envs=4,
        total_env_steps=16,
        ppo=PPOConfig(rollout_length=2, epochs=1),
        checkpoint_interval_updates=1,
        metrics="none",
        verbose=False,
    )
    root = tmp_path / "run"
    calls: list[int] = []
    failure = LookupError("Researcher logger failed")

    def fail_second(row: dict[str, Any]) -> None:
        calls.append(row["env_steps"])
        if len(calls) == 2:
            raise failure

    with pytest.raises(RuntimeError, match="on_update failed after saving") as caught:
        runner.train(
            config, output_dir=root, on_update=_bound_callback(fail_second, receipt)
        )
    assert caught.value.__cause__ is failure and calls == [8, 16]
    log = root / "training_updates.jsonl"
    saved = [json.loads(line) for line in log.open()]
    assert [row["env_steps"] for row in saved] == [8, 16]
    first_line = log.read_bytes().splitlines()[0]
    checkpoint = latest(root)
    assert checkpoints.read_checkpoint_details(checkpoint)["counters"]["env_steps"] == 8
    assert json.loads((root / "status.json").read_text())["status"] == "failed"
    resumed_rows: list[dict[str, Any]] = []
    before_files = {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }
    for wrong in (
        None,
        _bound_callback(
            resumed_rows.append, {**receipt, "kwargs": {"mode": "changed"}}
        ),
    ):
        with pytest.raises(ValueError, match="callback factories or kwargs differ"):
            runner.train(resume_from=checkpoint, on_update=wrong)
        assert {
            path.relative_to(root): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
        } == before_files
    resumed = runner.train(
        resume_from=checkpoint, on_update=_bound_callback(resumed_rows.append, receipt)
    )
    after = [json.loads(line) for line in log.open()]
    assert resumed.completed_env_steps == 16
    assert [row["env_steps"] for row in after] == [8, 16]
    assert resumed_rows == after[1:] and len(resumed_rows) == 1
    assert log.read_bytes().splitlines()[0] == first_line
    assert resumed_rows[0]["run_id"] == saved[-1]["run_id"]
    assert resumed_rows[0]["attempt_id"] != saved[-1]["attempt_id"]


def test_history_settings_and_actual_capture_spacing() -> None:
    from types import SimpleNamespace

    import jax.numpy as jnp

    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training.curriculum import make_training_schedule
    from marl_battlegrounds.training.runner import _history_setup

    base = TrainConfig(
        method="ff_ippo",
        num_envs=2,
        total_env_steps=64,
        ppo=PPOConfig(rollout_length=8, epochs=1, minibatches=1),
        keep_past=2,
        history_capture_env_steps=(2, 18),
    )
    assert config_from_dict(config_to_dict(base)) == base
    schedule = make_training_schedule(total_env_steps=64, num_envs=2)
    prepared: Any = SimpleNamespace(
        source_configs=SimpleNamespace(max_steps=jnp.asarray([8]))
    )
    resolved, options = _history_setup(base, schedule, prepared)
    assert options == {
        "keep_past": 2,
        "history_capture_capacity": 2,
        "minimum_capture_rounds": 8,
        "capture_interval_rounds": 0,
    }
    assert resolved.arrays.history_threshold_count is not None
    assert int(resolved.arrays.history_threshold_count) == 2
    # These distinct requested steps both round to the same publication.
    with pytest.raises(ValueError, match="0 rounds apart"):
        _history_setup(
            replace(base, history_capture_env_steps=(2, 4)), schedule, prepared
        )
    with pytest.raises(ValueError, match="at least 8"):
        _history_setup(
            replace(base, history_capture_env_steps=None, past_capture_interval=8),
            schedule,
            prepared,
        )
    _, recurring = _history_setup(
        replace(base, history_capture_env_steps=None, past_capture_interval=16),
        schedule,
        prepared,
    )
    assert recurring["capture_interval_rounds"] == 8
    assert recurring["history_capture_capacity"] == 4
    _, rounded = _history_setup(
        replace(base, history_capture_env_steps=None, past_capture_interval=15),
        schedule,
        prepared,
    )
    assert rounded["capture_interval_rounds"] == 8
    disabled, none = _history_setup(replace(base, keep_past=0), schedule, prepared)
    assert disabled.arrays.history_threshold_count is not None
    assert int(disabled.arrays.history_threshold_count) == 0
    assert none["history_capture_capacity"] == 0
    with pytest.raises(ValueError, match="not both"):
        replace(base, past_capture_interval=16)


def test_child_history_growth_preserves_named_member_statistics() -> None:
    from marl_battlegrounds.training.runner import _resize_member_statistics

    host: dict[str, Any] = {
        "member_completed": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 3, 4]],
        "member_score_sums": [[5, 4], [3, 3], [2, 6], [9, 8]],
        "last_member_completed": [[0, 0, 0], [0, 0, 0], [0, 0, 1], [1, 1, 1]],
        "last_member_score_sums": [[0, 0], [0, 0], [2, 6], [3, 2]],
        "sampled_exposure": {"by_opponent": [10, 20, 30, 40]},
        "member_length_sum": [1, 2, 3, 4],
        "last_member_length_sum": [0, 0, 1, 2],
        "ppo_exposure": {
            "policy_opponent": [10, 20, 30, 40],
            "value_opponent": [20, 30, 40, 50],
        },
    }
    _resize_member_statistics(host, old_capacity=1, new_capacity=3, new_rows=7)
    assert host["member_completed"] == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
        [0, 0, 0],
        [2, 3, 4],
        [0, 0, 0],
    ]
    assert host["member_score_sums"][5:] == [[9, 8], [0, 0]]
    assert host["last_member_completed"][5:] == [[1, 1, 1], [0, 0, 0]]
    assert host["last_member_score_sums"][5:] == [[3, 2], [0, 0]]
    assert host["sampled_exposure"]["by_opponent"] == [10, 20, 30, 0, 0, 40, 0]
    assert host["member_length_sum"] == [1, 2, 3, 0, 0, 4, 0]
    assert host["last_member_length_sum"] == [0, 0, 1, 0, 0, 2, 0]
    assert host["ppo_exposure"]["policy_opponent"] == [10, 20, 30, 0, 0, 40, 0]
    assert host["ppo_exposure"]["value_opponent"] == [20, 30, 40, 0, 0, 50, 0]


@pytest.mark.parametrize("recording", [False, True])
def test_named_population_callback_append_and_exact_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording: bool
) -> None:
    from tests.helpers.training_continuation_helpers import capture_runs, fixed_source
    from tests.helpers.training_learner_helpers import equal

    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import checkpoints, runner

    fixed_source(monkeypatch, "ff_ippo")
    starts, ends = capture_runs(monkeypatch)
    config = TrainConfig(
        method="ff_ippo",
        num_envs=4,
        total_env_steps=16,
        keep_past=0,
        opponents={"self": 0.6, "past": 0.2, "random_friend": 0.2},
        ppo=PPOConfig(rollout_length=2, epochs=1),
        checkpoint_interval_updates=1,
        recording=recording,
        metrics="none",
        verbose=False,
    )
    seen: list[int] = []

    def choose(statistics: dict[str, Any], steps: int) -> dict[str, Any]:
        seen.append(steps)
        assert {row["name"] for row in statistics["members"]} >= {
            "self",
            "random_friend",
        }
        return {"opponents": ["random_friend", "self", "self"]}

    parent = runner.train(
        config,
        output_dir=tmp_path / "parent",
        opponents={"random_friend": "random"},
        matchmaking=choose,
    )
    assert seen == [0, 8]
    details = checkpoints.read_checkpoint_details(parent.final_checkpoint)
    assert details["metadata"]["opponent_selection"] == [
        "random_friend",
        "self",
        "self",
    ]
    assert details["collection"]["opponent_members"][0]["reference"] == "random"
    child = runner.extend_training(
        parent.final_checkpoint,
        additional_env_steps=8,
        output_dir=tmp_path / "child",
        changes={"opponents": ["new_friend", "random_friend"]},
        opponents={"new_friend": "tdm-alpha"},
    )
    child_collection, child_start = starts[child.run_dir]
    assert child_collection.opponent_names == ("random_friend", "new_friend")
    equal(child_start.carry.state, ends[parent.run_dir].carry.state)
    before = ends[child.run_dir]
    resumed = runner.train(resume_from=child.final_checkpoint)
    equal(ends[resumed.run_dir], before)
    saved = checkpoints.read_checkpoint_details(resumed.final_checkpoint)
    assert [row["reference"] for row in saved["collection"]["opponent_members"]] == [
        "random",
        "tdm-alpha",
    ]


@pytest.mark.parametrize("method", ["ff_ippo", "qmix", "pqn_vdn"])
def test_partner_population_append_preserves_games_and_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: Literal["ff_ippo", "qmix", "pqn_vdn"],
) -> None:
    from tests.helpers.training_continuation_helpers import capture_runs, fixed_source
    from tests.helpers.training_learner_helpers import equal

    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.baselines.pqn import PQNConfig
    from marl_battlegrounds.baselines.qmix import QMIXConfig
    from marl_battlegrounds.training import checkpoints, runner

    fixed_source(monkeypatch, method)
    starts, ends = capture_runs(monkeypatch)
    drawn = method == "ff_ippo"
    parent = runner.train(
        TrainConfig(
            method=method,
            num_envs=4,
            total_env_steps=24,
            keep_past=0,
            learner_slots={(2, 0): 3.0, (1,): 1.0} if drawn else (0, 2),
            partners={"friend": 1.0},
            validation_partners={"unfamiliar_friend": "tdm-beta"},
            validation_partner_labels={"unfamiliar_friend": "held_out"},
            ppo=PPOConfig(rollout_length=2, epochs=1)
            if method == "ff_ippo"
            else PPOConfig(),
            qmix=QMIXConfig(
                rollout_length=2,
                buffer_size=4,
                min_buffer_size=2,
                sample_sequence_length=2,
                sample_batch_size=2,
                epochs=1,
            )
            if method == "qmix"
            else None,
            pqn=PQNConfig(
                rollout_length=2,
                memory_window=1,
                epochs=1,
                num_minibatches=1,
                lr_linear_decay=False,
            )
            if method == "pqn_vdn"
            else None,
            checkpoint_interval_updates=1,
            recording=method == "ff_ippo",
            metrics="none",
            verbose=False,
        ),
        partners={"friend": "random"},
        output_dir=tmp_path / "parent",
    )
    saved = checkpoints.read_checkpoint_details(parent.final_checkpoint)
    equal_rows = [{"slots": [0, 2], "weight": 1.0}, {"slots": [1], "weight": 1.0}]
    assert saved["collection"]["learner_slots"] == (
        [{"slots": [0, 2], "weight": 3.0}, {"slots": [1], "weight": 1.0}]
        if drawn
        else [0, 2]
    )
    deployment = saved["metadata"]["validation_deployment"]
    assert deployment["learner_slots"] == (equal_rows if drawn else [0, 2])
    assert saved["collection"]["partner_members"][0]["reference"] == "random"
    assert [
        member["label"]
        for member in saved["metadata"]["validation_deployment"]["partners"]
    ] == ["familiar", "held_out"]
    assert saved["metadata"]["used_partner_members"][0]["name"] == "friend"
    child = runner.extend_training(
        parent.final_checkpoint,
        additional_env_steps=8,
        output_dir=tmp_path / "child",
        changes={"partners": ["new_friend", "friend"]},
        partners={"new_friend": "tdm-alpha"},
    )
    collection, boundary = starts[child.run_dir]
    assert collection.partner_names == ("friend", "new_friend")
    equal(boundary.carry.state, ends[parent.run_dir].carry.state)
    equal(
        boundary.carry.partner_values[0].members[0],
        ends[parent.run_dir].carry.partner_values[0].members[0],
    )
    for old, new in zip(
        ends[parent.run_dir].carry.partner_selection,
        boundary.carry.partner_selection,
        strict=True,
    ):
        equal(old.choices, new.choices)
        equal(old.game_starts, new.game_starts)
    if method == "qmix":
        equal(boundary.replay, ends[parent.run_dir].replay)
    elif method == "pqn_vdn":
        equal(boundary.recent, ends[parent.run_dir].recent)
    details = checkpoints.read_checkpoint_details(child.final_checkpoint)
    assert details["metadata"]["partner_selection"] == ["new_friend", "friend"]
    assert [
        row["name"] for row in details["metadata"]["validation_deployment"]["partners"]
    ] == ["friend", "new_friend", "unfamiliar_friend"]
    expected = ends[child.run_dir]
    resumed = runner.train(resume_from=child.final_checkpoint)
    assert resumed.completed_env_steps == 32
    equal(ends[child.run_dir], expected)


@pytest.mark.parametrize("choice", [{}, {"partners": {"friend": 1.0}}])
def test_partner_only_matchmaking_keeps_legacy_pinned_opponents(
    monkeypatch: pytest.MonkeyPatch, choice: dict[str, Any]
) -> None:
    from types import SimpleNamespace
    from typing import NamedTuple, cast

    from marl_battlegrounds.training import collection, runner

    class State(NamedTuple):
        carry: object

    execution = object.__new__(runner._Run)
    execution.collection = cast(
        Any, SimpleNamespace(pinned_opponent_share=0.1, partner_records=())
    )
    original_carry = object()
    changed_carry = object()
    execution.state = State(original_carry)
    execution.host = {"env_steps": 8}

    def choose(_stats: dict[str, Any], _steps: int) -> dict[str, Any]:
        return choice

    def statistics(_self: runner._Run) -> list[dict[str, Any]]:
        return []

    execution.matchmaking = choose
    monkeypatch.setattr(runner._Run, "_member_statistics", statistics)
    selections: list[object] = []

    def partners(
        owner: object, carry: object, *, selection: object
    ) -> tuple[object, object]:
        assert owner is execution.collection and carry is original_carry
        selections.append(selection)
        return owner, changed_carry

    monkeypatch.setattr(collection, "update_partner_selection", partners)
    # Leave the real opponent helper installed: it rejects this legacy pin.
    execution._choose_next_games()
    assert selections == [choice.get("partners")]
    assert execution.state.carry is changed_carry
    assert execution.collection.pinned_opponent_share == 0.1


def test_matchmaking_cannot_mutate_frozen_member_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from typing import NamedTuple, cast

    from marl_battlegrounds.training import collection, runner

    class State(NamedTuple):
        carry: object

    partner = {"name": "friend", "evidence": {"actor_id": "frozen_partner"}}
    opponent = {"name": "rival", "evidence": {"actor_id": "frozen_opponent"}}
    execution = object.__new__(runner._Run)
    execution.collection = cast(Any, SimpleNamespace(partner_records=(partner,)))
    execution.state = State(object())
    execution.host = {"env_steps": 8}

    def choose(stats: dict[str, Any], _steps: int) -> dict[str, object]:
        stats["partners"][0].pop("name")
        stats["partners"][0]["evidence"]["actor_id"] = "changed_partner"
        stats["members"][0]["evidence"]["actor_id"] = "changed_opponent"
        return {}

    def statistics(_self: runner._Run) -> list[dict[str, Any]]:
        return [{**opponent}]

    def partners(
        owner: object, carry: object, *, selection: object
    ) -> tuple[object, object]:
        return owner, carry

    execution.matchmaking = choose
    monkeypatch.setattr(runner._Run, "_member_statistics", statistics)
    monkeypatch.setattr(collection, "update_partner_selection", partners)
    execution._choose_next_games()
    assert partner == {"name": "friend", "evidence": {"actor_id": "frozen_partner"}}
    assert opponent == {"name": "rival", "evidence": {"actor_id": "frozen_opponent"}}


def test_eleven_member_pool_relocates_resumes_and_rejects_changed_actor_before_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from collections import Counter

    import jax
    from tests.helpers.training_continuation_helpers import fixed_source

    from marl_battlegrounds.baselines.ppo import PPOConfig, initialize_ppo
    from marl_battlegrounds.training import checkpoints, runner

    fixed_source(monkeypatch, "ff_ippo")
    actors = tmp_path / "actors"
    actors.mkdir()
    bindings: dict[str, str] = {}
    inference_ids: set[str] = set()
    for seed in range(8):
        path = checkpoints.export_system(
            initialize_ppo(jax.random.key(seed), method="ff_ippo").actor_params,
            actors / f"actor-{seed}",
            metadata={
                "run_id": f"software-actor-{seed}",
                "seed": seed,
                "env_steps": 0,
                "checkpoint_id": f"{seed:064x}",
            },
            spawn_frame="left",
            method="ff_ippo",
        )
        bindings[f"model_{seed}"] = str(path)
        inference_ids.add(checkpoints.artifact_identity(path)["actor_digest"])
    assert len(inference_ids) == 8
    bindings.update({name: name for name in ("tdm-alpha", "tdm-beta", "tdm-gamma")})
    weights = {"self": 0.6, "past": 0.2, **{name: 0.2 / 11 for name in bindings}}
    config = TrainConfig(
        method="ff_ippo",
        num_envs=4,
        total_env_steps=8,
        keep_past=0,
        opponents=weights,
        ppo=PPOConfig(rollout_length=2, epochs=1),
        checkpoint_interval_updates=1,
        metrics="none",
        verbose=False,
    )
    loads: list[str] = []
    load = checkpoints.load_system

    def load_once(path: str | Path) -> object:
        loads.append(str(path))
        return load(path)

    monkeypatch.setattr(checkpoints, "load_system", load_once)
    parent = runner.train(config, output_dir=tmp_path / "parent", opponents=bindings)
    rows = checkpoints.read_checkpoint_details(parent.final_checkpoint)["collection"][
        "opponent_members"
    ]
    assert [row["name"] for row in rows] == list(bindings)
    assert len(rows) == 11
    assert Counter(loads) == {str(actors / f"actor-{seed}"): 1 for seed in range(8)}
    moved = tmp_path / "relocated actors"
    actors.rename(moved)
    replacements = {
        name: str(moved / Path(ref).name) if name.startswith("model_") else ref
        for name, ref in bindings.items()
    }
    loads.clear()
    resumed = runner.train(resume_from=parent.final_checkpoint, opponents=replacements)
    assert resumed.completed_env_steps == 8
    assert Counter(loads) == {str(moved / f"actor-{seed}"): 1 for seed in range(8)}
    before = {
        str(path.relative_to(parent.run_dir)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in parent.run_dir.rglob("*")
        if path.is_file()
    }
    wrong = {**replacements, "model_0": replacements["model_1"]}
    with pytest.raises(ValueError, match=r"Checkpoint .* differs"):
        runner.train(resume_from=parent.final_checkpoint, opponents=wrong)
    after = {
        str(path.relative_to(parent.run_dir)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in parent.run_dir.rglob("*")
        if path.is_file()
    }
    assert before == after
    child = runner.extend_training(
        parent.final_checkpoint,
        additional_env_steps=8,
        output_dir=tmp_path / "child",
        opponents=replacements,
    )
    saved = checkpoints.read_checkpoint_details(child.final_checkpoint)["collection"][
        "opponent_members"
    ]
    assert [row["reference"] for row in saved] == list(replacements.values())
    assert [row["input_identity"] for row in saved] == [
        row["input_identity"] for row in rows
    ]
    assert [row["evidence"] for row in saved] == [row["evidence"] for row in rows]


@pytest.mark.parametrize("failure", ["none", "append", "callback"])
def test_component_window_commits_only_after_saved_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from types import SimpleNamespace
    from typing import NamedTuple, cast

    import jax.numpy as jnp

    from marl_battlegrounds.training import runner
    from marl_battlegrounds.training.shaping import _RewardTotals

    class Carry(NamedTuple):
        reward_totals: _RewardTotals

    class State(NamedTuple):
        carry: Carry

    totals = _RewardTotals(
        jnp.asarray([[0.4]], jnp.float32),
        jnp.asarray([[0.2]], jnp.float32),
        jnp.asarray([2], jnp.int32),
        jnp.asarray([2], jnp.int32),
        jnp.asarray([[2, 0, 0, 0, 0]], jnp.int32),
    )
    execution = object.__new__(runner._Run)
    execution.root = tmp_path
    execution.state = State(Carry(totals))
    execution.collection = cast(Any, SimpleNamespace(reward_component_keys=("part",)))
    execution.metadata = {"run_id": "fixed"}
    execution.host = {}
    observed: list[dict[str, Any]] = []

    def statistics(self: runner._Run, **kwargs: object) -> list[object]:
        return []

    def logger(row: dict[str, Any]) -> None:
        observed.append(row)
        assert execution.host["collected_reward_components"]["real_transitions"] == 2
        assert (
            int(cast(_RewardTotals, execution.state.carry.reward_totals).transitions[0])
            == 0
        )
        if failure == "callback":
            raise LookupError("Logger failed")

    def fail_append(*args: object, **kwargs: object) -> None:
        raise OSError("Disk full")

    monkeypatch.setattr(runner._Run, "_member_statistics", statistics)
    execution.on_update = logger
    if failure == "append":
        monkeypatch.setattr(runner, "append_jsonl", fail_append)
    summary = SimpleNamespace(custom_reward_sum=None)
    if failure == "none":
        execution._write_update({"env_steps": 2}, summary)
    else:
        with pytest.raises(OSError if failure == "append" else RuntimeError):
            execution._write_update({"env_steps": 2}, summary)
    if failure == "append":
        assert execution.state.carry.reward_totals is totals
        assert execution.host == {} and observed == []
        assert not (tmp_path / "training_updates.jsonl").exists()
    else:
        saved = json.loads((tmp_path / "training_updates.jsonl").read_text())
        assert saved["collected_reward_components"]["real_transitions"] == 2
        assert (
            execution.host["collected_reward_components"]
            == saved["collected_reward_components"]
        )
        assert int(execution.state.carry.reward_totals.transitions[0]) == 0
        assert len(observed) == 1


def test_exposure_snapshot_save_failure_recovery_keeps_failed_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import checkpoints, runner
    from marl_battlegrounds.training._run_io import read_run_events, run_lock
    from marl_battlegrounds.training.analysis import _exposure_history

    identity = checkpoints.runtime_identity()
    monkeypatch.setattr(checkpoints, "runtime_identity", lambda: identity)
    save = checkpoints.save_checkpoint
    owners: list[runner._Run] = []
    initialize = runner._Run.__init__

    def remember(owner: runner._Run, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        initialize(owner, *args, **kwargs)
        owners.append(owner)

    monkeypatch.setattr(runner._Run, "__init__", remember)

    def fail_final(*args: Any, **kwargs: Any) -> Path:  # noqa: ANN401
        if kwargs["metadata"]["host_state"]["env_steps"] == 8:
            raise OSError("Injected failure after exposure append, before publication")
        return save(*args, **kwargs)

    monkeypatch.setattr(checkpoints, "save_checkpoint", fail_final)
    config = TrainConfig(
        method="ff_ippo",
        keep_past=1,
        history_capture_env_steps=(8,),
        num_envs=4,
        total_env_steps=8,
        ppo=PPOConfig(rollout_length=2, epochs=1),
        metrics="none",
        verbose=False,
    )
    with pytest.raises(OSError, match="after exposure append"):
        runner.train(config, output_dir=tmp_path)
    before = read_run_events(tmp_path / "run_events.jsonl")
    raw = (tmp_path / "run_events.jsonl").read_bytes()
    assert [
        event["actual_env_steps"]
        for event in before
        if event["event"] == "exposure_snapshot"
    ] == [0, 8]
    rows = _exposure_history(tmp_path)
    assert {row["actual_env_steps"] for row in rows if row["accepted"]} == {0}
    assert {row["actual_env_steps"] for row in rows if not row["accepted"]} == {8}
    pointer = json.loads((tmp_path / "latest_checkpoint.json").read_text())
    checkpoint = tmp_path / pointer["relative_path"]
    assert (
        checkpoints.read_checkpoint_description(checkpoint)["counters"]["env_steps"]
        == 0
    )
    from uuid import uuid4

    from tests.training.test_training_checkpoint_writes import _abandoned

    pending, receipt, record = _abandoned(tmp_path / "checkpoints")
    record["writer"]["boot_id"] = str(uuid4())
    checkpoints._atomic_json(receipt, record)
    unknown = tmp_path / "checkpoints" / ".pending-unknown"
    unknown.mkdir()
    (unknown / "keep").write_bytes(b"Unowned data")
    # A damaged input must fail before recovery removes even a dead write.
    details = checkpoints.read_checkpoint_description(checkpoint)
    payload = checkpoint / next(iter(details["files"]))
    contents = payload.read_bytes()
    payload.write_bytes(contents + b"corrupt")
    with pytest.raises(ValueError):
        runner.train(resume_from=checkpoint)
    assert pending.exists() and receipt.exists()
    assert (tmp_path / "run_events.jsonl").read_bytes() == raw
    payload.write_bytes(contents)
    monkeypatch.setattr(checkpoints, "save_checkpoint", save)
    restored = runner.train(resume_from=checkpoint)
    assert not pending.exists() and not receipt.exists()
    assert (unknown / "keep").read_bytes() == b"Unowned data"
    cleanup = [
        event
        for event in read_run_events(tmp_path / "run_events.jsonl")
        if event["event"] == "pending_write_cleanup"
    ]
    assert {event["status"] for event in cleanup} == {"removed", "preserved"}
    assert restored.completed_env_steps == 8
    assert (tmp_path / "run_events.jsonl").read_bytes().startswith(raw)
    after = read_run_events(tmp_path / "run_events.jsonl")
    snapshots = [event for event in after if event["event"] == "exposure_snapshot"]
    assert [event["actual_env_steps"] for event in snapshots] == [0, 8, 8]
    rows = _exposure_history(tmp_path)
    accepted = {row["event_id"] for row in rows if row["accepted"]}
    assert accepted == {snapshots[0]["event_id"], snapshots[2]["event_id"]}
    failed = [row for row in rows if not row["accepted"]]
    assert {row["event_id"] for row in failed} == {snapshots[1]["event_id"]}
    assert all(row["elapsed_seconds"] > 0 for row in failed)
    assert [
        event["event"]
        for event in after
        if event["event"] in ("attempt_failed", "attempt_complete")
    ] == [
        "attempt_failed",
        "attempt_complete",
    ]
    assert (tmp_path / "exposure_history.csv").is_file()

    saved = checkpoints.read_checkpoint_description(restored.final_checkpoint)
    capture = saved["metadata"]["host_state"]["past_copies"]["0"]
    actor_path = Path(capture["path"])
    actor = checkpoints.read_checkpoint_description(actor_path)
    assert capture["artifact_id"] == actor["checkpoint_id"]
    assert len(list((tmp_path / "past_copies").iterdir())) == 1
    # The replayed capture after rollback reused its original immutable export.
    payload = actor_path / next(iter(actor["files"]))
    previous = payload.read_bytes()
    payload.write_bytes(previous + b"damage")
    events_before = (tmp_path / "run_events.jsonl").read_bytes()
    updates_before = (tmp_path / "training_updates.jsonl").read_bytes()
    with pytest.raises(ValueError, match="Cannot verify saved history actor"):
        runner.train(resume_from=restored.final_checkpoint)
    assert (tmp_path / "run_events.jsonl").read_bytes() == events_before
    assert (tmp_path / "training_updates.jsonl").read_bytes() == updates_before
    payload.write_bytes(previous)

    legacy_owner = owners[-1]
    legacy_owner.host.pop("past_copies")
    legacy_owner.host.pop("past_copies_start_capture_id")
    with run_lock(tmp_path):
        legacy_checkpoint = legacy_owner.save()
    runner.train(resume_from=legacy_checkpoint)
    assert owners[-1].host["past_copies_start_capture_id"] == 1
    assert owners[-1].host["past_copies"] == {}
    with run_lock(tmp_path):
        saved_again = owners[-1].save()
    runner.train(resume_from=saved_again)
    assert owners[-1].host["past_copies_start_capture_id"] == 1
    assert owners[-1].host["past_copies"] == {}


def test_mid_run_routine_reports_run_off_critical_path_and_match_standalone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import marl_battlegrounds.training as training
    import marl_battlegrounds.training.analysis as analysis_module
    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import checkpoints, runner

    called_threads: list[tuple[int, str]] = []
    original_cached = analysis_module._analyze_run_cached
    owners: list[runner._Run] = []
    original_execute = runner._Run.execute

    def tracked_execute(self: runner._Run) -> training.TrainResult:
        owners.append(self)
        self.validation_steps = {8, 16}
        return original_execute(self)

    def tracked_cached(
        run_dir: Path,
        *,
        output_dir: Path,
        cache: Any = None,  # noqa: ANN401
    ) -> tuple[dict[str, Any], Any]:
        called_threads.append((len(called_threads), threading.current_thread().name))
        return original_cached(run_dir, output_dir=output_dir, cache=cache)

    def fake_validate(self: runner._Run, actor: Path, purpose: str) -> dict[str, Any]:
        del actor, purpose
        return {"task_id": f"task-{self.host['env_steps']}", "score": 0.5, "games": 0}

    monkeypatch.setattr(runner._Run, "execute", tracked_execute)
    monkeypatch.setattr(runner._Run, "validate", fake_validate)
    monkeypatch.setattr(analysis_module, "_analyze_run_cached", tracked_cached)

    config = TrainConfig(
        keep_past=0,
        num_envs=4,
        total_env_steps=16,
        seed=808,
        ppo=PPOConfig(rollout_length=2, epochs=1),
        checkpoint_interval_updates=2,
        validation_fractions=(0.5, 1.0),
        routine_seed_pairs=1,
        confirmation_seed_pairs=1,
        metrics="none",
        verbose=False,
    )
    run_dir = tmp_path / "run"
    result = runner.train(config, output_dir=run_dir)
    assert owners and owners[-1]._report_executor is None
    assert owners[-1]._report_future is None
    assert len(called_threads) >= 3
    # First call is the mid-run step-8 routine report, off the main thread.
    assert called_threads[0][1].startswith("marl-bgs-report")
    # Final routine report and finalization report run synchronously on MainThread.
    assert called_threads[-1][1] == threading.main_thread().name
    assert called_threads[-2][1] == threading.main_thread().name

    reference_dir = tmp_path / "reference"
    analysis_module.analyze([result.run_dir], output_dir=reference_dir)
    for name in (
        "learning_curve.csv",
        "validation_cells.csv",
        "exposure_history.csv",
        "learning_curves.png",
        "run_summary.md",
    ):
        assert (result.run_dir / name).read_bytes() == (
            reference_dir / name
        ).read_bytes(), f"Mismatch in {name}"

    # A planted error in the background worker must surface on the main thread
    # before step 16 saves; MainThread calls keep working so only the worker fails.
    def failing_cached(
        run_dir: Path,
        *,
        output_dir: Path,
        cache: Any = None,  # noqa: ANN401
    ) -> tuple[dict[str, Any], Any]:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("planted background report failure")
        return original_cached(run_dir, output_dir=output_dir, cache=cache)

    failing_dir = tmp_path / "failing"
    monkeypatch.setattr(analysis_module, "_analyze_run_cached", failing_cached)
    with pytest.raises(RuntimeError, match="planted background report failure"):
        runner.train(config, output_dir=failing_dir)
    assert owners[-1]._report_executor is None
    assert owners[-1]._report_future is None
    latest = json.loads((failing_dir / "latest_checkpoint.json").read_text())
    latest_details = checkpoints.read_checkpoint_description(
        failing_dir / latest["relative_path"]
    )
    assert latest_details["counters"]["env_steps"] == 8

    events = [
        json.loads(line)
        for line in (result.run_dir / "run_events.jsonl").read_text().splitlines()
        if json.loads(line).get("event") == "reports_written"
    ]
    assert any(
        event.get("background") is True and "worker_seconds" in event
        for event in events
    )


def _strip_run_volatile(value: Any, run_dir: Path) -> Any:  # noqa: ANN401
    from typing import cast

    prefix = str(run_dir)
    if isinstance(value, str):
        return value.replace(prefix, "<RUN>")
    if isinstance(value, list):
        items = cast(list[Any], value)
        return [_strip_run_volatile(item, run_dir) for item in items]
    if isinstance(value, dict):
        mapping = cast(dict[str, Any], value)
        skip = {
            "attempt_id",
            "run_id",
            "seconds",
            "timestamp",
            "started_at",
            "completed_at",
            "created_at",
            "updated_at",
            "recording_token",
            "event_id",
            "checkpoint_id",
            "task_id",
            "pass_paths",
            "artifact_id",
            "path",
        }
        return {
            key: _strip_run_volatile(item, run_dir)
            for key, item in mapping.items()
            if key not in skip and not key.endswith("_seconds")
        }
    return value


@pytest.mark.parametrize("case", ("plain", "matchmaking", "reward_parts", "keep_past"))
def test_async_collection_matches_sync_and_rejects_planted_failure(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jax.numpy as jnp

    import marl_battlegrounds.training.collection as collection_module
    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import checkpoints, runner

    extra: dict[str, Any] = {}
    num_envs = 4
    rollout_length = 2
    total_env_steps = 24
    if case == "matchmaking":
        extra["opponents"] = {"self": 0.5, "tdm-alpha": 0.5}
    elif case == "reward_parts":
        extra["reward"] = (
            "marl_battlegrounds.training.reward_recipes:combat_support_reward"
        )
    elif case == "keep_past":
        # 6 blocks of 104 ticks (624 ticks total) on 2 tiny 1v1 games: block 1
        # captures snapshot 0 (clearing cached member records), tick 300 starts
        # games against snapshot 0, and tick 600 completes them in block 6.
        num_envs = 2
        rollout_length = 104
        total_env_steps = 1248
        extra["keep_past"] = 2
        extra["history_capture_env_steps"] = (208,)
        extra["opponents"] = {"past": 1.0}
        extra["curriculum"] = [{"share": 1.0, "maps": [0], "team_size": 1}]

    config = TrainConfig(
        keep_past=extra.pop("keep_past", 0),
        num_envs=num_envs,
        total_env_steps=total_env_steps,
        seed=909,
        ppo=PPOConfig(
            rollout_length=rollout_length,
            epochs=1,
            minibatches=1 if case == "keep_past" else 2,
            groups=1 if case == "keep_past" else 2,
        ),
        checkpoint_interval_updates=10,
        validation_opponents=("tdm-alpha",),
        validation_fractions=(1.0,),
        routine_seed_pairs=1,
        confirmation_seed_pairs=1,
        metrics="none",
        verbose=False,
        **extra,
    )

    def make_matchmaking(steps_log: list[int]) -> Any:  # noqa: ANN401
        if case != "matchmaking":
            return None

        def rule(stats: dict[str, Any], env_steps: int) -> dict[str, Any]:
            del stats
            steps_log.append(env_steps)
            weight = 0.75 if (env_steps // 8) % 2 == 0 else 0.25
            return {"opponents": {"self": weight, "tdm-alpha": 1.0 - weight}}

        return rule

    member_stat_record_calls = 0
    write_record_calls = 0
    in_member_stats = 0
    in_write = 0
    original_write = runner._Run._write_update
    original_member_stats = runner._Run._member_statistics
    original_records = collection_module.opponent_member_records

    def tracked_write(
        self: runner._Run,
        row: dict[str, Any],
        summary: Any,  # noqa: ANN401
    ) -> None:
        nonlocal in_write
        in_write += 1
        try:
            original_write(self, row, summary)
        finally:
            in_write -= 1

    def tracked_member_stats(
        self: runner._Run, *, completed_only: bool = False
    ) -> list[dict[str, Any]]:
        nonlocal in_member_stats
        in_member_stats += 1
        try:
            return original_member_stats(self, completed_only=completed_only)
        finally:
            in_member_stats -= 1

    def tracked_records(
        collection: Any,  # noqa: ANN401
        carry: Any,  # noqa: ANN401
    ) -> list[dict[str, Any]]:
        nonlocal member_stat_record_calls, write_record_calls
        if in_member_stats:
            member_stat_record_calls += 1
        if in_write:
            write_record_calls += 1
        return original_records(collection, carry)

    async_steps: list[int] = []
    with monkeypatch.context() as tracked:
        tracked.setattr(runner._Run, "_write_update", tracked_write)
        tracked.setattr(runner._Run, "_member_statistics", tracked_member_stats)
        tracked.setattr(collection_module, "opponent_member_records", tracked_records)
        async_result = runner.train(
            config,
            output_dir=tmp_path / "async",
            matchmaking=make_matchmaking(async_steps),
        )

    if case == "plain":
        # Lazy cache fills once in _member_statistics; _write_update reuses it.
        assert member_stat_record_calls == 1
        assert write_record_calls == 0

    def sync_mode(self: runner._Run) -> bool:
        del self
        return False

    def uncached_member_stats(
        self: runner._Run, *, completed_only: bool = False
    ) -> list[dict[str, Any]]:
        self._member_records = None
        return original_member_stats(self, completed_only=completed_only)

    sync_steps: list[int] = []
    with monkeypatch.context() as sync_only:
        sync_only.setattr(runner._Run, "_can_async_collect", sync_mode)
        if case == "keep_past":
            sync_only.setattr(runner._Run, "_member_statistics", uncached_member_stats)
        sync_result = runner.train(
            config,
            output_dir=tmp_path / "sync",
            matchmaking=make_matchmaking(sync_steps),
        )

    if case == "matchmaking":
        assert async_steps == sync_steps == [0, 8, 16]

    assert (
        checkpoints.artifact_identity(async_result.final_actor)["actor_digest"]
        == checkpoints.artifact_identity(sync_result.final_actor)["actor_digest"]
    )
    async_rows = [
        _strip_run_volatile(json.loads(line), async_result.run_dir)
        for line in (async_result.run_dir / "training_updates.jsonl")
        .read_text()
        .splitlines()
    ]
    sync_rows = [
        _strip_run_volatile(json.loads(line), sync_result.run_dir)
        for line in (sync_result.run_dir / "training_updates.jsonl")
        .read_text()
        .splitlines()
    ]
    expected_blocks = total_env_steps // (num_envs * rollout_length)
    assert len(async_rows) == len(sync_rows) == expected_blocks
    assert async_rows == sync_rows

    if case == "keep_past":
        past_completed = [
            member["cumulative"]["completed_games"]
            for row in async_rows
            for member in row["opponent_results"]
            if member.get("kind") == "past"
        ]
        assert past_completed and max(past_completed) > 0

    assert _strip_run_volatile(
        json.loads((async_result.run_dir / "exposure.json").read_text()),
        async_result.run_dir,
    ) == _strip_run_volatile(
        json.loads((sync_result.run_dir / "exposure.json").read_text()),
        sync_result.run_dir,
    )
    assert _strip_run_volatile(
        json.loads((async_result.run_dir / "validation_results.json").read_text()),
        async_result.run_dir,
    ) == _strip_run_volatile(
        json.loads((sync_result.run_dir / "validation_results.json").read_text()),
        sync_result.run_dir,
    )

    if case != "plain":
        return

    # A planted collection error on the second block must stop before accept.
    original_async = collection_module._dispatch_compiled_rollout
    dispatch_count = 0

    def failing_second_rollout(
        collection: Any,  # noqa: ANN401
        carry: Any,  # noqa: ANN401
        *,
        length: int = 128,
    ) -> tuple[Any, Any, Any]:
        nonlocal dispatch_count
        dispatch_count += 1
        next_carry, rollout, failed = original_async(collection, carry, length=length)
        if dispatch_count == 2:
            # Only the collected carry holds this error, so the message shows
            # which carry the runner read again.
            state = next_carry.state
            lifecycle = state.lifecycle_error.at[0].set(True)
            next_carry = next_carry._replace(
                state=state._replace(lifecycle_error=lifecycle)
            )
            return next_carry, rollout, jnp.bool_(True)
        return next_carry, rollout, failed

    with monkeypatch.context() as planted:
        planted.setattr(
            collection_module, "_dispatch_compiled_rollout", failing_second_rollout
        )
        failed_dir = tmp_path / "planted-fail"
        with pytest.raises(
            ValueError,
            match="opponent error: lifecycle error in 1 of ",
        ):
            runner.train(config, output_dir=failed_dir)
    rows = (failed_dir / "training_updates.jsonl").read_text().splitlines()
    assert len(rows) == 1
    status = json.loads((failed_dir / "status.json").read_text())
    assert status["status"] == "failed"
    assert status["completed_updates"] == 1
