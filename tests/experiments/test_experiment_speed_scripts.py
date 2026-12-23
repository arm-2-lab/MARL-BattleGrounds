"""The two timing scripts of scripts/paper_experiments/speed.

measure_simulator's rows leave out the warm-up call and count every game's ticks, and a
real pair of games restarts inside the loop, whose observations are read; the CSV file
keeps one header over several processes, and a card without enough memory leaves one row
that says so. measure_training reads the seconds and the game steps from the run's own
records, so QMIX's shorter and PQN-VDN's uneven updates count as they are; its self-play
and paper opponents reach train as the launch files name them; and a whole run's time is
its first part's, scaled, with every check counted once.
"""

import csv
import importlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import pytest

SCRIPTS = Path(__file__).parents[2] / "scripts" / "paper_experiments" / "speed"
METHODS = ("mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac", "qmix", "pqn_vdn")


@pytest.fixture(name="scripts")
def load_scripts(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    for name in ("measure_simulator", "measure_training"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    simulator = importlib.import_module("measure_simulator")
    return simulator, importlib.import_module("measure_training")


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def test_simulator_rows_leave_out_the_warm_up(
    scripts: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    simulator, _ = scripts
    calls: list[int] = []

    def play(state: jax.Array, _: jax.Array) -> tuple[jax.Array, jax.Array]:
        return state + 1, state.sum()

    def build(games: int, ticks: int, seed: int) -> tuple[Any, Any]:
        del seed
        calls.append(ticks)
        return play, jnp.zeros((games, 3), jnp.int32)

    monkeypatch.setattr(simulator, "build_play", build)
    rows = simulator.measure(4, 7, 3, 0)
    assert calls == [7]
    assert [row["call"] for row in rows] == [1, 2, 3]
    assert {row["game_steps"] for row in rows} == {28}
    assert {row["state_bytes_per_game"] for row in rows} == {12}


def test_finished_games_restart_on_new_maps(scripts: tuple[Any, Any]) -> None:
    simulator, _ = scripts
    play, state = simulator.build_play(2, 301, 0)
    late, seen = cast(Any, jax.jit(play)(state, jax.random.key(1)))
    assert jax.tree.structure(late) == jax.tree.structure(state)
    assert (late.reset_generation >= 1).all() and not late.done.done.any()
    assert jnp.isfinite(seen) and seen != 0


def test_file_keeps_one_header_and_out_of_memory_rows(
    scripts: tuple[Any, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    simulator, _ = scripts
    output = tmp_path / "new" / "speed.csv"
    row = {"program": "simulator", "method": "random", "games": 8, "game_steps": 80}
    simulator.write_rows(
        output, [row | {"seconds": text, "note": ""} for text in ("1", "2", "40")]
    )
    assert "40 game steps per second" in capsys.readouterr().out

    def fail(*_: int) -> None:
        raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate")

    monkeypatch.setattr(simulator, "measure", fail)
    monkeypatch.setattr(sys, "argv", ["measure_simulator.py", "64", str(output)])
    simulator.main()
    saved = read(output)
    assert [entry["games"] for entry in saved] == ["8", "8", "8", "64"]
    assert saved[-1]["note"] == "out of memory" and not saved[-1]["seconds"]
    monkeypatch.setattr(sys, "argv", ["measure_simulator.py", "7", str(output)])
    with pytest.raises(SystemExit):
        simulator.main()


def test_other_errors_are_not_hidden(
    scripts: tuple[Any, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        raise ValueError("wrong map")

    for script, words in zip(
        scripts, (["8"], ["mappo", "8", "--run-dir", "x"]), strict=True
    ):
        monkeypatch.setattr(script, "measure", fail)
        monkeypatch.setattr(sys, "argv", ["x", *words, str(tmp_path / "speed.csv")])
        with pytest.raises(ValueError, match="wrong map"):
            script.main()
    assert not (tmp_path / "speed.csv").exists()


@pytest.mark.parametrize(
    ("method", "games", "total", "played"),
    [
        ("mappo", 8, 8 * 32 * 4, [256, 512, 768, 1024]),
        ("qmix", 768, 768 * 32 * 4, [24576, 49152, 73728, 98304]),
        ("pqn_vdn", 768, 768 * 128 * 4, [98304, 101376, 199680, 297984]),
    ],
)
def test_training_rows_come_from_the_runs_records(
    scripts: tuple[Any, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    games: int,
    total: int,
    played: list[int],
) -> None:
    _, trainer = scripts
    seen: list[Any] = []

    def train(config: object, *, output_dir: Path, opponents: object) -> None:
        seen.append((config, opponents))
        output_dir.mkdir()
        lines = [
            json.dumps({"env_steps": steps, "collection_update_seconds": index + 0.5})
            for index, steps in enumerate(played)
        ]
        (output_dir / "training_updates.jsonl").write_text("\n".join(lines))
        memory = {"jax_allocator": None, "process_peak_ram_bytes": 5}
        (output_dir / "status.json").write_text(json.dumps({"memory": memory}))

    monkeypatch.setattr(trainer.training, "train", train)
    rows = trainer.measure(method, games, "self", 4, 1, tmp_path / "run")
    assert [row["game_steps"] for row in rows] == [
        now - before for before, now in itertools.pairwise(played)
    ]
    assert [row["seconds"] for row in rows] == ["1.5000", "2.5000", "3.5000"]
    assert {row["compile_seconds"] for row in rows} == {"0.5"}
    ((config, opponents),) = seen
    assert (config.num_envs, config.total_env_steps) == (games, total)
    assert opponents is None and dict(config.opponents) == {"self": 1.0}
    assert config.keep_past == 0


@pytest.mark.parametrize("method", [*METHODS, "pqn_iql"])
def test_paper_opponents_are_the_launch_files(
    scripts: tuple[Any, Any], method: str
) -> None:
    _, trainer = scripts
    shares, released, panel = trainer.paper_opponents(method)
    total = sum(shares.values())
    bots = sum(share for name, share in shares.items() if name.startswith("tdm-"))
    teams = sum(shares[name] for name in released)
    assert [round(100 * part / total) for part in (shares["self"], shares["past"])] == [
        60,
        20,
    ]
    assert (round(100 * teams / total), round(100 * bots / total)) == (15, 5)
    assert len(released) == len(panel) == 6
    names = [*released.values(), *panel]
    assert all(name.startswith("MARL-BattleGrounds/") for name in names)


def write_records(folder: Path, name: str, records: list[dict[str, object]]) -> None:
    (folder / name).write_text("".join(json.dumps(row) + "\n" for row in records))


def test_whole_run_is_scaled_from_its_first_part(
    scripts: tuple[Any, Any], tmp_path: Path
) -> None:
    _, trainer = scripts
    tuned = trainer.training.tuned_config("mappo")
    # Update 1 ends at 100 s, updates 2 and 3 still compile for 60 s each, and 100
    # updates of 2 s follow. Checks of 6 s and 8 s lie inside and one of 7 s follows the
    # last update; the check at step 0 is part of the start and replays do not count.
    updates: list[dict[str, object]] = []
    events: list[dict[str, object]] = []

    def check(begin: float, seconds: float, purpose: str = "routine") -> float:
        task = {"event": "validation_task", "purpose": purpose, "wall_seconds": begin}
        done = [begin + seconds - 0.5, begin + seconds]
        events.append(task)
        events.extend(
            {"event": "validation_complete", "wall_seconds": now} for now in done
        )
        return begin + seconds

    events.append({"event": "an event without a time"})
    check(20.0, 50.0)
    clock = 100.0
    lengths = {40: 6.0, 80: 8.0, 103: 7.0}
    for update in range(1, 104):
        clock += {1: 0.0, 2: 60.0, 3: 60.0}.get(update, 2.0)
        updates.append({"env_steps": update * 16384, "wall_seconds": clock})
        if update in lengths:
            clock = check(clock, lengths[update])
    check(clock, 90.0, "confirmation")
    write_records(tmp_path, "training_updates.jsonl", updates)
    write_records(tmp_path, "run_events.jsonl", events)
    whole = 220 + 2.0 * (250675200 / 16384 - 3) + (33 + 6) * 7.0
    assert trainer.full_run_seconds(tmp_path, tuned, 2) == pytest.approx(whole)


def test_full_run_keeps_the_papers_saves_and_checks(
    scripts: tuple[Any, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    simulator, trainer = scripts
    seen: list[Any] = []

    def train(config: object, *, output_dir: Path, opponents: object) -> None:
        seen.append((config, opponents))
        output_dir.mkdir()
        write_records(
            output_dir,
            "training_updates.jsonl",
            [
                {
                    "env_steps": 16384 * number,
                    "collection_update_seconds": 1.0,
                    "wall_seconds": 10.0 * number,
                }
                for number in range(1, 5)
            ],
        )
        write_records(
            output_dir,
            "run_events.jsonl",
            [
                {
                    "event": "validation_task",
                    "purpose": "routine",
                    "wall_seconds": 20.0,
                },
                {"event": "validation_complete", "wall_seconds": 25.0},
            ],
        )
        memory = {"jax_allocator": None, "process_peak_ram_bytes": 5}
        write_records(output_dir, "status.json", [{"memory": memory}])

    monkeypatch.setattr(trainer.training, "train", train)
    rows = trainer.measure("happo", 512, "paper", 4, 1, tmp_path / "run", True)
    tuned = trainer.training.tuned_config("happo")
    ((config, opponents),) = seen
    for name in (
        "checkpoint_interval_updates",
        "keep_past",
        "past_capture_interval",
        "validation_maps",
        "routine_seed_pairs",
        "confirmation_seed_pairs",
    ):
        assert getattr(config, name) == getattr(tuned, name)
    assert len(opponents) == len(config.validation_opponents) == 6
    assert [row["program"] for row in rows] == ["training, paper"] * 3 + [
        "full run, computed"
    ]
    assert rows[-1]["game_steps"] == 250675200
    simulator.write_rows(tmp_path / "speed.csv", rows)
    assert len(read(tmp_path / "speed.csv")) == 4
