"""The three timing scripts of scripts/paper_experiments/speed.

measure_simulator's rows leave out the warm-up call and count every game's ticks, and a
real pair of games restarts inside the loop, whose observations are carried; the CSV
file keeps one header over several processes, and a card without enough memory leaves
one row that says so. measure_training reads the seconds and the game steps from the
run's own records, so QMIX's shorter and PQN-VDN's uneven updates count as they are; its
self-play and paper opponents reach train as the launch files name them; and a whole
run's time is its first part's, scaled, with every check counted once; and runs that
share a card count only the updates that all of them trained at the same time.
measure_evaluation times the public evaluate call on the test maps with a full batch,
leaves out the call that compiles, and counts only the ticks of games played.
"""

import argparse
import csv
import datetime
import importlib
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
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

    def play(now: list[jax.Array], _: jax.Array) -> list[jax.Array]:
        return [now[0] + 1, now[1] + 1]

    def build(games: int, ticks: int, seed: int) -> tuple[Any, Any]:
        del seed
        calls.append(ticks)
        return play, [jnp.zeros((games, 5)), jnp.zeros((games, 3), jnp.int32)]

    monkeypatch.setattr(simulator, "build_play", build)
    rows = simulator.measure(4, 7, 3, 0)
    assert calls == [7]
    assert [row["call"] for row in rows] == [1, 2, 3]
    assert {row["game_steps"] for row in rows} == {28}
    assert {row["state_bytes_per_game"] for row in rows} == {12}


def test_finished_games_restart_on_new_maps(scripts: tuple[Any, Any]) -> None:
    simulator, _ = scripts
    play, now = simulator.build_play(2, 301, 0)
    late = cast(Any, jax.jit(play)(now, jax.random.key(1)))
    assert jax.tree.structure(late) == jax.tree.structure(now)
    assert (late[1].reset_generation >= 1).all() and not late[1].done.done.any()
    env = simulator.marl_bgs.make("tdm", env_config=late[1].config, num_envs=2)
    seen = jax.tree.leaves(env.get_observations(late[1]))
    for carried, built in zip(jax.tree.leaves(late[0]), seen, strict=True):
        np.testing.assert_array_equal(carried, built)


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
        task: dict[str, object] = {
            "event": "validation_task",
            "purpose": purpose,
            "wall_seconds": begin,
        }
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


@pytest.fixture(name="evaluation")
def load_evaluation(scripts: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: ANN401 - a script module.
    del scripts
    module = importlib.import_module("measure_evaluation")

    def load_method(name: str) -> SimpleNamespace:
        return SimpleNamespace(name=f"{name} (run)")

    monkeypatch.setattr(module.marl_bgs, "load_method", load_method)
    return module


def test_evaluation_rows_leave_out_the_compiling_call(
    evaluation: Any,  # noqa: ANN401 - a script module.
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([0.0, 30.0, 30.0, 40.0, 40.0, 52.0, 52.0, 63.0])
    monkeypatch.setattr(evaluation.time, "perf_counter", lambda: next(clock))
    asked: list[dict[str, Any]] = []

    def evaluate(*methods: SimpleNamespace, **options: Any) -> SimpleNamespace:  # noqa: ANN401
        assert [method.name for method in methods] == ["A (run)", "B (run)"]
        asked.append(options)
        lengths = [300] * (options["num_episodes"] - 1) + [options["seed"]]
        return SimpleNamespace(
            episodes=[SimpleNamespace(episode_length=length) for length in lengths]
        )

    monkeypatch.setattr(evaluation.marl_bgs, "evaluate", evaluate)
    rows = evaluation.measure("A", "B", 8, 3, 100)
    assert [options["seed"] for options in asked] == [100, 101, 102, 103]
    assert all(
        (options["num_episodes"], options["num_envs"], options["keep_batch_size"])
        == (32, 8, True)
        and list(options["maps"]) == [47, 48, 49, 50, 51]
        for options in asked
    )
    assert [row["seconds"] for row in rows] == ["10.0000", "12.0000", "11.0000"]
    assert [row["game_steps"] for row in rows] == [
        31 * 300 + s for s in (101, 102, 103)
    ]
    assert {(row["method"], row["compile_seconds"], row["note"]) for row in rows} == {
        ("A against B", "19.0", "")
    }


@pytest.mark.parametrize("fits", [True, False])
def test_evaluation_adds_to_the_same_file(
    evaluation: Any,  # noqa: ANN401 - a script module.
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fits: bool,
) -> None:
    def evaluate(*_: object, **options: Any) -> SimpleNamespace:  # noqa: ANN401
        if not fits:
            raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory")
        episode = SimpleNamespace(episode_length=300)
        return SimpleNamespace(episodes=[episode] * options["num_episodes"])

    clock = itertools.count()
    monkeypatch.setattr(evaluation.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(evaluation.marl_bgs, "evaluate", evaluate)
    output = tmp_path / "speed.csv"
    arguments = [
        "x",
        "1",
        str(output),
        "--team",
        "A",
        "--opponent",
        "B",
        "--calls",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    evaluation.main()
    evaluation.main()
    with output.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == (4 if fits else 2)
    assert {row["program"] for row in rows} == {"evaluation"}
    assert {row["note"] for row in rows} == {"" if fits else "out of memory"}


@pytest.mark.parametrize("delay", [3.5, 8.5])
def test_runs_that_share_a_card_count_shared_updates_only(
    scripts: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    delay: float,
) -> None:
    # Two runs of ten updates of one second. If the second starts 3.5 s later, then with
    # two updates to warm up both train from second 5.5 to second 10. If it starts 8.5 s
    # later, the first run ends before the second has warmed up.
    _, trainer = scripts

    def popen(command: list[str]) -> SimpleNamespace:
        folder, table = Path(command[command.index("--run-dir") + 1]), Path(command[4])
        assert command[2:4] == ["mappo", "512"] and "--runs-at-once" not in command
        late = delay if folder.name == "run-2" else 0.0
        folder.mkdir()
        write_records(
            folder,
            "training_updates.jsonl",
            [
                {"wall_seconds": float(second), "collection_update_seconds": 1.0}
                for second in range(1, 11)
            ],
        )
        stamp = datetime.datetime.fromtimestamp(1000 + late + 12, datetime.UTC)
        status = {"updated_at": stamp.isoformat(), "wall_seconds": 12.0}
        (folder / "status.json").write_text(json.dumps(status))
        with table.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["program", "call", "note"])
            writer.writerows(["training, self", call, ""] for call in range(2, 10))
        return SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(trainer.subprocess, "Popen", popen)
    written: list[dict[str, object]] = []

    def write_rows(output: Path, rows: list[dict[str, object]]) -> None:
        assert output == tmp_path / "speed.csv"
        written.extend(rows)

    monkeypatch.setattr(trainer, "write_rows", write_rows)
    run = ["x", "mappo", "512", str(tmp_path / "speed.csv")]
    run += ["--run-dir", str(tmp_path / "two"), "--opponents", "self"]
    run += ["--updates", "10", "--warm-up", "2", "--runs-at-once", "2"]
    monkeypatch.setattr(sys, "argv", run)
    if delay > 8:
        with pytest.raises(RuntimeError, match="shared no update"):
            trainer.main()
        return
    trainer.main()
    calls = {
        name: [int(str(row["call"])) for row in written if row["program"] == name]
        for name in ("training, self, run 1 of 2", "training, self, run 2 of 2")
    }
    assert list(calls.values()) == [[6, 7, 8, 9], [2, 3, 4, 5]]
    assert len(written) == 8


@pytest.mark.parametrize("fault", ["memory", "crash"])
def test_a_card_too_small_for_the_runs_leaves_one_row(
    scripts: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fault: str,
) -> None:
    _, trainer = scripts

    def popen(command: list[str]) -> SimpleNamespace:
        failed = "run-2" in command[4]
        with Path(command[4]).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["program", "call", "note"])
            writer.writerow(["training, self", "", "out of memory" if failed else ""])
        code = int(failed and fault == "crash")
        return SimpleNamespace(wait=lambda: code)

    monkeypatch.setattr(trainer.subprocess, "Popen", popen)
    options = argparse.Namespace(
        method="qmix",
        games=768,
        opponents="self",
        updates=40,
        warm_up=10,
        run_dir=tmp_path / "new" / "three",
        runs_at_once=3,
    )
    if fault == "crash":
        with pytest.raises(RuntimeError, match="stopped with an error"):
            trainer.measure_together(options)
        return
    rows = trainer.measure_together(options)
    assert [(row["program"], row["note"]) for row in rows] == [
        ("training, self, 3 at once", "out of memory")
    ]
