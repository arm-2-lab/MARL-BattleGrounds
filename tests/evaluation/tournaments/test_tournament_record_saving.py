"""Check that a tournament saves its record only when worth it and loses nothing.

A counting clock makes one record write cost one second and each save one more, so
the record waits ten saves, about two and a half matchups. Contracts: every table,
result and replay equals a tournament that writes its record at every save, for each
metrics mode; the record is written before the first matchup and again at the end;
while it waits, the tables on disk are ahead, a reader sees an older consistent
result, and each table keeps one header; a SIGKILL or SIGTERM between two writes, an
error in play, Ctrl-C and a full disk during a table or a record write each leave a
folder that resumes to equal tables, with replays the record never named reused; the
wait ends after ten times the last write or three minutes, and never inside a direct
flush; a pass with host evidence writes the record at every save, so a language
model's log never calls a game saved that the record lacks; a waiting record never
shows a finished matchup as unfinished; matchup results read no file; the number of
record writes and of code-version reads does not follow the number of matchups; and a
matching spawn answer is remembered by exact content and number width, never a refusal,
and only for the last few hundred pairs. A tournament of one matchup in one lane and a
read-only folder behave as before.
"""

# pyright: reportPrivateUsage=false
import csv
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest
from tests.helpers.llm_fixtures import FakeModel, server

from marl_battlegrounds import llm, load_results, run_tournament
from marl_battlegrounds.evaluation import (
    evaluation_conditions,
    results,
    revision,
    run_writer,
)
from marl_battlegrounds.evaluation.evaluate import EpisodeSpec
from marl_battlegrounds.evaluation.policy_execution import policy
from marl_battlegrounds.evaluation.run_writer import RunWriter, configuration_identity
from marl_battlegrounds.llm import recording
from marl_battlegrounds.tasks import make_standard_team_deathmatch_config

MATCHUPS = 6


class CountingClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        self.now += 1.0
        return self.now


def play(folder: Path, *, resume: bool = False, **options: Any) -> Any:  # noqa: ANN401
    settings: dict[str, Any] = {
        "maps": [12],
        "games_per_opponent": 2,
        "max_steps": 2,
        "num_envs": 2,
        "chunk_size": 2,
        "seed": 5,
        "replay_episodes": [1, 7, 12],
    }
    where: dict[str, Any] = (
        {"resume_from": run_of(folder)} if resume else {"output_dir": folder}
    )
    entrants = [replace(policy("random"), name=f"random-{i}") for i in range(4)]
    return run_tournament(entrants, **{**settings, **options, **where})


def run_of(folder: Path) -> Path:
    (run,) = folder.glob("tournament_*")
    return run


def tables(folder: Path) -> dict[str, list[list[str]]]:
    found: dict[str, list[list[str]]] = {}
    for path in sorted(run_of(folder).glob("*.csv")):
        with path.open(newline="") as file:
            header, *rows = csv.reader(file)
        keep = [i for i, name in enumerate(header) if name != "run_id"]
        assert header not in rows
        found[path.name] = [[row[i] for i in keep] for row in (header, *rows)]
    assert len(found["match_results.csv"]) == 1 + 2 * MATCHUPS
    return found


def replays(folder: Path) -> set[str]:
    return {path.name for path in (run_of(folder) / "replays").iterdir()}


def record(folder: Path) -> dict[str, Any]:
    return json.loads((run_of(folder) / "run_details.json").read_bytes())


def finished(folder: Path) -> int:
    passes = record(folder)["passes"].values()
    return sum(len(entry["completed_episode_ids"]) for entry in passes)


def rows_on_disk(folder: Path) -> int:
    lines = [
        line
        for path in folder.glob("tournament_*/match_results.csv")
        for line in path.read_text().splitlines()
    ]
    return max(0, len(lines) - 1)


@pytest.fixture
def waiting(monkeypatch: pytest.MonkeyPatch) -> CountingClock:
    clock = CountingClock()
    monkeypatch.setattr(run_writer, "time", clock)
    return clock


@pytest.fixture(scope="module")
def eager(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("eager") / "run"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_writer, "_LONGEST_RECORD_WAIT_SECONDS", 0.0)
        play(folder)
    return folder


def count_record_writes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    writes: list[int] = []
    write = run_writer._atomic_json

    def counted(path: Path, value: object) -> None:
        write(path, value)
        writes.append(finished(path.parents[1]))

    monkeypatch.setattr(run_writer, "_atomic_json", counted)
    return writes


@pytest.mark.parametrize("metrics", ["none", "priority", "full"])
def test_tables_and_replays_equal_a_record_written_at_every_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metrics: str
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(run_writer, "_LONGEST_RECORD_WAIT_SECONDS", 0.0)
        first = play(tmp_path / "eager", metrics=metrics)
    monkeypatch.setattr(run_writer, "time", CountingClock())
    writes = count_record_writes(monkeypatch)
    second = play(tmp_path / "waiting", metrics=metrics)
    assert tables(tmp_path / "eager") == tables(tmp_path / "waiting")
    assert first.tournament_results == second.tournament_results
    assert first.matchup_results == second.matchup_results
    assert second.status == "complete"
    assert finished(tmp_path / "waiting") == 2 * MATCHUPS
    games = [
        {name.rsplit("__", 1)[0] for name in replays(tmp_path / run)}
        for run in ("eager", "waiting")
    ]
    assert games[0] == games[1] and len(games[0]) == 3
    assert writes[0] == 0 and writes[-1] == 2 * MATCHUPS
    assert play(tmp_path / "waiting", resume=True, metrics=metrics).matches == (
        second.matches
    )


CHILD = """
import os, signal, sys
from pathlib import Path
from tests.evaluation.tournaments import test_tournament_record_saving as shared
from marl_battlegrounds.evaluation import run_writer

folder, games, sign = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
run_writer.time = shared.CountingClock()
save = run_writer.RunWriter._save

def stopping(self):
    save(self)
    rows = shared.rows_on_disk(folder)
    if rows >= games and rows > shared.finished(folder):
        os.kill(os.getpid(), sign)

run_writer.RunWriter._save = stopping
shared.play(folder)
"""


@pytest.mark.parametrize("sign", [signal.SIGKILL, signal.SIGTERM])
@pytest.mark.parametrize("games", [2, 8])
def test_a_killed_tournament_resumes_to_equal_tables(
    tmp_path: Path, eager: Path, sign: signal.Signals, games: int
) -> None:
    folder = tmp_path / "run"
    child = subprocess.run(
        [sys.executable, "-c", CHILD, str(folder), str(games), str(int(sign))],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )
    assert child.returncode == -sign, child.stderr[-2000:]
    saved = finished(folder)
    assert saved < rows_on_disk(folder)
    assert play(folder, resume=True).status == "complete"
    assert tables(folder) == tables(eager)
    listed = {
        Path(replay["path"]).name
        for entry in record(folder)["passes"].values()
        for replay in entry["replays"].values()
    }
    assert listed == replays(folder) and len(listed) == 3


def test_a_reader_sees_an_older_consistent_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waiting: CountingClock
) -> None:
    folder = tmp_path / "run"
    seen: list[tuple[int, int, int]] = []
    save = RunWriter._save

    def watched(writer: RunWriter) -> None:
        save(writer)
        if rows_on_disk(folder) and rows_on_disk(folder) > finished(folder) > 0:
            shown: Any = load_results(run_of(folder))
            assert shown.status == "incomplete"
            games = len(shown.table("matches")["episode_id"])
            seen.append((games, finished(folder), rows_on_disk(folder)))

    monkeypatch.setattr(RunWriter, "_save", watched)
    play(folder)
    assert seen
    assert all(shown == saved < on_disk for shown, saved, on_disk in seen)


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_an_error_in_play_saves_every_finished_game(
    tmp_path: Path,
    eager: Path,
    monkeypatch: pytest.MonkeyPatch,
    waiting: CountingClock,
    error: type[BaseException],
) -> None:
    folder = tmp_path / "run"
    register = RunWriter.register_episodes

    def failing(writer: RunWriter, *args: Any, **options: Any) -> None:  # noqa: ANN401
        if rows_on_disk(folder) == 6:
            raise error
        register(writer, *args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(RunWriter, "register_episodes", failing)
        with pytest.raises(error):
            play(folder)
    assert finished(folder) == 6
    play(folder, resume=True)
    assert tables(folder) == tables(eager)


@pytest.mark.parametrize("place", ["record", "table"])
def test_a_full_disk_keeps_the_older_record_and_resumes(
    tmp_path: Path,
    eager: Path,
    monkeypatch: pytest.MonkeyPatch,
    waiting: CountingClock,
    place: str,
) -> None:
    folder = tmp_path / "run"
    write, sync = run_writer._atomic_json, os.fsync

    def full_record(path: Path, value: object) -> None:
        if rows_on_disk(folder) > 4:
            raise OSError(28, "No space left on device")
        write(path, value)

    def full_table(descriptor: int) -> None:
        name = os.readlink(f"/proc/self/fd/{descriptor}")
        if name.endswith("match_results.csv") and rows_on_disk(folder) > 4:
            raise OSError(28, "No space left on device")
        sync(descriptor)

    with monkeypatch.context() as patch:
        if place == "record":
            patch.setattr(run_writer, "_atomic_json", full_record)
        else:
            patch.setattr(run_writer.os, "fsync", full_table)
        with pytest.raises(OSError, match="No space left"):
            play(folder)
    assert finished(folder) < rows_on_disk(folder)
    play(folder, resume=True)
    assert tables(folder) == tables(eager)


def test_the_wait_is_ten_writes_or_three_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr(run_writer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    writes = count_record_writes(monkeypatch)

    def saves(writer: RunWriter, cost: float, elapsed: float) -> bool:
        writer.flush()
        writer._record_seconds = cost
        now[0] += elapsed
        before = len(writes)
        writer._save()
        return len(writes) > before

    with RunWriter(tmp_path / "run", phase="tournament", pass_id="one") as writer:
        assert saves(writer, 5.0, 0.0)
        with writer._saving_when_due():
            assert saves(writer, 0.0, 0.0)
            assert not saves(writer, 5.0, 49.5)
            assert saves(writer, 5.0, 50.0)
            assert not saves(writer, 60.0, 179.5)
            assert saves(writer, 60.0, 180.0)
            count = len(writes)
            writer.flush()
            assert len(writes) == count + 1
            writer._evidence_watches = True
            assert saves(writer, 60.0, 0.0)
        assert saves(writer, 60.0, 0.0)


@pytest.mark.parametrize("longest", [0.0, 180.0])
def test_a_waiting_record_never_shows_a_finished_matchup_as_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, longest: float
) -> None:
    monkeypatch.setattr(run_writer, "_LONGEST_RECORD_WAIT_SECONDS", longest)
    write = run_writer._atomic_json
    finished_shown: list[int] = []

    def checked(path: Path, value: Any) -> None:  # noqa: ANN401
        full = [
            entry["result_state"]["status"]
            for entry in value["passes"].values()
            if entry["episodes"]
            and len(entry["completed_episode_ids"]) == len(entry["episodes"])
        ]
        assert set(full) <= {"complete"}
        finished_shown.append(len(full))
        write(path, value)

    monkeypatch.setattr(run_writer, "_atomic_json", checked)
    play(tmp_path / "run")
    assert finished_shown[-1] == 6
    if longest == 0.0:
        assert set(finished_shown) == set(range(7))


def test_a_language_models_log_never_names_a_game_the_record_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waiting: CountingClock
) -> None:
    folder = tmp_path / "run"
    write = recording._Recorder._write
    named: list[int] = []

    def checked(recorder: Any, row: dict[str, Any]) -> None:  # noqa: ANN401
        if row["type"] == "durable_games":
            saved = {
                game
                for entry in record(folder)["passes"].values()
                for game in entry["completed_episode_ids"]
            }
            assert set(row["episode_ids"]) <= saved
            named.extend(row["episode_ids"])
        write(recorder, row)

    monkeypatch.setattr(recording._Recorder, "_write", checked)
    model = FakeModel('{"move":"stay","combat":"no_combat"}')
    with server(model.serve) as url:
        method = llm.make_system("fake", url, model_revision="test-revision")
        entrants = [method, *(replace(policy("random"), name=name) for name in "xyz")]
        result = run_tournament(
            entrants, maps=[12], games_per_opponent=2, max_steps=1, output_dir=folder
        )
    assert result.status == "complete"
    assert len(named) == len(set(named)) == 6


def test_matchups_read_no_file_and_ask_git_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waiting: CountingClock
) -> None:
    reads: list[str] = []
    read_record, read_version = (
        results._read_manifest,
        revision.discover_code_revision_v1,
    )

    def counted(name: str, call: Callable[..., Any]) -> Callable[..., Any]:
        def counting(*args: Any, **options: Any) -> Any:  # noqa: ANN401
            reads.append(name)
            return call(*args, **options)

        return counting

    monkeypatch.setattr(results, "_read_manifest", counted("record", read_record))
    monkeypatch.setattr(
        revision, "discover_code_revision_v1", counted("version", read_version)
    )
    writes = count_record_writes(monkeypatch)
    totals: list[Sequence[int]] = []
    for pairs, games in ((1, "one"), (MATCHUPS, "six")):
        reads.clear()
        writes.clear()
        entrants = [
            replace(policy("random"), name=f"random-{i}")
            for i in range(2 if pairs == 1 else 4)
        ]
        run_tournament(
            entrants,
            maps=[12],
            games_per_opponent=2,
            max_steps=1,
            num_envs=1,
            output_dir=tmp_path / games,
        )
        totals.append((reads.count("record"), reads.count("version"), len(writes)))
    assert totals[0][:2] == totals[1][:2]
    assert totals[1][2] - totals[0][2] < MATCHUPS - 1


def test_the_code_version_is_kept_only_inside_one_tournament(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter("abcd")

    def read(_root: Path) -> str:
        return next(answers)

    monkeypatch.setattr(revision, "discover_code_revision_v1", read)
    kept: list[Any] = []
    found: list[object] = []
    for context in (
        nullcontext(),
        revision.keep_code_revision(kept),
        revision.keep_code_revision(kept),
        revision.keep_code_revision([]),
        nullcontext(),
    ):
        with context:
            found.append(revision.discover_code_revision_v2())
    assert found == ["a", "b", "b", "c", "d"]


def one_row(leaf: Any) -> Any:  # noqa: ANN401
    return np.asarray(leaf)[None]


def test_a_spawn_answer_follows_the_exact_content_of_both_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept: dict[Any, int] = {}
    monkeypatch.setattr(evaluation_conditions, "_SPAWN_CHOICES", kept)
    asked: list[int] = []
    answer = evaluation_conditions.spawn_locations_for_source

    def counted(*configs: Any) -> Any:  # noqa: ANN401
        asked.append(1)
        return answer(*configs)

    monkeypatch.setattr(evaluation_conditions, "spawn_locations_for_source", counted)

    def config(map_id: int) -> Any:  # noqa: ANN401
        return make_standard_team_deathmatch_config(
            map_id=map_id,
            max_steps=1,
            team_a_roster=("mage",),
            team_b_roster=("priest",),
        )

    def check(resolved: int, source: Any) -> None:  # noqa: ANN401
        spec = EpisodeSpec(
            1, config(resolved), resolved, seed_id=1, source_config=source
        )
        evaluation_conditions.prepare_schedule([spec])

    hills = "king_of_the_hills_hill_positions"
    unused = config(12)
    unused = unused._replace(**{hills: np.asarray(getattr(unused, hills)) + 1})
    assert configuration_identity(unused) == configuration_identity(config(12))
    batch = jax.tree.map(one_row, config(12))
    for _ in range(2):
        for wrong in (config(13), unused, batch):
            with pytest.raises(ValueError):
                check(12, wrong)
        assert not kept
    refused = len(asked)
    check(12, config(12))
    check(12, config(12))
    assert len(asked) == refused + 1
    for wrong in (config(13), unused, batch):
        with pytest.raises(ValueError):
            check(12, wrong)
    check(13, config(13))
    assert len(kept) == 2
    with jax.enable_x64(True):
        check(13, config(13))
    assert len(kept) == 3


def test_the_kept_spawn_answers_stay_few(monkeypatch: pytest.MonkeyPatch) -> None:
    kept: dict[Any, int] = {}
    monkeypatch.setattr(evaluation_conditions, "_SPAWN_CHOICES", kept)
    monkeypatch.setattr(run_writer, "_VERIFICATION_CACHE_SIZE", 2)
    for map_id in (12, 13, 14, 12):
        config = make_standard_team_deathmatch_config(
            map_id=map_id,
            max_steps=1,
            team_a_roster=("mage",),
            team_b_roster=("priest",),
        )
        assert evaluation_conditions._spawn_choice(config, config) == 0
        assert len(kept) <= 2


def test_a_tournament_of_one_matchup_and_one_lane_saves_it(tmp_path: Path) -> None:
    entrants = [policy("random"), policy("tdm-delta")]
    result = run_tournament(
        entrants,
        maps=[12],
        games_per_opponent=2,
        max_steps=2,
        num_envs=1,
        output_dir=tmp_path,
    )
    assert len(result.matches) == 2
    assert rows_on_disk(tmp_path) == finished(tmp_path) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write anywhere")
def test_a_read_only_folder_is_refused(tmp_path: Path) -> None:
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            play(tmp_path)
    finally:
        tmp_path.chmod(0o700)
    assert not list(tmp_path.iterdir())
