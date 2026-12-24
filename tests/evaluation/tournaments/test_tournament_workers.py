"""Check that several worker processes give the tournament one process gives.

Contracts: for 1, 2, 3 and more workers than matchups, with every metric mode and
selected replays, a run folder's tables hold the same rows in the same order, its
replays the same steps, its record the same passes and the result the same ranking; a
challenger and a one-matchup field work too; a resume may change the number of
workers, joins folders an earlier try left, plays only what is missing and joins no
matchup twice, also after a stop at each step of the join; a half-played folder joins
only its finished matchups; a damaged or foreign folder is refused and adds nothing; a
failing worker stops the others, keeps their matchups and shows its last lines; one
Ctrl-C or a cluster's stop signal saves the run, and a killed parent loses nothing;
wrong numbers, no run folder, live objects and language models are refused before any
file is written, and so is a TPU; the tip appears only for a long field on a GPU that
workers could play; the two warnings about the card say what to do.
A worker still loading keeps its folder; one whose parent is gone, or who starts after
a stop, plays nothing; a cut table line, a missing table or row, and a replay that is
missing, cut or outside the run are refused; workers use this process's device and
compile cache settings.
"""

# pyright: reportPrivateUsage=false
import csv
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import pytest
from tests.helpers.llm_fixtures import FakeModel, server

from marl_battlegrounds import llm, run_tournament
from marl_battlegrounds.evaluation._tournaments import workers
from marl_battlegrounds.evaluation.policy_execution import policy
from marl_battlegrounds.evaluation.run_writer import RunWriter

FIELD = [f"{__name__}:player_{letter}" for letter in "abcd"]
SETTINGS: dict[str, Any] = {
    "maps": [12],
    "games_per_opponent": 2,
    "max_steps": 2,
    "num_envs": 2,
    "chunk_size": 2,
    "seed": 5,
}


def player_a() -> Any:  # noqa: ANN401
    return replace(policy("random"), name="a")


def player_b() -> Any:  # noqa: ANN401
    return replace(policy("random"), name="b")


def player_c() -> Any:  # noqa: ANN401
    return replace(policy("random"), name="c")


def player_d() -> Any:  # noqa: ANN401
    return replace(policy("random"), name="d")


def play(folder: Path, count: int = 1, **options: Any) -> Any:  # noqa: ANN401
    entrants = options.pop("entrants", FIELD)
    settings: dict[str, Any] = {**SETTINGS, "output_dir": folder, **options}
    return run_tournament(entrants, max_workers=count, **settings)


def run_of(folder: Path) -> Path:
    (found,) = folder.glob("tournament_*")
    return found


def record(run: Path) -> dict[str, Any]:
    return json.loads((run / "run_details.json").read_text())


def tables(run: Path) -> dict[str, list[dict[str, str]]]:
    found: dict[str, list[dict[str, str]]] = {}
    for path in sorted(run.glob("*.csv")):
        with path.open(newline="") as stream:
            found[path.name] = [
                {key: value for key, value in row.items() if key != "run_id"}
                for row in csv.DictReader(stream)
            ]
    assert len(found["match_results.csv"]) > 0
    return found


def passes(run: Path) -> dict[str, Any]:
    kept: dict[str, Any] = {}
    for key, entry in record(run)["passes"].items():
        kept[key] = {
            name: entry[name]
            for name in (
                "completed_episode_ids",
                "completed_config_ids",
                "episodes",
                "policies",
                "result_state",
                "system_ids",
                "recorded_metrics_by_episode",
            )
            if name in entry
        } | {"replays": sorted(entry["replays"])}
    return kept


def steps(run: Path) -> dict[str, Any]:
    found: dict[str, Any] = {}
    name = record(run)["run_id"]
    for path in (run / "replays").glob("*.json"):
        saved = json.loads(path.read_text().replace(name, "RUN"))
        found[path.name.rsplit("__", 1)[0]] = {
            key: value for key, value in saved.items() if key in ("frames", "steps")
        }
    return found


def assert_same(first: Path, second: Path) -> None:
    assert tables(first) == tables(second)
    assert passes(first) == passes(second)
    assert steps(first) == steps(second)
    assert not (second / "workers").exists()


@pytest.fixture(scope="module")
def alone(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("alone")
    play(folder, metrics="full", replay_episodes=[1, 7, 12])
    return run_of(folder)


@pytest.mark.parametrize("count", [2, 3, 9])
def test_workers_give_the_folder_one_process_gives(
    tmp_path: Path, alone: Path, count: int
) -> None:
    result = play(tmp_path, count, metrics="full", replay_episodes=[1, 7, 12])
    assert_same(alone, run_of(tmp_path))
    assert len(steps(alone)) == 3
    assert result.metadata["executed_this_call"] == 12
    again = run_tournament(resume_from=run_of(tmp_path), max_workers=2)
    assert again.metadata["executed_this_call"] == 0
    ranks = result.table("tournament_rankings")
    assert list(again.table("tournament_rankings")["elo"]) == list(ranks["elo"])


@pytest.mark.parametrize("metrics", ["none", "priority"])
def test_other_metric_modes_and_a_challenger(tmp_path: Path, metrics: str) -> None:
    options: dict[str, Any] = {
        "metrics": metrics,
        "entrants": FIELD[:3],
        "challenger": "tdm-alpha-v2",
    }
    play(tmp_path / "one", 1, **options)
    play(tmp_path / "two", 2, **options)
    assert_same(run_of(tmp_path / "one"), run_of(tmp_path / "two"))


def test_one_matchup_starts_no_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workers, "_run", plays_again)
    assert len(play(tmp_path, 4, entrants=FIELD[:2]).matches) == 2


class StopError(Exception):
    pass


def plays_again(*_: object) -> None:
    pytest.fail("played a game again")


@pytest.mark.parametrize("step", ["before", "after", "delete"])
@pytest.mark.parametrize("count", [1, 3])
def test_a_stop_in_the_join_loses_and_repeats_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alone: Path,
    step: str,
    count: int,
) -> None:
    join, calls = RunWriter._join_run, [0]
    remove: Any = shutil.rmtree

    def stopping(writer: RunWriter, folder: Path) -> set[str]:
        calls[0] += 1
        if calls[0] == 2 and step == "before":
            raise StopError
        joined = join(writer, folder)
        if calls[0] == 2 and step == "after":
            raise StopError
        return joined

    def deleting(path: Path, **options: Any) -> None:  # noqa: ANN401
        if step == "delete" and calls[0] == 2:
            raise StopError
        remove(path, **options)

    with monkeypatch.context() as patch:
        patch.setattr(RunWriter, "_join_run", stopping)
        patch.setattr(workers.shutil, "rmtree", deleting)
        with pytest.raises(StopError):
            play(tmp_path, 3, metrics="full", replay_episodes=[1, 7, 12])
    run = run_of(tmp_path)
    assert (run / "workers").exists()
    with monkeypatch.context() as patch:
        patch.setattr(workers, "_run", plays_again)
        run_tournament(resume_from=run, max_workers=count, num_envs=2, chunk_size=2)
    assert_same(alone, run)


def leave_folders(folder: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    def stop(*_: object) -> set[str]:
        if (run_of(folder) / "workers").exists():
            raise StopError
        return set()

    with monkeypatch.context() as patch:
        patch.setattr(workers, "_join", stop)
        with pytest.raises(StopError):
            play(folder, 2, metrics="full", replay_episodes=[1, 7, 12])
    return run_of(folder)


def test_a_half_played_folder_joins_its_finished_matchups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alone: Path
) -> None:
    run = leave_folders(tmp_path, monkeypatch)
    path = run / "workers" / "2" / "run_details.json"
    saved = json.loads(path.read_text())
    last = list(saved["passes"])[-1]
    saved["passes"][last]["result_state"]["status"] = "incomplete"
    path.write_text(json.dumps(saved))
    with (path.parent / "match_results.csv").open("a") as stream:
        stream.write("a line cut off by a ki")
    result = run_tournament(resume_from=run, num_envs=2, chunk_size=2)
    assert result.metadata["executed_this_call"] == 12
    assert_same(alone, run)


@pytest.mark.parametrize(
    "damage",
    [
        "run",
        "system",
        "short",
        "rows",
        "metric rows",
        "no table",
        "cut line",
        "columns",
        "replay outside",
        "replay cut",
        "replay link",
    ],
)
def test_a_damaged_folder_is_refused_and_adds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    run = leave_folders(tmp_path, monkeypatch)
    path = run / "workers" / "1" / "run_details.json"
    saved = json.loads(path.read_text())
    if damage == "run":
        saved["run_id"] = "another"
    elif damage == "system":
        parent = record(run)
        name = next(iter(saved["systems"]))
        parent["systems"][name] = {"name": "another"}
        (run / "run_details.json").write_text(json.dumps(parent))
    elif damage == "short":
        table = path.parent / "full_metrics.csv"
        table.write_bytes(table.read_bytes()[:-20])
    elif damage == "no table":
        saved["tables"] = {}
    elif damage in ("cut line", "columns"):
        table = path.parent / "match_results.csv"
        lines = table.read_bytes().splitlines(keepends=True)
        lines[-1] = lines[-1].rpartition(b",")[0]
        lines[-1] += b"" if damage == "cut line" else b"\n"
        table.write_bytes(b"".join(lines))
        saved["tables"]["match_results.csv"]["durable_bytes"] = table.stat().st_size
    elif damage.startswith("replay"):
        entry = next(entry for entry in saved["passes"].values() if entry["replays"])
        replay = next(iter(entry["replays"].values()))
        source = path.parent / replay["path"]
        if damage == "replay outside":
            replay["path"] = "replays/../run_details.json"
        elif damage == "replay cut":
            source.write_bytes(source.read_bytes()[:-1])
        else:
            source.rename(run / "elsewhere")
            source.symlink_to(run / "elsewhere")
    else:
        name = "match_results.csv" if damage == "rows" else "full_metrics.csv"
        table = path.parent / name
        lines = table.read_bytes().splitlines(keepends=True)
        table.write_bytes(b"".join(lines[:-1]))
        saved["tables"][name]["durable_bytes"] -= len(lines[-1])
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match=r"differs in|shorter|lacks|cut row|conflict"):
        run_tournament(resume_from=run, num_envs=2, chunk_size=2)
    after = record(run)
    assert len(after["passes"]) == 1
    assert not after["tables"].get("match_results.csv", {}).get("rows", 0)
    assert path.exists()


def test_a_folder_waits_for_a_worker_that_still_loads(tmp_path: Path) -> None:
    with (tmp_path / workers._LOG_FILE).open("wb") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        loading = subprocess.Popen(["sleep", "2"], stdout=log)
    workers._wait_for_owner(tmp_path)
    # The kernel frees the lock as the process ends, a moment before poll sees it.
    assert loading.wait(timeout=1) == 0


def test_a_worker_without_its_parent_plays_nothing(tmp_path: Path) -> None:
    share: dict[str, Any] = {"jobs": ["1"], "official": False, "settings": {}}
    (tmp_path / workers._SHARE_FILE).write_text(json.dumps(share))
    command = [sys.executable, "-m", workers.__name__, str(tmp_path), "1"]
    environment = {**os.environ, "PYTHONPATH": "src"}
    assert subprocess.run(command, env=environment, check=False).returncode == 0


def test_a_stop_while_workers_start_starts_no_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start, started = subprocess.Popen, [0]

    def stopped_after_one(*command: Any, **options: Any) -> Any:  # noqa: ANN401
        process = start(*command, **options)
        if options.get("start_new_session"):
            started[0] += 1
            os.kill(os.getpid(), signal.SIGTERM)
        return process

    with monkeypatch.context() as patch:
        patch.setattr(workers.subprocess, "Popen", stopped_after_one)
        with pytest.raises(SystemExit) as stop:
            play(tmp_path, 3)
    assert stop.value.code == 128 + signal.SIGTERM
    assert started == [1]
    assert not (run_of(tmp_path) / "workers").exists()


def test_a_hang_up_that_nohup_ignores_stops_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alone: Path
) -> None:
    start = subprocess.Popen

    def hung_up(*command: Any, **options: Any) -> Any:  # noqa: ANN401
        process = start(*command, **options)
        if options.get("start_new_session"):
            os.kill(os.getpid(), signal.SIGHUP)
        return process

    before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        monkeypatch.setattr(workers.subprocess, "Popen", hung_up)
        play(tmp_path, 2, metrics="full", replay_episodes=[1, 7, 12])
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, before)
    assert_same(alone, run_of(tmp_path))


def test_a_full_disk_while_a_folder_is_written_blocks_no_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alone: Path
) -> None:
    def full(stream: int) -> None:
        name = os.readlink(f"/proc/self/fd/{stream}")
        if "/workers/1/" in name and "run_details.json" in name:
            os.ftruncate(stream, 1000)
            raise OSError(28, "No space left on device")
        sync(stream)

    sync = os.fsync
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", full)
        with pytest.raises(OSError, match="No space left"):
            play(tmp_path, 2, metrics="full", replay_episodes=[1, 7, 12])
    run_tournament(resume_from=run_of(tmp_path), num_envs=2, chunk_size=2)
    assert_same(alone, run_of(tmp_path))


def test_workers_use_this_processs_device_and_cache_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    config: Any = jax.config
    before = config.jax_enable_compilation_cache, config.jax_platforms
    try:
        config.update("jax_enable_compilation_cache", False)
        config.update("jax_platforms", None)
        monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
        environment = workers._environment()
    finally:
        config.update("jax_enable_compilation_cache", before[0])
        config.update("jax_platforms", before[1])
    assert environment["JAX_ENABLE_COMPILATION_CACHE"] == "false"
    assert environment["JAX_PLATFORMS"] == "cpu"


def broken() -> Any:  # noqa: ANN401
    if workers.current_share() is not None:
        raise RuntimeError("no model here")
    return replace(policy("random"), name="broken")


def test_a_failing_worker_saves_the_others_and_shows_its_words(
    tmp_path: Path,
) -> None:
    entrants = [*FIELD, f"{__name__}:broken"]
    with pytest.raises(RuntimeError, match=r"(?s)worker \d failed.*no model here"):
        play(tmp_path, 2, entrants=entrants)
    run = run_of(tmp_path)
    assert not (run / "workers").exists()
    done = len(record(run)["passes"]) - 1
    result = run_tournament(resume_from=run, num_envs=2, chunk_size=2)
    assert result.metadata["executed_this_call"] == 20 - 2 * done


SCRIPT = """
import sys
from pathlib import Path
from tests.evaluation.tournaments import test_tournament_workers as shared
shared.play(Path(sys.argv[1]), 2, max_steps=300)
"""


@pytest.mark.parametrize("output", ["kept", "gone"])
@pytest.mark.parametrize(
    "how", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGKILL]
)
def test_a_stopped_parent_loses_no_finished_matchup(
    tmp_path: Path, how: signal.Signals, output: str
) -> None:
    reader, pipe = os.pipe()
    parent = subprocess.Popen(
        [sys.executable, "-c", SCRIPT, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(["src", "."])},
        start_new_session=True,
        stdout=pipe if output == "gone" else None,
    )
    os.close(pipe)
    os.close(reader)
    while not list(tmp_path.glob("tournament_*/workers/*/match_results.csv")):
        assert parent.poll() is None
        time.sleep(0.05)
    os.killpg(parent.pid, how)
    assert parent.wait() != 0
    run = run_of(tmp_path)
    if how is not signal.SIGKILL:
        assert not (run / "workers").exists()
        assert len(record(run)["passes"]) > 1
    result = run_tournament(resume_from=run, num_envs=2, chunk_size=2)
    games = [row["episode_id"] for row in tables(run)["match_results.csv"]]
    assert result.status == "complete"
    assert len(games) == len(set(games)) == 12
    assert result.metadata["executed_this_call"] <= 12


def test_a_worker_that_cannot_start_lets_the_others_end_well(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start, calls = subprocess.Popen, [0]

    def second_fails(*command: Any, **options: Any) -> Any:  # noqa: ANN401
        if options.get("start_new_session"):
            calls[0] += 1
            if calls[0] == 2:
                raise OSError("no more processes")
        return start(*command, **options)

    with monkeypatch.context() as patch:
        patch.setattr(workers.subprocess, "Popen", second_fails)
        with pytest.raises(RuntimeError, match="could not start: no more processes"):
            play(tmp_path, 2)
    run = run_of(tmp_path)
    assert not (run / "workers").exists()
    result = run_tournament(resume_from=run, num_envs=2, chunk_size=2)
    assert result.status == "complete"
    assert len(tables(run)["match_results.csv"]) == 12


def test_wrong_numbers_and_entrants_are_refused_before_any_file(
    tmp_path: Path,
) -> None:
    for wrong in (0, -1, True, 2.5, "2", None):
        with pytest.raises((TypeError, ValueError), match="max_workers"):
            play(tmp_path, wrong)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="needs output_dir or resume_from"):
        run_tournament(FIELD, max_workers=2, **SETTINGS)
    live = replace(policy("random"), name="mine")
    with pytest.raises(ValueError, match="'mine': a method that exists only"):
        play(tmp_path, 2, entrants=[*FIELD, live])
    with pytest.raises(ValueError, match="'mine': a method that exists only"):
        play(tmp_path, 2, challenger=live)
    model = FakeModel('{"move":"stay","combat":"no_combat"}')
    with server(model.serve) as url:
        method = llm.make_system("fake", url, model_revision="test-revision")
        with pytest.raises(ValueError, match="runs outside JAX"):
            play(tmp_path, 2, entrants=[*FIELD, method])
    assert not list(tmp_path.iterdir())


def test_the_tip_is_for_long_loadable_fields_on_a_gpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def tip(matchups: int, controller: str = "ok", execution: str = "jax") -> str:
        workers.suggest_workers(
            matchups,
            {"x": {"name": "x", "controller": {"factory": controller}}},
            {"x": {"members": [{"execution": execution}]}},
            live_challenger=None,
        )
        return capsys.readouterr().out

    assert not tip(5000)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert not tip(499)
    assert not tip(500, controller="unknown:requires_supplied_system")
    assert not tip(500, execution="host")
    assert workers._runs_on_host([{"execution": "jax", "resource_scope": {"a": 1}}])
    assert not workers._runs_on_host([{"execution": "jax", "resource_scope": None}])
    assert tip(500).count("max_workers=4") == 1


def test_a_tpu_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    with pytest.raises(ValueError, match="TPU"):
        play(tmp_path, 2)
    assert not list(tmp_path.iterdir())


def test_the_card_warnings_name_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    with pytest.warns(UserWarning) as found:
        workers._check_card()
    text = " ".join(str(item.message) for item in found)
    assert len(found) == 2
    assert "nvidia-cuda-mps-control -d" in text
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in text
