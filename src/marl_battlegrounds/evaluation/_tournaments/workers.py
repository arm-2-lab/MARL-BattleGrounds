"""Play one tournament's matchups in several processes that share a GPU.

One process plays one matchup at a time and leaves most of a modern GPU idle. With
``max_workers`` above one the parent keeps its run folder open, gives each worker
process an equal share of the unplayed matchups in a small folder of its own
(``workers/1`` and so on), waits, and joins the finished matchups into its run in plan
order. A worker is today's resume, limited to its share, so every game and score equals
the one-process run's: seeds belong to matchups, not to processes.

The parent is the run's only writer. A joined folder is deleted only after the parent's
record holds its matchups, so a stop at any point loses no finished matchup and joins
none twice: the next run joins what is left in ``workers/`` first.

Host-only. The parent starts and stops its own workers and nothing else; NVIDIA's
sharing service (MPS) belongs to the user.
"""

from __future__ import annotations

# pyright: reportPrivateUsage=false
import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from marl_battlegrounds.evaluation.run_writer import RunWriter

# A field this large takes minutes with one worker, so max_workers is worth a line.
_TIP_MATCHUPS = 500
_SHARE_FILE = "share.json"
_LOG_FILE = "log.txt"


@dataclass(frozen=True)
class Share:
    """Name the matchups one worker process plays, and when it must stop.

    Attributes
    ----------
    jobs : frozenset of str
        Planned job IDs this process plays.
    stop : Path
        The worker ends before its next matchup once this file exists.
    parent : int
        Process ID of the parent; the worker also ends when that process is gone.
    """

    jobs: frozenset[str]
    stop: Path
    parent: int

    def stopped(self) -> bool:
        """Say whether to end before the next matchup."""
        return self.stop.exists() or os.getppid() != self.parent


# Set once, by main below, in a worker process only.
_share: Share | None = None


def current_share() -> Share | None:
    """Return this process's share, or None when it is not a tournament worker."""
    return _share


def check_workers(max_workers: object) -> int:
    """Return max_workers as an int: a whole number of at least 1, not a bool.

    Raise TypeError or ValueError for any other value.
    """
    from marl_battlegrounds.evaluation.evaluate import positive_int

    return positive_int(max_workers, "max_workers")


def check_loadable(
    participants: Mapping[str, Mapping[str, Any]],
    registrations: Mapping[str, Mapping[str, Any]],
    *,
    live_challenger: str | None,
) -> None:
    """Refuse a field that several processes cannot play.

    Parameters
    ----------
    participants, registrations : mapping
        The field's saved entrant descriptions and identities, by entrant ID.
    live_challenger : str or None
        Entrant ID of a challenger that exists only in memory.

    Raises
    ------
    ValueError
        An entrant exists only in memory or runs outside JAX (a language model, for
        example), or JAX runs on a TPU. The message names every such entrant and says
        what to do.

    Notes
    -----
    Starts JAX's backend in this process when nothing has yet.
    """
    import jax

    live, host = list[str](), list[str]()
    for identifier, row in participants.items():
        # A language model is named as one, because reloading it would not help.
        if _runs_on_host(registrations[identifier]):
            host.append(row["name"])
        elif (
            identifier == live_challenger
            or row["controller"].get("factory") == "unknown:requires_supplied_system"
        ):
            live.append(row["name"])
    if live:
        raise ValueError(
            f"max_workers above 1 cannot use {', '.join(map(repr, live))}: a method "
            "that exists only in this process cannot be loaded by another. Enter it "
            "by its saved folder or model file, or by the function that builds it "
            "('my_module:make_method'), or use max_workers=1"
        )
    if host:
        raise ValueError(
            f"max_workers above 1 cannot use {', '.join(map(repr, host))}: workers "
            "share a GPU, and this method runs outside JAX. Use max_workers=1"
        )
    if jax.default_backend() == "tpu":
        raise ValueError("max_workers above 1 is not supported on a TPU")


def _runs_on_host(value: object) -> bool:
    """Say whether a saved identity, or any member inside it, needs its own process.

    That is a method that runs outside JAX, or one that opens a resource, such as a
    connection to a model server.
    """
    if isinstance(value, dict):
        content = cast(dict[str, object], value)
        return (
            content.get("execution") == "host"
            or content.get("resource_scope") is not None
            or any(_runs_on_host(item) for item in content.values())
        )
    if isinstance(value, (list, tuple)):
        return any(_runs_on_host(item) for item in cast(Sequence[object], value))
    return False


def suggest_workers(
    matchups: int,
    participants: Mapping[str, Mapping[str, Any]],
    registrations: Mapping[str, Mapping[str, Any]],
    *,
    live_challenger: str | None,
) -> None:
    """Print one tip when a long field on a GPU is about to play one at a time.

    Silent when workers would be refused. The arguments are check_loadable's, after
    the number of unfinished matchups.
    Prints one line only for 500 or more matchups on a GPU. Starts JAX's backend when
    nothing has yet.
    """
    import jax

    if matchups < _TIP_MATCHUPS or jax.default_backend() != "gpu":
        return
    try:
        check_loadable(participants, registrations, live_challenger=live_challenger)
    except ValueError:
        return
    print(
        f"Tip: {matchups} matchups will play one at a time. With an output_dir, "
        "max_workers=4 plays four at once and gives the same games; each worker "
        "needs about 5 GB of memory (RAM). See marl-battlegrounds.com/#round-robin.",
        flush=True,
    )


def play_shares(
    writer: RunWriter,
    jobs: Sequence[Mapping[str, Any]],
    *,
    max_workers: int,
    official: bool,
    settings: Mapping[str, Any],
) -> frozenset[str]:
    """Join what earlier workers left, then play unplayed matchups in new ones.

    Parameters
    ----------
    writer : RunWriter
        The parent's open writer, with the plan already saved.
    jobs : sequence of mapping
        The plan's unfinished jobs, in plan order. Jobs that this run has already
        begun are left to the caller's own loop.
    max_workers : int
        Most processes at once. One, or a single unplayed job, starts none.
    official : bool
        Whether workers resume through run_canonical_tournament.
    settings : mapping
        num_envs, chunk_size and, for a custom field, keep_batch_size.

    Returns
    -------
    frozenset of str
        Pass IDs joined by this call. The caller plays every other unfinished job.

    Raises
    ------
    ValueError, OSError
        A worker's folder is damaged or belongs to another run, or a file cannot be
        written. That folder then stays, and nothing of it has joined.
    RuntimeError
        A worker failed. The others end after their matchup, all finished matchups
        are joined first, and the message holds the worker's last lines.
    KeyboardInterrupt
        After Ctrl-C, once every worker has ended and its matchups are joined. A
        second Ctrl-C kills the workers.
    SystemExit
        The same after SIGTERM or SIGHUP, with the shell's exit status for them.
    """
    root = writer.run_dir / "workers"
    joined = _join(writer, root)
    begun = {entry["pass_id"] for entry in writer._details["passes"].values()}
    waiting = [job["job_id"] for job in jobs if job["pass_id"] not in begun]
    count = min(max_workers, len(waiting))
    if count < 2:
        return frozenset(joined)
    _check_card()
    root.mkdir()
    ends = [len(waiting) * k // count for k in range(count + 1)]
    folders = [root / str(k + 1) for k in range(count)]
    for k, folder in enumerate(folders):
        _prepare(writer, folder, waiting[ends[k] : ends[k + 1]], official, settings)
    failure, asked = _run(folders, root / "stop")
    lines = "" if failure is None else _last_lines(failure / _LOG_FILE)
    joined |= _join(writer, root)
    if asked == signal.SIGINT:
        raise KeyboardInterrupt
    if asked:
        raise SystemExit(128 + asked)
    if failure is not None:
        raise RuntimeError(
            f"Tournament worker {failure.name} failed. Finished matchups are saved in "
            f"{writer.run_dir}; resume_from continues them. Its last lines:\n{lines}"
        )
    return frozenset(joined)


def _check_card() -> None:
    """Warn when the card cannot be shared well; the games stay right either way."""
    import jax

    from marl_battlegrounds.training._launch import warn_without_mps

    if jax.default_backend() != "gpu":
        return
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        warn_without_mps({"devices": [{"device": "gpu", "max_workers": 2}]})
    if found:
        warnings.warn(
            "NVIDIA's sharing service (MPS) did not answer, so these workers take "
            "turns on the card: the same games, only slower. Start it with "
            "`nvidia-cuda-mps-control -d` and stop it afterward with "
            "`echo quit | nvidia-cuda-mps-control`.",
            stacklevel=2,
        )
    if (
        os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "true").lower()
        not in ("false", "0")
        and "XLA_PYTHON_CLIENT_ALLOCATOR" not in os.environ
    ):
        warnings.warn(
            "This process may hold most of the card's memory, which leaves little for "
            "the workers. Set XLA_PYTHON_CLIENT_PREALLOCATE=false before you start "
            "Python.",
            stacklevel=2,
        )


def _prepare(
    writer: RunWriter,
    folder: Path,
    jobs: Sequence[str],
    official: bool,
    settings: Mapping[str, Any],
) -> None:
    """Write one worker's folder: the run's plan, its share and no games."""
    from marl_battlegrounds.evaluation import run_writer

    folder.mkdir()
    for name in ("tournament_config.json", "tournament_games.jsonl"):
        shutil.copyfile(writer.run_dir / name, folder / name)
    details = writer._details
    plan: dict[str, Any] = {
        key: {**entry, "replays": {}}
        for key, entry in details["passes"].items()
        if key == writer._pass_key
    }
    # In one step, so a write that is cut short leaves no record to trip a resume.
    run_writer._atomic_json(
        folder / "run_details.json", {**details, "passes": plan, "tables": {}}
    )
    (folder / _SHARE_FILE).write_text(
        json.dumps({"jobs": list(jobs), "official": official, "settings": settings})
    )


def _environment() -> dict[str, str]:
    """Return the workers' environment: this process's, plus what it set in Python.

    The compile cache is the one the package's own commands share, so workers reuse
    each other's programs. Memory is taken as needed unless the user chose otherwise.
    """
    import jax

    from marl_battlegrounds.training._launch import default_compilation_cache

    environment = dict(os.environ)
    environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    config: Any = jax.config
    if config.jax_compilation_cache_dir:
        environment["JAX_COMPILATION_CACHE_DIR"] = config.jax_compilation_cache_dir
    environment.update(default_compilation_cache(environment))
    environment["JAX_ENABLE_COMPILATION_CACHE"] = str(
        bool(config.jax_enable_compilation_cache)
    ).lower()
    environment["JAX_ENABLE_X64"] = str(bool(config.jax_enable_x64)).lower()
    if config.jax_platforms:
        environment["JAX_PLATFORMS"] = config.jax_platforms
    elif jax.default_backend() == "cpu":
        # This process plays on the processor, however it was told to.
        environment["JAX_PLATFORMS"] = "cpu"
    # Factories named module:function must import as they do here.
    environment["PYTHONPATH"] = os.pathsep.join(
        str(Path(entry or ".").resolve()) for entry in sys.path
    )
    return environment


def _run(folders: Sequence[Path], stop: Path) -> tuple[Path | None, int]:
    """Start one process a folder and wait for all.

    Return the folder of the first worker that failed, or None, and the signal that
    asked this process to stop, or 0. Ctrl-C, SIGTERM (a cluster's time limit) and
    SIGHUP (a closed terminal) only ask: each worker ends after the matchup it is
    playing, because NVIDIA says that ending an MPS client by a signal has undefined
    results. Workers therefore run in sessions of their own and ignore these signals. A
    second Ctrl-C kills them and raises KeyboardInterrupt.
    """
    environment = _environment()
    running: dict[Path, subprocess.Popen[bytes]] = {}
    failure: Path | None = None
    asked: list[int] = []

    def ask(number: int, _frame: object) -> None:
        """Ask the workers to stop; a second Ctrl-C ends the wait instead."""
        if asked and number == signal.SIGINT:
            raise KeyboardInterrupt
        asked.append(number)
        stop.touch()
        # The output may be gone, with a closed terminal or a pipe that Ctrl-C ended.
        # os.write is safe here even when the signal interrupts a print.
        with contextlib.suppress(OSError, ValueError):
            os.write(
                sys.stdout.fileno(),
                b"Stopping: each worker ends after its matchup, then the run is saved. "
                b"A second Ctrl-C kills them, which can break every program using "
                b"NVIDIA's sharing service (MPS) until it is restarted.\n",
            )

    # Python lets only the main thread handle signals.
    main_thread = threading.current_thread() is threading.main_thread()
    signals = [signal.SIGINT, signal.SIGTERM] if main_thread else []
    # nohup ignores SIGHUP so that a run outlives its terminal.
    if main_thread and signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        signals.append(signal.SIGHUP)
    before = {number: signal.signal(number, ask) for number in signals}
    unstarted: OSError | None = None
    try:
        for folder in folders:
            if asked:
                break
            try:
                with (folder / _LOG_FILE).open("wb") as log:
                    # The worker inherits this lock with its output, so the folder is
                    # known to be in use even while the worker still loads JAX.
                    fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    running[folder] = subprocess.Popen(
                        [sys.executable, "-m", __name__, str(folder), str(os.getpid())],
                        env=environment,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
            except OSError as error:
                # Too little memory or too many processes: let the others end well.
                unstarted, failure = error, folder
                stop.touch()
                break
        while running:
            for folder, process in list(running.items()):
                status = process.poll()
                if status is None:
                    continue
                del running[folder]
                if status != 0 and failure is None:
                    failure = folder
                    stop.touch()
            time.sleep(0.1)
    finally:
        # Only a second Ctrl-C leaves workers here.
        for process in running.values():
            process.kill()
        for number, handler in before.items():
            signal.signal(number, handler)
        for process in running.values():
            process.wait()
    if unstarted is not None and failure is not None:
        with contextlib.suppress(OSError):
            (failure / _LOG_FILE).write_text(f"It could not start: {unstarted}\n")
    return failure, asked[0] if asked else 0


def _last_lines(path: Path) -> str:
    """Return the end of one worker's output."""
    text = path.read_text(errors="replace") if path.exists() else ""
    return "\n".join(text.splitlines()[-20:])[-4000:]


def _wait_for_owner(folder: Path) -> None:
    """Wait until no worker of an earlier, killed run still writes this folder.

    Such a worker ends by itself after its matchup, because its parent is gone.
    """
    for path in (folder / _LOG_FILE, folder):
        if not path.exists():
            continue
        descriptor = os.open(path, os.O_RDONLY)
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Waiting for an earlier worker to end its matchup.", flush=True)
                fcntl.flock(descriptor, fcntl.LOCK_EX)
        finally:
            os.close(descriptor)


def _join(writer: RunWriter, root: Path) -> set[str]:
    """Add every worker folder's finished matchups to the run, then delete it."""
    joined: set[str] = set()
    if not root.exists():
        return joined
    folders = (path for path in root.iterdir() if path.name.isdecimal())
    for folder in sorted(folders, key=lambda path: int(path.name)):
        _wait_for_owner(folder)
        if (folder / "run_details.json").exists():
            joined |= writer._join_run(folder)
        shutil.rmtree(folder)
    shutil.rmtree(root)
    return joined


def main() -> None:
    """Play one share: ``python -m ...workers FOLDER PARENT_PROCESS_ID``."""
    from marl_battlegrounds.evaluation._tournaments import canonical, workers
    from marl_battlegrounds.evaluation._tournaments.tournament import run_tournament

    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, signal.SIG_IGN)
    folder = Path(sys.argv[1])
    share = json.loads((folder / _SHARE_FILE).read_text())
    # This file runs as __main__; the tournament code reads the imported module.
    workers._share = Share(
        frozenset(share["jobs"]), folder.parent / "stop", int(sys.argv[2])
    )
    if workers._share.stopped():
        return
    play = canonical.run_canonical_tournament if share["official"] else run_tournament
    play(resume_from=folder, **share["settings"])


if __name__ == "__main__":
    main()
