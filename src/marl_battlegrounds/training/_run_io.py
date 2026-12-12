"""Own the small host files, lock and progress display for one training run.

Progress, locks and logs use the standard library only. Saved host recovery
also reads checkpoint and validation identities through their existing owners.
Saved System-panel checks may load an actor to verify its recorded identity;
they run no games. Progress uses summaries already needed by the runner and
does not restore arrays or synchronize a GPU.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import sys
import time
import uuid
from collections import deque
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

if TYPE_CHECKING:
    from marl_battlegrounds.training._continuation_schedules import LearnerContinuation
    from marl_battlegrounds.training.validation import FrozenPanel


_STUDY_ATTEMPT: ContextVar[tuple[Path, dict[str, Any]] | None] = ContextVar(
    "training_study_attempt", default=None
)


@contextmanager
def study_attempt_scope(root: Path, binding: Mapping[str, Any]) -> Generator[None]:
    """Bind one checked worker request to its exact run during the public call.

    root is the admitted run directory; binding holds the study attempt UUID,
    case/attempt number, declaration hash and final request hash. Copy the small
    record. Nested calls for another directory receive no binding. Restore the
    previous context on success or failure; no environment variable or file is
    changed and direct Python calls need no extra argument.
    """
    token = _STUDY_ATTEMPT.set((root.resolve(), dict(binding)))
    try:
        yield
    finally:
        _STUDY_ATTEMPT.reset(token)


def study_attempt_binding(root: Path) -> dict[str, Any] | None:
    """Copy the current study request identity only for this exact run root.

    None means an ordinary Python call or another nested run. Never inherit a
    parent's or earlier attempt's identity from checkpoint metadata.
    """
    current = _STUDY_ATTEMPT.get()
    return (
        dict(current[1])
        if current is not None and current[0] == root.resolve()
        else None
    )


def utc_now() -> str:
    """Return the current UTC timestamp with an explicit timezone."""
    return datetime.now(UTC).isoformat()


def atomic_json(path: Path, value: object) -> None:
    """Durably replace one JSON file on its local filesystem.

    path's parent must exist. value must contain finite JSON values. Write a
    unique temporary sibling, fsync its contents, replace path and fsync the
    parent. Readers see the old or complete new file. Errors propagate; cleanup
    removes only this call's unpublished temporary file.
    """
    raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def append_jsonl(path: Path, value: dict[str, Any], *, durable: bool = False) -> None:
    """Append one finite JSON record; optionally fsync at a lifecycle boundary.

    The caller holds the run lock. Each call closes the file, so later readers
    can see the row. Checkpoint publication separately fsyncs and hashes the
    update-log prefix. For durable lifecycle events, preserve a torn previous
    line and separate the new record so analysis can report the incomplete
    event. Ordinary update rows rely on checked checkpoint recovery instead.
    Ordinary progress display never adds a write here.
    """
    separator = ""
    if durable and path.exists() and path.stat().st_size:
        with path.open("rb") as previous:
            previous.seek(-1, os.SEEK_END)
            if previous.read(1) != b"\n":
                separator = "\n"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(separator)
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        if durable:
            stream.flush()
            os.fsync(stream.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSON-object lines; reject malformed JSON or a non-object record.

    A missing file means no records. This reader does not repair or truncate
    data; only validated checkpoint recovery may rewind the training prefix.
    A valid final JSON object is accepted even without a trailing newline.
    """
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object in {path}")
        records.append(cast(dict[str, Any], value))
    return records


def log_cursor(path: Path) -> dict[str, Any]:
    """Fsync a log and return its exact byte count and SHA-256 recovery prefix.

    Create an empty log when absent. Stream the file in bounded chunks instead
    of retaining its contents. The caller holds the training run lock.
    """
    with path.open("ab") as stream:
        stream.flush()
        os.fsync(stream.fileno())
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            size += len(block)
    return {"size_bytes": size, "sha256": digest.hexdigest()}


def validate_log_cursor_prefix(
    path: Path,
    cursor: dict[str, Any],
    *,
    prefix_bytes: int | None = None,
    prefix_sha256: str | None = None,
) -> bool:
    """Validate a saved byte prefix in one pass and check an optional sub-prefix.

    Parameters
    ----------
    path : Path
        Training log file to read without modification.
    cursor : dict[str, Any]
        Saved log cursor containing non-negative int ``size_bytes`` and hex
        SHA-256 ``sha256``.
    prefix_bytes : int or None, default=None
        Optional byte offset of an earlier accepted prefix already cached by the
        caller. Values of ``None``, ``0``, or greater than ``cursor["size_bytes"]``
        skip the sub-prefix comparison and return False.
    prefix_sha256 : str or None, default=None
        Expected hex SHA-256 digest of ``[0, prefix_bytes)`` when
        ``prefix_bytes`` is a positive offset within ``cursor["size_bytes"]``.

    Returns
    -------
    bool
        True only when ``prefix_bytes`` is in ``(0, cursor["size_bytes"]]``,
        ``prefix_sha256`` is provided, the disk bytes in ``[0, prefix_bytes)``
        match ``prefix_sha256``, and the full cursor validates. False otherwise.

    Raises
    ------
    ValueError
        ``cursor["size_bytes"]`` is not a non-negative int, the file is shorter
        than ``size_bytes``, the ``[0, size_bytes)`` SHA-256 differs from
        ``cursor["sha256"]``, or a non-empty prefix does not end with ``\\n``.
    OSError
        ``path`` is missing or unreadable.
    """
    size = cursor.get("size_bytes")
    if type(size) is not int or size < 0:
        raise ValueError("Invalid training log byte count")
    check_prefix = (
        prefix_bytes is not None
        and prefix_sha256 is not None
        and 0 < prefix_bytes <= size
    )
    digest = hashlib.sha256()
    remaining = size
    last = b""
    prefix_matched = False
    with path.open("rb") as stream:
        if check_prefix:
            assert prefix_bytes is not None
            prefix_left = prefix_bytes
            while prefix_left:
                block = stream.read(min(1024 * 1024, prefix_left))
                if not block:
                    raise ValueError(
                        "Training log is shorter than its checkpoint prefix"
                    )
                digest.update(block)
                prefix_left -= len(block)
                remaining -= len(block)
                last = block[-1:]
            prefix_matched = digest.hexdigest() == prefix_sha256
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))
            if not block:
                raise ValueError("Training log is shorter than its checkpoint prefix")
            digest.update(block)
            remaining -= len(block)
            last = block[-1:]
    if digest.hexdigest() != cursor.get("sha256") or (size and last != b"\n"):
        raise ValueError("Training log prefix does not match its checkpoint")
    return prefix_matched


def validate_log_cursor(path: Path, cursor: dict[str, Any]) -> None:
    """Validate a saved byte prefix without changing the log.

    Reject missing/short files, unsafe counts, changed prefix bytes or a prefix
    ending inside a row. Bytes after a valid prefix are allowed for rollback.
    """
    validate_log_cursor_prefix(path, cursor)


def restore_log_cursor(path: Path, cursor: dict[str, Any]) -> None:
    """Recheck and durably truncate one log after full learner validation.

    The run lock and persisted recovery marker must already be held by the
    caller. This is idempotent for the same validated checkpoint prefix.
    """
    validate_log_cursor(path, cursor)
    with path.open("r+b") as stream:
        stream.truncate(cursor["size_bytes"])
        stream.flush()
        os.fsync(stream.fileno())


def preserve_log_suffix(
    path: Path, cursor: dict[str, Any], directory: Path
) -> Path | None:
    """Preserve abandoned update bytes before validated checkpoint rewind.

    A valid saved prefix is required. Stream later bytes into a unique temporary
    file, then publish under their content hash in directory. Repeated recovery
    keeps the same evidence file. Return None when there are no later bytes.
    Even a torn final record remains visible here; no abandoned row is used as
    active scientific data. The caller holds the run lock and recovery marker.
    """
    validate_log_cursor(path, cursor)
    if path.stat().st_size == cursor["size_bytes"]:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".{uuid.uuid4().hex}.tmp"
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source, temporary.open("xb") as target:
            source.seek(cursor["size_bytes"])
            while block := source.read(1024 * 1024):
                digest.update(block)
                target.write(block)
            target.flush()
            os.fsync(target.fileno())
        destination = directory / f"{digest.hexdigest()}.jsonl"
        if destination.exists():
            if (
                hashlib.sha256(destination.read_bytes()).hexdigest()
                != digest.hexdigest()
            ):
                raise ValueError("Abandoned-attempt log identity conflict")
        else:
            os.replace(temporary, destination)
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


# The step in a checkpoint, actor or past-copy folder name, such as
# happo_past_step_2752512_capture_000001 or happo_actor_step_000002457600_<id>.
_EXPORT_STEP = re.compile(r"_step_(\d+)_")


def set_aside_abandoned_exports(
    root: Path, steps: int, directory: Path
) -> list[tuple[Path, Path]]:
    """Move exports written after a restored save out of the run's folders.

    Parameters
    ----------
    root : Path
        The run folder, under the caller's run lock and recovery marker, after
        its pending-write cleanup.
    steps : int
        Environment steps of the save the resume restored.
    directory : Path
        Evidence folder of the abandoned work, ``root/attempts/<attempt ID>``.

    Returns
    -------
    list of tuple[Path, Path]
        Each moved export's old and new path, by folder then name; empty when
        no export is later than ``steps``.

    Notes
    -----
    A resume restores one save and replays its updates from there, so every
    checkpoint, actor or past copy whose name records a later step came from
    updates the resume abandons. On the GPU the replay rounds differently: its
    own export at that step would meet different bytes and be refused, and an
    old export left in place would still look like part of the run to tools
    that scan these folders. Each one moves whole to
    ``directory/<folder>/<random ID>/<name>``, so repeated recoveries never
    collide and nothing is deleted. An export at the restored step itself is
    part of that save (its record lists it) and stays, as do names with no
    step and hidden or temporary files. Host-only; nothing is copied or read.
    """
    moved: list[tuple[Path, Path]] = []
    for folder in ("checkpoints", "actors", "past_copies"):
        source = root / folder
        if not source.is_dir():
            continue
        for path in sorted(source.iterdir()):
            match = _EXPORT_STEP.search(path.name)
            if (
                path.name.startswith(".")
                or path.name.endswith(".tmp")
                or match is None
                or int(match.group(1)) <= steps
            ):
                continue
            target = directory / folder / uuid.uuid4().hex / path.name
            target.parent.mkdir(parents=True)
            os.replace(path, target)
            moved.append((path, target))
    return moved


RUN_LOCK_FILE = ".training.lock"
"""Name of the empty file inside a run folder that run_lock locks."""


def unused_run_folder(path: Path) -> bool:
    """Say whether a run folder is missing or holds nothing but its lock file.

    Parameters
    ----------
    path : Path
        Folder that a new, restarted or grouped run would use.

    Returns
    -------
    bool
        True when path does not exist, or is a folder whose only entry is a
        plain ``.training.lock`` file, left by a call that took the run lock
        and stopped before it saved anything. False for a file, or for a
        folder holding any other entry, including a folder or link named
        ``.training.lock``.

    Notes
    -----
    This is the one rule for "new or empty" run folders, shared by the
    trainer, the study runner, the launch package and grouped analysis. It
    reads folder entries only and writes nothing. It does not decide who may
    write: a caller that starts a run must check again after taking the run
    lock, because another call may save files in between.

    Examples
    --------
    >>> import tempfile
    >>> folder = Path(tempfile.mkdtemp())
    >>> unused_run_folder(folder / "missing"), unused_run_folder(folder)
    (True, True)
    >>> (folder / RUN_LOCK_FILE).touch()
    >>> unused_run_folder(folder)
    True
    >>> _ = (folder / "run_details.json").write_text("{}")
    >>> unused_run_folder(folder)
    False
    """
    if not path.exists():
        return True
    return path.is_dir() and all(
        entry.name == RUN_LOCK_FILE and entry.is_file() and not entry.is_symlink()
        for entry in path.iterdir()
    )


@contextmanager
def run_lock(run_dir: Path) -> Generator[None]:
    """Hold an exclusive nonblocking local-process lock until context exit.

    run_dir must exist. The lock is taken on run_dir/.training.lock
    (RUN_LOCK_FILE), which this creates empty when missing and never writes
    or deletes. A second writer raises RuntimeError before changing run
    records. The persistent lock file is harmless after exit or a process crash;
    kernel ownership, not a stale PID, decides whether another run may start.
    Never delete the file while a writer may run: a new file would let two
    writers hold separate locks.

    The lock stops a second writer only while the first one holds it. It does
    not check what run_dir contains. A caller that starts a new run in run_dir
    must check the folder again after taking the lock, as the trainer does.
    """
    with (run_dir / RUN_LOCK_FILE).open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "This training run already has an active writer"
            ) from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def process_identity(pid: int | None = None) -> dict[str, Any]:
    """Return PID and Linux start/boot identity, or missing start fields.

    pid defaults to this process. Reading /proc performs no signal or process
    mutation. Missing/exited processes have start_ticks=None. The boot identity
    prevents accidental PID/start reuse after a machine restart.
    """
    selected = os.getpid() if pid is None else pid
    try:
        stat = Path(f"/proc/{selected}/stat").read_text()
        start: str | None = stat.rsplit(")", 1)[1].split()[19]
        boot: str | None = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except (OSError, IndexError):
        start, boot = None, None
    return {"pid": selected, "start_ticks": start, "boot_id": boot}


def duration(seconds: float | None) -> str:
    """Format a nonnegative duration as hours/minutes/seconds or Estimating."""
    if seconds is None:
        return "Estimating"
    total = max(0, round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return (
        f"{hours}h {minutes:02d}m {secs:02d}s"
        if hours
        else f"{minutes}m {secs:02d}s"
        if minutes
        else f"{secs}s"
    )


class TrainingSpeedEstimate:
    """Estimate future speed from up to five existing warmed update timings.

    Create one instance per process attempt, including resume. The first update
    may compile and is excluded. Two later valid samples are needed before rate
    becomes available. This small host window is not learner or checkpoint
    state; it reads no clock, arrays or files.
    """

    def __init__(self) -> None:
        """Start a new attempt with no measured rate or warmed samples."""
        self._first = True
        self._samples: deque[tuple[int, float]] = deque(maxlen=5)
        self.rate: float | None = None

    def observe(self, transitions: int, seconds: float) -> None:
        """Add already measured real transitions and collection/update seconds.

        Skip this attempt's first update. Invalid or empty timings clear the
        estimate; two positive finite samples are then needed again. rate uses
        total transitions divided by total seconds in the recent window, so a
        partial final batch does not count padded rows as completed experience.
        Cumulative measured training speed is owned separately by the runner.
        """
        if self._first:
            self._first = False
            return
        if transitions <= 0 or seconds <= 0 or not math.isfinite(seconds):
            self._samples.clear()
            self.rate = None
            return
        self._samples.append((transitions, seconds))
        if len(self._samples) >= 2:
            self.rate = sum(row[0] for row in self._samples) / sum(
                row[1] for row in self._samples
            )


def progress_text(status: dict[str, Any]) -> str:
    """Explain progress using existing host records, with no reads or device work.

    Parameters
    ----------
    status : dict[str, Any]
        One training run's status record, as the runner reports it or a screen
        reads it back. Every key is optional; an empty dict gives a "Starting"
        line. Keys read: env_steps and total_env_steps (real environment
        transitions); transitions_per_second, recent_transitions_per_second
        and estimated_transitions_per_second (transitions per second);
        pending_work_seconds (seconds of known later work); phase;
        completed_updates; learning_blocks; elapsed_seconds; score_threshold;
        task ("ctf" shows captures; absent or another mode shows points);
        validation_score_threshold (absent reads as 20); random_validation (a
        saved Random check; when it has games it must also have wins, draws
        and losses); validation_wins, validation_draws and validation_losses,
        or validation_score; latest_checkpoint; and error.

    Returns
    -------
    str
        Several lines joined by newlines, with Title Case labels. The phase and
        step line and the counts and time line always appear; the other lines
        appear only when their keys are present. At most one check block
        appears, chosen in this order: a saved Random check with games, then
        validation wins, draws and losses (all three present), then
        validation_score. An unknown time shows "Estimating". The status is
        not changed.

    Notes
    -----
    Steps count real environment transitions. Training speed includes the first
    compilation and excludes validation and saving. Run elapsed time excludes
    gaps between attempts; wall_seconds includes them. Unknown future costs stay
    unknown. A QMIX run in the "warmup" phase is labelled "Warmup: Filling Replay
    Before Learning", a PQN-VDN run in the "initial_collection" phase is
    labelled "Initial Random Collection", and a status with learning_blocks
    (QMIX or PQN-VDN) reports optimizer steps and learning blocks where PPO
    reports learning updates. Raw losses and signed reward averages remain in
    training_updates.jsonl; they cannot diagnose learning by their size. A
    score-threshold line says what new training games need to win (points, not
    kills, since a Red Zone death gives 2 points; captures in Capture the Flag)
    and the mode's winning score that validation still needs. Saved Random
    results describe combat per game as kills and deaths and are never treated
    as proof of general competence.
    Host-only and standard library only.
    """
    steps = int(status.get("env_steps", 0))
    total = int(status.get("total_env_steps", 0))
    rate = status.get("transitions_per_second")
    recent = status.get("recent_transitions_per_second")
    estimate = status.get("estimated_transitions_per_second")
    remaining = (
        0.0
        if total and steps >= total
        else max(0, total - steps) / estimate
        if estimate and estimate > 0
        else None
    )
    later = status.get("pending_work_seconds")
    eta = remaining + later if remaining is not None and later is not None else None
    phase = str(status.get("phase", "starting"))
    labels = {
        "starting": "Starting",
        "training": "Training",
        "speed_check": "Speed Check",
        "validation": "Checking Play Against Fixed Opponents",
        "random_validation": "Checking Play Against Random",
        "saving": "Saving Progress",
        "reporting": "Writing Results",
        "warmup": "Warmup: Filling Replay Before Learning",
        "initial_collection": "Initial Random Collection",
        "complete": "Run Finished",
        "failed": "Run Stopped With an Error",
        "recovering": "Restoring Saved Progress",
    }
    label = labels.get(phase, phase.replace("_", " ").title())
    counts = (
        f"Optimizer Steps: {status.get('completed_updates', 0):,} | "
        f"Learning Blocks: {status['learning_blocks']:,} | "
        if "learning_blocks" in status
        else f"Learning Updates: {status.get('completed_updates', 0):,} | "
    )
    lines = [
        f"{label} | Steps: {steps:,} / {total:,} ({steps / total:.1%})"
        if total
        else f"{label} | Steps: {steps:,}",
        counts + f"Time Spent in This Run: {duration(status.get('elapsed_seconds'))} | "
        f"Training Time Left (Estimate): {duration(remaining)} | "
        f"Whole Run Time Left (Estimate): {duration(eta)}",
    ]
    if status.get("score_threshold") is not None:
        unit = "Captures" if status.get("task") == "ctf" else "Points"
        lines.append(
            f"New Training Games Need {status['score_threshold']} {unit} to Win "
            f"| Validation Still Needs {status.get('validation_score_threshold', 20)}"
        )
    if rate or recent:
        speeds: list[str] = []
        if recent:
            speeds.append(f"{recent:,.0f} steps/s recently")
        if rate:
            speeds.append(f"{rate:,.0f} steps/s overall")
        lines.append(
            "Training Speed: "
            + "; ".join(speeds)
            + " (Includes Compilation; Excludes Checks and Saving)"
        )
    check = status.get("random_validation")
    if isinstance(check, dict) and check.get("games"):
        check = cast(dict[str, Any], check)
        captured_at = (
            duration(check["wall_seconds"])
            if check.get("wall_seconds") is not None
            else "Not Recorded"
        )
        lines.append(
            f"Latest Check Against Random: {check['games']:,} Games "
            f"After {check.get('env_steps', 0):,} Training Steps; "
            f"Run Time at That Check: {captured_at}"
        )
        kills, deaths, margin = (
            check.get(name)
            for name in ("mean_kills_for", "mean_kills_against", "kill_margin")
        )
        if all(value is not None for value in (kills, deaths, margin)):
            lines.append(
                f"Per Game: Our Team Kills {kills:.2f} | "
                f"Our Team Deaths {deaths:.2f} | "
                f"Kill Difference {margin:+.2f}"
            )
            change = check.get("kill_margin_change")
            if change is not None:
                lines.append(
                    "Change in Kill Difference Since Untrained: "
                    f"{change:+.2f} per Game "
                    "(One Training Run; More Tests Needed)"
                )
        else:
            lines.append("Kills and Deaths: Not Available in This Saved Check")
        lines.append(
            f"Game Results: {check['wins']} Wins, {check['draws']} Draws, "
            f"{check['losses']} Losses | Draws Can Still Show Combat Improvement"
        )
    elif all(
        status.get(f"validation_{name}") is not None
        for name in ("wins", "draws", "losses")
    ):
        lines.append(
            f"Latest Opponent Check: {status['validation_wins']} Wins, "
            f"{status['validation_draws']} Draws, {status['validation_losses']} Losses"
        )
    elif status.get("validation_score") is not None:
        lines.append(
            "Latest Opponent Check: Average Game Score "
            f"{status['validation_score']:.3f} "
            "(Win = 1; Draw = 0.5; Loss = 0)"
        )
    if status.get("latest_checkpoint"):
        lines.append("Recovery: Saved Progress Is Available")
    if status.get("error"):
        lines.append(f"Reason for Stopping: {status['error']}")
    return "\n".join(lines)


class ProgressReporter:
    """Print existing summaries at most once per ten seconds or a phase change.

    enabled=False returns before clock reads or formatting. stream defaults to
    stdout. The caller supplies existing host data; this helper starts no thread,
    file writer, model call, measurement or device transfer. Screen workers use
    MARL_BGS_PROGRESS_PHASES_ONLY=1 to leave regular updates to their supervisor;
    MARL_BGS_PROGRESS_CONTEXT labels those workers as speed checks or trials.
    """

    def __init__(self, *, enabled: bool, stream: TextIO | None = None) -> None:
        """Set output options and start with no previous displayed phase."""
        self.enabled = enabled
        self.stream = sys.stdout if stream is None else stream
        self.last_time = float("-inf")
        self.last_phase: str | None = None
        self.phases_only = os.environ.get("MARL_BGS_PROGRESS_PHASES_ONLY") == "1"
        self.context = os.environ.get("MARL_BGS_PROGRESS_CONTEXT", "")

    def report(self, status: dict[str, Any], *, force: bool = False) -> None:
        """Print status when due; force also prints completion or failure."""
        if not self.enabled:
            return
        phase = str(status.get("phase"))
        if self.phases_only and not force and phase == self.last_phase:
            return
        now = time.monotonic()
        if force or phase != self.last_phase or now - self.last_time >= 10:
            stamp = utc_now()[:19].replace("T", " ")
            print(
                f"[{stamp} UTC] {self.context}\n{progress_text(status)}",
                file=self.stream,
                flush=True,
            )
            self.last_time, self.last_phase = now, phase


def checkpoint_ancestry(
    run_dir: Path,
    checkpoint_details: dict[str, Any],
    *,
    record_source: Callable[[Path], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read one active chain of signed learner descriptions without model arrays.

    run_dir is the original run directory. checkpoint_details is its already
    verified latest or selected learner description, read through the checkpoint
    owner. The caller must bind that first description to the intended run.
    Return an ID-to-description mapping including the current boundary. Verify
    each parent belongs to the same run/config/source/dependencies/execution and
    does not follow its child's experience counters. Reject cycles, linked
    paths, malformed IDs or inconsistent ancestry with ValueError; missing files
    raise OSError. Pruned numerical payloads are not needed. No files change and
    no backend or numerical restore starts. record_source, when supplied, receives
    each ancestor description path before it is read; callback errors propagate.
    """
    from marl_battlegrounds.training import _checkpoint_metadata as checkpoints

    root = run_dir.resolve()
    metadata = checkpoint_details["metadata"]

    def identifier(item: object) -> str:
        """Read a lowercase SHA-256 through the existing checkpoint owner."""
        return checkpoints._digest(item, "Saved artifact identity")  # pyright: ignore[reportPrivateUsage]

    def integer(item: object, name: str) -> int:
        """Require one nonnegative ancestry counter without accepting bool."""
        if type(item) is not int or item < 0:
            raise ValueError(f"Saved {name} must be a nonnegative integer")
        return item

    ancestry: dict[str, dict[str, Any]] = {}
    current = checkpoint_details
    previous_counts = checkpoint_details["counters"]
    while True:
        key = identifier(current["checkpoint_id"])
        if key in ancestry or current["kind"] != "learner":
            raise ValueError("Saved checkpoint ancestry is cyclic or invalid")
        context = current["metadata"]
        for name in ("run_id", "config", "source", "dependencies"):
            if context[name] != metadata[name]:
                raise ValueError("Saved ancestor belongs to a different experiment")
        if context.get("execution") != metadata.get("execution"):
            raise ValueError("Saved ancestor uses a different execution identity")
        if context.get("selection_rule", "saved") != metadata.get(
            "selection_rule", "saved"
        ):
            raise ValueError(
                "Saved ancestor uses a different checkpoint selection rule"
            )
        for name, maximum in previous_counts.items():
            if integer(current["counters"][name], name) > maximum:
                raise ValueError("Saved ancestor follows its descendant")
        previous_counts = current["counters"]
        ancestry[key] = current
        parent = context["parent_checkpoint"]
        if parent is None:
            break
        parent = identifier(parent)
        directory = checkpoints.artifact_directory(root, "checkpoints", parent)
        if directory.resolve() != directory:
            raise ValueError("Saved ancestry cannot follow a linked directory")
        if record_source is not None:
            record_source(directory / "checkpoint_details.json")
        current = checkpoints.read_checkpoint_description(directory)
        if current["checkpoint_id"] != parent:
            raise ValueError("Ancestor directory and description identities differ")

    return ancestry


def _check_validation_interval(result: Mapping[str, Any]) -> None:
    """Check finite scores and explicitly available or unsupported saved intervals.

    Historical records keep their numerical interval requirement. New sampling
    metadata may withhold public bounds only when the shared summary owner
    produces that same availability decision. Conditional bounds remain finite
    descriptive numbers and never stand in for a supported interval.
    """
    from marl_battlegrounds.training.analysis import (
        _validation_sampling_interval,  # pyright: ignore[reportPrivateUsage]
    )

    evidence = result.get("sampling_evidence")
    fields = ["score"]
    unavailable = result.get("ci_low") is None or result.get("ci_high") is None
    if evidence is None and unavailable:
        raise ValueError("Saved validation interval needs sampling evidence")
    fields.extend(
        ("conditional_ci_low", "conditional_ci_high")
        if unavailable
        else ("ci_low", "ci_high")
    )
    for field in fields:
        number = result.get(field)
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(number)
            or not 0 <= number <= 1
        ):
            raise ValueError("Saved validation score or interval is invalid")
    if result[fields[1]] > result[fields[2]]:
        raise ValueError("Saved validation interval is reversed")
    if evidence is not None:
        if not isinstance(evidence, Mapping):
            raise ValueError("Saved validation sampling evidence must be an object")
        base = dict(result)
        base.update(ci_low=result[fields[1]], ci_high=result[fields[2]])
        pairs = result.get("seed_pairs")
        if type(pairs) is not int or pairs < 1:
            raise ValueError("Saved validation seed_pairs must be positive")
        checked = _validation_sampling_interval(
            base,
            cast(Mapping[str, Any], evidence),
            pairs,
        )
        # Earlier saved records used independent_blocks for the supported
        # count. Keep reading those original bytes; new records separate counts.
        historical_counts = "supported_independent_sampling_units" not in result
        if historical_counts:
            checked["independent_blocks"] = checked[
                "supported_independent_sampling_units"
            ]
        required = [
            "ci_low",
            "ci_high",
            "interval_status",
            "confidence",
            "sampling_unit",
            "interval_method",
            "independent_blocks",
            "declared_blocks",
        ]
        if not historical_counts:
            required.append("supported_independent_sampling_units")
        if unavailable:
            required.append("conditional_interval_assumption")
        if any(result.get(field) != checked[field] for field in required):
            raise ValueError(
                "Saved validation interval disagrees with sampling evidence"
            )


def selected_checkpoint_description(
    root: Path,
    latest: dict[str, Any],
    identifier: str,
    *,
    record_source: Callable[[Path], None] | None = None,
    _visited: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Find a selected boundary in active or explicitly inherited candidates.

    root/latest identify the checked current run. identifier is the saved
    selection's original learner ID. Read signed descriptions only; verify each
    inherited parent ID and run, and require a task explicitly admitted by the
    child's frozen continuation. Reject orphan choices, cycles and changed parent
    bindings with ValueError. This does not recompute or qualify selection scores.
    record_source receives each consumed description path before its read.
    _visited is private recursion state; callers leave it empty.
    """
    from marl_battlegrounds.training import _checkpoint_metadata as checkpoints

    key = latest["checkpoint_id"]
    if key in _visited:
        raise ValueError("Selected checkpoint ancestry is cyclic")
    ancestry = checkpoint_ancestry(root, latest, record_source=record_source)
    if identifier in ancestry:
        return ancestry[identifier]
    references = (
        latest["metadata"].get("continuation", {}).get("inherited_candidates", [])
    )
    for reference in references:
        if identifier not in {task["checkpoint_id"] for task in reference["tasks"]}:
            continue
        path = checkpoints.relocated_lineage_path(
            reference["parent_checkpoint"], anchor=root
        )
        if record_source is not None:
            record_source(path / "checkpoint_details.json")
        parent = checkpoints.read_checkpoint_description(path)
        if (
            parent["checkpoint_id"] != reference["parent_checkpoint_id"]
            or parent["metadata"]["run_id"] != reference["run_id"]
        ):
            raise ValueError("Selected inherited checkpoint identity differs")
        return selected_checkpoint_description(
            path.parent.parent,
            parent,
            identifier,
            record_source=record_source,
            _visited=_visited | {key},
        )
    raise ValueError(
        "Selected checkpoint is outside active or admitted inherited ancestry"
    )


def saved_result_actors(
    root: Path,
    latest: dict[str, Any],
    status: dict[str, Any],
    *,
    ancestry: dict[str, dict[str, Any]] | None = None,
    allow_missing: bool = False,
    run_details: dict[str, Any] | None = None,
    record_source: Callable[[Path], None] | None = None,
) -> tuple[dict[str, Any] | None, Path | None, Path | None]:
    """Check saved final and selected actor bindings without loading arrays.

    root/latest identify the checked run. status is its saved status object.
    ancestry optionally reuses the caller's checked active checkpoint chain.
    Return the saved selection, final actor and selected actor. Incomplete or
    recovering runs return no final/selected paths. Complete runs must have a
    final actor and matching selection record/path presence. Resolve moved local
    actors by basename under actors/, then resolve the recorded external or
    relocated ancestor path. Check origin and inference facts against active or
    admitted inherited checkpoints. Raise ValueError/OSError for inconsistent or
    missing records. Read descriptions only; payload verification belongs to
    loading/exporting.
    allow_missing is only for relaxed collection: an absent export may keep its
    checked conventional or saved host binding so its admitted learner can supply
    the actor. Present but corrupt artifacts never use that fallback.
    run_details optionally binds the latest description and final counters to the
    run identity. record_source receives every consumed selection or description
    path before its read, including inherited and external files. Callback errors
    propagate. Neither option loads payloads or changes files.
    """
    from marl_battlegrounds.training import _checkpoint_metadata as checkpoints

    selection_path = root / "selection.json"
    if record_source is not None:
        record_source(selection_path)
    selection = (
        json.loads(selection_path.read_text()) if selection_path.exists() else None
    )
    if selection is not None and not isinstance(selection, dict):
        raise ValueError(f"Expected selection to be an object or null: {root}")
    selection = cast(dict[str, Any] | None, selection)
    if (
        status.get("status") != "complete"
        or (root / "checkpoint_recovery.json").exists()
    ):
        return selection, None, None
    if run_details is not None and (
        run_details.get("run_id") != status.get("run_id")
        or run_details.get("run_id") != latest["metadata"]["run_id"]
        or run_details.get("config") != latest["metadata"]["config"]
        or status.get("env_steps") != latest["counters"]["env_steps"]
        or status.get("completed_updates") != latest["counters"]["updates"]
    ):
        raise ValueError("Saved run identity or final counters differ")
    if (status.get("selected_actor") is None) != (selection is None):
        raise ValueError(f"Complete run selection and status disagree: {root}")

    def actor_path(value: object, identifier: object) -> Path:
        """Resolve a declared actor path and compare its saved origin facts."""
        if not isinstance(value, str) or not value or not isinstance(identifier, str):
            raise ValueError(
                f"Complete training run has no valid saved actor binding: {root}"
            )
        local = root / "actors" / Path(value).name
        path = (
            local
            if local.exists()
            else checkpoints.relocated_lineage_path(value, anchor=root)
        )
        boundary = (
            latest
            if identifier == latest["checkpoint_id"]
            else (ancestry or {}).get(identifier)
        )
        if boundary is None:
            boundary = selected_checkpoint_description(
                root, latest, identifier, record_source=record_source
            )
        if allow_missing and not path.exists() and not path.is_symlink():
            host_path = (
                boundary["metadata"]["host_state"].get("actors", {}).get(identifier)
            )
            names = {
                identifier,
                checkpoints.artifact_name(
                    boundary["metadata"]["config"].get("method", "mappo"),
                    "actor",
                    boundary["counters"]["env_steps"],
                    identifier,
                ),
            }
            if host_path is not None:
                names.add(Path(host_path).name)
            if path.name not in names or path.parent.name != "actors":
                raise ValueError(f"Missing actor has no matching saved binding: {path}")
            return path.resolve()
        if record_source is not None:
            record_source(path / "actor_details.json")
        actor = checkpoints.read_checkpoint_description(path)
        checkpoints._check_actor_origin(actor, boundary)  # pyright: ignore[reportPrivateUsage]
        return path.resolve()

    final = actor_path(status.get("final_actor"), latest["checkpoint_id"])
    selected = (
        None
        if selection is None
        else actor_path(status.get("selected_actor"), selection.get("checkpoint_id"))
    )
    return selection, final, selected


def _check_past_copies(
    root: Path,
    details: dict[str, Any],
    *,
    capture_count: int | None = None,
    require_retained: bool = True,
    verify_payloads: bool = True,
) -> dict[str, dict[str, Any]]:
    """Check history catalog entries and available actor payloads before recovery.

    root is the current run folder. details is the verified learner description.
    capture_count, when supplied, is the restored history's next unused ID; it
    checks saved catalog coverage without guessing capture times or scanning
    unrelated directories. past_copies_start_capture_id marks an unknown older
    prefix when a catalog is first added during legacy recovery. Older
    checkpoints with no catalog retain unknown
    history availability. Missing exports remain unavailable for runs that made
    no complete-retention promise. Present but changed exports fail with their
    path. New entries bind the export's existing content identity; old entries
    can check provenance but cannot prove their original actor bytes.

    A same-named export in root/past_copies takes precedence after relocation.
    Otherwise an inherited path stays usable. No arrays are restored, Systems
    built, games run, or files changed. One full payload check per present actor
    occurs here, never per learner update. Raises ValueError for an inconsistent
    catalog or actor, and propagates read errors with the affected path.

    require_retained=False lets explicit collection report missing promised
    files; present identities and ancestry still must agree. verify_payloads=False
    checks descriptions only when collection will verify bytes during copying.
    Return checked owner descriptions keyed by run ID for inherited local copies.
    """
    from marl_battlegrounds.baselines.methods import method_settings_field
    from marl_battlegrounds.training import checkpoints

    metadata = details["metadata"]
    host, config = metadata["host_state"], metadata["config"]
    catalog = host.get("past_copies", {})
    if not isinstance(catalog, dict):
        raise ValueError("Saved past copies must be a mapping")
    catalog = cast(dict[str, Any], catalog)
    start = host.get("past_copies_start_capture_id", 0)
    if (
        type(start) is not int
        or start < 0
        or (capture_count is not None and start > capture_count)
        or ("past_copies_start_capture_id" in host and "past_copies" not in host)
    ):
        raise ValueError("Saved history catalog start differs from its captures")
    if (
        capture_count is not None
        and "past_copies" in host
        and set(catalog) != {str(index) for index in range(start, capture_count)}
    ):
        raise ValueError("Saved history catalog is missing or adds capture IDs")
    from marl_battlegrounds.baselines.methods import Q_METHODS
    from marl_battlegrounds.training._checkpoint_metadata import (
        rebase_lineage_path,
        relocated_lineage_path,
        same_place_inside,
    )

    method = config.get("method", "mappo")
    q_method = method in Q_METHODS
    owners = {metadata["run_id"]: details}
    ancestor_roots: list[tuple[Path, Path]] = []
    cur_root = root
    parent = details
    while continuation := parent["metadata"].get("continuation"):
        saved_parent_path = Path(continuation["parent_checkpoint"])
        resolved_parent_path = relocated_lineage_path(
            saved_parent_path, anchor=cur_root
        )
        parent = checkpoints.read_checkpoint_description(resolved_parent_path)
        run_id = parent["metadata"]["run_id"]
        if (
            parent["checkpoint_id"] != continuation["parent_checkpoint_id"]
            or run_id in owners
        ):
            raise ValueError("Saved history continuation ancestry differs or repeats")
        owners[run_id] = parent
        old_anc = saved_parent_path.parent.parent
        actual_anc = resolved_parent_path.parent.parent
        ancestor_roots.append((old_anc, actual_anc))
        cur_root = actual_anc
    capacity = details["collection"].get(
        "history_capture_capacity", len(host.get("member_completed", [])) - 2
    )
    for owner in owners.values():
        if owner["metadata"]["config"].get("retain_all_actors", False):
            retention_start = owner["metadata"]["host_state"].get(
                "retention_start_capture_id"
            )
            if (
                type(retention_start) is not int
                or retention_start < 0
                or (
                    owner is details
                    and capture_count is not None
                    and retention_start > capture_count
                )
            ):
                raise ValueError("Saved actor retention has no valid starting capture")
            if (
                require_retained
                and owner is details
                and capture_count is not None
                and any(
                    str(index) not in catalog
                    for index in range(retention_start, capture_count)
                )
            ):
                raise ValueError(
                    "Required retained history actor is missing from the catalog"
                )
            for capture, inherited in (
                owner["metadata"]["host_state"].get("past_copies", {}).items()
            ):
                if int(capture) < retention_start:
                    continue
                if capture not in catalog:
                    raise ValueError(
                        "Required inherited history actor is missing from the catalog"
                    )
                current = catalog[capture]
                if not isinstance(inherited, dict) or not isinstance(current, dict):
                    raise ValueError("Saved inherited capture must be an object")
                current = cast(dict[str, Any], current)
                inherited = cast(dict[str, Any], inherited)
                fixed = {"env_steps", "sampled_epsilon"}
                if "artifact_id" in inherited:
                    fixed.add("artifact_id")
                if any(current.get(key) != inherited.get(key) for key in fixed):
                    raise ValueError("Saved inherited capture identity or facts differ")
    for capture, raw in catalog.items():
        if (
            not capture.isdecimal()
            or str(int(capture)) != capture
            or int(capture) >= capacity
        ):
            raise ValueError("Saved capture identity is outside the history counters")
        if not isinstance(raw, dict):
            raise ValueError("Saved capture metadata must be an object")
        entry = cast(dict[str, Any], raw)
        required = {"env_steps", "path", "sampled_epsilon"}
        if set(entry) not in (required, required | {"artifact_id"}):
            raise ValueError("Saved capture metadata fields differ")
        captured_at = entry["env_steps"]
        if (
            type(captured_at) is not int
            or not 0 < captured_at <= host["env_steps"]
            or captured_at % config["num_envs"]
        ):
            raise ValueError("Saved capture step differs from the training timeline")
        if not isinstance(entry["path"], str) or not Path(entry["path"]).is_absolute():
            raise ValueError("Saved capture path must be absolute")
        epsilon = entry["sampled_epsilon"]
        if q_method and (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon)
            or not 0 <= epsilon <= 1
        ):
            raise ValueError("Saved capture exploration must be in [0, 1]")
        if not q_method and epsilon is not None:
            raise ValueError("A PPO capture has no epsilon exploration")
        if "artifact_id" in entry:
            checkpoints._digest(entry["artifact_id"], "Saved capture artifact")  # pyright: ignore[reportPrivateUsage]
        path = Path(entry["path"])
        local = root / "past_copies" / path.name
        if local.exists() or local.is_symlink():
            path = local
        elif not path.exists() and not path.is_symlink():
            for old_anc, actual_anc in ancestor_roots:
                rebased = rebase_lineage_path(path, old_anc, actual_anc)
                if rebased.exists() and not rebased.is_symlink():
                    path = rebased
                    break
                anc_local = actual_anc / "past_copies" / path.name
                if (
                    anc_local.exists()
                    and not anc_local.is_symlink()
                    and same_place_inside(str(path), anc_local, actual_anc)
                ):
                    path = anc_local
                    break
        if not path.exists() and not path.is_symlink():
            promised = any(
                owner["metadata"]["config"].get("retain_all_actors", False)
                and int(capture)
                >= owner["metadata"]["host_state"]["retention_start_capture_id"]
                and capture in owner["metadata"]["host_state"].get("past_copies", {})
                for owner in owners.values()
            )
            if promised and require_retained:
                raise ValueError(
                    f"Required retained history actor is missing at {path}. "
                    "Restore its exact export from a saved copy before resuming."
                )
            continue
        try:
            actor = (
                checkpoints.artifact_identity(path)
                if verify_payloads
                else checkpoints._artifact_identity(  # pyright: ignore[reportPrivateUsage]
                    checkpoints.read_checkpoint_description(path)
                )
            )
            origin = actor["metadata"].get("capture_origin", {})
            owner = owners.get(actor["run_id"])
            if owner is None:
                raise ValueError("Saved history actor belongs to a different run")
            settings = owner["metadata"]["config"][method_settings_field(method)]
            saved_actor = checkpoints.read_checkpoint_description(path)
            if (
                actor["schemas"] != details["schemas"]
                or actor["env_steps"] != captured_at
                or captured_at > owner["counters"]["env_steps"]
                or (
                    q_method and actor["optimizer_steps"] > owner["counters"]["updates"]
                )
                or actor["seed"] != owner["metadata"]["config"]["seed"]
                or origin.get("content_binding")
                != owner["collection"]["content_binding"]
                or type(origin.get("update_index")) is not int
                or not 0
                <= origin["update_index"]
                <= owner["counters"]["learning_blocks" if q_method else "updates"]
                or saved_actor.get("parameter_sharing", "all")
                != settings.get("parameter_sharing", "all")
                or origin.get("capture_id") != int(capture)
                or origin.get("epsilon") != epsilon
                or actor["input_scale"] != settings.get("input_scale", 1.0)
                or actor["spawn_frame"] != settings.get("spawn_frame", "world")
                or (
                    "artifact_id" in entry
                    and actor["checkpoint_id"] != entry["artifact_id"]
                )
            ):
                raise ValueError(
                    "Saved history actor identity or capture provenance differs"
                )
        except (ValueError, OSError) as error:
            raise ValueError(
                f"Cannot verify saved history actor at {path}: {error}"
            ) from error

    return owners


def validate_host_state(
    run_dir: Path,
    checkpoint_details: dict[str, Any],
    *,
    panel: FrozenPanel | None,
    history_capture_count: int | None = None,
    validation_options: Mapping[str, Any] | None = None,
) -> None:
    """Reject malformed saved runner work before any writer or log rewind.

    Parameters
    ----------
    run_dir : Path
        Original run directory under the caller's exclusive run lock. A run
        moved or downloaded to another folder is checked there: its saved actor
        and validation pass paths still name its old folder, so each must end
        with the same path inside run_dir.
    checkpoint_details : dict
        Complete learner description already verified by restore_checkpoint.
        Its config and numerical counters must already match the resumed state.
    panel : FrozenPanel or None
        Already verified current panel, or None for a run without validation.
    history_capture_count : int or None, default=None
        Restored history's next unused capture ID. When supplied, saved catalog
        rows must cover those captures. Older absent catalogs remain unknown.
    validation_options : mapping or None, default=None
        Already frozen partner bindings from the runner's validation setup.
        Required when saved panel games contain deployed teams. Their recorded
        slots and rosters rebuild the actual teams for evaluation identity verification;
        no client is serialized and no policy is called. Bare tasks need no value.

    Returns
    -------
    None
        Saved host counts, timings, pending capture, active ancestry, exported
        actors, panel/Random results and selection agree. Shared initialization
        evidence is verified at its original paths. Inputs remain unchanged.

    Raises
    ------
    ValueError, OSError
        A field is missing, malformed, inconsistent or points outside this run;
        an actor or completed validation artifact is missing or changed; or a
        candidate belongs to an abandoned continuation. A pending current export
        need not exist. Ancestor descriptions remain usable after payload pruning.
        Exported weights, input scale, spawn frame and complete model schema
        must match their learner boundary and the saved training method. For
        a QMIX, PQN-VDN or PQN-IQL run every saved validation and Random result
        must name its method (``"qmix"``, ``"pqn_vdn"`` or ``"pqn_iql"``) and
        an integer ``optimizer_steps`` equal to its learner boundary's and
        export's count; PPO results carry neither.

    Notes
    -----
    Read-only and host-only. The saved method selects the host counts. PPO
    keeps used_policy_samples and used_value_samples. QMIX keeps
    completed_blocks, learning_blocks, sampled_sequences, used_td_pairs,
    used_agent_utilities and sampled_exposure (by_stage, by_source and
    by_opponent lists, each summing to used_td_pairs), all exact Python
    integers that may exceed int32, checked with the runner's fixed-block
    arithmetic: blocks of rollout_length rounds, the last one shorter, each
    learning once the stored rows reach min_buffer_size. PQN-VDN keeps
    completed_blocks, learning_blocks, used_sequences, used_td_pairs,
    used_agent_utilities, used_prefix_td_pairs and used_exposure (the same
    three marginals), checked against its offset boundaries: W = H + T
    initial rounds, then blocks of T (``_check_pqn_host_counts``); its
    validation points come from the same offset schedule. Existing checkpoint
    and selection owners verify artifact identities and selection rules.
    Named reward components require finite sums, matching fixed keys and
    exact nonnegative collection denominators. Legacy array-only records need
    no component field. These counts describe collected experience, not reuse.
    Saved validation tasks and Random records are rebuilt at the saved
    config's red_zone_depth (checkpoints._config_red_zone_depth), so they must
    carry that depth. System-panel records may require loading an actor to verify its
    registration; learner arrays are not restored here. No games run and no
    writer or log is changed. Child runs use their frozen future points and
    effective roots; a pending capture may sit at a validation point, an
    explicit save step, the run's start (0, or a child's start step) or its
    end. Their local actor map stays local; explicit checked ancestor
    references may supply a selected actor or an actor for child confirmation.
    Parent games do not count as new child work. Call this after complete learner
    restore and before resume_recording.
    """
    from marl_battlegrounds.baselines.methods import method_settings_field
    from marl_battlegrounds.training import analysis, checkpoints, validation
    from marl_battlegrounds.training._checkpoint_metadata import same_place_inside

    root = run_dir.resolve()
    metadata = checkpoint_details["metadata"]
    config = metadata["config"]
    method = config.get("method", "mappo")
    continuation = metadata.get("continuation")
    declaration = validation.saved_validation_declaration(metadata, panel)
    from marl_battlegrounds.training._continuation_schedules import (
        continuation_counts,
        learner_continuation,
    )

    learner_context = learner_continuation(
        None if continuation is None else continuation.get("learner")
    )
    inherited: dict[str, Any] = {"records": [], "actors": {}, "used_roots": []}
    if declaration is not None:
        from marl_battlegrounds.training._selection_evidence import (
            read_inherited_candidates,
        )

        inherited = read_inherited_candidates(
            continuation.get("inherited_candidates", []) if continuation else [],
            declaration=declaration,
            run_dir=root,
        )
    from marl_battlegrounds.baselines.methods import PQN_METHODS

    qmix_run = method == "qmix"
    pqn_run = method in PQN_METHODS
    settings = config[method_settings_field(method)]
    # The run's Red Zone depth sets the layout of its saved validation tasks,
    # and its mode (absent means Team Deathmatch) the games they played.
    depth = checkpoints._config_red_zone_depth(config)  # pyright: ignore[reportPrivateUsage]
    task = config.get("task", "tdm")
    schemas = checkpoints.checkpoint_schemas(method, task)
    if checkpoint_details["schemas"] != schemas:
        raise ValueError("Saved model schema differs from the training method")
    value: object = metadata.get("host_state")
    if not isinstance(value, dict):
        raise ValueError("Saved host state must be a JSON object")
    host = cast(dict[str, Any], value)
    samples = (
        (
            "completed_blocks",
            "learning_blocks",
            "sampled_sequences",
            "used_td_pairs",
            "used_agent_utilities",
        )
        if qmix_run
        else (
            "completed_blocks",
            "learning_blocks",
            "used_sequences",
            "used_td_pairs",
            "used_agent_utilities",
            "used_prefix_td_pairs",
        )
        if pqn_run
        else ("used_policy_samples", "used_value_samples")
    )
    counts = (
        "env_steps",
        "completed_updates",
        "actor_decisions",
        *samples,
        "validation_games",
        "saves",
    )
    times = (
        "training_seconds",
        "elapsed_seconds",
        "validation_seconds",
        "save_seconds",
    )
    required = set(counts + times) | {
        "routine_results",
        "confirmation_results",
        "actors",
        "pending",
        "selected_actor",
        "final_actor",
        "report_seconds",
        "slot_complete",
        "selection",
        "recovery_checkpoints",
    }
    from marl_battlegrounds.training._checkpoint_metadata import (
        _reward_component_keys,  # pyright: ignore[reportPrivateUsage]
    )

    reward_keys = _reward_component_keys(
        checkpoint_details["collection"].get("reward_identity")
    )
    if reward_keys:
        required.add("collected_reward_components")
    if qmix_run:
        required.add("sampled_exposure")
    if pqn_run:
        required.add("used_exposure")
    random_pairs = config.get("random_diagnostic_seed_pairs")
    if random_pairs is not None:
        required.add("random_results")
    stage_shapes = {
        "stage_completed": (17, 3),
        "stage_score_sums": (17, 2),
        "stage_length_sum": (17,),
        "stage_k20_count": (17,),
    }
    member_shapes = {
        "member_completed": 3,
        "member_score_sums": 2,
        "last_member_completed": 3,
        "last_member_score_sums": 2,
    }
    if not required <= set(host) or set(
        host
    ) - required - stage_shapes.keys() - member_shapes.keys() - {
        "random_results",
        "past_copies",
        "past_copies_start_capture_id",
        "retention_start_capture_id",
        "member_length_sum",
        "last_member_length_sum",
        "member_results_start_env_steps",
        "ppo_exposure",
        "exposure_snapshots",
    }:
        raise ValueError("Saved host state fields differ from the runner schema")

    def integer(item: object, name: str) -> int:
        """Require a nonnegative host count; bool is never a count."""
        if type(item) is not int or item < 0:
            raise ValueError(f"Saved {name} must be a nonnegative integer")
        return item

    if reward_keys:
        component_record = host["collected_reward_components"]
        count_names = {
            "real_transitions",
            "learner_team_transitions",
            "learner_agent_transitions",
        }
        if not isinstance(component_record, dict) or set(
            cast(dict[str, Any], component_record)
        ) != count_names | {"components"}:
            raise ValueError("Saved reward component totals have invalid fields")
        component_record = cast(dict[str, Any], component_record)
        for name in count_names:
            integer(component_record[name], name)
        real = component_record["real_transitions"]
        teams = component_record["learner_team_transitions"]
        agents = component_record["learner_agent_transitions"]
        if not (
            0 <= teams <= real <= checkpoint_details["counters"]["env_steps"]
            and teams <= agents <= 5 * teams
        ):
            raise ValueError("Saved reward component counts disagree")
        parts = component_record["components"]
        if not isinstance(parts, dict) or set(cast(dict[str, Any], parts)) != set(
            reward_keys
        ):
            raise ValueError("Saved reward component names disagree")
        parts = cast(dict[str, Any], parts)
        for amounts in parts.values():
            if not isinstance(amounts, dict) or set(cast(dict[str, Any], amounts)) != {
                "recipient_sum",
                "team_mean_sum",
            }:
                raise ValueError("Saved reward component sums have invalid fields")
            amounts = cast(dict[str, Any], amounts)
            if any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in amounts.values()
            ):
                raise ValueError("Saved reward component sums must be finite numbers")
            if teams == 0 and any(value != 0 for value in amounts.values()):
                raise ValueError("Saved reward component sums need counted recipients")

    def seconds(item: object, name: str) -> float:
        """Require finite nonnegative seconds without accepting a Boolean."""
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            or item < 0
        ):
            raise ValueError(f"Saved {name} must be finite nonnegative seconds")
        return float(item)

    def identifier(item: object) -> str:
        """Require an immutable lowercase SHA-256 identifier."""
        if (
            not isinstance(item, str)
            or len(item) != 64
            or any(character not in "0123456789abcdef" for character in item)
        ):
            raise ValueError("Saved artifact identity must be a SHA-256 digest")
        return item

    def read(path: Path) -> dict[str, Any]:
        """Read one run-owned JSON object without following a linked directory."""
        if (
            not path.is_relative_to(root)
            or path.resolve() != path
            or not path.is_file()
        ):
            raise ValueError("Saved work must use a regular file inside its run")
        loaded: object = json.loads(path.read_text())
        if not isinstance(loaded, dict):
            raise ValueError("Saved work file must contain a JSON object")
        return cast(dict[str, Any], loaded)

    for name in counts:
        integer(host[name], name)
    for name in times:
        seconds(host[name], name)
    if host["report_seconds"] is not None:
        seconds(host["report_seconds"], "report_seconds")
    if type(host["slot_complete"]) is not bool:
        raise ValueError("Saved slot_complete must be bool")
    if any(
        host[name] > host["elapsed_seconds"] + 1e-6
        for name in times
        if name != "elapsed_seconds"
    ):
        raise ValueError("Saved phase time exceeds the complete elapsed time")
    steps, updates = host["env_steps"], host["completed_updates"]
    batch, total = config["num_envs"], config["total_env_steps"]
    epochs, length = settings["epochs"], settings["rollout_length"]
    if qmix_run:
        _check_qmix_host_counts(
            host,
            checkpoint_details["counters"],
            config,
            continuation=learner_context,
            opponent_rows=checkpoint_details["collection"].get("opponent_rows", 21),
        )
    elif pqn_run:
        _check_pqn_host_counts(
            host,
            checkpoint_details["counters"],
            config,
            continuation=learner_context,
            opponent_rows=checkpoint_details["collection"].get("opponent_rows", 21),
        )
    elif (
        {"env_steps": steps, "updates": updates} != checkpoint_details["counters"]
        or steps > total
        or steps % batch
        or updates
        != (
            math.ceil(steps / (batch * length))
            if learner_context is None
            else continuation_counts(
                steps // batch, continuation=learner_context, rollout_length=length
            )[0]
        )
        or host["actor_decisions"] > steps * 5
        or host["used_policy_samples"] != host["actor_decisions"] * epochs
        or not steps * epochs <= host["used_value_samples"] <= steps * 5 * epochs
        or host["used_policy_samples"] > host["used_value_samples"]
    ):
        raise ValueError("Saved host experience or sample counts disagree")
    present_stages = set(host) & stage_shapes.keys()
    collected = host["completed_blocks"] if qmix_run or pqn_run else updates
    if (present_stages and present_stages != stage_shapes.keys()) or (
        collected and not present_stages
    ):
        raise ValueError("Saved stage summaries are incomplete")
    for name in present_stages:
        rows = host[name]
        shape = stage_shapes[name]
        if not isinstance(rows, list):
            raise ValueError("Saved stage summary shape differs")
        rows = cast(list[Any], rows)
        if len(rows) != shape[0]:
            raise ValueError("Saved stage summary shape differs")
        for row in rows:
            if len(shape) == 2:
                if not isinstance(row, list) or len(cast(list[Any], row)) != shape[1]:
                    raise ValueError("Saved stage summary shape differs")
                for cell in cast(list[Any], row):
                    integer(cell, name)
            else:
                integer(row, name)
    if present_stages:
        for index, outcomes in enumerate(host["stage_completed"]):
            finished = sum(outcomes)
            if (
                host["stage_length_sum"][index] < finished
                or host["stage_k20_count"][index] > finished
            ):
                raise ValueError("Saved stage completion counts disagree")
            if not finished and (
                sum(host["stage_score_sums"][index]) or host["stage_length_sum"][index]
            ):
                raise ValueError("Empty stage has completed-game measurements")
        if sum(sum(row) for row in host["stage_completed"]) > steps:
            raise ValueError("Completed games exceed real transitions")

    if (
        integer(host.get("member_results_start_env_steps", 0), "Member results start")
        > steps
    ):
        raise ValueError("Saved member results start after their checkpoint")
    member_fields = set(host) & member_shapes.keys()
    if member_fields and member_fields != member_shapes.keys():
        raise ValueError("Saved member-result summaries are incomplete")
    member_rows = checkpoint_details["collection"].get("opponent_rows", 21)
    for name in member_fields:
        rows = host[name]
        if not isinstance(rows, list) or len(cast(list[Any], rows)) != member_rows:
            raise ValueError("Saved member-result row count differs")
        for row in cast(list[Any], rows):
            if (
                not isinstance(row, list)
                or len(cast(list[Any], row)) != member_shapes[name]
            ):
                raise ValueError("Saved member-result shape differs")
            for cell in cast(list[Any], row):
                integer(cell, name)
    if member_fields:
        for name in ("member_completed", "member_score_sums"):
            if any(
                recent > cumulative
                for totals, last in zip(host[name], host["last_" + name], strict=True)
                for cumulative, recent in zip(totals, last, strict=True)
            ):
                raise ValueError("Last-update member counts exceed cumulative counts")
        if sum(map(sum, host["member_completed"])) > steps:
            raise ValueError("Completed member games exceed real transitions")
    length_keys = {"member_length_sum", "last_member_length_sum"}
    present_lengths = length_keys & host.keys()
    if present_lengths and present_lengths != length_keys:
        raise ValueError("Saved member length summaries are incomplete")
    for name in present_lengths:
        values = host[name]
        if values is None:
            continue
        if not isinstance(values, list) or len(cast(list[Any], values)) != member_rows:
            raise ValueError("Saved member length rows differ")
        values = cast(list[Any], values)
        for value in values:
            integer(value, name)
        outcomes = host[
            "last_member_completed" if name.startswith("last_") else "member_completed"
        ]
        if any(
            (sum(games) == 0 and length != 0) or length < sum(games)
            for games, length in zip(outcomes, values, strict=True)
        ):
            raise ValueError("Saved member lengths disagree with completed games")
    if (
        host.get("member_length_sum") is not None
        and host.get("last_member_length_sum") is not None
        and present_lengths
        and any(
            last > total
            for last, total in zip(
                host["last_member_length_sum"], host["member_length_sum"], strict=True
            )
        )
    ):
        raise ValueError("Recent member lengths exceed cumulative lengths")
    if "ppo_exposure" in host:
        if qmix_run or pqn_run:
            raise ValueError("PPO sample counts do not belong to a Q learner")
        exposure = host["ppo_exposure"]
        names = {
            "start_env_steps",
            "policy_offset",
            "value_offset",
            "policy_source",
            "value_source",
            "policy_opponent",
            "value_opponent",
        }
        if (
            not isinstance(exposure, dict)
            or set(cast(dict[str, Any], exposure)) != names
        ):
            raise ValueError("Saved PPO exposure fields differ")
        exposure = cast(dict[str, Any], exposure)
        if integer(exposure["start_env_steps"], "PPO exposure start") > steps:
            raise ValueError("Saved PPO exposure starts after its checkpoint")
        for kind in ("policy", "value"):
            offset = integer(exposure[f"{kind}_offset"], "PPO sample offset")
            for dimension in ("source", "opponent"):
                values = exposure[f"{kind}_{dimension}"]
                if (
                    not isinstance(values, list)
                    or not values
                    or (
                        dimension == "opponent"
                        and len(cast(list[Any], values)) != member_rows
                    )
                ):
                    raise ValueError("Saved PPO exposure rows differ")
                if (
                    sum(
                        integer(value, "PPO exposure")
                        for value in cast(list[Any], values)
                    )
                    + offset
                    != host[f"used_{kind}_samples"]
                ):
                    raise ValueError(
                        "Saved PPO exposure disagrees with optimizer-used samples"
                    )
        if len(exposure["policy_source"]) != len(exposure["value_source"]):
            raise ValueError("Saved PPO source counts differ")
    checked_exposure_snapshots(
        host.get("exposure_snapshots", {}),
        read_run_events(run_dir / "run_events.jsonl")
        if host.get("exposure_snapshots")
        else [],
        run_id=metadata["run_id"],
        env_steps=steps,
    )
    _check_past_copies(root, checkpoint_details, capture_count=history_capture_count)

    ancestry = checkpoint_ancestry(root, checkpoint_details)
    if any(ancestor["schemas"] != schemas for ancestor in ancestry.values()):
        raise ValueError("Saved ancestor model differs from the training method")

    recent = host["recovery_checkpoints"]
    if not isinstance(recent, list):
        raise ValueError("Saved recovery checkpoint list is invalid")
    recent = [identifier(key) for key in cast(list[Any], recent)]
    if len(recent) > 3 or len(set(recent)) != len(recent):
        raise ValueError("Saved recovery checkpoint list is invalid")
    if any(identifier(key) not in ancestry for key in recent):
        raise ValueError("Saved retention record is outside active ancestry")
    actors = host["actors"]
    if not isinstance(actors, dict):
        raise ValueError("Saved actor paths must be a mapping")
    actors = cast(dict[str, str], actors)
    if config.get("retain_all_actors", False):
        missing = set(ancestry) - set(actors) - {checkpoint_details["checkpoint_id"]}
        if missing:
            expected = checkpoints.artifact_directory(
                root, "actors", sorted(missing)[0]
            )
            raise ValueError(
                f"Required retained actor is missing from the catalog at {expected}. "
                "Restore the exact saved export and catalog before resuming."
            )
    actor_records: dict[str, dict[str, Any]] = {}
    for key, path in cast(dict[str, Any], actors).items():
        key = identifier(key)
        expected_path = checkpoints.artifact_directory(root, "actors", key)
        if (
            key not in ancestry
            or not same_place_inside(path, expected_path, root)
            or expected_path.resolve() != expected_path
        ):
            raise ValueError("Saved actor path or continuation identity differs")
        actor = checkpoints.artifact_identity(expected_path)
        ancestor = ancestry[key]
        if (
            actor["metadata"].get("checkpoint_id") != key
            or actor["run_id"] != metadata["run_id"]
            or type(actor["seed"]) is not int
            or type(actor["env_steps"]) is not int
            or actor["seed"] != config["seed"]
            or actor["env_steps"] != ancestor["counters"]["env_steps"]
            or actor["weight_digest"] != ancestor["actor_digest"]
            or actor["input_scale"] != settings.get("input_scale", 1.0)
            or actor["spawn_frame"] != settings.get("spawn_frame", "world")
            or actor["schemas"] != ancestor["schemas"]
            or actor["schemas"] != schemas
            or (
                (qmix_run or pqn_run)
                and actor.get("optimizer_steps") != ancestor["counters"]["updates"]
            )
        ):
            raise ValueError("Saved actor identity differs from its learner boundary")
        actor_records[key] = actor

    points: set[int] = set()
    if declaration is not None:
        points = {point["env_steps"] for point in declaration["points"]}
    elif panel is not None:
        points = {
            point.env_steps
            for point in validation.resolve_validation_schedule(
                total,
                batch,
                rollout_length=length,
                fractions=config["validation_fractions"],
                initial_rounds=(settings["memory_window"] + length if pqn_run else 0),
            )
        }
    selection_actors: dict[str, str] = {
        **{key: item["actor_path"] for key, item in inherited["actors"].items()},
        **actors,
    }
    random_points: set[int] = (
        {0, total, *config["checkpoint_env_steps"]}
        if random_pairs is not None
        else set()
    )
    if continuation is not None:
        random_points = {
            point for point in random_points if point > continuation["start_env_steps"]
        }
    initial_reference = config.get("random_initialization_result")
    if initial_reference is not None and continuation is None:
        initial = next(
            (item for item in ancestry.values() if item["counters"]["env_steps"] == 0),
            None,
        )
        if initial is None or random_pairs is None:
            raise ValueError(
                "Shared Random initialization has no initial learner boundary"
            )
        validation.read_random_initialization(
            initial_reference,
            actor_digest=checkpoints._inference_digest(initial),  # pyright: ignore[reportPrivateUsage]
            seed_pairs=random_pairs,
            red_zone_depth=depth,
            deployment=metadata.get("validation_deployment"),
            task=task,
        )
    if initial_reference is not None and continuation is not None:
        from marl_battlegrounds.training._checkpoint_metadata import (
            relocated_lineage_path,
        )

        parent_context = continuation
        visited: set[str] = set()
        cur_root = root
        while True:
            parent_path = relocated_lineage_path(
                parent_context["parent_checkpoint"], anchor=cur_root
            )
            if str(parent_path) in visited or parent_path.resolve() != parent_path:
                raise ValueError("Random initialization ancestry is cyclic or linked")
            visited.add(str(parent_path))
            parent_details = checkpoints.read_checkpoint_description(parent_path)
            cur_root = parent_path.parent.parent
            if (
                checkpoints.artifact_directory(
                    parent_path.parent.parent,
                    "checkpoints",
                    parent_details["checkpoint_id"],
                )
                != parent_path
            ):
                raise ValueError("Random initialization ancestor identity differs")
            parent_chain = checkpoint_ancestry(
                parent_path.parent.parent, parent_details
            )
            initial = next(
                (
                    item
                    for item in parent_chain.values()
                    if item["counters"]["env_steps"] == 0
                ),
                None,
            )
            if initial is not None:
                if random_pairs is None:
                    raise ValueError(
                        "Shared Random initialization has no declared count"
                    )
                validation.read_random_initialization(
                    initial_reference,
                    actor_digest=checkpoints._inference_digest(initial),  # pyright: ignore[reportPrivateUsage]
                    seed_pairs=random_pairs,
                    red_zone_depth=depth,
                    deployment=parent_details["metadata"].get("validation_deployment"),
                    task=task,
                )
                break
            parent_context = parent_details["metadata"].get("continuation")
            if parent_context is None:
                raise ValueError(
                    "Shared Random initialization has no original zero boundary"
                )
    pending = host["pending"]
    if pending is not None:
        allowed_flags = (
            ({"routine", "random"},)
            if random_pairs is not None
            else ({"routine", "random"}, {"routine"})
        )
        if (
            not isinstance(pending, dict)
            or set(cast(dict[str, Any], pending)) not in allowed_flags
            or type(cast(dict[str, Any], pending)["routine"]) is not bool
            or (
                "random" in pending
                and type(cast(dict[str, Any], pending)["random"]) is not bool
            )
        ):
            raise ValueError(
                "Saved pending work must declare Boolean routine/Random flags"
            )
        if pending["routine"] != (steps in points):
            raise ValueError("Saved pending validation differs from its schedule")
        if pending.get("random", False) != (steps in random_points):
            raise ValueError(
                "Saved pending Random diagnostic differs from its schedule"
            )
        # A run's first save sits at its start: 0, or a child's parent boundary.
        start = 0 if continuation is None else continuation["start_env_steps"]
        if steps not in points | set(config["checkpoint_env_steps"]) | {start, total}:
            raise ValueError("Saved pending capture is outside its declared schedule")
    if host["final_actor"] is not None:
        if steps != total or host["final_actor"] not in actors.values():
            raise ValueError("Saved final actor is outside its completed run")
        final_id = next(
            key for key, path in actors.items() if path == host["final_actor"]
        )
        if actor_records[final_id]["env_steps"] != total:
            raise ValueError("Saved final actor has not reached the full budget")
    elif steps == total and pending is None:
        raise ValueError("Saved completed training has neither final actor nor capture")
    if host["slot_complete"] and (
        not config["slot_diagnostic"] or host["final_actor"] is None
    ):
        raise ValueError("Saved slot diagnostic completion has no declared final actor")

    seen: set[str] = set()
    routine_steps: set[int] = set()
    validation_games = 0
    for name, purpose in (
        ("routine_results", "routine"),
        ("confirmation_results", "confirmation"),
    ):
        results = host[name]
        if not isinstance(results, list) or (panel is None and results):
            raise ValueError("Saved validation results differ from the declared panel")
        for result in cast(list[Any], results):
            if not isinstance(result, dict):
                raise ValueError("Saved validation result must be an object")
            result = cast(dict[str, Any], result)
            key = identifier(result.get("checkpoint_id"))
            if panel is None or (
                key not in actor_records
                and not (purpose == "confirmation" and key in inherited["actors"])
            ):
                raise ValueError("Saved validation refers to an unknown actor")
            actor = actor_records.get(key, inherited["actors"].get(key))
            assert actor is not None
            _check_result_method(result, actor, method)
            pairs = config[f"{purpose}_seed_pairs"]
            expected_task = validation.panel_task_description(
                checkpoint_id=key,
                actor_digest=actor["actor_digest"],
                env_steps=actor["env_steps"],
                panel=panel,
                purpose=purpose,
                seed_pairs=pairs,
                red_zone_depth=depth,
                task=task,
            )
            if declaration is not None:
                expected_task = validation.declared_panel_task(
                    declaration,
                    panel,
                    checkpoint_id=key,
                    actor_digest=actor["actor_digest"],
                    env_steps=actor["env_steps"],
                    purpose=purpose,
                )
                pairs = expected_task["seed_pairs"]
            directory = checkpoints.validation_directory(root, purpose, key)
            task_file = read(directory / "task.json")
            if json.dumps(task_file, sort_keys=True, allow_nan=False) != json.dumps(
                expected_task, sort_keys=True, allow_nan=False
            ) or any(
                result.get(field) != item for field, item in expected_task.items()
            ):
                raise ValueError("Saved validation task identity differs")
            if result["task_id"] in seen or result.get("complete") is not True:
                raise ValueError("Saved validation task is duplicate or incomplete")
            seen.add(result["task_id"])
            if read(directory / "validation_summary.json") != {
                field: item
                for field, item in result.items()
                if field != "elapsed_seconds"
            }:
                raise ValueError("Saved validation summary changed")
            if (
                seconds(result.get("elapsed_seconds"), "validation elapsed_seconds")
                > host["elapsed_seconds"] + 1e-6
            ):
                raise ValueError("Saved validation follows its checkpoint time")
            _check_validation_interval(result)
            members = expected_task["members"]
            games_per_pass = 2 * len(expected_task["maps"]) * pairs
            games = games_per_pass * len(members)
            if integer(result.get("games"), "validation games") != games:
                raise ValueError("Saved validation game count differs")
            paths = result.get("pass_paths")
            if not isinstance(paths, list) or len(cast(list[Any], paths)) != len(
                members
            ):
                raise ValueError("Saved validation pass paths are incomplete")
            loaded_actor = (
                checkpoints.load_system(
                    checkpoints.artifact_directory(root, "actors", key)
                    if key in actors
                    else selection_actors[key]
                )
                if panel.schema_version == 2
                else None
            )
            deployed_actors: tuple[Any, ...] = (loaded_actor,)
            if "partners" in expected_task:
                if validation_options is None or not validation_options.get("partners"):
                    raise ValueError(
                        "Saved deployed-team games need their frozen partners"
                    )
                assert loaded_actor is not None
                deployed_actors = validation.prepare_validation_teams(
                    loaded_actor,
                    panel.methods,
                    partners=validation_options["partners"],
                    learner_slots=expected_task["learner_slots"],
                    maps=expected_task["maps"],
                    system_roster=expected_task["system_roster"],
                    opponent_roster=expected_task["opponent_roster"],
                    red_zone_depth=0.0 if depth is None else depth,
                    task=task,
                )
            for index, (path, member) in enumerate(
                zip(cast(list[Any], paths), members, strict=True)
            ):
                if not isinstance(path, str):
                    raise ValueError("Saved validation pass path must be text")
                parent = validation._cell_directory(  # pyright: ignore[reportPrivateUsage]
                    directory, expected_task, index
                )
                actual_path = parent / Path(path).name
                if (
                    not same_place_inside(path, actual_path, root)
                    or actual_path.resolve() != actual_path
                ):
                    raise ValueError("Saved validation pass is outside its task")
                pass_id = validation.validation_pass_id(
                    result["task_id"], member["name"]
                )
                if (
                    validation._saved_run(parent, pass_id) != actual_path  # pyright: ignore[reportPrivateUsage]
                    or validation._pending(  # pyright: ignore[reportPrivateUsage]
                        actual_path,
                        pass_id=pass_id,
                        total=games_per_pass,
                    )
                    != 0
                ):
                    raise ValueError("Saved validation pass is missing or incomplete")
                if panel.schema_version == 2:
                    validation._verify_panel_pass(  # pyright: ignore[reportPrivateUsage]
                        actual_path,
                        deployed_actors[cast(int, member.get("partner_index", 0))],
                        panel.methods[cast(int, member.get("opponent_index", index))],
                        task=expected_task,
                        member_index=index,
                        num_envs=min(32, batch),
                    )
                if "partners" in expected_task:
                    sampling = read(parent / "sampling_facts.json")
                    if sampling.get("deployment") != validation._deployment_cell(  # pyright: ignore[reportPrivateUsage]
                        expected_task, index
                    ):
                        raise ValueError("Saved validation team constituents differ")
                    validation._read_pass_sampling(  # pyright: ignore[reportPrivateUsage]
                        actual_path,
                        task_id=expected_task["task_id"],
                        pass_id=pass_id,
                    )
            validation_games += games
            if purpose == "routine":
                if (
                    actor["env_steps"] not in points
                    or actor["env_steps"] in routine_steps
                ):
                    raise ValueError(
                        "Saved routine validation schedule is inconsistent"
                    )
                routine_steps.add(actor["env_steps"])
    random_steps: set[int] = set()
    results = host.get("random_results", [])
    if not isinstance(results, list) or (random_pairs is None and results):
        raise ValueError("Saved Random results differ from their enabled settings")
    for result in cast(list[Any], results):
        if not isinstance(result, dict):
            raise ValueError("Saved Random result must be an object")
        result = cast(dict[str, Any], result)
        point = integer(result.get("env_steps"), "Random env_steps")
        if point not in random_points or point in random_steps or point > steps:
            raise ValueError("Saved Random captures differ from their exact schedule")
        random_steps.add(point)
        current_actor = next(
            (actor for actor in actor_records.values() if actor["env_steps"] == point),
            None,
        )
        if current_actor is None:
            raise ValueError("Saved Random result has no current-run actor capture")
        _check_result_method(result, current_actor, method)
        reused = point == 0 and initial_reference is not None
        if result.get("reused_initialization") is not reused or result.get(
            "reference_path"
        ) != (str(Path(cast(str, initial_reference)).absolute()) if reused else None):
            raise ValueError(
                "Saved Random initialization reference differs from config"
            )
        key = current_actor["metadata"]["checkpoint_id"]
        if not reused and (
            result.get("actor_path") != actors[key]
            or not same_place_inside(
                result.get("summary_path"),
                checkpoints.validation_directory(root, "random", key)
                / "validation_summary.json",
                root,
            )
        ):
            raise ValueError("Saved Random evidence is outside its current-run capture")
        validation.verify_random_result(
            result,
            actor_digest=current_actor["actor_digest"],
            seed_pairs=cast(int, random_pairs),
            checkpoint_id=None if reused else key,
            env_steps=point,
            red_zone_depth=depth,
            deployment=metadata.get("validation_deployment"),
            task=task,
            run_dir=None if reused else root,
        )
        if result["task_id"] in seen:
            raise ValueError("Saved Random task is duplicated")
        seen.add(result["task_id"])
        if (
            seconds(result["elapsed_seconds"], "Random elapsed_seconds")
            > host["elapsed_seconds"] + 1e-6
            or seconds(result["training_seconds"], "Random training_seconds")
            > host["training_seconds"] + 1e-6
        ):
            raise ValueError("Saved Random capture follows its checkpoint time")
        if not reused:
            validation_games += result["games"]
    required_random = {point for point in random_points if point <= steps}
    if pending is not None and pending.get("random"):
        required_random.discard(steps)
    if not required_random <= random_steps:
        raise ValueError("Saved Random diagnostic coverage is incomplete")
    required_points = {point for point in points if point <= steps}
    if pending is not None and pending["routine"]:
        required_points.discard(steps)
    if (
        not required_points <= routine_steps
        or host["validation_games"] != validation_games
    ):
        raise ValueError("Saved completed validation coverage is incomplete")
    confirmations = host["confirmation_results"]
    rule = metadata.get("selection_rule", "saved")
    routine_results = host["routine_results"]
    if (
        declaration is not None
        and panel is not None
        and host["final_actor"] is not None
    ):
        routine_results, confirmations, _ = validation.selection_validation_results(
            routine_results,
            confirmations,
            inherited,
            declaration=declaration,
            panel=panel,
            final_checkpoint_id=next(
                key for key, path in actors.items() if path == host["final_actor"]
            ),
            rule=rule,
        )
    if confirmations:
        if host["final_actor"] is None:
            raise ValueError("Saved confirmation has no final checkpoint")
        candidates = analysis.confirmation_candidates(
            routine_results,
            final_checkpoint_id=next(
                key for key, path in actors.items() if path == host["final_actor"]
            ),
            rule=rule,
        )
        if not {row["checkpoint_id"] for row in confirmations} <= set(candidates):
            raise ValueError("Saved confirmation includes an unselected candidate")
    if host["selection"] is None:
        if host["selected_actor"] is not None:
            raise ValueError("Saved selected actor has no selection result")
    else:
        if not confirmations or host["final_actor"] is None:
            raise ValueError("Saved selection has no completed confirmation")
        candidates = analysis.confirmation_candidates(
            routine_results,
            final_checkpoint_id=next(
                key for key, path in actors.items() if path == host["final_actor"]
            ),
            rule=rule,
        )
        if {row["checkpoint_id"] for row in confirmations} != set(candidates):
            raise ValueError("Saved selection is missing confirmation candidates")
        chosen = analysis.select_checkpoint(confirmations, rule=rule)
        if declaration is not None:
            chosen.update(
                routine_comparison=validation.validation_root_comparison(
                    routine_results,
                    allow_different_roots=declaration["allow_different_roots"],
                ),
                confirmation_comparison=validation.validation_root_comparison(
                    confirmations,
                    allow_different_roots=declaration["allow_different_roots"],
                ),
            )
        if (
            host["selection"] != chosen
            or host["selected_actor"] != selection_actors[chosen["checkpoint_id"]]
        ):
            raise ValueError("Saved selection or selected actor identity differs")


def qmix_fixed_block_counts(
    rounds: int, *, rollout_length: int, minimum: int
) -> tuple[int, int]:
    """Count a QMIX run's blocks and learning blocks for fixed-length blocks.

    Parameters
    ----------
    rounds : int
        Real rounds collected per game (env steps divided by games).
    rollout_length : int
        Rounds in each block; the last block may be shorter.
    minimum : int
        min_buffer_size: a block learns once the rows stored per game after its
        insertion reach it.

    Returns
    -------
    tuple[int, int]
        (completed blocks, learning blocks) as exact Python integers.

    Examples
    --------
    >>> qmix_fixed_block_counts(20, rollout_length=4, minimum=6)
    (5, 4)
    """
    blocks = -(-rounds // rollout_length)
    first = max(1, -(-minimum // rollout_length))
    if rounds < minimum:
        return blocks, 0
    return blocks, blocks - first + 1


def _check_qmix_host_counts(
    host: dict[str, Any],
    counters: dict[str, Any],
    config: dict[str, Any],
    *,
    continuation: LearnerContinuation | None = None,
    opponent_rows: int = 21,
) -> None:
    """Check a QMIX run's saved host counts with fixed-block arithmetic.

    host holds the runner's exact Python-integer totals, counters the learner
    checkpoint's saved counters and config the saved run config. Blocks are
    rollout_length rounds, the last one shorter; a block learns once the rows
    stored per game reach min_buffer_size. Every ready block takes epochs
    optimizer steps of sample_batch_size sequences with S-1 TD pairs each.
    continuation is the checked child boundary, or None for the original
    zero-based block schedule. A child retains cumulative counters across partial
    parent blocks. Raises ValueError on disagreement; reads and changes no files.
    """
    settings = config["qmix"]
    batch, total = config["num_envs"], config["total_env_steps"]
    steps, updates = host["env_steps"], host["completed_updates"]
    length, minimum = settings["rollout_length"], settings["min_buffer_size"]
    blocks, learning = qmix_fixed_block_counts(
        steps // batch, rollout_length=length, minimum=minimum
    )
    if continuation is not None:
        from marl_battlegrounds.training._continuation_schedules import (
            continuation_counts,
        )

        blocks, learning = continuation_counts(
            steps // batch,
            continuation=continuation,
            rollout_length=length,
            minimum=minimum,
        )
    pairs = host["used_td_pairs"]
    exposure = host["sampled_exposure"]
    marginals = ("by_stage", "by_source", "by_opponent")
    exposure_ok = (
        isinstance(exposure, dict)
        and set(cast(dict[str, Any], exposure)) == set(marginals)
        and all(
            isinstance(exposure[name], list)
            and len(cast(list[Any], exposure[name])) >= 1
            and all(
                type(cell) is int and cell >= 0
                for cell in cast(list[Any], exposure[name])
            )
            and sum(cast(list[int], exposure[name])) == pairs
            for name in marginals
        )
        and len(cast(list[Any], exposure["by_stage"])) == 17
        and len(cast(list[Any], exposure["by_opponent"])) == opponent_rows
    )
    if (
        {
            "env_steps": steps,
            "updates": updates,
            "completed_blocks": host["completed_blocks"],
            "learning_blocks": host["learning_blocks"],
        }
        != counters
        or steps > total
        or steps % batch
        or host["completed_blocks"] != blocks
        or host["learning_blocks"] != learning
        or updates != learning * settings["epochs"]
        or host["actor_decisions"] > steps * 5
        or host["sampled_sequences"] != updates * settings["sample_batch_size"]
        or pairs != host["sampled_sequences"] * (settings["sample_sequence_length"] - 1)
        or not pairs <= host["used_agent_utilities"] <= 5 * pairs
        or not exposure_ok
    ):
        raise ValueError("Saved host experience or sample counts disagree")


def _check_pqn_host_counts(
    host: dict[str, Any],
    counters: dict[str, Any],
    config: dict[str, Any],
    *,
    continuation: LearnerContinuation | None = None,
    opponent_rows: int = 21,
) -> None:
    """Check a PQN-VDN run's saved host counts with offset-block arithmetic.

    Parameters
    ----------
    host : dict
        The runner's exact Python-integer totals.
    counters : dict
        The learner checkpoint's saved counters.
    config : dict
        The saved run config, whose "pqn" block gives T, H, epochs and
        minibatches.
    continuation : LearnerContinuation or None, default=None
        Checked child block origin and cumulative counts. None uses the original
        warmup-offset schedule. A child never repeats completed warmup blocks.
        A stored reward reset excludes its clean-row refill from sample totals.

    Raises
    ------
    ValueError
        Any count disagrees. With r rounds and k learned blocks: r is a
        reachable boundary (``validation._collection_boundary`` with W = H + T
        initial rounds), completed_blocks is its ordinal, k is that ordinal
        less ceil(W / T) (never below 0), updates is k * E * M, used_sequences
        is k * E * B, used_td_pairs is E * B * ((r - W) + k * (H - 1)) (0 before
        learning), used_prefix_td_pairs is k * E * B * H, utilities lie
        between 1 and 5 per pair, and each used_exposure marginal (17 stages,
        the source bank, the declared stable opponent rows) sums to used_td_pairs.

    Notes
    -----
    Host-only arithmetic on exact integers that may exceed int32; reads and
    changes nothing else.
    """
    from marl_battlegrounds.training.validation import (
        _collection_boundary,  # pyright: ignore[reportPrivateUsage]
    )

    settings = config["pqn"]
    batch, total = config["num_envs"], config["total_env_steps"]
    steps, updates = host["env_steps"], host["completed_updates"]
    length, window = settings["rollout_length"], settings["memory_window"]
    epochs, groups = settings["epochs"], settings["num_minibatches"]
    initial = window + length
    if steps > total or steps % batch or total % batch:
        raise ValueError("Saved host experience or sample counts disagree")
    rounds = steps // batch
    if continuation is None:
        reachable, blocks = _collection_boundary(
            rounds,
            total_env_steps=total // batch,
            num_envs=1,
            rollout_length=length,
            initial_rounds=initial,
        )
        learning = max(0, blocks - -(-initial // length))
    else:
        from marl_battlegrounds.training._continuation_schedules import (
            continuation_boundary,
        )

        reachable, blocks, learning = continuation_boundary(
            rounds,
            total_rounds=total // batch,
            continuation=continuation,
            rollout_length=length,
            initial_rounds=initial,
        )
    pairs = host["used_td_pairs"]
    from marl_battlegrounds.training._continuation_schedules import (
        pqn_learning_rounds,
    )

    learned_rows = pqn_learning_rounds(
        rounds,
        continuation=continuation,
        initial_rounds=initial,
        memory_window=window,
    )
    expected_pairs = epochs * batch * (learned_rows + learning * (window - 1))
    exposure = host["used_exposure"]
    marginals = ("by_stage", "by_source", "by_opponent")
    exposure_ok = (
        isinstance(exposure, dict)
        and set(cast(dict[str, Any], exposure)) == set(marginals)
        and all(
            isinstance(exposure[name], list)
            and len(cast(list[Any], exposure[name])) >= 1
            and all(
                type(cell) is int and cell >= 0
                for cell in cast(list[Any], exposure[name])
            )
            and sum(cast(list[int], exposure[name])) == pairs
            for name in marginals
        )
        and len(cast(list[Any], exposure["by_stage"])) == 17
        and len(cast(list[Any], exposure["by_opponent"])) == opponent_rows
    )
    if (
        {
            "env_steps": steps,
            "updates": updates,
            "completed_blocks": host["completed_blocks"],
            "learning_blocks": host["learning_blocks"],
        }
        != counters
        or reachable != rounds
        or host["completed_blocks"] != blocks
        or host["learning_blocks"] != learning
        or updates != learning * epochs * groups
        or host["actor_decisions"] > steps * 5
        or host["used_sequences"] != learning * epochs * batch
        or pairs != expected_pairs
        or host["used_prefix_td_pairs"] != learning * epochs * batch * window
        or not pairs <= host["used_agent_utilities"] <= 5 * pairs
        or not exposure_ok
    ):
        raise ValueError("Saved host experience or sample counts disagree")


def _check_result_method(
    result: dict[str, Any], actor: dict[str, Any], method: str
) -> None:
    """Match a saved validation result's method fields to its actor.

    A QMIX, PQN-VDN or PQN-IQL run's results must name that method ("qmix",
    "pqn_vdn" or "pqn_iql") and carry the actor's integer optimizer_steps (from
    artifact_identity); a PPO run's results must carry neither field.

    Parameters
    ----------
    result : dict
        One saved routine, confirmation or Random result.
    actor : dict
        The artifact identity of the actor the result evaluated.
    method : str
        The run's training method name, such as "mappo", "qmix", "pqn_vdn"
        or "pqn_iql".

    Raises
    ------
    ValueError
        A QMIX, PQN-VDN or PQN-IQL result names another method, or its
        optimizer_steps is not the actor's integer count; or a PPO result
        carries method or optimizer_steps.
    """
    from marl_battlegrounds.baselines.methods import Q_METHODS

    if method in Q_METHODS:
        label = {"qmix": "QMIX", "pqn_vdn": "PQN-VDN", "pqn_iql": "PQN-IQL"}[method]
        if result.get("method") != method:
            raise ValueError(f"Saved {label} result names another method")
        steps = result.get("optimizer_steps")
        if type(steps) is not int or steps != actor.get("optimizer_steps"):
            raise ValueError(f"Saved {label} result differs from its optimizer count")
    elif "method" in result or "optimizer_steps" in result:
        raise ValueError("Saved PPO result carries QMIX or PQN-VDN fields")


def read_run_events(path: Path) -> list[dict[str, Any]]:
    """Read append-only events, marking torn or malformed lines as unknown work.

    Unlike update logs, event history can preserve an interrupted fragment before
    a resumed attempt. Every invalid line, including a final line without its
    newline, becomes an incomplete_event marker. No success or score is inferred
    from that fragment. Original bytes stay untouched; absent files give [].
    """
    if not path.exists():
        return []
    result: list[dict[str, Any]] = []
    for index, line in enumerate(path.read_text().splitlines(keepends=True), start=1):
        try:
            value: object = json.loads(line)
            if not line.endswith("\n") or not isinstance(value, dict):
                raise ValueError("Incomplete event")
            result.append(cast(dict[str, Any], value))
        except ValueError:
            result.append({"event": "incomplete_event", "line": index})
    return result


def exposure_event_digest(event: Mapping[str, Any]) -> str:
    """Hash one finite exposure event, including its identity and exact rows.

    Use ordinary sorted compact JSON bytes. The digest lives in checkpoint host
    metadata, not in the event itself. This host helper reads and writes no files.
    """
    return hashlib.sha256(
        json.dumps(
            dict(event), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def checked_exposure_snapshots(
    mapping: object, events: list[dict[str, Any]], *, run_id: str, env_steps: int
) -> dict[str, dict[str, Any]]:
    """Validate checkpoint-accepted exposure rows before recovery or reporting.

    mapping is the saved boundary ID -> event ID/digest mapping, or an empty
    mapping for legacy metadata. events comes from read_run_events; torn and
    unrelated rows remain raw attempt evidence. Referenced events must exist
    exactly once, match their saved digest/run/boundary and contain finite clocks
    and nonnegative marginal counts. Return the checked boundary-to-event map.
    Raise ValueError for missing, duplicate, corrupt or later-than-checkpoint
    evidence. No files or source mappings change.
    """
    if not isinstance(mapping, dict):
        raise ValueError("Saved exposure snapshots must be a mapping")
    by_id: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if event.get("event") == "exposure_snapshot":
            identifier = event.get("event_id")
            if isinstance(identifier, str):
                by_id.setdefault(identifier, []).append(event)
    result: dict[str, dict[str, Any]] = {}
    for boundary, reference in cast(dict[Any, Any], mapping).items():
        if not isinstance(boundary, str) or not isinstance(reference, dict):
            raise ValueError("Saved exposure boundary or reference is invalid")
        reference = cast(dict[str, Any], reference)
        if set(reference) != {"event_id", "digest"}:
            raise ValueError("Saved exposure reference fields are invalid")
        identifier, digest = reference["event_id"], reference["digest"]
        if not isinstance(identifier, str) or not isinstance(digest, str):
            raise ValueError("Saved exposure event identity is invalid")
        matches = by_id.get(identifier, [])
        if len(matches) != 1 or exposure_event_digest(matches[0]) != digest:
            raise ValueError("Saved exposure event is missing, duplicated or changed")
        event = matches[0]
        actual = event.get("actual_env_steps")
        requested = event.get("requested_env_steps")
        rows = event.get("rows")
        if (
            event.get("run_id") != run_id
            or event.get("boundary_id") != boundary
            or type(actual) is not int
            or not 0 <= actual <= env_steps
            or boundary != f"{run_id}:{actual}"
            or not isinstance(event.get("attempt_id"), str)
            or not isinstance(requested, list)
            or not requested
            or any(
                type(value) is not int or not 0 <= value <= actual
                for value in cast(list[Any], requested)
            )
            or not isinstance(rows, list)
            or not rows
            or not isinstance(event.get("purposes"), list)
            or not event["purposes"]
            or any(
                purpose not in ("initial", "routine_validation", "final")
                for purpose in event["purposes"]
            )
        ):
            raise ValueError("Saved exposure event boundary is invalid")
        for name in ("training_seconds", "elapsed_seconds", "wall_seconds"):
            value = event.get(name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(cast(float, value))
                or cast(float, value) < 0
            ):
                raise ValueError("Saved exposure clock is invalid")
        seen: set[tuple[str, str]] = set()
        for row in cast(list[Any], rows):
            if not isinstance(row, dict):
                raise ValueError("Saved exposure rows must be objects")
            row = cast(dict[str, Any], row)
            dimension, group = row.get("dimension"), row.get("group_id")
            if (
                not isinstance(dimension, str)
                or dimension
                not in {
                    "stage",
                    "source",
                    "map",
                    "opponent",
                    "opponent_source",
                }
                or not isinstance(group, str)
            ):
                raise ValueError("Saved exposure dimension is invalid")
            key = (dimension, group)
            if key in seen:
                raise ValueError("Saved exposure group is duplicated")
            seen.add(key)
            reasons = row.get("unavailable_reasons")
            if not isinstance(reasons, dict):
                raise ValueError("Saved exposure missing-data reasons are invalid")
            for name in (
                "starts",
                "real_transitions",
                "wins",
                "draws",
                "losses",
                "length_sum",
                "completed_games",
                "used_policy_samples",
                "used_value_samples",
                "used_td_pairs",
            ):
                value = row.get(name)
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError(
                        "Saved exposure counts must be nonnegative integers"
                    )
                if value is None and not isinstance(reasons.get(name), str):
                    raise ValueError("Missing exposure count needs its reason")
            outcomes = [row.get(name) for name in ("wins", "draws", "losses")]
            if row.get("completed_games") is not None and (
                any(value is None for value in outcomes)
                or row["completed_games"] != sum(cast(list[int], outcomes))
            ):
                raise ValueError(
                    "Saved exposure outcomes disagree with completed games"
                )
        result[boundary] = event
    return result
