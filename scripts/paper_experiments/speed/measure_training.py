"""Time training and its memory for one method at one number of parallel games.

The run uses the settings of the paper's ten runs, and only the number of games
changes. ``--opponents self`` plays every game against the current weights.
``--opponents paper`` plays the opponents that the paper's runs meet at their start:
60% the learner itself, 20% its saved copies, 15% six released teams and 5% the three
scripted bots. The script trains ``--updates`` updates, leaves out the first
``--warm-up`` and adds one row for each of the others to a CSV file:

    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    python scripts/paper_experiments/speed/measure_training.py \\
        mappo 512 speed.csv --run-dir runs/speed-mappo-512

``--full-run`` keeps the paper's saves and validation checks too and adds one more row:
the time a whole run of 250,675,200 game steps would take, computed from this part as
full_run_seconds describes. On six finished runs, the first 10 million steps gave the
real time within 2%. Leave out enough first updates for the saved copies to exist, here
90:

    python scripts/paper_experiments/speed/measure_training.py \\
        happo 512 speed.csv --run-dir runs/speed-happo \\
        --full-run --updates 611 --warm-up 90

``--runs-at-once`` starts several equal runs on the same card and keeps only the updates
that they all shared. NVIDIA's MPS service (``nvidia-cuda-mps-control -d``) lets them
use the card at the same moment instead of in turns:

    python scripts/paper_experiments/speed/measure_training.py \\
        mappo 512 speed.csv --run-dir runs/speed-three --runs-at-once 3 --updates 300

One update collects 32 ticks of every game and learns from them (QMIX and PQN-VDN use
their own lengths). Its seconds cover both, but no validation. Run each measurement in
its own process, because memory is the peak of the whole process. A number of games
that does not fit on the card leaves one row that says so. Needs the ``training`` extra.
"""

import argparse
import csv
import datetime
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import yaml
from measure_simulator import out_of_memory, write_rows

from marl_battlegrounds import training

LAUNCH_FILES = Path(__file__).resolve().parents[1] / "tdm_baselines" / "final"


def paper_opponents(
    method: str,
) -> tuple[dict[str, float], dict[str, str], list[str]]:
    """Read the opponents that a method's ten runs meet at their start.

    Parameters
    ----------
    method : str
        A method with a launch file in tdm_baselines/final.

    Returns
    -------
    shares : dict of str to float
        Each opponent's weight in the draw, without opponents of weight 0.
    references : dict of str to str
        Where ``train`` loads each released team from.
    panel : list of str
        The released teams of the validation checks.
    """
    study = yaml.safe_load((LAUNCH_FILES / f"{method}.yaml").read_text())
    case = study["cases"][0]
    shares = {
        name: float(share)
        for name, share in case["config"]["opponents"].items()
        if share > 0
    }
    released = case["runtime"]["opponents"]
    references = {name: released[name] for name in shares if name in released}
    return shares, references, case["runtime"]["validation_opponents"]


def full_run_seconds(run_dir: Path, tuned: training.TrainConfig, warm_up: int) -> float:
    """Compute how long a whole run takes from the records of its first part.

    Parameters
    ----------
    run_dir : Path
        A finished run of the first part, with the whole run's saves and at least one
        routine validation check after its warm-up.
    tuned : TrainConfig
        The whole run's settings.
    warm_up : int
        Updates after the first one that belong to the start, because they still
        compile programs or have no saved copies to play against.

    Returns
    -------
    float
        Seconds: the start, as it was, until the warm-up ends, with the check at step
        0; then the time from there to the last update without its checks, scaled to
        the whole run's game steps; then each later check at the median time of those
        measured; and the final replays of the three best saves, which play twice a
        check's games.
    """
    updates = read_records(run_dir / "training_updates.jsonl")
    first, last = updates[warm_up], updates[-1]
    checks: list[float] = []
    inside = 0.0
    begin: float | None = None
    end = 0.0

    def close() -> None:
        """Count the check that began at ``begin`` and ended at ``end``."""
        nonlocal inside
        if begin is not None and end >= begin:
            checks.append(end - begin)
            if begin < last["wall_seconds"]:
                inside += end - begin

    for event in read_records(run_dir / "run_events.jsonl"):
        if event["event"] == "validation_complete":
            end = float(event["wall_seconds"])
        elif event["event"] == "validation_task":
            close()
            now = float(event["wall_seconds"])
            counts = event["purpose"] == "routine" and now >= first["wall_seconds"]
            begin = now if counts else None
    close()
    work = last["wall_seconds"] - first["wall_seconds"] - inside
    share = (tuned.total_env_steps - first["env_steps"]) / (
        last["env_steps"] - first["env_steps"]
    )
    games = len(tuned.validation_fractions) + 3 * 2
    return first["wall_seconds"] + work * share + games * statistics.median(checks)


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read a run's records, one JSON object per line."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def measure(
    method: str,
    games: int,
    opponents: str,
    updates: int,
    warm_up: int,
    run_dir: Path,
    full_run: bool = False,
) -> list[dict[str, object]]:
    """Train for a few updates and read their times from the run's own records.

    Parameters
    ----------
    method : str
        A method's name in ``training.tuned_config``.
    games : int
        Parallel games.
    opponents : str
        "self" or "paper", as the module's docstring describes.
    updates, warm_up : int
        Updates to train, and how many of the first ones to leave out.
    run_dir : Path
        New folder for the training run.
    full_run : bool, default=False
        Keep the paper's saves and checks, and add the row of the whole run.

    Returns
    -------
    list of dict
        One row per counted update, with the columns of measure_simulator.COLUMNS.
        ``compile_seconds`` is the first update's time, which compiles the program. The
        row of the whole run has the program "full run, computed".
    """
    tuned = training.tuned_config(cast(Any, method))
    learner = {"qmix": tuned.qmix, "pqn_vdn": tuned.pqn, "pqn_iql": tuned.pqn}
    steps = games * cast(Any, learner.get(method, tuned.ppo)).rollout_length
    shares, references, panel = {"self": 1.0}, dict[str, str](), list[str]()
    if opponents == "paper":
        shares, references, panel = paper_opponents(method)
    changes: dict[str, Any] = {
        "num_envs": games,
        "total_env_steps": steps * updates,
        "opponents": shares,
        "verbose": False,
    }
    if full_run:
        changes |= {
            "validation_opponents": tuple(panel),
            "validation_fractions": (0.25, 0.5, 0.75, 1.0),
        }
    else:
        changes |= {
            "keep_past": tuned.keep_past if "past" in shares else 0,
            "past_capture_interval": 300 * games,
            "validation_fractions": (1.0,),
            "validation_maps": (42,),
            "routine_seed_pairs": 1,
            "confirmation_seed_pairs": 1,
            "checkpoint_interval_updates": 10**8,
        }
    config = training.tuned_config(cast(Any, method), **changes)
    training.train(config, output_dir=run_dir, opponents=references or None)
    records = read_records(run_dir / "training_updates.jsonl")
    seconds = [float(record["collection_update_seconds"]) for record in records]
    played = [int(record["env_steps"]) for record in records]
    memory = json.loads((run_dir / "status.json").read_text())["memory"]
    same: dict[str, object] = {
        "method": method,
        "games": games,
        "peak_gpu_bytes": (memory["jax_allocator"] or {}).get("peak_bytes_in_use"),
        "peak_host_bytes": memory["process_peak_ram_bytes"],
        "compile_seconds": f"{seconds[0]:.1f}",
        "note": "",
    }
    rows = [
        same
        | {
            "program": f"training, {opponents}",
            "call": call,
            "seconds": f"{seconds[call]:.4f}",
            "game_steps": played[call] - played[call - 1],
        }
        for call in range(warm_up, len(seconds))
    ]
    if full_run:
        whole = {
            "program": "full run, computed",
            "call": 1,
            "seconds": f"{full_run_seconds(run_dir, tuned, warm_up):.0f}",
            "game_steps": tuned.total_env_steps,
        }
        rows.append(same | whole)
    return rows


def shared_updates(run_dirs: list[Path], warm_up: int) -> list[set[int]]:
    """Find the updates that every run trained while all the others trained too.

    Parameters
    ----------
    run_dirs : list of Path
        Finished runs that shared a card.
    warm_up : int
        First updates of each run to leave out.

    Returns
    -------
    list of set of int
        For each run, the numbers of its updates, from 0, that began after the last run
        had warmed up and ended before the first run had finished its last one.
    """
    spans: list[list[tuple[float, float]]] = []
    for run_dir in run_dirs:
        status = json.loads((run_dir / "status.json").read_text())
        written = datetime.datetime.fromisoformat(status["updated_at"]).timestamp()
        origin = written - float(status["wall_seconds"])
        spans.append(
            [
                (end - float(record["collection_update_seconds"]), end)
                for record in read_records(run_dir / "training_updates.jsonl")
                for end in [origin + float(record["wall_seconds"])]
            ]
        )
    begin = max(span[warm_up - 1][1] for span in spans)
    end = min(span[-1][1] for span in spans)
    return [
        {
            number
            for number, (start, stop) in enumerate(span)
            if number >= warm_up and start >= begin and stop <= end
        }
        for span in spans
    ]


def measure_together(options: argparse.Namespace) -> list[dict[str, object]]:
    """Train several equal runs at once, each in its own process.

    Parameters
    ----------
    options : argparse.Namespace
        This script's options. Run ``i`` trains in ``run_dir/run-i``.

    Returns
    -------
    list of dict
        The rows of measure for the updates that all runs shared. The program names the
        run, such as "training, self, run 1 of 3", so the speed of the card is the sum
        of the runs' speeds and its memory the sum of their peaks. If one run does not
        fit on the card, one row says so.
    """
    count = options.runs_at_once
    folders = [options.run_dir / f"run-{run}" for run in range(1, count + 1)]
    options.run_dir.mkdir(parents=True)
    copies = [
        subprocess.Popen(
            [
                *(sys.executable, __file__, options.method, str(options.games)),
                *(f"{folder}.csv", "--run-dir", str(folder)),
                *("--opponents", options.opponents),
                *("--updates", str(options.updates)),
                *("--warm-up", str(options.warm_up)),
            ]
        )
        for folder in folders
    ]
    if any([copy.wait() for copy in copies]):
        raise RuntimeError(f"A run stopped with an error; see {options.run_dir}.")
    tables: list[list[dict[str, object]]] = []
    for folder in folders:
        with Path(f"{folder}.csv").open(newline="") as file:
            tables.append([dict(row) for row in csv.DictReader(file)])
    full = [row for table in tables for row in table if row["note"]]
    if full:
        return [full[0] | {"program": f"{full[0]['program']}, {count} at once"}]
    rows = [
        row | {"program": f"{row['program']}, run {run} of {count}"}
        for run, (table, shared) in enumerate(
            zip(tables, shared_updates(folders, options.warm_up), strict=True), 1
        )
        for row in table
        if int(str(row["call"])) in shared
    ]
    if len({row["program"] for row in rows}) < count:
        raise RuntimeError("The runs shared no update; train more --updates.")
    return rows


def main() -> None:
    """Measure one method at one number of games and add its rows to the file."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("method", help="for example mappo, happo, tarmac or qmix")
    parser.add_argument("games", type=int, help="parallel games")
    parser.add_argument("output", type=Path, help="CSV file; rows are added at its end")
    parser.add_argument("--run-dir", type=Path, required=True, help="new folder")
    parser.add_argument("--opponents", choices=("self", "paper"), default="paper")
    parser.add_argument("--updates", type=int, default=40, help="updates to train")
    parser.add_argument("--warm-up", type=int, default=10, help="first ones to ignore")
    parser.add_argument(
        "--full-run", action="store_true", help="add the time of a whole run"
    )
    parser.add_argument(
        "--runs-at-once", type=int, default=1, help="equal runs that share the card"
    )
    options = parser.parse_args()
    if options.runs_at_once < 1 or (options.runs_at_once > 1 and options.full_run):
        parser.error("--runs-at-once must be at least 1, and 1 with --full-run")
    if options.games < 2 or options.games % 2:
        parser.error("games must be an even number")
    if options.full_run and options.opponents != "paper":
        parser.error("--full-run needs the paper's opponents")
    if not 0 < options.warm_up < options.updates:
        parser.error("--warm-up must be at least 1 and below --updates")
    if options.runs_at_once > 1:
        write_rows(options.output, measure_together(options))
        return
    rows: list[dict[str, object]]
    try:
        rows = measure(
            options.method,
            options.games,
            options.opponents,
            options.updates,
            options.warm_up,
            options.run_dir,
            options.full_run,
        )
    except Exception as error:
        if not out_of_memory(error):
            raise
        rows = [
            {
                "program": f"training, {options.opponents}",
                "method": options.method,
                "games": options.games,
                "note": "out of memory",
            }
        ]
    write_rows(options.output, rows)


if __name__ == "__main__":
    main()
