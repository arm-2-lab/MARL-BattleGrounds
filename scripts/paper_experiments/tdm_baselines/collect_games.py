"""Turn the played games into the small tables that make_tables.py reads.

    python scripts/paper_experiments/tdm_baselines/collect_games.py \\
        round-robin GAMES FIELD RESULTS

``round-robin`` reads round_robin.py's folder and writes pairings.csv and
team_metrics.csv. ``scenarios``, ``strangers`` and ``messages`` read extra_games.py's
folders and write scenarios.csv with scenario_targets.csv, strangers.csv and
messages.csv. All of them stop at a missing job or game.

``curves`` reads the validation checks of finished training studies, one
METHOD=STUDY_FOLDER for each study, and writes learning_curves.csv:

    python scripts/paper_experiments/tdm_baselines/collect_games.py \\
        curves RESULTS mappo=/data/mappo/study happo=/data/happo/study

A game's margin is its points minus the opponent's, limited to 20 either way. Wins,
draws and losses are the game's own result, so a game that runs out of time is a draw
even when one team leads on points. No GPU is needed.
"""

import argparse
import csv
import functools
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from round_robin import GAMES, MAPS, Team, read_field

from marl_battlegrounds.evaluation.metric_catalog import METRIC_COLUMNS_BY_NAME
from marl_battlegrounds.experiments.tournament_analysis import (
    MEASURES,
    RATIOS,
    SCREEN_COLUMNS,
    per_tick,
)

MARGIN_LIMIT = 20
SCENARIO_GAMES = 256  # per team and scenario
RANDOM_RUNS = 10  # seeds of random play in the scenarios
# What TarMAC's agents hear in the message test.
MESSAGES = ("as-trained", "own", "shuffled", "off")
# Recurrent MAPPO is TarMAC without messages, so it is compared, not played against.
MESSAGE_OPPONENTS = (
    "ippo",
    "ff_mappo",
    "ff_ippo",
    "happo",
    "qmix",
    "pqn_vdn",
    "pqn_iql",
)
A_WINS, B_WINS, DRAW = "1", "2", "3"  # the outcome column of episodes.csv
CLASS_NAMES = {"1": "Mage", "2": "Warrior", "3": "Hunter", "4": "Rogue", "5": "Priest"}
# The abilities that act on another agent, by class and column; Burst acts on its Mage.
AIMED = {
    "Mage": {"Basic": "basic_applications"},
    "Warrior": {"Basic": "basic_applications", "Charge": "ultimate_applications"},
    "Hunter": {
        "Basic": "basic_applications",
        "Freezing Trap": "ultimate_applications",
    },
    "Rogue": {
        "Basic": "basic_applications",
        "Crippling Poison": "ultimate_applications",
    },
    "Priest": {"Heal": "basic_applications", "Salvation": "ultimate_applications"},
}
RUN_COLUMNS = 5  # a metrics row starts with run, phase, pass, episode and seed id

Row = dict[str, str]
Floats = NDArray[np.float64]


@dataclass(frozen=True)
class Pairing:
    """One round-robin pairing's results, from Team A's side.

    Attributes
    ----------
    team_a, team_b : str
        The two teams' names.
    method_a, method_b : str
        Their methods.
    wins, draws, losses : int
        Games Team A won, drew and lost.
    draws_with_leader : int
        Drawn games in which one team had more points.
    margin : float
        Mean margin per game, each game limited to 20 points either way.
    unlimited_margin : float
        Mean margin per game without that limit.
    kills, deaths, opponent_kills, opponent_deaths : float
        Means per game.
    distinct_games : int
        Games that differ from each other in at least one full metric.
    """

    team_a: str
    team_b: str
    method_a: str
    method_b: str
    wins: int
    draws: int
    losses: int
    draws_with_leader: int
    margin: float
    unlimited_margin: float
    kills: float
    deaths: float
    opponent_kills: float
    opponent_deaths: float
    distinct_games: int


def read_rows(path: Path) -> list[Row]:
    """Read a CSV file as one dict per row."""
    with path.open(newline="") as file:
        return list(csv.DictReader(file, strict=True))


def write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write rows of equal keys as a CSV file, with floats in full."""
    with path.open("w", newline="") as file:
        table = csv.DictWriter(file, rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    print(f"Wrote {path}: {len(rows)} rows")


def read_pairings(path: Path) -> list[Pairing]:
    """Read pairings.csv.

    Parameters
    ----------
    path : Path
        The table that ``round-robin`` wrote.

    Returns
    -------
    list of Pairing
        One entry per pairing, in file order.
    """
    kinds = Pairing.__annotations__
    return [
        Pairing(**{name: kinds[name](text) for name, text in row.items()})
        for row in read_rows(path)
    ]


def run_margins(pairings: Iterable[Pairing]) -> dict[str, float]:
    """Return each team's score: its mean margin over all the other teams.

    Parameters
    ----------
    pairings : iterable of Pairing
        A complete round robin.

    Returns
    -------
    dict of str to float
        Each team's margin per game, in points.
    """
    margins: dict[str, list[float]] = {}
    for pairing in pairings:
        margins.setdefault(pairing.team_a, []).append(pairing.margin)
        margins.setdefault(pairing.team_b, []).append(-pairing.margin)
    return {name: float(np.mean(values)) for name, values in margins.items()}


def game_margins(games: Sequence[Row]) -> Floats:
    """Return Team A's points minus Team B's in each game, without a limit."""
    return np.array(
        [int(game["team_a_score"]) - int(game["team_b_score"]) for game in games], float
    )


def limited_mean(margins: Floats) -> float:
    """Return the mean margin with each game limited to 20 points either way."""
    return float(np.clip(margins, -MARGIN_LIMIT, MARGIN_LIMIT).mean())


def read_games(folder: Path, count: int) -> list[Row]:
    """Read one saved evaluation's games.

    Parameters
    ----------
    folder : Path
        An evaluation folder, which holds episodes.csv.
    count : int
        How many games it must have.

    Returns
    -------
    list of dict
        The rows of episodes.csv.

    Raises
    ------
    ValueError
        A game is missing, listed twice or unfinished.
    """
    games = read_rows(folder / "episodes.csv")
    if len(games) != count or len({game["episode_id"] for game in games}) != count:
        raise ValueError(f"{folder} does not hold {count} different games")
    if not {game["outcome"] for game in games} <= {A_WINS, B_WINS, DRAW}:
        raise ValueError(f"{folder} holds an unfinished game")
    return games


def read_metrics(folder: Path) -> tuple[list[str], list[list[str]]]:
    """Read a saved evaluation's full_metrics.csv: its column names and its rows."""
    with (folder / "full_metrics.csv").open(newline="") as file:
        header, *rows = csv.reader(file, strict=True)
    return header, rows


@functools.cache
def metric_plan() -> tuple[tuple[str, ...], tuple[str | None, ...]]:
    """List the metric columns to pool over games, and each one's weight column.

    Returns
    -------
    columns : tuple of str
        Team A's side of every metric in the teamwork tables, and the inputs of the
        ratios among them.
    weights : tuple of (str or None)
        The column that weights each one's mean over games, by the metric catalog's
        own rule; None weights every game the same.
    """
    measures = [name for _, name, _ in MEASURES if name.startswith("team_a_")]
    inputs = [name for pair in RATIOS.values() for name in pair]
    inputs = sorted(name for name in inputs if name.startswith("team_a_"))
    columns = tuple(dict.fromkeys([*SCREEN_COLUMNS, *measures, *inputs]))
    return columns, tuple(
        METRIC_COLUMNS_BY_NAME[name].summary_weight for name in columns
    )


def pool_games(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[Floats]:
    """Sum each team's metrics over one pairing's games.

    Parameters
    ----------
    header : sequence of str
        Column names of full_metrics.csv.
    rows : sequence of sequence of str
        Its rows, one per game.

    Returns
    -------
    list of Array
        For Team A, then Team B: shape (3, metrics), the weighted sums, the sums of
        the weights and the games' total ticks. A game without a value is left out.
    """
    place = {name: index for index, name in enumerate(header)}
    columns, weights = metric_plan()

    def values(name: str, side: str) -> Floats:
        """Read one column from one team's side; an empty cell is NaN."""
        cells = [row[place[name.replace("team_a_", side, 1)]] for row in rows]
        named = {"": np.nan, "True": 1.0, "False": 0.0}
        return np.array([named[c] if c in named else float(c) for c in cells])

    ticks = values("episode_length", "team_a_").sum()
    pooled: list[Floats] = []
    for side in ("team_a_", "team_b_"):
        value = np.stack([values(name, side) for name in columns])
        weight = np.stack(
            [values(name, side) if name else np.ones(len(rows)) for name in weights]
        )
        known = ~np.isnan(value) & ~np.isnan(weight)
        pooled.append(
            np.stack(
                [
                    np.where(known, value * weight, 0).sum(1),
                    np.where(known, weight, 0).sum(1),
                    np.full(len(columns), ticks),
                ]
            )
        )
    return pooled


def read_pairing(task: tuple[Path, Team, Team]) -> tuple[Pairing, list[Floats]]:
    """Read and check one pairing's saved games.

    Parameters
    ----------
    task : (Path, Team, Team)
        The pairing's folder, Team A and Team B.

    Returns
    -------
    pairing : Pairing
        Its results.
    pooled : list of Array
        ``pool_games`` for its two teams.

    Raises
    ------
    ValueError
        The folder holds other teams, or not 20 finished games on each test map.
    """
    folder, team_a, team_b = task
    note = json.loads((folder / "pairing.json").read_text())
    if note["team_a"] != team_a._asdict() or note["team_b"] != team_b._asdict():
        raise ValueError(f"{folder} was played by other teams")
    (run,) = folder.glob("evaluation_*")
    games = read_games(run, GAMES)
    if Counter(int(game["map_id"]) for game in games) != Counter(
        dict.fromkeys(MAPS, GAMES // len(MAPS))
    ):
        raise ValueError(f"{folder} does not hold the same games on every test map")
    header, rows = read_metrics(run)
    if len(rows) != GAMES:
        raise ValueError(f"{folder} holds {len(rows)} rows of metrics")
    outcome = Counter(game["outcome"] for game in games)
    margins = game_margins(games)
    drawn = np.array([game["outcome"] == DRAW for game in games])

    def mean(name: str) -> float:
        """Return a metric's mean over the pairing's games."""
        return sum(float(row[header.index(name)]) for row in rows) / GAMES

    pairing = Pairing(
        team_a=team_a.name,
        team_b=team_b.name,
        method_a=team_a.method,
        method_b=team_b.method,
        wins=outcome[A_WINS],
        draws=outcome[DRAW],
        losses=outcome[B_WINS],
        draws_with_leader=int((drawn & (margins != 0)).sum()),
        margin=limited_mean(margins),
        unlimited_margin=float(margins.mean()),
        kills=mean("team_a_kills"),
        deaths=mean("team_a_deaths"),
        opponent_kills=mean("team_b_kills"),
        opponent_deaths=mean("team_b_deaths"),
        distinct_games=len({tuple(row[RUN_COLUMNS:]) for row in rows}),
    )
    return pairing, pool_games(header, rows)


def summarize_metrics(pooled: Floats) -> dict[str, float]:
    """Turn one team's sums over all its games into its metric values.

    Parameters
    ----------
    pooled : Array
        The sum of ``pool_games`` over the team's pairings.

    Returns
    -------
    dict of str to float
        Each metric's value: per 100 ticks for a per-game total, otherwise the
        catalog's weighted mean; then the ratios of two sums. NaN when the number to
        divide by is zero.
    """
    columns, _ = metric_plan()
    total = dict(zip(columns, pooled[0].tolist(), strict=True))
    weight = dict(zip(columns, pooled[1].tolist(), strict=True))
    ticks = float(pooled[2, 0])

    def ratio(top: float, bottom: float) -> float:
        """Divide, or return NaN for a zero divisor."""
        return top / bottom if bottom else float("nan")

    values = {
        name: ratio(100 * total[name], ticks)
        if per_tick(name)
        else ratio(total[name], weight[name])
        for name in columns
    }
    for name, (top, bottom) in RATIOS.items():
        values[name] = ratio(
            total[top], ticks if bottom == "episode_length" else total[bottom]
        )
    return values


def collect_round_robin(
    games: Path, field: Path, results: Path, workers: int | None = None
) -> None:
    """Write pairings.csv and team_metrics.csv from the round robin's games.

    Parameters
    ----------
    games : Path
        round_robin.py's output folder.
    field : Path
        The field file it played.
    results : Path
        Folder for the two tables.
    workers : int or None, default=None
        Processes that read the games; None uses one per processor thread.

    Notes
    -----
    team_metrics.csv has one row per team, pooled over all its games.
    """
    teams = read_field(field)
    tasks = [(games / f"{a.name}--{b.name}", a, b) for a, b in combinations(teams, 2)]
    pairings: list[Pairing] = []
    pooled = {team.name: np.zeros((3, len(metric_plan()[0]))) for team in teams}
    with ProcessPoolExecutor(workers) as pool:
        for pairing, (side_a, side_b) in pool.map(read_pairing, tasks, chunksize=8):
            pairings.append(pairing)
            pooled[pairing.team_a] += side_a
            pooled[pairing.team_b] += side_b
    write_rows(results / "pairings.csv", [vars(pairing) for pairing in pairings])
    rows: list[Mapping[str, object]] = []
    for team in teams:
        names: dict[str, object] = {"team": team.name, "method": team.method}
        rows.append(names | dict(summarize_metrics(pooled[team.name]).items()))
    write_rows(results / "team_metrics.csv", rows)


def finished_jobs(games: Path) -> list[tuple[dict[str, str], Path]]:
    """List extra_games.py's jobs by name, each with its folder."""
    folders = sorted(path for path in games.iterdir() if path.is_dir())
    return [(json.loads((path / "job.json").read_text()), path) for path in folders]


def count_targets(
    header: Sequence[str], rows: Sequence[Sequence[str]]
) -> list[dict[str, object]]:
    """Count the games in which each agent of Team A did something to each agent.

    That is: used an aimed ability on it, helped to kill it, or, for itself, died.

    Parameters
    ----------
    header : sequence of str
        Column names of one scenario's full_metrics.csv.
    rows : sequence of sequence of str
        Its rows, one per game.

    Returns
    -------
    list of dict
        One entry per action and target with at least one such game: ``actor`` and
        ``target`` (their classes), ``ability`` (its name, "Kill" or "Death"),
        ``slot`` (the target's, 0 to 4 in its team), ``itself`` (0 or 1) and
        ``games``.
    """
    place = {name: index for index, name in enumerate(header)}
    first = dict(zip(header, rows[0], strict=True))
    active = [slot for slot in range(10) if first[f"agent_{slot}_active"] == "1"]
    kind = {slot: CLASS_NAMES[first[f"agent_{slot}_class_id"]] for slot in active}
    counts: list[dict[str, object]] = []

    def count(actor: int, ability: str, target: int, column: str) -> None:
        """Add one entry, unless no game has a positive value in the column."""
        games = sum(float(row[place[column]] or 0) > 0 for row in rows)
        if games:
            counts.append(
                {
                    "actor": kind[actor],
                    "ability": ability,
                    "target": kind[target],
                    "slot": target % 5,
                    "itself": int(target == actor),
                    "games": games,
                }
            )

    for actor in (slot for slot in active if slot < 5):
        for target in active:
            pair = f"agent_{actor}_to_agent_{target}"
            for ability, column in AIMED[kind[actor]].items():
                count(actor, ability, target, f"{pair}_{column}")
            if target >= 5:
                count(actor, "Kill", target, f"{pair}_kill_contributions")
        count(actor, "Death", actor, f"agent_{actor}_deaths")
    return counts


def collect_scenarios(games: Path, field: Path, results: Path) -> None:
    """Write scenarios.csv and scenario_targets.csv.

    Parameters
    ----------
    games : Path
        The output folder of ``extra_games.py scenarios``.
    field : Path
        The field file it played.
    results : Path
        Folder for the two tables.

    Raises
    ------
    ValueError
        A trained team or a seed of random play has no games, or a folder holds a
        team that is not in the field.
    """
    methods = {team.name: team.method for team in read_field(field)}
    results_rows: list[dict[str, object]] = []
    targets: list[dict[str, object]] = []
    jobs = finished_jobs(games)
    played = {job["id"] for job, _ in jobs}
    random = {name for name in played if name.startswith("random-")}
    if played - random != set(methods) or len(random) != RANDOM_RUNS:
        wrong = sorted((played - random) ^ set(methods))
        raise ValueError(
            f"{games} needs every trained team and {RANDOM_RUNS} random runs. It has "
            f"{len(random)} random runs; teams missing or unknown: {wrong}"
        )
    for job, folder in jobs:
        name = job["id"]
        for scenario in range(1, 9):
            (run,) = (folder / f"scenario-{scenario}").glob("*/")
            outcome = Counter(
                game["outcome"] for game in read_games(run, SCENARIO_GAMES)
            )
            who: dict[str, object] = {
                "team": name,
                "method": methods.get(name, "random"),
                "scenario": scenario,
            }
            results_rows.append(
                who
                | {
                    "wins": outcome[A_WINS],
                    "draws": outcome[DRAW],
                    "losses": outcome[B_WINS],
                }
            )
            header, rows = read_metrics(run)
            if len(rows) != SCENARIO_GAMES:
                raise ValueError(f"{run} holds {len(rows)} rows of metrics")
            targets += [who | count for count in count_targets(header, rows)]
    write_rows(results / "scenarios.csv", results_rows)
    write_rows(results / "scenario_targets.csv", targets)


def collect_strangers(games: Path, field: Path, results: Path) -> None:
    """Write strangers.csv, one row per host, opponent, kind of stranger and class.

    Parameters
    ----------
    games : Path
        The output folder of ``extra_games.py strangers``.
    field : Path
        The field file it played.
    results : Path
        Folder for the table.

    Raises
    ------
    ValueError
        A host lacks some of its games: against one team of every method, the whole
        team and two strangers in each of the five classes.
    """
    team = {entry.reference: entry for entry in read_field(field)}
    rows: list[dict[str, object]] = []
    for job, folder in finished_jobs(games):
        (run,) = folder.glob("evaluation_*")
        host, opponent, kind, *_ = job["id"].split("--")
        rows.append(
            {
                "host": host,
                "method": team[job["team"]].method,
                "opponent": opponent,
                "kind": kind,
                "class": job.get("class", ""),
                "stranger": team[job["stranger"]].name if "stranger" in job else "",
                "margin": limited_mean(game_margins(read_games(run, GAMES))),
            }
        )
    methods = {entry.name: entry.method for entry in team.values()}
    each = len(set(methods.values())) * (1 + 2 * len(CLASS_NAMES))
    count = Counter(row["host"] for row in rows)
    short = [name for name in methods if count[name] != each]
    if short:
        raise ValueError(f"{games} does not hold the {each} jobs of {short}")
    write_rows(results / "strangers.csv", rows)


def collect_messages(games: Path, field: Path, results: Path) -> None:
    """Write messages.csv, one row per TarMAC team, opponent and kind of messages.

    Parameters
    ----------
    games : Path
        The output folder of ``extra_games.py messages``.
    field : Path
        The field file it played.
    results : Path
        Folder for the table.

    Raises
    ------
    ValueError
        The games are not each TarMAC team with every kind of messages against each
        of the field's teams of the methods in MESSAGE_OPPONENTS.
    """
    method = {team.name: team.method for team in read_field(field)}
    rows: list[dict[str, object]] = []
    for job, folder in finished_jobs(games):
        (run,) = folder.glob("evaluation_*")
        first, second, messages = job["id"].split("--")
        played = read_games(run, GAMES)
        outcome = Counter(game["outcome"] for game in played)
        margin = limited_mean(game_margins(played))
        ours = method[first] == "tarmac"
        rows.append(
            {
                "team": first if ours else second,
                "opponent": second if ours else first,
                "messages": messages,
                "wins": outcome[A_WINS if ours else B_WINS],
                "draws": outcome[DRAW],
                "losses": outcome[B_WINS if ours else A_WINS],
                "margin": margin if ours else -margin,
            }
        )
    teams = {name for name in method if method[name] == "tarmac"}
    found = {(row["team"], row["opponent"], row["messages"]) for row in rows}
    opponents = {name for name in method if method[name] in MESSAGE_OPPONENTS}
    if not rows or found != set(product(teams, opponents, MESSAGES)):
        raise ValueError(f"{games} does not hold every TarMAC team's message games")
    write_rows(results / "messages.csv", rows)


def read_curve(path: Path) -> list[tuple[int, float]]:
    """Read one training run's fixed validation checks.

    Parameters
    ----------
    path : Path
        A run's validation_results.json.

    Returns
    -------
    list of (int, float)
        Each check's game steps and mean point margin per game, in step order. The
        margin averages every validation map and opponent equally, without a limit.
    """
    checks = [
        check for check in json.loads(path.read_text()) if check["purpose"] == "routine"
    ]
    return sorted(
        (
            int(check["env_steps"]),
            float(
                np.mean(
                    [
                        cell["mean_team_a_score"] - cell["mean_team_b_score"]
                        for cell in check["cells"]
                    ]
                )
            ),
        )
        for check in checks
    )


def collect_curves(results: Path, studies: Sequence[str]) -> None:
    """Write learning_curves.csv from finished training studies.

    Parameters
    ----------
    results : Path
        Folder for the table.
    studies : sequence of str
        METHOD=STUDY_FOLDER entries; every case folder of a study ends in its seed.

    Raises
    ------
    ValueError
        A study folder holds no validation results.
    """
    rows: list[dict[str, object]] = []
    for study in studies:
        method, folder = study.split("=", 1)
        paths = sorted(Path(folder).glob("cases/*/run/validation_results.json"))
        if not paths:
            raise ValueError(f"{folder} holds no validation results")
        for path in paths:
            seed = int(path.parent.parent.name.rsplit("-", 1)[1])
            for steps, margin in read_curve(path):
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "env_steps": steps,
                        "margin": margin,
                    }
                )
    write_rows(results / "learning_curves.csv", rows)


def main() -> None:
    """Read the chosen games and write their tables."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    collectors = {
        "round-robin": collect_round_robin,
        "scenarios": collect_scenarios,
        "strangers": collect_strangers,
        "messages": collect_messages,
    }
    for name in collectors:
        command = commands.add_parser(name)
        command.add_argument("games", type=Path, help="the games' folder")
        command.add_argument("field", type=Path, help="the field file they used")
        command.add_argument("results", type=Path, help="folder for the tables")
    command = commands.add_parser("curves")
    command.add_argument("results", type=Path, help="folder for the table")
    command.add_argument("studies", nargs="+", help="METHOD=STUDY_FOLDER")
    options = parser.parse_args()
    options.results.mkdir(parents=True, exist_ok=True)
    if options.command == "curves":
        collect_curves(options.results, options.studies)
    else:
        collectors[options.command](options.games, options.field, options.results)


if __name__ == "__main__":
    main()
