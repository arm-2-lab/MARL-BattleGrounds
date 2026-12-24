"""Rebuild the paper's tables and figures about the 90 trained teams, one name each.

    python scripts/paper_experiments/tdm_baselines/make_tables.py ranking

Names: ``ranking``, ``matchups``, ``teamwork``, ``teamwork-controls``, ``scenarios``,
``scenario-targets``, ``strangers``, ``messages``, ``learning-curves``, ``search``, or
``all``. Each prints its tables, reads the small result files in ``results/`` beside
this script (or in --results, for games of your own that collect_games.py read), and
needs no GPU.
With --output FOLDER it also writes every table as a CSV file and draws the figures of
``ranking``, ``teamwork`` and ``learning-curves``, which needs the ``training`` extra.

A run is one trained team, and a method has ten. Margins are points per game against
the other 89 trained teams, each game limited to 20 points either way. A method's
score is the average of its runs, with a 95% Student's t interval over the runs. Every
random draw is seeded, so a table repeats to the last digit.
"""

import argparse
import csv
import functools
import itertools
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from collect_games import (
    MESSAGES,
    SCENARIO_GAMES,
    Pairing,
    read_pairings,
    read_rows,
    run_margins,
)
from extra_games import CLASSES, ONE_TO_ONE
from make_field import PAGES
from numpy.typing import NDArray
from scipy import linalg, stats  # pyright: ignore[reportMissingTypeStubs]

from marl_battlegrounds.evaluation import tournament_statistics
from marl_battlegrounds.evaluation.tournament_statistics import average_runs
from marl_battlegrounds.experiments.tournament_analysis import SCREEN_COLUMNS

HERE = Path(__file__).parent
SEED = 497
SHUFFLES = 100_000
SHUFFLE_SEED = 20261222
NAMES = {
    "tarmac": "TarMAC",
    "happo": "HAPPO",
    "ff_mappo": "FF MAPPO",
    "ippo": "Rec. IPPO",
    "ff_ippo": "FF IPPO",
    "mappo": "Rec. MAPPO",
    "qmix": "QMIX",
    "pqn_iql": "PQN-IQL",
    "pqn_vdn": "PQN-VDN",
    "random": "Random",
}
METHODS = len(PAGES)
# The six measures of the teamwork figure: column, factor and title.
FIGURE_MEASURES = (
    ("team_a_multi_contributor_kill_fraction", 100, "Shared kills (%)"),
    ("slowed_damage_per_tick", 100, "Damage to slowed enemies, per 100 ticks"),
    ("warrior_aura_protection_share", 100, "Aura protection per 100 damage taken"),
    ("focus_fire_per_tick", 100, "Ticks with two or more attackers (%)"),
    ("team_a_basic_effective_healing_fraction", 100, "Useful Basic healing (%)"),
    ("team_a_ally_distance_mean", 1, "Teammate distance (map units)"),
)
# The supplement's further measures, in the same form.
TABLE_MEASURES = (
    ("team_a_mage_aura_coverage", 100, "Time inside a Mage aura (%)"),
    ("team_a_warrior_aura_coverage", 100, "Time inside a Warrior aura (%)"),
    ("team_a_damage_from_mage_aura", 1, "Damage Mage auras added, per 100 ticks"),
    ("team_a_warrior_ultimate_kill_fraction", 100, "Kills a Charge helped (%)"),
    ("team_a_ultimate_activations", 1, "Ultimates used, per 100 ticks"),
    ("team_a_basic_activations", 1, "Basic abilities used, per 100 ticks"),
    ("team_a_kills", 1, "Kills, per 100 ticks"),
    ("team_a_deaths", 1, "Deaths, per 100 ticks"),
)
# Each scenario's key step: who does what to whom in its winning line.
KEY_STEPS = (
    ("Hunter", "Freezing Trap", "Priest"),
    ("Warrior", "Charge", "Rogue"),
    ("Hunter", "Survives", "Hunter"),
    ("Rogue", "Kill", "Mage"),
    ("Warrior", "Charge", "Rogue"),
    ("Hunter", "Freezing Trap", "Rogue"),
    ("Warrior", "Charge", "Rogue"),
    ("Priest", "Heal", "Rogue"),
)
RATIO_MEASURES = (
    "warrior_aura_protection_share",
    "slowed_damage_per_tick",
    "focus_fire_per_tick",
)

Floats = NDArray[np.float64]
Table = list[dict[str, str]]
Tables = dict[str, Table]


def average_methods(groups: Sequence[Floats]) -> tuple[float, float, float]:
    """Average the means of several methods' runs, with a 95% Student's t interval.

    Parameters
    ----------
    groups : sequence of numpy.ndarray
        Each method's runs. Every method counts equally.

    Returns
    -------
    tuple of (float, float, float)
        The average and its bounds, by Welch and Satterthwaite's degrees of freedom.
        For one method they are those of average_runs.
    """
    spreads = np.array([np.var(runs, ddof=1) / len(runs) for runs in groups])
    sizes = np.array([len(runs) for runs in groups])
    middle = float(np.mean([np.mean(runs) for runs in groups]))
    if not spreads.any():
        return middle, middle, middle
    freedom = spreads.sum() ** 2 / (spreads**2 / (sizes - 1)).sum()
    quantile = float(cast(Any, stats.t).ppf(0.975, freedom))
    reach = quantile * float(np.sqrt(spreads.sum())) / len(groups)
    return middle, middle - reach, middle + reach


def holm(p_values: Sequence[float]) -> list[float]:
    """Return Holm's adjusted p-values, in the order given."""
    adjusted = [0.0] * len(p_values)
    running = 0.0
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


@functools.cache
def splits() -> NDArray[np.int64]:
    """Return every way to choose ten of twenty runs."""
    return np.array(list(itertools.combinations(range(20), 10)))


def rank_test(one: Sequence[float], two: Sequence[float]) -> float:
    """Return the exact two-sided Mann-Whitney p of two methods' ten runs each.

    It counts every way to share the twenty runs between the two methods, so equal
    scores are handled exactly too. scipy's exact method makes no correction for them.
    """
    ranks = stats.rankdata(np.round([*one, *two], 9))
    middle = ranks.sum() / 2
    found = abs(ranks[:10].sum() - middle)
    return float((abs(ranks[splits()].sum(1) - middle) >= found - 1e-9).mean())


def compare_methods(runs: dict[str, list[float]]) -> dict[tuple[str, str], float]:
    """Test every two methods' runs with an exact Mann-Whitney test.

    Parameters
    ----------
    runs : dict of str to list of float
        Each method's run scores.

    Returns
    -------
    dict of (str, str) to float
        Holm's adjusted two-sided p for each pair, over all pairs.
    """
    pairs = list(itertools.combinations(runs, 2))
    p_values = [rank_test(runs[a], runs[b]) for a, b in pairs]
    return dict(zip(pairs, holm(p_values), strict=True))


def fit_elo(pairings: Sequence[Pairing]) -> dict[str, float]:
    """Rate the teams with the official tournament's Elo model.

    Parameters
    ----------
    pairings : sequence of Pairing
        The round robin.

    Returns
    -------
    dict of str to float
        Each team's Elo, centered at 1,200.
    """
    names = list(dict.fromkeys(name for p in pairings for name in (p.team_a, p.team_b)))
    place = {name: index for index, name in enumerate(names)}
    contrasts = np.asarray(linalg.helmert(len(names)), float).T
    fitted = tournament_statistics._fit(  # pyright: ignore[reportPrivateUsage]
        np.array([(p.wins, p.draws, p.losses) for p in pairings], float),
        contrasts,
        np.array([(place[p.team_a], place[p.team_b]) for p in pairings]),
        np.zeros(len(names)),
        context="round robin of the trained teams",
    )
    ratings = tournament_statistics.ELO_CENTER + 400 / np.log(10) * (
        contrasts @ fitted[:-1]
    )
    return dict(zip(names, ratings.tolist(), strict=True))


def by_method(
    pairings: Iterable[Pairing], values: dict[str, float]
) -> dict[str, list[float]]:
    """Group the teams' values by method, in the field's order."""
    methods: dict[str, str] = {}
    for pairing in pairings:
        methods[pairing.team_a] = pairing.method_a
        methods[pairing.team_b] = pairing.method_b
    grouped: dict[str, list[float]] = defaultdict(list)
    for team, method in methods.items():
        grouped[method].append(values[team])
    return dict(grouped)


def team_means(
    pairings: Iterable[Pairing],
    of_a: Callable[[Pairing], float],
    of_b: Callable[[Pairing], float],
) -> dict[str, float]:
    """Average a number over each team's pairings.

    Parameters
    ----------
    pairings : iterable of Pairing
        The round robin.
    of_a, of_b : callable
        Return the number for Team A and for Team B of one pairing.

    Returns
    -------
    dict of str to float
        Each team's mean.
    """
    values: dict[str, list[float]] = defaultdict(list)
    for pairing in pairings:
        values[pairing.team_a].append(of_a(pairing))
        values[pairing.team_b].append(of_b(pairing))
    return {team: float(np.mean(numbers)) for team, numbers in values.items()}


def whole(value: float) -> int:
    """Round to a whole number, a half away from zero: 26.5 to 27, -26.5 to -27."""
    size = int(abs(value) + 0.5 + 1e-9)  # an average may miss its half by a hair
    return size if value > 0 else -size


def signed(value: float) -> str:
    """Write a whole number with its sign, and zero without one."""
    return f"{whole(value):+d}" if whole(value) else "0"


def ranking(results: Path) -> Tables:
    """Build the ranking of the nine methods.

    Parameters
    ----------
    results : Path
        Folder that holds pairings.csv.

    Returns
    -------
    dict of str to table
        ``ranking``: each method's margin, results, win minus loss rate, Elo, kills
        and deaths. ``ranking-runs``: every run's margin and Elo.
        ``ranking-differences``: margins above recurrent MAPPO. ``ranking-tests``:
        adjusted p for every two methods. ``ranking-draws``: how often teams draw,
        and how many draws have a leader on points.
    """
    pairings = read_pairings(results / "pairings.csv")
    margins = by_method(pairings, run_margins(pairings))
    elo = by_method(pairings, fit_elo(pairings))

    def grouped(
        of_a: Callable[[Pairing], float], of_b: Callable[[Pairing], float]
    ) -> dict[str, list[float]]:
        """Return each run's mean over its opponents, by method."""
        return by_method(pairings, team_means(pairings, of_a, of_b))

    wins = grouped(lambda p: p.wins, lambda p: p.losses)
    draws = grouped(lambda p: p.draws, lambda p: p.draws)
    losses = grouped(lambda p: p.losses, lambda p: p.wins)
    lead = grouped(lambda p: p.wins - p.losses, lambda p: p.losses - p.wins)
    kills = grouped(lambda p: p.kills, lambda p: p.opponent_kills)
    deaths = grouped(lambda p: p.deaths, lambda p: p.opponent_deaths)

    order = sorted(margins, key=lambda method: -np.mean(margins[method]))
    main: Table = []
    for method in order:
        score, low, high = average_runs(margins[method])
        lead_score, lead_low, lead_high = average_runs(lead[method])
        rating, elo_low, elo_high = average_runs(elo[method])
        shares = [float(np.mean(it[method])) for it in (wins, draws, losses)]
        main.append(
            {
                "Method": NAMES[method],
                "Margin": f"{score:+.2f}",
                "95% interval": f"[{low:+.2f}, {high:+.2f}]",
                "Won / drawn / lost (%)": " / ".join(
                    f"{whole(share)}" for share in shares
                ),
                "Won minus lost (%)": signed(lead_score),
                "Its interval": f"[{signed(lead_low)}, {signed(lead_high)}]",
                "Elo": f"{rating:,.0f}",
                "Elo interval": f"[{elo_low:,.0f}, {elo_high:,.0f}]",
                "Kills": f"{np.mean(kills[method]):.1f}",
                "Deaths": f"{np.mean(deaths[method]):.1f}",
            }
        )

    differences: Table = []
    base = margins["mappo"]
    for method in (name for name in order if name != "mappo"):
        runs = margins[method]
        welch = cast(Any, stats.ttest_ind)(runs, base, equal_var=False)
        low, high = welch.confidence_interval(0.95)
        differences.append(
            {
                "Method": NAMES[method],
                "Above Rec. MAPPO": f"{np.mean(runs) - np.mean(base):+.2f}",
                "95% interval": f"[{low:+.2f}, {high:+.2f}]",
            }
        )

    tests = {"Margin": margins, "Won minus lost": lead, "Elo": elo}
    adjusted = {name: compare_methods(runs) for name, runs in tests.items()}
    drawn = sum(p.draws for p in pairings)
    with_leader = sum(p.draws_with_leader for p in pairings)
    return {
        "ranking": main,
        "ranking-runs": [
            {
                "Method": NAMES[method],
                "Run": str(run),
                "Margin": f"{margin:+.2f}",
                "Elo": f"{rating:,.0f}",
            }
            for method in order
            for run, (margin, rating) in enumerate(
                zip(margins[method], elo[method], strict=True), start=1
            )
        ],
        "ranking-differences": differences,
        "ranking-tests": [
            {"Methods": f"{NAMES[a]}, {NAMES[b]}"}
            | {name: f"{p_values[a, b]:.4f}" for name, p_values in adjusted.items()}
            for a, b in itertools.combinations(margins, 2)
        ],
        "ranking-draws": [
            {
                "Games": f"{100 * len(pairings):,}",
                "Drawn (%)": f"{drawn / len(pairings):.1f}",
                "Drawn games with a leader (%)": f"{100 * with_leader / drawn:.1f}",
                "Distinct games": f"{sum(p.distinct_games for p in pairings):,}",
            }
        ],
    }


def matchups(results: Path) -> Tables:
    """Build the table of every two methods' games, from the row's side.

    Parameters
    ----------
    results : Path
        Folder that holds pairings.csv.

    Returns
    -------
    dict of str to table
        ``matchups``: the margin per game, here without the limit of 20 points; the
        percentage of games won, drawn and lost; and the distinct games.
    """
    totals: dict[tuple[str, str], Floats] = defaultdict(lambda: np.zeros(6))
    for p in read_pairings(results / "pairings.csv"):
        won = np.array([1, p.wins, p.draws, p.losses, p.unlimited_margin, 0], float)
        won[5] = p.distinct_games
        totals[p.method_a, p.method_b] += won
        if p.method_a != p.method_b:
            totals[p.method_b, p.method_a] += won[[0, 3, 2, 1, 4, 5]] * (
                1,
                1,
                1,
                1,
                -1,
                1,
            )
    methods = [name for name in NAMES if name in PAGES]
    table: Table = []
    for row in methods:
        cells = {"Method": NAMES[row]}
        for column in methods:
            count, wins, draws, losses, margin, distinct = totals[row, column]
            shares = "/".join(
                f"{whole(value / count)}" for value in (wins, draws, losses)
            )
            cells[NAMES[column]] = (
                f"({distinct:,.0f})"
                if row == column
                else f"{margin / count:+.1f} {shares} ({distinct:,.0f})"
            )
        table.append(cells)
    return {"matchups": table}


def standardize(ranks: Floats) -> Floats:
    """Center ranks along the last axis and scale them to length one.

    Ranks that are equal, up to rounding, have no direction and become NaN.
    """
    centered = ranks - ranks.mean(-1, keepdims=True)
    length = np.sqrt((centered**2).sum(-1, keepdims=True))
    return centered / np.where(length > 1e-9, length, np.nan)


def ranked(values: Floats) -> Floats:
    """Return standardized ranks, so a sum of products is Spearman's correlation."""
    return standardize(np.asarray(stats.rankdata(values, axis=-1), float))


def shuffled_runs() -> NDArray[np.int64]:
    """Return 100,000 seeded shuffles of the ten runs inside each method."""
    generator = np.random.default_rng(SHUFFLE_SEED)
    return generator.permuted(np.tile(np.arange(10), (SHUFFLES, METHODS, 1)), axis=2)


def read_team_metrics(results: Path) -> tuple[dict[str, Floats], Floats]:
    """Read every team metric beside the teams' margins.

    Parameters
    ----------
    results : Path
        Folder that holds team_metrics.csv and pairings.csv.

    Returns
    -------
    metrics : dict of str to Array
        Each column's values, shape (9, 10): the ten runs of each method, the methods
        in alphabetical order.
    margins : Array
        The teams' margins in the same order.
    """
    rows = {row["team"]: row for row in read_rows(results / "team_metrics.csv")}
    margin = run_margins(read_pairings(results / "pairings.csv"))
    teams = sorted(margin, key=lambda team: (rows[team]["method"], team))
    metrics: dict[str, Floats] = {
        name: np.array([float(rows[team][name]) for team in teams]).reshape(-1, 10)
        for name in next(iter(rows.values()))
        if name not in ("team", "method")
    }
    return metrics, np.array([margin[team] for team in teams]).reshape(-1, 10)


def teamwork(results: Path) -> Tables:
    """Relate every team metric to point margin, inside methods and between them.

    Parameters
    ----------
    results : Path
        Folder that holds team_metrics.csv and pairings.csv.

    Returns
    -------
    dict of str to table
        ``teamwork``: the supplement's measures, with the average of the highest- and
        lowest-scoring method. ``teamwork-all``: every team metric tested, once.

    Notes
    -----
    Inside methods, the correlation is Spearman's over a method's ten runs, averaged
    over the nine methods, and its p comes from shuffling runs inside every method.
    Between methods, it is over the nine averages, with every reordering of methods.
    Corrected p-values compare a correlation with the largest one that each shuffle
    gives over all the metrics tested (Westfall and Young). A metric without a value
    for some team, or equal for all runs of a method, is not tested.
    """
    metrics, margins = read_team_metrics(results)
    method_margins, run_margins_ranked = ranked(margins.mean(1)), ranked(margins)
    orders = np.array(list(itertools.permutations(range(METHODS))))
    shuffles = shuffled_runs()
    # slowed_damage_per_tick repeats a screened column under the ratio's name, so it
    # is shown but not counted again in the correction.
    names = [*SCREEN_COLUMNS, *RATIO_MEASURES]
    within: dict[str, float] = {}
    between: dict[str, float] = {}
    alone: dict[str, float] = {}
    largest_within, largest_between = np.zeros(SHUFFLES), np.zeros(len(orders))
    for name in names:
        values = metrics[name]
        if np.isnan(values).any() or np.ptp(values, axis=1).min() == 0:
            continue
        runs, methods = ranked(values), ranked(values.mean(1))
        within[name] = float((runs * run_margins_ranked).sum(1).mean())
        between[name] = float((methods * method_margins).sum())
        chance = np.zeros(SHUFFLES)
        for method in range(METHODS):
            chance += (
                runs[method][shuffles[:, method]] * run_margins_ranked[method]
            ).sum(1)
        chance = np.abs(chance / METHODS)
        reached = (chance >= abs(within[name]) - 1e-9).sum()
        alone[name] = float((1 + reached) / (SHUFFLES + 1))
        if name != "slowed_damage_per_tick":
            largest_within = np.maximum(largest_within, chance)
            largest_between = np.maximum(
                largest_between, np.abs((methods[orders] * method_margins).sum(1))
            )
    corrected = {
        name: float((1 + (largest_within >= abs(rho) - 1e-9).sum()) / (SHUFFLES + 1))
        for name, rho in within.items()
    }

    best, worst = sorted(PAGES).index("tarmac"), sorted(PAGES).index("pqn_vdn")
    shown: Table = []
    for name, factor, title in (*FIGURE_MEASURES, *TABLE_MEASURES):
        means = metrics[name].mean(1) * factor
        pooled = float((ranked(metrics[name].ravel()) * ranked(margins.ravel())).sum())
        shown.append(
            {
                "Measure": title,
                "TarMAC": f"{means[best]:,.2f}",
                "PQN-VDN": f"{means[worst]:,.2f}",
                "Within methods": f"{within[name]:+.2f}",
                "Corrected p": f"{corrected[name]:.4f}",
                "Between methods": f"{between[name]:+.2f}",
                "90 teams": f"{pooled:+.2f}",
            }
        )
    return {
        "teamwork": shown,
        "teamwork-all": [
            {
                "Metric": name,
                "Within methods": f"{within[name]:+.4f}",
                "p": f"{alone[name]:.5f}",
                "Corrected p": f"{corrected[name]:.5f}",
                "Between methods": f"{between[name]:+.4f}",
                "Corrected p between": (
                    f"{(largest_between >= abs(between[name]) - 1e-9).mean():.5f}"
                ),
            }
            for name in within
            if name != "slowed_damage_per_tick"
        ],
    }


def teamwork_controls(results: Path) -> Tables:
    """Repeat the six teamwork correlations with activity held fixed.

    Parameters
    ----------
    results : Path
        Folder that holds team_metrics.csv and pairings.csv.

    Returns
    -------
    dict of str to table
        ``teamwork-controls``: for each measure, the correlation inside methods, and
        again after removing what Basics used, damage done, or both explain from both
        ranks. The p-values shuffle the remaining margins inside each method and
        remove the controls again (Freedman and Lane); they are not corrected. A method
        whose runs a control ranks exactly as the measure or the margin does has
        nothing left to compare, so it is left out, and the "same sign" column counts
        the others; a dash means that no method is left.
    """
    metrics, margins = read_team_metrics(results)
    shuffles = shuffled_runs()
    basics, damage = "team_a_basic_activations", "team_a_damage_done"

    def ranks(values: Floats) -> Floats:
        """Rank the ten runs inside each method."""
        return np.asarray(stats.rankdata(values, axis=1), float)

    table: Table = []
    for name, _, title in FIGURE_MEASURES:
        cells = {"Measure": title}
        for label, controls in {
            "Plain": (),
            "Basics used": (basics,),
            "Damage done": (damage,),
            "Both": (basics, damage),
        }.items():
            total, chance, signs = 0.0, np.zeros(SHUFFLES), list[float]()
            for method in range(METHODS):
                design = np.column_stack(
                    [np.ones(10)]
                    + [ranks(metrics[control])[method] for control in controls]
                )
                keep = np.eye(10) - design @ np.linalg.pinv(design)
                left = [keep @ ranks(x)[method] for x in (metrics[name], margins)]
                if min(np.linalg.norm(part) for part in left) < 1e-9:
                    continue
                measure, margin = (standardize(part) for part in left)
                signs.append(float(measure @ margin))
                total += signs[-1]
                moved = standardize(margin[shuffles[:, method]] @ keep)
                chance += (moved * measure).sum(1)
            if not signs:
                columns = ("", ", p", ", same sign") if controls else ("",)
                cells |= {f"{label}{column}": "-" for column in columns}
                continue
            rho = total / len(signs)
            # Written so that an undefined shuffle counts as reached, never as a miss.
            reached = (~(np.abs(chance / len(signs)) < abs(rho) - 1e-9)).sum()
            cells[label] = f"{rho:+.2f}"
            if controls:
                same = sum(np.sign(sign) == np.sign(rho) for sign in signs)
                cells[f"{label}, p"] = f"{(1 + reached) / (SHUFFLES + 1):.4f}"
                cells[f"{label}, same sign"] = f"{same} of {len(signs)}"
        table.append(cells)
    return {"teamwork-controls": table}


def scenarios(results: Path) -> Tables:
    """Build the scenario results: mean wins, draws and losses of 256 games.

    Parameters
    ----------
    results : Path
        Folder that holds scenarios.csv.

    Returns
    -------
    dict of str to table
        ``scenarios``: one row per method and for random play. ``scenarios-runs``: the
        wins of its worst and best run in each scenario.
    """
    rows = read_rows(results / "scenarios.csv")
    means: Table = []
    runs: Table = []
    for method in NAMES:
        mean, spread = {"Team A": NAMES[method]}, {"Team A": NAMES[method]}
        for scenario in range(1, 9):
            games = [
                row
                for row in rows
                if (row["method"], row["scenario"]) == (method, str(scenario))
            ]
            mean[f"S{scenario}"] = " - ".join(
                f"{np.mean([int(row[column]) for row in games]):.1f}"
                for column in ("wins", "draws", "losses")
            )
            wins = [int(row["wins"]) for row in games]
            spread[f"S{scenario}"] = f"{min(wins)} to {max(wins)}"
        means.append(mean)
        runs.append(spread)
    return {"scenarios": means, "scenarios-runs": runs}


def scenario_targets(results: Path) -> Tables:
    """Build the tables of what each agent of Team A does to whom.

    Parameters
    ----------
    results : Path
        Folder that holds scenario_targets.csv.

    Returns
    -------
    dict of str to table
        All numbers are percentages of games in which something happened at least
        once, averaged over a method's ten runs. ``scenario-key-steps``: the key step
        of each scenario's winning line, with the lowest and the highest run.
        ``scenario-targets``: whom the Warrior, Hunter and Rogue use their Ultimates
        on and whom the Priest heals. ``scenario-actions``: every aimed ability, kill
        and death. Rows that no method reaches in half a percent of its games are
        left out of the last two.
    """
    shares: dict[tuple[int, str, str, int, str, str], dict[str, list[float]]] = {}
    for row in read_rows(results / "scenario_targets.csv"):
        key = (
            int(row["scenario"]),
            row["actor"],
            row["ability"],
            int(row["slot"]),
            row["target"],
            row["itself"],
        )
        cells = shares.setdefault(key, defaultdict(list))
        cells[row["method"]].append(100 * int(row["games"]) / SCENARIO_GAMES)

    def runs(cells: Mapping[str, list[float]], method: str) -> list[float]:
        """Return the ten runs' percentages; a run without a row never did it."""
        found = cells.get(method, [])
        return [*found, *[0.0] * (10 - len(found))]

    def means(key: tuple[int, str, str, int, str, str]) -> dict[str, str]:
        """Return one action's means over runs."""
        scenario, actor, ability, _, target, itself = key
        return {
            "Scenario": str(scenario),
            "Agent": actor,
            "Action": ability,
            "Target": "itself" if itself == "1" else target,
        } | {
            NAMES[method]: f"{whole(float(np.mean(runs(shares[key], method))))}"
            for method in NAMES
        }

    steps: Table = []
    for scenario, (actor, step, target) in enumerate(KEY_STEPS, start=1):
        ability = "Death" if step == "Survives" else step
        what = (scenario, actor, ability, CLASSES.index(target), target)
        found = [cells for key, cells in shares.items() if key[:5] == what]
        cells = found[0] if found else dict[str, list[float]]()
        table_row = {"Scenario": str(scenario), "Agent": actor, "Action": step}
        table_row["Target"] = "" if step == "Survives" else target
        for method in NAMES:
            values = runs(cells, method)
            if step == "Survives":
                values = [100 - value for value in values]
            table_row[NAMES[method]] = (
                f"{whole(float(np.mean(values)))}"
                f" ({whole(min(values))} to {whole(max(values))})"
            )
        steps.append(table_row)
    often = [
        key
        for key, cells in sorted(shares.items())
        if max(sum(values) for values in cells.values()) >= 10 * 0.5
    ]
    shown = {"Charge", "Freezing Trap", "Crippling Poison", "Heal"}
    return {
        "scenario-key-steps": steps,
        "scenario-targets": [means(key) for key in often if key[2] in shown],
        "scenario-actions": [means(key) for key in often],
    }


def strangers(results: Path) -> Tables:
    """Build the cost of one teammate from another run.

    Parameters
    ----------
    results : Path
        Folder that holds strangers.csv.

    Returns
    -------
    dict of str to table
        ``strangers``: points per game, with 95% intervals, for the five methods whose
        two strangers are matched in strength, for all nine methods and for each one:
        what a stranger of the same method costs, what one of another method costs,
        and the difference. ``strangers-classes``: the same for each class that is
        replaced.

    Notes
    -----
    Intervals are Student's t over a method's ten hosts, and average_methods' over
    several methods. ``p`` flips the sign of whole hosts at random, 100,000 times.
    """
    margins: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    method_of: dict[str, str] = {}
    for row in read_rows(results / "strangers.csv"):
        method_of[row["host"]] = row["method"]
        margins[row["host"], row["kind"], row["class"]].append(float(row["margin"]))
    hosts = sorted(method_of)

    def mean(host: str, kind: str, classes: Sequence[str]) -> float:
        """Return a host's mean margin over its opponents and the classes given."""
        return float(np.mean([margins[host, kind, name] for name in classes]))

    def effect(
        kinds: tuple[str, str], classes: Sequence[str], methods: Sequence[str]
    ) -> tuple[str, Floats]:
        """Return the mean change from the second kind to the first, and each host's."""
        new, old = kinds
        changes = {
            host: mean(host, new, classes)
            - mean(host, old, ("",) if old == "intact" else classes)
            for host in hosts
        }
        groups = [
            np.array([changes[host] for host in hosts if method_of[host] == method])
            for method in methods
        ]
        middle, low, high = average_methods(groups)
        return f"{middle:+.2f} [{low:+.2f}, {high:+.2f}]", np.concatenate(groups)

    def flip_p(changes: Floats) -> str:
        """Return the p of the mean change under random signs."""
        generator = np.random.default_rng(SEED)
        reached = 0
        for _ in range(100):
            signs = generator.choice([1, -1], size=(1000, len(changes)))
            means = np.abs((signs * changes).mean(1))
            reached += int((means >= abs(changes.mean()) - 1e-12).sum())
        return f"{(reached + 1) / 100_001:.5f}"

    groups = {"Five matched methods": ONE_TO_ONE, "All nine methods": tuple(PAGES)}
    groups |= {NAMES[name]: (name,) for name in PAGES}
    table: Table = []
    for label, methods in groups.items():
        cost, costs = effect(("same", "intact"), CLASSES, methods)
        change, changes = effect(("other", "same"), CLASSES, methods)
        other, _ = effect(("other", "intact"), CLASSES, methods)
        table.append(
            {
                "Hosts": label,
                "Same method": cost,
                "Same method, p": flip_p(costs),
                "Other method": other,
                "Other method, further change": change,
                "Further change, p": flip_p(changes),
            }
        )
    return {
        "strangers": table,
        "strangers-classes": [
            {
                "Hosts": label,
                "Class": name,
                "Same method": effect(("same", "intact"), (name,), methods)[0],
                "Other method": effect(("other", "intact"), (name,), methods)[0],
                "Other method, further change": effect(
                    ("other", "same"), (name,), methods
                )[0],
            }
            for label, methods in groups.items()
            for name in CLASSES
        ],
    }


def messages(results: Path) -> Tables:
    """Build the table of TarMAC's results when its agents hear something else.

    Parameters
    ----------
    results : Path
        Folder that holds messages.csv.

    Returns
    -------
    dict of str to table
        ``messages``: TarMAC's points per game and results with its messages as trained
        and with each change, always against the same opponents from the same starts;
        and the difference from the games as trained. Averages of the ten runs, with
        95% intervals.
    """
    played: dict[tuple[str, str], list[list[float]]] = defaultdict(list)
    for row in read_rows(results / "messages.csv"):
        numbers = [float(row[name]) for name in ("margin", "wins", "draws", "losses")]
        played[row["messages"], row["team"]].append(numbers)
    teams = sorted({team for _, team in played})
    runs = {
        kind: np.array([np.mean(played[kind, team], axis=0) for team in teams])
        for kind in MESSAGES
    }

    def mean(values: Floats) -> str:
        """Return the runs' average with its interval."""
        middle, low, high = average_runs(values.tolist())
        return f"{middle:+.2f} [{low:+.2f}, {high:+.2f}]"

    trained = runs["as-trained"][:, 0]
    return {
        "messages": [
            {
                "Messages": kind,
                "Margin": mean(runs[kind][:, 0]),
                "Won / drawn / lost (%)": " / ".join(
                    f"{whole(share)}" for share in runs[kind][:, 1:].mean(0)
                ),
                "Change": mean(runs[kind][:, 0] - trained),
            }
            for kind in MESSAGES
        ]
    }


def learning_curves(results: Path) -> Tables:
    """Build every method's learning curve at the 34 fixed validation checks.

    Parameters
    ----------
    results : Path
        Folder that holds learning_curves.csv.

    Returns
    -------
    dict of str to table
        ``learning-curves``: per method and check, the average margin of its runs with
        a 95% interval.
    """
    curves: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for row in read_rows(results / "learning_curves.csv"):
        point = (int(row["env_steps"]), float(row["margin"]))
        curves[row["method"], row["seed"]].append(point)
    table: Table = []
    for method in (name for name in NAMES if name in PAGES):
        runs = [sorted(curve) for (name, _), curve in curves.items() if name == method]
        for check in zip(*runs, strict=True):
            score, low, high = average_runs([margin for _, margin in check])
            steps = float(np.mean([step for step, _ in check]))
            table.append(
                {
                    "Method": NAMES[method],
                    "Million steps": f"{steps / 1e6:.1f}",
                    "Margin": f"{score:.2f}",
                    "Low": f"{low:.2f}",
                    "High": f"{high:.2f}",
                }
            )
    return {"learning-curves": table}


def search(results: Path) -> Tables:
    """Build the settings searches of the six methods built on PPO.

    Parameters
    ----------
    results : Path
        Folder that holds search.csv: ``table``, ``method``, ``setting``, ``seed``
        and ``margin``.

    Returns
    -------
    dict of str to table
        ``search-ppo``, ``search-happo`` and ``search-tarmac``: per method and setting,
        each seed's margin per game on the validation maps after 40 million steps,
        their mean, and the spread from the lowest seed to the highest.
    """
    runs: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in read_rows(results / "search.csv"):
        runs[row["table"], row["method"], row["setting"]].append(float(row["margin"]))
    tables: Tables = defaultdict(list)
    for (table, method, setting), values in runs.items():
        tables[f"search-{table}"].append(
            {
                "Method": NAMES[method],
                "Setting": setting,
                "Mean": f"{np.mean(values):+.2f}",
                "Spread": f"{max(values) - min(values):.2f}",
                "Seeds": " ".join(f"{value:+.2f}" for value in values),
            }
        )
    return dict(tables)


BUILDERS: dict[str, Callable[[Path], Tables]] = {
    "ranking": ranking,
    "matchups": matchups,
    "teamwork": teamwork,
    "teamwork-controls": teamwork_controls,
    "scenarios": scenarios,
    "scenario-targets": scenario_targets,
    "strangers": strangers,
    "messages": messages,
    "learning-curves": learning_curves,
    "search": search,
}


def print_table(name: str, table: Table) -> None:
    """Print a table with aligned columns under its name."""
    widths = {key: max(len(key), *(len(row[key]) for row in table)) for key in table[0]}
    print(f"\n{name}")
    for row in ({key: key for key in widths}, *table):
        print(
            "  ".join(row[key].ljust(width) for key, width in widths.items()).rstrip()
        )


def draw_figure(name: str, tables: Tables, results: Path, path: Path) -> None:
    """Draw one of the three figures as a PNG file.

    Parameters
    ----------
    name : {"ranking", "teamwork", "learning-curves"}
        Which figure.
    tables : dict of str to table
        What the builder of that name returned.
    results : Path
        Folder with the result files; the teamwork figure reads each run's values.
    path : Path
        PNG file to write.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    if name == "ranking":
        figure, axis = pyplot.subplots(figsize=(6, 3), layout="constrained")
        for place, row in enumerate(tables["ranking"]):
            runs = [
                float(run["Margin"])
                for run in tables["ranking-runs"]
                if run["Method"] == row["Method"]
            ]
            low, high = map(float, row["95% interval"].strip("[]").split(", "))
            axis.plot(runs, [place] * len(runs), "o", color="0.5", mfc="none", ms=4)
            axis.plot([low, high], [place, place], "k-", lw=1.5)
            axis.plot(float(row["Margin"]), place, "ko")
        axis.set_yticks(range(METHODS), [row["Method"] for row in tables["ranking"]])
        axis.invert_yaxis()
        axis.axvline(0, color="0.6", ls="--", lw=0.8)
        axis.set_xlabel("Point margin per game")
    elif name == "teamwork":
        metrics, margins = read_team_metrics(results)
        change = margins - margins.mean(1, keepdims=True)
        rows = {row["Measure"]: row for row in tables["teamwork"]}
        figure, axes = pyplot.subplots(2, 3, figsize=(9, 5), layout="constrained")
        for axis, (column, factor, title) in zip(
            axes.flat, FIGURE_MEASURES, strict=True
        ):
            values = metrics[column] * factor
            values = values - values.mean(1, keepdims=True)
            axis.plot(change.ravel(), values.ravel(), "o", color="k", mfc="none", ms=3)
            axis.set_title(f"{title}\nrho {rows[title]['Within methods']}", fontsize=8)
        figure.supxlabel("Point margin, difference from the method's average")
    else:
        figure, axes = pyplot.subplots(
            3, 3, figsize=(8, 7), sharex=True, sharey=True, layout="constrained"
        )
        for axis, method in zip(axes.flat, PAGES, strict=True):
            for label in (NAMES[other] for other in PAGES):
                rows = [r for r in tables["learning-curves"] if r["Method"] == label]
                steps = [float(row["Million steps"]) for row in rows]
                mine = label == NAMES[method]
                axis.plot(
                    steps,
                    [float(row["Margin"]) for row in rows],
                    color="k" if mine else "0.8",
                    zorder=2 if mine else 1,
                )
                if mine:
                    low, high = (
                        [float(r[key]) for r in rows] for key in ("Low", "High")
                    )
                    axis.fill_between(steps, low, high, color="0.6", alpha=0.5)
            axis.set_title(NAMES[method], fontsize=9)
        figure.supxlabel("Game steps (millions)")
        figure.supylabel("Point margin per game")
    figure.savefig(path, dpi=200)
    pyplot.close(figure)
    print(f"Wrote {path}")


def main() -> None:
    """Build the tables asked for, print them and optionally save them."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("name", choices=(*BUILDERS, "all"))
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, help="also save CSV files and figures")
    options = parser.parse_args()
    names = list(BUILDERS) if options.name == "all" else [options.name]
    for name in names:
        tables = BUILDERS[name](options.results)
        for title, table in tables.items():
            print_table(title, table)
        if options.output is None:
            continue
        options.output.mkdir(parents=True, exist_ok=True)
        for title, table in tables.items():
            with (options.output / f"{title}.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, table[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)
        if name in ("ranking", "teamwork", "learning-curves"):
            draw_figure(name, tables, options.results, options.output / f"{name}.png")


if __name__ == "__main__":
    main()
