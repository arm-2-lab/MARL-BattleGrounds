"""Check the scripts that rebuild the paper's ten-run Team Deathmatch results.

Contracts of scripts/paper_experiments/tdm_baselines/, on small made-up games:
chosen_saves reads exactly one chosen save for each seed; read_field refuses a
repeated name; list_pairings meets every two teams once, grouped by methods, and
share splits work into parts that hold each entry once and refuses a part outside
1 to N; play marks a pairing finished only when every game ended. choose_strangers
takes the next run of the host's own method and the closest run of another one, and
puts no TarMAC agent in another method's team; choose_opponents takes each method's
fifth best run and skips the host and its strangers; the paper's field gives 100
scenario jobs, 8,910 stranger jobs and 2,800 message jobs, and the jobs of one host
and opponent share a seed. In a team of two TarMAC runs every agent keeps its own
run's weights and all five hear one another; own and off cut a TarMAC team's
messages, shuffled takes them from another running game, and a team without messages
is refused. read_games
refuses a missing, repeated or unfinished game; read_pairing counts a game that ran
out of time as a draw even with a leader, limits each game's margin to 20 points,
counts distinct games and refuses other teams, other maps and missing metrics;
pool_games weights each metric by the catalog's column and leaves out empty cells;
summarize_metrics gives NaN for a zero divisor; collect_scenarios and collect_strangers
refuse a missing, unfinished or unknown job, collect_messages counts from TarMAC's side
and refuses a missing kind; count_targets counts games, not uses, and keeps kills and
deaths; read_curve keeps the routine checks in step order, without a margin limit; holm
is monotone, capped at one and keeps ties equal; the rank test counts every relabeling,
so equal scores and noise do not move it; whole numbers round a half away from zero, so
a pairing reads the same from both sides; the matchup table is the same from both sides;
the ranking orders methods by margin; a metric that follows margin inside every method
correlates at one, a constant metric is not tested and one that its control explains
fully gets p of one; a stranger's cost is the change from the whole team; the search
table keeps six seeds; and a saved evaluation holds every column these scripts read.
"""

import csv
import importlib
import itertools
import json
import math
import operator
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats  # pyright: ignore[reportMissingTypeStubs]
from tests.helpers.evaluation_fixtures import evaluation_env_config

import marl_battlegrounds as marl_bgs
from marl_battlegrounds.baselines import ppo
from marl_battlegrounds.evaluation.metric_catalog import METRIC_COLUMNS_BY_NAME
from marl_battlegrounds.evaluation.run_writer import EPISODE_COLUMNS
from marl_battlegrounds.evaluation.tournament_statistics import average_runs

SCRIPTS = Path(__file__).parents[2] / "scripts/paper_experiments/tdm_baselines"
sys.path.insert(0, str(SCRIPTS))
make_field: Any = importlib.import_module("make_field")
round_robin: Any = importlib.import_module("round_robin")
collect: Any = importlib.import_module("collect_games")
extra: Any = importlib.import_module("extra_games")
tables: Any = importlib.import_module("make_tables")
Team: Any = round_robin.Team

Moment = tuple[jax.Array, marl_bgs.SystemInput, jax.Array]
Floats = np.ndarray[Any, np.dtype[np.float64]]
IDENTITY = ("run_id", "phase", "pass_id", "episode_id", "seed_id")
METHODS = tuple(make_field.PAGES)
FIELD = [
    Team(f"{method}-{run}", method, f"/teams/{method}/{run}")
    for method in METHODS
    for run in range(11, 21)
]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        table = csv.DictWriter(file, rows[0])
        table.writeheader()
        table.writerows(rows)


def game(number: int, outcome: str = "1", a: int = 20, b: int = 5) -> dict[str, Any]:
    return {
        "episode_id": number,
        "map_id": 47 + number % 5,
        "outcome": outcome,
        "team_a_score": a,
        "team_b_score": b,
    }


def metric_row(number: int, **values: object) -> dict[str, Any]:
    columns, weights = collect.metric_plan()
    names = {name for name in (*columns, *weights) if name}
    names |= {"team_a_kills", "team_a_deaths", "team_a_basic_activations"}
    row: dict[str, Any] = dict.fromkeys(IDENTITY, number)
    row["episode_length"] = 100
    for name in sorted(names - {"episode_length"}):
        row[name] = row[name.replace("team_a_", "team_b_", 1)] = 1
    return row | values


def save_pairing(
    folder: Path, games: list[dict[str, Any]], metrics: list[dict[str, Any]]
) -> tuple[Path, Any, Any]:
    team_a, team_b = Team("one", "ippo", "/one"), Team("two", "qmix", "/two")
    write_csv(folder / "evaluation_x/episodes.csv", games)
    write_csv(folder / "evaluation_x/full_metrics.csv", metrics)
    note = {"team_a": team_a._asdict(), "team_b": team_b._asdict(), "seed": 1}
    (folder / "pairing.json").write_text(json.dumps(note))
    return folder, team_a, team_b


def test_field_lists_one_chosen_save_per_seed(tmp_path: Path) -> None:
    rows = [
        {"seed": seed, "chosen": chosen, "folder": f"{seed}/{step}"}
        for seed, step, chosen in (
            (12, 1, "True"),
            (11, 1, "False"),
            (11, 2, "True"),
            (12, 2, "False"),
        )
    ]
    write_csv(tmp_path / "saves.csv", rows)
    chosen = make_field.chosen_saves(tmp_path / "saves.csv")
    assert list(chosen.items()) == [("11", "11/2"), ("12", "12/1")]
    for wrong in ("True", "False"):
        write_csv(
            tmp_path / "saves.csv",
            [row | {"chosen": wrong} if row["seed"] == 11 else row for row in rows],
        )
        with pytest.raises(ValueError, match="exactly one save"):
            make_field.chosen_saves(tmp_path / "saves.csv")
    (tmp_path / "saves.csv").write_text("seed,chosen,folder\n")
    with pytest.raises(ValueError, match="exactly one save"):
        make_field.chosen_saves(tmp_path / "saves.csv")
    places = [
        {"name": f"happo-{seed}", "reference": f"{tmp_path}/happo/{seed}/2"}
        for seed in (11, 12)
    ]
    settings = make_field.tournament_settings(places, tmp_path)
    assert settings["entrants"] == {"happo-11": "happo/11/2", "happo-12": "happo/12/2"}
    assert settings["maps"] == list(round_robin.MAPS)
    assert settings["games_per_opponent"] == round_robin.GAMES
    field = tmp_path / "field.json"
    field.write_text(json.dumps([FIELD[0]._asdict() | {"note": 1}, FIELD[1]._asdict()]))
    assert round_robin.read_field(field) == FIELD[:2]
    field.write_text(json.dumps([FIELD[0]._asdict()] * 2))
    with pytest.raises(ValueError, match="twice"):
        round_robin.read_field(field)
    for name in ("a--b", "a/b"):
        field.write_text(json.dumps([FIELD[0]._asdict() | {"name": name}]))
        with pytest.raises(ValueError, match="team name"):
            round_robin.read_field(field)


def test_round_robin_meets_every_two_teams_once() -> None:
    teams = [Team(name, name[0], name) for name in ("a1", "b1", "a2", "b2")]
    pairings = round_robin.list_pairings(teams, None)
    names = ["".join(team.name for team in pair) for pair in pairings]
    assert names == ["a1a2", "a1b1", "a1b2", "a2b2", "b1a2", "b1b2"]
    only = round_robin.list_pairings(teams, "b1")
    assert [pair for pair in pairings if teams[1] in pair] == only
    assert len(round_robin.list_pairings(FIELD, None)) == 4005
    for count in (1, 2, 4, 7):
        parts: list[Any] = [
            round_robin.share(pairings, f"{k + 1}/{count}") for k in range(count)
        ]
        assert [pair for part in parts for pair in part] == pairings
        assert max(map(len, parts)) - min(map(len, parts)) <= 1
    for wrong in ("0/2", "3/2", "0/0", "-1/2", "1"):
        with pytest.raises(ValueError):
            round_robin.share(pairings, wrong)


@pytest.mark.parametrize("finished", [True, False])
def test_play_marks_only_a_finished_pairing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finished: bool
) -> None:
    folder = tmp_path / "a--b"
    folder.mkdir()
    (folder / "left-over").touch()
    seen: dict[str, object] = {}

    def evaluate(*teams: str, **settings: object) -> SimpleNamespace:
        seen.update(settings, teams=teams, clean=not folder.exists())
        folder.mkdir()
        return SimpleNamespace(episodes=list(range(100 if finished else 99)))

    monkeypatch.setattr(round_robin, "load", str)
    monkeypatch.setattr(round_robin.marl_bgs, "evaluate", evaluate)
    if finished:
        round_robin.play(FIELD[0], FIELD[1], folder)
    else:
        with pytest.raises(RuntimeError, match="99 games"):
            round_robin.play(FIELD[0], FIELD[1], folder)
    assert (folder / "pairing.json").exists() is finished
    assert seen["clean"] and seen["teams"] == (FIELD[0].reference, FIELD[1].reference)
    assert seen["seed"] == round_robin.zlib.crc32(b"a--b")
    assert (seen["num_episodes"], seen["num_envs"]) == (100, 128)


def test_strangers_and_opponents_follow_the_margins() -> None:
    teams = [
        Team(f"{method}-{run}", method, f"{method}-{run}")
        for method in ("ippo", "happo", "tarmac")
        for run in range(1, 7)
    ]
    margins = {team.name: float(team.name[-1]) for team in teams}
    margins |= {f"happo-{run}": run + 0.1 for run in range(1, 7)}
    pairs = extra.choose_strangers(teams, margins)
    assert list(pairs) == [team.name for team in teams]
    for run in range(1, 7):
        after = run % 6 + 1
        assert pairs[f"ippo-{run}"] == (f"ippo-{after}", f"happo-{after}")
        assert pairs[f"happo-{run}"] == (f"happo-{after}", f"ippo-{after}")
        assert pairs[f"tarmac-{run}"] == (f"tarmac-{after}", f"ippo-{after}")
    crowded = dict(margins) | {f"happo-{run}": 1.0 for run in range(1, 7)}
    matched = extra.choose_strangers(teams, crowded)
    assert len({matched[f"ippo-{run}"][1] for run in range(1, 7)}) == 6
    assert {matched[f"happo-{run}"][1] for run in range(1, 7)} == {"ippo-1"}

    assert extra.choose_opponents(teams, margins, set()) == [
        "ippo-2",
        "happo-2",
        "tarmac-2",
    ]
    taken = {"ippo-2", "happo-2", "happo-1"}
    assert extra.choose_opponents(teams, margins, taken) == [
        "ippo-1",
        "happo-3",
        "tarmac-2",
    ]
    tied = dict.fromkeys(margins, 0.0)
    assert extra.choose_opponents(teams, tied, set())[0] == "ippo-5"


def test_the_papers_field_gives_its_job_lists() -> None:
    margins = {team.name: index % 10 + index / 1000 for index, team in enumerate(FIELD)}
    jobs = extra.scenario_jobs(FIELD)
    assert len(jobs) == len({job["id"] for job in jobs}) == 100
    assert {job["seed"] for job in jobs[:90]} == {extra.SCENARIO_SEED}
    assert len({job["seed"] for job in jobs[90:]}) == 10
    jobs = extra.stranger_jobs(FIELD, margins)
    assert len(jobs) == len({job["id"] for job in jobs}) == 8910
    for job in jobs:
        talks = "/tarmac/" in job.get("stranger", "")
        assert job.get("exchange", False) is talks
        assert not talks or ("/tarmac/" in job["team"] and "--same--" in job["id"])
    assert sum(job.get("exchange", False) for job in jobs) == 10 * 9 * 5
    seeds: dict[tuple[str, str], set[int]] = {}
    for job in jobs:
        assert job["opponent"] not in (job["team"], job.get("stranger"))
        seeds.setdefault((job["team"], job["opponent"]), set()).add(job["seed"])
    assert len(seeds) == 810 and all(len(found) == 1 for found in seeds.values())
    host, rival = jobs[0]["id"].split("--")[:2]
    assert jobs[0]["seed"] == extra.zlib.crc32(f"{host}--{rival}".encode())

    jobs = extra.message_jobs(FIELD)
    assert len(jobs) == len({job["id"] for job in jobs}) == 10 * 70 * 4
    assert not any("mappo-" in job["id"].replace("ff_mappo-", "") for job in jobs)
    for job in jobs:
        first, second, arm = job["id"].split("--")
        side = "team" if first.startswith("tarmac") else "opponent"
        assert job[f"{side}_messages"] == arm and "/tarmac/" in job[side]
        assert len(job) == 5
        assert job["seed"] == extra.zlib.crc32(f"{first}--{second}".encode())


@pytest.fixture(scope="module")
def talkers() -> dict[str, marl_bgs.System]:
    config = ppo.PPOConfig(message_rounds=2)
    weights = ppo.initialize_ppo(jax.random.key(0), config, method="tarmac")
    one = weights.actor_params
    runs = {"one": one, "two": jax.tree.map(jnp.flipud, one)}
    return {
        name: ppo.make_ppo_system(run, method="tarmac") for name, run in runs.items()
    }


@pytest.fixture(scope="module")
def moment() -> Moment:
    config = evaluation_env_config(team_sizes=(5, 5))
    env = marl_bgs.make("tdm", env_config=config, num_envs=4, metrics="none")
    inputs = env.policy_inputs(*env.reset(jax.random.key(0)))
    # Nobody reads messages on a game's first tick, so this is a later one.
    inputs = inputs._replace(episode_start=jnp.zeros(4, bool))
    memory = jax.random.normal(jax.random.key(1), (4, 5, 128))
    return memory, inputs, jax.random.split(jax.random.key(2), 4)


def play_silently(_: object, memory: jax.Array, *rest: object) -> marl_bgs.SystemOutput:
    return marl_bgs.SystemOutput(cast(Any, rest[-1])[:, None], memory)


def test_two_tarmac_runs_exchange_messages(
    talkers: dict[str, marl_bgs.System], moment: Moment, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extra, "load", talkers.__getitem__)
    seat = extra.seat.__wrapped__
    memory, inputs, keys = moment

    def after(
        team: marl_bgs.System,
        before: jax.Array,
        variables: object = None,
        seen: marl_bgs.SystemInput = inputs,
    ) -> tuple[Any, Any]:
        play: Any = jax.jit(team.apply)
        output = play(variables or team.variables, before, seen, keys)
        return np.asarray(output.next_memory), output.actions

    one, two = (after(talkers[name], memory) for name in ("one", "two"))
    itself = after(seat("one", "one", "Priest", True), memory)
    joined = seat("one", "two", "Priest", True)
    everyone = after(joined, memory, (joined.variables[0], jnp.ones(5, bool)))
    for team, whole in ((itself, one), (everyone, two)):
        np.testing.assert_allclose(team[0], whole[0], atol=1e-6)
        jax.tree.map(np.testing.assert_array_equal, team[1], whole[1])

    mixed = after(joined, memory)[0]
    assert np.abs(mixed - one[0]).max(axis=(0, 2)).min() > 1e-4
    for slot in range(5):
        moved = after(joined, memory.at[:, slot].add(1.0))[0]
        assert np.abs(moved - mixed).max(axis=(0, 2)).min() > 1e-4
    first, second = (
        jax.tree.map(operator.itemgetter(run), joined.variables[0]) for run in (0, 1)
    )
    cell = second["params"]["TarMACRNN_0"]
    cell["round"]["kernel"] = cell["round"]["kernel"] + 1.0
    runs = jax.tree.map(extra.stack_runs, first, second)
    moved = after(joined, memory, (runs, joined.variables[1]))[0]
    assert np.abs(moved - mixed).max(axis=(0, 2)).min() > 1e-4

    starts = inputs._replace(episode_start=jnp.ones(4, bool))
    alone = after(joined, memory, seen=starts)[0]
    for slots, name in ((slice(4), "one"), (slice(4, 5), "two")):
        whole = after(talkers[name], memory, seen=starts)[0]
        np.testing.assert_allclose(alone[:, slots], whole[:, slots], atol=1e-6)

    view = inputs.actors.observation
    life = view.spawn_lifecycle
    dead = life.alive_mask_by_agent_by_team.at[:, :, 0, 4].set(False)
    life = life._replace(alive_mask_by_agent_by_team=dead)
    view = view._replace(spawn_lifecycle=life)
    fallen = inputs._replace(actors=inputs.actors._replace(observation=view))
    silent = after(joined, memory, seen=fallen)[0]
    moved = after(joined, memory.at[:, 4].add(1.0), seen=fallen)[0]
    assert not np.abs(moved - silent)[:, :4].any()
    assert extra.CLASSES.index("Priest") == 4
    with pytest.raises(RuntimeError, match="Only TarMAC teams"):
        extra.exchange_messages(play_silently)(joined.variables, *moment)


def test_changed_messages_change_what_tarmac_hears(
    talkers: dict[str, marl_bgs.System], moment: Moment
) -> None:
    team = talkers["one"]
    memory, inputs, keys = moment

    def after(
        arm: str, before: jax.Array, seen: marl_bgs.SystemInput = inputs
    ) -> Floats:
        play = extra.change_messages(team.apply, arm) if arm else team.apply
        play = cast(Any, jax.jit(play))
        return np.asarray(play(team.variables, before, seen, keys).next_memory)

    others = np.arange(5) != 2
    moved = memory.at[:, 2].add(1.0)
    for arm, hears in (("", True), ("own", False), ("off", False)):
        change = np.abs(after(arm, moved) - after(arm, memory)).max(axis=(0, 2))
        assert change[2] > 1e-4
        assert change[others].min() > 1e-4 if hears else not change[others].any()
    assert not np.allclose(after("own", memory), after("off", memory))
    games = memory.at[2].add(1.0)
    change = np.abs(after("shuffled", games) - after("shuffled", memory))
    assert change[0].any() and change[1].any() and not change[3].any()
    fresh = inputs._replace(episode_start=jnp.array([True, False, False, False]))
    shuffled, silent = after("shuffled", memory, fresh), after("off", memory, fresh)
    np.testing.assert_allclose(shuffled[0], silent[0], atol=1e-6)
    assert not np.allclose(shuffled[1:], silent[1:], atol=1e-4)
    for wrong in ("as-trained", "shuffle"):
        with pytest.raises(ValueError, match="unknown kind"):
            extra.change_messages(team.apply, wrong)
    donor, found = extra.donor_games(jnp.ones(1, bool), jnp.ones((1, 5), bool))
    assert donor.shape == found.shape == (1, 5) and not found.any()
    donor, found = extra.donor_games(
        jnp.array([True, True, False, True]), jnp.ones((4, 5), bool).at[3, 1].set(False)
    )
    assert donor[:, 0].tolist() == [3, 3, 0, 0] and found[:, 0].all()
    assert found[:, 1].tolist() == [False, False, True, True]
    with pytest.raises(RuntimeError, match="Only a TarMAC team"):
        extra.change_messages(play_silently, "off")(team.variables, *moment)


def test_a_missing_repeated_or_unfinished_game_is_refused(tmp_path: Path) -> None:
    good = [game(number) for number in range(3)]
    write_csv(tmp_path / "episodes.csv", good)
    assert len(collect.read_games(tmp_path, 3)) == 3
    write_csv(tmp_path / "episodes.csv", good[:1])
    assert len(collect.read_games(tmp_path, 1)) == 1
    for bad, message in (
        (good[:2], "3 different games"),
        ([*good[:2], good[0]], "3 different games"),
        ([*good, good[0]], "3 different games"),
        ([*good[:2], game(2, outcome="0")], "unfinished"),
        ([*good[:2], game(2, outcome="")], "unfinished"),
    ):
        write_csv(tmp_path / "episodes.csv", bad)
        with pytest.raises(ValueError, match=message):
            collect.read_games(tmp_path, 3)
    (tmp_path / "episodes.csv").write_text("episode_id,outcome\n")
    with pytest.raises(ValueError, match="3 different games"):
        collect.read_games(tmp_path, 3)


def test_a_pairing_keeps_the_games_own_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(collect, "GAMES", 5)
    games = [
        game(0, "1", 25, 0),
        game(1, "2", 3, 20),
        game(2, "3", 12, 8),
        game(3, "3", 7, 7),
        game(4, "3", 0, 1),
    ]
    metrics = [metric_row(number, team_a_kills=number) for number in range(5)]
    metrics[4] = metric_row(4, team_a_kills=3)
    task = save_pairing(tmp_path / "good", games, metrics)
    pairing, pooled = collect.read_pairing(task)
    assert (pairing.wins, pairing.draws, pairing.losses) == (1, 3, 1)
    assert pairing.draws_with_leader == 2
    assert pairing.margin == pytest.approx((20 - 17 + 4 + 0 - 1) / 5)
    assert pairing.unlimited_margin == pytest.approx((25 - 17 + 4 + 0 - 1) / 5)
    assert (pairing.kills, pairing.opponent_kills) == (9 / 5, 1.0)
    assert pairing.distinct_games == 4  # the last two games differ only in their ids
    assert [side[2, 0] for side in pooled] == [500, 500]

    with pytest.raises(ValueError, match="other teams"):
        collect.read_pairing((task[0], task[2], task[1]))
    moved = [*games[:4], games[4] | {"map_id": 47}]
    with pytest.raises(ValueError, match="every test map"):
        collect.read_pairing(save_pairing(tmp_path / "map", moved, metrics))
    with pytest.raises(ValueError, match="4 rows of metrics"):
        collect.read_pairing(save_pairing(tmp_path / "rows", games, metrics[:4]))
    with pytest.raises(FileNotFoundError):
        collect.read_pairing((tmp_path / "none", task[1], task[2]))


def test_metrics_pool_by_their_own_weights() -> None:
    columns, weights = collect.metric_plan()
    name, weight = next(
        (name, weight)
        for name, weight in zip(columns, weights, strict=True)
        if weight and weight != "episode_length" and not collect.per_tick(name)
    )
    rows = [
        metric_row(0, **{weight: 1, name: 0.5}),
        metric_row(1, **{weight: 3, name: 0.1}),
        metric_row(2, **{weight: 9, name: ""}),
    ]
    header, cells = list(rows[0]), [[str(cell) for cell in r.values()] for r in rows]
    side_a, side_b = collect.pool_games(header, cells)
    values = collect.summarize_metrics(side_a)
    assert values[name] == pytest.approx((0.5 + 3 * 0.1) / 4)
    assert values["team_a_kills"] == pytest.approx(100 * 3 / 300)
    assert collect.summarize_metrics(side_b)[name] == pytest.approx(1.0)
    empty = collect.summarize_metrics(np.zeros_like(side_a))
    assert all(math.isnan(value) for value in empty.values())


def save_scenarios(folder: Path, names: list[str]) -> None:
    for name, scenario in itertools.product(names, range(1, 9)):
        run = folder / name / f"scenario-{scenario}/run"
        write_csv(run / "episodes.csv", [game(0), game(1, "3"), game(2, "2")])
        write_csv(run / "full_metrics.csv", [target_row(uses) for uses in (0, 2, "")])
        (folder / name / "job.json").write_text(json.dumps({"id": name}))


def target_row(uses: object) -> dict[str, object]:
    row: dict[str, object] = {}
    for slot in range(10):
        row[f"agent_{slot}_active"] = int(slot in (0, 1, 5))
        row[f"agent_{slot}_class_id"] = {0: 2, 1: 5, 5: 1}.get(slot, 0)
    for actor, target in itertools.product(range(10), repeat=2):
        for column in ("ultimate_applications", "basic_applications"):
            row[f"agent_{actor}_to_agent_{target}_{column}"] = 0
        if actor < 5 <= target:
            row[f"agent_{actor}_to_agent_{target}_kill_contributions"] = 0
    row |= {f"agent_{slot}_deaths": 0 for slot in range(10)}
    row["agent_0_deaths"] = row["agent_1_to_agent_5_kill_contributions"] = uses
    row["agent_0_to_agent_5_ultimate_applications"] = uses
    row["agent_1_to_agent_1_basic_applications"] = 1
    row["agent_1_to_agent_5_ultimate_applications"] = 1
    return row


def test_scenario_games_need_every_team(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(collect, "SCENARIO_GAMES", 3)
    monkeypatch.setattr(collect, "RANDOM_RUNS", 1)
    field = tmp_path / "field.json"
    field.write_text(json.dumps([team._asdict() for team in FIELD[:2]]))
    names = [FIELD[0].name, FIELD[1].name, "random-1"]
    save_scenarios(tmp_path / "good", names)
    collect.collect_scenarios(tmp_path / "good", field, tmp_path)
    rows = collect.read_rows(tmp_path / "scenarios.csv")
    assert len(rows) == 24
    assert {row["method"] for row in rows} == {FIELD[0].method, "random"}
    assert {(row["wins"], row["draws"], row["losses"]) for row in rows} == {("1",) * 3}
    targets = [
        [row[key] for key in ("actor", "ability", "target", "slot", "itself", "games")]
        for row in collect.read_rows(tmp_path / "scenario_targets.csv")
        if row["team"] == "random-1" and row["scenario"] == "8"
    ]
    assert targets == [
        ["Warrior", "Charge", "Mage", "0", "0", "1"],
        ["Warrior", "Death", "Warrior", "0", "1", "1"],
        ["Priest", "Heal", "Priest", "1", "1", "3"],
        ["Priest", "Salvation", "Mage", "0", "0", "3"],
        ["Priest", "Kill", "Mage", "0", "0", "1"],
    ]
    for label, wrong in (
        ("team", names[1:]),
        ("random", names[:2]),
        ("unknown", [*names, "stray"]),
    ):
        save_scenarios(tmp_path / label, wrong)
        with pytest.raises(ValueError, match="missing or unknown"):
            collect.collect_scenarios(tmp_path / label, field, tmp_path)
    short = tmp_path / "good" / names[0] / "scenario-3/run/full_metrics.csv"
    short.write_text("\n".join(short.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="2 rows of metrics"):
        collect.collect_scenarios(tmp_path / "good", field, tmp_path)
    (tmp_path / "good" / names[0] / "job.json").unlink()
    with pytest.raises(FileNotFoundError):
        collect.collect_scenarios(tmp_path / "good", field, tmp_path)


def test_stranger_games_need_every_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(collect, "GAMES", 1)
    teams = [team for team in FIELD if team.method in ("ippo", "tarmac")]
    field = tmp_path / "field.json"
    field.write_text(json.dumps([team._asdict() for team in teams]))
    margins = {team.name: float(index) for index, team in enumerate(teams)}
    pairs = {team.name: (teams[8].name, teams[9].name) for team in teams}

    def choose(*_: object) -> dict[str, tuple[str, str]]:
        return pairs

    monkeypatch.setattr(extra, "choose_strangers", choose)
    jobs = extra.stranger_jobs(teams, margins)
    for job in jobs:
        folder = tmp_path / "games" / job["id"]
        write_csv(folder / "evaluation_x/episodes.csv", [game(0, "1", 40, 1)])
        (folder / "job.json").write_text(json.dumps(job))
    collect.collect_strangers(tmp_path / "games", field, tmp_path)
    rows = collect.read_rows(tmp_path / "strangers.csv")
    assert len(rows) == len(jobs) == 20 * 2 * 11
    assert {row["margin"] for row in rows} == {"20.0"}
    whole = [row for row in rows if row["kind"] == "intact"]
    assert len(whole) == 40 and {row["class"] + row["stranger"] for row in whole} == {
        ""
    }
    lost = tmp_path / "games" / jobs[-1]["id"]
    (lost / "job.json").unlink()
    with pytest.raises(FileNotFoundError):
        collect.collect_strangers(tmp_path / "games", field, tmp_path)
    lost.rename(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="does not hold the 22 jobs"):
        collect.collect_strangers(tmp_path / "games", field, tmp_path)


def test_message_games_count_from_tarmacs_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(collect, "GAMES", 4)
    teams = [team for team in FIELD if team.name in ("ff_ippo-11", "tarmac-11")]
    teams.append(FIELD[METHODS.index("qmix") * 10])
    field = tmp_path / "field.json"
    field.write_text(json.dumps([team._asdict() for team in teams]))
    jobs = extra.message_jobs(teams)
    assert [job["id"] for job in jobs[:2]] == [
        "ff_ippo-11--tarmac-11--as-trained",
        "tarmac-11--qmix-11--as-trained",
    ]
    games = [game(0), game(1), game(2, "3", 9, 5), game(3, "2", 5, 20)]
    for job in jobs:
        folder = tmp_path / "games" / job["id"]
        write_csv(folder / "evaluation_x/episodes.csv", games)
        (folder / "job.json").write_text(json.dumps(job))
    collect.collect_messages(tmp_path / "games", field, tmp_path)
    rows = collect.read_rows(tmp_path / "messages.csv")
    assert len(rows) == 8 and {row["team"] for row in rows} == {"tarmac-11"}
    seen = {
        row["opponent"]: [row[name] for name in ("wins", "draws", "losses", "margin")]
        for row in rows
    }
    assert seen == {
        "ff_ippo-11": ["1", "1", "2", "-4.75"],
        "qmix-11": ["2", "1", "1", "4.75"],
    }
    more = [*teams, FIELD[METHODS.index("pqn_iql") * 10]]
    field.write_text(json.dumps([team._asdict() for team in more]))
    with pytest.raises(ValueError, match="every TarMAC team"):
        collect.collect_messages(tmp_path / "games", field, tmp_path)
    field.write_text(json.dumps([team._asdict() for team in teams]))
    lost = tmp_path / "games" / jobs[-1]["id"]
    lost.rename(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="every TarMAC team"):
        collect.collect_messages(tmp_path / "games", field, tmp_path)
    (tmp_path / "none").mkdir()
    with pytest.raises(ValueError, match="every TarMAC team"):
        collect.collect_messages(tmp_path / "none", field, tmp_path)


def test_curves_keep_the_fixed_checks(tmp_path: Path) -> None:
    def check(purpose: str, step: int, *margins: int) -> dict[str, object]:
        cells = [
            {"mean_team_a_score": margin, "mean_team_b_score": 0} for margin in margins
        ]
        return {"purpose": purpose, "env_steps": step, "cells": cells}

    run = tmp_path / "study/cases/x--seed-20261201/run"
    run.mkdir(parents=True)
    checks = [check("routine", 9, 30, 10), check("confirmation", 9, 1)]
    checks.append(check("routine", 0, -4, 1))
    (run / "validation_results.json").write_text(json.dumps(checks))
    collect.collect_curves(tmp_path, [f"happo={tmp_path / 'study'}"])
    rows = collect.read_rows(tmp_path / "learning_curves.csv")
    assert [(row["seed"], row["env_steps"], row["margin"]) for row in rows] == [
        ("20261201", "0", "-1.5"),
        ("20261201", "9", "20.0"),
    ]
    with pytest.raises(ValueError, match="no validation results"):
        collect.collect_curves(tmp_path, [f"happo={tmp_path / 'other'}"])


def test_methods_are_averaged_with_equal_weight() -> None:
    one, two = np.arange(10.0), np.array([1.0, 2.0, 6.0])
    low, high = average_runs(one.tolist())[1:]
    assert tables.average_methods([one]) == pytest.approx((4.5, low, high))
    middle, low, high = tables.average_methods([one, two])
    assert middle == pytest.approx((4.5 + 3) / 2)
    welch: Any = stats.ttest_ind(one, -two, equal_var=False)
    bounds = welch.confidence_interval(0.95)  # of the sum of the two means
    assert (low, high) == pytest.approx((bounds.low / 2, bounds.high / 2))
    assert tables.average_methods([one * 0, one * 0]) == (0, 0, 0)


def test_holm() -> None:
    adjusted = tables.holm([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert tables.holm([0.02, 0.02, 0.02]) == pytest.approx([0.06] * 3)
    assert tables.holm([0.6, 0.9]) == [1.0, 1.0]
    assert tables.holm([]) == []


def test_the_rank_test_is_exact_with_equal_scores() -> None:
    one = np.arange(10) * 2.0
    for shift in (0.5, 5.5, 30.5):
        found: Any = stats.mannwhitneyu(one, one + shift, method="exact")
        assert tables.rank_test(one, one + shift) == pytest.approx(found.pvalue)
    assert tables.rank_test([1.0] * 10, [1.0] * 10) == 1.0
    tied = [0.0] * 5 + [1.0] * 5
    assert tables.rank_test(tied, [1.0] * 10) == pytest.approx(
        2 * math.comb(15, 5) / math.comb(20, 10)
    )
    noisy = [value + 1e-13 for value in tied]
    assert tables.rank_test(noisy, [1.0] * 10) == tables.rank_test(tied, [1.0] * 10)


@pytest.mark.parametrize(
    ("value", "text"),
    [(26.5, "+27"), (-26.5, "-27"), (0.5, "+1"), (0.49, "0"), (-0.2, "0"), (0.0, "0")],
)
def test_a_half_rounds_away_from_zero(value: float, text: str) -> None:
    assert tables.signed(value) == text
    assert tables.whole(0.1 * 3 * value / 0.3) == tables.whole(value)


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("results")
    strength = {
        team.name: 2.0 * (8 - index // 10) + 0.1 * (index % 10)
        for index, team in enumerate(FIELD)
    }
    pairings: list[Any] = []
    for a, b in itertools.combinations(FIELD, 2):
        gap = strength[a.name] - strength[b.name]
        won, lost = 40 + round(gap), 30 - round(gap)
        pairings.append(
            collect.Pairing(
                *(a.name, b.name, a.method, b.method),
                *(won, 100 - won - lost, lost, 10, gap, gap + 0.5),
                *(9.0, 8.0, 8.0, 9.0, 60),
            )
        )
    collect.write_rows(folder / "pairings.csv", [vars(p) for p in pairings])
    names = [*tables.SCREEN_COLUMNS, *tables.RATIO_MEASURES, "team_a_damage_done"]
    noise = np.random.default_rng(0).normal(size=(len(FIELD), len(names)))
    rows: list[dict[str, object]] = []
    for index, team in enumerate(FIELD):
        row: dict[str, object] = dict(zip(names, noise[index].tolist(), strict=True))
        row["team_a_kills"] = strength[team.name]
        row["team_a_deaths"] = -strength[team.name]
        row["team_a_basic_activations"] = index * 7 % 10 + index // 10 / 9
        rows.append({"team": team.name, "method": team.method} | row)
    collect.write_rows(folder / "team_metrics.csv", rows)
    assert collect.read_pairings(folder / "pairings.csv") == pairings
    return folder


@pytest.fixture
def few_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables, "SHUFFLES", 400)


@pytest.mark.usefixtures("few_draws")
def test_ranking_and_matchups_agree_from_both_sides(results: Path) -> None:
    built = tables.ranking(results)
    order = [tables.NAMES[method] for method in METHODS]
    assert [row["Method"] for row in built["ranking"]] == order
    assert len(built["ranking-runs"]) == 90 and len(built["ranking-tests"]) == 36
    ratings = [float(row["Elo"].replace(",", "")) for row in built["ranking-runs"]]
    assert np.mean(ratings) == pytest.approx(1200, abs=1)
    assert min(ratings[:10]) > max(ratings[10:20]) > min(ratings[10:20]) > ratings[-1]
    assert built["ranking-draws"][0]["Games"] == "400,500"
    assert built["ranking-draws"][0]["Drawn (%)"] == "30.0"
    assert built["ranking-draws"][0]["Drawn games with a leader (%)"] == "33.3"
    shares = [row["Won / drawn / lost (%)"].split(" / ") for row in built["ranking"]]
    assert shares[0] == shares[-1][::-1] == ["48", "30", "22"]
    margins = [float(row["Margin"]) for row in built["ranking"]]
    assert sum(margins) == pytest.approx(0, abs=0.1)
    assert [row["Method"] for row in built["ranking-differences"]] == order[1:]

    rows = {row["Method"]: row for row in tables.matchups(results)["matchups"]}
    for one, two in itertools.combinations(order, 2):
        margin, shares, distinct = rows[one][two].split()
        mirrored, back, same = rows[two][one].split()
        assert float(margin) == -float(mirrored) and distinct == same == "(6,000)"
        assert shares.split("/") == back.split("/")[::-1]
        assert rows[one][one] == "(2,700)"


@pytest.mark.usefixtures("few_draws")
def test_teamwork_finds_only_what_follows_margin(results: Path, tmp_path: Path) -> None:
    built = tables.teamwork(results)
    shown = {row["Measure"]: row for row in built["teamwork"]}
    kills = shown["Kills, per 100 ticks"]
    assert kills["Within methods"] == kills["Between methods"] == "+1.00"
    assert kills["90 teams"] == "+1.00" and kills["Corrected p"] == f"{1 / 401:.4f}"
    assert shown["Deaths, per 100 ticks"]["Within methods"] == "-1.00"
    assert max(float(row["Corrected p"]) for row in built["teamwork-all"]) > 0.5
    tested = [row["Metric"] for row in built["teamwork-all"]]
    assert "slowed_damage_per_tick" not in tested and len(set(tested)) == len(tested)
    assert [tables.signed(value) for value in (-0.4, 0.4, -1.6, 2.0)] == [
        "0",
        "0",
        "-2",
        "+2",
    ]
    controls = tables.teamwork_controls(results)["teamwork-controls"]
    assert len(controls) == 6 and all("Plain, p" not in row for row in controls)

    rows = collect.read_rows(results / "team_metrics.csv")
    unused = next(
        name
        for name in tables.SCREEN_COLUMNS
        if name not in {m[0] for m in (*tables.FIGURE_MEASURES, *tables.TABLE_MEASURES)}
    )
    healing = tables.FIGURE_MEASURES[4][0]
    for row in rows:
        row[unused] = "2.0"
        row[healing] = row["team_a_damage_done"]
    collect.write_rows(tmp_path / "team_metrics.csv", rows)
    (tmp_path / "pairings.csv").write_bytes((results / "pairings.csv").read_bytes())
    tested = {row["Metric"] for row in tables.teamwork(tmp_path)["teamwork-all"]}
    all_tested = {row["Metric"] for row in built["teamwork-all"]}
    assert all_tested - tested == {unused}
    explained = tables.teamwork_controls(tmp_path)["teamwork-controls"][4]
    assert explained["Damage done"] == explained["Damage done, p"] == "-"
    originals = collect.read_rows(results / "team_metrics.csv")
    for row, original in zip(rows, originals, strict=True):
        if row["method"] != METHODS[0]:
            row[healing] = original[healing]
    collect.write_rows(tmp_path / "team_metrics.csv", rows)
    built = tables.teamwork_controls(tmp_path)["teamwork-controls"]
    assert all("Plain, p" not in row for row in built)
    mixed = built[4]
    assert mixed["Damage done, same sign"].endswith("of 8")
    assert mixed["Basics used, same sign"].endswith("of 9")
    assert float(mixed["Damage done"]) == pytest.approx(0, abs=1)


@pytest.mark.usefixtures("few_draws")
def test_a_strangers_cost_is_the_change_from_the_whole_team(tmp_path: Path) -> None:
    rows = [
        {
            "host": f"{method}-{run}",
            "method": method,
            "opponent": opponent,
            "kind": kind,
            "class": name,
            "stranger": "",
            "margin": 5.0 + run - {"intact": 0, "same": 1, "other": 3}[kind],
        }
        for method in METHODS
        for run in range(10)
        for opponent in ("x", "y")
        for kind, name in (
            ("intact", ""),
            *itertools.product(("same", "other"), tables.CLASSES),
        )
    ]
    write_csv(tmp_path / "strangers.csv", rows)
    built = tables.strangers(tmp_path)
    assert len(built["strangers"]) == 11 and len(built["strangers-classes"]) == 55
    for row in built["strangers"]:
        assert row["Same method"] == "-1.00 [-1.00, -1.00]"
        assert row["Other method"] == "-3.00 [-3.00, -3.00]"
        assert row["Other method, further change"] == "-2.00 [-2.00, -2.00]"


def test_scenario_tables_show_the_runs_spread(tmp_path: Path) -> None:
    methods = (*METHODS, "random")
    wins = [
        {"team": f"{method}-{run}", "method": method, "scenario": scenario}
        | {"wins": run * scenario, "draws": 6, "losses": 250 - run * scenario}
        for method in methods
        for run, scenario in itertools.product(range(10), range(1, 9))
    ]
    write_csv(tmp_path / "scenarios.csv", wins)
    built = tables.scenarios(tmp_path)
    assert len(built["scenarios"]) == len(built["scenarios-runs"]) == 10
    assert built["scenarios"][0]["S2"] == "9.0 - 6.0 - 241.0"
    assert built["scenarios-runs"][0]["S2"] == "0 to 18"

    aims = [
        {"team": f"happo-{run}", "method": "happo", "scenario": scenario}
        | {"actor": actor, "ability": ability, "target": target, "slot": slot}
        | {"itself": int(ability == "Death"), "games": games}
        for scenario, actor, ability, target, slot, games in (
            (3, "Hunter", "Basic", "Rogue", 3, 128),
            (3, "Hunter", "Death", "Hunter", 2, 64),
            (6, "Hunter", "Freezing Trap", "Rogue", 3, 256),
            (6, "Hunter", "Freezing Trap", "Mage", 0, 2),
        )
        for run in range(5)
    ]
    write_csv(tmp_path / "scenario_targets.csv", aims)
    built = tables.scenario_targets(tmp_path)
    steps = built["scenario-key-steps"]
    assert [row["Scenario"] for row in steps] == list("12345678")
    assert (steps[2]["HAPPO"], steps[2]["TarMAC"]) == (
        "88 (75 to 100)",
        "100 (100 to 100)",
    )
    assert (steps[5]["HAPPO"], steps[5]["Random"]) == ("50 (0 to 100)", "0 (0 to 0)")
    assert steps[0]["HAPPO"] == "0 (0 to 0)"
    (shown,) = built["scenario-targets"]
    assert (shown["Action"], shown["Target"]) == ("Freezing Trap", "Rogue")
    actions = built["scenario-actions"]
    assert [row["Action"] for row in actions] == ["Basic", "Death", "Freezing Trap"]
    assert actions[1]["Target"] == "itself" and actions[0]["HAPPO"] == "25"


@pytest.mark.usefixtures("few_draws")
def test_messages_are_compared_with_the_games_as_trained(tmp_path: Path) -> None:
    cost = {"as-trained": 0, "own": 9, "shuffled": 8, "off": 7}
    rows = [
        {"team": f"tarmac-{run}", "opponent": opponent, "messages": kind}
        | {"wins": 50, "draws": 40, "losses": 10, "margin": run - cost[kind]}
        for run, opponent, kind in itertools.product(range(10), "xy", cost)
    ]
    write_csv(tmp_path / "messages.csv", rows)
    table = tables.messages(tmp_path)["messages"]
    assert [row["Messages"] for row in table] == list(cost)
    assert [row["Change"].split()[0] for row in table] == [
        "+0.00",
        "-9.00",
        "-8.00",
        "-7.00",
    ]
    assert table[3]["Margin"].startswith("-2.50 [")
    assert table[0]["Won / drawn / lost (%)"] == "50 / 40 / 10"


@pytest.mark.usefixtures("few_draws")
def test_curves_and_search_tables(tmp_path: Path) -> None:
    curves = [
        {"method": m, "seed": seed, "env_steps": step, "margin": step + seed}
        for m, seed, step in itertools.product(METHODS, range(10), (2_000_000, 0))
    ]
    write_csv(tmp_path / "learning_curves.csv", curves)
    table = tables.learning_curves(tmp_path)["learning-curves"]
    assert len(table) == 18
    assert (table[0]["Million steps"], table[0]["Margin"]) == ("0.0", "4.50")
    runs = [("ppo", "ippo", "reference", seed, seed) for seed in range(6)]
    runs += [("tarmac", "tarmac", "rounds-1", 1, -2.0)]
    names = ("table", "method", "setting", "seed", "margin")
    write_csv(
        tmp_path / "search.csv", [dict(zip(names, run, strict=True)) for run in runs]
    )
    built = tables.search(tmp_path)
    assert list(built) == ["search-ppo", "search-tarmac"]
    assert built["search-ppo"][0]["Mean"] == "+2.50"
    assert built["search-ppo"][0]["Spread"] == "5.00"
    assert len(built["search-ppo"][0]["Seeds"].split()) == 6


def test_saved_evaluations_hold_every_column_the_scripts_read() -> None:
    columns, weights = collect.metric_plan()
    read = {name for name in (*columns, *weights) if name}
    read |= {name.replace("team_a_", "team_b_", 1) for name in read}
    read |= {"episode_length", "team_a_kills", "team_b_deaths"}
    uses = {column for aimed in collect.AIMED.values() for column in aimed.values()}
    slots = range(10)
    read |= {
        f"agent_{actor}_to_agent_{target}_{use}"
        for actor, target, use in itertools.product(range(5), slots, uses)
    }
    assert read <= set(METRIC_COLUMNS_BY_NAME)
    assert {
        f"agent_{slot}_{name}" for slot in slots for name in ("active", "class_id")
    } <= (set(EPISODE_COLUMNS))
    assert set(game(0)) <= set(EPISODE_COLUMNS)
    assert EPISODE_COLUMNS[: collect.RUN_COLUMNS] == IDENTITY
