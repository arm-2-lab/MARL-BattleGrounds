"""Check method_rankings, which averages each method's runs in a round robin.

A run's numbers count each of its games once, its own method's included; a game's margin
is limited to the winning score; its Elo is the tournament's; a method's number is the
average of its runs, with Student's t interval from three runs on; by="run" gives the
runs behind it. In-memory, saved and reloaded results agree. A result that is no whole
finished tournament, an entrant without a method, an unknown name, a single method and
a game without its points, outcome or winning score fail.
"""

# pyright: reportPrivateUsage=false

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import pytest

import marl_battlegrounds as marl_bgs
from marl_battlegrounds.evaluation.results import TournamentResult

STRENGTH = {"A 1": 6, "A 2": 4, "A 3": 2, "B 1": 0, "C 1": -2, "C 2": -6}
METHODS = {run: run[0] for run in STRENGTH}


@pytest.fixture(scope="module")
def tournaments(tmp_path_factory: pytest.TempPathFactory) -> list[Any]:
    settings: dict[str, Any] = {
        "maps": [47],
        "games_per_opponent": 2,
        "max_steps": 2,
        "num_envs": 2,
        "metrics": "none",
    }
    entrants = dict.fromkeys(STRENGTH, "random")
    folder = tmp_path_factory.mktemp("rounds")
    saved = marl_bgs.run_tournament(entrants, output_dir=folder, **settings)
    assert saved.run_dir is not None
    memory = marl_bgs.run_tournament(entrants, **settings)
    return [memory, saved, marl_bgs.load_results(saved.run_dir)]


def give_scores(
    patch: pytest.MonkeyPatch, result: TournamentResult, scale: int = 1
) -> None:
    tables = {
        name: list(result._view.iter_rows(name, 128))
        for name in ("episodes", "tournament_rankings")
    }
    assert len(tables["episodes"]) == 30

    def played(name: str, size: int) -> Iterator[Mapping[str, Any]]:
        for row in tables[name]:
            if name == "tournament_rankings":
                yield {**row, "elo": 1200 + 10 * STRENGTH[row["policy"]]}
                continue
            a, b = row["team_a_policy"], row["team_b_policy"]
            margin = scale * (STRENGTH[a] - STRENGTH[b])
            draw = {a, b} == {"A 3", "B 1"}
            yield {
                **row,
                "team_a_score": max(margin, 0),
                "team_b_score": max(-margin, 0),
                "outcome": 3 if draw else 1 if margin > 0 else 2,
            }

    patch.setattr(result._view, "iter_rows", played)


def test_a_method_is_the_average_of_its_runs(
    tournaments: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    tables: list[Any] = []
    for result in tournaments:
        give_scores(monkeypatch, result)
        tables.append(result.method_rankings(METHODS))
    table = tables[0]
    for other in tables[1:]:
        assert other.keys() == table.keys()
        for name in table:
            np.testing.assert_array_equal(other[name], table[name])
    assert table["method"].tolist() == ["A", "B", "C"]
    assert table["runs"].tolist() == [3, 1, 2]
    # A 1 beats its five opponents by 2, 4, 6, 8 and 12, so 6.4. A 2: 4. A 3: 1.6.
    assert table["point_margin"] == pytest.approx([4, -0.8, -5.6])
    assert table["elo"] == pytest.approx([1240, 1200, 1160])
    quantile = 4.302653  # Student's t with two degrees of freedom
    for name, middle, spread in (("point_margin", 4, 2.4), ("elo", 1240, 20)):
        reach = quantile * spread / 3**0.5
        low, high = table[f"{name}_ci_low"], table[f"{name}_ci_high"]
        assert (low[0], high[0]) == pytest.approx((middle - reach, middle + reach))
        assert np.isnan([low[1:], high[1:]]).all()
    assert table["win_rate"] == pytest.approx([11 / 15, 2 / 5, 1 / 10])
    assert table["draw_rate"] == pytest.approx([1 / 15, 1 / 5, 0])
    assert table["loss_rate"] == pytest.approx([3 / 15, 2 / 5, 9 / 10])

    runs = tournaments[0].method_rankings(METHODS, by="run")
    assert runs["run"].tolist() == list(STRENGTH)
    assert runs["method"].tolist() == list("AAABCC")
    assert runs["point_margin"] == pytest.approx([6.4, 4, 1.6, -0.8, -3.2, -8])
    assert runs["elo"] == pytest.approx([1260, 1240, 1220, 1200, 1180, 1140])


def test_a_margin_is_limited_to_the_winning_score(
    tournaments: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    give_scores(monkeypatch, tournaments[0], scale=100)
    runs = tournaments[0].method_rankings(METHODS, by="run")
    assert runs["point_margin"] == pytest.approx([20, 12, 4, -4, -12, -20])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"outcome": None}, "points or its outcome"),
        ({"outcome": 0}, "points or its outcome"),
        ({"team_a_score": None}, "points or its outcome"),
        ({"team_b_score": None}, "points or its outcome"),
        ({"config_id": "unknown"}, "needs each game's winning score"),
    ],
)
def test_an_incomplete_game_is_refused(
    tournaments: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, Any],
    message: str,
) -> None:
    view = tournaments[0]._view
    tables = {
        name: list(view.iter_rows(name, 128))
        for name in ("episodes", "tournament_rankings")
    }
    tables["episodes"][-1] = {**tables["episodes"][-1], **change}

    def rows(name: str, size: int) -> Iterator[Mapping[str, Any]]:
        return iter(tables[name])

    monkeypatch.setattr(view, "iter_rows", rows)
    with pytest.raises(ValueError, match=message):
        tournaments[0].method_rankings(METHODS)


def test_other_results_and_names_are_refused(
    tournaments: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    memory, saved, loaded = tournaments
    renamed = {"A 9" if run == "A 1" else run: name for run, name in METHODS.items()}
    with pytest.raises(ValueError, match="missing \\['A 1'\\], unknown \\['A 9'\\]"):
        memory.method_rankings(renamed)
    with pytest.raises(ValueError, match="two or more methods"):
        memory.method_rankings(dict.fromkeys(METHODS, "A"))
    with pytest.raises(ValueError, match="nonempty text"):
        memory.method_rankings({**METHODS, "A 1": " "})
    with pytest.raises(ValueError, match="by must be"):
        memory.method_rankings(METHODS, by="map")
    entry = next(iter(loaded.metadata["passes"].values()))
    part = marl_bgs.load_results(
        saved.run_dir, phase="tournament", pass_id=entry["pass_id"]
    )
    monkeypatch.setattr(loaded._view, "status", "incomplete")
    for unfinished in (loaded, part):
        with pytest.raises(ValueError, match="whole, finished tournament"):
            unfinished.method_rankings(METHODS)
