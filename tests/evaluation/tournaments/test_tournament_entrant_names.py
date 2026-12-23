"""Check that a field can name its entrants, so runs of one method meet each other.

Two entrants here load methods with one name and different numbers. Contracts: a plain
list of them is refused with the name and the way out; a mapping, a JSON object and live
methods play under the given names in every table; a stopped run resumes and two workers
give the one-process tables; the saved field plays again by its own file; a method that
loads with other numbers, a resume with other names, a blank name, a name given twice, a
saved entrant with two names and an input that is no list or mapping are refused; teams
of one shared policy and of five separate policies keep their policies under a given
name; a challenger may carry a field method's own name but not its given
one; opponent weights, replays, saved results and an old run use the given names; and a
list saves its entrants exactly as before, without a name.
"""

# pyright: reportPrivateUsage=false
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import pytest
from tests.evaluation.tournaments.test_tournament_workers import (
    StopError,
    passes,
    record,
    run_of,
    tables,
)
from tests.helpers.tournament_legacy_fixtures import create_legacy_tournament

from marl_battlegrounds import run_tournament
from marl_battlegrounds.evaluation import load_results, run_writer
from marl_battlegrounds.evaluation._tournaments.tournament import (
    _resume_legacy_tournament,
)
from marl_battlegrounds.evaluation.policy_execution import (
    Policy,
    System,
    independent_policies,
    policy,
    shared_policy,
)

NUMBERS = {"one": 1.0, "two": 2.0}
NAMED = {"run 1": f"{__name__}:one", "run 2": f"{__name__}:two", "bot": "random"}
SETTINGS: dict[str, Any] = {
    "maps": [12],
    "games_per_opponent": 2,
    "max_steps": 2,
    "num_envs": 2,
    "chunk_size": 2,
    "seed": 5,
}


def _act(variables: Any, *rest: Any) -> Any:  # noqa: ANN401
    return policy("random").apply((), *rest)


def _run(which: str) -> Policy:
    return Policy("a method at step 5", _act, {"x": jnp.asarray(NUMBERS[which])})


def one() -> Policy:
    return _run("one")


def two() -> Policy:
    return _run("two")


def shared() -> System:
    return shared_policy(one())


def separate() -> System:
    return independent_policies([one(), two(), one(), two(), one()])


def names(run: Path) -> set[str]:
    rows = tables(run)["match_results.csv"]
    return {row[side] for row in rows for side in ("team_a_policy", "team_b_policy")}


@pytest.fixture(scope="module")
def alone(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("names")
    result = run_tournament(NAMED, output_dir=folder, **SETTINGS)
    assert result.status == "complete"
    assert {row["policy"] for row in result.tournament_results} == set(NAMED)
    return run_of(folder)


def test_a_list_with_one_name_twice_says_how_to_name_them(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"'a method at step 5'.*\"run 1\""):
        run_tournament(list(NAMED.values()), output_dir=tmp_path, **SETTINGS)
    assert not list(tmp_path.iterdir())


def test_a_field_file_and_live_methods_play_the_same_games(
    tmp_path: Path, alone: Path
) -> None:
    assert names(alone) == set(NAMED)
    rules = {key: SETTINGS[key] for key in ("maps", "games_per_opponent", "seed")}
    field = tmp_path / "field.json"
    field.write_text(json.dumps({"entrants": NAMED, "max_steps": 2, **rules}))
    options: dict[str, Any] = {"num_envs": 2, "chunk_size": 2}
    run_tournament(config=field, output_dir=tmp_path / "file", **options)
    assert tables(run_of(tmp_path / "file")) == tables(alone)
    live = {"run 1": one(), "run 2": two(), "bot": policy("random")}
    run_tournament(live, output_dir=tmp_path / "live", **SETTINGS)
    assert tables(run_of(tmp_path / "live")) == tables(alone)
    saved = alone / "tournament_config.json"
    run_tournament(config=saved, output_dir=tmp_path / "saved", **options)
    assert names(run_of(tmp_path / "saved")) == set(NAMED)


@pytest.mark.parametrize("count", [1, 2])
def test_a_stopped_run_resumes_under_the_given_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alone: Path, count: int
) -> None:
    mark, done = run_writer.RunWriter.mark_pass_result, [0]

    def stopping(writer: Any, status: Any, **options: Any) -> None:  # noqa: ANN401
        mark(writer, status, **options)
        done[0] += status == "complete"
        if done[0] == 1:
            raise StopError

    with monkeypatch.context() as patch:
        patch.setattr(run_writer.RunWriter, "mark_pass_result", stopping)
        with pytest.raises(StopError):
            run_tournament(NAMED, output_dir=tmp_path, **SETTINGS)
    run = run_of(tmp_path)
    with pytest.raises(ValueError, match="names differ"):
        run_tournament(
            {**dict(list(NAMED.items())[1:]), "other": NAMED["run 1"]},
            resume_from=run,
        )
    with monkeypatch.context() as patch:
        patch.setitem(NUMBERS, "two", 3.0)
        with pytest.raises(ValueError, match="differs from"):
            run_tournament(resume_from=run, num_envs=2, chunk_size=2)
    run_tournament(resume_from=run, max_workers=count, num_envs=2, chunk_size=2)
    assert tables(run) == tables(alone)
    assert passes(run) == passes(alone)
    assert record(run)["run_id"] != record(alone)["run_id"]


def test_two_workers_play_a_named_field(tmp_path: Path, alone: Path) -> None:
    run_tournament(NAMED, max_workers=2, output_dir=tmp_path, **SETTINGS)
    assert tables(run_of(tmp_path)) == tables(alone)


@pytest.mark.parametrize(
    "text", ['{"entrants": {" ": "random", "b": "random"}}', '{"entrants": {"b": 3}}']
)
def test_unclear_names_are_refused_before_any_file(tmp_path: Path, text: str) -> None:
    field = tmp_path / "field.json"
    field.write_text(text)
    with pytest.raises(ValueError, match="name"):
        run_tournament(config=field, output_dir=tmp_path / "out")
    field.write_text('{"entrants": {"b": "random", "b": "tdm-delta"}}')
    with pytest.raises(ValueError, match="repeats field"):
        run_tournament(config=field, output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_list_saves_its_entrants_without_a_name(tmp_path: Path, alone: Path) -> None:
    entrants = ["random", "tdm-delta"]
    run_tournament(entrants, output_dir=tmp_path, **SETTINGS)
    saved = json.loads((run_of(tmp_path) / "tournament_config.json").read_text())
    for row in saved["participants"]:
        assert set(row["controller"]) == {"content", "kind", "reference"}
        assert row["name"] in entrants
    named = json.loads((alone / "tournament_config.json").read_text())
    assert {row["controller"]["name"] for row in named["participants"]} == set(NAMED)


@pytest.mark.parametrize("count", [1, 2])
def test_teams_made_of_policies_keep_them_under_a_given_name(
    tmp_path: Path, count: int
) -> None:
    field = {"s": f"{__name__}:shared", "t": f"{__name__}:shared"}
    field["five"] = f"{__name__}:separate"
    run_tournament(field, max_workers=count, output_dir=tmp_path / "a", **SETTINGS)
    run = run_of(tmp_path / "a")
    assert names(run) == set(field)
    live = {"s": shared(), "t": shared(), "five": separate()}
    own = [method.name for method in live.values()]
    run_tournament(live, output_dir=tmp_path / "b", **SETTINGS)
    assert tables(run_of(tmp_path / "b")) == tables(run)
    assert [method.name for method in live.values()] == own


def test_a_challenger_may_share_a_methods_own_name_only(tmp_path: Path) -> None:
    field = {"run 1": f"{__name__}:one", "bot": "random"}
    run_tournament(field, challenger=two(), output_dir=tmp_path / "a", **SETTINGS)
    assert names(run_of(tmp_path / "a")) == {*field, "a method at step 5"}
    with pytest.raises(ValueError, match="name"):
        run_tournament(
            {"a method at step 5": f"{__name__}:one", "bot": "random"},
            challenger=two(),
            output_dir=tmp_path / "b",
            **SETTINGS,
        )


def test_weights_replays_and_saved_results_use_the_given_names(tmp_path: Path) -> None:
    result = run_tournament(
        NAMED,
        opponent_weights={"run 1": 2.0, "run 2": 1.0, "bot": 1.0},
        metrics="full",
        save_replays=1,
        output_dir=tmp_path,
        **SETTINGS,
    )
    run = run_of(tmp_path)
    saved = load_results(run)
    assert {row["policy"] for row in result.tournament_results} == set(NAMED)
    matches: Any = saved.table("matches")
    played = {*matches["team_a_policy"], *matches["team_b_policy"]}
    assert played == set(NAMED)
    replays = [path.read_text() for path in (run / "replays").glob("*.json")]
    assert replays
    assert all("run 1" in text or "run 2" in text for text in replays)


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ({}, ValueError),
        ({"a": "random"}, ValueError),
        ({1: "random", 2: "random"}, ValueError),
        ({"a": 123, "b": "random"}, TypeError),
        ("random", TypeError),
        ({"random", "tdm-delta"}, TypeError),
    ],
)
def test_other_inputs_are_refused_before_any_file(
    tmp_path: Path,
    alone: Path,
    field: Any,  # noqa: ANN401
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        run_tournament(field, output_dir=tmp_path / "out", **SETTINGS)
    assert not (tmp_path / "out").exists()
    before = (alone / "run_details.json").read_bytes()
    with pytest.raises(error):
        run_tournament(field, resume_from=alone)
    assert (alone / "run_details.json").read_bytes() == before


def test_one_method_may_enter_twice_and_a_saved_entrant_has_one_name(
    tmp_path: Path, alone: Path
) -> None:
    run_tournament({"a": "random", "b": "random"}, output_dir=tmp_path, **SETTINGS)
    assert names(run_of(tmp_path)) == {"a", "b"}
    saved = json.loads((alone / "tournament_config.json").read_text())
    saved["participants"][0]["controller"]["name"] = "another"
    with pytest.raises(ValueError, match="another name"):
        run_tournament(config=saved, output_dir=tmp_path / "out")


def test_an_old_run_resumes_with_named_methods(tmp_path: Path) -> None:
    methods = {"old-a": policy("random"), "old-b": policy("random")}
    old = tuple(replace(method, name=name) for name, method in methods.items())
    run = create_legacy_tournament(
        tmp_path, old, maps=(12,), episodes_per_pair=2, completed_passes=0
    )
    result = _resume_legacy_tournament(methods, resume_from=run)
    assert {row["policy"] for row in result.tournament_results} == set(methods)
