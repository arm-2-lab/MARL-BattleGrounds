"""Check the llm_challenge experiment stage.

Contracts: the packaged settings name the pinned Qwen3.5-9B recipe, test maps
47-51, two games per map, full metrics, an 8-hour limit and no scenarios, with
the scenarios stage's 256 games, 128 side by side and seed 20261006 when
scenarios are asked for, and with +field=season_0 they play the nine field
members because Random is skipped; the stage plays map by map, every opponent
once per map, sums each pair's outcomes, points, kills, deaths, ticks and Team
A model costs into runs.json, skips pairs already in runs.json when run again,
starts no pair once the time limit is used up, and writes one results row per
opponent; with no maps it plays each listed scenario once through
evaluate_scenarios, saves it in scenarios/scenario_runs.json, skips saved
scenarios when run again, and writes the scenarios stage's results table and
costs.csv; it refuses an odd games_per_map and settings with neither maps nor
scenarios. Before loading any opponent or playing any game, it refuses to
continue when a saved folder's run_details.json is missing, unreadable or
records, in any pass, a Team A System whose parameters_digest differs from the
current System's, or when a saved list itself cannot be read, for field pairs
and scenarios alike, including a stale scenario folder in a command that also
plays the field. It also refuses, through the command and through play_field and
play_scenarios called directly, games saved with another game count, seed, tick
limit, metrics or side-by-side count, and an opponent name saved with another
method, while more maps, scenarios or opponents and a new time limit continue; a
scenario list from an older version, which names no settings, still rebuilds its
tables but takes no new scenario; and the real llm.make_system digest changes when
llm.TEXT_VERSION changes. Unit tests use fakes to isolate stage control flow,
and a tiny unmocked CPU smoke test runs play_scenarios and check_saved_system
through the real evaluator against a local stub HTTP server.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf

import marl_battlegrounds
from marl_battlegrounds import llm
from marl_battlegrounds.experiments import llm_challenge, scenarios
from marl_battlegrounds.llm import system as llm_system

DIGEST = ["digest-a"]


class FakeSystem:
    def __init__(self, digest: str) -> None:
        self.components: tuple[dict[str, str], ...] = ({"parameters_digest": digest},)


def record(run_dir: Path, system: FakeSystem) -> "FakeResult":
    run_dir.mkdir(parents=True, exist_ok=True)
    details: dict[str, Any] = {
        "passes": {
            '["evaluation","1"]': {"system_ids": {"team_a": "a", "team_b": "b"}}
        },
        "systems": {
            "a": {"components": list(system.components)},
            "b": {"components": []},
        },
    }
    (run_dir / "run_details.json").write_text(json.dumps(details), encoding="utf-8")
    return FakeResult(run_dir)


class FakeResult:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir

    def table(self, name: str) -> dict[str, Any]:
        assert name == "priority_metrics"
        return {
            "episode_length": np.array([100, 60]),
            "team_a_win": np.array([0, 0]),
            "team_a_draw": np.array([1, 0]),
            "team_a_loss": np.array([0, 1]),
            "team_a_score": np.array([3, 1]),
            "team_b_score": np.array([3, 20]),
            "team_a_kills": np.array([3, 1]),
            "team_b_kills": np.array([3, 20]),
            "team_a_deaths": np.array([3, 20]),
        }


@pytest.fixture
def played(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, str]]:
    calls: list[tuple[int, str]] = []

    def evaluate(system: FakeSystem, opponent: str, **options: object) -> FakeResult:
        assert (options["num_episodes"], options["spawn_mode"]) == (2, "paired")
        calls.append((cast(list[int], options["maps"])[0], opponent))
        return record(Path(cast(str, options["output_dir"])) / "run", system)

    costs = {"model_calls": 800, "input_tokens": 9, "output_tokens": 3}
    costs |= {"fallback_actions": 2, "reply_failures": 2}

    def make_system(*args: object, **kwargs: object) -> FakeSystem:
        return FakeSystem(DIGEST[0])

    def call_summary(result: FakeResult) -> dict[str, dict[str, dict[str, int]]]:
        return {"completed_games": {"team_a": costs}}

    def evaluate_scenarios(
        system: FakeSystem, *, scenario_ids: list[int], **options: object
    ) -> tuple[FakeResult]:
        assert (options["num_episodes"], options["seed"]) == (256, 20261006)
        calls.append((scenario_ids[0], "scenario"))
        folder = Path(cast(str, options["output_dir"])) / f"scenario-{scenario_ids[0]}"
        return (record(folder, system),)

    def count_outcomes(run_dir: object) -> dict[str, int]:
        return {"games": 256, "wins": 1, "draws": 0, "losses": 255}

    monkeypatch.setattr(marl_battlegrounds, "evaluate", evaluate)
    monkeypatch.setattr(marl_battlegrounds, "evaluate_scenarios", evaluate_scenarios)
    monkeypatch.setattr(scenarios, "count_outcomes", count_outcomes)
    monkeypatch.setattr(marl_battlegrounds, "load_method", str)
    monkeypatch.setattr(llm, "make_system", make_system)
    monkeypatch.setattr(llm, "call_summary", call_summary)
    DIGEST[0] = "digest-a"
    return calls


def settings(output_dir: Path, **changes: object) -> DictConfig:
    with initialize_config_module(
        config_module="marl_battlegrounds.experiments.configs", version_base="1.3"
    ):
        config = compose(config_name="llm_challenge", overrides=["output_dir=x"])
    values = cast(dict[str, Any], OmegaConf.to_container(config))
    values["output_dir"] = str(output_dir)
    values["systems"] = [
        {"name": "TDM-Alpha", "method": "tdm-alpha"},
        {"name": "Random", "method": "random"},
        {"name": "TDM-Beta", "method": "tdm-beta"},
    ]
    values.pop("hydra", None)
    return OmegaConf.create(values | {"maps": [47, 48]} | changes)


def test_settings_compose() -> None:
    with initialize_config_module(
        config_module="marl_battlegrounds.experiments.configs", version_base="1.3"
    ):
        config = compose(config_name="llm_challenge", overrides=["output_dir=x"])
        field = compose(
            config_name="llm_challenge",
            overrides=["+field=season_0", "output_dir=x"],
        )
    assert (config.model, config.model_revision) == (
        "qwen3.5-9b-fp8",
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    )
    assert [entry.method for entry in config.systems] == [
        "tdm-beta-v2",
        "tdm-gamma-v2",
        "tdm-alpha-v2",
    ]
    assert list(config.maps) == [47, 48, 49, 50, 51]
    assert (config.games_per_map, config.metrics, config.time_limit_hours) == (
        2,
        "full",
        8.0,
    )
    names = [entry.name for entry in field.systems if entry.name not in field.skip]
    assert len(names) == 9 and names[0] == "Recurrent IPPO"
    assert (list(config.scenario_ids), config.scenario_games) == ([], 256)
    assert (config.scenario_envs, config.scenario_seed) == (128, 20261006)


def test_stage_plays_map_by_map_and_resumes(
    played: list[tuple[int, str]], tmp_path: Path
) -> None:
    rows = llm_challenge.main(settings(tmp_path))["field"]  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert played == [
        (47, "tdm-alpha"),
        (47, "tdm-beta"),
        (48, "tdm-alpha"),
        (48, "tdm-beta"),
    ]
    pairs = json.loads((tmp_path / "runs.json").read_text(encoding="utf-8"))["pairs"]
    assert pairs[0]["run_dir"].endswith("map-47/tdm-alpha/run")
    assert {key: pairs[0][key] for key in ("wins", "draws", "losses", "ticks")} == {
        "wins": 0,
        "draws": 1,
        "losses": 1,
        "ticks": 160,
    }
    assert rows[0] | {"seconds_per_game": 0} == {
        "opponent": "TDM-Alpha",
        "games": 4,
        "wins": 0,
        "draws": 2,
        "losses": 2,
        "margin": -9.5,
        "kills": 2.0,
        "deaths": 11.5,
        "ticks": 80.0,
        "fallback_percent": 0.25,
        "seconds_per_game": 0,
    }
    assert "| TDM-Beta | 4 | 0 · 2 · 2 | -9.50 |" in (
        tmp_path / "results.md"
    ).read_text(encoding="utf-8")

    llm_challenge.main(settings(tmp_path))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert len(played) == 4


def test_time_limit_and_bad_settings(
    played: list[tuple[int, str]], tmp_path: Path
) -> None:
    assert llm_challenge.main(settings(tmp_path, time_limit_hours=0.0)) == {  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
        "field": [],
        "scenarios": [],
    }
    assert played == []
    with pytest.raises(ValueError, match="even"):
        llm_challenge.main(settings(tmp_path, games_per_map=3))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    with pytest.raises(ValueError, match="maps, scenario_ids or both"):
        llm_challenge.main(settings(tmp_path, maps=[]))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.


def test_stage_plays_scenarios_and_resumes(
    played: list[tuple[int, str]], tmp_path: Path
) -> None:
    config = settings(tmp_path, maps=[], scenario_ids=[1, 3])
    records = llm_challenge.main(config)["scenarios"]  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert played == [(1, "scenario"), (3, "scenario")]
    assert [record["scenario"] for record in records] == [1, 3]
    assert records[0]["run_dir"].endswith("scenarios/scenario-1")
    assert (records[0]["wins"], records[0]["fallback_actions"]) == (1, 2)
    folder = tmp_path / "scenarios"
    assert "| qwen3.5-9b-fp8 | 1 · 0 · 255 | 1 · 0 · 255 |" in (
        folder / "results.md"
    ).read_text(encoding="utf-8")
    assert (
        (folder / "costs.csv")
        .read_text(encoding="utf-8")
        .startswith(
            "scenario,games,model_calls,input_tokens,output_tokens,fallback_actions"
        )
    )
    assert not (tmp_path / "runs.json").exists()

    llm_challenge.main(config)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert len(played) == 2


def test_stage_refuses_games_made_by_a_different_system(
    played: list[tuple[int, str]], tmp_path: Path
) -> None:
    field, scenario = tmp_path / "field", tmp_path / "scenarios"
    llm_challenge.main(settings(field))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    llm_challenge.main(settings(scenario, maps=[], scenario_ids=[1]))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert len(played) == 5
    DIGEST[0] = "digest-b"
    with pytest.raises(ValueError, match="made by a different System"):
        llm_challenge.main(settings(field))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    with pytest.raises(ValueError, match="made by a different System"):
        llm_challenge.main(settings(scenario, maps=[], scenario_ids=[1, 3]))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    # One command with a field to play and a stale scenario folder fails first.
    with pytest.raises(ValueError, match="made by a different System"):
        llm_challenge.main(settings(scenario, scenario_ids=[1, 3]))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert len(played) == 5
    DIGEST[0] = "digest-a"
    record = field / "map-47" / "tdm-alpha" / "run" / "run_details.json"
    details = json.loads(record.read_text(encoding="utf-8"))
    second = dict(details["passes"]['["evaluation","1"]'])
    second["system_ids"] = {"team_a": "c", "team_b": "b"}
    details["passes"]['["evaluation","2"]'] = second
    details["systems"]["c"] = {"components": [{"parameters_digest": "digest-b"}]}
    record.write_text(json.dumps(details), encoding="utf-8")
    with pytest.raises(ValueError, match="made by a different System"):
        llm_challenge.main(settings(field))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    record.write_text(json.dumps({"passes": [], "systems": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="No readable record"):
        llm_challenge.main(settings(field))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    record.unlink()
    with pytest.raises(ValueError, match="No readable record"):
        llm_challenge.main(settings(field))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    (field / "runs.json").write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read the list"):
        llm_challenge.main(settings(field))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert len(played) == 5


@pytest.mark.parametrize(
    ("name", "value"),
    [("games_per_map", 4), ("seed", 7), ("max_steps", 50), ("metrics", "priority")],
)
def test_field_refuses_pairs_saved_with_another_setting(
    played: list[tuple[int, str]], tmp_path: Path, name: str, value: object
) -> None:
    llm_challenge.main(settings(tmp_path))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    before = (tmp_path / "runs.json").read_bytes()
    changed = settings(tmp_path, maps=[47, 48, 49], **{name: value})
    with pytest.raises(ValueError, match=f"other settings: {name} "):
        llm_challenge.main(changed)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    direct = cast(dict[str, Any], OmegaConf.to_container(changed))
    with pytest.raises(ValueError, match=f"other settings: {name} "):
        llm_challenge.play_field(
            cast(Any, FakeSystem("digest-a")), [("New", "new")], direct, tmp_path
        )
    assert len(played) == 4
    assert (tmp_path / "runs.json").read_bytes() == before


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("scenario_games", 2),
        ("scenario_seed", 7),
        ("scenario_envs", 2),
        ("metrics", "priority"),
    ],
)
def test_scenarios_refuse_games_saved_with_another_setting(
    played: list[tuple[int, str]], tmp_path: Path, name: str, value: object
) -> None:
    llm_challenge.main(settings(tmp_path, maps=[], scenario_ids=[1]))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    # The field is asked for too, so the refusal must come before its games.
    changed = settings(tmp_path, scenario_ids=[1, 3], **{name: value})
    with pytest.raises(ValueError, match=f"other settings: {name} "):
        llm_challenge.main(changed)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    direct = cast(dict[str, Any], OmegaConf.to_container(changed))
    with pytest.raises(ValueError, match=f"other settings: {name} "):
        llm_challenge.play_scenarios(
            cast(Any, FakeSystem("digest-a")), direct, tmp_path / "scenarios"
        )
    assert played == [(1, "scenario")]


def test_more_maps_opponents_and_scenarios_continue_with_a_new_time_limit(
    played: list[tuple[int, str]], tmp_path: Path
) -> None:
    first = settings(tmp_path, maps=[47], scenario_ids=[1])
    llm_challenge.main(first)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    more = settings(tmp_path, scenario_ids=[1, 3], time_limit_hours=1.0)
    more.systems.append({"name": "TDM-Gamma", "method": "tdm-gamma"})
    llm_challenge.main(more)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert sorted(played) == [
        (1, "scenario"),
        (3, "scenario"),
        (47, "tdm-alpha"),
        (47, "tdm-beta"),
        (47, "tdm-gamma"),
        (48, "tdm-alpha"),
        (48, "tdm-beta"),
        (48, "tdm-gamma"),
    ]


@pytest.mark.parametrize("older", [False, True])
def test_field_refuses_a_saved_opponent_name_with_another_method(
    played: list[tuple[int, str]], tmp_path: Path, older: bool
) -> None:
    llm_challenge.main(settings(tmp_path))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    if older:
        path = tmp_path / "runs.json"
        content = json.loads(path.read_text(encoding="utf-8"))
        for pair in content["pairs"]:
            del pair["method"]
        path.write_text(json.dumps(content), encoding="utf-8")
    changed = settings(tmp_path)
    changed.systems[2].method = "another"
    with pytest.raises(ValueError, match=r"TDM-Beta was tdm-beta .* is another now"):
        llm_challenge.main(changed)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    # A name with no saved game may still point anywhere.
    changed = settings(tmp_path, skip=[])
    changed.systems[1].method = "another"
    llm_challenge.main(changed)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert played[4:] == [(47, "another"), (48, "another")]


def test_older_scenario_list_rebuilds_tables_but_takes_no_new_scenario(
    played: list[tuple[int, str]], tmp_path: Path
) -> None:
    config = settings(tmp_path, maps=[], scenario_ids=[1, 3])
    llm_challenge.main(config)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    folder = tmp_path / "scenarios"
    path = folder / "scenario_runs.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({"scenarios": content["scenarios"]}), encoding="utf-8")
    table = (folder / "results.md").read_text(encoding="utf-8")
    (folder / "results.md").unlink()
    llm_challenge.main(config)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert (folder / "results.md").read_text(encoding="utf-8") == table
    with pytest.raises(ValueError, match="does not record the settings"):
        llm_challenge.main(settings(tmp_path, maps=[], scenario_ids=[1, 5]))  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert len(played) == 2


@pytest.mark.parametrize("key", ["pairs", "scenarios"])
@pytest.mark.parametrize("saved", [None, 3, "text"])
def test_unreadable_saved_settings_are_refused(
    played: list[tuple[int, str]], tmp_path: Path, key: str, saved: object
) -> None:
    config = settings(tmp_path, scenario_ids=[1])
    llm_challenge.main(config)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    name = "runs.json" if key == "pairs" else "scenarios/scenario_runs.json"
    path = tmp_path / name
    content = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(content | {"settings": saved}), encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read the list"):
        llm_challenge.main(config)  # pyright: ignore[reportCallIssue] - Hydra passes a given config straight through.
    assert len(played) == 5


def test_prompt_version_changes_the_digest_the_guard_compares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: object = (llm_system.make_system("model").components or ({},))[0].get(
        "parameters_digest"
    )
    monkeypatch.setattr(llm_system, "TEXT_VERSION", "actor-text-v1")
    second: object = (llm_system.make_system("model").components or ({},))[0].get(
        "parameters_digest"
    )
    assert isinstance(first, str) and first != second


def test_unmocked_scenario_smoke_runs_real_evaluator_and_guard(
    tmp_path: Path,
) -> None:
    chat_payload = json.dumps(
        {
            "choices": [{"message": {"content": '{"move": 0, "ability": 0}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
        }
    ).encode("utf-8")
    tokenize_payload = json.dumps({"count": 10, "max_model_len": 4096}).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            body = tokenize_payload if self.path.endswith("/tokenize") else chat_payload
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    with ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            system = llm.make_system(
                "stub-model",
                f"http://127.0.0.1:{server.server_port}/v1",
                failure_policy="fallback",
            )
            records = llm_challenge.play_scenarios(
                system,
                {
                    "model": "stub-model",
                    "scenario_ids": [5],
                    "scenario_games": 2,
                    "scenario_envs": 2,
                    "scenario_seed": 0,
                    "metrics": "priority",
                },
                tmp_path,
            )
        finally:
            server.shutdown()
            worker.join()

    assert len(records) == 1
    assert records[0]["games"] == 2
    llm_challenge.check_saved_system(system, records[0]["run_dir"])
