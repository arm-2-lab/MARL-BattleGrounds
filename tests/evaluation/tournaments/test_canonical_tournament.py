"""Check configured orchestration, immutable reuse and active model execution.

Artificial complete records test the public reuse/save/resume route without games.
Small one-tick CPU games check the fresh path through the real evaluator, writer
and physical evidence checks. Fixture release pins are isolated test data, not an
official release or evidence of scientific qualification. Saved release and
budget copies must agree before resume or read-only result construction.

A current bundle pins the current scalar schema, run schema 2 and replay schema
4 and holds configurations at Red Zone depth 5.0. A bundle saved before the Red
Zone rule pins (14, 2, 3) and holds 12-key depth-0.0 configurations under their
original IDs: it loads and reuses every game while running none, and any request
that needs a new game fails with the reuse-only message before writing anything.
Default and custom LLM formats also run through local canonical snapshots with
matching identity, call records, saved-action playback and completed resume.
A challenger that plays games beside reused field games keeps complete spawn
pairs in point_margin_summary and system_metrics, with its own rows, also when
the reused source is itself a canonical run whose pass IDs repeat the new run's.
"""

import copy
import hashlib
import json
import os
import re

# pyright: reportPrivateUsage=false
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.helpers.canonical_fixtures import config_descriptor
from tests.helpers.canonical_record_fixtures import build_record_bundle

import marl_battlegrounds as marl_bgs
from marl_battlegrounds.evaluation import tournament_config as configs
from marl_battlegrounds.evaluation._tournaments import canonical, workers


def _pin(monkeypatch: pytest.MonkeyPatch, value: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(value)
    value["release"] = config_descriptor(entrants=12, official=True)["release"]
    from marl_battlegrounds.tasks import list_tdm_maps

    maps = {row.map_id: row for row in list_tdm_maps()}
    for source in value["conditions"]["map_sources"]:
        source["registered_map"] = maps[source["map_id"]].model_dump(mode="json")
        source["split"] = maps[source["map_id"]].split
    for index, participant in enumerate(value["participants"]):
        participant["elo"] = 1212.0 - index
        participant["result_ref"] = {
            "source_id": value["record_sources"][0]["source_id"],
            "table": "tournament_results",
            "policy": participant["name"],
        }
    value["snapshot_id"] = configs.snapshot_identity(value)
    monkeypatch.setattr(
        configs,
        "_installed_catalog",
        lambda: {
            "default": value["snapshot_id"],
            "snapshots": {
                value["snapshot_id"]: {"config": value, "release": value["release"]}
            },
        },
    )
    return value


def _unexpected(*args: object, **kwargs: object) -> None:
    raise AssertionError("This complete reuse path must not load or execute a model")


def test_twelve_only_reuse_saves_and_resumes_without_models_or_refitting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = build_record_bundle(tmp_path / "inputs")
    selected = _pin(monkeypatch, bundle["config"])
    monkeypatch.setattr(canonical, "_active_pair", _unexpected)
    result = marl_bgs.run_canonical_tournament(
        config=selected, output_dir=tmp_path / "out"
    )
    assert result.status == "complete"
    assert result.protocol_compliant
    assert result.metadata["official_snapshot_verified"]
    assert result.planned_games == result.reused_games == 660
    assert result.executed_games == result.metadata["executed_this_call"] == 0
    assert len(result.table("tournament_rankings")["rank"]) == 12
    from marl_battlegrounds.evaluation import tournament_statistics

    monkeypatch.setattr(tournament_statistics, "summarize_tournament", _unexpected)
    monkeypatch.setattr(configs, "_installed_catalog", _unexpected)
    resumed = marl_bgs.run_canonical_tournament(resume_from=result.run_dir)
    assert result.run_dir is not None
    loaded = marl_bgs.load_results(result.run_dir)
    assert resumed.protocol_compliant is True
    assert resumed.metadata["protocol_compliant"] is True
    assert loaded.metadata["official_snapshot_verified"] is True
    assert loaded.metadata["protocol_compliant"] is True
    assert (
        loaded.metadata["qualification_reason"]
        == resumed.metadata["qualification_reason"]
    )
    assert resumed.matches == result.matches
    assert resumed.tournament_results == result.tournament_results
    assert resumed.metadata["executed_this_call"] == 0


def test_custom_config_owns_population_and_scientific_defaults(tmp_path: Path) -> None:
    bundle = build_record_bundle(tmp_path / "inputs", entrants=3, maps=1)
    result = marl_bgs.run_tournament(config=bundle["config"], metrics="none")
    assert len(result.matches) == 6
    assert result.metadata["metrics"] == "none"
    assert result.headline_metrics == ()
    assert result.table("priority_metrics") == {}
    with pytest.raises(ValueError, match="competing populations"):
        marl_bgs.run_tournament(["random", "tdm-alpha"], config=bundle["config"])
    with pytest.raises(ValueError, match="omit max_steps"):
        marl_bgs.run_tournament(config=bundle["config"], max_steps=16)


def test_default_missing_bundle_fails_before_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        configs,
        "_installed_catalog",
        lambda: dict[str, Any](default=None, snapshots={}),
    )
    with pytest.raises(ValueError, match="official"):
        marl_bgs.run_canonical_tournament(output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("saved", [False, True])
def test_fresh_execution_preserves_original_identity_and_active_pair(
    tmp_path: Path,
    saved: bool,
) -> None:
    bundle = build_record_bundle(tmp_path / "inputs", entrants=2, maps=1, max_steps=1)
    result = canonical._run_resolved_tournament(
        bundle["config"],
        rerun_existing=True,
        num_envs=2,
        chunk_size=1,
        output_dir=tmp_path / "out" if saved else None,
    )
    assert result.status == "complete"
    assert result.executed_games == result.metadata["executed_this_call"] == 2
    assert result.reused_games == 0
    assert {row["episode_id"] for row in result.matches} == {
        game["execution"]["episode_id"] for game in bundle["games"]
    }
    assert all(row["episode_length"] == 1 for row in result.matches)
    assert {row["seed_id"] for row in result.matches} == {
        game["execution"]["seed_id"] for game in bundle["games"]
    }
    assert len(result.metadata["physical_evidence"]["games"]) == 2


def test_bare_policy_challenger_uses_shared_authority_and_fixed_team_a(
    tmp_path: Path,
) -> None:
    from tests.helpers.canonical_record_fixtures import fixture_policy

    bundle = build_record_bundle(tmp_path / "inputs", entrants=2, maps=1, max_steps=1)
    result = canonical._run_resolved_tournament(
        bundle["config"],
        system=fixture_policy(7),
        num_envs=2,
        chunk_size=1,
    )
    assert len(result.matches) == 6
    assert result.reused_games == 2
    assert result.executed_games == 4
    new = [
        game
        for game in result.metadata["canonical_plan"]["games"]
        if game["origin"] is None
    ]
    assert all(game["team_a"] == result.challenger_id for game in new)
    assert all(
        game["execution"]["action_stream_version"] == "evaluation-systems-v1"
        for game in new
    )
    assert (
        result.metadata["participant_registrations"][result.challenger_id]["kind"]
        == "policy"
    )
    # Played challenger games and reused field games keep complete pairs in
    # both summaries, and the challenger has its own rows.
    head = result.head_to_head()
    assert result.challenger_id in head["system_id"].tolist()
    tables = (
        result.point_margin_summary(),
        result.system_metrics("priority_metrics", columns=["score_difference"]),
        result.system_metrics(
            "priority_metrics", by="opponent", columns=["score_difference"]
        ),
    )
    for table in tables:
        np.testing.assert_array_equal(
            np.asarray(table["completed_pairs"], dtype=np.int64) * 2,
            table["scheduled_games"],
        )
        assert not any(
            "incomplete or inconsistent" in str(reason)
            for reason in table["unavailable_reason"]
        )
        assert result.challenger_id in table["system_id"].tolist()
    assert sorted(tables[1]["scheduled_games"].tolist()) == [4, 4, 4]


def test_reused_physical_failure_prevents_models_and_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.canonical_record_fixtures import fixture_policy

    from marl_battlegrounds.evaluation._tournaments import tournament_evidence

    bundle = build_record_bundle(tmp_path / "inputs", entrants=2, maps=1, max_steps=1)

    def fail(*_: object, **__: object) -> None:
        raise ValueError("Declared physical evidence is wrong")

    monkeypatch.setattr(tournament_evidence, "prepare_reuse_evidence", fail)
    monkeypatch.setattr(canonical, "_active_pair", _unexpected)
    with pytest.raises(ValueError, match="physical evidence"):
        canonical._run_resolved_tournament(
            bundle["config"],
            system=fixture_policy(7),
            output_dir=tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()


def test_saved_games_finish_summary_without_reexecuting_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from marl_battlegrounds.evaluation import tournament_statistics

    bundle = build_record_bundle(tmp_path / "inputs", entrants=2, maps=1, max_steps=1)
    original = tournament_statistics.summarize_tournament

    def fail(*_: object, **__: object) -> None:
        raise RuntimeError("Injected summary failure")

    monkeypatch.setattr(tournament_statistics, "summarize_tournament", fail)
    with pytest.raises(RuntimeError, match="summary failure"):
        canonical._run_resolved_tournament(
            bundle["config"],
            rerun_existing=True,
            num_envs=2,
            chunk_size=1,
            output_dir=tmp_path / "out",
        )
    run_dir = next((tmp_path / "out").iterdir())
    before = {
        p.relative_to(run_dir): p.read_bytes()
        for p in run_dir.rglob("*")
        if p.is_file()
    }
    with pytest.raises(ValueError, match="metrics"):
        canonical._run_resolved_tournament(
            bundle["config"],
            rerun_existing=True,
            metrics="none",
            resume_from=run_dir,
        )
    assert before == {
        p.relative_to(run_dir): p.read_bytes()
        for p in run_dir.rglob("*")
        if p.is_file()
    }
    monkeypatch.setattr(tournament_statistics, "summarize_tournament", original)
    monkeypatch.setattr(canonical, "_active_pair", _unexpected)
    result = canonical._run_resolved_tournament(
        bundle["config"],
        rerun_existing=True,
        resume_from=run_dir,
    )
    assert result.status == "complete"
    assert result.metadata["executed_this_call"] == 0
    assert len(result.matches) == 2


def test_relocated_hints_resume_without_rewriting_immutable_plan(
    tmp_path: Path,
) -> None:
    bundle = build_record_bundle(tmp_path / "inputs", entrants=2, maps=1)
    result = marl_bgs.run_tournament(
        config=bundle["config"], output_dir=tmp_path / "out"
    )
    assert result.run_dir is not None
    plan_path = result.run_dir / "tournament_config.json"
    before = plan_path.read_bytes()
    relocated = tmp_path / "relocated"
    (tmp_path / "inputs").rename(relocated)
    moved = copy.deepcopy(bundle["config"])
    moved["source_location"] = str(relocated)
    for asset in moved["assets"].values():
        asset["path"] = str(relocated / Path(asset["path"]).name)
    resumed = marl_bgs.run_tournament(config=moved, resume_from=result.run_dir)
    assert resumed.status == "complete"
    assert resumed.matches == result.matches
    assert resumed.metadata["executed_this_call"] == 0
    assert plan_path.read_bytes() == before
    assert (
        len(marl_bgs.load_results(result.run_dir).table("matches")["episode_id"]) == 2
    )
    assert marl_bgs.run_tournament(resume_from=result.run_dir).status == "complete"


def test_reused_and_new_replays_keep_original_capture_ids_under_none(
    tmp_path: Path,
) -> None:
    from hashlib import sha256

    from tests.helpers.canonical_record_fixtures import fixture_policy

    from marl_battlegrounds.evaluation.admission import _source_from_run

    bundle = build_record_bundle(tmp_path / "inputs", entrants=2, maps=1, max_steps=1)
    original = canonical._run_resolved_tournament(
        bundle["config"],
        rerun_existing=True,
        metrics="none",
        full_metrics_episodes=(1,),
        replay_episodes=(1,),
        output_dir=tmp_path / "original",
        num_envs=2,
        chunk_size=1,
    )
    assert original.run_dir is not None and original._record_access is not None
    config = copy.deepcopy(bundle["config"])
    source = _source_from_run(tmp_path / "frozen", original.run_dir, config["assets"])
    config["record_sources"].append(source)
    games = copy.deepcopy(original.metadata["canonical_plan"]["games"])
    for game in games:
        game["origin"] = {
            "source_id": source["source_id"],
            **original._record_access.origin(game),
        }
    data = b"".join(configs.canonical_json(game) + b"\n" for game in games)
    path = tmp_path / "new-games.jsonl"
    path.write_bytes(data)
    config["assets"]["games.jsonl"].update(
        path=str(path), sha256=sha256(data).hexdigest(), size_bytes=len(data)
    )
    config["snapshot_id"] = configs.snapshot_identity(config)
    config = configs.load_tournament_config(config, official=False)
    # A pool challenger has members, recorded in each of its own games.
    challenger = marl_bgs.pool({fixture_policy(7): 1, fixture_policy(8): 1})
    result = canonical._run_resolved_tournament(
        config,
        system=challenger,
        metrics="none",
        full_metrics_episodes=(1, 3),
        replay_episodes=(1, 3),
        output_dir=tmp_path / "challenger",
        num_envs=2,
        chunk_size=1,
    )
    assert result.reused_games == 2 and result.executed_games == 4
    assert len(result.replay_paths) == 2
    assert len(result.table("full_metrics")["episode_id"]) == 2
    assert result.headline_metrics == ()
    # The reused replay game's slot rows come from the source's copied table,
    # named from the source run's own System records.
    assignments = result.table("policy_assignments")
    reused = assignments["run_id"] == original.metadata["run_id"]
    assert set(assignments["episode_id"][reused].tolist()) == {
        games[0]["origin"]["episode_id"]
    }
    assert all(name for name in assignments["system_name"][reused])
    assert "policy_assignments" in source["tables"]
    coverage = result.metadata["tables"]["policy_assignments"]["member_coverage"]
    assert [value["recorded"] for value in coverage.values()] == [4]
    assert [value["not_recorded"] for value in coverage.values()] == [0]
    own = assignments["system_name"] == challenger.name
    assert set(assignments["member"][own].tolist()) <= {"fixture-07", "fixture-08"}
    games = result.system_metrics(
        "full_metrics", by="game", systems=[challenger.name], columns=["team_a_kills"]
    )
    assert len(games["member"]) == 1 and games["member"][0] is not None
    # The source's canonical-job pass IDs repeat the challenger run's own.
    margins = result.point_margin_summary()
    np.testing.assert_array_equal(
        np.asarray(margins["completed_pairs"], dtype=np.int64) * 2,
        margins["scheduled_games"],
    )
    assert not any(
        "incomplete or inconsistent" in str(reason)
        for reason in margins["unavailable_reason"]
    )
    assert result.replay_paths[0] == original.replay_paths[0]
    assert result.replay_paths[1].parent != original.replay_paths[0].parent
    assert result.run_dir is not None
    for missing in (result.run_dir / "full_metrics.csv", result.replay_paths[1]):
        content = missing.read_bytes()
        missing.unlink()
        before = {
            str(path.relative_to(result.run_dir)): sha256(path.read_bytes()).hexdigest()
            for path in result.run_dir.rglob("*")
            if path.is_file()
        }
        try:
            with pytest.raises((ValueError, OSError)):
                canonical._run_resolved_tournament(
                    config,
                    system=challenger,
                    metrics="none",
                    full_metrics_episodes=(1, 3),
                    replay_episodes=(1, 3),
                    resume_from=result.run_dir,
                    num_envs=2,
                    chunk_size=1,
                )
            after = {
                str(path.relative_to(result.run_dir)): sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in result.run_dir.rglob("*")
                if path.is_file()
            }
            assert after == before
        finally:
            missing.write_bytes(content)


def test_pinned_official_roster_requires_canonical_order_before_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = build_record_bundle(tmp_path / "inputs")
    changed = copy.deepcopy(bundle["config"])
    for roster in changed["conditions"]["rosters"].values():
        roster[0], roster[1] = roster[1], roster[0]
    selected = _pin(monkeypatch, changed)
    monkeypatch.setattr(canonical, "_active_pair", _unexpected)
    with pytest.raises(ValueError, match="canonical ordered"):
        marl_bgs.run_canonical_tournament(config=selected, output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_custom_release_text_cannot_claim_official_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build_record_bundle(tmp_path / "inputs")
    selected = _pin(monkeypatch, bundle["config"])
    selected["release"]["approval_id"] = "self-declared-custom-approval"
    selected["snapshot_id"] = configs.snapshot_identity(selected)
    monkeypatch.setattr(canonical, "_active_pair", _unexpected)
    result = marl_bgs.run_tournament(config=selected, output_dir=tmp_path / "out")
    from marl_battlegrounds.evaluation.results import CanonicalTournamentResult

    assert isinstance(result, CanonicalTournamentResult)
    assert not result.protocol_compliant
    assert result.metadata["official_snapshot_verified"] is False
    assert result.metadata["budget"]["protocol_compliant"] is False
    assert result.metadata["canonical_plan"]["budget"]["protocol_compliant"] is False
    resumed = marl_bgs.run_tournament(resume_from=result.run_dir)
    assert isinstance(resumed, CanonicalTournamentResult)
    assert not resumed.protocol_compliant
    with pytest.raises(ValueError, match="custom"):
        marl_bgs.run_canonical_tournament(resume_from=result.run_dir)


_PRE_RED_ZONE_MESSAGE = (
    "Snapshot configurations were saved before the Red Zone rule; recorded "
    "games can be reused, but new games need a snapshot prepared with "
    "current configurations."
)


def _source_contents(bundle: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    return [
        (
            json.loads(bundle["paths"][source["source_config_asset"]].read_bytes()),
            source["source_config_id"],
        )
        for source in bundle["config"]["conditions"]["map_sources"]
    ]


def test_current_bundle_pins_current_records_and_the_default_red_zone(
    tmp_path: Path,
) -> None:
    from marl_battlegrounds.evaluation.evaluation_conditions import (
        restore_recorded_config,
    )
    from marl_battlegrounds.evaluation.metric_catalog import METRIC_SCHEMA_VERSION

    bundle = build_record_bundle(tmp_path / "inputs", entrants=2, maps=1)
    pins = bundle["config"]["compatibility"]
    assert (pins["scalar_schema"], pins["run_schema"], pins["replay_schema"]) == (
        METRIC_SCHEMA_VERSION,
        2,
        4,
    )
    for content, identifier in _source_contents(bundle):
        assert len(content) == 13
        assert content["team_deathmatch_red_zone_depth"] == 5.0
        config, historical = restore_recorded_config(content, identifier)
        assert not historical
        assert config.team_deathmatch_red_zone_depth == 5.0


def test_pre_red_zone_bundle_reuses_every_game_and_refuses_new_games(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.canonical_record_fixtures import fixture_policy

    from marl_battlegrounds.evaluation.evaluation_conditions import (
        restore_recorded_config,
    )

    bundle = build_record_bundle(
        tmp_path / "inputs", entrants=2, maps=1, max_steps=1, historical=True
    )
    config = bundle["config"]
    pins = config["compatibility"]
    assert (pins["scalar_schema"], pins["run_schema"], pins["replay_schema"]) == (
        14,
        2,
        3,
    )
    for content, identifier in _source_contents(bundle):
        assert len(content) == 12
        assert "team_deathmatch_red_zone_depth" not in content
        restored, historical = restore_recorded_config(content, identifier)
        assert historical
        assert restored.team_deathmatch_red_zone_depth == 0.0
    assert configs.load_tournament_config(config, official=False) == config
    inputs = {
        path: path.read_bytes()
        for path in (tmp_path / "inputs").rglob("*")
        if path.is_file()
    }
    monkeypatch.setattr(canonical, "_active_pair", _unexpected)
    reused = marl_bgs.run_tournament(config=config, output_dir=tmp_path / "out")
    from marl_battlegrounds.evaluation.results import CanonicalTournamentResult

    assert isinstance(reused, CanonicalTournamentResult)
    assert reused.status == "complete"
    assert reused.planned_games == reused.reused_games == 2
    assert reused.executed_games == reused.metadata["executed_this_call"] == 0
    # A challenger adds games and a rerun replays recorded ones: both need new games.
    message = f"^{re.escape(_PRE_RED_ZONE_MESSAGE)}$"
    with pytest.raises(ValueError, match=message):
        canonical._run_resolved_tournament(
            config,
            system=fixture_policy(7),
            output_dir=tmp_path / "challenger",
            num_envs=2,
            chunk_size=1,
        )
    with pytest.raises(ValueError, match=message):
        canonical._run_resolved_tournament(
            config,
            rerun_existing=True,
            output_dir=tmp_path / "rerun",
            num_envs=2,
            chunk_size=1,
        )
    assert not (tmp_path / "challenger").exists()
    assert not (tmp_path / "rerun").exists()
    assert {
        path: path.read_bytes()
        for path in (tmp_path / "inputs").rglob("*")
        if path.is_file()
    } == inputs


@pytest.mark.parametrize("custom", [False, True])
def test_local_canonical_llm_uses_pinned_records_and_resumes_without_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    custom: bool,
) -> None:
    from examples.play.llm import parse_words, prompt_for_words
    from tests.helpers.llm_fixtures import FakeModel, server

    from marl_battlegrounds import llm

    bundle = build_record_bundle(tmp_path / "inputs", max_steps=1)
    selected = _pin(monkeypatch, bundle["config"])
    closed: list[llm.Client] = []
    close_original = llm.Client.close

    def close(client: llm.Client, *, grace: float = 2.0) -> None:
        close_original(client, grace=grace)
        closed.append(client)

    monkeypatch.setattr(llm.Client, "close", close)
    model = FakeModel(
        "stay no_combat" if custom else '{"move":"stay","combat":"no_combat"}'
    )
    with server(model.serve) as url:
        method = llm.make_system(
            "fake",
            url,
            model_revision="test-revision",
            prompt_builder=prompt_for_words if custom else None,
            reply_parser=parse_words if custom else None,
            custom_version="canonical-test-v1" if custom else None,
        )
        result = marl_bgs.run_canonical_tournament(
            method,
            config=selected,
            num_envs=2,
            chunk_size=1,
            output_dir=tmp_path / "out",
        )
        assert result.status == "complete"
        assert result.reused_games == 660
        assert result.executed_games == 120
        assert len(model.generations()) == 600
        assert len(closed) == 1
        assert result.run_dir is not None
        calls = list(llm.read_calls(result.run_dir))
        assert len(calls) == 600
        assert {row["team"] for row in calls} == {0}
        assert all(row["outcome"] == "played" for row in calls)
        new = [
            game
            for game in result.metadata["canonical_plan"]["games"]
            if game["origin"] is None
        ]
        assert all(game["team_a"] == result.challenger_id for game in new)
        assert {game["spawn_locations"] for game in new} == {0, 1}
        summary = llm.call_summary(result)
        assert summary["completed_games"]["team_a"]["model_calls"] == 600
        assert (
            sum(
                value["completed_games"]["model_calls"]
                for value in summary["by_system"].values()
            )
            == 600
        )
        before = {
            path: path.read_bytes()
            for path in (result.run_dir / "model_calls").rglob("*")
            if path.is_file()
        }
        monkeypatch.setattr(canonical, "_active_pair", _unexpected)
        resumed = marl_bgs.run_canonical_tournament(method, resume_from=result.run_dir)
        assert resumed.matches == result.matches
        assert resumed.metadata["executed_this_call"] == 0
        assert len(model.generations()) == 600
        assert len(closed) == 1
        assert llm.call_summary(resumed) == summary
        assert llm.call_summary(marl_bgs.load_results(result.run_dir)) == summary
        assert resumed.paths is not None and resumed.paths["model_calls"].is_dir()
        assert before == {path: path.read_bytes() for path in before}
        changed = llm.make_system("fake", url, model_revision="changed")
        with pytest.raises(ValueError):
            marl_bgs.run_canonical_tournament(changed, resume_from=result.run_dir)
        assert len(model.generations()) == 600


@pytest.mark.parametrize("reader", ["resume", "load"])
@pytest.mark.parametrize("change", ["flag", "budget", "release"])
def test_conflicting_saved_qualification_fails_without_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str, change: str
) -> None:
    bundle = build_record_bundle(tmp_path / "inputs")
    selected = _pin(monkeypatch, bundle["config"])
    monkeypatch.setattr(canonical, "_active_pair", _unexpected)
    result = marl_bgs.run_canonical_tournament(
        config=selected, output_dir=tmp_path / "out"
    )
    assert result.run_dir is not None
    path = result.run_dir / "run_details.json"
    manifest = json.loads(path.read_bytes())
    details = manifest["passes"]['["tournament","schedule"]']["details"]
    if change == "flag":
        details["official_snapshot_verified"] = False
    elif change == "budget":
        manifest["tournament_reuse"]["budget"]["protocol_compliant"] = False
    else:
        for record in (manifest["details"], details):
            record["canonical_config"]["release"]["approval_id"] = "edited-approval"
            record["canonical_config"]["snapshot_id"] = configs.snapshot_identity(
                record["canonical_config"]
            )
    path.write_text(json.dumps(manifest))
    before = {p: p.read_bytes() for p in result.run_dir.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="qualification"):
        if reader == "resume":
            marl_bgs.run_canonical_tournament(resume_from=result.run_dir)
        else:
            marl_bgs.load_results(result.run_dir)
    assert before == {
        p: p.read_bytes() for p in result.run_dir.rglob("*") if p.is_file()
    }


def test_saved_official_budget_override_keeps_verification_and_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build_record_bundle(tmp_path / "inputs", pairs_per_map=2)
    selected = _pin(monkeypatch, bundle["config"])
    monkeypatch.setattr(canonical, "_active_pair", _unexpected)
    result = marl_bgs.run_canonical_tournament(
        config=selected, games_per_opponent=10, output_dir=tmp_path / "out"
    )
    assert result.run_dir is not None
    monkeypatch.setattr(configs, "_installed_catalog", _unexpected)
    resumed = marl_bgs.run_canonical_tournament(resume_from=result.run_dir)
    assert result.protocol_compliant is resumed.protocol_compliant is False
    for value in (result, resumed, marl_bgs.load_results(result.run_dir)):
        assert value.metadata["official_snapshot_verified"] is True
        assert value.metadata["protocol_compliant"] is False
        assert value.metadata["qualification_reason"] == (
            "Released snapshot verified; game budget changed"
        )


@pytest.mark.parametrize(
    "location",
    ("pass", "inputs", "summary", "missing", "wrong_identity", "conflict", "invalid"),
)
def test_reuse_reads_sampling_only_from_verified_original_method_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    from marl_battlegrounds.evaluation.tournament_config import canonical_json
    from marl_battlegrounds.evaluation.tournament_reuse import record_source_identity

    bundle = build_record_bundle(tmp_path / "inputs", entrants=2, maps=1)
    config, manifest = bundle["config"], bundle["manifest"]
    names = {value["name"]: key for key, value in manifest["systems"].items()}
    fact = {"determinism": "deterministic", "basis": "Recorded fixture declaration"}
    if location not in {"pass", "conflict", "invalid"}:
        # The fixture records each pass's own sampling facts; remove them so
        # the other recorded locations are the only source here.
        for entry in manifest["passes"].values():
            entry["details"].pop("method_sampling", None)
    if location in {"pass", "conflict", "invalid"}:
        for entry in manifest["passes"].values():
            entry["details"]["method_sampling"] = {
                team: "invalid" if location == "invalid" else fact
                for team in ("team_a", "team_b")
            }
    if location in {"inputs", "wrong_identity", "conflict"}:
        manifest["details"] = {
            "input_metadata": {
                "participants": {
                    name: "wrong" if location == "wrong_identity" else value
                    for name, value in names.items()
                },
                "method_sampling": {
                    name: {**fact, "determinism": "stochastic"}
                    if location == "conflict"
                    else fact
                    for name in names
                },
            }
        }
    if location == "summary":
        manifest["tournament_summary"] = {
            "metadata": {"method_sampling": {name: fact for name in names}},
            "qualification": {
                "evidence": {
                    "systems": {
                        name: {"name": name, "registration_ids": [identifier]}
                        for name, identifier in names.items()
                    }
                }
            },
        }

    def replace_asset(name: str, payload: bytes) -> None:
        bundle["paths"][name].write_bytes(payload)
        config["assets"][name].update(
            size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()
        )

    replace_asset("run_details.json", canonical_json(manifest))
    source = config["record_sources"][0]
    source["source_id"] = record_source_identity(source, config["assets"])
    for game in bundle["games"]:
        game["origin"]["source_id"] = source["source_id"]
    replace_asset(
        "games.jsonl",
        b"".join(canonical_json(game) + b"\n" for game in bundle["games"]),
    )
    config["snapshot_id"] = configs.snapshot_identity(config)
    before = {path: path.read_bytes() for path in bundle["paths"].values()}
    monkeypatch.setattr(canonical, "_active_pair", _unexpected)
    result = marl_bgs.run_tournament(config=config, output_dir=tmp_path / "out")
    expected = (
        "deterministic" if location in {"pass", "inputs", "summary"} else "unknown"
    )
    assert {
        value["determinism"] for value in result.metadata["method_sampling"].values()
    } == {expected}
    assert result.metadata["executed_this_call"] == 0
    assert before == {path: path.read_bytes() for path in before}
    assert result.run_dir is not None
    saved = {
        path: path.read_bytes() for path in result.run_dir.rglob("*") if path.is_file()
    }
    resumed = marl_bgs.run_tournament(resume_from=result.run_dir)
    assert resumed.metadata["method_sampling"] == result.metadata["method_sampling"]
    assert saved == {path: path.read_bytes() for path in saved}


def test_workers_resume_through_the_official_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build_record_bundle(tmp_path / "inputs", max_steps=1)
    selected = _pin(monkeypatch, {**bundle["config"], "version": 2})
    shares: list[int] = []

    def in_this_process(folders: list[Path], stop: Path) -> tuple[None, int]:
        for folder in folders:
            share = json.loads((folder / workers._SHARE_FILE).read_text())
            assert share["official"]
            shares.append(len(share["jobs"]))
            jobs = workers.Share(frozenset(share["jobs"]), stop, os.getppid())
            with monkeypatch.context() as patch:
                patch.setattr(workers, "_share", jobs)
                marl_bgs.run_canonical_tournament(
                    resume_from=folder, **share["settings"]
                )
        return None, 0

    monkeypatch.setattr(workers, "_run", in_this_process)
    result = marl_bgs.run_canonical_tournament(
        "tdm-delta",
        config=selected,
        output_dir=tmp_path / "out",
        max_workers=2,
    )
    assert shares == [6, 6]
    assert result.status == "complete"
    assert result.executed_games == result.metadata["executed_this_call"] == 120
    assert result.metadata["official_snapshot_verified"]
