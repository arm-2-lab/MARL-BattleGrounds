"""Verify deprecation warnings, silent paths and defaults for scripted TDM bots.

Contracts: importing marl_battlegrounds emits no warning under Python's default
warning filters; policy() and load_method() emit a FutureWarning once per
deprecated name per process for tdm-alpha, tdm-beta and tdm-gamma, naming each
exact replacement, tdm-delta and better obstacle navigation without mentioning
"bug"; recommended controllers (tdm-alpha-v2, tdm-beta-v2, tdm-gamma-v2,
tdm-delta and random) emit no warnings; internal silent helpers (_policy with
warn=False, without_deprecated_policy_warnings including nested and failing
scopes, builtin_controller_apply and controller_identity) emit no warnings and
do not suppress a later direct user warning; deprecated controllers keep exact
identities and callables; load_results and load_replay stay silent on saved
runs naming tdm-alpha; internal content, reference-identity, tournament-asset,
battle-client, search-panel, saved-panel and resume loaders stay silent under
``-W error::FutureWarning``; prepare.py keeps every name in
BUILTIN_POLICY_NAMES as a built-in name; and packaged evaluate and
pool=scripted defaults point to the four newer scripted controllers while
scenarios stay intact and silent.
"""

from __future__ import annotations

# pyright: reportPrivateUsage=false
import json
import os
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

import marl_battlegrounds as marl_bgs
from marl_battlegrounds.evaluation import load_replay, load_results
from marl_battlegrounds.evaluation.models import canonical_digest_sha256
from marl_battlegrounds.evaluation.policy_execution import (
    _policy,
    builtin_controller_apply,
    controller_identity,
    policy,
    without_deprecated_policy_warnings,
)
from marl_battlegrounds.modes.team_deathmatch.bots.alpha import (
    reactive_tdm_alpha_controller_descriptor,
)
from marl_battlegrounds.modes.team_deathmatch.bots.beta import (
    reactive_tdm_beta_controller_descriptor,
)
from marl_battlegrounds.modes.team_deathmatch.bots.gamma import (
    reactive_tdm_gamma_controller_descriptor,
)
from marl_battlegrounds.modes.team_deathmatch.scenarios import (
    tdm_scenario_pressure_identity,
)

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "src" / "marl_battlegrounds" / "experiments" / "configs"
DEPRECATED_PAIRS = (
    ("tdm-alpha", "tdm-alpha-v2"),
    ("tdm-beta", "tdm-beta-v2"),
    ("tdm-gamma", "tdm-gamma-v2"),
)


def _fresh_warning_state(monkeypatch: pytest.MonkeyPatch) -> None:
    import marl_battlegrounds.evaluation.policy_execution as module

    fresh: set[str] = set()
    monkeypatch.setattr(module, "_WARNED_DEPRECATED_POLICIES", fresh)


def test_fresh_subprocess_default_warning_filters_import_and_policy_once() -> None:
    program = """
import warnings
captured = []
_orig = warnings.showwarning
def _record(message, category, filename, lineno, file=None, line=None):
    captured.append((category.__name__, str(message)))
    _orig(message, category, filename, lineno, file=file, line=line)
warnings.showwarning = _record

import marl_battlegrounds as marl_bgs
from marl_battlegrounds.evaluation.policy_execution import (
    without_deprecated_policy_warnings,
)

assert captured == [], f"unexpected import warnings: {captured}"

with without_deprecated_policy_warnings():
    marl_bgs.load_method("tdm-beta")
assert captured == [], f"unexpected suppressed warnings: {captured}"

marl_bgs.policy("tdm-alpha")
marl_bgs.policy("tdm-alpha")
assert len(captured) == 1, f"expected 1 warning, got {captured}"
category, text = captured[0]
assert category == "FutureWarning", category
assert "tdm-alpha-v2" in text
assert "tdm-delta" in text
assert "obstacles" in text
assert "bug" not in text.lower()

marl_bgs.policy("tdm-beta")
assert len(captured) == 2, f"expected second distinct warning, got {captured}"
assert captured[1][0] == "FutureWarning"
assert "tdm-beta-v2" in captured[1][1]
assert "bug" not in captured[1][1].lower()
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"}
    env.update({"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""})
    result = subprocess.run(
        [sys.executable, "-B", "-c", program],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr.count("FutureWarning:") == 2
    assert "tdm-alpha-v2" in result.stderr
    assert "tdm-beta-v2" in result.stderr
    assert "bug" not in result.stderr.lower()


@pytest.mark.parametrize(("old_name", "replacement"), DEPRECATED_PAIRS)
@pytest.mark.parametrize("via", ("policy", "load_method"))
def test_each_deprecated_policy_warns_once_via_policy_and_load_method(
    monkeypatch: pytest.MonkeyPatch,
    old_name: str,
    replacement: str,
    via: str,
) -> None:
    _fresh_warning_state(monkeypatch)
    loader = policy if via == "policy" else marl_bgs.load_method
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = loader(old_name)
        second = loader(old_name)
        third = marl_bgs.load_method(old_name) if via == "policy" else policy(old_name)
    assert first.name == second.name == third.name == old_name
    assert len(caught) == 1
    warning = caught[0]
    assert warning.category is FutureWarning
    message = str(warning.message)
    assert old_name in message
    assert replacement in message
    assert "tdm-delta" in message
    assert "obstacles" in message
    assert "bug" not in message.lower()


@pytest.mark.parametrize(
    "name",
    ("random", "tdm-alpha-v2", "tdm-beta-v2", "tdm-gamma-v2", "tdm-delta"),
)
def test_recommended_and_random_policies_emit_no_warnings(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    _fresh_warning_state(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        direct = policy(name)
        loaded = marl_bgs.load_method(name)
    assert direct.name == loaded.name == name
    assert caught == []


def test_internal_silent_helpers_and_nested_context_leave_later_user_warning_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fresh_warning_state(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        silent = _policy("tdm-alpha", warn=False)
        assert builtin_controller_apply("tdm-alpha") is silent.apply
        assert controller_identity(silent) is not None
        with without_deprecated_policy_warnings():
            assert policy("tdm-alpha").name == "tdm-alpha"
            with (
                pytest.raises(RuntimeError, match="boom"),
                without_deprecated_policy_warnings(),
            ):
                assert marl_bgs.load_method("tdm-alpha").name == "tdm-alpha"
                raise RuntimeError("boom")
            assert marl_bgs.load_method("tdm-alpha").name == "tdm-alpha"
        with pytest.raises(ValueError, match="unknown policy"):
            policy("not-a-scripted-bot")
        with pytest.raises(ValueError, match="unknown policy"):
            _policy("not-a-scripted-bot", warn=False)
    assert caught == []

    with warnings.catch_warnings(record=True) as after:
        warnings.simplefilter("always")
        policy("tdm-alpha")
    assert len(after) == 1
    assert after[0].category is FutureWarning
    assert "tdm-alpha-v2" in str(after[0].message)


@pytest.mark.parametrize(
    ("name", "describe"),
    (
        ("tdm-alpha", reactive_tdm_alpha_controller_descriptor),
        ("tdm-beta", reactive_tdm_beta_controller_descriptor),
        ("tdm-gamma", reactive_tdm_gamma_controller_descriptor),
    ),
)
def test_deprecated_controllers_keep_exact_identities_and_callables(
    name: str,
    describe: Callable[[], dict[str, object]],
) -> None:
    descriptor = describe()
    built = _policy(name, warn=False)
    assert built.name == name
    assert built.apply is builtin_controller_apply(name)
    assert built.variables == ()
    identity = controller_identity(built)
    assert identity == {
        "identifier": descriptor["policy_id"],
        "version": descriptor["version"],
        "canonical_digest": canonical_digest_sha256(descriptor),
    }


def test_reading_saved_results_and_replay_for_deprecated_policy_is_silent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _fresh_warning_state(monkeypatch)
    with without_deprecated_policy_warnings():
        result = marl_bgs.evaluate(
            "random",
            "tdm-alpha",
            num_episodes=2,
            maps=[47],
            num_envs=2,
            max_steps=4,
            save_replays=1,
            output_dir=tmp_path,
        )
    assert result.run_dir is not None
    assert len(result.replay_paths) == 1

    _fresh_warning_state(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        saved = load_results(result.run_dir)
        replay = load_replay(result.replay_paths[0])
    assert saved.status == "complete"
    assert replay.replay.header.schema_version == 4
    assert caught == []


def test_packaged_defaults_recommend_v2_and_delta_and_preserve_scenarios() -> None:
    evaluate_cfg = yaml.safe_load((CONFIGS / "evaluate.yaml").read_text())
    assert evaluate_cfg["opponent"] == "tdm-alpha-v2"

    pool_cfg = yaml.safe_load((CONFIGS / "pool" / "scripted.yaml").read_text())
    expected_pool = {
        "self": 0.6,
        "past": 0.2,
        "tdm-alpha-v2": 0.05,
        "tdm-beta-v2": 0.05,
        "tdm-gamma-v2": 0.05,
        "tdm-delta": 0.05,
    }
    assert pool_cfg["opponent_pool"] == expected_pool
    assert sum(expected_pool.values()) == pytest.approx(1.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        alpha_id = tdm_scenario_pressure_identity(1)
        beta_id = tdm_scenario_pressure_identity(3)
    expected_alpha_id = reactive_tdm_alpha_controller_descriptor()["policy_id"]
    expected_beta_id = reactive_tdm_beta_controller_descriptor()["policy_id"]
    assert alpha_id.identifier == expected_alpha_id
    assert beta_id.identifier == expected_beta_id
    assert caught == []


def _run_strict_future_warning_subprocess(program: str, cwd: Path) -> None:
    env = {key: value for key, value in os.environ.items() if key != "PYTHONWARNINGS"}
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO / "src")
    completed = subprocess.run(
        [sys.executable, "-B", "-W", "error::FutureWarning", "-c", program],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_internal_content_and_reference_checks_silent_under_error_filter() -> None:
    program = """
from marl_battlegrounds._method_loading import _read_reference_identity
from marl_battlegrounds.evaluation.policy_execution import policy
from marl_battlegrounds.training._content import (
    pinned_opponent_evidence,
    prepare_training_content,
)

binding = prepare_training_content().binding
evidence = pinned_opponent_evidence(binding, policy("random"))
assert evidence["exposure"] == "none"

for name in ("tdm-alpha", "tdm-beta", "tdm-gamma", "tdm-alpha-v2", "tdm-delta"):
    identity = _read_reference_identity(name)
    assert identity["kind"] == "builtin"
    assert identity["name"] == name
"""
    _run_strict_future_warning_subprocess(program, REPO)


def test_tournament_asset_checks_and_incumbent_loads_silent_under_error_filter() -> (
    None
):
    program = """
from marl_battlegrounds.evaluation import tournament_assets
from marl_battlegrounds.evaluation.policy_execution import _policy, policy
from marl_battlegrounds.evaluation.tournament_assets import (
    AssetVerifier,
    duplicate_controller_id,
    load_tournament_controller,
    loaded_controller_registration,
)

alpha = _policy("tdm-alpha", warn=False)
registration = loaded_controller_registration(alpha)
builtin_participant = {
    "entrant_id": "alpha",
    "controller_id": "ctrl-alpha",
    "controller": {"kind": "builtin", "name": "tdm-alpha"},
}
ref_participant = {
    "entrant_id": "beta",
    "controller_id": "ctrl-beta",
    "controller": {"kind": "reference", "reference": "tdm-beta"},
}
verifier = AssetVerifier({"version": 2, "assets": {}})
assert (
    duplicate_controller_id(
        policy("random"),
        [builtin_participant],
        {"alpha": registration},
        verifier,
    )
    is None
)
tournament_assets.validate_loaded_controller = lambda *_args, **_kwargs: None
assert load_tournament_controller(builtin_participant, verifier).name == "tdm-alpha"
assert load_tournament_controller(ref_participant, verifier).name == "tdm-beta"
"""
    _run_strict_future_warning_subprocess(program, REPO)


def test_battle_client_internal_wire_mapping_silent_under_error_filter() -> None:
    program = """
from marl_battlegrounds._battle_client.control import (
    _configured_policy,
    _prepare_session_systems,
)
from marl_battlegrounds.evaluation.policy_execution import policy, shared_policy

for kind, expected in (
    ("reactive_tdm", "tdm-alpha"),
    ("scenario_5", "tdm-beta"),
    ("tdm_gamma", "tdm-gamma"),
    ("random_valid", "random"),
):
    assert _configured_policy(None, 1, kind).name == expected  # type: ignore[arg-type]

pair = _prepare_session_systems(
    ("system:team_a", "scenario_5"),
    (shared_policy(policy("random")), None),
)
assert pair is not None
assert pair[1].name == "tdm-beta"
"""
    _run_strict_future_warning_subprocess(program, REPO)


def test_search_panels_saved_panel_and_resume_silent_under_error_filter(
    tmp_path: Path,
) -> None:
    program = f"""
from pathlib import Path
from marl_battlegrounds.training import runner, search, validation

root = Path({str(tmp_path)!r})
search._initialize(root)
panel = validation.load_panel(root / "panels" / "alpha")
assert len(panel.members) == 1

saved = {{
    "collection": {{
        "opponent_members": [{{"name": "tdm-alpha", "reference": "tdm-alpha"}}],
    }},
    "metadata": {{
        "opponent_selection": {{"self": 0.8, "tdm-alpha": 0.2}},
        "validation_partner_references": {{"ally": "tdm-beta"}},
    }},
}}
population, refs, additions, _, _ = runner._bind_training_population(
    "opponent",
    {{"self": 0.8, "tdm-alpha": 0.2}},
    None,
    saved,
    None,
)
assert population is not None and "tdm-alpha" in population
assert refs == {{"tdm-alpha": "tdm-alpha"}}
assert additions == {{}}
"""
    _run_strict_future_warning_subprocess(program, REPO)


def test_prepare_preserves_every_builtin_policy_name(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from marl_battlegrounds.experiments import prepare
    from marl_battlegrounds.policies import BUILTIN_POLICY_NAMES

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    actor_paths = {
        f"actor-{i}": str((bundle / f"actor-{i}").resolve()) for i in range(3)
    }
    for path in actor_paths.values():
        Path(path).mkdir()
    references = {**{name: name for name in BUILTIN_POLICY_NAMES}, **actor_paths}

    (bundle / "pool.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "validation_member": "tdm-alpha-v2",
                "members": [
                    {"name": name, "kind": "scripted"} for name in BUILTIN_POLICY_NAMES
                ]
                + [
                    {"name": name, "kind": "actor", "path": name}
                    for name in actor_paths
                ],
            }
        )
    )
    expected_fixture = {
        "schema_version": 1,
        "validation_member": "tdm-alpha-v2",
        "members": [{"name": name, "kind": "scripted"} for name in references],
    }

    class _FakeResource:
        def joinpath(self, relative: str) -> object:
            if relative == "fixtures/combat_support_opponents.json":
                return self
            from importlib.resources import files

            return files("marl_battlegrounds.experiments").joinpath(relative)

        def read_text(self) -> str:
            return json.dumps(expected_fixture)

    def fake_files(_package: str) -> _FakeResource:
        return _FakeResource()

    def fake_verify(*_args: object, **_kwargs: object) -> dict[str, str]:
        return dict(references)

    monkeypatch.setattr(prepare, "files", fake_files)
    monkeypatch.setattr(prepare, "_verify_opponent_members", fake_verify)
    out = tmp_path / "out"
    study_path = prepare.prepare_software_check(bundle, out)
    study = yaml.safe_load(study_path.read_text())
    runtime_opponents = study["cases"][0]["runtime"]["opponents"]
    for name in BUILTIN_POLICY_NAMES:
        assert runtime_opponents[name] == name
        assert not os.path.isabs(runtime_opponents[name])
        assert ".." not in runtime_opponents[name]
    for name in actor_paths:
        assert runtime_opponents[name].startswith("..")
