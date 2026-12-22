"""Check Capture the Flag recording contexts and replay V5.

Contracts: build_recording_context records a Capture the Flag config as context V5, with
the task named "ctf" with its capture threshold and the reward contract "core-ctf"; a
registered CTF map keeps its map identity, and a custom one gets a replay file name
starting "ctf_custom_map_". A captured Capture the Flag game seals into replay V5 (frame
V4, transition V2), saves as its exact canonical bytes and loads back equal, with
reference version 5; PreparedReplay accepts it. build_replay_v5 refuses a Team
Deathmatch context, and build_replay_v4 refuses a Capture the Flag transition. (Replay
analysis of a Capture the Flag game is checked in the metric tests.) The shared
transition view joins a Capture the Flag transition, and an actor's POV V4 export (POV
V3 frames, an axis mapping naming context 5, frame 4 and transition 2) validates against
its source replay and has canonical bytes. The POV V4 pair saves and loads those exact
bytes, alone or joined to the source replay; it refuses another game's replay, a Team
Deathmatch view or replay, an existing file and a size cap too small, and the POV V3
pair refuses a Capture the Flag view. A shared-observation Capture the Flag frame gives
back each actor's source bank as the policy layer builds it. In both information modes
a Capture the Flag context gives back each active actor's class rows, own team first,
and zero rows for an empty slot; a projection of the other mode or an older version is
refused. These games stop before the horizon. Host only, on CPU.
"""

from pathlib import Path

import jax
import numpy as np
import pytest
from tests.helpers.evaluation_fixtures import (
    current_captured_evaluation_trajectory,
    neutral_action,
    valid_shared_availability,
)

from marl_battlegrounds.core.env import reset, step
from marl_battlegrounds.evaluation._metrics.metrics import EvaluationTransitionViewV1
from marl_battlegrounds.evaluation._recording.capture import (
    capture_evaluation_transition_unit,
    capture_initial_evaluation_frame,
)
from marl_battlegrounds.evaluation._recording.map_identity import recorded_map
from marl_battlegrounds.evaluation._recording.recording_context import (
    build_recording_context,
)
from marl_battlegrounds.evaluation._replays.actor_projection import (
    reconstruct_actor_class_ids_by_team_v3,
    reconstruct_class_ids_by_agent_by_team_v3,
    reconstruct_shared_obs_sensor_source_bank_v2,
)
from marl_battlegrounds.evaluation._replays.pov import (
    ActorPovFrameV3,
    ActorPovReplayArtifactV4,
    canonical_actor_pov_replay_json_bytes_v4,
    export_actor_pov_replay_v3,
    export_actor_pov_replay_v4,
    validate_actor_pov_replay_against_replay_v4,
)
from marl_battlegrounds.evaluation._replays.replay_v4 import build_replay_v4
from marl_battlegrounds.evaluation._replays.replay_v5 import (
    ReplayArtifactV5,
    build_replay_v5,
    replay_reference_v5,
)
from marl_battlegrounds.evaluation.models import (
    CodeRevisionV2,
    EvaluationEpisodeContextV5,
    EvaluationFrameV4,
    EvaluationTransition,
    EvaluationTransitionV2,
    canonical_json_bytes,
)
from marl_battlegrounds.evaluation.replay_io import (
    PreparedReplay,
    ReplayLoadError,
    ReplaySaveError,
    generated_replay_filename,
    load_actor_pov_replay_artifact_v3,
    load_actor_pov_replay_artifact_v4,
    load_replay,
    save_actor_pov_replay_artifact_v3,
    save_actor_pov_replay_artifact_v4,
    save_replay,
)
from marl_battlegrounds.evaluation.runtime_provenance import capture_runtime_provenance
from marl_battlegrounds.policies.shared_obs import (
    build_shared_obs_sensor_source_bank,
    mask_source_bank_for_recipient,
)
from marl_battlegrounds.tasks import (
    AgentClassName,
    make_standard_capture_the_flag_config,
)

_A: tuple[AgentClassName, ...] = ("mage", "warrior")
_B: tuple[AgentClassName, ...] = ("rogue",)
_CONFIG = make_standard_capture_the_flag_config(
    map_id=42, team_a_roster=_A, team_b_roster=_B, max_steps=50
)
_RUNTIME = capture_runtime_provenance("0.0.0")


def _context(
    mode: str = "no_shared_obs", **episode: object
) -> EvaluationEpisodeContextV5:
    context, _ = build_recording_context(
        jax.device_get(_CONFIG),
        run_id="run-1",
        phase="evaluation",
        pass_id="1",
        episode={"episode_id": 7, **episode},
        policies={"team_a": "Alpha", "team_b": "Beta"},
        details={
            "code_revision": CodeRevisionV2(package_version="0.0.0").model_dump(
                mode="json"
            ),
            "runtime_provenance": _RUNTIME.model_dump(mode="json"),
            "execution_information_mode": mode,
        },
    )
    assert type(context) is EvaluationEpisodeContextV5
    return context


def test_a_capture_the_flag_recording_context_names_its_task() -> None:
    context = _context(map_id=42)
    task = context.identity.task
    assert (task.identifier, context.canonical_reward_mode.identifier) == (
        "ctf",
        "core-ctf",
    )
    assert context.resolved_env_config.capture_the_flag_score_threshold == 3
    assert recorded_map(context).map_id == 42
    custom = _context()
    assert recorded_map(custom).display_name == "Custom Map"
    filename = generated_replay_filename(custom, "f" * 64, episode_id=7)
    assert filename.startswith("ctf_custom_map_")


def _recorded_game(episode_id: int = 7) -> ReplayArtifactV5:
    context = _context(map_id=42, episode_id=episode_id)
    state, observation, mask, _ = reset(_CONFIG, jax.random.PRNGKey(0))
    frames = [capture_initial_evaluation_frame(context, state, observation, mask)]
    transitions: list[EvaluationTransition] = []
    for index in range(3):
        state, observation, reward, done, mask, info = step(
            _CONFIG, state, mask, neutral_action(), jax.random.PRNGKey(index + 1)
        )
        transition, frame = capture_evaluation_transition_unit(
            context,
            frames[-1],
            state,
            observation,
            mask,
            info.transition_facts,
            reward,
            done,
        )
        frames.append(frame)
        transitions.append(transition)
    ctf_frames = [frame for frame in frames if isinstance(frame, EvaluationFrameV4)]
    ctf_rows = [row for row in transitions if isinstance(row, EvaluationTransitionV2)]
    assert (len(ctf_frames), len(ctf_rows)) == (len(frames), len(transitions))
    return build_replay_v5(context, ctf_frames, ctf_rows, runtime_provenance=_RUNTIME)


@pytest.fixture(scope="module")
def replay() -> ReplayArtifactV5:
    return _recorded_game()


def test_replay_v5_saves_and_loads_its_exact_bytes(
    tmp_path: Path, replay: ReplayArtifactV5
) -> None:
    assert replay.completion.completion_state == "partial"
    path = tmp_path / "ctf.marlbg-replay.json"
    saved = save_replay(replay, path)
    loaded = load_replay(path)
    assert type(loaded.replay) is ReplayArtifactV5
    assert loaded.replay == replay
    assert path.read_bytes() == canonical_json_bytes(replay)
    assert PreparedReplay(replay).replay_json_bytes == path.read_bytes()
    reference = replay_reference_v5(replay)
    assert (reference.schema_version, reference.replay_schema_version) == (5, 5)
    assert reference.canonical_byte_length == saved.replay_byte_length


def test_replay_v5_refuses_a_team_deathmatch_context() -> None:
    tdm = current_captured_evaluation_trajectory()
    with pytest.raises(TypeError, match="exact context V5"):
        build_replay_v5(
            tdm.context,  # pyright: ignore[reportArgumentType]
            tdm.frames,  # pyright: ignore[reportArgumentType]
            tdm.transitions,  # pyright: ignore[reportArgumentType]
            runtime_provenance=_RUNTIME,
        )


def test_a_player_view_exports_from_replay_v5(replay: ReplayArtifactV5) -> None:
    view = EvaluationTransitionViewV1(
        context=replay.header.context,
        start_frame=replay.frames[0],
        transition=replay.transitions[0],
        successor_frame=replay.frames[1],
    )
    assert type(view.transition) is EvaluationTransitionV2
    artifact = export_actor_pov_replay_v4(replay, global_slot=0)
    assert type(artifact) is ActorPovReplayArtifactV4
    mapping = artifact.content.axis_mapping
    assert (
        mapping.source_context_schema_version,
        mapping.source_frame_schema_version,
        mapping.source_transition_schema_version,
    ) == (5, 4, 2)
    assert {type(frame) for frame in artifact.content.frames} == {ActorPovFrameV3}
    validate_actor_pov_replay_against_replay_v4(artifact, replay)
    assert canonical_actor_pov_replay_json_bytes_v4(artifact) == canonical_json_bytes(
        artifact
    )
    with pytest.raises(TypeError, match="exact transition V1"):
        build_replay_v4(
            current_captured_evaluation_trajectory().context,
            [],
            list(replay.transitions),
            runtime_provenance=_RUNTIME,
        )


def test_a_player_view_of_capture_the_flag_saves_and_loads(
    tmp_path: Path, replay: ReplayArtifactV5
) -> None:
    view = export_actor_pov_replay_v4(replay, global_slot=0)
    path = tmp_path / "ctf.marlbg-pov.json"
    saved = save_actor_pov_replay_artifact_v4(view, replay, path)
    assert path.read_bytes() == canonical_actor_pov_replay_json_bytes_v4(view)
    assert saved.byte_length == path.stat().st_size
    for source in (None, replay):
        loaded = load_actor_pov_replay_artifact_v4(path, source_replay=source)
        assert type(loaded) is ActorPovReplayArtifactV4
        assert loaded == view
    other = _recorded_game(episode_id=8)
    with pytest.raises(ReplayLoadError) as wrong_game:
        load_actor_pov_replay_artifact_v4(path, source_replay=other)
    assert wrong_game.value.code == "semantic_validation_failed"
    for refused, source, name in (
        ("invalid_argument", other, "other"),
        ("companion_target_exists", replay, "ctf"),
    ):
        with pytest.raises(ReplaySaveError) as error:
            save_actor_pov_replay_artifact_v4(
                view, source, tmp_path / f"{name}.marlbg-pov.json"
            )
        assert error.value.code == refused
    with pytest.raises(ReplayLoadError) as too_large:
        load_actor_pov_replay_artifact_v4(path, max_file_size_bytes=10)
    assert too_large.value.code == "file_too_large"
    assert tuple(tmp_path.iterdir()) == (path,)


def test_the_two_player_view_pairs_refuse_each_others_files(
    tmp_path: Path, replay: ReplayArtifactV5
) -> None:
    tdm = current_captured_evaluation_trajectory()
    deathmatch = build_replay_v4(
        tdm.context, tdm.frames, tdm.transitions, runtime_provenance=_RUNTIME
    )
    deathmatch_view = export_actor_pov_replay_v3(deathmatch, global_slot=0)
    view = export_actor_pov_replay_v4(replay, global_slot=0)
    v3_path, v4_path = (tmp_path / f"v{n}.marlbg-pov.json" for n in (3, 4))
    for artifact, source in ((deathmatch_view, deathmatch), (view, deathmatch)):
        with pytest.raises(ReplaySaveError) as error:
            save_actor_pov_replay_artifact_v4(
                artifact,  # pyright: ignore[reportArgumentType]
                source,  # pyright: ignore[reportArgumentType]
                v4_path,
            )
        assert error.value.code == "invalid_argument"
    with pytest.raises(ReplaySaveError) as older_saver:
        save_actor_pov_replay_artifact_v3(
            view,  # pyright: ignore[reportArgumentType]
            replay,  # pyright: ignore[reportArgumentType]
            v3_path,
        )
    assert older_saver.value.code == "invalid_argument"
    save_actor_pov_replay_artifact_v3(deathmatch_view, deathmatch, v3_path)
    save_actor_pov_replay_artifact_v4(view, replay, v4_path)
    for load, path in (
        (load_actor_pov_replay_artifact_v3, v4_path),
        (load_actor_pov_replay_artifact_v4, v3_path),
    ):
        with pytest.raises(ReplayLoadError) as refused:
            load(path)
        assert refused.value.code == "unsupported_schema_version"


def test_a_shared_observation_frame_gives_back_each_actors_source_bank() -> None:
    context = _context("shared_obs", map_id=42)
    state, observation, mask, _ = reset(_CONFIG, jax.random.PRNGKey(0))
    availability = valid_shared_availability(context)
    frame = capture_initial_evaluation_frame(
        context, state, observation, mask, availability
    )
    assert type(frame) is EvaluationFrameV4
    bank = build_shared_obs_sensor_source_bank(observation)
    for slot in range(10):
        team = slot // 5
        expected = mask_source_bank_for_recipient(
            type(bank)(*(leaf[team] for leaf in bank)),
            availability[slot, team * 5 : (team + 1) * 5],
        )
        actual = reconstruct_shared_obs_sensor_source_bank_v2(context, frame, slot)
        for actual_leaf, expected_leaf in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(actual_leaf, expected_leaf)


@pytest.mark.parametrize("mode", ("no_shared_obs", "shared_obs"))
def test_a_context_gives_back_class_rows_and_refuses_other_projections(
    mode: str,
) -> None:
    context = _context(mode, map_id=42)
    # Slots 0 and 1 hold a Mage and a Warrior, slot 5 a Rogue; the rest are empty.
    ids = [row.class_id if row.configured_active else 0 for row in context.roster]
    assert [slot for slot, class_id in enumerate(ids) if class_id] == [0, 1, 5]
    assert len({ids[0], ids[1], ids[5]}) == 3
    teams = (tuple(ids[:5]), tuple(ids[5:]))
    rows = reconstruct_class_ids_by_agent_by_team_v3(context)
    assert len(rows) == 10
    for slot in range(10):
        own = slot // 5
        expected = (teams[own], teams[1 - own]) if ids[slot] else ((0,) * 5,) * 2
        assert rows[slot] == expected
        assert reconstruct_actor_class_ids_by_team_v3(context, slot) == expected
    for bad_slot in (-1, 10, True):
        with pytest.raises(ValueError, match="global_slot"):
            reconstruct_actor_class_ids_by_team_v3(context, bad_slot)
    other = _context(
        "shared_obs" if mode == "no_shared_obs" else "no_shared_obs", map_id=42
    )
    current = context.actor_projection
    older = current.model_copy(update={"version": current.version - 1})
    for projection in (other.actor_projection, older):
        assert projection != current
        wrong = context.model_copy(update={"actor_projection": projection})
        with pytest.raises(ValueError, match="projection does not match"):
            reconstruct_class_ids_by_agent_by_team_v3(wrong)
        with pytest.raises(ValueError, match="projection does not match"):
            reconstruct_actor_class_ids_by_team_v3(wrong, 0)
