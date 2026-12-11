"""Verify frozen pool-member checkpoint stripping and configurable validation batching.

Contracts checked:
- Learner checkpoints with frozen JAX opponent and/or partner pools omit those
  immutable member weights from ``state/``, set ``omitted_pool_members=True`` in
  ``checkpoint_details.json``, keep dynamic choices and memories in ``state/``,
  and restore bit-identically with both concrete and shape-only templates
  (the strip applies through the shared top-level ``carry`` across PPO, QMIX
  and PQN-VDN; exercised here on ``ff_ippo``), while ``load_system`` loads the
  saved actor cleanly.
- Earlier checkpoints without ``omitted_pool_members`` restore directly from
  ``state/``; non-pool runs omit the flag; tampered metadata or mutated bound
  member weights are refused with ValueError.
- ``TrainConfig`` exposes ``validation_num_envs`` and ``validation_chunk_size``
  (omitted from ``config_to_dict`` when ``None``, round-tripping explicit
  positive integers, rejecting invalid values); ``_Run._validation_batch``
  defaults to ``32/128`` on GPU and ``min(32, num_envs)/128`` on CPU while
  honoring explicit config such as ``64/64``, and refuses to mix widths across
  any saved or inherited lineage pass (for example a ``64/64`` pass resumed
  under a ``None`` config); GPU validation checks ``num_envs`` in ``(32, 64)``
  through one shared helper ``validation.check_validation_num_envs``.
"""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
import pytest
from jax import Array
from tests.helpers.training_learner_helpers import equal, updater

from marl_battlegrounds.baselines.ppo import (
    PPOConfig,
    initialize_ppo,
    make_ppo_system,
)
from marl_battlegrounds.evaluation.policy_execution import System
from marl_battlegrounds.training import checkpoints, runner, validation
from marl_battlegrounds.training._checkpoint_metadata import _json_bytes
from marl_battlegrounds.training._compilation import execution_identity
from marl_battlegrounds.training._content import (
    PreparedTrainingContent,
    prepare_training_content,
)
from marl_battlegrounds.training.checkpoints import (
    load_system,
    read_checkpoint_details,
    restore_checkpoint,
    save_checkpoint,
)
from marl_battlegrounds.training.collection import collect_training_rollout
from marl_battlegrounds.training.config import (
    TrainConfig,
    config_from_dict,
    config_to_dict,
)
from marl_battlegrounds.training.curriculum import make_training_schedule
from marl_battlegrounds.training.learner import init_learner

type Tree = Any
PPO = PPOConfig(rollout_length=2, epochs=1, minibatches=1, spawn_frame="world")


@pytest.fixture(scope="module")
def prepared() -> PreparedTrainingContent:
    return prepare_training_content()


def _ppo_member(seed: int, name: str) -> System:
    params = initialize_ppo(jax.random.key(seed), PPO, method="ff_ippo").actor_params
    return replace(
        make_ppo_system(params, method="ff_ippo", spawn_frame=PPO.spawn_frame),
        name=name,
    )


def _metadata(
    *,
    opponents: dict[str, float] | None = None,
    partners: dict[str, float] | None = None,
) -> dict[str, object]:
    config: dict[str, object] = {
        "seed": 17,
        "num_envs": 4,
        "total_env_steps": 20,
        "method": "ff_ippo",
        "ppo": asdict(PPO),
        "opponents": opponents,
        "partners": partners,
        "learner_slots": [0, 1] if partners is not None else None,
        "keep_past": 2,
    }
    return {
        "run_id": "pool-strip-test",
        "attempt_id": "attempt-1",
        "parent_checkpoint": None,
        "config": config,
        "source": {"scope": "test-pool-strip"},
        "dependencies": {"scope": "test-pool-strip"},
        "execution": execution_identity(),
        "host_state": {"selected": None},
        "log_cursors": {},
    }


def _expected(metadata: dict[str, object]) -> dict[str, object]:
    return {
        key: metadata[key] for key in ("config", "source", "dependencies", "execution")
    }


def test_frozen_pool_members_are_omitted_and_rebound_bit_identically(
    prepared: PreparedTrainingContent, tmp_path: Path
) -> None:
    opp_a = _ppo_member(101, "opp_a")
    opp_b = _ppo_member(102, "opp_b")
    part_a = _ppo_member(201, "part_a")
    part_b = _ppo_member(202, "part_b")
    opponents = {"opp_a": 0.5, "opp_b": 0.5}
    partners = {"part_a": 0.5, "part_b": 0.5}
    collection, initial = init_learner(
        schedule=make_training_schedule(total_env_steps=20, num_envs=4),
        seed=17,
        ppo=PPO,
        method="ff_ippo",
        prepared=prepared,
        metrics="none",
        opponent_population={"opp_a": opp_a, "opp_b": opp_b},
        opponent_selection=opponents,
        partner_population={"part_a": part_a, "part_b": part_b},
        partner_selection=partners,
        learner_slots=(0, 1),
        history_capture_capacity=2,
    )
    after, rollout = collect_training_rollout(collection, initial.carry, length=2)
    state, result = updater(PPO, "ff_ippo")(initial, after, rollout)
    assert bool(result.performed)

    metadata = _metadata(opponents=opponents, partners=partners)
    stripped_dir = tmp_path / "stripped"
    stripped_dir.mkdir()
    path = save_checkpoint(
        stripped_dir, collection, state, metadata=metadata, ppo=PPO, method="ff_ippo"
    )
    details = read_checkpoint_details(path)
    assert details.get("omitted_pool_members") is True

    # Verify Orbax state metadata omitted all opponent/partner member leaves.
    orbax_meta = json.loads((path / "state" / "_METADATA").read_text())
    saved_keys = set(orbax_meta["tree_metadata"].keys())
    layout = details["layout"]
    omitted_indices = [
        i
        for i, row in enumerate(layout)
        if checkpoints._pool_member_kind(row, collection) is not None
    ]
    assert len(omitted_indices) > 0
    for idx in omitted_indices:
        assert f"('leaf_{idx:05d}',)" not in saved_keys
    # Dynamic choices remain saved in state/.
    choice_indices = [
        i
        for i, row in enumerate(layout)
        if row["path"][:4]
        == [
            {"field": "carry"},
            {"field": "pinned_opponent"},
            {"index": 0},
            {"field": "choices"},
        ]
    ]
    assert choice_indices and all(
        f"('leaf_{idx:05d}',)" in saved_keys for idx in choice_indices
    )

    # Restore works identically with both concrete and shape-only templates.
    uninterrupted_carry, uninterrupted_rollout = collect_training_rollout(
        collection, state.carry, length=2
    )

    def identity(value: Tree) -> Tree:
        return value

    for template in (initial, jax.eval_shape(identity, initial)):
        restored = restore_checkpoint(
            path,
            collection,
            template,
            expected_metadata=_expected(metadata),
            ppo=PPO,
            method="ff_ippo",
        )
        equal(state, restored.state)
        resumed_carry, resumed_rollout = collect_training_rollout(
            collection, restored.state.carry, length=2
        )
        equal(uninterrupted_carry, resumed_carry)
        for left, right in zip(
            jax.tree.leaves(uninterrupted_rollout),
            jax.tree.leaves(resumed_rollout),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))

    # Frozen actor loading still succeeds on the stripped learner checkpoint.
    loaded_actor = load_system(path)
    equal(loaded_actor.variables, state.carry.history.current_variables)

    # Mutated bound member weights are refused on restore.
    def double_leaf(leaf: Array) -> Array:
        return leaf * 2.0

    bad_vars = jax.tree.map(double_leaf, collection.opponent_systems[0].variables)
    bad_collection = replace(
        collection,
        opponent_systems=(
            replace(collection.opponent_systems[0], variables=bad_vars),
            collection.opponent_systems[1],
        ),
    )
    with pytest.raises(ValueError, match="weights differ"):
        restore_checkpoint(
            path,
            bad_collection,
            initial,
            expected_metadata=_expected(metadata),
            ppo=PPO,
            method="ff_ippo",
        )

    # Backward compatibility: a historical checkpoint without omitted_pool_members
    # (all pool leaves saved in state/) restores bit-identically.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    original_strip = checkpoints._strip_rebound_pool_members

    def no_strip(*_args: object, **_kwargs: object) -> bool:
        return False

    try:
        checkpoints._strip_rebound_pool_members = no_strip
        legacy_path = save_checkpoint(
            legacy_dir, collection, state, metadata=metadata, ppo=PPO, method="ff_ippo"
        )
    finally:
        checkpoints._strip_rebound_pool_members = original_strip
    legacy_details = read_checkpoint_details(legacy_path)
    assert "omitted_pool_members" not in legacy_details
    legacy_restored = restore_checkpoint(
        legacy_path,
        collection,
        initial,
        expected_metadata=_expected(metadata),
        ppo=PPO,
        method="ff_ippo",
    )
    equal(state, legacy_restored.state)

    # Tampered omitted_pool_members=False is rejected by description schema check.
    tampered_file = path / "checkpoint_details.json"
    tampered = dict(details)
    tampered["omitted_pool_members"] = False
    unsigned = {k: v for k, v in tampered.items() if k != "checkpoint_id"}
    tampered["checkpoint_id"] = sha256(_json_bytes(unsigned)).hexdigest()
    tampered_file.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="omitted_pool_members must be True"):
        read_checkpoint_details(path)


def test_validation_batch_config_defaults_round_trip_and_gpu_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default TrainConfig omits validation batch keys to preserve historical bytes.
    default_cfg = TrainConfig(num_envs=512, total_env_steps=512 * 1024)
    saved_default = config_to_dict(default_cfg)
    assert "validation_num_envs" not in saved_default
    assert "validation_chunk_size" not in saved_default
    assert config_from_dict(saved_default) == default_cfg

    # Explicit 64/64 round-trips cleanly.
    fast_cfg = TrainConfig(
        num_envs=512,
        total_env_steps=512 * 1024,
        validation_num_envs=64,
        validation_chunk_size=64,
    )
    saved_fast = config_to_dict(fast_cfg)
    assert saved_fast["validation_num_envs"] == 64
    assert saved_fast["validation_chunk_size"] == 64
    assert config_from_dict(saved_fast) == fast_cfg

    # Invalid values are rejected before allocating arrays or opening files.
    for bad in (0, -4, True, 1.5):
        with pytest.raises(ValueError, match="validation_num_envs"):
            TrainConfig(validation_num_envs=cast(Any, bad))
        with pytest.raises(ValueError, match="validation_chunk_size"):
            TrainConfig(validation_chunk_size=cast(Any, bad))

    def _make_owner(
        cfg: TrainConfig,
        run_root: Path,
        inherited_records: list[dict[str, Any]] | None = None,
    ) -> runner._Run:
        owner = object.__new__(runner._Run)
        owner.root = run_root
        owner.config = cfg
        owner.host = {"routine_results": [], "confirmation_results": []}
        owner.inherited = {"records": inherited_records or []}
        return owner

    fresh_root = tmp_path / "fresh"
    fresh_root.mkdir()

    # CPU defaults and explicit overrides.
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert _make_owner(
        TrainConfig(num_envs=8, total_env_steps=8 * 1024), fresh_root
    )._validation_batch() == (8, 128)
    assert _make_owner(default_cfg, fresh_root)._validation_batch() == (32, 128)
    assert _make_owner(fast_cfg, fresh_root)._validation_batch() == (64, 64)

    # Legacy unpadded CPU passes clamped to num_episodes remain compatible.
    clamped_pass = tmp_path / "clamped_pass"
    clamped_pass.mkdir()
    key = json.dumps(["validation", "task-pass-1"], separators=(",", ":"))
    (clamped_pass / "run_details.json").write_text(
        json.dumps(
            {
                "passes": {
                    key: {
                        "details": {
                            "num_envs": 2,
                            "chunk_size": 128,
                            "num_episodes": 2,
                        }
                    }
                }
            }
        )
    )
    assert _make_owner(
        TrainConfig(num_envs=8, total_env_steps=8 * 1024),
        fresh_root,
        inherited_records=[{"pass_paths": [str(clamped_pass)]}],
    )._validation_batch() == (8, 128)

    # GPU defaults to 32/128 and honors explicit 64/64; one shared helper checks bounds.
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert _make_owner(default_cfg, fresh_root)._validation_batch() == (32, 128)
    assert _make_owner(fast_cfg, fresh_root)._validation_batch() == (64, 64)
    for invalid_gpu_envs in (16, 128):
        with pytest.raises(
            ValueError, match="requires validation_num_envs in \\(32, 64\\)"
        ):
            validation.check_validation_num_envs(
                invalid_gpu_envs, backend="gpu", field="validation_num_envs"
            )
        with pytest.raises(ValueError, match="requires num_envs in \\(32, 64\\)"):
            validation._validate_system_panel(
                cast(Any, object()),
                cast(Any, object()),
                output_dir=tmp_path,
                purpose="routine",
                seed_pairs=1,
                num_envs=invalid_gpu_envs,
                chunk_size=64,
                event_callback=None,
                root_seed=1,
                red_zone_depth=5.0,
            )

    # Inherited or saved 64/64 pass under a None config (resolving to 32/128) raises.
    legacy_64_pass = tmp_path / "legacy_64" / "validation" / "routine_step0" / "pass0"
    legacy_64_pass.mkdir(parents=True)
    (legacy_64_pass / "run_details.json").write_text(
        json.dumps(
            {
                "passes": {
                    key: {
                        "details": {
                            "num_envs": 64,
                            "chunk_size": 64,
                            "num_episodes": 100,
                        }
                    }
                }
            }
        )
    )
    with pytest.raises(ValueError, match=r"32/128.*64/64"):
        _make_owner(
            default_cfg,
            fresh_root,
            inherited_records=[{"pass_paths": [str(legacy_64_pass)]}],
        )._validation_batch()
    with pytest.raises(ValueError, match=r"32/128.*64/64"):
        _make_owner(default_cfg, tmp_path / "legacy_64")._validation_batch()
    # Matching 64/64 config succeeds against a 64/64 lineage and caches cleanly.
    matched = _make_owner(
        fast_cfg,
        fresh_root,
        inherited_records=[{"pass_paths": [str(legacy_64_pass)]}],
    )
    assert matched._validation_batch() == (64, 64)
    assert matched._validation_batch() == (64, 64)

    # Inherited 32/128 pass under an explicit 64/64 config raises too.
    legacy_32_pass = tmp_path / "legacy_32_pass"
    legacy_32_pass.mkdir()
    (legacy_32_pass / "run_details.json").write_text(
        json.dumps(
            {
                "passes": {
                    key: {
                        "details": {
                            "num_envs": 32,
                            "chunk_size": 128,
                            "num_episodes": 100,
                        }
                    }
                }
            }
        )
    )
    with pytest.raises(ValueError, match=r"64/64.*32/128"):
        _make_owner(
            fast_cfg,
            fresh_root,
            inherited_records=[{"pass_paths": [str(legacy_32_pass)]}],
        )._validation_batch()
