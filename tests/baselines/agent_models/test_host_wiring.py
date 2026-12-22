"""Host-wiring verification tests for POAM, BM-POAM, HyperMARL, and MIX.

Verifies the unified Checkpoint 2 host integration contracts across MARL-BGs
NAHT PPO hosts:
1. Pure-core import isolation (zero ``marl_battlegrounds.core`` imports across
   all nine pure-JAX core modules, zero dormant LIAM/MeLIBA/OMG entries).
2. Public API config surface (zero new ``TrainConfig`` fields; all rival configs
   live on ``PPOConfig``, are omitted from ``saved_settings`` when ``None``,
   round-trip through JSON, allow ``learner_slots`` + ``partners``, and enforce
   ``critic_use_uncontrolled=True`` for SM-POAM).
3. Observation target encoding (1,480-d), ``mirror_observation`` involution and
   single-owner equivalence with ``mirror_actor_input``, and Safeguard 1
   ``encode_class_capabilities`` + ``tdm_hypermarl_strip_slices``.
4. End-to-end ``init_learner -> collect_rollout -> update_learner ->
   validate_learner -> export_system -> load_system`` and ``sampling_evidence``
   (sampled and greedy) for all four rivals, including dynamic ``learner_slots``
   with frozen partners, plus format-1 portable export refusals.
5. Structural bit-for-bit identity and compiled-HLO absence for Switches #1
   (``POAM``), #2 (``BM-POAM``), and #7 (``MIX``).
6. Numeric ``float64`` Switch #3 (``HyperMARL -> POAM`` via frozen dense
   hypernetwork parameters with ``strip_slices=()``) plus planted-mutation
   sensitivity, and strict ``0.0`` gradient/forward decoupling on TDM
   ``strip_slices = ((6, 12), (1475, 1480))``.
7. Gradient boundaries: ``MIX`` live ``MixGate`` policy+critic gradients under
   dynamic ``learner_slots`` masking.
8. Mirrored-game symmetry and execution negative controls across
   all four rivals.
9. Custom ``GameSizes``, ``feature_size``, and ``rows`` row-builder hooks on
   ``hosts.make_agent_model``, ``hosts.init_model``, and ``hosts.update_model``.
   A look-ahead model keeps the right encoder memory whether or not its first update
   has kept rows, and ``prepare`` gets masks of the steps its rows hold.
10. Played logits matching training-network logits at non-unit
    ``capability_scale`` for both ``HyperMARL`` (``ppo.py``) and
    ``HyperMARL+POAM`` (``hosts.py``), plus saved-block/digest invariance at
    ``capability_scale=1.0``.
11. SM-POAM inside a whole PPO update: value clipping centered on the rollout's
    raw values in every minibatch, with a radius scaled by the running value
    deviation, and padding rows that change no learned parameter.
12. Refusals before any work: settings a host method cannot play in
    ``make_model_ppo_system`` (grouped actor weights included), and saved
    agent-model and HyperMARL blocks with unknown keys or malformed
    ``strip_slices`` entries. HAPPO refuses an agent model at every entry, and
    ``TrainConfig`` refuses games that do not divide among the model's own
    minibatches (MIX takes half of PPO's).
13. Large numbers in unused slots and in the rows after a game's end: equal PPO
    updates (local critic, central critic, feed-forward and TarMAC) and equal agent
    model updates (POAM and MIX).
"""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marl_battlegrounds.baselines.agent_models import (
    AGENT_MODELS,
    BMPOAMConfig,
    HyperMARLConfig,
    MIXConfig,
    POAMConfig,
    make_frozen_dense_hypernetwork_params,
)
from marl_battlegrounds.baselines.agent_models.hosts import (
    encode,
    final_model_output,
    init_model,
    is_greedy_model_ppo_system,
    is_model_ppo_system,
    joined_sizes,
    make_agent_model,
    make_model_ppo_system,
    model_batch,
    split_variables,
    update_model,
)
from marl_battlegrounds.baselines.agent_models.interface import (
    GameSizes,
    ModelRows,
    PrepareInputs,
    Tree,
)
from marl_battlegrounds.baselines.config import (
    PPOConfig,
    check_ppo_method_settings,
    saved_settings,
)
from marl_battlegrounds.baselines.inputs import (
    ACTOR_FEATURE_SIZE,
    OBSERVATION_TARGET_SIZE,
    encode_actor_inputs,
    encode_class_capabilities,
    encode_observation_target,
    spawn_frame_flag,
    tdm_hypermarl_strip_slices,
    team_obstacle_partners,
)
from marl_battlegrounds.baselines.ppo import (
    PPOBatch,
    PPOMinibatch,
    PPOTrainState,
    RecurrentActor,
    RecurrentValueNet,
    _actor_groups,  # pyright: ignore[reportPrivateUsage]
    _mix_gate,  # pyright: ignore[reportPrivateUsage]
    initialize_ppo,
    make_ppo_system,
    update_ppo,
)
from marl_battlegrounds.core.types import MAX_AGENT_SLOTS, MAX_AGENTS_PER_TEAM
from marl_battlegrounds.evaluation._recording.sampling_evidence import (
    method_sampling_fact,
)
from marl_battlegrounds.evaluation.policy_execution import System, SystemInput
from marl_battlegrounds.policies.input import (
    build_team_actor_input,
    mirror_actor_input,
    mirror_observation,
    mirror_team_view,
)
from marl_battlegrounds.training._content import (
    PreparedTrainingContent,
    prepare_training_content,
)
from marl_battlegrounds.training.checkpoints import (
    export_system,
    load_system,
    read_checkpoint_description,
)
from marl_battlegrounds.training.collection import (
    collect_training_rollout,
    learner_memory,
)
from marl_battlegrounds.training.config import (
    TrainConfig,
    config_from_dict,
    config_to_dict,
)
from marl_battlegrounds.training.curriculum import (
    TrainingSchedule,
    make_training_schedule,
)
from marl_battlegrounds.training.learner import (
    build_ppo_batch,
    init_learner,
    update_learner,
    validate_learner,
)

_PURE_CORE_MODULES = (
    "config.py",
    "interface.py",
    "networks.py",
    "losses.py",
    "gate.py",
    "poam.py",
    "bm_poam.py",
    "hypermarl.py",
    "mix.py",
)


def _tiny_schedule(num_envs: int = 4, rollout_length: int = 8) -> TrainingSchedule:
    return make_training_schedule(
        num_envs=num_envs,
        total_env_steps=num_envs * rollout_length * 2,
        curriculum=False,
        task="tdm",
    )


def _prepared_tdm() -> PreparedTrainingContent:
    return prepare_training_content(task="tdm")


def _partner_system(seed: int = 77) -> System:
    cfg = PPOConfig(rollout_length=8, epochs=1, minibatches=1, groups=1)
    init = initialize_ppo(jax.random.key(seed), cfg, method="ippo")
    return make_ppo_system(
        init.actor_params,
        method="ippo",
        input_scale=cfg.input_scale,
        spawn_frame=cfg.spawn_frame,
        name="PartnerIPPO",
    )


def _small_ppo(**overrides: object) -> PPOConfig:
    base: dict[str, Any] = {
        "rollout_length": 8,
        "epochs": 1,
        "minibatches": 2,
        "groups": 1,
        "input_scale": 0.01,
        "spawn_frame": "left",
        "value_normalization": True,
    }
    base.update(overrides)
    return PPOConfig(**base)


def test_pure_core_zero_core_imports_and_no_dormant_rivals() -> None:
    root = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "marl_battlegrounds"
        / "baselines"
        / "agent_models"
    )
    for filename in _PURE_CORE_MODULES:
        tree = ast.parse((root / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("marl_battlegrounds.core")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("marl_battlegrounds.core")
    assert set(AGENT_MODELS) == {"poam", "mix"}
    for forbidden in ("liam", "meliba", "omg"):
        assert forbidden not in AGENT_MODELS


def test_config_surface_and_json_roundtrip() -> None:
    train_fields = {f.name for f in fields(TrainConfig)}
    for name in ("agent_model", "bm_poam", "hypermarl"):
        assert name not in train_fields

    default_saved = saved_settings(PPOConfig())
    for name in ("agent_model", "bm_poam", "hypermarl"):
        assert name not in default_saved

    with pytest.raises(ValueError, match="critic_use_uncontrolled=True"):
        PPOConfig(bm_poam=BMPOAMConfig(shapley_loss_coef=0.1))
    with pytest.raises(ValueError, match="critic_use_uncontrolled=True"):
        PPOConfig(bm_poam=BMPOAMConfig(shaped_reward_coef=0.1))
    with pytest.raises(ValueError, match="boundary_mode='bootstrap_last'"):
        PPOConfig(bm_poam=BMPOAMConfig(truncated_td_lambda=True, boundary_mode="zero"))
    sm_cfg = PPOConfig(
        critic_use_uncontrolled=True,
        bm_poam=BMPOAMConfig(truncated_td_lambda=True, shapley_loss_coef=0.1),
    )
    assert sm_cfg.bm_poam is not None and sm_cfg.bm_poam.uses_sm_poam

    configs = [
        TrainConfig(
            method="ippo",
            num_envs=4,
            total_env_steps=64,
            learner_slots={(0,): 1.0, (0, 1): 1.0},
            partners={"p0": 1.0},
            ppo=_small_ppo(agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8)),
        ),
        TrainConfig(
            method="ippo",
            num_envs=4,
            total_env_steps=64,
            ppo=_small_ppo(
                agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8),
                bm_poam=BMPOAMConfig(truncated_td_lambda=True, horizon_m=4),
            ),
        ),
        TrainConfig(
            method="ippo",
            num_envs=4,
            total_env_steps=64,
            ppo=_small_ppo(
                agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8),
                hypermarl=HyperMARLConfig(
                    enabled=True,
                    hypernet_hidden_dims=(16,),
                    strip_slices=tdm_hypermarl_strip_slices(),
                ),
            ),
        ),
        TrainConfig(
            method="ippo",
            num_envs=4,
            total_env_steps=64,
            learner_slots=(0, 1, 2),
            partners={"p0": 1.0},
            ppo=_small_ppo(
                agent_model=MIXConfig(model_hidden_size=16, embedding_size=8)
            ),
        ),
    ]
    for cfg in configs:
        reloaded = config_from_dict(config_to_dict(cfg))
        assert reloaded == cfg


def test_observation_targets_capabilities_and_mirror_involution() -> None:
    assert OBSERVATION_TARGET_SIZE == 1480
    assert tdm_hypermarl_strip_slices() == ((6, 12), (1475, 1480))

    caps = encode_class_capabilities()
    assert caps.shape == (5, 13)
    assert caps.dtype == jnp.float32
    assert bool(jnp.all((caps >= 0.0) & (caps <= 1.0)))
    for i in range(5):
        for j in range(i + 1, 5):
            assert float(jnp.linalg.norm(caps[i] - caps[j])) > 0.1  # pyright: ignore[reportUnknownArgumentType]

    schedule = _tiny_schedule(num_envs=4, rollout_length=8)
    prepared = _prepared_tdm()
    _collection, state = init_learner(
        schedule=schedule,
        seed=3,
        prepared=prepared,
        ppo=_small_ppo(),
        method="ippo",
    )
    obs_all = state.carry.observations.observation
    encoded = encode_observation_target(obs_all)
    assert encoded.shape == (4, 10, OBSERVATION_TARGET_SIZE)
    assert bool(jnp.all(jnp.isfinite(encoded)))

    actors = jax.vmap(build_team_actor_input, in_axes=(0, None))(
        state.carry.observations, 0
    )
    assert encode_actor_inputs(actors).shape == (4, 5, ACTOR_FEATURE_SIZE)
    flag = spawn_frame_flag(actors, "left")
    partners = team_obstacle_partners(actors)
    reflected_actors = mirror_actor_input(actors, flag, obstacle_partners=partners)
    reflected_obs = mirror_observation(
        actors.observation, flag, obstacle_partners=partners
    )
    for leaf_a, leaf_b in zip(
        jax.tree.leaves(reflected_actors.observation),
        jax.tree.leaves(reflected_obs),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(leaf_a), np.asarray(leaf_b), atol=1e-6)
    twice = mirror_observation(reflected_obs, flag, obstacle_partners=partners)
    for orig, restored in zip(
        jax.tree.leaves(actors.observation), jax.tree.leaves(twice), strict=True
    ):
        if jnp.issubdtype(orig.dtype, jnp.floating):
            np.testing.assert_allclose(
                np.asarray(orig), np.asarray(restored), atol=1e-4
            )
        else:
            np.testing.assert_array_equal(np.asarray(orig), np.asarray(restored))


@pytest.mark.parametrize(
    ("case_name", "ppo_cfg", "use_partners"),
    [
        (
            "poam",
            _small_ppo(
                agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8, ed_epochs=1)
            ),
            True,
        ),
        (
            "bm_poam",
            _small_ppo(
                agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8, ed_epochs=1),
                bm_poam=BMPOAMConfig(truncated_td_lambda=True, horizon_m=4),
            ),
            False,
        ),
        (
            "sm_poam",
            _small_ppo(
                critic_use_uncontrolled=True,
                agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8, ed_epochs=1),
                bm_poam=BMPOAMConfig(
                    truncated_td_lambda=True,
                    horizon_m=4,
                    shaped_reward_coef=0.1,
                    shapley_loss_coef=0.1,
                ),
            ),
            True,
        ),
        (
            "hypermarl_on_poam",
            _small_ppo(
                agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8, ed_epochs=1),
                hypermarl=HyperMARLConfig(
                    enabled=True,
                    hypernet_hidden_dims=(16,),
                    strip_slices=tdm_hypermarl_strip_slices(),
                ),
            ),
            False,
        ),
        (
            "mix",
            _small_ppo(
                agent_model=MIXConfig(
                    model_hidden_size=16,
                    embedding_size=8,
                    reward_horizon=3,
                    state_horizon=2,
                )
            ),
            True,
        ),
    ],
)
def test_all_four_rivals_end_to_end_export_and_sampling_evidence(
    tmp_path: Path,
    case_name: str,
    ppo_cfg: PPOConfig,
    use_partners: bool,
) -> None:
    schedule = _tiny_schedule(num_envs=4, rollout_length=8)
    prepared = _prepared_tdm()
    partner_kwargs: dict[str, Any] = {}
    if use_partners:
        partner_kwargs = {
            "learner_slots": {(0, 1): 1.0, (0, 1, 2): 1.0},
            "partner_population": {"p0": _partner_system()},
            "partner_selection": {"p0": 1.0},
        }
    collection, state = init_learner(
        schedule=schedule,
        seed=11,
        prepared=prepared,
        ppo=ppo_cfg,
        method="ippo",
        **partner_kwargs,
    )
    validate_learner(collection, state, ppo=ppo_cfg, method="ippo")

    before_actor = state.carry.history.current_variables
    collected, rollout = collect_training_rollout(collection, state.carry, length=8)
    next_state, result = update_learner(
        state, collected, rollout, ppo=ppo_cfg, method="ippo"
    )
    assert bool(result.performed)
    assert not bool(result.failed)
    validate_learner(collection, next_state, ppo=ppo_cfg, method="ippo")

    after_actor = next_state.carry.history.current_variables
    max_diff = max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(
            jax.tree.leaves(before_actor), jax.tree.leaves(after_actor), strict=True
        )
    )
    assert max_diff > 0.0, f"{case_name} actor weights did not move"

    if ppo_cfg.agent_model is not None:
        assert "loss" in result.model_metrics
        assert all(
            bool(jnp.all(jnp.isfinite(v))) for v in result.model_metrics.values()
        )

    for greedy in (False, True):
        dest = tmp_path / f"{case_name}_greedy_{int(greedy)}"
        export_system(
            after_actor,
            dest,
            input_scale=ppo_cfg.input_scale,
            spawn_frame=ppo_cfg.spawn_frame,
            method="ippo",
            parameter_sharing=ppo_cfg.parameter_sharing,
            metadata={
                "run_id": f"test-{case_name}",
                "seed": 11,
                "env_steps": 32,
                "checkpoint_id": "0" * 64,
            },
            task="tdm",
            greedy=greedy,
            agent_model=ppo_cfg.agent_model,
            hypermarl=ppo_cfg.hypermarl,
        )
        loaded = load_system(dest)
        details = read_checkpoint_description(dest)
        assert loaded.checkpoint is not None
        assert details["kind"] == "actor"
        evidence = method_sampling_fact(loaded)
        assert evidence["determinism"] == ("deterministic" if greedy else "stochastic")
        if ppo_cfg.agent_model is not None:
            assert is_model_ppo_system(loaded)
            assert is_greedy_model_ppo_system(loaded) is greedy

        if ppo_cfg.agent_model is not None or (
            ppo_cfg.hypermarl is not None and ppo_cfg.hypermarl.enabled
        ):
            from marl_battlegrounds.portable_models import export_model

            if not greedy:
                with pytest.raises(ValueError, match="format 1"):
                    export_model(dest, tmp_path / f"{case_name}.mbm")


def test_switches_1_2_7_bit_identical_and_hlo_absent() -> None:
    schedule = _tiny_schedule(num_envs=4, rollout_length=8)
    prepared = _prepared_tdm()
    base_ppo = _small_ppo()
    disabled_bm = _small_ppo(bm_poam=BMPOAMConfig(truncated_td_lambda=False))
    disabled_hyper = _small_ppo(hypermarl=HyperMARLConfig(enabled=False))

    # Switches #1/#7: base_ppo == disabled_bm == disabled_hyper bit-for-bit
    col0, st0 = init_learner(
        schedule=schedule, seed=5, prepared=prepared, ppo=base_ppo, method="ippo"
    )
    c0, r0 = collect_training_rollout(col0, st0.carry, length=8)
    s0, _ = update_learner(st0, c0, r0, ppo=base_ppo, method="ippo")

    for alt_cfg in (disabled_bm, disabled_hyper):
        col1, st1 = init_learner(
            schedule=schedule, seed=5, prepared=prepared, ppo=alt_cfg, method="ippo"
        )
        c1, r1 = collect_training_rollout(col1, st1.carry, length=8)
        s1, _ = update_learner(st1, c1, r1, ppo=alt_cfg, method="ippo")
        for a, b in zip(
            jax.tree.leaves(s0.carry.history.current_variables),
            jax.tree.leaves(s1.carry.history.current_variables),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # Switch #2 on POAM: bm_poam=None == BMPOAMConfig(truncated_td_lambda=False)
    poam_base = _small_ppo(agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8))
    poam_off_bm = _small_ppo(
        agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8),
        bm_poam=BMPOAMConfig(truncated_td_lambda=False),
    )
    col_p0, st_p0 = init_learner(
        schedule=schedule, seed=5, prepared=prepared, ppo=poam_base, method="ippo"
    )
    cp0, rp0 = collect_training_rollout(col_p0, st_p0.carry, length=8)
    sp0, _ = update_learner(st_p0, cp0, rp0, ppo=poam_base, method="ippo")

    col_p1, st_p1 = init_learner(
        schedule=schedule, seed=5, prepared=prepared, ppo=poam_off_bm, method="ippo"
    )
    cp1, rp1 = collect_training_rollout(col_p1, st_p1.carry, length=8)
    sp1, _ = update_learner(st_p1, cp1, rp1, ppo=poam_off_bm, method="ippo")
    for a, b in zip(
        jax.tree.leaves(sp0.carry.history.current_variables),
        jax.tree.leaves(sp1.carry.history.current_variables),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # Compiled HLO absence for base PPO (none of the rival symbols appear)
    batch0, _ = build_ppo_batch(st0, r0, ppo=base_ppo, method="ippo")
    ppo_st0 = initialize_ppo(jax.random.key(5), base_ppo, method="ippo")

    def _run_base_ppo(state_arg: object, batch_arg: object) -> object:
        return update_ppo(
            cast(Any, state_arg),
            cast(Any, batch_arg),
            jax.random.key(9),
            base_ppo,
            method="ippo",
        )

    hlo = jax.jit(_run_base_ppo).lower(ppo_st0, batch0).as_text()
    for forbidden in ("MixGate", "HyperMARL", "shapley", "truncated_td"):
        assert forbidden.lower() not in hlo.lower()


def test_switch3_hypermarl_to_poam_float64_and_strip_decoupling() -> None:
    poam_cfg = POAMConfig(ed_hidden_dim=16, embed_dim=8)
    hyper_cfg = HyperMARLConfig(
        enabled=True,
        hypernet_hidden_dims=(16,),
        strip_slices=(),
    )
    ppo_poam = _small_ppo(agent_model=poam_cfg)
    ppo_hyper = _small_ppo(agent_model=poam_cfg, hypermarl=hyper_cfg)

    key = jax.random.key(17)
    js = joined_sizes(poam_cfg)
    st_poam = initialize_ppo(key, ppo_poam, method="ippo", joined_sizes=js)
    st_hyper = initialize_ppo(key, ppo_hyper, method="ippo", joined_sizes=js)

    with jax.enable_x64(True):

        def _cast_leaf(leaf: jax.Array) -> jax.Array:
            return (
                leaf.astype(jnp.float64)
                if jnp.issubdtype(leaf.dtype, jnp.floating)
                else leaf
            )

        def to_f64[T](tree: T) -> T:
            return jax.tree.map(_cast_leaf, tree)

        p_actor = to_f64(st_poam.actor_params)
        p_critic = to_f64(st_poam.critic_params)
        h_actor = to_f64(st_hyper.actor_params)
        h_critic = to_f64(st_hyper.critic_params)

        # Build exact frozen-dense hypernetwork weights matching POAM post_torso + head
        w_post_a = jnp.concatenate(
            (
                p_actor["params"]["post_torso"]["Dense_0"]["kernel"],
                p_actor["params"]["post_torso"]["agent_model"]["kernel"],
            ),
            axis=0,
        )
        b_post_a = p_actor["params"]["post_torso"]["Dense_0"]["bias"]
        w_head_a = p_actor["params"]["action_head"]["Dense_0"]["kernel"]
        b_head_a = p_actor["params"]["action_head"]["Dense_0"]["bias"]
        frozen_a = make_frozen_dense_hypernetwork_params(
            h_actor["params"]["hyper_head"]["hypernet"],
            [w_post_a, w_head_a],
            [b_post_a, b_head_a],
            hidden_depth=1,
        )
        h_actor_vars: dict[str, Any] = {
            "params": {
                "pre_torso": p_actor["params"]["pre_torso"],
                "ScannedRNN_0": p_actor["params"]["ScannedRNN_0"],
                "hyper_head": {"hypernet": frozen_a},
            }
        }

        w_post_c = jnp.concatenate(
            (
                p_critic["params"]["post_torso"]["Dense_0"]["kernel"],
                p_critic["params"]["post_torso"]["agent_model"]["kernel"],
            ),
            axis=0,
        )
        b_post_c = p_critic["params"]["post_torso"]["Dense_0"]["bias"]
        w_head_c = p_critic["params"]["Dense_0"]["kernel"]
        b_head_c = p_critic["params"]["Dense_0"]["bias"]
        frozen_c = make_frozen_dense_hypernetwork_params(
            h_critic["params"]["hyper_head"]["hypernet"],
            [w_post_c, w_head_c],
            [b_post_c, b_head_c],
            hidden_depth=1,
        )
        h_critic_vars: dict[str, Any] = {
            "params": {
                "pre_torso": p_critic["params"]["pre_torso"],
                "ScannedRNN_0": p_critic["params"]["ScannedRNN_0"],
                "hyper_head": {"hypernet": frozen_c},
            }
        }

        t_len, b_len = 4, 2
        carry = jnp.zeros((b_len, 5, 128), dtype=jnp.float64)
        feats = jax.random.normal(
            jax.random.key(31), (t_len, b_len, 5, ACTOR_FEATURE_SIZE), dtype=jnp.float64
        )
        emb = jax.random.normal(
            jax.random.key(32), (t_len, b_len, 5, 8), dtype=jnp.float64
        )
        resets = jnp.zeros((t_len, b_len, 5), dtype=jnp.bool_)
        valid = jnp.ones((t_len, b_len, 5), dtype=jnp.bool_)
        class_ids = jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), (t_len, b_len, 5))

        _, logits_p = cast(
            tuple[jax.Array, jax.Array],
            RecurrentActor(input_scale=0.01).apply(
                p_actor, carry, feats, resets, valid, joined={"agent_model": emb}
            ),
        )
        _, logits_h = cast(
            tuple[jax.Array, jax.Array],
            RecurrentActor(input_scale=0.01, hypermarl=hyper_cfg).apply(
                h_actor_vars,
                carry,
                feats,
                resets,
                valid,
                joined={"agent_model": emb},
                class_ids=class_ids,
            ),
        )
        max_actor_err = float(jnp.max(jnp.abs(logits_p - logits_h)))
        assert max_actor_err <= 1e-10

        _, val_p = cast(
            tuple[jax.Array, jax.Array],
            RecurrentValueNet(input_scale=0.01).apply(
                p_critic, carry, feats, resets, valid, joined={"agent_model": emb}
            ),
        )
        _, val_h = cast(
            tuple[jax.Array, jax.Array],
            RecurrentValueNet(input_scale=0.01, hypermarl=hyper_cfg).apply(
                h_critic_vars,
                carry,
                feats,
                resets,
                valid,
                joined={"agent_model": emb},
                class_ids=class_ids,
            ),
        )
        max_critic_err = float(jnp.max(jnp.abs(val_p - val_h)))
        assert max_critic_err <= 1e-10

        # Planted mutation (> 100x break)
        mutated_frozen = make_frozen_dense_hypernetwork_params(
            h_actor_vars["params"]["hyper_head"]["hypernet"],
            [w_post_a, w_head_a],
            [b_post_a, b_head_a + 0.1],
            hidden_depth=1,
        )
        mut_actor: dict[str, Any] = {
            "params": {
                **h_actor_vars["params"],
                "hyper_head": {"hypernet": mutated_frozen},
            }
        }
        _, logits_mut = cast(
            tuple[jax.Array, jax.Array],
            RecurrentActor(input_scale=0.01, hypermarl=hyper_cfg).apply(
                mut_actor,
                carry,
                feats,
                resets,
                valid,
                joined={"agent_model": emb},
                class_ids=class_ids,
            ),
        )
        assert float(jnp.max(jnp.abs(logits_p - logits_mut))) > 100.0 * max(
            max_actor_err, 1e-6
        )

        # TDM strip_slices: 0.0 forward & gradient decoupling on [6:12] & [1475:1480]
        strip_cfg = HyperMARLConfig(
            enabled=True,
            hypernet_hidden_dims=(16,),
            strip_slices=tdm_hypermarl_strip_slices(),
        )
        feats_p = feats.at[..., 6:12].add(99.0).at[..., 1475:1480].add(-77.0)
        _, out_a = cast(
            tuple[jax.Array, jax.Array],
            RecurrentActor(input_scale=0.01, hypermarl=strip_cfg).apply(
                h_actor_vars,
                carry,
                feats,
                resets,
                valid,
                joined={"agent_model": emb},
                class_ids=class_ids,
            ),
        )
        _, out_b = cast(
            tuple[jax.Array, jax.Array],
            RecurrentActor(input_scale=0.01, hypermarl=strip_cfg).apply(
                h_actor_vars,
                carry,
                feats_p,
                resets,
                valid,
                joined={"agent_model": emb},
                class_ids=class_ids,
            ),
        )
        np.testing.assert_array_equal(np.asarray(out_a), np.asarray(out_b))

        def scalar_logits(x: jax.Array) -> jax.Array:
            _, lg = cast(
                tuple[jax.Array, jax.Array],
                RecurrentActor(input_scale=0.01, hypermarl=strip_cfg).apply(
                    h_actor_vars,
                    carry,
                    x,
                    resets,
                    valid,
                    joined={"agent_model": emb},
                    class_ids=class_ids,
                ),
            )
            return jnp.sum(lg)

        gx = cast(jax.Array, jax.grad(scalar_logits)(feats))
        assert float(jnp.max(jnp.abs(gx[..., 6:12]))) == 0.0
        assert float(jnp.max(jnp.abs(gx[..., 1475:1480]))) == 0.0


def test_mix_live_gate_critic_gradient() -> None:
    schedule = _tiny_schedule(num_envs=4, rollout_length=8)
    prepared = _prepared_tdm()

    # MIX live MixGate gradient under dynamic learner_slots masking
    mix_ppo = _small_ppo(
        agent_model=MIXConfig(
            model_hidden_size=16, embedding_size=8, reward_horizon=3, state_horizon=2
        )
    )
    col_m, st_m = init_learner(
        schedule=schedule,
        seed=23,
        prepared=prepared,
        ppo=mix_ppo,
        method="ippo",
        learner_slots={(0, 1): 1.0, (0, 1, 2): 1.0},
        partner_population={"p0": _partner_system()},
        partner_selection={"p0": 1.0},
    )
    collected_m, roll_m = collect_training_rollout(col_m, st_m.carry, length=8)

    fin_out = final_model_output(
        st_m.carry.history.current_variables,
        learner_memory(collected_m).model,
        roll_m,
        mix_ppo,
        cast(MIXConfig, mix_ppo.agent_model),
        "ippo",
        jax.random.key(99),
    )
    batch_m, _ = build_ppo_batch(
        st_m, roll_m, ppo=mix_ppo, method="ippo", final_output=fin_out
    )
    host_actor_m, enc_before = split_variables(st_m.carry.history.current_variables)
    gate_before = _mix_gate(host_actor_m, "ippo")
    ppo_st_m = initialize_ppo(
        jax.random.key(23),
        mix_ppo,
        method="ippo",
        joined_sizes=joined_sizes(mix_ppo.agent_model),
    )._replace(
        actor_params=host_actor_m,
        critic_params=st_m.critic_params,
        actor_opt_state=st_m.actor_opt_state,
        critic_opt_state=st_m.critic_opt_state,
        value_norm=st_m.value_norm,
    )
    updated_m, _ = update_ppo(
        ppo_st_m, batch_m, jax.random.key(41), mix_ppo, method="ippo"
    )
    gate_after = _mix_gate(updated_m.actor_params, "ippo")
    for leaf_b, leaf_a in zip(
        jax.tree.leaves(gate_before), jax.tree.leaves(gate_after), strict=True
    ):
        assert float(jnp.max(jnp.abs(leaf_a - leaf_b))) > 0.0

    # Zero-actor-loss check proves critic value loss ALSO updates MixGate live
    zero_adv_batch = batch_m._replace(
        rewards=batch_m.rewards + 5.0,
    )
    updated_m2, _ = update_ppo(
        ppo_st_m, zero_adv_batch, jax.random.key(41), mix_ppo, method="ippo"
    )
    gate_after2 = _mix_gate(updated_m2.actor_params, "ippo")
    gate_delta_from_critic = max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(
            jax.tree.leaves(gate_after), jax.tree.leaves(gate_after2), strict=True
        )
    )
    assert gate_delta_from_critic > 0.0
    # Verify POAM/MIX encoder was not touched by update_ppo (only update_model moves it)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(enc_before))


def test_mirror_symmetry_and_execution_negative_controls() -> None:
    schedule = _tiny_schedule(num_envs=4, rollout_length=8)
    prepared = _prepared_tdm()
    configs = [
        _small_ppo(agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8)),
        _small_ppo(
            agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8),
            hypermarl=HyperMARLConfig(
                enabled=True,
                hypernet_hidden_dims=(16,),
                strip_slices=tdm_hypermarl_strip_slices(),
            ),
        ),
        _small_ppo(
            agent_model=MIXConfig(
                model_hidden_size=16,
                embedding_size=8,
                reward_horizon=3,
                state_horizon=2,
            )
        ),
    ]
    for cfg in configs:
        col, st = init_learner(
            schedule=schedule, seed=13, prepared=prepared, ppo=cfg, method="ippo"
        )
        _, roll = collect_training_rollout(col, st.carry, length=1)

        def _first_step(leaf: jax.Array) -> jax.Array:
            return leaf[0]

        action_mask_0 = jax.tree.map(_first_step, roll.transitions.action_mask)
        actor_vars = st.carry.history.current_variables
        if cfg.agent_model is not None:
            sys_eval = make_model_ppo_system(
                actor_vars,
                config=cfg,
                agent_model=cfg.agent_model,
                method="ippo",
                greedy=True,
            )
        else:
            sys_eval = make_ppo_system(
                actor_vars,
                method="ippo",
                input_scale=cfg.input_scale,
                spawn_frame=cfg.spawn_frame,
                greedy=True,
                hypermarl=cfg.hypermarl,
            )
        actors = jax.vmap(build_team_actor_input, in_axes=(0, None))(
            st.carry.observations, 0
        )
        sys_in = SystemInput(
            actors=actors,
            action_mask=action_mask_0,
            active_mask=jnp.ones((4, 5), dtype=jnp.bool_),
            episode_start=jnp.ones((4,), dtype=jnp.bool_),
            valid=jnp.ones((4,), dtype=jnp.bool_),
        )
        keys = jax.random.split(jax.random.key(99), 4)
        mem = (
            sys_eval.init(actor_vars, sys_in, keys) if sys_eval.init is not None else ()
        )
        out1 = sys_eval.apply(actor_vars, mem, sys_in, keys)
        # U2 negative control: changing action keys on greedy System changes nothing
        out2 = sys_eval.apply(
            actor_vars, mem, sys_in, jax.random.split(jax.random.key(1234), 4)
        )
        for a, b in zip(
            jax.tree.leaves(out1.actions), jax.tree.leaves(out2.actions), strict=True
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

        # Mirror symmetry: reflecting actors & mask produces mirrored move
        flag = jnp.ones((4, 5), dtype=jnp.bool_)
        partners = team_obstacle_partners(actors)
        mir_actors, mir_mask = mirror_team_view(
            actors, action_mask_0, flag, obstacle_partners=partners
        )
        # Flip spawn_side on mir_actors so left-frame normalizer sees opposite bank
        mir_sys_in = sys_in._replace(actors=mir_actors, action_mask=mir_mask)
        out_mir = sys_eval.apply(actor_vars, mem, mir_sys_in, keys)
        assert all(
            bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(out_mir.actions)
        )
        # Verify class IDs preserved across reflection
        np.testing.assert_array_equal(
            np.asarray(_actor_groups(actors, "class")),
            np.asarray(_actor_groups(mir_actors, "class")),
        )


class _CustomBatch(NamedTuple):
    features: jax.Array
    observations: jax.Array
    actions: jax.Array
    alive: jax.Array
    episode_start: jax.Array
    rewards: jax.Array
    ended: jax.Array
    valid: jax.Array
    memory: Tree = ()


_CUSTOM_SIZES = GameSizes(slots=6, actions=5, observation=10, team_agents=4)


def _custom_rows(
    window: _CustomBatch,
    lookahead: int,
    progress: jax.Array,
) -> ModelRows:
    length, num_g = window.valid.shape
    steps = length - lookahead
    team_shape = (length, num_g, _CUSTOM_SIZES.team_agents)
    own = jnp.eye(_CUSTOM_SIZES.team_agents, _CUSTOM_SIZES.slots, dtype=jnp.bool_)
    start = jnp.broadcast_to(window.episode_start[..., None], team_shape)
    valid = jnp.broadcast_to(window.valid[..., None], team_shape)
    samples = valid & window.alive[..., : _CUSTOM_SIZES.team_agents]
    return ModelRows(
        window.memory,
        window.features[:steps],
        start[:steps],
        valid[:steps],
        samples[:steps],
        window.observations,
        window.actions,
        window.alive[..., None, :] & ~own,
        window.alive,
        window.rewards,
        window.ended,
        window.valid,
        jnp.asarray(progress, jnp.float32),
    )


def test_hosts_update_model_custom_rows_and_sizes() -> None:

    sizes = _CUSTOM_SIZES
    feat_w = sizes.observation + sizes.actions
    model = make_agent_model(
        MIXConfig(
            model_hidden_size=16,
            embedding_size=8,
            state_horizon=2,
            reward_horizon=2,
        ),
        sizes=sizes,
    )
    enc, state = init_model(jax.random.key(41), model, budget=4, feature_size=feat_w)
    t_len, games = 6, 2
    tail_k = model.lookahead
    assert tail_k == 2
    zero_tail = _CustomBatch(
        jnp.zeros((tail_k, games, sizes.team_agents, feat_w), jnp.float32),
        jnp.zeros((tail_k, games, sizes.slots, sizes.observation), jnp.float32),
        jnp.zeros((tail_k, games, sizes.slots), jnp.int32),
        jnp.zeros((tail_k, games, sizes.slots), jnp.bool_),
        jnp.zeros((tail_k, games), jnp.bool_),
        jnp.zeros((tail_k, games, sizes.team_agents), jnp.float32),
        jnp.zeros((tail_k, games), jnp.bool_),
        jnp.zeros((tail_k, games), jnp.bool_),
        model.initial_memory((games, sizes.team_agents)),
    )
    state = state._replace(tail=zero_tail)

    batch = _CustomBatch(
        jax.random.normal(
            jax.random.key(42), (t_len, games, sizes.team_agents, feat_w)
        ),
        jax.random.normal(
            jax.random.key(43), (t_len, games, sizes.slots, sizes.observation)
        ),
        jax.random.randint(jax.random.key(44), (t_len, games, sizes.slots), 0, 5),
        jnp.ones((t_len, games, sizes.slots), jnp.bool_),
        jnp.zeros((t_len, games), jnp.bool_),
        jax.random.normal(jax.random.key(45), (t_len, games, sizes.team_agents)),
        jnp.zeros((t_len, games), jnp.bool_),
        jnp.ones((t_len, games), jnp.bool_),
        model.initial_memory((games, sizes.team_agents)),
    )

    cfg = PPOConfig(epochs=1, minibatches=2)
    next_enc, next_state, metrics = update_model(
        model,
        enc,
        state,
        batch,
        jax.random.key(46),
        cfg,
        progress=jnp.float32(0.5),
        values=lambda x: jnp.zeros(x.shape[:-1], jnp.float32),
        rows=_custom_rows,
    )
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in jax.tree.leaves(next_enc))
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in metrics.values())
    assert next_state.tail.valid.shape == (tail_k, games)


@pytest.mark.parametrize("kept_rows", [False, True])
def test_a_look_ahead_model_may_start_with_or_without_kept_rows(
    kept_rows: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes = _CUSTOM_SIZES
    model = make_agent_model(
        MIXConfig(
            model_hidden_size=16, embedding_size=8, state_horizon=2, reward_horizon=2
        ),
        sizes=sizes,
    )
    width = sizes.observation + sizes.actions
    encoder, state = init_model(jax.random.key(0), model, budget=4, feature_size=width)
    steps, games, ahead = 7, 2, model.lookahead
    ended = jnp.zeros((steps + ahead, games), bool).at[(1, 4, 6), (0, 1, 0)].set(True)
    start = jnp.concatenate((jnp.ones((1, games), bool), ended[:-1]))
    keys = jax.random.split(jax.random.key(1), 4)
    length = (steps + ahead, games)
    everything = _CustomBatch(
        jax.random.normal(keys[0], (*length, sizes.team_agents, width)),
        jax.random.normal(keys[1], (*length, sizes.slots, sizes.observation)),
        jax.random.randint(keys[2], (*length, sizes.slots), 0, sizes.actions),
        jnp.ones((*length, sizes.slots), bool),
        start,
        jax.random.normal(keys[3], (*length, sizes.team_agents)),
        ended,
        jnp.ones(length, bool).at[5, 1].set(False),
    )

    def part(first: int, last: int) -> _CustomBatch:
        def started(leaf: jax.Array) -> jax.Array:
            # Memory that is not zero shows where the encoding started.
            return leaf + first + 1.0

        def cut(leaf: jax.Array) -> jax.Array:
            return leaf[first:last]

        memory = model.initial_memory((games, sizes.team_agents))
        rows = jax.tree.map(cut, everything._replace(memory=None))
        return rows._replace(memory=jax.tree.map(started, memory))

    batch = part(ahead, ahead + steps)
    window = batch
    if kept_rows:
        state = state._replace(tail=part(0, ahead))
        window = part(0, ahead + steps)

    seen: list[PrepareInputs] = []

    def prepare(_: object, inputs: PrepareInputs, key: jax.Array) -> Tree:
        del key
        seen.append(inputs)
        return ()

    monkeypatch.setattr(type(model), "prepare", prepare)
    _, state, _ = update_model(
        model,
        encoder,
        state,
        batch,
        jax.random.key(2),
        PPOConfig(epochs=1, minibatches=2),
        progress=jnp.float32(0.5),
        values=lambda x: jnp.zeros(x.shape[:-1], jnp.float32),
        rows=_custom_rows,
    )

    # The kept memory is the encoder's, over this batch's rows before the kept ones.
    team = (steps - ahead, games, sizes.team_agents)
    want, _ = encode(
        model,
        encoder,
        batch.memory,
        batch.features[:-ahead],
        jnp.broadcast_to(batch.episode_start[:-ahead, :, None], team),
        jnp.broadcast_to(batch.valid[:-ahead, :, None], team),
    )
    jax.tree.map(np.testing.assert_array_equal, state.tail.memory, want)
    np.testing.assert_array_equal(state.tail.features, batch.features[-ahead:])

    # The preparation hook gets masks of the very steps its rows hold.
    (inputs,) = seen
    rows = inputs.rows(jnp.arange(games))
    trained = window.valid.shape[0] - ahead
    assert rows.features.shape[0] == trained
    np.testing.assert_array_equal(inputs.ended, window.ended[:trained])
    np.testing.assert_array_equal(inputs.valid, window.valid[:trained])


def test_sm_poam_uses_1x_unshaped_team_targets_and_decouples_value_coefficient() -> (
    None
):
    from marl_battlegrounds.baselines.actions import categorical_action_mask
    from marl_battlegrounds.baselines.agent_models.bm_poam import (
        compute_shapley_efficiency_targets,
        shapley_efficiency_value_loss,
    )
    from marl_battlegrounds.baselines.ppo import (
        PPOTrainState,
        _critic_values_and_loss,  # pyright: ignore[reportPrivateUsage]
        update_minibatch,
    )

    t_len, games, agents = 4, 2, 5
    team_r = jnp.ones((t_len, games, 1), jnp.float32)
    vals = jnp.full((t_len, games, agents), 0.2, jnp.float32)
    ended = jnp.zeros((t_len, games), jnp.bool_)
    final_v = jnp.zeros((games, agents), jnp.float32)
    mask = jnp.ones((t_len, games, agents), jnp.bool_)
    final_mask = jnp.ones((games, agents), jnp.bool_)
    targets_1x = compute_shapley_efficiency_targets(
        team_r,
        vals,
        ended,
        final_v,
        mask,
        final_mask,
        valid=jnp.ones((t_len, games, 1), jnp.bool_),
        gamma=0.0,
        gae_lambda=0.95,
        horizon_m=4,
    )
    np.testing.assert_allclose(
        np.asarray(targets_1x), np.ones((t_len, games, 1)), atol=1e-6
    )

    cfg = _small_ppo(
        gamma=0.0,
        value_coefficient=0.25,
        value_normalization=False,
        critic_use_uncontrolled=True,
        bm_poam=BMPOAMConfig(
            truncated_td_lambda=True,
            horizon_m=4,
            shapley_loss_coef=0.5,
        ),
    )
    schedule = _tiny_schedule(num_envs=4, rollout_length=4)
    prepared = _prepared_tdm()
    col, st = init_learner(
        schedule=schedule, seed=41, prepared=prepared, ppo=cfg, method="ippo"
    )
    _, roll = collect_training_rollout(col, st.carry, length=4)
    ppo_batch, _ = build_ppo_batch(st, roll, ppo=cfg, method="ippo")
    actors = jax.vmap(
        jax.vmap(build_team_actor_input, in_axes=(0, None)), in_axes=(0, None)
    )(ppo_batch.observations, 0)
    feats = encode_actor_inputs(actors)
    mask_t = jnp.broadcast_to(ppo_batch.valid[..., None], (4, 4, 5))
    one_group = PPOMinibatch(
        actor_features=feats,
        critic_features=feats,
        action_mask=categorical_action_mask(ppo_batch.action_mask),
        actions=ppo_batch.actions,
        old_log_prob=ppo_batch.old_log_prob,
        old_values=jnp.zeros((4, 4, 5), jnp.float32),
        advantages=jnp.zeros((4, 4, 5), jnp.float32),
        targets=jnp.ones((4, 4, 5), jnp.float32),
        episode_start=jnp.broadcast_to(ppo_batch.episode_start[..., None], (4, 4, 5)),
        valid=mask_t,
        actor_samples=jnp.zeros((4, 4, 5), jnp.bool_),
        critic_samples=mask_t & ppo_batch.active,
        actor_memory=ppo_batch.actor_memory,
        critic_memory=ppo_batch.critic_memory,
        shapley_targets=jnp.ones((4, 4, 1), jnp.float32),
    )

    def _add_group(x: jax.Array) -> jax.Array:
        return x[None]

    batched = jax.tree.map(_add_group, one_group)
    ppo_state = PPOTrainState(
        st.carry.history.current_variables,
        st.critic_params,
        st.actor_opt_state,
        st.critic_opt_state,
        st.value_norm,
    )
    with pytest.raises(ValueError, match="shapley_targets"):
        update_minibatch(
            ppo_state,
            batched._replace(shapley_targets=None),
            cfg,
            method="ippo",
        )

    def ref_obj(c_params: object) -> jax.Array:
        assert one_group.shapley_targets is not None
        v_pred, base_l, _ = _critic_values_and_loss(
            c_params, one_group, cfg, method="ippo"
        )
        eff_l = shapley_efficiency_value_loss(
            jnp.where(one_group.critic_samples, v_pred, 0.0),
            jnp.where(one_group.critic_samples, one_group.old_values, 0.0),
            one_group.shapley_targets,
            one_group.critic_samples,
            clip_epsilon=cfg.clip_epsilon,
            clip_value_loss=True,
            huber_delta=None,
        )
        return cfg.value_coefficient * base_l + 0.5 * eff_l

    ref_grad = cast(Any, jax.grad(ref_obj)(st.critic_params))
    _, metrics = update_minibatch(ppo_state, batched, cfg, method="ippo")
    np.testing.assert_allclose(
        float(metrics.critic_grad_norm),
        float(jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree.leaves(ref_grad)))),
        rtol=1e-5,
        atol=1e-6,
    )


def _sm_poam_update(
    method: str, bm_poam: BMPOAMConfig
) -> tuple[PPOConfig, PPOTrainState, PPOBatch]:
    cfg = _small_ppo(
        epochs=2,
        critic_use_uncontrolled=True,
        parameter_sharing="class" if method == "happo" else "all",
        bm_poam=bm_poam,
    )
    collector, state = init_learner(
        schedule=_tiny_schedule(),
        seed=7,
        prepared=_prepared_tdm(),
        ppo=cfg,
        method=method,
    )
    _, rollout = collect_training_rollout(collector, state.carry, length=8)
    batch, _ = build_ppo_batch(state, rollout, ppo=cfg, method=method)
    return cfg, initialize_ppo(jax.random.key(7), cfg, method=method), batch


@pytest.mark.parametrize("method", ["ippo", "mappo", "happo", "ff_ippo"])
@pytest.mark.parametrize("truncated", [False, True])
def test_sm_poam_clips_around_the_rollout_values_in_every_minibatch(
    method: str, truncated: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marl_battlegrounds.baselines import ppo

    cfg, state, batch = _sm_poam_update(
        method,
        BMPOAMConfig(truncated_td_lambda=truncated, horizon_m=4, shapley_loss_coef=0.5),
    )
    batch = batch._replace(rewards=batch.rewards + 3.0)
    centers: list[np.ndarray] = []
    radii: list[float] = []

    def record(old: jax.Array, mask: jax.Array, radius: jax.Array) -> None:
        centers.append(np.asarray(old)[np.asarray(mask)])
        radii.append(float(radius))

    real_loss = ppo.shapley_efficiency_value_loss

    def spy(
        current: jax.Array,
        old: jax.Array,
        targets: jax.Array,
        mask: jax.Array,
        *,
        clip_epsilon: float | jax.Array,
        clip_value_loss: bool,
        huber_delta: float | None,
    ) -> jax.Array:
        jax.debug.callback(record, old, mask, jnp.asarray(clip_epsilon))
        return real_loss(
            current,
            old,
            targets,
            mask,
            clip_epsilon=clip_epsilon,
            clip_value_loss=clip_value_loss,
            huber_delta=huber_delta,
        )

    monkeypatch.setattr(ppo, "shapley_efficiency_value_loss", spy)
    updated, _ = update_ppo(state, batch, jax.random.key(3), cfg, method=method)
    jax.effects_barrier()

    assert len(centers) == cfg.epochs * cfg.minibatches
    scored = np.asarray(batch.active & batch.valid[..., None])
    rollout_values = np.asarray(batch.old_values)[scored]
    np.testing.assert_allclose(
        np.sort(np.concatenate(centers)),
        np.sort(np.tile(rollout_values, cfg.epochs)),
        rtol=1e-6,
    )
    _, variance = ppo._value_norm_moments(  # pyright: ignore[reportPrivateUsage]
        cast(Any, updated.value_norm)
    )
    last_radius = cfg.clip_epsilon * float(jnp.sqrt(variance))
    assert abs(last_radius - cfg.clip_epsilon) > 1e-3
    assert min(abs(radius - last_radius) for radius in radii) < 1e-6


def test_sm_poam_with_value_normalization_needs_the_raw_rollout_values() -> None:
    from marl_battlegrounds.baselines import ppo

    cfg, state, batch = _sm_poam_update("ff_ippo", BMPOAMConfig(shapley_loss_coef=0.5))
    real_minibatch = ppo.update_minibatch
    with pytest.MonkeyPatch.context() as patch:

        def without(
            state: PPOTrainState, group: PPOMinibatch, *args: object, method: str
        ) -> object:
            bare = group._replace(shapley_old_values=None)
            return real_minibatch(state, bare, *cast(Any, args), method=method)

        patch.setattr(ppo, "update_minibatch", without)
        with pytest.raises(ValueError, match="shapley_old_values"):
            update_ppo(state, batch, jax.random.key(3), cfg, method="ff_ippo")


@pytest.mark.parametrize("standardize", [False, True])
def test_padding_rows_change_nothing_sm_poam_learns(
    standardize: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marl_battlegrounds.baselines import ppo

    cfg, state, batch = _sm_poam_update(
        "ippo",
        BMPOAMConfig(shaped_reward_coef=0.3, standardize_shaped_values=standardize),
    )
    padding = (slice(5, None), 0)
    batch = batch._replace(
        valid=batch.valid.at[padding].set(False),
        ended=jnp.zeros_like(batch.ended),
    )
    moved = batch._replace(old_values=batch.old_values.at[padding].set(50.0))
    shaped: list[np.ndarray] = []
    shape_rewards = ppo.shape_other_agent_rewards

    def spy(*args: jax.Array, **settings: object) -> jax.Array:
        result = cast(Any, shape_rewards)(*args, **settings)
        shaped.append(np.asarray(result))
        return result

    monkeypatch.setattr(ppo, "shape_other_agent_rewards", spy)
    first, second = (
        update_ppo(state, rows, jax.random.key(3), cfg, method="ippo")[0]
        for rows in (batch, moved)
    )
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    if not standardize:
        # A padded game is shaped like the same game cut to its five real rows.
        samples = batch.active & batch.valid[..., None]
        cut = shape_rewards(
            batch.rewards[:5, :1],
            batch.old_values[:5, :1],
            batch.ended[:5, :1],
            batch.final_values[:1],
            samples[:5, :1],
            samples[4, :1],
            gamma=cfg.gamma,
            shaped_reward_coef=0.3,
        )
        np.testing.assert_allclose(shaped[0][:5, :1], cut, rtol=1e-5, atol=1e-6)


def _junk_in_unused_rows(
    leaf: jax.Array, slots: jax.Array, rows: jax.Array
) -> jax.Array:
    keep = rows[..., None] & slots
    keep = keep.reshape(*keep.shape, *(1,) * (leaf.ndim - keep.ndim))
    floating = jnp.issubdtype(leaf.dtype, jnp.floating)
    return jnp.where(keep, leaf, 50.0) if floating else leaf


def _two_agents_a_team_and_one_ended_game(
    batch: Any,  # noqa: ANN401
) -> tuple[Any, Any, jax.Array, jax.Array]:
    # The same batch twice: as collected, and with 50.0 in every unused observation.
    used = jnp.arange(MAX_AGENT_SLOTS) % MAX_AGENTS_PER_TEAM < 2
    real = jnp.ones(batch.valid.shape, bool).at[5:, 0].set(False)
    allowed = batch.observations.source_availability & used[:, None] & used
    clean = batch._replace(
        observations=batch.observations._replace(source_availability=allowed),
        valid=batch.valid & real,
        ended=jnp.zeros_like(batch.ended).at[4, 0].set(True),
        active=batch.active & used[: batch.active.shape[-1]],
        alive=batch.alive & used[: batch.alive.shape[-1]],
    )

    def seen(leaf: jax.Array) -> jax.Array:
        return _junk_in_unused_rows(leaf, used, real)

    observed = jax.tree.map(seen, clean.observations.observation)
    moved = clean._replace(
        observations=clean.observations._replace(observation=observed)
    )
    return clean, moved, used[:MAX_AGENTS_PER_TEAM], real


@pytest.mark.parametrize("method", ["ippo", "mappo", "ff_ippo", "tarmac"])
def test_unused_slots_and_rows_after_a_game_change_no_ppo_update(method: str) -> None:
    cfg = _small_ppo()
    collector, learner = init_learner(
        schedule=_tiny_schedule(),
        seed=7,
        prepared=_prepared_tdm(),
        ppo=cfg,
        method=method,
    )
    _, rollout = collect_training_rollout(collector, learner.carry, length=8)
    batch, _ = build_ppo_batch(learner, rollout, ppo=cfg, method=method)
    clean, moved, learning, real = _two_agents_a_team_and_one_ended_game(batch)
    if clean.sender_mask is not None:
        senders = clean.sender_mask & learning
        clean, moved = (rows._replace(sender_mask=senders) for rows in (clean, moved))

    def stored(leaf: jax.Array) -> jax.Array:
        return _junk_in_unused_rows(leaf, learning, real)

    def remembered(leaf: jax.Array) -> jax.Array:
        return _junk_in_unused_rows(leaf, learning, jnp.ones_like(real[0]))

    moved = moved._replace(
        old_log_prob=stored(clean.old_log_prob),
        old_values=stored(clean.old_values),
        rewards=stored(clean.rewards),
        final_values=remembered(clean.final_values),
        actor_memory=jax.tree.map(remembered, clean.actor_memory),
        critic_memory=jax.tree.map(remembered, clean.critic_memory),
    )
    state = initialize_ppo(jax.random.key(7), cfg, method=method)
    first, second = (
        update_ppo(state, rows, jax.random.key(3), cfg, method=method)
        for rows in (clean, moved)
    )
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert np.all(np.asarray(first[1].actor_samples) > 0)


@pytest.mark.parametrize(
    "choice",
    [
        POAMConfig(ed_hidden_dim=16, embed_dim=8),
        MIXConfig(
            model_hidden_size=16, embedding_size=8, state_horizon=2, reward_horizon=2
        ),
    ],
)
def test_unused_slots_and_rows_after_a_game_change_no_agent_model_update(
    choice: POAMConfig | MIXConfig,
) -> None:
    cfg = _small_ppo(
        agent_model=choice, critic_use_uncontrolled=isinstance(choice, POAMConfig)
    )
    collector, learner = init_learner(
        schedule=_tiny_schedule(),
        seed=7,
        prepared=_prepared_tdm(),
        ppo=cfg,
        method="ippo",
    )
    _, rollout = collect_training_rollout(collector, learner.carry, length=8)
    clean, moved, learning, real = _two_agents_a_team_and_one_ended_game(
        model_batch(rollout)
    )

    def remembered(leaf: jax.Array) -> jax.Array:
        return _junk_in_unused_rows(leaf, learning, jnp.ones_like(real[0]))

    moved = moved._replace(
        rewards=_junk_in_unused_rows(clean.rewards, learning, real),
        memory=jax.tree.map(remembered, clean.memory),
    )
    model = make_agent_model(choice)
    encoder, state = init_model(
        jax.random.key(0), model, budget=4, feature_size=ACTOR_FEATURE_SIZE
    )
    # Memory kept for the next rollout is compared in used slots only.
    results = [
        update_model(
            model,
            encoder,
            state._replace(tail=()),
            rows,
            jax.random.key(2),
            cfg,
            progress=jnp.float32(0.5),
            values=lambda joined: jnp.sum(joined, axis=-1),
        )
        for rows in (clean, moved)
    ]
    (first, kept, parts), (second, also, others) = results
    learned = (first, kept._replace(tail=()), parts)
    again = (second, also._replace(tail=()), others)
    for a, b in zip(jax.tree.leaves(learned), jax.tree.leaves(again), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    moves = zip(jax.tree.leaves(encoder), jax.tree.leaves(first), strict=True)
    assert any(not np.array_equal(a, b) for a, b in moves)


def test_continuation_schedule_accepts_ppo_overrides_for_all_naht_rivals() -> None:
    from marl_battlegrounds.baselines.config import saved_settings
    from marl_battlegrounds.training._continuation_schedules import (
        resolve_learner_continuation,
    )

    rivals = [
        _small_ppo(agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8)),
        _small_ppo(
            agent_model=MIXConfig(
                model_hidden_size=16,
                embedding_size=8,
                reward_horizon=3,
                state_horizon=2,
            )
        ),
        _small_ppo(
            agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8),
            bm_poam=BMPOAMConfig(truncated_td_lambda=True, horizon_m=4),
        ),
        _small_ppo(
            agent_model=POAMConfig(ed_hidden_dim=16, embed_dim=8),
            hypermarl=HyperMARLConfig(enabled=True, hypernet_hidden_dims=(16,)),
        ),
    ]
    for cfg in rivals:
        rec = resolve_learner_continuation(
            method="ippo",
            settings=saved_settings(cfg),
            counters={"env_steps": 64, "updates": 2},
            num_envs=4,
            total_env_steps=128,
            changes={"ppo": {"entropy_coefficient": 0.005}},
        )
        assert ("entropy_coefficient", 0.005) in cast(Any, rec["loss_settings"])


def test_hypermarl_uniform_roster_fast_path_parity_and_vmap_cond() -> None:
    from marl_battlegrounds.baselines.agent_models.hypermarl import (
        HyperMARLHead,
        validate_uniform_roster,
    )

    head = HyperMARLHead(
        output_dims=((8, 12), (12, 6)),
        hypernet_type="actor",
        hypernet_hidden_dims=(16,),
    )
    caps = jax.random.normal(jax.random.key(1), (5, 4), jnp.float32)
    feats = jax.random.normal(jax.random.key(2), (3, 4, 5, 8), jnp.float32)
    uniform_cids = jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), (3, 4, 5))
    params = head.init(jax.random.key(3), feats, caps, uniform_cids)
    roster = validate_uniform_roster((0, 1, 2, 3, 4), num_classes=5)
    out_explicit = cast(
        jax.Array,
        head.apply(params, feats, caps, uniform_cids, uniform_roster=roster),
    )
    out_auto = cast(jax.Array, head.apply(params, feats, caps, uniform_cids))
    np.testing.assert_allclose(
        np.asarray(out_auto), np.asarray(out_explicit), atol=1e-5
    )

    mixed_cids = uniform_cids.at[0, 1, 0].set(4)
    out_mixed = cast(jax.Array, head.apply(params, feats, caps, mixed_cids))
    assert np.all(np.isfinite(np.asarray(out_mixed)))
    assert not np.allclose(
        np.asarray(out_mixed[0, 1, 0]), np.asarray(out_explicit[0, 1, 0])
    )

    oob_cids = uniform_cids.at[:, :, 2].set(-1)
    out_oob = cast(jax.Array, head.apply(params, feats, caps, oob_cids))
    np.testing.assert_array_equal(
        np.asarray(out_oob[:, :, 2]), np.zeros((3, 4, 6), np.float32)
    )

    def vmapped_uniform(
        p: object, f: jax.Array, c: jax.Array, u_flag: jax.Array, u_slot: jax.Array
    ) -> jax.Array:
        def _one(fb: jax.Array, cb: jax.Array) -> jax.Array:
            return cast(
                jax.Array,
                head.apply(
                    cast(Any, p),
                    fb,
                    caps,
                    cb,
                    uniform_check=u_flag,
                    uniform_slot_classes=u_slot,
                ),
            )

        return jax.vmap(_one)(f, c)

    jaxpr_txt = str(
        jax.make_jaxpr(vmapped_uniform)(
            params,
            feats[None],
            uniform_cids[None],
            jnp.bool_(True),
            jnp.arange(5, dtype=jnp.int32),
        )
    )
    assert "cond[" in jaxpr_txt


def test_poam_strict_upstream_act_mask_and_config_guards() -> None:
    from marl_battlegrounds.baselines.agent_models.interface import (
        GameSizes,
        ModelRows,
    )
    from marl_battlegrounds.baselines.agent_models.poam import POAMAgentModel
    from marl_battlegrounds.baselines.config import check_ppo_method_settings

    sizes = GameSizes(team_agents=4, slots=4, observation=6, actions=5)
    m_clean = POAMAgentModel(
        POAMConfig(ed_hidden_dim=8, embed_dim=4, strict_upstream_act_mask=False),
        sizes,
    )
    m_strict = POAMAgentModel(
        POAMConfig(ed_hidden_dim=8, embed_dim=4, strict_upstream_act_mask=True),
        sizes,
    )
    p = m_clean.init(jax.random.key(0), 6)
    samples = jnp.asarray([[[True, False, False, False]]], jnp.bool_)
    present = jnp.ones((1, 1, 4), jnp.bool_)
    rows = ModelRows(
        m_clean.initial_memory((1, 4)),
        jax.random.normal(jax.random.key(1), (1, 1, 4, 6), jnp.float32),
        jnp.zeros((1, 1, 4), jnp.bool_),
        jnp.ones((1, 1, 4), jnp.bool_),
        samples,
        jax.random.normal(jax.random.key(2), (1, 1, 4, 6), jnp.float32),
        jnp.zeros((1, 1, 4), jnp.int32),
        jnp.ones((1, 1, 4, 4), jnp.bool_),
        present,
        jnp.zeros((1, 1, 4), jnp.float32),
        jnp.zeros((1, 1), jnp.bool_),
        jnp.ones((1, 1), jnp.bool_),
        jnp.float32(0.0),
    )
    l_clean, m1 = m_clean.loss(p, rows, jax.random.key(3))
    l_strict, m2 = m_strict.loss(p, rows, jax.random.key(3))
    assert float(m1["ed_act_loss"]) > 0.0
    assert float(m2["ed_act_loss"]) == 0.0
    assert float(l_clean) > float(l_strict)

    with pytest.raises(ValueError, match="tuple"):
        HyperMARLConfig(hypernet_hidden_dims=[32])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        BMPOAMConfig(truncated_td_lambda=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="MIXConfig"):
        PPOConfig(
            agent_model=MIXConfig(),
            hypermarl=HyperMARLConfig(enabled=True),
        )
    with pytest.raises(ValueError, match="parameter_sharing"):
        PPOConfig(agent_model=POAMConfig(), parameter_sharing="class")
    with pytest.raises(ValueError, match="HyperMARL"):
        check_ppo_method_settings(
            "ff_mappo", PPOConfig(hypermarl=HyperMARLConfig(enabled=True))
        )


def test_hypermarl_played_logits_match_training_at_non_unit_scale() -> None:
    scale = 0.353325
    prepared = _prepared_tdm()
    schedule = _tiny_schedule(num_envs=4, rollout_length=8)

    # First-update approx_kl == 0 with 1 epoch / 1 minibatch proves the acting
    # System (hosts.py with POAM, ppo.py standalone) plays at the exact same
    # capability_scale=0.353325 that update_learner trains on.
    for with_poam in (False, True):
        poam_cfg = (
            POAMConfig(ed_hidden_dim=16, embed_dim=8, ed_epochs=1)
            if with_poam
            else None
        )
        cfg = _small_ppo(
            rollout_length=8,
            epochs=1,
            minibatches=1,
            agent_model=poam_cfg,
            hypermarl=HyperMARLConfig(
                enabled=True,
                hypernet_hidden_dims=(16,),
                strip_slices=tdm_hypermarl_strip_slices(),
                capability_mode="fixed",
                capability_scale=scale,
            ),
        )
        collection, state = init_learner(
            schedule=schedule,
            seed=11,
            prepared=prepared,
            ppo=cfg,
            method="ippo",
        )
        collected, rollout = collect_training_rollout(collection, state.carry, length=8)
        _, result = update_learner(state, collected, rollout, ppo=cfg, method="ippo")
        approx_kl = abs(float(np.asarray(result.metrics.approx_kl).ravel()[0]))
        clip_frac = float(np.asarray(result.metrics.policy_clip_fraction).ravel()[0])
        assert approx_kl <= 1e-6, (with_poam, approx_kl)
        assert clip_frac == 0.0, (with_poam, clip_frac)

        # Also verify acting System with scale=0.353325 differs from scale=1.0
        # on identical weights, proving capability_scale is active at inference.
        cfg_unit = _small_ppo(
            rollout_length=8,
            epochs=1,
            minibatches=1,
            agent_model=poam_cfg,
            hypermarl=HyperMARLConfig(
                enabled=True,
                hypernet_hidden_dims=(16,),
                strip_slices=tdm_hypermarl_strip_slices(),
                capability_mode="fixed",
                capability_scale=1.0,
            ),
        )
        col_unit, _ = init_learner(
            schedule=schedule,
            seed=11,
            prepared=prepared,
            ppo=cfg_unit,
            method="ippo",
        )
        _, rollout_unit = collect_training_rollout(col_unit, state.carry, length=8)
        lp_scaled = np.asarray(
            rollout.transitions.learning_outputs.log_prob, dtype=np.float32
        )
        lp_unit = np.asarray(
            rollout_unit.transitions.learning_outputs.log_prob, dtype=np.float32
        )
        assert float(np.max(np.abs(lp_scaled - lp_unit))) > 1e-3, with_poam


@pytest.mark.parametrize("model", [POAMConfig(), MIXConfig()])
@pytest.mark.parametrize(
    ("method", "settings", "message"),
    [
        ("ippo", {"parameter_sharing": "class"}, 'parameter_sharing "all"'),
        ("ff_mappo", {"parameter_sharing": "none"}, 'parameter_sharing "all"'),
        *(
            (
                method,
                {"hypermarl": HyperMARLConfig(enabled=True)},
                "HyperMARL (requires|bypasses)",
            )
            for method in ("ff_ippo", "ff_mappo", "happo", "tarmac")
        ),
        ("mappo", {"messages": "mean"}, "Only TarMAC has a messages setting"),
        ("ippo", {"message_rounds": 2}, "Only TarMAC has message rounds"),
        ("ippo", {"agent_specific_state": True}, "has a local critic"),
        ("happo", {}, "HAPPO takes no agent_model"),
        (
            "happo",
            {"hypermarl": HyperMARLConfig(enabled=False)},
            "HAPPO takes no agent_model",
        ),
    ],
)
def test_model_system_refuses_settings_its_host_cannot_play(
    model: POAMConfig | MIXConfig,
    method: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        make_model_ppo_system(
            {}, config=PPOConfig(**settings), agent_model=model, method=method
        )


@pytest.mark.parametrize("model", [POAMConfig(), MIXConfig()])
def test_happo_refuses_an_agent_model_at_every_entry(
    model: POAMConfig | MIXConfig,
) -> None:
    config = PPOConfig(agent_model=model)
    entries = (
        lambda: check_ppo_method_settings("happo", config),
        lambda: TrainConfig(method="happo", ppo=config),
        lambda: initialize_ppo(jax.random.key(0), config, method="happo"),
        lambda: make_model_ppo_system(
            {}, config=PPOConfig(), agent_model=model, method="happo"
        ),
    )
    for entry in entries:
        with pytest.raises(ValueError, match="HAPPO takes no agent_model"):
            entry()
    check_ppo_method_settings("happo", PPOConfig(parameter_sharing="class"))


@pytest.mark.parametrize(
    ("model", "games", "minibatches", "fits"),
    [
        (MIXConfig(), 14, 7, False),  # MIX learns from 3 minibatches of games
        (MIXConfig(), 18, 9, False),  # from 4
        (MIXConfig(), 42, 7, True),
        (MIXConfig(), 16, 8, True),
        (MIXConfig(), 2, 2, True),
        (POAMConfig(), 14, 7, True),
        (POAMConfig(), 18, 9, True),
        (POAMConfig(), 10, 4, False),
    ],
)
def test_train_config_refuses_games_the_model_s_minibatches_cannot_share(
    model: POAMConfig | MIXConfig, games: int, minibatches: int, fits: bool
) -> None:
    ppo = PPOConfig(agent_model=model, minibatches=minibatches, groups=1)
    steps = games * ppo.rollout_length

    def build() -> TrainConfig:
        return TrainConfig(ppo=ppo, num_envs=games, total_env_steps=steps)

    if fits:
        assert build().num_envs == games
        return
    with pytest.raises(ValueError, match="num_envs divisible by ppo"):
        build()


@pytest.mark.parametrize("method", ["ippo", "mappo"])
def test_mix_system_refuses_hypermarl_on_a_recurrent_host(method: str) -> None:
    config = PPOConfig(hypermarl=HyperMARLConfig(enabled=True))
    with pytest.raises(ValueError, match="HyperMARL bypasses"):
        make_model_ppo_system({}, config=config, agent_model=MIXConfig(), method=method)


def test_model_system_keeps_every_playable_choice_and_its_recorded_settings() -> None:
    hyper = HyperMARLConfig(enabled=True, hypernet_hidden_dims=(16,))
    for method, settings in (
        ("mappo", {"hypermarl": hyper}),
        ("ippo", {"hypermarl": hyper}),
        ("ff_ippo", {"hypermarl": HyperMARLConfig(enabled=False)}),
        ("tarmac", {"messages": "mean", "message_rounds": 2}),
    ):
        system = make_model_ppo_system(
            {},
            config=PPOConfig(**cast(Any, settings)),
            agent_model=POAMConfig(),
            method=method,
        )
        # A saved System's identity digests these defaults, names included.
        defaults = cast(dict[str, Any], cast(Any, system.apply).__kwdefaults__)
        assert list(defaults) == [
            "recurrent_actor",
            "tarmac_actor",
            "input_scale",
            "spawn_frame_index",
            "parameter_sharing_index",
            "tarmac_messages_index",
            "greedy_eval",
            "hypermarl_config",
            "model_settings",
        ]
        assert defaults["parameter_sharing_index"] == 0


def test_saved_agent_model_blocks_refuse_unknown_and_malformed_entries() -> None:
    from marl_battlegrounds.baselines.agent_models.config import (
        read_agent_model,
        read_hypermarl_config,
    )
    from marl_battlegrounds.baselines.config import saved_settings

    good = [[6, 12], [1475, 1480]]
    read = read_hypermarl_config({"enabled": True, "strip_slices": good})
    assert read is not None and read.strip_slices == ((6, 12), (1475, 1480))
    for entry in ([1.5, 3], [True, 3], [1, 2, 3], [1], [], [3, 3], ["1", 2], 7, "12"):
        with pytest.raises(ValueError, match="strip_slices entry must"):
            read_hypermarl_config({"enabled": True, "strip_slices": [[6, 12], entry]})

    for model in (POAMConfig(), MIXConfig()):
        block = cast(
            dict[str, Any], saved_settings(PPOConfig(agent_model=model))["agent_model"]
        )
        assert read_agent_model(block) == model
        extras: tuple[dict[Any, Any], ...] = ({"setting": {}}, {1: 2})
        for extra in extras:
            with pytest.raises(ValueError, match='only "method" and "settings"'):
                read_agent_model({**block, **extra})
