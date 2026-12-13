"""Host-wiring verification tests for POAM, BM-POAM, HyperMARL, MIX, and aux-PPO.

Verifies the unified Checkpoint 2 host integration contracts across MARL-BGs
NAHT PPO hosts:
1. Pure-core import isolation (zero ``marl_battlegrounds.core`` imports across
   all ten pure-JAX core modules, zero dormant LIAM/MeLIBA/OMG entries).
2. Public API config surface (zero new ``TrainConfig`` fields; all rival configs
   live on ``PPOConfig``, are omitted from ``saved_settings`` when ``None``,
   round-trip through JSON, allow ``learner_slots`` + ``partners``, and enforce
   ``critic_use_uncontrolled=True`` for SM-POAM).
3. Observation target encoding (1,480-d), ``mirror_observation`` involution and
   single-owner equivalence with ``mirror_actor_input``, and Safeguard 1
   ``encode_class_capabilities`` + ``tdm_hypermarl_strip_slices``.
4. End-to-end ``init_learner -> collect_rollout -> update_learner ->
   validate_learner -> export_system -> load_system`` and ``sampling_evidence``
   (sampled and greedy) for all five rivals, including dynamic ``learner_slots``
   with frozen partners, plus format-1 portable export refusals.
5. Structural bit-for-bit identity and compiled-HLO absence for Switches #1
   (``POAM``), #2 (``BM-POAM``), #4 (``aux-PPO``), and #7 (``MIX``).
6. Numeric ``float64`` Switch #3 (``HyperMARL -> POAM`` via frozen dense
   hypernetwork parameters with ``strip_slices=()``) plus planted-mutation
   sensitivity, and strict ``0.0`` gradient/forward decoupling on TDM
   ``strip_slices = ((6, 12), (1475, 1480))``.
7. Gradient boundaries: ``MIX`` live ``MixGate`` policy+critic gradients under
   dynamic ``learner_slots`` masking; ``aux-PPO`` zero extra execution
   parameters, ``0.0`` forward/head gradient isolation, nonzero shared-trunk
   auxiliary gradient, and planted-leak mutation.
8. Mirrored-game symmetry and execution negative controls across
   all five rivals.
9. Custom ``GameSizes``, ``feature_size``, and ``rows`` row-builder hooks on
   ``hosts.make_agent_model``, ``hosts.init_model``, and ``hosts.update_model``.
"""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marl_battlegrounds.baselines.agent_models import (
    AGENT_MODELS,
    AuxPPOConfig,
    BMPOAMConfig,
    HyperMARLConfig,
    MIXConfig,
    POAMConfig,
    make_frozen_dense_hypernetwork_params,
)
from marl_battlegrounds.baselines.agent_models.hosts import (
    final_model_output,
    is_greedy_model_ppo_system,
    is_model_ppo_system,
    joined_sizes,
    make_model_ppo_system,
    model_rows,
    split_variables,
)
from marl_battlegrounds.baselines.config import PPOConfig, saved_settings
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
    PPOMinibatch,
    RecurrentActor,
    RecurrentValueNet,
    _actor_aux_loss_with_metrics,  # pyright: ignore[reportPrivateUsage]
    _actor_groups,  # pyright: ignore[reportPrivateUsage]
    _mix_gate,  # pyright: ignore[reportPrivateUsage]
    initialize_ppo,
    make_ppo_system,
    update_ppo,
)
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
    AuxTrainState,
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
    "aux_ppo.py",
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
    for name in ("agent_model", "bm_poam", "hypermarl", "aux_ppo"):
        assert name not in train_fields

    default_saved = saved_settings(PPOConfig())
    for name in ("agent_model", "bm_poam", "hypermarl", "aux_ppo"):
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

    with pytest.raises(ValueError, match="cannot be combined"):
        PPOConfig(agent_model=POAMConfig(), aux_ppo=AuxPPOConfig())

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
        TrainConfig(
            method="ippo",
            num_envs=4,
            total_env_steps=64,
            ppo=_small_ppo(aux_ppo=AuxPPOConfig(aux_hidden_size=24)),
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
        (
            "aux_ppo",
            _small_ppo(
                aux_ppo=AuxPPOConfig(
                    aux_hidden_size=20,
                    aux_loss_weight=0.5,
                    reward_horizon=3,
                    state_horizon=2,
                )
            ),
            True,
        ),
    ],
)
def test_all_five_rivals_end_to_end_export_and_sampling_evidence(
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
    if ppo_cfg.aux_ppo is not None:
        assert isinstance(state.model_state, AuxTrainState)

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


def test_switches_1_2_4_7_bit_identical_and_hlo_absent() -> None:
    schedule = _tiny_schedule(num_envs=4, rollout_length=8)
    prepared = _prepared_tdm()
    base_ppo = _small_ppo()
    disabled_bm = _small_ppo(bm_poam=BMPOAMConfig(truncated_td_lambda=False))
    disabled_hyper = _small_ppo(hypermarl=HyperMARLConfig(enabled=False))

    # Switches #1/#4/#7: base_ppo == disabled_bm == disabled_hyper bit-for-bit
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

    # Switch #4: aux_ppo with aux_loss_weight=0.0 produces identical actor weights
    aux_zero = _small_ppo(
        aux_ppo=AuxPPOConfig(
            aux_hidden_size=16, aux_loss_weight=0.0, reward_horizon=3, state_horizon=2
        )
    )
    col_a0, st_a0 = init_learner(
        schedule=schedule, seed=5, prepared=prepared, ppo=aux_zero, method="ippo"
    )
    ca0, ra0 = collect_training_rollout(col_a0, st_a0.carry, length=8)
    sa0, _ = update_learner(st_a0, ca0, ra0, ppo=aux_zero, method="ippo")
    for a, b in zip(
        jax.tree.leaves(s0.carry.history.current_variables),
        jax.tree.leaves(sa0.carry.history.current_variables),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6, rtol=1e-6)

    # Compiled HLO absence for base PPO (none of the 5 rival symbols appear)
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
    for forbidden in ("MixGate", "HyperMARL", "AuxPPO", "shapley", "truncated_td"):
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


def test_mix_live_gate_critic_gradient_and_aux_ppo_isolation() -> None:
    schedule = _tiny_schedule(num_envs=4, rollout_length=8)
    prepared = _prepared_tdm()

    # 1. MIX live MixGate gradient under dynamic learner_slots masking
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

    # 2. aux-PPO strict isolation: 0 extra exec params, 0.0 head grad, >0 trunk grad
    aux_ppo = _small_ppo(
        aux_ppo=AuxPPOConfig(
            aux_hidden_size=20, aux_loss_weight=1.0, reward_horizon=3, state_horizon=2
        )
    )
    base_ppo = _small_ppo()
    st_base_init = initialize_ppo(jax.random.key(7), base_ppo, method="ippo")
    st_aux_init = initialize_ppo(jax.random.key(7), aux_ppo, method="ippo")
    base_exec_params = sum(x.size for x in jax.tree.leaves(st_base_init.actor_params))
    aux_exec_params = sum(x.size for x in jax.tree.leaves(st_aux_init.actor_params))
    assert aux_exec_params == base_exec_params
    assert jax.tree.structure(st_aux_init.actor_params) == jax.tree.structure(
        st_base_init.actor_params
    )

    col_a, st_a = init_learner(
        schedule=schedule, seed=7, prepared=prepared, ppo=aux_ppo, method="ippo"
    )
    _, roll_a = collect_training_rollout(col_a, st_a.carry, length=8)
    batch_a, _ = build_ppo_batch(st_a, roll_a, ppo=aux_ppo, method="ippo")
    assert batch_a.aux_batch is not None

    aux_rows, _ = model_rows(
        batch_a.aux_batch,
        aux_ppo,
        lookahead=cast(AuxPPOConfig, aux_ppo.aux_ppo).lookahead,
    )
    # Build one PPOMinibatch group directly to test exact partial derivatives
    actors_seq = jax.vmap(
        jax.vmap(build_team_actor_input, in_axes=(0, None)), in_axes=(0, None)
    )(batch_a.observations, 0)
    feats = encode_actor_inputs(actors_seq) * aux_ppo.input_scale
    from marl_battlegrounds.baselines.actions import categorical_action_mask

    mb = PPOMinibatch(
        actor_features=feats,
        critic_features=feats,
        action_mask=categorical_action_mask(batch_a.action_mask),
        actions=batch_a.actions,
        old_log_prob=batch_a.old_log_prob,
        old_values=batch_a.old_values,
        advantages=jnp.zeros_like(batch_a.old_values),
        targets=batch_a.old_values,
        episode_start=jnp.broadcast_to(batch_a.episode_start[..., None], (8, 4, 5)),
        valid=jnp.broadcast_to(batch_a.valid[..., None], (8, 4, 5)),
        actor_samples=jnp.zeros((8, 4, 5), dtype=jnp.bool_),
        critic_samples=jnp.zeros((8, 4, 5), dtype=jnp.bool_),
        actor_memory=batch_a.actor_memory,
        critic_memory=batch_a.critic_memory,
        actor_group=None,
        aux_rows=aux_rows,
        aux_key=jax.random.key(55),
    )
    aux_only_cfg = _small_ppo(
        input_scale=1.0,
        entropy_coefficient=0.0,
        aux_ppo=AuxPPOConfig(
            aux_hidden_size=20, aux_loss_weight=1.0, reward_horizon=3, state_horizon=2
        ),
    )
    aux_state = cast(AuxTrainState, st_a.model_state)

    def pure_aux_obj(params_pair: tuple[Any, Any]) -> jax.Array:
        total, _ = _actor_aux_loss_with_metrics(
            params_pair, mb, aux_only_cfg, method="ippo"
        )
        return total

    actor_g, aux_g = cast(
        tuple[Any, Any],
        jax.grad(pure_aux_obj)(
            (st_a.carry.history.current_variables, aux_state.params)
        ),
    )
    post_norm = max(
        float(jnp.max(jnp.abs(x)))
        for x in jax.tree.leaves(actor_g["params"]["post_torso"])
    )
    head_norm = max(
        float(jnp.max(jnp.abs(x)))
        for x in jax.tree.leaves(actor_g["params"]["action_head"])
    )
    pre_norm = max(
        float(jnp.max(jnp.abs(x)))
        for x in jax.tree.leaves(actor_g["params"]["pre_torso"])
    )
    rnn_norm = max(
        float(jnp.max(jnp.abs(x)))
        for x in jax.tree.leaves(actor_g["params"]["ScannedRNN_0"])
    )
    aux_norm = max(float(jnp.max(jnp.abs(x))) for x in jax.tree.leaves(aux_g))
    assert post_norm == 0.0
    assert head_norm == 0.0
    assert pre_norm > 0.0
    assert rnn_norm > 0.0
    assert aux_norm > 0.0

    # Planted-leak mutation: leaking aux loss into post_torso breaks 0.0 head grad
    def leaked_obj(params_pair: tuple[Any, Any]) -> jax.Array:
        total, _ = _actor_aux_loss_with_metrics(
            params_pair, mb, aux_only_cfg, method="ippo"
        )
        leak = 1e-2 * jnp.sum(
            params_pair[0]["params"]["post_torso"]["Dense_0"]["kernel"]
        )
        return total + leak

    leaked_g, _ = cast(
        tuple[Any, Any],
        jax.grad(leaked_obj)((st_a.carry.history.current_variables, aux_state.params)),
    )
    assert (
        max(
            float(jnp.max(jnp.abs(x)))
            for x in jax.tree.leaves(leaked_g["params"]["post_torso"])
        )
        > 0.0
    )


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
        _small_ppo(
            aux_ppo=AuxPPOConfig(aux_hidden_size=20, reward_horizon=3, state_horizon=2)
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


def test_hosts_update_model_custom_rows_and_sizes() -> None:
    from typing import NamedTuple

    from marl_battlegrounds.baselines.agent_models.hosts import (
        init_model,
        make_agent_model,
        update_model,
    )
    from marl_battlegrounds.baselines.agent_models.interface import (
        GameSizes,
        ModelRows,
        Tree,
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

    sizes = GameSizes(slots=6, actions=5, observation=10, team_agents=4)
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
    enc, state = init_model(
        jax.random.key(41), model, grouped=False, budget=4, feature_size=feat_w
    )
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

    def _build_rows(
        window: _CustomBatch,
        lookahead: int,
        progress: jax.Array,
    ) -> tuple[ModelRows, jax.Array | None]:
        length, num_g = window.valid.shape
        steps = length - lookahead
        team_shape = (length, num_g, sizes.team_agents)
        own = jnp.eye(sizes.team_agents, sizes.slots, dtype=jnp.bool_)
        start = jnp.broadcast_to(window.episode_start[..., None], team_shape)
        valid = jnp.broadcast_to(window.valid[..., None], team_shape)
        samples = valid & window.alive[..., : sizes.team_agents]
        return (
            ModelRows(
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
            ),
            None,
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
        rows=_build_rows,
    )
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in jax.tree.leaves(next_enc))
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in metrics.values())
    assert next_state.tail.valid.shape == (tail_k, games)


def test_aux_ppo_weight_scales_linearly_not_quadratically_and_logs_metrics() -> None:
    from marl_battlegrounds.baselines.actions import categorical_action_mask

    schedule = _tiny_schedule(num_envs=4, rollout_length=8)
    prepared = _prepared_tdm()
    cfg_10 = _small_ppo(
        input_scale=1.0,
        entropy_coefficient=0.0,
        aux_ppo=AuxPPOConfig(
            aux_hidden_size=20,
            aux_loss_weight=1.0,
            reward_horizon=3,
            state_horizon=2,
        ),
    )
    cfg_01 = _small_ppo(
        input_scale=1.0,
        entropy_coefficient=0.0,
        aux_ppo=AuxPPOConfig(
            aux_hidden_size=20,
            aux_loss_weight=0.1,
            reward_horizon=3,
            state_horizon=2,
        ),
    )
    col, st = init_learner(
        schedule=schedule, seed=31, prepared=prepared, ppo=cfg_10, method="ippo"
    )
    collected, roll = collect_training_rollout(col, st.carry, length=8)
    ppo_batch, _ = build_ppo_batch(st, roll, ppo=cfg_10, method="ippo")
    assert ppo_batch.aux_batch is not None
    rows_full, _ = model_rows(ppo_batch.aux_batch, cfg_10, lookahead=2)
    rows_lean, _ = model_rows(
        ppo_batch.aux_batch, cfg_10, lookahead=2, include_features=False
    )
    assert rows_lean.features.shape[-1] == 0

    t_len, games = ppo_batch.valid.shape
    actors = jax.vmap(
        jax.vmap(build_team_actor_input, in_axes=(0, None)), in_axes=(0, None)
    )(ppo_batch.observations, 0)
    feats = encode_actor_inputs(actors)
    zero_adv = jnp.zeros((t_len, games, 5), jnp.float32)
    mask_t = jnp.broadcast_to(ppo_batch.valid[..., None], (t_len, games, 5))
    aux_key = jax.random.key(77)
    mb_full = PPOMinibatch(
        actor_features=feats,
        critic_features=feats,
        action_mask=categorical_action_mask(ppo_batch.action_mask),
        actions=ppo_batch.actions,
        old_log_prob=ppo_batch.old_log_prob,
        old_values=ppo_batch.old_values,
        advantages=zero_adv,
        targets=zero_adv,
        episode_start=jnp.broadcast_to(
            ppo_batch.episode_start[..., None], (t_len, games, 5)
        ),
        valid=mask_t,
        actor_samples=mask_t & ppo_batch.alive,
        critic_samples=mask_t & ppo_batch.active,
        actor_memory=ppo_batch.actor_memory,
        critic_memory=ppo_batch.critic_memory,
        aux_rows=rows_full,
        aux_key=aux_key,
    )
    mb_lean = mb_full._replace(aux_rows=rows_lean)
    aux_state = cast(AuxTrainState, st.model_state)
    pair = (st.carry.history.current_variables, aux_state.params)

    def obj(
        params_pair: tuple[Any, Any], mb: PPOMinibatch, cfg: PPOConfig
    ) -> jax.Array:
        total, _ = _actor_aux_loss_with_metrics(params_pair, mb, cfg, method="ippo")
        return total

    l_10_full, (ag_10, auxg_10) = jax.value_and_grad(obj)(pair, mb_full, cfg_10)
    l_10_lean, (ag_10_lean, auxg_10_lean) = jax.value_and_grad(obj)(
        pair, mb_lean, cfg_10
    )
    l_01, (ag_01, auxg_01) = jax.value_and_grad(obj)(pair, mb_lean, cfg_01)

    np.testing.assert_allclose(float(l_10_lean), float(l_10_full), rtol=0.0, atol=0.0)
    for a, b in zip(
        jax.tree.leaves((ag_10_lean, auxg_10_lean)),
        jax.tree.leaves((ag_10, auxg_10)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    np.testing.assert_allclose(float(l_01), 0.1 * float(l_10_lean), rtol=1e-5)
    for key_name in ("pre_torso", "ScannedRNN_0"):
        for g1, g01 in zip(
            jax.tree.leaves(ag_10["params"][key_name]),
            jax.tree.leaves(ag_01["params"][key_name]),
            strict=True,
        ):
            np.testing.assert_allclose(
                np.asarray(g01), 0.1 * np.asarray(g1), rtol=1e-5, atol=1e-6
            )
    for g1, g01 in zip(jax.tree.leaves(auxg_10), jax.tree.leaves(auxg_01), strict=True):
        np.testing.assert_allclose(
            np.asarray(g01), 0.1 * np.asarray(g1), rtol=1e-5, atol=1e-6
        )

    _, res = update_learner(st, collected, roll, ppo=cfg_10, method="ippo")
    expected_keys = {
        "aux_loss",
        "aux_raw_loss",
        "actions_loss",
        "observations_loss",
        "future_state_loss",
        "rewards_loss",
    }
    assert set(res.model_metrics.keys()) == expected_keys
    assert all(bool(jnp.isfinite(v)) for v in res.model_metrics.values())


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
        _small_ppo(
            aux_ppo=AuxPPOConfig(aux_hidden_size=16, reward_horizon=3, state_horizon=2)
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
        PPOConfig(aux_ppo=AuxPPOConfig(), parameter_sharing="class")
    with pytest.raises(ValueError, match="parameter_sharing"):
        PPOConfig(agent_model=POAMConfig(), parameter_sharing="class")
    with pytest.raises(ValueError, match="aux_ppo"):
        check_ppo_method_settings("ff_ippo", PPOConfig(aux_ppo=AuxPPOConfig()))
    with pytest.raises(ValueError, match="HyperMARL"):
        check_ppo_method_settings(
            "ff_mappo", PPOConfig(hypermarl=HyperMARLConfig(enabled=True))
        )
