"""Check that the learners keep their dtypes with JAX's x64 mode on.

With ``jax.enable_x64(True)``, each learner's traced update, from a state built
with x64 off, has the same dtypes as with x64 off, leaf for leaf: PPO-family methods
(MAPPO, IPPO, HAPPO, TarMAC and the feedforward variants, with grouped
parameters, agent-specific critics, value normalization, two minibatches, MIX,
POAM, BM-POAM and HyperMARL), PQN-VDN and PQN-IQL under every parameter sharing
and normalization, and QMIX with hard and soft target updates under every
parameter sharing. One MAPPO, one PQN-VDN and one QMIX learner also compile and
run their first updates with x64 on, from rollouts collected with x64 off, keep
their dtypes, and perform the last update without failure.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, cast

import jax
import pytest

from marl_battlegrounds.baselines import ppo, pqn, qmix
from marl_battlegrounds.baselines.agent_models import (
    BMPOAMConfig,
    HyperMARLConfig,
    MIXConfig,
    POAMConfig,
)
from marl_battlegrounds.training import (
    PreparedTrainingContent,
    learner,
    make_training_schedule,
    pqn_learner,
    prepare_training_content,
    qmix_learner,
    scan_training_rollout,
)

type Tree = Any
type Case = tuple[Callable[[], tuple[Tree, Tree]], Callable[..., Tree]]

MIX = MIXConfig(
    model_hidden_size=16, embedding_size=8, state_horizon=1, reward_horizon=1
)
HYPER = HyperMARLConfig(enabled=True, hypernet_hidden_dims=(8,))
PPO_CASES: dict[str, tuple[str, dict[str, Any]]] = {
    "mappo": ("mappo", {}),
    "ippo-class": ("ippo", {"parameter_sharing": "class"}),
    "happo-none-agent-state": (
        "happo",
        {"parameter_sharing": "none", "agent_specific_state": True},
    ),
    "tarmac": ("tarmac", {}),
    "ff-mappo-two-minibatches": ("ff_mappo", {"minibatches": 2}),
    "mappo-value-normalization": ("mappo", {"value_normalization": True}),
    "ippo-mix-two-minibatches": ("ippo", {"agent_model": MIX, "minibatches": 2}),
    "mappo-bm-poam": (
        "mappo",
        {
            "agent_model": POAMConfig(),
            "bm_poam": BMPOAMConfig(shaped_reward_coef=0.1, shapley_loss_coef=0.1),
            "critic_use_uncontrolled": True,
        },
    ),
    "ippo-hypermarl": ("ippo", {"hypermarl": HYPER}),
    "mappo-hypermarl-poam": (
        "mappo",
        {"hypermarl": HYPER, "agent_model": POAMConfig()},
    ),
}
PQN_CASES = [
    (independent, sharing, normalization)
    for independent in (False, True)
    for sharing in ("all", "class", "none")
    for normalization in ("batch_norm", "layer_norm", "all_layer_norm")
]
QMIX_CASES = [
    (sharing, hard) for sharing in ("all", "class", "none") for hard in (True, False)
]


@pytest.fixture(scope="module")
def prepared() -> PreparedTrainingContent:
    return prepare_training_content()


def _options(prepared: PreparedTrainingContent) -> dict[str, Any]:
    schedule = make_training_schedule(
        total_env_steps=40,
        num_envs=2,
        curriculum=[
            {
                "share": 1.0,
                "maps": [0],
                "rosters": {
                    "system": ["mage", "priest"],
                    "opponent": ["warrior", "hunter"],
                },
            }
        ],
    )
    return {
        "schedule": schedule,
        "seed": 42,
        "prepared": prepared,
        "metrics": "none",
        "keep_past": 1,
        "history_capture_capacity": 2,
    }


def _ppo(
    prepared: PreparedTrainingContent, method: str, settings: dict[str, Any]
) -> Case:
    base: dict[str, Any] = {
        "rollout_length": 2,
        "epochs": 1,
        "minibatches": 1,
        "groups": 1,
    }
    config = ppo.PPOConfig(**(base | settings))
    return (
        partial(learner.init_learner, **_options(prepared), ppo=config, method=method),
        partial(learner.update_learner, ppo=config, method=method),
    )


def _pqn(
    prepared: PreparedTrainingContent,
    independent: bool,
    sharing: str,
    normalization: str,
) -> Case:
    config = pqn.PQNConfig(
        rollout_length=2,
        memory_window=1,
        epochs=1,
        num_minibatches=1,
        parameter_sharing=sharing,
        normalization=normalization,
    )
    return (
        partial(
            pqn_learner.init_pqn_learner,
            **_options(prepared),
            pqn=config,
            independent=independent,
        ),
        partial(
            pqn_learner.update_pqn_learner,
            pqn=config,
            independent=independent,
            planned_learning_blocks=pqn.pqn_planned_learning_blocks(20, config),
        ),
    )


def _qmix(prepared: PreparedTrainingContent, sharing: str, hard: bool) -> Case:
    config = qmix.QMIXConfig(
        rollout_length=2,
        buffer_size=4,
        min_buffer_size=2,
        sample_sequence_length=2,
        sample_batch_size=2,
        epochs=1,
        parameter_sharing=sharing,
        hard_update=hard,
    )
    return (
        partial(qmix_learner.init_qmix_learner, **_options(prepared), qmix=config),
        partial(qmix_learner.update_qmix_learner, qmix=config),
    )


def _dtypes(tree: Tree) -> list[tuple[str, str]]:
    return [
        (jax.tree_util.keystr(path), str(leaf.dtype))
        for path, leaf in cast(
            list[tuple[Any, Any]], jax.tree_util.tree_leaves_with_path(tree)
        )
    ]


def _check_types(case: Case) -> None:
    build, update = case
    collection, state = build()
    carry, rollout = jax.eval_shape(
        partial(scan_training_rollout, collection, length=2), state.carry
    )
    narrow = jax.eval_shape(update, state, carry, rollout)
    with jax.enable_x64(True):
        wide = jax.eval_shape(update, state, carry, rollout)
    assert _dtypes(wide) == _dtypes(narrow)


@pytest.mark.parametrize("name", list(PPO_CASES))
def test_ppo_family_learners_keep_their_dtypes_with_x64_on(
    prepared: PreparedTrainingContent, name: str
) -> None:
    _check_types(_ppo(prepared, *PPO_CASES[name]))


@pytest.mark.parametrize(("independent", "sharing", "normalization"), PQN_CASES)
def test_pqn_learners_keep_their_dtypes_with_x64_on(
    prepared: PreparedTrainingContent,
    independent: bool,
    sharing: str,
    normalization: str,
) -> None:
    _check_types(_pqn(prepared, independent, sharing, normalization))


@pytest.mark.parametrize(("sharing", "hard"), QMIX_CASES)
def test_qmix_learners_keep_their_dtypes_with_x64_on(
    prepared: PreparedTrainingContent, sharing: str, hard: bool
) -> None:
    _check_types(_qmix(prepared, sharing, hard))


@pytest.mark.parametrize("family", ["mappo", "pqn_vdn", "qmix"])
def test_one_update_of_each_learner_runs_with_x64_on(
    prepared: PreparedTrainingContent, family: str
) -> None:
    build, update = {
        "mappo": lambda: _ppo(prepared, "mappo", {}),
        "pqn_vdn": lambda: _pqn(prepared, False, "all", "batch_norm"),
        "qmix": lambda: _qmix(prepared, "all", False),
    }[family]()
    collection, state = build()
    # PQN's second block refills only rollout_length - memory_window rounds.
    lengths = (2, 1, 2) if family == "pqn_vdn" else (2, 2)
    scans = {
        length: cast(
            Callable[[Tree], tuple[Tree, Tree]],
            jax.jit(partial(scan_training_rollout, collection, length=length)),
        )
        for length in set(lengths)
    }
    step = cast(Callable[[Tree, Tree, Tree], tuple[Tree, Tree]], jax.jit(update))
    narrow = jax.eval_shape(update, state, *jax.eval_shape(scans[2], state.carry))
    result: Tree = None
    for length in lengths:
        carry, rollout = scans[length](state.carry)
        with jax.enable_x64(True):
            state, result = step(state, carry, rollout)
    assert _dtypes((state, result)) == _dtypes(narrow)
    assert bool(result.performed)
    assert not bool(result.failed)
