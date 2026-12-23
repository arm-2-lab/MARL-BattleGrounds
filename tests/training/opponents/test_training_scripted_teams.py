"""Check that runs with the built-in scripted teams train, save, load and go on.

The route tables of these teams hold infinities, which mean "no path". Contracts: with
all four teams both as opponents and as fixed partners, a PPO, a QMIX and a PQN-VDN run
save learner checkpoints, and a child loads the last one, trains and saves again; a NaN
in a frozen team's variables and an infinity anywhere else are still refused.
"""

# pyright: reportPrivateUsage=false
from pathlib import Path
from typing import Any, NamedTuple

import jax.numpy as jnp
import pytest
from tests.helpers.training_continuation_helpers import fixed_source

from marl_battlegrounds.baselines.ppo import PPOConfig
from marl_battlegrounds.baselines.pqn import PQNConfig
from marl_battlegrounds.baselines.qmix import QMIXConfig
from marl_battlegrounds.training import extend_training, train
from marl_battlegrounds.training.config import TrainConfig
from marl_battlegrounds.training.learner import _saved_numbers_valid

TEAMS = {
    name: 0.25 for name in ("tdm-alpha-v2", "tdm-beta-v2", "tdm-gamma-v2", "tdm-delta")
}
METHODS: dict[str, dict[str, Any]] = {
    "ff_ippo": {"ppo": PPOConfig(rollout_length=2, epochs=1)},
    "qmix": {
        "qmix": QMIXConfig(
            rollout_length=2,
            buffer_size=4,
            min_buffer_size=2,
            sample_sequence_length=2,
            sample_batch_size=2,
            epochs=1,
            eps_min=1.0,
        )
    },
    "pqn_vdn": {
        "pqn": PQNConfig(
            rollout_length=2,
            memory_window=1,
            epochs=1,
            num_minibatches=1,
            lr_linear_decay=False,
            eps_start=1.0,
            eps_finish=1.0,
        )
    },
}


@pytest.mark.parametrize("method", METHODS)
def test_a_run_with_the_scripted_teams_saves_and_goes_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: Any,  # noqa: ANN401
) -> None:
    fixed_source(monkeypatch, method)
    config = TrainConfig(
        method=method,
        num_envs=4,
        total_env_steps=16,
        keep_past=0,
        checkpoint_interval_updates=1,
        metrics="none",
        verbose=False,
        **METHODS[method],
        opponents=TEAMS,
        partners=TEAMS,
        learner_slots=(0, 1, 2),
    )
    run = train(config, output_dir=tmp_path / "run")
    assert run.completed_env_steps == 16
    child = extend_training(
        run.final_checkpoint, additional_env_steps=8, output_dir=tmp_path / "child"
    )
    assert child.completed_env_steps == 24


class Carry(NamedTuple):
    observations: Any = ()
    pinned_opponent: Any = ()
    partner_values: Any = ()
    frozen_host_values: Any = ()


class State(NamedTuple):
    carry: Carry
    weights: Any = ()


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
def test_only_a_frozen_method_may_hold_infinities(dtype: Any) -> None:  # noqa: ANN401
    fine, endless, broken = (
        jnp.asarray([1, value], dtype) for value in (2, jnp.inf, jnp.nan)
    )
    assert _saved_numbers_valid(State(Carry(), fine))
    for name in ("pinned_opponent", "partner_values", "frozen_host_values"):
        assert _saved_numbers_valid(State(Carry(**{name: (-endless,)}), fine))
        assert not _saved_numbers_valid(State(Carry(**{name: (endless, broken)}), fine))
        assert _saved_numbers_valid(State(Carry(**{name: (endless,)}), fine))
        assert not _saved_numbers_valid(State(Carry(**{name: (broken,)}), fine))
    for value in (endless, broken):
        assert not _saved_numbers_valid(State(Carry(observations=value), fine))
        assert not _saved_numbers_valid(State(Carry(), value))
