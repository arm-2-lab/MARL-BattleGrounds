"""Checks that the JaxMARL learners in hosts/ are the published learners.

Run in .venv-outside, outside the two-stage gate::

    JAX_PLATFORMS=cpu UV_PROJECT_ENVIRONMENT=.venv-outside uv run --no-sync \\
        pytest scripts/paper_experiments/outside_environments/tests

The published scripts are kept unchanged in fixtures/jaxmarl/ (as .py.txt files, with
JaxMARL's license), taken from JaxMARL at commit
200a9bd6df9217e7b30fc1e65337ad11c9de0f51; each is checked against the SHA-256 in
fixtures/jaxmarl/source_manifest.json before it is loaded.

Contracts checked, for each host: recurrent IPPO (ippo_rnn.py), recurrent MAPPO
(mappo_rnn.py), recurrent QMIX (qmix_rnn.py) and recurrent PQN-VDN (pqn_vdn_rnn.py),
the last two through team_rollout.py:

- On SMAX: under the same key, the host on TwoTeamEnv (HeuristicEnemySMAX on the
  settings file's map, its published settings, an empty Team B) and JaxMARL's
  unmodified script give bit-identical training states (weights, optimizer moments,
  target networks and step counts) after 3 updates of 4 games. Games end and units
  die inside every update, so each agent's own done flag, which resets its memory and
  zeroes a Q-learner's input, is exercised; MAPPO's critic reads the world state with
  each agent's one-hot ID. The Q-learners get a small replay buffer and learn from
  the second update (the same small settings for both sides).
- On simple spread: the host and JaxMARL's unmodified particle-game script give the
  same training states to within float32 rounding (1e-6) after 3 updates. The PPO
  hosts' action mask subtracts zero there, and MAPPO's critic reads every agent's
  observation joined, with no ID.
- Against an opponent: in simple world comm, the four chasers train for 3 updates
  against a random opponent, with finite losses and no win rate (the game has none),
  and a second call with a new key compiles nothing new.
- An opponent for an empty Team B, and a missing one for a full Team B, are refused.
"""

import hashlib
import importlib.util
import json
from collections.abc import Callable
from copy import deepcopy
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxmarl.environments import smax
from jaxmarl.environments.mpe.simple_spread import SimpleSpreadMPE
from jaxmarl.environments.multi_agent_env import MultiAgentEnv, State
from jaxmarl.environments.smax.heuristic_enemy_smax_env import (
    State as HeuristicState,
)
from omegaconf import OmegaConf
from scripts.paper_experiments.outside_environments.hosts import (
    ippo_rnn,
    mappo_rnn,
    pqn_vdn_rnn,
    qmix_rnn,
)
from scripts.paper_experiments.outside_environments.two_team import (
    Opponent,
    TwoTeamEnv,
)
from scripts.paper_experiments.outside_environments.world_comm import (
    make_world_comm,
)

HOSTS = Path(__file__).resolve().parent.parent / "hosts"
PUBLISHED = Path(__file__).resolve().parent / "fixtures" / "jaxmarl"
UPDATES = 3


type Output = dict[str, Any]


class Learner(NamedTuple):
    make_train: Any  # JaxMARL's learners are untyped
    smax_script: str
    smax_settings: str
    particle_script: str
    particle_settings: str
    test_settings: dict[str, Any]  # the same small settings for both sides
    builds_its_game: bool  # the PPO scripts build their game; the Q-learners take one
    training_state: Callable[[Output], object]


def _ppo_state(out: Output) -> object:
    return out["runner_state"][0][0]


def _q_state(out: Output) -> object:
    return out["runner_state"][0]


SMALL_Q = {"TEST_NUM_ENVS": 8, "TEST_INTERVAL": 0.5, "WANDB_MODE": "disabled"}
LEARNERS = {
    "ippo": Learner(
        ippo_rnn.make_train,
        "baselines/IPPO/ippo_rnn_smax.py",
        "ippo_rnn_smax.yaml",
        "baselines/IPPO/ippo_rnn_mpe.py",
        "ippo_rnn_mpe.yaml",
        {},
        True,
        _ppo_state,
    ),
    "mappo": Learner(
        mappo_rnn.make_train,
        "baselines/MAPPO/mappo_rnn_smax.py",
        "mappo_homogenous_rnn_smax.yaml",
        "baselines/MAPPO/mappo_rnn_mpe.py",
        "mappo_homogenous_rnn_mpe.yaml",
        {},
        True,
        _ppo_state,
    ),
    "qmix": Learner(
        qmix_rnn.make_train,
        "baselines/QLearning/qmix_rnn.py",
        "ql_rnn_smax.yaml",
        "baselines/QLearning/qmix_rnn.py",
        "ql_rnn_mpe.yaml",
        {
            **SMALL_Q,
            "BUFFER_SIZE": 32,
            "BUFFER_BATCH_SIZE": 2,
            "LEARNING_STARTS": 0,
            "TARGET_UPDATE_INTERVAL": 2,
        },
        False,
        _q_state,
    ),
    "pqn_vdn": Learner(
        pqn_vdn_rnn.make_train,
        "baselines/QLearning/pqn_vdn_rnn.py",
        "pqn_vdn_rnn_smax.yaml",
        "baselines/QLearning/pqn_vdn_rnn.py",
        "pqn_vdn_rnn_mpe.yaml",
        {**SMALL_Q, "NUM_MINIBATCHES": 2},
        False,
        _q_state,
    ),
}


def _settings(learner: Learner, name: str) -> dict[str, Any]:
    config = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(HOSTS / "config" / name), resolve=False),
    )
    config.update(NUM_ENVS=4, TOTAL_TIMESTEPS=4 * config["NUM_STEPS"] * UPDATES)
    config.update(learner.test_settings)
    return config


def _no_log(*args: object, **kwargs: object) -> None:
    del args, kwargs


def _published(relative: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = PUBLISHED / f"{relative}.txt"
    manifest = json.loads((PUBLISHED / "source_manifest.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["files"][relative]
    name = Path(relative).stem + "_published"
    spec = importlib.util.spec_from_loader(name, SourceFileLoader(name, str(path)))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.wandb, "log", _no_log)
    return module


def _train(make_train: object, *args: object) -> Output:
    build = cast(Any, make_train)
    return cast(Output, jax.jit(build(*args))(jax.random.PRNGKey(0)))


def _train_published(
    learner: Learner, published: ModuleType, config: dict[str, Any]
) -> Output:
    if learner.builds_its_game:
        return _train(published.make_train, deepcopy(config))
    game, _ = published.env_from_config(deepcopy(config))
    return _train(published.make_train, deepcopy(config), game)


def _leaves(learner: Learner, out: Output) -> list[np.ndarray]:
    return [np.asarray(leaf) for leaf in jax.tree.leaves(learner.training_state(out))]


def _agents(env: MultiAgentEnv) -> list[str]:
    return env.agents


def _heuristic_smax(config: dict[str, Any]) -> TwoTeamEnv:
    scenario = smax.map_name_to_scenario(config["MAP_NAME"])
    game = smax.HeuristicEnemySMAX(scenario=scenario, **config["ENV_KWARGS"])
    allies = len(_agents(game))

    def alive(state: State) -> jax.Array:
        return cast(HeuristicState, state).state.unit_alive[:allies]

    def outcome(state: State) -> jax.Array:
        units = cast(HeuristicState, state).state.unit_alive
        a_lives, b_lives = units[:allies].any(), units[allies:].any()
        return jnp.where(a_lives & ~b_lives, 1, jnp.where(b_lives & ~a_lives, -1, 0))

    return TwoTeamEnv(
        game,
        _agents(game),
        [],
        global_state=lambda obs, state: obs["world_state"],
        team_reward=lambda reward: reward[0],
        alive=alive,
        outcome=outcome,
    )


def _simple_spread() -> TwoTeamEnv:
    game = SimpleSpreadMPE()
    return TwoTeamEnv(game, _agents(game), [])


def _random_opponent() -> Opponent:
    def act(
        params: None,
        carry: tuple[()],
        obs_b: jax.Array,
        avail_b: jax.Array,
        done: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, tuple[()]]:
        del params, obs_b, done
        logits = jnp.where(avail_b, 0.0, -1e10)
        return jax.random.categorical(key, logits).astype(jnp.int32), carry

    return Opponent(act=act, init_carry=())


@pytest.mark.parametrize("name", sorted(LEARNERS))
def test_on_smax_the_host_is_the_published_script(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    learner = LEARNERS[name]
    published = _published(learner.smax_script, monkeypatch)
    config = _settings(learner, learner.smax_settings)
    theirs = _train_published(learner, published, config)
    ours = _train(learner.make_train, deepcopy(config), _heuristic_smax(config))
    for a, b in zip(_leaves(learner, theirs), _leaves(learner, ours), strict=True):
        np.testing.assert_array_equal(a, b)
    metrics = ours["metrics"]
    assert int(metrics["episodes"].min()) > 0
    if "grad_steps" in metrics:  # the Q-learners learned, not only collected
        assert int(metrics["grad_steps"][-1]) > 0


@pytest.mark.parametrize("name", sorted(LEARNERS))
def test_on_simple_spread_the_host_matches_the_particle_script(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    learner = LEARNERS[name]
    published = _published(learner.particle_script, monkeypatch)
    config = _settings(learner, learner.particle_settings)
    theirs = _train_published(learner, published, config)
    ours = _train(learner.make_train, deepcopy(config), _simple_spread())
    for a, b in zip(_leaves(learner, theirs), _leaves(learner, ours), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", sorted(LEARNERS))
def test_the_host_trains_against_an_opponent_and_compiles_once(name: str) -> None:
    learner = LEARNERS[name]
    config = _settings(learner, learner.particle_settings)
    opponent = _random_opponent()
    train = jax.jit(learner.make_train(deepcopy(config), make_world_comm(), opponent))
    metrics = cast(Output, train(jax.random.PRNGKey(1)))["metrics"]
    train(jax.random.PRNGKey(2))
    loss = np.asarray(metrics["total_loss" if "total_loss" in metrics else "loss"])
    assert loss.shape == (UPDATES,)
    assert np.isfinite(loss).all()
    assert not {"win_rate", "returned_won_episode"} & set(metrics)
    assert train._cache_size() == 1  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("name", sorted(LEARNERS))
def test_the_host_refuses_a_mismatched_opponent(name: str) -> None:
    learner = LEARNERS[name]
    config = _settings(learner, learner.particle_settings)
    with pytest.raises(ValueError, match="exactly when Team B has agents"):
        learner.make_train(deepcopy(config), make_world_comm())
    with pytest.raises(ValueError, match="exactly when Team B has agents"):
        learner.make_train(deepcopy(config), _simple_spread(), _random_opponent())
