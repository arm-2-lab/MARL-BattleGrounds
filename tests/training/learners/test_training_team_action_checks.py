"""Check which Team A choices QMIX, PQN-VDN and PQN-IQL must find legal.

Contracts: without fixed teammates every one of the five slots counts, inactive ones
too; with them, only the learner's own active slots do, so a teammate's illegal or
out-of-range choice passes while the learner's own still fails, also when its number
equals a legal one; padded rows never
count, also when no row is real; and one game with one row works like a batch.
"""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from marl_battlegrounds.core.types import ActionMask
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.training import learner, pqn_learner, qmix_learner

type Choices = dict[int, tuple[int, int, int]]
CHECKS = [qmix_learner.team_actions_legal, pqn_learner.team_actions_legal]


def rollout(
    choices: Choices,
    *,
    owned: tuple[int, ...] | None = None,
    inactive: tuple[int, ...] = (),
    real: int = 2,
    rows: int = 2,
    games: int = 3,
) -> Any:  # noqa: ANN401
    # Legal: move 0 or 2, with target 0 and no Ultimate or target 3 and one.
    shape = (rows, games, 5)
    movement = np.zeros((*shape, 9), bool)
    movement[..., [0, 2]] = True
    joint = np.zeros((*shape, 11, 2), bool)
    joint[..., 0, 0] = joint[..., 3, 1] = True
    heads = np.zeros((3, *shape), np.int32)
    for slot, heads_of_slot in choices.items():
        heads[:, 0, 0, slot] = heads_of_slot
    active = np.ones(shape, bool)
    active[..., list(inactive)] = False
    mine = None
    if owned is not None:
        mine = np.zeros(shape, bool)
        mine[..., list(owned)] = True
    return SimpleNamespace(
        transitions=SimpleNamespace(
            actions=ActorAction(*(jnp.asarray(head) for head in heads)),
            action_mask=ActionMask(
                move_mask=jnp.asarray(movement),
                select_target_mask=jnp.asarray(joint.any(-1)),
                use_ultimate_mask=jnp.asarray(joint.any(-2)),
                select_target_use_ultimate_joint_mask=jnp.asarray(joint),
            ),
            valid=jnp.asarray(np.arange(rows)[:, None] < np.full(games, real)),
            active=jnp.asarray(active),
            learner_active=None if mine is None else jnp.asarray(mine),
        )
    )


LEGAL, WRONG_PAIR, WRONG_MOVE, TOO_LARGE = (2, 3, 1), (0, 3, 0), (1, 0, 0), (9, 0, 0)
# Out of range by one head, yet these encode to the index of a legal choice.
ALIASES = [(1, 11, 0), (3, -11, 0), (0, 2, 3), (2, 4, -1), (-1, 11, 0)]


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("bad", [WRONG_PAIR, WRONG_MOVE, TOO_LARGE, *ALIASES])
def test_only_the_learners_own_choices_must_be_legal(
    check: Callable[[Any], Any], bad: tuple[int, int, int]
) -> None:
    assert bool(check(rollout({0: LEGAL, 4: LEGAL})))
    assert not bool(check(rollout({4: bad})))
    assert bool(check(rollout({4: bad}, owned=(0, 1))))
    assert not bool(check(rollout({1: bad}, owned=(0, 1))))
    assert bool(check(rollout({1: bad}, owned=(0, 1), inactive=(1,))))
    assert not bool(check(rollout({1: bad}, inactive=(1,))))


@pytest.mark.parametrize("check", CHECKS)
def test_padding_and_the_smallest_batch(check: Callable[[Any], Any]) -> None:
    for owned in (None, (0,)):
        assert bool(check(rollout({0: WRONG_MOVE}, owned=owned, real=0)))
        for choice, legal in ((LEGAL, True), (WRONG_MOVE, False)):
            one = rollout({0: choice}, owned=owned, real=1, rows=1, games=1)
            assert bool(check(one)) is legal


def test_both_learners_share_one_check() -> None:
    assert qmix_learner.team_actions_legal is learner.team_actions_legal
    assert pqn_learner.team_actions_legal is learner.team_actions_legal
