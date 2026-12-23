"""Play the paper's scenario games, teammate swaps and message tests.

    XLA_FLAGS=--xla_gpu_deterministic_ops=true \\
        python scripts/paper_experiments/tdm_baselines/extra_games.py \\
        scenarios FIELD OUTPUT --part 1/2

``scenarios`` plays every trained team, and random legal actions under ten seeds, as
Team A in all eight endgame scenarios, 256 games each. ``strangers`` gives one class of
each trained team to an agent from another run: first the next run of the same method,
then a run of another method whose round-robin margin is closest. Each team, whole and
with each stranger in each class, plays the same 100 starts against one team of every
method. Two TarMAC runs in one team exchange messages; an agent of another method in a
TarMAC team sends and reads none.

``messages`` plays TarMAC's teams against every team of the methods in
MESSAGE_OPPONENTS, from the round robin's starts, with four kinds of messages:
``as-trained``; only each agent's ``own``; for each agent the ``shuffled`` message of
the same class in another game; and none at all, ``off``.

make_field.py writes FIELD. ``strangers`` also reads the round robin's
``pairings.csv``, from this folder's ``results/`` unless --pairings names another.
Every job is saved in its own folder under OUTPUT, so a stopped run starts again at
its first unfinished job, and several processes can share the work with --part.
On a GPU the script refuses to start without XLA's deterministic mode, which makes
games repeatable on the same card model. It scores nothing: collect_games.py does.
"""

import argparse
import functools
import itertools
import json
import os
import shutil
import time
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from collect_games import (
    MESSAGE_OPPONENTS,
    MESSAGES,
    RANDOM_RUNS,
    SCENARIO_GAMES,
    read_pairings,
    run_margins,
)
from flax import linen as nn
from round_robin import DETERMINISTIC, GAMES, MAPS, NUM_ENVS, Team, read_field, share
from scipy import optimize  # pyright: ignore[reportMissingTypeStubs]

import marl_battlegrounds as marl_bgs
from marl_battlegrounds.baselines import ppo

CLASSES = ("Mage", "Warrior", "Hunter", "Rogue", "Priest")
SCENARIO_SEED = 20261006
# For these methods the ten matched strangers are ten different runs. The margins of the
# other four have few close neighbors, so each of their hosts takes the closest run.
ONE_TO_ONE = ("ff_ippo", "ff_mappo", "ippo", "mappo", "qmix")

Job = dict[str, Any]
Play = Callable[[Any, Any, marl_bgs.SystemInput, jax.Array], marl_bgs.SystemOutput]


def choose_strangers(
    teams: list[Team], margins: dict[str, float]
) -> dict[str, tuple[str, str]]:
    """Choose each host's two strangers from the round robin's margins.

    Parameters
    ----------
    teams : list of Team
        The field.
    margins : dict of str to float
        Each team's round-robin margin.

    Returns
    -------
    dict of str to (str, str)
        For each team, the next run of its own method and the run of another method
        whose margin is closest to that run's. TarMAC agents never join a team of
        another method, because its agents would send them no messages.
    """
    methods = {team.name: team.method for team in teams}
    pairs: dict[str, tuple[str, str]] = {}
    for method in dict.fromkeys(methods.values()):
        hosts = sorted(name for name in methods if methods[name] == method)
        same = hosts[1:] + hosts[:1]
        others = sorted(n for n in methods if methods[n] not in (method, "tarmac"))
        gaps = np.abs(
            np.subtract.outer(
                [margins[name] for name in same], [margins[name] for name in others]
            )
        )
        if method in ONE_TO_ONE:
            columns: list[int] = (
                cast(Any, optimize).linear_sum_assignment(gaps)[1].tolist()
            )
        else:
            columns = gaps.argmin(1).tolist()
        for host, near, column in zip(hosts, same, columns, strict=True):
            pairs[host] = (near, others[column])
    return pairs


def choose_opponents(
    teams: list[Team], margins: dict[str, float], taken: set[str]
) -> list[str]:
    """Choose one middle opponent per method: its 5th best run, else its 6th or 4th.

    Every method needs at least six runs.

    Parameters
    ----------
    teams : list of Team
        The field.
    margins : dict of str to float
        Each team's round-robin margin.
    taken : set of str
        The host and its strangers, which cannot also be opponents.

    Returns
    -------
    list of str
        One team name per method, in field order.
    """
    chosen: list[str] = []
    for method in dict.fromkeys(team.method for team in teams):
        names = [team.name for team in teams if team.method == method]
        ranked = sorted(names, key=lambda name: (-margins[name], name))
        chosen.append(
            next(ranked[place] for place in (4, 5, 3) if ranked[place] not in taken)
        )
    return chosen


def scenario_jobs(teams: list[Team]) -> list[Job]:
    """List the scenario games: every trained team, then random play's ten seeds."""
    jobs: list[Job] = [
        {"id": team.name, "team": team.reference, "seed": SCENARIO_SEED}
        for team in teams
    ]
    return jobs + [
        {"id": f"random-{seed}", "team": "random", "seed": seed}
        for seed in range(SCENARIO_SEED, SCENARIO_SEED + RANDOM_RUNS)
    ]


def stranger_jobs(teams: list[Team], margins: dict[str, float]) -> list[Job]:
    """List the swap games of every host.

    Parameters
    ----------
    teams : list of Team
        The field.
    margins : dict of str to float
        Each trained team's round-robin margin.

    Returns
    -------
    list of dict
        For each host and opponent, the whole team and then each stranger in each
        class. Jobs of one host and opponent share a seed, so they play the same
        starts and can be compared game by game. ``exchange`` marks a stranger that
        exchanges messages with its host.
    """
    reference = {team.name: team.reference for team in teams}
    method = {team.name: team.method for team in teams}
    jobs: list[Job] = []
    for host, (same, other) in choose_strangers(teams, margins).items():
        for rival in choose_opponents(teams, margins, {host, same, other}):
            meeting: Job = {
                "team": reference[host],
                "opponent": reference[rival],
                "seed": zlib.crc32(f"{host}--{rival}".encode()),
            }
            jobs.append({"id": f"{host}--{rival}--intact", **meeting})
            jobs += [
                {
                    "id": f"{host}--{rival}--{arm}--{name}",
                    **meeting,
                    "stranger": reference[stranger],
                    "class": name,
                    "exchange": method[stranger] == "tarmac",
                }
                for arm, stranger in (("same", same), ("other", other))
                for name in CLASSES
            ]
    return jobs


def message_jobs(teams: list[Team]) -> list[Job]:
    """List TarMAC's games with each kind of messages.

    Parameters
    ----------
    teams : list of Team
        The field, in the order that the round robin used.

    Returns
    -------
    list of dict
        For each TarMAC team, each team of the methods in MESSAGE_OPPONENTS and each
        entry of MESSAGES, one job with the round robin's sides and seed, so all four
        kinds play the same starts.
    """
    jobs: list[Job] = []
    for arm in MESSAGES:
        for first, second in itertools.combinations(teams, 2):
            methods = {first.method, second.method}
            if "tarmac" not in methods or not methods & set(MESSAGE_OPPONENTS):
                continue
            side = "team" if first.method == "tarmac" else "opponent"
            jobs.append(
                {
                    "id": f"{first.name}--{second.name}--{arm}",
                    "team": first.reference,
                    "opponent": second.reference,
                    "seed": zlib.crc32(f"{first.name}--{second.name}".encode()),
                    f"{side}_messages": arm,
                }
            )
    return jobs


def donor_games(running: jax.Array, alive: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Choose the game whose message each agent reads when messages are shuffled.

    Parameters
    ----------
    running : Array
        Bool (E,): the games of the batch that still run. Games 2k and 2k+1 are a pair
        that shares its start.
    alive : Array
        Bool (E,5): the living agents that read messages, one class per slot.

    Returns
    -------
    donor, found : tuple of Array
        Int (E,5), the next game of the batch, wrapping around, that still runs, is of
        another pair and has the same class alive; and bool (E,5), whether one exists.
    """
    games = jnp.arange(len(running))
    if len(games) < 2:
        return jnp.zeros_like(alive, int), jnp.zeros_like(alive)
    order = (games[:, None] + games[None, 1:]) % len(games)
    fits = (running[:, None] & alive)[order]
    fits &= (order // 2 != games[:, None] // 2)[..., None]
    first = jnp.argmax(fits, axis=1)
    return jnp.take_along_axis(order, first, axis=1), fits.any(axis=1)


@functools.cache
def change_messages(play_tarmac: Play, arm: str) -> Play:
    """Wrap a TarMAC team's play so that its agents hear something else.

    Parameters
    ----------
    play_tarmac : callable
        The ``apply`` of a TarMAC System. Its trained weights and its choice of
        actions stay as they are.
    arm : {"own", "shuffled", "off"}
        "own" and "off" change which teammates' messages count in every round of
        messages: only the agent's own, or none. "shuffled" replaces the message that
        a living agent ends up with by the one from ``donor_games``, or by zeros when
        there is no such game.

    Returns
    -------
    callable
        The new ``apply``. Cached, so teams that share a program still share one. With
        "shuffled", every game must keep its place in the batch.

    Raises
    ------
    ValueError
        ``arm`` is not one of the three.
    RuntimeError
        Raised at the first call when the team is not a TarMAC team.
    """
    if arm not in ("own", "shuffled", "off"):
        raise ValueError(f"unknown kind of messages: {arm}")

    def play_changed(
        variables: object, memory: object, inputs: marl_bgs.SystemInput, keys: jax.Array
    ) -> marl_bgs.SystemOutput:
        """Play one tick with the changed messages."""
        flags = inputs.actors.observation.spawn_lifecycle.alive_mask_by_agent_by_team
        slots = jnp.arange(5)
        alive = flags[:, slots, 0, slots] & inputs.active_mask
        # Nobody reads messages on a game's first tick.
        alive &= ~inputs.episode_start[:, None]
        donor, found = donor_games(inputs.valid, alive)
        changed: list[str] = []

        def intercept(
            call: Callable[..., object],
            arguments: tuple[Any, ...],
            named: dict[str, Any],
            context: nn.module.InterceptorContext,
        ) -> object:
            """Change what the message rounds, or the memory cell after them, read."""
            module = context.module
            if context.method_name != "__call__":
                return call(*arguments, **named)
            if arm != "shuffled" and isinstance(module, ppo.TarMACRNN):
                changed.append(arm)
                state, (features, resets, valid, senders) = arguments
                heard = jnp.eye(5, dtype=bool) & (arm == "own")
                arguments = (state, (features, resets, valid, senders & heard))
            elif arm == "shuffled" and isinstance(module, nn.GRUCell):
                changed.append(arm)
                state, joined = arguments
                message = joined[..., -ppo.TARMAC_VALUE_SIZE :]
                other = jnp.take_along_axis(message, donor[..., None], axis=0)
                other = jnp.where(found[..., None], other, 0.0)
                message = jnp.where(alive[..., None], other, message)
                kept = joined[..., : -ppo.TARMAC_VALUE_SIZE]
                arguments = (state, jnp.concatenate([kept, message], axis=-1))
            return call(*arguments, **named)

        with nn.intercept_methods(intercept):
            output = play_tarmac(variables, memory, inputs, keys)
        if not changed:
            raise RuntimeError("Only a TarMAC team has messages to change")
        return output

    return play_changed


@functools.cache
def load(
    reference: str, messages: str | None = None
) -> marl_bgs.System | marl_bgs.Policy:
    """Load one team once per process, with its messages changed when asked."""
    if messages in (None, "as-trained"):
        return marl_bgs.load_method(reference)
    team = cast(marl_bgs.System, load(reference))
    return marl_bgs.System(
        f"{team.name}, {messages} messages",
        change_messages(team.apply, messages),
        variables=team.variables,
        init=team.init,
    )


@functools.cache
def exchange_messages(play_tarmac: Play) -> Play:
    """Let the agents of two TarMAC runs play in one team and exchange messages.

    ``marl_bgs.team`` would leave the stranger out, because a TarMAC agent hears only
    the slots that its own network controls. Here every agent writes, weighs and reads
    messages with its own run's weights, in every round.

    Parameters
    ----------
    play_tarmac : callable
        The ``apply`` that both TarMAC Systems share.

    Returns
    -------
    callable
        The team's ``apply``. Its variables are the two runs' variables, stacked on a
        new first axis, and a bool (5,) that marks the second run's slot.

    Raises
    ------
    RuntimeError
        Raised at the first call when the teams are not TarMAC teams.
    """

    def play_joined(
        variables: tuple[object, jax.Array],
        memory: object,
        inputs: marl_bgs.SystemInput,
        keys: jax.Array,
    ) -> marl_bgs.SystemOutput:
        """Play one tick, each agent with its own run's weights."""
        runs, joins = variables
        exchanged: list[str] = []

        def choose(both: jax.Array) -> jax.Array:
            """Keep each slot's own run from values shaped (2,E,5,...)."""
            slot = joins.reshape(5, *[1] * (both.ndim - 3))
            return jnp.where(slot, both[1], both[0])

        def intercept(
            call: Callable[..., Any],
            arguments: tuple[Any, ...],
            named: dict[str, Any],
            context: nn.module.InterceptorContext,
        ) -> object:
            """Give both runs the keys and values that each sender's own run writes."""
            output = call(*arguments, **named)
            layer = context.module
            if (
                context.method_name == "__call__"
                and isinstance(layer, nn.Dense)
                and layer.name in ("key", "value")
            ):
                exchanged.append(layer.name)
                return choose(cast(jax.Array, jax.lax.all_gather(output, "run")))
            return output

        play_both = jax.vmap(
            play_tarmac, in_axes=(0, None, None, None), axis_name="run"
        )
        with nn.intercept_methods(intercept):
            both = play_both(runs, memory, inputs, keys)
        if not exchanged:
            raise RuntimeError("Only TarMAC teams have messages to exchange")
        return marl_bgs.SystemOutput(
            jax.tree.map(choose, both.actions),
            choose(cast(jax.Array, both.next_memory)),
        )

    return play_joined


def stack_runs(first: jax.Array, second: jax.Array) -> jax.Array:
    """Stack the same weights of two runs on a new first axis."""
    return jnp.stack([first, second])


@functools.cache
def seat(
    host: str, stranger: str, name: str, exchange: bool
) -> marl_bgs.System | marl_bgs.Policy:
    """Build the host's team with its agent of class ``name`` played by the stranger.

    With ``exchange``, both are TarMAC runs and all five agents exchange messages.
    """
    if exchange:
        first, second = (cast(marl_bgs.System, load(run)) for run in (host, stranger))
        if first.apply is not second.apply:
            raise ValueError(f"{host} and {stranger} do not share one program")
        runs: object = jax.tree.map(stack_runs, first.variables, second.variables)
        return marl_bgs.System(
            f"{first.name} with {name} from {second.name}",
            exchange_messages(first.apply),
            variables=(runs, jnp.arange(5) == CLASSES.index(name)),
            init=first.init,
        )
    others = [other for other in CLASSES if other != name]
    return marl_bgs.team(load(host), load(stranger), slots=[others, [name]])


def play(job: Job, folder: Path) -> None:
    """Play and save one job; ``folder``/job.json marks it finished.

    Parameters
    ----------
    job : dict
        One entry of ``scenario_jobs``, ``stranger_jobs`` or ``message_jobs``. A job
        without an ``opponent`` plays the eight scenarios.
    folder : Path
        The job's own folder. What an unfinished earlier try left there is deleted.

    Raises
    ------
    RuntimeError
        The evaluation did not finish every game.
    """
    shutil.rmtree(folder, ignore_errors=True)
    if "stranger" in job:
        team = seat(job["team"], job["stranger"], job["class"], job["exchange"])
    else:
        team = load(job["team"], job.get("team_messages"))
    if "opponent" in job:
        games = GAMES
        messages = {"team_messages", "opponent_messages"} & set(job)
        results = [
            marl_bgs.evaluate(
                team,
                load(job["opponent"], job.get("opponent_messages")),
                num_episodes=games,
                maps=MAPS,
                seed=job["seed"],
                num_envs=NUM_ENVS,
                keep_batch_size=True,
                metrics="full" if messages else "priority",
                output_dir=folder,
            )
        ]
    else:
        games = SCENARIO_GAMES
        results = marl_bgs.evaluate_scenarios(
            team,
            scenario_ids=range(1, 9),
            num_episodes=games,
            seed=job["seed"],
            num_envs=NUM_ENVS,
            metrics="full",
            output_dir=folder,
        )
    if any(len(result.episodes) != games for result in results):
        raise RuntimeError(f"{job['id']} did not finish every game")
    partial = folder / "job.json.partial"
    partial.write_text(json.dumps(job, indent=1) + "\n")
    partial.rename(folder / "job.json")


def main() -> None:
    """Play this process's share of the chosen games, one PROGRESS line per job."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("games", choices=("scenarios", "strangers", "messages"))
    parser.add_argument("field", type=Path, help="the field file")
    parser.add_argument("output", type=Path, help="folder for the jobs' records")
    parser.add_argument("--part", default="1/1", help="share K of N, as K/N")
    parser.add_argument(
        "--pairings",
        type=Path,
        default=Path(__file__).parent / "results" / "pairings.csv",
        help="the round robin's table, for strangers",
    )
    options = parser.parse_args()
    if jax.default_backend() == "gpu" and DETERMINISTIC not in os.environ.get(
        "XLA_FLAGS", ""
    ):
        raise SystemExit(f"Set XLA_FLAGS={DETERMINISTIC}, so the games are repeatable.")
    teams = read_field(options.field)
    if options.games == "scenarios":
        jobs = scenario_jobs(teams)
    elif options.games == "messages":
        jobs = message_jobs(teams)
    else:
        jobs = stranger_jobs(teams, run_margins(read_pairings(options.pairings)))
    jobs = share(jobs, options.part)
    for number, job in enumerate(jobs, start=1):
        started = time.monotonic()
        folder = options.output / job["id"]
        if not (folder / "job.json").exists():
            play(job, folder)
        print(
            f"PROGRESS {number}/{len(jobs)} {job['id']} "
            f"{time.monotonic() - started:.1f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
