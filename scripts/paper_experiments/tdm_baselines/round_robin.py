"""Play the round robin of the 90 trained teams on the test maps, pairing by pairing.

Every two teams of a field file meet in 100 games: 20 on each of test maps 47 to 51,
with the spawn ends exchanged between paired games, full metrics and 128 parallel
games. Each pairing is one public ``evaluate`` call saved in its own folder under
OUTPUT, so a stopped run starts again at its first unfinished pairing, and several
processes can share the work. Needs the ``training`` extra. Run it on one GPU:

    XLA_FLAGS=--xla_gpu_deterministic_ops=true \\
        python scripts/paper_experiments/tdm_baselines/round_robin.py \\
        FIELD OUTPUT --part 1/2

make_field.py writes FIELD, a JSON list of teams, each with a unique ``name``, its
``method`` and a ``reference`` that ``load_method`` accepts (a saved actor folder, a
released model name or a built-in bot). List the teams of one method together: they
share compiled programs, which are built once per pair of methods in each process. A
pairing's seed comes from its two names, so it does not depend on the other teams or
on how the work is shared.

On a GPU the script refuses to start without XLA's deterministic mode, which makes
games repeatable on the same card model. It scores nothing: the saved
game records are the result. Two policies that never sample replay the same game from
the same start, so an analysis counts distinct games, not 100 samples, per pairing.
"""

import argparse
import functools
import itertools
import json
import os
import resource
import shutil
import time
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import jax

import marl_battlegrounds as marl_bgs

MAPS = (47, 48, 49, 50, 51)
GAMES = 100
NUM_ENVS = 128
DETERMINISTIC = "--xla_gpu_deterministic_ops=true"


class Team(NamedTuple):
    """One team of the field: its unique name, its method and what load_method loads."""

    name: str
    method: str
    reference: str


def read_field(path: Path) -> list[Team]:
    """Read the field's teams in file order.

    Parameters
    ----------
    path : Path
        JSON list of objects with ``name``, ``method`` and ``reference``; other keys are
        notes. Names become folder names.

    Returns
    -------
    list of Team
        Every team, in file order.

    Raises
    ------
    ValueError
        Two teams share a name, or a name holds "/" or "--", which folder names use.
    """
    teams = [
        Team(entry["name"], entry["method"], entry["reference"])
        for entry in json.loads(path.read_bytes())
    ]
    if len({team.name for team in teams}) != len(teams):
        raise ValueError(f"{path} names a team twice")
    if any("/" in team.name or "--" in team.name for team in teams):
        raise ValueError(f'{path} has a team name with "/" or "--"')
    return teams


def list_pairings(teams: Sequence[Team], only: str | None) -> list[tuple[Team, Team]]:
    """List the round robin's pairings, grouped by pair of methods.

    Parameters
    ----------
    teams : sequence of Team
        The field. The team listed first is Team A.
    only : str or None
        None lists every pairing; a team name lists that team's pairings alone.

    Returns
    -------
    list of (Team, Team)
        The pairings, in playing order.
    """
    methods = list(dict.fromkeys(team.method for team in teams))
    pairings = [
        pair
        for pair in itertools.combinations(teams, 2)
        if only is None or only in (pair[0].name, pair[1].name)
    ]
    pairings.sort(key=lambda pair: [methods.index(team.method) for team in pair])
    return pairings


def share[T](work: Sequence[T], part: str) -> Sequence[T]:
    """Return one process's share of the work.

    Parameters
    ----------
    work : sequence
        The whole list, in playing order.
    part : str
        "K/N" for share K of N, counted from 1.

    Returns
    -------
    sequence
        The share. The N shares hold every entry once, and their lengths differ by
        one at most.

    Raises
    ------
    ValueError
        ``part`` is not two whole numbers with 1 <= K <= N.
    """
    number, count = (int(text) for text in part.split("/"))
    if not 1 <= number <= count:
        raise ValueError(f"--part {part}: write K/N with K from 1 to N")
    return work[len(work) * (number - 1) // count : len(work) * number // count]


def play(team_a: Team, team_b: Team, folder: Path) -> None:
    """Play and save one pairing; ``folder``/pairing.json marks it finished.

    Parameters
    ----------
    team_a, team_b : Team
        The two teams. They keep these sides and exchange spawn ends between games.
    folder : Path
        The pairing's own folder. What an unfinished earlier try left there is deleted.

    Raises
    ------
    RuntimeError
        The evaluation did not finish every game.
    """
    shutil.rmtree(folder, ignore_errors=True)
    seed = zlib.crc32(folder.name.encode())
    result = marl_bgs.evaluate(
        load(team_a.reference),
        load(team_b.reference),
        num_episodes=GAMES,
        maps=MAPS,
        seed=seed,
        num_envs=NUM_ENVS,
        keep_batch_size=True,
        metrics="full",
        output_dir=folder,
    )
    if len(result.episodes) != GAMES:
        raise RuntimeError(f"{folder.name} finished {len(result.episodes)} games")
    note = {"team_a": team_a._asdict(), "team_b": team_b._asdict(), "seed": seed}
    partial = folder / "pairing.json.partial"
    partial.write_text(json.dumps(note, indent=2) + "\n")
    partial.rename(folder / "pairing.json")


@functools.cache
def load(reference: str) -> marl_bgs.System | marl_bgs.Policy:
    """Load one team's method once per process; later calls return the same object."""
    return marl_bgs.load_method(reference)


def main() -> None:
    """Play the chosen pairings in order, printing one PROGRESS line for each.

    A pairing that is already finished is counted but not played. A line gives the
    pairing's seconds, the programs compiled so far and the process's peak memory.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("field", type=Path, help="JSON list of teams")
    parser.add_argument("output", type=Path, help="folder for the pairings' records")
    parser.add_argument("--part", default="1/1", help="share K of N, as K/N")
    parser.add_argument("--only", help="play this team's pairings alone")
    options = parser.parse_args()
    if jax.default_backend() == "gpu" and DETERMINISTIC not in os.environ.get(
        "XLA_FLAGS", ""
    ):
        raise SystemExit(f"Set XLA_FLAGS={DETERMINISTIC}, so the games are repeatable.")
    compiled: list[float] = []

    def count_compile(event: str, duration_secs: float, **_: object) -> None:
        """Record each program the backend compiles."""
        if event == "/jax/core/compile/backend_compile_duration":
            compiled.append(duration_secs)

    jax.monitoring.register_event_duration_secs_listener(count_compile)
    teams = read_field(options.field)
    if options.only is not None and options.only not in {team.name for team in teams}:
        raise SystemExit(f"{options.field} has no team {options.only}")
    pairings = share(list_pairings(teams, options.only), options.part)
    for number, (team_a, team_b) in enumerate(pairings, start=1):
        folder = options.output / f"{team_a.name}--{team_b.name}"
        started = time.monotonic()
        if not (folder / "pairing.json").exists():
            play(team_a, team_b, folder)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        print(
            f"PROGRESS {number}/{len(pairings)} {folder.name} "
            f"{time.monotonic() - started:.1f} s, {len(compiled)} programs compiled "
            f"in {sum(compiled):.0f} s, {peak:.1f} GiB peak memory",
            flush=True,
        )


if __name__ == "__main__":
    main()
