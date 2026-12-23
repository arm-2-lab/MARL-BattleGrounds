"""Time the evaluation of two saved teams at one number of parallel games.

The teams play full games on the five test maps through the public evaluate call, with
its default metrics and no files. Each call plays four games for every parallel game,
half of them from each spawn end. Its time covers the whole call, also the last games,
when some places are already empty. One untimed call compiles the programs and warms up;
five timed calls follow, and each adds one row to a CSV file:

    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    for games in 32 64 128 256 512 1024 2048 4096; do
        python scripts/paper_experiments/speed/measure_evaluation.py \\
            $games speed.csv --team TEAM --opponent OPPONENT
    done

TEAM and OPPONENT are anything load_method takes, such as the saved teams that
``tdm_baselines/make_field.py`` lists in ``field.json``. Run each number of games in its
own process, because memory is the peak of the whole process. A number of games that
does not fit on the card leaves one row that says so. Needs the ``training`` extra.
"""

import argparse
import resource
import statistics
import time
from pathlib import Path
from typing import cast

import jax
from measure_simulator import out_of_memory, write_rows

import marl_battlegrounds as marl_bgs

TEST_MAPS = range(47, 52)
GAMES_PER_PLACE = 4


def measure(
    team: str, opponent: str, games: int, calls: int, seed: int
) -> list[dict[str, object]]:
    """Play one untimed call and then the timed ones.

    Parameters
    ----------
    team, opponent : str
        References of the two saved teams, as load_method takes them.
    games : int
        Parallel games. Each call plays four times as many.
    calls : int
        Timed calls. Every call plays other games, from its own seed.
    seed : int
        Seed of the untimed call; the timed calls use the next ones.

    Returns
    -------
    list of dict
        One row per timed call, with the columns of measure_simulator. ``method`` is
        ``"team against opponent"`` by the two methods' own names, without the run's
        folder. ``game_steps`` counts the ticks of the games played, not the empty
        places. ``compile_seconds`` is the untimed call's time beyond a median timed
        call. Memory is the process's peak up to that call.
    """
    methods = [marl_bgs.load_method(reference) for reference in (team, opponent)]
    names = " against ".join(method.name.split(" (")[0] for method in methods)
    rows: list[dict[str, object]] = []
    seconds: list[float] = []
    for call in range(calls + 1):
        start = time.perf_counter()
        result = marl_bgs.evaluate(
            *methods,
            num_episodes=GAMES_PER_PLACE * games,
            maps=TEST_MAPS,
            seed=seed + call,
            num_envs=games,
            keep_batch_size=True,
        )
        seconds.append(time.perf_counter() - start)
        if call:
            memory = cast(dict[str, int], jax.devices()[0].memory_stats() or {})
            rows.append(
                {
                    "program": "evaluation",
                    "method": names,
                    "games": games,
                    "call": call,
                    "seconds": f"{seconds[-1]:.4f}",
                    "game_steps": sum(e.episode_length for e in result.episodes),
                    "peak_gpu_bytes": memory.get("peak_bytes_in_use", ""),
                    "peak_host_bytes": 1024
                    * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "note": "",
                }
            )
    compile_seconds = max(0.0, seconds[0] - statistics.median(seconds[1:]))
    return [row | {"compile_seconds": f"{compile_seconds:.1f}"} for row in rows]


def main() -> None:
    """Measure one number of games, add its rows to the file and print the median."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("games", type=int, help="parallel games")
    parser.add_argument("output", type=Path, help="CSV file; rows are added at its end")
    parser.add_argument("--team", required=True, help="the team that is evaluated")
    parser.add_argument("--opponent", required=True, help="the team it plays against")
    parser.add_argument("--calls", type=int, default=5, help="timed calls")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first call")
    options = parser.parse_args()
    if min(options.games, options.calls) < 1:
        parser.error("games and calls must be at least 1")
    rows: list[dict[str, object]]
    try:
        rows = measure(
            options.team, options.opponent, options.games, options.calls, options.seed
        )
    except Exception as error:
        if not out_of_memory(error):
            raise
        rows = [
            {
                "program": "evaluation",
                "method": "",
                "games": options.games,
                "note": "out of memory",
            }
        ]
    write_rows(options.output, rows)


if __name__ == "__main__":
    main()
