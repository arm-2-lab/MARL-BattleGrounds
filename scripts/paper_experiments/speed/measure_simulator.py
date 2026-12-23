"""Time the simulator and its GPU memory at one number of parallel games.

Every game is Team Deathmatch between two teams of five, on a map drawn from the 42
training maps, with random legal actions. A finished game starts again on a newly drawn
map, as in training, so every tick plays all games. One call is a compiled loop of 300
ticks, a full game length, so that every call holds as many restarts. Every tick builds
and reads the observations of all ten agents, as a team of policies would; without that,
the compiler would leave them out. The environment keeps its default match statistics.
The script compiles the loop, plays one call to warm up, then times five calls and adds
one row per call to a CSV file:

    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    export XLA_FLAGS="--xla_gpu_enable_pdl=false --xla_gpu_enable_pdl_launch=false"
    for games in 32 64 128 256 512 1024 2048 4096 8192 16384; do
        python scripts/paper_experiments/speed/measure_simulator.py $games speed.csv
    done

Run each number of games in its own process, as above, because JAX reports the peak
memory of the whole process. The flags turn off XLA's early kernel launch, as this
library's own training and evaluation do. A number of games that does not fit on the
card leaves one row that says so. Needs the ``training`` extra.
"""

import argparse
import csv
import resource
import statistics
import time
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp

import marl_battlegrounds as marl_bgs
from marl_battlegrounds import training

COLUMNS: tuple[str, ...] = (
    "program",
    "method",
    "games",
    "call",
    "seconds",
    "game_steps",
    "peak_gpu_bytes",
    "peak_host_bytes",
    "compile_seconds",
    "state_bytes_per_game",
    "note",
)


def total(tree: Any) -> jax.Array:  # noqa: ANN401 - a pytree of arrays.
    """Sum every number in a tree, so that the compiler has to build all of them."""
    sums = [jnp.sum(leaf, dtype=jnp.float32) for leaf in jax.tree.leaves(tree)]
    return jnp.sum(jnp.stack(sums))


def build_play(games: int, ticks: int, seed: int) -> tuple[Any, Any]:
    """Prepare the games and the loop that plays them.

    Parameters
    ----------
    games : int
        Parallel games, an even number.
    ticks : int
        Ticks that one call of the loop plays.
    seed : int
        Root of every random draw.

    Returns
    -------
    play : function
        Takes the games' state and a key. Returns the state ``ticks`` later and the
        sum of all observations on the way.
    state : pytree
        The state of all games at their first tick.
    """
    maps = training.prepare_training_content().source_configs
    root = jax.random.key(seed)

    def draw(generation: jax.Array) -> Any:  # noqa: ANN401 - a pytree of arrays.
        """Draw a map and two teams of five for each game's next start."""
        return training.sample_training_configs(
            maps,
            root,
            generation,
            eligible_maps=jnp.ones(42, bool),
            team_size=jnp.int32(5),
        ).config

    first = draw(jnp.zeros(games, jnp.int32))
    env = marl_bgs.make("tdm", env_config=first, num_envs=games)
    state = env.reset(jax.random.key(seed + 1))[1]

    def restart(ended: Any, key: jax.Array) -> Any:  # noqa: ANN401 - a pytree.
        """Start the finished games again on newly drawn maps."""
        observations, state = ended

        def reset() -> Any:  # noqa: ANN401 - a pytree of arrays.
            """Reset them; the games that go on stay as they are."""
            return env.reset_done(key, state, draw(state.reset_generation + 1))

        def keep() -> Any:  # noqa: ANN401 - a pytree of arrays.
            """Return every game as it is."""
            return observations, state

        return cast(Any, jax.lax.cond(state.done.done.any(), reset, keep))

    def tick(carry: Any, _: None) -> tuple[Any, None]:  # noqa: ANN401 - a pytree.
        """Play one tick of every game and read what all ten agents then see."""
        state, seen, key = carry
        key, act_key, step_key, reset_key = jax.random.split(key, 4)
        after = env.step(step_key, state, env.sample_actions(act_key, state))[:2]
        observations, state = restart(after, reset_key)
        return (state, seen + total(observations), key), None

    def play(state: Any, key: jax.Array) -> Any:  # noqa: ANN401 - a pytree of arrays.
        """Play ``ticks`` ticks; return the state and the sum of all observations."""
        start = (state, jnp.float32(0), key)
        state, seen, _ = jax.lax.scan(tick, start, length=ticks)[0]
        return state, seen

    return play, state


def measure(games: int, ticks: int, calls: int, seed: int) -> list[dict[str, object]]:
    """Compile the loop, warm it up and time it.

    Parameters
    ----------
    games, ticks, seed : int
        As in build_play.
    calls : int
        Timed calls after the one that warms up. The games go on from call to call.

    Returns
    -------
    list of dict
        One row per timed call, with the columns in ``COLUMNS``. ``game_steps`` counts
        one tick of one game. Memory is the process's peak up to that call.
    """
    play, state = build_play(games, ticks, seed)
    state_bytes = sum(leaf.nbytes for leaf in jax.tree.leaves(state)) // games
    start = time.perf_counter()
    program = jax.jit(play).lower(state, jax.random.key(0)).compile()
    compile_seconds = time.perf_counter() - start
    rows: list[dict[str, object]] = []
    for call in range(calls + 1):
        key = jax.random.key(seed + 2 + call)
        start = time.perf_counter()
        state, _ = cast(Any, jax.block_until_ready(program(state, key)))
        seconds = time.perf_counter() - start
        if call:
            memory = cast(dict[str, int], jax.devices()[0].memory_stats() or {})
            rows.append(
                {
                    "program": "simulator",
                    "method": "random",
                    "games": games,
                    "call": call,
                    "seconds": f"{seconds:.4f}",
                    "game_steps": games * ticks,
                    "peak_gpu_bytes": memory.get("peak_bytes_in_use", ""),
                    "peak_host_bytes": 1024
                    * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "compile_seconds": f"{compile_seconds:.1f}",
                    "state_bytes_per_game": state_bytes,
                    "note": "",
                }
            )
    return rows


def out_of_memory(error: Exception) -> bool:
    """Tell whether an error says that the card's memory was not enough."""
    text = str(error).lower()
    return "resource_exhausted" in text or "out of memory" in text


def write_rows(output: Path, rows: list[dict[str, object]]) -> None:
    """Add rows to the CSV file and print the median speed of each program.

    Parameters
    ----------
    output : Path
        The file. A new file starts with the column names.
    rows : list of dict
        The calls of one measurement, or one row whose ``note`` says what failed.
    """
    new = not output.exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerows(rows)
    for program in dict.fromkeys(str(row["program"]) for row in rows):
        calls = [row for row in rows if row["program"] == program]
        name = f"{program}, {calls[0]['method']}, {calls[0]['games']} games"
        if calls[0]["note"]:
            print(f"{name}: {calls[0]['note']}")
            continue
        speed = statistics.median(
            int(str(row["game_steps"])) / float(str(row["seconds"])) for row in calls
        )
        print(f"{name}: {speed:,.0f} game steps per second")


def main() -> None:
    """Measure one number of games, add its rows to the file and print the median."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("games", type=int, help="parallel games, an even number")
    parser.add_argument("output", type=Path, help="CSV file; rows are added at its end")
    parser.add_argument("--ticks", type=int, default=300, help="ticks per call")
    parser.add_argument("--calls", type=int, default=5, help="timed calls")
    parser.add_argument("--seed", type=int, default=0, help="root of the random draws")
    options = parser.parse_args()
    if min(options.games, options.ticks, options.calls) < 1 or options.games % 2:
        parser.error("games must be even, and games, ticks and calls at least 1")
    rows: list[dict[str, object]]
    try:
        rows = measure(options.games, options.ticks, options.calls, options.seed)
    except Exception as error:
        if not out_of_memory(error):
            raise
        rows = [
            {
                "program": "simulator",
                "method": "random",
                "games": options.games,
                "note": "out of memory",
            }
        ]
    write_rows(options.output, rows)


if __name__ == "__main__":
    main()
