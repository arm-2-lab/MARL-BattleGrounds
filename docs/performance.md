# Performance

See how fast MARL-BattleGrounds runs, what each optional feature costs, and how to measure and tune it on your own machine.

Website: https://marl-battlegrounds.com/#performance

On one RTX 5090 with 16,384 parallel 5v5 games, the simulator alone runs 946,541 game steps per second (random legal actions, compilation excluded). Training a baseline for 250 million game steps takes 1.3 to 2.6 hours.

## How Fast

```python
import time
import jax
import marl_battlegrounds as marl_bgs

env = marl_bgs.make("tdm", map_id=47, num_envs=4)

def one_step(carry, key):
    _, state = carry
    action_key, step_key, reset_key = jax.random.split(key, 3)
    state = env.step(step_key, state, env.sample_actions(action_key, state))[1]
    return env.reset_done(reset_key, state), None  # the observations and the state

@jax.jit
def rollout(key):
    return jax.lax.scan(one_step, env.reset(key), jax.random.split(key, 100))[0]

jax.block_until_ready(rollout(jax.random.key(0)))  # the first call compiles
start = time.perf_counter()
jax.block_until_ready(rollout(jax.random.key(1)))
print(f"{4 * 100 / (time.perf_counter() - start):,.0f} game steps per second")
```

A game step is one tick of one 5v5 game, or ten agent steps. The whole loop, restarts
included, is one compiled program. As in JaxMARL's own speed test, it carries every agent's
observations from tick to tick, so every tick builds them:

| Parallel Games | Game Steps per Second | Agent Steps per Second | GPU Memory | Compiling |
| --- | --- | --- | --- | --- |
| 32 | 45,933 | 459,330 | 0.34 GB | 7 s |
| 64 | 73,479 | 734,788 | 0.46 GB | 8 s |
| 128 | 144,524 | 1,445,239 | 0.46 GB | 8 s |
| 256 | 257,286 | 2,572,864 | 0.46 GB | 8 s |
| 512 | 443,162 | 4,431,621 | 0.46 GB | 9 s |
| 1,024 | 641,470 | 6,414,700 | 0.41 GB | 8 s |
| 2,048 | 820,513 | 8,205,128 | 0.67 GB | 7 s |
| 4,096 | 876,462 | 8,764,622 | 1.38 GB | 10 s |
| 8,192 | 931,615 | 9,316,149 | 2.78 GB | 10 s |
| 16,384 | 946,541 | 9,465,414 | 5.43 GB | 10 s |

One RTX 5090 alone, JAX 0.12.1, the 42 training maps, 300-tick calls, median of five calls; memory is the peak in use by JAX ([raw rows](../scripts/paper_experiments/results/speed_rtx5090.csv)).

## Measure It on Your Machine

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m marl_battlegrounds.experiments.speed output_dir=runs/speed
JAX_PLATFORMS=cpu python -m marl_battlegrounds.experiments.speed 'batch_sizes=[32]' train_blocks=0 output_dir=runs/speed-cpu
```

The `speed` stage times the simulator at 32, 64, 128, 512 and 1,024 games on test map 47, then
trains recurrent MAPPO in pure self-play and times 40 updates. It writes `simulator.csv`,
`training.json` and `speed.md`. `train_blocks=0` skips training; `batch_sizes`, `steps`
and `repeats` change the workload. Pin a card with `CUDA_VISIBLE_DEVICES`.

**Watch Out:** without `XLA_PYTHON_CLIENT_PREALLOCATE=false`, JAX reserves most of the card
when it starts, so memory readings show that reservation, not real use.

## What Training Costs

```bash
python -m marl_battlegrounds.experiments.train method=mappo output_dir=runs/mappo
```

Recurrent MAPPO in pure self-play trains at 64,251 game steps per second with 512 parallel games (2.8 GB)
and at 72,560 game steps per second with 1,024 parallel games (5.2 GB) on one RTX 5090.
More games gain almost nothing: 73,167 with 2,048 (10.3 GB), and 4,096 do not fit on its 32 GB.

A full run of 250,675,200 game steps, with the paper's opponents, saves and validation checks, alone on one RTX 5090:

| Method | Parallel Games | Game Steps per Second | Hours per Run | GPU Memory | RAM |
| --- | --- | --- | --- | --- | --- |
| Feedforward IPPO | 512 | 62,943 | 1.3 | 2.9 GB | 4.7 GB |
| Feedforward MAPPO | 512 | 61,066 | 1.4 | 2.8 GB | 4.9 GB |
| QMIX | 768 | 54,968 | 1.6 | 11.2 GB | 10.7 GB |
| Recurrent MAPPO | 512 | 49,799 | 1.7 | 3.2 GB | 4.9 GB |
| Recurrent IPPO | 512 | 49,754 | 1.7 | 3.2 GB | 4.9 GB |
| PQN-VDN | 768 | 37,682 | 2.0 | 14.8 GB | 7.4 GB |
| PQN-IQL | 768 | 37,055 | 2.1 | 14.8 GB | 7.6 GB |
| TarMAC | 512 | 35,648 | 2.2 | 3.3 GB | 5.0 GB |
| HAPPO | 512 | 30,057 | 2.6 | 3.7 GB | 5.9 GB |

Speed is the median update. The hours are computed from the first 10 million game steps, with every later check added.

**Watch Out:** small runs are mostly setup and compiling, so a short run's time per transition misleads.

## Several Runs on One GPU

```bash
export CUDA_MPS_PIPE_DIRECTORY=$HOME/.nvidia-mps CUDA_MPS_LOG_DIRECTORY=$HOME/.nvidia-mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"  # folders of your own
nvidia-cuda-mps-control -d  # start NVIDIA's sharing service, before the runs
python -m marl_battlegrounds.experiments.train -m method=mappo seed=1,2 retain_all_actors=false \
  'resources={devices:[{device:GPU-00000000-0000-0000-0000-000000000000,max_workers:2,memory_fraction:0.45}]}' output_dir=runs/pair
echo quit | nvidia-cuda-mps-control  # stop the service, after every run has ended
```

One run leaves part of a fast GPU idle, so several runs side by side finish more training per hour.
NVIDIA's sharing service, MPS, comes with the driver and lets their work overlap; without it they
take turns, and MARL-BGs warns you. `max_workers` is the number of runs at once, and `memory_fraction`
is each run's share of the card's memory; the shares must add up to at most 1. Get your card's name from
`nvidia-smi --query-gpu=uuid --format=csv,noheader`.

| Recurrent MAPPO Runs at Once | Game Steps per Second, All Runs | Against One Run | Hours Until All Are Done | GPU Memory | RAM |
| --- | --- | --- | --- | --- | --- |
| 1 | 51,072 | 1.00 times | 1.7 | 5.6 GB | 4.5 GB |
| 2 | 67,571 | 1.32 times | 2.5 | 10.7 GB | 9.0 GB |
| 3 | 72,393 | 1.42 times | 3.5 | 15.9 GB | 13.5 GB |
| 4 | 73,315 | 1.44 times | 4.6 | 21.0 GB | 17.9 GB |

**We recommend two runs at once.** On one RTX 5090 they train at 1.30 to 1.36 times the total speed of one (recurrent
MAPPO, feedforward MAPPO, HAPPO and TarMAC, 512 games per run, JAX 0.12.1). A third run of recurrent MAPPO adds 7% and
a fourth 1%. GPU memory here is all that `nvidia-smi` shows as taken on the card while they train.

**Watch Out:** let runs on a shared card finish. NVIDIA does not support stopping one with Ctrl-C or a
signal: the others can fail, and the service must then be restarted. Every run resumes from its last
full checkpoint. MPS needs Linux, and all runs must belong to the user who started it.

## What Evaluation Costs

```python
result = marl_bgs.evaluate(team_a, team_b, num_episodes=4096, num_envs=1024)
```

Set `num_envs=1024` when you play many games on a large GPU: 2.6 times as fast as the default of 128. More games gain
little, because the processor's bookkeeping then sets the pace.

| Parallel Games | Game Steps per Second | GPU Memory |
| --- | --- | --- |
| 32 | 20,783 | 0.30 GB |
| 64 | 36,883 | 0.30 GB |
| 128 | 69,933 | 0.30 GB |
| 256 | 111,175 | 0.30 GB |
| 512 | 147,417 | 0.48 GB |
| 1,024 | 178,645 | 0.67 GB |
| 2,048 | 186,312 | 1.25 GB |

Recurrent MAPPO against recurrent IPPO on the five test maps, one RTX 5090, median of five calls.

## What Choosing Actions Costs

```python
actions, memory, learning = marl_bgs.apply_systems(team_a, team_b, memory, observation, state, key)
```

`apply_systems` chooses both teams' actions for one tick. A scripted team costs more than a trained one,
because it plans every agent's path by rules, so pools with scripted opponents train slower.

## What Metrics, Recording and Exact Repeats Cost

```bash
XLA_FLAGS=--xla_gpu_deterministic_ops=true python -m marl_battlegrounds tournament --config field.json
```

Deterministic mode repeats tournament games exactly at no measurable cost. Full metrics for every game
and recorded replays both take extra time, and full metrics take about ten times the disk: 392 MB instead
of 40 MB for a 7,200-game round robin. Neither metrics nor recording changes which games are played.

| Item | Size |
| --- | --- |
| Priority or full metrics in each step's `info` | 80 or 55,960 bytes per game |
| A BattleClient replay of a 177-tick or 300-tick game | 14.8 MB or 23.7 MB |
| A recorded-loop checkpoint holding one unfinished 112 kB replay (32 games) | 249 kB |

**Watch Out:** `metrics="none"` and no replay choices skip that work entirely. Train with the
default priority level and no replays; collect full metrics and replays afterwards.

## Clients

```python
marl_bgs.battle_client(map_id=47, team_a="manual", team_b="tdm-beta-v2")
```

The BattleClient compiles the first turn before the page opens, which takes seconds; no later turn compiles
again. The first use of a version 2 scripted team or `tdm-delta` on a machine also builds the
scripted teams' route tables, once, which takes about a minute. The analytical Replay Viewer prepares every agent's view
before it opens; switching between agents is then almost instant.

## The Knobs

```python
env = marl_bgs.make("tdm", map_id=0, num_envs=512, metrics="none")
```

| Knob | What It Does |
| --- | --- |
| `num_envs` | More games at once, more steps per second. A new value compiles a new program; new weights, keys and maps of the same shape do not |
| `jax.config.update("jax_compilation_cache_dir", "/path/to/folder")` | Keeps compiled programs for your next Python script; set it before the first compilation, in a folder only you can write to. `python -m marl_battlegrounds` commands do this already, in `~/.cache/marl-battlegrounds`: the folder has no size limit, you can delete it at any time, and `JAX_ENABLE_COMPILATION_CACHE=false` turns this off |
| `JAX_PLATFORMS=cuda,cpu` | Keeps host setup checks on the CPU while recording sampled training games |
| QMIX `buffer_size` | Replay memory grows with `num_envs` × `buffer_size`; the default recipe uses 768 games and 172 rows |

## Next

- [training.md](training.md): train with these settings.
- [hydra.md](hydra.md): every experiment stage, including `speed`.
