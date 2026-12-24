# Reproduce the Paper

This folder covers the ten training runs of nine methods, their round robin,
scenario, stranger and message games, the settings searches and the speed
measurements. For each it holds the launch files, the result tables and the
write-ups, all made with the public MARL-BGs API. The
[Hydra guide](../../docs/hydra.md) teaches the settings, overrides and studies
these commands use.

| Path | What It Holds |
|---|---|
| [`tdm_baselines/`](tdm_baselines/) | Ten training runs of nine methods: launch files, scripts and result tables |
| [`hyperparameter_search.md`](hyperparameter_search.md) | The six-method search: design, every decision and the results |
| [`findings.md`](findings.md) | The five experiments that run as Hydra stages: method, results, limits |
| [`speed/`](speed/) | Speed and memory of the simulator, evaluation, training and a whole run |
| [`results/`](results/) | The result tables those write-ups cite |
| [`hyperparameter_search/`](hyperparameter_search/) | The search's frozen declarations (never edited) |
| `prepare.py`, `train.py`, `select_checkpoints.py`, `analyze.py` | Launchers for the search's protocol, training, selection and analysis |

Install the `training` and `hydra` extras. Every launcher prints its settings
without starting work: `python scripts/paper_experiments/train.py --help`.

## The Ten Training Runs of Nine Methods

[`tdm_baselines/`](tdm_baselines/) holds the settings searches, the 90 training
runs, their games on the test maps and every table and figure made from them.
This rebuilds the ranking from the saved results, without a GPU:

```bash
python scripts/paper_experiments/tdm_baselines/make_tables.py ranking
```

Other names build the other tables, and `--output FOLDER` also saves CSV files
and the figures:

| Name | What It Builds |
|---|---|
| `ranking` | The ranking, every run's margin and Elo, the tests between methods and the ranking figure |
| `matchups` | Every two methods' games |
| `teamwork`, `teamwork-controls` | Which team behavior goes with winning, the figure, and the same with activity held fixed |
| `scenarios`, `scenario-targets` | The eight scenarios, how often each key step happened, and who did what to whom |
| `strangers` | What one teammate from another run costs |
| `messages` | What TarMAC's messages are worth: its games as trained, with changed messages and without any |
| `learning-curves` | The 34 validation checks of all 90 runs, and the figure |
| `search` | The settings searches of the six methods built on PPO |

### Play the Games Again

The trained teams are on Hugging Face. These commands download them, play the
games and read them into result files of your own, here under `/data/ten-runs`:

```bash
cd scripts/paper_experiments/tdm_baselines
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
python make_field.py /data/ten-runs/teams
python round_robin.py /data/ten-runs/teams/field.json /data/ten-runs/round-robin
python collect_games.py round-robin /data/ten-runs/round-robin \
  /data/ten-runs/teams/field.json /data/ten-runs/results
python make_tables.py ranking --results /data/ten-runs/results
```

| Games | Command | RTX 5090 Time | Disk Space |
|---|---|---|---|
| Round robin, 400,500 games | `round_robin.py FIELD OUTPUT` | 5.1 hours | 24 GB |
| Scenarios, 204,800 games | `extra_games.py scenarios FIELD OUTPUT` | 0.2 hours | 5 GB |
| Strangers, 891,000 games | `extra_games.py strangers FIELD OUTPUT` | 1.3 hours | 3 GB |
| Messages, 280,000 games | `extra_games.py messages FIELD OUTPUT` | 0.5 hours | 17 GB |

The last three times are for two processes that share one card. `collect_games.py`
reads each of them under the same name as `extra_games.py`.
`make_field.py` also writes `tournament.json`, which plays the same field with
`python -m marl_battlegrounds tournament --config` and keeps its Elo table.
After the last game, that command computes the ratings and their intervals for about
10 minutes on the processor and prints nothing meanwhile.
A stopped command starts again where it stopped, and `--part 1/2` with
`--part 2/2` shares the work between two processes or cards. In XLA's
deterministic mode the same card model, code and JAX version repeat every game;
another card can turn some games the other way. The
[published tournament](https://huggingface.co/datasets/MARL-BattleGrounds/tdm-season-1-results)
names the JAX version that played each pair (`jax_version` in `matchups.csv`).

### Train the Methods Again

`tdm_baselines/final/` has one launch file per method with its ten seeds, and
`tdm_baselines/search/` has the settings searches:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m marl_battlegrounds study start \
  --config scripts/paper_experiments/tdm_baselines/final/happo.yaml \
  --output-dir /data/ten-runs/happo
python -m marl_battlegrounds study status /data/ten-runs/happo --progress --follow
```

A run of 250,675,200 game steps takes 1.3 to 2.6 hours on one RTX 5090, by
method, and a study trains its seeds one after another. The training opponents
are saves of the six Season 0 models, which the first start downloads. Training
runs in XLA's normal mode, so a new run follows the same recipe but does not end
with the same weights. `collect_games.py curves RESULTS happo=/data/ten-runs/happo`
reads the validation checks of finished studies.

### Measure the Speed Again

[`speed/`](speed/) times the simulator, evaluation, training and a whole run on your
card and adds its rows to one CSV file. The paper's is
[`results/speed_rtx5090.csv`](results/speed_rtx5090.csv).

```bash
cd scripts/paper_experiments/speed
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_enable_pdl=false --xla_gpu_enable_pdl_launch=false"
python measure_simulator.py 1024 speed.csv
python measure_training.py mappo 512 speed.csv --run-dir /data/speed/mappo
python measure_training.py happo 512 speed.csv --run-dir /data/speed/happo \
  --full-run --updates 611 --warm-up 90
python measure_evaluation.py 1024 speed.csv --team TEAM --opponent OPPONENT
```

The first command plays 1,024 parallel games with random legal actions and builds every
agent's observations at every tick. The second trains recurrent MAPPO for 40 updates with
the paper's settings and opponents. The third also keeps the paper's saves and
validation checks and computes the time of a whole run. The fourth plays two saved teams
on the five test maps, 1,024 games at a time; `field.json` above lists the folders of the
90 teams. Start each measurement in its own process, because the memory column is the
peak of the whole process.

`--runs-at-once 2` in the second command trains two equal runs on the card at the same
time and counts only the updates that both shared. Start NVIDIA's MPS service first
(`nvidia-cuda-mps-control -d`), so that the runs do not take turns. In the paper's file the
`program` column names each measurement; `training, paper, run 1 of 2` is the first of
two runs that shared the card.

## The Six-Method Hyperparameter Search

The search trains each method at 40,108,032 transitions per run (steps 1 to 3),
continues one run per method to 250,675,200 transitions (step 4) and plays a
tournament on the test maps (step 5). You need a GPU (we used two RTX 5090s,
one run per card), about 102 GPU-hours, and the opponent bundle released with
the trained models; `hyperparameter_search/opponents.yaml` lists each member's
expected identity, and preparation refuses a bundle that differs. Run each long
study from a frozen copy of the source: a study's workers refuse to run if the
source changes under them.

Retraining follows the same recipes but does not give the same weights:
training runs in XLA's normal GPU mode, where sums can round differently from
run to run. The tournament ran in deterministic mode, so with MARL-BGs 1.0.4
(JAX 0.10.1) the released models repeat the reported tournament game for game.
Version 1.1.0 uses a newer JAX: it repeats its own games, but not those.

| File in `hyperparameter_search/` | Step | What It Holds |
|---|---|---|
| `opponents.yaml` | 1-3 | The expected identity and role of each fixed opponent |
| `shapes_and_ppo.yaml`, `shapes_and_ppo_picks.yaml` | 1 | Study 1: 18 cases, three seeds each (54 runs), and its declared picks |
| `q_settings.yaml`, `q_settings_picks.yaml`, `q_settings_grouping.yaml` | 2 | Study 2: 10 cases (30 runs), its picks and its analysis grouping |
| `ff_mappo_team_reward.yaml` | 3 | Feedforward MAPPO's team-reward run (1 run) |
| `continue_to_250m.yaml` | 4 | Study 3: each method's tournament run continued to 250,675,200 transitions (6 runs) |
| `tournament_250m.json` | 5 | The tournament field: six study 3 policies and three scripted bots |

All steps write under one search root, here `/data/hyperparameter-search`, with
one folder per step: `shapes-and-ppo/`, `q-settings/`, `ff-mappo-levers/`,
`250m/` and `tournament-250m/` (and `opponents/` for the bundle). Leave out
`opponent_bundle` and `prepare.py` downloads the released training opponents from
Hugging Face into `OUTPUT_DIR/opponents/training-opponents/` and checks them the
same way. Pass that folder as `opponent_bundle` in the later steps.

The launch files name the GPUs we used. Before each `study start`, put the ids of
your own GPUs under `resources` in that step's `protocol/study.yaml`;
`nvidia-smi --query-gpu=uuid --format=csv,noheader` prints them.

### Step 1: Shapes and PPO Recipes (54 Runs, About 45 GPU-Hours)

```bash
JAX_PLATFORMS=cpu python scripts/paper_experiments/prepare.py \
  protocol=declared_study \
  declaration=scripts/paper_experiments/hyperparameter_search/shapes_and_ppo.yaml \
  recipe_selection=scripts/paper_experiments/hyperparameter_search/shapes_and_ppo_picks.yaml \
  opponent_bundle=/data/hyperparameter-search/opponents \
  output_dir=/data/hyperparameter-search/shapes-and-ppo
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m marl_battlegrounds study start \
  --config /data/hyperparameter-search/shapes-and-ppo/protocol/study.yaml \
  --output-dir /data/hyperparameter-search/shapes-and-ppo/study
python -m marl_battlegrounds study status \
  /data/hyperparameter-search/shapes-and-ppo/study --progress --summary --follow
python scripts/paper_experiments/analyze.py \
  'study_dirs=[/data/hyperparameter-search/shapes-and-ppo/study]' \
  grouping=/data/hyperparameter-search/shapes-and-ppo/protocol/grouping.yaml \
  output_dir=/data/hyperparameter-search/shapes-and-ppo/analysis
```

Preparation checks the opponent bundle and writes `protocol/`; it starts no
game. A stopped study resumes with `study start --resume-from <study folder>`.
`analysis/recipe_selection.json` holds each declared pick (mean margin, gain
over its base, seeds won, pass or fail). Each run's records are in
`study/cases/<case>/run/`.

### Step 2: Q-Method Settings (30 Runs, About 33 GPU-Hours)

Prepare and run it like step 1, with `q_settings.yaml`, `q_settings_picks.yaml`
and `/data/hyperparameter-search/q-settings`. Its analysis compares each change
with its base's study 1 runs on the same seeds, so it reads both studies:

```bash
cp scripts/paper_experiments/hyperparameter_search/q_settings_grouping.yaml \
  /data/hyperparameter-search/q-settings/protocol/
python scripts/paper_experiments/analyze.py \
  'study_dirs=[/data/hyperparameter-search/shapes-and-ppo/study,/data/hyperparameter-search/q-settings/study]' \
  grouping=/data/hyperparameter-search/q-settings/protocol/q_settings_grouping.yaml \
  output_dir=/data/hyperparameter-search/q-settings/analysis
```

The engagement floor (at least 2 kills per game against each scripted bot) is
applied when the picks are reported, from each run's `selection.json` cells.

### Step 3: Feedforward MAPPO's Team-Reward Run (1 Run, About 37 Minutes)

```bash
JAX_PLATFORMS=cpu python scripts/paper_experiments/prepare.py \
  protocol=declared_study \
  declaration=scripts/paper_experiments/hyperparameter_search/ff_mappo_team_reward.yaml \
  opponent_bundle=/data/hyperparameter-search/opponents \
  output_dir=/data/hyperparameter-search/ff-mappo-levers
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m marl_battlegrounds study start \
  --config /data/hyperparameter-search/ff-mappo-levers/protocol/study.yaml \
  --output-dir /data/hyperparameter-search/ff-mappo-levers/study
```

### Step 4: Continue Each Method's Run to 250M (6 Runs, About 23 GPU-Hours)

Study 3 continues saved runs, so it needs no preparation. Each case names one
run's full checkpoint at 40,108,032 transitions; replace each checkpoint folder
with your own run's (paths are relative to `<search root>/250m/protocol/`):

```bash
mkdir -p /data/hyperparameter-search/250m/protocol
cp scripts/paper_experiments/hyperparameter_search/continue_to_250m.yaml \
  /data/hyperparameter-search/250m/protocol/study.yaml
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m marl_battlegrounds study start \
  --config /data/hyperparameter-search/250m/protocol/study.yaml \
  --output-dir /data/hyperparameter-search/250m/study
```

A continuation's records continue its parent's step count, so the parent's
`validation_results.json` followed by the child's gives one 0-250M curve.

### Step 5: Tournament on the Test Maps (7,200 Games, Minutes)

The field lists each method's selected study 3 actor and the three scripted
bots, with paths relative to the field file. Point the six actors at your own
selections, then:

```bash
mkdir -p /data/hyperparameter-search/tournament-250m
cp scripts/paper_experiments/hyperparameter_search/tournament_250m.json \
  /data/hyperparameter-search/tournament-250m/field.json
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_deterministic_ops=true \
  python -m marl_battlegrounds tournament \
  --config /data/hyperparameter-search/tournament-250m/field.json \
  --output-dir /data/hyperparameter-search/tournament-250m/runs
```

The deterministic flag makes two runs of the same field play the same games on
the same hardware and software. To repeat the reported games exactly, use MARL-BGs 1.0.4
(JAX 0.10.1) and keep the default of 128 games at a time (see "Same Seed, Same Game" in the
[evaluation guide](../../docs/evaluation.md)). The run folder holds
`tournament_results.csv` (Elo with its 95% interval, wins, draws and losses),
`matchup_results.csv`, `map_results.csv`, `match_results.csv` and
`tournament_headline_metrics.csv`. Tiers come from the rounded Elo, as the
[tournaments guide](../../docs/tournaments.md) explains.

## The Experiments That Run as Hydra Stages

Each of these is one or two `python -m marl_battlegrounds.experiments.<stage>`
commands, given in full in its section of [`findings.md`](findings.md), with
its result tables in [`results/`](results/).

| Experiment | Stages | Section of `findings.md` |
|---|---|---|
| The Season 0 field in the eight scenarios | `scenarios`, `scenario_analysis` | Scenario Evaluation of the Season 0 Field |
| A language model against the Season 0 field | `llm_challenge`, `llm_analysis`, `llm_prompt` | A Language Model Against the Season 0 Field |
| Zero-shot coordination with recurrent IPPO | `zero_shot_coordination`, `zero_shot_coordination_analysis` | Zero-Shot Coordination With Recurrent IPPO |
| Human games against and alongside recurrent IPPO | `human_games`, `human_games_analysis` | Human Games Against and Alongside Recurrent IPPO |

The Season 0 teamwork tables (`results/season_0_teamwork*.csv`) come from the
`tournament_analysis` stage, and the training-curve tables
(`results/season_0_training_curves*.csv`) from `training_curves`; the search
record's matching sections give their commands.

## Paths

Every stage takes its destination as a setting. Paths on the command line are
relative to where you run the command; paths inside a YAML or JSON declaration
are relative to that file. Existing outputs are never overwritten. Large
models and results stay outside Git.
