# Training

Train any of the nine built-in learners, keep its best checkpoint and continue it later.

Website: https://marl-battlegrounds.com/#training

## Train a Team

```bash
python -m marl_battlegrounds.experiments.train method=mappo recipe=software_check output_dir=runs/first-hydra
```

```python
from marl_battlegrounds import training
from marl_battlegrounds.baselines.config import PPOConfig
config = training.TrainConfig(
    method="mappo", num_envs=4, total_env_steps=32, keep_past=0,  # a tiny CPU check
    ppo=PPOConfig(rollout_length=4, epochs=1),
)
result = training.train(config, output_dir="runs/first")
actor = training.load_system(result.selected_actor or result.final_actor)  # an ordinary System
```

`train` plays games, updates the learner, saves checkpoints and writes a report. It returns
`run_dir`, `final_actor`, `selected_actor` (`None` without validation) and `final_checkpoint`.
The same fields work from JSON (plus `"schema_version": 1`): `python -m marl_battlegrounds train --config CONFIG.json --output-dir RUN`.
From a checkout, [train.py](../examples/train.py) is the Hydra launcher and [mappo_training.py](../examples/training/mappo_training.py) a full tutorial.

**Watch Out:** the output folder must be new or empty. Short runs need
`keep_past=0`: past copies must be a full game apart, or the run stops at setup.
A transition is one game step: one tick of one game. `TrainConfig()` means 32 games
and 10,000,000 transitions with untuned settings; for a full run, use the tuned ones below.

| Setting | Default | What It Does |
| --- | --- | --- |
| `num_envs` | 32 | Games played side by side. Even, and it must fit the budget and the method's minibatch rules; the tuned recipes use 512 (PPO) and 768 (QMIX, PQN-VDN, PQN-IQL). |
| `total_env_steps` | 10,000,000 | Exact real transitions; must divide by `num_envs`. |

## Train With the Tuned Settings

```bash
python -m marl_battlegrounds.experiments.train method=happo pool=scripted retain_all_actors=false \
  'validation_opponents=[tdm-alpha-v2,tdm-beta-v2,tdm-gamma-v2,tdm-delta]' output_dir=runs/happo
```

```python
from marl_battlegrounds import training
config = training.tuned_config("happo", seed=1, retain_all_actors=False,
                               ppo={"actor_lr": 3e-4})  # change what you like; the rest stays tuned
```

Naming a method gives the learner settings, reward, number of games and 250,675,200 transitions of
the baselines' ten training runs. Both ways give the same settings. They name no opponents, so games are
80% self-play and 20% past copies, and no validation opponents, so there is no best checkpoint
until you add some, as the command does.

To repeat the ten runs of a method, opponents included, start its launch file from the repository's folder:

```bash
python -m marl_battlegrounds study start --config scripts/paper_experiments/tdm_baselines/final/happo.yaml --output-dir runs/final-happo
```

| Part | What the Ten Runs Used |
| --- | --- |
| Training opponents | 60% the learner itself, 20% its 12 newest saved copies, 15% the six Season 0 models, 5% the older `tdm-alpha`, `tdm-beta` and `tdm-gamma` |
| Season 0 models | Early saves at first; later saves take over at 40, 60, 80 and 100 million steps |
| Checks | 34 per run, on maps 42 to 46 against the six final Season 0 models, 240 games each |
| Which save is kept | The two best checks and the last one play 480 new games each; the highest point margin wins |

**Watch Out:** `TrainConfig(method="happo")` is not tuned. Leave out `retain_all_actors=False` only
if you want every save's actor, which takes gigabytes.

## The Nine Learners

```bash
python -m marl_battlegrounds.experiments.train method=qmix qmix.q_lr=1e-4 recipe=software_check
```

```python
from marl_battlegrounds import training
from marl_battlegrounds.baselines.config import QMIXConfig
config = training.TrainConfig(method="qmix", qmix=QMIXConfig(q_lr=1e-4))
```

| Method | Learner | Actor | Critic or Team Value |
| --- | --- | --- | --- |
| `mappo` | Recurrent MAPPO | 128-wide recurrent network | Critic reads the full game state, which actors never see |
| `ippo` | Recurrent IPPO | Same | Critic reads only its actor's own view |
| `ff_mappo` | Feedforward MAPPO | Two 128-wide layers, no memory | Full game state |
| `ff_ippo` | Feedforward IPPO | Two 128-wide layers, no memory | Its actor's own view |
| `happo` | Recurrent HAPPO | Recurrent MAPPO's network, one set of weights per class | Full game state |
| `tarmac` | TarMAC | Recurrent MAPPO's network plus learned messages between teammates | Full game state |
| `qmix` | Recurrent QMIX | 256-wide recurrent Q-network, replay | A mixer reads the full game state |
| `pqn_vdn` | Recurrent PQN-VDN | 512-wide recurrent Q-network, no replay | Sum of the agents' values |
| `pqn_iql` | Recurrent PQN-IQL | Same | None: each agent learns its own value |

HAPPO updates one group of actors at a time, by default one class, in a random order, so each
group learns against the groups already updated. A TarMAC actor reads the messages its teammates sent one tick
earlier.

PPO methods, HAPPO and TarMAC take `ppo=PPOConfig(...)`, QMIX `qmix=QMIXConfig(...)`, and PQN-VDN and PQN-IQL `pqn=PQNConfig(...)`.
Loaded PPO, HAPPO and TarMAC actors sample; QMIX, PQN-VDN and PQN-IQL play greedily. Each block's `parameter_sharing`
(for example `ppo=PPOConfig(parameter_sharing="class")`) picks one shared actor
(`"all"`, default), one per class (`"class"`) or one per slot (`"none"`); each agent keeps its own memory.
Tutorials, from a checkout: [qmix_training.py](../examples/training/qmix_training.py), [pqn_training.py](../examples/training/pqn_training.py).

**Watch Out:** another method's settings block is an error. With your own `ppo` block, HAPPO also
needs `parameter_sharing="class"` or `"none"` in it; TarMAC works only with `"all"`. Recurrent
PPO, HAPPO and TarMAC need `num_envs` divisible by `groups` × `minibatches` (4), PQN-VDN and
PQN-IQL by `num_minibatches` (16; 12 in the tuned settings). Both PQN methods first play 132 random rounds (one round is one
tick of every game in the batch) that count in the budget.
QMIX saves its replay in every checkpoint; 512 games with the default 1,000 rows
do not fit a 32 GB card.

## Opponents and Partners

```bash
python -m marl_battlegrounds.experiments.train 'opponents={self:0.6,past:0.2,tdm-alpha-v2:0.1,tdm-beta-v2:0.1}' keep_past=20 past_capture_interval=5000000 output_dir=runs/league
```

```python
from marl_battlegrounds import training
config = training.TrainConfig(
    opponents={"self": 0.6, "past": 0.2, "guest": 0.2}, keep_past=20,
    learner_slots=(0, 2), partners={"alpha": 1.0},  # optional frozen teammates
)
result = training.train(config, output_dir="runs/league", opponents={"guest": "tdm-beta-v2"},
                        partners={"alpha": "tdm-alpha-v2"})
```

Each new game draws Team B from these shares: `self` is the current learner,
`past` one of the latest `keep_past` frozen copies. Names can be built-ins, absolute
saved actor paths, `module:function` factories or live Systems. With no `opponents`:
80% self, 20% past. Partners play the slots the learner does not own and never update.

**Watch Out:** a running game keeps its opponent; new shares affect new games.
Pass live objects again on resume. `train(..., matchmaking=pfsp)` (from
`marl_battlegrounds.experiments.callbacks`) favors opponents you beat least. See [competitive_training.py](../examples/training/competitive_training.py) and [partner_training.py](../examples/training/partner_training.py).

## Train a League With PSRO

```bash
python -m marl_battlegrounds.experiments.psro method=ippo output_dir=runs/psro
```

```python
from marl_battlegrounds import training
training.train_psro(
    training.tuned_config("ippo"), output_dir="runs/psro",
    seed_members={"alpha": "tdm-alpha-v2", "beta": "tdm-beta-v2"}, panel={"delta": "tdm-delta"},
)
league = training.load_psro_entrant("runs/psro")  # an ordinary System
```

PSRO (Policy-Space Response Oracles, [Lanctot et al., 2017](https://arxiv.org/abs/1711.00832)) builds a
league of teams. Each round trains one new team against a mix of the earlier ones, plays it against all
of them, and works out the new mix: a Nash equilibrium, a mix that no single member beats on average.
The result picks one of its trained teams at random for each game.

The command starts from the Season 0 training opponents, which it downloads, and uses the method's
tuned settings. In Python, you name the first members (`seed_members`) and the opponents that judge each
round (`panel`). `round_env_steps` sets the length of a round.

**Watch Out:** `total_env_steps` counts every game step, also those of the league's own test games. Run
the same command again to continue a stopped league. We tested it with recurrent IPPO only. PQN-VDN and
PQN-IQL also need `lr_linear_decay=False` in their settings.

## Use a Released Season 0 Model

The six Season 0 models are on Hugging Face with every save from 0 to 250M steps. Type a
name anywhere a model goes: training opponents, as in
`opponents={"self": 0.5, "MARL-BattleGrounds/tdm-season-0-recurrent-ippo@100M": 0.5}`,
partners, and `initial_actor` (copy the method and input scale from the model card).
[Released Models](released_models.md) covers names and saves, the Hydra alias form,
starting from a model, offline use and the results dataset. See
[train_against_released_models.py](../examples/training/train_against_released_models.py).
`marl_bgs.export_model(actor_folder, "mine.zip")` saves your own model in the same
portable format (actors trained with the default `parameter_sharing="all"`). TarMAC and HAPPO
teams cannot be exported yet: share the actor folder instead. The file
does not show your home folder: an opponent you trained against by a folder that goes
through your home folder or a folder named after your user or computer, such as
`/home/sam/runs/old-model`, is written as "a local folder (not shared)", and a GPU id
as `GPU-<id>`. Other full paths, such as `/data/runs/old-model`, stay as they are.
Your run's own files keep the folder, so resuming still works.

## Curriculum and Rewards

```bash
python -m marl_battlegrounds.experiments.train curriculum_preset=staged shaping=false reward=marl_battlegrounds.training.reward_recipes:combat_support_reward recipe=software_check
```

```python
from marl_battlegrounds import training
config = training.TrainConfig(curriculum=True, shaping=True)  # 17 stages, potential shaping
config = training.TrainConfig(score_threshold_curriculum=True, shaping=True, shaping_mode="score_delta")
config = training.TrainConfig(curriculum=[{"share": 1.0, "maps": [0, 1], "team_size": 5}],
                              reward="my_rewards:reward", red_zone_depth=6.0)
```

`curriculum=True` grows team size on map 0, then the map pool, then plays all
42 training maps; `score_threshold_curriculum` raises points to win from 1 to 20.
Shaping adds training reward: `"potential"` keeps the goal; `"score_delta"` pays for points and
changes it. A custom `reward(before, facts, after, progress)` returns float32 `(10,)`, one per agent slot.

The tuned settings add this reward, `combat_support_reward`, to the game's own +1 for a win and -1 for a loss:

| Term | Amount | Who Gets It |
| --- | --- | --- |
| Enemy death | +0.05 | Each agent who hit the enemy on the tick it died, and a Priest who healed one of them then |
| Enemy death in its own Red Zone | +0.10 more | The same agents |
| Damage | +0.001 per health point | The attacker |
| Useful healing | +0.001 per health point | The Priest; healing beyond full health earns nothing |
| Teammate death | -0.05 | Every agent |
| Teammate death in its own Red Zone | -0.10 more | Every agent |
| Priest and ally in healing range | +0.001 per pair per tick | Every agent, while both are outside their own Red Zone |
| Standing in its own Red Zone | -0.002 per tick | That agent |

**Watch Out:** stages change only when a game resets; `exposure.json` shows what
was played. QMIX and PQN-VDN learn one team-average reward: give them
`combat_support_team_reward`. Actors must never read `before`, `facts` or `after`.
See [curriculum.py](../examples/training/curriculum.py) and [training_distributions.py](../examples/training/training_distributions.py).

## Validation and the Best Checkpoint

```bash
python -m marl_battlegrounds.experiments.train 'validation_opponents=[tdm-alpha-v2,tdm-beta-v2]' routine_seed_pairs=4 confirmation_seed_pairs=10 recipe=software_check
```

```python
from marl_battlegrounds import training
config = training.TrainConfig(validation_opponents=("tdm-alpha-v2", "tdm-beta-v2"),
                              routine_seed_pairs=4, confirmation_seed_pairs=10)
result = training.train(config, output_dir="runs/validated")
print(result.selected_actor, result.final_actor)  # these can differ
```

At each validation point the checkpoint plays every opponent on maps 42-46 from
both spawn ends. The two best plus the final one play fresh confirmation games;
the highest mean point margin (the team's points minus the opponent's) wins.

| Setting | Default | What It Does |
| --- | --- | --- |
| `validation_fractions` | 0.1, 0.2, ..., 1.0 | When to validate. |
| `routine_seed_pairs` | 10 | One pair is 10 games per opponent (two ends, five maps). |
| `confirmation_seed_pairs` | 50 | Fresh pairs for each finalist. |

`training.current_choice(run_dir)` names the actor folder a run counts as its choice: while it trains or after it stops, its best routine check past step 0 (`None` before then); after it ends, its selected actor (its final one without validation). It only reads files.

**Watch Out:** no validation opponents means no selected actor. Keep test maps
47-51 for final evaluation. To choose again from saved results, use
`python -m marl_battlegrounds reselect-checkpoint RUN --declaration choice.json --output-dir NEW`
([training_selection.py](../examples/training/training_selection.py), [population_selection.py](../examples/training/population_selection.py)).

## Save, Resume and Extend

```bash
python -m marl_battlegrounds extend-training runs/first/checkpoints/SAVED_CHECKPOINT --additional-env-steps 1048576 --output-dir runs/child
python -m marl_battlegrounds.experiments.train --config-name resume resume_from=runs/first
```

```python
from marl_battlegrounds import training
resumed = training.train(resume_from="runs/first")
child = training.extend_training("runs/first/checkpoints/SAVED_CHECKPOINT", additional_env_steps=1_048_576,
                                 output_dir="runs/child", changes={"ppo": {"entropy_coefficient": 0.02}})
```

Resume finishes a stopped run in its own folder with its saved settings.
`extend_training` continues a full checkpoint into a new folder; the parent never
changes. `changes` may set future seeds, rates, exploration, opponents, rewards, curriculum
and validation. `TrainConfig(initial_actor=PATH)` starts a new run from saved actor weights.

**Watch Out:** resume and extend need the exact Python and library versions the
run recorded (`dependencies` in `run_details.json`), the same MARL-BGs source code, device kind and
`XLA_FLAGS`. An error that names `source` means that the installed MARL-BGs has changed since the run started. Install the recorded Python with uv, for example `uv python install 3.14.5` for the released models. Extending needs a full `checkpoints/` folder, not an actor export. PQN-VDN and PQN-IQL also need a new
learning rate, because theirs has fallen to almost zero by the end of a run: for example,
`changes={"learning_rate": {"kind": "constant", "q_lr": 1e-4}}`.
A child continues the same training history; it is not a new seed. See [training_continuation.py](../examples/training/training_continuation.py).

## Logs, Reports and Models

```bash
python -m marl_battlegrounds analyze-training runs/first --output-dir runs/report
python -m marl_battlegrounds.experiments.training_curves 'lineages=[{name:Mine,runs:[runs/validated]}]' output_dir=runs/curves
```

```python
from marl_battlegrounds import training
result = training.train(training.TrainConfig(), output_dir="runs/logged",
                        on_update=lambda row: print(row["env_steps"], row.get("policy_loss")))
library = training.collect_actors([result.run_dir], output_dir="models")
```

`training_curves` draws validation checks, so it needs runs trained with `validation_opponents`. List a run
and its extensions in order, for example `runs:[runs/validated,runs/longer]`, to draw them as one curve.

`on_update` gets a copy of each saved update row; `training.make_wandb_callback(run)` sends
them to Weights & Biases (W&B). `collect_actors` gathers models with a `catalog.json`.
`marl_bgs.export_bundle("models", output_dir="share", metadata=facts)` zips them
with `source`, `environment`, `license` and `citation` facts; `prepare_bundle` unpacks.

A run folder holds `actors/`, `checkpoints/`, `run_summary.md`, `learning_curves.png`,
`validation_cells.csv` and `training_updates.jsonl`; `python -m marl_battlegrounds runs ROOT`
lists every run under a folder with its status, method, seed and steps. A run that was killed
still reads "running"; continue it with `resume_from`.

**Watch Out:** a recovery can send a row twice: use `run_id` and `env_steps`. If
your callback raises, training stops with the row saved. Move a model library as one folder.

## Compare Methods Across Seeds

```bash
python -m marl_battlegrounds analyze-training runs/a-1 runs/a-2 runs/b-1 runs/b-2 --grouping grouping.json --output-dir runs/compare
```

The grouping file gives each run a `group` (a method or recipe) and a `unit` (one independent
training run, usually one seed), plus the maps, opponents, Red Zone depth and `panel_digest`
(copied from a run's `run_details.json`) the runs were validated with, and optional
`comparisons` between groups; `help(training.analyze)` shows the full format. The report
gives each group's spread across units, and each listed comparison. `training.analyze(run_dirs, output_dir=..., grouping=...)`
does the same from Python.

**Watch Out:** three seeds with 100 games each are three independent results, not 300. Game
counts shrink intervals over games, not over training seeds; compare methods across seeds.

## How Long a Search Needs to Run

```python
from marl_battlegrounds import training

PAUSE = 80_003_072  # about 80 million steps, a whole number of rollouts

def pause(row):
    if row["env_steps"] > PAUSE:
        raise KeyboardInterrupt  # the same as pressing Ctrl-C

config = training.tuned_config("ippo", checkpoint_env_steps=(PAUSE,), retain_all_actors=False,
                               validation_opponents=("tdm-alpha-v2", "tdm-beta-v2"))
try:
    training.train(config, output_dir="runs/candidate-1", on_update=pause)
except KeyboardInterrupt:
    pass  # paused, with a full checkpoint
training.train(resume_from="runs/candidate-1")  # later, only for the better half
```

A search for settings costs most when every candidate trains to the end. Stop the weak ones early:

1. Train every candidate for 80 million steps.
2. Score each run by its best validation check so far. Continue the better half to about 160 million
   steps, and keep the best one.
3. Train the winner to the end on new seeds.

We replayed this search 40,000 times on the saved runs of eight methods, with three random runs of
each method per search and the second stop at 156 million steps. It found the best method in 99% of the searches, for 47% of the steps. Without
that clear winner, it found the next best in 83%.

**Watch Out:** declare each candidate as a full run and pause it, as above, so that its schedules stay
those of a full run. A paused run prints `Run Stopped With an Error` and is listed as failed until you resume it. When the last candidates are close, train them all to the end.

## Next

- [hydra.md](hydra.md): recipes, sweeps, studies and devices.
- [your_method.md](your_method.md): write your own learner instead.
- [evaluation.md](evaluation.md): test the trained actor on the test maps.
