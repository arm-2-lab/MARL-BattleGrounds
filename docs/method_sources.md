# Method Sources

Where each built-in learner's code comes from, its license, and what we changed on purpose.

Website: https://marl-battlegrounds.com/#method-sources

## Donor Projects

```python
import inspect
from marl_battlegrounds.baselines import pqn, ppo, qmix  # needs the training extra
for module in (ppo, qmix, pqn):
    print(inspect.getsourcefile(module))  # each file starts with its donor's license notice
```

| Donor | Exact Commit | License | Our Files | Used For |
| --- | --- | --- | --- | --- |
| Mava | `9f67e612654ecb7b7d45ff8052ce9ccfc6c68d93` | Apache 2.0 | `baselines/ppo.py`, `baselines/qmix.py`, `baselines/config.py` | The four PPO learners and recurrent QMIX |
| JaxMARL | `976aeb152cb184a5095021968bba94da96eb6394` | Apache 2.0 | `baselines/pqn.py`, `baselines/config.py` | Recurrent PQN-VDN |
| on-policy (official MAPPO) | `de66d7a4b23fac2513f56f96f73b3f5cb96695ac` | MIT | `baselines/ppo.py`, `baselines/config.py` | ValueNorm for the PPO critics |
| naht (POAM) | `7599442046d6d55f452e6f7a58a22895f1aadb62` | MIT | `baselines/agent_models/poam.py` | POAM |
| Generalized-Intention-Modeling (MIX) | `0d9ad4499c98a8e25c78eb8ca4f2be1d5ead77dc` | MIT | `baselines/agent_models/mix.py`, `gate.py`, `losses.py` | MIX |
| LIAM | `8545b9e4237eb60ad45b7cb8ed6caec6bc4263b5` | MIT | `baselines/agent_models/networks.py` | The encoder and decoder that MIX reuses |
| axiomatic-rl-naht (BM-POAM) | `929ada56a62ea630b8d4f2d14cee3481568af97e` | Apache 2.0 | `baselines/agent_models/bm_poam.py` | BM-POAM and SM-POAM |
| HyperMARL | `fffcae6a8714d155899a34d789ce597c16404e36` | Apache 2.0 | `baselines/agent_models/hypermarl.py` | HyperMARL |

POAM, MIX, BM-POAM, SM-POAM and HyperMARL are optional parts of the PPO methods, off by default:

```python
from marl_battlegrounds import training
from marl_battlegrounds.baselines.agent_models import POAMConfig
from marl_battlegrounds.baselines.config import PPOConfig
config = training.TrainConfig(method="mappo", ppo=PPOConfig(agent_model=POAMConfig()))
```

The others are set the same way, with names from the same module:

| Part | Settings of `PPOConfig` |
| --- | --- |
| MIX | `agent_model=MIXConfig()` |
| BM-POAM | `agent_model=POAMConfig(), bm_poam=BMPOAMConfig(truncated_td_lambda=True)` |
| SM-POAM | `agent_model=POAMConfig(), critic_use_uncontrolled=True, bm_poam=BMPOAMConfig(truncated_td_lambda=True, shaped_reward_coef=0.1, shapley_loss_coef=0.1)` |
| HyperMARL, for `mappo` and `ippo` only | `hypermarl=HyperMARLConfig(enabled=True)` |

`BMPOAMConfig()` alone changes nothing, because each of its parts is off by default.

Three learners have no donor file. We wrote them ourselves:

| Learner | Written From | Our File | Checked Against |
| --- | --- | --- | --- |
| HAPPO | Kuba et al., ICLR 2022 | `baselines/ppo.py`, on recurrent MAPPO | The authors' code, HARL, at `099d29e729a0d5796e141aaac2e862bd25ae0db7` (MIT) |
| TarMAC | Das et al., ICML 2019 | `baselines/ppo.py`, on recurrent MAPPO | The paper's equations, and XuanCe's attention at `2e3f206c71d303c0c6cf62a919efb038331c616a` (MIT); the authors released no code |
| PQN-IQL | Independent Q-learning | `baselines/pqn.py`, on recurrent PQN-VDN | Our own tests |

The donors supply the learning math only. MARL-BattleGrounds keeps its own
environment, actor inputs, action rules, evaluation, recording, checkpoints,
validation and studies. MARL-BattleGrounds itself is Apache 2.0.

**Watch Out:** keep each file's license notice when you copy or change it.

## What We Reused

```bash
ls tests/fixtures/baseline_donor/source/mava tests/fixtures/baseline_donor/source/jaxmarl tests/fixtures/value_norm_donor
```

From a checkout, these folders hold the unchanged donor files we compare against.

| Donor File | What It Gave Us |
| --- | --- |
| Mava `networks/torsos.py`, `networks/base.py`, `networks/heads.py` | Dense torso, recurrent cell, actor, critic, QMIX Q-network and mixer, masked action head. |
| Mava `utils/multistep.py` | `calculate_gae`, with its rule for game endings. |
| Mava `systems/ppo/anakin/{rec_mappo,rec_ippo,ff_mappo,ff_ippo}.py`, `configs/` | PPO losses, group averaging, minibatch and epoch order, optimizer setup, starting settings. |
| Mava `systems/q_learning/anakin/rec_qmix.py`, `configs/` | Epsilon-greedy choice, sample preparation, Double-Q loss and update, starting settings. |
| JaxMARL `baselines/QLearning/pqn_vdn_rnn.py` | Q-network, recurrent cell, RAdam with its schedule, exploration, lambda returns, epochs. |
| JaxMARL `baselines/QLearning/config/alg/pqn_vdn_rnn_smax.yaml` | Starting settings for PQN-VDN. |
| on-policy `onpolicy/utils/valuenorm.py`, `onpolicy/algorithms/r_mappo/r_mappo.py` | Running normalization of critic targets. |

Nothing from the donors' environment wrappers, training and evaluation loops, loggers,
checkpoint loaders or distributed harness is copied. Flashbax (QMIX's replay buffer),
Hydra and OmegaConf are installed dependencies; no code of theirs is copied either.

## Deliberate Changes

```python
from marl_battlegrounds.baselines.config import PPOConfig, QMIXConfig
print(PPOConfig().spawn_frame, PPOConfig().input_scale, PPOConfig().value_normalization)  # left 1.0 True
print(QMIXConfig().reward_scale, QMIXConfig().spawn_frame)                                 # 1.0 left
```

| Change | Learners | Why |
| --- | --- | --- |
| Our permitted 5,165-value actor input; no one-hot agent index | All | Each actor's input already holds its own class and self features. |
| Spawn frame `"left"` by default; moves mirrored back | All | Every game looks like a start from the left side. `"world"` keeps raw coordinates. |
| `input_scale` option, default 1.0 | All | 1.0 keeps the donor math; a smaller value such as 0.01 shrinks large raw inputs. |
| 198-way action head with the joint legality mask | All | One output per native move, target and Ultimate choice. |
| Illegal actions masked with negative infinity | QMIX, PQN-VDN | The greedy choice is always legal; ties go to the lowest legal index. |
| Memory resets only when a new game starts | Recurrent | Death and respawn are temporary here, so memory carries through them. |
| A real ending stops bootstrapping; a rollout cutoff does not | All | A time-limit draw is a real ending; a block edge is not. |
| `parameter_sharing` `"class"` and `"none"`; learner slots beside frozen partners | All | Per-class or per-slot actors and partial teams; each PPO actor group trains on its own standardized advantages and its own loss average (HAPPO standardizes once over all); each PQN-IQL group averages its loss over its own samples. |
| Training loop, checkpoints (Orbax), validation and recording are the benchmark's | All | One owner for each job across all learners. |
| GPU autotuning off for built-in training compilations | All | Fixed kernel choices remove one cause of run-to-run differences. |
| Inactive slots and padding left out; dead agents train only the critic; empty groups add nothing | PPO | A dead agent's forced "stay" carries no policy signal; an optimizer with no samples is skipped. |
| ValueNorm added, on by default | PPO | The official MAPPO critic-target normalization. |
| Small JAX categorical helper | PPO | Avoids adding TensorFlow Probability to the runtime. |
| Team reward is the average over active learner-owned slots | QMIX, PQN-VDN | Works with small rosters and frozen partners (Mava: all agents; JaxMARL: first agent). |
| `reward_scale` option, default 1.0 | QMIX, PQN-VDN | New for QMIX; JaxMARL's `REW_SCALE` is 10, a conversion for its own game. |
| No gradient clipping | QMIX | Mava's settings file names `max_grad_norm: 10`, but its optimizer never clips. |
| Exploration clock counts real transitions and stops at the end of decay | QMIX | Never overflows; the final rate is exactly `eps_min`. |
| Compact Team A replay rows, explicit readiness check, warmup blocks | QMIX | Smaller replay; no silent zero samples before the buffer is ready. |
| First random rounds pick legal actions and count in the budget | PQN-VDN | The donor drew from all actions, legal or not. |
| Padding left out of the loss and BatchNorm statistics | PQN-VDN | Rosters can be smaller than five; budgets can end mid-block. |
| A bad learning block is rejected and the last state kept | PQN-VDN | The donor has no rollback. |
| 32 games by default, one learner per run | PQN-VDN | The donor used 128 games and several learners per process. |

## How We Check the Match

```bash
JAX_PLATFORMS=cpu python -m pytest tests/baselines/test_baseline_ppo_reference.py tests/baselines/test_baseline_qmix_reference.py tests/baselines/test_baseline_pqn_reference.py tests/baselines/test_baseline_value_norm.py
```

From a checkout, the PPO, QMIX and PQN-VDN tests run the original donor functions on
fixed synthetic inputs and compare every array with the baseline's (tolerance 0.000002, absolute
and relative); the ValueNorm test uses an independent NumPy version. The unchanged Mava,
JaxMARL and on-policy files, their licenses and SHA-256 manifests are kept in
`tests/fixtures/`. HAPPO, TarMAC, POAM, MIX, BM-POAM and HyperMARL are compared with
saved outputs of the code named above.

**Watch Out:** a match on fixed inputs shows the math is the same. It says nothing
about how well a learner plays.

## Next

- [training.md](training.md): train the learners.
- [api.md](api.md): every public function.
