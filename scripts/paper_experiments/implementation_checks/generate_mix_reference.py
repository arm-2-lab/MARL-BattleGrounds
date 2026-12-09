"""Record what MIX's authors' code computes on fixed inputs, for equivalence tests.

MIX's authors maintain ``sypneiwski/Generalized-Intention-Modeling`` (MIT License).
This script installs nothing and copies none of the authors' code: it imports
``Encoder``, ``Decoder``, ``EncoderDecoderIM`` loss methods, and
``WeightedScoresMixerLNND`` directly from a local checkout at commit
``0d9ad4499c98a8e25c78eb8ca4f2be1d5ead77dc`` on 3 random weight sets x 3 random
batches (9 cases) in ``torch.float64``. It saves those inputs, weights, encoder
embeddings, final LSTM carries, gated mixtures, all four MIX losses (actions CE,
observations MSE, future-state MSE, and rewards InfoNCE), exact per-leaf gradients
(all four encoder-decoder pairs, ``reward_proj``, and ``WeightedScoresMixerLNND``),
and 1-step clipped Adam updated weights to ``tests/fixtures/baseline_donor/mix.npz``
with provenance metadata in ``tests/fixtures/baseline_donor/mix_reference.json``.
``tests/baselines/agent_models/test_mix_and_aux_ppo.py`` runs our pure-JAX MIX core
on the exact same inputs and verifies float64 parity.

Run it in the pinned processor-only environment against a checkout of
``sypneiwski/Generalized-Intention-Modeling`` at the pinned commit::

    git clone https://github.com/sypneiwski/Generalized-Intention-Modeling /tmp/mix-ref
    git -C /tmp/mix-ref checkout 0d9ad4499c98a8e25c78eb8ca4f2be1d5ead77dc
    python3.12 -m venv /tmp/mix-env
    /tmp/mix-env/bin/pip install --no-deps -r \\
        scripts/paper_experiments/implementation_checks/requirements.txt
    /tmp/mix-env/bin/python \\
        scripts/paper_experiments/implementation_checks/generate_mix_reference.py \\
        --mix-repo /tmp/mix-ref

It first checks that ``--mix-repo`` is at the exact pinned commit, then writes
``tests/fixtures/baseline_donor/mix.npz`` and ``mix_reference.json``. The run is
deterministic: seeded NumPy and PyTorch, one thread, deterministic algorithms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch as th

MIX_COMMIT = "0d9ad4499c98a8e25c78eb8ca4f2be1d5ead77dc"
REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "baseline_donor"
NPZ_PATH = FIXTURE_DIR / "mix.npz"
META_PATH = FIXTURE_DIR / "mix_reference.json"

HEADS = ("actions", "observations", "future_state", "rewards")
T_TRAIN = 4
GAMES = 3
SLOTS = 4  # slot 0 = modeling agent, slots 1..3 = 3 modeled adversaries
N_OPPS = SLOTS - 1
OBS_DIM = 6
ACT_DIM = 5
FEAT_DIM = OBS_DIM + ACT_DIM
HIDDEN_DIM = 8
EMBED_DIM = 4
REWARD_OUT_DIM = 5
STATE_HORIZON = 2
REWARD_HORIZON = 3
LOOKAHEAD = max(REWARD_HORIZON - 1, STATE_HORIZON)
TEMP = 0.2
LR = 0.05
CLIP_NORM = 0.5


class _FakeMiniBatch:
    """Minimal TensorDict-compatible mapping matching upstream minibatch indexing."""

    def __init__(
        self,
        data: dict[tuple[str, ...], th.Tensor],
        batch_size: tuple[int, ...],
    ) -> None:
        """Store keyed tensors and expose ``batch_size``."""
        self._data = data
        self.batch_size = batch_size

    def get(self, key: tuple[str, ...]) -> th.Tensor:
        """Return one stored tensor by nested key tuple."""
        return self._data[key]


def _install_torchrl_import_stubs() -> None:
    """Stub unused torchrl/tensordict imports so encoder_decoder.py imports cleanly."""
    names = (
        "torchrl",
        "torchrl.data",
        "torchrl.data.replay_buffers",
        "torchrl.data.replay_buffers.samplers",
        "torchrl.data.replay_buffers.storages",
        "tensordict",
        "tensordict.nn",
    )
    for mod_name in names:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["torchrl.data.replay_buffers"].ReplayBuffer = object  # type: ignore[attr-defined]
    sys.modules[
        "torchrl.data.replay_buffers.samplers"
    ].SamplerWithoutReplacement = object  # type: ignore[attr-defined]
    sys.modules["torchrl.data.replay_buffers.storages"].LazyTensorStorage = object  # type: ignore[attr-defined]
    sys.modules["tensordict.nn"].TensorDictModule = object  # type: ignore[attr-defined]
    sys.modules["tensordict.nn"].TensorDictSequential = object  # type: ignore[attr-defined]


def _sha256_file(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_mix_commit(mix_repo: Path) -> str:
    """Verify that ``mix_repo`` is checked out at ``MIX_COMMIT``."""
    result = subprocess.run(
        ["git", "-C", str(mix_repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = result.stdout.strip()
    if commit != MIX_COMMIT:
        raise SystemExit(f"MIX checkout is at {commit}, expected {MIX_COMMIT}")
    return commit


def _encoder_params(enc: th.nn.Module, prefix: str) -> dict[str, th.Tensor]:
    """Collect named parameters of one upstream ``Encoder``."""
    p = dict(enc.named_parameters())
    return {
        f"{prefix}__lstm_w_ih": p["lstm.weight_ih_l0"],
        f"{prefix}__lstm_w_hh": p["lstm.weight_hh_l0"],
        f"{prefix}__lstm_b_ih": p["lstm.bias_ih_l0"],
        f"{prefix}__lstm_b_hh": p["lstm.bias_hh_l0"],
        f"{prefix}__fc1_w": p["fc1.weight"],
        f"{prefix}__fc1_b": p["fc1.bias"],
        f"{prefix}__emb_w": p["embedding.weight"],
        f"{prefix}__emb_b": p["embedding.bias"],
    }


def _decoder_params(dec: th.nn.Module, prefix: str) -> dict[str, th.Tensor]:
    """Collect named parameters of one upstream ``Decoder``."""
    p = dict(dec.named_parameters())
    return {
        f"{prefix}__fc1_w": p["fc1.weight"],
        f"{prefix}__fc1_b": p["fc1.bias"],
        f"{prefix}__fc2_w": p["fc2.weight"],
        f"{prefix}__fc2_b": p["fc2.bias"],
        f"{prefix}__fc3_w": p["fc3.weight"],
        f"{prefix}__fc3_b": p["fc3.bias"],
    }


def _gate_params(gate: th.nn.Module) -> dict[str, th.Tensor]:
    """Collect named parameters of upstream ``WeightedScoresMixerLNND``."""
    p = dict(gate.named_parameters())
    out: dict[str, th.Tensor] = {}
    for i in range(4):
        out[f"gate__proj_{i}_w"] = p[f"proj.{i}.weight"]
        out[f"gate__proj_{i}_b"] = p[f"proj.{i}.bias"]
        out[f"gate__ln_{i}_w"] = p[f"ln.{i}.weight"]
        out[f"gate__ln_{i}_b"] = p[f"ln.{i}.bias"]
    out["gate__scores_w"] = p["gate.weight"]
    out["gate__scores_b"] = p["gate.bias"]
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the MIX reference generator.

    Parameters
    ----------
    argv : list[str] or None, default=None
        Optional argument list; defaults to ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed arguments containing ``mix_repo``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Generate float64 MIX reference fixture from "
            "sypneiwski/Generalized-Intention-Modeling."
        )
    )
    parser.add_argument(
        "--mix-repo",
        type=Path,
        default=Path(os.environ["MIX_REPO"]) if "MIX_REPO" in os.environ else None,
        required="MIX_REPO" not in os.environ,
        help=(
            "Path to a local checkout of "
            "https://github.com/sypneiwski/Generalized-Intention-Modeling "
            f"at commit {MIX_COMMIT} (or set MIX_REPO)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Verify the pinned MIX checkout, run MIX in float64, and write fixtures.

    Parameters
    ----------
    argv : list[str] or None, default=None
        Optional command-line arguments.

    Returns
    -------
    int
        Process exit status (``0`` on success).
    """
    cli = parse_args(argv)
    mix_repo = cli.mix_repo.resolve()
    commit = _verify_mix_commit(mix_repo)
    ed_path = (
        mix_repo / "intention_modeling" / "intention_models" / "encoder_decoder.py"
    )
    gate_path = mix_repo / "intention_modeling" / "mixers" / "nd_mixer.py"
    if not ed_path.is_file() or not gate_path.is_file():
        raise SystemExit(f"missing upstream MIX files under {mix_repo}")

    _install_torchrl_import_stubs()
    sys.path.insert(0, str(mix_repo))
    from intention_modeling.intention_models.encoder_decoder import (
        Decoder,
        Encoder,
        EncoderDecoderIM,
    )
    from intention_modeling.mixers.nd_mixer import WeightedScoresMixerLNND

    th.use_deterministic_algorithms(True)
    th.set_num_threads(1)
    th.set_default_dtype(th.float64)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    cases_meta: list[dict[str, object]] = []
    t_total = T_TRAIN + LOOKAHEAD

    for w_idx in range(3):
        for b_idx in range(3):
            case_name = f"w{w_idx}_b{b_idx}"
            rng_w = np.random.default_rng(4000 + w_idx * 37)

            encoders = {
                h: Encoder(FEAT_DIM, HIDDEN_DIM, EMBED_DIM).double() for h in HEADS
            }
            decoders = {
                "actions": Decoder(EMBED_DIM, HIDDEN_DIM, N_OPPS * ACT_DIM).double(),
                "observations": Decoder(
                    EMBED_DIM, HIDDEN_DIM, N_OPPS * OBS_DIM
                ).double(),
                "future_state": Decoder(
                    EMBED_DIM, HIDDEN_DIM, SLOTS * OBS_DIM
                ).double(),
                "rewards": Decoder(EMBED_DIM, HIDDEN_DIM, REWARD_OUT_DIM).double(),
            }
            reward_proj = th.nn.Sequential(
                th.nn.Linear(1, HIDDEN_DIM),
                th.nn.ReLU(),
                th.nn.Linear(HIDDEN_DIM, REWARD_OUT_DIM),
            ).double()
            gate = WeightedScoresMixerLNND(4, EMBED_DIM).double()

            with th.no_grad():
                for mod in (
                    *encoders.values(),
                    *decoders.values(),
                    reward_proj,
                    gate,
                ):
                    for param in mod.parameters():
                        param.copy_(
                            th.from_numpy(
                                rng_w.normal(0.0, 0.25, size=tuple(param.shape)).astype(
                                    np.float64
                                )
                            )
                        )

            # Collect all named parameters
            pdict: dict[str, th.Tensor] = {}
            for h in HEADS:
                pdict.update(_encoder_params(encoders[h], f"enc_{h}"))
                pdict.update(_decoder_params(decoders[h], f"dec_{h}"))
            rp = dict(reward_proj.named_parameters())
            pdict["rkeys__hidden_w"] = rp["0.weight"]
            pdict["rkeys__hidden_b"] = rp["0.bias"]
            pdict["rkeys__output_w"] = rp["2.weight"]
            pdict["rkeys__output_b"] = rp["2.bias"]
            pdict.update(_gate_params(gate))

            for pname, param in pdict.items():
                arrays[f"{case_name}__param__{pname}"] = (
                    param.detach().cpu().numpy().copy()
                )

            rng = np.random.default_rng(5000 + w_idx * 107 + b_idx * 19)
            features_np = rng.normal(0.0, 1.0, (T_TRAIN, GAMES, FEAT_DIM)).astype(
                np.float64
            )
            obs_all_np = rng.uniform(0.0, 1.0, (t_total, GAMES, SLOTS, OBS_DIM)).astype(
                np.float64
            )
            act_idx_np = rng.integers(0, ACT_DIM, size=(t_total, GAMES, SLOTS))
            act_oh_np = np.eye(ACT_DIM, dtype=np.float64)[act_idx_np]
            rewards_np = rng.normal(0.0, 1.0, (t_total, GAMES)).astype(np.float64)

            features_t = th.from_numpy(features_np)
            obs_all_t = th.from_numpy(obs_all_np)
            act_oh_t = th.from_numpy(act_oh_np)
            rewards_t = th.from_numpy(rewards_np)

            h0 = th.zeros((1, GAMES, HIDDEN_DIM), dtype=th.float64)
            c0 = th.zeros((1, GAMES, HIDDEN_DIM), dtype=th.float64)
            emb_by_head: dict[str, th.Tensor] = {}
            final_h_by_head: dict[str, th.Tensor] = {}
            final_c_by_head: dict[str, th.Tensor] = {}
            for h in HEADS:
                emb, (hn, cn) = encoders[h](features_t, (h0, c0))
                emb_by_head[h] = emb  # (T_TRAIN, GAMES, EMBED_DIM)
                final_h_by_head[h] = hn[0]
                final_c_by_head[h] = cn[0]

            # Upstream WeightedScoresMixerLNND forward + scalar probe grad
            gate_inputs = [emb_by_head[h].detach().clone() for h in HEADS]
            mixed_out = gate(*gate_inputs)
            gate_probe_weights = rng.normal(
                0.0, 1.0, size=tuple(mixed_out.shape)
            ).astype(np.float64)
            gate_probe_loss = (mixed_out * th.from_numpy(gate_probe_weights)).sum()
            gate_probe_loss.backward()

            # Build stand-in EncoderDecoderIM to call exact upstream loss methods
            im_stub = SimpleNamespace(
                n_opps=N_OPPS,
                act_dim=ACT_DIM,
                opp_obs_dim=OBS_DIM,
                own_obs_dim=OBS_DIM,
                reward_target="sum",
                reward_proj=reward_proj,
                config=SimpleNamespace(
                    model_configs=SimpleNamespace(
                        RTG=SimpleNamespace(infonce_tau=TEMP, horizon=REWARD_HORIZON)
                    )
                ),
            )

            # 1) actions loss on T_TRAIN steps
            mb_train = _FakeMiniBatch(
                {
                    ("adversary", "action"): act_oh_t[:T_TRAIN, :, 1:, :],
                    ("adversary", "observation"): obs_all_t[:T_TRAIN, :, 1:, :],
                },
                batch_size=(T_TRAIN, GAMES),
            )
            act_dec = decoders["actions"](emb_by_head["actions"])
            act_loss = EncoderDecoderIM.action_loss(im_stub, mb_train, act_dec)

            # 2) opponent observations loss on T_TRAIN steps
            obs_dec = decoders["observations"](emb_by_head["observations"])
            obs_loss = EncoderDecoderIM.opponent_observation_loss(
                im_stub, mb_train, obs_dec
            )

            # 3) future obs loss on t_total steps (slices :-STATE_HORIZON == T_TRAIN)
            fs_emb_pad = th.cat(
                [
                    emb_by_head["future_state"],
                    th.zeros((STATE_HORIZON, GAMES, EMBED_DIM), dtype=th.float64),
                ],
                dim=0,
            )
            fs_dec = decoders["future_state"](fs_emb_pad)
            mb_future = _FakeMiniBatch(
                {
                    ("agent", "observation"): obs_all_t[
                        : T_TRAIN + STATE_HORIZON, :, 0:1, :
                    ],
                    ("adversary", "observation"): obs_all_t[
                        : T_TRAIN + STATE_HORIZON, :, 1:, :
                    ],
                },
                batch_size=(T_TRAIN + STATE_HORIZON, GAMES),
            )
            fs_loss = EncoderDecoderIM.future_observation_loss(
                im_stub, horizon=STATE_HORIZON
            )(mb_future, fs_dec)

            # 4) rewards InfoNCE loss via upstream compute_rtg + normalize + CE
            rew_in_t = rewards_t[:T_TRAIN].unsqueeze(-1).unsqueeze(-1)  # (T, B, 1, 1)
            rew_dec = decoders["rewards"](emb_by_head["rewards"]).unsqueeze(-2)
            mb_rew = _FakeMiniBatch(
                {("next", "agent", "reward"): rew_in_t},
                batch_size=(T_TRAIN, GAMES),
            )
            rew_loss = EncoderDecoderIM.rewards_infonce_loss(
                im_stub, horizon=REWARD_HORIZON
            )(mb_rew, rew_dec)

            total_loss = act_loss + obs_loss + fs_loss + rew_loss

            # Compute exact gradients and 1 per-head clipped Adam step matching MIX
            head_optims: dict[str, tuple[list[th.Tensor], th.optim.Adam]] = {}
            for h in HEADS:
                plist = list(encoders[h].parameters()) + list(decoders[h].parameters())
                if h == "rewards":
                    plist = plist + list(reward_proj.parameters())
                opt = th.optim.Adam(plist, lr=LR)
                opt.zero_grad()
                head_optims[h] = (plist, opt)

            total_loss.backward()

            for pname, param in pdict.items():
                assert param.grad is not None, pname
                arrays[f"{case_name}__grad__{pname}"] = (
                    param.grad.detach().cpu().numpy().copy()
                )

            for h in HEADS:
                plist, opt = head_optims[h]
                th.nn.utils.clip_grad_norm_(plist, CLIP_NORM)
                opt.step()

            for pname, param in pdict.items():
                if not pname.startswith("gate__"):
                    arrays[f"{case_name}__after__{pname}"] = (
                        param.detach().cpu().numpy().copy()
                    )

            arrays[f"{case_name}__features"] = features_np
            arrays[f"{case_name}__obs_all"] = obs_all_np
            arrays[f"{case_name}__act_idx"] = act_idx_np.astype(np.int32)
            arrays[f"{case_name}__rewards"] = rewards_np
            arrays[f"{case_name}__gate_probe_weights"] = gate_probe_weights
            for h in HEADS:
                arrays[f"{case_name}__emb__{h}"] = emb_by_head[h].detach().cpu().numpy()
                arrays[f"{case_name}__final_h__{h}"] = (
                    final_h_by_head[h].detach().cpu().numpy()
                )
                arrays[f"{case_name}__final_c__{h}"] = (
                    final_c_by_head[h].detach().cpu().numpy()
                )
            arrays[f"{case_name}__mixed_out"] = mixed_out.detach().cpu().numpy()
            arrays[f"{case_name}__actions_loss"] = np.asarray(
                act_loss.item(), dtype=np.float64
            )
            arrays[f"{case_name}__observations_loss"] = np.asarray(
                obs_loss.item(), dtype=np.float64
            )
            arrays[f"{case_name}__future_state_loss"] = np.asarray(
                fs_loss.item(), dtype=np.float64
            )
            arrays[f"{case_name}__rewards_loss"] = np.asarray(
                rew_loss.item(), dtype=np.float64
            )
            arrays[f"{case_name}__total_loss"] = np.asarray(
                total_loss.item(), dtype=np.float64
            )

            cases_meta.append(
                {
                    "name": case_name,
                    "w_idx": w_idx,
                    "b_idx": b_idx,
                    "actions_loss": float(act_loss.item()),
                    "observations_loss": float(obs_loss.item()),
                    "future_state_loss": float(fs_loss.item()),
                    "rewards_loss": float(rew_loss.item()),
                    "total_loss": float(total_loss.item()),
                }
            )

    np.savez(NPZ_PATH, **arrays)
    meta = {
        "donor_repo": "https://github.com/sypneiwski/Generalized-Intention-Modeling",
        "donor_commit": commit,
        "donor_license": "MIT",
        "donor_files_sha256": {
            "intention_modeling/intention_models/encoder_decoder.py": _sha256_file(
                ed_path
            ),
            "intention_modeling/mixers/nd_mixer.py": _sha256_file(gate_path),
        },
        "generator_script": (
            "scripts/paper_experiments/implementation_checks/generate_mix_reference.py"
        ),
        "generator_sha256": _sha256_file(Path(__file__).resolve()),
        "archive_sha256": _sha256_file(NPZ_PATH),
        "array_count": len(arrays),
        "dtype": "float64",
        "torch_version": th.__version__,
        "numpy_version": np.__version__,
        "shapes": {
            "t_train": T_TRAIN,
            "t_total": t_total,
            "games": GAMES,
            "slots": SLOTS,
            "n_opps": N_OPPS,
            "obs_dim": OBS_DIM,
            "act_dim": ACT_DIM,
            "feat_dim": FEAT_DIM,
            "hidden_dim": HIDDEN_DIM,
            "embed_dim": EMBED_DIM,
            "reward_out_dim": REWARD_OUT_DIM,
            "state_horizon": STATE_HORIZON,
            "reward_horizon": REWARD_HORIZON,
            "temperature": TEMP,
        },
        "optimizer": {
            "name": "Adam",
            "lr": LR,
            "eps": 1e-8,
            "grad_norm_clip": CLIP_NORM,
        },
        "cases": cases_meta,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"wrote {NPZ_PATH} ({NPZ_PATH.stat().st_size:,} bytes, {len(arrays)} arrays) "
        f"and {META_PATH} from Generalized-Intention-Modeling@{commit[:8]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
