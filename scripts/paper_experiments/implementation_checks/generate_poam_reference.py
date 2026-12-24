"""Record what POAM's authors' code computes on fixed inputs, for equivalence tests.

POAM's authors maintain ``carolinewang01/naht`` (MIT License). This script installs
nothing and copies none of ``naht``'s code: it imports ``Encoder``, ``Decoder``,
``build_encoder_inputs``, ``build_decoder_inputs``, ``build_decoder_targets``, and
``SoftPoliciesSelector`` directly from a local checkout at commit
``7599442046d6d55f452e6f7a58a22895f1aadb62`` on 3 random weight sets x 3 random
batches (9 cases covering ``ed_model_uncontrolled_only`` in ``{False, True}`` and
``ed_bce_loss`` in ``{False, True}``) in ``torch.float64``. It saves those inputs,
weights, forward outputs, post-FC recurrent carries, losses, exact gradients, and
1-step clipped Adam updated weights to ``tests/fixtures/baseline_donor/poam.npz``
with provenance metadata in ``tests/fixtures/baseline_donor/poam_reference.json``.
``tests/baselines/agent_models/test_poam.py`` runs the pure-JAX POAM core here on the
exact same inputs and verifies parity.

Run it in the pinned processor-only environment against a checkout of
``carolinewang01/naht`` at the pinned commit::

    git clone https://github.com/carolinewang01/naht /tmp/naht-ref
    git -C /tmp/naht-ref checkout 7599442046d6d55f452e6f7a58a22895f1aadb62
    python3.12 -m venv /tmp/poam-env
    /tmp/poam-env/bin/pip install --no-deps -r \\
        scripts/paper_experiments/implementation_checks/requirements.txt
    /tmp/poam-env/bin/python \\
        scripts/paper_experiments/implementation_checks/generate_poam_reference.py \\
        --naht-repo /tmp/naht-ref

It first checks that ``--naht-repo`` is at the exact pinned commit, then writes
``tests/fixtures/baseline_donor/poam.npz`` and ``poam_reference.json``. The run is
deterministic: seeded NumPy and PyTorch, one thread, deterministic algorithms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch as th
from torch.nn import functional as torch_f

NAHT_COMMIT = "7599442046d6d55f452e6f7a58a22895f1aadb62"
REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "baseline_donor"
NPZ_PATH = FIXTURE_DIR / "poam.npz"
META_PATH = FIXTURE_DIR / "poam_reference.json"

BATCH_SIZE = 2
T_FULL = 6
N_AGENTS = 3
OBS_DIM = 6
ACT_DIM = 4
ED_HIDDEN = 8
EMBED_DIM = 6
N_LAYERS = 1
ED_LR = 0.05
OPTIM_EPS = 1e-5
CLIP_NORM = 1.0


class _FakeBatch:
    """Minimal EpisodeBatch-compatible mapping matching upstream indexing."""

    def __init__(self, data: dict[str, th.Tensor]) -> None:
        """Store episode tensors and expose batch_size and max_seq_length."""
        self._data = data
        self.batch_size = int(data["obs"].shape[0])
        self.max_seq_length = int(data["obs"].shape[1])

    def __getitem__(self, key: str) -> th.Tensor:
        """Return one stored tensor by field name."""
        return self._data[key]


def _sha256_file(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_naht_commit(naht_repo: Path) -> str:
    """Verify that ``naht_repo`` is checked out at ``NAHT_COMMIT``."""
    result = subprocess.run(
        ["git", "-C", str(naht_repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = result.stdout.strip()
    if commit != NAHT_COMMIT:
        raise SystemExit(f"naht checkout is at {commit}, expected {NAHT_COMMIT}")
    return commit


def _param_dict(encoder: th.nn.Module, decoder: th.nn.Module) -> dict[str, th.Tensor]:
    """Collect the 18 named encoder and decoder parameter tensors."""
    enc_params = dict(encoder.named_parameters())
    dec_params = dict(decoder.named_parameters())
    return {
        "enc_rnn_weight_ih": enc_params["rnn.weight_ih"],
        "enc_rnn_weight_hh": enc_params["rnn.weight_hh"],
        "enc_rnn_bias_ih": enc_params["rnn.bias_ih"],
        "enc_rnn_bias_hh": enc_params["rnn.bias_hh"],
        "enc_fc0_weight": enc_params["fc_list.0.weight"],
        "enc_fc0_bias": enc_params["fc_list.0.bias"],
        "enc_emb_weight": enc_params["embedding.weight"],
        "enc_emb_bias": enc_params["embedding.bias"],
        "dec_fc1_weight": dec_params["fc1.weight"],
        "dec_fc1_bias": dec_params["fc1.bias"],
        "dec_fc1_0_weight": dec_params["fc1_list.0.weight"],
        "dec_fc1_0_bias": dec_params["fc1_list.0.bias"],
        "dec_out1_weight": dec_params["out1.weight"],
        "dec_out1_bias": dec_params["out1.bias"],
        "dec_fc2_weight": dec_params["fc2.weight"],
        "dec_fc2_bias": dec_params["fc2.bias"],
        "dec_fc2_0_weight": dec_params["fc2_list.0.weight"],
        "dec_fc2_0_bias": dec_params["fc2_list.0.bias"],
        "dec_out2_weight": dec_params["out2.weight"],
        "dec_out2_bias": dec_params["out2.bias"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the POAM reference generator.

    Parameters
    ----------
    argv : list[str] or None, default=None
        Optional argument list; defaults to ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed arguments containing ``naht_repo``.
    """
    parser = argparse.ArgumentParser(
        description="Generate float64 POAM reference fixture from carolinewang01/naht."
    )
    parser.add_argument(
        "--naht-repo",
        type=Path,
        default=Path(os.environ["NAHT_REPO"]) if "NAHT_REPO" in os.environ else None,
        required="NAHT_REPO" not in os.environ,
        help=(
            "Path to a local checkout of https://github.com/carolinewang01/naht "
            f"at commit {NAHT_COMMIT} (or set NAHT_REPO)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Verify the pinned ``naht`` checkout, run POAM in float64, and write fixtures.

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
    naht_repo = cli.naht_repo.resolve()
    commit = _verify_naht_commit(naht_repo)
    naht_src = naht_repo / "src"
    if not (naht_src / "utils" / "encoder_decoder.py").is_file():
        raise SystemExit(f"missing src/utils/encoder_decoder.py under {naht_repo}")

    sys.path.insert(0, str(naht_src))
    from components.action_selectors import SoftPoliciesSelector
    from utils.encoder_decoder import (
        Decoder,
        Encoder,
        build_decoder_inputs,
        build_decoder_targets,
        build_encoder_inputs,
    )

    th.use_deterministic_algorithms(True)
    th.set_num_threads(1)
    th.set_default_dtype(th.float64)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    batch_modes = [
        (False, False),
        (True, False),
        (False, True),
    ]

    arrays: dict[str, np.ndarray] = {}
    cases_meta: list[dict[str, object]] = []

    for w_idx in range(3):
        for b_idx, (uncontrolled_only, use_bce) in enumerate(batch_modes):
            case_name = f"w{w_idx}_b{b_idx}"
            args = SimpleNamespace(
                n_agents=N_AGENTS,
                n_actions=ACT_DIM,
                ed_hidden_dim=ED_HIDDEN,
                hidden_dim=ED_HIDDEN,
                embed_dim=EMBED_DIM,
                n_ed_hidden_layers=N_LAYERS,
                use_orthogonal_init=True,
                ed_bce_loss=use_bce,
                ed_model_uncontrolled_only=uncontrolled_only,
                ed_lr=ED_LR,
                optim_eps=OPTIM_EPS,
                ed_grad_norm_clip=CLIP_NORM,
            )
            th.manual_seed(1000 + w_idx * 17 + b_idx)
            encoder = Encoder(args, OBS_DIM + ACT_DIM, ED_HIDDEN, EMBED_DIM).double()
            decoder = Decoder(
                args, EMBED_DIM + N_AGENTS, ED_HIDDEN, OBS_DIM, ACT_DIM
            ).double()
            with th.no_grad():
                rng_w = np.random.default_rng(2000 + w_idx * 31)
                for p in (*encoder.parameters(), *decoder.parameters()):
                    p.copy_(
                        th.from_numpy(
                            rng_w.normal(0.0, 0.25, size=tuple(p.shape)).astype(
                                np.float64
                            )
                        )
                    )

            pdict = _param_dict(encoder, decoder)
            for pname, param in pdict.items():
                arrays[f"{case_name}__param__{pname}"] = (
                    param.detach().cpu().numpy().copy()
                )

            rng = np.random.default_rng(3000 + w_idx * 101 + b_idx * 13)
            if use_bce:
                obs_np = rng.uniform(
                    0.05, 0.95, size=(BATCH_SIZE, T_FULL, N_AGENTS, OBS_DIM)
                ).astype(np.float64)
            else:
                obs_np = rng.normal(
                    0.0, 1.0, size=(BATCH_SIZE, T_FULL, N_AGENTS, OBS_DIM)
                ).astype(np.float64)
            act_idx = rng.integers(0, ACT_DIM, size=(BATCH_SIZE, T_FULL, N_AGENTS))
            act_oh_np = np.eye(ACT_DIM, dtype=np.float64)[act_idx]
            mask_np = np.ones((BATCH_SIZE, T_FULL - 1, N_AGENTS), dtype=np.float64)
            mask_np[0, 3:, 2] = 0.0
            mask_np[1, :, 1] = 0.0
            mask_np[1, 4, 0] = 0.0
            mask_full_np = np.concatenate(
                [mask_np, np.zeros((BATCH_SIZE, 1, N_AGENTS), dtype=np.float64)],
                axis=1,
            )

            batch = _FakeBatch(
                {
                    "obs": th.from_numpy(obs_np),
                    "actions_onehot": th.from_numpy(act_oh_np),
                }
            )
            mask_t = th.from_numpy(mask_np)
            mask_full_t = th.from_numpy(mask_full_np)

            obs_targ, act_targ_onehot, mask_targ = build_decoder_targets(
                n_agents=N_AGENTS,
                batch=batch,
                mask=mask_full_t,
                t=None,
                concat_agents=False,
                concat_obs_act=False,
            )
            obs_targ = obs_targ[:, :-1].detach()
            act_targ_onehot = act_targ_onehot[:, :-1].detach()
            mask_targ = mask_targ[:, :-1]

            encoder_input = build_encoder_inputs(
                n_agents=N_AGENTS, batch=batch, t=None, concat_obs_act=True
            )
            encoder_input = encoder_input[:, :-1]

            hidden = encoder.init_hidden(BATCH_SIZE)
            emb_steps = []
            for t in range(T_FULL - 1):
                x_t = encoder_input[:, t].reshape(-1, OBS_DIM + ACT_DIM)
                hidden = hidden.view(-1, ED_HIDDEN)
                emb_t, hidden = encoder(x_t, hidden)
                emb_steps.append(emb_t.view(BATCH_SIZE, N_AGENTS, EMBED_DIM))
            embeddings = th.stack(emb_steps, dim=1)
            final_h_out = hidden.view(BATCH_SIZE, N_AGENTS, ED_HIDDEN)

            emb_all = encoder.forward_all(encoder_input)
            assert th.allclose(embeddings, emb_all, atol=0.0, rtol=0.0)

            decoder_inputs = build_decoder_inputs(embeddings)
            decoded_obs, decoded_act_logits = decoder(decoder_inputs)

            selector = SoftPoliciesSelector(args)
            act_targ_labels = th.argmax(act_targ_onehot, dim=-1)
            log_prob, _ = selector.eval_action(
                agent_inputs=decoded_act_logits, actions=act_targ_labels
            )

            if args.ed_model_uncontrolled_only:
                obs_mask_mb = mask_targ
            else:
                obs_mask_mb = (
                    mask_t.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, 1, N_AGENTS - 1, 1)
                )
            log_prob = log_prob.unsqueeze(-1)
            act_mask_mb = mask_targ

            if args.ed_bce_loss:
                obs_loss = (
                    torch_f.binary_cross_entropy(
                        decoded_obs, obs_targ, reduction="none"
                    )
                    * obs_mask_mb
                ).sum() / obs_mask_mb.sum()
            else:
                obs_loss = (
                    torch_f.mse_loss(decoded_obs, obs_targ, reduction="none")
                    * obs_mask_mb
                ).sum() / obs_mask_mb.sum()
            act_loss = (-log_prob * act_mask_mb).sum() / act_mask_mb.sum()
            loss = obs_loss + act_loss

            ed_params = list(encoder.parameters()) + list(decoder.parameters())
            optim = th.optim.Adam(params=ed_params, lr=ED_LR, eps=OPTIM_EPS)
            optim.zero_grad()
            loss.backward()

            for pname, param in pdict.items():
                assert param.grad is not None
                arrays[f"{case_name}__grad__{pname}"] = (
                    param.grad.detach().cpu().numpy().copy()
                )

            grad_norm = float(th.nn.utils.clip_grad_norm_(ed_params, CLIP_NORM))
            optim.step()

            for pname, param in pdict.items():
                arrays[f"{case_name}__after__{pname}"] = (
                    param.detach().cpu().numpy().copy()
                )

            arrays[f"{case_name}__obs"] = obs_np
            arrays[f"{case_name}__actions_onehot"] = act_oh_np
            arrays[f"{case_name}__mask"] = mask_np
            arrays[f"{case_name}__encoder_input"] = encoder_input.detach().cpu().numpy()
            arrays[f"{case_name}__embeddings"] = embeddings.detach().cpu().numpy()
            arrays[f"{case_name}__final_h_out"] = final_h_out.detach().cpu().numpy()
            arrays[f"{case_name}__decoded_obs"] = decoded_obs.detach().cpu().numpy()
            arrays[f"{case_name}__decoded_act_logits"] = (
                decoded_act_logits.detach().cpu().numpy()
            )
            arrays[f"{case_name}__obs_loss"] = np.asarray(
                obs_loss.item(), dtype=np.float64
            )
            arrays[f"{case_name}__act_loss"] = np.asarray(
                act_loss.item(), dtype=np.float64
            )
            arrays[f"{case_name}__ed_loss"] = np.asarray(loss.item(), dtype=np.float64)
            arrays[f"{case_name}__grad_norm"] = np.asarray(grad_norm, dtype=np.float64)

            cases_meta.append(
                {
                    "name": case_name,
                    "w_idx": w_idx,
                    "b_idx": b_idx,
                    "ed_model_uncontrolled_only": uncontrolled_only,
                    "ed_bce_loss": use_bce,
                    "obs_loss": float(obs_loss.item()),
                    "act_loss": float(act_loss.item()),
                    "ed_loss": float(loss.item()),
                    "grad_norm": grad_norm,
                }
            )

    np.savez(NPZ_PATH, **arrays)
    meta = {
        "donor_repo": "https://github.com/carolinewang01/naht",
        "donor_commit": commit,
        "donor_license": "MIT",
        "donor_files_sha256": {
            "src/utils/encoder_decoder.py": _sha256_file(
                naht_src / "utils" / "encoder_decoder.py"
            ),
            "src/learners/poam_learner.py": _sha256_file(
                naht_src / "learners" / "poam_learner.py"
            ),
            "src/components/action_selectors.py": _sha256_file(
                naht_src / "components" / "action_selectors.py"
            ),
        },
        "generator_script": (
            "scripts/paper_experiments/implementation_checks/generate_poam_reference.py"
        ),
        "generator_sha256": _sha256_file(Path(__file__).resolve()),
        "archive_sha256": _sha256_file(NPZ_PATH),
        "array_count": len(arrays),
        "dtype": "float64",
        "torch_version": th.__version__,
        "numpy_version": np.__version__,
        "shapes": {
            "batch_size": BATCH_SIZE,
            "t_full": T_FULL,
            "t_train": T_FULL - 1,
            "n_agents": N_AGENTS,
            "obs_dim": OBS_DIM,
            "act_dim": ACT_DIM,
            "ed_hidden_dim": ED_HIDDEN,
            "embed_dim": EMBED_DIM,
            "n_ed_hidden_layers": N_LAYERS,
        },
        "optimizer": {
            "name": "Adam",
            "lr": ED_LR,
            "eps": OPTIM_EPS,
            "grad_norm_clip": CLIP_NORM,
        },
        "cases": cases_meta,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"wrote {NPZ_PATH} ({NPZ_PATH.stat().st_size:,} bytes, {len(arrays)} arrays) "
        f"and {META_PATH} from carolinewang01/naht@{commit[:8]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
