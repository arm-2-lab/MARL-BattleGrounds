"""Check that only an explicit continuation crosses a compiler-options change.

A real short MAPPO parent is saved while the execution identity names earlier
compiler options. Under the current options a plain resume of its checkpoint
refuses before training, and extend_training continues it into a child whose
saved execution carries the current options and whose continuation record
names both, parent and child; the child then resumes plainly under the same
options. The parent's files are unchanged. These CPU checks make no claim about
GPU kernels or speed.
"""

import json
from hashlib import sha256
from pathlib import Path

import pytest


def _files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def _latest(run_dir: Path) -> Path:
    latest = json.loads((run_dir / "latest_checkpoint.json").read_text())
    return run_dir / latest["relative_path"]


def test_only_a_continuation_crosses_a_compiler_options_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marl_battlegrounds.baselines.ppo import PPOConfig
    from marl_battlegrounds.training import (
        _compilation,
        checkpoints,
        extend_training,
        train,
    )
    from marl_battlegrounds.training.runner import TrainConfig

    identity = checkpoints.runtime_identity()
    monkeypatch.setattr(checkpoints, "runtime_identity", lambda: identity)
    current = _compilation.outer_jit_compiler_options()
    earlier = {"xla_gpu_autotune_level": 0}
    with monkeypatch.context() as patch:
        patch.setattr(_compilation, "outer_jit_compiler_options", lambda: dict(earlier))
        parent = train(
            TrainConfig(
                keep_past=0,
                num_envs=4,
                total_env_steps=8,
                seed=718,
                ppo=PPOConfig(rollout_length=2, epochs=1),
                checkpoint_interval_updates=1,
                metrics="none",
                verbose=False,
            ),
            output_dir=tmp_path / "parent",
        )
    saved = _latest(parent.run_dir)
    before = _files(parent.run_dir)
    assert (
        checkpoints.read_checkpoint_details(saved)["metadata"]["execution"][
            "compiler_options"
        ]
        == earlier
    )
    with pytest.raises(ValueError, match="execution"):
        train(resume_from=saved)
    child = extend_training(saved, additional_env_steps=4, output_dir=tmp_path / "c")
    assert child.completed_env_steps == parent.completed_env_steps + 4
    metadata = checkpoints.read_checkpoint_details(_latest(child.run_dir))["metadata"]
    assert metadata["execution"]["compiler_options"] == current
    assert metadata["continuation"]["compiler_options"] == {
        "parent": earlier,
        "child": current,
    }
    resumed = train(resume_from=_latest(child.run_dir))
    assert resumed.completed_env_steps == child.completed_env_steps
    assert _files(parent.run_dir) == before
