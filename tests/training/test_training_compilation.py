"""Check the shared outer-JIT policy and read-only continuation identity.

Each caller receives its own options dictionary, with XLA's early launch off
under every policy: autotuning off and GPU matrix products left to cuBLAS by
default; autotune level 4, Triton GEMMs and
fail-on-cache-miss when ``XLA_FLAGS`` declares a readable
``--xla_load_autotune_cache_from=<path>`` file; or autotune level 4 and Triton
GEMMs without fail-on-cache-miss when only ``--xla_dump_autotune_cache_to=<path>``
is declared (rejecting bare, empty, missing, directory or unreadable paths and
refusing combinations with deterministic GPU ops). Every jax.jit in the
outer-program modules (the training runner and collection, evaluate, replay
analysis) passes compiler_options=outer_jit_compiler_options(), except the two
evaluate jits that also run inside traced programs, where JAX rejects options,
and the host route's evaluate step, which passes early_launch_off_options(), as
do the route-field build in reward_recipes and the simulator speed test;
the check reads the source, so removing the options from any site fails it. The
identity records current JAX settings, stable evaluation runtime fields,
including random-number settings that can change the next draw, the installed
cuBLAS version: nvidia-cublas (CUDA 13), else nvidia-cublas-cu12 (CUDA 12),
else None, and the autotune cache SHA-256 digest only when
``--xla_load_autotune_cache_from`` is set (replacing local autotune file paths
in ``declared_xla_flags`` with ``sha256:<digest>`` or ``redacted``). Capturing
it does not alter process settings. continuation_compiler_change records the
parent's and the current compiler options and refuses any other execution
difference (a JAX setting, the runtime, declared XLA_FLAGS, a changed
autotune_cache_sha256, a changed recorded nvidia-cublas version, missing
options); a parent that never recorded nvidia-cublas passes that field. These
host checks do not establish numerical equivalence or GPU compilation cost.
"""

import ast
import hashlib
import os
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import pytest

import marl_battlegrounds
from marl_battlegrounds._compiler_options import (
    autotune_cache_path,
    autotune_dump_path,
    outer_jit_compiler_options,
)
from marl_battlegrounds.training import _compilation
from marl_battlegrounds.training._compilation import (
    continuation_compiler_change,
    execution_identity,
)

EARLY_LAUNCH_OFF = {"xla_gpu_enable_pdl": False, "xla_gpu_enable_pdl_launch": False}
OPTIONS = {
    "xla_gpu_autotune_level": 0,
    "xla_gpu_enable_triton_gemm": False,
    **EARLY_LAUNCH_OFF,
}
AUTOTUNE_DUMP_OPTIONS = {
    "xla_gpu_autotune_level": 4,
    "xla_gpu_enable_triton_gemm": True,
    **EARLY_LAUNCH_OFF,
}
AUTOTUNE_CACHE_OPTIONS = {
    "xla_gpu_autotune_level": 4,
    "xla_gpu_enable_triton_gemm": True,
    "xla_fail_on_autotune_cache_miss": True,
    **EARLY_LAUNCH_OFF,
}


def test_options_are_independent_without_changing_global_settings() -> None:
    before = dict(os.environ)
    first = outer_jit_compiler_options()
    assert first == OPTIONS
    first["xla_gpu_autotune_level"] = 4
    assert outer_jit_compiler_options() == OPTIONS
    assert dict(os.environ) == before


def test_current_runtime_can_be_reused_without_recapturing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from marl_battlegrounds.evaluation import runtime_provenance

    def forbidden_capture(*args: object, **kwargs: object) -> None:
        pytest.fail("An already captured runtime must not be captured twice")

    monkeypatch.setattr(
        runtime_provenance, "capture_runtime_provenance", forbidden_capture
    )
    runtime: dict[str, Any] = {
        "backend": "cpu",
        "device": "test-kind",
        "runtime_version": "test-runtime",
        "precision": "float32",
        "batch_shape": [4],
        "timestamp": "not a continuation identity",
    }
    monkeypatch.setenv("XLA_FLAGS", "--declared-test-setting")
    before = dict(os.environ)
    result = execution_identity(runtime=runtime)
    assert result["runtime"] == {
        key: runtime[key]
        for key in ("backend", "device", "runtime_version", "precision")
    }
    assert result["compiler_options"] == outer_jit_compiler_options()
    assert result["declared_xla_flags"] == "--declared-test-setting"
    settings = cast(Any, jax.config)
    assert result["jax"] == {
        "enable_x64": settings.jax_enable_x64,
        "disable_jit": settings.jax_disable_jit,
        "default_matmul_precision": settings.jax_default_matmul_precision,
        "default_prng_impl": settings.jax_default_prng_impl,
        "threefry_partitionable": settings.jax_threefry_partitionable,
        "threefry_gpu_kernel_lowering": settings.jax_threefry_gpu_kernel_lowering,
        "enable_pgle": settings.jax_enable_pgle,
    }
    with jax.threefry_partitionable(not settings.jax_threefry_partitionable):
        changed = execution_identity(runtime=runtime)
    assert (
        changed["jax"]["threefry_partitionable"]
        != result["jax"]["threefry_partitionable"]
    )
    assert dict(os.environ) == before


def test_a_continuation_may_change_only_the_compiler_options() -> None:
    runtime = {
        "backend": "cpu",
        "device": "cpu",
        "runtime_version": None,
        "precision": "float32",
    }
    current = execution_identity(runtime=runtime)
    earlier = {**current, "compiler_options": {"xla_gpu_autotune_level": 0}}
    del earlier["nvidia_cublas"]
    assert continuation_compiler_change(earlier, current) == {
        "parent": {"xla_gpu_autotune_level": 0},
        "child": OPTIONS,
    }
    assert continuation_compiler_change(current, current) == {
        "parent": OPTIONS,
        "child": OPTIONS,
    }
    flipped = not current["jax"]["enable_x64"]
    for changed in (
        {**current, "nvidia_cublas": "0.0.0"},
        {**current, "declared_xla_flags": "--other-setting"},
        {**current, "jax": {**current["jax"], "enable_x64": flipped}},
        {**current, "runtime": {**runtime, "device": "another-kind"}},
        {**current, "schema_version": 2},
    ):
        with pytest.raises(ValueError, match=r"differs|changes"):
            continuation_compiler_change(changed, current)
    missing = {k: v for k, v in current.items() if k != "compiler_options"}
    with pytest.raises(ValueError, match="compiler options"):
        continuation_compiler_change(missing, current)
    with pytest.raises(ValueError, match="identities"):
        continuation_compiler_change(None, current)


OUTER_PROGRAM_MODULES = (
    "training/runner.py",
    "training/collection.py",
    "evaluation/evaluate.py",
    "evaluation/analysis.py",
    "training/reward_recipes.py",
    "experiments/speed.py",
)
# Outer-program jits off the shared policy, with the options function each
# passes. The first two also run inside traced programs (the JAX route's
# _jax_system_chunk, through _system_advance), where JAX rejects compiler options.
OFF_POLICY = {
    ("evaluation/evaluate.py", "_step_environment", None),
    ("evaluation/evaluate.py", "_update_members", None),
    ("evaluation/evaluate.py", "_host_step_environment", "early_launch_off_options"),
    ("training/reward_recipes.py", "build", "early_launch_off_options"),
    ("experiments/speed.py", "simulator_speed", "early_launch_off_options"),
}


def test_every_outer_jit_compiles_under_the_shared_policy() -> None:
    root = Path(marl_battlegrounds.__file__).parent
    without_policy: set[tuple[str, str, str | None]] = set()
    for name in OUTER_PROGRAM_MODULES:
        tree = ast.parse((root / name).read_text())
        parent = {
            child: node
            for node in ast.walk(tree)
            for child in ast.iter_child_nodes(node)
        }
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Attribute)
                and node.attr == "jit"
                and isinstance(node.value, ast.Name)
                and node.value.id == "jax"
            ):
                continue
            # The site is jax.jit(...), partial(jax.jit, ...) or a bare decorator.
            site = parent[node]
            keywords = site.keywords if isinstance(site, ast.Call) else []
            options = next(
                (
                    keyword.value.func.id
                    for keyword in keywords
                    if keyword.arg == "compiler_options"
                    and isinstance(keyword.value, ast.Call)
                    and isinstance(keyword.value.func, ast.Name)
                ),
                None,
            )
            if options == "outer_jit_compiler_options":
                continue
            owner: ast.AST = site
            while not isinstance(owner, (ast.FunctionDef, ast.Assign, ast.Module)):
                owner = parent[owner]
            if isinstance(owner, ast.Assign):
                owner = owner.targets[0]
            label = getattr(owner, "name", getattr(owner, "id", "<module>"))
            without_policy.add((name, label, options))
    assert without_policy == OFF_POLICY


def test_the_cublas_version_comes_from_either_cuda_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = {
        "backend": "gpu",
        "device": "test-kind",
        "runtime_version": "test-runtime",
        "precision": "float32",
    }
    for installed, expected in (
        ({"nvidia-cublas": "13.1.0", "nvidia-cublas-cu12": "12.9.1"}, "13.1.0"),
        ({"nvidia-cublas-cu12": "12.9.1"}, "12.9.1"),
        ({}, None),
    ):
        monkeypatch.setattr(_compilation, "_installed_version", installed.get)
        assert execution_identity(runtime=runtime)["nvidia_cublas"] == expected


def test_opt_in_autotune_cache_enables_options_and_records_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime: dict[str, Any] = {
        "backend": "cpu",
        "device": "cpu",
        "runtime_version": None,
        "precision": "float32",
    }
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    assert autotune_cache_path() is None
    assert autotune_dump_path() is None
    assert "autotune_cache_sha256" not in execution_identity(runtime=runtime)

    cache = tmp_path / "autotune.txt"
    payload = b"version: 3\nresults {}\n"
    cache.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    flags = (
        f"--xla_gpu_force_compilation_parallelism=1 "
        f"--xla_load_autotune_cache_from={cache}"
    )
    monkeypatch.setenv("XLA_FLAGS", flags)
    before = dict(os.environ)

    assert autotune_cache_path() == cache
    options = outer_jit_compiler_options()
    assert options == AUTOTUNE_CACHE_OPTIONS
    options["xla_gpu_autotune_level"] = 0
    assert outer_jit_compiler_options() == AUTOTUNE_CACHE_OPTIONS

    def _increment(value: jax.Array) -> jax.Array:
        return value + 1

    compiled = jax.jit(_increment, compiler_options=outer_jit_compiler_options())
    assert int(cast(jax.Array, compiled(jnp.asarray(2)))) == 3

    first = execution_identity(runtime=runtime)
    assert first["compiler_options"] == AUTOTUNE_CACHE_OPTIONS
    assert first["autotune_cache_sha256"] == digest
    assert first["declared_xla_flags"] == (
        f"--xla_gpu_force_compilation_parallelism=1 "
        f"--xla_load_autotune_cache_from=sha256:{digest}"
    )
    assert str(cache) not in first["declared_xla_flags"]
    assert dict(os.environ) == before

    assert continuation_compiler_change(first, first) == {
        "parent": AUTOTUNE_CACHE_OPTIONS,
        "child": AUTOTUNE_CACHE_OPTIONS,
    }
    cache.write_bytes(b"version: 3\nresults { }\n")
    mutated = execution_identity(runtime=runtime)
    assert mutated["autotune_cache_sha256"] != first["autotune_cache_sha256"]
    with pytest.raises(ValueError, match="differs"):
        continuation_compiler_change(first, mutated)

    without_cache = {k: v for k, v in first.items() if k != "autotune_cache_sha256"}
    with pytest.raises(ValueError, match="differs"):
        continuation_compiler_change(without_cache, first)


def test_opt_in_autotune_dump_enables_level4_triton_and_load_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime: dict[str, Any] = {
        "backend": "cpu",
        "device": "cpu",
        "runtime_version": None,
        "precision": "float32",
    }
    dump_target = tmp_path / "dumped.txt"
    monkeypatch.setenv("XLA_FLAGS", f"--xla_dump_autotune_cache_to={dump_target}")
    assert autotune_dump_path() == dump_target
    assert outer_jit_compiler_options() == AUTOTUNE_DUMP_OPTIONS
    dump_identity = execution_identity(runtime=runtime)
    assert dump_identity["compiler_options"] == AUTOTUNE_DUMP_OPTIONS
    assert "autotune_cache_sha256" not in dump_identity
    assert (
        dump_identity["declared_xla_flags"] == "--xla_dump_autotune_cache_to=redacted"
    )

    cache = tmp_path / "existing.txt"
    cache.write_bytes(b"version: 3\n")
    monkeypatch.setenv(
        "XLA_FLAGS",
        f"--xla_dump_autotune_cache_to={dump_target} "
        f"--xla_load_autotune_cache_from={cache}",
    )
    assert outer_jit_compiler_options() == AUTOTUNE_CACHE_OPTIONS


def test_autotune_flags_use_last_setting_and_reject_invalid_or_deterministic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache = tmp_path / "good.txt"
    cache.write_text("version: 3\n", encoding="utf-8")
    override = (
        f"--xla_load_autotune_cache_from={tmp_path / 'missing.txt'} "
        f"--xla_load_autotune_cache_from={cache}"
    )
    assert autotune_cache_path(override) == cache
    assert (
        autotune_cache_path(
            f"--xla_gpu_deterministic_ops=false --xla_load_autotune_cache_from={cache}"
        )
        == cache
    )

    directory = tmp_path / "dir"
    directory.mkdir()
    for bad in (
        "--xla_load_autotune_cache_from",
        "--xla_load_autotune_cache_from=",
        f"--xla_load_autotune_cache_from={cache} --xla_load_autotune_cache_from=",
        f"--xla_load_autotune_cache_from={tmp_path / 'missing.txt'}",
        f"--xla_load_autotune_cache_from={directory}",
        f"--xla_gpu_deterministic_ops=true --xla_load_autotune_cache_from={cache}",
        f"--xla_gpu_deterministic_ops --xla_load_autotune_cache_from={cache}",
        f"--xla_gpu_deterministic_ops=1 --xla_load_autotune_cache_from={cache}",
        "--xla_gpu_exclude_nondeterministic_ops=true "
        f"--xla_load_autotune_cache_from={cache}",
    ):
        with pytest.raises(ValueError, match="xla_load_autotune_cache_from"):
            autotune_cache_path(bad)
        monkeypatch.setenv("XLA_FLAGS", bad)
        with pytest.raises(ValueError, match="xla_load_autotune_cache_from"):
            outer_jit_compiler_options()

    for bad_dump in (
        "--xla_dump_autotune_cache_to",
        "--xla_dump_autotune_cache_to=",
        f"--xla_dump_autotune_cache_to={directory}",
        f"--xla_dump_autotune_cache_to={tmp_path / 'no_such_dir' / 'table.txt'}",
        "--xla_gpu_deterministic_ops=true "
        f"--xla_dump_autotune_cache_to={tmp_path / 'out.txt'}",
    ):
        with pytest.raises(ValueError, match="xla_dump_autotune_cache_to"):
            autotune_dump_path(bad_dump)
        monkeypatch.setenv("XLA_FLAGS", bad_dump)
        with pytest.raises(ValueError, match="xla_dump_autotune_cache_to"):
            outer_jit_compiler_options()

    if os.geteuid() != 0:
        unreadable = tmp_path / "unreadable.txt"
        unreadable.write_text("version: 3\n", encoding="utf-8")
        unreadable.chmod(0o000)
        try:
            with pytest.raises(ValueError, match="not readable"):
                autotune_cache_path(f"--xla_load_autotune_cache_from={unreadable}")
        finally:
            unreadable.chmod(0o600)
