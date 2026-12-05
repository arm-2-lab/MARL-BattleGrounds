"""Own training compilation settings, setup placement and continuation identity.

Training's outer JAX calls use the package's outer_jit_compiler_options (owned
by marl_battlegrounds._compiler_options, which evaluation shares). Pure numerical
helpers remain composable and do not set compiler options themselves. execution_identity
records the active runtime and numerical settings used to check a learner resume;
continuation_compiler_change checks and records the one execution change an
explicit continuation may make. Importing this module changes no JAX setting and
initializes no device.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, cast

from marl_battlegrounds._compiler_options import (
    autotune_cache_path,
    autotune_cache_sha256,
    outer_jit_compiler_options,
    scrub_autotune_xla_flags,
)

if TYPE_CHECKING:
    from jax.sharding import Sharding


def _installed_version(name: str) -> str | None:
    """Return an installed distribution's version, or None when it is absent."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def execution_identity(
    *, runtime: Mapping[str, object] | None = None
) -> dict[str, Any]:
    """Describe the current compilation policy and numerical runtime for resume.

    Parameters
    ----------
    runtime : mapping or None, default None
        Current evaluation runtime-provenance JSON, when already captured by the caller.
        Reuse its backend, device kind, runtime version and precision. None calls
        that shared capture owner and may initialize JAX's selected backend.
        Do not pass a saved or guessed record as the current runtime.

    Returns
    -------
    dict
        Fresh finite JSON with schema version, outer-JIT compiler options, stable
        runtime facts, current JAX precision/JIT/matmul/random settings, profile
        feedback use, declared XLA_FLAGS and ``nvidia_cublas``: the version of
        the installed cuBLAS package, which computes GPU matrix products under
        the default options: ``nvidia-cublas`` (the cuda13 extra), else
        ``nvidia-cublas-cu12`` (the cuda12 extra), else None (no NVIDIA cuBLAS
        package: a CPU, ROCm or TPU install). When ``XLA_FLAGS`` sets
        ``--xla_load_autotune_cache_from=<path>``, the dictionary also includes
        ``autotune_cache_sha256`` (the lowercase hex SHA-256 digest of that
        file's contents) and replaces the local path in ``declared_xla_flags``
        with ``sha256:<digest>`` so checkpoints and anonymous actor exports
        retain table identity without leaking host paths;
        ``--xla_dump_autotune_cache_to`` paths are replaced with ``redacted``.
        When neither flag is set, ``declared_xla_flags`` is unchanged and
        ``autotune_cache_sha256`` is omitted. No timestamp, process ID or
        compiled binary enters the identity. The device field is
        the actual JAX device kind, not a GPU UUID. The prepared launcher owns
        physical UUID/PCI checks.

    Raises
    ------
    ValueError
        ``XLA_FLAGS`` declares ``--xla_load_autotune_cache_from`` or
        ``--xla_dump_autotune_cache_to`` with an invalid path or alongside
        deterministic GPU ops.

    Notes
    -----
    Read-only host work; no model call, random key, file write or configuration
    change. XLA_FLAGS describes the current environment string. Changing that
    string after backend initialization does not prove parsed flags changed.
    Source and dependency identities remain owned by checkpoints.runtime_identity.
    """
    import jax

    from marl_battlegrounds.evaluation.runtime_provenance import (
        capture_runtime_provenance,
        read_declared_xla_flags,
    )

    if runtime is None:
        runtime = capture_runtime_provenance(version("marl-battlegrounds")).model_dump(
            mode="json"
        )
    settings = cast(Any, jax.config)
    compiler_options = outer_jit_compiler_options()
    cache_path = autotune_cache_path()
    cache_digest = autotune_cache_sha256(cache_path) if cache_path is not None else None
    identity: dict[str, Any] = {
        "schema_version": 1,
        "compiler_options": compiler_options,
        "runtime": {
            name: runtime[name]
            for name in ("backend", "device", "runtime_version", "precision")
        },
        "jax": {
            "enable_x64": settings.jax_enable_x64,
            "disable_jit": settings.jax_disable_jit,
            "default_matmul_precision": settings.jax_default_matmul_precision,
            "default_prng_impl": settings.jax_default_prng_impl,
            "threefry_partitionable": settings.jax_threefry_partitionable,
            "threefry_gpu_kernel_lowering": settings.jax_threefry_gpu_kernel_lowering,
            "enable_pgle": settings.jax_enable_pgle,
        },
        "declared_xla_flags": scrub_autotune_xla_flags(
            read_declared_xla_flags(), cache_sha256=cache_digest
        ),
        "nvidia_cublas": _installed_version("nvidia-cublas")
        or _installed_version("nvidia-cublas-cu12"),
    }
    if cache_digest is not None:
        identity["autotune_cache_sha256"] = cache_digest
    return identity


def continuation_compiler_change(
    parent_execution: object, current_execution: object
) -> dict[str, dict[str, object]]:
    """Check an explicit continuation's execution change and record both settings.

    Parameters
    ----------
    parent_execution : object
        The execution identity saved with the parent checkpoint.
    current_execution : object
        This process's execution identity (execution_identity()).

    Returns
    -------
    dict
        ``{"parent": ..., "child": ...}``: fresh copies of the parent's and the
        current compiler options. They are equal when nothing changed.

    Raises
    ------
    ValueError
        Either identity is not a mapping with a compiler-options mapping, or
        anything besides the compiler options differs: the schema version,
        runtime, a JAX setting, declared XLA_FLAGS, a recorded
        ``autotune_cache_sha256`` digest, or a recorded nvidia-cublas
        version. A parent saved before ``nvidia_cublas`` was recorded passes
        that field; such a parent was saved under the earlier options.

    Notes
    -----
    Only the explicit continuation route (extend_training) accepts this
    change. A plain resume still needs the whole identity equal, so one run
    segment never mixes compiler settings. Every outer training call reads
    outer_jit_compiler_options when it compiles, so the child compiles under the
    current options; no saved option is ever applied. Read-only host work.
    """
    if not isinstance(parent_execution, Mapping) or not isinstance(
        current_execution, Mapping
    ):
        raise ValueError("Continuation needs recorded execution identities")
    parent = cast(Mapping[str, object], parent_execution)
    current = cast(Mapping[str, object], current_execution)
    loose = {"compiler_options", "nvidia_cublas"}
    if {key: value for key, value in parent.items() if key not in loose} != {
        key: value for key, value in current.items() if key not in loose
    }:
        raise ValueError("Continuation execution differs beyond the compiler options")
    if "nvidia_cublas" in parent and parent["nvidia_cublas"] != current.get(
        "nvidia_cublas"
    ):
        raise ValueError("Continuation changes the nvidia-cublas version")
    before, after = parent.get("compiler_options"), current.get("compiler_options")
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        raise ValueError("Continuation needs recorded compiler options")
    return {
        "parent": dict(cast(Mapping[str, object], before)),
        "child": dict(cast(Mapping[str, object], after)),
    }


def _place_training_state[State](  # pyright: ignore[reportUnusedFunction]
    state: State, *, sharding: Sharding
) -> State:
    """Keep one device-placement rule for a numerical learner at host setup.

    state is any learner PyTree; sharding is its environment root key's selected
    placement. If every array is uncommitted, return the same tree so ordinary
    fresh starts keep their existing compilation signature. If any JAX array
    has explicit placement, place the whole tree once on sharding. This covers
    loaded actor weights mixed with fresh optimizer, replay and counter arrays.
    Values, shapes, dtypes and weak types stay unchanged. Arrays already on the
    selected device reuse their buffers; other placements can require a copy.

    This is host-only setup, never a per-update operation. It imports JAX when
    called but changes no JAX setting. Unsupported array placement errors from
    jax.device_put propagate.
    """
    import jax

    if not any(
        isinstance(leaf, jax.Array) and leaf.committed
        for leaf in jax.tree.leaves(state)
    ):
        return state
    return jax.device_put(state, sharding)
