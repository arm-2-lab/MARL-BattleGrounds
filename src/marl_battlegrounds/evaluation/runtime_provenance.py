"""Describe the actual software and device used by a recorded run.

Runtime capture is host-only and may initialize JAX's default backend. JAX is
imported inside the capture call so ordinary metadata readers do not initialize
numerical devices just by importing this module. Records contain versions and
device descriptions, not machine paths, measured speed or guessed driver data.
This module also owns the one reader of the declared XLA_FLAGS string and the
execution_settings record that says, for each attempt of a pass, which compiler
options its game and network programs compiled under, when the package knows
them, and whether XLA's deterministic GPU mode was declared.
"""

from __future__ import annotations

import os
import platform as host_platform
import sys
from collections.abc import Mapping, Sequence
from importlib.metadata import version
from typing import Protocol, cast

from marl_battlegrounds._compiler_options import (
    autotune_cache_path,
    autotune_cache_sha256,
    declared_gpu_deterministic_ops,
    scrub_autotune_xla_flags,
)
from marl_battlegrounds.evaluation._replays.replay import RuntimeProvenanceV1
from marl_battlegrounds.evaluation.models import CodeRevisionV1


class _RuntimeClient(Protocol):
    """Minimum runtime-client fields read when describing an active JAX backend."""

    platform_version: str


class _RuntimeDevice(Protocol):
    """Minimum device fields needed to record backend hardware and runtime version."""

    device_kind: str
    client: _RuntimeClient


def capture_debugger_runtime_provenance_v1(
    code_revision: CodeRevisionV1,
    *,
    policy_execution_included: bool = False,
) -> RuntimeProvenanceV1:
    """Capture one path-free host/runtime record for a recording launch.

    Imports of numerical runtimes stay inside this recording-only call so an
    ordinary CLI parse or a read-only replay launch does not acquire a new
    simulator/runtime dependency.

    Parameters
    ----------
    code_revision : CodeRevisionV1
        Exact validated CodeRevisionV1 for this recording launch.
    policy_execution_included : bool
        Whether policy work belongs to the record,
        default False for manual debugger stepping.

    Returns
    -------
    RuntimeProvenanceV1
        RuntimeProvenanceV1 for one environment on the actual default JAX backend.

    Raises
    ------
    TypeError
        code_revision has another type or the inclusion flag is not bool.
    RuntimeError
        JAX exposes no selected device or invalid runtime metadata.

    This host-only call may initialize JAX devices. It reads installed package
    versions and returns metadata; it writes no files or local paths.
    """
    if type(code_revision) is not CodeRevisionV1:
        raise TypeError("code_revision must be exact CodeRevisionV1")
    if type(policy_execution_included) is not bool:
        raise TypeError("policy_execution_included must be an exact bool")
    return capture_runtime_provenance(
        code_revision.package_version,
        policy_execution_included=policy_execution_included,
    )


def capture_runtime_provenance(
    package_version: str,
    *,
    policy_execution_included: bool = True,
    num_envs: int = 1,
) -> RuntimeProvenanceV1:
    """Describe the active numerical runtime for one evaluation pass.

    Parameters
    ----------
    package_version : str
        Version of the MARL-BGs source/package being recorded.
    policy_execution_included : bool
        Whether policy execution is included in this
        run's declared work; default True.
    num_envs : int
        Environment count recorded in batch_shape=(num_envs,), default 1.

    Returns
    -------
    RuntimeProvenanceV1
        Validated RuntimeProvenanceV1 with Python/library versions, default
        backend, first device, runtime version and current JAX precision setting.
        driver_version is None because this function does not query the driver.

    Raises
    ------
    RuntimeError
        The selected backend has no device or its precision flag
        is not a boolean. JAX initialization errors also propagate.
    ValueError
        Supplied metadata violates the provenance model.

    Host-only: imports JAX here, may initialize the default backend, and reads
    installed distribution metadata. Missing distributions propagate their
    lookup error. No device timing, hardware speed claim or file write occurs.
    """

    import jax

    backend = jax.default_backend()
    runtime_devices = cast(
        list[_RuntimeDevice],
        cast(object, jax.devices(backend)),
    )
    devices = tuple(runtime_devices)
    if not devices:
        raise RuntimeError("the selected JAX backend exposes no runtime device")
    device = devices[0]
    device_name = getattr(device, "device_kind", None) or str(device)
    platform_version = device.client.platform_version
    runtime_version = " ".join(platform_version.split()) or None
    x64_enabled = cast(bool, cast(object, jax.config.read("jax_enable_x64")))
    if type(x64_enabled) is not bool:
        raise RuntimeError("JAX x64 configuration did not return a boolean")

    return RuntimeProvenanceV1(
        python_version=host_platform.python_version(),
        package_version=package_version,
        jax_version=version("jax"),
        jaxlib_version=version("jaxlib"),
        numpy_version=version("numpy"),
        pydantic_version=version("pydantic"),
        platform=host_platform.system().lower() or sys.platform,
        machine=host_platform.machine() or "unknown",
        backend=backend,
        device=device_name,
        driver_version=None,
        runtime_version=runtime_version,
        precision="float64" if x64_enabled else "float32",
        environment_count=num_envs,
        batch_shape=(num_envs,),
        policy_execution_included=policy_execution_included,
    )


def read_declared_xla_flags() -> str:
    """Return the XLA_FLAGS string this process declared, or "" when unset.

    Returns
    -------
    str
        The environment variable exactly as set, spaces included.

    Notes
    -----
    Host-only; reads the environment, nothing else. This is what was declared,
    not proof of what XLA parsed: changing the string after the backend starts
    proves nothing. Training's execution identity and evaluation's
    execution_settings both read it here.
    """
    return os.environ.get("XLA_FLAGS", "")


def capture_execution_settings(
    compiler_options: Mapping[str, object] | None,
) -> dict[str, object]:
    """Record the compiler options and declared XLA settings of this attempt.

    Parameters
    ----------
    compiler_options : mapping or None
        The options this attempt's game and network programs compiled under:
        outer_jit_compiler_options() for an evaluation pass on the JAX route;
        an empty mapping where they compiled under JAX's defaults (the host
        route, or collect_rollout without options); collect_rollout's own
        options otherwise. On the host route the empty mapping names the step
        and network programs; that pass's resets still compile under the
        policy, as on the JAX route. None when the package did not compile them and
        cannot know, as for replays a researcher's own loop writes.

    Returns
    -------
    dict
        ``compiler_options_by_attempt``: a one-item list holding a copy of
        compiler_options (None stays None); ``declared_xla_flags_by_attempt``:
        a one-item list holding this attempt's XLA_FLAGS string with any
        autotune table path replaced by ``sha256:<digest>`` or ``redacted``;
        ``declared_gpu_deterministic_ops``: declared_gpu_deterministic_ops of
        the declared flags; and, only when ``--xla_load_autotune_cache_from``
        is set, ``autotune_cache_sha256_by_attempt`` holding the table's
        lowercase hex SHA-256 digest.

    Notes
    -----
    Host-only. Evaluation and tournament passes save it beside
    runtime_provenance; a resumed pass merges attempts with
    merge_execution_settings, which pads attempts saved before the field with
    None. It records what was declared, not what XLA parsed: changing
    XLA_FLAGS after the backend starts proves nothing.
    """
    flags = read_declared_xla_flags()
    cache_path = autotune_cache_path(flags)
    cache_digest = autotune_cache_sha256(cache_path) if cache_path is not None else None
    declared = scrub_autotune_xla_flags(flags, cache_sha256=cache_digest)
    record: dict[str, object] = {
        "compiler_options_by_attempt": [
            None if compiler_options is None else dict(compiler_options)
        ],
        "declared_xla_flags_by_attempt": [declared],
        "declared_gpu_deterministic_ops": declared_gpu_deterministic_ops(flags),
    }
    if cache_digest is not None:
        record["autotune_cache_sha256_by_attempt"] = [cache_digest]
    return record


def merge_execution_settings(
    records: Sequence[Mapping[str, object] | None],
) -> dict[str, object]:
    """Combine execution_settings records, oldest first, into one record.

    Parameters
    ----------
    records : sequence of mapping or None
        One record per attempt or per pass. None stands for an attempt or
        pass that saved no record but has games.

    Returns
    -------
    dict
        ``compiler_options_by_attempt``: every attempt's compiler options in
        order, with None for an attempt saved before they were recorded or
        without a record; ``declared_xla_flags_by_attempt``: every attempt's
        string in order, with None for an unrecorded one;
        ``declared_gpu_deterministic_ops``:
        False if any record says False, otherwise None if any is None or
        unrecorded, otherwise True; and ``autotune_cache_sha256_by_attempt``
        (omitted when no attempt loaded an autotune table): every attempt's
        table SHA-256 digest in order, with None for attempts without one. An
        empty sequence gives empty lists and None.
    """
    options: list[object] = []
    flags: list[object] = []
    digests: list[object] = []
    has_digests = False
    states: list[object] = []
    for record in records:
        if record is None:
            options.append(None)
            flags.append(None)
            digests.append(None)
            states.append(None)
            continue
        attempts = record.get("declared_xla_flags_by_attempt")
        attempt_flags = (
            list(cast(Sequence[object], attempts))
            if isinstance(attempts, list)
            else [None]
        )
        flags.extend(attempt_flags)
        saved = record.get("compiler_options_by_attempt")
        options.extend(
            list(cast(Sequence[object], saved))
            if isinstance(saved, list)
            else [None] * len(attempt_flags)
        )
        saved_digests = record.get("autotune_cache_sha256_by_attempt")
        if isinstance(saved_digests, list):
            digest_items = list(cast(Sequence[object], saved_digests))
            digests.extend(digest_items)
            if any(item is not None for item in digest_items):
                has_digests = True
        else:
            digests.extend([None] * len(attempt_flags))
        states.append(record.get("declared_gpu_deterministic_ops"))
    merged = (
        False
        if any(state is False for state in states)
        else None
        if not states or any(state is not True for state in states)
        else True
    )
    result: dict[str, object] = {
        "compiler_options_by_attempt": options,
        "declared_xla_flags_by_attempt": flags,
        "declared_gpu_deterministic_ops": merged,
    }
    if has_digests:
        result["autotune_cache_sha256_by_attempt"] = digests
    return result


__all__ = [
    "capture_debugger_runtime_provenance_v1",
    "capture_execution_settings",
    "capture_runtime_provenance",
    "declared_gpu_deterministic_ops",
    "merge_execution_settings",
    "read_declared_xla_flags",
]
