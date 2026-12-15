"""Own the compiler options of the package's outer JAX programs.

Training and evaluation compile their outer programs with matrix products
under outer_jit_compiler_options, so a learner update, a training collection, a
validation game and an evaluation game on the JAX route all compile one way;
replay analysis's block programs do too. The route-field build in reward_recipes
and the simulator speed test keep JAX's defaults apart from
``early_launch_off_options()``. Training's small host-called saved-boundary
checks, which hold no loop and no matrix product, keep JAX's defaults, where the
options choose nothing. Nested
helpers set no options: JAX rejects options on a nested jit, and an outer
program's options already cover everything compiled inside it. An evaluation
pass with a host-executed team (the host route) compiles its environment step
with ``early_launch_off_options()`` only, and its network calls, which also run
inside traced programs, under JAX's defaults. When ``XLA_FLAGS`` includes
``--xla_load_autotune_cache_from=<path>``, outer programs opt into that saved
autotune table with cache misses disallowed; when ``XLA_FLAGS`` includes
``--xla_dump_autotune_cache_to=<path>`` without the load flag, outer programs
enable level-4 Triton autotuning so XLA can dump a loadable table; when neither
flag is present, the default no-autotune cuBLAS policy applies. Every policy
turns XLA's early launch off (``early_launch_off_options``), as do the battle
client's compiled programs and ``collection.collect_rollout`` unless its caller
says otherwise. Module-level outer jits (``evaluation/evaluate.py``,
``training/collection.py``) call ``outer_jit_compiler_options()`` when their
module is imported, so a malformed autotune flag in ``XLA_FLAGS`` raises
``ValueError`` at import time. Importing this module itself imports only the
Python standard library, changes no JAX setting and initializes no device.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

_AUTOTUNE_CACHE_FLAG = "--xla_load_autotune_cache_from"
_AUTOTUNE_DUMP_FLAG = "--xla_dump_autotune_cache_to"
_DETERMINISTIC_FLAG = "--xla_gpu_deterministic_ops"
_EXCLUDE_NONDETERMINISTIC_FLAG = "--xla_gpu_exclude_nondeterministic_ops"
_DETERMINISTIC_FLAGS = (_DETERMINISTIC_FLAG, _EXCLUDE_NONDETERMINISTIC_FLAG)


def _deterministic_flag_state(tokens: list[str], flag: str) -> bool | None:
    """Return the last boolean state of ``flag`` in whitespace-split tokens."""
    state: bool | None = False
    prefix = f"{flag}="
    for token in tokens:
        if token == flag:
            state = True
        elif token.startswith(prefix):
            setting = token.split("=", 1)[1]
            state = True if setting == "true" else False if setting == "false" else None
    return state


def declared_gpu_deterministic_ops(flags: str) -> bool | None:
    """Say whether a declared XLA_FLAGS string turns deterministic GPU ops on.

    Parameters
    ----------
    flags : str
        An ``XLA_FLAGS`` string, split on whitespace.

    Returns
    -------
    bool or None
        The last ``--xla_gpu_deterministic_ops`` setting wins: the bare flag
        or ``=true`` gives True, ``=false`` gives False, and any other value
        (``=1``, ``=True``) gives None, meaning unknown. No such flag gives
        False.
    """
    return _deterministic_flag_state(flags.split(), _DETERMINISTIC_FLAG)


def _active_deterministic_flag(tokens: list[str]) -> str | None:
    """Return the first deterministic GPU flag that is on or unknown, or None."""
    for flag in _DETERMINISTIC_FLAGS:
        if _deterministic_flag_state(tokens, flag) is not False:
            return flag
    return None


def _declared_path_flag(flags: str | None, flag: str) -> tuple[str | None, list[str]]:
    """Return the last ``flag=<value>`` value in ``flags`` and all tokens."""
    raw = os.environ.get("XLA_FLAGS", "") if flags is None else flags
    tokens = raw.split()
    prefix = f"{flag}="
    selected: str | None = None
    for token in tokens:
        if token == flag:
            raise ValueError(f"{flag} requires '=<path>'")
        if token.startswith(prefix):
            selected = token.split("=", 1)[1]
    if selected is not None:
        if not selected:
            raise ValueError(f"{flag} requires a non-empty file path")
        deterministic = _active_deterministic_flag(tokens)
        if deterministic is not None:
            raise ValueError(
                f"{flag} cannot be combined with {deterministic}: a saved "
                "autotune table is not supported with deterministic GPU ops"
            )
    return selected, tokens


def autotune_cache_path(flags: str | None = None) -> Path | None:
    """Return the validated autotune cache path declared in ``XLA_FLAGS``, or None.

    Parameters
    ----------
    flags : str or None, default None
        An ``XLA_FLAGS`` string split on whitespace. ``None`` reads the current
        ``XLA_FLAGS`` environment variable (or ``""`` when unset). Paths
        containing whitespace are not supported.

    Returns
    -------
    Path or None
        The path from the last ``--xla_load_autotune_cache_from=<path>`` token
        after verifying it is an existing readable file, or ``None`` when
        ``--xla_load_autotune_cache_from`` does not appear in ``flags``.

    Raises
    ------
    ValueError
        ``flags`` contains a bare ``--xla_load_autotune_cache_from`` token
        without ``=``, an empty value after ``=``, a path that does not point
        to an existing readable file, or combines the flag with deterministic
        GPU ops (``--xla_gpu_deterministic_ops`` or
        ``--xla_gpu_exclude_nondeterministic_ops``).

    Notes
    -----
    Host-only; reads ``os.environ`` (when ``flags`` is ``None``) and opens the
    declared file read-only only when the flag is present. Changes no global
    JAX or environment setting. Failing fast on a bad path or incompatible
    deterministic flag prevents XLA from silently falling back to live tuning
    or ignoring the saved table.
    """
    selected, _ = _declared_path_flag(flags, _AUTOTUNE_CACHE_FLAG)
    if selected is None:
        return None
    path = Path(selected)
    if not path.is_file():
        raise ValueError(
            f"{_AUTOTUNE_CACHE_FLAG} path is not an existing file: {selected!r}"
        )
    try:
        with path.open("rb"):
            pass
    except OSError as exc:
        raise ValueError(
            f"{_AUTOTUNE_CACHE_FLAG} path is not readable: {selected!r}"
        ) from exc
    return path


def autotune_dump_path(flags: str | None = None) -> Path | None:
    """Return the validated autotune dump path declared in ``XLA_FLAGS``, or None.

    Parameters
    ----------
    flags : str or None, default None
        An ``XLA_FLAGS`` string split on whitespace. ``None`` reads the current
        ``XLA_FLAGS`` environment variable (or ``""`` when unset). Paths
        containing whitespace are not supported.

    Returns
    -------
    Path or None
        The path from the last ``--xla_dump_autotune_cache_to=<path>`` token
        after verifying it is not an existing directory and its parent folder
        exists, or ``None`` when ``--xla_dump_autotune_cache_to`` does not
        appear in ``flags``.

    Raises
    ------
    ValueError
        ``flags`` contains a bare ``--xla_dump_autotune_cache_to`` token
        without ``=``, an empty value after ``=``, a directory path, a path
        whose parent directory does not exist, or combines the flag with
        deterministic GPU ops.

    Notes
    -----
    Host-only; creates no file or directory and changes no global JAX or
    environment setting.
    """
    selected, _ = _declared_path_flag(flags, _AUTOTUNE_DUMP_FLAG)
    if selected is None:
        return None
    path = Path(selected)
    if path.is_dir():
        raise ValueError(
            f"{_AUTOTUNE_DUMP_FLAG} path must be a file, not a directory: {selected!r}"
        )
    if not path.parent.is_dir():
        raise ValueError(
            f"{_AUTOTUNE_DUMP_FLAG} parent directory does not exist: {selected!r}"
        )
    return path


def autotune_cache_sha256(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of a saved autotune cache file.

    Parameters
    ----------
    path : Path
        Existing readable autotune cache file.

    Returns
    -------
    str
        64-character lowercase hexadecimal SHA-256 digest of the file bytes.

    Notes
    -----
    Read-only host I/O; streams the file with ``hashlib.file_digest``.
    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def scrub_autotune_xla_flags(flags: str, *, cache_sha256: str | None = None) -> str:
    """Replace local autotune cache file paths in ``XLA_FLAGS`` with safe tokens.

    Parameters
    ----------
    flags : str
        Declared ``XLA_FLAGS`` string.
    cache_sha256 : str or None, default None
        Lowercase hex SHA-256 digest of the loaded autotune table. When
        present, ``--xla_load_autotune_cache_from=<path>`` becomes
        ``--xla_load_autotune_cache_from=sha256:<cache_sha256>``.

    Returns
    -------
    str
        ``flags`` unchanged when neither ``--xla_load_autotune_cache_from=``
        nor ``--xla_dump_autotune_cache_to=`` appears; otherwise a
        space-joined string with load paths replaced by ``sha256:<digest>``
        (or ``redacted`` if ``cache_sha256`` is ``None``) and dump paths
        replaced by ``redacted``.

    Notes
    -----
    Keeping host paths out of saved execution identities prevents private path
    leaks in checkpoints and anonymous actor exports while still distinguishing
    different autotune table contents by digest.
    """
    load_prefix = f"{_AUTOTUNE_CACHE_FLAG}="
    dump_prefix = f"{_AUTOTUNE_DUMP_FLAG}="
    tokens = flags.split()
    if not any(t.startswith((load_prefix, dump_prefix)) for t in tokens):
        return flags
    load_value = f"sha256:{cache_sha256}" if cache_sha256 is not None else "redacted"
    cleaned: list[str] = []
    for token in tokens:
        if token.startswith(load_prefix):
            cleaned.append(f"{load_prefix}{load_value}")
        elif token.startswith(dump_prefix):
            cleaned.append(f"{dump_prefix}redacted")
        else:
            cleaned.append(token)
    return " ".join(cleaned)


def early_launch_off_options() -> dict[str, int | bool]:
    """Return a fresh compiler-options dictionary that turns XLA's early launch off.

    On compute capability 9.0 and newer, XLA may start a kernel before the one
    ahead of it finishes (programmatic dependent launch). Inside ``scan`` and
    ``fori_loop``, XLA's own kernels can then read the previous iteration's loop
    counter (openxla/xla#54913), which silently changes results. Training and
    evaluation outer programs, replay analysis, route-field builds, simulator
    speed tests, the battle client's compiled programs, and
    ``collection.collect_rollout`` (by default) pass these options, alone or
    inside ``outer_jit_compiler_options``; turning early launch off moves no
    number of a correct run.

    Returns
    -------
    dict
        ``{"xla_gpu_enable_pdl": False, "xla_gpu_enable_pdl_launch": False}``, a
        new dictionary on every call.
    """
    return {"xla_gpu_enable_pdl": False, "xla_gpu_enable_pdl_launch": False}


def outer_jit_compiler_options() -> dict[str, int | bool]:
    """Return a fresh compiler-options dictionary for an outer JAX program.

    By default (when ``XLA_FLAGS`` sets neither
    ``--xla_load_autotune_cache_from`` nor ``--xla_dump_autotune_cache_to``),
    ``xla_gpu_autotune_level`` 0 turns off timing-based kernel selection so
    separate compilations make the same default choices, and
    ``xla_gpu_enable_triton_gemm`` False leaves matrix products to NVIDIA's
    cuBLAS library without live timing. At JAX's default precision both cuBLAS
    and Triton kernels compute in TF32, so the choice moves only the last bits
    of a product, not its number format.

    When ``XLA_FLAGS`` declares ``--xla_load_autotune_cache_from=<path>`` with
    an existing readable file, this opts into that saved autotune table by
    enabling autotune level 4, Triton GEMMs and ``xla_fail_on_autotune_cache_miss``
    so any missing HLO shape fails compilation instead of running live timing.
    When ``XLA_FLAGS`` declares only ``--xla_dump_autotune_cache_to=<path>``,
    this enables autotune level 4 and Triton GEMMs without fail-on-miss so XLA
    can tune and dump a complete loadable table. When both flags are present,
    the load options win.

    Every policy also turns XLA's early launch off
    (``early_launch_off_options``).

    Returns
    -------
    dict
        A new dictionary on every call, with ``early_launch_off_options()`` and:
        ``{"xla_gpu_autotune_level": 0, "xla_gpu_enable_triton_gemm": False}``
        by default;
        ``{"xla_gpu_autotune_level": 4, "xla_gpu_enable_triton_gemm": True}``
        when only ``--xla_dump_autotune_cache_to=<path>`` is set; or
        ``{"xla_gpu_autotune_level": 4, "xla_gpu_enable_triton_gemm": True,
        "xla_fail_on_autotune_cache_miss": True}`` when
        ``--xla_load_autotune_cache_from=<path>`` is set in ``XLA_FLAGS``.

    Raises
    ------
    ValueError
        ``XLA_FLAGS`` declares ``--xla_load_autotune_cache_from`` or
        ``--xla_dump_autotune_cache_to`` with an invalid path or alongside
        deterministic GPU ops.

    Notes
    -----
    This changes no global JAX or environment setting. Pass the result only to
    a top-level jax.jit; JAX rejects options on nested jit calls, so a program a
    researcher compiles around ``env.step`` keeps JAX's defaults. The settings
    control GPU compilation and change no CPU kernel choice. This policy alone
    makes no promise across different devices, libraries or compiler flags.
    Training records it in its execution identity; evaluation records, per
    pass, the options its games compiled under (this policy on the JAX route,
    JAX's defaults on the host route) in its execution settings.
    """
    if autotune_cache_path() is not None:
        return {
            "xla_gpu_autotune_level": 4,
            "xla_gpu_enable_triton_gemm": True,
            "xla_fail_on_autotune_cache_miss": True,
            **early_launch_off_options(),
        }
    if autotune_dump_path() is not None:
        return {
            "xla_gpu_autotune_level": 4,
            "xla_gpu_enable_triton_gemm": True,
            **early_launch_off_options(),
        }
    return {
        "xla_gpu_autotune_level": 0,
        "xla_gpu_enable_triton_gemm": False,
        **early_launch_off_options(),
    }
