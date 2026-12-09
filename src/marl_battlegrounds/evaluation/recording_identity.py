"""Identify recorded methods and ordered source banks at host setup.

Policy evaluation, raw System recording and replay metadata use these helpers.
Descriptions contain labels and available numerical/code evidence, never live
memory, sessions or learning outputs. A content hash identifies these recorded
facts; missing code or external-state evidence does not become a verified
controller merely because its description has a hash. Source-bank identities use
the existing configuration serialization and preserve source order.
``team_controller_names`` names the method that plays each of a team's five
slots (looking inside ``team(...)`` Systems); the live clients and replay
recording use it. These helpers perform no recording or method execution; the
writer owns verified-content caches.
"""

import json
import marshal
from collections.abc import Mapping, Sequence
from hashlib import sha256
from numbers import Number
from operator import itemgetter
from types import CodeType, FunctionType
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

from marl_battlegrounds.evaluation.models import canonical_digest_sha256

if TYPE_CHECKING:
    from marl_battlegrounds.core.types import EnvConfig
    from marl_battlegrounds.evaluation.policy_execution import Policy, System


@jax.jit
def _source_bank_values_equal(  # pyright: ignore[reportUnusedFunction]
    previous: tuple[jax.Array, ...], current: tuple[jax.Array, ...]
) -> jax.Array:
    """Compare verified immutable bank leaves on device and return one boolean.

    Parameters
    ----------
    previous, current : tuple of jax.Array
        Ordered source-bank leaves with matching shapes and dtypes. The caller
        checks that structure before entering this compiled helper. Previous
        leaves belong to a content-verified bank and must remain immutable.

    Returns
    -------
    jax.Array
        Scalar bool, true only when every leaf has identical bits. Floating
        values use a byte view so +0.0 cannot borrow the identity of -0.0.

    Notes
    -----
    This performs no host transfer, hashing or serialization. The writer reads
    the one result boolean and retains its existing verified digest on a match.
    Ordinary changed values reuse the compiled comparison for matching shapes.
    """
    equal = jnp.asarray(True)
    for old, new in zip(previous, current, strict=True):
        if jnp.issubdtype(old.dtype, jnp.floating):
            old = jax.lax.bitcast_convert_type(old, jnp.uint8)
            new = jax.lax.bitcast_convert_type(new, jnp.uint8)
        equal &= jnp.all(old == new)
    return equal


def ordered_source_bank_identity(
    source_configs: "EnvConfig",
) -> tuple[str, list[str], dict[str, object]]:
    """Hash the complete contents and order of an immutable source bank.

    Parameters
    ----------
    source_configs : EnvConfig
        One scalar configuration, or a numerical tree whose every leaf has a
        leading source axis of the same positive length. The active-mask shape
        is (10,) for one source or (N, 10) for a bank. Source order is significant.
        Callers own configuration validation and must not mutate or donate the
        bank while it is used for tracking or recording.

    Returns
    -------
    tuple[str, list[str], dict[str, object]]
        The lowercase SHA256 bank identity, ordered configuration identities,
        and identity-to-content mapping. Repeated equal sources keep repeated
        entries in the ordered list but share one content entry. Each digest
        uses the existing sorted compact JSON with a trailing newline.

    Raises
    ------
    TypeError
        The input is not EnvConfig, or its contents cannot be serialized.
    ValueError
        The source-bank shape is invalid, or JSON contains NaN or Infinity.

    Notes
    -----
    Host-only. Reading device leaves may synchronize and transfer their values.
    This neither writes files nor certifies a source-to-episode relationship.
    The writer owns caching; tracking calls this once during recorded setup.
    """
    from marl_battlegrounds.core.types import EnvConfig
    from marl_battlegrounds.evaluation.run_writer import (
        _json_bytes,  # pyright: ignore[reportPrivateUsage]
        configuration_identity,
    )

    if not isinstance(cast(object, source_configs), EnvConfig):
        raise TypeError("source_configs must be an EnvConfig source or batch")
    shape = np.shape(source_configs.agent_profile.active_mask)
    if shape == (10,):
        configs = [source_configs]
    elif len(shape) == 2 and shape[1] == 10 and shape[0] > 0:
        host_sources = jax.device_get(source_configs)
        configs = [
            jax.tree.map(itemgetter(index), host_sources) for index in range(shape[0])
        ]
    else:
        raise ValueError("source bank must contain one or more ten-slot configurations")
    contents: dict[str, object] = {}
    references: list[str] = []
    for config in configs:
        identifier, content = configuration_identity(config)
        references.append(identifier)
        contents[identifier] = content
    return sha256(_json_bytes(references)).hexdigest(), references, contents


def tree_digest(tree: object) -> str:
    """Hash numerical tree structure, leaf shapes, dtypes and bytes on the host.

    Parameters
    ----------
    tree : Any
        A numerical JAX tree, including an empty tree. Object/string leaves are
        not supported. Callers supply the actual snapshot they wish to identify.

    Returns
    -------
    str
        Full lowercase SHA256, preserving the existing frozen Policy digest.

    Raises
    ------
    TypeError
        A leaf is not a numerical array or scalar.

    Notes
    -----
    This reads device leaves and may synchronize. It neither freezes future
    execution nor changes the input. Do not call it on each action decision.
    """
    leaves = jax.tree.leaves(tree)
    if any(
        not isinstance(value, (jax.Array, np.ndarray, np.generic, Number))
        for value in leaves
    ):
        raise TypeError("recording digests require numerical tree leaves")
    structure = cast(object, jax.tree.structure(tree))
    digest = sha256(str(structure).encode())
    for value in jax.device_get(leaves):
        array = np.asarray(value)
        if array.dtype.kind not in "biufc":
            raise TypeError("recording digests require numerical tree leaves")
        header = f"{array.dtype.str}:{array.shape}".encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(np.ascontiguousarray(array).data)
    return digest.hexdigest()


def callable_name(function: object) -> str:
    """Return a callable's module and qualified name, or its type's name.

    This is a display reference, not proof of code or provider identity. The
    callable is not executed and no state attached to it is serialized.
    """
    owner = type(function)
    module = getattr(function, "__module__", owner.__module__)
    name = getattr(function, "__qualname__", owner.__qualname__)
    return f"{module}.{name}"


def policy_description(
    team: "Policy",
    variables: object,
    initial_carry: object,
    *,
    include_digests: bool,
) -> dict[str, object]:
    """Describe the explicitly frozen Policy snapshot used by an evaluator.

    Parameters
    ----------
    team : Policy
        Policy providing its name, callable, execution mode and checkpoint.
    variables : Any
        Actual numerical variables already frozen by the caller for this pass.
    initial_carry : Any
        Actual numerical actor-memory template already frozen by the caller.
    include_digests : bool
        True computes content/controller identities. False skips hashing and
        stores None in those fields.

    Returns
    -------
    dict[str, object]
        The existing Policy description, with variables_frozen=True and unchanged
        digest meanings. Inputs and the Policy are not changed.

    Raises
    ------
    TypeError
        Enabled numerical hashing encounters an unsupported leaf.

    Notes
    -----
    Host-only. This function records the caller's explicit freezing contract;
    it does not freeze values, verify checkpoint names or execute a method.
    """
    from marl_battlegrounds.evaluation.policy_execution import controller_identity

    return {
        "name": team.name,
        "checkpoint": team.checkpoint,
        "execution": team.execution,
        "variables_frozen": True,
        "callable_name": callable_name(team.apply),
        "controller_identity": controller_identity(team) if include_digests else None,
        "variables_digest": tree_digest(variables) if include_digests else None,
        "initial_carry_digest": tree_digest(initial_carry) if include_digests else None,
    }


def _numerical_evidence(value: object) -> str | None:
    """Hash supported numerical leaves, leaving opaque provider content unknown."""
    try:
        return tree_digest(value)
    except (TypeError, ValueError):
        return None


def _portable_code(code: CodeType) -> CodeType:
    """Remove file locations from Python code evidence, including nested functions.

    File paths and line positions do not identify behavior. Keep bytecode,
    constants, names and exception tables. The result is only used for hashing;
    it is never executed or substituted for a method's real code.
    """
    return code.replace(
        co_filename="",
        co_firstlineno=0,
        co_linetable=b"",
        co_consts=tuple(
            _portable_code(value) if isinstance(value, CodeType) else value
            for value in code.co_consts
        ),
    )


def _callable_evidence(function: object) -> dict[str, object] | None:
    """Describe a hook without calling it or traversing sessions and closures.

    A Python bytecode digest covers that function's code only. Closure values,
    mutable globals and provider state remain unverified. Non-Python callables
    keep their display name with unknown code content.
    """
    if function is None:
        return None
    python_function = isinstance(function, FunctionType)
    return {
        "callable_name": callable_name(function),
        "code_digest": sha256(
            marshal.dumps(_portable_code(function.__code__))
        ).hexdigest()
        if python_function
        else None,
        "code_scope": "python_function_bytecode" if python_function else "unknown",
        "closure_content": "unknown"
        if not python_function or function.__closure__
        else "none",
        "defaults_digest": _numerical_evidence(
            (function.__defaults__, function.__kwdefaults__)
        )
        if python_function
        else None,
        "external_state": "unknown",
    }


def _json_description(value: Mapping[str, object]) -> dict[str, object]:
    """Copy JSON-only registration facts; reject arbitrary objects and NaN."""
    return cast(dict[str, object], json.loads(json.dumps(dict(value), allow_nan=False)))


def normalize_system_registration(
    value: object, *, phase: str, frozen: bool = False
) -> tuple[str, dict[str, object]]:
    """Return a stable registration ID and truthful Policy/System metadata.

    Parameters
    ----------
    value : System, Policy, mapping or str
        Live method descriptor, existing serialized descriptor, or legacy label.
        Mapping values must be JSON-compatible. Labels carry no executable proof.
    phase : str
        Recording phase. Exactly "training" records parameters as evolving,
        even when a checkpoint label is present.
    frozen : bool
        False by default. True is the runner's explicit guarantee that supplied
        numerical parameters are the frozen execution snapshot. A serialized
        Policy description may carry that existing guarantee itself. Raw
        registration never freezes the method.

    Returns
    -------
    tuple[str, dict[str, object]]
        Full canonical SHA256 and a fresh JSON-ready description. Ordered
        components preserve team-local IDs. parameter_status is frozen,
        evolving or unknown. Unknown evidence stays None or explicitly unknown.

    Raises
    ------
    TypeError
        value is unsupported or serialized metadata contains non-JSON objects.
    ValueError
        Serialized metadata contains invalid numerical values.

    Notes
    -----
    Host-only and intended once per pass registration. Hashing may transfer
    numerical arrays. Callbacks are never invoked. Live recurrent memory,
    provider sessions and learning outputs are never inspected or serialized.
    Adapter initial-memory templates are numerical setup evidence, not live
    memory. An ID identifies available facts, not unknown external behavior.
    """
    from marl_battlegrounds.evaluation.policy_execution import Policy, System

    if isinstance(value, System):
        parameters = _numerical_evidence(value.variables)
        registration: dict[str, object] = {
            "kind": "system",
            "name": value.name,
            "checkpoint": value.checkpoint,
            "execution": value.execution,
            "components": _json_description({"items": value.components or ()})["items"],
            "variables_digest": parameters,
            "parameter_evidence": "registration_snapshot" if parameters else "unknown",
            "hooks": {
                "apply": _callable_evidence(value.apply),
                "init": _callable_evidence(value.init),
                "reset_memory": _callable_evidence(value.reset_memory),
            },
            "adapter_kind": ("shared" if value._shared else "independent")  # pyright: ignore[reportPrivateUsage]
            if value._policies  # pyright: ignore[reportPrivateUsage]
            else None,
            "adapter_policies": [],
        }
        if value.resource_scope is not None:
            registration["resource_scope"] = _callable_evidence(value.resource_scope)
        adapter_policies: list[dict[str, object]] = []
        for entry in value._policies:  # pyright: ignore[reportPrivateUsage]
            descriptor = policy_description(
                entry, entry.variables, entry.initial_carry, include_digests=True
            )
            descriptor["variables_frozen"] = bool(frozen and phase != "training")
            descriptor["apply"] = _callable_evidence(entry.apply)
            adapter_policies.append(descriptor)
        registration["adapter_policies"] = adapter_policies
        frozen = frozen and parameters is not None
    elif isinstance(value, Policy):
        parameters = _numerical_evidence(value.variables)
        template = _numerical_evidence(value.initial_carry)
        from marl_battlegrounds.evaluation.policy_execution import controller_identity

        registration = {
            "kind": "policy",
            "name": value.name,
            "checkpoint": value.checkpoint,
            "execution": value.execution,
            "callable_name": callable_name(value.apply),
            "controller_identity": controller_identity(value),
            "variables_digest": parameters,
            "initial_carry_digest": template,
            "components": [{"name": value.name}],
            "hooks": {"apply": _callable_evidence(value.apply)},
            "parameter_evidence": "registration_snapshot" if parameters else "unknown",
        }
        frozen = frozen and parameters is not None
    elif isinstance(value, Mapping):
        registration = _json_description(cast(Mapping[str, object], value))
        registration.setdefault("kind", "policy")
        registration.setdefault(
            "components", [{"name": registration.get("name", "unknown")}]
        )
        frozen = frozen or registration.get("variables_frozen") is True
    elif isinstance(value, str):
        registration = {"kind": "unknown", "name": value, "components": []}
        frozen = False
    else:
        raise TypeError(
            "recorded policies must be Systems, Policies, descriptions or names"
        )
    components = registration.get("components")
    if not isinstance(components, list) or any(
        not isinstance(component, dict)
        or not isinstance(component.get("name"), str)
        or not component["name"].strip()
        for component in cast(list[object], components)
    ):
        raise ValueError(
            "recorded components must be an ordered list with nonempty names"
        )
    status = "evolving" if phase == "training" else "frozen" if frozen else "unknown"
    registration["parameter_status"] = status
    registration["variables_frozen"] = status == "frozen"
    return canonical_digest_sha256(registration), registration


def team_controller_names(
    method: "Policy | System", class_ids: Sequence[int]
) -> tuple[str, str, str, str, str]:
    """Name the controller that chooses each of one team's five slots.

    The live clients show these names beside each champion, and new replays
    record them, so a team built from several methods still says which method
    plays which champion. Each name is a method's own display name, kept
    exactly as it was given ("tdm-beta" stays "tdm-beta").

    Parameters
    ----------
    method : Policy or System
        The method that plays the team. A Policy, a ``shared_policy`` adapter
        or an ordinary System names every slot with its own name. An
        ``independent_policies`` System names slot k with its k-th Policy. A
        ``team(...)`` System names each slot with the member that owns it,
        looking inside nested teams; class selectors (``slots=["Mage"]``) use
        ``class_ids``. A ``pool(...)`` System picks its member anew for each
        game, so every slot gets the pool's own name; so does a slot whose
        owner changes between the layouts of a team that draws one per game.
    class_ids : sequence of int
        The team's five class IDs in team-local slot order (slot 0 first):
        1 Mage, 2 Warrior, 3 Hunter, 4 Rogue, 5 Priest, and 0 for an unused
        slot. Only class selectors read them.

    Returns
    -------
    tuple of five str
        One nonempty name for each team-local slot 0 to 4. A slot that no
        team member owns (an unused slot, or a class selector that matches
        nothing there) gets the whole method's name.

    Raises
    ------
    TypeError
        method is neither a Policy nor a System.
    ValueError
        class_ids does not hold exactly five entries.

    Notes
    -----
    Host-only. It reads the method's names, its component table and a team's
    small Boolean slot table (which may copy that table from the device). It
    never calls the method, reads weights, or changes anything. Names are
    display text, not identities: policy IDs and digests stay in the recorded
    policy assignments.

    Examples
    --------
    >>> import marl_battlegrounds as marl_bgs
    >>> from marl_battlegrounds.evaluation.recording_identity import (
    ...     team_controller_names,
    ... )
    >>> mixed = marl_bgs.team(
    ...     marl_bgs.load_method("tdm-alpha"),
    ...     marl_bgs.load_method("tdm-beta"),
    ...     slots=[[0, 1, 2], [3, 4]],
    ... )
    >>> team_controller_names(mixed, [1, 2, 3, 4, 5])
    ('tdm-alpha', 'tdm-alpha', 'tdm-alpha', 'tdm-beta', 'tdm-beta')
    """
    from marl_battlegrounds.evaluation.policy_execution import (
        Policy,
        System,
        _execution,  # pyright: ignore[reportPrivateUsage]
    )

    classes = tuple(int(value) for value in class_ids)
    if len(classes) != 5:
        raise ValueError("class_ids must hold the team's five class IDs")
    if isinstance(method, Policy):
        name = method.name
        return name, name, name, name, name
    if not isinstance(cast(object, method), System):
        raise TypeError("team_controller_names needs a Policy or a System")
    _, names = _slot_names(
        _execution(method),
        method.variables,
        tuple(method.components or ()),
        method.name,
        classes,
    )
    return cast(tuple[str, str, str, str, str], names)


def _slot_names(
    execution: object,
    variables: object,
    components: tuple[dict[str, object], ...],
    name: str | None,
    classes: tuple[int, ...],
) -> tuple[str, tuple[str, ...]]:
    """Return one System's display name and the names of its five slots.

    execution is the System's static call structure (``_execution``),
    variables its numerical values and components its own component table
    (for a team member: just that member's block). name is the System's
    display name, or None for a nested adapter or team, whose name this
    rebuilds the way ``shared_policy``, ``independent_policies``, ``team``
    and ``pool`` build it. classes holds the team's five class IDs. Reads only;
    recurses once per nested team.
    """
    from marl_battlegrounds.evaluation.policy_execution import (
        _composition,  # pyright: ignore[reportPrivateUsage]
        _CompositionVariables,  # pyright: ignore[reportPrivateUsage]
        _SystemExecution,  # pyright: ignore[reportPrivateUsage]
    )

    execution = cast(_SystemExecution, execution)
    if execution.policies:
        policy_names = [str(component["name"]) for component in components]
        if name is None:
            name = policy_names[0] if execution.shared else " / ".join(policy_names)
        if execution.shared:
            return name, (name,) * 5
        return name, tuple(
            policy_names[slot] if slot < len(policy_names) else name
            for slot in range(5)
        )
    owner = _composition(execution)
    if owner is None:
        name = "Unknown controller" if name is None else name
        return name, (name,) * 5
    values = cast(_CompositionVariables, variables)
    members: list[tuple[str, tuple[str, ...]]] = []
    for index, member in enumerate(owner.members):
        start = owner.offsets[index]
        fallback = owner.fallback_ids[index]
        members.append(
            _slot_names(
                member,
                values.members[index],
                components[start : start + member.component_count],
                None if fallback < 0 else str(components[fallback]["name"]),
                classes,
            )
        )
    if name is None:
        name = ("Pool: " if owner.pooled else "Team: ") + " / ".join(
            member_name for member_name, _ in members
        )
    if owner.pooled:
        return name, (name,) * 5
    table = np.asarray(jax.device_get(values.slots), dtype=np.bool_)
    names: list[str] = []
    for slot, class_id in enumerate(classes):
        choices: set[str] = set()
        for layout in table if table.ndim == 3 else table[None]:
            owners = [
                index
                for index in range(len(members))
                if layout[index, slot]
                or (1 <= class_id <= 5 and layout[index, 4 + class_id])
            ]
            choices.add(members[owners[0]][1][slot] if owners else name)
        names.append(choices.pop() if len(choices) == 1 else name)
    return name, tuple(names)
