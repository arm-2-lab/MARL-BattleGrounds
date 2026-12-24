"""Verify the built-in training split before collection or recording recovery.

Preparation reads one mode's installed resources and their scientific
authorities once at host setup. The frozen binding records the finite built-in
content closure; it admits no external datasets, replays, feedback or seed
schedules. New Team Deathmatch bindings are version 3: they record the declared
winning scores and the Red Zone depth every source configuration uses. Other
modes' bindings are version 4, which adds the task and records its own maps'
resolved config V3 identities. Version 1 and 2 bindings (saved before Red Zone
scoring) stay readable as records, but prepare_training_content refuses to
rebuild or resume them. read_saved_binding reads a binding saved under earlier
Core rules that its mode's equivalent set lists as one under this code's.
pinned_opponent_evidence records what is known about a pinned training
opponent's own training content and controller exposure; it never refuses a
method, and it cannot certify a researcher's undeclared outside influences. The returned
threshold-major numerical bank is separate from this host evidence and shared by
compiled samplers. This module uses base dependencies only and runs no episode.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any, Literal, Self, cast

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import (
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
    model_validator,
)

from marl_battlegrounds._task_settings import (
    DEFAULT_RED_ZONE_DEPTHS,
    DEFAULT_SCORE_THRESHOLDS,
    TaskName,
    check_task_name,
)
from marl_battlegrounds.core.config import maximum_team_deathmatch_score_threshold
from marl_battlegrounds.core.types import EnvConfig
from marl_battlegrounds.evaluation.catalog import (
    build_resolved_env_config,
    build_static_mechanics_catalog_v1,
)
from marl_battlegrounds.evaluation.models import (
    REQUIRED_SCHEMA_BINDINGS_V4,
    ContentAddressedIdentityV1,
    EvaluationModel,
    canonical_digest_sha256,
    canonical_json_bytes,
)
from marl_battlegrounds.evaluation.recording_identity import (
    ordered_source_bank_identity,
)
from marl_battlegrounds.evaluation.scenario import ResolvedScenarioSpecificationV3
from marl_battlegrounds.modes.team_deathmatch._assets import (
    MapGeometry,
    TDMMapInfo,
    TDMScenarioInfo,
    scenario_content,
)
from marl_battlegrounds.modes.team_deathmatch.scenarios import (
    _prepared_scenario_specification,  # pyright: ignore[reportPrivateUsage]
    build_tdm_qualification_seed_schedule,
)
from marl_battlegrounds.tasks import (
    _load_tdm_scenario,  # pyright: ignore[reportPrivateUsage]
    balanced_spawn_configs,
    canonical_tournament_rosters,
    make_standard_config,
    maps_for_task,
    scenarios_for_task,
)
from marl_battlegrounds.training.config import (
    _validate_red_zone_depth as _validate_red_zone_depth,  # pyright: ignore[reportPrivateUsage]
)

type _Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
_SHARED_NAMES = ("static-mechanics", "evaluation-schemas", "simulator-rules")
# The largest finite float32 value. Used as a width that never binds, because a
# binding records no map widths (Core checks each map's width instead).
# prepare_training_content's refusal for bindings saved before Red Zone scoring.
_SAVED_BEFORE_RED_ZONE = (
    "This training content was saved before Red Zone scoring (content binding "
    "version {version}, one point per kill). This version cannot rebuild it. "
    "Resuming that experiment needs the original source environment that "
    "created it."
)
# Simulator-rules identities of earlier Core code whose rules for one mode equal
# this code's, one set per mode, so a change to one mode's rules strands no other
# mode's runs. An entry is admitted only on that mode's evidence (its goldens or
# the resimulation check) and holds only while that evidence passes: a Core
# change that alters a mode's play on purpose removes the entry. Team
# Deathmatch's entries are Season 0's Core, the last before the Capture the
# Flag and King of the Hills fields, under which its goldens were recorded
# (tests/environment/test_tdm_goldens.py), and each later Core that plays the
# same goldens: the one with those fields but no flag rules yet, the one with
# the flag rules but before the King of the Hills checks, the one with those
# checks but before captures, the one with captures but before Capture the
# Flag's objective rows, and the one with those rows but before King of the
# Hills' rules. The flag rules and captures changed Capture the Flag's play, and
# the objective rows its agents' inputs, so its first entry is the Core with
# those rows but before King of the Hills' rules, which plays the same Capture
# the Flag games bit for bit (the resimulation check). Both sets end with the
# Core with King of the Hills' rules but before the GPU collision kernel, the
# faster sight test and ``env.observe``, whose games both modes play bit for
# bit (the goldens and the resimulation check, on the CPU). With the GPU
# collision kernel, ``tests/core/test_gpu_solver_kernel.py`` proves the same
# bits on the A40 and the RTX 5090; ``scripts/dev/check_gpu.sh`` runs it on any
# other card.
_EQUIVALENT_SIMULATOR_RULES: Mapping[TaskName, frozenset[str]] = {
    "tdm": frozenset(
        {
            "a6854eb7721cfbeb027dacca1aa9205ff64a9502cca71ab4458b1b655ca1f893",
            "6081c1fc85c3f1f231faddb04ac53e52f347b8998cd91bc40434d2ba1c5f2d74",
            "1439a5f293e6ea97a4727c46c2ab3ee9efd95e964aabcf0dbcaea2bf7c3fc201",
            "5f3adbfd49c1580fb88b31a60917e7a0769600d49d9a0331e11f9100577701bb",
            "11017963813c699c49e9597f0805dc2c2236b03fc506d0a5e9ca4c30410de4f7",
            "52e290618144a1373e9b52495f89c4892dd7a64a6100ff0930336c072a9ee408",
            "d0263e0264fdde822289b22bec65bbda7d5342da096f0f317d561a227ff143f8",
        }
    ),
    "ctf": frozenset(
        {
            "52e290618144a1373e9b52495f89c4892dd7a64a6100ff0930336c072a9ee408",
            "d0263e0264fdde822289b22bec65bbda7d5342da096f0f317d561a227ff143f8",
        }
    ),
}


class _MapContent(EvaluationModel):
    """Bind one installed map's verified layout and ordinary configuration.

    info retains the catalog's resource hash and unverified authored-file
    provenance. layout hashes resolved float32 geometry only. configuration
    hashes the full canonical 5v5 configuration: a resolved-env-config version 1
    record in binding versions 1 and 2, and a version 2 record, which includes
    the Red Zone depth, in binding version 3. Neither identity grants a use;
    the parent binding checks the ordered split independently of display labels.
    """

    kind: Literal["map"] = "map"
    info: TDMMapInfo
    layout: ContentAddressedIdentityV1
    configuration: ContentAddressedIdentityV1


class _ProtectedScenario(EvaluationModel):
    """Retain one protected start and its existing recording-check instrument.

    info retains resource and authoring evidence. layout uses the same format
    as ordinary maps. root identifies the configuration, exact state, roster
    and horizon independently of a seed schedule. pressure is the verified
    controller identity. qualification_specification is the complete existing
    two-coordinate recording check, not a full evaluation sampling plan.
    """

    kind: Literal["protected-scenario"] = "protected-scenario"
    info: TDMScenarioInfo
    layout: ContentAddressedIdentityV1
    root: ContentAddressedIdentityV1
    pressure: ContentAddressedIdentityV1
    qualification_specification: ResolvedScenarioSpecificationV3


class TrainingContentBinding(EvaluationModel):
    """Keep immutable, versioned evidence for the built-in content selection.

    Attributes
    ----------
    schema_id, schema_version, eligibility_version
        Version 1 keeps the original 42 K20 sources. Version 2 adds the ordered
        score_thresholds declaration. Both were saved before Red Zone scoring
        (one point per kill), record resolved-env-config version 1 map
        identities and hash REQUIRED_SCHEMA_BINDINGS_V3; their saved bytes stay
        valid, but prepare_training_content no longer builds or resumes them.
        Version 3, built for Team Deathmatch, requires score_thresholds and
        red_zone_depth, records resolved-env-config version 2 map identities
        and hashes REQUIRED_SCHEMA_BINDINGS_V4. Version 4, built for every
        other mode, adds task and records its own maps' resolved-env-config
        version 3 identities; it hashes the same REQUIRED_SCHEMA_BINDINGS_V4.
        The content use rules (eligibility_version) remain version 1
        throughout.
    maps
        Ordered 52 verified map records of the binding's mode
        (tasks.maps_for_task). IDs 0-41 are training, 42-46 validation, and
        47-51 test. Scientific layouts are distinct across all map roots.
        Every map configuration identity uses the binding's Red Zone depth.
    protected_scenarios
        The mode's ordered protected starts (tasks.scenarios_for_task): Team
        Deathmatch's eight, Capture the Flag's none yet, with their
        controllers and recording-check specifications. Their layouts cannot
        occur in training or validation.
    shared_definitions
        Ordered identities for mechanics, supported schemas and executable Core
        rules. These shared dependencies are allowed in every content role.
    source_bank
        Full 256-bit identity of the ordered configuration bank. Each threshold
        contributes 42 rows in map order; threshold blocks keep declared order.
        Every row carries the binding's Red Zone depth.
    source_configurations
        Ordered source configuration identities under the recording bank format.
    canonical_digest
        Canonical SHA-256 of this entire record, excluding this field itself.
        Includes audit metadata. Resume instead compares scientific_projection().
    score_thresholds
        Distinct positive integer winning scores, default (20,). Version 1
        omits this field when saved, preserving its historical bytes and hash.
        Version 2 requires scores other than (20,). Version 3 must state the
        field, (20,) included.
    red_zone_depth
        Team Deathmatch Red Zone depth in map units that every source and map
        configuration uses. 0.0 keeps one point per kill; the default for new
        content is DEFAULT_TDM_RED_ZONE_DEPTH (5.0). Required in version 3,
        where it must be a finite float with a positive sign (-0.0 is
        refused) and, when positive, a normal float32 value (Core's scalar
        rules; Core checks the map width while the bank is built). None in
        versions 1 and 2, which reject the field and omit it when saved.
        Version 4 requires 0.0: other modes have no Red Zone.
    task
        The mode the content plays, a name tasks.make accepts. Version 4 must
        state a task other than "tdm"; versions 1 to 3 are Team Deathmatch's,
        reject the field and omit it when saved, so their bytes and digests
        stay as they were.

    Notes
    -----
    Tuple-backed strict models reject unknown kinds, fields and versions. There
    is no external dependency-reference surface: required dependencies are fully
    embedded, so unresolved or cyclic external references are rejected. Original
    authored source paths/hashes are provenance; their files are never opened.
    Current installed resource hashes are verified during preparation. Historical
    audit bytes need not equal harmless repackaging of current resources.
    """

    schema_id: Literal["marl_battlegrounds.training_content"] = (
        "marl_battlegrounds.training_content"
    )
    schema_version: Literal[1, 2, 3, 4] = 1
    eligibility_version: Literal[1] = 1
    maps: tuple[_MapContent, ...]
    protected_scenarios: tuple[_ProtectedScenario, ...]
    shared_definitions: tuple[ContentAddressedIdentityV1, ...]
    source_bank: ContentAddressedIdentityV1
    source_configurations: tuple[_Digest, ...]
    canonical_digest: _Digest
    score_thresholds: tuple[int, ...] = (20,)
    red_zone_depth: float | None = None
    task: TaskName = "tdm"

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Keep version-1 and version-2 serialization unchanged, with their digests.

        Version 1 drops score_thresholds and red_zone_depth; version 2 drops
        red_zone_depth; version 3 writes both; only version 4 writes task.
        """
        result = handler(self)
        if self.schema_version < 4:
            result.pop("task", None)
        if self.schema_version < 3:
            result.pop("red_zone_depth", None)
        if self.schema_version == 1:
            result.pop("score_thresholds", None)
        return result

    @model_validator(mode="after")
    def _validate_binding(self) -> Self:
        """Reject incomplete closure, forbidden overlap or a false record digest.

        Validation reads no files. Fresh preparation separately verifies current
        resources. Versions 3 and 4 must state score_thresholds and
        red_zone_depth, and the depth must pass Core's scalar rules; versions 1
        and 2 must not carry a depth. Version 4 must state a task other than
        "tdm" and depth 0.0; versions 1 to 3 must not carry a task. Return this
        frozen record; raise ValueError on disagreement.
        """
        if (self.schema_version == 4) != ("task" in self.model_fields_set) or (
            self.schema_version == 4 and self.task == "tdm"
        ):
            raise ValueError(
                'Version-4 training content states a task other than "tdm"; '
                "versions 1 to 3 are Team Deathmatch's and carry no task"
            )
        if self.schema_version >= 3:
            if (
                "score_thresholds" not in self.model_fields_set
                or self.red_zone_depth is None
            ):
                raise ValueError(
                    f"Version-{self.schema_version} training content requires "
                    "score_thresholds and red_zone_depth"
                )
            _validate_red_zone_depth(self.red_zone_depth)
            if self.schema_version == 4 and self.red_zone_depth != 0.0:
                raise ValueError(
                    f"Task {self.task!r} has no Red Zone; its depth must be 0.0"
                )
        elif (
            "red_zone_depth" in self.model_fields_set or self.red_zone_depth is not None
        ):
            raise ValueError(
                "Version-1 and version-2 training content was saved before Red "
                "Zone scoring and has no red_zone_depth"
            )
        _validate_score_thresholds(
            self.score_thresholds, red_zone_depth=self.red_zone_depth
        )
        if self.schema_version == 1 and self.score_thresholds != (20,):
            raise ValueError("Version-1 training content requires K20")
        if self.schema_version == 2 and self.score_thresholds == (20,):
            raise ValueError("K20-only training content uses version 1")
        if tuple(row.info.map_id for row in self.maps) != tuple(range(52)):
            raise ValueError("training content requires ordered maps 0 through 51")
        if tuple(row.info.scenario_id for row in self.protected_scenarios) != tuple(
            info.scenario_id for info in scenarios_for_task(self.task)
        ):
            raise ValueError(
                f"training content requires the protected scenarios of task "
                f"{self.task!r}"
            )
        configuration_version = {1: 1, 2: 1, 3: 2, 4: 3}[self.schema_version]
        for row in self.maps:
            expected = (
                "training"
                if row.info.map_id < 42
                else "validation"
                if row.info.map_id < 47
                else "test"
            )
            if row.info.split != expected:
                raise ValueError("map split disagrees with approved training selection")
            if (
                row.layout.identifier != "training-resolved-layout"
                or row.layout.version != 1
            ):
                raise ValueError("unsupported resolved layout identity")
            if (
                row.configuration.identifier != "resolved-env-config"
                or row.configuration.version != configuration_version
            ):
                raise ValueError("unsupported resolved configuration identity")
        layouts = tuple(row.layout.canonical_digest for row in self.maps)
        if len(set(layouts)) != 52:
            raise ValueError(
                "training, validation and test map layouts must be distinct"
            )
        for row in self.protected_scenarios:
            if (
                row.layout.identifier != "training-resolved-layout"
                or row.layout.version != 1
            ):
                raise ValueError("unsupported protected layout identity")
            if row.layout.canonical_digest in layouts[:47]:
                raise ValueError(
                    "protected scenario layout appears in training or validation"
                )
            if row.root != _scenario_root(row.info):
                raise ValueError(
                    "protected scenario root disagrees with its resolved start"
                )
            spec = row.qualification_specification
            if (
                spec.pressure_protocol != row.pressure
                or spec.resolved_config_digest_sha256
                != row.info.resolved_configuration_digest
                or spec.horizon != row.info.horizon
                or tuple(item.class_id for item in spec.roster_template)
                != row.info.class_ids
                or spec.seed_schedule != build_tdm_qualification_seed_schedule()
            ):
                raise ValueError(
                    "protected scenario dependencies disagree with the root"
                )
        if tuple(row.identifier for row in self.shared_definitions) != _SHARED_NAMES:
            raise ValueError(
                "required shared definitions are missing or have a forbidden role"
            )
        if any(row.version != 1 for row in self.shared_definitions):
            raise ValueError("unsupported shared definition version")
        if (
            self.source_bank.identifier != "ordered-source-bank"
            or self.source_bank.version != 1
            or len(self.source_configurations) != 42 * len(self.score_thresholds)
        ):
            raise ValueError(
                "Source bank requires 42 configuration identities per threshold"
            )
        # This existing recording format hashes compact sorted JSON plus newline.
        from hashlib import sha256

        from marl_battlegrounds.evaluation.run_writer import (
            _json_bytes,  # pyright: ignore[reportPrivateUsage]
        )

        if (
            sha256(_json_bytes(list(self.source_configurations))).hexdigest()
            != self.source_bank.canonical_digest
        ):
            raise ValueError("source bank order disagrees with its identity")
        if (
            canonical_digest_sha256(self, exclude={"canonical_digest"})
            != self.canonical_digest
        ):
            raise ValueError("training content binding digest mismatch")
        return self

    def scientific_projection(self) -> dict[str, object]:
        """Return the path-independent comparison used for training resume.

        Preserve resolved content, use roles, source order, controller rules, seed
        membership and specification endpoints. Versions 2 to 4 add score_thresholds;
        versions 3 and 4 also add red_zone_depth, so a resume at another depth is
        incompatible, and version 4 adds task. Exclude display wording, authored
        paths/revisions and raw-resource packaging. No files are read.
        """
        protected: list[dict[str, object]] = []
        for row in self.protected_scenarios:
            specification = row.qualification_specification.model_dump(mode="json")
            for name in (
                "canonical_digest_sha256",
                "authored_initial_condition",
            ):
                specification.pop(name)
            specification["layout"] = row.layout.model_dump(mode="json")
            protected.append(
                {
                    "kind": row.kind,
                    "scenario_id": row.info.scenario_id,
                    "root": row.root,
                    "specification": specification,
                }
            )
        result: dict[str, object] = {
            "schema_id": self.schema_id,
            "schema_version": self.schema_version,
            "eligibility_version": self.eligibility_version,
            "maps": tuple(
                {
                    "kind": row.kind,
                    "map_id": row.info.map_id,
                    "role": row.info.split,
                    "layout": row.layout,
                    "configuration": row.configuration,
                }
                for row in self.maps
            ),
            "protected_scenarios": protected,
            "shared_definitions": self.shared_definitions,
            "source_bank": self.source_bank,
            "source_configurations": self.source_configurations,
        }
        if self.schema_version >= 2:
            result["score_thresholds"] = self.score_thresholds
        if self.schema_version >= 3:
            result["red_zone_depth"] = self.red_zone_depth
        if self.schema_version == 4:
            result["task"] = self.task
        return result


@dataclass(frozen=True)
class PreparedTrainingContent:
    """Separate verified host evidence from the shared numerical source bank.

    Attributes
    ----------
    binding : TrainingContentBinding
        Immutable version-3 setup and resume evidence, including the declared
        winning scores and Red Zone depth. Keep outside JAX loops.
    source_configs : EnvConfig
        Canonical 5v5 source bank. Every array leaf starts with axis 42 times
        the threshold count. Each threshold block holds maps 0 through 41; row i
        belongs to training map i % 42. team_deathmatch_red_zone_depth is the
        binding's depth on every row (float32). Original spawn banks and other
        task defaults remain intact. Both spawn arrangements passed host
        validation. Do not mutate or donate the shared bank while samplers or
        recorders use it.
    """

    binding: TrainingContentBinding
    source_configs: EnvConfig


def _identity(name: str, payload: Mapping[str, object]) -> ContentAddressedIdentityV1:
    """Hash a finite payload into a named version-1 scientific identity."""
    return ContentAddressedIdentityV1(
        identifier=name, version=1, canonical_digest=canonical_digest_sha256(payload)
    )


def _layout_identity(geometry: MapGeometry) -> ContentAddressedIdentityV1:
    """Hash ordered map geometry after rounding every numerical value to float32.

    geometry uses world units and radians. Include unused obstacle and pad rows;
    exclude roster, rules, labels and paths. Reject nonfinite float32 results.
    Both ordinary maps and scenario configurations use this same representation.
    """
    payload = {
        name: np.asarray(value, dtype=np.float32).tolist()
        for name, value in geometry.model_dump().items()
    }
    return _identity(
        "training-resolved-layout", {"format": "training-resolved-layout@1", **payload}
    )


def _config_geometry(config: EnvConfig) -> MapGeometry:
    """Extract the ordered scalar layout from a concrete configuration on the host."""
    return MapGeometry.model_validate_json(
        canonical_json_bytes(
            {
                name: np.asarray(getattr(config, name), dtype=np.float32).tolist()
                for name in (
                    "map_width",
                    "map_height",
                    "obstacles",
                    "team_spawn_pad_positions",
                )
            }
        )
    )


def _scenario_root(info: TDMScenarioInfo) -> ContentAddressedIdentityV1:
    """Identify a validated scenario's owned start independently of its schedule."""
    return _identity(
        "protected-scenario-root",
        {
            "configuration": info.resolved_configuration_digest,
            "initial_state": info.resolved_initial_state_digest,
            "class_ids": info.class_ids,
            "team_sizes": info.team_sizes,
            "horizon": info.horizon,
        },
    )


def _executable_tree(source: str) -> str:
    """Return one Python source's syntax tree without its bare strings, as text.

    Every statement that is only a string is removed: module, class and
    function docstrings, and later ones such as a NamedTuple field's docstring.
    Such a statement does nothing when the code runs, so documentation,
    comments and formatting never change the result, and any other edit does.
    A source that does not parse, such as a Core file still being written,
    gives its exact text instead, so preparation still works and any edit to
    it still changes the result. Host-only.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            statements = getattr(node, field, None)
            if isinstance(statements, list):
                statements[:] = [
                    statement
                    for statement in cast(list[ast.stmt], statements)
                    if not (
                        isinstance(statement, ast.Expr)
                        and isinstance(statement.value, ast.Constant)
                        and isinstance(statement.value.value, str)
                    )
                ]
    return ast.dump(tree, include_attributes=False)


def _shared_definitions() -> tuple[ContentAddressedIdentityV1, ...]:
    """Identify common rules without treating shared use as protected leakage.

    Read every installed Core Python source (each .py file under core/, in
    subfolders too, keyed and sorted by its path inside core/, so a new or
    moved Core file is always covered) and hash their syntax trees without
    bare strings (_executable_tree). Formatting, comments and docstrings, field
    docstrings included, do not change this executable identity. The mechanics
    catalog and schema versions retain their existing owners. The
    evaluation-schemas identity hashes REQUIRED_SCHEMA_BINDINGS_V4, the bindings
    of version 3 content; version 1 and 2 bindings recorded
    REQUIRED_SCHEMA_BINDINGS_V3 and keep those saved bytes, which are never
    rebuilt. This finite read belongs only at setup.
    """
    sources: dict[str, str] = {}
    folders = [("", files("marl_battlegrounds").joinpath("core"))]
    while folders:
        prefix, folder = folders.pop()
        for item in folder.iterdir():
            if item.is_dir():
                folders.append((f"{prefix}{item.name}/", item))
            elif item.name.endswith(".py"):
                sources[f"{prefix}{item.name}"] = item.read_text()
    bodies = {path: _executable_tree(sources[path]) for path in sorted(sources)}
    return (
        _identity("static-mechanics", {"catalog": build_static_mechanics_catalog_v1()}),
        _identity("evaluation-schemas", {"bindings": REQUIRED_SCHEMA_BINDINGS_V4}),
        _identity("simulator-rules", bodies),
    )


def read_saved_binding(
    saved: TrainingContentBinding | Mapping[str, object],
) -> TrainingContentBinding:
    """Check a saved binding and state it under this code's equivalent Core rules.

    Parameters
    ----------
    saved : TrainingContentBinding or Mapping[str, object]
        A binding, or its JSON mapping, as a checkpoint or run saved it.

    Returns
    -------
    TrainingContentBinding
        The saved binding. When its simulator-rules identity is one that its
        own mode's set in ``_EQUIVALENT_SIMULATOR_RULES`` lists (the binding's
        task; versions 1 to 3 are Team Deathmatch's), that identity is replaced
        by this code's and the record digest recomputed, so a run saved under
        earlier, equivalent Core rules compares equal to the same content under
        this Core. Every other field keeps its saved value.

    Raises
    ------
    ValueError
        The saved record fails validation, including its own digest check,
        which runs on the saved bytes before any replacement.

    Notes
    -----
    Host-only. Reads the Core sources once (``_shared_definitions``) only
    when a listed identity is found. Writes no files.
    """
    binding = TrainingContentBinding.model_validate_json(canonical_json_bytes(saved))
    equivalent = _EQUIVALENT_SIMULATOR_RULES[binding.task]
    if not any(
        row.identifier == "simulator-rules" and row.canonical_digest in equivalent
        for row in binding.shared_definitions
    ):
        return binding
    rules = next(
        row for row in _shared_definitions() if row.identifier == "simulator-rules"
    )
    restated = binding.model_copy(
        update={
            "shared_definitions": tuple(
                rules if row.identifier == "simulator-rules" else row
                for row in binding.shared_definitions
            )
        }
    )
    return restated.model_copy(
        update={
            "canonical_digest": canonical_digest_sha256(
                restated, exclude={"canonical_digest"}
            )
        }
    )


def _maximum_score_threshold(red_zone_depth: float | None) -> int:
    """Return the largest winning score a training content binding may declare.

    Parameters
    ----------
    red_zone_depth : float or None
        The binding's checked Red Zone depth in map units, or None for a
        version 1 or 2 binding saved before Red Zone scoring.

    Returns
    -------
    int
        Versions 1 and 2 (None) keep 2**24 - 4 (16,777,212), their original
        one-point bound. Version 3 uses Core's
        maximum_team_deathmatch_score_threshold for its depth: 16,777,212 at
        depth 0.0 and 16,777,207 at a positive depth.

    Notes
    -----
    The one place this module reads a score bound. Pure host arithmetic.
    """
    if red_zone_depth is None:
        return 2**24 - 4
    return maximum_team_deathmatch_score_threshold(red_zone_depth)


def _validate_score_thresholds(
    values: tuple[int, ...], *, red_zone_depth: float | None = None
) -> None:
    """Require a nonempty tuple of distinct supported positive integer scores.

    Parameters
    ----------
    values : tuple[int, ...]
        Declared winning scores in source-bank order.
    red_zone_depth : float or None, default=None
        Checked Red Zone depth in map units that selects the upper bound
        through _maximum_score_threshold. None means a binding saved before
        Red Zone scoring.

    Raises
    ------
    TypeError
        values is not a nonempty tuple, or holds a bool or non-int value.
    ValueError
        A value repeats or falls outside [1, bound].

    Notes
    -----
    This host check changes no files and allocates no numerical arrays.
    """
    if not isinstance(cast(object, values), tuple) or not values:
        raise TypeError("score_thresholds must be a nonempty tuple")
    if any(type(value) is not int for value in values):
        raise TypeError("score_thresholds must contain Python integers, not bool")
    bound = _maximum_score_threshold(red_zone_depth)
    if len(set(values)) != len(values) or any(
        not 1 <= value <= bound for value in values
    ):
        raise ValueError(f"score_thresholds must be distinct scores in [1, {bound}]")


def prepare_training_content(
    *,
    expected: TrainingContentBinding | Mapping[str, object] | None = None,
    score_thresholds: tuple[int, ...] | None = None,
    red_zone_depth: float | None = None,
    task: TaskName | None = None,
) -> PreparedTrainingContent:
    """Verify one mode's built-in content and prepare sources for declared scores.

    Parameters
    ----------
    expected : TrainingContentBinding | Mapping[str, object] | None
        Saved version 3 or 4 binding, or its JSON mapping. Defaults to a fresh
        setup. Revalidate its structure and digest, then compare scientific
        content with the installed package. Historical locations and harmless
        labels may differ. A binding saved under Season 0's Core rules is read
        through read_saved_binding, so it compares equal to the same content
        under this Core. A version 1 or 2 binding (saved before Red Zone
        scoring) is refused first, before any validation or file read.
    score_thresholds : tuple[int, ...] or None, default=None
        Distinct supported positive integer winning scores, in source-bank order.
        None uses expected.score_thresholds when resuming, otherwise the
        task's winning score alone ((20,) for "tdm", (3,) for "ctf"). Each
        score adds maps 0..41 as a complete block. Other rules stay unchanged.
    red_zone_depth : float or None, default=None
        Team Deathmatch Red Zone depth in map units for every map and source
        configuration. 0.0 keeps one point per kill. None uses
        expected.red_zone_depth when resuming, otherwise the task's
        DEFAULT_RED_ZONE_DEPTHS entry (5.0 for "tdm", 0.0 for "ctf", which
        accepts only 0.0). A given value must be a Python float that Core
        accepts on every installed map (finite, positive sign, a normal float32
        value when positive, at most the map width). A value that differs from
        the saved depth makes a resume incompatible.
    task : TaskName or None, default=None
        The mode whose maps, scenarios and configs to prepare. None uses
        expected's task when resuming (a version 3 binding is "tdm"),
        otherwise "tdm". "tdm" builds a version 3 binding byte for byte as
        before; any other task builds version 4. A task that differs from the
        saved one makes a resume incompatible.

    Returns
    -------
    PreparedTrainingContent
        Current immutable binding (version 3 for "tdm", 4 otherwise) and
        shared EnvConfig bank of that mode's configs, with float32, int32 and
        Boolean leaves. Source order is threshold, then map 0..41.

    Raises
    ------
    TypeError
        score_thresholds or red_zone_depth has the wrong Python type.
    ValueError
        task is unknown or its mode is not released yet (check_task_name);
        expected is a version 1 or 2 binding (the message says it was saved
        before Red Zone scoring and needs the original source environment);
        or content, split declarations, dependency evidence, the declared
        scores or depth, or a saved binding is invalid, overlaps protected
        content or is scientifically incompatible.
    OSError
        A required installed resource or shared rule source cannot be read.

    Notes
    -----
    Host-only: reads package files, verifies hashes, resolves configurations and
    synchronizes arrays for validation. Uses base dependencies only. Runs no
    episode, policy or learner and writes no files. Call before constructing a
    resumed RunWriter, whose constructor can change existing recording files.
    The closed surface admits no external controllers, data, replays or feedback.
    Those inputs require future extensions to this same gate before consumption.
    """
    saved = None
    if expected is not None:
        version = (
            expected.schema_version
            if isinstance(expected, TrainingContentBinding)
            else expected.get("schema_version", 1)
        )
        # A record without a version validates as version 1, so it is refused too.
        if type(version) is int and version in (1, 2):
            raise ValueError(_SAVED_BEFORE_RED_ZONE.format(version=version))
        saved = read_saved_binding(expected)
    if task is None:
        task = saved.task if saved is not None else "tdm"
    check_task_name(task)
    if score_thresholds is None:
        score_thresholds = (
            saved.score_thresholds
            if saved is not None
            else (DEFAULT_SCORE_THRESHOLDS[task],)
        )
    if red_zone_depth is None:
        red_zone_depth = (
            saved.red_zone_depth
            if saved is not None and saved.red_zone_depth is not None
            else DEFAULT_RED_ZONE_DEPTHS[task]
        )
    depth = _validate_red_zone_depth(red_zone_depth)
    _validate_score_thresholds(score_thresholds, red_zone_depth=depth)
    team_a, team_b = canonical_tournament_rosters()
    maps: list[_MapContent] = []
    configs: list[EnvConfig] = []
    for info in maps_for_task(task):
        config = make_standard_config(
            task,
            map_id=info.map_id,
            team_a_roster=team_a,
            team_b_roster=team_b,
            red_zone_depth=depth,
        )
        # The task factory verifies resource bytes and resolves this exact layout.
        layout = _layout_identity(_config_geometry(config))
        if info.map_id < 42:
            balanced_spawn_configs(config, num_envs=2)
            configs.append(config)
        record = build_resolved_env_config(config)
        maps.append(
            _MapContent(
                info=info,
                layout=layout,
                configuration=ContentAddressedIdentityV1(
                    identifier="resolved-env-config",
                    version=record.schema_version,
                    canonical_digest=record.canonical_digest_sha256,
                ),
            )
        )
    schedule = build_tdm_qualification_seed_schedule()
    scenarios: list[_ProtectedScenario] = []
    for info in scenarios_for_task(task):
        content = scenario_content(info)
        scenario = _load_tdm_scenario(info, content)
        specification = _prepared_scenario_specification(scenario, content, schedule)
        pressure = specification.pressure_protocol
        if pressure is None:
            raise ValueError("protected scenario requires its pressure controller")
        scenarios.append(
            _ProtectedScenario(
                info=info,
                layout=_layout_identity(_config_geometry(scenario.config)),
                root=_scenario_root(info),
                pressure=pressure,
                qualification_specification=specification,
            )
        )
    if score_thresholds != (DEFAULT_SCORE_THRESHOLDS[task],):
        configs = [
            make_standard_config(
                task,
                map_id=info.map_id,
                team_a_roster=team_a,
                team_b_roster=team_b,
                score_threshold=threshold,
                red_zone_depth=depth,
            )
            for threshold in score_thresholds
            for info in maps_for_task(task)[:42]
        ]
    bank = jax.tree.map(lambda *rows: jnp.stack(rows), *configs)
    bank_digest, references, _ = ordered_source_bank_identity(bank)
    payload: dict[str, object] = {
        "schema_id": "marl_battlegrounds.training_content",
        "schema_version": 3 if task == "tdm" else 4,
        "eligibility_version": 1,
        "maps": tuple(maps),
        "protected_scenarios": tuple(scenarios),
        "shared_definitions": _shared_definitions(),
        "source_bank": ContentAddressedIdentityV1(
            identifier="ordered-source-bank",
            version=1,
            canonical_digest=bank_digest,
        ),
        "source_configurations": tuple(references),
        "score_thresholds": score_thresholds,
        "red_zone_depth": depth,
        **({} if task == "tdm" else {"task": task}),
    }
    binding = TrainingContentBinding.model_validate(
        {
            **payload,
            "canonical_digest": canonical_digest_sha256(payload),
        }
    )
    if saved is not None and canonical_digest_sha256(
        saved.scientific_projection()
    ) != canonical_digest_sha256(binding.scientific_projection()):
        raise ValueError(
            "saved training content is incompatible with installed scientific content"
        )
    return PreparedTrainingContent(binding=binding, source_configs=bank)


def _leakage_projection(binding: TrainingContentBinding) -> dict[str, object]:
    """Keep the part of a binding that decides protected-controller exposure.

    The protected scenario closure: each scenario's ID, root and layout.
    Ordinary map revisions, threshold banks, the Red Zone depth, the binding
    version and controller rule descriptors are left out, so a source run on
    older maps, another threshold bank or another depth still links, while a
    run made under a different protected closure does not (for example one
    trained before the installed scenarios were republished). The source run's
    own binding was verified by this gate when it trained, which already kept
    protected content out of its training. No files are read.
    """
    return {
        "protected": [
            [
                row.info.scenario_id,
                row.root.model_dump(mode="json"),
                row.layout.model_dump(mode="json"),
            ]
            for row in binding.protected_scenarios
        ],
    }


def _export_origin(
    binding: TrainingContentBinding, export: Path
) -> tuple[str, dict[str, object] | None]:
    """Decide whether an actor export is proven to come from its claimed checkpoint.

    Parameters
    ----------
    binding : TrainingContentBinding
        Today's verified training content.
    export : Path
        Actor export or complete checkpoint, already checked by load_system,
        or a portable model file, already checked by its loader. A portable
        file's embedded original ``actor_details.json`` is read; it carries
        no sibling learner, so only a capture export inside it can verify.

    Returns
    -------
    tuple[str, dict or None]
        ("verified", the source learner's saved pinned-opponent record or None)
        when every linking field agrees and the learner's protected scenario
        closure matches today's; otherwise ("declared", None). A pinned record
        of None means the source run played self-play only. A full learner
        folder uses its own checked description and matching protected closure
        and returns ("verified checkpoint", the inherited exposure record).

    Notes
    -----
    Capture-only exports carry their content binding and inherited exposure;
    they need no sibling learner checkpoint. Other actor exports read their
    sibling learner description in the saved checkpoint directory without
    payloads; a portable model file other than a capture gives ("declared", None).
    Each description's
    own hash is verified. Writes nothing. The learner's saved binding may be
    any version (1, 2 or 3): it is only read as a record, never rebuilt. A
    binding that no longer validates, or one saved under a different
    protected closure (such as before the installed scenarios were
    republished), gives ("declared", None) rather than an error.
    """
    from marl_battlegrounds.training import checkpoints

    if export.is_file():
        from marl_battlegrounds.portable_models import read_portable_model

        details = read_portable_model(export).actor_details
    else:
        details = checkpoints.read_checkpoint_description(export)
    full_checkpoint = details["kind"] == "learner"
    metadata = cast(dict[str, object], details.get("metadata", {}))
    capture = metadata.get("capture_origin")
    status = "verified checkpoint" if full_checkpoint else "verified"
    if full_checkpoint:
        learner = details
        saved = metadata
        collection = cast(dict[str, object], learner.get("collection", {}))
    elif isinstance(capture, dict):
        # Capture exports carry their own binding and need no recovery payload.
        saved = metadata
        collection = {
            "content_binding": cast(dict[str, object], capture).get("content_binding"),
            "pinned_opponent": metadata.get("pinned_opponent"),
        }
        status = "verified capture"
    else:
        identifier = metadata.get("checkpoint_id")
        if not isinstance(identifier, str) or export.is_file():
            return "declared", None
        try:
            from marl_battlegrounds.training._checkpoint_metadata import (
                _actor_origin_directory,  # pyright: ignore[reportPrivateUsage]
            )

            source = _actor_origin_directory(export, details)
            learner = checkpoints.read_checkpoint_description(source)
        except (OSError, ValueError):
            return "declared", None
        saved = cast(dict[str, object], learner.get("metadata", {}))
        collection = cast(dict[str, object], learner.get("collection", {}))
        try:
            checkpoints._check_actor_origin(details, learner)  # pyright: ignore[reportPrivateUsage]
        except ValueError:
            return "declared", None
        linked = (
            (
                None
                if collection.get("opponent_members")
                else collection.get("pinned_opponent")
            )
            == metadata.get("pinned_opponent")
            and saved.get("initial_actor") == metadata.get("initial_actor")
            and saved.get("used_opponent_members", [])
            == metadata.get("opponent_members", [])
            and saved.get("used_partner_members", [])
            == metadata.get("partner_members", [])
        )
        if not linked:
            return "declared", None
    try:
        # The same JSON route prepare_training_content uses for saved bindings.
        source_binding = TrainingContentBinding.model_validate_json(
            canonical_json_bytes(
                cast(Mapping[str, object], collection.get("content_binding"))
            )
        )
    except ValueError:
        return "declared", None
    if _leakage_projection(source_binding) != _leakage_projection(binding):
        return "declared", None
    used_members = saved.get(
        "used_opponent_members"
        if full_checkpoint or capture is None
        else "opponent_members",
        [],
    )
    used_partners = saved.get(
        "used_partner_members"
        if full_checkpoint or capture is None
        else "partner_members",
        [],
    )
    origins = [
        value
        for value in (
            None
            if collection.get("opponent_members")
            else collection.get("pinned_opponent"),
            saved.get("initial_actor"),
            *cast(list[object], used_members),
            *cast(list[object], used_partners),
        )
        if value is not None
    ]
    if not origins:
        return status, None
    evidence = [cast(dict[str, Any], item).get("evidence", {}) for item in origins]
    exposure = (
        "known"
        if any(item.get("exposure") == "known" for item in evidence)
        else "none"
        if all(item.get("exposure") == "none" for item in evidence)
        else "unknown"
    )
    return status, {
        "evidence": {
            "exposure": exposure,
            "controllers": sorted(
                {name for item in evidence for name in item.get("controllers", [])}
            ),
        }
    }


def pinned_opponent_evidence(
    binding: TrainingContentBinding, method: object, *, export: Path | None = None
) -> dict[str, object]:
    """Record what is known about a pinned training opponent's training history.

    Parameters
    ----------
    binding : TrainingContentBinding
        Today's verified training content.
    method : Policy or System
        The frozen pinned method.
    export : Path or None, default None
        Its actor export or complete learner checkpoint directory, if supplied.

    Returns
    -------
    dict
        JSON-ready. ``source`` is "installed" (a built-in Policy), "verified
        export", "declared export", "declared checkpoint" or "researcher method".
        Full checkpoints use their checked provenance and protected closure.
        ``exposure`` is
        "none", "known" or "unknown": whether the method, or anything it was
        trained against through a verified chain, is one of the protected
        scenario pressure controllers. ``controllers`` names the known ones by
        identifier and version. ``familiar_scenarios`` lists the scenarios whose
        results become familiar-opponent results or cannot count as protected
        evidence: all eight whenever any pressure controller is known, because
        Beta's rules include Alpha's, and all eight when exposure is unknown.
        The registered GAMMA callable is recognized through the BETA descriptor
        its own descriptor records as ancestry: when that exact BETA identity
        is among the binding's protected controllers, GAMMA counts as known
        exposure to it (``controllers`` names BETA), although GAMMA's execution
        identity stays its own. Otherwise GAMMA falls back to unknown.
        Unknown history is never reported as "none". A researcher System that
        declares components also gets ``declared_components``, a copy of them.

    Notes
    -----
    Host-only. Never refuses a method: execution is allowed for every valid
    System; this record limits what its results may claim. Controller identity
    is descriptor identity, so a controller update must change its descriptor.
    """
    from marl_battlegrounds.evaluation.policy_execution import (
        Policy,
        System,
        builtin_controller_apply,
        controller_identity,
    )
    from marl_battlegrounds.modes.team_deathmatch.bots.gamma import (
        reactive_tdm_gamma_controller_descriptor,
    )

    pressures = {
        (row.pressure.identifier, row.pressure.version, row.pressure.canonical_digest)
        for row in binding.protected_scenarios
    }
    all_scenarios = sorted(row.info.scenario_id for row in binding.protected_scenarios)

    def known(controllers: list[str]) -> dict[str, object]:
        """Exposure to named pressure controllers makes every scenario familiar."""
        return {
            "exposure": "known",
            "controllers": sorted(set(controllers)),
            "familiar_scenarios": all_scenarios,
        }

    policies: tuple[Policy, ...] = ()
    if isinstance(method, Policy):
        policies = (method,)
    elif isinstance(method, System):
        policies = method._policies  # pyright: ignore[reportPrivateUsage]
    controllers: list[str] = []
    gamma_apply = builtin_controller_apply("tdm-gamma")
    for entry in policies:
        identity = controller_identity(entry)
        if (
            identity is not None
            and (
                identity["identifier"],
                identity["version"],
                identity["canonical_digest"],
            )
            in pressures
        ):
            controllers.append(f"{identity['identifier']}@{identity['version']}")
        elif entry.apply is gamma_apply:
            # GAMMA executes as itself but its descriptor records BETA's rules as
            # ancestry; count that exposure only when the binding protects them.
            inherited = cast(
                dict[str, object],
                reactive_tdm_gamma_controller_descriptor()["inherited_controller"],
            )
            if (
                inherited["policy_id"],
                inherited["version"],
                canonical_digest_sha256(inherited),
            ) in pressures:
                controllers.append(f"{inherited['policy_id']}@{inherited['version']}")
    random_apply = builtin_controller_apply("random")
    if isinstance(method, Policy) and (controllers or method.apply is random_apply):
        base: dict[str, object] = {"source": "installed"}
        base.update(
            known(controllers)
            if controllers
            else {"exposure": "none", "controllers": [], "familiar_scenarios": []}
        )
        return base
    if export is not None:
        status, inherited = _export_origin(binding, export)
        if status in ("verified", "verified checkpoint", "verified capture"):
            record: dict[str, object] = {
                "source": status
                if status in ("verified checkpoint", "verified capture")
                else "verified export"
            }
            if inherited is None:
                record.update(
                    {"exposure": "none", "controllers": [], "familiar_scenarios": []}
                )
            else:
                parent = cast(dict[str, object], inherited.get("evidence", {}))
                if parent.get("exposure") == "known":
                    record.update(known(cast(list[str], parent.get("controllers", []))))
                elif parent.get("exposure") == "none":
                    record.update(
                        {
                            "exposure": "none",
                            "controllers": [],
                            "familiar_scenarios": [],
                        }
                    )
                else:
                    record.update(
                        {
                            "exposure": "unknown",
                            "controllers": [],
                            "familiar_scenarios": all_scenarios,
                        }
                    )
            return record
        return {
            "source": "declared checkpoint"
            if status == "checkpoint"
            else "declared export",
            "exposure": "unknown",
            "controllers": [],
            "familiar_scenarios": all_scenarios,
        }
    record = {"source": "researcher method"}
    record.update(
        known(controllers)
        if controllers
        else {
            "exposure": "unknown",
            "controllers": [],
            "familiar_scenarios": all_scenarios,
        }
    )
    if isinstance(method, System) and method.components:
        record["declared_components"] = [dict(entry) for entry in method.components]
    return record
