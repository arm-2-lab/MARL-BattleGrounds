"""Read checkpoint choices and write separate decisions from saved validation.

``current_choice`` names the actor folder a built-in training run counts as
its choice right now, while it trains, after it stops or after it ends. It
reads saved files only. ``reselect_checkpoint`` owns declaration files and
decision history. The pure ranking helpers remain in analysis;
_selection_evidence verifies stored actors and games without restoring models.
This module never trains or plays games.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

Record = dict[str, Any]
_HISTORICAL_RULES = ("saved", "score_then_kills", "score_then_step")
_DEFAULTS: Record = {
    "schema_version": 1,
    "rule": "point_margin",
    "shortlist_size": 2,
    "across_runs": False,
    "seed_order": None,
    "allow_different_roots": False,
    "confirmation_root": None,
    "confirmation_seed_pairs": None,
    "previous_decision": None,
    "confirmation_results": [],
}


def _digest(value: object) -> str:
    """Hash a strict, sorted JSON value without changing its list order."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _read(path: Path) -> Record:
    """Read one JSON object; reject nonobjects and nonfinite values."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    result = cast(Record, value)
    _digest(result)
    return result


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    """Check an exact integer, excluding Booleans, at or above minimum."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return value


def _declaration(
    value: str | Path | Mapping[str, Any], *, allow_historical: bool = False
) -> Record:
    """Resolve paths and point-margin choices; admit old rules only when reading."""
    base = Path.cwd()
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser().resolve()
        base = path.parent
        from marl_battlegrounds.training._launch import read_declaration

        supplied = read_declaration(path)
    elif isinstance(cast(object, value), Mapping):
        supplied = dict(value)
    else:
        raise TypeError("declaration must be a JSON/YAML path or mapping")
    if set(supplied) - ({"name"} | set(_DEFAULTS)):
        raise ValueError("Unknown checkpoint selection declaration fields")
    result = {**_DEFAULTS, **supplied}
    if type(result["schema_version"]) is not int or result["schema_version"] != 1:
        raise ValueError("Checkpoint selection needs declaration schema_version=1")
    if not isinstance(result.get("name"), str) or not result["name"].strip():
        raise ValueError("Give this separate selection decision a nonempty name")
    rules = ("point_margin",) + (_HISTORICAL_RULES if allow_historical else ())
    if result["rule"] not in rules:
        raise ValueError(
            "New selection decisions require rule='point_margin'; "
            "historical rules remain readable"
        )
    _integer(result["shortlist_size"], "shortlist_size", minimum=1)
    for name in ("across_runs", "allow_different_roots"):
        if type(result[name]) is not bool:
            raise ValueError(f"{name} must be Boolean")
    for name in ("confirmation_root", "confirmation_seed_pairs"):
        if result[name] is not None:
            _integer(result[name], name, minimum=int(name.endswith("pairs")))
    if result["confirmation_root"] is not None and result["confirmation_root"] >= 2**32:
        raise ValueError("confirmation_root must fit an unsigned 32-bit integer")
    order = result["seed_order"]
    if order is not None:
        if not isinstance(order, list):
            raise ValueError("seed_order must be a list of distinct training seeds")
        order = cast(list[Any], order)
        for seed in order:
            _integer(seed, "seed_order entry")
        if len(set(order)) != len(order):
            raise ValueError("seed_order must not repeat a seed")
    if result["across_runs"] and not order:
        raise ValueError("Across-run selection requires an explicit seed_order")
    if not result["across_runs"] and order is not None:
        raise ValueError("seed_order applies only to across_runs=True")
    paths = result["confirmation_results"]
    if not isinstance(paths, list) or any(
        not isinstance(p, (str, Path)) for p in cast(list[object], paths)
    ):
        raise ValueError("confirmation_results must list saved summary paths")
    paths = cast(list[str | Path], paths)
    result["confirmation_results"] = [
        str((base / Path(p).expanduser()).resolve()) for p in paths
    ]
    if len(set(result["confirmation_results"])) != len(paths):
        raise ValueError("confirmation_results must not repeat a path")
    prior = result["previous_decision"]
    if prior is not None:
        if not isinstance(prior, (str, Path)):
            raise ValueError("previous_decision must be a decision JSON path")
        result["previous_decision"] = str((base / Path(prior).expanduser()).resolve())
    _digest(result)
    return result


def current_choice(run_dir: str | os.PathLike[str]) -> Path | None:
    """Name the actor folder a built-in training run counts as its choice now.

    Use it while a run trains, after it stops, or after it ends. It reads the
    run's saved files and ranks them the way the trainer does. It never trains,
    plays games or writes files.

    Parameters
    ----------
    run_dir : str or os.PathLike
        The run folder that ``training.train`` writes (its ``output_dir``).
        A relative path starts from the working directory; ``~`` is expanded.

    Returns
    -------
    Path or None
        An absolute path to one saved actor folder under ``run_dir/actors/``
        (an inherited selected actor of a finished child run may live in its
        parent's folder). Pass it to ``training.load_system`` or
        ``training.export_actor``. ``None`` means no choice exists yet: the run
        has no saved routine validation of a trained checkpoint (the step-0
        check is never eligible, nor a QMIX or PQN-VDN checkpoint with no
        optimizer steps), or it has no validation opponents and has not ended.

    Raises
    ------
    FileNotFoundError
        ``run_dir`` is not a folder.
    ValueError
        A saved record is malformed or inconsistent, for example a validation
        row without whole-number steps, an incomplete row, rows that mix
        different validation conditions, or a finished run whose saved actors
        disagree with its records. Only the trainer's own "No eligible trained
        checkpoint is available" error becomes ``None``.
    OSError
        A saved file cannot be read.

    Notes
    -----
    A finished run (``status.json`` says complete and no recovery is pending)
    returns ``training.load_run(run_dir).selected_actor``, or its
    ``final_actor`` when the run had no validation opponents.

    Any other run (still training, stopped or failed) keeps only the
    ``purpose == "routine"`` rows of ``validation_results.json`` and ranks them
    with the trainer's ``confirmation_candidates``. The rule is
    ``run_details.json``'s ``selection_rule`` (``"saved"`` when absent, as the
    trainer does); new runs use ``"point_margin"``: the highest mean point
    margin wins, and a tie goes to the earlier step. The routine row with the
    most steps stands in for the final checkpoint. The first candidate is the
    overall best, and its actor folder is returned.

    The choice can change when a run ends. At the end the trainer plays fresh
    confirmation games for its two best checkpoints and its final one, and the
    winner of those becomes ``selected_actor``. A continued run
    (``extend_training``) also weighs its parent's candidates at the end, so its
    running choice, which ranks only its own rows, can differ from its final
    one. The returned folder normally exists. If the run's actors were moved
    away, the path does not exist and ``load_system`` reports the missing
    folder. Reading a finished run imports the trainer module, which may load
    JAX; nothing runs on a device.

    Examples
    --------
    >>> from marl_battlegrounds import training
    >>> actor = training.current_choice("runs/entry")  # doctest: +SKIP
    >>> if actor is not None:  # doctest: +SKIP
    ...     system = training.load_system(actor)

    See Also
    --------
    marl_battlegrounds.training.load_run : The finished run's saved paths.
    reselect_checkpoint : A separate, declared choice from saved games.
    """
    root = Path(run_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Training run folder not found: {root}")
    status = root / "status.json"
    if (
        status.is_file()
        and _read(status).get("status") == "complete"
        and not (root / "checkpoint_recovery.json").exists()
    ):
        from marl_battlegrounds.training.runner import load_run

        finished = load_run(root)
        return finished.selected_actor or finished.final_actor
    results = root / "validation_results.json"
    if not results.is_file():
        return None
    rows = json.loads(results.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) for row in cast(list[object], rows)
    ):
        raise ValueError(f"Expected a JSON list of validation rows: {results}")
    routine = [
        row for row in cast(list[Record], rows) if row.get("purpose") == "routine"
    ]
    if not routine:
        return None
    latest = max(routine, key=lambda row: _integer(row.get("env_steps"), "env_steps"))
    rule = _read(root / "run_details.json").get("selection_rule", "saved")
    from marl_battlegrounds.training._checkpoint_metadata import artifact_directory
    from marl_battlegrounds.training.analysis import confirmation_candidates

    try:
        best = confirmation_candidates(
            routine, final_checkpoint_id=latest.get("checkpoint_id", ""), rule=rule
        )[0]
    except ValueError as error:
        if error.args == ("No eligible trained checkpoint is available",):
            return None
        raise
    return artifact_directory(root, "actors", best)


def _key(row: Mapping[str, Any], rule: str) -> tuple[float, float, int, str]:
    """Apply point margin for new decisions, or the exact saved historical rule."""
    from marl_battlegrounds.training.analysis import (
        _selection_key,  # pyright: ignore[reportPrivateUsage]
    )

    if rule in ("point_margin", "saved"):
        return _selection_key(row, rule=rule)
    difference = 0.0
    if rule == "score_then_kills":
        raw = row.get("mean_kill_difference")
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(raw)
        ):
            raise ValueError("This rule needs verified mean kill difference")
        difference = float(raw)
    return (
        -float(row["score"]),
        -difference,
        int(row["env_steps"]),
        str(row["checkpoint_id"]),
    )


def _roots(rows: Sequence[Mapping[str, Any]], declaration: Mapping[str, Any]) -> str:
    """Require common effective roots unless their comparison was declared unpaired."""
    from marl_battlegrounds.training.validation import validation_root_comparison

    return validation_root_comparison(
        rows, allow_different_roots=declaration["allow_different_roots"]
    )


def _conditions(rows: Sequence[Mapping[str, Any]]) -> None:
    """Refuse comparisons with different verified scientific conditions."""
    from marl_battlegrounds.training.validation import validation_conditions

    conditions = [validation_conditions(row) for row in rows]
    if conditions and any(row != conditions[0] for row in conditions[1:]):
        raise ValueError(
            "Selection cannot mix modes, panels, maps, team rosters, "
            "deployed partners or scoring conditions"
        )


def _request(
    evidence: Record, row: Record, declaration: Record, destination: Path
) -> Record:
    """Describe a missing confirmation using checked actor and task evidence.

    evidence is the saved-run reader's result; row is an eligible routine result.
    declaration supplies separate confirmation choices and destination owns the
    future confirmation folder. Return finite JSON with the full expected task,
    public keyword arguments and caller-owned live bindings still needed. No
    model/factory/provider is called and no output is created. Saved references
    are used only for the exact recorded partner names. The validation owner
    restores their order/wrappers and checks the complete task before games.
    """
    from marl_battlegrounds.training.validation import (
        check_confirmation_roots,
        declared_panel_task,
        panel_task_description,
    )

    panel = evidence["panel"]
    saved: Record = evidence.get("validation_declaration") or {}
    root = declaration["confirmation_root"]
    if root is None and saved and panel.schema_version == 2:
        root = saved["roots"]["confirmation"]
    pairs = declaration["confirmation_seed_pairs"]
    if pairs is None:
        pairs = saved.get(
            "confirmation_seed_pairs",
            evidence["config"].get("confirmation_seed_pairs", 50),
        )
    _integer(pairs, "confirmation_seed_pairs", minimum=1)
    # A verified old task has pre-Red-Zone rules. New games must name zero,
    # because the current validation API otherwise defaults to five map units.
    depth = row.get("red_zone_depth", 0.0)
    mode_field = {"task": row["task"]} if "task" in row else {}
    identity: Record = {
        "checkpoint_id": row["checkpoint_id"],
        "actor_digest": row["actor_digest"],
        "env_steps": row["env_steps"],
        "purpose": "confirmation",
    }
    if saved:
        expected = {**saved, "confirmation_seed_pairs": pairs}
        if root is not None:
            expected["roots"] = {**saved["roots"], "confirmation": root}
        task = declared_panel_task(expected, panel, **identity)
    else:
        task = panel_task_description(
            **identity,
            panel=panel,
            seed_pairs=pairs,
            root_seed=root,
            red_zone_depth=depth,
            **mode_field,
        )
    used_roots: set[int] = set(evidence.get("used_roots", ()))
    used_roots.update(evidence.get("comparison_used_roots", ()))
    used_roots.update(
        panel.roots[p] for p in ("routine", "initialization") if p in panel.roots
    )
    check_confirmation_roots(
        task["root"], evidence["records"], used_roots=sorted(used_roots)
    )
    actor = evidence["actors"][row["checkpoint_id"]]
    arguments: Record = {
        "checkpoint": actor["actor_path"],
        "panel": str(evidence["panel_path"]),
        "output_dir": str(destination / "confirmation" / task["task_id"]),
        "purpose": "confirmation",
        "seed_pairs": pairs,
        "red_zone_depth": depth,
        **mode_field,
    }
    if root is not None:
        arguments["root_seed"] = root
    for key in ("maps", "system_roster", "opponent_roster", "learner_slots"):
        if key in task and (key != "maps" or "system_roster" in task):
            arguments[key] = task[key]
    # Legacy checkpoint panels do not accept custom-condition keywords.
    if panel.schema_version == 1:
        arguments.pop("maps", None)
    required: Record = {"partners": [], "panel": []}
    if task.get("partners"):
        references = actor.get("confirmation_partners", {})
        arguments["partners"] = {
            member["name"]: references[member["name"]]
            for member in task["partners"]
            if member["name"] in references
        }
        arguments["partner_labels"] = {
            member["name"]: member["label"] for member in task["partners"]
        }
        required["partners"] = [
            {key: member[key] for key in ("name", "registration_id")}
            for member in task["partners"]
            if member["name"] not in references
        ]
    if panel.schema_version == 2:
        required["panel"] = [
            {"name": member.name, "registration_id": member.registration_id}
            for member in panel.members
            if member.reference is None
        ]
    arguments["expected_task"] = task
    lines = ["from marl_battlegrounds import training", f"arguments = {arguments!r}"]
    if required["partners"]:
        lines += [
            "# Set partners to the original live name-to-method bindings listed below.",
            "arguments['partners'] = {**arguments['partners'], **partners}",
        ]
    if required["panel"]:
        lines += [
            "# Set panel_bindings to the original ordered panel methods.",
            "arguments['panel'] = training.load_panel("
            "arguments['panel'], bindings=panel_bindings)",
        ]
    lines.append("training.validate_checkpoint(**arguments)")
    return {
        "checkpoint_id": row["checkpoint_id"],
        "artifact_id": actor["artifact_id"],
        "actor_digest": row["actor_digest"],
        "expected_task": task,
        "function": "marl_battlegrounds.training.validate_checkpoint",
        "arguments": arguments,
        "required_bindings": required,
        "ready_to_run": not any(required.values()),
        "python": "\n".join(lines),
    }


def _run_decision(evidence: Record, declaration: Record, destination: Path) -> Record:
    """Rebuild this run's shortlist and withhold its winner until every task exists."""
    from marl_battlegrounds.training.analysis import (
        _candidates,  # pyright: ignore[reportPrivateUsage]
    )

    result: Record = {
        "run_id": evidence["run_id"],
        "run_dir": evidence["run_dir"],
        "seed": evidence["seed"],
        "status": "incomplete",
        "shortlist": [],
        "winner": None,
        "needs_confirmation": [],
    }
    if evidence.get("failures"):
        result["reason"] = evidence["failures"]
        return result
    routine = [row for row in evidence["records"] if row["purpose"] == "routine"]
    final = evidence["final_checkpoint_id"]
    if not routine or final is None:
        result["reason"] = (
            "The run needs its final actor and complete routine validation"
        )
        return result
    try:
        candidates = _candidates(
            routine,
            rule="point_margin" if declaration["rule"] == "point_margin" else "saved",
        )
    except ValueError as error:
        if evidence.get("validation_declaration") and error.args == (
            "No eligible trained checkpoint is available",
        ):
            result["reason"] = "No eligible trained checkpoint"
            return result
        raise
    if final not in candidates:
        result["reason"] = "The final actor has no eligible routine validation"
        return result
    _conditions(list(candidates.values()))
    result["routine_comparison"] = _roots(list(candidates.values()), declaration)
    ordered = sorted(
        candidates, key=lambda key: _key(candidates[key], declaration["rule"])
    )[: declaration["shortlist_size"]]
    if final not in ordered:
        ordered.append(final)
    confirmations = [
        row for row in evidence["records"] if row["purpose"] == "confirmation"
    ]
    compared: list[Record] = []
    for identifier in ordered:
        row = candidates[identifier]
        actor = evidence["actors"][identifier]
        request = _request(evidence, row, declaration, destination)
        expected = request["expected_task"]
        # Old tasks omit depth; accept only verified pre-Red-Zone records here.
        matches = [
            item
            for item in confirmations
            if all(
                item.get(name) == value
                for name, value in expected.items()
                if not (
                    "red_zone_depth" not in item
                    and name in ("schema_version", "task_id", "red_zone_depth")
                )
            )
        ]
        if len(matches) > 1:
            raise ValueError(
                "More than one confirmation task matches a shortlisted checkpoint"
            )
        result["shortlist"].append(
            {
                "checkpoint_id": identifier,
                "artifact_id": actor["artifact_id"],
                "actor_digest": actor["actor_digest"],
                "actor_path": actor["actor_path"],
                "routine_task_id": row["task_id"],
                "confirmation_task_id": matches[0]["task_id"] if matches else None,
            }
        )
        if matches:
            compared.append(matches[0])
        else:
            result["needs_confirmation"].append(request)
    if result["needs_confirmation"]:
        result.update(
            status="needs_confirmation",
            reason=(
                "Play the listed missing confirmation tasks, "
                "then write a linked decision"
            ),
        )
        return result
    _conditions(compared)
    result["confirmation_comparison"] = _roots(compared, declaration)
    eligible = _candidates(
        [{**row, "red_zone_depth": row.get("red_zone_depth", 0.0)} for row in compared],
        rule="point_margin" if declaration["rule"] == "point_margin" else "saved",
    )
    winner = dict(
        min(
            (row for row in compared if row["checkpoint_id"] in eligible),
            key=lambda row: _key(row, declaration["rule"]),
        )
    )
    actor = evidence["actors"][winner["checkpoint_id"]]
    result.update(
        status="complete",
        winner={
            **winner,
            "artifact_id": actor["artifact_id"],
            "actor_path": actor["actor_path"],
        },
    )
    return result


def read_selection_decision(
    path: str | Path,
    *,
    verify_evidence: bool = False,
) -> Record:
    """Read a decision, optionally rechecking its actors, games and ranking.

    path names selection_decision.json. With verify_evidence=False, read the
    content hash only; incomplete decisions remain readable for progress reports.
    True requires a completed decision, rechecks recorded source files and
    rebuilds the decision from its games without writing files or loading models.
    A mismatch raises ValueError. Hashes are integrity checks, not signatures.
    """
    return _read_selection_decision(path, verify_evidence=verify_evidence)


def _read_selection_decision(
    path: str | Path,
    *,
    verify_evidence: bool = False,
    point_cells: dict[str, Record] | None = None,
) -> Record:
    """Use the public reader's contract, optionally collecting checked point cells.

    The collector belongs to this call and is usable only after full success.
    It avoids a second actor/game verification for schema-two saved analysis.
    The returned decision and its historical identity stay unchanged.
    """
    source = Path(path).resolve()
    result = _read(source)
    identity = result.pop("decision_id", None)
    if result.get("schema_version") != 1 or identity != _digest(result):
        raise ValueError("Selection decision content differs from its saved identity")
    checked = {**result, "decision_id": identity}
    if verify_evidence:
        if result.get("status") != "complete":
            raise ValueError(
                "Incomplete selection cannot supply completed selection evidence; "
                "omit selection to report ordinary progress"
            )
        declared = _declaration(result["declaration"], allow_historical=True)
        previous = (
            read_selection_decision(declared["previous_decision"])
            if declared["previous_decision"]
            else None
        )
        rebuilt = _build_selection(
            [Path(root) for root in result["run_dirs"]],
            declared,
            source.parent,
            previous,
            point_cells=point_cells,
        )
        if rebuilt != checked:
            raise ValueError(
                "Selection decision differs from its verified source evidence"
            )
    return checked


def _build_selection(
    roots: Sequence[Path],
    declared: Record,
    destination: Path,
    previous: Record | None,
    *,
    point_cells: dict[str, Record] | None = None,
) -> Record:
    """Verify sources and resolve a decision without creating output files.

    roots and declared are normalized inputs. destination names the decision
    folder solely for missing-task instructions. previous is the checked linked
    record, or None. Both writing and later report verification use this owner.
    Optional point_cells collects native means during the same source checks;
    it changes neither the decision payload nor its historical ranking.
    """
    from marl_battlegrounds.training._selection_evidence import read_run_evidence

    if previous is not None:
        stable = set(declared) - {"previous_decision", "confirmation_results"}
        if any(declared[name] != previous["declaration"][name] for name in stable):
            raise ValueError(
                "A linked decision must keep the original declared selection rule"
            )
        if [str(root) for root in roots] != previous["run_dirs"]:
            raise ValueError(
                "A linked decision must keep the original ordered run list"
            )
    extra = [Path(path) for path in declared["confirmation_results"]]
    evidence = [
        read_run_evidence(
            root,
            confirmation_results=extra,
            confirmation_root=declared["confirmation_root"],
            confirmation_seed_pairs=declared["confirmation_seed_pairs"],
            point_cells=point_cells,
        )
        for root in roots
    ]
    for root, item in zip(roots, evidence, strict=True):
        item["run_dir"] = str(root)
    consumed = {
        str(Path(row["result_source"]).resolve())
        for item in evidence
        for row in item["records"]
        if "result_source" in row
    }
    if set(declared["confirmation_results"]) - consumed:
        raise ValueError("A supplied confirmation does not belong to these runs")
    if previous is not None:
        for source in previous["source_files"]:
            with Path(source["path"]).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != source["sha256"]:
                raise ValueError("Source evidence changed since the linked decision")
    if declared["across_runs"]:
        seeds = [item["seed"] for item in evidence if item["seed"] is not None]
        order = declared["seed_order"]
        if (
            len(order) != len(evidence)
            or len(set(seeds)) != len(seeds)
            or not set(seeds).issubset(order)
        ):
            raise ValueError(
                "Across-run seed_order must name every distinct run seed exactly once"
            )
        used_roots = {
            row["root"]
            for item in evidence
            for row in item["records"]
            if row["purpose"] in ("routine", "initialization")
        }
        used_roots.update(
            root for item in evidence for root in item.get("used_roots", ())
        )
        for item in evidence:
            item["comparison_used_roots"] = used_roots
        # A missing run has no verified seed yet. Keep it visible and incomplete;
        # its unverified place in the declared order cannot produce a winner.
    if declared["across_runs"]:
        _conditions(
            [
                row
                for item in evidence
                for row in item["records"]
                if row["purpose"] == "routine" and row.get("complete") is True
            ]
        )
    runs = [_run_decision(item, declared, destination) for item in evidence]
    routine_comparison = None
    if declared["across_runs"]:
        shortlisted = {
            (run["run_id"], row["routine_task_id"])
            for run in runs
            for row in run["shortlist"]
        }
        routine_comparison = _roots(
            [
                row
                for item in evidence
                for row in item["records"]
                if (item["run_id"], row["task_id"]) in shortlisted
            ],
            declared,
        )
    if previous is not None:
        for before, after in zip(previous["runs"], runs, strict=True):
            fields = ("checkpoint_id", "artifact_id", "actor_digest", "routine_task_id")
            if [{key: row[key] for key in fields} for row in before["shortlist"]] != [
                {key: row[key] for key in fields} for row in after["shortlist"]
            ]:
                raise ValueError("The linked decision's routine shortlist changed")
    status = (
        "complete"
        if all(row["status"] == "complete" for row in runs)
        else (
            "incomplete"
            if any(row["status"] == "incomplete" for row in runs)
            else "needs_confirmation"
        )
    )
    across = None
    if declared["across_runs"] and status == "complete":
        winners = [row["winner"] for row in runs]
        _conditions(winners)
        confirmation_comparison = _roots(winners, declared)
        order = {seed: index for index, seed in enumerate(declared["seed_order"])}
        # Seed order follows the earlier step for point margin and precedes it
        # for the older rules. It always precedes the checkpoint ID.
        place = 3 if declared["rule"] == "point_margin" else 2

        def rank(run: Record) -> tuple[Any, ...]:
            """Order one run's winner, with its seed's declared place inserted."""
            key = _key(run["winner"], declared["rule"])
            return (*key[:place], order[run["seed"]], *key[place:])

        best = min(runs, key=rank)
        across = {
            "routine_comparison": routine_comparison,
            "confirmation_comparison": confirmation_comparison,
            "run_id": best["run_id"],
            "run_dir": best["run_dir"],
            "seed": best["seed"],
            "winner": best["winner"],
        }
    result: Record = {
        "schema_version": 1,
        "name": declared["name"],
        "status": status,
        "declaration": declared,
        "declaration_digest": _digest(declared),
        "run_dirs": [str(root) for root in roots],
        "runs": runs,
        "across_run_selection": across,
        "previous_decision_id": previous["decision_id"] if previous else None,
        "source_files": [file for item in evidence for file in item["source_files"]],
        "meaning": (
            "Separate declared re-selection; original run selections are unchanged"
        ),
    }
    result["decision_id"] = _digest(result)
    for source in result["source_files"]:
        with Path(source["path"]).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != source["sha256"]:
            raise ValueError("Source evidence changed while making the decision")
    return result


def reselect_checkpoint(
    run_dirs: Sequence[str | Path],
    *,
    declaration: str | Path | Mapping[str, Any],
    output_dir: str | Path,
) -> Record:
    """Write a new named checkpoint decision from verified saved validation.

    Parameters
    ----------
    run_dirs : sequence of str or Path
        Distinct saved training runs. Each normally receives its own decision.
        Missing, failed or unfinished runs remain visible and prevent an
        across-run winner. A missing seed leaves its declared order unverified.
    declaration : str, Path or mapping
        Schema 1 JSON/YAML or mapping with a required name. YAML needs the
        optional hydra extra. rule is point_margin (the only new
        rule): mean Team A minus Team B points, then earlier steps, seed_order
        between runs and checkpoint ID. Every saved validation cell must contain
        finite points for both teams. Wins and kills remain descriptive.
        shortlist_size defaults to two; the final checkpoint is always included.
        across_runs defaults to False; True requires seed_order for remaining
        exact ties between runs.
        allow_different_roots defaults to False. confirmation_root and
        confirmation_seed_pairs optionally declare fresh confirmation tasks.
        A child run defaults to its saved effective confirmation root and pair
        count. Fresh roots must differ from all routine and initialization roots
        used by that run and its inherited evidence; across-run comparisons
        also check the other runs' used roots.
        previous_decision links a pending decision. confirmation_results lists
        completed validation_summary.json files for that linked decision.
        Paths in a declaration file resolve beside that file; mapping paths
        resolve from the working directory. Unknown fields are rejected.
    output_dir : str or Path
        Exact new or empty directory outside every input run. Receives one
        immutable selection_decision.json. Missing-game calls write to separate
        task folders there only when the caller later runs them.

    Returns
    -------
    dict
        The saved decision, including its content ID, rule, run decisions and
        status: complete, needs_confirmation or incomplete. Missing confirmations
        include exact validate_checkpoint calls. No winner is invented.

    Raises
    ------
    ValueError
        A declaration, actor, task or saved game is corrupt or incompatible;
        output is occupied; roots are mixed without permission; or a linked
        decision changes its original rule or routine evidence.
    OSError
        Required files cannot be read or the new decision cannot be written.

    Notes
    -----
    Hashes actor payloads and reads saved game tables. Existing artifact imports
    may initialize JAX. Use JAX_PLATFORMS=cpu before Python starts for a separate
    saved-analysis process; an existing caller's backend is not changed here.
    Restores no actor or learner, calls no provider and runs no game. Original
    selections and run folders stay unchanged. This is a new analysis rule, not
    retrospective proof that it was the original study rule. Final actors remain
    explicitly named. Existing decisions keep their saved rules when read or
    checked again. A new choice from an old run needs its saved point cells;
    missing points cannot be replaced by wins or kills.
    """
    if isinstance(run_dirs, (str, Path)) or not run_dirs:
        raise ValueError("run_dirs must be a nonempty sequence of run directories")
    roots = [Path(path).resolve() for path in run_dirs]
    if len(set(roots)) != len(roots):
        raise ValueError("run_dirs must not repeat a directory")
    declared = _declaration(declaration)
    destination = Path(output_dir).resolve()
    if any(destination == root or destination.is_relative_to(root) for root in roots):
        raise ValueError("Write the separate decision outside the original run folders")
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise ValueError(
            "output_dir must be new or empty; use a new folder for each decision"
        )
    previous = None
    if declared["previous_decision"]:
        previous = read_selection_decision(declared["previous_decision"])
    elif declared["confirmation_results"]:
        raise ValueError("Additional confirmations require previous_decision")
    result = _build_selection(roots, declared, destination, previous)
    destination.mkdir(parents=True, exist_ok=True)
    from marl_battlegrounds.training._run_io import atomic_json

    # Reserve this new decision before using the shared durable JSON writer.
    # A second caller can never replace a decision that appeared during reading.
    reservation = destination / ".selection.lock"
    with reservation.open("x"):
        pass
    try:
        if any(path != reservation for path in destination.iterdir()):
            raise ValueError("output_dir became occupied while making the decision")
        atomic_json(destination / "selection_decision.json", result)
    finally:
        reservation.unlink()
    return result
