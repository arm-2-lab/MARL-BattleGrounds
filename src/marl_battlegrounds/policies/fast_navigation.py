"""Fast mode-agnostic corner-graph navigation for scripted policies.

This module owns the shared runtime navigation tables and lightweight
eight-direction movement steppers used by the v2 scripted bots across maps
containing rotated walls, pillars and narrow corridors.

It reuses the corner-node, point-clearance, swept-segment and digest rules from
``marl_battlegrounds.modes.capture_the_flag.bots.navigation`` directly so the
geometry has one owner across modes. To keep first-use cold builds fast and
device memory small, candidate nodes per map are indexed on a 0.25-unit grid
(40 by 80 cells on a 20 by 10 map) with all-pairs walk lengths stored in
``float16`` and confirmed from the actor's exact continuous origin at run time.

Main entry points:

- ``build_fast_navigation_tables`` and ``load_fast_navigation_tables``: host
  setup and content-hashed disk caching for any list of map ``EnvConfig`` rows.
- ``load_installed_tdm_navigation_tables``: shared in-process and disk-cached
  tables for the 52 installed Team Deathmatch maps.
- ``find_map``, ``route``, ``choose_fast_move`` and ``choose_fast_body_move``:
  pure-JAX runtime functions that compose under ``jit`` and ``vmap`` using only
  public ``map_obstacle_features`` and permitted actor observations.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import threading
import warnings
import zipfile
import zlib
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from marl_battlegrounds.core.axis_mappings import (
    UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY,
)
from marl_battlegrounds.core.geometry import (
    GEOMETRY_TOLERANCE,
    _swept_fraction,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.core.types import (
    AGENT_FEATURE_ACTIVE,
    AGENT_FEATURE_ALIVE,
    AGENT_FEATURE_EFFECTIVE_MOVEMENT_SPEED,
    AGENT_FEATURE_RADIUS,
    AGENT_FEATURE_X,
    AGENT_FEATURE_Y,
    CONTEXT_FEATURE_MAP_HEIGHT,
    CONTEXT_FEATURE_MAP_WIDTH,
    MAX_AGENTS_PER_TEAM,
    MAX_OBSTACLE_SLOTS,
    OBSTACLE_FEATURES,
    ActionMask,
    EnvConfig,
    Observation,
)
from marl_battlegrounds.modes.capture_the_flag.bots.navigation import (
    CLEAR_FRACTION,
    PASSED_NODE_DISTANCE,
    _arrays_digest,  # pyright: ignore[reportPrivateUsage]
    _blocked_points,  # pyright: ignore[reportPrivateUsage]
    _corner_nodes,  # pyright: ignore[reportPrivateUsage]
    _sight_lengths,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.policies.reactive_common import MINIMUM_MOVEMENT_FRACTION
from marl_battlegrounds.policies.route_field import BODY_RADIUS, blocked_cells

CANDIDATE_CELL_SIZE = 0.25
"""Side length, in map units, of one candidate-lookup grid cell (40 by 80 on a
20 by 10 map)."""

CANDIDATES_PER_CELL = 16
"""Default number of first-hop visible graph nodes stored per 0.25-unit cell."""

FAST_TABLE_BUILDER_VERSION = 2
"""Version tag for the fast navigation table builder and its disk cache key."""

_FINGERPRINT_DIM = 4
_FINGERPRINT_MIN_SEPARATION = 1e-2
_FINGERPRINT_PROJECTION = (
    np.random.default_rng(20261209)
    .standard_normal((MAX_OBSTACLE_SLOTS * OBSTACLE_FEATURES, _FINGERPRINT_DIM))
    .astype(np.float32)
)


class FastNavigationTables(NamedTuple):
    """Hold mode-agnostic corner-graph tables for a set of maps.

    Every leaf is a numeric JAX array so the record passes through
    ``Policy.variables`` and ``freeze_variables`` without static HLO embedding.

    Attributes
    ----------
    layouts : Array
        Float32 ``(M, 32, 8)`` obstacle tables matching ``EnvConfig.obstacles``.
    layout_fingerprints : Array
        Float32 ``(M, 4)`` deterministic linear projections of ``layouts`` used
        for ``O(M)`` candidate lookup in ``find_map`` before exact verification.
    valid_maps : Array
        Bool ``(M,)`` flags marking real maps versus sentinel rows, preventing
        obstacle-free maps from matching a dummy zero table.
    nodes : Array
        Float32 ``(M, N, 2)`` world-space corner-graph node positions in map
        units. Unused padded rows hold zero and are never indexed as valid.
    walks : Array
        Float16 ``(M, N, N)`` all-pairs shortest walk lengths between nodes in
        map units, with exact ``inf`` where no walk exists. Cast to ``float32``
        only on the small ``(K, K)`` lookup slice inside ``route``.
    next_nodes : Array
        Int16 ``(M, N, N)`` first-hop node index on the shortest walk from node
        ``i`` to node ``j`` (``j`` itself when directly visible, ``-1`` when
        unreachable).
    cell_nodes : Array
        Int16 ``(M, rows, columns, K)`` indices of up to ``K`` visible graph
        nodes per 0.25-unit cell center (or nearest open cell when blocked),
        ranked by Pareto shortest-path target wins and tie-broken by Euclidean
        distance, padded with ``-1``.
    center_nodes : Array
        Int16 ``(M,)`` index of the valid graph node nearest the map center
        ``(map_width / 2, map_height / 2)``, or ``-1`` when a map has no
        obstacles (in which case the geometric center is open).
    """

    layouts: Array
    layout_fingerprints: Array
    valid_maps: Array
    nodes: Array
    walks: Array
    next_nodes: Array
    cell_nodes: Array
    center_nodes: Array


class FastRoute(NamedTuple):
    """Hold one actor's computed route toward a goal point.

    Attributes
    ----------
    length : Array
        Float32 scalar walking distance in map units: straight Euclidean length
        when the segment slides clear or the map is not in the tables, else the
        corner-graph walk length (or ``inf`` if no walk exists).
    waypoint : Array
        Float32 ``(2,)`` world-space point to steer toward next: ``goal`` when
        the straight segment is clear, the map is unknown or no graph walk
        exists, otherwise the walk's next unobstructed corner node.
    """

    length: Array
    waypoint: Array


def _fingerprint_layouts_np(layouts: np.ndarray) -> np.ndarray:
    """Compute float32 ``(M, 4)`` deterministic projections of obstacle layouts."""
    flat = np.ascontiguousarray(layouts, dtype=np.float32).reshape(len(layouts), -1)
    return (flat @ _FINGERPRINT_PROJECTION).astype(np.float32)


def _fingerprint_one_jax(obstacles: Array) -> Array:
    """Compute the exact IEEE float32 ``(4,)`` projection of one obstacle table."""
    proj = jnp.asarray(_FINGERPRINT_PROJECTION, dtype=jnp.float32)
    flat = jnp.reshape(obstacles.astype(jnp.float32), (-1, 1))
    return jnp.sum(flat * proj, axis=0)


def _length(vectors: Array) -> Array:
    """Return Euclidean lengths along the last axis of ``vectors`` in map units."""
    return jnp.sqrt(jnp.sum(jnp.square(vectors), axis=-1))


def empty_fast_navigation_tables(
    *,
    map_width: float = 20.0,
    map_height: float = 10.0,
    candidates_per_cell: int = CANDIDATES_PER_CELL,
) -> FastNavigationTables:
    """Return a valid sentinel ``FastNavigationTables`` that matches no map.

    Parameters
    ----------
    map_width, map_height : float, default=20.0, 10.0
        Map dimensions in map units, whole multiples of ``CANDIDATE_CELL_SIZE``.
    candidates_per_cell : int, default=CANDIDATES_PER_CELL
        Width ``K`` of the ``cell_nodes`` last axis, at least 1.

    Returns
    -------
    FastNavigationTables
        Single-slot sentinel tables with ``valid_maps = [False]`` so ``find_map``
        always reports ``known_map = False`` even on obstacle-free maps.

    Raises
    ------
    ValueError
        If ``candidates_per_cell < 1`` or map dimensions are not whole multiples
        of ``CANDIDATE_CELL_SIZE``.
    """
    if candidates_per_cell < 1:
        raise ValueError("candidates_per_cell must be at least 1.")
    rows = round(map_height / CANDIDATE_CELL_SIZE)
    columns = round(map_width / CANDIDATE_CELL_SIZE)
    if (
        rows < 1
        or columns < 1
        or not math.isclose(rows * CANDIDATE_CELL_SIZE, map_height)
        or not math.isclose(columns * CANDIDATE_CELL_SIZE, map_width)
    ):
        raise ValueError(
            "map_width and map_height must be positive whole multiples of "
            f"{CANDIDATE_CELL_SIZE}."
        )
    return FastNavigationTables(
        layouts=jnp.zeros(
            (1, MAX_OBSTACLE_SLOTS, OBSTACLE_FEATURES), dtype=jnp.float32
        ),
        layout_fingerprints=jnp.zeros((1, _FINGERPRINT_DIM), dtype=jnp.float32),
        valid_maps=jnp.zeros((1,), dtype=jnp.bool_),
        nodes=jnp.zeros((1, 1, 2), dtype=jnp.float32),
        walks=jnp.full((1, 1, 1), jnp.inf, dtype=jnp.float16),
        next_nodes=jnp.full((1, 1, 1), -1, dtype=jnp.int16),
        cell_nodes=jnp.full(
            (1, rows, columns, candidates_per_cell), -1, dtype=jnp.int16
        ),
        center_nodes=jnp.full((1,), -1, dtype=jnp.int16),
    )


def _select_pareto_candidates(
    sight: np.ndarray, walks: np.ndarray, candidates_per_cell: int
) -> np.ndarray:
    """Rank each cell's visible corners by how many graph targets they open."""
    num_cells = sight.shape[0]
    chosen = np.full((num_cells, candidates_per_cell), -1, dtype=np.int16)
    finite_walks = np.isfinite(walks)
    for cell in range(num_cells):
        row = sight[cell]
        visible = np.flatnonzero(np.isfinite(row))
        if visible.size == 0:
            continue
        if visible.size <= candidates_per_cell:
            order = visible[np.argsort(row[visible], kind="stable")]
            chosen[cell, : order.size] = order
            continue
        totals = row[visible, None] + walks[visible, :]
        reachable = np.any(finite_walks[visible, :], axis=0)
        if np.any(reachable):
            winners = np.argmin(totals[:, reachable], axis=0)
            counts = np.bincount(winners, minlength=visible.size)
        else:
            counts = np.zeros(visible.size, dtype=np.int64)
        order = np.lexsort((row[visible], -counts))
        chosen[cell, :candidates_per_cell] = visible[order[:candidates_per_cell]]
    return chosen


def _build_single_map(
    config: EnvConfig,
    *,
    candidates_per_cell: int,
    walks_dtype: np.dtype[np.floating],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build one map's corner graph, walks, 0.25-unit cell lists and center node."""
    obstacles = np.asarray(config.obstacles, dtype=np.float32)
    width, height = float(config.map_width), float(config.map_height)
    nodes = _corner_nodes(obstacles)
    nodes = nodes[~_blocked_points(nodes, obstacles, width, height)]
    walks = _sight_lengths(nodes, nodes, obstacles, width, height)
    np.fill_diagonal(walks, 0.0)
    count = len(nodes)
    targets = np.broadcast_to(np.arange(count), (count, count))
    next_nodes = np.where(np.isfinite(walks), targets, -1)
    for k in range(count):
        through = walks[:, k, None] + walks[None, k, :]
        shorter = through < walks
        walks = np.where(shorter, through, walks)
        next_nodes = np.where(shorter, next_nodes[:, k, None], next_nodes)

    if count > 0:
        center = np.asarray([width * 0.5, height * 0.5], dtype=np.float32)
        center_node = int(np.argmin(np.sum(np.square(nodes - center), axis=-1)))
    else:
        center_node = -1

    blocked = np.asarray(
        blocked_cells(
            jnp.asarray(obstacles),
            map_width=width,
            map_height=height,
            cell_size=CANDIDATE_CELL_SIZE,
            body_radius=BODY_RADIUS,
        )
    )
    rows, columns = blocked.shape
    row_index, column_index = np.nonzero(~blocked)
    open_centers = np.stack(
        [
            (column_index + 0.5) * CANDIDATE_CELL_SIZE,
            (row_index + 0.5) * CANDIDATE_CELL_SIZE,
        ],
        axis=1,
    ).astype(np.float32)
    if count > 0 and len(open_centers) > 0:
        sight = _sight_lengths(open_centers, nodes, obstacles, width, height)
        cells = np.full((rows, columns, candidates_per_cell), -1, dtype=np.int16)
        cells[row_index, column_index] = _select_pareto_candidates(
            sight, walks, candidates_per_cell
        )
    else:
        cells = np.full((rows, columns, candidates_per_cell), -1, dtype=np.int16)

    if blocked.any() and not blocked.all():
        from scipy import ndimage  # pyright: ignore[reportMissingTypeStubs]

        source = cast(
            np.ndarray,
            ndimage.distance_transform_edt(
                blocked, return_distances=False, return_indices=True
            ),
        )
        cells = cells[source[0], source[1]]

    return (
        nodes.astype(np.float32),
        walks.astype(walks_dtype),
        next_nodes.astype(np.int16),
        cells.astype(np.int16),
        center_node,
    )


def build_fast_navigation_tables(
    configs: Sequence[EnvConfig],
    *,
    candidates_per_cell: int = CANDIDATES_PER_CELL,
    walks_dtype: np.dtype[np.floating] | type[np.floating] = np.float16,
) -> FastNavigationTables:
    """Build corner-graph navigation tables for a sequence of maps on the host.

    Parameters
    ----------
    configs : sequence of EnvConfig
        One scalar configuration per map, with distinct obstacle tables and a
        shared map size whose width and height are whole multiples of
        ``CANDIDATE_CELL_SIZE`` (0.25 map units). Only ``obstacles``,
        ``map_width`` and ``map_height`` are read.
    candidates_per_cell : int, default=CANDIDATES_PER_CELL
        Number of visible graph nodes ``K`` stored per 0.25-unit cell (ranked
        by Pareto shortest-path target wins, tie-broken by distance), at least
        1.
    walks_dtype : numpy floating dtype, default=numpy.float16
        Storage dtype for the all-pairs ``walks`` matrix (``float16`` halves
        device memory and preserves exact ``inf``; ``float32`` is accepted for
        precision audits).

    Returns
    -------
    FastNavigationTables
        JAX arrays on the default device in the given map order, padded to the
        largest node count across ``configs``.

    Raises
    ------
    ValueError
        If ``configs`` is empty, ``candidates_per_cell < 1``, map sizes differ,
        ``map_width`` or ``map_height`` is not a whole multiple of
        ``CANDIDATE_CELL_SIZE`` (0.25), or two maps share identical obstacle
        tables.
    RuntimeError
        If two distinct obstacle tables fail the minimum pairwise fingerprint
        separation check (``1e-2`` L1 distance).

    Notes
    -----
    Host-only. Compiles Core's swept-segment query once and writes no files.
    """
    if not configs:
        raise ValueError("Fast navigation tables need at least one map.")
    if candidates_per_cell < 1:
        raise ValueError("candidates_per_cell must be at least 1.")
    sizes = {(float(c.map_width), float(c.map_height)) for c in configs}
    if len(sizes) != 1:
        raise ValueError("Fast navigation tables need maps of one size.")
    layouts = np.stack([np.asarray(c.obstacles, dtype=np.float32) for c in configs])
    if len({layout.tobytes() for layout in layouts}) != len(layouts):
        raise ValueError("Two fast navigation maps share an obstacle table.")

    fingerprints = _fingerprint_layouts_np(layouts)
    if len(fingerprints) > 1:
        diff = np.sum(
            np.abs(fingerprints[:, None, :] - fingerprints[None, :, :]), axis=-1
        )
        np.fill_diagonal(diff, np.inf)
        min_sep = float(np.min(diff))
        if not np.isfinite(min_sep) or min_sep <= _FINGERPRINT_MIN_SEPARATION:
            raise RuntimeError(
                "Layout fingerprints failed pairwise separation check "
                f"(min L1 {min_sep:.3e} <= {_FINGERPRINT_MIN_SEPARATION:.1e})."
            )

    resolved_dtype = np.dtype(walks_dtype)
    built = [
        _build_single_map(
            config,
            candidates_per_cell=candidates_per_cell,
            walks_dtype=resolved_dtype,
        )
        for config in configs
    ]
    max_nodes = max(1, *(len(parts[0]) for parts in built))
    num_maps = len(built)
    nodes = np.zeros((num_maps, max_nodes, 2), dtype=np.float32)
    walks = np.full((num_maps, max_nodes, max_nodes), np.inf, dtype=resolved_dtype)
    next_nodes = np.full((num_maps, max_nodes, max_nodes), -1, dtype=np.int16)
    center_nodes = np.full((num_maps,), -1, dtype=np.int16)
    for index, (map_nodes, map_walks, map_next, _cells, center_node) in enumerate(
        built
    ):
        count = len(map_nodes)
        if count > 0:
            nodes[index, :count] = map_nodes
            walks[index, :count, :count] = map_walks
            next_nodes[index, :count, :count] = map_next
        center_nodes[index] = center_node

    return FastNavigationTables(
        layouts=jnp.asarray(layouts, dtype=jnp.float32),
        layout_fingerprints=jnp.asarray(fingerprints, dtype=jnp.float32),
        valid_maps=jnp.ones((num_maps,), dtype=jnp.bool_),
        nodes=jnp.asarray(nodes, dtype=jnp.float32),
        walks=jnp.asarray(walks, dtype=resolved_dtype),
        next_nodes=jnp.asarray(next_nodes, dtype=jnp.int16),
        cell_nodes=jnp.asarray(
            np.stack([parts[3] for parts in built]), dtype=jnp.int16
        ),
        center_nodes=jnp.asarray(center_nodes, dtype=jnp.int16),
    )


def fast_navigation_tables_identity(
    configs: Sequence[EnvConfig],
    *,
    candidates_per_cell: int = CANDIDATES_PER_CELL,
) -> str:
    """Return a content-addressed SHA-256 hex digest for a map table set.

    Parameters
    ----------
    configs : sequence of EnvConfig
        Map configurations in table order.
    candidates_per_cell : int, default=CANDIDATES_PER_CELL
        Candidate count ``K`` stored per 0.25-unit cell.

    Returns
    -------
    str
        SHA-256 hex digest covering ``FAST_TABLE_BUILDER_VERSION``,
        ``CANDIDATE_CELL_SIZE``, ``candidates_per_cell``, the fingerprint
        projection weights, and each map's float32 obstacles and map size.
    """
    digest = hashlib.sha256(
        f"fast-bot-navigation:{FAST_TABLE_BUILDER_VERSION}:"
        f"{CANDIDATE_CELL_SIZE}:{candidates_per_cell}".encode()
    )
    digest.update(np.ascontiguousarray(_FINGERPRINT_PROJECTION).tobytes())
    for config in configs:
        for part in (config.obstacles, (config.map_width, config.map_height)):
            digest.update(np.asarray(part, dtype=np.float32).tobytes())
    return digest.hexdigest()


def load_fast_navigation_tables(
    configs: Sequence[EnvConfig],
    *,
    cache_dir: Path | None = None,
    candidates_per_cell: int = CANDIDATES_PER_CELL,
) -> FastNavigationTables:
    """Load fast navigation tables from the disk cache, or build and save them.

    Parameters
    ----------
    configs : sequence of EnvConfig
        Map configurations in table order, as ``build_fast_navigation_tables``
        accepts.
    cache_dir : pathlib.Path or None, default=None
        Directory holding cached ``.npz`` archives. ``None`` uses
        ``default_cache_dir() / "fast-bot-navigation"``.
    candidates_per_cell : int, default=CANDIDATES_PER_CELL
        Candidate count ``K`` stored per 0.25-unit cell.

    Returns
    -------
    FastNavigationTables
        JAX arrays on the default device matching ``build_fast_navigation_tables``.

    Raises
    ------
    ValueError
        If ``configs`` fails validation.
    RuntimeError
        If distinct obstacle tables fail the fingerprint separation check.

    Warns
    -----
    UserWarning
        The cache folder cannot be written. The built tables are returned all the
        same, and the next process builds them again.

    Notes
    -----
    Host-only. Prints one line to standard error before it builds. A saved file that
    cannot be read or fails its SHA-256 check is built again and replaced. Writes
    atomically via a temporary file and rename to
    ``<cache_dir>/<fast_navigation_tables_identity>.npz``. For all 52 installed
    Team Deathmatch maps at ``K = 16`` with ``float16`` walks, the uncompressed
    archive is about 18.0 MiB (about 0.35 MiB per map) and builds once per machine.
    """
    if cache_dir is None:
        from marl_battlegrounds.evaluation.tournament_assets import default_cache_dir

        cache_dir = default_cache_dir() / "fast-bot-navigation"
    identity = fast_navigation_tables_identity(
        configs, candidates_per_cell=candidates_per_cell
    )
    path = cache_dir / f"{identity}.npz"
    try:
        with np.load(path) as stored:
            arrays = [stored[name] for name in FastNavigationTables._fields]
            whole = _arrays_digest(arrays) == str(stored["arrays_digest"])
    except (
        OSError,
        EOFError,
        KeyError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
        zlib.error,
    ):
        whole, arrays = False, []
    if whole:
        return FastNavigationTables(*(jnp.asarray(array) for array in arrays))

    print(
        f"Building the scripted teams' route tables for {len(configs)} map(s), once on "
        "this machine. All 52 maps can take a few minutes.",
        file=sys.stderr,
        flush=True,
    )
    tables = build_fast_navigation_tables(
        configs, candidates_per_cell=candidates_per_cell
    )
    arrays = [np.asarray(array) for array in tables]
    partial = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp.npz")
    named: dict[str, np.ndarray] = dict(
        zip(FastNavigationTables._fields, arrays, strict=True)
    )
    named["arrays_digest"] = np.asarray(_arrays_digest(arrays))
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            np.savez(partial, **named)  # pyright: ignore[reportArgumentType]
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    except OSError as error:
        warnings.warn(
            f"The scripted teams' route tables could not be saved in {cache_dir} "
            f"({error}), so the next program builds them again. Set XDG_CACHE_HOME "
            "(LOCALAPPDATA on Windows) to a folder that you can write to.",
            stacklevel=2,
        )
    return tables


@lru_cache(maxsize=2)
def load_installed_tdm_navigation_tables(
    cache_dir: Path | None = None,
) -> FastNavigationTables:
    """Return shared navigation tables for all 52 installed Team Deathmatch maps.

    Parameters
    ----------
    cache_dir : pathlib.Path or None, default=None
        Optional cache folder forwarded to ``load_fast_navigation_tables``.

    Returns
    -------
    FastNavigationTables
        Shared immutable tables covering installed Team Deathmatch maps 0 to 51,
        cached once per machine on disk and reused in memory across policies.

    Notes
    -----
    Host-only. Results are memoized per ``cache_dir`` via
    ``functools.lru_cache(maxsize=2)`` on the JAX default device active at
    first call, so plain ``reset``/``step`` loops, ``evaluate``, ``tournament``
    and training share one table tree without modifying shared runner code.
    """
    from marl_battlegrounds.tasks import (
        AgentClassName,
        list_tdm_maps,
        make_standard_team_deathmatch_config,
    )

    roster: tuple[AgentClassName, ...] = (
        "mage",
        "warrior",
        "hunter",
        "rogue",
        "priest",
    )
    configs = [
        make_standard_team_deathmatch_config(
            team_a_roster=roster,
            team_b_roster=roster,
            map_id=info.map_id,
        )
        for info in list_tdm_maps()
    ]
    return load_fast_navigation_tables(configs, cache_dir=cache_dir)


def find_map(tables: FastNavigationTables, obstacles: Array) -> tuple[Array, Array]:
    """Match an observed obstacle table against ``tables`` by content alone.

    Parameters
    ----------
    tables : FastNavigationTables
        Navigation tables carried in policy variables.
    obstacles : Array
        Float32 ``(32, 8)`` public obstacle rows from ``map_obstacle_features``.

    Returns
    -------
    map_row : Array
        Scalar int32 index into ``tables`` (``0`` when unmatched; callers must
        gate graph use on ``known_map``).
    known_map : Array
        Scalar bool that is ``True`` if and only if ``tables.valid_maps[map_row]``
        is ``True`` and ``tables.layouts[map_row]`` equals ``obstacles`` exactly.

    Notes
    -----
    Pure JAX; reads only ``obstacles`` and never uses map IDs.
    """
    fp = _fingerprint_one_jax(obstacles)
    fp_dist = jnp.sum(jnp.abs(tables.layout_fingerprints - fp[None, :]), axis=-1)
    fp_dist = jnp.where(tables.valid_maps, fp_dist, jnp.inf)
    row = jnp.argmin(fp_dist).astype(jnp.int32)
    known = tables.valid_maps[row] & jnp.all(tables.layouts[row] == obstacles)
    return row, known


def _cell_entry(cell_nodes: Array, map_row: Array, point: Array) -> Array:
    """Return int16 ``(K,)`` candidate node IDs for the 0.25-unit cell of ``point``."""
    rows, columns = cell_nodes.shape[1:3]
    cell = jnp.floor(point / CANDIDATE_CELL_SIZE).astype(jnp.int32)
    return cell_nodes[
        map_row,
        jnp.clip(cell[1], 0, rows - 1),
        jnp.clip(cell[0], 0, columns - 1),
    ]


def _route_and_eight_steps(
    tables: FastNavigationTables,
    map_row: Array,
    known_map: Array,
    origin: Array,
    goal: Array,
    speed: Array,
    radius: Array,
    obstacles: Array,
    map_size: Array,
    *,
    include_compass: bool = True,
) -> tuple[FastRoute, Array]:
    """Compute shortest corner-graph waypoint and optional 8 compass step fractions.

    Evaluates ``origin -> goal`` with one swept-segment query, sweeps the
    ``2 * K`` entry/exit candidate segments (plus 8 compass step segments when
    ``include_compass`` is ``True``) in 8-segment ``jax.lax.scan`` chunks to
    bound XLA scratch memory, and checks one string-pull segment from
    ``origin`` to the onward node.
    """
    nodes = tables.nodes[map_row]
    near = _cell_entry(tables.cell_nodes, map_row, origin)
    far = _cell_entry(tables.cell_nodes, map_row, goal)
    near_idx = jnp.maximum(near, 0)
    far_idx = jnp.maximum(far, 0)
    near_pts = nodes[near_idx]
    far_pts = nodes[far_idx]
    k = near.shape[0]

    straight_frac = _swept_fraction(
        origin[None, :],
        goal[None, :],
        jnp.asarray([radius], dtype=jnp.float32),
        map_size[0],
        map_size[1],
        obstacles,
    )[0]
    start_parts = [jnp.broadcast_to(origin, (k, 2)), far_pts]
    end_parts = [near_pts, jnp.broadcast_to(goal, (k, 2))]
    if include_compass:
        dirs = UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY[1:]
        step_starts = jnp.broadcast_to(origin, (8, 2))
        step_ends = step_starts + dirs * speed
        start_parts.append(step_starts)
        end_parts.append(step_ends)
    starts_batch = jnp.concatenate(start_parts, axis=0)
    ends_batch = jnp.concatenate(end_parts, axis=0)
    total_segs = starts_batch.shape[0]
    chunk_size = 8
    pad = (-total_segs) % chunk_size
    if pad:
        pad_pts = jnp.broadcast_to(origin, (pad, 2))
        starts_padded = jnp.concatenate([starts_batch, pad_pts], axis=0)
        ends_padded = jnp.concatenate([ends_batch, pad_pts], axis=0)
    else:
        starts_padded = starts_batch
        ends_padded = ends_batch
    n_chunks = starts_padded.shape[0] // chunk_size
    chunk_radii = jnp.full((chunk_size,), radius, dtype=jnp.float32)

    def _sweep_chunk(_carry: None, pair: tuple[Array, Array]) -> tuple[None, Array]:
        seg_starts, seg_ends = pair
        return None, _swept_fraction(
            seg_starts, seg_ends, chunk_radii, map_size[0], map_size[1], obstacles
        )

    _, chunk_fracs = jax.lax.scan(
        _sweep_chunk,
        None,
        (
            starts_padded.reshape(n_chunks, chunk_size, 2),
            ends_padded.reshape(n_chunks, chunk_size, 2),
        ),
    )
    all_batch_fracs = chunk_fracs.reshape(n_chunks * chunk_size)[:total_segs]
    step_fractions = (
        all_batch_fracs[2 * k :]
        if include_compass
        else jnp.zeros((8,), dtype=jnp.float32)
    )

    straight = straight_frac >= CLEAR_FRACTION
    clear_nodes = all_batch_fracs[: 2 * k] >= CLEAR_FRACTION
    near_clear = clear_nodes[:k]
    far_clear = clear_nodes[k:]

    near_present = near >= 0
    far_present = far >= 0
    near_valid = near_present & near_clear
    far_valid = far_present & far_clear
    near_use = jnp.where(jnp.any(near_valid), near_valid, near_present)
    far_use = jnp.where(jnp.any(far_valid), far_valid, far_present)

    to_near = jnp.where(near_use, _length(near_pts - origin), jnp.inf)
    from_far = jnp.where(far_use, _length(far_pts - goal), jnp.inf)
    walks_sub = tables.walks[map_row][near_idx[:, None], far_idx[None, :]].astype(
        jnp.float32
    )
    via = walks_sub + from_far[None, :]
    exit_choice = jnp.argmin(via, axis=1)
    total = to_near + jnp.min(via, axis=1)
    best = jnp.argmin(total)
    entry = near_idx[best]
    exit_slot = exit_choice[best]
    exit_node = far_idx[exit_slot]
    exit_sees_goal = far_clear[exit_slot]
    walk_length = total[best]

    after = jnp.where(
        entry == exit_node,
        jnp.int16(-1),
        tables.next_nodes[map_row][entry, exit_node],
    )
    terminal_point = jnp.where(exit_sees_goal, goal, nodes[exit_node])
    onward = jnp.where(after >= 0, nodes[jnp.maximum(after, 0)], terminal_point)
    onward_clear = (
        _swept_fraction(
            origin[None, :],
            onward[None, :],
            jnp.asarray([radius], dtype=jnp.float32),
            map_size[0],
            map_size[1],
            obstacles,
        )[0]
        >= CLEAR_FRACTION
    )
    at_blocked_terminal = (
        (entry == exit_node)
        & ~exit_sees_goal
        & (_length(nodes[exit_node] - origin) < PASSED_NODE_DISTANCE)
    )
    passed = (_length(nodes[entry] - origin) < PASSED_NODE_DISTANCE) | onward_clear
    direct = straight | ~known_map
    use_graph = ~direct & jnp.isfinite(walk_length)
    graph_wp = jnp.where(
        at_blocked_terminal, origin, jnp.where(passed, onward, nodes[entry])
    )
    planned = FastRoute(
        length=jnp.where(direct, _length(goal - origin), walk_length),
        waypoint=jnp.where(use_graph, graph_wp, goal),
    )
    return planned, step_fractions


def route(
    tables: FastNavigationTables,
    map_row: Array,
    known_map: Array,
    origin: Array,
    goal: Array,
    obstacles: Array,
    map_size: Array,
    body_radius: Array | float = BODY_RADIUS,
) -> FastRoute:
    """Compute an actor's shortest unobstructed waypoint toward ``goal``.

    Parameters
    ----------
    tables : FastNavigationTables
        Navigation tables from policy variables.
    map_row, known_map : Array
        Output of ``find_map(tables, obstacles)``.
    origin, goal : Array
        Float32 ``(2,)`` actor center and target point in map units.
    obstacles : Array
        Float32 ``(32, 8)`` public obstacle table.
    map_size : Array
        Float32 ``(2,)`` map ``[width, height]`` in map units.
    body_radius : Array or float, default=BODY_RADIUS
        Actor collision radius in map units (0.5 for every class).

    Returns
    -------
    FastRoute
        Shortest walk length and immediate unobstructed waypoint.

    Notes
    -----
    Pure JAX for one actor; compose with ``vmap`` and ``jit``. Checks the
    direct segment ``origin -> goal`` first; when blocked on a known map,
    verifies visibility from the exact continuous ``origin`` and into ``goal``
    against the cell's ``K`` candidate graph nodes, solves the ``K x K``
    shortest walk in ``float32``, and string-pulls one segment ahead when
    unobstructed.
    """
    planned, _ = _route_and_eight_steps(
        tables,
        map_row,
        known_map,
        origin,
        goal,
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray(body_radius, dtype=jnp.float32),
        obstacles,
        map_size,
        include_compass=False,
    )
    return planned


def _select_waypoint_move(
    origin: Array,
    waypoint: Array,
    move_mask: Array,
    fractions: Array,
    speed: Array,
    radius: Array,
    obstacles: Array,
    map_size: Array,
    *,
    body_clear: Array | None = None,
    allow_sideways_body: Array | bool = False,
) -> Array:
    """Pick the legal move in ``0..8`` making the best clear progress to ``waypoint``.

    Evaluates the eight actual single-step endpoints ``end_k = origin +
    (fractions[k] * speed) * dirs[k]`` and checks whether each endpoint retains
    clear line-of-slide sight to ``waypoint``. Preferring endpoints that keep
    sight of ``waypoint`` and strictly decrease ``||waypoint - end_k||`` prevents
    the actor from stepping into obstacle shadows or grazing corners and
    oscillating back to an earlier graph node. When ``body_clear`` is supplied
    for regular teammate screening (``allow_sideways_body=False``), only forward
    moves within roughly 45 degrees (``dot >= 0.65``) prefer body clearance so
    formation spacing never yields sideways or backward ahead of forward progress;
    custom stationary-blocker bypass (``allow_sideways_body=True``) also permits
    neutral sideways steps around a blocker.
    """
    dirs = UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY[1:]
    delta = waypoint - origin
    dist_start = _length(delta)
    has_intent = (dist_start > GEOMETRY_TOLERANCE) & (speed > 0.0)

    endpoints = origin[None, :] + dirs * (fractions[:, None] * speed)
    wp_batch = jnp.broadcast_to(waypoint, (8, 2))
    radii = jnp.full((8,), radius, dtype=jnp.float32)
    end_sees_wp = (
        _swept_fraction(endpoints, wp_batch, radii, map_size[0], map_size[1], obstacles)
        >= CLEAR_FRACTION
    )
    dist_end = _length(wp_batch - endpoints)
    progress = dist_start - dist_end
    makes_progress = progress > GEOMETRY_TOLERANCE

    unit_dir = delta / jnp.where(dist_start > GEOMETRY_TOLERANCE, dist_start, 1.0)
    dots = dirs @ unit_dir
    legal = move_mask[1:]
    admissible = legal & (fractions >= MINIMUM_MOVEMENT_FRACTION)

    def _pick(mask: Array, score: Array) -> tuple[Array, Array]:
        best_idx = jnp.argmax(jnp.where(mask, score, -jnp.inf)).astype(jnp.int32)
        return best_idx + 1, jnp.any(mask)

    if body_clear is not None:
        sideways_flag = jnp.asarray(allow_sideways_body, dtype=jnp.bool_)
        eff_body = jnp.where(sideways_flag, body_clear, body_clear & (dots >= 0.65))
        m_b0, h_b0 = _pick(
            admissible & eff_body & end_sees_wp & makes_progress, progress
        )
        m_b1, h_b1 = _pick(admissible & eff_body & makes_progress, progress)
        m_b2, h_b2_raw = _pick(admissible & body_clear & (dots >= -0.05), dots)
        h_b2 = sideways_flag & h_b2_raw
    else:
        m_b0 = m_b1 = m_b2 = jnp.int32(0)
        h_b0 = h_b1 = h_b2 = jnp.bool_(False)

    m_s0, h_s0 = _pick(admissible & end_sees_wp & makes_progress, progress)
    m_s1, h_s1 = _pick(admissible & makes_progress, progress)
    m_s2, h_s2 = _pick(
        legal & (fractions > GEOMETRY_TOLERANCE) & makes_progress, progress
    )
    m_s3, h_s3 = _pick(admissible, dots)

    chosen = jnp.where(
        h_b0,
        m_b0,
        jnp.where(
            h_b1,
            m_b1,
            jnp.where(
                h_b2,
                m_b2,
                jnp.where(
                    h_s0,
                    m_s0,
                    jnp.where(
                        h_s1,
                        m_s1,
                        jnp.where(h_s2, m_s2, jnp.where(h_s3, m_s3, 0)),
                    ),
                ),
            ),
        ),
    )
    return jnp.where(has_intent, chosen, 0).astype(jnp.int32)


def _body_clear_matrix(
    origin: Array,
    speed: Array,
    radius: Array,
    fractions: Array,
    body_pos: Array,
    body_radii: Array,
) -> Array:
    """Compute the ``(8, B)`` boolean clearance matrix for 8 compass steps vs bodies."""
    dirs = UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY[1:]
    segments = dirs * (fractions[:, None] * speed)
    rel_start = body_pos - origin[None, :]
    seg_len_sq = jnp.sum(jnp.square(segments), axis=-1)
    proj = jnp.sum(segments[:, None, :] * rel_start[None, :, :], axis=-1)
    t = jnp.clip(
        proj / jnp.where(seg_len_sq[:, None] > 1e-12, seg_len_sq[:, None], 1.0),
        0.0,
        1.0,
    )
    closest = segments[:, None, :] * t[:, :, None] - rel_start[None, :, :]
    min_dist = _length(closest)
    start_dist = _length(rel_start)[None, :]
    end_dist = _length(segments[:, None, :] - rel_start[None, :, :])
    required = radius + body_radii[None, :]

    return jnp.where(
        start_dist < required - GEOMETRY_TOLERANCE,
        (proj <= GEOMETRY_TOLERANCE) & (end_dist > start_dist + GEOMETRY_TOLERANCE),
        min_dist >= required - GEOMETRY_TOLERANCE,
    )


def _extract_body_geometry(unit_features: Array) -> tuple[Array, Array]:
    """Extract float32 ``(B, 2)`` positions and ``(B,)`` radii from unit rows."""
    pos = jnp.stack(
        [
            unit_features[:, AGENT_FEATURE_X],
            unit_features[:, AGENT_FEATURE_Y],
        ],
        axis=-1,
    )
    radii = unit_features[:, AGENT_FEATURE_RADIUS]
    return pos, radii


def _observed_ally_blockers(
    observation: Observation,
) -> tuple[Array, Array, Array]:
    """Return ``(pos, radii, mask)`` for observed living teammates (5 rows)."""
    allies = observation.ally_unit_features
    ally_ids = jnp.arange(MAX_AGENTS_PER_TEAM)
    ally_living = (
        observation.ally_visibility_mask
        & (allies[:, AGENT_FEATURE_ACTIVE] > 0)
        & (allies[:, AGENT_FEATURE_ALIVE] > 0)
        & (ally_ids != observation.self_ally_index)
    )
    pos, radii = _extract_body_geometry(allies)
    return pos, radii, ally_living


def choose_fast_move(
    tables: FastNavigationTables,
    observation: Observation,
    action_mask: ActionMask,
    intended_direction: Array,
    *,
    approach: Array | bool = False,
    body_features: Array | None = None,
    body_mask: Array | None = None,
    use_custom_bodies: Array | bool = False,
) -> Array:
    """Choose a legal move using corner-graph routing and 8-direction clearance.

    Parameters
    ----------
    tables : FastNavigationTables
        Map navigation tables from ``Policy.variables``.
    observation : Observation
        One actor's current observation (no batch or observer axis).
    action_mask : ActionMask
        Exact action mask for the same actor and decision.
    intended_direction : Array
        Float32 ``(2,)`` displacement vector. When ``approach`` is ``True``,
        ``origin + intended_direction`` is the target goal point to route to.
        When ``approach`` is ``False``, this is the retreat direction; if no
        distance-increasing move is admissible, the actor takes an
        obstacle-tangent slide (``dot >= -0.05``) scored toward the center-most
        valid graph node (or map center on unknown/open maps), and returns Stay
        (``0``) in a dead corner.
    approach : Array or bool, default=False
        Whether movement approaches a world goal (``True``) or retreats
        (``False``).
    body_features : Array or None, default=None
        Optional float32 ``(10, 58)`` permitted observed unit rows for custom
        body-aware pursuit (such as Rogue prey pursuit). Must be passed
        together with ``body_mask``; selected when ``use_custom_bodies`` is
        ``True``.
    body_mask : Array or None, default=None
        Optional bool ``(10,)`` stationary blocker mask paired with
        ``body_features``. Must be passed together with ``body_features``.
    use_custom_bodies : Array or bool, default=False
        Scalar boolean selecting ``(body_features, body_mask)`` over the
        default observed-teammate screen so bots with specialized pursuit
        evaluate corner-graph routing once per actor per step.

    Returns
    -------
    Array
        Scalar int32 movement action ID in ``0..8`` (0 = Stay).

    Raises
    ------
    ValueError
        If exactly one of ``body_features`` and ``body_mask`` is provided.

    Notes
    -----
    Pure JAX; replaces ``reactive_common.refine_movement`` and
    ``_body_aware_move`` using corner-graph routing, chunked obstacle sweeps,
    and eight-direction sight-preserving stepping without iterative multi-body
    projection passes.
    """
    if (body_features is None) != (body_mask is None):
        raise ValueError(
            "body_features and body_mask must either both be provided or both be None."
        )
    own = observation.self_features
    origin = jnp.asarray(
        [own[AGENT_FEATURE_X], own[AGENT_FEATURE_Y]],
        dtype=jnp.float32,
    )
    speed = own[AGENT_FEATURE_EFFECTIVE_MOVEMENT_SPEED]
    radius = own[AGENT_FEATURE_RADIUS]
    map_size = jnp.asarray(
        [
            observation.context_features[CONTEXT_FEATURE_MAP_WIDTH],
            observation.context_features[CONTEXT_FEATURE_MAP_HEIGHT],
        ],
        dtype=jnp.float32,
    )
    obstacles = observation.map_obstacle_features
    map_row, known_map = find_map(tables, obstacles)

    center_idx = tables.center_nodes[map_row]
    escape_goal = jnp.where(
        known_map & (center_idx >= 0),
        tables.nodes[map_row][jnp.maximum(center_idx, 0)],
        map_size * 0.5,
    )
    approach_flag = jnp.asarray(approach, dtype=jnp.bool_)
    route_goal = jnp.where(approach_flag, origin + intended_direction, escape_goal)
    planned, fractions = _route_and_eight_steps(
        tables,
        map_row,
        known_map,
        origin,
        route_goal,
        speed,
        radius,
        obstacles,
        map_size,
    )
    if body_features is not None and body_mask is not None:
        custom_pos, custom_radii = _extract_body_geometry(body_features)
        if use_custom_bodies is True:
            custom_flag = jnp.bool_(True)
            active_pos = custom_pos
            active_radii = custom_radii
            active_mask = body_mask
        else:
            ally_pos, ally_radii, ally_mask = _observed_ally_blockers(observation)
            custom_flag = jnp.asarray(use_custom_bodies, dtype=jnp.bool_)
            pad_count = custom_pos.shape[0] - ally_pos.shape[0]
            if pad_count < 0:
                raise ValueError(
                    "body_features must have at least MAX_AGENTS_PER_TEAM rows "
                    "when dynamically selecting against observed allies."
                )
            obs_pos = jnp.concatenate(
                [ally_pos, jnp.zeros((pad_count, 2), dtype=jnp.float32)], axis=0
            )
            obs_radii = jnp.concatenate(
                [ally_radii, jnp.zeros((pad_count,), dtype=jnp.float32)], axis=0
            )
            obs_mask = jnp.concatenate(
                [ally_mask, jnp.zeros((pad_count,), dtype=jnp.bool_)], axis=0
            )
            active_pos = jnp.where(custom_flag, custom_pos, obs_pos)
            active_radii = jnp.where(custom_flag, custom_radii, obs_radii)
            active_mask = jnp.where(custom_flag, body_mask, obs_mask)
    else:
        ally_pos, ally_radii, ally_mask = _observed_ally_blockers(observation)
        custom_flag = jnp.bool_(False)
        active_pos = ally_pos
        active_radii = ally_radii
        active_mask = ally_mask

    clear_matrix = _body_clear_matrix(
        origin, speed, radius, fractions, active_pos, active_radii
    )
    body_clear = jnp.all(~active_mask[None, :] | clear_matrix, axis=-1)

    dirs = UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY[1:]
    dir_len = _length(intended_direction)
    dir_unit = intended_direction / jnp.where(
        dir_len > GEOMETRY_TOLERANCE, dir_len, 1.0
    )
    retreat_dots = dirs @ dir_unit
    retreat_admissible = action_mask.move_mask[1:] & (
        fractions >= MINIMUM_MOVEMENT_FRACTION
    )
    retreat_progress = retreat_admissible & (retreat_dots > GEOMETRY_TOLERANCE)
    # When retreating flush against a rotated wall or boundary, prefer any
    # admissible move that increases distance (dot > 0); if none does, allow a
    # neutral tangent slide (dot >= -0.05) toward the map's open center node
    # rather than walking back toward the threat or oscillating in a corner.
    retreat_tangent = retreat_admissible & (retreat_dots >= -0.05)
    escape_dir = planned.waypoint - origin
    escape_len = _length(escape_dir)
    escape_unit = escape_dir / jnp.where(
        escape_len > GEOMETRY_TOLERANCE, escape_len, 1.0
    )
    tangent_score = dirs @ escape_unit
    best_progress = (
        jnp.argmax(jnp.where(retreat_progress, retreat_dots, -jnp.inf)).astype(
            jnp.int32
        )
        + 1
    )
    best_tangent = (
        jnp.argmax(jnp.where(retreat_tangent, tangent_score, -jnp.inf)).astype(
            jnp.int32
        )
        + 1
    )
    retreat_move = jnp.where(
        jnp.any(retreat_progress),
        best_progress,
        jnp.where(jnp.any(retreat_tangent), best_tangent, 0),
    )
    retreat_move = jnp.where(
        (dir_len > GEOMETRY_TOLERANCE) & (speed > 0.0), retreat_move, 0
    ).astype(jnp.int32)

    approach_waypoint = jnp.where(
        dir_len > GEOMETRY_TOLERANCE, planned.waypoint, origin
    )
    approach_move = _select_waypoint_move(
        origin,
        approach_waypoint,
        action_mask.move_mask,
        fractions,
        speed,
        radius,
        obstacles,
        map_size,
        body_clear=body_clear,
        allow_sideways_body=custom_flag,
    )
    return jnp.where(approach_flag, approach_move, retreat_move).astype(jnp.int32)


def choose_fast_body_move(
    tables: FastNavigationTables,
    observation: Observation,
    action_mask: ActionMask,
    goal: Array,
    body_features: Array,
    body_mask: Array,
) -> Array:
    """Choose a legal compass movement toward ``goal`` while bypassing observed bodies.

    Parameters
    ----------
    tables : FastNavigationTables
        Map navigation tables from ``Policy.variables``.
    observation : Observation
        One actor's current observation (no batch or observer axis).
    action_mask : ActionMask
        Exact action mask for the same actor and decision.
    goal : Array
        Float32 ``(2,)`` world-space destination point (such as a prey's center).
    body_features : Array
        Float32 ``(10, 58)`` permitted observed unit feature rows (from
        ``compose_shared_obs_unit_features``).
    body_mask : Array
        Bool ``(10,)`` mask naming active living stationary blockers (excluding
        self and the pursued prey).

    Returns
    -------
    Array
        Scalar int32 movement action ID in ``0..8``.

    Notes
    -----
    Delegates to ``choose_fast_move`` with ``approach=True`` and custom body
    screening enabled so global obstacle routing and observed-body clearance
    share one implementation.
    """
    own = observation.self_features
    origin = jnp.asarray(
        [own[AGENT_FEATURE_X], own[AGENT_FEATURE_Y]],
        dtype=jnp.float32,
    )
    return choose_fast_move(
        tables,
        observation,
        action_mask,
        goal - origin,
        approach=True,
        body_features=body_features,
        body_mask=body_mask,
        use_custom_bodies=True,
    )
