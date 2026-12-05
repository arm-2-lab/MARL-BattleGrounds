"""The contact solver as one Mosaic GPU kernel that moves many games at once.

core/geometry.py's ``_project_geometry`` calls ``route``, which stages this kernel for
movement, Charge and the scripted bots' move probe on every NVIDIA GPU of compute
capability 8.0 (Ampere) or newer. Its results equal the plain solver's bit for bit on
the cards tested, the A40 (8.6) and the RTX 5090 (12.0); other cards are not tested.
Without such a card, geometry.py's plain JAX solver runs. Every call in a ``vmap``, at
any depth, is moved by one kernel launch. The solver is core/_lane_solver.py's, run
through this module's Mosaic operations: round-to-nearest add, subtract and multiply
instructions, each rounded on its own (never a fused multiply-add), and the square root
and division instructions XLA's solver uses. A block holds two games: 20 warps, five
warpgroups, 640 threads. A block stops its collision rounds after the first round that
changes none of its positions (``settle``), which gives the same bits as running them
all.

Mosaic GPU is imported on the kernel route's first use only, so this module imports on
machines without CUDA. Mosaic's MLIR builders ship no type stubs, so Pyright's reports
of unknown types are off for this file only. Nothing here draws randomness or changes
its inputs.
"""
# pyright: reportMissingTypeStubs=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownParameterType=false
# pyright: reportUnknownLambdaType=false

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable
from dataclasses import astuple
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from marl_battlegrounds.core._lane_solver import (
    BODIES,
    LANES,
    SLOTS,
    WARP,
    Lanes,
    Row,
    Settings,
    WarpOps,
    chain,
    project,
)
from marl_battlegrounds.core.types import (
    MAX_OBSTACLE_SLOTS,
    OBSTACLE_FEATURE_ACTIVE,
    OBSTACLE_FEATURE_HEIGHT,
    OBSTACLE_FEATURE_RADIUS,
    OBSTACLE_FEATURE_THETA,
    OBSTACLE_FEATURE_TYPE,
    OBSTACLE_FEATURE_WIDTH,
    OBSTACLE_FEATURE_X,
    OBSTACLE_FEATURE_Y,
    OBSTACLE_FEATURES,
    OBSTACLE_TYPE_PILLAR,
    OBSTACLE_TYPE_WALL,
)

GAMES_A_BLOCK = 2
WARPS_A_BLOCK = GAMES_A_BLOCK * BODIES
WARPGROUP = 128


@functools.cache
def _mosaic_ops() -> type:
    """Return the kernel's operations class, importing Mosaic GPU on first use.

    The class works on (128,) Mosaic ``FragmentedArray`` values, one element a thread
    and one warpgroup (four warps) at a time. Add, subtract and multiply are explicit
    round-to-nearest float32 instructions (``add.rn.f32`` and the others), which the
    GPU never fuses into a multiply-add, as XLA's solver program does not; Mosaic's
    own operators would be fused. This uses two private ``FragmentedArray`` methods
    (``_lift_fast_instr`` and ``_pointwise``), because Mosaic has no public switch for
    it; a JAX upgrade that changes them fails the card comparison (check_gpu.sh).
    Square root is ``sqrt.approx.f32`` and division Mosaic's ``/``, which match XLA's
    solver on the tested cards.
    """
    from jax.experimental.mosaic import gpu as mgpu
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import arith, memref, nvvm, scf, vector
    from jaxlib.mlir.dialects import gpu as gpu_dialect

    fragmented = mgpu.FragmentedArray

    def i32() -> ir.Type:
        """The MLIR i32 type, made inside the kernel's MLIR context."""
        return ir.IntegerType.get_signless(32)

    def word(value: int) -> ir.Value[ir.Type]:
        """An i32 constant."""
        return mgpu.c(value, i32())

    def lane_bits(mask: np.ndarray) -> int:
        """A 32-bit word whose bit l is mask[l]."""
        return sum(1 << int(lane) for lane in np.flatnonzero(mask))

    # Explicit round-to-nearest float32 steps (``add.rn.f32`` and the others).
    rounded = {
        name: fragmented._lift_fast_instr(f"{name}.rn.f32")  # pyright: ignore[reportPrivateUsage]
        for name in ("add", "sub", "mul")
    }

    class MosaicOps(WarpOps):
        """The solver's operations inside the kernel (see ``WarpOps``)."""

        def __init__(self, layout: Any, shared: ir.Value[ir.MemRefType]) -> None:  # noqa: ANN401 - Mosaic's layouts share no public type
            """Bind the layout and the shared partner table (int32, games by bodies)."""
            self.layout = layout
            self._shared = shared
            thread = arith.index_cast(
                i32(), gpu_dialect.thread_id(gpu_dialect.Dimension.x)
            )
            warp = arith.divui(thread, word(WARP))
            self._lane = arith.remui(thread, word(WARP))
            self._game = arith.divui(warp, word(BODIES))
            self._index = arith.remui(warp, word(BODIES))

        def add(self, a: Lanes, b: Lanes) -> Lanes:
            """``add.rn.f32``."""
            return a._pointwise(rounded["add"], b)

        def sub(self, a: Lanes, b: Lanes) -> Lanes:
            """``sub.rn.f32``."""
            return a._pointwise(rounded["sub"], b)

        def mul(self, a: Lanes, b: Lanes) -> Lanes:
            """``mul.rn.f32``."""
            return a._pointwise(rounded["mul"], b)

        def div(self, a: Lanes, b: Lanes) -> Lanes:
            """Mosaic's ``/``, which matches XLA's solver on the tested cards."""
            return a / b

        def minimum(self, a: Lanes, b: Lanes) -> Lanes:
            """Mosaic's minimum."""
            return a.min(b)

        def maximum(self, a: Lanes, b: Lanes) -> Lanes:
            """Mosaic's maximum."""
            return a.max(b)

        def abs(self, a: Lanes) -> Lanes:
            """Mosaic's absolute value."""
            return a.abs()

        def select(self, condition: Lanes, a: Lanes, b: Lanes) -> Lanes:
            """Mosaic's select."""
            return condition.select(a, b)

        def to_float(self, a: Lanes) -> Lanes:
            """A bool array as float32."""
            return a.astype(ir.F32Type.get())

        def const(self, value: float) -> Lanes:
            """A float32 constant in every lane."""
            return fragmented.splat(
                mgpu.c(float(value), ir.F32Type.get()), (WARPGROUP,), self.layout
            )

        def sqrt(self, a: Lanes) -> Lanes:
            """``sqrt.approx.f32``, XLA's square root in the solver."""
            return a.sqrt(approx=True)

        def reduce_min(self, values: list[Lanes]) -> Lanes:
            """The four corners' minimum, first entry first (XLA's order)."""
            return chain(values, self.minimum)

        def loop(
            self, count: int, step: Callable[[Lanes], Lanes], carry: Lanes
        ) -> Lanes:
            """Apply ``step`` ``count`` times (inline for 0 or 1, else ``scf.for``)."""
            if count == 0:
                return carry
            if count == 1:
                return step(carry)
            return mgpu.fori(mgpu.c(count, ir.IndexType.get()), carry)(
                lambda _, value: step(value)
            ).results

        def settle(
            self, count: int, step: Callable[[Lanes], Lanes], carry: Lanes
        ) -> Lanes:
            """Apply ``step`` at most ``count`` times, until a round changes nothing.

            ``Ops.settle`` for the kernel's block of two games. An ``scf.while`` loop
            carries the round number, whether the last round changed anything, and the
            values' registers. After each round every thread ORs together the XOR of
            each value's new and old bits, and one reducing barrier ORs that over the
            block, so every warp leaves after the same round and meets the same
            barriers inside ``step``, as ``partners`` requires.
            """
            if count <= 1:
                return self.loop(count, step, carry)
            index, bit = ir.IndexType.get(), ir.IntegerType.get_signless(1)
            registers, tree = jax.tree.flatten(carry)
            types = [index, bit, *(register.type for register in registers)]
            loop = scf.WhileOp(types, [mgpu.c(0, index), mgpu.c(1, bit), *registers])
            before = loop.before.blocks.append(*types)
            with ir.InsertionPoint(before):
                done, moving, *_ = before.arguments
                below = arith.cmpi(arith.CmpIPredicate.ult, done, mgpu.c(count, index))
                scf.condition(arith.andi(below, moving), list(before.arguments))
            after = loop.after.blocks.append(*types)
            with ir.InsertionPoint(after):
                done, _, *values = after.arguments
                old = jax.tree.unflatten(tree, values)
                new = step(old)
                changed = word(0)
                for a, b in zip(old, new, strict=True):
                    changed = arith.ori(
                        changed, arith.xori(self._word(a)[0], self._word(b)[0])
                    )
                # PTX's bar.red.or.pred on barrier 0, the one gpu.barrier uses. With no
                # thread count every thread of the block takes part, and the loop's
                # condition is the same in every thread, as the aligned form needs.
                # Sharing barrier 0 with step's bar.sync is legal: every thread meets
                # the barriers in one order, so a reduction never shares one active
                # barrier with a sync, and a completed barrier resets for reuse (PTX
                # ISA 9.5, "bar{.cta}, barrier{.cta}"). Inline PTX, because the CUDA
                # plugin rejects NVVM's barrier.reduction when it reads the kernel
                # back (jax 0.12.1).
                anywhere = mgpu.utils.inline_ptx(
                    "bar.red.or.pred $0, 0, $1;",
                    arith.cmpi(arith.CmpIPredicate.ne, changed, word(0)),
                    result_types=bit,
                    has_side_effects=True,
                    convergent=True,
                )
                scf.yield_(
                    [
                        arith.addi(done, mgpu.c(1, index)),
                        anywhere,
                        *jax.tree.leaves(new),
                    ]
                )
            return jax.tree.unflatten(tree, list(loop.results)[2:])

        def _array(self, scalar: ir.Value[ir.Type], is_signed: bool | None) -> Lanes:
            """A (128,) array in this layout holding the thread's scalar."""
            register = vector.broadcast(ir.VectorType.get((1,), scalar.type), scalar)
            return fragmented(
                _registers=np.array([register], dtype=object),
                _layout=self.layout,
                _is_signed=is_signed,
            )

        @staticmethod
        def _word(value: Lanes) -> tuple[ir.Value[ir.Type], bool]:
            """The thread's element as an i32 word, and whether it was a bool."""
            [register] = value.registers.flat
            element = vector.extract(
                register,
                dynamic_position=[],
                static_position=ir.DenseI64ArrayAttr.get([0]),
            )
            boolean = isinstance(element.type, ir.IntegerType)
            return (
                arith.extui(i32(), element)
                if boolean
                else arith.bitcast(i32(), element)
            ), boolean

        def _back(self, bits: ir.Value[ir.Type], value: Lanes, boolean: bool) -> Lanes:
            """A word made into an array of ``value``'s type again."""
            element = (
                arith.cmpi(arith.CmpIPredicate.ne, bits, word(0))
                if boolean
                else arith.bitcast(ir.F32Type.get(), bits)
            )
            return self._array(element, value.is_signed)

        def _source(self, table: np.ndarray) -> ir.Value[ir.Type]:
            """Each lane's source lane ``table[lane]`` as an i32."""
            table = np.asarray(table)
            for k in range(WARP):
                if np.array_equal(table, LANES ^ k):
                    return arith.xori(self._lane, word(k)) if k else self._lane
            for width in (1, 2, 4, 8, 16):
                if np.array_equal(table, LANES % width):
                    return arith.andi(self._lane, word(width - 1))
            source = word(0)
            for bit in range(5):
                plane = arith.andi(
                    arith.shrui(word(lane_bits((table >> bit) & 1)), self._lane),
                    word(1),
                )
                source = arith.ori(source, arith.shli(plane, word(bit)))
            return source

        def shuffle(self, value: Lanes, table: np.ndarray) -> Lanes:
            """Read lane ``table[lane]`` by one ``shfl.sync.idx``, bits unchanged."""
            bits, boolean = self._word(value)
            moved = nvvm.shfl_sync(
                mgpu.c(0xFFFFFFFF, i32()),
                bits,
                self._source(table),
                word(0x1F),
                nvvm.ShflKind.idx,
            )
            return self._back(moved, value, boolean)

        def lane_flag(self, mask: np.ndarray) -> Lanes:
            """A bool array: ``mask[lane]``."""
            bit = arith.andi(arith.shrui(word(lane_bits(mask)), self._lane), word(1))
            return self._array(arith.cmpi(arith.CmpIPredicate.ne, bit, word(0)), False)

        def partners(self, value: Lanes) -> list[Lanes]:
            """Lane s (0 to 8) gets slot s's partner's value; later lanes their own.

            Lane 0 of each warp writes its body's value to shared memory between two
            block-wide barriers, so every warp of the block must call this the same
            number of times (every warp runs the same code, so it does).
            """
            bits, boolean = self._word(value)
            index = ir.IndexType.get()
            game = arith.index_cast(index, self._game)
            gpu_dialect.barrier()  # every read of the previous exchange is done
            with mgpu.utils.when(
                arith.cmpi(arith.CmpIPredicate.eq, self._lane, word(0))
            ):
                memref.store(
                    bits, self._shared, [game, arith.index_cast(index, self._index)]
                )
            gpu_dialect.barrier()  # every body's value is written
            later = arith.extui(
                i32(), arith.cmpi(arith.CmpIPredicate.uge, self._lane, self._index)
            )
            slot = arith.cmpi(arith.CmpIPredicate.ult, self._lane, word(SLOTS))
            partner = arith.select(slot, arith.addi(self._lane, later), self._index)
            return [
                self._back(
                    memref.load(self._shared, [game, arith.index_cast(index, partner)]),
                    value,
                    boolean,
                )
            ]

        def slots(self, like: Lanes) -> list[Lanes]:
            """Lane s's flag: the body is slot s's pair's first (False after slot 8)."""
            del like
            slot = arith.cmpi(arith.CmpIPredicate.ult, self._lane, word(SLOTS))
            later = arith.cmpi(arith.CmpIPredicate.ule, self._index, self._lane)
            return [self._array(arith.andi(slot, later), False)]

    return MosaicOps


BODY_FIELDS = (
    "x",
    "y",
    "radius",
    "dx",
    "dy",
    "enabled",
    "always",
    "final",
    "width",
    "height",
)
ROW_FIELDS = (
    "cx",
    "cy",
    "cos",
    "sin",
    "hx",
    "hy",
    "radius",
    "wall",
    "pillar",
    "active",
)
FLAGS = ("wall", "pillar", "active")


@functools.cache
def _kernel(
    blocks: int, settings: Settings
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """Return the kernel for ``blocks`` blocks of two games, on laid-out inputs.

    The function takes ``body_values`` float32 (10, bodies), one row per BODY_FIELDS
    entry with bools as 0 or 1, and ``row_values`` float32 (10, bodies, 32), one row
    per ROW_FIELDS entry with obstacle row r in lane r; bodies run game by game
    (body = 10 x game + index) and number 20 x ``blocks``. It returns float32 (2,
    bodies): each body's final x and y.
    """
    from jax.experimental.mosaic import gpu as mgpu
    from jax.experimental.pallas import mosaic_gpu as plgpu
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import arith
    from jaxlib.mlir.dialects import gpu as gpu_dialect

    fragmented = mgpu.FragmentedArray
    ops_class = _mosaic_ops()
    width = blocks * WARPS_A_BLOCK * WARP

    def body(
        body_ref: Any,  # noqa: ANN401 - Pallas's kernel refs have no public type
        row_ref: Any,  # noqa: ANN401
        out_ref: Any,  # noqa: ANN401
        shared_ref: Any,  # noqa: ANN401
    ) -> None:
        """Run the solver for the block's two games: inputs in, final (x, y) out."""

        @plgpu.inline_mgpu(
            arg_types=(
                plgpu.RefType(write=False),
                plgpu.RefType(write=False),
                plgpu.RefType(read=False),
                plgpu.RefType(),
            )
        )
        def compute(
            ctx: mgpu.LaunchContext,
            body_mlir: ir.Value[ir.MemRefType],
            row_mlir: ir.Value[ir.MemRefType],
            out_mlir: ir.Value[ir.MemRefType],
            shared_mlir: ir.Value[ir.MemRefType],
        ) -> None:
            """Emit the solver's Mosaic code on the block's memory references."""
            del ctx
            index = ir.IndexType.get()
            group = arith.divui(
                gpu_dialect.thread_id(gpu_dialect.Dimension.x), mgpu.c(WARPGROUP, index)
            )
            block = arith.muli(
                gpu_dialect.block_id(gpu_dialect.Dimension.x),
                mgpu.c(WARPS_A_BLOCK * WARP, index),
            )
            mine = mgpu.ds(
                arith.addi(block, arith.muli(group, mgpu.c(WARPGROUP, index))),
                WARPGROUP,
            )
            value = {
                n: fragmented.load_strided(mgpu.memref_slice(body_mlir, (i, mine)))
                for i, n in enumerate(BODY_FIELDS)
            }
            ops = ops_class(value["x"].layout, shared_mlir)
            zero = ops.const(0)
            fields = {
                n: fragmented.load_strided(mgpu.memref_slice(row_mlir, (i, mine)))
                for i, n in enumerate(ROW_FIELDS)
            }
            row = Row(
                **{n: (v != zero if n in FLAGS else v) for n, v in fields.items()}
            )
            x, y = project(
                ops,
                value["x"],
                value["y"],
                value["radius"],
                value["dx"],
                value["dy"],
                value["enabled"] != zero,
                value["always"] != zero,
                value["final"] != zero,
                value["width"],
                value["height"],
                [row],
                settings,
            )
            x.store_untiled(mgpu.memref_slice(out_mlir, (0, mine)), optimized=False)
            y.store_untiled(mgpu.memref_slice(out_mlir, (1, mine)), optimized=False)

        # inline_mgpu passes the launch context itself.
        compute(body_ref, row_ref, out_ref, shared_ref)  # pyright: ignore[reportCallIssue]

    kernel = plgpu.kernel(
        body,
        out_type=jax.ShapeDtypeStruct((2, width), jnp.float32),
        grid=(blocks,),
        grid_names=("blocks",),
        num_threads=WARPS_A_BLOCK * WARP // WARPGROUP,
        thread_name="warpgroup",
        scratch_types=(plgpu.SMEM((GAMES_A_BLOCK, BODIES), jnp.int32),),
    )

    def run(body_values: jax.Array, row_values: jax.Array) -> jax.Array:
        """Copy each game's values to a warp's lanes, launch, keep lane 0's result."""
        lanes = jnp.broadcast_to(body_values[..., None], (*body_values.shape, WARP))
        out = kernel(
            lanes.reshape(len(BODY_FIELDS), width),
            row_values.reshape(len(ROW_FIELDS), width),
        )
        return out.reshape(2, -1, WARP)[:, :, 0]

    return run


def _prepare(
    positions: jax.Array,
    radii: jax.Array,
    deltas: jax.Array,
    active: jax.Array,
    alive: jax.Array,
    width: jax.Array,
    height: jax.Array,
    obstacles: jax.Array,
    always: jax.Array,
    final: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Lay a call's games out as ``(body_values, row_values)``, by plain XLA.

    Arrays carry a leading games axis G: positions and deltas float32 (G, 10, 2); radii
    float32 (G, 10); active, alive, always and final bool (G, 10); width and height
    float32 (G,); obstacles float32 (G, 32, 8), EnvConfig's obstacle table. Cosine and
    sine are computed here, as ``_wall_frame`` computes them. A row is active when
    ``_static_positions_are_valid`` and the corrections count it: active == 1 and a wall
    or pillar.
    """
    flag = lambda value: value.astype(jnp.float32)  # noqa: E731
    kind = obstacles[..., OBSTACLE_FEATURE_TYPE]
    wall, pillar = kind == OBSTACLE_TYPE_WALL, kind == OBSTACLE_TYPE_PILLAR
    body = [
        positions[..., 0],
        positions[..., 1],
        radii,
        deltas[..., 0],
        deltas[..., 1],
        flag(active & alive),
        flag(always),
        flag(final),
        jnp.repeat(width[:, None], BODIES, 1),
        jnp.repeat(height[:, None], BODIES, 1),
    ]
    rows = jnp.stack(
        [
            obstacles[..., OBSTACLE_FEATURE_X],
            obstacles[..., OBSTACLE_FEATURE_Y],
            jnp.cos(obstacles[..., OBSTACLE_FEATURE_THETA]),
            jnp.sin(obstacles[..., OBSTACLE_FEATURE_THETA]),
            obstacles[..., OBSTACLE_FEATURE_WIDTH] * 0.5,
            obstacles[..., OBSTACLE_FEATURE_HEIGHT] * 0.5,
            obstacles[..., OBSTACLE_FEATURE_RADIUS],
            flag(wall),
            flag(pillar),
            flag((obstacles[..., OBSTACLE_FEATURE_ACTIVE] == 1) & (wall | pillar)),
        ]
    )
    games = positions.shape[0]
    return (
        jnp.stack([v.reshape(-1) for v in body]),
        jnp.repeat(rows[:, :, None], BODIES, axis=2).reshape(
            len(ROW_FIELDS), games * BODIES, WARP
        ),
    )


@functools.cache
def games_solver(settings: Settings) -> Callable[..., jax.Array]:
    """Return the kernel over a games axis: inputs (G, ...) in, (G, 10, 2) out.

    The arguments are ``_prepare``'s. The games are padded to a multiple of two with
    copies of game 0, whose results are dropped; zero games return an empty (0, 10, 2)
    array without a launch. One kernel launch moves every game. Runs only where
    ``route`` allows it (``kernel_cards``); Mosaic GPU is imported on the first call.
    """

    def solve(*arrays: jax.Array) -> jax.Array:
        """Pad to whole blocks, lay out, launch once, and drop the padding."""
        games = arrays[0].shape[0]
        if games == 0:
            return jnp.zeros((0, BODIES, 2), jnp.float32)
        extra = -games % GAMES_A_BLOCK
        if extra:
            arrays = tuple(
                jnp.concatenate([a, jnp.repeat(a[:1], extra, axis=0)]) for a in arrays
            )
        body_values, row_values = _prepare(*arrays)
        x, y = _kernel((games + extra) // GAMES_A_BLOCK, settings)(
            body_values, row_values
        )
        return jnp.stack([x, y], axis=-1).reshape(games + extra, BODIES, 2)[:games]

    return solve


def fold_games(solve: Callable[..., jax.Array]) -> Callable[..., jax.Array]:
    """Return ``solve`` as a ``custom_vmap`` function that folds ``vmap`` into games.

    ``solve`` takes arrays with a leading games axis and returns (G, ...) results. Under
    ``jax.vmap`` the rule broadcasts each unbatched argument to the batch size, merges
    the batch axis into the games axis, calls the folded function again and splits the
    result, so nested ``vmap``s of any depth reach ``solve`` once with every game. The
    result is batched. JAX's custom_vmap supports no reverse-mode differentiation;
    geometry.py adds it with ``jax.custom_jvp``.
    """

    @jax.custom_batching.custom_vmap
    def folded(*arrays: jax.Array) -> jax.Array:
        """``solve`` on arrays with a games axis."""
        return solve(*arrays)

    @folded.def_vmap
    def rule(  # pyright: ignore[reportUnusedFunction]
        axis_size: int, in_batched: list[bool], *arrays: jax.Array
    ) -> tuple[jax.Array, bool]:
        """Fold the vmapped axis into the games axis, call ``folded``, split it back."""
        merged = [
            (a if batched else jnp.broadcast_to(a, (axis_size, *a.shape))).reshape(
                -1, *a.shape[1 + batched :]
            )
            for a, batched in zip(arrays, in_batched, strict=True)
        ]
        out = folded(*merged)
        # The count is read, not inferred: a reshape's -1 fails for zero batches.
        first, batched = arrays[0], in_batched[0]
        games = first.shape[1] if batched else first.shape[0]
        return out.reshape(axis_size, games, *out.shape[1:]), True

    return folded


# The major number of the oldest compute capability that takes the kernel: 8.0, Ampere
# (the A100), the oldest generation JAX's Mosaic GPU changelog names (JAX 0.11.0 and
# 0.11.1). Every newer card takes it too, tested or not, with any CUDA compilers JAX
# accepts. Its results equal the plain solver's bit for bit on the A40 (8.6) and the
# RTX 5090 (12.0) by tests/core/test_gpu_solver_kernel.py, which
# scripts/dev/check_gpu.sh runs on any card. This value and the settings below are Core
# source, so changing one moves the training and tournament identities, which then need
# their equivalence entries.
MIN_COMPUTE_CAPABILITY = 8
# Movement and Charge as core/env.py calls them, and the scripted bots' move probe
# (policies/reactive_common.py: no body passes, 4 rounds), each tested bit for bit on
# the cards above.
PROVEN_SETTINGS = frozenset(
    {Settings(1, 28, 4, False), Settings(1, 28, 1, True), Settings(0, 4, 4, False)}
)
_SHAPES = (
    *((BODIES, 2), (BODIES,), (BODIES, 2), (BODIES,), (BODIES,), (), ()),
    *((MAX_OBSTACLE_SLOTS, OBSTACLE_FEATURES), (BODIES,), (BODIES,)),
)
_KINDS = (jnp.float32,) * 3 + (jnp.bool_,) * 2 + (jnp.float32,) * 3 + (jnp.bool_,) * 2


@functools.cache
def kernel_cards() -> bool:
    """Whether this process may stage the kernel: every CUDA device takes it.

    True when JAX has a CUDA backend, Mosaic GPU's bindings load (either CUDA plugin
    ships them) and every CUDA device's ``compute_capability`` has a major number of at
    least ``MIN_COMPUTE_CAPABILITY`` (8.0, Ampere, or newer). Read once a process. On a
    machine without CUDA this imports nothing from Mosaic.
    """
    try:
        cards = jax.devices("cuda")
        # Raises ModuleNotFoundError without Mosaic GPU's bindings.
        importlib.import_module("jax._src.lib.mosaic_gpu")
    except (RuntimeError, ModuleNotFoundError):
        return False
    return all(
        int(card.compute_capability.split(".")[0]) >= MIN_COMPUTE_CAPABILITY
        for card in cards
    )


def route(
    solver: Callable[..., jax.Array],
    settings: Settings,
    *arrays: Any,  # noqa: ANN401 - the inputs' own types, as geometry.py takes them
) -> jax.Array:
    """Return ``solver(*arrays, *settings)``, by the kernel where cards take it.

    Parameters
    ----------
    solver : callable
        geometry.py's plain solver, called as ``solver(*arrays, body_passes, rounds,
        substeps, endpoint)``. Must be a module-level function: kernel routes are cached
        by it.
    settings : Settings
        The call's static loop controls.
    *arrays
        One game's ten inputs in ``_project_geometry``'s order: positions (10, 2),
        radii (10,), deltas (10, 2), active and alive masks (10,), map width and height
        (Python floats or scalar arrays), obstacles (32, 8) and the two contact masks
        (10,).

    Returns
    -------
    jax.Array
        Float32 (10, 2) final positions. Inputs are not changed.

    Notes
    -----
    The kernel is staged only when the settings are in ``PROVEN_SETTINGS``, the inputs
    have the shapes above with float32 numbers and bool masks, no concrete input sits
    off the CUDA devices and ``kernel_cards()`` holds. Then
    ``jax.lax.platform_dependent`` picks the kernel when the call is lowered for CUDA
    and ``solver`` for any other platform, so work placed on the processor of a GPU
    machine runs ``solver`` and never lowers the kernel. In every other case ``solver``
    runs directly, as it always has. Both routes support ``jax.jvp``, ``jax.grad`` and
    higher derivatives; the kernel route takes its tangents from ``solver``. An export
    whose games axis is symbolic runs ``solver``; an export with a fixed games count
    made where ``kernel_cards()`` holds carries the kernel to whatever CUDA card runs
    it.
    """
    plain = functools.partial(solver, *arrays, *astuple(settings))
    fits = all(
        jnp.shape(a) == shape and jnp.result_type(a) == kind
        for a, shape, kind in zip(arrays, _SHAPES, _KINDS, strict=True)
    )
    # An eager call runs where its committed arrays are; Mosaic lowers only for CUDA.
    placed = {
        device.platform
        for a in arrays
        if isinstance(a, jax.Array) and not isinstance(a, Tracer)
        for device in a.devices()
    }
    if (
        settings not in PROVEN_SETTINGS
        or not fits
        or placed - {"cuda"}
        or not kernel_cards()
    ):
        return plain()
    kernel = _kernel_route(solver, settings)
    # The map size may be a Python float; the kernel's games axis needs arrays.
    values = (
        *arrays[:5],
        *(jnp.asarray(v, jnp.float32) for v in arrays[5:7]),
        *arrays[7:],
    )
    return jax.lax.platform_dependent(cuda=lambda: kernel(*values), default=plain)


@functools.cache
def _kernel_route(
    solver: Callable[..., jax.Array], settings: Settings
) -> Callable[..., jax.Array]:
    """Return one game's kernel call for these settings, as ``route`` stages it.

    The call takes ``route``'s ten inputs as arrays and returns (10, 2) positions. It
    runs the folded games solver with a games axis of one, so any ``vmap`` around it
    reaches one launch; a symbolic games count (``jax.export``) runs ``solver`` over the
    games instead, because the kernel's grid needs a whole number. Its
    ``jax.custom_jvp`` rule gives the kernel's positions and ``solver``'s tangents,
    because ``custom_vmap`` supports no reverse mode; the rule calls the wrapped
    function itself, so higher derivatives work too.
    """
    solve_games = games_solver(settings)

    def plain(*arrays: jax.Array) -> jax.Array:
        """``solver`` with these settings."""
        return solver(*arrays, *astuple(settings))

    def games(*arrays: jax.Array) -> jax.Array:
        """The kernel over a games axis, or ``solver`` when the count is symbolic."""
        # A symbolic dimension (jax.export) is not an int.
        if isinstance(arrays[0].shape[0], int):  # pyright: ignore[reportUnnecessaryIsInstance]
            return solve_games(*arrays)
        return jax.vmap(plain)(*arrays)

    folded = fold_games(games)

    @jax.custom_jvp
    def kernel(*arrays: jax.Array) -> jax.Array:
        """One game's final positions by the kernel."""
        return folded(*(a[None] for a in arrays))[0]

    @kernel.defjvp
    def tangents(  # pyright: ignore[reportUnusedFunction]
        primals: tuple[jax.Array, ...], tangents: tuple[jax.Array, ...]
    ) -> tuple[jax.Array, jax.Array]:
        """The kernel's positions with ``solver``'s tangents at the same inputs."""
        return kernel(*primals), jax.jvp(plain, primals, tangents)[1]

    return kernel
