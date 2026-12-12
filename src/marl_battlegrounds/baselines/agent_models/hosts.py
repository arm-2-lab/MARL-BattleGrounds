"""Join a model of the other agents (POAM or MIX) to a PPO-family host.

Acting. A host's actor variables hold its own weights under ``"params"``, as
always, and the model's encoder under ``"agent_model"``.
``make_model_ppo_system`` wraps them as a ``System`` whose memory is
``ModelMemory``: the host's own memory beside the encoder's. Every step, the
encoder reads the same permitted, encoded input as the host's network, and its
output joins that network after its memory. The output an actor read is kept in
the rollout (``PPOLearningOutputs.model_output``), so the PPO update hands the
actor and the critic exactly that output, with no gradient: no PPO loss reaches
an agent-model encoder. A gated method's (MIX's) update mixes those stored
embeddings with the live gate, which its policy and value losses train.

Training. ``update_model`` trains the encoder and decoder on the model's own
loss, on whole game sequences from the rollout, with the single shared
``build_agent_model_optimizer`` optimizer. Its targets are the other agents'
observations and actions, which no actor reads.

A model follows its host's parameter sharing: one model for a shared host, and
one per actor group (class or slot) for a grouped host when a method supports
grouping.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax import Array

from marl_battlegrounds.baselines.actions import (
    action_log_prob,
    categorical_action_mask,
    decode_actions,
    encode_actions,
    greedy_actions,
    mirror_action_indices,
    sample_actions,
)
from marl_battlegrounds.baselines.agent_models.config import (
    AGENT_MODELS,
    AgentModelConfig,
    HyperMARLConfig,
    MIXConfig,
    POAMConfig,
    team_name,
)
from marl_battlegrounds.baselines.agent_models.gate import MixGate, gate_layer
from marl_battlegrounds.baselines.agent_models.interface import (
    MARL_BGS_SIZES,
    AgentModel,
    GameSizes,
    JoinedSizes,
    ModelParams,
    ModelRows,
    PrepareInputs,
    Tree,
    build_agent_model_optimizer,
)
from marl_battlegrounds.baselines.agent_models.mix import MIX
from marl_battlegrounds.baselines.agent_models.poam import POAMAgentModel
from marl_battlegrounds.baselines.config import (
    _PARAMETER_SHARING,  # pyright: ignore[reportPrivateUsage]
    TARMAC_MESSAGES,
    PPOConfig,
    is_recurrent_method,
    validate_ppo_method,
)
from marl_battlegrounds.baselines.inputs import (
    ACTOR_FEATURE_SIZE,
    SPAWN_FRAMES,
    encode_actor_inputs,
    encode_observation_target,
    spawn_frame_flag,
    team_obstacle_partners,
)
from marl_battlegrounds.baselines.ppo import (
    FeedForwardActor,
    PPOLearningOutputs,
    RecurrentActor,
    TarMACActor,
    _actor_groups,  # pyright: ignore[reportPrivateUsage]
    _initial_actor_memory,  # pyright: ignore[reportPrivateUsage]
    _model_blocks,  # pyright: ignore[reportPrivateUsage]
    _tarmac_rounds,  # pyright: ignore[reportPrivateUsage]
    tarmac_sender_mask,
)
from marl_battlegrounds.core.types import (
    AGENT_FEATURE_ACTIVE,
    AGENT_FEATURE_ALIVE,
    CONTEXT_FEATURE_MAP_WIDTH,
    MAX_AGENT_SLOTS,
    MAX_AGENTS_PER_TEAM,
    ActionMask,
    Observation,
)
from marl_battlegrounds.evaluation.policy_execution import (
    System,
    SystemInput,
    SystemOutput,
    _declare_lane_independent,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.input import (
    ActorInput,
    Observations,
    build_team_actor_input,
    mirror_actor_input,
    mirror_observation,
    mirror_team_view,
    obstacle_mirror_partners,
)

if TYPE_CHECKING:
    from marl_battlegrounds.training.collection import (
        TrainingRollout,
        TrainingTransition,
    )

MODEL_KEY = "agent_model"
"""The actor variables' entry for the encoder, and the joining weight's name."""

_NOISE_TAG = 0x4F4D47
"""Folds a game's key for the numbers a sampled method draws."""

_CAPABILITY_MODES = ("fixed", "learned_embeddings")


def _gated(host: Tree, output: Array, method_torso: str) -> Array:
    """Return the actor's own MixGate output on its model output, float32 (...,5,Z).

    Parameters
    ----------
    host : Tree
        Actor's own variables containing ``params[method_torso]["mix_gate"]``.
    output : Array
        Float32 ``(..., 5, 4Z)`` stacked embeddings from the four MIX encoders.
    method_torso : str
        Name of the host torso layer holding ``mix_gate``.

    Returns
    -------
    Array
        Float32 ``(..., 5, Z)`` gated embedding.
    """
    weights = host["params"][method_torso]["mix_gate"]
    return cast(Array, MixGate().apply({"params": weights}, output))


def _lane_noise(keys: Array, sizes: JoinedSizes) -> Callable[[], Array]:
    """Make standard normal noise draws for a sampled agent model when acting.

    Parameters
    ----------
    keys : Array
        Per-game typed PRNG keys of shape ``(B,)``.
    sizes : JoinedSizes
        Joined actor/critic vector widths.

    Returns
    -------
    Callable[[], Array]
        Zero-argument factory producing float32 ``(1, B, 5, Z)`` noise only if
        called.
    """

    def draw() -> Array:
        """Draw each game's numbers, ``(1, B, 5, Z)``, from its own key."""

        def one(key: Array) -> Array:
            """One game's draw for its five agents."""
            return jax.random.normal(
                jax.random.fold_in(key, _NOISE_TAG),
                (MAX_AGENTS_PER_TEAM, sizes.actor_size),
            )

        return jax.vmap(one)(keys)[None]

    return draw


def _drawn(model: AgentModel, output: Array, noise: Callable[[], Array]) -> Array:
    """Return what joins the host: the encoder output, or a draw from it."""
    return model.read_out(output, noise()) if model.sampled else output


def make_agent_model(
    config: AgentModelConfig, sizes: GameSizes = MARL_BGS_SIZES
) -> AgentModel:
    """Build a frozen ``AgentModel`` instance from its validated config.

    Parameters
    ----------
    config : AgentModelConfig
        Settings for POAM (``POAMConfig``) or MIX (``MIXConfig``).
    sizes : GameSizes, default=MARL_BGS_SIZES
        Modeled game dimensions (slots, action count, observation width, and
        Team A size). Defaults to MARL-BGs' Team Deathmatch dimensions.

    Returns
    -------
    AgentModel
        A frozen object that compares and hashes equal for equal settings,
        suitable as a static argument of a JIT-compiled function.

    Raises
    ------
    TypeError
        ``config`` is not a supported ``AgentModelConfig``.
    """
    match config:
        case POAMConfig():
            return POAMAgentModel(config, sizes=sizes)
        case MIXConfig():
            return MIX(config, sizes=sizes)
        case _:
            raise TypeError(f"Unsupported agent_model config: {type(config).__name__}")


def _acting_settings(config: AgentModelConfig) -> tuple[float, ...]:
    """Encode acting-relevant model settings as numbers for System identity."""
    place = list(AGENT_MODELS.values()).index(type(config))
    return (float(place), *(float(getattr(config, name)) for name in config.acting))


def _acting_model(settings: tuple[float, ...]) -> AgentModel:
    """Rebuild the acting ``AgentModel`` from ``_acting_settings`` numbers."""
    place, *sizes = (int(value) for value in settings)
    kind = list(AGENT_MODELS.values())[place]
    config = cast(Any, kind)(**dict(zip(kind.acting, sizes, strict=True)))
    return make_agent_model(config)


def _hypermarl_acting_settings(
    config: HyperMARLConfig | None,
) -> tuple[Any, ...]:
    """Encode an enabled ``HyperMARLConfig`` as a purely numeric tuple, or ``()``."""
    if config is None or not config.enabled:
        return ()
    return (
        tuple(int(w) for w in config.hypernet_hidden_dims),
        float(config.init_scale),
        int(bool(config.use_bias)),
        tuple((int(s), int(e)) for s, e in config.strip_slices),
        _CAPABILITY_MODES.index(config.capability_mode),
        int(config.embedding_dim),
    )


def _acting_hypermarl(settings: tuple[Any, ...]) -> HyperMARLConfig | None:
    """Reconstruct ``HyperMARLConfig`` from ``_hypermarl_acting_settings``, or None."""
    if not settings:
        return None
    hidden_dims, init_scale, use_bias, strip_slices, cap_mode_idx, emb_dim = settings
    return HyperMARLConfig(
        enabled=True,
        hypernet_hidden_dims=tuple(int(w) for w in hidden_dims),
        init_scale=float(init_scale),
        use_bias=bool(use_bias),
        strip_slices=tuple((int(s), int(e)) for s, e in strip_slices),
        capability_mode=cast(Any, _CAPABILITY_MODES[int(cap_mode_idx)]),
        embedding_dim=int(emb_dim),
    )


class ModelMemory(NamedTuple):
    """One team's memory with a model: the host's own memory and the encoder's.

    Attributes
    ----------
    host : Tree
        Host actor's recurrent carry (or ``()`` for feedforward hosts).
    model : Tree
        Agent-model encoder carry.
    """

    host: Tree
    model: Tree


def split_variables(variables: Tree) -> tuple[Tree, Tree]:
    """Split actor variables into the host's own tree and the model's encoder weights.

    Parameters
    ----------
    variables : Tree
        Combined actor variable mapping holding ``MODEL_KEY``.

    Returns
    -------
    tuple[Tree, Tree]
        ``(host_variables, encoder_variables)``.
    """
    host = {name: value for name, value in variables.items() if name != MODEL_KEY}
    return host, variables[MODEL_KEY]


def join_variables(host: Tree, encoder: Tree) -> Tree:
    """Combine a host's own variables and an encoder's weights into one actor tree.

    Parameters
    ----------
    host : Tree
        Host actor variable mapping.
    encoder : Tree
        Agent-model encoder weights stored under ``MODEL_KEY``.

    Returns
    -------
    Tree
        Combined variable mapping.
    """
    return {**host, MODEL_KEY: encoder}


def _take_slots(value: Array, slots: Array, axis: int) -> Array:
    """Gather ``slots`` (int32 with ``axis + 1`` axes) along ``axis`` of ``value``."""
    index = slots.reshape(*slots.shape, *(1,) * (value.ndim - slots.ndim))
    return jnp.take_along_axis(value, index, axis=axis)


def encode(
    model: AgentModel,
    encoder: Tree,
    memory: Tree,
    features: Array,
    resets: Array,
    valid: Array,
    groups: Array | None,
) -> tuple[Tree, Array]:
    """Run a model's encoder for five agents a game, one encoder per actor group.

    Parameters
    ----------
    model : AgentModel
        The method's frozen object.
    encoder : Tree
        Encoder weights, with a leading axis of five for a grouped host.
    memory : Tree
        Encoder memory before the sequence, leaves ``(E, 5, ...)``.
    features, resets, valid : Array
        Float32 ``(T, E, 5, F)`` own inputs, and bool ``(T, E, 5)`` episode
        starts and real steps.
    groups : Array or None
        Int32 ``(T, E, 5)`` group IDs of a grouped host, or None for a shared
        host.

    Returns
    -------
    tuple[Tree, Array]
        Final encoder memory and float32 ``(T, E, 5, K)`` outputs.
    """
    if groups is None:
        return model.encode(encoder, memory, features, resets, valid)
    slots = jnp.argsort(groups, axis=-1)
    places = jnp.argsort(slots, axis=-1)

    def into_groups(value: Array) -> Array:
        """Reorder a per-agent array into group order."""
        return _take_slots(value, slots, 2)

    def first(leaf: Array) -> Array:
        """Reorder one initial memory leaf into group order."""
        return _take_slots(leaf, slots[0], 1)

    def last(leaf: Array) -> Array:
        """Reorder one final memory leaf back into physical slot order."""
        return _take_slots(leaf, places[-1], 1)

    memory, outputs = jax.vmap(model.encode, in_axes=(0, 1, 2, 2, 2), out_axes=(1, 2))(
        encoder,
        jax.tree.map(first, memory),
        into_groups(features),
        into_groups(resets),
        into_groups(valid),
    )
    return jax.tree.map(last, memory), _take_slots(outputs, places, 2)


def _actor_view(
    inputs: SystemInput, spawn_frame_index: int, sharing_index: int
) -> tuple[Array, ActionMask, Array | None, Array | None, Array]:
    """Return features ``(B, 5, F)``, masks, groups, mirror flag, and class IDs."""
    actors, mask = inputs.actors, inputs.action_mask
    class_ids = _actor_groups(actors, "class")
    sharing = _PARAMETER_SHARING[sharing_index]
    groups = None if sharing == "all" else _actor_groups(actors, sharing)
    flag: Array | None = None
    spawn_frame = SPAWN_FRAMES[spawn_frame_index]
    if spawn_frame != "world":
        flag = spawn_frame_flag(actors, spawn_frame)
        actors, mask = mirror_team_view(
            actors, mask, flag, obstacle_partners=team_obstacle_partners(actors)
        )
    return encode_actor_inputs(actors), mask, groups, flag, class_ids


@functools.cache
def _model_apply(
    recurrent: bool,
    tarmac: bool,
    scale: float,
    frame_index: int,
    sharing_index: int,
    messages_index: int,
    greedy: bool,
    hypermarl_settings: tuple[Any, ...],
    settings: tuple[float, ...],
) -> Callable[[Tree, ModelMemory, SystemInput, Array], SystemOutput]:
    """Cache a PPO System hook with an agent model for one set of acting settings.

    Every setting is a numeric keyword default of the hook, because a System's
    recorded identity digests those defaults. The hook captures no weights or
    live inputs.
    """

    def apply(
        variables: Tree,
        memory: ModelMemory,
        inputs: SystemInput,
        keys: Array,
        *,
        recurrent_actor: bool = recurrent,
        tarmac_actor: bool = tarmac,
        input_scale: float = scale,
        spawn_frame_index: int = frame_index,
        parameter_sharing_index: int = sharing_index,
        tarmac_messages_index: int = messages_index,
        greedy_eval: bool = greedy,
        hypermarl_config: tuple[Any, ...] = hypermarl_settings,
        model_settings: tuple[float, ...] = settings,
    ) -> SystemOutput:
        """Run the encoder, then the host actor with its output, and select actions."""
        host, encoder = split_variables(variables)
        model = _acting_model(model_settings)
        hypermarl = _acting_hypermarl(hypermarl_config)
        features, mask, groups, flag, class_ids = _actor_view(
            inputs, spawn_frame_index, parameter_sharing_index
        )
        shape = inputs.active_mask.shape
        valid = jnp.broadcast_to(inputs.valid[:, None], shape)
        starts = jnp.broadcast_to(inputs.episode_start[:, None], shape)
        model_memory, output = encode(
            model,
            encoder,
            memory.model,
            features[None] * input_scale,
            starts[None],
            valid[None],
            None if groups is None else groups[None],
        )
        output = _drawn(model, output, _lane_noise(keys, model.joined_sizes))
        senders = tarmac_sender_mask(inputs) if tarmac_actor else None
        host_memory, logits = _actor_outputs(
            host,
            memory.host,
            features,
            starts,
            valid,
            output,
            groups=groups,
            senders=senders,
            recurrent=recurrent_actor,
            input_scale=input_scale,
            messages_index=tarmac_messages_index,
            gated=model.joined_sizes.gated,
            hypermarl=hypermarl,
            class_ids=class_ids if hypermarl is not None else None,
        )
        masks = categorical_action_mask(mask)
        if greedy_eval:
            indices = greedy_actions(logits, masks)
        else:
            actor_keys = jax.vmap(
                functools.partial(jax.random.split, num=MAX_AGENTS_PER_TEAM)
            )(keys)
            indices = sample_actions(logits, masks, actor_keys)
        log_prob = action_log_prob(logits, masks, indices)
        if flag is not None:
            indices = mirror_action_indices(indices, flag)
        gated = (
            None
            if not model.joined_sizes.gated
            else _gated(host, output, gate_layer(recurrent_actor))[0]
        )
        return SystemOutput(
            decode_actions(indices),
            ModelMemory(host_memory, model_memory),
            learning_outputs=PPOLearningOutputs(
                indices, log_prob, senders, output[0], gated
            ),
        )

    return apply


def _actor_outputs(
    host: Tree,
    memory: Tree,
    features: Array,
    starts: Array,
    valid: Array,
    output: Array,
    *,
    groups: Array | None,
    senders: Array | None,
    recurrent: bool,
    input_scale: float,
    messages_index: int,
    gated: bool = False,
    hypermarl: HyperMARLConfig | None = None,
    class_ids: Array | None = None,
) -> tuple[Tree, Array]:
    """Run one host actor step with joined model output; return memory and logits."""
    if not recurrent:
        logits = FeedForwardActor(input_scale=input_scale).apply(
            host,
            features,
            actor_group=groups,
            joined=_model_blocks(output[0], gated),
        )
        return memory, cast(Array, logits)
    joined = _model_blocks(output, gated)
    if senders is not None:
        memory, logits = cast(
            tuple[Array, Array],
            TarMACActor(
                input_scale=input_scale,
                messages=TARMAC_MESSAGES[messages_index],
                rounds=_tarmac_rounds(host),
            ).apply(
                host,
                memory,
                features[None],
                starts[None],
                valid[None],
                senders[None],
                joined=joined,
            ),
        )
        return memory, logits[0]
    memory, logits = cast(
        tuple[Array, Array],
        RecurrentActor(input_scale=input_scale, hypermarl=hypermarl).apply(
            host,
            memory,
            features[None],
            starts[None],
            valid[None],
            actor_group=None if groups is None else groups[None],
            joined=joined,
            class_ids=None if class_ids is None else class_ids[None],
        ),
    )
    return memory, logits[0]


@functools.cache
def _model_memory_init(
    recurrent: bool, settings: tuple[float, ...]
) -> Callable[[Tree, SystemInput, Array], ModelMemory]:
    """Cache the zero-memory hook for one host kind and one set of model settings."""

    def init(variables: Tree, inputs: SystemInput, keys: Array) -> ModelMemory:
        """Return zero host and encoder memories for every game and agent."""
        host = _initial_actor_memory(variables, inputs, keys) if recurrent else ()
        model = _acting_model(settings)
        return ModelMemory(host, model.initial_memory(inputs.active_mask.shape))

    return init


def make_model_ppo_system(
    actor_variables: Tree,
    *,
    config: PPOConfig,
    agent_model: AgentModelConfig,
    method: str = "mappo",
    name: str | None = None,
    checkpoint: str | None = None,
    greedy: bool = False,
) -> System:
    """Wrap a PPO actor and its agent model's encoder as an evaluation ``System``.

    Parameters
    ----------
    actor_variables : Tree
        Host actor variables with encoder weights stored under ``MODEL_KEY``
        (see ``join_variables``). No critic, decoder, or optimizer is used.
    config : PPOConfig
        Run's PPO settings (input scale, spawn frame, parameter sharing,
        TarMAC messages, optional HyperMARL settings).
    agent_model : AgentModelConfig
        Validated POAM or MIX settings.
    method : str, default="mappo"
        PPO-family method name.
    name : str or None, default=None
        Display name; None uses ``team_name(method, config.messages, agent_model)``.
    checkpoint : str or None, default=None
        Optional checkpoint identity label.
    greedy : bool, default=False
        When True, play the joint argmax over masked logits instead of sampling.

    Returns
    -------
    System
        Actor-only descriptor with ``ModelMemory``, declared lane-independent.

    Raises
    ------
    ValueError
        ``method`` is unknown.
    """
    method = validate_ppo_method(method)
    recurrent = is_recurrent_method(method)
    settings = _acting_settings(agent_model)
    hypermarl_settings = _hypermarl_acting_settings(config.hypermarl)
    label = team_name(method, config.messages, agent_model)
    apply = _model_apply(
        recurrent,
        method == "tarmac",
        float(config.input_scale),
        SPAWN_FRAMES.index(config.spawn_frame),
        _PARAMETER_SHARING.index(config.parameter_sharing),
        TARMAC_MESSAGES.index(config.messages),
        bool(greedy),
        hypermarl_settings,
        settings,
    )
    return System(
        label if name is None else name,
        _declare_lane_independent(apply),
        variables=actor_variables,
        init=_model_memory_init(recurrent, settings),
        checkpoint=checkpoint,
    )


def is_model_ppo_system(system: System) -> bool:
    """Return whether ``system`` uses the exact ``make_model_ppo_system`` hooks.

    Parameters
    ----------
    system : System
        System descriptor to inspect without running any numerical code.

    Returns
    -------
    bool
        True when ``system.apply`` and ``system.init`` are exact cached hooks
        from ``_model_apply`` and ``_model_memory_init``.
    """
    defaults = cast(dict[str, Any], getattr(system.apply, "__kwdefaults__", None) or {})
    settings = tuple(defaults.values())
    try:
        same = system.apply is _model_apply(*settings)
    except TypeError:
        return False
    return same and system.init is _model_memory_init(settings[0], settings[-1])


def is_greedy_model_ppo_system(system: System) -> bool:
    """Return whether an exact ``make_model_ppo_system`` plays greedily."""
    if not is_model_ppo_system(system):
        return False
    defaults = cast(dict[str, Any], getattr(system.apply, "__kwdefaults__", None) or {})
    return bool(defaults.get("greedy_eval", False))


class ModelTrainState(NamedTuple):
    """Training-only state of an agent model (never part of execution ``System``).

    Attributes
    ----------
    decoder : Tree
        Decoder weights trained alongside the encoder.
    opt_state : Tree
        Optax optimizer state for encoder + decoder parameters.
    budget : Array
        Int32 scalar declared update budget of the run that initialized the
        model.
    tail : Tree, default=()
        Kept ``K``-step look-ahead tail (``ModelBatch``) when
        ``model.lookahead > 0``, else ``()``.
    """

    decoder: Tree
    opt_state: Tree
    budget: Array
    tail: Tree = ()


def _optimizer(model: AgentModel) -> optax.GradientTransformation:
    """Return the single shared clipped-Adam optimizer for ``model``."""
    return build_agent_model_optimizer(model)


def _untrained(model: AgentModel, progress: Array, updated: Tree, before: Tree) -> Tree:
    """Restore weights and opt state for clipping groups inactive at ``progress``."""
    trained = model.trained(progress)
    if not trained:
        return updated
    labels = model.clip_labels()

    def keep(name: str, new: Tree, old: Tree) -> Tree:
        """Keep ``new`` only while clipping group ``name`` is active."""
        flag = trained.get(name)
        return (
            new
            if flag is None
            else jax.tree.map(functools.partial(jnp.where, flag), new, old)
        )

    params = jax.tree.map(keep, labels, updated[0], before[0])
    inner = {
        name: keep(name, state, before[1].inner_states[name])
        for name, state in updated[1].inner_states.items()
    }
    return params, updated[1]._replace(inner_states=inner)


def init_model(
    key: Array,
    model: AgentModel,
    *,
    grouped: bool,
    budget: Array | int = 0,
    feature_size: int = ACTOR_FEATURE_SIZE,
) -> tuple[Tree, ModelTrainState]:
    """Create untrained encoder weights and training state for ``model``.

    Parameters
    ----------
    key : Array
        Fresh PRNG key.
    model : AgentModel
        Frozen agent-modeling method.
    grouped : bool
        When True, initialize five independent models along a leading axis.
    budget : Array or int, default=0
        Declared update count stored in ``ModelTrainState.budget``.
    feature_size : int, default=ACTOR_FEATURE_SIZE
        Width of one encoder input row. Defaults to MARL-BGs' actor feature
        width.

    Returns
    -------
    tuple[Tree, ModelTrainState]
        ``(encoder_params, model_train_state)``.
    """

    def one(subkey: Array) -> ModelParams:
        """Initialize one model's starting weights."""
        return model.init(subkey, feature_size)

    params = (
        jax.vmap(one)(jax.random.split(key, MAX_AGENTS_PER_TEAM))
        if grouped
        else one(key)
    )
    optimizer = _optimizer(model)
    opt_state = jax.vmap(optimizer.init)(params) if grouped else optimizer.init(params)
    return params.encoder, ModelTrainState(params.decoder, opt_state, jnp.int32(budget))


def joined_sizes(agent_model: AgentModelConfig | None) -> JoinedSizes | None:
    """Return the actor/critic joined sizes for ``agent_model``, or None."""
    if agent_model is None:
        return None
    return make_agent_model(agent_model).joined_sizes


@functools.lru_cache(maxsize=16)
def model_spec(
    ppo: PPOConfig, agent_model: AgentModelConfig
) -> tuple[Tree, ModelTrainState]:
    """Return shapes and dtypes of a model's encoder weights and training state."""
    return cast(
        tuple[Tree, ModelTrainState],
        jax.eval_shape(
            functools.partial(
                init_model,
                model=make_agent_model(agent_model),
                grouped=ppo.parameter_sharing != "all",
            ),
            jax.random.key(0),
        ),
    )


def init_tail(
    model: AgentModel, observations: Observations, memory_shape: tuple[int, ...]
) -> Tree:
    """Return the empty kept look-ahead tail (``K`` invalid zero rows) or ``()``."""
    steps = model.lookahead
    if not steps:
        return ()

    def rows(leaf: Array) -> Array:
        """Zero rows shaped like ``leaf`` with leading axis ``steps``."""
        return jnp.zeros((steps, *leaf.shape), leaf.dtype)

    games = memory_shape[0]
    flags = jnp.zeros((steps, games), bool)
    return ModelBatch(
        jax.tree.map(rows, observations),
        ActorAction(
            *(jnp.zeros((steps, games, MAX_AGENT_SLOTS), jnp.int32) for _ in range(3))
        ),
        flags,
        flags,
        jnp.zeros((steps, games, MAX_AGENTS_PER_TEAM), bool),
        jnp.zeros((steps, games, MAX_AGENT_SLOTS), bool),
        jnp.zeros((steps, games, MAX_AGENT_SLOTS), bool),
        jnp.zeros((steps, games, MAX_AGENTS_PER_TEAM), jnp.float32),
        flags,
        model.initial_memory(memory_shape),
    )


def model_metric_names(model: AgentModel) -> tuple[str, ...]:
    """Return metric names produced by ``update_model``: total loss then parts."""
    return ("loss", *model.parts)


class ModelBatch(NamedTuple):
    """One rollout's compact rows for an agent-model or aux-PPO update, ``(T, B)``.

    Attributes
    ----------
    observations : Observations
        All ten agents' stored observations and permissions.
    actions : ActorAction
        All ten agents' int32 ``(T, B, 10)`` submitted native action heads.
    episode_start, valid : Array
        Bool ``(T, B)`` episode starts before a decision and real decisions.
    owned : Array
        Bool ``(T, B, 5)`` Team A rows owned by the learner.
    active, alive : Array
        Bool ``(T, B, 10)`` every agent's membership and life before the action.
    rewards : Array
        Float32 ``(T, B, 5)`` host training reward of each Team A agent.
    ended : Array
        Bool ``(T, B)`` games that ended after the step.
    memory : Tree
        Team A's encoder memory before the first step (or ``()`` for aux-PPO).
    """

    observations: Observations
    actions: ActorAction
    episode_start: Array
    valid: Array
    owned: Array
    active: Array
    alive: Array
    rewards: Array
    ended: Array
    memory: Tree


def _table_partners(observation: Observation) -> Array:
    """Match each game's obstacle table once for all ten agents' rows."""
    table = observation.map_obstacle_features
    width = observation.context_features[..., CONTEXT_FEATURE_MAP_WIDTH]
    partners = obstacle_mirror_partners(table[..., :1, :, :], width[..., :1])
    return jnp.broadcast_to(partners, table.shape[:-1])


def _team_view(
    observations: Observations, config: PPOConfig
) -> tuple[ActorInput, Array | None, Array | None]:
    """Build Team A's permitted views in its spawn frame from compact observations."""
    expand = jax.vmap(jax.vmap(build_team_actor_input, in_axes=(0, None)), (0, None))
    actors = expand(observations, 0)
    groups = (
        None
        if config.parameter_sharing == "all"
        else _actor_groups(actors, config.parameter_sharing)
    )
    if config.spawn_frame == "world":
        return actors, groups, None
    flag = spawn_frame_flag(actors, config.spawn_frame)
    partners = team_obstacle_partners(actors)
    return mirror_actor_input(actors, flag, obstacle_partners=partners), groups, flag


def model_rows(
    batch: ModelBatch,
    config: PPOConfig,
    lookahead: int = 0,
    progress: Array | float = 0.0,
    *,
    include_features: bool = True,
) -> tuple[ModelRows, Array | None]:
    """Expand compact rollout rows into ``ModelRows`` in Team A's spawn frame.

    Parameters
    ----------
    batch : ModelBatch
        Compact rows of shape ``(T + K, B)``.
    config : PPOConfig
        Run's spawn frame, input scale, and parameter sharing.
    lookahead : int, default=0
        Number of trailing future-only steps ``K`` reserved for target
        construction.
    progress : Array or float, default=0.0
        Scalar training progress in ``[0, 1]``.
    include_features : bool, default=True
        When True, expand and scale ``rows.features`` ``(T, B, 5, F)``. Set to
        False for decoders such as ``AuxPPODecoders`` that read only target
        observations, actions, rewards, and masks, avoiding unused feature
        materialization.

    Returns
    -------
    tuple[ModelRows, Array or None]
        Expanded ``ModelRows`` and optional grouped-host int32 ``(T, B, 5)``
        group IDs.
    """
    length, games = batch.valid.shape
    steps = length - lookahead
    if (
        include_features
        or config.spawn_frame != "world"
        or config.parameter_sharing != "all"
    ):
        actors, groups, flag = _team_view(batch.observations, config)
    else:
        actors, groups, flag = None, None, None
    observation = batch.observations.observation
    actions = encode_actions(batch.actions)
    if flag is not None:
        everyone = jnp.broadcast_to(flag[..., :1], (length, games, MAX_AGENT_SLOTS))
        observation = mirror_observation(
            observation,
            everyone,
            obstacle_partners=_table_partners(observation),
        )
        actions = mirror_action_indices(actions, everyone)
    team = (length, games, MAX_AGENTS_PER_TEAM)
    present = batch.active & batch.alive

    def trained(value: Array) -> Array:
        """Return the first ``steps`` training rows without look-ahead."""
        return value[:steps]

    own = jnp.eye(MAX_AGENTS_PER_TEAM, MAX_AGENT_SLOTS, dtype=bool)
    if include_features:
        assert actors is not None
        features = (
            encode_actor_inputs(jax.tree.map(trained, actors)) * config.input_scale
        )
    else:
        features = jnp.zeros((steps, games, MAX_AGENTS_PER_TEAM, 0), jnp.float32)
    return (
        ModelRows(
            batch.memory,
            features,
            trained(jnp.broadcast_to(batch.episode_start[..., None], team)),
            trained(jnp.broadcast_to(batch.valid[..., None], team)),
            trained(
                batch.valid[..., None]
                & batch.owned
                & present[..., :MAX_AGENTS_PER_TEAM]
            ),
            encode_observation_target(observation),
            actions,
            present[..., None, :] & ~own,
            present,
            batch.rewards,
            batch.ended,
            batch.valid,
            jnp.asarray(progress, jnp.float32),
        ),
        None if groups is None else trained(groups),
    )


def _group_rows(rows: ModelRows, groups: Array) -> ModelRows:
    """Reorder per-agent fields of ``rows`` onto a leading axis of five actor groups."""
    slots = jnp.argsort(groups, axis=-1)

    def split(value: Array, index: Array, axis: int) -> Array:
        """Move ``axis`` to axis 0 in group order with singleton slot axis."""
        taken = jnp.moveaxis(_take_slots(value, index, axis), axis, 0)
        return jnp.expand_dims(taken, axis + 1)

    def sequence(value: Array) -> Array:
        """Reorder a ``(T, E, 5, ...)`` sequence by group."""
        return split(value, slots, 2)

    def memory(leaf: Array) -> Array:
        """Reorder an initial memory leaf ``(E, 5, ...)`` by group."""
        return split(leaf, slots[0], 1)

    extra = rows.modeled.shape[0] - slots.shape[0]
    whole = jnp.concatenate(
        (slots, jnp.broadcast_to(slots[-1:], (extra, *slots.shape[1:])))
    )

    def target(value: Array) -> Array:
        """Reorder a per-agent target array through the look-ahead window."""
        return split(value, whole, 2)

    return rows._replace(
        memory=jax.tree.map(memory, rows.memory),
        features=sequence(rows.features),
        resets=sequence(rows.resets),
        valid=sequence(rows.valid),
        samples=sequence(rows.samples),
        modeled=target(rows.modeled),
        rewards=target(rows.rewards),
    )


_GROUP_AXES = ModelRows(0, 0, 0, 0, 0, None, None, 0, None, 0, None, None, None)  # pyright: ignore[reportArgumentType]
"""Leading group-axis mapping for ``jax.vmap(model.loss, ...)``."""


def _window(tail: Tree, batch: Tree) -> Tree:
    """Prepend the kept look-ahead tail ``tail`` to ``batch`` when non-empty."""
    if tail == ():
        return batch

    def join(old: Array, new: Array) -> Array:
        """Concatenate tail rows before current rollout rows along axis 0."""
        return jnp.concatenate((old, new), axis=0)

    joined = jax.tree.map(join, tail._replace(memory=()), batch._replace(memory=()))
    return joined._replace(memory=tail.memory)


def _next_tail(
    model: AgentModel,
    encoder: Tree,
    batch: Tree,
    everything: ModelRows,
    groups: Array | None,
) -> Tree:
    """Keep a rollout's last ``K`` rows with encoder memory immediately before them."""
    steps = model.lookahead
    if not steps:
        return ()

    def last(leaf: Array) -> Array:
        """Slice the trailing ``steps`` rows of ``leaf``."""
        return leaf[-steps:]

    kept = jax.tree.map(last, batch._replace(memory=()))
    memory, _ = encode(
        model,
        encoder,
        batch.memory,
        everything.features[steps:],
        everything.resets[steps:],
        everything.valid[steps:],
        None if groups is None else groups[steps:],
    )
    return kept._replace(memory=memory)


def update_model(
    model: AgentModel,
    encoder: Tree,
    state: ModelTrainState,
    batch: Tree,
    key: Array,
    config: PPOConfig,
    *,
    progress: Array,
    values: Callable[[Array], Array],
    rows: Callable[[Tree, int, Array], tuple[ModelRows, Array | None]] | None = None,
) -> tuple[Tree, ModelTrainState, dict[str, Array]]:
    """Train an agent model on one rollout with its own optimizer and epoch count.

    Parameters
    ----------
    model : AgentModel
        Frozen method object (static in compiled code).
    encoder : Tree
        Encoder weights that acted during this rollout.
    state : ModelTrainState
        Training-only decoder weights, optimizer state, budget, and look-ahead tail.
    batch : ModelBatch or compatible NamedTuple
        Compact rollout rows of shape ``(T, B)`` carrying ``valid``, ``ended``,
        ``memory``, and ``_replace``.
    key : Array
        Fresh PRNG key for preparation, epoch game shuffling, and loss draws.
    config : PPOConfig
        Host PPO settings supplying ``epochs``, ``minibatches``,
        ``spawn_frame``, ``input_scale``, and ``parameter_sharing``.
    progress : Array
        Float32 scalar training progress in ``[0, 1]``.
    values : Callable[[Array], Array]
        Callback mapping ``(T, B, A, K)`` joined inputs to pre-update critic
        values ``(T, B, A)``.
    rows : Callable or None, default=None
        Optional row builder mapping ``(window, lookahead, progress)`` to
        ``(ModelRows, groups)``. When None, uses MARL-BGs' ``model_rows``.

    Returns
    -------
    tuple[Tree, ModelTrainState, dict[str, Array]]
        Updated encoder weights, updated ``ModelTrainState``, and loss metrics
        shaped ``(model_epochs, minibatches)``.

    Raises
    ------
    ValueError
        ``B`` is not divisible by ``model.minibatches(config.minibatches)`` or
        ``model.lookahead >= T``.
    """
    games = batch.valid.shape[1]
    minibatches = model.minibatches(config.minibatches)
    if games % minibatches:
        raise ValueError("An agent model needs B divisible by its minibatches")
    if model.lookahead >= batch.valid.shape[0]:
        raise ValueError("An agent model's look-ahead must be shorter than a rollout")
    model_epochs = model.epochs(config.epochs)
    optimizer = _optimizer(model)
    window = _window(state.tail, batch)
    key, prepare_key = jax.random.split(key)

    def loss(
        params: ModelParams, rows: ModelRows, groups: Array | None, loss_key: Array
    ) -> Tree:
        """Compute one model's loss, or the sum of five grouped models' losses."""
        if groups is None:
            return model.loss(params, rows, loss_key)
        vals, parts = jax.vmap(model.loss, in_axes=(0, _GROUP_AXES, 0))(
            params, _group_rows(rows, groups), jax.random.split(loss_key, 5)
        )
        return jnp.sum(vals), jax.tree.map(jnp.mean, parts)

    everything, all_groups = (
        model_rows(window, config, model.lookahead, progress)
        if rows is None
        else rows(window, model.lookahead, progress)
    )
    whole = minibatches == 1

    def rows_of(selected: Array) -> tuple[ModelRows, Array | None]:
        """Gather rows and groups for the selected game indices."""
        if whole:
            return everything, all_groups

        def pick(value: Array) -> Array:
            """Select games along axis 1 of a ``(T, B, ...)`` array."""
            return jnp.take(value, selected, axis=1)

        def pick_memory(leaf: Array) -> Array:
            """Select games along axis 0 of a memory leaf."""
            return jnp.take(leaf, selected, axis=0)

        rows = jax.tree.map(pick, everything._replace(memory=(), progress=None))
        rows = rows._replace(
            memory=jax.tree.map(pick_memory, everything.memory),
            progress=everything.progress,
        )
        return rows, None if all_groups is None else pick(all_groups)

    def prepared_rows(selected: Array) -> ModelRows:
        """Return ``ModelRows`` for ``selected`` games."""
        return rows_of(selected)[0]

    prepared = model.prepare(
        PrepareInputs(
            ModelParams(encoder, state.decoder),
            prepared_rows,
            jnp.arange(games).reshape(minibatches, -1),
            values,
            batch.ended,
            batch.valid,
            progress,
        ),
        prepare_key,
    )

    def step(
        carry: tuple[ModelParams, Tree], picked: tuple[Array, Array]
    ) -> tuple[tuple[ModelParams, Tree], dict[str, Array]]:
        """Apply one clipped-Adam update on the selected minibatch of games."""
        selected, loss_key = picked
        rows, groups = rows_of(selected)

        def pick(value: Array) -> Array:
            """Select games along axis 1 of a prepared target array."""
            return value if whole else jnp.take(value, selected, axis=1)

        rows = rows._replace(prepared=jax.tree.map(pick, prepared))
        params, opt_state = carry
        (value, parts), gradient = jax.value_and_grad(loss, has_aux=True)(
            params, rows, groups, loss_key
        )

        def apply(gradient: Tree, opt_state: Tree, params: Tree) -> tuple[Tree, Tree]:
            """Take one optimizer step."""
            updates, opt_state = optimizer.update(gradient, opt_state, params)
            return optax.apply_updates(params, updates), opt_state

        if groups is None:
            updated = apply(gradient, opt_state, params)
            present = jnp.any(rows.samples)
        else:
            updated = jax.vmap(apply)(gradient, opt_state, params)
            present = jnp.any(
                _group_rows(rows, groups).samples.reshape(MAX_AGENTS_PER_TEAM, -1),
                axis=1,
            )

        def choose(new: Array, old: Array) -> Array:
            """Keep an update only when the model received at least one sample."""
            shape = (-1, *(1,) * (new.ndim - 1))
            return jnp.where(
                present.reshape(shape) if present.ndim else present, new, old
            )

        kept = jax.tree.map(choose, updated, carry)
        mean = value if groups is None else value / MAX_AGENTS_PER_TEAM
        return _untrained(model, progress, kept, carry), {"loss": mean, **parts}

    def epoch(
        carry: tuple[ModelParams, Tree], epoch_key: Array
    ) -> tuple[tuple[ModelParams, Tree], dict[str, Array]]:
        """Pass once over every game in shuffled minibatch order."""
        order_key, draw_key = jax.random.split(epoch_key)
        order = jnp.arange(games) if whole else jax.random.permutation(order_key, games)
        return jax.lax.scan(
            step,
            carry,
            (order.reshape(minibatches, -1), jax.random.split(draw_key, minibatches)),
        )

    start = (ModelParams(encoder, state.decoder), state.opt_state)
    (params, opt_state), metrics = jax.lax.scan(
        epoch, start, jax.random.split(key, model_epochs)
    )
    return (
        params.encoder,
        ModelTrainState(
            params.decoder,
            opt_state,
            state.budget,
            _next_tail(model, encoder, batch, everything, all_groups),
        ),
        metrics,
    )


def training_rewards(rows: TrainingTransition) -> Array:
    """Return the host training reward ``(T, B, 5)`` (zero for unowned slots)."""
    owned = (
        rows.active
        if rows.learner_active is None
        else rows.active & rows.learner_active
    )
    return jnp.where(
        owned,
        rows.task_rewards
        + rows.shaping_reward[..., None]
        + (0.0 if rows.custom_rewards is None else rows.custom_rewards),
        0.0,
    )


def model_batch(rollout: TrainingRollout, *, include_memory: bool = True) -> ModelBatch:
    """Select a collected rollout's compact rows for an agent-model or aux-PPO update.

    Parameters
    ----------
    rollout : TrainingRollout
        Collected rollout from ``training.collection``.
    include_memory : bool, default=True
        When True, read ``rollout.initial_memory.model`` for agent-model
        encoders; when False (``aux-PPO``), store ``()``.

    Returns
    -------
    ModelBatch
        Compact rows with leading axes ``(T, B)``.
    """
    rows = rollout.transitions
    features = rows.observations.observation.self_features
    memory: Tree = rollout.initial_memory.model if include_memory else ()
    return ModelBatch(
        rows.observations,
        ActorAction(*rows.actions),
        rows.episode_start,
        rows.valid,
        rows.active
        if rows.learner_active is None
        else rows.active & rows.learner_active,
        features[..., AGENT_FEATURE_ACTIVE] > 0,
        features[..., AGENT_FEATURE_ALIVE] > 0,
        training_rewards(rows),
        rows.ended,
        memory,
    )


def _batch_noise(key: Array, outputs: Array, sizes: JoinedSizes) -> Callable[[], Array]:
    """Return a zero-argument standard normal noise factory matching ``outputs``."""
    return lambda: jax.random.normal(key, (*outputs.shape[:-1], sizes.actor_size))


def final_model_output(
    variables: Tree,
    memory: Tree,
    rollout: TrainingRollout,
    config: PPOConfig,
    agent_model: AgentModelConfig,
    method: str,
    key: Array,
) -> Array:
    """Compute the critic's joined model output at a rollout's final observations.

    Parameters
    ----------
    variables : Tree
        Actor variables holding both host and encoder weights.
    memory : Tree
        Team A's encoder memory after the rollout.
    rollout : TrainingRollout
        Collected rollout holding ``final_observations``.
    config : PPOConfig
        Run's PPO settings.
    agent_model : AgentModelConfig
        Validated POAM or MIX settings.
    method : str
        PPO-family method name.
    key : Array
        PRNG key for sampled agent models.

    Returns
    -------
    Array
        Float32 ``(B, 5, Z)`` joined critic embeddings for bootstrapping.
    """
    host, encoder = split_variables(variables)
    model = make_agent_model(agent_model)

    def time_axis(value: Array) -> Array:
        """Add a singleton leading time axis."""
        return value[None]

    final = jax.tree.map(time_axis, rollout.final_observations)
    actors, groups, _ = _team_view(final, config)
    live = jnp.ones(actors.observation.self_features.shape[:-1], bool)
    _, outputs = encode(
        model,
        encoder,
        memory,
        encode_actor_inputs(actors) * config.input_scale,
        jnp.zeros_like(live),
        live,
        groups,
    )
    outputs = _drawn(model, outputs, _batch_noise(key, outputs, model.joined_sizes))
    if model.joined_sizes.gated:
        layer = gate_layer(is_recurrent_method(method))
        outputs = _gated(host, outputs, layer)
    return outputs[0]
