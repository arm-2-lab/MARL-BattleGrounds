# Copyright 2022 InstaDeep Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from Mava for MARL-BGs.
# See docs/method_sources.md in the source repository for source identities
# and deliberate changes.
#
# Value normalization follows on-policy under the following MIT terms.
# MIT License
#
# Copyright (c) 2021 MAPPO contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Provide recurrent and feedforward PPO calculations and actor-only Systems.

This module adapts Mava's networks, GAE and grouped PPO updates. It owns no
environment loop, checkpoint writer, curriculum or training run. initialize_ppo
creates untrained actor/critic parameters and separate optimizer states.
make_ppo_system exposes only actor parameters to evaluation; make_recurrent_mappo_system
keeps its existing MAPPO interface. IPPO critics use each actor's permitted
view. MAPPO critics use separate physical training data; with
PPOConfig.agent_specific_state, a centralized critic also reads each actor's
own permitted view (Yu et al.'s agent-specific global state). HAPPO (method
"happo", Kuba et al., ICLR 2022) keeps recurrent MAPPO's networks, inputs and
critic update and replaces the joint actor step with one actor group at a time
(``_sequential_update``). TarMAC (method "tarmac", Das et al., ICML 2019, one
or two rounds) keeps recurrent MAPPO's critic and update and adds learned
messages between teammates (TarMACActor): each actor reads, by attention, the
messages its teammates sent at the end of the last tick, never within one. Its hook
returns each tick's sender mask, which the batch stores and the update reads.
Learners retain the compact rollout and construct only the selected
minibatch's expanded features.

PPOConfig and host setting checks are re-exported from baselines.config.
Requires the optional training extra. Inputs stay on device inside jit/scan.
Reference settings are starting values, not qualified learning settings for BG.
PPOConfig.spawn_frame is a BG adaptation: "left", the default, reflects the
actor's permitted view so every game looks like a start from the left bank, and
maps the chosen move back; "world" keeps the donor's raw coordinate convention.
Actors trained before Red Zone, on historical actor input schema 1, play
through separate cached schema-1 hooks (actor_input_schema=1 in the System
factories) that remove the Red Zone depth column and keep the old spawn-side
formula; learners always train on the current schema 2.
"""

import dataclasses
import functools
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, cast, overload

import jax
import jax.numpy as jnp
from jax import Array

from marl_battlegrounds.baselines.config import (
    _METHODS as _METHODS,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.baselines.config import (
    _PARAMETER_SHARING as _PARAMETER_SHARING,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.baselines.config import (
    DEFAULT_PPO_CONFIG as DEFAULT_PPO_CONFIG,
)
from marl_battlegrounds.baselines.config import (
    TARMAC_KEY_SIZE,
    TARMAC_MESSAGES,
    TARMAC_VALUE_SIZE,
    check_ppo_method_settings,
    tarmac_message_rounds,
    tarmac_messages,
    tarmac_name,
)
from marl_battlegrounds.baselines.config import (
    PPOConfig as PPOConfig,
)
from marl_battlegrounds.baselines.config import (
    PPOMethod as PPOMethod,
)
from marl_battlegrounds.baselines.config import (
    _input_scale as _input_scale,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.baselines.config import (
    _parameter_sharing as _parameter_sharing,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.baselines.config import (
    _spawn_frame as _spawn_frame,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.baselines.config import (
    is_recurrent_method as is_recurrent_method,
)
from marl_battlegrounds.baselines.config import (
    uses_local_critic as uses_local_critic,
)
from marl_battlegrounds.baselines.config import (
    validate_ppo_batch_size as validate_ppo_batch_size,
)
from marl_battlegrounds.baselines.config import (
    validate_ppo_method as validate_ppo_method,
)

try:
    import optax  # pyright: ignore[reportMissingTypeStubs]
    from flax import linen as nn
except ImportError as error:
    raise ImportError(
        "PPO baselines need the training extra. Install marl-battlegrounds[training]."
    ) from error

from marl_battlegrounds.baselines.actions import (
    NUM_ACTIONS,
    _log_probabilities,  # pyright: ignore[reportPrivateUsage]
    action_entropy,
    action_log_prob,
    categorical_action_mask,
    decode_actions,
    greedy_actions,
    mirror_action_indices,
    sample_actions,
)
from marl_battlegrounds.baselines.agent_models.aux_ppo import AuxPPODecoders
from marl_battlegrounds.baselines.agent_models.bm_poam import (
    compute_shapley_efficiency_targets,
    compute_truncated_td_lambda_returns,
    shape_other_agent_rewards,
    shapley_efficiency_value_loss,
)
from marl_battlegrounds.baselines.agent_models.config import HyperMARLConfig
from marl_battlegrounds.baselines.agent_models.gate import MixGate, gate_layer
from marl_battlegrounds.baselines.agent_models.hypermarl import (
    HyperMARLHead,
    strip_identity_columns,
)
from marl_battlegrounds.baselines.agent_models.interface import (
    MARL_BGS_SIZES,
    JoinedSizes,
    ModelRows,
)
from marl_battlegrounds.baselines.inputs import (
    _HANDED_WIDTH,  # pyright: ignore[reportPrivateUsage]
    ACTOR_FEATURE_SIZE,
    ACTOR_FEATURE_SIZES,
    ACTOR_INPUT_SCHEMA_VERSION,
    SPAWN_FRAMES,
    TRAINING_STATE_FEATURE_SIZES,
    TRAINING_STATE_SCHEMA_VERSION,
    _compact_obstacle_partners,  # pyright: ignore[reportPrivateUsage]
    _encode_handed_rows,  # pyright: ignore[reportPrivateUsage]
    encode_actor_inputs,
    encode_class_capabilities,
    schema_1_actor_input,
    spawn_frame_flag,
    team_obstacle_partners,
)
from marl_battlegrounds.core.types import (
    AGENT_FEATURE_CLASS_ID,
    ActionMask,
    PreviousTimestepActionObservation,
)
from marl_battlegrounds.evaluation.policy_execution import (
    System,
    SystemInput,
    SystemOutput,
    _declare_lane_independent,  # pyright: ignore[reportPrivateUsage]
)
from marl_battlegrounds.policies.input import (
    ActorInput,
    Observations,
    _mirror_previous_actions,  # pyright: ignore[reportPrivateUsage]
    build_team_actor_input,
    mirror_team_view,
)

type Tree = Any
HIDDEN_SIZE = 128
_VALUE_NORM_DECAY = 0.99999
_VALUE_NORM_EPSILON = 1e-5
_VALUE_NORM_VARIANCE_FLOOR = 1e-2
# Folded into an update key to draw HAPPO's group order ("HAPP"), apart from
# the shuffle keys, which split the same key.
_HAPPO_ORDER_TAG = 0x48415050
# A large finite score for masked TarMAC senders. With -inf, a receiver with no
# valid sender gets NaN weights unless a second mask follows the softmax; the
# finite fill keeps both the value and the gradient finite on its own.
_MASKED_SCORE = -1e9


class ValueNormState(NamedTuple):
    """Carry one learner's corrected moving averages in three float32 scalars.

    running_mean and running_mean_sq average raw critic targets and their squares.
    debiasing_term records the accumulated averaging weight. All start at zero.
    These dynamic JAX leaves belong to training, never actor inference. Statistics
    update once per nonempty optimizer minibatch, including repeated epochs.
    """

    running_mean: Array
    running_mean_sq: Array
    debiasing_term: Array


def _initial_value_norm() -> ValueNormState:
    """Return zero float32 scalar statistics without samples or host mutation."""
    zero = jnp.zeros((), jnp.float32)
    return ValueNormState(zero, zero, zero)


def _check_value_norm(state: ValueNormState | None, enabled: bool) -> None:
    """Check static config/state agreement and scalar shapes before numerical work.

    enabled is a static Python bool. Disabled learners require None; enabled
    learners require three float32 scalar leaves. Bad structure raises ValueError.
    Values are checked by the learner's existing finite boundary, not copied here.
    """
    if (state is not None) != enabled:
        raise ValueError("Value normalization setting and learner state disagree")
    if state is not None and (
        not isinstance(cast(object, state), ValueNormState)
        or any(x.shape != () or x.dtype != jnp.float32 for x in state)
    ):
        raise ValueError("Value normalization needs three float32 scalar statistics")


def _value_norm_moments(state: ValueNormState) -> tuple[Array, Array]:
    """Return corrected raw-target mean and variance as float32 scalars.

    The averaging weight has floor 1e-5 and variance has floor 1e-2, including
    startup and constant targets. This pure JAX calculation changes no statistics.
    """
    weight = jnp.maximum(state.debiasing_term, _VALUE_NORM_EPSILON)
    mean = state.running_mean / weight
    variance = jnp.maximum(
        state.running_mean_sq / weight - jnp.square(mean),
        _VALUE_NORM_VARIANCE_FLOOR,
    )
    return mean, variance


def _normalize_values(values: Array, state: ValueNormState) -> Array:
    """Convert raw reward-unit float32 values of any shape to critic network units.

    Use the caller's matching statistics. Return the same shape without updating
    state. The learner treats this result and its statistics as fixed target data.
    """
    mean, variance = _value_norm_moments(state)
    return (values - mean) / jnp.sqrt(variance)


def _denormalize_values(values: Array, state: ValueNormState) -> Array:
    """Convert float32 network predictions of any shape back to reward units.

    Use the statistics belonging to the predictions. Return the same shape;
    this pure JAX operation does not update statistics or recurrent memory.
    """
    mean, variance = _value_norm_moments(state)
    return values * jnp.sqrt(variance) + mean


def _update_value_norm(
    state: ValueNormState, targets: Array, mask: Array
) -> ValueNormState:
    """Refresh shared statistics once from eligible raw float32 critic targets.

    targets and Boolean mask have the same grouped minibatch shape:
    (G,T,E,5) for recurrent methods or (G,Q,5) for feedforward methods.
    Pool all eligible rows, including dead active agents. Empty input preserves
    every leaf exactly. The caller stops gradients before and after this pure
    JAX update; no Python mutation or per-group independent normalizer exists.
    """
    count = jnp.sum(mask)

    def update(_: None) -> ValueNormState:
        """Combine one pooled minibatch with the previous moving averages."""
        present = jnp.where(mask, targets, 0.0)
        mean = jnp.sum(present) / count
        mean_sq = jnp.sum(jnp.square(present)) / count
        weight = 1.0 - _VALUE_NORM_DECAY
        return ValueNormState(
            _VALUE_NORM_DECAY * state.running_mean + weight * mean,
            _VALUE_NORM_DECAY * state.running_mean_sq + weight * mean_sq,
            _VALUE_NORM_DECAY * state.debiasing_term + weight,
        )

    def keep(_: None) -> ValueNormState:
        """Preserve all three statistics when no eligible critic row exists."""
        return state

    return cast(ValueNormState, jax.lax.cond(count > 0, update, keep, None))


def _actor_input_schema(value: object) -> int:
    """Check an actor input schema version and return it as a Python int.

    This host check accepts exactly the int keys of ACTOR_FEATURE_SIZES: 2,
    the current layout that every mode records, and 1, the historical schema
    of actors trained before Red Zone. Booleans, floats, strings, arrays and
    other versions raise ValueError. It performs no device work. The System
    factories use it; they do not compare weight widths with the schema.
    """
    if type(value) is not int or value not in ACTOR_FEATURE_SIZES:
        raise ValueError("actor_input_schema must be 1 or 2.")
    return value


def _actor_groups(actors: ActorInput, sharing: str) -> Array:
    """Read int32 (...,5) group IDs from each actor's own class or physical slot.

    Class IDs 1..5 become groups 0..4. Unused rows use group zero and remain
    subject to the caller's physical and learner masks. No encoded feature or
    other actor's private row is read. all is not a grouped application.
    """
    shape = actors.observation.self_features.shape[:-1]
    if sharing == "none":
        return jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), shape)
    if sharing != "class":
        raise ValueError("Grouped actors require class or none parameter sharing")
    return jnp.clip(
        actors.observation.self_features[..., AGENT_FEATURE_CLASS_ID].astype(jnp.int32)
        - 1,
        0,
        4,
    )


def _select_group(per_group: Array, groups: Array) -> Array:
    """Select each row's own entry from a ``(..., G, H)`` per-group array.

    Parameters
    ----------
    per_group : Array
        Float32 ``(..., G, H)`` tensor with one output per group along axis ``-2``.
    groups : Array
        Int32 ``(...)`` group IDs in ``0 .. G - 1`` matching the leading axes.

    Returns
    -------
    Array
        Float32 ``(..., H)`` tensor containing ``per_group[..., groups[...], :]``.

    Notes
    -----
    Using ``jnp.take_along_axis`` along axis ``-2`` after per-group additions
    keeps the forward result bit-identical to indexing ``(G, H)`` parameter
    tables directly while avoiding colliding CUDA ``scatter_add`` (``atomicAdd``)
    updates in the backward pass. Pure JAX.
    """
    return jnp.take_along_axis(per_group, groups[..., None, None], axis=-2)[..., 0, :]


def _group_dense(values: Array, params: Tree, groups: Array) -> Array:
    """Apply each row's own Dense layer out of five stacked ones.

    Parameters
    ----------
    values : Array
        Float32 (...,F) rows with any leading axes.
    params : Tree
        One Dense layer per group: kernel (5,F,H) and optional bias (5,H).
    groups : Array
        Int32 (...), the leading axes of values, with group IDs 0..4.

    Returns
    -------
    Array
        Float32 (...,H): each row through its own group's layer.

    Notes
    -----
    All five layers run on every row and each row keeps its own result. That
    is five times the arithmetic of one layer, but it needs no sorting,
    gathering or scattering of rows, and it works under vmap, so grouped
    models can map game lanes and gradient groups like shared models. The
    optional bias is added before ``_select_group`` so its backward pass
    reduces deterministically on GPU without colliding atomic scatter-adds.
    Pure JAX.
    """
    every = jnp.einsum("...f,gfh->...gh", values, params["kernel"])
    if "bias" in params:
        every = every + params["bias"]
    return _select_group(every, groups)


def _group_gru(
    params: Tree,
    memory: Array,
    features: Array,
    starts: Array,
    valid: Array,
    groups: Array,
    active: Array | None = None,
) -> tuple[Array, Array]:
    """Scan Flax's GRU gates with selected weights and physical actor memory.

    memory is (B,5,H); features is (T,B,5,H); starts, valid and groups are
    (T,B,5). Group IDs may change at episode resets: each step uses its own
    rows' groups (``_group_dense``), and memory stays in physical slot order.
    Optional active uses PQN's rule: a valid inactive actor clears memory;
    invalid rows always preserve it. Without active, invalid outputs are zero.
    The six gate parameter paths and equations are Flax GRUCell's defaults.
    """

    def step(carry: Array, row: tuple[Array, ...]) -> tuple[Array, Array]:
        """Apply one step's group assignment to every slot's memory."""
        x, reset, keep, group, present = row
        h = jnp.where((reset & keep)[..., None], 0.0, carry)
        r = nn.sigmoid(
            _group_dense(x, params["ir"], group) + _group_dense(h, params["hr"], group)
        )
        z = nn.sigmoid(
            _group_dense(x, params["iz"], group) + _group_dense(h, params["hz"], group)
        )
        n = jnp.tanh(
            _group_dense(x, params["in"], group)
            + r * _group_dense(h, params["hn"], group)
        )
        output = (1.0 - z) * n + z * h
        moved = jnp.where(present[..., None], output, 0.0)
        next_memory = jnp.where(keep[..., None], moved, carry)
        if active is None:
            output = jnp.where(keep[..., None], output, 0.0)
        return next_memory, output

    present = jnp.ones_like(valid) if active is None else active
    return jax.lax.scan(step, memory, (features, starts, valid, groups, present))


def _grouped_actor_inputs(
    inputs: SystemInput, sharing: str, spawn_frame_index: int
) -> tuple[Array, Array, Array, Array | None]:
    """Prepare permitted features, categorical masks and groups for new actors.

    Input projection follows the existing actor hooks. Return features (B,5,F),
    bool masks (B,5,198), int32 groups (B,5) and the optional lane reflection
    flags. Group identity comes from raw self class before encoding. This
    helper is used only by grouped hooks; shared hooks remain unchanged.
    """
    actors, frame_mask = inputs.actors, inputs.action_mask
    groups = _actor_groups(actors, sharing)
    flag = None
    frame = SPAWN_FRAMES[spawn_frame_index]
    if frame != "world":
        flag = spawn_frame_flag(actors, frame)
        actors, frame_mask = mirror_team_view(
            actors, frame_mask, flag, obstacle_partners=team_obstacle_partners(actors)
        )
    return (
        encode_actor_inputs(actors),
        categorical_action_mask(frame_mask),
        groups,
        flag,
    )


class PPOTrainState(NamedTuple):
    """Carry one learner's separate network parameters and Adam states.

    Attributes
    ----------
    actor_params, critic_params : PyTree
        Separate Flax variable trees, including their params collection.
        Class and slot sharing add a leading axis of five to actor leaves only.
    actor_opt_state, critic_opt_state : PyTree
        Separate Optax states for their matching network parameters. Class and
        slot actors have five independent states, including Adam counts.
    value_norm : ValueNormState or None
        Shared critic statistics when enabled. None is the disabled historical
        layout and contributes no serialized array leaves.
    aux_params : PyTree or None, default=None
        Optional auxiliary-head parameters for ``aux-PPO``; None when disabled.
    aux_opt_state : PyTree or None, default=None
        Optional Optax optimizer state for ``aux_params``; None when disabled.

    Notes
    -----
    Arrays are dynamic JAX leaves. PPO gradient groups average gradients into
    these states; they do not duplicate them. Actor parameter groups are separate
    networks with separate optimizers. Recurrent memory, random keys and
    environment state belong to the caller. This is a
    numerical update record, not a complete resumable learner checkpoint.
    """

    actor_params: Tree
    critic_params: Tree
    actor_opt_state: Tree
    critic_opt_state: Tree
    value_norm: ValueNormState | None = None
    aux_params: Tree = None
    aux_opt_state: Tree = None


class PPOLearningOutputs(NamedTuple):
    """Return actor action-time values without another network call.

    Attributes
    ----------
    action_indices : Array
        Int32 (B,5) submitted choices in the versioned 198-choice action space,
        always in world directions, whatever spawn frame the actor used.
    log_prob : Array
        Float32 (B,5) natural-log probability of each submitted choice under its
        action-time mask and actor weights, computed in the actor's frame.
    sender_mask : Array or None, default=None
        TarMAC only: Boolean (B,5,5) [receiver, sender] mask the actor used
        this tick (``tarmac_sender_mask``), so the update replays exactly the
        messages each actor heard. None for every other method, whose outputs
        keep their two fields' values.
    model_output : Array or None, default=None
        Runs with a model of the other agents only: float32 (B,5,K) the model's
        output each actor read this tick. Its critic row reads it too, unless
        critic_output is given. None otherwise.
    critic_output : Array or None, default=None
        Runs with MIX only: float32 (B,5,Z) the gated embedding each actor's critic
        row reads, as the acting gate computed it. None otherwise.

    Notes
    -----
    B is the number of games. Ignore invalid lanes and exclude dead/inactive
    actors from policy learning. No field contains critic information or
    recurrent memory. No later policy call is used to reconstruct these values.
    """

    action_indices: Array
    log_prob: Array
    sender_mask: Array | None = None
    model_output: Array | None = None
    critic_output: Array | None = None


class PPOBatch(NamedTuple):
    """Describe one compact Team A rollout for a PPO update.

    Attributes
    ----------
    observations : Observations
        Compact observations with leading (T,B), ten base rows and permissions.
        T is time and B is the number of games. Actor expansion stays temporary.
    training_state : Array or None
        Float32 (T,B,F_S) versioned physical-state features, stored once per
        game: F_S is 920 in Team Deathmatch (schema 2) and 973 in other modes
        (schema 3). This input is available to MAPPO critics only. IPPO uses None.
    action_mask : ActionMask
        Team A's action-time native masks, with leading (T,B,5).
    actions : Array
        Int32 (T,B,5) submitted categorical indices, from zero through 197.
    old_log_prob : Array
        Float32 (T,B,5) natural-log action probabilities from collection.
    old_values : Array
        Float32 (T,B,5) reward-unit predictions before the corresponding actions.
    rewards : Array
        Float32 (T,B,5) training rewards for the produced transitions.
    ended : Array
        Boolean (T,B) endings for the produced transitions, including horizon
        draws. An ordinary collection cutoff is not an ending.
    episode_start : Array
        Boolean (T,B) first-decision markers before each action. Death is not
        an episode start.
    valid : Array
        Boolean (T,B) real transitions, including terminal transitions and
        excluding padding.
    active, alive : Array
        Boolean (T,B,5) membership and life status before the action. Death keeps
        active True; inactive slots belong to neither loss.
    final_values : Array
        Float32 (B,5) values at the true last successor, before any automatic
        reset. GAE ignores these values when that transition ended the task.
    actor_memory, critic_memory : Array or tuple
        Separate float32 (B,5,128) carries just before the first decision.
        Feedforward methods use empty tuples for both memories.
    old_normalized_values : Array or None
        Exact float32 (T,B,5) pre-update network predictions when normalization
        is enabled. These fixed clipping anchors are required in that mode;
        disabled batches use None. Do not reconstruct them using new statistics.
    learner_active : Array or None, default=None
        Bool (T,B,5) slots owned by this learner. None uses physical active.
        Partner slots keep their physical inputs but do not enter GAE, losses
        or value statistics, unless PPOConfig.critic_use_uncontrolled lets
        them into GAE and the critic's loss and statistics (never the
        actor's).
    sender_mask : Array or None, default=None
        TarMAC only: Bool (T,B,5,5) [receiver, sender] masks stored from
        collection (PPOLearningOutputs.sender_mask). Required for "tarmac"
        and None for every other method.
    handed : PreviousTimestepActionObservation or None, default=None
        Current-action oracle runs only: the float32 rows each Team A slot was
        handed at its own turn, leading axes (T,B,5), in world directions, as
        collection stored them (TrainingTransition.handed). The update hands
        each actor the same block again, in its own frame, so the first epoch
        recomputes exactly the stored probabilities. None for ordinary runs;
        an actor holding a "handed" weight needs it, and one without refuses it.
    model_output : Array or None, default=None
        Optional float32 (T,B,5,D) detached agent-model encoder output joined
        after the actor GRU when ``PPOConfig.agent_model`` is configured.
    critic_output : Array or None, default=None
        Optional float32 (T,B,5,D) gated or critic-specific agent-model
        representation (used by MIX).
    aux_batch : PyTree or None, default=None
        Optional auxiliary-prediction batch (``ModelRows``) for ``aux-PPO``.

    Notes
    -----
    All records must be paired to their actual decision epoch. Values, actions
    and masks must be finite/valid under their owning contracts. No numerical
    host validation is added to the compiled update. This record owns no RNG,
    output files, persistent expanded actor inputs or opponent behavior data.
    """

    observations: Observations
    training_state: Array | None
    action_mask: ActionMask
    actions: Array
    old_log_prob: Array
    old_values: Array
    rewards: Array
    ended: Array
    episode_start: Array
    valid: Array
    active: Array
    alive: Array
    final_values: Array
    actor_memory: Tree
    critic_memory: Tree
    old_normalized_values: Array | None = None
    learner_active: Array | None = None
    sender_mask: Array | None = None
    handed: PreviousTimestepActionObservation | None = None
    model_output: Array | None = None
    critic_output: Array | None = None
    aux_batch: Tree = None


def _owned_ppo_batch(
    batch: PPOBatch, *, critic_use_uncontrolled: bool = False
) -> PPOBatch:
    """Neutralize discarded partner outputs before finite checks or arithmetic.

    batch retains physical observations, activity and memories. With an owned
    mask, replace unowned actions and probabilities with finite zeros, and
    unowned rewards and value anchors too unless critic_use_uncontrolled
    (PPOConfig) keeps them for the critic. Mask final values using the last
    real row in each game, so a padded suffix does not remove a continuing
    learner's bootstrap. None keeps the original batch unchanged. Static
    ownership shape/dtype errors raise ValueError. Pure JAX; inputs are
    unchanged.
    """
    if batch.learner_active is None:
        return batch
    if (
        batch.learner_active.shape != batch.active.shape
        or batch.learner_active.dtype != jnp.bool_
    ):
        raise ValueError("learner_active must match Boolean active rows")
    owned = batch.active & batch.learner_active
    batch = batch._replace(
        actions=jnp.where(owned, batch.actions, 0),
        old_log_prob=jnp.where(owned, batch.old_log_prob, 0.0),
    )
    if critic_use_uncontrolled:
        return batch
    last = jnp.max(
        jnp.where(batch.valid, jnp.arange(batch.valid.shape[0])[:, None], 0), axis=0
    )
    final_owned = owned[last, jnp.arange(batch.valid.shape[1])]
    return batch._replace(
        old_values=jnp.where(owned, batch.old_values, 0.0),
        rewards=jnp.where(owned, batch.rewards, 0.0),
        final_values=jnp.where(final_owned, batch.final_values, 0.0),
        old_normalized_values=None
        if batch.old_normalized_values is None
        else jnp.where(owned, batch.old_normalized_values, 0.0),
    )


class PPOMinibatch(NamedTuple):
    """Hold temporary encoded gradient groups for one optimizer application.

    Attributes
    ----------
    actor_features, critic_features : Array
        Separate float32 (G,T,E,5,F) inputs with their respective feature widths.
        G is gradient groups, T is time and E is selected games per group.
        Feedforward inputs instead have (G,Q,5,F), with Q selected time/game rows.
        FF-MAPPO also accepts compact critic features (G,Q,F): its network runs
        once per game row, then shares the prediction across five actor losses.
        With PPOConfig.agent_specific_state, a centralized critic instead reads
        compact physical features ((G,T,E,F) or (G,Q,F), one row per game) and
        actor_features as each row's own view, so every actor row gets its own
        prediction. All following feedforward sample fields use the prefix
        (G,Q,5).
    action_mask : Array
        Boolean (G,T,E,5,198) exact combined action legality, in the actor's
        spawn frame.
    actions : Array
        Int32 (G,T,E,5) submitted categorical choices, in the actor's spawn
        frame (world directions unless the frame reflected them).
    old_log_prob, old_values : Array
        Float32 (G,T,E,5) action-time log probabilities and old network predictions.
        old_values is in normalized units when ValueNorm is enabled, reward
        units otherwise. It is the exact fixed value-clipping anchor.
    advantages, targets : Array
        Float32 (G,T,E,5) fixed advantages and targets in reward units. The
        exception is "happo": its advantages arrive already standardized over
        the whole batch by update_ppo, and the loss uses them as given; for every
        other method the loss standardizes each group's advantages. The update
        normalizes targets after refreshing statistics; callers supply raw targets.
    episode_start, valid : Array
        Boolean (G,T,E,5) decision-epoch reset and real-transition masks.
    actor_samples, critic_samples : Array
        Boolean (G,T,E,5) loss eligibility. Each True entry must also be valid.
    actor_memory, critic_memory : Array or tuple
        Separate float32 (G,E,5,128) carries immediately before each sequence.
        Feedforward methods use empty tuples, with no dummy array or time axis.

    actor_group : Array or None, default=None
        Optional int32 with actions.shape, using group IDs 0..4 from raw
        self classes or physical slots. This is actor weight ownership,
        distinct from the leading G gradient groups. Class mode requires it.
        HAPPO's one-group passes use (G,1,1,1) instead: one group for every
        row of a gradient group, whose weights then run as one dense network.
    actor_weight : Array or None, default=None
        Optional float32 with actions.shape: HAPPO's fixed weight on each
        row's clipped surrogate (the product of the earlier-updated groups'
        probability ratios at that step and game). None means weight 1, the
        ordinary PPO objective.
    sender_mask : Array or None, default=None
        TarMAC only: Boolean (G,T,E,5,5) [receiver, sender] masks stored at
        collection. None for every other method.
    handed : Array or None, default=None
        Current-action oracle runs only: float32 (G,T,E,S,220) or (G,Q,S,220)
        encoded handed blocks in each actor's own frame, the same block the
        actor was handed when it acted. None for ordinary runs.
    model_output : Array or None, default=None
        Optional float32 (G,T,E,5,D) detached agent-model encoder output joined
        after the GRU when ``PPOConfig.agent_model`` is configured.
    critic_output : Array or None, default=None
        Optional float32 (G,T,E,5,D) gated or critic-specific agent-model
        representation (used by MIX).
    class_ids : Array or None, default=None
        Optional int32 (G,T,E,5) per-slot class indices 0..4 when
        ``PPOConfig.hypermarl`` is enabled.
    aux_rows : Tree or None, default=None
        Optional ``ModelRows`` for ``aux-PPO`` training decoders.
    aux_key : Array or None, default=None
        Optional PRNG key ``(G,2)`` (or scalar key inside one group) for
        ``aux-PPO`` InfoNCE sampling.
    shapley_targets : Array or None, default=None
        Optional float32 (G,T,E,1) unshaped team-return Efficiency targets for
        SM-POAM (``shapley_loss_coef > 0``) in raw reward units.

    Notes
    -----
    Expanded inputs are temporary and are not the stored rollout format.
    HAPPO's one-group passes (``update_ppo`` with method "happo") use the same
    recurrent fields with an actor slot axis of 1 instead of 5: each step and
    game keeps only the updated group's row, and actor_group is (G,1,1,1).
    This lower-level numerical boundary also supports fixed-input comparisons.
    It performs no environment stepping or privilege routing: the caller must
    provide actor features produced solely from permitted actor inputs.
    """

    actor_features: Array
    critic_features: Array
    action_mask: Array
    actions: Array
    old_log_prob: Array
    old_values: Array
    advantages: Array
    targets: Array
    episode_start: Array
    valid: Array
    actor_samples: Array
    critic_samples: Array
    actor_memory: Tree
    critic_memory: Tree
    actor_group: Array | None = None
    actor_weight: Array | None = None
    sender_mask: Array | None = None
    handed: Array | None = None
    model_output: Array | None = None
    critic_output: Array | None = None
    class_ids: Array | None = None
    aux_rows: Tree | None = None
    aux_key: Array | None = None
    shapley_targets: Array | None = None


class PPOMetrics(NamedTuple):
    """Report one update's losses and eligible sample counts.

    Attributes
    ----------
    actor_loss : Array
        Float32 actor loss, including the configured entropy term.
    entropy : Array
        Float32 masked policy entropy in natural-log units, before its weight.
    value_loss : Array
        Float32 donor half-squared-error loss, before value_coefficient. It uses
        normalized network units when enabled, reward units otherwise.
    actor_samples, critic_samples : Array
        Integer counts of eligible samples across all groups.
    approx_kl, policy_clip_fraction, value_clip_fraction : Array
        Float32 sampled policy change in natural-log units and fractions whose
        policy ratio or value change exceeds its clip. These describe the
        existing loss forward pass before that minibatch's optimizer step.
    actor_grad_norm, critic_grad_norm : Array
        Float32 lengths after group averaging and before optimizer clipping.
    target_mean, target_std : Array
        Float32 pooled eligible target moments in reward units. These are
        minibatch observations, not the running normalization statistics.
    value_mean, value_rmse : Array
        Float32 prediction mean and unclipped root mean squared error in reward
        units, using the refreshed statistics in enabled mode. Nonempty groups
        have equal weight, as in the critic objective.
    normalization_mean, normalization_std : Array
        Float32 corrected running scale used by this minibatch. Disabled mode
        reports zero and one. An empty critic minibatch reports zero for both.
    factor_mean, factor_std, factor_min, factor_max : Array
        HAPPO only: float32 mean, population standard deviation and extremes
        of the factor (the product of the earlier groups' probability ratios)
        over every group's training rows in this update, the same value at
        every epoch and minibatch. The first group's rows count with factor 1.
        Zero for other methods and for an update with no actor sample.
    aux_metrics : dict[str, Array] or None, default=None
        ``aux-PPO`` only: scalar float32 losses returned by ``AuxPPODecoders``
        (``aux_loss``, ``aux_raw_loss``, ``actions_loss``,
        ``observations_loss``, ``future_state_loss``, ``rewards_loss``),
        averaged across nonempty gradient groups. None when ``aux_ppo`` is
        disabled.

    Notes
    -----
    update_minibatch returns scalar fields, averaging nonempty groups equally.
    update_recurrent_ppo stacks fields as (epochs,minibatches). Summing sample
    counts across this result counts repeated learner use, not new experience.
    Zero eligible samples yield zero corresponding metrics and no optimizer step.
    """

    actor_loss: Array
    entropy: Array
    value_loss: Array
    actor_samples: Array
    critic_samples: Array
    approx_kl: Array
    policy_clip_fraction: Array
    value_clip_fraction: Array
    actor_grad_norm: Array
    critic_grad_norm: Array
    target_mean: Array
    target_std: Array
    value_mean: Array
    value_rmse: Array
    normalization_mean: Array
    normalization_std: Array
    factor_mean: Array
    factor_std: Array
    factor_min: Array
    factor_max: Array
    aux_metrics: dict[str, Array] | None = None


_JOINED_INITIALIZERS: Mapping[str, nn.initializers.Initializer] = MappingProxyType(
    {
        "handed": nn.initializers.zeros,
        "agent_model": nn.initializers.orthogonal(2**0.5),
        "mix_experts": nn.initializers.orthogonal(2**0.5),
    }
)
"""Inputs joining a torso's last layer, by name, and their weight initializers."""


def _checked_joined(joined: Mapping[str, Array] | None) -> Mapping[str, Array]:
    """Return joined blocks as a mapping (empty for None), refusing unknown names."""
    joined = {} if joined is None else joined
    unknown = sorted(set(joined) - set(_JOINED_INITIALIZERS))
    if unknown:
        raise ValueError(f"Unknown joined inputs: {unknown}")
    return joined


def _merge_joined(
    joined: Mapping[str, Array] | None, handed: Array | None
) -> Mapping[str, Array]:
    """Return validated joined blocks merged with the optional ``handed`` shorthand."""
    merged = dict(_checked_joined(joined))
    if handed is not None:
        if "handed" in merged:
            raise ValueError(
                "Supply handed either as handed=... or inside joined['handed'], "
                "not both"
            )
        merged["handed"] = handed
    return merged


def _require_joined(joined: Mapping[str, Array], params: Tree) -> None:
    """Refuse a torso holding the weight of a joined input that was not supplied."""
    missing = [
        name for name in _JOINED_INITIALIZERS if name in params and name not in joined
    ]
    if missing:
        if missing == ["handed"]:
            raise ValueError(
                "This actor was initialized to read handed actions (the "
                "'handed' block); supply handed (zeros leave out an oracle's help)"
            )
        raise ValueError(
            f"This network was initialized to read the joined inputs {missing}; "
            "supply their blocks (zeros leave out an oracle's help or a model's output)"
        )


class MLPTorso(nn.Module):
    """Apply the donor's orthogonal Dense layers and ReLU.

    Input float32 (...,F) becomes (...,layer_sizes[-1]). layer_sizes defaults
    to one 128-wide layer; feedforward PPO uses two. Gain is sqrt(2), biases
    start at zero and no layer normalization is added. Parameters are separate
    for each owning actor/critic torso.
    """

    layer_sizes: tuple[int, ...] = (HIDDEN_SIZE,)

    @nn.compact
    def __call__(
        self,
        features: Array,
        own_view: Array | None = None,
        handed: Array | None = None,
        *,
        joined: Mapping[str, Array] | None = None,
    ) -> Array:
        """Map each feature row to 128 values without mixing rows.

        Parameters
        ----------
        features : Array
            Float32 (...,F) inputs. F must match the initialized weight width.
        own_view : Array or None, default=None
            Optional float32 (...,5,F_A) second input for an agent-specific
            critic: each actor row's own permitted view.
        handed : Array or None, default=None
            Optional float32 (...,K) current-action oracle block, equivalent to
            ``joined={"handed": handed}``; projected with zero-initialized
            bias-free weights into the last layer before ReLU.
        joined : mapping of str to Array, or None, default=None
            Optional float32 (...,K) blocks by name (``"handed"``,
            ``"agent_model"``, ``"mix_experts"``), projected into the last layer
            before ReLU.

        Returns
        -------
        Array
            Float32 (...,layer_sizes[-1]) output after the dense layers and ReLU.

        Raises
        ------
        ValueError
            ``own_view`` or a joined block is missing when the parameters hold
            its weight, ``joined`` holds an unknown name, or both ``handed``
            and ``joined["handed"]`` are supplied.
        """
        joined = _merge_joined(joined, handed)
        if not self.is_initializing():
            params = self.variables.get("params", {})
            if own_view is None and "own_view" in params:
                raise ValueError(
                    "This critic was initialized with "
                    "PPOConfig.agent_specific_state; supply each row's own actor "
                    "view (own_view)"
                )
            _require_joined(joined, params)
        last = len(self.layer_sizes) - 1
        for index, size in enumerate(self.layer_sizes):
            features = nn.Dense(size, kernel_init=nn.initializers.orthogonal(2**0.5))(
                features
            )
            if index == 0 and own_view is not None:
                own = nn.Dense(
                    size,
                    use_bias=False,
                    kernel_init=nn.initializers.orthogonal(2**0.5),
                    name="own_view",
                )(own_view)
                features = features[..., None, :] + own
            if index == last:
                for name, block in joined.items():
                    if block.ndim > features.ndim:
                        features = features[..., None, :]
                    if name == "mix_experts":
                        block = MixGate(name="mix_gate")(block)
                    features = features + nn.Dense(
                        size,
                        use_bias=False,
                        kernel_init=_JOINED_INITIALIZERS[name],
                        name=name,
                    )(block)
            features = nn.relu(features)
        return features


def _group_joined(
    pre_activation: Array,
    layer_owner: Tree,
    joined: Mapping[str, Array] | None,
    groups: Array,
) -> Array:
    """Add a grouped torso's joined terms, as MLPTorso does for shared weights."""
    joined = _checked_joined(joined)
    _require_joined(joined, layer_owner)
    for name, block in joined.items():
        if name not in layer_owner:
            if name == "handed":
                raise ValueError("This actor has no weight for handed actions")
            raise ValueError(f"This actor has no weight for the joined {name!r} input")
        pre_activation = pre_activation + _group_dense(block, layer_owner[name], groups)
    return pre_activation


def _flax_gru_step(
    cell: nn.GRUCell, carry: Array, inputs: tuple[Array, Array, Array]
) -> tuple[Array, Array]:
    """Apply one GRU step with Flax's GRUCell, resets first and padding kept.

    cell is the bound GRUCell; carry is float32 (...,H) memory before the step;
    inputs are the embedding (...,F), episode-reset flags and valid-decision
    flags (both Boolean (...)). A valid reset row starts from zero memory.
    Returns the next memory and the output, both (...,H): invalid rows keep
    their old memory and emit zero.
    """
    features, resets, valid = inputs
    before = jnp.where((resets & valid)[..., None], 0.0, carry)
    updated, output = cast(tuple[Array, Array], cell(before, features))
    return jnp.where(valid[..., None], updated, carry), jnp.where(
        valid[..., None], output, 0.0
    )


# Flax's own path: one GRUCell step a decision, scanned over leading T with the
# cell's parameters broadcast.
_flax_gru_scan = nn.scan(
    _flax_gru_step,
    variable_broadcast="params",
    in_axes=0,
    out_axes=0,
    split_rngs={"params": False},
)


def _gru_gates(h: Array, inward: Array, hidden: Array, hidden_bias: Array) -> Array:
    """Return a GRU's next memory from precomputed products, as Flax's GRUCell.

    Parameters
    ----------
    h : Array
        Float32 (...,H) memory before the step, after any reset.
    inward : Array
        Float32 (...,3H): the input times the reset, update and candidate
        input kernels, plus their input biases, in that order.
    hidden : Array
        Float32 (...,3H): h times the reset, update and candidate hidden
        kernels, in that order, with no bias.
    hidden_bias : Array
        Float32 (H,): the candidate's hidden bias (Flax's ``hn`` bias), which
        sits inside the reset gate's product.

    Returns
    -------
    Array
        Float32 (...,H): ``(1 - z) * n + z * h`` with ``r = sigmoid(...)``,
        ``z = sigmoid(...)`` and ``n = tanh(in + r * (hn h + hn bias))``.

    Notes
    -----
    Only the whole-sequence path (``_hoisted_gru_scan``) uses these equations; a
    one-step call keeps Flax's ``nn.GRUCell`` itself (``_flax_gru_step``). The tests
    that compare the two paths bind the equations to Flax's.
    """
    size = h.shape[-1]
    r = nn.sigmoid(inward[..., :size] + hidden[..., :size])
    z = nn.sigmoid(inward[..., size : 2 * size] + hidden[..., size : 2 * size])
    n = jnp.tanh(inward[..., 2 * size :] + r * (hidden[..., 2 * size :] + hidden_bias))
    return (1.0 - z) * n + z * h


def _hoisted_gru_scan(
    weights: Tree, carry: Array, inputs: tuple[Array, Array, Array]
) -> tuple[Array, Array]:
    """Run a GRU over a whole sequence: input products first, then the scan.

    Parameters
    ----------
    weights : PyTree
        One GRUCell's parameters as Flax stores them: ``ir``, ``iz`` and ``in``
        (kernel and bias), ``hr`` and ``hz`` (kernel), ``hn`` (kernel and bias).
    carry : Array
        Float32 (...,H) memory before the sequence.
    inputs : tuple[Array, Array, Array]
        Time-first embeddings float32 (T,...,F), episode-reset flags and
        valid-decision flags, both Boolean (T,...).

    Returns
    -------
    tuple[Array, Array]
        Final memory (...,H) and outputs (T,...,H), with _flax_gru_step's rules:
        resets before the weights, invalid rows keep memory and emit zero.

    Notes
    -----
    The input product of every step is one matrix product before the scan; the
    scan carries only the hidden product (unrolled four steps). That product is
    one extra float32 array of shape (T,...,3H) held for the whole sequence: for
    MAPPO's recurrent update, 32 steps x 512 games x 5 actors x 384, about 126
    MB before any minibatch split. The input biases are added inside each step,
    so their gradient is summed step by step, as in _flax_gru_scan, rather than
    in one sum over every row. Each scan step is wrapped in ``jax.checkpoint``
    so backpropagation recomputes gate intermediates instead of holding every
    time step in memory. Equal to _flax_gru_scan up to float rounding, not bit
    for bit.
    """
    features, resets, valid = inputs
    input_kernels = jnp.concatenate(
        [weights[k]["kernel"] for k in ("ir", "iz", "in")], axis=1
    )
    input_biases = jnp.concatenate([weights[k]["bias"] for k in ("ir", "iz", "in")])
    hidden_kernels = jnp.concatenate(
        [weights[k]["kernel"] for k in ("hr", "hz", "hn")], axis=1
    )
    products = features @ input_kernels

    def step(old: Array, row: tuple[Array, Array, Array]) -> tuple[Array, Array]:
        """Advance every memory row by one decision, rematerializing gates."""
        product, reset, keep = row
        h = jnp.where((reset & keep)[..., None], 0.0, old)
        new = _gru_gates(
            h, product + input_biases, h @ hidden_kernels, weights["hn"]["bias"]
        )
        return jnp.where(keep[..., None], new, old), jnp.where(
            keep[..., None], new, 0.0
        )

    checkpointed = cast(
        Callable[[Array, tuple[Array, Array, Array]], tuple[Array, Array]],
        jax.checkpoint(step),
    )
    return jax.lax.scan(checkpointed, carry, (products, resets, valid), unroll=4)


def _joint_hoisted_gru_scan(
    actor_weights: Tree,
    critic_weights: Tree,
    actor_carry: Array,
    critic_carry: Array,
    actor_features: Array,
    critic_features: Array,
    resets: Array,
    valid: Array,
) -> tuple[Array, Array]:
    """Run actor and critic sequence GRUs in one checkpointed batched scan.

    Parameters
    ----------
    actor_weights, critic_weights : PyTree
        Flax ``GRUCell`` parameter mappings (``ir``, ``iz``, ``in``, ``hr``,
        ``hz``, ``hn``) for the recurrent actor and critic. Both cells must
        have the same hidden width ``H``.
    actor_carry, critic_carry : Array
        Float32 ``(..., H)`` initial memories before the sequence.
    actor_features, critic_features : Array
        Float32 ``(T, ..., F)`` pre-GRU embeddings for the actor and critic,
        sharing leading sequence and batch axes.
    resets, valid : Array
        Boolean ``(T, ...)`` episode-start and valid-decision masks shared by
        both networks.

    Returns
    -------
    tuple[Array, Array]
        Actor and critic post-GRU sequence outputs, each float32 ``(T, ..., H)``.
        Invalid rows emit zero and keep their prior carry, matching
        ``_hoisted_gru_scan``.

    Notes
    -----
    Stacking the actor and critic along a leading axis of 2 replaces two
    separate scans with one batched hidden-product scan whose gates fuse into
    one kernel. Input biases are folded into the pre-scan input products, and
    each scan step is wrapped in ``jax.checkpoint`` so backpropagation
    recomputes gate intermediates instead of holding every time step in memory.
    Pure JAX; inputs are unchanged.
    """
    actor_ik = jnp.concatenate(
        [actor_weights[k]["kernel"] for k in ("ir", "iz", "in")], axis=1
    )
    actor_ib = jnp.concatenate([actor_weights[k]["bias"] for k in ("ir", "iz", "in")])
    critic_ik = jnp.concatenate(
        [critic_weights[k]["kernel"] for k in ("ir", "iz", "in")], axis=1
    )
    critic_ib = jnp.concatenate([critic_weights[k]["bias"] for k in ("ir", "iz", "in")])
    products = jnp.stack(
        [
            actor_features @ actor_ik + actor_ib,
            critic_features @ critic_ik + critic_ib,
        ],
        axis=1,
    )
    carry = jnp.stack([actor_carry, critic_carry], axis=0)
    hidden_kernels = jnp.stack(
        [
            jnp.concatenate(
                [actor_weights[k]["kernel"] for k in ("hr", "hz", "hn")], axis=1
            ),
            jnp.concatenate(
                [critic_weights[k]["kernel"] for k in ("hr", "hz", "hn")], axis=1
            ),
        ],
        axis=0,
    )
    hn_bias = jnp.stack(
        [actor_weights["hn"]["bias"], critic_weights["hn"]["bias"]], axis=0
    ).reshape((2, *(1,) * (actor_carry.ndim - 1), actor_carry.shape[-1]))

    def step(old: Array, row: tuple[Array, Array, Array]) -> tuple[Array, Array]:
        """Advance actor and critic memory rows together for one decision."""
        product, reset, keep = row
        h = jnp.where((reset & keep)[None, ..., None], 0.0, old)
        hh = jnp.einsum("k...i,kij->k...j", h, hidden_kernels)
        new = _gru_gates(h, product, hh, hn_bias)
        return jnp.where(keep[None, ..., None], new, old), jnp.where(
            keep[None, ..., None], new, 0.0
        )

    checkpointed = cast(
        Callable[[Array, tuple[Array, Array, Array]], tuple[Array, Array]],
        jax.checkpoint(step),
    )
    _, outputs = jax.lax.scan(checkpointed, carry, (products, resets, valid), unroll=4)
    return outputs[:, 0], outputs[:, 1]


def _scanned_gru(
    module: nn.Module, size: int, carry: Array, inputs: tuple[Array, Array, Array]
) -> tuple[Array, Array]:
    """Run the GRU named ``GRUCell_1`` of a compact module over time-first rows.

    module is the calling module (ScannedRNN or QMIX's QMIXScannedGRU), inside
    its compact method; size is the memory width. One step (play, validation,
    tournaments, collection) and initialization run Flax's GRUCell one step at
    a time through _flax_gru_scan; a longer sequence (a learner's update) runs
    _hoisted_gru_scan on the same parameters.
    """
    if inputs[0].shape[0] > 1 and not module.is_initializing():
        return _hoisted_gru_scan(module.variables["params"]["GRUCell_1"], carry, inputs)
    return _flax_gru_scan(nn.GRUCell(features=size, name="GRUCell_1"), carry, inputs)


class ScannedRNN(nn.Module):
    """Carry independent actor rows through time using the donor GRU defaults.

    Parameters are broadcast across time. Each input row is (embedding, reset,
    valid), shaped (E,5,128), (E,5) and (E,5), with leading T. Reset happens
    before the cell; invalid rows preserve memory. No parameter RNG is split
    across time. Fresh carries are zero. The cell keeps Mava's parameter name,
    ``GRUCell_1``, so matched keys preserve initialization.
    """

    @nn.compact
    def __call__(
        self, carry: Array, inputs: tuple[Array, Array, Array]
    ) -> tuple[Array, Array]:
        """Apply the GRU to every step, with resets before the cell and padding kept.

        Parameters
        ----------
        carry : Array
            Float32 (E,5,128) memory immediately before the first step.
        inputs : tuple[Array, Array, Array]
            Embeddings float32 (T,E,5,128), episode-reset flags bool (T,E,5),
            and valid-decision flags bool (T,E,5), in that order.

        Returns
        -------
        tuple[Array, Array]
            Final memory float32 (E,5,128) and cell outputs float32
            (T,E,5,128). Invalid rows retain their old memory and emit zero
            output. Valid reset rows start from zero memory before processing
            their embedding.

        Notes
        -----
        T of one runs Flax's GRUCell step. T above one computes every step's
        input product in one matrix product before the scan: equal to Flax's
        stepwise form up to float rounding, so a learner's update may differ
        from it in the last bits.
        """
        return _scanned_gru(self, HIDDEN_SIZE, carry, inputs)


class DiscreteActionHead(nn.Module):
    """Map donor embeddings to 198 raw logits with orthogonal gain 0.01."""

    @nn.compact
    def __call__(self, features: Array) -> Array:
        """Produce one raw score per categorical action.

        Parameters
        ----------
        features : Array
            Float32 (...,128) post-GRU embeddings.

        Returns
        -------
        Array
            Float32 (...,198) logits. These are scores, not probabilities;
            the separate action helpers apply exact legality and sampling.
        """
        return nn.Dense(NUM_ACTIONS, kernel_init=nn.initializers.orthogonal(0.01))(
            features
        )


class RecurrentActor(nn.Module):
    """Apply the donor actor with separate per-actor memory and raw logits.

    Features are permitted float32 (T,E,5,F); carry is (E,5,128). Reset/valid
    masks are bool (T,E,5). The ordinary F is 5165; fixed-input reference tests
    can initialize the same network with another F. Parameters encode that F.
    No critic state or other actor's private row enters a row's calculation.

    input_scale is a fixed positive finite real multiplier, default 1.0, applied
    to every feature before the first Dense layer. It changes neither parameter
    shapes nor raw input schemas. Pass the training setting when loading weights.
    """

    input_scale: float = 1.0
    hypermarl: HyperMARLConfig | None = None

    @nn.compact
    def __call__(
        self,
        carry: Array,
        features: Array,
        resets: Array,
        valid: Array,
        *,
        actor_group: Array | None = None,
        handed: Array | None = None,
        joined: Mapping[str, Array] | None = None,
        class_ids: Array | None = None,
        return_trunk: bool = False,
        uniform_check: Array | None = None,
        uniform_slot_classes: Array | None = None,
    ) -> tuple[Array, Array] | tuple[Array, Array, Array]:
        """Read permitted feature sequences with independent actor memory.

        Parameters
        ----------
        carry : Array
            Float32 (E,5,128) memory immediately before the sequence.
        features : Array
            Float32 (T,E,5,F) encoded actor inputs.
        resets : Array
            Boolean (T,E,5) true only when a new episode starts before a decision.
        valid : Array
            Boolean (T,E,5) valid decisions. Invalid rows retain prior memory.
        actor_group : Array or None, default=None
            Optional int32 (T,E,5) group IDs 0..4 for grouped parameter sharing.
        handed : Array or None, default=None
            Optional float32 (T,E,5,K) current-action oracle block, equivalent
            to ``joined={"handed": handed}``; enters after the GRU only.
        joined : mapping of str to Array, or None, default=None
            Optional float32 (T,E,5,K) blocks by name joining after the GRU.
        class_ids : Array or None, default=None
            Optional int32 (T,E,5) class indices 0..4 required when ``hypermarl``
            is enabled.
        uniform_check : Array or None, default=None
            Optional unbatched boolean scalar computed outside ``jax.vmap``
            indicating batch-uniform per-slot class order for HyperMARL.
        uniform_slot_classes : Array or None, default=None
            Optional unbatched int32 ``(5,)`` per-slot class indices paired
            with ``uniform_check``.
        return_trunk : bool, default=False
            When True, also return the post-GRU hidden sequence ``(T,E,5,128)``
            before ``post_torso`` (used by ``aux-PPO`` during training).
        uniform_check : Array or None, default=None
            Optional unbatched boolean scalar computed outside ``jax.vmap``
            indicating batch-uniform per-slot class order for HyperMARL.
        uniform_slot_classes : Array or None, default=None
            Optional unbatched int32 ``(5,)`` per-slot class indices paired
            with ``uniform_check``.

        Returns
        -------
        tuple[Array, Array] or tuple[Array, Array, Array]
            ``(carry, logits)``, or ``(carry, logits, trunk_h)`` when
            ``return_trunk=True``.
        """
        joined = _merge_joined(joined, handed)
        scale = _input_scale(self.input_scale)
        if scale != 1.0:
            features = features * scale
        if actor_group is not None:
            params = self.variables["params"]
            x = nn.relu(
                _group_dense(features, params["pre_torso"]["Dense_0"], actor_group)
            )
            carry, embedding = _group_gru(
                params["ScannedRNN_0"]["GRUCell_1"],
                carry,
                x,
                resets,
                valid,
                actor_group,
            )
            x = nn.relu(
                _group_joined(
                    _group_dense(
                        embedding, params["post_torso"]["Dense_0"], actor_group
                    ),
                    params["post_torso"],
                    joined,
                    actor_group,
                )
            )
            logits = _group_dense(x, params["action_head"]["Dense_0"], actor_group)
            return (carry, logits, embedding) if return_trunk else (carry, logits)
        active_hyper = (
            self.hypermarl
            if (self.hypermarl is not None and self.hypermarl.enabled)
            else None
        )
        if active_hyper is not None and active_hyper.strip_slices:
            features = strip_identity_columns(features, active_hyper.strip_slices)
        embedding = MLPTorso(name="pre_torso")(features)
        carry, trunk = ScannedRNN()(carry, (embedding, resets, valid))
        if active_hyper is not None:
            if class_ids is None:
                raise ValueError("HyperMARL actor requires int32 class_ids")
            post_in = trunk
            if joined:
                extra = [joined[name] for name in sorted(joined)]
                post_in = jnp.concatenate((post_in, *extra), axis=-1)
            caps = (
                encode_class_capabilities().astype(post_in.dtype)
                if active_hyper.capability_mode == "fixed"
                else None
            )
            logits = cast(
                Array,
                HyperMARLHead(
                    output_dims=(
                        (post_in.shape[-1], HIDDEN_SIZE),
                        (HIDDEN_SIZE, NUM_ACTIONS),
                    ),
                    hypernet_type="actor",
                    hypernet_hidden_dims=active_hyper.hypernet_hidden_dims,
                    init_scale=active_hyper.init_scale,
                    use_bias=active_hyper.use_bias,
                    capability_mode=active_hyper.capability_mode,
                    embedding_dim=active_hyper.embedding_dim,
                    num_embeddings=5
                    if active_hyper.capability_mode == "learned_embeddings"
                    else None,
                    name="hyper_head",
                )(
                    post_in,
                    caps,
                    class_ids,
                    uniform_check=uniform_check,
                    uniform_slot_classes=uniform_slot_classes,
                ),
            )
            return (carry, logits, trunk) if return_trunk else (carry, logits)
        post = MLPTorso(name="post_torso")(trunk, joined=joined)
        logits = DiscreteActionHead(name="action_head")(post)
        return (carry, logits, trunk) if return_trunk else (carry, logits)


def _tarmac_attention(
    query: Array, key: Array, value: Array, senders: Array, *, mean: bool
) -> Array:
    """Return each receiver's message for one TarMAC round (the paper's equation 2).

    Parameters
    ----------
    query, key : Array
        Float32 (...,5,16): each actor's query and key for this round.
    value : Array
        Float32 (...,5,32): each actor's value for this round.
    senders : Array
        Bool (...,5,5) [receiver, sender]: True where the receiver hears the
        sender, its own message included.
    mean : bool
        True weights every heard sender equally (the paper's no-attention
        control); False uses softmax(q_i . k_j / 4) over heard senders.

    Returns
    -------
    Array
        Float32 (...,5,32): c_i = sum_j a_ij v_j. A receiver that hears no
        sender reads zeros.

    Notes
    -----
    Unheard senders get a large negative finite score (_MASKED_SCORE, -1e9)
    and a second mask after the softmax (the double-where pattern), so the
    value and the gradient stay finite when nobody is heard. Pure JAX.
    """
    if mean:
        scores = jnp.zeros(senders.shape, jnp.float32)
    else:
        scores = jnp.einsum("...if,...jf->...ij", query, key) / jnp.sqrt(
            jnp.float32(TARMAC_KEY_SIZE)
        )
    weights = jax.nn.softmax(jnp.where(senders, scores, _MASKED_SCORE), axis=-1)
    weights = jnp.where(senders, weights, 0.0)
    return jnp.einsum("...ij,...jf->...if", weights, value)


class TarMACRNN(nn.Module):
    """Carry a team's five memories through time with one or two message rounds.

    TarMAC's step (Das et al., ICML 2019). On each tick, every actor's memory
    h from the end of its last decision gives a 16-float key k, a 32-float
    value v and a 16-float query q (Dense layers named "key", "value" and
    "query"). Receiver i attends softmax(q_i . k_j / 4) over its valid senders
    j, its own last-tick message included (the paper's equation 2), and reads
    c_i = sum_j a_ij v_j. With rounds 2, the paper's equation 4 gives each
    actor h'_i = tanh(W [c_i, h_i]) (Dense "round", no bias), and h' makes a
    second round's keys, values and queries with the same three layers; its
    c_i is the message read. The GRU then reads the 128-value embedding joined
    with c_i (160 values). Both rounds use only last-tick memories and this
    tick's sender mask, which holds only public team facts (who is present and
    alive), so a message sent at tick t-1 is read at tick t and never within
    the tick it was sent.
    messages is "attention", "mean" (every valid sender weighted equally) or
    "blocked" (every sender masked), in every round. Reset and padding rules
    follow ScannedRNN: reset before the cell, invalid rows keep their memory
    and emit zero.
    """

    messages: str = "attention"
    rounds: int = 1

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(
        self, carry: Array, inputs: tuple[Array, Array, Array, Array]
    ) -> tuple[Array, Array]:
        """Apply one tick: read last-tick messages, then one GRU step.

        Parameters
        ----------
        carry : Array
            Float32 (E,5,128) team memory just before this decision; row j is
            sender j's memory at the end of its last decision.
        inputs : tuple[Array, Array, Array, Array]
            Embeddings float32 (E,5,128), episode-reset flags bool (E,5),
            valid-decision flags bool (E,5) and the sender mask bool (E,5,5),
            in that order. senders[e, i, j] is True when receiver i may read
            sender j's message this tick (``tarmac_sender_mask``). The scan
            wrapper supplies these rows from time-first arrays.

        Returns
        -------
        tuple[Array, Array]
            Next memory and cell output, both float32 (E,5,128). A receiver
            with no valid sender reads an all-zero message. Invalid rows keep
            their old memory and emit zero; valid reset rows start from zero
            memory before the cell.

        Notes
        -----
        Masked scores use a large finite fill and a second mask after the
        softmax (the double-where pattern), so the value and the gradient
        stay finite when a receiver has no valid sender, as on every game's
        first tick.
        """
        features, resets, valid, senders = inputs
        messages = tarmac_messages(self.messages)
        rounds = tarmac_message_rounds(self.rounds)
        if messages == "blocked":
            senders = jnp.zeros_like(senders)
        key_layer = nn.Dense(TARMAC_KEY_SIZE, name="key")
        value_layer = nn.Dense(TARMAC_VALUE_SIZE, name="value")
        query_layer = nn.Dense(TARMAC_KEY_SIZE, name="query")

        def read(state: Array) -> Array:
            """Return each receiver's (E,5,32) message for one round from state."""
            key, value = key_layer(state), value_layer(state)
            return _tarmac_attention(
                query_layer(state), key, value, senders, mean=messages == "mean"
            )

        message = read(carry)
        if rounds == 2:
            joined = jnp.concatenate([message, carry], axis=-1)
            message = read(
                jnp.tanh(nn.Dense(HIDDEN_SIZE, use_bias=False, name="round")(joined))
            )
        before = jnp.where((resets & valid)[..., None], 0.0, carry)
        # Named as ScannedRNN's cell so the two actors' trees read alike. Its
        # input kernels are 160 wide, so MAPPO's GRU weights do not load here.
        updated, output = cast(
            tuple[Array, Array],
            nn.GRUCell(features=HIDDEN_SIZE, name="GRUCell_1")(
                before, jnp.concatenate([features, message], axis=-1)
            ),
        )
        return jnp.where(valid[..., None], updated, carry), jnp.where(
            valid[..., None], output, 0.0
        )


class TarMACActor(nn.Module):
    """Apply TarMAC's actor: recurrent MAPPO's actor with teammate messages.

    Features are permitted float32 (T,E,5,F), carry (E,5,128), reset and
    valid masks bool (T,E,5) and the sender mask bool (T,E,5,5). The layers
    are recurrent MAPPO's (pre-torso, GRU, post-torso, 198-way head) with the
    GRU's input widened by the 32-float message (``TarMACRNN``): about 20,500
    more weights, and 20,480 more with rounds 2. One shared network for all
    five actors (parameter sharing "all" only). A message is a channel, not
    sight: it ignores the sensor limits in ``source_availability``, as rule 6
    ("Only What Your Team Sees") allows, since teammates may share anything their
    team can see. Messages arrive on the next tick, so no actor reads another's
    current view. input_scale and messages are fixed settings, as in
    RecurrentActor and PPOConfig; rounds (1 or 2) must match the variables,
    which code holding weights reads with ``_tarmac_rounds``.
    """

    input_scale: float = 1.0
    messages: str = "attention"
    rounds: int = 1

    @nn.compact
    def __call__(
        self,
        carry: Array,
        features: Array,
        resets: Array,
        valid: Array,
        senders: Array,
        handed: Array | None = None,
        *,
        joined: Mapping[str, Array] | None = None,
    ) -> tuple[Array, Array]:
        """Read permitted feature sequences and last-tick teammate messages.

        Parameters
        ----------
        carry : Array
            Float32 (E,5,128) team memory immediately before the sequence.
        features : Array
            Float32 (T,E,5,F) encoded actor inputs, F normally
            ACTOR_FEATURE_SIZE.
        resets, valid : Array
            Boolean (T,E,5) episode starts before a decision and valid
            decisions; invalid rows keep their memory.
        senders : Array
            Boolean (T,E,5,5) sender masks, [receiver, sender], from
            ``tarmac_sender_mask`` at play and from the stored batch in the
            update.
        handed : Array or None, default=None
            Optional float32 (T,E,5,K) current-action oracle block, equivalent
            to ``joined={"handed": handed}``; enters at the post-memory layer
            only.
        joined : mapping of str to Array, or None, default=None
            Optional float32 (T,E,5,K) blocks by name (see MLPTorso). They enter
            after the memory and message rounds, at the post-memory layer only.

        Returns
        -------
        tuple[Array, Array]
            Final float32 (E,5,128) memory and float32 (T,E,5,198) raw logits.
            Ignore logits of invalid rows. No action is sampled here.

        Raises
        ------
        ValueError
            input_scale, messages or rounds is invalid, before any numerical
            work; or joined does not match the weights the variables hold.

        Notes
        -----
        Pure Flax; works inside jit. Reads no critic state.
        """
        joined = _merge_joined(joined, handed)
        scale = _input_scale(self.input_scale)
        if scale != 1.0:
            features = features * scale
        embedding = MLPTorso(name="pre_torso")(features)
        carry, embedding = TarMACRNN(messages=self.messages, rounds=self.rounds)(
            carry, (embedding, resets, valid, senders)
        )
        embedding = MLPTorso(name="post_torso")(embedding, joined=joined)
        return carry, DiscreteActionHead(name="action_head")(embedding)


def _tarmac_rounds(variables: Tree) -> int:
    """Return how many message rounds a TarMAC actor's weights were built for.

    Parameters
    ----------
    variables : PyTree
        TarMACActor variables, as initialize_ppo makes them and checkpoints
        restore them.

    Returns
    -------
    int
        2 when the weights hold the second round's layer ("round" in
        TarMACRNN), else 1. Apply paths read the count here; saved actors
        also record it, and every export and load checks that record against
        the weights' layout.

    Notes
    -----
    Reads only the tree's structure, so it works on the host and under jit. A
    tree without TarMAC's cell reads 1, so layout checks report it.
    """
    cell = variables.get("params", {}).get("TarMACRNN_0", {})
    return 2 if "round" in cell else 1


def tarmac_sender_mask(inputs: SystemInput) -> Array:
    """Return which teammates each actor may hear this tick: (B,5,5) [i, j].

    Parameters
    ----------
    inputs : SystemInput
        One team's same-tick System inputs with leading B.

    Returns
    -------
    Array
        Boolean (B,5,5): True when receiver i may read sender j's message,
        which j sent at the end of its last decision. Sender j is left out
        when it is an inactive roster slot (active_mask), a slot this System
        does not control (controlled_mask; None means every active slot), dead
        in receiver i's own public flags
        (``observation.spawn_lifecycle.alive_mask_by_agent_by_team[:, i, 0,
        j]``: own team first, team slot j, which survive occlusion and the
        receiver's own death and are not reflected by the spawn frame), or
        when the game starts this tick. A living sender out of sight stays
        valid: a message is a channel, not sight. A dead receiver still hears
        its living teammates, as it already receives their shared sight. The
        receiver's own last-tick message is in the set when it is valid.

    Notes
    -----
    Pure JAX; inputs are unchanged. The hook returns this mask in its learning
    outputs, and the update reads that stored copy, so replay matches play.
    """
    sending = inputs.active_mask
    if inputs.controlled_mask is not None:
        sending = sending & inputs.controlled_mask
    alive = inputs.actors.observation.spawn_lifecycle.alive_mask_by_agent_by_team
    return (
        sending[:, None, :] & alive[:, :, 0, :] & ~inputs.episode_start[:, None, None]
    )


class RecurrentValueNet(nn.Module):
    """Apply the separate donor critic to physical or permitted local features.

    Carry and masks follow RecurrentActor. Features use (T,E,5,F), normally a
    temporary broadcast of one physical view per game for MAPPO (920 values in
    Team Deathmatch, 973 in other modes), or
    each actor's 5165-value permitted view for IPPO. An agent-specific MAPPO
    critic (PPOConfig.agent_specific_state) reads both: the physical view and,
    through own_view, each actor's own permitted view. Output values
    have shape (T,E,5). This module is never part of the actor-producing System.
    input_scale is a fixed positive finite real multiplier, default 1.0, applied
    before the first Dense layer. Use the same setting as the paired actor.
    """

    input_scale: float = 1.0
    hypermarl: HyperMARLConfig | None = None

    @nn.compact
    def __call__(
        self,
        carry: Array,
        features: Array,
        resets: Array,
        valid: Array,
        own_view: Array | None = None,
        joined: Mapping[str, Array] | None = None,
        *,
        class_ids: Array | None = None,
        uniform_check: Array | None = None,
        uniform_slot_classes: Array | None = None,
    ) -> tuple[Array, Array]:
        """Read a training-only feature sequence with separate critic memory.

        Parameters
        ----------
        carry : Array
            Float32 (E,5,128) critic memory before the sequence.
        features : Array
            Float32 (T,E,5,F) critic features (or (T,E,F) with ``own_view``).
        resets, valid : Array
            Boolean (T,E,5) episode-start and valid-decision flags.
        own_view : Array or None, default=None
            Optional float32 (T,E,5,5165) agent-specific permitted actor view.
        joined : mapping of str to Array, or None, default=None
            Optional float32 (T,E,5,K) blocks by name joining after the GRU.
        class_ids : Array or None, default=None
            Optional int32 (T,E,5) class indices 0..4 required when ``hypermarl``
            is enabled.
        uniform_check : Array or None, default=None
            Optional unbatched boolean scalar computed outside ``jax.vmap``
            indicating batch-uniform per-slot class order for HyperMARL.
        uniform_slot_classes : Array or None, default=None
            Optional unbatched int32 ``(5,)`` per-slot class indices paired
            with ``uniform_check``.

        Returns
        -------
        tuple[Array, Array]
            Final float32 (E,5,128) critic memory and float32 (T,E,5) predicted
            values in network units.
        """
        scale = _input_scale(self.input_scale)
        if scale != 1.0:
            features = features * scale
            own_view = None if own_view is None else own_view * scale
        active_hyper = (
            self.hypermarl
            if (self.hypermarl is not None and self.hypermarl.enabled)
            else None
        )
        if active_hyper is not None and active_hyper.strip_slices:
            if features.shape[-1] == ACTOR_FEATURE_SIZE:
                features = strip_identity_columns(features, active_hyper.strip_slices)
            if own_view is not None and own_view.shape[-1] == ACTOR_FEATURE_SIZE:
                own_view = strip_identity_columns(own_view, active_hyper.strip_slices)
        embedding = MLPTorso(name="pre_torso")(features, own_view)
        carry, embedding = ScannedRNN()(carry, (embedding, resets, valid))
        if active_hyper is not None:
            if class_ids is None:
                raise ValueError("HyperMARL critic requires int32 class_ids")
            post_in = embedding
            if joined:
                extra = [joined[name] for name in sorted(joined)]
                post_in = jnp.concatenate((post_in, *extra), axis=-1)
            caps = (
                encode_class_capabilities().astype(post_in.dtype)
                if active_hyper.capability_mode == "fixed"
                else None
            )
            values = cast(
                Array,
                HyperMARLHead(
                    output_dims=((post_in.shape[-1], HIDDEN_SIZE), (HIDDEN_SIZE, 1)),
                    hypernet_type="critic",
                    hypernet_hidden_dims=active_hyper.hypernet_hidden_dims,
                    init_scale=active_hyper.init_scale,
                    use_bias=active_hyper.use_bias,
                    capability_mode=active_hyper.capability_mode,
                    embedding_dim=active_hyper.embedding_dim,
                    num_embeddings=5
                    if active_hyper.capability_mode == "learned_embeddings"
                    else None,
                    name="hyper_head",
                )(
                    post_in,
                    caps,
                    class_ids,
                    uniform_check=uniform_check,
                    uniform_slot_classes=uniform_slot_classes,
                ),
            )
            return carry, values[..., 0]
        embedding = MLPTorso(name="post_torso")(embedding, joined=joined)
        values = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(embedding)
        return carry, values[..., 0]


class FeedForwardActor(nn.Module):
    """Map permitted feature rows to logits using two 128-wide ReLU layers.

    Parameters are shared across actor rows, without pooling inputs or memory.
    input_scale defaults to 1.0 and is applied once before the first Dense layer.
    The donor torso and action-head parameter names and initialization are kept.
    """

    input_scale: float = 1.0

    @nn.compact
    def __call__(
        self,
        features: Array,
        *,
        actor_group: Array | None = None,
        handed: Array | None = None,
        joined: Mapping[str, Array] | None = None,
    ) -> Array:
        """Return float32 (...,198) logits for float32 (...,F) permitted inputs.

        Parameters
        ----------
        features : Array
            Float32 (...,F) encoded actor inputs.
        actor_group : Array or None, default=None
            Optional int32 (...) group IDs 0..4 for grouped parameter sharing.
        handed : Array or None, default=None
            Optional float32 (...,K) current-action oracle block, equivalent to
            ``joined={"handed": handed}``; enters at the second torso layer.
        joined : mapping of str to Array, or None, default=None
            Optional float32 (...,K) blocks by name (see MLPTorso).

        Returns
        -------
        Array
            Float32 (...,198) raw action logits.
        """
        joined = _merge_joined(joined, handed)
        scale = _input_scale(self.input_scale)
        if scale != 1.0:
            features = features * scale
        if actor_group is not None:
            params = self.variables["params"]
            x = features
            for index in range(2):
                x = _group_dense(x, params["torso"][f"Dense_{index}"], actor_group)
                if index == 1:
                    x = _group_joined(x, params["torso"], joined, actor_group)
                x = nn.relu(x)
            return _group_dense(x, params["action_head"]["Dense_0"], actor_group)
        embedding = MLPTorso((HIDDEN_SIZE, HIDDEN_SIZE), name="torso")(
            features, joined=joined
        )
        return DiscreteActionHead(name="action_head")(embedding)


class FeedForwardValueNet(nn.Module):
    """Value independent rows using two 128-wide ReLU layers and no memory.

    MAPPO supplies its physical view; IPPO supplies each actor's permitted view.
    input_scale defaults to 1.0 and is applied once before the first Dense layer.
    This training-only network never forms part of an actor System.
    """

    input_scale: float = 1.0

    @nn.compact
    def __call__(
        self,
        features: Array,
        own_view: Array | None = None,
        joined: Mapping[str, Array] | None = None,
    ) -> Array:
        """Return float32 (...) values for float32 (...,F) critic feature rows."""
        scale = _input_scale(self.input_scale)
        if scale != 1.0:
            features = features * scale
            own_view = None if own_view is None else own_view * scale
        embedding = MLPTorso((HIDDEN_SIZE, HIDDEN_SIZE), name="torso")(
            features, own_view, joined=joined
        )
        return nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(embedding)[
            ..., 0
        ]


def _batch_actor_groups(
    sharing: str, groups: Array | None, shape: tuple[int, ...]
) -> Array | None:
    """Resolve optional encoded-batch ownership without reading encoded features.

    all returns None, preserving the shared path. none can derive physical slots;
    class requires caller-supplied raw class groups. Supplied groups must be
    int32 with the actor-row shape and values 0..4 (values are a precondition).
    """
    if sharing == "all":
        return None
    if groups is None:
        if sharing == "class":
            raise ValueError("Class sharing requires actor_group from raw actor inputs")
        return jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), shape)
    if groups.shape != shape or groups.dtype != jnp.int32:
        raise ValueError("actor_group must be int32 with the actor row shape")
    return groups


def _actor_group_presence(groups: Array, eligible: Array) -> Array:
    """Return five bool flags for parameter groups with at least one loss term."""
    return (
        jax.ops.segment_sum(
            eligible.reshape(-1).astype(jnp.int32), groups.reshape(-1), num_segments=5
        )
        > 0
    )


def _update_actor_groups(
    params: Tree,
    state: Tree,
    grads: Tree,
    present: Array,
    optimizer: optax.GradientTransformation,
) -> tuple[Tree, Tree]:
    """Apply independent complete optimizers only to eligible actor groups.

    Parameter, gradient and optimizer leaves carry a leading axis of five;
    present is bool (5,). The optimizer owns each group's clipping, moments and
    counts. An absent group retains every leaf exactly. This function does not
    change a joint loss, its normalization, or any run-wide clock.
    """

    def one(
        parameters: Tree, previous: Tree, gradient: Tree, eligible: Array
    ) -> tuple[Tree, Tree]:
        """Keep the full old group state when this batch supplies no loss term."""

        def update(_: None) -> tuple[Tree, Tree]:
            """Apply one group's already computed gradient with its own state."""
            delta, next_state = optimizer.update(gradient, previous, parameters)
            return optax.apply_updates(parameters, delta), next_state

        def keep(_: None) -> tuple[Tree, Tree]:
            """Return every old leaf without advancing the group's optimizer."""
            return parameters, previous

        return cast(tuple[Tree, Tree], jax.lax.cond(eligible, update, keep, None))

    return jax.vmap(one)(params, state, grads, present)


def _optimizers(
    config: PPOConfig,
) -> tuple[optax.GradientTransformation, optax.GradientTransformation]:
    """Create actor and critic clip-then-Adam transforms from static config.

    Return two Optax transformations in actor, critic order. Each uses its
    configured constant rate, gradient-norm limit and Adam epsilon. This creates
    no optimizer state and changes no parameters; callers initialize each state.
    """

    def make(rate: float) -> optax.GradientTransformation:
        """Use global norm clipping before constant-rate Adam for one network."""
        return optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(rate, eps=config.adam_epsilon),
        )

    return make(config.actor_lr), make(config.critic_lr)


def _zero_blocks(
    sizes: JoinedSizes | None, shape: tuple[int, ...]
) -> tuple[dict[str, Array] | None, dict[str, Array] | None]:
    """Return actor and critic zero blocks for initialization, or ``(None, None)``."""
    if sizes is None:
        return None, None
    return (
        {sizes.actor: jnp.zeros((*shape, sizes.actor_size))},
        {"agent_model": jnp.zeros((*shape, sizes.critic_size))},
    )


def _handed_blocks(block: Array | None) -> dict[str, Array] | None:
    """Name the current-action oracle's encoded block as a joined input, or None."""
    return None if block is None else {"handed": block}


def _model_blocks(output: Array | None, gated: bool = False) -> dict[str, Array] | None:
    """Name an agent model's output as a joined input (MIX's gated actors), or None."""
    if output is None:
        return None
    return {"mix_experts" if gated else "agent_model": output}


def initialize_ppo(
    key: Array,
    config: PPOConfig = DEFAULT_PPO_CONFIG,
    *,
    method: str = "mappo",
    training_state_schema: int = TRAINING_STATE_SCHEMA_VERSION,
    handed: bool = False,
    joined_sizes: JoinedSizes | None = None,
) -> PPOTrainState:
    """Initialize untrained BG-width actor/critic parameters and optimizers.

    Parameters
    ----------
    key : Array
        One fresh typed scalar Threefry key or legacy uint32 (2,) key. Legacy
        keys use JAX's configured default implementation, which must be Threefry.
    config : PPOConfig, default=DEFAULT_PPO_CONFIG
        Static optimizer and input-scale settings. The default uses the pinned
        donor settings. Scaling preserves the initialized parameter tree/bytes.
        TarMAC also reads messages, which changes no parameter shape.
        agent_specific_state True adds one critic weight, "own_view"
        (5165 x 128, bias-free), to the critic's first layer; False leaves the
        critic tree and its initial values exactly as before.
    method : {"mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac"}, \
default="mappo"
        Static network choice. IPPO uses local critic inputs; feedforward methods
        initialize two-layer models without recurrent parameters or memory.
        "tarmac" initializes TarMACActor (one shared network) and recurrent
        MAPPO's critic.
    training_state_schema : {2, 3}, default=TRAINING_STATE_SCHEMA_VERSION (2)
        The run's training-state schema, which sets a centralized critic's
        input width: 920 features for 2 (Team Deathmatch) and 973 for 3
        (``baselines.inputs.training_state_schema``). Methods with a local
        critic (IPPO, FF-IPPO) ignore it.
    handed : bool, default=False
        Keyword-only. True adds the actor weight that reads the current-action
        oracle's handed block ("handed" in the last torso layer, a bias-free
        220 x 128 kernel, per group under class or slot sharing), starting at
        exactly zero, so an oracle actor first acts as its control does; its
        optimizer state covers the weight. Such an actor must always be handed
        a block. False leaves every tree exactly as before.
    joined_sizes : JoinedSizes or None, default=None
        Keyword-only. Extra actor and critic post-GRU input widths appended
        when ``config.agent_model`` is active (for example POAM or MIX). None
        uses ordinary baseline widths.

    Returns
    -------
    PPOTrainState
        Independent actor/critic variable trees and separate initialized Adam
        states. Class and slot modes give actor parameters and every actor
        optimizer leaf a leading axis of five. The critic is unchanged.
        Widths match the actor encoder and selected critic input view.

    Raises
    ------
    ValueError
        The key does not use Threefry, the method is unsupported, the settings
        do not suit the method (``check_ppo_method_settings``) or
        training_state_schema is not 2 or 3.

    Notes
    -----
    This performs network initialization, including device work, but collects no
    experience, changes no supplied input and creates no files. The caller owns
    future random keys. Actor episode memory is initialized by the System; critic
    episode memory remains the learner's responsibility. Weights are untrained.
    """
    method = validate_ppo_method(method)
    check_ppo_method_settings(method, config)
    if str(jax.random.key_impl(key)) != "threefry2x32":
        raise ValueError("PPO initialization requires Threefry random keys.")
    actor_key, critic_key = jax.random.split(key)
    if training_state_schema not in TRAINING_STATE_FEATURE_SIZES:
        raise ValueError(
            f"Training state schema must be 2 or 3; received {training_state_schema!r}"
        )
    critic_width = (
        ACTOR_FEATURE_SIZE
        if uses_local_critic(method)
        else TRAINING_STATE_FEATURE_SIZES[training_state_schema]
    )
    active_hyper = (
        config.hypermarl
        if (config.hypermarl is not None and config.hypermarl.enabled)
        else None
    )
    if is_recurrent_method(method):
        memory = jnp.zeros((1, 5, HIDDEN_SIZE), jnp.float32)
        starts = jnp.zeros((1, 1, 5), jnp.bool_)
        valid = jnp.ones_like(starts)
        features = jnp.zeros((1, 1, 5, ACTOR_FEATURE_SIZE))
        output, critic_block = _zero_blocks(joined_sizes, (1, 1, 5))
        blocks = {
            **(
                _handed_blocks(jnp.zeros((1, 1, 5, _HANDED_WIDTH)) if handed else None)
                or {}
            ),
            **(output or {}),
        }
        dummy_classes = (
            jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), (1, 1, 5))
            if active_hyper is not None
            else None
        )
        if method == "tarmac":
            actor = TarMACActor(
                input_scale=config.input_scale,
                messages=config.messages,
                rounds=config.message_rounds,
            ).init(
                actor_key,
                memory,
                features,
                starts,
                valid,
                jnp.zeros((1, 1, 5, 5), jnp.bool_),
                joined=blocks or None,
            )
        else:
            actor_init = functools.partial(
                RecurrentActor(
                    input_scale=config.input_scale, hypermarl=active_hyper
                ).init,
                carry=memory,
                features=features,
                resets=starts,
                valid=valid,
                joined=blocks or None,
                class_ids=dummy_classes,
            )
            actor = (
                actor_init(actor_key)
                if config.parameter_sharing == "all"
                else jax.vmap(actor_init)(jax.random.split(actor_key, 5))
            )
        critic = RecurrentValueNet(
            input_scale=config.input_scale, hypermarl=active_hyper
        ).init(
            critic_key,
            memory,
            jnp.zeros(
                (1, 1, critic_width)
                if config.agent_specific_state
                else (1, 1, 5, critic_width)
            ),
            starts,
            valid,
            own_view=features if config.agent_specific_state else None,
            joined=critic_block,
            class_ids=dummy_classes,
        )
    else:
        output, critic_block = _zero_blocks(joined_sizes, (1, 5))
        ff_blocks = {
            **(
                _handed_blocks(jnp.zeros((1, 5, _HANDED_WIDTH)) if handed else None)
                or {}
            ),
            **(output or {}),
        }
        actor_init = functools.partial(
            FeedForwardActor(input_scale=config.input_scale).init,
            features=jnp.zeros((1, 5, ACTOR_FEATURE_SIZE)),
            joined=ff_blocks or None,
        )
        actor = (
            actor_init(actor_key)
            if config.parameter_sharing == "all"
            else jax.vmap(actor_init)(jax.random.split(actor_key, 5))
        )
        critic = FeedForwardValueNet(input_scale=config.input_scale).init(
            critic_key,
            jnp.zeros(
                (1, critic_width)
                if config.agent_specific_state
                else (1, 5, critic_width)
            ),
            own_view=(
                jnp.zeros((1, 5, ACTOR_FEATURE_SIZE))
                if config.agent_specific_state
                else None
            ),
            joined=critic_block,
        )
    actor_opt, critic_opt = _optimizers(config)
    aux_params: Tree = None
    aux_opt_state: Tree = None
    if config.aux_ppo is not None:
        aux_key = jax.random.fold_in(key, 0x41555850)
        aux_params = AuxPPODecoders(config.aux_ppo, MARL_BGS_SIZES).init(
            aux_key, HIDDEN_SIZE
        )
        aux_opt_state = actor_opt.init(aux_params)
    return PPOTrainState(
        actor,
        critic,
        actor_opt.init(actor)
        if config.parameter_sharing == "all"
        else jax.vmap(actor_opt.init)(actor),
        critic_opt.init(critic),
        _initial_value_norm() if config.value_normalization else None,
        aux_params,
        aux_opt_state,
    )


def _initial_actor_memory(variables: Tree, inputs: SystemInput, keys: Array) -> Array:
    """Create float32 zero memory with shape (B,5,128) from inputs.active_mask.

    variables and keys satisfy the M8 initializer signature and are unused.
    Every lane gets a fresh template; M8 selects the lanes requiring a reset.
    No actor call, action sample, host transfer or input change occurs.
    """
    del variables, keys
    return jnp.zeros((*inputs.active_mask.shape, HIDDEN_SIZE), jnp.float32)


def _apply_actor(
    variables: Tree,
    memory: Array,
    inputs: SystemInput,
    keys: Array,
    *,
    input_scale: float = 1.0,
    spawn_frame_index: int = 0,
) -> SystemOutput:
    """Apply the actor once using M8's paired current inputs and lane keys.

    Parameters
    ----------
    variables : PyTree
        Actor-only Flax variables; no critic parameters or optimizer state.
    memory : Array
        Float32 (B,5,128) actor memory before this decision.
    inputs : SystemInput
        Same-epoch permitted views, native action masks and lifecycle flags.
        Each actor keeps its separate information rights.
    keys : Array
        B independent Threefry lane keys, typed (B,) or legacy uint32 (B,2).
        Five actor streams are derived within each lane.
    input_scale : float, default=1.0
        Fixed positive finite feature multiplier from the actor's training
        settings. One keeps raw inputs. The System factory binds this setting.
    spawn_frame_index : int, default=0
        Position of the actor's training spawn frame in SPAWN_FRAMES: 0 is
        "world", 1 is "left". A number rather than the name, because M8
        records a System hook's numerical keyword defaults in its identity and
        skips text. "left" reflects flagged lanes' permitted view and move
        mask before the network, samples in that
        frame, and maps the chosen index back to world directions for both
        the returned actions and the learning outputs. "world" leaves the
        donor's program unchanged. The System factory binds this setting.

    Returns
    -------
    SystemOutput
        Native int32 (B,5) actions, next actor memory and PPOLearningOutputs
        from this same actor call. Invalid lanes retain memory; ignore their
        action and learning rows. No critic value or memory is returned.

    Raises
    ------
    TypeError, ValueError
        The input/action helper finds incompatible shapes or dtypes, or sampling
        keys do not use Threefry. Finite logits and nonempty legal masks remain
        caller preconditions; this function does not repair invalid inputs.

    Notes
    -----
    Pure device work supports jit/scan. Source rows and encoded features are
    temporary. M8 owns episode binding and selected memory resets. No input is
    changed, no extra actor call is made and no data is saved. In a reflected
    frame the obstacle partner decision is made once per lane from slot 0's
    table (team_obstacle_partners) and shared by the five actors; it is
    recomputed on every call, never cached.
    """
    actors, frame_mask = inputs.actors, inputs.action_mask
    flag: Array | None = None
    spawn_frame = SPAWN_FRAMES[spawn_frame_index]
    if spawn_frame != "world":
        flag = spawn_frame_flag(actors, spawn_frame)
        # The five actors of a lane share one map table: match obstacles once
        # per game rather than once per actor.
        actors, frame_mask = mirror_team_view(
            actors,
            frame_mask,
            flag,
            obstacle_partners=team_obstacle_partners(actors),
        )
    features = encode_actor_inputs(actors)
    valid = jnp.broadcast_to(inputs.valid[:, None], inputs.active_mask.shape)
    starts = jnp.broadcast_to(inputs.episode_start[:, None], inputs.active_mask.shape)
    memory, logits = cast(
        tuple[Array, Array],
        RecurrentActor(input_scale=input_scale).apply(
            variables, memory, features[None], starts[None], valid[None]
        ),
    )
    logits = logits[0]
    mask = categorical_action_mask(frame_mask)
    actor_keys = jax.vmap(functools.partial(jax.random.split, num=5))(keys)
    indices = sample_actions(logits, mask, actor_keys)
    if flag is None:
        return SystemOutput(
            decode_actions(indices),
            memory,
            learning_outputs=PPOLearningOutputs(
                indices, action_log_prob(logits, mask, indices)
            ),
        )
    # The probability belongs to the reflected frame the actor sampled in; the
    # index is mapped back so the game and the stored rows see world directions.
    log_prob = action_log_prob(logits, mask, indices)
    world = mirror_action_indices(indices, flag)
    return SystemOutput(
        decode_actions(world),
        memory,
        learning_outputs=PPOLearningOutputs(world, log_prob),
    )


class _ActorStep(NamedTuple):
    """One actor call's choices, next memory and full distribution (private).

    The System hooks return the indices, memory and learning values as a
    SystemOutput. The current-action oracle (training/_oracle.py) also reads
    ``probabilities``.

    Attributes
    ----------
    indices : Array
        Int32 (B,5) categorical indices 0..197 in world directions.
    memory : Tree
        The actor's next memory, in the calling hook's layout.
    log_prob : Array
        Float32 (B,5) log-probability of each index, in the frame the actor
        sampled in.
    probabilities : Array
        Float32 (B,5,198) masked distribution each index was drawn from, in world
        directions. Illegal actions have probability zero.
    learning_outputs : Tree
        Exactly the hook's own learning values (SystemOutput.learning_outputs):
        PPOLearningOutputs for the PPO family, with TarMAC's senders, PQN-VDN's
        memory record, or () for QMIX and the scripted bots. Default ().
    """

    indices: Array
    memory: Tree
    log_prob: Array
    probabilities: Array
    learning_outputs: Tree = ()


_ORACLE_STEP_MARKER = "_marl_bgs_oracle_step"


def _declare_oracle_step[Apply: Callable[..., object]](
    apply: Apply, step: Callable[..., _ActorStep]
) -> Apply:
    """Attach a System hook's current-action oracle step, keeping its identity.

    Parameters
    ----------
    apply : callable
        A built-in System apply hook. Its own code is never changed.
    step : callable
        The hook's private step with the hook's settings bound, called as
        ``step(variables, memory, inputs, keys, handed=None)``. With handed None
        it gives exactly the hook's actions, next memory and learning values
        (each pair is tested), and it also returns the distribution.

    Returns
    -------
    callable
        The same function object, now carrying the marker. Recorded method
        identity reads code, closure and defaults, not attributes, so saved
        identities do not change (as for ``_declare_lane_independent``). The
        marker stores the hook itself, so a wrapper that copies attributes but
        is a different object is not accepted (see ``oracle_step``).
    """
    setattr(apply, _ORACLE_STEP_MARKER, (apply, step))
    return apply


def oracle_step(apply: object) -> Callable[..., _ActorStep] | None:
    """Return a marked System hook's oracle step, or None for any other callable.

    The current-action oracle (training/_oracle.py) uses it to reach a fixed
    opponent's action probabilities, and refuses any hook without a step.
    """
    marker = cast(
        tuple[object, object] | None, getattr(apply, _ORACLE_STEP_MARKER, None)
    )
    if marker is None or marker[0] is not apply:
        return None
    return cast(Callable[..., _ActorStep], marker[1])


def _handed_features(
    handed: PreviousTimestepActionObservation | None, flag: Array | None
) -> Array | None:
    """Encode an oracle block in the actor's own frame, or return None.

    handed holds float32 rows with leading axes (B,5) in world directions, as the
    current-action oracle builds them; flag is the actor view's bool (B,5)
    spawn-frame flag, or None when the actor plays in world directions. The
    rows' move columns are mirrored exactly as the observation's last-tick rows.
    """
    if handed is None:
        return None
    if flag is not None:
        handed = _mirror_previous_actions(handed, flag)
    return _encode_handed_rows(handed)


def _sampled_step(
    logits: Array,
    mask: Array,
    keys: Array,
    flag: Array | None,
    memory: Tree,
    *,
    greedy: bool = False,
) -> _ActorStep:
    """Sample each actor's index from masked logits and keep its distribution.

    logits are float32 (B,5,198) in the frame the actor sampled in; mask is that
    frame's bool (B,5,198) categorical mask; keys are B lane keys, split into five actor
    streams as every PPO hook does; flag is the bool (B,5) spawn-frame flag, or
    None for world directions. greedy (default False) chooses each actor's most
    likely legal index (greedy_actions) instead of sampling, and then keys are
    unused. Indices and probabilities are returned in world directions; the
    log-probability stays in the sampling frame. The learning values are the PPO
    hooks' PPOLearningOutputs(world indices, log-probability).
    """
    if greedy:
        indices = greedy_actions(logits, mask)
    else:
        actor_keys = jax.vmap(functools.partial(jax.random.split, num=5))(keys)
        indices = sample_actions(logits, mask, actor_keys)
    # The probability belongs to the reflected frame the actor sampled in; the
    # index is mapped back so the game and the stored rows see world directions.
    log_prob = action_log_prob(logits, mask, indices)
    probabilities = jnp.exp(_log_probabilities(logits, mask))
    if flag is not None:
        indices = mirror_action_indices(indices, flag)
        probabilities = _world_probabilities(probabilities, flag)
    return _ActorStep(
        indices,
        memory,
        log_prob,
        probabilities,
        PPOLearningOutputs(indices, log_prob),
    )


def _world_probabilities(probabilities: Array, flag: Array) -> Array:
    """Map float32 (B,5,198) distributions from flagged views back to world directions.

    flag is the bool (B,5) spawn-frame flag. Mirroring swaps the East and West
    move families of the categorical index (mirror_action_indices), and it is
    its own inverse, so one reordering maps both ways. Unflagged rows are
    returned unchanged.
    """
    order = mirror_action_indices(
        jnp.arange(NUM_ACTIONS, dtype=jnp.int32), jnp.asarray(True)
    )
    return jnp.where(
        flag[..., None], jnp.take(probabilities, order, axis=-1), probabilities
    )


def _actor_step(  # pyright: ignore[reportUnusedFunction] - Used by the current-action oracle.
    variables: Tree,
    memory: Array,
    inputs: SystemInput,
    keys: Array,
    *,
    input_scale: float,
    spawn_frame_index: int,
    handed: PreviousTimestepActionObservation | None = None,
    greedy: bool = False,
) -> _ActorStep:
    """Run the shared recurrent actor once: _apply_actor's work, with its distribution.

    Arguments are _apply_actor's (see there). handed is the current-action
    oracle's optional rows (B,5,[5,part]) in world directions; they are mirrored
    with the actor's view and enter only the post-memory layer. None, which every
    ordinary System call uses, gives exactly _apply_actor's result. greedy
    (default False) picks each actor's most likely legal index instead of
    sampling (_sampled_step).
    """
    actors, frame_mask = inputs.actors, inputs.action_mask
    flag: Array | None = None
    spawn_frame = SPAWN_FRAMES[spawn_frame_index]
    if spawn_frame != "world":
        flag = spawn_frame_flag(actors, spawn_frame)
        # The five actors of a lane share one map table: match obstacles once
        # per game rather than once per actor.
        actors, frame_mask = mirror_team_view(
            actors,
            frame_mask,
            flag,
            obstacle_partners=team_obstacle_partners(actors),
        )
    features = encode_actor_inputs(actors)
    block = _handed_features(handed, flag)
    valid = jnp.broadcast_to(inputs.valid[:, None], inputs.active_mask.shape)
    starts = jnp.broadcast_to(inputs.episode_start[:, None], inputs.active_mask.shape)
    memory, logits = cast(
        tuple[Array, Array],
        RecurrentActor(input_scale=input_scale).apply(
            variables,
            memory,
            features[None],
            starts[None],
            valid[None],
            joined=_handed_blocks(None if block is None else block[None]),
        ),
    )
    return _sampled_step(
        logits[0],
        categorical_action_mask(frame_mask),
        keys,
        flag,
        memory,
        greedy=greedy,
    )


@functools.lru_cache(maxsize=16)
def _scaled_actor_apply(
    scale: float, spawn_frame: str
) -> Callable[[Tree, Array, SystemInput, Array], SystemOutput]:
    """Reuse an apply hook whose keyword defaults identify its scale and frame.

    scale is an already checked Python float and spawn_frame an already checked
    frame name; both are required so one setting has one cache key. The
    returned hook uses the normal actor call and has no captured weights or
    mutable state. M8 digests a hook's numerical keyword defaults into System
    identity, so the frame is recorded as its index in SPAWN_FRAMES (0 world,
    1 left), the same way _apply_actor records index 0 for the unscaled world
    System; equal weights used with different scales or frames therefore
    describe different Systems. Caching preserves callable identity during
    setup.
    """
    frame_index = SPAWN_FRAMES.index(spawn_frame)

    def apply(
        variables: Tree,
        memory: Array,
        inputs: SystemInput,
        keys: Array,
        *,
        input_scale: float = scale,
        spawn_frame_index: int = frame_index,
    ) -> SystemOutput:
        """Apply the actor using the factory-bound settings in the keyword defaults.

        Arguments, outputs and side effects follow _apply_actor. The optional
        input_scale and spawn_frame_index defaults record this hook's fixed
        inference settings; normal System execution supplies only variables,
        memory, inputs and keys.
        """
        return _apply_actor(
            variables,
            memory,
            inputs,
            keys,
            input_scale=input_scale,
            spawn_frame_index=spawn_frame_index,
        )

    _declare_oracle_step(
        apply,
        functools.partial(
            _actor_step, input_scale=scale, spawn_frame_index=frame_index
        ),
    )
    return apply


@functools.lru_cache(maxsize=16)
def _schema_1_actor_apply(
    scale: float, spawn_frame: str
) -> Callable[[Tree, Array, SystemInput, Array], SystemOutput]:
    """Cache a recurrent PPO hook for actors trained on actor input schema 1.

    Parameters
    ----------
    scale : float
        Already checked positive finite input scale.
    spawn_frame : str
        Already checked frame name, "world" or "left".

    Returns
    -------
    Callable
        An apply hook that turns each call's actor views into the historical
        19-column view with schema_1_actor_input, then runs the unchanged
        _apply_actor. The encoder then uses the 5,164-feature schema-1 layout,
        and in the "left" frame spawn_frame_flag uses the old spawn-side
        formula for both the reflected view and the returned actions, so the
        actor plays exactly as before Red Zone. Its keyword defaults record
        scale and frame index as in _scaled_actor_apply. Its own name and code
        give it a registration ID distinct from the current hooks.

    Notes
    -----
    Host-only construction; the hook captures no weights or live inputs.
    Caching keeps one callable, and so one compiled program, per setting.
    """
    frame_index = SPAWN_FRAMES.index(spawn_frame)

    def apply(
        variables: Tree,
        memory: Array,
        inputs: SystemInput,
        keys: Array,
        *,
        input_scale: float = scale,
        spawn_frame_index: int = frame_index,
    ) -> SystemOutput:
        """Apply a schema-1 recurrent actor to its historical 19-column view.

        Arguments, outputs and side effects follow _apply_actor; only the
        context depth column is removed before the call. Normal System
        execution supplies only variables, memory, inputs and keys.
        """
        return _apply_actor(
            variables,
            memory,
            inputs._replace(actors=schema_1_actor_input(inputs.actors)),
            keys,
            input_scale=input_scale,
            spawn_frame_index=spawn_frame_index,
        )

    return apply


@functools.lru_cache(maxsize=32)
def _grouped_ppo_actor_apply(
    scale: float, frame: str, sharing: str, recurrent: bool
) -> Callable[[Tree, Tree, SystemInput, Array], SystemOutput]:
    """Bind grouped actor settings without changing historical shared hooks.

    scale/frame/sharing are checked factory settings. recurrent picks the
    existing recurrent or feedforward network. Numeric keyword defaults keep
    all inference choices in recorded hook identity. Weights remain dynamic.
    """

    def apply(
        variables: Tree,
        memory: Tree,
        inputs: SystemInput,
        keys: Array,
        *,
        input_scale: float = scale,
        spawn_frame_index: int = SPAWN_FRAMES.index(frame),
        parameter_sharing_index: int = _PARAMETER_SHARING.index(sharing),
        recurrent_actor: bool = recurrent,
    ) -> SystemOutput:
        """Apply one grouped PPO actor call with ordinary System inputs and keys."""
        features, mask, groups, flag = _grouped_actor_inputs(
            inputs, _PARAMETER_SHARING[parameter_sharing_index], spawn_frame_index
        )
        if recurrent_actor:
            valid = jnp.broadcast_to(inputs.valid[:, None], inputs.active_mask.shape)
            starts = jnp.broadcast_to(
                inputs.episode_start[:, None], inputs.active_mask.shape
            )
            memory, logits = cast(
                tuple[Array, Array],
                RecurrentActor(input_scale=input_scale).apply(
                    variables,
                    memory,
                    features[None],
                    starts[None],
                    valid[None],
                    actor_group=groups[None],
                ),
            )
            logits = logits[0]
        else:
            logits = cast(
                Array,
                FeedForwardActor(input_scale=input_scale).apply(
                    variables, features, actor_group=groups
                ),
            )
        actor_keys = jax.vmap(functools.partial(jax.random.split, num=5))(keys)
        indices = sample_actions(logits, mask, actor_keys)
        log_prob = action_log_prob(logits, mask, indices)
        if flag is not None:
            indices = mirror_action_indices(indices, flag)
        return SystemOutput(
            decode_actions(indices),
            memory,
            learning_outputs=PPOLearningOutputs(indices, log_prob),
        )

    _declare_oracle_step(
        apply,
        functools.partial(
            _grouped_step,
            input_scale=scale,
            spawn_frame_index=SPAWN_FRAMES.index(frame),
            parameter_sharing_index=_PARAMETER_SHARING.index(sharing),
            recurrent_actor=recurrent,
        ),
    )
    return apply


# The unscaled world-frame hook is used directly (make_recurrent_mappo_system).
_declare_oracle_step(
    _apply_actor,
    functools.partial(_actor_step, input_scale=1.0, spawn_frame_index=0),
)


def _grouped_step(  # pyright: ignore[reportUnusedFunction] - Used by the current-action oracle.
    variables: Tree,
    memory: Tree,
    inputs: SystemInput,
    keys: Array,
    *,
    input_scale: float,
    spawn_frame_index: int,
    parameter_sharing_index: int,
    recurrent_actor: bool,
    handed: PreviousTimestepActionObservation | None = None,
    greedy: bool = False,
) -> _ActorStep:
    """Run one grouped PPO actor (per-class or per-agent weights) with its distribution.

    Arguments are the grouped hook's (see _grouped_ppo_actor_apply): settings by
    index into SPAWN_FRAMES and _PARAMETER_SHARING, and recurrent_actor picking
    the recurrent or feedforward network. handed is the current-action oracle's
    optional rows (B,5,[5,part]) in world directions, mirrored with the actor's
    view; each row's own group reads it at the post-memory layer. None, which
    every ordinary System call uses, gives exactly the hook's result. greedy
    (default False) picks each actor's most likely legal index instead of
    sampling (_sampled_step).
    """
    features, mask, groups, flag = _grouped_actor_inputs(
        inputs, _PARAMETER_SHARING[parameter_sharing_index], spawn_frame_index
    )
    block = _handed_features(handed, flag)
    if recurrent_actor:
        valid = jnp.broadcast_to(inputs.valid[:, None], inputs.active_mask.shape)
        starts = jnp.broadcast_to(
            inputs.episode_start[:, None], inputs.active_mask.shape
        )
        memory, logits = cast(
            tuple[Array, Array],
            RecurrentActor(input_scale=input_scale).apply(
                variables,
                memory,
                features[None],
                starts[None],
                valid[None],
                actor_group=groups[None],
                joined=_handed_blocks(None if block is None else block[None]),
            ),
        )
        logits = logits[0]
    else:
        logits = cast(
            Array,
            FeedForwardActor(input_scale=input_scale).apply(
                variables,
                features,
                actor_group=groups,
                joined=_handed_blocks(block),
            ),
        )
    return _sampled_step(logits, mask, keys, flag, memory, greedy=greedy)


def _apply_tarmac_actor(
    variables: Tree,
    memory: Array,
    inputs: SystemInput,
    keys: Array,
    *,
    input_scale: float,
    spawn_frame_index: int,
    messages_index: int,
) -> SystemOutput:
    """Apply TarMAC's actor once, with the team's last-tick messages.

    Parameters
    ----------
    variables : PyTree
        TarMACActor variables only; no critic parameters or optimizer state.
    memory : Array
        Float32 (B,5,128) team memory before this decision. Row j is also
        sender j's message source (TarMACRNN).
    inputs : SystemInput
        Same-tick permitted views, native action masks and lifecycle flags.
    keys : Array
        B independent Threefry lane keys, typed (B,) or legacy uint32 (B,2).
    input_scale : float
        Fixed positive finite feature multiplier from training.
    spawn_frame_index : int
        Position of the training spawn frame in SPAWN_FRAMES (0 "world", 1
        "left"), handled exactly as in _apply_actor.
    messages_index : int
        Position of the message choice in TARMAC_MESSAGES.

    Returns
    -------
    SystemOutput
        Native int32 (B,5) actions, next memory and PPOLearningOutputs with
        the (B,5,5) sender mask used this tick. Invalid lanes keep memory.

    Raises
    ------
    TypeError, ValueError
        As _apply_actor, for incompatible shapes, dtypes or keys.

    Notes
    -----
    It repeats _apply_actor's spawn-frame handling in its own body, because
    recurrent MAPPO and IPPO Systems at scale 1.0 in the world frame register
    _apply_actor itself, and registration identity digests that function's
    own code (``evaluation.recording_identity``): moving its body into a
    shared helper would change their identities. The
    sender mask is computed from the unreflected inputs; the frame mirror
    does not move the alive flags it reads. Pure device work for jit and scan.
    """
    senders = tarmac_sender_mask(inputs)
    actors, frame_mask = inputs.actors, inputs.action_mask
    flag: Array | None = None
    spawn_frame = SPAWN_FRAMES[spawn_frame_index]
    if spawn_frame != "world":
        flag = spawn_frame_flag(actors, spawn_frame)
        actors, frame_mask = mirror_team_view(
            actors,
            frame_mask,
            flag,
            obstacle_partners=team_obstacle_partners(actors),
        )
    features = encode_actor_inputs(actors)
    valid = jnp.broadcast_to(inputs.valid[:, None], inputs.active_mask.shape)
    starts = jnp.broadcast_to(inputs.episode_start[:, None], inputs.active_mask.shape)
    memory, logits = cast(
        tuple[Array, Array],
        TarMACActor(
            input_scale=input_scale,
            messages=TARMAC_MESSAGES[messages_index],
            rounds=_tarmac_rounds(variables),
        ).apply(
            variables, memory, features[None], starts[None], valid[None], senders[None]
        ),
    )
    logits = logits[0]
    mask = categorical_action_mask(frame_mask)
    actor_keys = jax.vmap(functools.partial(jax.random.split, num=5))(keys)
    indices = sample_actions(logits, mask, actor_keys)
    log_prob = action_log_prob(logits, mask, indices)
    if flag is not None:
        indices = mirror_action_indices(indices, flag)
    return SystemOutput(
        decode_actions(indices),
        memory,
        learning_outputs=PPOLearningOutputs(indices, log_prob, senders),
    )


def _tarmac_step(  # pyright: ignore[reportUnusedFunction] - Used by the current-action oracle.
    variables: Tree,
    memory: Array,
    inputs: SystemInput,
    keys: Array,
    *,
    input_scale: float,
    spawn_frame_index: int,
    messages_index: int,
    handed: PreviousTimestepActionObservation | None = None,
    greedy: bool = False,
) -> _ActorStep:
    """Run TarMAC's actor once, with last-tick messages and its distribution.

    Arguments are _apply_tarmac_actor's (see there). handed is the
    current-action oracle's optional rows (B,5,[5,part]) in world directions,
    mirrored with the actor's view; they enter after the memory and message
    rounds. None, which every ordinary System call uses, gives exactly
    _apply_tarmac_actor's result. The sender mask is rebuilt from inputs by the
    caller that stores it. greedy (default False) picks each actor's most likely
    legal index instead of sampling (_sampled_step).
    """
    senders = tarmac_sender_mask(inputs)
    actors, frame_mask = inputs.actors, inputs.action_mask
    flag: Array | None = None
    spawn_frame = SPAWN_FRAMES[spawn_frame_index]
    if spawn_frame != "world":
        flag = spawn_frame_flag(actors, spawn_frame)
        actors, frame_mask = mirror_team_view(
            actors,
            frame_mask,
            flag,
            obstacle_partners=team_obstacle_partners(actors),
        )
    features = encode_actor_inputs(actors)
    block = _handed_features(handed, flag)
    valid = jnp.broadcast_to(inputs.valid[:, None], inputs.active_mask.shape)
    starts = jnp.broadcast_to(inputs.episode_start[:, None], inputs.active_mask.shape)
    memory, logits = cast(
        tuple[Array, Array],
        TarMACActor(
            input_scale=input_scale,
            messages=TARMAC_MESSAGES[messages_index],
            rounds=_tarmac_rounds(variables),
        ).apply(
            variables,
            memory,
            features[None],
            starts[None],
            valid[None],
            senders[None],
            joined=_handed_blocks(None if block is None else block[None]),
        ),
    )
    step = _sampled_step(
        logits[0],
        categorical_action_mask(frame_mask),
        keys,
        flag,
        memory,
        greedy=greedy,
    )
    return step._replace(
        learning_outputs=PPOLearningOutputs(step.indices, step.log_prob, senders)
    )


@functools.lru_cache(maxsize=16)
def _tarmac_actor_apply(
    scale: float, spawn_frame: str, messages: str
) -> Callable[[Tree, Array, SystemInput, Array], SystemOutput]:
    """Cache TarMAC's apply hook for one checked scale, frame and message choice.

    The keyword defaults record all three settings as numbers, because M8
    digests a hook's numerical keyword defaults into System identity: equal
    weights trained with "attention" and with "blocked" describe different
    Systems. The hook captures no weights or live inputs; caching keeps one
    callable, and so one compiled program, per setting. Host-only.
    """
    frame_index = SPAWN_FRAMES.index(spawn_frame)
    messages_index = TARMAC_MESSAGES.index(messages)

    def apply(
        variables: Tree,
        memory: Array,
        inputs: SystemInput,
        keys: Array,
        *,
        input_scale: float = scale,
        spawn_frame_index: int = frame_index,
        tarmac_messages_index: int = messages_index,
    ) -> SystemOutput:
        """Apply TarMAC with the factory-bound settings in the keyword defaults.

        Arguments, outputs and side effects follow _apply_tarmac_actor.
        Normal System execution supplies only variables, memory, inputs and
        keys.
        """
        return _apply_tarmac_actor(
            variables,
            memory,
            inputs,
            keys,
            input_scale=input_scale,
            spawn_frame_index=spawn_frame_index,
            messages_index=tarmac_messages_index,
        )

    _declare_oracle_step(
        apply,
        functools.partial(
            _tarmac_step,
            input_scale=scale,
            spawn_frame_index=frame_index,
            messages_index=messages_index,
        ),
    )
    return apply


def make_recurrent_mappo_system(
    actor_params: Tree,
    *,
    input_scale: float = 1.0,
    spawn_frame: str = DEFAULT_PPO_CONFIG.spawn_frame,
    name: str = "Recurrent MAPPO",
    checkpoint: str | None = None,
    actor_input_schema: int = ACTOR_INPUT_SCHEMA_VERSION,
    parameter_sharing: str = "all",
) -> System:
    """Wrap actor parameters as an existing M8 JAX System, with sampled actions.

    Parameters
    ----------
    actor_params : PyTree
        Actor variable tree from initialize_ppo or a compatible update. This
        factory does not inspect array shapes; the actor checks them when called.
    input_scale : float, default=1.0
        Positive finite feature multiplier used to train these weights. One
        preserves historical raw-input behavior. The fixed apply hook records
        this setting in System identity; equal weights with different scales
        describe different inference. No weights or encoder fields are changed.
    spawn_frame : str, default="left"
        Spawn frame used to train these weights: "world" or "left" (see
        PPOConfig). The default follows DEFAULT_PPO_CONFIG.spawn_frame. Weights
        trained before 22 September 2026 without a frame were trained in
        "world"; pass spawn_frame="world" for them, or they will play
        mirrored. The apply hook records the frame in System identity; equal
        weights with different frames describe different inference.
    parameter_sharing : {"all", "class", "none"}, default="all"
        Actor weight ownership used during training. Grouped variables carry
        five groups; memory stays per physical actor. Historical schema 1
        supports all only. Group mode is part of the System identity.
    name : str, default="Recurrent MAPPO"
        Nonempty display name. It does not establish a trained model's identity.
    checkpoint : str or None, default=None
        Optional identity text attached to the System. No file is opened or
        loaded, and this text alone does not verify an artifact's contents.
    actor_input_schema : int, default=ACTOR_INPUT_SCHEMA_VERSION
        Actor input schema the weights were trained on: 2, the 5,165-feature
        schema that every mode records (the default); or 1, the historical
        5,164-feature schema of actors trained before Red Zone. Schema 1 uses the cached
        _schema_1_actor_apply hook, which removes the Red Zone depth column
        and keeps the old spawn-side formula, so the actor plays as before.
        The hook is chosen once here. This factory does not compare the
        weights' width with the schema; a mismatch fails when the actor runs.

    Returns
    -------
    System
        Existing M8 JAX System with stable actor/init callables and the supplied
        weights. Arrays are retained by reference. No action is chosen here.
        The apply hook is declared lane-independent, so a pool runs this actor
        only on the games assigned to it.

    Raises
    ------
    ValueError
        The scale is not a positive finite real number, is Boolean, the spawn
        frame is not "world" or "left", actor_input_schema is not the int 1
        or 2, or the System rejects an empty or invalid display name.

    Notes
    -----
    Pass changing weights through variables_a/b to apply_systems inside jit.
    M8 owns episode reset generations, random keys and team routing. The System
    carries no critic weights, privileged inputs, critic memory or training run.
    The factory preserves the weights' training status and makes no competence
    claim. Execution accepts Threefry action keys only. Schema-2 Systems keep
    their existing hooks, so their registration IDs are unchanged; schema-1
    Systems have their own registration IDs.
    """
    scale = _input_scale(input_scale)
    frame = _spawn_frame(spawn_frame)
    sharing = _parameter_sharing(parameter_sharing)
    if sharing != "all" and _actor_input_schema(actor_input_schema) == 1:
        raise ValueError("Grouped actors require the current actor input schema")
    if sharing != "all":
        apply = _grouped_ppo_actor_apply(scale, frame, sharing, True)
    elif _actor_input_schema(actor_input_schema) == 1:
        apply = _schema_1_actor_apply(scale, frame)
    elif scale == 1.0 and frame == "world":
        apply = _apply_actor
    else:
        apply = _scaled_actor_apply(scale, frame)
    return System(
        name,
        _declare_lane_independent(apply),
        variables=actor_params,
        init=_initial_actor_memory,
        checkpoint=checkpoint,
    )


def _apply_feedforward_actor(
    variables: Tree,
    memory: tuple[()],
    inputs: SystemInput,
    keys: Array,
    *,
    input_scale: float = 1.0,
    spawn_frame_index: int = 0,
) -> SystemOutput:
    """Sample one feedforward decision from permitted M8 inputs and lane keys.

    variables holds actor parameters; memory is the empty tuple. inputs carries
    paired (B,5) actor views/masks and lifecycle flags. keys supplies one Threefry
    key per game. input_scale is a positive finite training multiplier;
    spawn_frame_index is 0 for world or 1 for left, bound by the factory.
    Return native actions, empty memory and same-call world-frame learning
    outputs. Invalid lanes are ignored by collection. Input helpers reject bad
    shapes, dtypes or keys. This pure device path changes no inputs or files and
    performs no critic call, memory initialization or recurrent work.
    """
    del memory
    actors, frame_mask = inputs.actors, inputs.action_mask
    flag: Array | None = None
    frame = SPAWN_FRAMES[spawn_frame_index]
    if frame != "world":
        flag = spawn_frame_flag(actors, frame)
        actors, frame_mask = mirror_team_view(
            actors,
            frame_mask,
            flag,
            obstacle_partners=team_obstacle_partners(actors),
        )
    logits = cast(
        Array,
        FeedForwardActor(input_scale=input_scale).apply(
            variables, encode_actor_inputs(actors)
        ),
    )
    mask = categorical_action_mask(frame_mask)
    actor_keys = jax.vmap(functools.partial(jax.random.split, num=5))(keys)
    indices = sample_actions(logits, mask, actor_keys)
    log_prob = action_log_prob(logits, mask, indices)
    world = indices if flag is None else mirror_action_indices(indices, flag)
    return SystemOutput(
        decode_actions(world), (), learning_outputs=PPOLearningOutputs(world, log_prob)
    )


def _feedforward_step(  # pyright: ignore[reportUnusedFunction] - Used by the current-action oracle.
    variables: Tree,
    inputs: SystemInput,
    keys: Array,
    *,
    input_scale: float,
    spawn_frame_index: int,
    handed: PreviousTimestepActionObservation | None = None,
    greedy: bool = False,
) -> _ActorStep:
    """Run the shared feedforward actor once, with its distribution.

    Arguments are _apply_feedforward_actor's (see there); memory is absent and
    the returned memory is the empty tuple. handed is the current-action
    oracle's optional rows (B,5,[5,part]) in world directions, mirrored with the
    actor's view; they enter the second torso layer only. None, which every
    ordinary System call uses, gives exactly _apply_feedforward_actor's result.
    greedy (default False) picks each actor's most likely legal index instead
    of sampling (_sampled_step).
    """
    actors, frame_mask = inputs.actors, inputs.action_mask
    flag: Array | None = None
    frame = SPAWN_FRAMES[spawn_frame_index]
    if frame != "world":
        flag = spawn_frame_flag(actors, frame)
        actors, frame_mask = mirror_team_view(
            actors,
            frame_mask,
            flag,
            obstacle_partners=team_obstacle_partners(actors),
        )
    logits = cast(
        Array,
        FeedForwardActor(input_scale=input_scale).apply(
            variables,
            encode_actor_inputs(actors),
            joined=_handed_blocks(_handed_features(handed, flag)),
        ),
    )
    return _sampled_step(
        logits, categorical_action_mask(frame_mask), keys, flag, (), greedy=greedy
    )


@functools.lru_cache(maxsize=16)
def _feedforward_actor_apply(
    scale: float, frame: str
) -> Callable[[Tree, tuple[()], SystemInput, Array], SystemOutput]:
    """Cache a feedforward hook with numerical scale/frame defaults for identity.

    scale and frame are checked host values. Return an actor apply callable;
    never capture weights or live inputs. Numerical defaults make distinct
    inference settings visible to the existing M8 registration owner.
    """
    frame_index = SPAWN_FRAMES.index(frame)

    def apply(
        variables: Tree,
        memory: tuple[()],
        inputs: SystemInput,
        keys: Array,
        *,
        input_scale: float = scale,
        spawn_frame_index: int = frame_index,
    ) -> SystemOutput:
        """Apply the feedforward actor with the recorded scale/frame defaults.

        Inputs and outputs follow _apply_feedforward_actor. M8 supplies the first
        four arguments; fixed numerical defaults identify the inference settings.
        """
        return _apply_feedforward_actor(
            variables,
            memory,
            inputs,
            keys,
            input_scale=input_scale,
            spawn_frame_index=spawn_frame_index,
        )

    _declare_oracle_step(
        apply,
        functools.partial(
            _feedforward_oracle_step,
            input_scale=scale,
            spawn_frame_index=frame_index,
        ),
    )
    return apply


@functools.lru_cache(maxsize=16)
def _schema_1_feedforward_actor_apply(
    scale: float, frame: str
) -> Callable[[Tree, tuple[()], SystemInput, Array], SystemOutput]:
    """Cache a feedforward PPO hook for actors trained on actor input schema 1.

    Parameters
    ----------
    scale : float
        Already checked positive finite input scale.
    frame : str
        Already checked frame name, "world" or "left".

    Returns
    -------
    Callable
        An apply hook that turns each call's actor views into the historical
        19-column view with schema_1_actor_input, then runs the unchanged
        _apply_feedforward_actor. The encoder uses the 5,164-feature schema-1
        layout, and the "left" frame uses the old spawn-side formula for both
        the reflected view and the returned actions, so the actor plays
        exactly as before Red Zone. Keyword defaults record scale and frame
        index as in _feedforward_actor_apply; the hook's own name and code
        give it a distinct registration ID.

    Notes
    -----
    Host-only construction; the hook captures no weights or live inputs.
    Caching keeps one callable, and so one compiled program, per setting.
    """
    frame_index = SPAWN_FRAMES.index(frame)

    def apply(
        variables: Tree,
        memory: tuple[()],
        inputs: SystemInput,
        keys: Array,
        *,
        input_scale: float = scale,
        spawn_frame_index: int = frame_index,
    ) -> SystemOutput:
        """Apply a schema-1 feedforward actor to its historical 19-column view.

        Inputs and outputs follow _apply_feedforward_actor; only the context
        depth column is removed first. M8 supplies the first four arguments.
        """
        return _apply_feedforward_actor(
            variables,
            memory,
            inputs._replace(actors=schema_1_actor_input(inputs.actors)),
            keys,
            input_scale=input_scale,
            spawn_frame_index=spawn_frame_index,
        )

    return apply


def _feedforward_oracle_step(
    variables: Tree,
    memory: tuple[()],
    inputs: SystemInput,
    keys: Array,
    *,
    input_scale: float,
    spawn_frame_index: int,
    handed: PreviousTimestepActionObservation | None = None,
) -> _ActorStep:
    """Give _feedforward_step the hooks' common step signature (memory unused)."""
    del memory
    return _feedforward_step(
        variables,
        inputs,
        keys,
        input_scale=input_scale,
        spawn_frame_index=spawn_frame_index,
        handed=handed,
    )


def _greedy_step(  # pyright: ignore[reportUnusedFunction] - Used by the current-action oracle.
    variables: Tree,
    memory: Tree,
    inputs: SystemInput,
    keys: Array,
    *,
    input_scale: float,
    spawn_frame_index: int,
    parameter_sharing_index: int,
    recurrent_actor: bool,
    messages_index: int,
    handed: PreviousTimestepActionObservation | None = None,
) -> _ActorStep:
    """Run any current-schema PPO actor once, choosing its most likely legal action.

    Settings are the greedy hook's (see _greedy_actor_apply): indices into
    SPAWN_FRAMES and _PARAMETER_SHARING, recurrent_actor for a recurrent network,
    and messages_index into TARMAC_MESSAGES for TarMAC or -1 for every other
    method. The step is the matching sampled step (_tarmac_step, _grouped_step,
    _actor_step or _feedforward_step) with greedy=True, so keys are unused.
    handed is the current-action oracle's optional rows, as there.
    """
    if messages_index >= 0:
        return _tarmac_step(
            variables,
            memory,
            inputs,
            keys,
            input_scale=input_scale,
            spawn_frame_index=spawn_frame_index,
            messages_index=messages_index,
            handed=handed,
            greedy=True,
        )
    if _PARAMETER_SHARING[parameter_sharing_index] != "all":
        return _grouped_step(
            variables,
            memory,
            inputs,
            keys,
            input_scale=input_scale,
            spawn_frame_index=spawn_frame_index,
            parameter_sharing_index=parameter_sharing_index,
            recurrent_actor=recurrent_actor,
            handed=handed,
            greedy=True,
        )
    if recurrent_actor:
        return _actor_step(
            variables,
            memory,
            inputs,
            keys,
            input_scale=input_scale,
            spawn_frame_index=spawn_frame_index,
            handed=handed,
            greedy=True,
        )
    return _feedforward_step(
        variables,
        inputs,
        keys,
        input_scale=input_scale,
        spawn_frame_index=spawn_frame_index,
        handed=handed,
        greedy=True,
    )


@functools.lru_cache(maxsize=32)
def _greedy_actor_apply(
    scale: float, frame: str, sharing: str, recurrent: bool, messages: str | None
) -> Callable[[Tree, Tree, SystemInput, Array], SystemOutput]:
    """Cache a PPO hook that plays each actor's most likely legal action.

    Parameters
    ----------
    scale : float
        Already checked positive finite input scale.
    frame : str
        Already checked frame name, "world" or "left".
    sharing : str
        Already checked parameter sharing, "all", "class" or "none".
    recurrent : bool
        True for a recurrent actor (memory carried), False for a feedforward one.
    messages : str or None
        TarMAC's checked message choice, or None for every other method.

    Returns
    -------
    Callable
        An apply hook for current-schema actors that returns the joint argmax of
        each actor's masked logits (greedy_actions) as native actions, with the
        step's memory and PPO learning outputs. Its keyword defaults record every
        setting, and its own name and code give it a registration ID distinct
        from the sampled hooks', so greedy and sampled play never share one.

    Notes
    -----
    Host-only construction; the hook captures no weights or live inputs, and
    the action keys it receives are unused. Caching keeps one callable, and so
    one compiled program, per setting.
    """
    frame_index = SPAWN_FRAMES.index(frame)
    sharing_index = _PARAMETER_SHARING.index(sharing)
    messages_index = -1 if messages is None else TARMAC_MESSAGES.index(messages)

    def apply(
        variables: Tree,
        memory: Tree,
        inputs: SystemInput,
        keys: Array,
        *,
        input_scale: float = scale,
        spawn_frame_index: int = frame_index,
        parameter_sharing_index: int = sharing_index,
        recurrent_actor: bool = recurrent,
        messages_index: int = messages_index,
    ) -> SystemOutput:
        """Play the actor's most likely legal action with the recorded settings.

        Inputs follow the sampled hook of the same method; M8 supplies the first
        four arguments. Returns native actions, next memory (empty for a
        feedforward actor) and world-frame learning outputs.
        """
        step = _greedy_step(
            variables,
            memory,
            inputs,
            keys,
            input_scale=input_scale,
            spawn_frame_index=spawn_frame_index,
            parameter_sharing_index=parameter_sharing_index,
            recurrent_actor=recurrent_actor,
            messages_index=messages_index,
        )
        return SystemOutput(
            decode_actions(step.indices),
            step.memory,
            learning_outputs=step.learning_outputs,
        )

    _declare_oracle_step(
        apply,
        functools.partial(
            _greedy_step,
            input_scale=scale,
            spawn_frame_index=frame_index,
            parameter_sharing_index=sharing_index,
            recurrent_actor=recurrent,
            messages_index=messages_index,
        ),
    )
    return apply


_HYPERMARL_CAPABILITY_MODES = ("fixed", "learned_embeddings")


def _encode_hypermarl_settings(config: HyperMARLConfig) -> tuple[Any, ...]:
    """Encode an enabled ``HyperMARLConfig`` into a purely numeric tuple."""
    return (
        tuple(int(w) for w in config.hypernet_hidden_dims),
        float(config.init_scale),
        int(bool(config.use_bias)),
        tuple((int(s), int(e)) for s, e in config.strip_slices),
        _HYPERMARL_CAPABILITY_MODES.index(config.capability_mode),
        int(config.embedding_dim),
    )


def _decode_hypermarl_settings(settings: tuple[Any, ...]) -> HyperMARLConfig:
    """Decode ``_encode_hypermarl_settings`` back into ``HyperMARLConfig``."""
    hidden_dims, init_scale, use_bias, strip_slices, mode_idx, emb_dim = settings
    return HyperMARLConfig(
        enabled=True,
        hypernet_hidden_dims=tuple(int(w) for w in hidden_dims),
        init_scale=float(init_scale),
        use_bias=bool(use_bias),
        strip_slices=tuple((int(s), int(e)) for s, e in strip_slices),
        capability_mode=cast(Any, _HYPERMARL_CAPABILITY_MODES[int(mode_idx)]),
        embedding_dim=int(emb_dim),
    )


@functools.lru_cache(maxsize=32)
def _hypermarl_actor_apply(
    scale: float, frame: str, greedy: bool, hypermarl_settings: tuple[Any, ...]
) -> Callable[[Tree, Array, SystemInput, Array], SystemOutput]:
    """Cache a recurrent PPO System apply hook with HyperMARL post-GRU heads."""
    frame_index = SPAWN_FRAMES.index(frame)

    def apply(
        variables: Tree,
        memory: Array,
        inputs: SystemInput,
        keys: Array,
        *,
        input_scale: float = scale,
        spawn_frame_index: int = frame_index,
        greedy_eval: bool = greedy,
        hypermarl_config: tuple[Any, ...] = hypermarl_settings,
    ) -> SystemOutput:
        """Run the HyperMARL recurrent actor once and select masked actions."""
        hyper = _decode_hypermarl_settings(hypermarl_config)
        actors, frame_mask = inputs.actors, inputs.action_mask
        class_ids = _actor_groups(actors, "class")
        flag: Array | None = None
        if SPAWN_FRAMES[spawn_frame_index] != "world":
            flag = spawn_frame_flag(actors, SPAWN_FRAMES[spawn_frame_index])
            actors, frame_mask = mirror_team_view(
                actors,
                frame_mask,
                flag,
                obstacle_partners=team_obstacle_partners(actors),
            )
        features = encode_actor_inputs(actors)
        valid = jnp.broadcast_to(inputs.valid[:, None], inputs.active_mask.shape)
        starts = jnp.broadcast_to(
            inputs.episode_start[:, None], inputs.active_mask.shape
        )
        next_memory, logits = cast(
            tuple[Array, Array],
            RecurrentActor(input_scale=input_scale, hypermarl=hyper).apply(
                variables,
                memory,
                features[None],
                starts[None],
                valid[None],
                class_ids=class_ids[None],
            ),
        )
        step = _sampled_step(
            logits[0],
            categorical_action_mask(frame_mask),
            keys,
            flag,
            next_memory,
            greedy=greedy_eval,
        )
        return SystemOutput(
            decode_actions(step.indices),
            step.memory,
            learning_outputs=step.learning_outputs,
        )

    return apply


def make_ppo_system(
    actor_params: Tree,
    *,
    method: str = "mappo",
    input_scale: float = 1.0,
    spawn_frame: str = DEFAULT_PPO_CONFIG.spawn_frame,
    name: str | None = None,
    checkpoint: str | None = None,
    actor_input_schema: int = ACTOR_INPUT_SCHEMA_VERSION,
    parameter_sharing: str = "all",
    messages: str = "attention",
    greedy: bool = False,
    hypermarl: HyperMARLConfig | None = None,
) -> System:
    """Wrap one PPO actor as the existing sampled-action M8 System.

    Parameters
    ----------
    actor_params : PyTree
        Actor-only variables matching method. No critic or optimizer is used.
    method : {"mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac"}, \
default="mappo"
        Static architecture choice. Recurrent methods retain separate actor
        memory; feedforward methods have init=None and use empty memory tuples.
        "tarmac" uses its own cached hook (_tarmac_actor_apply): current actor
        input schema and parameter sharing "all" only.
    messages : {"attention", "mean", "blocked"}, default="attention"
        TarMAC's message choice used in training (PPOConfig.messages). It is
        part of the System identity, and a TarMAC System's default name
        carries it (``config.tarmac_name``). Other methods accept only
        "attention".
    input_scale : float, default=1.0
        Positive finite feature multiplier used during training.
    spawn_frame : {"world", "left"}, default="left"
        Saved actor frame. Historical frame-free actors require world.
    parameter_sharing : {"all", "class", "none"}, default="all"
        Actor weight ownership used during training. Grouped variables carry
        five groups; memory stays per physical actor. Historical schema 1
        supports all only. Group mode is part of the System identity.
    name : str or None, default=None
        Display name. None uses the method's name; empty names are rejected.
    checkpoint : str or None, default=None
        Optional identity label. This function opens no checkpoint files.
    actor_input_schema : int, default=ACTOR_INPUT_SCHEMA_VERSION
        Actor input schema the weights were trained on: 2, the 5,165-feature
        schema that every mode records (the default); or 1 for actors trained
        before Red Zone (5,164 features). Schema 1 picks the cached legacy hook
        (_schema_1_actor_apply or _schema_1_feedforward_actor_apply) once
        here, so the actor sees and acts exactly as before. The factory does
        not compare the weights' width with the schema.
    greedy : bool, default=False
        False samples each action, as in training. True plays each actor's most
        likely legal action instead (the joint argmax of its masked logits) and
        ignores the action keys; it uses its own cached hook
        (_greedy_actor_apply), so its registration ID differs from the sampled
        System's. Every method supports it; schema 1 does not.
    hypermarl : HyperMARLConfig or None, default=None
        Optional HyperMARL hypernetwork configuration. When provided with
        ``enabled=True``, binds the HyperMARL actor hook using per-slot class
        embeddings; requires current actor input schema, recurrent ``"mappo"``
        or ``"ippo"``, and ``parameter_sharing="all"``.

    Returns
    -------
    System
        Actor-only descriptor retaining the supplied variables and stable hooks.
        The apply hook is declared lane-independent, so a pool runs this actor
        only on the games assigned to it.

    Raises
    ------
    ValueError
        Method, scale, frame, actor_input_schema, sharing, messages or display
        name is invalid, the settings do not suit the method
        (``check_ppo_method_settings``; TarMAC and greedy actors also refuse
        schema 1), or an enabled ``hypermarl`` config is paired with legacy
        actor input schema 1, a method other than recurrent ``"mappo"`` or
        ``"ippo"``, or ``parameter_sharing != "all"``.

    Notes
    -----
    No device work or actions are performed here. M8 owns episode resets and
    lane randomness. The MAPPO route preserves its existing callable identities.
    Parameter shapes are checked by the network when called, not by this factory.
    """
    method = validate_ppo_method(method)
    sharing = _parameter_sharing(parameter_sharing)
    messages = tarmac_messages(messages)
    check_ppo_method_settings(
        method, PPOConfig(parameter_sharing=sharing, messages=messages)
    )
    if hypermarl is not None and hypermarl.enabled:
        if _actor_input_schema(actor_input_schema) != ACTOR_INPUT_SCHEMA_VERSION:
            raise ValueError("HyperMARL actors use the current actor input schema")
        if not is_recurrent_method(method) or method in ("happo", "tarmac"):
            raise ValueError('HyperMARL actors require recurrent "mappo" or "ippo"')
        if sharing != "all":
            raise ValueError('HyperMARL actors require parameter_sharing "all"')
        return System(
            _METHODS[method][2] if name is None else name,
            _declare_lane_independent(
                _hypermarl_actor_apply(
                    _input_scale(input_scale),
                    _spawn_frame(spawn_frame),
                    bool(greedy),
                    _encode_hypermarl_settings(hypermarl),
                )
            ),
            variables=actor_params,
            init=_initial_actor_memory,
            checkpoint=checkpoint,
        )
    if greedy:
        if _actor_input_schema(actor_input_schema) != ACTOR_INPUT_SCHEMA_VERSION:
            raise ValueError("Greedy PPO actors use the current actor input schema")
        recurrent = is_recurrent_method(method)
        tarmac = method == "tarmac"
        default = tarmac_name(messages) if tarmac else _METHODS[method][2]
        return System(
            default if name is None else name,
            _declare_lane_independent(
                _greedy_actor_apply(
                    _input_scale(input_scale),
                    _spawn_frame(spawn_frame),
                    sharing,
                    recurrent,
                    messages if tarmac else None,
                )
            ),
            variables=actor_params,
            init=_initial_actor_memory if recurrent else None,
            checkpoint=checkpoint,
        )
    if method == "tarmac":
        if _actor_input_schema(actor_input_schema) != ACTOR_INPUT_SCHEMA_VERSION:
            raise ValueError("TarMAC actors use the current actor input schema")
        return System(
            tarmac_name(messages) if name is None else name,
            _declare_lane_independent(
                _tarmac_actor_apply(
                    _input_scale(input_scale), _spawn_frame(spawn_frame), messages
                )
            ),
            variables=actor_params,
            init=_initial_actor_memory,
            checkpoint=checkpoint,
        )
    label = _METHODS[method][2] if name is None else name
    if is_recurrent_method(method):
        return make_recurrent_mappo_system(
            actor_params,
            input_scale=input_scale,
            spawn_frame=spawn_frame,
            name=label,
            checkpoint=checkpoint,
            actor_input_schema=actor_input_schema,
            parameter_sharing=sharing,
        )
    scale = _input_scale(input_scale)
    frame = _spawn_frame(spawn_frame)
    hook = (
        _schema_1_feedforward_actor_apply
        if _actor_input_schema(actor_input_schema) == 1
        else _feedforward_actor_apply
    )
    if sharing != "all" and actor_input_schema == 1:
        raise ValueError("Grouped actors require the current actor input schema")
    apply = _declare_lane_independent(
        hook(scale, frame)
        if sharing == "all"
        else _grouped_ppo_actor_apply(scale, frame, sharing, False)
    )
    return System(
        label,
        apply,
        variables=actor_params,
        checkpoint=checkpoint,
    )


def critic_values(
    params: Tree,
    memory: Array,
    features: Array,
    episode_start: Array,
    valid: Array,
    *,
    input_scale: float = 1.0,
    value_norm: ValueNormState | None = None,
) -> tuple[Array, Array]:
    """Apply the critic separately using one physical-state view per game.

    Parameters
    ----------
    params : PyTree
        Critic-only Flax variable tree with the matching feature width.
    memory : Array
        Float32 (B,5,128) critic memory before the sequence.
    features : Array
        Float32 (T,B,F_S) versioned physical-state features (F_S is 920 in Team
        Deathmatch, 973 in other modes). Store one row per game; the function
        broadcasts to actor rows only during this call.
    episode_start : Array
        Boolean (T,B) resets before decisions. Death and respawn are not resets.
    valid : Array
        Boolean (T,B) valid decisions. Invalid rows retain previous memory.
    input_scale : float, default=1.0
        Fixed positive finite feature multiplier matching the learner's PPO
        config. One preserves historical raw-input values; this call applies
        the scale once inside the network and keeps stored features unchanged.
    value_norm : ValueNormState or None, default=None
        Statistics matching this critic's predictions. Supply them for a critic
        trained with normalization. None means a historical raw-value critic.

    Returns
    -------
    tuple[Array, Array]
        Final float32 (B,5,128) critic memory and float32 (T,B,5) value
        predictions in the training reward's units. Ignore invalid-row values.

    Raises
    ------
    ValueError
        input_scale is not a positive finite real number or is Boolean, or
        params belong to an agent-specific critic (PPOConfig.agent_specific_state),
        which also needs each row's own actor view; the trainer computes its
        values in training.learner.build_ppo_batch.

    Notes
    -----
    Matching epochs, shapes and dtypes are caller preconditions. This pure
    calculation supports jit/scan and changes no inputs. Privileged features
    and critic memory must never be routed into the actor-producing System.
    """
    memory, predictions = _critic_network_values(
        params, memory, features, episode_start, valid, input_scale=input_scale
    )
    return memory, (
        predictions
        if value_norm is None
        else _denormalize_values(predictions, value_norm)
    )


def _critic_network_values(
    params: Tree,
    memory: Array,
    features: Array,
    episode_start: Array,
    valid: Array,
    *,
    input_scale: float = 1.0,
    joined: Mapping[str, Array] | None = None,
    hypermarl: HyperMARLConfig | None = None,
    class_ids: Array | None = None,
) -> tuple[Array, Array]:
    """Read exact network outputs once for raw values and frozen clipping anchors."""
    shape = (*features.shape[:-1], 5)
    expanded = jnp.broadcast_to(features[..., None, :], (*shape, features.shape[-1]))
    return cast(
        tuple[Array, Array],
        RecurrentValueNet(input_scale=input_scale, hypermarl=hypermarl).apply(
            params,
            memory,
            expanded,
            jnp.broadcast_to(episode_start[..., None], shape),
            jnp.broadcast_to(valid[..., None], shape),
            joined=joined,
            class_ids=class_ids,
        ),
    )


def calculate_gae(
    rewards: Array,
    values: Array,
    ended: Array,
    final_values: Array,
    *,
    valid: Array | None = None,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[Array, Array]:
    """Calculate advantages/targets with BG's produced-transition ending flags.

    Parameters
    ----------
    rewards : Array
        Float32 (T,B,5) rewards from each produced transition.
    values : Array
        Float32 (T,B,5) critic predictions before the corresponding actions.
    ended : Array
        Boolean (T,B) or (T,B,5) task endings after each produced transition.
        Wins, losses and horizon draws suppress later value estimates. Ordinary
        collection cutoffs do not; never substitute automatic-reset flags.
    final_values : Array
        Float32 (B,5) critic predictions at the true final successor, before reset.
    valid : Array or None, default=None
        Boolean (T,B) or (T,B,5) real-transition mask. None includes every row.
        False padding rows contribute no target and preserve the carried real
        successor while the reverse scan continues.
    gamma : float, default=0.99
        Reward discount per transition. Caller supplies a value from zero to one.
    gae_lambda : float, default=0.95
        Advantage mixing weight. Caller supplies a value from zero to one.

    Returns
    -------
    tuple[Array, Array]
        Advantages and value targets, both float32 (T,B,5). Invalid rows are zero.
        Targets use the supplied reward units; no reward normalization occurs.

    Raises
    ------
    ValueError
        Mask shapes cannot broadcast to the reward shape, or sequence inputs
        have incompatible leading lengths.

    Notes
    -----
    Inputs must be finite, have the stated dtypes and describe matching epochs.
    Numerical ranges and the transition flags' meaning are caller preconditions.
    This pure JAX reverse scan supports jit, changes no inputs and performs no
    environment reset, host transfer, random draw or optimizer update.
    """

    def expand(mask: Array) -> Array:
        """Broadcast lane flags across actors while preserving time/game axes."""
        return jnp.broadcast_to(
            mask[..., None] if mask.ndim == rewards.ndim - 1 else mask, rewards.shape
        )

    endings = expand(ended)
    live = jnp.ones_like(rewards, jnp.bool_) if valid is None else expand(valid)

    def backward(
        carry: tuple[Array, Array], row: tuple[Array, Array, Array, Array]
    ) -> tuple[tuple[Array, Array], Array]:
        """Use successor values only when this transition did not end its task."""
        advantage, next_value = carry
        reward, value, end, present = row
        continuation = (~end).astype(jnp.float32)
        delta = reward + gamma * next_value * continuation - value
        candidate = delta + gamma * gae_lambda * continuation * advantage
        return (
            jnp.where(present, candidate, advantage),
            jnp.where(present, value, next_value),
        ), jnp.where(present, candidate, 0.0)

    _, advantages = jax.lax.scan(
        backward,
        (jnp.zeros_like(final_values), final_values),
        (rewards, values, endings, live),
        reverse=True,
        unroll=16,
    )
    return advantages, jnp.where(live, advantages + values, 0.0)


def _mean(values: Array, mask: Array) -> Array:
    """Average finite values selected by a matching Boolean mask.

    values and mask have identical shapes. Return one scalar in values' units;
    an empty mask returns zero. Inputs stay unchanged and the work stays on device.
    """
    return jnp.sum(jnp.where(mask, values, 0.0)) / jnp.maximum(jnp.sum(mask), 1)


def _standardized(values: Array, mask: Array, *, epsilon: float) -> Array:
    """Shift and scale values to mean 0 and standard deviation 1 over masked entries.

    values and mask have identical shapes. The mean and the population standard
    deviation come from the entries where mask is True, and epsilon is added to
    the standard deviation: each method passes its source's value (Mava's 1e-8
    for the per-group scaling, HARL's 1e-5 for HAPPO's). Every entry is shifted
    and scaled, masked or not, so callers keep only the entries they use. An
    empty mask gives mean and standard deviation 0, so the result is the values
    divided by epsilon; callers then use no entry. Inputs stay unchanged; pure
    JAX.
    """
    mean = _mean(values, mask)
    variance = _mean(jnp.square(values - mean), mask)
    return (values - mean) / (jnp.sqrt(variance) + epsilon)


def _actor_loss(  # pyright: ignore[reportUnusedFunction]
    params: Tree, batch: PPOMinibatch, config: PPOConfig, *, method: str = "mappo"
) -> tuple[Array, Array]:
    """Return the masked actor objective and entropy for numerical reference use.

    params is one actor tree; batch is one group without G. config supplies the
    PPO clip and entropy weight. Return float32 scalar loss and entropy. This
    delegates to the same single forward pass used by the optimizer diagnostics.
    method is a static supported PPO name, default mappo, choosing the network.
    """
    loss, diagnostics = _actor_loss_with_metrics(params, batch, config, method=method)
    return loss, diagnostics[0]


@overload
def _actor_logits(
    params: Tree,
    batch: PPOMinibatch,
    config: PPOConfig,
    *,
    method: str,
    return_trunk: Literal[False] = False,
    uniform_check: Array | None = None,
    uniform_slot_classes: Array | None = None,
) -> Array: ...


@overload
def _actor_logits(
    params: Tree,
    batch: PPOMinibatch,
    config: PPOConfig,
    *,
    method: str,
    return_trunk: Literal[True],
    uniform_check: Array | None = None,
    uniform_slot_classes: Array | None = None,
) -> tuple[Array, Array]: ...


def _actor_logits(
    params: Tree,
    batch: PPOMinibatch,
    config: PPOConfig,
    *,
    method: str,
    return_trunk: bool = False,
    uniform_check: Array | None = None,
    uniform_slot_classes: Array | None = None,
) -> Array | tuple[Array, Array]:
    """Return one gradient group's action logits (and optional post-GRU trunk)."""
    joined = {
        **(_handed_blocks(batch.handed) or {}),
        **(_model_blocks(batch.model_output, batch.critic_output is not None) or {}),
    }
    if method == "tarmac":
        _, logits = cast(
            tuple[Array, Array],
            TarMACActor(
                input_scale=config.input_scale,
                messages=config.messages,
                rounds=_tarmac_rounds(params),
            ).apply(
                params,
                batch.actor_memory,
                batch.actor_features,
                batch.episode_start,
                batch.valid,
                batch.sender_mask,
                joined=joined or None,
            ),
        )
        return logits
    if config.parameter_sharing != "all" and (
        batch.actor_group is not None and batch.actor_group.size == 1
    ):
        group = batch.actor_group.reshape(())

        def weights(leaf: Array) -> Array:
            """Select the named group's weights from one stacked leaf."""
            return leaf[group]

        params = jax.tree.map(weights, params)
        groups = None
    else:
        groups = _batch_actor_groups(
            config.parameter_sharing, batch.actor_group, batch.actions.shape
        )
    if is_recurrent_method(method):
        active_hyper = (
            config.hypermarl
            if (config.hypermarl is not None and config.hypermarl.enabled)
            else None
        )
        out = RecurrentActor(
            input_scale=config.input_scale, hypermarl=active_hyper
        ).apply(
            params,
            batch.actor_memory,
            batch.actor_features,
            batch.episode_start,
            batch.valid,
            actor_group=groups,
            joined=joined or None,
            class_ids=batch.class_ids,
            return_trunk=return_trunk,
            uniform_check=uniform_check,
            uniform_slot_classes=uniform_slot_classes,
        )
        if return_trunk:
            _, logits, trunk = cast(tuple[Array, Array, Array], out)
            return logits, trunk
        _, logits = cast(tuple[Array, Array], out)
    else:
        logits = cast(
            Array,
            FeedForwardActor(input_scale=config.input_scale).apply(
                params,
                batch.actor_features,
                actor_group=groups,
                joined=joined or None,
            ),
        )
    return logits


def _policy_loss(
    log_ratio: Array,
    advantages: Array,
    weight: Array | None,
    samples: Array,
    clip_epsilon: float,
) -> Array:
    """Return PPO's clipped policy loss: minus the mean clipped surrogate.

    Parameters
    ----------
    log_ratio : Array
        Float32, any shape: each row's ``log pi_new - log pi_old`` for its
        taken action.
    advantages : Array
        Float32, the shape of log_ratio: each row's advantage, used as given
        (callers standardize first where their method does).
    weight : Array or None
        Float32, the shape of log_ratio, or None for no weight. HAPPO passes
        its fixed factor, the product of the earlier groups' ratios, which
        multiplies each row's clipped surrogate as in HARL's
        ``factor * min(surr1, surr2)``.
    samples : Array
        Bool, the shape of log_ratio: the rows that count. An empty mask
        gives 0.
    clip_epsilon : float
        Ratios are clipped to [1 - clip_epsilon, 1 + clip_epsilon].

    Returns
    -------
    Array
        Float32 scalar: minus the mean over sample rows of
        ``min(r * A, clip(r) * A)``, times weight where given, with
        ``r = exp(log_ratio)``. Pure JAX; entropy is not included.
    """
    ratio = jnp.exp(log_ratio)
    clipped = jnp.clip(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
    surrogate = jnp.minimum(ratio * advantages, clipped * advantages)
    if weight is not None:
        surrogate = weight * surrogate
    return -_mean(surrogate, samples)


def _actor_loss_with_metrics(
    params: Tree,
    batch: PPOMinibatch,
    config: PPOConfig,
    *,
    method: str = "mappo",
    uniform_check: Array | None = None,
    uniform_slot_classes: Array | None = None,
) -> tuple[Array, tuple[Array, Array, Array]]:
    """Return one group's masked actor loss and unscaled policy entropy.

    params is the actor variable tree for the selected sharing mode. batch is
    one PPOMinibatch gradient group, with no leading G axis. config fixes
    clipping and the entropy weight. Standardize only that group's eligible
    advantages (``_standardized``), except for method "happo": update_ppo has
    already standardized HAPPO's advantages once over every actor, as HARL's
    per-agent mode does, so they are used as given. The clipped surrogate is
    _policy_loss's: when batch.actor_weight is set (HAPPO), each row's clipped
    surrogate is multiplied by its fixed weight; entropy is not weighted. Return
    the loss, which includes entropy's coefficient, and a tuple (entropy,
    sampled KL, ratio clip fraction); all four are float32 scalars. Entropy and
    KL use natural-log units. method defaults to
    mappo and selects a recurrent (T,E,5) or feedforward (Q,5) sample layout.
    The actor call samples no actions and changes no parameters or input arrays.
    """
    logits = _actor_logits(
        params,
        batch,
        config,
        method=method,
        uniform_check=uniform_check,
        uniform_slot_classes=uniform_slot_classes,
    )
    return _actor_loss_from_logits(logits, batch, config, method=method)


def _actor_aux_loss_with_metrics(
    both_params: tuple[Tree, Tree],
    batch: PPOMinibatch,
    config: PPOConfig,
    *,
    method: str = "mappo",
) -> tuple[Array, tuple[Array, tuple[Array, Array, Array], dict[str, Array]]]:
    """Compute PPO actor loss plus weighted training-only aux-PPO trunk loss."""
    actor_params, aux_params = both_params
    logits, trunk = _actor_logits(
        actor_params, batch, config, method=method, return_trunk=True
    )
    ppo_loss, a_diag = _actor_loss_from_logits(logits, batch, config, method=method)
    assert config.aux_ppo is not None
    assert batch.aux_rows is not None
    assert batch.aux_key is not None
    steps = trunk.shape[0] - config.aux_ppo.lookahead
    aux_dec = AuxPPODecoders(config.aux_ppo, MARL_BGS_SIZES)
    aux_loss, aux_metrics = aux_dec.loss(
        aux_params, trunk[:steps], cast(ModelRows, batch.aux_rows), batch.aux_key
    )
    total = ppo_loss + aux_loss
    return total, (ppo_loss, a_diag, aux_metrics)


def _critic_loss(  # pyright: ignore[reportUnusedFunction]
    params: Tree, batch: PPOMinibatch, config: PPOConfig, *, method: str = "mappo"
) -> Array:
    """Return the critic objective from its shared single-forward calculation.

    params is one critic tree; batch is one group. Predictions, old anchors and
    targets must share network units here. Return scalar half-squared clipped
    loss, before value_coefficient. The optimizer prepares normalized targets.
    method is a static supported PPO name, default mappo, choosing the network.
    """
    return _critic_loss_with_metrics(params, batch, config, method=method)[0]


def _critic_values_and_loss(
    params: Tree,
    batch: PPOMinibatch,
    config: PPOConfig,
    *,
    method: str = "mappo",
    gate: Tree = None,
    uniform_check: Array | None = None,
    uniform_slot_classes: Array | None = None,
) -> tuple[Array, Array, tuple[Array, Array, Array]]:
    """Return one group's critic predictions, base value loss, and diagnostics."""
    own_view = batch.actor_features if config.agent_specific_state else None
    output = batch.model_output if batch.critic_output is None else batch.critic_output
    if gate is not None:
        output = cast(Array, MixGate().apply({"params": gate}, batch.model_output))
    joined = _model_blocks(output)
    active_hyper = (
        config.hypermarl
        if (config.hypermarl is not None and config.hypermarl.enabled)
        else None
    )
    if is_recurrent_method(method):
        _, values = cast(
            tuple[Array, Array],
            RecurrentValueNet(
                input_scale=config.input_scale, hypermarl=active_hyper
            ).apply(
                params,
                batch.critic_memory,
                batch.critic_features,
                batch.episode_start,
                batch.valid,
                own_view,
                joined,
                class_ids=batch.class_ids,
                uniform_check=uniform_check,
                uniform_slot_classes=uniform_slot_classes,
            ),
        )
    else:
        values = cast(
            Array,
            FeedForwardValueNet(input_scale=config.input_scale).apply(
                params, batch.critic_features, own_view, joined
            ),
        )
        if method == "ff_mappo" and values.ndim == batch.old_values.ndim - 1:
            values = jnp.broadcast_to(values[..., None], batch.old_values.shape)
    loss, diagnostics = _critic_loss_from_values(values, batch, config)
    return values, loss, diagnostics


def _critic_loss_with_metrics(
    params: Tree,
    batch: PPOMinibatch,
    config: PPOConfig,
    *,
    method: str = "mappo",
    gate: Tree = None,
    uniform_check: Array | None = None,
    uniform_slot_classes: Array | None = None,
) -> tuple[Array, tuple[Array, Array, Array]]:
    """Return one group's masked base value loss and diagnostics."""
    _, loss, diagnostics = _critic_values_and_loss(
        params,
        batch,
        config,
        method=method,
        gate=gate,
        uniform_check=uniform_check,
        uniform_slot_classes=uniform_slot_classes,
    )
    return loss, diagnostics


def _actor_loss_from_logits(
    logits: Array, batch: PPOMinibatch, config: PPOConfig, *, method: str
) -> tuple[Array, tuple[Array, Array, Array]]:
    """Compute clipped PPO policy objective and diagnostics from actor logits.

    Parameters
    ----------
    logits : Array
        Float32 ``(..., 198)`` raw action scores for one gradient group.
    batch : PPOMinibatch
        One gradient group (without leading ``G`` axis) holding actions, legal
        masks, old log probabilities, advantages, sample masks and optional
        HAPPO weights.
    config : PPOConfig
        Static PPO clipping and entropy-bonus coefficients.
    method : str
        Static PPO method name. ``"happo"`` uses ``batch.advantages`` as given;
        all other methods standardize advantages over ``batch.actor_samples``.

    Returns
    -------
    tuple[Array, tuple[Array, Array, Array]]
        Scalar float32 objective ``policy - entropy_coefficient * entropy`` and
        diagnostics ``(entropy, approx_kl, clip_fraction)`` in natural-log units.
    """
    logp = action_log_prob(logits, batch.action_mask, batch.actions)
    advantages = (
        batch.advantages
        if method == "happo"
        else _standardized(batch.advantages, batch.actor_samples, epsilon=1e-8)
    )
    log_ratio = logp - batch.old_log_prob
    ratio = jnp.exp(log_ratio)
    policy = _policy_loss(
        log_ratio,
        advantages,
        batch.actor_weight,
        batch.actor_samples,
        config.clip_epsilon,
    )
    entropy = _mean(action_entropy(logits, batch.action_mask), batch.actor_samples)
    diagnostics = (
        entropy,
        _mean((ratio - 1) - log_ratio, batch.actor_samples),
        _mean(
            (jnp.abs(ratio - 1) > config.clip_epsilon).astype(jnp.float32),
            batch.actor_samples,
        ),
    )
    return policy - config.entropy_coefficient * entropy, diagnostics


def _critic_loss_from_values(
    values: Array, batch: PPOMinibatch, config: PPOConfig
) -> tuple[Array, tuple[Array, Array, Array]]:
    """Compute clipped half-MSE value objective and diagnostics from predictions.

    Parameters
    ----------
    values : Array
        Float32 predicted values in network units matching ``batch.targets``
        and ``batch.old_values``.
    batch : PPOMinibatch
        One gradient group (without leading ``G`` axis) holding value targets,
        old value anchors and ``critic_samples`` mask.
    config : PPOConfig
        Static PPO settings supplying ``clip_epsilon``.

    Returns
    -------
    tuple[Array, tuple[Array, Array, Array]]
        Scalar float32 unscaled half-squared clipped value loss and diagnostics
        ``(value_clip_fraction, value_mean, value_mse)``.
    """
    clipped = batch.old_values + jnp.clip(
        values - batch.old_values, -config.clip_epsilon, config.clip_epsilon
    )
    error_squared = jnp.square(values - batch.targets)
    loss = 0.5 * _mean(
        jnp.maximum(error_squared, jnp.square(clipped - batch.targets)),
        batch.critic_samples,
    )
    return loss, (
        _mean(
            (jnp.abs(values - batch.old_values) > config.clip_epsilon).astype(
                jnp.float32
            ),
            batch.critic_samples,
        ),
        _mean(values, batch.critic_samples),
        _mean(error_squared, batch.critic_samples),
    )


def _joint_recurrent_loss_with_metrics(
    both_params: tuple[Tree, Tree],
    batch: PPOMinibatch,
    config: PPOConfig,
    *,
    method: str,
) -> tuple[
    Array,
    tuple[
        Array,
        tuple[Array, Array, Array],
        Array,
        tuple[Array, Array, Array],
    ],
]:
    """Compute recurrent actor and critic losses in one joint batched GRU scan.

    Parameters
    ----------
    both_params : tuple[PyTree, PyTree]
        ``(actor_params, critic_params)`` variable trees for shared-parameter
        ``RecurrentActor`` and ``RecurrentValueNet``.
    batch : PPOMinibatch
        One recurrent gradient group (without leading ``G`` axis) with sequence
        length ``T > 1``.
    config : PPOConfig
        Static PPO loss, input-scaling and ``agent_specific_state`` settings.
    method : str
        Static PPO method name (``"mappo"`` or ``"ippo"``).

    Returns
    -------
    tuple[Array, tuple[Array, tuple[Array, ...], Array, tuple[Array, ...]]]
        Combined scalar ``actor_loss + value_coefficient * value_loss`` for
        joint differentiation, and auxiliary tuple
        ``(actor_loss, actor_diagnostics, value_loss, critic_diagnostics)``.

    Notes
    -----
    Actor and critic parameters are disjoint subtrees of ``both_params``, so
    differentiating their weighted sum yields the exact partial derivatives of
    ``actor_loss`` with respect to ``actor_params`` and
    ``value_coefficient * value_loss`` with respect to ``critic_params`` while
    fusing both recurrent scans into one batched scan.
    """
    actor_params, critic_params = both_params
    scale = _input_scale(config.input_scale)
    actor_in = batch.actor_features * scale if scale != 1.0 else batch.actor_features
    critic_in = batch.critic_features * scale if scale != 1.0 else batch.critic_features
    own_view = actor_in if config.agent_specific_state else None
    a_p = actor_params["params"]
    c_p = critic_params["params"]
    a_emb = cast(Array, MLPTorso().apply({"params": a_p["pre_torso"]}, actor_in))
    c_emb = cast(
        Array, MLPTorso().apply({"params": c_p["pre_torso"]}, critic_in, own_view)
    )
    a_seq, c_seq = _joint_hoisted_gru_scan(
        a_p["ScannedRNN_0"]["GRUCell_1"],
        c_p["ScannedRNN_0"]["GRUCell_1"],
        cast(Array, batch.actor_memory),
        cast(Array, batch.critic_memory),
        a_emb,
        c_emb,
        batch.episode_start,
        batch.valid,
    )
    a_post = cast(
        Array,
        MLPTorso().apply(
            {"params": a_p["post_torso"]}, a_seq, joined=_handed_blocks(batch.handed)
        ),
    )
    logits = cast(
        Array, DiscreteActionHead().apply({"params": a_p["action_head"]}, a_post)
    )
    c_post = cast(Array, MLPTorso().apply({"params": c_p["post_torso"]}, c_seq))
    values = cast(
        Array,
        nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0)).apply(
            {"params": c_p["Dense_0"]}, c_post
        ),
    )[..., 0]
    a_loss, a_diag = _actor_loss_from_logits(logits, batch, config, method=method)
    v_loss, c_diag = _critic_loss_from_values(values, batch, config)
    return a_loss + config.value_coefficient * v_loss, (a_loss, a_diag, v_loss, c_diag)


def _mix_gate(actor_params: Tree, method: str) -> Tree:
    """Return MIX's gate weights inside an actor's parameter tree."""
    return actor_params["params"][gate_layer(is_recurrent_method(method))]["mix_gate"]


def _reads_gate(batch: PPOMinibatch) -> bool:
    """Return whether ``batch`` carries MIX's gated critic mixture."""
    return batch.critic_output is not None


def _with_gate_gradient(actor_grads: Tree, gate_grads: Tree, method: str) -> Tree:
    """Add the critic's gate gradient to the actor's own before clipping."""
    name = gate_layer(is_recurrent_method(method))
    params = actor_grads["params"]
    added = jax.tree.map(jnp.add, params[name]["mix_gate"], gate_grads)
    layer = {**params[name], "mix_gate": added}
    return {**actor_grads, "params": {**params, name: layer}}


def update_minibatch(
    state: PPOTrainState,
    batch: PPOMinibatch,
    config: PPOConfig = DEFAULT_PPO_CONFIG,
    *,
    method: str = "mappo",
) -> tuple[PPOTrainState, PPOMetrics]:
    """Average eligible groups and apply one separate actor/critic optimizer step.

    Parameters
    ----------
    state : PPOTrainState
        Actor parameters and complete optimizers for the selected sharing mode,
        plus one critic. PPO gradient groups do not duplicate these states.
    batch : PPOMinibatch
        Temporary grouped inputs. Its G axis must equal config.groups. Every
        field must follow the record's shape, epoch and sample-mask contracts.
    config : PPOConfig, default=DEFAULT_PPO_CONFIG
        Static clipping, optimizer and loss settings. Use the same optimizer
        structure that created state's actor and critic optimizer trees.
    method : {"mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac"}, \
default="mappo"
        Static model choice. Recurrent samples use (G,T,E,5); feedforward samples
        use (G,Q,5). Empty groups contribute no gradient weight in either case.

    Returns
    -------
    tuple[PPOTrainState, PPOMetrics]
        Successor network/optimizer state and scalar metrics. Actor and critic
        update independently. A network with no eligible samples retains all
        parameters and optimizer fields, including Adam momentum and counters,
        and reports zero associated losses/counts.

    Raises
    ------
    ValueError
        The batch's group count does not match config.groups.

    Notes
    -----
    Advantages, targets and old behavior values are fixed learner data; gradients
    do not flow into batch. Each group standardizes its own eligible advantages,
    except under "happo": there the caller must pass advantages already
    standardized over the whole batch, as update_ppo does, and they are used as
    given.
    Nonempty groups have equal gradient weight even when sample counts differ;
    empty groups do not dilute that average. These PPO gradient groups are
    separate from actor parameter groups. Class and slot modes preserve this
    loss and averaging, then clip and apply each parameter group's independent
    optimizer. A parameter group with no eligible actor sample stays unchanged.
    The all-empty actor and critic branches separately skip their network and
    optimizer work.

    Finite data, compatible parameter shapes and legal recorded actions are
    caller preconditions. Inputs remain unchanged. This supports jit with static
    config and makes no random draws, host callbacks, file writes or environment
    steps. An optimizer update is learner work, not newly collected experience.
    """
    method = validate_ppo_method(method)
    if batch.actions.shape[0] != config.groups:
        raise ValueError("Minibatch group count must match PPOConfig.groups.")
    _check_value_norm(state.value_norm, config.value_normalization)
    batch = jax.tree.map(jax.lax.stop_gradient, batch)
    target_mean = _mean(batch.targets, batch.critic_samples)
    target_std = jnp.sqrt(
        _mean(jnp.square(batch.targets - target_mean), batch.critic_samples)
    )
    value_norm = state.value_norm
    scale_mean, scale_std = jnp.float32(0), jnp.float32(1)
    if value_norm is not None:
        value_norm = jax.tree.map(
            jax.lax.stop_gradient,
            _update_value_norm(value_norm, batch.targets, batch.critic_samples),
        )
        scale_mean, variance = _value_norm_moments(value_norm)
        scale_std = jnp.sqrt(variance)
        batch = batch._replace(targets=_normalize_values(batch.targets, value_norm))
    sample_axes = tuple(range(1, batch.actions.ndim))
    actor_count = jnp.sum(batch.actor_samples, axis=sample_axes)
    critic_count = jnp.sum(batch.critic_samples, axis=sample_axes)

    def zero_group_gradients(params: Tree) -> Tree:
        """Create shape-matched zeros without running an empty network."""

        def zeros(value: Array) -> Array:
            """Add the group axis used by the gradient averaging boundary."""
            return jnp.zeros((config.groups, *value.shape), value.dtype)

        return jax.tree.map(zeros, params)

    use_aux = config.aux_ppo is not None
    if use_aux and (state.aux_params is None or state.aux_opt_state is None):
        raise ValueError("aux_ppo requires initialized aux_params and aux_opt_state")
    has_hyper = config.hypermarl is not None and config.hypermarl.enabled
    has_shapley = config.bm_poam is not None and config.bm_poam.shapley_loss_coef > 0.0
    if has_shapley and batch.shapley_targets is None:
        raise ValueError("SM-POAM requires PPOMinibatch.shapley_targets")
    uniform_check: Array | None = None
    uniform_slot_classes: Array | None = None
    if has_hyper and batch.class_ids is not None and batch.class_ids.size > 0:
        uniform_slot_classes = batch.class_ids.reshape(-1, batch.class_ids.shape[-1])[0]
        uniform_check = jnp.all(batch.class_ids == uniform_slot_classes)

    aux_metric_keys = (
        "aux_loss",
        "aux_raw_loss",
        "actions_loss",
        "observations_loss",
        "future_state_loss",
        "rewards_loss",
    )

    def actor_gradients(_: None) -> Tree:
        """Run the actor only when at least one group has policy samples."""
        if not use_aux:
            gradient = jax.value_and_grad(
                functools.partial(
                    _actor_loss_with_metrics,
                    method=method,
                    uniform_check=uniform_check,
                    uniform_slot_classes=uniform_slot_classes,
                ),
                has_aux=True,
            )
            found, a_grads = jax.vmap(gradient, in_axes=(None, 0, None))(
                state.actor_params, batch, config
            )
            return found, a_grads, (), None
        gradient = jax.value_and_grad(
            functools.partial(_actor_aux_loss_with_metrics, method=method),
            has_aux=True,
        )
        (_total, (a_loss, a_diag, aux_m)), (a_grads, aux_grads) = jax.vmap(
            gradient, in_axes=(None, 0, None)
        )((state.actor_params, state.aux_params), batch, config)
        return (a_loss, a_diag), a_grads, aux_grads, aux_m

    def empty_actor(_: None) -> Tree:
        """Supply zero metrics and gradients for an entirely absent actor loss."""
        zero = jnp.zeros(config.groups, jnp.float32)
        empty_aux = {name: zero for name in aux_metric_keys} if use_aux else None
        return (
            (zero, (zero, zero, zero)),
            zero_group_gradients(state.actor_params),
            zero_group_gradients(state.aux_params) if use_aux else (),
            empty_aux,
        )

    gate = _mix_gate(state.actor_params, method) if _reads_gate(batch) else None

    def _shapley_term(values: Array, group: PPOMinibatch) -> Array:
        """Compute SM-POAM team-sum Efficiency loss in raw reward units."""
        assert config.bm_poam is not None
        assert group.shapley_targets is not None
        if value_norm is not None:
            pred_raw = values * scale_std + scale_mean
            old_raw = group.old_values * scale_std + scale_mean
        else:
            pred_raw = values
            old_raw = group.old_values
        eff_loss = shapley_efficiency_value_loss(
            jnp.where(group.critic_samples, pred_raw, 0.0),
            jnp.where(group.critic_samples, old_raw, 0.0),
            group.shapley_targets,
            group.critic_samples,
            clip_epsilon=config.clip_epsilon,
            clip_value_loss=True,
            huber_delta=config.bm_poam.huber_delta,
        )
        return config.bm_poam.shapley_loss_coef * eff_loss

    def critic_loss(
        params: Tree, group: PPOMinibatch
    ) -> tuple[Array, tuple[Array, Array, Array, Array]]:
        """Keep the donor coefficient on base value loss and separate SM-POAM."""
        values, base_loss, diagnostics = _critic_values_and_loss(
            params,
            group,
            config,
            method=method,
            uniform_check=uniform_check,
            uniform_slot_classes=uniform_slot_classes,
        )
        total = config.value_coefficient * base_loss
        if has_shapley:
            total = total + _shapley_term(values, group)
        return total, (base_loss, *diagnostics)

    def gated_critic_loss(
        params: tuple[Tree, Tree], group: PPOMinibatch
    ) -> tuple[Array, tuple[Array, Array, Array, Array]]:
        """Compute base value loss w.r.t. critic parameters and MIX gate weights."""
        _, base_loss, diagnostics = _critic_values_and_loss(
            params[0],
            group,
            config,
            method=method,
            gate=params[1],
            uniform_check=uniform_check,
            uniform_slot_classes=uniform_slot_classes,
        )
        return base_loss, (base_loss, *diagnostics)

    def gated_shapley_loss(params: tuple[Tree, Tree], group: PPOMinibatch) -> Array:
        """Compute SM-POAM Efficiency loss w.r.t. critic and MIX gate weights."""
        values, _, _ = _critic_values_and_loss(
            params[0],
            group,
            config,
            method=method,
            gate=params[1],
            uniform_check=uniform_check,
            uniform_slot_classes=uniform_slot_classes,
        )
        return _shapley_term(values, group)

    def critic_gradients(_: None) -> Tree:
        """Run the critic only when at least one group has value samples."""
        if gate is None:
            found, grads = jax.vmap(
                jax.value_and_grad(critic_loss, has_aux=True), in_axes=(None, 0)
            )(state.critic_params, batch)
            return found, grads, ()
        found, (grads, gate_grads) = jax.vmap(
            jax.value_and_grad(gated_critic_loss, has_aux=True), in_axes=(None, 0)
        )((state.critic_params, gate), batch)
        scaled = jax.tree.map(
            functools.partial(jnp.multiply, config.value_coefficient), grads
        )
        if has_shapley:
            sh_grad_fn = cast(
                Callable[[tuple[Tree, Tree], PPOMinibatch], tuple[Tree, Tree]],
                jax.grad(gated_shapley_loss),
            )
            sh_grads, sh_gate_grads = jax.vmap(sh_grad_fn, in_axes=(None, 0))(
                (state.critic_params, gate), batch
            )
            scaled = jax.tree.map(jnp.add, scaled, sh_grads)
            gate_grads = jax.tree.map(jnp.add, gate_grads, sh_gate_grads)
        return found, scaled, gate_grads

    def empty_critic(_: None) -> Tree:
        """Supply zero metrics and gradients for an entirely absent value loss."""
        zero = jnp.zeros(config.groups, jnp.float32)
        return (
            (zero, (zero, zero, zero, zero)),
            zero_group_gradients(state.critic_params),
            () if gate is None else zero_group_gradients(gate),
        )

    def separate_gradients(
        _: None,
    ) -> tuple[
        tuple[Array, tuple[Array, Array, Array]],
        Tree,
        tuple[Array, tuple[Array, Array, Array]],
        Tree,
        Tree,
        Tree,
        dict[str, Array] | None,
    ]:
        """Run actor and critic gradient passes independently."""
        (a_loss, a_diag), a_grads, aux_g, aux_m = cast(
            tuple[
                tuple[Array, tuple[Array, Array, Array]],
                Tree,
                Tree,
                dict[str, Array] | None,
            ],
            jax.lax.cond(jnp.any(actor_count > 0), actor_gradients, empty_actor, None),
        )
        (_scaled, (v_loss, v_clip, v_mean, v_mse)), c_grads, g_grads = cast(
            tuple[tuple[Array, tuple[Array, Array, Array, Array]], Tree, Tree],
            jax.lax.cond(
                jnp.any(critic_count > 0), critic_gradients, empty_critic, None
            ),
        )
        return (
            (a_loss, a_diag),
            a_grads,
            (v_loss, (v_clip, v_mean, v_mse)),
            c_grads,
            g_grads,
            aux_g,
            aux_m,
        )

    if (
        method in ("mappo", "ippo")
        and config.parameter_sharing == "all"
        and batch.actor_features.shape[1] > 1
        and batch.model_output is None
        and gate is None
        and not has_hyper
        and not use_aux
        and not has_shapley
    ):

        def joint_gradients(
            _: None,
        ) -> tuple[
            tuple[Array, tuple[Array, Array, Array]],
            Tree,
            tuple[Array, tuple[Array, Array, Array]],
            Tree,
            Tree,
            Tree,
            dict[str, Array] | None,
        ]:
            """Differentiate actor and critic together through one joint GRU scan."""
            joint = jax.value_and_grad(
                functools.partial(
                    _joint_recurrent_loss_with_metrics,
                    config=config,
                    method=method,
                ),
                has_aux=True,
            )
            (_combined, (a_loss, a_diag, v_loss, c_diag)), (a_grads, c_grads) = (
                jax.vmap(joint, in_axes=(None, 0))(
                    (state.actor_params, state.critic_params), batch
                )
            )
            return (a_loss, a_diag), a_grads, (v_loss, c_diag), c_grads, (), (), None

        (
            (actor_loss, (entropy, kl, policy_clip)),
            actor_grads,
            (value_loss, (value_clip, value_mean, value_mse)),
            critic_grads,
            gate_grads,
            aux_grads,
            aux_metrics_groups,
        ) = cast(
            tuple[
                tuple[Array, tuple[Array, Array, Array]],
                Tree,
                tuple[Array, tuple[Array, Array, Array]],
                Tree,
                Tree,
                Tree,
                dict[str, Array] | None,
            ],
            jax.lax.cond(
                jnp.any(actor_count > 0) & jnp.any(critic_count > 0),
                joint_gradients,
                separate_gradients,
                None,
            ),
        )
    else:
        (
            (actor_loss, (entropy, kl, policy_clip)),
            actor_grads,
            (value_loss, (value_clip, value_mean, value_mse)),
            critic_grads,
            gate_grads,
            aux_grads,
            aux_metrics_groups,
        ) = separate_gradients(None)

    def average(tree: Tree, counts: Array) -> Tree:
        """Weight nonempty groups equally before optimizer clipping."""
        present = counts > 0
        weights = present.astype(jnp.float32) / jnp.maximum(jnp.sum(present), 1)

        def average_leaf(value: Array) -> Array:
            """Reduce one leaf's leading group axis with the shared weights."""
            return jnp.sum(
                value * weights.reshape((weights.size,) + (1,) * (value.ndim - 1)),
                axis=0,
            )

        return jax.tree.map(average_leaf, tree)

    actor_grads = average(actor_grads, actor_count)
    critic_grads = average(critic_grads, critic_count)
    if gate is not None:
        actor_grads = _with_gate_gradient(
            actor_grads, average(gate_grads, critic_count), method
        )
    actor_opt, critic_opt = _optimizers(config)

    def update(
        params: Tree,
        opt_state: Tree,
        grads: Tree,
        counts: Array,
        optimizer: optax.GradientTransformation,
    ) -> tuple[Tree, Tree]:
        """Skip both parameters and all optimizer leaves when no samples exist."""

        def apply(_: None) -> tuple[Tree, Tree]:
            """Apply the already averaged gradient once to this network."""
            delta, next_opt = optimizer.update(grads, opt_state, params)
            return optax.apply_updates(params, delta), next_opt

        def keep(_: None) -> tuple[Tree, Tree]:
            """Preserve the complete state when this network has no samples."""
            return params, opt_state

        return cast(
            tuple[Tree, Tree], jax.lax.cond(jnp.any(counts > 0), apply, keep, None)
        )

    groups = _batch_actor_groups(
        config.parameter_sharing,
        None
        if batch.actor_group is None
        else jnp.broadcast_to(batch.actor_group, batch.actions.shape),
        batch.actions.shape,
    )
    if groups is None:
        actor, actor_state = update(
            state.actor_params,
            state.actor_opt_state,
            actor_grads,
            actor_count,
            actor_opt,
        )
    else:
        present = _actor_group_presence(groups, batch.actor_samples)
        actor, actor_state = _update_actor_groups(
            state.actor_params, state.actor_opt_state, actor_grads, present, actor_opt
        )
    critic, critic_state = update(
        state.critic_params,
        state.critic_opt_state,
        critic_grads,
        critic_count,
        critic_opt,
    )
    aux_params: Tree = state.aux_params
    aux_opt_state: Tree = state.aux_opt_state
    if use_aux:
        aux_params, aux_opt_state = update(
            state.aux_params,
            state.aux_opt_state,
            average(aux_grads, actor_count),
            actor_count,
            actor_opt,
        )
    metrics = PPOMetrics(
        average(actor_loss, actor_count),
        average(entropy, actor_count),
        average(value_loss, critic_count),
        jnp.sum(actor_count),
        jnp.sum(critic_count),
        average(kl, actor_count),
        average(policy_clip, actor_count),
        average(value_clip, critic_count),
        optax.global_norm(actor_grads),
        optax.global_norm(critic_grads),
        target_mean,
        target_std,
        jnp.where(
            jnp.any(critic_count),
            average(value_mean, critic_count) * scale_std + scale_mean,
            0.0,
        ),
        jnp.sqrt(average(value_mse, critic_count)) * scale_std,
        jnp.where(jnp.any(critic_count), scale_mean, 0.0),
        jnp.where(jnp.any(critic_count), scale_std, 0.0),
        *(jnp.float32(0.0) for _ in range(4)),
        aux_metrics=(
            None
            if aux_metrics_groups is None
            else {
                name: average(val, actor_count)
                for name, val in aux_metrics_groups.items()
            }
        ),
    )
    return (
        PPOTrainState(
            actor,
            critic,
            actor_state,
            critic_state,
            value_norm,
            aux_params,
            aux_opt_state,
        ),
        metrics,
    )


def _reflected_minibatch(
    actor_inputs: ActorInput,
    mask: ActionMask,
    actions: Array,
    spawn_frame: str,
    game_partners: Array,
) -> tuple[ActorInput, Array, Array]:
    """Rebuild one minibatch's actor frame the way the actor saw it when acting.

    actor_inputs, mask and actions carry the leading (G,T,E,5) recurrent axes
    or (G,Q,5) feedforward axes of one
    minibatch: the rebuilt permitted view, the stored world-frame Core masks and
    the stored world-frame categorical indices. spawn_frame is "left".
    game_partners is Boolean with the same leading axes without the slot axis,
    plus (32,): the obstacle mirror partners of each picked game and step, from
    _compact_obstacle_partners of the same stored rows; it is shared by the
    game's five actors. Return the reflected view, the 198-way categorical mask
    in that frame and the indices mapped into it, so the recomputed log
    probability matches the action-time value for the same submitted move.
    Pure JAX.
    """
    flag = spawn_frame_flag(actor_inputs, spawn_frame)
    reflected, frame_mask = mirror_team_view(
        actor_inputs,
        mask,
        flag,
        obstacle_partners=jnp.broadcast_to(
            game_partners[..., None, :],
            actor_inputs.observation.map_obstacle_features.shape[:-1],
        ),
    )
    return (
        reflected,
        categorical_action_mask(frame_mask),
        mirror_action_indices(actions, flag),
    )


def update_recurrent_ppo(
    state: PPOTrainState,
    batch: PPOBatch,
    key: Array,
    config: PPOConfig = DEFAULT_PPO_CONFIG,
) -> tuple[PPOTrainState, PPOMetrics]:
    """Update from a compact Team A rollout using whole recurrent sequences.

    Parameters
    ----------
    state : PPOTrainState
        One learner's actor/critic parameters and separate optimizer states.
    batch : PPOBatch
        Compact collected Team A data with actions shaped (T,B,5). T must equal
        config.rollout_length. B must be positive and divisible by
        config.groups*config.minibatches. Every field must describe its paired
        decision/transition epoch and satisfy PPOBatch's shape contract.
    key : Array
        One fresh typed scalar or legacy uint32 (2,) Threefry key for sequence
        shuffles. Legacy keys require the Threefry default implementation.
        The caller owns future keys; no next key is returned.
    config : PPOConfig, default=DEFAULT_PPO_CONFIG
        Static grouping, epoch, minibatch, GAE and optimizer settings, and the
        spawn frame the stored actions were chosen in. The default's frame is
        "left", which reflects flagged rows before the log probability; pass a
        config with spawn_frame="world" for actions chosen in the world frame.
        Capture one fixed configuration when compiling this function.

    Returns
    -------
    tuple[PPOTrainState, PPOMetrics]
        Successor parameters/optimizer states and metrics whose fields have
        shape (epochs,minibatches). Sample counts measure learner use, including
        repeated use across epochs. Caller-owned recurrent carries are unchanged.

    Raises
    ------
    ValueError
        The key is not Threefry, T differs from rollout_length, the actor axis
        is not five, or B cannot fill/divide the configured groups and minibatches.

    Notes
    -----
    GAE is computed once from the supplied old values. Each epoch shuffles whole
    game sequences within each group, preserving time and actor order. Only
    the selected minibatch is encoded. PPO gradient groups share the selected
    actor and critic optimizers; actor parameter groups keep separate states.
    Death excludes policy samples while preserving value learning; inactive or
    padded rows are absent from both losses. Empty networks skip their update as
    documented by update_minibatch. When config.spawn_frame is "left", each
    minibatch's rebuilt view and mask are reflected and the
    stored world-frame indices are mapped into that frame before the log
    probability, exactly as at action time; "world" uses raw coordinates.

    Use jit around this numerical call. Paired fields, finite values and legal
    recorded actions remain caller preconditions. Inputs are immutable. No
    environment advances, checkpoint saves, file writes or new experience occur.
    """
    return update_ppo(state, batch, key, config)


def update_ppo(
    state: PPOTrainState,
    batch: PPOBatch,
    key: Array,
    config: PPOConfig = DEFAULT_PPO_CONFIG,
    *,
    method: str = "mappo",
) -> tuple[PPOTrainState, PPOMetrics]:
    """Update one PPO method from compact observations and fixed behavior data.

    Parameters
    ----------
    state : PPOTrainState
        Actor parameters for the selected sharing mode, critic parameters,
        and their optimizer/ValueNorm states.
    batch : PPOBatch
        Paired compact data with actions (T,B,5). T equals rollout_length.
        MAPPO and HAPPO require physical training features; IPPO requires None
        instead.
        Recurrent memory belongs to the input sequence, not the returned state.
    key : Array
        Fresh typed scalar or legacy (2,) Threefry key. The caller owns future
        keys. Group/epoch splitting follows the pinned donor.
    config : PPOConfig, default=DEFAULT_PPO_CONFIG
        Static loss, input-frame, normalization and update settings.
    method : {"mappo", "ippo", "ff_mappo", "ff_ippo", "happo", "tarmac"}, \
default="mappo"
        Static actor/critic and minibatch choice. IPPO shares each selected
        actor's encoded features with its separate local critic; with
        config.agent_specific_state, a centralized critic reads them too,
        beside the physical view. TarMAC is MAPPO's update with its actor
        replayed on the stored sender masks.

    Returns
    -------
    tuple[PPOTrainState, PPOMetrics]
        Updated numerical state and (epochs,minibatches) metric leaves. Sample
        counts include repeated learner use, not new environment transitions.

    Raises
    ------
    ValueError
        Method, Threefry key, shapes, minibatch divisibility or clipping-anchor
        presence is incompatible with the static settings, method is "happo"
        with parameter_sharing "all", the settings do not suit the method
        (``check_ppo_method_settings``), or batch.sender_mask is missing for
        "tarmac" or present for another method.

    Notes
    -----
    method "happo" keeps every input and the critic update of MAPPO and
    replaces the joint actor step with HAPPO's sequence (``_sequential_update``):
    one random group order per update, each group trained alone and weighted
    by the earlier groups' probability ratios. Its advantages are standardized
    once, over every actor's eligible rows of the whole batch, before the group
    passes, as HARL's per-agent mode (state_type "FP") does, adding HARL's 1e-5
    to the standard deviation; so each class keeps the relative size of its
    advantages, and the passes do not standardize again. That mode is HARL's
    match whatever the critic reads, because our advantages are per agent.

    config.input_scale scales the actor features and the physical critic view
    once, exactly as the networks would on their own.

    With batch.learner_active, the actor's loss, entropy and advantage
    standardization use the learner's active slots only. The critic's GAE,
    value loss and value normalization use the same slots, or every active
    slot when config.critic_use_uncontrolled is True.

    Compute GAE before shuffling. Recurrent updates keep whole game sequences
    and actor order. Feedforward updates shuffle time/game rows within each
    fixed group, retaining all five actors together. They require B divisible
    by groups and T*B divisible by groups*minibatches; recurrent updates require
    B divisible by groups*minibatches. Expand only each selected minibatch.
    Inputs remain unchanged; this pure JAX function performs no environment,
    reset or I/O work.
    Finite arrays, permitted inputs and legal recorded actions are preconditions.
    """
    method = validate_ppo_method(method)
    check_ppo_method_settings(method, config)
    recurrent = is_recurrent_method(method)
    if str(jax.random.key_impl(key)) != "threefry2x32":
        raise ValueError("PPO sequence shuffling requires Threefry random keys.")
    if (batch.sender_mask is None) == (method == "tarmac"):
        raise ValueError("TarMAC batches need stored sender masks; others need None")
    length, games, actors = batch.actions.shape
    if length != config.rollout_length or actors != 5:
        raise ValueError("PPO needs T=rollout_length and five actor slots")
    validate_ppo_batch_size(games, config, method=method)
    if method == "happo" and config.parameter_sharing == "all":
        raise ValueError(
            "HAPPO updates one actor group at a time; use parameter_sharing "
            "'class' (one actor per class) or 'none' (one per slot)"
        )
    if (batch.training_state is None) != uses_local_critic(method):
        raise ValueError("PPO method and critic training-state payload disagree")
    if not recurrent and any(
        not isinstance(memory, tuple) or len(cast(tuple[Tree, ...], memory)) != 0
        for memory in (batch.actor_memory, batch.critic_memory)
    ):
        raise ValueError("Feedforward PPO batches require empty memory tuples")
    batch = _owned_ppo_batch(
        batch, critic_use_uncontrolled=config.critic_use_uncontrolled
    )
    owned = (
        batch.active
        if batch.learner_active is None
        else batch.active & batch.learner_active
    )
    # The critic's slots: the learner's own, or every active teammate's.
    scored = batch.active if config.critic_use_uncontrolled else owned
    samples = batch.valid[..., None] & scored
    _check_value_norm(state.value_norm, config.value_normalization)
    if config.value_normalization:
        if batch.old_normalized_values is None:
            raise ValueError("Normalized PPO needs exact old network predictions")
        if (
            batch.old_normalized_values.shape != batch.old_values.shape
            or batch.old_normalized_values.dtype != jnp.float32
        ):
            raise ValueError("Old normalized predictions must match float32 value rows")
    elif batch.old_normalized_values is not None:
        raise ValueError(
            "Disabled normalization requires no normalized clipping anchors"
        )
    shapley_targets: Array | None = None
    if config.bm_poam is not None and config.bm_poam.enabled:
        rewards_for_returns = batch.rewards
        last_idx = jnp.max(
            jnp.where(batch.valid, jnp.arange(length)[:, None], 0), axis=0
        )
        final_mask = scored[last_idx, jnp.arange(games)]
        if config.bm_poam.shaped_reward_coef > 0.0:
            rewards_for_returns = shape_other_agent_rewards(
                batch.rewards,
                batch.old_values,
                batch.ended,
                batch.final_values,
                samples,
                final_mask,
                gamma=config.gamma,
                shaped_reward_coef=config.bm_poam.shaped_reward_coef,
                standardize_values=config.bm_poam.standardize_shaped_values,
                average_value_diff=config.bm_poam.average_value_diff,
            )
        if config.bm_poam.truncated_td_lambda:
            advantages, targets = compute_truncated_td_lambda_returns(
                rewards_for_returns,
                batch.old_values,
                batch.ended,
                batch.final_values,
                valid=samples,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
                horizon_m=config.bm_poam.horizon_m,
                reverse_geometric_distr=config.bm_poam.reverse_geometric_distr,
                boundary_mode=config.bm_poam.boundary_mode,
            )
        else:
            advantages, targets = calculate_gae(
                rewards_for_returns,
                batch.old_values,
                batch.ended,
                batch.final_values,
                valid=samples,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
            )
        if config.bm_poam.shapley_loss_coef > 0.0:
            active_f = batch.active.astype(batch.rewards.dtype)
            team_rewards = jnp.sum(
                batch.rewards * active_f, axis=-1, keepdims=True
            ) / jnp.maximum(jnp.sum(active_f, axis=-1, keepdims=True), 1.0)
            if config.bm_poam.truncated_td_lambda:
                shapley_targets = compute_shapley_efficiency_targets(
                    team_rewards,
                    batch.old_values,
                    batch.ended,
                    batch.final_values,
                    samples,
                    final_mask,
                    valid=batch.valid[..., None],
                    gamma=config.gamma,
                    gae_lambda=config.gae_lambda,
                    horizon_m=config.bm_poam.horizon_m,
                    reverse_geometric_distr=config.bm_poam.reverse_geometric_distr,
                    boundary_mode=config.bm_poam.boundary_mode,
                )
            else:
                team_v = jnp.sum(
                    jnp.where(samples, batch.old_values, 0.0), axis=-1, keepdims=True
                )
                team_final_v = jnp.sum(
                    jnp.where(final_mask, batch.final_values, 0.0),
                    axis=-1,
                    keepdims=True,
                )
                _, shapley_targets = calculate_gae(
                    team_rewards,
                    team_v,
                    batch.ended,
                    team_final_v,
                    valid=batch.valid[..., None],
                    gamma=config.gamma,
                    gae_lambda=config.gae_lambda,
                )
    else:
        advantages, targets = calculate_gae(
            batch.rewards,
            batch.old_values,
            batch.ended,
            batch.final_values,
            valid=samples,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
    if method == "happo":
        # HARL's per-agent mode (state_type "FP"): one mean and standard
        # deviation over every actor's eligible rows.
        advantages = _standardized(
            advantages, batch.valid[..., None] & owned & batch.alive, epsilon=1e-5
        )
    group_games = games // config.groups
    group_rows = group_games if recurrent else length * group_games
    minibatch_rows = group_rows // config.minibatches
    keys = jax.random.split(key, config.groups)

    def take(value: Array, selected: Array) -> Array:
        """Gather selected sequences or time/game rows from compact data."""
        if recurrent:
            return jnp.swapaxes(jnp.take(value, selected, axis=1), 0, 1)
        time = selected // group_games
        lane = selected % group_games + jnp.arange(config.groups)[:, None] * group_games
        return value[time, lane]

    def minibatch_rows_of(order: Array) -> Array:
        """Turn per-group row orders (G,rows) into (minibatches,G,rows) picks."""
        indices = order
        if recurrent:
            indices = indices + jnp.arange(config.groups)[:, None] * group_games
        return indices.reshape(
            config.groups, config.minibatches, minibatch_rows
        ).swapaxes(0, 1)

    scale = _input_scale(config.input_scale)
    # The networks read the inputs encode has already scaled.
    unscaled = dataclasses.replace(config, input_scale=1.0)
    # Obstacle mirror partners of every stored game and step, matched once an
    # update from the compact rows instead of once a minibatch from the
    # expanded actor input; (T,B,32). Under "world" nothing reads it, and the
    # compiled update drops it.
    partners = _compact_obstacle_partners(batch.observations)
    if config.aux_ppo is not None and batch.aux_batch is None:
        raise ValueError("aux_ppo requires PPOBatch.aux_batch")

    def encode(
        selected: Array,
        group: Array | None = None,
        aux_key: Array | None = None,
    ) -> PPOMinibatch:
        """Expand only selected compact observations into one minibatch.

        group, for HAPPO's recurrent passes, keeps one actor group's row of
        every step and game before the per-actor feature encoding, so the slot
        axis is 1: the slot whose group is ``group`` (the first, if a roster
        repeated a class, which HAPPO's settings refuse), its memory from the
        sequence's first step, and samples only where that slot is the group's.
        A slot changes only at a reset, where memory restarts, so the kept rows
        replay its recurrence exactly. actor_group is then (G,1,1,1), naming
        that one group for every row, so the actor runs as one dense network
        on its weights. None keeps all five actors.

        The encoded actor features and the physical critic view are multiplied
        by config.input_scale here, once, so the actor and the critics read one
        shared scaled array; the networks then run with input_scale 1.0.
        """

        def pick(value: Array) -> Array:
            """Gather this minibatch's rows of one compact field."""
            return take(value, selected)

        compact = jax.tree.map(pick, batch.observations)
        expand = build_team_actor_input
        for _ in range(3 if recurrent else 2):
            expand = jax.vmap(expand, in_axes=(0, None))
        actor_inputs = expand(compact, 0)
        groups = (
            None
            if config.parameter_sharing == "all"
            else _actor_groups(actor_inputs, config.parameter_sharing)
        )
        mask = jax.tree.map(pick, batch.action_mask)
        actions = pick(batch.actions)
        if config.spawn_frame == "world":
            view, mask = actor_inputs, categorical_action_mask(mask)
        else:
            view, mask, actions = _reflected_minibatch(
                actor_inputs, mask, actions, config.spawn_frame, pick(partners)
            )
        member = pick(owned)
        slot = None
        owners = groups
        if group is not None:
            mine = cast(Array, groups) == group
            slot = jnp.argmax(mine, axis=-1)
            member = member & mine
            owners = jnp.broadcast_to(group.astype(jnp.int32), (len(selected), 1, 1, 1))

        def keep(value: Array) -> Array:
            """Keep all five slots, or the group's slot of a (G,T,E,5,...) field."""
            if slot is None:
                return value
            index = slot.reshape(*slot.shape, *(1,) * (value.ndim - slot.ndim))
            return jnp.take_along_axis(value, index, axis=3)

        def first(memory: Array) -> Array:
            """Keep all memories, or the group slot's (G,E,5,H) one at step 0."""
            if slot is None:
                return memory
            return jnp.take_along_axis(memory, slot[:, 0, :, None, None], axis=2)

        features = encode_actor_inputs(jax.tree.map(keep, view))
        if scale != 1.0:
            features = features * scale
        critic = features
        if batch.training_state is not None:
            physical = pick(batch.training_state)
            if scale != 1.0:
                physical = physical * scale
            # An agent-specific critic projects the physical view once per game
            # and broadcasts the projection, so it takes the compact view.
            critic = (
                jnp.broadcast_to(
                    physical[..., None, :],
                    (*features.shape[:-1], physical.shape[-1]),
                )
                if recurrent and not config.agent_specific_state
                else physical
            )
        lane_shape = features.shape[:-1]
        valid = jnp.broadcast_to(pick(batch.valid)[..., None], lane_shape)
        starts = jnp.broadcast_to(pick(batch.episode_start)[..., None], lane_shape)
        member = keep(member)
        senders = None if batch.sender_mask is None else pick(batch.sender_mask)
        handed = None
        if batch.handed is not None:
            flag = (
                None
                if config.spawn_frame == "world"
                else spawn_frame_flag(actor_inputs, config.spawn_frame)
            )
            block = _handed_features(jax.tree.map(pick, batch.handed), flag)
            handed = keep(cast(Array, block))
        output = None if batch.model_output is None else keep(pick(batch.model_output))
        gated = None if batch.critic_output is None else keep(pick(batch.critic_output))
        class_ids = (
            keep(_actor_groups(actor_inputs, "class"))
            if (config.hypermarl is not None and config.hypermarl.enabled)
            else None
        )
        aux_rows: Tree | None = None
        if config.aux_ppo is not None:
            assert batch.aux_batch is not None
            from marl_battlegrounds.baselines.agent_models.hosts import model_rows

            picked_aux = jax.tree.map(pick, batch.aux_batch._replace(memory=()))
            aux_rows, _ = jax.vmap(
                functools.partial(
                    model_rows,
                    config=config,
                    lookahead=config.aux_ppo.lookahead,
                    include_features=False,
                )
            )(picked_aux)
        return PPOMinibatch(
            features,
            critic,
            keep(mask),
            keep(actions),
            keep(pick(batch.old_log_prob)),
            keep(
                pick(
                    batch.old_values
                    if batch.old_normalized_values is None
                    else batch.old_normalized_values
                )
            ),
            keep(pick(advantages)),
            keep(pick(targets)),
            starts,
            valid,
            valid & member & keep(pick(batch.alive)),
            valid
            & (keep(pick(batch.active)) if config.critic_use_uncontrolled else member),
            first(batch.actor_memory[selected]) if recurrent else (),
            first(batch.critic_memory[selected]) if recurrent else (),
            owners,
            sender_mask=senders,
            handed=handed,
            model_output=output,
            critic_output=gated,
            class_ids=class_ids,
            aux_rows=aux_rows,
            aux_key=aux_key,
            shapley_targets=(
                None if shapley_targets is None else pick(shapley_targets)
            ),
        )

    def run_epochs(
        current: PPOTrainState,
        epoch_keys: Array,
        build: Callable[..., PPOMinibatch],
    ) -> tuple[PPOTrainState, Array, PPOMetrics]:
        """Run config.epochs shuffled passes; build makes each picked minibatch."""

        def epoch(
            carry: tuple[PPOTrainState, Array], unused: None
        ) -> tuple[tuple[PPOTrainState, Array], PPOMetrics]:
            """Shuffle whole recurrent sequences or feedforward time/game rows."""
            del unused
            current, epoch_keys = carry
            split = jax.vmap(functools.partial(jax.random.split, num=3))(epoch_keys)
            next_keys, shuffle_keys, aux_epoch_keys = (
                split[:, 0],
                split[:, 1],
                split[:, 2],
            )
            permutations = jax.vmap(
                functools.partial(jax.random.permutation, x=group_rows)
            )(shuffle_keys)
            if config.aux_ppo is not None:
                mb_aux_keys = jax.vmap(
                    functools.partial(jax.random.split, num=config.minibatches)
                )(aux_epoch_keys).swapaxes(0, 1)

                def minibatch_aux(
                    current: PPOTrainState, item: tuple[Array, Array]
                ) -> tuple[PPOTrainState, PPOMetrics]:
                    """Apply one optimizer step with an aux-PPO key."""
                    selected, mb_key = item
                    return update_minibatch(
                        current,
                        build(selected, aux_key=mb_key),
                        unscaled,
                        method=method,
                    )

                current, metrics = jax.lax.scan(
                    minibatch_aux,
                    current,
                    (minibatch_rows_of(permutations), mb_aux_keys),
                )
                return (current, next_keys), metrics

            def minibatch(
                current: PPOTrainState, selected: Array
            ) -> tuple[PPOTrainState, PPOMetrics]:
                """Apply one optimizer step to one prepared minibatch."""
                return update_minibatch(
                    current, build(selected), unscaled, method=method
                )

            current, metrics = jax.lax.scan(
                minibatch, current, minibatch_rows_of(permutations)
            )
            return (current, next_keys), metrics

        (current, epoch_keys), metrics = jax.lax.scan(
            epoch, (current, epoch_keys), None, length=config.epochs
        )
        return current, epoch_keys, metrics

    if method != "happo":
        state, _, metrics = run_epochs(state, keys, encode)
        return state, metrics
    return _sequential_update(
        state,
        batch,
        unscaled,
        method=method,
        order_key=jax.random.fold_in(key, _HAPPO_ORDER_TAG),
        keys=keys,
        run_epochs=run_epochs,
        encode=encode,
        unshuffled=minibatch_rows_of(
            jnp.broadcast_to(jnp.arange(group_rows), (config.groups, group_rows))
        ),
    )


def _happo_factor(factor: Array, log_ratio: Array, updated: Array) -> Array:
    """Fold one updated group's probability ratios into HAPPO's factor.

    Parameters
    ----------
    factor : Array
        Float32 (T,B): the product of the earlier groups' ratios at each step
        and game, 1 before the first group.
    log_ratio : Array
        Float32 (T,B): the just-updated group's ``log pi_new - log pi_old`` for
        its taken action at each step and game (its one row there).
    updated : Array
        Bool (T,B): where that group had a policy sample. Elsewhere (no such
        class in the game, or a dead, inactive or padded row) it contributes 1.

    Returns
    -------
    Array
        Float32 (T,B): factor times ``exp(log_ratio)`` where updated, with no
        gradient.
    """
    return jax.lax.stop_gradient(factor * jnp.where(updated, jnp.exp(log_ratio), 1.0))


def _sequential_update(
    state: PPOTrainState,
    batch: PPOBatch,
    config: PPOConfig,
    *,
    method: str,
    order_key: Array,
    keys: Array,
    run_epochs: Callable[
        [PPOTrainState, Array, Callable[[Array], PPOMinibatch]],
        tuple[PPOTrainState, Array, PPOMetrics],
    ],
    encode: Callable[[Array, Array | None], PPOMinibatch],
    unshuffled: Array,
) -> tuple[PPOTrainState, PPOMetrics]:
    """Apply HAPPO's update: the critic once, then each actor group in turn.

    Parameters
    ----------
    state : PPOTrainState
        The learner before this update; its actor has one parameter group per
        class (or slot), each with its own optimizer state.
    batch : PPOBatch
        The owned compact recurrent rollout, actions (T,B,5).
    config : PPOConfig
        Static settings; parameter_sharing is "class" or "none". update_ppo
        passes input_scale 1.0, because encode has already scaled the inputs
        every pass reads, the ratio pass included.
    method : str
        "happo".
    order_key : Array
        Key for this update's random group order (one permutation of five),
        folded from the update key with its own tag.
    keys : Array
        Per-gradient-group shuffle keys, continued through every pass.
    run_epochs, encode : callable
        update_ppo's shuffled epoch loop and minibatch builder, so every pass
        prepares minibatches exactly as the joint update does; encode with a
        group keeps only that group's row.
    unshuffled : Array
        (minibatches,G,rows) picks covering every game once, in order, for the
        log-probability passes.

    Returns
    -------
    tuple[PPOTrainState, PPOMetrics]
        The updated learner and (epochs,minibatches) metrics: critic fields
        from the critic pass; actor fields averaged over the five group passes,
        weighted by their actor sample counts (summed in actor_samples).

    Notes
    -----
    Kuba et al., ICLR 2022, as in HARL's ``on_policy_ha_runner``: one random
    group order per update; the factor starts at 1 for every step and game and,
    after each group's epochs, is multiplied by that group's new-to-old
    probability ratio on its own row (1 where it had no policy sample). The
    factor weights the next groups' clipped surrogates
    (``PPOMinibatch.actor_weight``); it carries no gradient. The critic pass
    equals MAPPO's critic update. Each actor pass and log-probability pass
    encodes and runs the actor on its group's row only, as one dense network
    on that group's weights (no grouped route), and moves only that group's
    parameters and optimizer state. Advantages are the joint update's,
    standardized once by update_ppo over every actor's eligible rows of the
    whole batch (HARL's per-agent mode); the actor passes use them as given.
    Pure JAX; no I/O.
    """

    def critic_only(selected: Array) -> PPOMinibatch:
        """Keep every critic sample and no actor sample."""
        encoded = encode(selected, None)
        return encoded._replace(actor_samples=jnp.zeros_like(encoded.actor_samples))

    state, keys, critic_metrics = run_epochs(state, keys, critic_only)
    length, games = batch.actions.shape[:2]

    def log_ratios(params: Tree, group: Array) -> tuple[Array, Array]:
        """Return (T,B) new-to-old log ratios of the group's row and its samples."""

        def group_logits(minibatch: PPOMinibatch) -> Array:
            """Return one gradient group's logits under the given actor."""
            return _actor_logits(params, minibatch, config, method=method)

        def one(carry: None, selected: Array) -> tuple[None, tuple[Array, Array]]:
            """Read one unshuffled minibatch's group rows."""
            column = encode(selected, group)
            logits = jax.vmap(group_logits)(column)
            logp = action_log_prob(logits, column.action_mask, column.actions)
            return carry, (
                (logp - column.old_log_prob)[..., 0],
                column.actor_samples[..., 0],
            )

        # Outputs are (minibatches,G,T,rows); game b = g * G_games + m * rows + r.
        _, (log_ratio, updated) = jax.lax.scan(one, None, unshuffled)

        def reorder(value: Array) -> Array:
            """Put scan outputs back in (T,B) step and game order."""
            return jnp.transpose(value, (2, 1, 0, 3)).reshape(length, games)

        return reorder(log_ratio), reorder(updated)

    def one_group(
        carry: tuple[PPOTrainState, Array, Array], group: Array
    ) -> tuple[
        tuple[PPOTrainState, Array, Array],
        tuple[PPOMetrics, tuple[Array, Array, Array, Array, Array]],
    ]:
        """Update one actor group with the factor, then fold its ratio in.

        Also return the factor's sums over the group's training rows: their
        count, the sum and sum of squares of factor - 1, minimum and maximum.
        """
        current, pass_keys, factor = carry

        def actor_only(selected: Array) -> PPOMinibatch:
            """Keep only this group's rows, weighted by the factor, no critic."""
            column = encode(selected, group)
            weight = jnp.swapaxes(jnp.take(factor, selected, axis=1), 0, 1)
            return column._replace(
                critic_samples=jnp.zeros_like(column.critic_samples),
                actor_weight=weight[..., None],
            )

        current, pass_keys, metrics = run_epochs(current, pass_keys, actor_only)
        log_ratio, updated = log_ratios(current.actor_params, group)
        # The factor this group trained with, over its training rows only,
        # centered on 1 so float32 keeps small spreads.
        trained = jnp.where(updated, factor - 1.0, 0.0)
        spread = (
            jnp.sum(updated.astype(jnp.float32)),
            jnp.sum(trained),
            jnp.sum(jnp.square(trained)),
            jnp.min(jnp.where(updated, factor, jnp.inf)),
            jnp.max(jnp.where(updated, factor, -jnp.inf)),
        )
        folded = _happo_factor(factor, log_ratio, updated)
        return (current, pass_keys, folded), (metrics, spread)

    order = jax.random.permutation(order_key, 5)
    start = (state, keys, jnp.ones((length, games), jnp.float32))
    (state, _, _), (actor_metrics, spread) = jax.lax.scan(one_group, start, order)
    rows, sums, squares, lows, highs = spread
    trained_rows = jnp.sum(rows)
    shift = jnp.sum(sums) / jnp.maximum(trained_rows, 1.0)
    variance = jnp.sum(squares) / jnp.maximum(trained_rows, 1.0) - jnp.square(shift)
    mean = 1.0 + shift
    factor_stats = jnp.where(
        trained_rows > 0,
        jnp.stack(
            [mean, jnp.sqrt(jnp.maximum(variance, 0.0)), jnp.min(lows), jnp.max(highs)]
        ),
        0.0,
    )
    counts = actor_metrics.actor_samples.astype(jnp.float32)
    total = jnp.sum(counts, axis=0)

    def weighted(value: Array) -> Array:
        """Average one actor field over the group passes by sample count."""
        return jnp.sum(value * counts, axis=0) / jnp.maximum(total, 1.0)

    return state, critic_metrics._replace(
        actor_loss=weighted(actor_metrics.actor_loss),
        entropy=weighted(actor_metrics.entropy),
        actor_samples=jnp.sum(actor_metrics.actor_samples, axis=0),
        approx_kl=weighted(actor_metrics.approx_kl),
        policy_clip_fraction=weighted(actor_metrics.policy_clip_fraction),
        actor_grad_norm=weighted(actor_metrics.actor_grad_norm),
        **{
            name: jnp.full_like(critic_metrics.actor_loss, value)
            for name, value in zip(
                ("factor_mean", "factor_std", "factor_min", "factor_max"),
                factor_stats,
                strict=True,
            )
        },
    )
