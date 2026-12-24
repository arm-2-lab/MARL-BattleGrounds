"""Backend-free configuration dataclasses for the agent-modeling methods.

This module uses only the Python standard library (zero JAX, Flax, Optax, NumPy,
or ``marl_battlegrounds.core`` imports) so ``baselines.config`` and
``training.config`` can validate and serialize ``PPOConfig`` settings without
loading numerical backends.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Literal, cast

type BoundaryMode = Literal["bootstrap_last", "zero"]
type CapabilityMode = Literal["fixed", "learned_embeddings"]

_VALID_CAPABILITY_MODES = frozenset({"fixed", "learned_embeddings"})


def _check_int(value: object, name: str, *, minimum: int = 1) -> None:
    """Validate that ``value`` is a plain Python int >= ``minimum``."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def _check_real(value: object, name: str, *, allow_zero: bool = False) -> None:
    """Validate that ``value`` is a finite positive (or nonnegative) real."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (value < 0.0 if allow_zero else value <= 0.0)
    ):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be a finite number {bound}, got {value!r}")


@dataclass(frozen=True)
class POAMConfig:
    """Configuration for the environment-free POAM encoder-decoder module.

    Parameters
    ----------
    ed_hidden_dim : int, default=64
        Hidden width of the encoder GRU, post-GRU hidden layers, and both
        decoder branches.
    embed_dim : int, default=64
        Output dimensionality of the teammate-modeling embedding vector
        concatenated (detached) into the host actor and critic.
    n_ed_hidden_layers : int, default=1
        Number of post-GRU ReLU hidden layers in the encoder and hidden layers
        after the first layer in each decoder branch. Must be at least 0.
    ed_lr : float, default=5e-4
        Adam learning rate for the separate encoder-decoder optimizer.
    adam_eps : float, default=1e-5
        Adam denominator epsilon for the separate encoder-decoder optimizer,
        matching upstream ``optim_eps = 1e-5``.
    ed_grad_norm_clip : float, default=5.0
        Global L2 gradient-norm clip threshold for encoder-decoder updates.
    ed_epochs : int, default=1
        Number of encoder-decoder passes per outer PPO minibatch/update.
    obs_loss_weight : float, default=1.0
        Multiplier on the observation reconstruction loss relative to the
        action cross-entropy loss. ``1.0`` matches upstream ``obs_loss +
        act_loss`` verbatim.
    ed_bce_loss : bool, default=False
        When True, apply a sigmoid to decoded observations and compute binary
        cross-entropy instead of mean-squared error. Cross-entropy needs targets
        in [0, 1], and wall angles reach -1, so on maps with angled walls the
        reported loss can fall below zero. Prefer the default there.
    ed_model_uncontrolled_only : bool, default=False
        When True, target only uncontrolled teammates; when False, model all
        other active teammates of trainable modelers. True needs a run with frozen
        partners (``TrainConfig.partners``): without them there is no teammate to
        model, and the encoder and decoder do not train.
    strict_upstream_act_mask : bool, default=False
        When True, default mask construction reproduces ``poam_learner.py``
        line 293 verbatim. When False, both observation and action masks follow
        the caller's clean teammate mask.
    use_orthogonal_init : bool, default=True
        When True, initialize the encoder GRU kernels orthogonally (gain 1.0);
        when False, use Glorot uniform initialization.
    encoder_gain : float, default=0.01
        Orthogonal gain for the encoder's post-GRU and embedding linear layers.
    decoder_gain : float, default=0.01
        Orthogonal gain for every decoder linear layer.
    """

    ed_hidden_dim: int = 64
    embed_dim: int = 64
    n_ed_hidden_layers: int = 1
    ed_lr: float = 5e-4
    adam_eps: float = 1e-5
    ed_grad_norm_clip: float = 5.0
    ed_epochs: int = 1
    obs_loss_weight: float = 1.0
    ed_bce_loss: bool = False
    ed_model_uncontrolled_only: bool = False
    strict_upstream_act_mask: bool = False
    use_orthogonal_init: bool = True
    encoder_gain: float = 0.01
    decoder_gain: float = 0.01
    acting: ClassVar[tuple[str, ...]] = (
        "ed_hidden_dim",
        "embed_dim",
        "n_ed_hidden_layers",
    )
    lookahead: ClassVar[int] = 0

    def __post_init__(self) -> None:
        """Validate all POAM configuration fields on construction."""
        validate_poam_config(self)


def validate_poam_config(config: POAMConfig) -> None:
    """Validate all fields of a ``POAMConfig`` on the host.

    Parameters
    ----------
    config : POAMConfig
        Configuration to check.

    Raises
    ------
    ValueError
        Any dimension, learning rate, clip norm, weight, gain, or boolean flag
        is out of range or has an invalid type.
    """
    _check_int(config.ed_hidden_dim, "ed_hidden_dim", minimum=1)
    _check_int(config.embed_dim, "embed_dim", minimum=1)
    _check_int(config.n_ed_hidden_layers, "n_ed_hidden_layers", minimum=0)
    _check_int(config.ed_epochs, "ed_epochs", minimum=1)
    _check_real(config.ed_lr, "ed_lr")
    _check_real(config.adam_eps, "adam_eps")
    _check_real(config.ed_grad_norm_clip, "ed_grad_norm_clip")
    _check_real(config.obs_loss_weight, "obs_loss_weight", allow_zero=True)
    _check_real(config.encoder_gain, "encoder_gain")
    _check_real(config.decoder_gain, "decoder_gain")
    for name in (
        "ed_bce_loss",
        "ed_model_uncontrolled_only",
        "strict_upstream_act_mask",
        "use_orthogonal_init",
    ):
        if type(getattr(config, name)) is not bool:
            raise ValueError(f"{name} must be a bool")


@dataclass(frozen=True)
class MIXConfig:
    """Settings for MIX at the authors' published defaults.

    Parameters
    ----------
    reward_horizon : int, default=5
        Number of steps of own reward summed to form the contrastive return target.
    state_horizon : int, default=2
        Look-ahead steps for the future-state observation decoder.
    contrastive_temperature : float, default=0.2
        InfoNCE softmax temperature for the rewards head.
    model_learning_rate : float, default=3e-4
        Adam learning rate for the four encoder-decoder pairs.
    model_hidden_size : int, default=128
        Hidden width of each encoder LSTM/MLP and each decoder.
    embedding_size : int, default=20
        Width of each of the four embeddings mixed by ``MixGate``.

    Raises
    ------
    ValueError
        Any count is not a positive Python int, or learning rate/temperature is
        not a finite positive real number.
    """

    reward_horizon: int = 5
    state_horizon: int = 2
    contrastive_temperature: float = 0.2
    model_learning_rate: float = 3e-4
    model_hidden_size: int = 128
    embedding_size: int = 20
    acting: ClassVar[tuple[str, ...]] = ("model_hidden_size", "embedding_size")

    def __post_init__(self) -> None:
        """Validate all MIX configuration fields on construction."""
        for name in (
            "reward_horizon",
            "state_horizon",
            "model_hidden_size",
            "embedding_size",
        ):
            _check_int(getattr(self, name), name, minimum=1)
        for name in ("contrastive_temperature", "model_learning_rate"):
            _check_real(getattr(self, name), name)

    @property
    def lookahead(self) -> int:
        """Number of future steps needed beyond the current training step."""
        return max(self.reward_horizon - 1, self.state_horizon)


@dataclass(frozen=True)
class BMPOAMConfig:
    """Configuration for BM-POAM truncated returns and optional SM-POAM terms.

    Attributes
    ----------
    truncated_td_lambda : bool, default=False
        When ``True``, replace standard GAE with horizon-``horizon_m`` truncated
        ``TTD(lambda, m)`` returns.
    horizon_m : int, default=31
        Positive integer truncation horizon ``m`` for ``TTD(lambda, m)``.
    reverse_geometric_distr : bool, default=False
        When ``True``, reverse the truncated geometric weight vector over
        horizons ``1..m``.
    boundary_mode : {"bootstrap_last", "zero"}, default="bootstrap_last"
        How horizons reaching past the end of a rollout chunk are handled.
    shaped_reward_coef : float, default=0.0
        Nonnegative weight on SM-POAM's other-agent potential reward shaping.
    shapley_loss_coef : float, default=0.0
        Nonnegative weight on SM-POAM's team-sum Efficiency value loss. Its target
        is the mean reward of the team's scored agents, so give every agent the
        same team reward, for example with ``combat_support_team_reward``.
    standardize_shaped_values : bool, default=False
        When ``True`` and ``shaped_reward_coef > 0``, standardize expanded
        other-agent value tensors before computing potential differences.
    average_value_diff : bool, default=False
        When ``True``, divide the other-agent potential sum by agent count ``M``.
    huber_delta : float or None, default=None
        Optional positive Huber threshold for the Efficiency value loss.
    """

    truncated_td_lambda: bool = False
    horizon_m: int = 31
    reverse_geometric_distr: bool = False
    boundary_mode: BoundaryMode = "bootstrap_last"
    shaped_reward_coef: float = 0.0
    shapley_loss_coef: float = 0.0
    standardize_shaped_values: bool = False
    average_value_diff: bool = False
    huber_delta: float | None = None

    def __post_init__(self) -> None:
        """Validate all BM-POAM/SM-POAM fields on construction."""
        validate_bm_poam_config(self)

    @property
    def enabled(self) -> bool:
        """Whether any BM-POAM or SM-POAM mechanism is active."""
        return (
            self.truncated_td_lambda
            or self.shaped_reward_coef > 0.0
            or self.shapley_loss_coef > 0.0
        )

    @property
    def uses_sm_poam(self) -> bool:
        """Whether SM-POAM reward shaping or team-sum Efficiency loss is active."""
        return self.shaped_reward_coef > 0.0 or self.shapley_loss_coef > 0.0


def validate_bm_poam_config(config: BMPOAMConfig) -> None:
    """Validate every field of a ``BMPOAMConfig`` before tracing or training.

    Parameters
    ----------
    config : BMPOAMConfig
        Configuration instance to check.

    Raises
    ------
    ValueError
        Any field is invalid.
    """
    for name in (
        "truncated_td_lambda",
        "reverse_geometric_distr",
        "standardize_shaped_values",
        "average_value_diff",
    ):
        if type(getattr(config, name)) is not bool:
            raise ValueError(f"{name} must be a bool")
    _check_int(config.horizon_m, "horizon_m", minimum=1)
    if config.boundary_mode not in ("bootstrap_last", "zero"):
        raise ValueError(
            "boundary_mode must be 'bootstrap_last' or 'zero', "
            f"got {config.boundary_mode!r}"
        )
    _check_real(config.shaped_reward_coef, "shaped_reward_coef", allow_zero=True)
    _check_real(config.shapley_loss_coef, "shapley_loss_coef", allow_zero=True)
    if config.huber_delta is not None:
        _check_real(config.huber_delta, "huber_delta")


@dataclass(frozen=True)
class HyperMARLConfig:
    """Configuration for HyperMARL post-GRU hypernetwork layers.

    Attributes
    ----------
    enabled : bool, default=False
        Whether to generate post-GRU actor and critic feedforward layers
        with ``MLPHyperNetwork``.
    hypernet_hidden_dims : tuple[int, ...], default=(64,)
        Hidden widths for each weight-generator and bias-generator MLP.
    init_scale : float, default=sqrt(2)
        Orthogonal gain used by ``hypernet_init`` for generated hidden layers.
    use_bias : bool, default=True
        Whether dense layers inside the hypernetwork include bias terms.
    strip_slices : tuple[tuple[int, int], ...], default=()
        Half-open ``(start, end)`` feature slices zeroed before the shared trunk.
    capability_mode : {"fixed", "learned_embeddings"}, default="fixed"
        Conditioning source for the hypernetwork.
    embedding_dim : int, default=4
        Width of each row in ``AgentEmbeddingTable`` in learned mode.
    capability_scale : float, default=1.0
        Static positive scalar multiplying fixed capability inputs before the
        hypernetwork's first layer (for example ``1.0 / capability_rms_norm(table)``
        so nominal capability vectors match ``hypernet_init``'s unit-norm scale
        without erasing continuous capability scaling). Ignored in learned mode.
    """

    enabled: bool = False
    hypernet_hidden_dims: tuple[int, ...] = (64,)
    init_scale: float = math.sqrt(2.0)
    use_bias: bool = True
    strip_slices: tuple[tuple[int, int], ...] = ()
    capability_mode: CapabilityMode = "fixed"
    embedding_dim: int = 4
    capability_scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate all HyperMARL configuration fields on construction."""
        validate_hypermarl_config(self)


def validate_hypermarl_config(config: HyperMARLConfig) -> None:
    """Validate a ``HyperMARLConfig`` instance.

    Parameters
    ----------
    config : HyperMARLConfig
        Configuration to validate.

    Raises
    ------
    ValueError
        Any hypernetwork hidden width, scale, mode, embedding dim, or slice is invalid.
    """
    for name in ("enabled", "use_bias"):
        if type(getattr(config, name)) is not bool:
            raise ValueError(f"{name} must be a bool")
    if (
        not isinstance(cast(object, config.hypernet_hidden_dims), tuple)
        or len(config.hypernet_hidden_dims) == 0
    ):
        raise ValueError(
            "hypernet_hidden_dims must be a non-empty tuple of positive ints."
        )
    for width in config.hypernet_hidden_dims:
        _check_int(width, "hypernet_hidden_dims entry", minimum=1)
    _check_real(config.init_scale, "init_scale")
    if config.capability_mode not in _VALID_CAPABILITY_MODES:
        raise ValueError(
            f"capability_mode must be one of {sorted(_VALID_CAPABILITY_MODES)}, "
            f"got {config.capability_mode!r}."
        )
    _check_int(config.embedding_dim, "embedding_dim", minimum=1)
    _check_real(config.capability_scale, "capability_scale")
    if not isinstance(cast(object, config.strip_slices), tuple):
        raise ValueError("strip_slices must be a tuple of (start, end) int tuples.")
    for entry in config.strip_slices:
        if not isinstance(cast(object, entry), tuple) or len(entry) != 2:
            raise ValueError(
                f"Each strip_slices entry must be a (start, end) tuple, got {entry!r}."
            )
        start, end = entry
        if type(start) is not int or type(end) is not int or start < 0 or end <= start:
            raise ValueError(
                "Each strip_slices entry must satisfy 0 <= start < end with int "
                f"endpoints, got {(start, end)!r}."
            )


type AgentModelConfig = POAMConfig | MIXConfig
"""Configuration dataclass for one plug-in agent-modeling method."""

AGENT_MODELS: Mapping[str, type[AgentModelConfig]] = MappingProxyType(
    {"poam": POAMConfig, "mix": MIXConfig}
)
"""Active agent-modeling config classes by their persisted method key.

Append only: a method's position in this mapping is part of the recorded
identity of every ``System`` that runs it.
"""


def model_name(config: AgentModelConfig) -> str:
    """Return a method's display name (``"POAM"`` or ``"MIX"``).

    Parameters
    ----------
    config : AgentModelConfig
        Active partner-model configuration dataclass.

    Returns
    -------
    str
        Short uppercase display name without the trailing ``"Config"`` suffix.
    """
    return type(config).__name__.removesuffix("Config")


def team_name(
    method: str,
    messages: str,
    config: AgentModelConfig | None,
    *,
    tarmac_label: str | None = None,
) -> str:
    """Return a team's display name combining its PPO host and optional agent model.

    Parameters
    ----------
    method : str
        Canonical PPO host method name (for example ``"ippo"`` or ``"tarmac"``).
    messages : str
        TarMAC message-mixing mode used when ``method == "tarmac"`` and
        ``tarmac_label`` is omitted.
    config : AgentModelConfig or None
        Optional partner-modeling configuration appended as ``" with <Model>"``.
    tarmac_label : str or None, default=None
        Explicit preformatted TarMAC label overriding ``f"TarMAC ({messages})"``.

    Returns
    -------
    str
        Human-readable display name for logs, reports and evaluation systems.
    """
    if method == "tarmac":
        label = tarmac_label if tarmac_label is not None else f"TarMAC ({messages})"
    else:
        label = method.replace("_", "-").upper()
    return label if config is None else f"{label} with {model_name(config)}"


def saved_agent_model(
    config: AgentModelConfig,
    *,
    serialize_settings: Callable[[object], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Serialize one ``AgentModelConfig`` into a JSON-compatible dictionary.

    Parameters
    ----------
    config : AgentModelConfig
        Partner-model configuration registered in ``AGENT_MODELS``.
    serialize_settings : callable or None, default=None
        Optional serializer converting ``config`` to a plain JSON-safe dict;
        defaults to ``dataclasses.asdict`` round-tripped through ``json``.

    Returns
    -------
    dict of (str, object)
        Dictionary ``{"method": <key>, "settings": <dict>}`` suitable for
        checkpoint and run metadata.

    Raises
    ------
    TypeError
        ``config`` is not an exact instance of a registered ``AGENT_MODELS``
        class.
    """
    if serialize_settings is None:
        import json
        from dataclasses import asdict

        def _default_serializer(record: object) -> dict[str, object]:
            return cast(
                dict[str, object], json.loads(json.dumps(asdict(cast(Any, record))))
            )

        serializer = _default_serializer
    else:
        serializer = serialize_settings

    for name, kind in AGENT_MODELS.items():
        if type(config) is kind:
            return {"method": name, "settings": serializer(config)}
    raise TypeError(f"Unsupported agent_model type: {type(config).__name__}")


def acting_settings(config: AgentModelConfig) -> dict[str, Any]:
    """Return a saved team's acting identity: method key and acting-only settings.

    Parameters
    ----------
    config : AgentModelConfig
        Partner-model configuration registered in ``AGENT_MODELS``.

    Returns
    -------
    dict of (str, Any)
        Dictionary mapping ``"method"`` and each field named in ``config.acting``
        to its configured value, excluding training-only hyperparameters.

    Raises
    ------
    TypeError
        ``config`` is not an exact instance of a registered ``AGENT_MODELS``
        class.
    """
    for name, kind in AGENT_MODELS.items():
        if type(config) is kind:
            return {
                "method": name,
                **{field: getattr(config, field) for field in config.acting},
            }
    raise TypeError(f"Unsupported agent_model type: {type(config).__name__}")


_HYPERMARL_CAPABILITY_MODES: tuple[Literal["fixed", "learned_embeddings"], ...] = (
    "fixed",
    "learned_embeddings",
)


def encode_hypermarl_acting_settings(
    config: HyperMARLConfig | None,
) -> tuple[Any, ...]:
    """Encode an enabled ``HyperMARLConfig`` into a purely numeric tuple, or ``()``.

    Appends ``capability_scale`` as a trailing element only when it differs
    from ``1.0`` so existing checkpoints and recordings at ``1.0`` keep their
    exact encoded tuple and registration digest.

    Parameters
    ----------
    config : HyperMARLConfig or None
        HyperMARL configuration, or ``None`` / disabled.

    Returns
    -------
    tuple[Any, ...]
        Empty tuple when disabled or ``None``; otherwise a 6-tuple (when
        ``capability_scale == 1.0``) or 7-tuple of plain numeric values.
    """
    if config is None or not config.enabled:
        return ()
    base: tuple[Any, ...] = (
        tuple(int(w) for w in config.hypernet_hidden_dims),
        float(config.init_scale),
        int(bool(config.use_bias)),
        tuple((int(s), int(e)) for s, e in config.strip_slices),
        _HYPERMARL_CAPABILITY_MODES.index(config.capability_mode),
        int(config.embedding_dim),
    )
    if config.capability_scale != 1.0:
        return (*base, float(config.capability_scale))
    return base


def decode_hypermarl_acting_settings(
    settings: tuple[Any, ...],
) -> HyperMARLConfig | None:
    """Reconstruct ``HyperMARLConfig`` from ``encode_hypermarl_acting_settings``.

    Parameters
    ----------
    settings : tuple[Any, ...]
        Numeric tuple produced by ``encode_hypermarl_acting_settings`` (6-tuple
        with implicit ``capability_scale=1.0``, 7-tuple with explicit scale, or
        empty tuple).

    Returns
    -------
    HyperMARLConfig or None
        Validated ``HyperMARLConfig``, or ``None`` when ``settings`` is empty.

    Raises
    ------
    ValueError
        If ``settings`` does not have length 0, 6, or 7.
    """
    if not settings:
        return None
    if len(settings) == 6:
        hidden_dims, init_scale, use_bias, strip_slices, mode_idx, emb_dim = settings
        cap_scale = 1.0
    elif len(settings) == 7:
        (
            hidden_dims,
            init_scale,
            use_bias,
            strip_slices,
            mode_idx,
            emb_dim,
            cap_scale,
        ) = settings
    else:
        raise ValueError(
            "Encoded HyperMARL settings must have length 0, 6, or 7; "
            f"got {len(settings)}."
        )
    return HyperMARLConfig(
        enabled=True,
        hypernet_hidden_dims=tuple(int(w) for w in hidden_dims),
        init_scale=float(init_scale),
        use_bias=bool(use_bias),
        strip_slices=tuple((int(s), int(e)) for s, e in strip_slices),
        capability_mode=_HYPERMARL_CAPABILITY_MODES[int(mode_idx)],
        embedding_dim=int(emb_dim),
        capability_scale=float(cap_scale),
    )


def saved_hypermarl(config: HyperMARLConfig) -> dict[str, object]:
    """Serialize an enabled ``HyperMARLConfig`` into a JSON-compatible dictionary.

    Omits ``capability_scale`` when equal to ``1.0`` so older saved blocks keep
    their exact serialized bytes and inference digests.

    Parameters
    ----------
    config : HyperMARLConfig
        HyperMARL configuration to convert to plain JSON types.

    Returns
    -------
    dict of (str, object)
        JSON-serializable mapping of ``HyperMARLConfig`` fields with tuple
        fields converted to lists and ``capability_scale`` included only when
        different from ``1.0``.
    """
    out: dict[str, object] = {
        "enabled": config.enabled,
        "hypernet_hidden_dims": list(config.hypernet_hidden_dims),
        "init_scale": config.init_scale,
        "use_bias": config.use_bias,
        "strip_slices": [list(pair) for pair in config.strip_slices],
        "capability_mode": config.capability_mode,
        "embedding_dim": config.embedding_dim,
    }
    if config.capability_scale != 1.0:
        out["capability_scale"] = config.capability_scale
    return out


def read_agent_model(data: object) -> AgentModelConfig | None:
    """Deserialize an ``AgentModelConfig`` from its saved JSON representation.

    Parameters
    ----------
    data : object
        ``None``, an existing ``POAMConfig`` / ``MIXConfig`` instance, or a
        mapping ``{"method": <name>, "settings": <mapping>}``.

    Returns
    -------
    AgentModelConfig or None
        Validated configuration instance, or ``None`` when ``data`` is ``None``.

    Raises
    ------
    ValueError
        ``data`` is malformed, has a key other than ``method`` and
        ``settings``, names an unknown method, supplies invalid field
        types/keys, or fails configuration validation.
    """
    if data is None:
        return None
    if isinstance(data, (POAMConfig, MIXConfig)):
        return data
    if not isinstance(data, Mapping):
        raise ValueError("agent_model must be a mapping or None.")
    mapping = cast(Mapping[str, object], data)
    if unknown := set(mapping) - {"method", "settings"}:
        raise ValueError(
            'agent_model has only "method" and "settings", '
            f"got also {sorted(map(str, unknown))}."
        )
    method = mapping.get("method")
    settings = mapping.get("settings")
    if not isinstance(method, str) or method not in AGENT_MODELS:
        raise ValueError(
            f"Unknown agent_model method {method!r}; "
            f"expected one of {tuple(AGENT_MODELS)}."
        )
    if not isinstance(settings, Mapping):
        raise ValueError("agent_model.settings must be a mapping.")
    kind = AGENT_MODELS[method]
    try:
        cfg = kind(**dict(cast(Mapping[str, Any], settings)))
    except TypeError as exc:
        raise ValueError(f"Invalid settings for agent_model {method!r}: {exc}") from exc
    if isinstance(cfg, POAMConfig):
        validate_poam_config(cfg)
    return cfg


def read_bm_poam_config(data: object) -> BMPOAMConfig | None:
    """Deserialize a ``BMPOAMConfig`` from JSON or pass through an existing instance.

    Parameters
    ----------
    data : object
        ``None``, an existing ``BMPOAMConfig``, or a mapping of its fields.

    Returns
    -------
    BMPOAMConfig or None
        Validated ``BMPOAMConfig`` instance, or ``None`` when ``data`` is ``None``.

    Raises
    ------
    ValueError
        ``data`` is not a mapping, contains unexpected keys, or fails
        ``validate_bm_poam_config``.
    """
    if data is None or isinstance(data, BMPOAMConfig):
        return data
    if not isinstance(data, Mapping):
        raise ValueError("bm_poam must be a mapping or None.")
    try:
        cfg = BMPOAMConfig(**dict(cast(Mapping[str, Any], data)))
    except TypeError as exc:
        raise ValueError(f"Invalid bm_poam settings: {exc}") from exc
    validate_bm_poam_config(cfg)
    return cfg


def read_hypermarl_config(data: object) -> HyperMARLConfig | None:
    """Deserialize a ``HyperMARLConfig`` from JSON or pass through an instance.

    Parameters
    ----------
    data : object
        ``None``, an existing ``HyperMARLConfig``, or a JSON mapping of fields
        (list values for ``hypernet_hidden_dims`` and ``strip_slices`` are
        converted back to tuples).

    Returns
    -------
    HyperMARLConfig or None
        Validated ``HyperMARLConfig`` instance, or ``None`` when ``data`` is
        ``None``.

    Raises
    ------
    ValueError
        ``data`` is not a mapping, contains invalid keys, or fails
        ``validate_hypermarl_config``.
    """
    if data is None or isinstance(data, HyperMARLConfig):
        return data
    if not isinstance(data, Mapping):
        raise ValueError("hypermarl must be a mapping or None.")
    raw = dict(cast(Mapping[str, Any], data))
    if "hypernet_hidden_dims" in raw and isinstance(raw["hypernet_hidden_dims"], list):
        dims = cast(list[int], raw["hypernet_hidden_dims"])
        raw["hypernet_hidden_dims"] = tuple(dims)
    if "strip_slices" in raw and isinstance(raw["strip_slices"], list):
        # The validator judges every entry, so nothing is rounded or dropped here.
        slices = cast(list[object], raw["strip_slices"])
        raw["strip_slices"] = tuple(
            tuple(cast(list[object], pair)) if isinstance(pair, list) else pair
            for pair in slices
        )
    try:
        cfg = HyperMARLConfig(**raw)
    except TypeError as exc:
        raise ValueError(f"Invalid hypermarl settings: {exc}") from exc
    validate_hypermarl_config(cfg)
    return cfg
