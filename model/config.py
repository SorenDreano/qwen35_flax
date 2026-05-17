from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import jax.numpy as jnp
from jax.typing import DTypeLike

from .utils import dtype_from_string


DEFAULT_LAYER_PATTERN = ("linear_attention", "linear_attention", "linear_attention", "full_attention")


def _expect_dict(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return {str(key): item for key, item in value.items()}


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float | str):
        return int(value)
    raise ValueError(f"{name} must be an integer")


def _as_optional_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _as_int(value, name)


def _as_float(value: object, name: str) -> float:
    if isinstance(value, int | float | str):
        return float(value)
    raise ValueError(f"{name} must be a number")


def _as_bool(value: object, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")


def _as_str_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"{name} must be a list")
    return tuple(str(item) for item in value)


def _as_int_tuple3(value: object, name: str) -> tuple[int, int, int]:
    if not isinstance(value, list | tuple) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three integers")
    return (_as_int(value[0], f"{name}[0]"), _as_int(value[1], f"{name}[1]"), _as_int(value[2], f"{name}[2]"))


def _is_enabled_moe_field(value: object) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, int | float):
        return value > 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"", "0", "false", "none", "no", "off"}:
            return False
        try:
            return float(lowered) > 0
        except ValueError:
            return True
    return True


def _derive_layer_types(text_config: dict[str, object], num_hidden_layers: int) -> tuple[str, ...] | None:
    if text_config.get("layer_types"):
        return _as_str_tuple(text_config["layer_types"], "layer_types")

    interval_value = text_config.get("full_attention_interval")
    if interval_value is None:
        return None

    interval = _as_int(interval_value, "full_attention_interval")
    if interval <= 0:
        raise ValueError("full_attention_interval must be positive")
    return tuple(
        "full_attention" if (layer_idx + 1) % interval == 0 else "linear_attention"
        for layer_idx in range(num_hidden_layers)
    )


@dataclass(frozen=True)
class Qwen35VisionConfig:
    hidden_size: int
    depth: int
    num_heads: int
    out_hidden_size: int
    intermediate_size: int
    num_position_embeddings: int
    in_channels: int = 3
    temporal_patch_size: int = 2
    patch_size: int = 16
    spatial_merge_size: int = 2

    @classmethod
    def from_hf_dict(cls, data: dict[str, object]) -> "Qwen35VisionConfig":
        return cls(
            hidden_size=_as_int(data["hidden_size"], "vision_config.hidden_size"),
            depth=_as_int(data["depth"], "vision_config.depth"),
            num_heads=_as_int(data["num_heads"], "vision_config.num_heads"),
            out_hidden_size=_as_int(data["out_hidden_size"], "vision_config.out_hidden_size"),
            intermediate_size=_as_int(data["intermediate_size"], "vision_config.intermediate_size"),
            num_position_embeddings=_as_int(
                data["num_position_embeddings"],
                "vision_config.num_position_embeddings",
            ),
            in_channels=_as_int(data.get("in_channels", 3), "vision_config.in_channels"),
            temporal_patch_size=_as_int(
                data.get("temporal_patch_size", 2),
                "vision_config.temporal_patch_size",
            ),
            patch_size=_as_int(data.get("patch_size", 16), "vision_config.patch_size"),
            spatial_merge_size=_as_int(
                data.get("spatial_merge_size", 2),
                "vision_config.spatial_merge_size",
            ),
        )


@dataclass(frozen=True)
class Qwen35Config:
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    rope_theta: float
    rms_norm_eps: float
    head_dim: int | None = None
    layer_types: tuple[str, ...] | None = None
    linear_num_key_heads: int | None = None
    linear_num_value_heads: int | None = None
    linear_key_head_dim: int | None = None
    linear_value_head_dim: int | None = None
    linear_conv_kernel_dim: int = 4
    partial_rotary_factor: float = 1.0
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    max_position_embeddings: int = 262144
    hidden_act: str = "silu"
    attention_bias: bool = False
    attention_dropout: float = 0.0
    attn_output_gate: bool = True
    dtype: DTypeLike = jnp.bfloat16
    param_dtype: DTypeLike = jnp.bfloat16
    eos_token_id: int | None = None
    image_token_id: int | None = None
    video_token_id: int | None = None
    vision_config: Qwen35VisionConfig | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.hidden_act != "silu":
            raise ValueError(f"Qwen35Config only supports hidden_act='silu', got {self.hidden_act!r}")
        if self.attention_bias:
            raise ValueError("Qwen3.5 attention_bias=True is not implemented")
        if self.attention_dropout not in (0, 0.0):
            raise ValueError("Only inference with attention_dropout=0.0 is supported")
        if not self.attn_output_gate:
            raise ValueError("Qwen3.5 checkpoints are expected to use attn_output_gate=True")

        head_dim = self.resolved_head_dim
        if self.hidden_size % self.num_attention_heads != 0 and self.head_dim is None:
            raise ValueError("hidden_size must be divisible by num_attention_heads when head_dim is absent")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        rotary_dim = self.rotary_dim
        if rotary_dim <= 0 or rotary_dim % 2:
            raise ValueError(f"partial RoPE dimension must be a positive even integer, got {rotary_dim}")
        if rotary_dim > head_dim:
            raise ValueError(f"partial RoPE dimension {rotary_dim} exceeds head_dim {head_dim}")

        layer_types = self.resolved_layer_types
        supported = {"linear_attention", "full_attention"}
        bad = sorted(set(layer_types) - supported)
        if bad:
            raise ValueError(f"Unsupported Qwen3.5 layer type(s): {bad}")

        if "linear_attention" in layer_types:
            required = {
                "linear_num_key_heads": self.linear_num_key_heads,
                "linear_num_value_heads": self.linear_num_value_heads,
                "linear_key_head_dim": self.linear_key_head_dim,
                "linear_value_head_dim": self.linear_value_head_dim,
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ValueError(f"Linear attention config is missing: {', '.join(missing)}")
            if self.resolved_linear_num_value_heads % self.resolved_linear_num_key_heads != 0:
                raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")

    @property
    def resolved_head_dim(self) -> int:
        return self.head_dim or self.hidden_size // self.num_attention_heads

    @property
    def rotary_dim(self) -> int:
        return int(self.resolved_head_dim * self.partial_rotary_factor)

    @property
    def resolved_layer_types(self) -> tuple[str, ...]:
        if self.layer_types is not None:
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length {len(self.layer_types)} does not match "
                    f"num_hidden_layers {self.num_hidden_layers}"
                )
            return self.layer_types
        return tuple(DEFAULT_LAYER_PATTERN[i % len(DEFAULT_LAYER_PATTERN)] for i in range(self.num_hidden_layers))

    @property
    def resolved_linear_num_key_heads(self) -> int:
        if self.linear_num_key_heads is None:
            raise ValueError("linear_num_key_heads is required for linear_attention layers")
        return self.linear_num_key_heads

    @property
    def resolved_linear_num_value_heads(self) -> int:
        if self.linear_num_value_heads is None:
            raise ValueError("linear_num_value_heads is required for linear_attention layers")
        return self.linear_num_value_heads

    @property
    def resolved_linear_key_head_dim(self) -> int:
        if self.linear_key_head_dim is None:
            raise ValueError("linear_key_head_dim is required for linear_attention layers")
        return self.linear_key_head_dim

    @property
    def resolved_linear_value_head_dim(self) -> int:
        if self.linear_value_head_dim is None:
            raise ValueError("linear_value_head_dim is required for linear_attention layers")
        return self.linear_value_head_dim

    @classmethod
    def from_hf_config(cls, source: str | Path | dict[str, object]) -> "Qwen35Config":
        data = cls._read_hf_config(source)
        return cls.from_hf_dict(data)

    @staticmethod
    def _read_hf_config(source: str | Path | dict[str, object]) -> dict[str, object]:
        if isinstance(source, dict):
            return source

        path = Path(source)
        if path.exists():
            config_path = path / "config.json" if path.is_dir() else path
            with config_path.open("r", encoding="utf-8") as f:
                return json.load(f)

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required to load a config by repo id. "
                "Install it with `uv pip install huggingface_hub` or pass a local config path."
            ) from exc

        config_path = hf_hub_download(repo_id=str(source), filename="config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @classmethod
    def from_hf_dict(cls, hf_config: dict[str, object]) -> "Qwen35Config":
        text_config = _expect_dict(hf_config.get("text_config", hf_config), "text_config")

        unsupported_moe_keys = (
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        )
        present_moe = [key for key in unsupported_moe_keys if _is_enabled_moe_field(text_config.get(key))]
        if present_moe:
            raise ValueError(
                "MoE Qwen3.5 configs are not supported by this inference implementation yet; "
                f"found keys: {', '.join(present_moe)}"
            )

        rope_parameters = _expect_dict(text_config.get("rope_parameters") or {}, "rope_parameters")
        rope_theta = rope_parameters.get("rope_theta", text_config.get("rope_theta"))
        if rope_theta is None:
            raise ValueError("Qwen3.5 config is missing rope_theta")

        partial_rotary_factor = rope_parameters.get(
            "partial_rotary_factor",
            text_config.get("partial_rotary_factor", 1.0),
        )
        mrope_section = _as_int_tuple3(rope_parameters.get("mrope_section", (11, 11, 10)), "mrope_section")

        dtype = dtype_from_string(text_config.get("dtype", hf_config.get("torch_dtype", "bfloat16")))

        num_hidden_layers = _as_int(text_config["num_hidden_layers"], "num_hidden_layers")

        return cls(
            hidden_size=_as_int(text_config["hidden_size"], "hidden_size"),
            num_attention_heads=_as_int(text_config["num_attention_heads"], "num_attention_heads"),
            num_key_value_heads=_as_int(text_config["num_key_value_heads"], "num_key_value_heads"),
            num_hidden_layers=num_hidden_layers,
            intermediate_size=_as_int(text_config["intermediate_size"], "intermediate_size"),
            vocab_size=_as_int(text_config["vocab_size"], "vocab_size"),
            tie_word_embeddings=_as_bool(
                text_config.get("tie_word_embeddings", hf_config.get("tie_word_embeddings", False)),
                "tie_word_embeddings",
            ),
            rope_theta=_as_float(rope_theta, "rope_theta"),
            rms_norm_eps=_as_float(text_config["rms_norm_eps"], "rms_norm_eps"),
            head_dim=_as_optional_int(text_config.get("head_dim"), "head_dim"),
            layer_types=_derive_layer_types(text_config, num_hidden_layers),
            linear_num_key_heads=(
                _as_int(text_config["linear_num_key_heads"], "linear_num_key_heads")
                if text_config.get("linear_num_key_heads") is not None
                else None
            ),
            linear_num_value_heads=(
                _as_int(text_config["linear_num_value_heads"], "linear_num_value_heads")
                if text_config.get("linear_num_value_heads") is not None
                else None
            ),
            linear_key_head_dim=(
                _as_int(text_config["linear_key_head_dim"], "linear_key_head_dim")
                if text_config.get("linear_key_head_dim") is not None
                else None
            ),
            linear_value_head_dim=(
                _as_int(text_config["linear_value_head_dim"], "linear_value_head_dim")
                if text_config.get("linear_value_head_dim") is not None
                else None
            ),
            linear_conv_kernel_dim=_as_int(text_config.get("linear_conv_kernel_dim", 4), "linear_conv_kernel_dim"),
            partial_rotary_factor=_as_float(partial_rotary_factor, "partial_rotary_factor"),
            mrope_section=mrope_section,
            max_position_embeddings=_as_int(text_config.get("max_position_embeddings", 262144), "max_position_embeddings"),
            hidden_act=str(text_config.get("hidden_act", "silu")),
            attention_bias=_as_bool(text_config.get("attention_bias", False), "attention_bias"),
            attention_dropout=_as_float(text_config.get("attention_dropout", 0.0), "attention_dropout"),
            attn_output_gate=_as_bool(text_config.get("attn_output_gate", True), "attn_output_gate"),
            dtype=dtype,
            param_dtype=dtype,
            eos_token_id=_as_optional_int(
                text_config.get("eos_token_id", hf_config.get("eos_token_id")),
                "eos_token_id",
            ),
            image_token_id=_as_optional_int(hf_config.get("image_token_id"), "image_token_id"),
            video_token_id=_as_optional_int(hf_config.get("video_token_id"), "video_token_id"),
            vision_config=(
                Qwen35VisionConfig.from_hf_dict(_expect_dict(hf_config["vision_config"], "vision_config"))
                if hf_config.get("vision_config") is not None
                else None
            ),
        )

    def to_hf_text_dict(self) -> dict[str, object]:
        return {
            "model_type": "qwen3_5_text",
            "hidden_size": self.hidden_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "num_hidden_layers": self.num_hidden_layers,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "tie_word_embeddings": self.tie_word_embeddings,
            "head_dim": self.resolved_head_dim,
            "rms_norm_eps": self.rms_norm_eps,
            "hidden_act": self.hidden_act,
            "attention_bias": self.attention_bias,
            "attention_dropout": self.attention_dropout,
            "attn_output_gate": self.attn_output_gate,
            "layer_types": list(self.resolved_layer_types),
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "linear_key_head_dim": self.linear_key_head_dim,
            "linear_value_head_dim": self.linear_value_head_dim,
            "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": self.rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
                "mrope_section": list(self.mrope_section),
            },
        }
