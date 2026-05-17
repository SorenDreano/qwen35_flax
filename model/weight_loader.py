from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import DTypeLike

from .config import Qwen35Config
from .utils import format_path, unflatten_dict


LANGUAGE_PREFIXES = (
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.",
)

IGNORED_PREFIXES = (
    "model.visual.",
    "visual.",
    "vision_model.",
    "mtp.",
)

Transform = Callable[[object], jax.Array]
ParamPath = tuple[str, ...]
ParamSpec = tuple[ParamPath, Transform, tuple[int, ...]]


@dataclass
class ShapeMismatch:
    hf_name: str
    param_path: tuple[str, ...]
    expected_shape: tuple[int, ...]
    actual_shape: tuple[int, ...]


@dataclass
class LoadReport:
    missing: list[str]
    unexpected: list[str]
    ignored: list[str]
    mismatched: list[ShapeMismatch]
    loaded: list[str]
    tied_embeddings: bool

    @property
    def ok(self) -> bool:
        return not self.missing and not self.unexpected and not self.mismatched

    def summary(self, max_items: int = 12) -> str:
        lines = [
            f"loaded={len(self.loaded)}",
            f"missing={len(self.missing)}",
            f"unexpected={len(self.unexpected)}",
            f"ignored={len(self.ignored)}",
            f"mismatched={len(self.mismatched)}",
            f"tied_embeddings={self.tied_embeddings}",
        ]
        if self.missing:
            lines.append("missing: " + ", ".join(self.missing[:max_items]))
        if self.unexpected:
            lines.append("unexpected: " + ", ".join(self.unexpected[:max_items]))
        if self.ignored:
            lines.append("ignored: " + ", ".join(self.ignored[:max_items]))
        if self.mismatched:
            items = [
                f"{m.hf_name} expected {m.expected_shape} got {m.actual_shape}"
                for m in self.mismatched[:max_items]
            ]
            lines.append("mismatched: " + ", ".join(items))
        return "\n".join(lines)


def load_hf_weights(
    model_id_or_path: str | Path,
    config: Qwen35Config | None = None,
    *,
    dtype: DTypeLike | None = None,
    strict: bool = True,
    return_report: bool = False,
) -> nnx.State | tuple[nnx.State, LoadReport]:
    """Load Hugging Face safetensors weights into this NNX parameter state.

    ``Qwen/Qwen3.5-4B`` is a vision-language checkpoint. This loader maps the
    language-model tensors and reports known non-language tensors under
    ``report.ignored`` instead of silently consuming them.
    """

    path = _resolve_model_path(model_id_or_path)
    if config is None:
        config = Qwen35Config.from_hf_config(path)
    target_dtype = dtype or config.param_dtype

    params, report = _load_hf_weights_from_safetensors_path(
        path,
        config,
        dtype=target_dtype,
        strict=strict,
    )
    if return_report:
        return params, report
    return params


def _load_hf_weights_from_safetensors_path(
    model_path: Path,
    config: Qwen35Config,
    *,
    dtype: DTypeLike,
    strict: bool,
) -> tuple[nnx.State, LoadReport]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "safetensors is required to load Hugging Face weights. "
            "Install it with `uv pip install safetensors`."
        ) from exc

    key_to_shard = _index_safetensor_keys(model_path)
    expected = expected_hf_to_flax_mapping(config)
    expected_by_path: dict[ParamPath, list[tuple[str, ParamPath, Transform, tuple[int, ...]]]] = {}
    for hf_name, (param_path, transform, expected_shape) in expected.items():
        expected_by_path.setdefault(param_path, []).append((hf_name, param_path, transform, expected_shape))

    selected_by_key: dict[str, ParamSpec] = {}
    missing: list[str] = []
    for _param_path, aliases in expected_by_path.items():
        selected = next((alias for alias in aliases if alias[0] in key_to_shard), None)
        if selected is None:
            missing.append(aliases[0][0])
            continue
        hf_name, param_path, transform, expected_shape = selected
        selected_by_key[hf_name] = (param_path, transform, expected_shape)

    flat_params: dict[ParamPath, object] = {}
    loaded: list[str] = []
    mismatched: list[ShapeMismatch] = []

    keys_by_shard: dict[Path, list[str]] = {}
    for hf_name in selected_by_key:
        keys_by_shard.setdefault(key_to_shard[hf_name], []).append(hf_name)

    for shard_path, hf_names in sorted(keys_by_shard.items(), key=lambda item: str(item[0])):
        with safe_open(shard_path, framework="numpy") as f:
            for hf_name in sorted(hf_names):
                param_path, transform, expected_shape = selected_by_key[hf_name]
                tensor = transform(f.get_tensor(hf_name))
                actual_shape = tuple(tensor.shape)
                if actual_shape != expected_shape:
                    mismatched.append(
                        ShapeMismatch(
                            hf_name=hf_name,
                            param_path=param_path,
                            expected_shape=expected_shape,
                            actual_shape=actual_shape,
                        )
                    )
                    continue
                flat_params[param_path] = jnp.asarray(tensor, dtype=dtype)
                loaded.append(hf_name)

    ignored: list[str] = []
    unexpected: list[str] = []
    used_hf_names = set(selected_by_key)
    for hf_name in sorted(key_to_shard):
        if hf_name in used_hf_names:
            continue
        if _is_known_ignored_weight(hf_name, config):
            ignored.append(hf_name)
        else:
            unexpected.append(hf_name)

    report = LoadReport(
        missing=missing,
        unexpected=unexpected,
        ignored=ignored,
        mismatched=mismatched,
        loaded=loaded,
        tied_embeddings=config.tie_word_embeddings,
    )
    if strict and not report.ok:
        raise ValueError("Failed to load Hugging Face weights strictly:\n" + report.summary())

    return nnx.State(unflatten_dict(flat_params)), report


def load_hf_weights_from_state_dict(
    state_dict: dict[str, object],
    config: Qwen35Config,
    *,
    dtype: DTypeLike | None = None,
    strict: bool = True,
) -> tuple[nnx.State, LoadReport]:
    expected = expected_hf_to_flax_mapping(config)
    expected_by_path: dict[ParamPath, list[tuple[str, Transform, tuple[int, ...]]]] = {}
    for hf_name, (param_path, transform, expected_shape) in expected.items():
        expected_by_path.setdefault(param_path, []).append((hf_name, transform, expected_shape))

    flat_params: dict[ParamPath, object] = {}
    loaded: list[str] = []
    missing: list[str] = []
    mismatched: list[ShapeMismatch] = []
    used_hf_names: set[str] = set()
    target_dtype = dtype or config.param_dtype

    for param_path, aliases in expected_by_path.items():
        selected = next((alias for alias in aliases if alias[0] in state_dict), None)
        if selected is None:
            missing.append(aliases[0][0])
            continue
        hf_name, transform, expected_shape = selected
        tensor = transform(state_dict[hf_name])
        actual_shape = tuple(tensor.shape)
        if actual_shape != expected_shape:
            mismatched.append(
                ShapeMismatch(
                    hf_name=hf_name,
                    param_path=param_path,
                    expected_shape=expected_shape,
                    actual_shape=actual_shape,
                )
            )
            continue
        flat_params[param_path] = jnp.asarray(tensor, dtype=target_dtype)
        loaded.append(hf_name)
        used_hf_names.add(hf_name)

    ignored: list[str] = []
    unexpected: list[str] = []
    for hf_name in sorted(state_dict):
        if hf_name in used_hf_names:
            continue
        if _is_known_ignored_weight(hf_name, config):
            ignored.append(hf_name)
        else:
            unexpected.append(hf_name)

    report = LoadReport(
        missing=missing,
        unexpected=unexpected,
        ignored=ignored,
        mismatched=mismatched,
        loaded=loaded,
        tied_embeddings=config.tie_word_embeddings,
    )
    if strict and not report.ok:
        raise ValueError("Failed to load Hugging Face weights strictly:\n" + report.summary())

    return nnx.State(unflatten_dict(flat_params)), report


def expected_hf_to_flax_mapping(
    config: Qwen35Config,
) -> dict[str, ParamSpec]:
    mapping: dict[str, ParamSpec] = {}
    head_dim = config.resolved_head_dim

    def add(hf_suffix: str, path: ParamPath, shape: tuple[int, ...], transform: Transform = _identity) -> None:
        for prefix in LANGUAGE_PREFIXES:
            mapping[prefix + hf_suffix] = (path, transform, shape)

    def add_root(hf_name: str, path: ParamPath, shape: tuple[int, ...], transform: Transform = _identity) -> None:
        mapping[hf_name] = (path, transform, shape)

    def add_linear(hf_suffix: str, path: ParamPath, in_features: int, out_features: int) -> None:
        add(hf_suffix, path, (in_features, out_features), _transpose)

    def add_visual(hf_suffix: str, path: ParamPath, shape: tuple[int, ...], transform: Transform = _identity) -> None:
        for prefix in ("model.visual.", "visual."):
            mapping[prefix + hf_suffix] = (path, transform, shape)

    def add_visual_linear(hf_suffix: str, path: ParamPath, in_features: int, out_features: int) -> None:
        add_visual(hf_suffix, path, (in_features, out_features), _transpose)

    add(
        "embed_tokens.weight",
        ("model", "embed_tokens", "embedding"),
        (config.vocab_size, config.hidden_size),
        _identity,
    )
    add("norm.weight", ("model", "norm", "weight"), (config.hidden_size,), _identity)

    for layer_idx, layer_type in enumerate(config.resolved_layer_types):
        base = f"layers.{layer_idx}"
        tree = ("model", f"layers_{layer_idx}")
        add(f"{base}.input_layernorm.weight", (*tree, "input_layernorm", "weight"), (config.hidden_size,))
        add(
            f"{base}.post_attention_layernorm.weight",
            (*tree, "post_attention_layernorm", "weight"),
            (config.hidden_size,),
        )

        add_linear(
            f"{base}.mlp.gate_proj.weight",
            (*tree, "mlp", "gate_proj", "kernel"),
            config.hidden_size,
            config.intermediate_size,
        )
        add_linear(
            f"{base}.mlp.up_proj.weight",
            (*tree, "mlp", "up_proj", "kernel"),
            config.hidden_size,
            config.intermediate_size,
        )
        add_linear(
            f"{base}.mlp.down_proj.weight",
            (*tree, "mlp", "down_proj", "kernel"),
            config.intermediate_size,
            config.hidden_size,
        )

        if layer_type == "full_attention":
            attn = (*tree, "self_attn")
            add_linear(
                f"{base}.self_attn.q_proj.weight",
                (*attn, "q_proj", "kernel"),
                config.hidden_size,
                config.num_attention_heads * head_dim * 2,
            )
            add_linear(
                f"{base}.self_attn.k_proj.weight",
                (*attn, "k_proj", "kernel"),
                config.hidden_size,
                config.num_key_value_heads * head_dim,
            )
            add_linear(
                f"{base}.self_attn.v_proj.weight",
                (*attn, "v_proj", "kernel"),
                config.hidden_size,
                config.num_key_value_heads * head_dim,
            )
            add_linear(
                f"{base}.self_attn.o_proj.weight",
                (*attn, "o_proj", "kernel"),
                config.num_attention_heads * head_dim,
                config.hidden_size,
            )
            add(f"{base}.self_attn.q_norm.weight", (*attn, "q_norm", "weight"), (head_dim,))
            add(f"{base}.self_attn.k_norm.weight", (*attn, "k_norm", "weight"), (head_dim,))
        elif layer_type == "linear_attention":
            lin = (*tree, "linear_attn")
            linear_num_key_heads = config.resolved_linear_num_key_heads
            linear_num_value_heads = config.resolved_linear_num_value_heads
            linear_key_head_dim = config.resolved_linear_key_head_dim
            linear_value_head_dim = config.resolved_linear_value_head_dim
            key_dim = linear_num_key_heads * linear_key_head_dim
            value_dim = linear_num_value_heads * linear_value_head_dim
            conv_dim = key_dim * 2 + value_dim
            add_linear(
                f"{base}.linear_attn.in_proj_qkv.weight",
                (*lin, "in_proj_qkv", "kernel"),
                config.hidden_size,
                conv_dim,
            )
            add_linear(
                f"{base}.linear_attn.in_proj_z.weight",
                (*lin, "in_proj_z", "kernel"),
                config.hidden_size,
                value_dim,
            )
            add_linear(
                f"{base}.linear_attn.in_proj_b.weight",
                (*lin, "in_proj_b", "kernel"),
                config.hidden_size,
                linear_num_value_heads,
            )
            add_linear(
                f"{base}.linear_attn.in_proj_a.weight",
                (*lin, "in_proj_a", "kernel"),
                config.hidden_size,
                linear_num_value_heads,
            )
            add_linear(
                f"{base}.linear_attn.out_proj.weight",
                (*lin, "out_proj", "kernel"),
                value_dim,
                config.hidden_size,
            )
            add(
                f"{base}.linear_attn.conv1d.weight",
                (*lin, "conv1d", "kernel"),
                (conv_dim, config.linear_conv_kernel_dim),
                _squeeze_conv1d,
            )
            add(f"{base}.linear_attn.dt_bias", (*lin, "dt_bias"), (linear_num_value_heads,))
            add(f"{base}.linear_attn.A_log", (*lin, "A_log"), (linear_num_value_heads,))
            add(
                f"{base}.linear_attn.norm.weight",
                (*lin, "norm", "weight"),
                (linear_value_head_dim,),
            )
        else:
            raise ValueError(f"Unsupported layer type {layer_type!r}")

    if not config.tie_word_embeddings:
        lm_head_shape = (config.hidden_size, config.vocab_size)
        add("lm_head.weight", ("lm_head", "kernel"), lm_head_shape, _transpose)
        add_root("lm_head.weight", ("lm_head", "kernel"), lm_head_shape, _transpose)

    if config.vision_config is not None:
        vision = config.vision_config
        visual = ("model", "visual")
        patch_features = (
            vision.in_channels
            * vision.temporal_patch_size
            * vision.patch_size
            * vision.patch_size
        )
        add_visual(
            "patch_embed.proj.weight",
            (*visual, "patch_embed", "kernel"),
            (patch_features, vision.hidden_size),
            _conv3d_patch_to_linear,
        )
        add_visual(
            "patch_embed.proj.bias",
            (*visual, "patch_embed", "bias"),
            (vision.hidden_size,),
        )
        add_visual(
            "pos_embed.weight",
            (*visual, "pos_embed", "embedding"),
            (vision.num_position_embeddings, vision.hidden_size),
        )

        for layer_idx in range(vision.depth):
            base = f"blocks.{layer_idx}"
            block = (*visual, f"blocks_{layer_idx}")
            add_visual(f"{base}.norm1.weight", (*block, "norm1", "weight"), (vision.hidden_size,))
            add_visual(f"{base}.norm1.bias", (*block, "norm1", "bias"), (vision.hidden_size,))
            add_visual(f"{base}.norm2.weight", (*block, "norm2", "weight"), (vision.hidden_size,))
            add_visual(f"{base}.norm2.bias", (*block, "norm2", "bias"), (vision.hidden_size,))
            add_visual_linear(
                f"{base}.attn.qkv.weight",
                (*block, "attn", "qkv", "kernel"),
                vision.hidden_size,
                vision.hidden_size * 3,
            )
            add_visual(f"{base}.attn.qkv.bias", (*block, "attn", "qkv", "bias"), (vision.hidden_size * 3,))
            add_visual_linear(
                f"{base}.attn.proj.weight",
                (*block, "attn", "proj", "kernel"),
                vision.hidden_size,
                vision.hidden_size,
            )
            add_visual(f"{base}.attn.proj.bias", (*block, "attn", "proj", "bias"), (vision.hidden_size,))
            add_visual_linear(
                f"{base}.mlp.linear_fc1.weight",
                (*block, "mlp", "linear_fc1", "kernel"),
                vision.hidden_size,
                vision.intermediate_size,
            )
            add_visual(
                f"{base}.mlp.linear_fc1.bias",
                (*block, "mlp", "linear_fc1", "bias"),
                (vision.intermediate_size,),
            )
            add_visual_linear(
                f"{base}.mlp.linear_fc2.weight",
                (*block, "mlp", "linear_fc2", "kernel"),
                vision.intermediate_size,
                vision.hidden_size,
            )
            add_visual(f"{base}.mlp.linear_fc2.bias", (*block, "mlp", "linear_fc2", "bias"), (vision.hidden_size,))

        merger_hidden = vision.hidden_size * (vision.spatial_merge_size**2)
        add_visual("merger.norm.weight", (*visual, "merger", "norm", "weight"), (vision.hidden_size,))
        add_visual("merger.norm.bias", (*visual, "merger", "norm", "bias"), (vision.hidden_size,))
        add_visual_linear(
            "merger.linear_fc1.weight",
            (*visual, "merger", "linear_fc1", "kernel"),
            merger_hidden,
            merger_hidden,
        )
        add_visual("merger.linear_fc1.bias", (*visual, "merger", "linear_fc1", "bias"), (merger_hidden,))
        add_visual_linear(
            "merger.linear_fc2.weight",
            (*visual, "merger", "linear_fc2", "kernel"),
            merger_hidden,
            vision.out_hidden_size,
        )
        add_visual("merger.linear_fc2.bias", (*visual, "merger", "linear_fc2", "bias"), (vision.out_hidden_size,))

    return _select_available_aliases(mapping)


def _select_available_aliases(
    mapping: dict[str, ParamSpec]
) -> dict[str, ParamSpec]:
    # Keep all aliases in the public expected map; the state-dict loader decides
    # which concrete prefix exists. This function is a named hook for future
    # checkpoint families that need alias pruning.
    return mapping


def _identity(tensor: object) -> jax.Array:
    return jnp.asarray(tensor)


def _transpose(tensor: object) -> jax.Array:
    return jnp.asarray(tensor).T


def _squeeze_conv1d(tensor: object) -> jax.Array:
    array = jnp.asarray(tensor)
    if array.ndim == 3 and array.shape[1] == 1:
        return array[:, 0, :]
    return array


def _conv3d_patch_to_linear(tensor: object) -> jax.Array:
    array = jnp.asarray(tensor)
    return array.reshape(array.shape[0], -1).T


def _is_known_ignored_weight(hf_name: str, config: Qwen35Config) -> bool:
    if (hf_name == "lm_head.weight" or hf_name.endswith(".lm_head.weight")) and config.tie_word_embeddings:
        return True
    if config.vision_config is not None and hf_name.startswith(("model.visual.", "visual.", "vision_model.")):
        return False
    return any(hf_name.startswith(prefix) for prefix in IGNORED_PREFIXES)


def _resolve_model_path(model_id_or_path: str | Path) -> Path:
    path = Path(model_id_or_path)
    if path.exists():
        return path
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to load weights by repo id. "
            "Install it with `uv pip install huggingface_hub` or pass a local snapshot path."
        ) from exc

    snapshot = snapshot_download(
        repo_id=str(model_id_or_path),
        allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"],
    )
    return Path(snapshot)


def _read_safetensors(model_path: Path) -> dict[str, object]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "safetensors is required to load Hugging Face weights. "
            "Install it with `uv pip install safetensors`."
        ) from exc

    shard_paths = _find_safetensor_shards(model_path)
    state_dict: dict[str, object] = {}
    for shard_path in shard_paths:
        with safe_open(shard_path, framework="numpy") as f:
            for key in f.keys():
                if key in state_dict:
                    raise ValueError(f"Duplicate tensor {key!r} found while reading {shard_path}")
                state_dict[key] = f.get_tensor(key)
    return state_dict


def _index_safetensor_keys(model_path: Path) -> dict[str, Path]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "safetensors is required to inspect Hugging Face weights. "
            "Install it with `uv pip install safetensors`."
        ) from exc

    index_files = sorted(model_path.glob("*.safetensors.index.json"))
    if index_files:
        with index_files[0].open("r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map", {})
        if not weight_map:
            raise ValueError(f"No weight_map entries found in {index_files[0]}")
        key_to_shard = {key: model_path / filename for key, filename in weight_map.items()}
    else:
        key_to_shard = {}
        for shard_path in sorted(model_path.glob("*.safetensors")):
            with safe_open(shard_path, framework="numpy") as f:
                for key in f.keys():
                    if key in key_to_shard:
                        raise ValueError(f"Duplicate tensor {key!r} found while inspecting {shard_path}")
                    key_to_shard[key] = shard_path

    missing = sorted({str(path) for path in key_to_shard.values() if not path.exists()})
    if missing:
        raise FileNotFoundError("Missing safetensors shard(s): " + ", ".join(missing))
    if not key_to_shard:
        raise FileNotFoundError(f"No safetensors tensors found under {model_path}")
    return key_to_shard


def _find_safetensor_shards(model_path: Path) -> list[Path]:
    index_files = sorted(model_path.glob("*.safetensors.index.json"))
    if index_files:
        with index_files[0].open("r", encoding="utf-8") as f:
            index = json.load(f)
        filenames = sorted(set(index.get("weight_map", {}).values()))
        if not filenames:
            raise ValueError(f"No weight_map entries found in {index_files[0]}")
        shard_paths = [model_path / filename for filename in filenames]
    else:
        shard_paths = sorted(model_path.glob("*.safetensors"))

    missing = [str(path) for path in shard_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing safetensors shard(s): " + ", ".join(missing))
    if not shard_paths:
        raise FileNotFoundError(f"No safetensors files found under {model_path}")
    return shard_paths


def format_param_tree(params: Mapping[str, object] | nnx.State) -> list[str]:
    """Return stable dotted paths for a loaded parameter tree."""
    paths: list[str] = []
    tree = nnx.to_pure_dict(params) if isinstance(params, nnx.State) else params

    def walk(node: object, prefix: tuple[str, ...] = ()) -> None:
        if isinstance(node, Mapping):
            for key in sorted(node):
                walk(node[key], (*prefix, str(key)))
        else:
            paths.append(format_path(prefix))

    walk(tree)
    return paths
