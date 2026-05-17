from __future__ import annotations

from dataclasses import replace
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import Qwen35Config, Qwen35ForCausalLM, Qwen35VisionConfig, generate_greedy
from model.modeling_qwen35_flax import _apply_rotary_pos_emb_vision
from model.weight_loader import (
    expected_hf_to_flax_mapping,
    load_hf_weights,
    load_hf_weights_from_state_dict,
)


def tiny_config(layer_types=("linear_attention", "full_attention")) -> Qwen35Config:
    return Qwen35Config(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=len(layer_types),
        intermediate_size=64,
        vocab_size=128,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        head_dim=8,
        layer_types=tuple(layer_types),
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        partial_rotary_factor=1.0,
        mrope_section=(2, 1, 1),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        eos_token_id=2,
    )


def tiny_vision_config() -> Qwen35Config:
    return Qwen35Config(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        intermediate_size=64,
        vocab_size=128,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        head_dim=8,
        layer_types=("full_attention",),
        partial_rotary_factor=1.0,
        mrope_section=(2, 1, 1),
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        eos_token_id=2,
        image_token_id=99,
        vision_config=Qwen35VisionConfig(
            hidden_size=16,
            depth=1,
            num_heads=4,
            out_hidden_size=32,
            intermediate_size=32,
            num_position_embeddings=16,
            in_channels=3,
            temporal_patch_size=2,
            patch_size=2,
            spatial_merge_size=2,
        ),
    )


def _flat_paths(tree: dict, prefix: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    paths: set[tuple[str, ...]] = set()
    for key, value in tree.items():
        path = (*prefix, str(key))
        if isinstance(value, dict):
            paths.update(_flat_paths(value, path))
        else:
            paths.add(path)
    return paths


def _synthetic_hf_config(
    *,
    num_hidden_layers: int = 5,
    layer_types: tuple[str, ...] | None = (
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ),
    include_vision: bool = True,
) -> dict[str, object]:
    text_config: dict[str, object] = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "dtype": "float32",
        "eos_token_id": 7,
        "head_dim": 16,
        "hidden_act": "silu",
        "hidden_size": 48,
        "intermediate_size": 96,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 8,
        "max_position_embeddings": 4096,
        "model_type": "qwen3_5_text",
        "num_attention_heads": 3,
        "num_hidden_layers": num_hidden_layers,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "vocab_size": 256,
        "rope_parameters": {
            "mrope_section": [2, 2, 2],
            "partial_rotary_factor": 1.0,
            "rope_theta": 10000,
            "rope_type": "default",
        },
    }
    if layer_types is not None:
        text_config["layer_types"] = list(layer_types)
    else:
        text_config["full_attention_interval"] = 3

    hf_config: dict[str, object] = {
        "image_token_id": 200,
        "model_type": "qwen3_5",
        "text_config": text_config,
        "tie_word_embeddings": True,
    }
    if include_vision:
        hf_config["vision_config"] = {
            "depth": 2,
            "hidden_size": 24,
            "in_channels": 3,
            "intermediate_size": 64,
            "num_heads": 3,
            "num_position_embeddings": 16,
            "out_hidden_size": 48,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        }
    return hf_config


def _source_tensor_for_weight(name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    linear_names = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
        "lm_head",
    )
    if name.endswith("conv1d.weight"):
        source_shape = (expected_shape[0], 1, expected_shape[1])
    elif name.endswith(".weight") and any(part in name for part in linear_names):
        source_shape = (expected_shape[1], expected_shape[0])
    else:
        source_shape = expected_shape
    return np.zeros(source_shape, dtype=np.float32)


def test_hf_config_drives_non_4b_dimensions_and_layer_count() -> None:
    cfg = Qwen35Config.from_hf_config(_synthetic_hf_config())

    assert cfg.hidden_size == 48
    assert cfg.intermediate_size == 96
    assert cfg.num_hidden_layers == 5
    assert cfg.resolved_layer_types == (
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )
    assert cfg.vision_config is not None
    assert cfg.vision_config.hidden_size == 24
    assert cfg.vision_config.depth == 2

    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(20))
    state_paths = _flat_paths(nnx.to_pure_dict(nnx.state(model, nnx.Param)))
    assert ("model", "layers_4", "self_attn", "q_proj", "kernel") in state_paths
    assert not any(path[0] == "model" and path[1] == "layers_5" for path in state_paths if len(path) > 1)

    input_ids = jnp.asarray([[1, 2, 3]], dtype=jnp.int32)
    outputs = model(input_ids=input_ids)
    assert outputs["logits"].shape == (1, 3, cfg.vocab_size)


def test_hf_config_derives_layer_types_from_full_attention_interval() -> None:
    hf_config = _synthetic_hf_config(num_hidden_layers=6, layer_types=None, include_vision=False)
    cfg = Qwen35Config.from_hf_config(hf_config)

    assert cfg.resolved_layer_types == (
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )


def test_hf_config_accepts_disabled_moe_markers_and_rejects_enabled_moe() -> None:
    hf_config = _synthetic_hf_config(include_vision=False)
    raw_text_config = hf_config["text_config"]
    assert isinstance(raw_text_config, dict)
    text_config: dict[str, object] = {str(key): value for key, value in raw_text_config.items()}
    hf_config["text_config"] = text_config
    text_config["num_experts"] = 0
    assert Qwen35Config.from_hf_config(hf_config).num_hidden_layers == 5

    text_config["num_experts"] = 8
    with pytest.raises(ValueError, match="MoE Qwen3.5 configs are not supported"):
        Qwen35Config.from_hf_config(hf_config)


def test_nnx_state_paths_match_weight_mapping() -> None:
    for cfg in (tiny_config(), tiny_vision_config()):
        model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(10))
        state_paths = _flat_paths(nnx.to_pure_dict(nnx.state(model, nnx.Param)))
        expected_paths = {spec[0] for spec in expected_hf_to_flax_mapping(cfg).values()}
        assert state_paths == expected_paths


def test_model_initializes_and_forward_shape() -> None:
    cfg = tiny_config()
    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.asarray([[1, 2, 3, 4]], dtype=jnp.int32)
    outputs = model(input_ids=input_ids)
    assert outputs["logits"].shape == (1, 4, cfg.vocab_size)


def test_greedy_generation_appends_tokens() -> None:
    cfg = tiny_config(layer_types=("full_attention",))
    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(1))
    input_ids = jnp.asarray([[1, 2]], dtype=jnp.int32)
    generated = generate_greedy(model, input_ids, max_new_tokens=2)
    assert generated.shape == (1, 4)


def test_cached_prefill_matches_full_forward() -> None:
    cfg = tiny_config()
    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(11))
    input_ids = jnp.asarray([[1, 2, 3, 4]], dtype=jnp.int32)

    full_logits = model(input_ids=input_ids)["logits"]
    cached = model.prefill_cache(input_ids=input_ids, max_cache_length=8)

    assert jnp.max(jnp.abs(full_logits - cached["logits"])) < 1e-5
    assert len(cached["cache"]) == cfg.num_hidden_layers


def test_cached_decode_matches_full_forward() -> None:
    cfg = tiny_config()
    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(12))
    input_ids = jnp.asarray([[1, 2, 3, 4]], dtype=jnp.int32)
    next_ids = jnp.asarray([[5]], dtype=jnp.int32)

    cached = model.prefill_cache(input_ids=input_ids, max_cache_length=8)
    decoded = model.decode_cache(
        input_ids=next_ids,
        cache=cached["cache"],
        cache_length=jnp.asarray(input_ids.shape[1], dtype=jnp.int32),
    )
    full_logits = model(input_ids=jnp.asarray([[1, 2, 3, 4, 5]], dtype=jnp.int32))["logits"]

    assert jnp.max(jnp.abs(full_logits[:, -1:, :] - decoded["logits"])) < 1e-5


def test_vision_forward_replaces_image_token() -> None:
    cfg = tiny_vision_config()
    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(2))
    input_ids = jnp.asarray([[1, cfg.image_token_id, 2]], dtype=jnp.int32)
    pixels = jnp.zeros((4, 3 * 2 * 2 * 2), dtype=jnp.float32)
    d_image = jnp.asarray([[1, 2, 2]], dtype=jnp.int32)
    position_ids = jnp.asarray([[[0, 1, 2]], [[0, 1, 2]], [[0, 1, 2]]], dtype=jnp.int32)
    outputs = model(
        input_ids=input_ids,
        position_ids=position_ids,
        pixels=pixels,
        d_image=d_image,
    )
    assert outputs["logits"].shape == (1, 3, cfg.vocab_size)


def test_vision_forward_requires_multimodal_position_ids() -> None:
    cfg = tiny_vision_config()
    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(13))
    input_ids = jnp.asarray([[1, cfg.image_token_id, 2]], dtype=jnp.int32)
    pixels = jnp.zeros((1, 3 * 2 * 2 * 2), dtype=jnp.float32)
    d_image = jnp.asarray([[1, 2, 2]], dtype=jnp.int32)

    with pytest.raises(ValueError, match="position_ids must be provided"):
        model(input_ids=input_ids, pixels=pixels, d_image=d_image)


@pytest.mark.parametrize(
    ("input_ids", "match"),
    [
        ([[1, 2, 3]], "image_tokens=0 vision_features=1"),
        ([[1, 99, 99]], "image_tokens=2 vision_features=1"),
    ],
)
def test_vision_forward_rejects_image_token_feature_mismatch(input_ids, match) -> None:
    cfg = tiny_vision_config()
    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(14))
    input_ids = jnp.asarray(input_ids, dtype=jnp.int32)
    pixels = jnp.zeros((1, 3 * 2 * 2 * 2), dtype=jnp.float32)
    d_image = jnp.asarray([[1, 2, 2]], dtype=jnp.int32)
    position_ids = jnp.asarray([[[0, 1, 2]], [[0, 1, 2]], [[0, 1, 2]]], dtype=jnp.int32)

    with pytest.raises(ValueError, match=match):
        model(
            input_ids=input_ids,
            position_ids=position_ids,
            pixels=pixels,
            d_image=d_image,
        )


def test_vision_rope_uses_concatenated_frequencies() -> None:
    tensor = jnp.asarray([[[1.0, 2.0, 3.0, 4.0]]], dtype=jnp.float32)
    freqs = jnp.asarray([[0.25, 0.5]], dtype=jnp.float32)

    actual = _apply_rotary_pos_emb_vision(tensor, freqs)
    cos = jnp.asarray([[jnp.cos(0.25), jnp.cos(0.5), jnp.cos(0.25), jnp.cos(0.5)]])
    sin = jnp.asarray([[jnp.sin(0.25), jnp.sin(0.5), jnp.sin(0.25), jnp.sin(0.5)]])
    rotated = jnp.asarray([[[-3.0, -4.0, 1.0, 2.0]]])
    expected = tensor * cos[:, None, :] + rotated * sin[:, None, :]

    assert jnp.max(jnp.abs(actual - expected)) < 1e-6


def test_multimodal_position_ids_advance_by_image_span() -> None:
    import run

    input_ids = np.asarray([[10, 99, 99, 11]], dtype=np.int32)
    d_image = np.asarray([[1, 4, 2]], dtype=np.int32)

    position_ids = run.make_position_ids(
        input_ids,
        d_image=d_image,
        image_token_id=99,
        spatial_merge_size=2,
    )

    expected = np.asarray(
        [
            [[0, 1, 1, 3]],
            [[0, 1, 2, 3]],
            [[0, 1, 1, 3]],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(position_ids, expected)


def test_weight_loader_accepts_hf_language_prefix_alias() -> None:
    cfg = tiny_config(layer_types=("full_attention",))
    state = {}
    linear_names = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    for name, (_, _, expected_shape) in expected_hf_to_flax_mapping(cfg).items():
        if not name.startswith("model.language_model."):
            continue
        if name.endswith(".weight") and any(part in name for part in linear_names):
            source_shape = (expected_shape[1], expected_shape[0])
        else:
            source_shape = expected_shape
        state[name] = np.zeros(source_shape, dtype=np.float32)

    params, report = load_hf_weights_from_state_dict(state, cfg, dtype=jnp.float32)
    assert report.ok
    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(3))
    nnx.update(model, params)
    assert params["model"]["embed_tokens"]["embedding"].shape == (cfg.vocab_size, cfg.hidden_size)


def test_weight_loader_streams_safetensors_path(tmp_path) -> None:
    from safetensors.numpy import save_file

    cfg = tiny_config(layer_types=("linear_attention",))
    state = {}
    linear_names = (
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    for name, (_, _, expected_shape) in expected_hf_to_flax_mapping(cfg).items():
        if not name.startswith("model.language_model."):
            continue
        if name.endswith("conv1d.weight"):
            source_shape = (expected_shape[0], 1, expected_shape[1])
        elif name.endswith(".weight") and any(part in name for part in linear_names):
            source_shape = (expected_shape[1], expected_shape[0])
        else:
            source_shape = expected_shape
        state[name] = np.zeros(source_shape, dtype=np.float32)
    state["model.visual.placeholder"] = np.zeros((1,), dtype=np.float32)
    save_file(state, tmp_path / "model.safetensors")

    params, report = load_hf_weights(tmp_path, config=cfg, dtype=jnp.float32, return_report=True)
    assert report.ok
    assert report.ignored == ["model.visual.placeholder"]
    model = Qwen35ForCausalLM(cfg, rngs=nnx.Rngs(4))
    nnx.update(model, params)
    assert params["model"]["layers_0"]["linear_attn"]["conv1d"]["kernel"].shape == (64, 4)


def test_weight_loader_accepts_unprefixed_lm_head_for_untied_embeddings() -> None:
    cfg = replace(tiny_config(layer_types=("full_attention",)), tie_word_embeddings=False)
    state = {}
    for name, (_, _, expected_shape) in expected_hf_to_flax_mapping(cfg).items():
        if name == "lm_head.weight":
            state[name] = _source_tensor_for_weight(name, expected_shape)
            continue
        if not name.startswith("model.language_model."):
            continue
        if name.endswith(".lm_head.weight"):
            continue
        state[name] = _source_tensor_for_weight(name, expected_shape)

    params, report = load_hf_weights_from_state_dict(state, cfg, dtype=jnp.float32)

    assert report.ok
    assert params["lm_head"]["kernel"].shape == (cfg.hidden_size, cfg.vocab_size)
