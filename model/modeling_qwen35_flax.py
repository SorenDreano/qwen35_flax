from __future__ import annotations

import math
from collections.abc import Callable
from typing import TypeAlias, TypedDict

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.typing import DTypeLike

from .config import Qwen35Config, Qwen35VisionConfig


Initializer = Callable[..., jax.Array]
EmbeddingOutput = jax.Array | tuple[jax.Array, jax.Array]
LayerCache: TypeAlias = dict[str, jax.Array]
ModelCache: TypeAlias = tuple[LayerCache, ...]


class Qwen35ModelCacheOutput(TypedDict):
    hidden_states: jax.Array
    embedding: jax.Array | None
    cache: ModelCache


class Qwen35CausalLMCacheOutput(TypedDict):
    logits: jax.Array
    cache: ModelCache


def _normal_init(stddev: float = 0.02) -> Initializer:
    return jax.nn.initializers.normal(stddev)


def _zeros_init() -> Initializer:
    return jax.nn.initializers.zeros


def _ones_init() -> Initializer:
    return jax.nn.initializers.ones


def _ensure_rngs(rngs: nnx.Rngs | None) -> nnx.Rngs:
    return rngs if rngs is not None else nnx.Rngs(0)


def _init_param(
    init_fn: Initializer,
    shape: tuple[int, ...],
    dtype: DTypeLike,
    rngs: nnx.Rngs,
) -> nnx.Param:
    return nnx.Param(init_fn(rngs.params(), shape, dtype))


class Qwen35Linear(nnx.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        kernel_init: Initializer = _normal_init(),
        rngs: nnx.Rngs,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.kernel = _init_param(kernel_init, (in_features, out_features), param_dtype, rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.matmul(x, self.kernel[...].astype(self.dtype))


class Qwen35TokenEmbedding(nnx.Module):
    def __init__(
        self,
        num_embeddings: int,
        features: int,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        embedding_init: Initializer = _normal_init(),
        rngs: nnx.Rngs,
    ) -> None:
        self.num_embeddings = num_embeddings
        self.features = features
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.embedding = _init_param(embedding_init, (num_embeddings, features), param_dtype, rngs)

    def __call__(self, input_ids: jax.Array, return_embedding: bool = False) -> EmbeddingOutput:
        embedding = self.embedding[...]
        hidden_states = jnp.take(embedding.astype(self.dtype), input_ids, axis=0)
        if return_embedding:
            return hidden_states, embedding
        return hidden_states


class Qwen35RMSNorm(nnx.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        eps: float = 1e-6,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        weight_init: Initializer = _zeros_init(),
        offset: float = 1.0,
        rngs: nnx.Rngs,
    ) -> None:
        self.hidden_size = hidden_size
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.offset = offset
        self.weight = _init_param(weight_init, (hidden_size,), param_dtype, rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        x_f32 = x.astype(jnp.float32)
        variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
        y = x_f32 * jax.lax.rsqrt(variance + self.eps)
        y = y * (self.offset + self.weight[...].astype(jnp.float32))
        return y.astype(self.dtype)


class Qwen35RMSNormGated(nnx.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        eps: float = 1e-6,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.hidden_size = hidden_size
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.weight = _init_param(_ones_init(), (hidden_size,), param_dtype, rngs)

    def __call__(self, x: jax.Array, gate: jax.Array) -> jax.Array:
        input_dtype = x.dtype
        x_f32 = x.astype(jnp.float32)
        variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
        y = x_f32 * jax.lax.rsqrt(variance + self.eps)
        y = y.astype(input_dtype) * self.weight[...].astype(input_dtype)
        y = y * jax.nn.silu(gate.astype(jnp.float32)).astype(input_dtype)
        return y.astype(self.dtype)


class Qwen35VisionLinear(nnx.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        use_bias: bool = True,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = use_bias
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.kernel = _init_param(_normal_init(), (in_features, out_features), param_dtype, rngs)
        if use_bias:
            self.bias = _init_param(jax.nn.initializers.zeros, (out_features,), param_dtype, rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        y = jnp.matmul(x, self.kernel[...].astype(self.dtype))
        if self.use_bias:
            y = y + self.bias[...].astype(self.dtype)
        return y


class Qwen35VisionLayerNorm(nnx.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        eps: float = 1e-6,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.hidden_size = hidden_size
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.weight = _init_param(jax.nn.initializers.ones, (hidden_size,), param_dtype, rngs)
        self.bias = _init_param(jax.nn.initializers.zeros, (hidden_size,), param_dtype, rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        x_f32 = x.astype(jnp.float32)
        mean = jnp.mean(x_f32, axis=-1, keepdims=True)
        variance = jnp.mean(jnp.square(x_f32 - mean), axis=-1, keepdims=True)
        y = (x_f32 - mean) * jax.lax.rsqrt(variance + self.eps)
        y = y * self.weight[...].astype(jnp.float32) + self.bias[...].astype(jnp.float32)
        return y.astype(self.dtype)


class Qwen35VisionPatchEmbed(nnx.Module):
    def __init__(
        self,
        config: Qwen35VisionConfig,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        in_features = config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size
        self.kernel = _init_param(_normal_init(), (in_features, config.hidden_size), param_dtype, rngs)
        self.bias = _init_param(jax.nn.initializers.zeros, (config.hidden_size,), param_dtype, rngs)

    def __call__(self, pixels: jax.Array) -> jax.Array:
        return jnp.matmul(pixels.astype(self.dtype), self.kernel[...].astype(self.dtype)) + self.bias[...].astype(self.dtype)


class Qwen35VisionEmbedding(nnx.Module):
    def __init__(
        self,
        num_embeddings: int,
        features: int,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.num_embeddings = num_embeddings
        self.features = features
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.embedding = _init_param(_normal_init(), (num_embeddings, features), param_dtype, rngs)

    def __call__(self) -> jax.Array:
        return self.embedding[...].astype(self.dtype)


def _apply_rotary_pos_emb_vision(tensor: jax.Array, freqs: jax.Array) -> jax.Array:
    tensor_dtype = tensor.dtype
    tensor = tensor.astype(jnp.float32)
    cos = jnp.concatenate([jnp.cos(freqs), jnp.cos(freqs)], axis=-1)[:, None, :].astype(jnp.float32)
    sin = jnp.concatenate([jnp.sin(freqs), jnp.sin(freqs)], axis=-1)[:, None, :].astype(jnp.float32)
    out = (tensor * cos) + (_rotate_half(tensor) * sin)
    return out.astype(tensor_dtype)


class Qwen35VisionAttention(nnx.Module):
    def __init__(
        self,
        config: Qwen35VisionConfig,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.qkv = Qwen35VisionLinear(
            config.hidden_size,
            config.hidden_size * 3,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.proj = Qwen35VisionLinear(
            config.hidden_size,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, cu_seqlens: jax.Array, rotary_pos_emb: jax.Array) -> jax.Array:
        cfg = self.config
        seq_length = x.shape[0]
        head_dim = cfg.hidden_size // cfg.num_heads
        qkv = self.qkv(x)
        qkv = qkv.reshape(seq_length, 3, cfg.num_heads, head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = _apply_rotary_pos_emb_vision(q, rotary_pos_emb)
        k = _apply_rotary_pos_emb_vision(k, rotary_pos_emb)

        q = jnp.transpose(q, (1, 0, 2))
        k = jnp.transpose(k, (1, 0, 2))
        v = jnp.transpose(v, (1, 0, 2))
        attn_weights = jnp.matmul(q, jnp.swapaxes(k, -1, -2)).astype(jnp.float32)
        attn_weights = attn_weights / math.sqrt(head_dim)
        attn_weights = attn_weights + self._block_attention_mask(seq_length, cu_seqlens)
        attn_weights = jax.nn.softmax(attn_weights, axis=-1).astype(self.dtype)
        attn_output = jnp.matmul(attn_weights, v)
        attn_output = jnp.transpose(attn_output, (1, 0, 2)).reshape(seq_length, cfg.hidden_size)
        return self.proj(attn_output)

    @staticmethod
    def _block_attention_mask(seq_length: int, cu_seqlens: jax.Array) -> jax.Array:
        cu = np.asarray(cu_seqlens, dtype=np.int32)
        mask = np.full((seq_length, seq_length), np.finfo(np.float32).min, dtype=np.float32)
        for idx in range(1, len(cu)):
            start = int(cu[idx - 1])
            end = int(cu[idx])
            mask[start:end, start:end] = 0.0
        return jnp.asarray(mask)[None, :, :]


class Qwen35VisionMLP(nnx.Module):
    def __init__(
        self,
        config: Qwen35VisionConfig,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.linear_fc1 = Qwen35VisionLinear(
            config.hidden_size,
            config.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.linear_fc2 = Qwen35VisionLinear(
            config.intermediate_size,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.linear_fc1(x)
        x = jax.nn.gelu(x, approximate=True)
        return self.linear_fc2(x)


class Qwen35VisionBlock(nnx.Module):
    def __init__(
        self,
        config: Qwen35VisionConfig,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.norm1 = Qwen35VisionLayerNorm(config.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.attn = Qwen35VisionAttention(config, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.norm2 = Qwen35VisionLayerNorm(config.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.mlp = Qwen35VisionMLP(config, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def __call__(self, x: jax.Array, cu_seqlens: jax.Array, rotary_pos_emb: jax.Array) -> jax.Array:
        x = x + self.attn(
            self.norm1(x),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
        )
        x = x + self.mlp(self.norm2(x))
        return x


class Qwen35PatchMerger(nnx.Module):
    def __init__(
        self,
        config: Qwen35VisionConfig,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.norm = Qwen35VisionLayerNorm(config.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.linear_fc1 = Qwen35VisionLinear(hidden_size, hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.linear_fc2 = Qwen35VisionLinear(
            hidden_size,
            config.out_hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        cfg = self.config
        hidden_size = cfg.hidden_size * (cfg.spatial_merge_size**2)
        x = self.norm(x)
        x = x.reshape(-1, hidden_size)
        x = self.linear_fc1(x)
        x = jax.nn.gelu(x, approximate=False)
        return self.linear_fc2(x)


class Qwen35VisionEncoder(nnx.Module):
    def __init__(
        self,
        config: Qwen35VisionConfig,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.patch_embed = Qwen35VisionPatchEmbed(config, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.pos_embed = Qwen35VisionEmbedding(
            config.num_position_embeddings,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        for layer_idx in range(config.depth):
            setattr(
                self,
                f"blocks_{layer_idx}",
                Qwen35VisionBlock(config, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
            )
        self.merger = Qwen35PatchMerger(config, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def __call__(self, pixels: jax.Array, d_image: jax.Array) -> jax.Array:
        cfg = self.config
        hidden_states = self.patch_embed(pixels)
        pos_table = self.pos_embed()
        hidden_states = hidden_states + self._fast_pos_embed_interpolate(d_image, pos_table)
        rotary_pos_emb = self._rot_pos_emb(d_image)
        cu_seqlens = self._get_cu_seqlens(d_image)

        for layer_idx in range(cfg.depth):
            block = getattr(self, f"blocks_{layer_idx}")
            hidden_states = block(hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb)

        return self.merger(hidden_states)

    def _fast_pos_embed_interpolate(self, d_image: jax.Array, pos_table: jax.Array) -> jax.Array:
        cfg = self.config
        grids = np.asarray(d_image, dtype=np.int32)
        num_grid_per_side = int(cfg.num_position_embeddings**0.5)
        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for _, h, w in grids:
            h_idxs = np.linspace(0, num_grid_per_side - 1, int(h), dtype=np.float32)
            w_idxs = np.linspace(0, num_grid_per_side - 1, int(w), dtype=np.float32)
            h_floor = h_idxs.astype(np.int32)
            w_floor = w_idxs.astype(np.int32)
            h_ceil = np.clip(h_floor + 1, 0, num_grid_per_side - 1)
            w_ceil = np.clip(w_floor + 1, 0, num_grid_per_side - 1)
            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            base_h = h_floor * num_grid_per_side
            base_h_ceil = h_ceil * num_grid_per_side
            indices = [
                (base_h[:, None] + w_floor[None, :]).reshape(-1),
                (base_h[:, None] + w_ceil[None, :]).reshape(-1),
                (base_h_ceil[:, None] + w_floor[None, :]).reshape(-1),
                (base_h_ceil[:, None] + w_ceil[None, :]).reshape(-1),
            ]
            weights = [
                ((1 - dh)[:, None] * (1 - dw)[None, :]).reshape(-1),
                ((1 - dh)[:, None] * dw[None, :]).reshape(-1),
                (dh[:, None] * (1 - dw)[None, :]).reshape(-1),
                (dh[:, None] * dw[None, :]).reshape(-1),
            ]
            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())

        idx = jnp.asarray(idx_list, dtype=jnp.int32)
        weights = jnp.asarray(weight_list, dtype=self.dtype)
        pos_embeds = pos_table[idx] * weights[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        pieces = []
        start = 0
        merge = cfg.spatial_merge_size
        for t, h, w in grids:
            patch_count = int(h * w)
            pos_embed = patch_pos_embeds[start : start + patch_count]
            start += patch_count
            pos_embed = jnp.repeat(pos_embed, int(t), axis=0)
            pos_embed = pos_embed.reshape(
                int(t),
                int(h) // merge,
                merge,
                int(w) // merge,
                merge,
                cfg.hidden_size,
            )
            pos_embed = jnp.transpose(pos_embed, (0, 1, 3, 2, 4, 5)).reshape(-1, cfg.hidden_size)
            pieces.append(pos_embed)
        return jnp.concatenate(pieces, axis=0).astype(self.dtype)

    def _rot_pos_emb(self, d_image: jax.Array) -> jax.Array:
        cfg = self.config
        grids = np.asarray(d_image, dtype=np.int32)
        pos_ids = []
        sms = cfg.spatial_merge_size
        for t, h, w in grids:
            hpos = np.arange(h, dtype=np.int32)[:, None].repeat(w, axis=1)
            hpos = hpos.reshape(h // sms, sms, w // sms, sms).swapaxes(1, 2).reshape(-1)
            wpos = np.arange(w, dtype=np.int32)[None, :].repeat(h, axis=0)
            wpos = wpos.reshape(h // sms, sms, w // sms, sms).swapaxes(1, 2).reshape(-1)
            ids = np.stack([hpos, wpos], axis=-1)
            pos_ids.append(np.tile(ids, (int(t), 1)))

        pos_ids_np = np.concatenate(pos_ids, axis=0)
        max_grid_size = int(grids[:, 1:].max())
        head_dim = cfg.hidden_size // cfg.num_heads
        rotary_dim = head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (jnp.arange(0, rotary_dim, 2, dtype=jnp.float32) / float(rotary_dim)))
        seq = jnp.arange(max_grid_size, dtype=jnp.float32)
        freqs = jnp.outer(seq, inv_freq)
        return freqs[jnp.asarray(pos_ids_np, dtype=jnp.int32)].reshape(pos_ids_np.shape[0], -1).astype(self.dtype)

    @staticmethod
    def _get_cu_seqlens(d_image: jax.Array) -> jax.Array:
        grids = np.asarray(d_image, dtype=np.int32)
        lengths = []
        for t, h, w in grids:
            lengths.extend([int(h * w)] * int(t))
        return jnp.asarray([0, *np.cumsum(lengths).tolist()], dtype=jnp.int32)


class Qwen35RotaryEmbedding(nnx.Module):
    def __init__(self, config: Qwen35Config, *, dtype: DTypeLike = jnp.bfloat16) -> None:
        self.config = config
        self.dtype = dtype

    def __call__(self, x: jax.Array, position_ids: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
        batch_size, seq_len = x.shape[:2]
        if position_ids is None:
            position_ids = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
            position_ids = jnp.broadcast_to(position_ids, (batch_size, seq_len))
        if position_ids.ndim == 2:
            position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, *position_ids.shape))
        if position_ids.shape[0] != 3:
            raise ValueError(f"position_ids must have shape [batch, seq] or [3, batch, seq], got {position_ids.shape}")

        rotary_dim = self.config.rotary_dim
        inv_freq = 1.0 / (
            self.config.rope_theta
            ** (jnp.arange(0, rotary_dim, 2, dtype=jnp.float32) / float(rotary_dim))
        )
        freqs = position_ids.astype(jnp.float32)[..., None] * inv_freq
        freqs = self._apply_interleaved_mrope(freqs, self.config.mrope_section)
        emb = jnp.concatenate([freqs, freqs], axis=-1)
        return jnp.cos(emb).astype(self.dtype), jnp.sin(emb).astype(self.dtype)

    @staticmethod
    def _apply_interleaved_mrope(freqs: jax.Array, mrope_section: tuple[int, int, int]) -> jax.Array:
        selectors = [0] * freqs.shape[-1]
        for dim, offset in enumerate((1, 2), start=1):
            length = min(mrope_section[dim] * 3, len(selectors))
            for idx in range(offset, length, 3):
                selectors[idx] = dim
        selector = jnp.asarray(selectors, dtype=jnp.int32)
        weights = jax.nn.one_hot(selector, 3, dtype=freqs.dtype).T
        return jnp.einsum("tbsd,td->bsd", freqs, weights)


def _rotate_half(x: jax.Array) -> jax.Array:
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rotary_pos_emb(q: jax.Array, k: jax.Array, cos: jax.Array, sin: jax.Array) -> tuple[jax.Array, jax.Array]:
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    rotary_dim = cos.shape[-1]

    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    return jnp.concatenate([q_embed, q_pass], axis=-1), jnp.concatenate([k_embed, k_pass], axis=-1)


def _l2norm(x: jax.Array, axis: int = -1, eps: float = 1e-6) -> jax.Array:
    return x * jax.lax.rsqrt(jnp.sum(jnp.square(x), axis=axis, keepdims=True) + eps)


def _expand_kv(hidden_states: jax.Array, repeats: int) -> jax.Array:
    if repeats == 1:
        return hidden_states
    return jnp.repeat(hidden_states, repeats, axis=1)


class Qwen35Attention(nnx.Module):
    def __init__(self, config: Qwen35Config, *, rngs: nnx.Rngs) -> None:
        self.config = config
        head_dim = config.resolved_head_dim
        dtype = config.dtype
        param_dtype = config.param_dtype
        self.q_proj = Qwen35Linear(
            config.hidden_size,
            config.num_attention_heads * head_dim * 2,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.k_proj = Qwen35Linear(
            config.hidden_size,
            config.num_key_value_heads * head_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.v_proj = Qwen35Linear(
            config.hidden_size,
            config.num_key_value_heads * head_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.q_norm = Qwen35RMSNorm(
            head_dim,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.k_norm = Qwen35RMSNorm(
            head_dim,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.o_proj = Qwen35Linear(
            config.num_attention_heads * head_dim,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        attention_mask: jax.Array | None = None,
    ) -> jax.Array:
        cfg = self.config
        batch_size, seq_len, _ = hidden_states.shape
        head_dim = cfg.resolved_head_dim
        dtype = cfg.dtype

        query_states, key_states, value_states, gate = self._project_qkv(
            hidden_states,
            position_embeddings,
        )
        return self._attention_output(
            query_states,
            key_states,
            value_states,
            gate,
            attention_mask=attention_mask,
        )

    def init_cache(self, batch_size: int, max_cache_length: int) -> dict[str, jax.Array]:
        cfg = self.config
        shape = (
            batch_size,
            cfg.num_key_value_heads,
            max_cache_length,
            cfg.resolved_head_dim,
        )
        return {
            "key": jnp.zeros(shape, dtype=cfg.dtype),
            "value": jnp.zeros(shape, dtype=cfg.dtype),
        }

    def prefill_cache(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        cache: dict[str, jax.Array],
        attention_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        query_states, key_states, value_states, gate = self._project_qkv(
            hidden_states,
            position_embeddings,
        )
        output = self._attention_output(
            query_states,
            key_states,
            value_states,
            gate,
            attention_mask=attention_mask,
        )
        seq_len = hidden_states.shape[1]
        new_cache = {
            "key": cache["key"].at[:, :, :seq_len, :].set(key_states),
            "value": cache["value"].at[:, :, :seq_len, :].set(value_states),
        }
        return output, new_cache

    def decode_cache(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        cache: dict[str, jax.Array],
        cache_length: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        cfg = self.config
        batch_size, seq_len, _ = hidden_states.shape
        if seq_len != 1:
            raise ValueError(f"decode_cache expects seq_len=1, got {seq_len}")
        head_dim = cfg.resolved_head_dim
        dtype = cfg.dtype

        query_states, key_states, value_states, gate = self._project_qkv(
            hidden_states,
            position_embeddings,
        )

        start = (0, 0, cache_length, 0)
        new_key = jax.lax.dynamic_update_slice(cache["key"], key_states, start)
        new_value = jax.lax.dynamic_update_slice(cache["value"], value_states, start)
        new_cache = {"key": new_key, "value": new_value}

        repeats = cfg.num_attention_heads // cfg.num_key_value_heads
        key_states = _expand_kv(new_key, repeats)
        value_states = _expand_kv(new_value, repeats)

        attn_scores = jnp.einsum("bhtd,bhsd->bhts", query_states, key_states).astype(jnp.float32)
        attn_scores = attn_scores * (head_dim**-0.5)
        positions = jnp.arange(new_key.shape[2], dtype=jnp.int32)
        mask = positions[None, None, None, :] <= cache_length
        min_value = jnp.finfo(jnp.float32).min
        attn_scores = jnp.where(mask, attn_scores, min_value)
        attn_weights = jax.nn.softmax(attn_scores, axis=-1).astype(dtype)
        attn_output = jnp.einsum("bhts,bhsd->bhtd", attn_weights, value_states)
        attn_output = jnp.transpose(attn_output, (0, 2, 1, 3)).reshape(batch_size, seq_len, -1)
        attn_output = attn_output * jax.nn.sigmoid(gate).astype(dtype)
        return self.o_proj(attn_output), new_cache

    def _project_qkv(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        cfg = self.config
        batch_size, seq_len, _ = hidden_states.shape
        head_dim = cfg.resolved_head_dim

        qg = self.q_proj(hidden_states)
        qg = qg.reshape(batch_size, seq_len, cfg.num_attention_heads, head_dim * 2)
        query_states, gate = jnp.split(qg, 2, axis=-1)
        gate = gate.reshape(batch_size, seq_len, cfg.num_attention_heads * head_dim)

        key_states = self.k_proj(hidden_states).reshape(batch_size, seq_len, cfg.num_key_value_heads, head_dim)
        value_states = self.v_proj(hidden_states).reshape(batch_size, seq_len, cfg.num_key_value_heads, head_dim)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        query_states = jnp.transpose(query_states, (0, 2, 1, 3))
        key_states = jnp.transpose(key_states, (0, 2, 1, 3))
        value_states = jnp.transpose(value_states, (0, 2, 1, 3))

        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, *position_embeddings)
        return query_states, key_states, value_states, gate

    def _attention_output(
        self,
        query_states: jax.Array,
        key_states: jax.Array,
        value_states: jax.Array,
        gate: jax.Array,
        attention_mask: jax.Array | None = None,
    ) -> jax.Array:
        cfg = self.config
        batch_size, seq_len = gate.shape[:2]
        head_dim = cfg.resolved_head_dim
        dtype = cfg.dtype

        repeats = cfg.num_attention_heads // cfg.num_key_value_heads
        key_states = _expand_kv(key_states, repeats)
        value_states = _expand_kv(value_states, repeats)

        attn_scores = jnp.einsum("bhtd,bhsd->bhts", query_states, key_states).astype(jnp.float32)
        attn_scores = attn_scores * (head_dim**-0.5)
        attn_scores = self._apply_attention_mask(attn_scores, attention_mask)
        attn_weights = jax.nn.softmax(attn_scores, axis=-1).astype(dtype)
        attn_output = jnp.einsum("bhts,bhsd->bhtd", attn_weights, value_states)
        attn_output = jnp.transpose(attn_output, (0, 2, 1, 3)).reshape(batch_size, seq_len, -1)
        attn_output = attn_output * jax.nn.sigmoid(gate).astype(dtype)
        return self.o_proj(attn_output)

    @staticmethod
    def _apply_attention_mask(attn_scores: jax.Array, attention_mask: jax.Array | None) -> jax.Array:
        _, _, q_len, k_len = attn_scores.shape
        q_positions = jnp.arange(q_len)[:, None]
        k_positions = jnp.arange(k_len)[None, :]
        mask = k_positions <= q_positions
        mask = mask[None, None, :, :]
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                key_mask = attention_mask[:, None, None, :].astype(bool)
                mask = jnp.logical_and(mask, key_mask)
            elif attention_mask.ndim == 4:
                return attn_scores + attention_mask.astype(jnp.float32)
            else:
                raise ValueError(f"attention_mask must have shape [batch, seq] or [batch, heads, q, k], got {attention_mask.shape}")
        min_value = jnp.finfo(jnp.float32).min
        return jnp.where(mask, attn_scores, min_value)


class Qwen35DepthwiseCausalConv1D(nnx.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        *,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        rngs: nnx.Rngs,
    ) -> None:
        self.channels = channels
        self.kernel_size = kernel_size
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.kernel = _init_param(_normal_init(), (channels, kernel_size), param_dtype, rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        kernel = jnp.transpose(self.kernel[...].astype(self.dtype), (1, 0))[:, None, :]
        y = jax.lax.conv_general_dilated(
            x,
            kernel,
            window_strides=(1,),
            padding=[(self.kernel_size - 1, self.kernel_size - 1)],
            dimension_numbers=("NWC", "WIO", "NWC"),
            feature_group_count=self.channels,
        )
        return y[:, : x.shape[1], :]

    def init_cache(self, batch_size: int) -> jax.Array:
        tail_len = self.kernel_size - 1
        return jnp.zeros((batch_size, tail_len, self.channels), dtype=self.dtype)

    def prefill_cache(self, x: jax.Array) -> jax.Array:
        tail_len = self.kernel_size - 1
        if tail_len == 0:
            return jnp.zeros((x.shape[0], 0, x.shape[-1]), dtype=self.dtype)
        padding = jnp.zeros((x.shape[0], tail_len, x.shape[-1]), dtype=x.dtype)
        return jnp.concatenate([padding, x], axis=1)[:, -tail_len:, :]

    def decode_cache(self, x: jax.Array, cache: jax.Array) -> tuple[jax.Array, jax.Array]:
        if x.shape[1] != 1:
            raise ValueError(f"decode_cache expects seq_len=1, got {x.shape[1]}")
        if self.kernel_size == 1:
            window = x
            new_cache = cache
        else:
            window = jnp.concatenate([cache, x], axis=1)
            new_cache = window[:, 1:, :]
        kernel = jnp.transpose(self.kernel[...].astype(self.dtype), (1, 0))
        y = jnp.sum(window.astype(self.dtype) * kernel[None, :, :], axis=1, keepdims=True)
        return y, new_cache


class Qwen35GatedDeltaNet(nnx.Module):
    def __init__(self, config: Qwen35Config, *, rngs: nnx.Rngs) -> None:
        self.config = config
        dtype = config.dtype
        param_dtype = config.param_dtype
        num_k_heads = config.resolved_linear_num_key_heads
        num_v_heads = config.resolved_linear_num_value_heads
        head_k_dim = config.resolved_linear_key_head_dim
        head_v_dim = config.resolved_linear_value_head_dim
        key_dim = num_k_heads * head_k_dim
        value_dim = num_v_heads * head_v_dim
        conv_dim = key_dim * 2 + value_dim

        self.in_proj_qkv = Qwen35Linear(
            config.hidden_size,
            conv_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.conv1d = Qwen35DepthwiseCausalConv1D(
            conv_dim,
            config.linear_conv_kernel_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.in_proj_z = Qwen35Linear(config.hidden_size, value_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.in_proj_b = Qwen35Linear(config.hidden_size, num_v_heads, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.in_proj_a = Qwen35Linear(config.hidden_size, num_v_heads, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.dt_bias = _init_param(_ones_init(), (num_v_heads,), param_dtype, rngs)
        self.A_log = _init_param(_normal_init(), (num_v_heads,), param_dtype, rngs)
        self.norm = Qwen35RMSNormGated(
            head_v_dim,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.out_proj = Qwen35Linear(value_dim, config.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def __call__(self, hidden_states: jax.Array, attention_mask: jax.Array | None = None) -> jax.Array:
        cfg = self.config
        batch_size, seq_len, _ = hidden_states.shape

        if attention_mask is not None and attention_mask.ndim == 2:
            hidden_states = hidden_states * attention_mask[:, :, None].astype(hidden_states.dtype)

        query, key, value, z, g, beta, _, _ = self._project_inputs(hidden_states)
        y, _ = self._gated_delta_rule(query, key, value, g, beta)
        return self._output_from_delta(y, z, batch_size, seq_len)

    def init_cache(self, batch_size: int) -> dict[str, jax.Array]:
        cfg = self.config
        state_shape = (
            batch_size,
            cfg.resolved_linear_num_value_heads,
            cfg.resolved_linear_key_head_dim,
            cfg.resolved_linear_value_head_dim,
        )
        return {
            "conv": self.conv1d.init_cache(batch_size),
            "state": jnp.zeros(state_shape, dtype=jnp.float32),
        }

    def prefill_cache(
        self,
        hidden_states: jax.Array,
        attention_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        if attention_mask is not None and attention_mask.ndim == 2:
            hidden_states = hidden_states * attention_mask[:, :, None].astype(hidden_states.dtype)
        query, key, value, z, g, beta, raw_qkv, _ = self._project_inputs(hidden_states)
        y, state = self._gated_delta_rule(query, key, value, g, beta)
        output = self._output_from_delta(y, z, hidden_states.shape[0], hidden_states.shape[1])
        return output, {
            "conv": self.conv1d.prefill_cache(raw_qkv),
            "state": state,
        }

    def decode_cache(
        self,
        hidden_states: jax.Array,
        cache: dict[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        if hidden_states.shape[1] != 1:
            raise ValueError(f"decode_cache expects seq_len=1, got {hidden_states.shape[1]}")
        cfg = self.config
        dtype = cfg.dtype
        batch_size, seq_len, _ = hidden_states.shape
        query, key, value, z, g, beta, _, conv_cache = self._project_inputs(
            hidden_states,
            conv_cache=cache["conv"],
        )
        if conv_cache is None:
            raise TypeError("Expected updated convolution cache")
        y, state = self._gated_delta_rule(query, key, value, g, beta, initial_state=cache["state"])
        return self._output_from_delta(y, z, batch_size, seq_len), {"conv": conv_cache, "state": state}

    def _project_inputs(
        self,
        hidden_states: jax.Array,
        conv_cache: jax.Array | None = None,
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array | None,
    ]:
        cfg = self.config
        batch_size, seq_len, _ = hidden_states.shape

        num_k_heads = cfg.resolved_linear_num_key_heads
        num_v_heads = cfg.resolved_linear_num_value_heads
        head_k_dim = cfg.resolved_linear_key_head_dim
        head_v_dim = cfg.resolved_linear_value_head_dim
        key_dim = num_k_heads * head_k_dim
        value_dim = num_v_heads * head_v_dim

        raw_qkv = self.in_proj_qkv(hidden_states)
        new_conv_cache = None
        if conv_cache is None:
            qkv = self.conv1d(raw_qkv)
        else:
            qkv, new_conv_cache = self.conv1d.decode_cache(raw_qkv, conv_cache)
        qkv = jax.nn.silu(qkv)

        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, num_v_heads, head_v_dim)
        beta = jax.nn.sigmoid(self.in_proj_b(hidden_states))
        a = self.in_proj_a(hidden_states)

        g = -jnp.exp(self.A_log[...].astype(jnp.float32)) * jax.nn.softplus(
            a.astype(jnp.float32) + self.dt_bias[...].astype(jnp.float32)
        )

        query, key, value = jnp.split(qkv, [key_dim, key_dim * 2], axis=-1)
        query = query.reshape(batch_size, seq_len, num_k_heads, head_k_dim)
        key = key.reshape(batch_size, seq_len, num_k_heads, head_k_dim)
        value = value.reshape(batch_size, seq_len, num_v_heads, head_v_dim)

        if num_v_heads > num_k_heads:
            repeat = num_v_heads // num_k_heads
            query = jnp.repeat(query, repeat, axis=2)
            key = jnp.repeat(key, repeat, axis=2)

        return query, key, value, z, g, beta, raw_qkv, new_conv_cache

    def _output_from_delta(
        self,
        y: jax.Array,
        z: jax.Array,
        batch_size: int,
        seq_len: int,
    ) -> jax.Array:
        cfg = self.config
        head_v_dim = cfg.resolved_linear_value_head_dim
        value_dim = cfg.resolved_linear_num_value_heads * head_v_dim
        y = y.reshape(-1, head_v_dim)
        z = z.reshape(-1, head_v_dim)
        y = self.norm(y, z)
        y = y.reshape(batch_size, seq_len, value_dim)
        return self.out_proj(y).astype(cfg.dtype)

    @staticmethod
    def _gated_delta_rule(
        query: jax.Array,
        key: jax.Array,
        value: jax.Array,
        g: jax.Array,
        beta: jax.Array,
        initial_state: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        out_dtype = query.dtype
        query = (_l2norm(query.astype(jnp.float32)) / math.sqrt(query.shape[-1])).transpose(1, 0, 2, 3)
        key = _l2norm(key.astype(jnp.float32)).transpose(1, 0, 2, 3)
        value = value.astype(jnp.float32).transpose(1, 0, 2, 3)
        g = g.astype(jnp.float32).transpose(1, 0, 2)
        beta = beta.astype(jnp.float32).transpose(1, 0, 2)

        batch_size, num_heads, key_dim = key.shape[1], key.shape[2], key.shape[3]
        value_dim = value.shape[-1]
        if initial_state is None:
            state0 = jnp.zeros((batch_size, num_heads, key_dim, value_dim), dtype=jnp.float32)
        else:
            state0 = initial_state.astype(jnp.float32)

        def step(state: jax.Array, inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]):
            q_t, k_t, v_t, g_t, beta_t = inputs
            state = state * jnp.exp(g_t)[:, :, None, None]
            kv_mem = jnp.sum(state * k_t[:, :, :, None], axis=-2)
            delta = (v_t - kv_mem) * beta_t[:, :, None]
            state = state + k_t[:, :, :, None] * delta[:, :, None, :]
            out_t = jnp.sum(state * q_t[:, :, :, None], axis=-2)
            return state, out_t

        state, outputs = jax.lax.scan(step, state0, (query, key, value, g, beta))
        return outputs.transpose(1, 0, 2, 3).astype(out_dtype), state


class Qwen35MLP(nnx.Module):
    def __init__(self, config: Qwen35Config, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.gate_proj = Qwen35Linear(
            config.hidden_size,
            config.intermediate_size,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.up_proj = Qwen35Linear(
            config.hidden_size,
            config.intermediate_size,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.down_proj = Qwen35Linear(
            config.intermediate_size,
            config.hidden_size,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        x = jax.nn.silu(gate) * up
        return self.down_proj(x)


class Qwen35DecoderLayer(nnx.Module):
    def __init__(self, config: Qwen35Config, layer_idx: int, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.layer_idx = layer_idx
        self.input_layernorm = Qwen35RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        layer_type = config.resolved_layer_types[layer_idx]
        if layer_type == "linear_attention":
            self.linear_attn = Qwen35GatedDeltaNet(config, rngs=rngs)
        elif layer_type == "full_attention":
            self.self_attn = Qwen35Attention(config, rngs=rngs)
        else:
            raise ValueError(f"Unsupported layer type {layer_type!r}")
        self.post_attention_layernorm = Qwen35RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.mlp = Qwen35MLP(config, rngs=rngs)

    def __call__(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        attention_mask: jax.Array | None = None,
    ) -> jax.Array:
        cfg = self.config
        layer_type = cfg.resolved_layer_types[self.layer_idx]
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, attention_mask=attention_mask)
        elif layer_type == "full_attention":
            hidden_states = self.self_attn(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
            )
        else:
            raise ValueError(f"Unsupported layer type {layer_type!r}")

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states

    def init_cache(self, batch_size: int, max_cache_length: int) -> dict[str, jax.Array]:
        layer_type = self.config.resolved_layer_types[self.layer_idx]
        if layer_type == "linear_attention":
            return self.linear_attn.init_cache(batch_size)
        if layer_type == "full_attention":
            return self.self_attn.init_cache(batch_size, max_cache_length)
        raise ValueError(f"Unsupported layer type {layer_type!r}")

    def prefill_cache(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        cache: dict[str, jax.Array],
        attention_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        layer_type = self.config.resolved_layer_types[self.layer_idx]
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if layer_type == "linear_attention":
            hidden_states, cache = self.linear_attn.prefill_cache(hidden_states, attention_mask=attention_mask)
        elif layer_type == "full_attention":
            hidden_states, cache = self.self_attn.prefill_cache(
                hidden_states,
                position_embeddings=position_embeddings,
                cache=cache,
                attention_mask=attention_mask,
            )
        else:
            raise ValueError(f"Unsupported layer type {layer_type!r}")

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states, cache

    def decode_cache(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        cache: dict[str, jax.Array],
        cache_length: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        layer_type = self.config.resolved_layer_types[self.layer_idx]
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if layer_type == "linear_attention":
            hidden_states, cache = self.linear_attn.decode_cache(hidden_states, cache=cache)
        elif layer_type == "full_attention":
            hidden_states, cache = self.self_attn.decode_cache(
                hidden_states,
                position_embeddings=position_embeddings,
                cache=cache,
                cache_length=cache_length,
            )
        else:
            raise ValueError(f"Unsupported layer type {layer_type!r}")

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states, cache


class Qwen35Model(nnx.Module):
    def __init__(self, config: Qwen35Config, *, rngs: nnx.Rngs | None = None) -> None:
        rngs = _ensure_rngs(rngs)
        self.config = config
        self.embed_tokens = Qwen35TokenEmbedding(
            config.vocab_size,
            config.hidden_size,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        if config.vision_config is not None:
            self.visual = Qwen35VisionEncoder(
                config.vision_config,
                dtype=config.dtype,
                param_dtype=config.param_dtype,
                rngs=rngs,
            )
        self.rotary_emb = Qwen35RotaryEmbedding(config, dtype=config.dtype)
        for layer_idx in range(config.num_hidden_layers):
            setattr(self, f"layers_{layer_idx}", Qwen35DecoderLayer(config, layer_idx=layer_idx, rngs=rngs))
        self.norm = Qwen35RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        input_ids: jax.Array,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
        pixels: jax.Array | None = None,
        d_image: jax.Array | None = None,
        return_embedding: bool = False,
    ) -> EmbeddingOutput:
        cfg = self.config
        embed_out = self.embed_tokens(input_ids, return_embedding=return_embedding)
        if return_embedding:
            if not isinstance(embed_out, tuple):
                raise TypeError("Expected token embedding module to return hidden states and embedding table")
            hidden_states, embedding = embed_out
        else:
            if isinstance(embed_out, tuple):
                raise TypeError("Expected token embedding module to return hidden states only")
            hidden_states = embed_out
            embedding = None

        if pixels is not None:
            if d_image is None:
                raise ValueError("d_image must be provided when pixels are provided")
            if position_ids is None:
                raise ValueError("position_ids must be provided when pixels are provided")
            if cfg.vision_config is None:
                raise ValueError("This Qwen35Config does not include a vision_config")
            if cfg.image_token_id is None:
                raise ValueError("image_token_id is required for vision inputs")
            vision_embeds = self.visual(pixels, d_image)
            hidden_states = self._replace_image_token_embeddings(
                hidden_states,
                input_ids,
                vision_embeds,
                image_token_id=int(cfg.image_token_id),
            )

        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for layer_idx in range(cfg.num_hidden_layers):
            layer = getattr(self, f"layers_{layer_idx}")
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
            )

        hidden_states = self.norm(hidden_states)
        if return_embedding:
            if not isinstance(embedding, jax.Array):
                raise TypeError("Expected embedding table to be a JAX array")
            return hidden_states, embedding
        return hidden_states

    def init_cache(self, batch_size: int, max_cache_length: int) -> ModelCache:
        return tuple(
            getattr(self, f"layers_{layer_idx}").init_cache(batch_size, max_cache_length)
            for layer_idx in range(self.config.num_hidden_layers)
        )

    def prefill_cache(
        self,
        input_ids: jax.Array,
        max_cache_length: int,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
        pixels: jax.Array | None = None,
        d_image: jax.Array | None = None,
        return_embedding: bool = False,
    ) -> Qwen35ModelCacheOutput:
        cfg = self.config
        embed_out = self.embed_tokens(input_ids, return_embedding=return_embedding)
        if return_embedding:
            if not isinstance(embed_out, tuple):
                raise TypeError("Expected token embedding module to return hidden states and embedding table")
            hidden_states, embedding = embed_out
        else:
            if isinstance(embed_out, tuple):
                raise TypeError("Expected token embedding module to return hidden states only")
            hidden_states = embed_out
            embedding = None

        if pixels is not None:
            if d_image is None:
                raise ValueError("d_image must be provided when pixels are provided")
            if position_ids is None:
                raise ValueError("position_ids must be provided when pixels are provided")
            if cfg.vision_config is None:
                raise ValueError("This Qwen35Config does not include a vision_config")
            if cfg.image_token_id is None:
                raise ValueError("image_token_id is required for vision inputs")
            vision_embeds = self.visual(pixels, d_image)
            hidden_states = self._replace_image_token_embeddings(
                hidden_states,
                input_ids,
                vision_embeds,
                image_token_id=int(cfg.image_token_id),
            )

        cache = self.init_cache(input_ids.shape[0], max_cache_length)
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
        new_cache: list[LayerCache] = []
        for layer_idx in range(cfg.num_hidden_layers):
            layer = getattr(self, f"layers_{layer_idx}")
            hidden_states, layer_cache = layer.prefill_cache(
                hidden_states,
                position_embeddings=position_embeddings,
                cache=cache[layer_idx],
                attention_mask=attention_mask,
            )
            new_cache.append(layer_cache)

        hidden_states = self.norm(hidden_states)
        return {"hidden_states": hidden_states, "embedding": embedding, "cache": tuple(new_cache)}

    def decode_cache(
        self,
        input_ids: jax.Array,
        cache: ModelCache,
        cache_length: jax.Array,
        position_ids: jax.Array | None = None,
        return_embedding: bool = False,
    ) -> Qwen35ModelCacheOutput:
        if input_ids.shape[1] != 1:
            raise ValueError(f"decode_cache expects seq_len=1, got {input_ids.shape[1]}")
        cfg = self.config
        embed_out = self.embed_tokens(input_ids, return_embedding=return_embedding)
        if return_embedding:
            if not isinstance(embed_out, tuple):
                raise TypeError("Expected token embedding module to return hidden states and embedding table")
            hidden_states, embedding = embed_out
        else:
            if isinstance(embed_out, tuple):
                raise TypeError("Expected token embedding module to return hidden states only")
            hidden_states = embed_out
            embedding = None

        if position_ids is None:
            batch_size = input_ids.shape[0]
            position_ids = jnp.full((batch_size, 1), cache_length, dtype=jnp.int32)
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        new_cache: list[LayerCache] = []
        for layer_idx in range(cfg.num_hidden_layers):
            layer = getattr(self, f"layers_{layer_idx}")
            hidden_states, layer_cache = layer.decode_cache(
                hidden_states,
                position_embeddings=position_embeddings,
                cache=cache[layer_idx],
                cache_length=cache_length,
            )
            new_cache.append(layer_cache)

        hidden_states = self.norm(hidden_states)
        return {"hidden_states": hidden_states, "embedding": embedding, "cache": tuple(new_cache)}

    @staticmethod
    def _replace_image_token_embeddings(
        hidden_states: jax.Array,
        input_ids: jax.Array,
        vision_embeds: jax.Array,
        image_token_id: int,
    ) -> jax.Array:
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_mask = input_ids.reshape(-1) == image_token_id
        image_token_count = int(jax.device_get(jnp.sum(flat_mask)))
        vision_feature_count = int(vision_embeds.shape[0])
        if image_token_count != vision_feature_count:
            raise ValueError(
                "Image token/feature mismatch: "
                f"image_tokens={image_token_count} vision_features={vision_feature_count}"
            )
        indices = jnp.nonzero(flat_mask, size=vision_embeds.shape[0], fill_value=0)[0]
        flat_hidden = flat_hidden.at[indices].set(vision_embeds.astype(hidden_states.dtype))
        return flat_hidden.reshape(hidden_states.shape)


class Qwen35ForCausalLM(nnx.Module):
    def __init__(self, config: Qwen35Config, *, rngs: nnx.Rngs | None = None) -> None:
        rngs = _ensure_rngs(rngs)
        self.config = config
        self.model = Qwen35Model(config, rngs=rngs)
        if not config.tie_word_embeddings:
            self.lm_head = Qwen35Linear(
                config.hidden_size,
                config.vocab_size,
                dtype=config.dtype,
                param_dtype=config.param_dtype,
                rngs=rngs,
            )

    def __call__(
        self,
        input_ids: jax.Array,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
        pixels: jax.Array | None = None,
        d_image: jax.Array | None = None,
        deterministic: bool = True,
    ) -> dict[str, jax.Array]:
        del deterministic
        cfg = self.config
        if cfg.tie_word_embeddings:
            model_out = self.model(
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                pixels=pixels,
                d_image=d_image,
                return_embedding=True,
            )
            if not isinstance(model_out, tuple):
                raise TypeError("Expected model to return hidden states and embedding table")
            hidden_states, embedding = model_out
            logits = jnp.einsum("btd,vd->btv", hidden_states, embedding.astype(cfg.dtype))
        else:
            model_out = self.model(
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                pixels=pixels,
                d_image=d_image,
            )
            if isinstance(model_out, tuple):
                raise TypeError("Expected model to return hidden states only")
            hidden_states = model_out
            logits = self.lm_head(hidden_states)
        return {"logits": logits}

    def prefill_cache(
        self,
        input_ids: jax.Array,
        max_cache_length: int,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
        pixels: jax.Array | None = None,
        d_image: jax.Array | None = None,
    ) -> Qwen35CausalLMCacheOutput:
        cfg = self.config
        model_out = self.model.prefill_cache(
            input_ids,
            max_cache_length=max_cache_length,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixels=pixels,
            d_image=d_image,
            return_embedding=cfg.tie_word_embeddings,
        )
        hidden_states = model_out["hidden_states"]
        if not isinstance(hidden_states, jax.Array):
            raise TypeError("Expected hidden_states to be a JAX array")
        if cfg.tie_word_embeddings:
            embedding = model_out["embedding"]
            if not isinstance(embedding, jax.Array):
                raise TypeError("Expected embedding table to be a JAX array")
            logits = jnp.einsum("btd,vd->btv", hidden_states, embedding.astype(cfg.dtype))
        else:
            logits = self.lm_head(hidden_states)
        return {"logits": logits, "cache": model_out["cache"]}

    def decode_cache(
        self,
        input_ids: jax.Array,
        cache: ModelCache,
        cache_length: jax.Array,
        position_ids: jax.Array | None = None,
    ) -> Qwen35CausalLMCacheOutput:
        cfg = self.config
        model_out = self.model.decode_cache(
            input_ids,
            cache=cache,
            cache_length=cache_length,
            position_ids=position_ids,
            return_embedding=cfg.tie_word_embeddings,
        )
        hidden_states = model_out["hidden_states"]
        if not isinstance(hidden_states, jax.Array):
            raise TypeError("Expected hidden_states to be a JAX array")
        if cfg.tie_word_embeddings:
            embedding = model_out["embedding"]
            if not isinstance(embedding, jax.Array):
                raise TypeError("Expected embedding table to be a JAX array")
            logits = jnp.einsum("btd,vd->btv", hidden_states, embedding.astype(cfg.dtype))
        else:
            logits = self.lm_head(hidden_states)
        return {"logits": logits, "cache": model_out["cache"]}
