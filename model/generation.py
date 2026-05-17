from __future__ import annotations

from collections.abc import Iterable

import jax
import jax.numpy as jnp

from .modeling_qwen35_flax import Qwen35ForCausalLM


def prefill(
    model: Qwen35ForCausalLM,
    input_ids: jax.Array,
    attention_mask: jax.Array | None = None,
    position_ids: jax.Array | None = None,
) -> dict[str, jax.Array]:
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        deterministic=True,
    )
    if not isinstance(outputs, dict):
        raise TypeError("Expected Flax NNX model call to return a dict")
    logits = outputs.get("logits")
    if not isinstance(logits, jax.Array):
        raise TypeError("Expected Flax NNX model output to contain a JAX logits array")
    return {"logits": logits}


def decode_one_token(
    model: Qwen35ForCausalLM,
    input_ids: jax.Array,
    attention_mask: jax.Array | None = None,
    position_ids: jax.Array | None = None,
) -> jax.Array:
    outputs = prefill(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    return jnp.argmax(outputs["logits"][:, -1, :], axis=-1)


def generate_greedy(
    model: Qwen35ForCausalLM,
    input_ids: jax.Array,
    attention_mask: jax.Array | None = None,
    max_new_tokens: int = 1,
    eos_token_ids: int | Iterable[int] | None = None,
) -> jax.Array:
    """Greedy decoding by recomputing the full prefix each step.

    The PyTorch reference in this repository also recomputes the full prefix.
    A true KV/recurrent-state cache is a follow-up optimization for the NNX
    implementation.
    """

    generated = jnp.asarray(input_ids, dtype=jnp.int32)
    if attention_mask is None:
        mask = jnp.ones_like(generated, dtype=jnp.int32)
    else:
        mask = jnp.asarray(attention_mask, dtype=jnp.int32)

    if eos_token_ids is None:
        eos_set: set[int] = set()
    elif isinstance(eos_token_ids, int):
        eos_set = {eos_token_ids}
    else:
        eos_set = {int(token_id) for token_id in eos_token_ids}

    for _ in range(max_new_tokens):
        next_token = decode_one_token(model, generated, attention_mask=mask)
        next_token = next_token[:, None].astype(generated.dtype)
        generated = jnp.concatenate([generated, next_token], axis=1)
        mask = jnp.concatenate([mask, jnp.ones_like(next_token, dtype=mask.dtype)], axis=1)
        if eos_set and int(next_token[0, 0]) in eos_set:
            break
    return generated
