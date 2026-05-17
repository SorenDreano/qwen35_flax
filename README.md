# Qwen 3.5 Flax Experiment

This directory is an experimental JAX/Flax NNX reimplementation of parts of Qwen3.5. It was built to learn JAX and Flax, and to understand the Qwen3.5 architecture more deeply.

It is not production ready. It is not a supported inference engine. Expect rough edges, missing optimizations, hardware-specific issues, and correctness gaps outside the tested paths.

## What This Is

The implementation targets non-MoE Qwen3.5 inference and can load official Hugging Face checkpoints from local cache or via `snapshot_download`. The model dimensions and layer count come from `config.json`; they are not hard-coded to the 4B checkpoint.

Implemented:

- Qwen3.5 non-MoE language stack in Flax NNX
- Qwen3.5 vision encoder in Flax NNX
- Hugging Face config parsing
- Hugging Face safetensors weight loading
- text and image prompt preprocessing for the CLI
- greedy generation
- optional model thinking prompt mode
- optional JIT decode
- text-only cached decode for JIT
- comparison scripts against PyTorch/Hugging Face paths
- focused unit tests for model shape, weight mapping, vision handling, and cache equivalence

Not implemented:

- training
- optimizer/checkpoint saving for training
- MoE support
- MTP head execution
- production batching
- sampling controls beyond greedy decode
- robust serving APIs
- production-quality CUDA/ROCm packaging

## Why This Exists

The goal was educational:

- learn how Flax NNX model graphs and parameters work
- map Hugging Face/PyTorch tensor names into an NNX state tree
- understand Qwen3.5's hybrid architecture
- understand Qwen3.5 multimodal position handling
- experiment with JAX JIT and decode caches

This code favors readability and experimentation over a polished inference runtime.

## Architecture Notes

The tested non-MoE Qwen3.5 checkpoints use a hybrid decoder:

- most layers are `linear_attention`
- every fourth layer is `full_attention`
- token embeddings are tied with the LM head
- RoPE is partial, with multimodal MRoPE sections
- the checkpoint includes a vision encoder and ignored MTP weights

`config.py` reads the Hugging Face `text_config` and `vision_config` values directly, including `hidden_size`, `intermediate_size`, head counts, linear-attention dimensions, vision dimensions, and `num_hidden_layers`. If `layer_types` is absent but `full_attention_interval` is present, it derives the hybrid layer layout from that interval.

Full-attention layers use:

- Q projection plus output gate
- K/V projections
- per-head RMSNorm on Q/K
- post-RoPE K/V cache for cached decode

Linear-attention layers use Gated DeltaNet:

- `in_proj_qkv`
- depthwise causal convolution
- normalized Q/K
- recurrent gated delta-rule state
- gated RMSNorm output

The linear-attention cache is not a KV cache. It stores:

- the convolution tail for the causal conv
- the recurrent delta-rule state

## JIT And Cache Work

The first JIT experiment compiled a fixed padded decode buffer. That worked for short prompts but could segfault on ROCm at larger shapes.

The current text-only `--jit` path does this instead:

1. Run a prefill pass over the prompt.
2. Build per-layer caches.
3. Compile a one-token decode step.
4. Feed the latest generated token plus caches into the jitted step.
5. Update caches each token.

This is the right shape for making JIT useful. It avoids repeatedly recomputing the full prefix for text-only generation.

Image prompts currently fall back to the uncached path in the CLI. Vision encoding is done during prefill conceptually, so extending cached decode to image prompts should be possible, but it needs careful position handling after image tokens.

## Running

From this directory:

```bash
python run.py
```

Useful options:

```bash
python run.py --prompt "Hello" --max-new-tokens 32
python run.py --model Qwen/Qwen3.5-0.8B --prompt "Hello" --max-new-tokens 32
python run.py --prompt "Hello" --max-new-tokens 32 --temperature 0.7
python run.py --prompt "Hello" --max-new-tokens 32 --jit
python run.py --prompt "Describe this @../test/data/test-img-1.jpg"
python run.py --think
```

Interactive commands:

```text
/help
/think
/think on
/think off
/temperature 0.7
/exit
```

Images can be referenced as:

```text
@relative/path/to/image.jpg
```

## Environment Notes

This was developed in a local `uv` environment. Dependencies are inherited from the parent project and include JAX, Flax, tokenizers, Hugging Face Hub, safetensors, Pillow, and NumPy.

The local machine used ROCm experiments. If you use CUDA, you need a CUDA-capable JAX install in your own environment. A ROCm venv will not automatically become CUDA-enabled on an NVIDIA machine.

Check devices with:

```bash
python -c "import jax; print(jax.devices())"
```

## Validation

Run unit tests:

```bash
JAX_PLATFORMS=cpu python -m pytest test_qwen35_flax.py -q
```

Comparison scripts:

```bash
python compare_jax_transformers.py --weights-path /path/to/snapshot
python compare_jax_torch.py --weights-path /path/to/snapshot
```

The tests cover small synthetic configs, non-4B config parsing, cache equivalence, weight mapping, vision RoPE layout, multimodal position-id construction, and image-token/vision-feature mismatch errors.

## Known Limitations

- This is experimental research code.
- Text-only cached JIT exists, but multimodal cached decode is not wired into the CLI.
- Greedy generation only.
- No production batching or server API.
- Hardware behavior depends heavily on the installed JAX backend.
- The code has been exercised most around `Qwen/Qwen3.5-4B`, with config/weight-loading coverage for smaller non-MoE layouts such as `Qwen/Qwen3.5-0.8B`.
- Some official checkpoint tensors, such as MTP weights, are intentionally ignored.

## File Layout

```text
run.py                         interactive CLI
test_qwen35_flax.py            focused tests
model/
  config.py                    HF config parsing
  modeling_qwen35_flax.py      language model, vision encoder, and decode caches
  weight_loader.py             safetensors mapping/loading
  generation.py                simple generation helpers
  utils.py                     dtype helpers
```
