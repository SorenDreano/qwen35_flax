from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
import re
import sys
import traceback
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from huggingface_hub import snapshot_download
from PIL import Image
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import Qwen35Config, Qwen35ForCausalLM
from model.weight_loader import load_hf_weights


ASCII_LOGO = r"""
> qwen 3.5 flax
"""

SYSTEM_PROMPT = (
    "The assistant answers user's question concisely and accurately, ideally in a paragraph or two "
    "if not a few sentences. Since the assistant is interacting with the user in a CLI, it will only "
    "respond in plain text, avoiding emoji or markdown unless specifically requested."
)

USER_MESSAGE_TEMPLATE = "<|im_start|>user\n{content}<|im_end|>\n"
ASSISTANT_MESSAGE_TEMPLATE = "<|im_start|>assistant\n{content}<|im_end|>\n"
SYSTEM_MESSAGE_TEMPLATE = "<|im_start|>system\n{content}<|im_end|>\n"
THINKING_GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n"
NO_THINKING_GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

IMAGE_PATTERN = re.compile(r"@([^\s]+\.(?:jpg|jpeg|png|gif|webp))", re.IGNORECASE)
IMAGE_PAD_TOKEN = "<|image_pad|>"
IMAGE_TEMPLATE = "<|vision_start|>{content}<|vision_end|>"
IMAGE_MEAN = np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32)
IMAGE_STD = np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32)


def render_generation_prompt(enable_thinking: bool) -> str:
    return THINKING_GENERATION_PROMPT if enable_thinking else NO_THINKING_GENERATION_PROMPT


class ChatProcessor:
    def __init__(self, tokenizer: Tokenizer, min_pixels: int = 65536, max_pixels: int = 16777216):
        self.tokenizer = tokenizer
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

    @classmethod
    def from_snapshot(cls, snapshot_path: Path) -> "ChatProcessor":
        tokenizer_path = snapshot_path / "tokenizer.json"
        if tokenizer_path.exists():
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
        else:
            tokenizer = Tokenizer.from_pretrained(str(snapshot_path))

        min_pixels = 65536
        max_pixels = 16777216
        preprocessor_path = snapshot_path / "preprocessor_config.json"
        if preprocessor_path.exists():
            with preprocessor_path.open("r", encoding="utf-8") as f:
                preprocessor = json.load(f)
            size = preprocessor.get("size", {})
            min_pixels = int(size.get("shortest_edge", min_pixels))
            max_pixels = int(size.get("longest_edge", max_pixels))
        return cls(tokenizer, min_pixels=min_pixels, max_pixels=max_pixels)

    def encode_messages(
        self,
        messages: list[dict],
        config: Qwen35Config,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> dict:
        pixels_list: list[np.ndarray] = []
        d_image_list: list[list[int]] = []
        rendered = ""
        for message in messages:
            role = message["role"]
            content = "".join(
                self._render_content(item, pixels_list, d_image_list, config)
                for item in message.get("content", [])
            )
            if role == "system":
                rendered += SYSTEM_MESSAGE_TEMPLATE.format(content=content)
            elif role == "user":
                rendered += USER_MESSAGE_TEMPLATE.format(content=content)
            elif role == "assistant":
                rendered += ASSISTANT_MESSAGE_TEMPLATE.format(content=content)
            else:
                raise ValueError(f"Unsupported role for Flax text chat: {role!r}")
        if add_generation_prompt:
            rendered += render_generation_prompt(enable_thinking)
        input_ids = np.asarray([self.tokenizer.encode(rendered).ids], dtype=np.int32)
        pixels = np.concatenate(pixels_list, axis=0).astype(np.float32) if pixels_list else None
        d_image = np.asarray(d_image_list, dtype=np.int32) if d_image_list else None
        position_ids = make_position_ids(
            input_ids,
            d_image=d_image,
            image_token_id=int(config.image_token_id) if config.image_token_id is not None else None,
            spatial_merge_size=(
                config.vision_config.spatial_merge_size if config.vision_config is not None else 2
            ),
        )
        self._validate_vision_token_count(input_ids, d_image, config)
        return {
            "input_ids": input_ids,
            "pixels": pixels,
            "d_image": d_image,
            "position_ids": position_ids,
        }

    def _render_content(
        self,
        content: dict,
        pixels_list: list[np.ndarray],
        d_image_list: list[list[int]],
        config: Qwen35Config,
    ) -> str:
        if content["type"] == "text":
            return content["text"]
        if content["type"] == "image":
            if config.vision_config is None:
                raise ValueError("This model config does not include a vision_config")
            image = self._load_image(content)
            patches, grid_t, grid_h, grid_w = self._process_image(image, config)
            pixels_list.append(patches)
            d_image_list.append([grid_t, grid_h, grid_w])
            pad_count = (grid_t * grid_h * grid_w) // (config.vision_config.spatial_merge_size**2)
            return IMAGE_TEMPLATE.format(content=IMAGE_PAD_TOKEN * pad_count)
        raise ValueError(f"Unsupported content type: {content['type']!r}")

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids)

    @staticmethod
    def _load_image(content: dict) -> Image.Image:
        if "image" in content:
            value = content["image"]
            if isinstance(value, Image.Image):
                image = value
            else:
                image = Image.open(value)
        elif "url" in content:
            request = Request(content["url"], headers={"User-Agent": "qwen35-flax/1.0"})
            with urlopen(request, timeout=30) as response:
                image = Image.open(BytesIO(response.read()))
        else:
            raise ValueError(f"Image content must include 'image' or 'url': {content}")
        return image.convert("RGB")

    def _process_image(self, image: Image.Image, config: Qwen35Config) -> tuple[np.ndarray, int, int, int]:
        vision = config.vision_config
        if vision is None:
            raise ValueError("vision_config is required to process images")
        image_np = np.asarray(image, dtype=np.float32)
        height, width = image_np.shape[:2]
        resized_height, resized_width = self._resize_image(height, width, config=config, num_frames=1)
        image_resized = image.resize((resized_width, resized_height), resample=Image.Resampling.BICUBIC)
        image_np = np.asarray(image_resized, dtype=np.float32) / 255.0
        image_np = (image_np - IMAGE_MEAN) / IMAGE_STD
        image_np = np.transpose(image_np, (2, 0, 1))[np.newaxis, ...]

        if image_np.shape[0] == 1:
            image_np = np.tile(image_np, (vision.temporal_patch_size, 1, 1, 1))

        batch_size, channels, _, _ = image_np.shape
        grid_t = batch_size // vision.temporal_patch_size
        grid_h = resized_height // vision.patch_size
        grid_w = resized_width // vision.patch_size

        patches = image_np.reshape(
            grid_t,
            vision.temporal_patch_size,
            channels,
            grid_h // vision.spatial_merge_size,
            vision.spatial_merge_size,
            vision.patch_size,
            grid_w // vision.spatial_merge_size,
            vision.spatial_merge_size,
            vision.patch_size,
        )
        patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flat = patches.reshape(
            grid_t * grid_h * grid_w,
            channels * vision.temporal_patch_size * vision.patch_size * vision.patch_size,
        )
        return flat.astype(np.float32), grid_t, grid_h, grid_w

    def _resize_image(self, height: int, width: int, config: Qwen35Config, num_frames: int = 1) -> tuple[int, int]:
        vision = config.vision_config
        if vision is None:
            raise ValueError("vision_config is required to resize images")
        factor = vision.patch_size * vision.spatial_merge_size
        if height < factor or width < factor:
            raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
        if max(height, width) / min(height, width) > 200:
            raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")

        h_bar = round(height / factor) * factor
        w_bar = round(width / factor) * factor
        t_bar = int(np.ceil(num_frames / vision.temporal_patch_size) * vision.temporal_patch_size)

        if t_bar * h_bar * w_bar > self.max_pixels:
            beta = np.sqrt((num_frames * height * width) / self.max_pixels)
            h_bar = max(factor, int(np.floor(height / beta / factor) * factor))
            w_bar = max(factor, int(np.floor(width / beta / factor) * factor))
        elif h_bar * w_bar < self.min_pixels:
            beta = np.sqrt(self.min_pixels / (height * width))
            h_bar = int(np.ceil(height * beta / factor) * factor)
            w_bar = int(np.ceil(width * beta / factor) * factor)
        return h_bar, w_bar

    @staticmethod
    def _validate_vision_token_count(input_ids: np.ndarray, d_image: np.ndarray | None, config: Qwen35Config) -> None:
        if d_image is None:
            return
        if config.image_token_id is None or config.vision_config is None:
            raise ValueError("image_token_id and vision_config are required for image inputs")
        mask_count = int((input_ids == int(config.image_token_id)).sum())
        expected = int(
            sum(
                int(t * h * w) // (config.vision_config.spatial_merge_size**2)
                for t, h, w in d_image
            )
        )
        if mask_count != expected:
            raise ValueError(
                "Vision token/feature mismatch: "
                f"image_tokens={mask_count} vision_features={expected} image_token_id={config.image_token_id}"
            )


def parse_user_input(text: str) -> list[dict]:
    matches = list(IMAGE_PATTERN.finditer(text))
    if not matches:
        return [{"role": "user", "content": [{"type": "text", "text": text}]}]

    content = []
    last_end = 0
    for match in matches:
        if match.start() > last_end:
            text_part = text[last_end : match.start()].strip()
            if text_part:
                content.append({"type": "text", "text": text_part})
        image_path = match.group(1)
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        content.append({"type": "image", "image": image_path})
        last_end = match.end()
    if last_end < len(text):
        text_part = text[last_end:].strip()
        if text_part:
            content.append({"type": "text", "text": text_part})
    return [{"role": "user", "content": content}]


def make_position_ids(
    input_ids: np.ndarray,
    d_image: np.ndarray | None,
    image_token_id: int | None,
    spatial_merge_size: int = 2,
) -> np.ndarray:
    batch_size, seq_len = input_ids.shape
    if d_image is None:
        base = np.arange(seq_len, dtype=np.int32)[None, :]
        base = np.broadcast_to(base, (batch_size, seq_len))
        return np.broadcast_to(base[None, :, :], (3, batch_size, seq_len)).copy()
    if image_token_id is None:
        raise ValueError("image_token_id is required when d_image is provided")

    position_ids = np.zeros((3, batch_size, seq_len), dtype=np.int32)
    image_idx = 0
    for batch_idx in range(batch_size):
        text_idx = 0
        seq_idx = 0
        while seq_idx < seq_len:
            token_id = int(input_ids[batch_idx, seq_idx])
            if token_id == image_token_id:
                t_img, h_img, w_img = d_image[image_idx]
                h_img = int(h_img // spatial_merge_size)
                w_img = int(w_img // spatial_merge_size)
                image_token_count = h_img * w_img
                video_token_count = int(t_img) * image_token_count
                for offset in range(video_token_count):
                    target_idx = seq_idx + offset
                    remaining = offset % image_token_count
                    h_pos = remaining // w_img
                    w_pos = remaining % w_img
                    position_ids[:, batch_idx, target_idx] = text_idx
                    position_ids[1, batch_idx, target_idx] = text_idx + h_pos
                    position_ids[2, batch_idx, target_idx] = text_idx + w_pos
                text_idx += max(h_img, w_img)
                image_idx += 1
                seq_idx += video_token_count
            else:
                position_ids[:, batch_idx, seq_idx] = text_idx
                text_idx += 1
                seq_idx += 1
    return position_ids


def resolve_stop_tokens(tokenizer: Tokenizer, config: Qwen35Config) -> list[int]:
    stop_tokens = []
    for name in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
        token_id = tokenizer.token_to_id(name)
        if token_id is not None:
            stop_tokens.append(token_id)
    if config.eos_token_id is not None and config.eos_token_id not in stop_tokens:
        stop_tokens.append(int(config.eos_token_id))
    return stop_tokens


def make_rng_key(seed: int | None) -> jax.Array:
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    return jax.random.PRNGKey(seed & 0xFFFFFFFF)


def format_temperature(temperature: float) -> str:
    return "greedy (0)" if temperature <= 0 else f"{temperature:g}"


@dataclass
class SamplingState:
    temperature: float = 0.0
    seed: int | None = None
    key: jax.Array | None = None

    def __post_init__(self) -> None:
        self.set_temperature(self.temperature)

    def set_temperature(self, temperature: float) -> None:
        if temperature < 0:
            raise ValueError("temperature must be greater than or equal to 0")
        self.temperature = float(temperature)
        if self.temperature > 0 and self.key is None:
            self.key = make_rng_key(self.seed)

    def next_token(self, logits: jax.Array) -> jax.Array:
        if self.temperature <= 0:
            return jnp.argmax(logits, axis=-1).astype(jnp.int32)
        if self.key is None:
            self.key = make_rng_key(self.seed)
        self.key, sample_key = jax.random.split(self.key)
        logits = logits.astype(jnp.float32) / jnp.asarray(self.temperature, dtype=jnp.float32)
        return jax.random.categorical(sample_key, logits, axis=-1).astype(jnp.int32)


def resolve_snapshot(model_id: str, weights_path: str | None, cache_dir: str | None, allow_download: bool) -> Path:
    if weights_path:
        path = Path(weights_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Weights path does not exist: {path}")
        return path
    return Path(
        snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            local_files_only=not allow_download,
        )
    )


def build_next_logits_fn(use_jit: bool):
    def next_logits(model: Qwen35ForCausalLM, token_buffer, attention_mask, position_buffer, pixels, d_image, cur_len):
        outputs = model(
            input_ids=token_buffer,
            attention_mask=attention_mask,
            position_ids=position_buffer,
            pixels=pixels,
            d_image=d_image,
            deterministic=True,
        )
        return outputs["logits"][0, cur_len - 1, :]

    return nnx.jit(next_logits) if use_jit else next_logits


def build_cached_next_logits_fn(use_jit: bool):
    def next_logits(model: Qwen35ForCausalLM, token_ids, cache, cache_length):
        outputs = model.decode_cache(
            input_ids=token_ids,
            cache=cache,
            cache_length=cache_length,
        )
        logits = outputs["logits"][:, -1, :]
        return logits, outputs["cache"]

    return nnx.jit(next_logits) if use_jit else next_logits


def generate_token_stream(
    model: Qwen35ForCausalLM,
    prompt_ids: list[int],
    *,
    pixels: jax.Array | None = None,
    d_image: jax.Array | None = None,
    position_ids: jax.Array | None = None,
    max_new_tokens: int,
    stop_tokens: set[int],
    use_jit: bool,
    sampler: SamplingState | None = None,
):
    if pixels is not None:
        use_jit = False
    if not prompt_ids:
        raise ValueError("Prompt produced no token ids")
    if sampler is None:
        sampler = SamplingState()

    if use_jit and pixels is None and position_ids is None:
        input_ids = jnp.asarray([prompt_ids], dtype=jnp.int32)
        outputs = model.prefill_cache(
            input_ids=input_ids,
            max_cache_length=len(prompt_ids) + max_new_tokens,
        )
        logits = outputs["logits"]
        cache = outputs["cache"]
        next_token = sampler.next_token(logits[:, -1, :])
        cache_length = jnp.asarray(len(prompt_ids), dtype=jnp.int32)
        next_logits_fn = build_cached_next_logits_fn(use_jit=True)

        for _ in range(max_new_tokens):
            token_id = int(jax.device_get(next_token[0]))
            yield token_id
            if token_id in stop_tokens:
                break
            token_input = next_token[:, None]
            logits, cache = next_logits_fn(model, token_input, cache, cache_length)
            next_token = sampler.next_token(logits)
            cache_length = cache_length + jnp.asarray(1, dtype=jnp.int32)
        return

    total_len = len(prompt_ids) + max_new_tokens
    token_buffer = jnp.zeros((1, total_len), dtype=jnp.int32)
    attention_mask = jnp.zeros((1, total_len), dtype=jnp.int32)
    prompt_array = jnp.asarray(prompt_ids, dtype=jnp.int32)
    token_buffer = token_buffer.at[0, : len(prompt_ids)].set(prompt_array)
    attention_mask = attention_mask.at[0, : len(prompt_ids)].set(1)

    position_buffer = None
    next_position = None
    if position_ids is not None:
        position_buffer = jnp.zeros((3, 1, total_len), dtype=jnp.int32)
        position_buffer = position_buffer.at[:, :, : len(prompt_ids)].set(position_ids)
        next_position = int(np.asarray(position_ids)[:, 0, : len(prompt_ids)].max()) + 1

    next_logits_fn = build_next_logits_fn(use_jit=use_jit)
    cur_len = len(prompt_ids)
    for _ in range(max_new_tokens):
        logits = next_logits_fn(
            model,
            token_buffer,
            attention_mask,
            position_buffer,
            pixels,
            d_image,
            jnp.asarray(cur_len),
        )
        next_token = sampler.next_token(logits)
        token_id = int(jax.device_get(next_token))
        token_buffer = token_buffer.at[0, cur_len].set(token_id)
        attention_mask = attention_mask.at[0, cur_len].set(1)
        if position_buffer is not None and next_position is not None:
            position_buffer = position_buffer.at[:, 0, cur_len].set(next_position)
            next_position += 1
        cur_len += 1
        yield token_id
        if token_id in stop_tokens:
            break


def generate_text(
    messages: list[dict],
    model: Qwen35ForCausalLM,
    processor: ChatProcessor,
    config: Qwen35Config,
    max_new_tokens: int,
    use_jit: bool,
    sampler: SamplingState | None = None,
    enable_thinking: bool = False,
):
    batch = processor.encode_messages(
        messages,
        config=config,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    prompt_ids = batch["input_ids"][0].tolist()
    pixels = jnp.asarray(batch["pixels"], dtype=jnp.float32) if batch["pixels"] is not None else None
    d_image = jnp.asarray(batch["d_image"], dtype=jnp.int32) if batch["d_image"] is not None else None
    position_ids = jnp.asarray(batch["position_ids"], dtype=jnp.int32) if d_image is not None else None
    stop_tokens = set(resolve_stop_tokens(processor.tokenizer, config))
    generated: list[int] = []
    previous_text = ""
    for token_id in generate_token_stream(
        model,
        prompt_ids,
        pixels=pixels,
        d_image=d_image,
        position_ids=position_ids,
        max_new_tokens=max_new_tokens,
        stop_tokens=stop_tokens,
        use_jit=use_jit,
        sampler=sampler,
    ):
        generated.append(token_id)
        current_text = processor.decode(generated)
        new_text = current_text[len(previous_text) :]
        previous_text = current_text
        if new_text:
            yield new_text


def run_input_ids_once(args, model: Qwen35ForCausalLM, config: Qwen35Config, sampler: SamplingState) -> None:
    prompt_ids = [int(part.strip()) for part in args.input_ids.split(",") if part.strip()]
    stop_tokens = set([int(config.eos_token_id)] if config.eos_token_id is not None else [])
    generated = list(prompt_ids)
    for token_id in generate_token_stream(
        model,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        stop_tokens=stop_tokens,
        use_jit=args.jit,
        sampler=sampler,
    ):
        generated.append(token_id)
    print("generated_ids:", generated)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive text+image chat for the Flax Qwen3.5 stack.")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", help="Hugging Face repo id for a non-MoE Qwen3.5 checkpoint.")
    parser.add_argument("--weights-path", help="Local snapshot path. Overrides --model download resolution.")
    parser.add_argument("--cache-dir", help="Optional Hugging Face cache dir.")
    parser.add_argument("--download", action="store_true", help="Allow snapshot_download to fetch missing files.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. Use 0 for deterministic greedy decoding.",
    )
    parser.add_argument("--seed", type=int, help="Optional random seed for temperature sampling.")
    parser.add_argument("--prompt", help="Run one prompt and exit instead of starting the REPL.")
    parser.add_argument("--input-ids", help="Comma-separated token ids for a tokenizer-free smoke test.")
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable model thinking mode for generated responses.",
    )
    parser.add_argument("--no-strict", action="store_true", help="Allow missing/unexpected language tensors.")
    parser.add_argument(
        "--jit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable experimental JIT compilation of the fixed-length decode step.",
    )
    args = parser.parse_args()
    if args.temperature < 0:
        parser.error("--temperature must be greater than or equal to 0")
    return args


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    print(ASCII_LOGO)
    print("Loading snapshot...")
    snapshot_path = resolve_snapshot(args.model, args.weights_path, args.cache_dir, args.download)
    print(f"snapshot: {snapshot_path}")

    print("Loading Flax config and weights...")
    config = Qwen35Config.from_hf_config(snapshot_path)
    model = Qwen35ForCausalLM(config)
    params, report = load_hf_weights(snapshot_path, config=config, strict=not args.no_strict, return_report=True)
    nnx.update(model, params)
    print(report.summary(max_items=6))
    sampler = SamplingState(temperature=args.temperature, seed=args.seed)

    if args.input_ids:
        run_input_ids_once(args, model, config, sampler)
        return

    processor = ChatProcessor.from_snapshot(snapshot_path)
    messages = [{"role": "system", "content": [{"type": "text", "text": args.system_prompt}]}]
    thinking_enabled = bool(args.think)
    print(f"Thinking mode: {'on' if thinking_enabled else 'off'}")
    print(f"Temperature: {format_temperature(sampler.temperature)}")
    print(f"JIT decode: {'on' if args.jit else 'off'}")

    def handle_prompt(prompt: str) -> None:
        messages.extend(parse_user_input(prompt))
        response_parts: list[str] = []
        print("QWEN: ", end="", flush=True)
        for text in generate_text(
            messages,
            model,
            processor,
            config,
            max_new_tokens=args.max_new_tokens,
            use_jit=args.jit,
            sampler=sampler,
            enable_thinking=thinking_enabled,
        ):
            print(text, end="", flush=True)
            response_parts.append(text)
        print()
        messages.append({"role": "assistant", "content": [{"type": "text", "text": "".join(response_parts)}]})

    if args.prompt:
        handle_prompt(args.prompt)
        return

    print(
        "Flax chat. Commands: /help, /exit, /think [on|off], /temperature <value>. "
        "Use @relative/path/to/image.jpg for images."
    )
    while True:
        user_input = input("\nUSER: ").strip()
        command = user_input.split(maxsplit=1)[0] if user_input else ""
        if user_input == "/exit":
            print("Goodbye!")
            return
        if command == "/help":
            print(
                "Use plain text prompts or include images as @relative/path/to/image.jpg. "
                "Toggle thinking with /think [on|off]. "
                "Set sampling with /temperature <value>; 0 means greedy."
            )
            continue
        if command in {"/temperature", "/temp"}:
            parts = user_input.split()
            if len(parts) == 1:
                print(f"Temperature: {format_temperature(sampler.temperature)}")
                continue
            if len(parts) != 2:
                print("Usage: /temperature <value>")
                continue
            try:
                sampler.set_temperature(float(parts[1]))
            except ValueError as exc:
                print(f"Invalid temperature: {exc}")
                continue
            print(f"Temperature: {format_temperature(sampler.temperature)}")
            continue
        if command == "/think":
            parts = user_input.split()
            if len(parts) == 1:
                thinking_enabled = not thinking_enabled
            elif len(parts) == 2 and parts[1].lower() in {"on", "true", "1", "yes", "enable", "enabled"}:
                thinking_enabled = True
            elif len(parts) == 2 and parts[1].lower() in {"off", "false", "0", "no", "disable", "disabled"}:
                thinking_enabled = False
            else:
                print("Usage: /think [on|off]")
                continue
            print(f"Thinking mode: {'on' if thinking_enabled else 'off'}")
            continue
        if not user_input:
            continue
        try:
            handle_prompt(user_input)
        except Exception as exc:
            print(f"Error generating response: {exc}")
            print(traceback.format_exc())
            if messages and messages[-1]["role"] == "user":
                messages.pop()


if __name__ == "__main__":
    main()
