from __future__ import annotations

from collections.abc import Mapping

import jax.numpy as jnp
from jax.typing import DTypeLike


DTYPE_ALIASES: dict[str, DTypeLike] = {
    "float32": jnp.float32,
    "fp32": jnp.float32,
    "bfloat16": jnp.bfloat16,
    "bf16": jnp.bfloat16,
    "float16": jnp.float16,
    "fp16": jnp.float16,
}


def dtype_from_string(value: object | None, default: DTypeLike = jnp.bfloat16) -> DTypeLike:
    if value is None:
        return default
    if not isinstance(value, str):
        try:
            return jnp.dtype(value)
        except TypeError as exc:
            raise ValueError(f"Unsupported dtype object {value!r}") from exc
    try:
        return DTYPE_ALIASES[value.lower()]
    except KeyError as exc:
        supported = ", ".join(sorted(DTYPE_ALIASES))
        raise ValueError(f"Unsupported dtype {value!r}; expected one of: {supported}") from exc


def unflatten_dict(flat: Mapping[tuple[str, ...], object]) -> dict[str, object]:
    root: dict[str, object] = {}
    for path, value in flat.items():
        _insert_path(root, path, value)
    return root


def _insert_path(root: dict[str, object], path: tuple[str, ...], value: object) -> None:
    if not path:
        raise ValueError("Cannot unflatten an empty parameter path")
    if len(path) == 1:
        root[path[0]] = value
        return

    child_obj = root.get(path[0])
    if child_obj is None:
        child: dict[str, object] = {}
        root[path[0]] = child
    elif isinstance(child_obj, dict):
        child = {str(key): item for key, item in child_obj.items()}
        root[path[0]] = child
    else:
        raise ValueError(f"Cannot create nested parameter path through non-dict key {path[0]!r}")
    _insert_path(child, path[1:], value)


def format_path(path: tuple[str, ...]) -> str:
    return ".".join(path)
