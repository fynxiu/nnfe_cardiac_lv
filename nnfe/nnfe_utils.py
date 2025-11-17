"""Utility functions for NNFE v5 training."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import jax.numpy as jnp
import numpy as np
from flax.training import checkpoints

from nnfe.sampler import SamplerState


@dataclass
class NormalizationStats:
    center: jnp.ndarray
    scale: float


def normalize_coordinates(coords: jnp.ndarray) -> Tuple[jnp.ndarray, NormalizationStats]:
    center = jnp.mean(coords, axis=0)
    extent = jnp.max(jnp.abs(coords - center))
    scale = jnp.maximum(extent, 1e-6)
    normalized = (coords - center) / scale
    return normalized, NormalizationStats(center=center, scale=float(scale))


def compute_element_centers(
    coords: jnp.ndarray,
    elems_by_type: Mapping[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, Dict[str, slice]]:
    centers = []
    slices: Dict[str, slice] = {}
    start = 0
    for elem_type, conn in elems_by_type.items():
        if conn.size == 0:
            slices[elem_type] = slice(start, start)
            continue
        c = jnp.mean(coords[conn], axis=1)
        count = c.shape[0]
        centers.append(c)
        slices[elem_type] = slice(start, start + count)
        start += count
    if centers:
        stacked = jnp.concatenate(centers, axis=0)
    else:
        stacked = jnp.zeros((0, 3), dtype=coords.dtype)
    return stacked, slices


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_checkpoint(
    ckpt_dir: Path,
    step: int,
    state: Any,
    sampler_state: SamplerState,
    config: Any,
    last_pressures: np.ndarray | None,
) -> None:
    # Ensure ckpt_dir is a Path object and is absolute
    ckpt_dir = Path(ckpt_dir).resolve()
    ensure_dir(ckpt_dir)
    payload = {
        "state": state,
        "sampler_state": sampler_state.to_dict(),
        "config": asdict(config) if hasattr(config, "__dataclass_fields__") else config,
        "pressures": np.asarray(last_pressures) if last_pressures is not None else None,
    }
    # Pass as string to flax checkpoints (Orbax requires absolute path)
    checkpoints.save_checkpoint(str(ckpt_dir), payload, step=step, overwrite=True)


def load_checkpoint(ckpt_dir: Path, default_state: Any):
    # Ensure ckpt_dir is absolute path
    ckpt_dir = Path(ckpt_dir).resolve()
    payload = checkpoints.restore_checkpoint(str(ckpt_dir), target=None)
    if not payload:
        return default_state, None, None, None
    state = payload.get("state", default_state)
    sampler_dict = payload.get("sampler_state")
    sampler_state = SamplerState.from_dict(sampler_dict) if sampler_dict else None
    pressures = payload.get("pressures")
    config = payload.get("config")
    return state, sampler_state, pressures, config


class StepTimer:
    def __init__(self):
        self._last = time.time()

    def reset(self) -> None:
        self._last = time.time()

    def tick(self) -> float:
        now = time.time()
        dt = now - self._last
        self._last = now
        return dt


__all__ = [
    "NormalizationStats",
    "normalize_coordinates",
    "compute_element_centers",
    "ensure_dir",
    "save_checkpoint",
    "load_checkpoint",
    "StepTimer",
]
