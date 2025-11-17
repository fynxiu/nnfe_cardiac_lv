#!/usr/bin/env python3
"""
Compare parameters between two NNFE checkpoints.

For each parameter tensor present in both checkpoints, the script reports:
  - L2 norm of each tensor
  - L2 distance between the tensors
  - Cosine similarity (directional alignment)

Usage:
    python tools/compare_checkpoints.py \
        runs/20251024_094950/checkpoint_step_10000000.pkl \
        runs/20251026_220856/checkpoint_step_500000.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np


os.environ.setdefault("JAX_PLATFORMS", "cpu")

try:
    import jax  # type: ignore  # noqa: E402
    import jax.numpy as jnp  # noqa: E402
except ModuleNotFoundError:
    REPO_ROOT = Path(__file__).resolve().parents[1]
    LOCAL_SITE = REPO_ROOT / ".local_jax"
    if LOCAL_SITE.exists():
        sys.path.insert(0, str(LOCAL_SITE))
        import jax  # type: ignore  # noqa: E402
        import jax.numpy as jnp  # noqa: E402
    else:
        raise


Key = Tuple[str, ...]


def load_params(path: Path) -> Dict[Key, jnp.ndarray]:
    with path.open("rb") as f:
        checkpoint = pickle.load(f)
    params = checkpoint["params"]
    flat: Dict[Key, jnp.ndarray] = {}
    leaves_with_paths, _ = jax.tree_util.tree_flatten_with_path(params)
    for path_entries, leaf in leaves_with_paths:
        key_parts: list[str] = []
        for entry in path_entries:
            if isinstance(entry, jax.tree_util.DictKey):
                key_parts.append(str(entry.key).lower())
            elif isinstance(entry, jax.tree_util.SequenceKey):
                key_parts.append(str(entry.idx).lower())
            elif isinstance(entry, jax.tree_util.GetAttrKey):
                key_parts.append(str(entry.attrname).lower())
            else:
                key_parts.append(str(entry).lower())
        flat[tuple(key_parts)] = leaf
    return flat


@dataclass
class Metrics:
    key: Key
    shape_a: Tuple[int, ...]
    shape_b: Tuple[int, ...]
    norm_a: float
    norm_b: float
    l2_distance: float
    cosine_similarity: float
    shape_mismatch: bool = False


def compute_metrics(
    params_a: Dict[Key, jnp.ndarray],
    params_b: Dict[Key, jnp.ndarray],
) -> Iterable[Metrics]:
    shared_keys = sorted(set(params_a) & set(params_b))
    for key in shared_keys:
        arr_a = np.asarray(params_a[key])
        arr_b = np.asarray(params_b[key])
        flat_a = arr_a.ravel()
        flat_b = arr_b.ravel()
        norm_a = float(np.linalg.norm(flat_a))
        norm_b = float(np.linalg.norm(flat_b))
        min_len = min(flat_a.size, flat_b.size)
        if min_len > 0:
            overlap_diff = flat_a[:min_len] - flat_b[:min_len]
            diff_sq = float(np.dot(overlap_diff, overlap_diff))
            dot = float(np.dot(flat_a[:min_len], flat_b[:min_len]))
        else:
            diff_sq = 0.0
            dot = 0.0
        if flat_a.size > min_len:
            tail = flat_a[min_len:]
            diff_sq += float(np.dot(tail, tail))
        if flat_b.size > min_len:
            tail = flat_b[min_len:]
            diff_sq += float(np.dot(tail, tail))
        l2_distance = diff_sq ** 0.5
        denom = norm_a * norm_b
        cosine = dot / denom if denom > 0 else float("nan")
        shape_mismatch = arr_a.shape != arr_b.shape
        yield Metrics(
            key,
            arr_a.shape,
            arr_b.shape,
            norm_a,
            norm_b,
            l2_distance,
            float(cosine),
            shape_mismatch,
        )


def format_key(key: Key) -> str:
    return "/".join(key) if key else "<root>"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare parameters between two checkpoints.")
    parser.add_argument("checkpoint_a", type=Path, help="Path to first checkpoint (.pkl)")
    parser.add_argument("checkpoint_b", type=Path, help="Path to second checkpoint (.pkl)")
    parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="Show top-N layers with largest L2 distance (default: 20, use 0 for all).",
    )
    args = parser.parse_args()

    params_a = load_params(args.checkpoint_a)
    params_b = load_params(args.checkpoint_b)

    metrics = list(compute_metrics(params_a, params_b))
    if not metrics:
        print("No shared parameter keys between checkpoints.")
        return

    metrics.sort(key=lambda m: m.l2_distance, reverse=True)
    rows = metrics if args.top <= 0 else metrics[: args.top]

    header = (
        f"{'parameter':50} {'||A||2':>12} {'||B||2':>12} {'||A-B||2':>12} {'cos_sim':>10} {'note':>8}"
    )
    print(header)
    print("-" * len(header))
    for m in rows:
        key_str = format_key(m.key)
        if len(key_str) > 50:
            key_str = f"...{key_str[-47:]}"
        note = "shape" if m.shape_mismatch else ""
        print(
            f"{key_str:50} "
            f"{m.norm_a:12.4e} "
            f"{m.norm_b:12.4e} "
            f"{m.l2_distance:12.4e} "
            f"{m.cosine_similarity:10.4f} "
            f"{note:>8}"
        )

    avg_cos = np.nanmean([m.cosine_similarity for m in metrics])
    mean_l2 = np.mean([m.l2_distance for m in metrics])
    print("\nSummary:")
    print(f"  Shared parameters: {len(metrics)}")
    print(f"  Mean L2 distance : {mean_l2:.4e}")
    print(f"  Mean cosine sim  : {avg_cos:.4f}")

    mismatches = [m for m in metrics if m.shape_mismatch]
    if mismatches:
        print("\nShape mismatches (compared via overlapping entries, unmatched values treated as zeros):")
        for m in mismatches:
            print(f"  - {format_key(m.key)} : {m.shape_a} vs {m.shape_b}")


if __name__ == "__main__":
    main()
