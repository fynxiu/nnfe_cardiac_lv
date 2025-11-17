#!/usr/bin/env python3
"""
Representation shift diagnostics for checkpoints or feature dumps.

The script compares two sources (feature bundles or training checkpoints) and
reports:
  * Function-space shift via logit MSE.
  * Output kernel delta (Gram/Frobenius norm).
  * Linear CKA.
  * Residual CKA (after removing the top variance components).

When a `.pkl` checkpoint is provided, the script first runs a lightweight
forward pass on the requested pressures, captures intermediate activations, and
materializes them as an `.npz` bundle before computing the metrics.

Usage:
    python tools/compare_representations.py ckpt_a.pkl ckpt_b.pkl \
        --keys logits hidden3 \
        --mesh-path data/1x16x10/p2_1x16x10.feb \
        --pressures 0.5,1.0,2.0 \
        --var-keep 0.9 \
        --max-samples 4096


 python tools/compare_representations.py runs/_BEST_/2224.pkl runs/_BEST_/2080.pkl \
    --keys logits hidden1 hidden2 hidden3 hidden4 hidden5 hidden6 hidden7 hidden8 \
    --function-keys logits hidden1 hidden2 hidden3 hidden4 hidden5 hidden6 hidden7 hidden8 \
    --mesh-path-a data/2x36x16/p2_2x36x16.feb --mesh-path-b data/1x16x10/p2_1x16x10.feb \
    --pressures 0.5,1.0,2.0 \
    --nn-architecture global \
    --nn-input-mode pressure_only \
    --feature-cache-dir temp/analysis/representation_features \
    --var-keep 0.9 \
    --max-samples 4096
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ArrayBundle = Dict[str, np.ndarray]

_PREDICT_MODULES: Dict[str, Any] | None = None
_MESH_CACHE: Dict[Tuple[str, float, float], Tuple[np.ndarray, np.ndarray]] = {}


def load_numpy_bundle(path: Path) -> ArrayBundle:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return {k: np.asarray(data[k]) for k in data.files}
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        return {"array": np.asarray(arr)}
    raise ValueError(f"Unsupported feature file type: {path}")


def interpret_pickle(path: Path) -> Tuple[str, Mapping[str, Any] | ArrayBundle]:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    with path.open("rb") as f:
        payload = pickle.load(f)
    if isinstance(payload, Mapping) and "params" in payload:
        return "checkpoint", payload
    if isinstance(payload, Mapping):
        bundle = {str(k): np.asarray(v) for k, v in payload.items()}
        return "features", bundle
    raise TypeError(f"Unsupported pickle payload type: {type(payload)}")


def flatten_samples(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None]
    batch = arr.shape[0]
    return arr.reshape(batch, -1)


def maybe_subsample(a: np.ndarray, b: np.ndarray, max_samples: int | None) -> tuple[np.ndarray, np.ndarray]:
    if max_samples is None or max_samples <= 0:
        return a, b
    if a.shape[0] <= max_samples:
        return a, b
    idx = np.linspace(0, a.shape[0] - 1, num=max_samples, dtype=np.int64)
    return a[idx], b[idx]


def logit_mse(z1: np.ndarray, z2: np.ndarray) -> float:
    diff = z1 - z2
    return float(np.mean(diff ** 2))


def output_kernel_delta(z1: np.ndarray, z2: np.ndarray, center: bool = True) -> float:
    a = z1 - z1.mean(axis=0, keepdims=True) if center else z1
    b = z2 - z2.mean(axis=0, keepdims=True) if center else z2
    g1 = a @ a.T
    g2 = b @ b.T
    num = np.linalg.norm(g1 - g2, ord="fro")
    den = np.linalg.norm(g1, ord="fro") + 1e-12
    return float(num / den)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - x.mean(axis=0, keepdims=True)
    y_centered = y - y.mean(axis=0, keepdims=True)
    xty = x_centered.T @ y_centered
    num = np.linalg.norm(xty, ord="fro") ** 2
    denom = (
        np.linalg.norm(x_centered.T @ x_centered, ord="fro")
        * np.linalg.norm(y_centered.T @ y_centered, ord="fro")
        + 1e-12
    )
    return float(num / denom)


def project_residual_pca(h: np.ndarray, var_keep: float) -> np.ndarray:
    h_centered = h - h.mean(axis=0, keepdims=True)
    if np.allclose(h_centered, 0.0):
        return h_centered
    u, s, vt = np.linalg.svd(h_centered, full_matrices=False)
    energy = s ** 2
    cumulative = np.cumsum(energy) / max(np.sum(energy), 1e-12)
    rank = int(np.searchsorted(cumulative, var_keep) + 1)
    rank = min(rank, vt.shape[0])
    top = vt[:rank, :]
    proj = h_centered @ top.T @ top
    return h_centered - proj


def residual_cka(h1: np.ndarray, h2: np.ndarray, var_keep: float) -> float:
    r1 = project_residual_pca(h1, var_keep)
    r2 = project_residual_pca(h2, var_keep)
    return linear_cka(r1, r2)


@dataclass
class FunctionSpaceStats:
    mse: float
    rmse: float
    rel_rmse: float
    max_abs: float


def compute_function_space_stats(a: np.ndarray, b: np.ndarray) -> FunctionSpaceStats:
    diff = a - b
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    ref_rms = float(np.sqrt(np.mean(b ** 2)) + 1e-12)
    rel_rmse = float(rmse / ref_rms)
    max_abs = float(np.max(np.abs(diff)))
    return FunctionSpaceStats(mse=mse, rmse=rmse, rel_rmse=rel_rmse, max_abs=max_abs)


@dataclass
class LayerMetrics:
    key: str
    samples: int
    width: int
    logit_mse: float | None
    kernel_delta: float | None
    cka: float | None
    residual_cka: float | None


def compute_layer_metrics(key: str, mat_a: np.ndarray, mat_b: np.ndarray, var_keep: float) -> LayerMetrics:
    if mat_a.shape != mat_b.shape:
        return LayerMetrics(key, 0, 0, None, None, None, None)
    logit = logit_mse(mat_a, mat_b)
    kernel = output_kernel_delta(mat_a, mat_b, center=True)
    cka_score = linear_cka(mat_a, mat_b)
    residual_score = residual_cka(mat_a, mat_b, var_keep)
    return LayerMetrics(
        key=key,
        samples=mat_a.shape[0],
        width=mat_a.shape[1],
        logit_mse=logit,
        kernel_delta=kernel,
        cka=cka_score,
        residual_cka=residual_score,
    )


def determine_keys(bundle_a: ArrayBundle, bundle_b: ArrayBundle, requested: Sequence[str] | None = None) -> Iterable[str]:
    keys = sorted(set(bundle_a) & set(bundle_b))
    if requested:
        requested_norm = [k.strip() for k in requested if k.strip()]
        filtered = [k for k in requested_norm if k in keys]
        if filtered:
            return filtered
    return keys


def normalize_requested_keys(keys: Sequence[str] | None) -> list[str]:
    if not keys:
        return ["logits"]
    cleaned = [k.strip() for k in keys if k.strip()]
    return cleaned or ["logits"]


def normalize_function_keys(keys: Sequence[str] | None, fallback: Sequence[str]) -> list[str]:
    if not keys:
        return list(fallback)
    cleaned = [k.strip() for k in keys if k.strip()]
    return cleaned or list(fallback)


def require_predict_modules() -> Dict[str, Any]:
    global _PREDICT_MODULES
    if _PREDICT_MODULES is not None:
        return _PREDICT_MODULES
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    try:
        import jax  # type: ignore
        import jax.numpy as jnp  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
        repo_root = Path(__file__).resolve().parents[1]
        local_site = repo_root / ".local_jax"
        if local_site.exists():
            sys.path.insert(0, str(local_site))
            import jax  # type: ignore
            import jax.numpy as jnp  # type: ignore
        else:
            raise RuntimeError("JAX is required to read checkpoints, but it is not installed.") from exc

    from nnfe.predict import (  # type: ignore
        DEFAULT_PRESSURES,
        PredictorConfig,
        create_model,
        create_pressure_transform_for_value,
        ensure_param_collection,
        infer_model_metadata,
        load_checkpoint,
        parse_pressure_list,
    )
    from nnfe.train import setup_static_data  # type: ignore

    _PREDICT_MODULES = {
        "jax": jax,
        "jnp": jnp,
        "DEFAULT_PRESSURES": DEFAULT_PRESSURES,
        "PredictorConfig": PredictorConfig,
        "create_model": create_model,
        "create_pressure_transform_for_value": create_pressure_transform_for_value,
        "ensure_param_collection": ensure_param_collection,
        "infer_model_metadata": infer_model_metadata,
        "load_checkpoint": load_checkpoint,
        "parse_pressure_list": parse_pressure_list,
        "setup_static_data": setup_static_data,
    }
    return _PREDICT_MODULES


def get_pressures(raw: str | None, modules: Dict[str, Any]) -> list[float]:
    if raw:
        return modules["parse_pressure_list"](raw)
    return list(modules["DEFAULT_PRESSURES"])


def get_mesh_arrays(mesh_path: str, config: Any, modules: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    key = (os.path.abspath(mesh_path), float(getattr(config, "e_scale", 1.0)), float(getattr(config, "g_scale", 1.0)))
    if key not in _MESH_CACHE:
        _, X_ref, X_ref_norm, _, _ = modules["setup_static_data"](mesh_path, config)
        _MESH_CACHE[key] = (np.asarray(X_ref), np.asarray(X_ref_norm))
    return _MESH_CACHE[key]


def build_inputs(
    config: Any,
    pressures: Sequence[float],
    modules: Dict[str, Any],
    X_ref_norm: np.ndarray,
) -> Tuple[np.ndarray, Sequence[float]]:
    jnp = modules["jnp"]
    transformed: list[float] = []
    inputs_np: list[np.ndarray] = []
    node_count = X_ref_norm.shape[0]

    for p in pressures:
        transform = modules["create_pressure_transform_for_value"](config, p)
        p_t = float(transform.transform(p))
        transformed.append(p_t)
        if config.nn_architecture == "per_node":
            if config.nn_input_mode == "pressure_only":
                node_inputs = np.full((node_count, 1), p_t, dtype=np.float64)
            elif config.nn_input_mode == "coord_and_pressure":
                p_col = np.full((node_count, 1), p_t, dtype=np.float64)
                node_inputs = np.concatenate([np.asarray(X_ref_norm, dtype=np.float64), p_col], axis=1)
            else:
                raise ValueError(f"Unsupported nn_input_mode: {config.nn_input_mode}")
            inputs_np.append(node_inputs)
        else:
            if config.nn_input_mode != "pressure_only":
                raise ValueError("Global architecture currently supports pressure_only input mode.")

    if config.nn_architecture == "per_node":
        batched = np.vstack(inputs_np)
    else:
        batched = np.asarray(transformed, dtype=np.float64).reshape(-1, 1)

    return jnp.asarray(batched, dtype=jnp.float64), transformed


def capture_layers(
    requested_keys: Sequence[str],
    final_output: Any,
    intermediates: Dict[str, Any],
) -> ArrayBundle:
    layer_dict = intermediates.get("intermediates", {})
    bundle: ArrayBundle = {}
    logits = np.asarray(final_output)
    bundle["logits"] = logits

    def fetch_layer(name: str) -> np.ndarray:
        if name not in layer_dict:
            raise ValueError(f"Layer '{name}' not found in captured intermediates ({list(layer_dict)}).")
        call_values = layer_dict[name].get("__call__")
        if not call_values:
            raise ValueError(f"No __call__ recordings for layer '{name}'.")
        return np.asarray(call_values[0])

    hidden_pattern = re.compile(r"hidden(\d+)", re.IGNORECASE)
    for key in requested_keys:
        if key == "logits":
            bundle["logits"] = logits
            continue
        match = hidden_pattern.fullmatch(key)
        if match:
            idx = int(match.group(1)) - 1
            arr = fetch_layer(f"dense_{idx}")
            bundle[key] = arr
            continue
        if key.startswith("dense_"):
            bundle[key] = fetch_layer(key)
            continue
        if key == "final_dense":
            bundle[key] = fetch_layer("final_dense")
            continue
        if key not in bundle:
            raise ValueError(f"Unsupported key '{key}'. Valid patterns: logits, hiddenN, dense_N.")
    return bundle


def checkpoint_to_bundle(
    path: Path,
    requested_keys: Sequence[str],
    args: argparse.Namespace,
    mesh_path: str,
    preload: Mapping[str, Any] | None = None,
) -> ArrayBundle:
    modules = require_predict_modules()
    pressures = get_pressures(args.pressures, modules)

    config = modules["PredictorConfig"](
        checkpoint=str(path),
        pressure_mode=args.pressure_mode,
        layers=args.layers,
        width=args.width,
        activation=args.activation,
        compare_true=False,
        nn_input_mode=args.nn_input_mode,
        nn_architecture=args.nn_architecture,
        residual_normalize=False,
        feb_mesh_path=mesh_path,
        output_dir=args.feature_cache_dir or "temp",
        pressures=tuple(pressures),
    )

    if preload is not None:
        params = preload["params"]
    else:
        params, _ = modules["load_checkpoint"](config.checkpoint)

    inferred_layers, inferred_width = modules["infer_model_metadata"](params)
    if config.layers is None:
        config.layers = inferred_layers
    if config.width is None:
        config.width = inferred_width

    X_ref, X_ref_norm = get_mesh_arrays(mesh_path, config, modules)
    node_count = X_ref.shape[0]

    model = modules["create_model"](config, node_count)
    model_params = modules["ensure_param_collection"](params)

    inputs, _ = build_inputs(config, pressures, modules, X_ref_norm)
    jax = modules["jax"]
    preds, intermediates = model.apply(
        model_params,
        inputs,
        capture_intermediates=True,
        mutable=["intermediates"],
    )
    jax.block_until_ready(preds)

    bundle = capture_layers(requested_keys, preds, intermediates)

    if args.feature_cache_dir:
        cache_dir = Path(args.feature_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{path.stem}_features.npz"
        np.savez(cache_path, **bundle)
        print(f"💾 Saved feature bundle for {path.name} to {cache_path}")

    return bundle


def select_mesh_path(args: argparse.Namespace, source_label: str) -> str:
    if source_label == "A" and args.mesh_path_a:
        return args.mesh_path_a
    if source_label == "B" and args.mesh_path_b:
        return args.mesh_path_b
    return args.mesh_path


def prepare_bundle(path: Path, requested_keys: Sequence[str], args: argparse.Namespace, source_label: str) -> ArrayBundle:
    suffix = path.suffix.lower()
    if suffix in {".npz", ".npy"}:
        return load_numpy_bundle(path)
    if suffix in {".pkl", ".pickle"}:
        kind, payload = interpret_pickle(path)
        if kind == "features":
            return payload  # type: ignore[return-value]
        mesh_path = select_mesh_path(args, source_label)
        return checkpoint_to_bundle(path, requested_keys, args, mesh_path=mesh_path, preload=payload)  # type: ignore[arg-type]
    raise ValueError(f"Unsupported file type: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare representation bundles or checkpoints.")
    parser.add_argument("bundle_a", type=Path, help="Feature npz/npy/pkl or checkpoint pkl for model A.")
    parser.add_argument("bundle_b", type=Path, help="Feature npz/npy/pkl or checkpoint pkl for model B.")
    parser.add_argument(
        "--keys",
        nargs="+",
        default=None,
        help="Layer keys to compare (default: logits). Accepts logits, hiddenN, dense_N.",
    )
    parser.add_argument(
        "--var-keep",
        type=float,
        default=0.9,
        help="Variance fraction removed before residual CKA (0-1, default 0.9).",
    )
    parser.add_argument(
        "--function-keys",
        nargs="+",
        default=None,
        help="Layers to use for function-space distances (default: logits or first key).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap on samples (evenly spaced subset).",
    )
    parser.add_argument(
        "--mesh-path",
        default="data/1x16x10/p2_1x16x10.feb",
        help="FEB mesh used when inputs are checkpoints.",
    )
    parser.add_argument(
        "--mesh-path-a",
        type=str,
        default=None,
        help="Override mesh path for the first checkpoint (default: use --mesh-path).",
    )
    parser.add_argument(
        "--mesh-path-b",
        type=str,
        default=None,
        help="Override mesh path for the second checkpoint (default: use --mesh-path).",
    )
    parser.add_argument(
        "--pressures",
        type=str,
        default=None,
        help="Comma-separated pressures for checkpoint feature extraction (default: predictor defaults).",
    )
    parser.add_argument(
        "--pressure-mode",
        default="raw",
        choices=["raw", "log_normalized"],
        help="Pressure transform for checkpoint feature extraction.",
    )
    parser.add_argument(
        "--nn-architecture",
        default="global",
        choices=["global", "per_node"],
        help="Architecture assumption when reading checkpoints.",
    )
    parser.add_argument(
        "--nn-input-mode",
        default="pressure_only",
        choices=["pressure_only", "coord_and_pressure"],
        help="Input encoding for checkpoint feature extraction.",
    )
    parser.add_argument(
        "--activation",
        default="elu",
        help="Activation function override when reading checkpoints.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        help="Optional override for hidden layer count (otherwise inferred from checkpoint).",
    )
    parser.add_argument(
        "--width",
        type=int,
        help="Optional override for hidden width (otherwise inferred from checkpoint).",
    )
    parser.add_argument(
        "--feature-cache-dir",
        type=str,
        default=None,
        help="Optional directory to dump generated feature bundles (.npz).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 < args.var_keep < 1.0):
        raise ValueError("--var-keep must be between 0 and 1 (exclusive).")

    requested_keys = normalize_requested_keys(args.keys)
    function_keys = normalize_function_keys(args.function_keys, [requested_keys[0]])
    function_key_set = set(function_keys)

    bundle_a = prepare_bundle(args.bundle_a, requested_keys, args, source_label="A")
    bundle_b = prepare_bundle(args.bundle_b, requested_keys, args, source_label="B")

    keys = list(determine_keys(bundle_a, bundle_b, requested_keys))
    if not keys:
        print("No overlapping feature keys between the two sources.")
        return

    results: list[LayerMetrics] = []
    function_stats_map: Dict[str, FunctionSpaceStats] = {}
    warned_mismatches: set[str] = set()
    for key in keys:
        mat_a = flatten_samples(bundle_a[key])
        mat_b = flatten_samples(bundle_b[key])
        shapes_match = mat_a.shape == mat_b.shape
        if key in function_key_set and shapes_match:
            function_stats_map[key] = compute_function_space_stats(mat_a, mat_b)
        elif key in function_key_set and not shapes_match:
            print(
                f"⚠️  Skipping function-space stats for '{key}' (shape mismatch {mat_a.shape} vs {mat_b.shape})."
            )
        if not shapes_match:
            if key not in warned_mismatches:
                print(f"⚠️  Shape mismatch for layer '{key}': {mat_a.shape} vs {mat_b.shape}; metrics skipped.")
                warned_mismatches.add(key)
            metrics = LayerMetrics(key, 0, 0, None, None, None, None)
            results.append(metrics)
            continue

        mat_a, mat_b = maybe_subsample(mat_a, mat_b, args.max_samples if args.max_samples > 0 else None)
        metrics = compute_layer_metrics(key, mat_a, mat_b, var_keep=args.var_keep)
        results.append(metrics)

    header = (
        f"{'layer':30} {'N':>8} {'D':>8} {'logit_mse':>14} "
        f"{'kernel_delta':>14} {'cka':>10} {'residual_cka':>14}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        def fmt(val: float | None, width: int = 14) -> str:
            return f"{val:{width}.5e}" if isinstance(val, float) else f"{'n/a':>{width}}"

        print(
            f"{r.key:30} {r.samples:8d} {r.width:8d} "
            f"{fmt(r.logit_mse)} {fmt(r.kernel_delta)} {fmt(r.cka, 10)} {fmt(r.residual_cka)}"
        )

    if function_stats_map:
        print("\nFunction-space distances:")
        for key in function_keys:
            stats = function_stats_map.get(key)
            if stats is None:
                continue
            print(f"  [{key}]")
            print(f"     MSE         : {stats.mse:.6e}")
            print(f"     RMSE        : {stats.rmse:.6e}")
            print(f"     Relative RMS: {stats.rel_rmse:.6e}")
            print(f"     Max |Δ|     : {stats.max_abs:.6e}")

    ck = np.array([r.cka for r in results if r.cka is not None], dtype=float)
    rk = np.array([r.residual_cka for r in results if r.residual_cka is not None], dtype=float)
    if ck.size:
        print(f"\nMean CKA          : {np.mean(ck):.4f}")
    if rk.size:
        print(f"Mean residual CKA : {np.mean(rk):.4f}")


if __name__ == "__main__":
    main()
