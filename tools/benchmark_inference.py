#!/usr/bin/env python3
"""
Benchmark NNFE inference wall time for a set of pressures.

This script mirrors the nnfe/predict.py pipeline (same mesh/static-data setup
and model forward pass) but wraps the prediction in warmup + repeated timing
runs to measure per-pressure throughput. Results are printed to stdout and,
optionally, appended to a CSV file.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, List

import numpy as np

# Detect CUDA (same behavior as nnfe/predict.py) so benchmarking matches training
try:
    result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
    cuda_available = result.returncode == 0
except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
    cuda_available = False

if not cuda_available:
    os.environ["JAX_PLATFORMS"] = "cpu"
    print("🖥️  No CUDA detected, benchmarking on CPU")
else:
    print("🚀 CUDA detected, benchmarking on GPU")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

# Repository root for local imports
sys.path.append(str(Path(__file__).resolve().parents[1]))

from nnfe.predict import (  # noqa: E402
    DEFAULT_PRESSURES,
    PredictorConfig,
    create_model,
    create_pressure_transform_for_value,
    infer_model_metadata,
    load_checkpoint,
    parse_pressure_list,
    predict_displacement,
    setup_static_data,
)


def run_warmup(
    model,
    params,
    pressure: float,
    transformer,
    X_ref,
    X_ref_norm,
    config: PredictorConfig,
    warmup: int,
) -> None:
    """Execute warmup passes to ensure caches/JIT are primed."""
    if warmup <= 0:
        return
    for _ in range(warmup):
        U_pred = predict_displacement(
            model=model,
            params=params,
            pressure=pressure,
            X_ref=X_ref,
            X_ref_norm=X_ref_norm,
            pressure_transform=transformer,
            config=config,
        )
        _ = np.asarray(U_pred)


def time_inference(
    model,
    params,
    pressure: float,
    transformer,
    X_ref,
    X_ref_norm,
    config: PredictorConfig,
    repeats: int,
) -> List[float]:
    """Return wall-clock durations (seconds) for repeated inference runs."""
    timings: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        U_pred = predict_displacement(
            model=model,
            params=params,
            pressure=pressure,
            X_ref=X_ref,
            X_ref_norm=X_ref_norm,
            pressure_transform=transformer,
            config=config,
        )
        _ = np.asarray(U_pred)  # materialize result to sync device work
        t1 = time.perf_counter()
        timings.append(t1 - t0)
    return timings


def append_csv(path: Path, rows: Iterable[List], header: List[str]) -> None:
    """Append benchmark rows to CSV, writing header if file is new."""
    write_header = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        if write_header:
            f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(map(str, row)) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark NNFE inference wall time.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained weights (pkl)")
    parser.add_argument("--feb-mesh-path", required=True, help="FEB mesh path used for static data")
    parser.add_argument("--pressures", help="Comma-separated pressure list (defaults to nnfe.predict)")
    parser.add_argument("--pressure-mode", default="raw", choices=["raw", "log_normalized"], help="Pressure transform mode")
    parser.add_argument("--nn-input-mode", default="pressure_only", choices=["pressure_only", "coord_and_pressure"], help="Network input mode")
    parser.add_argument("--nn-architecture", default="global", choices=["global", "per_node"], help="Network architecture")
    parser.add_argument("--layers", type=int, help="Override layer count (auto inferred if omitted)")
    parser.add_argument("--width", type=int, help="Override hidden width (auto inferred if omitted)")
    parser.add_argument("--activation", default="elu", help="Activation function")
    parser.add_argument("--warmup", type=int, default=1, help="Number of warmup runs per pressure")
    parser.add_argument("--repeat", type=int, default=10, help="Number of timed runs per pressure")
    parser.add_argument("--output", help="Optional CSV file to append benchmark rows")
    args = parser.parse_args()

    pressures = (
        parse_pressure_list(args.pressures)
        if args.pressures
        else list(DEFAULT_PRESSURES)
    )

    config = PredictorConfig(
        checkpoint=args.checkpoint,
        feb_mesh_path=args.feb_mesh_path,
        pressure_mode=args.pressure_mode,
        layers=args.layers,
        width=args.width,
        activation=args.activation,
        compare_true=False,
        nn_input_mode=args.nn_input_mode,
        nn_architecture=args.nn_architecture,
        residual_normalize=True,
        output_dir="",
        pressures=tuple(pressures),
    )

    params, _ = load_checkpoint(config.checkpoint)
    inferred_layers, inferred_width = infer_model_metadata(params)
    if config.layers is None:
        config.layers = inferred_layers
    if config.width is None:
        config.width = inferred_width

    static_data, X_ref, X_ref_norm, _, _ = setup_static_data(
        config.feb_mesh_path,
        config,
    )
    node_count = X_ref.shape[0]
    model = create_model(config, node_count)

    print(f"Benchmarking {len(pressures)} pressure values "
          f"(warmup={args.warmup}, repeats={args.repeat})")

    csv_rows: List[List] = []
    csv_header = ["mesh", "weights", "pressure", "repeat", "warmup", "mean_s", "std_s", "min_s", "max_s"]

    for pressure in pressures:
        transformer = create_pressure_transform_for_value(config, pressure)
        run_warmup(
            model=model,
            params=params,
            pressure=pressure,
            transformer=transformer,
            X_ref=X_ref,
            X_ref_norm=X_ref_norm,
            config=config,
            warmup=args.warmup,
        )

        timings = time_inference(
            model=model,
            params=params,
            pressure=pressure,
            transformer=transformer,
            X_ref=X_ref,
            X_ref_norm=X_ref_norm,
            config=config,
            repeats=args.repeat,
        )

        timings_arr = np.asarray(timings, dtype=np.float64)
        mean_s = float(np.mean(timings_arr))
        std_s = float(np.std(timings_arr, ddof=1)) if args.repeat > 1 else 0.0
        min_s = float(np.min(timings_arr))
        max_s = float(np.max(timings_arr))

        print(
            f"Pressure {pressure:g}: mean {mean_s:.4f} s "
            f"(std {std_s:.4f}), min {min_s:.4f}, max {max_s:.4f}"
        )

        if args.output:
            csv_rows.append(
                [
                    config.feb_mesh_path,
                    config.checkpoint,
                    pressure,
                    args.repeat,
                    args.warmup,
                    mean_s,
                    std_s,
                    min_s,
                    max_s,
                ]
            )

    if args.output and csv_rows:
        append_csv(Path(args.output), csv_rows, csv_header)
        print(f"📄 Benchmark rows appended to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
