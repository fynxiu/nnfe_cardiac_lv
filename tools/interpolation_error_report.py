#!/usr/bin/env python3
"""
Interpolation error analysis between NNFE predictions and FEBio references.

Loads displacement files for a set of pressures, computes per-node residuals,
aggregates mean/max/RMS errors, and compares training pressures against
interpolation pressures. Outputs CSV summaries, optional plots, and a markdown
report so behaviour is transparent and reproducible.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def parse_pressure_value(label: str) -> float:
    """Convert folder name to float pressure if possible."""
    try:
        return float(label)
    except ValueError as exc:
        raise ValueError(f"Cannot parse pressure from folder name '{label}'") from exc


def parse_pressure_list(raw: str) -> List[float]:
    """Parse comma-separated pressures."""
    pressures: List[float] = []
    for chunk in raw.split(","):
        stripped = chunk.strip()
        if not stripped:
            continue
        value = float(stripped)
        if value <= 0:
            raise ValueError(f"Pressure must be positive, got {value}")
        pressures.append(value)
    if not pressures:
        raise ValueError("No valid pressure values provided")
    return pressures


def discover_pressures(base_dir: Path) -> Dict[float, Path]:
    """Map pressure value -> folder path, filtering non-numeric names."""
    mapping: Dict[float, Path] = {}
    for entry in sorted(base_dir.iterdir()):
        if not entry.is_dir():
            continue
        try:
            pressure = parse_pressure_value(entry.name)
        except ValueError:
            continue
        mapping[pressure] = entry
    return mapping


def expected_displacement_path(folder: Path) -> Path:
    """Return the displacement file expected under a folder."""
    filename = f"displacement_{folder.name}.txt"
    return folder / filename


@dataclass
class DisplacementField:
    nodes: np.ndarray  # shape (N,)
    values: np.ndarray  # shape (N, 3)


def load_displacement(path: Path) -> DisplacementField:
    """Load displacement file (with or without header)."""
    if not path.exists():
        raise FileNotFoundError(f"Missing displacement file: {path}")

    node_ids: List[int] = []
    values: List[Tuple[float, float, float]] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            tokens = stripped.split()
            if tokens[0].lower() == "node":
                # Header line
                continue
            if len(tokens) < 4:
                continue
            try:
                node = int(float(tokens[0]))
                ux = float(tokens[1])
                uy = float(tokens[2])
                uz = float(tokens[3])
            except ValueError:
                continue
            node_ids.append(node)
            values.append((ux, uy, uz))

    if not node_ids:
        raise ValueError(f"No displacement rows parsed from {path}")

    node_arr = np.asarray(node_ids, dtype=np.int64)
    val_arr = np.asarray(values, dtype=np.float64)

    if node_arr.min() == 1 and 0 not in node_arr:
        node_arr -= 1

    return DisplacementField(nodes=node_arr, values=val_arr)


def align_fields(pred: DisplacementField, ref: DisplacementField) -> Tuple[np.ndarray, np.ndarray]:
    """Align NNFE and FEBio displacement arrays by node id."""
    order_pred = np.argsort(pred.nodes)
    order_ref = np.argsort(ref.nodes)

    nodes_pred = pred.nodes[order_pred]
    nodes_ref = ref.nodes[order_ref]

    if nodes_pred.shape != nodes_ref.shape or not np.array_equal(nodes_pred, nodes_ref):
        raise ValueError("Node ids do not match between prediction and FEBio reference")

    aligned_pred = pred.values[order_pred]
    aligned_ref = ref.values[order_ref]
    return aligned_pred, aligned_ref


def compute_error_metrics(pred: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    """Return per-pressure metrics from aligned displacement fields."""
    residual = pred - ref
    abs_errors = np.linalg.norm(residual, axis=1)
    ref_norm = np.linalg.norm(ref, axis=1)
    rel_errors = abs_errors / np.maximum(ref_norm, 1e-12)

    metrics = {
        "mean_err": float(abs_errors.mean()),
        "max_err": float(abs_errors.max()),
        "rms_err": float(math.sqrt(float(np.mean(abs_errors ** 2)))),
        "mean_rel_err": float(rel_errors.mean()),
        "max_rel_err": float(rel_errors.max()),
    }
    return metrics


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence]):
    """Write rows to CSV with header."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def format_table(headers: Sequence[str], rows: Iterable[Sequence]) -> str:
    """Return a simple pipe table for markdown."""
    header_line = " | ".join(headers)
    separator = " | ".join(["---"] * len(headers))
    body_lines = [" | ".join(map(str, row)) for row in rows]
    return "\n".join([header_line, separator, *body_lines])


def summarize_category(rows: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate metrics within a category."""
    if not rows:
        return {
            "mean_mean_err": math.nan,
            "median_mean_err": math.nan,
            "max_mean_err": math.nan,
            "mean_max_err": math.nan,
            "median_max_err": math.nan,
            "max_max_err": math.nan,
        }

    mean_vals = [row["mean_err"] for row in rows]
    max_vals = [row["max_err"] for row in rows]

    return {
        "mean_mean_err": float(np.mean(mean_vals)),
        "median_mean_err": float(median(mean_vals)),
        "max_mean_err": float(np.max(mean_vals)),
        "mean_max_err": float(np.mean(max_vals)),
        "median_max_err": float(median(max_vals)),
        "max_max_err": float(np.max(max_vals)),
    }


def plot_metrics(per_pressure: List[Dict], output_dir: Path):
    """Create mean/max error plots if matplotlib is available."""
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"⚠️  matplotlib not available ({exc}); skipping plots")
        return

    pressures = [row["pressure"] for row in per_pressure]
    mean_errs = [row["mean_err"] for row in per_pressure]
    max_errs = [row["max_err"] for row in per_pressure]
    categories = ["training" if row["is_training"] else "interpolation" for row in per_pressure]
    colors = ["#1f77b4" if cat == "training" else "#ff7f0e" for cat in categories]

    def _scatter(values: Sequence[float], ylabel: str, filename: str):
        plt.figure(figsize=(8, 4))
        plt.scatter(pressures, values, c=colors, s=40)
        for p, v, cat in zip(pressures, values, categories):
            plt.text(p, v, cat[0].upper(), fontsize=8, ha="center", va="bottom")
        plt.xlabel("Pressure")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} vs Pressure")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        out_path = output_dir / filename
        plt.savefig(out_path, dpi=200)
        plt.close()

    _scatter(mean_errs, "Mean Absolute Error", "mean_error_vs_pressure.png")
    _scatter(max_errs, "Max Absolute Error", "max_error_vs_pressure.png")


def generate_report(per_pressure: List[Dict], summary: Dict[str, Dict[str, float]], output_dir: Path):
    """Write markdown report summarizing training vs interpolation behaviour."""
    per_pressure_table = format_table(
        ["Pressure", "Category", "Mean Err", "Max Err", "RMS Err", "Mean Rel Err", "Max Rel Err", "# Nodes"],
        [
            [
                row["pressure"],
                "training" if row["is_training"] else "interpolation",
                f"{row['mean_err']:.6e}",
                f"{row['max_err']:.6e}",
                f"{row['rms_err']:.6e}",
                f"{row['mean_rel_err']:.6e}",
                f"{row['max_rel_err']:.6e}",
                row["num_nodes"],
            ]
            for row in per_pressure
        ],
    )

    summary_table = format_table(
        [
            "Category",
            "Num Pressures",
            "Mean(mean_err)",
            "Median(mean_err)",
            "Max(mean_err)",
            "Mean(max_err)",
            "Median(max_err)",
            "Max(max_err)",
        ],
        [
            [
                category,
                summary[category]["count"],
                f"{summary[category]['stats']['mean_mean_err']:.6e}",
                f"{summary[category]['stats']['median_mean_err']:.6e}",
                f"{summary[category]['stats']['max_mean_err']:.6e}",
                f"{summary[category]['stats']['mean_max_err']:.6e}",
                f"{summary[category]['stats']['median_max_err']:.6e}",
                f"{summary[category]['stats']['max_max_err']:.6e}",
            ]
            for category in ("training", "interpolation")
        ],
    )

    md = [
        "# Interpolation Error Report",
        "",
        "## Per-pressure Metrics",
        "",
        per_pressure_table,
        "",
        "## Category Summary",
        "",
        summary_table,
    ]

    report_path = output_dir / "interpolation_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))


def main():
    parser = argparse.ArgumentParser(description="Compare NNFE predictions with FEBio references for interpolation error analysis.")
    parser.add_argument("--pred-dir", required=True, help="Path to NNFE prediction directory (e.g. temp/prediction/10_1x16x10)")
    parser.add_argument("--ref-dir", required=True, help="Path to FEBio reference directory (e.g. temp/febio/10_1x16x10)")
    parser.add_argument("--train-pressures", default="1,2,3,4,5,6,7,8", help="Comma-separated training pressures")
    parser.add_argument("--output-dir", default="temp/analysis/interpolation", help="Directory to store reports and plots")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plots")
    args = parser.parse_args()

    pred_base = Path(args.pred_dir).resolve()
    ref_base = Path(args.ref_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_pressures = parse_pressure_list(args.train_pressures)
    tolerance = 1e-9

    pred_pressures = discover_pressures(pred_base)
    ref_pressures = discover_pressures(ref_base)
    common_pressures = sorted(set(pred_pressures.keys()) & set(ref_pressures.keys()))

    if not common_pressures:
        raise SystemExit("No overlapping pressures between prediction and FEBio directories.")

    per_pressure_results: List[Dict] = []

    for pressure in common_pressures:
        pred_folder = pred_pressures[pressure]
        ref_folder = ref_pressures[pressure]
        pred_path = expected_displacement_path(pred_folder)
        ref_path = expected_displacement_path(ref_folder)

        try:
            pred_field = load_displacement(pred_path)
            ref_field = load_displacement(ref_path)
            aligned_pred, aligned_ref = align_fields(pred_field, ref_field)
        except Exception as exc:
            print(f"⚠️  Skipping pressure {pressure}: {exc}")
            continue

        metrics = compute_error_metrics(aligned_pred, aligned_ref)
        is_training = any(abs(pressure - tp) <= tolerance for tp in train_pressures)

        per_pressure_results.append(
            {
                "pressure": pressure,
                "is_training": is_training,
                "num_nodes": int(aligned_pred.shape[0]),
                **metrics,
            }
        )

    if not per_pressure_results:
        raise SystemExit("No pressure cases were successfully processed.")

    per_pressure_results.sort(key=lambda row: row["pressure"])

    # Write detailed CSV
    per_pressure_csv = output_dir / "per_pressure_metrics.csv"
    write_csv(
        per_pressure_csv,
        ["pressure", "category", "num_nodes", "mean_err", "max_err", "rms_err", "mean_rel_err", "max_rel_err"],
        [
            [
                row["pressure"],
                "training" if row["is_training"] else "interpolation",
                row["num_nodes"],
                row["mean_err"],
                row["max_err"],
                row["rms_err"],
                row["mean_rel_err"],
                row["max_rel_err"],
            ]
            for row in per_pressure_results
        ],
    )

    # Build category summary
    categories: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for row in per_pressure_results:
        categories["training" if row["is_training"] else "interpolation"].append(row)

    summary_rows = []
    summary_struct: Dict[str, Dict[str, float]] = {}
    for category_name in ("training", "interpolation"):
        rows = categories.get(category_name, [])
        stats = summarize_category(rows)
        summary_struct[category_name] = {"count": len(rows), "stats": stats}
        summary_rows.append(
            [
                category_name,
                len(rows),
                stats["mean_mean_err"],
                stats["median_mean_err"],
                stats["max_mean_err"],
                stats["mean_max_err"],
                stats["median_max_err"],
                stats["max_max_err"],
            ]
        )

    summary_csv = output_dir / "category_summary.csv"
    write_csv(
        summary_csv,
        [
            "category",
            "num_pressures",
            "mean_mean_err",
            "median_mean_err",
            "max_mean_err",
            "mean_max_err",
            "median_max_err",
            "max_max_err",
        ],
        summary_rows,
    )

    if not args.no_plots:
        plot_metrics(per_pressure_results, output_dir)

    generate_report(per_pressure_results, summary_struct, output_dir)
    print(f"✅ Analysis complete. Results stored in {output_dir}")


if __name__ == "__main__":
    main()
