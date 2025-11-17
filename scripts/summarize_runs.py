#!/usr/bin/env python3
"""
Summarize NNFE training runs by reading runs/*/metrics.json.

Usage examples:
  - Specify runs explicitly:
      python scripts/summarize_runs.py runs/dynamic_weights_v10.4.7 runs/dynamic_weights_v10.4.8
  - Or by glob pattern:
      python scripts/summarize_runs.py --glob 'runs/dynamic_weights_v10.4.*'
  - Save to CSV:
      python scripts/summarize_runs.py --glob 'runs/v10.4.*' --csv out.csv

Outputs a compact table with key metrics for quick comparison.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional


def _safe_mean(vals: List[float]) -> float:
    vals2 = [float(v) for v in vals if v is not None]
    return float(mean(vals2)) if vals2 else 0.0


def load_metrics(run_dir: Path) -> Optional[Dict[str, Any]]:
    p = run_dir / "metrics.json"
    if not p.exists():
        return None
    try:
        with open(p, "r") as f:
            return json.load(f)
    except Exception:
        return None


def summarize_run(run_dir: Path) -> Optional[Dict[str, Any]]:
    data = load_metrics(run_dir)
    if not data:
        return None

    hist: List[Dict[str, Any]] = data.get("training_metrics", [])
    if not hist:
        return {
            "run": run_dir.name,
            "epochs": 0,
            "best_residual": None,
            "final_residual": None,
            "u_rmse_last100": None,
            "lk_rmse_last100": None,
            "w_res_final": None,
            "ramp_pct": None,
            "total_time_s": data.get("summary", {}).get("total_time", None),
        }

    epochs = len(hist)
    final = hist[-1]
    # Residual keys (lowercase in TrainingMetrics)
    residuals = [m.get("loss_residual") for m in hist if m.get("loss_residual") is not None]
    best_residual = min(residuals) if residuals else None
    final_residual = final.get("loss_residual")

    # Last-100 averages for U/Lk RMSE (lowercase fields in TrainingMetrics)
    tail = hist[-min(100, epochs):]
    u_rmse_last100 = _safe_mean([m.get("u_rmse") for m in tail])
    lk_rmse_last100 = _safe_mean([m.get("lk_rmse") for m in tail])

    # Dynamic weights and ramp
    w_res_final = final.get("dyn_w_res")
    ramp_prog = final.get("dyn_ramp_progress")  # 0..1
    ramp_pct = float(ramp_prog) * 100.0 if ramp_prog is not None else None

    total_time_s = data.get("summary", {}).get("total_time", None)

    return {
        "run": run_dir.name,
        "epochs": epochs,
        "best_residual": best_residual,
        "final_residual": final_residual,
        "u_rmse_last100": u_rmse_last100,
        "lk_rmse_last100": lk_rmse_last100,
        "w_res_final": w_res_final,
        "ramp_pct": ramp_pct,
        "total_time_s": total_time_s,
    }


def format_row(row: Dict[str, Any]) -> str:
    def fmt(x, f=".6g"):
        return (f"{x:{f}}" if isinstance(x, (int, float)) and x is not None else ("-" if x is None else str(x)))

    return (
        f"{row['run']:<28}  "
        f"{row['epochs']:>6}  "
        f"best_res={fmt(row['best_residual'], '.4e'):>12}  "
        f"final_res={fmt(row['final_residual'], '.4e'):>12}  "
        f"U_RMSE@100={fmt(row['u_rmse_last100'], '.3e'):>10}  "
        f"Lk_RMSE@100={fmt(row['lk_rmse_last100'], '.3e'):>10}  "
        f"w_res={fmt(row['w_res_final'], '.3g'):>6}  "
        f"ramp={fmt(row['ramp_pct'], '.1f'):>5}%  "
        f"time={fmt(row['total_time_s'], '.1f'):>8}s"
    )


def main():
    ap = argparse.ArgumentParser(description="Summarize NNFE runs (metrics.json)")
    ap.add_argument("runs", nargs="*", help="Run directories (e.g., runs/v10.4.7 ...)")
    ap.add_argument("--glob", dest="globpat", default=None, help="Glob pattern for runs (e.g., 'runs/dynamic_weights_v10.4.*')")
    ap.add_argument("--csv", dest="csv_path", default=None, help="Optional CSV output path")
    args = ap.parse_args()

    run_paths: List[Path] = []
    if args.runs:
        run_paths.extend(Path(p) for p in args.runs)
    if args.globpat:
        for p in glob.glob(args.globpat):
            run_paths.append(Path(p))
    if not run_paths:
        print("No runs specified. Provide explicit runs or --glob pattern.")
        return

    # De-duplicate and filter to existing dirs
    uniq: List[Path] = []
    seen = set()
    for p in run_paths:
        if p.exists() and p.is_dir() and str(p) not in seen:
            uniq.append(p)
            seen.add(str(p))
    if not uniq:
        print("No valid run directories found.")
        return

    rows: List[Dict[str, Any]] = []
    for rd in sorted(uniq):
        s = summarize_run(rd)
        if s:
            rows.append(s)

    if not rows:
        print("No metrics found.")
        return

    # Print table
    print("Run                         Epochs   best_res       final_res      U_RMSE@100  Lk_RMSE@100  w_res  ramp    time")
    for r in rows:
        print(format_row(r))

    # Optional CSV
    if args.csv_path:
        import csv

        with open(args.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "run",
                    "epochs",
                    "best_residual",
                    "final_residual",
                    "u_rmse_last100",
                    "lk_rmse_last100",
                    "w_res_final",
                    "ramp_pct",
                    "total_time_s",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nCSV written: {args.csv_path}")


if __name__ == "__main__":
    main()

