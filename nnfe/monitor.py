"""Training monitor for periodic logging and CSV dumps."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

# Import Colors from utils for colored output
import sys
sys.path.append('..')
from utils import Colors


@dataclass
class MonitorConfig:
    log_every: int = 200
    early_log_steps: int = 20
    csv_path: Path | None = None


class TrainingMonitor:
    def __init__(self, config: MonitorConfig):
        self.config = config
        self._csv_file = None
        self._csv_writer = None
        if config.csv_path is not None:
            config.csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._csv_file = config.csv_path.open("w", newline="")
            self._csv_writer = None

    def close(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

    def should_log(self, step: int) -> bool:
        if step < self.config.early_log_steps:
            return True
        return (step % max(1, self.config.log_every)) == 0

    def log(self, step: int, metrics: Dict[str, Any]) -> None:
        flat_metrics = {k: _to_scalar(v) for k, v in metrics.items()}
        if "step" not in flat_metrics:
            flat_metrics["step"] = step

        if self._csv_writer is None and self._csv_file is not None:
            fieldnames = sorted(flat_metrics.keys())
            self._csv_writer = csv.DictWriter(
                self._csv_file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )
            self._csv_writer.writeheader()

        if self._csv_writer is not None:
            self._csv_writer.writerow(flat_metrics)
            self._csv_file.flush()

        summary = _format_summary(step, flat_metrics, keys=(
            "loss",
            "L_res",
            "L_res_unnorm",  # Add unnormalized residual loss to display
            "L_J",
            "wJ",
            "lr",
            "grad_norm",
            "res_mean",
            "frac_J_clamped",
            "bmg_mean",
            "U_rms_mean",  # New monitoring metrics
            "den_res_mean",
            "den_res_std",
            "bmg_std",
            "neg_lk_frac",
            "lk_over_p_mean",
            # "cos_KU_F",  # Disabled - pseudo-cosine implementation
            "J_max",
            "j_min_current",
        ))
        print(summary, flush=True)


def _to_scalar(value: Any) -> float:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return float(arr)
    return float(arr.reshape(-1)[0])


def _format_summary(step: int, metrics: Dict[str, float], keys: Iterable[str]) -> str:
    parts = [f"step {step:06d}"]
    for key in keys:
        if key in metrics:
            if key == "loss":
                # Highlight loss value in red
                parts.append(f"{key}={Colors.RED}{metrics[key]:.3e}{Colors.END}")
            else:
                parts.append(f"{key}={metrics[key]:.3e}")
    return " | ".join(parts)


__all__ = ["MonitorConfig", "TrainingMonitor"]
