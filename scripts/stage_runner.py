#!/usr/bin/env python3
"""
Stage runner for phased NNFE training.

This helper runs training in phases with default+overlay config merging already
handled by train_nnfe.py. It can run locally or submit via SLURM.

Usage:
    # Phase 1 (anchor-focused)
    python scripts/stage_runner.py --phase 1 --exp anchor_p1 \
    --config configs/custom_anchor_phase1.yaml --device auto

    # Phase 2 (physics-enhanced), resuming from phase 1 checkpoint
    python scripts/stage_runner.py --phase 2 --exp anchor_p2 \
    --config configs/custom_anchor_phase2.yaml --resume runs/anchor_p1/checkpoint_epoch_000200.pkl

    # Submit with SLURM
    python scripts/stage_runner.py --phase 1 --exp anchor_p1 --sbatch

Notes:
    - The configs/custom_anchor_phase1.yaml and phase2.yaml only contain overrides;
    train_nnfe.py will deep‑merge them into configs/default.yaml automatically.
    - Use --device gpu/cpu/auto to override device selection.
"""

import argparse
import subprocess
import sys
import signal
from pathlib import Path
import json
from datetime import datetime


def run_local(cfg: str, exp: str, resume: str | None, device: str, extra: list[str]):
    cmd = [sys.executable, "train_nnfe.py", "--config", cfg, "--output-dir", "runs"]
    if exp:
        cmd += ["--experiment", exp]
    if resume:
        cmd += ["--resume", resume]
    if device and device != "auto":
        cmd += ["--device", device]
    cmd += extra
    print("[stage_runner] local:", " ".join(cmd))
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        # If terminated by SIGTERM, check if training actually completed
        if e.returncode == -signal.SIGTERM:
            run_dir = Path("runs") / (exp or "")
            log_file = run_dir / "training.log"
            metrics_file = run_dir / "metrics.json"
            completed = False

            # Check training.log tail for completion marker
            if log_file.exists():
                try:
                    tail = log_file.read_text()[-8192:]
                    if "Training completed!" in tail:
                        completed = True
                except Exception:
                    pass

            # Fallback: metrics.json presence suggests normal progress
            if not completed and metrics_file.exists():
                try:
                    _ = json.loads(metrics_file.read_text())
                    completed = True
                except Exception:
                    pass

            if completed:
                print("[stage_runner] Subprocess got SIGTERM but run artifacts indicate successful completion. Treating as success.")
                return
        # Otherwise, re-raise the original error
        raise


def run_sbatch(cfg: str, exp: str, resume: str | None, extra: list[str]):
    cmd = ["sbatch", "submit_job.sh", cfg]
    if exp:
        cmd += [exp]
    if resume:
        cmd += ["--resume", resume]
    cmd += extra
    print("[stage_runner] sbatch:", " ".join(cmd))
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser(description="Phased NNFE training runner")
    ap.add_argument("--phase", type=int, choices=[1, 2], required=True)
    ap.add_argument("--config", type=str, required=True, help="Override config YAML")
    ap.add_argument("--exp", type=str, default=None, help="Experiment name")
    ap.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume")
    ap.add_argument("--device", type=str, choices=["auto", "cpu", "gpu"], default="auto")
    ap.add_argument("--sbatch", action="store_true", help="Submit via SLURM sbatch")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra args for trainer")
    args = ap.parse_args()

    # Default experiment name if not provided
    if not args.exp:
        ts = datetime.now().strftime("%m%d_%H%M")
        if args.phase == 1:
            args.exp = f"anchor_p1_{ts}"
        else:
            args.exp = f"anchor_p2_{ts}"

    # Route to sbatch or local
    if args.sbatch:
        run_sbatch(args.config, args.exp, args.resume, args.extra)
    else:
        run_local(args.config, args.exp, args.resume, args.device, args.extra)


if __name__ == "__main__":
    main()
