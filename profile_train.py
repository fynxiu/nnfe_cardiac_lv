#!/usr/bin/env python3
"""
JAX Profiler Script for NNFE Training

This script runs the training with JAX profiler integration for GPU/CPU performance analysis.
Use with TensorBoard to visualize profiling data.

The script automatically generates pressure values based on batch_size (for computational profiling,
not physics accuracy). Pressure values are linearly distributed between 1.0 and 10.0.

Usage:
    python profile_train.py --batch_size 64 --profile_steps 100
    python profile_train.py --batch_size 32 --nn_input_mode pressure_only --profile_steps 200

Then view with TensorBoard:
    tensorboard --logdir /tmp/jax_trace --port 6006

For remote servers, use SSH port forwarding:
    ssh -L 6006:localhost:6006 user@remote_server
    # Then open http://localhost:6006 in your local browser
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

# Add parent directory to path for imports before importing jax/nnfe
if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parent))

import jax
import jax.profiler
from jax import config as jax_config

from nnfe.train import main as train_main

# -----------------------------------------------------------------------------
# Device selection: prefer the first GPU if available, otherwise use CPU.
# -----------------------------------------------------------------------------

try:
    _available_gpus = jax.devices("gpu")
    if _available_gpus:
        primary_gpu = _available_gpus[0]
        jax_config.update("jax_default_device", primary_gpu)
        print(f"🖥️  Detected GPU(s); using primary device: {primary_gpu}")
    else:
        jax_config.update("jax_platform_name", "cpu")
        print("🖥️  No GPU detected; using CPU backend (all CPU cores).")
except RuntimeError as e:
    # Handle case where GPU backend is not available
    if "Unknown backend: 'gpu'" in str(e):
        jax_config.update("jax_platform_name", "cpu")
        print("🖥️  No GPU backend available; using CPU backend (all CPU cores).")
    else:
        raise


OOM_ERRORS = (MemoryError, RuntimeError)
try:
    from jaxlib.xla_extension import OutOfMemoryError as XLAOutOfMemoryError  # type: ignore
    OOM_ERRORS = OOM_ERRORS + (XLAOutOfMemoryError,)
except Exception:  # pragma: no cover - jaxlib variant changes between releases
    pass


def _run_training_once(**train_kwargs) -> bool:
    """Utility: run the training main() once with the given kwargs.

    Returns True if the run completed without out-of-memory errors, otherwise False.
    """
    train_args = []
    for key, value in train_kwargs.items():
        if value is None or value is False:
            continue
        if isinstance(value, bool):
            train_args.append(f"--{key}")
        else:
            train_args.extend([f"--{key}", str(value)])

    print(f"🔄 Probe run with args: {' '.join(train_args)}")

    original_argv = sys.argv[:]
    sys.argv = ["train.py"] + train_args
    try:
        train_main()
        return True
    except OOM_ERRORS as exc:
        print(f"⚠️  Run failed (likely OOM): {exc}")
        return False
    finally:
        sys.argv = original_argv


def _probe_batch_size(
    base_kwargs: Dict[str, Any],
    start_batch: int,
    max_batch: int,
    probe_steps: int = 2,
) -> int:
    """Probe the largest feasible batch size by exponential search."""

    candidate = start_batch
    last_good = None

    # base kwargs with additions to keep probe lightweight
    probe_base = base_kwargs.copy()
    probe_base.setdefault('log_interval', probe_steps + 1)
    probe_base.setdefault('save_every', 10000)
    # Disable checkpoint loading for profiling to avoid shape mismatches
    probe_base['resume'] = False
    probe_base['checkpoint_path'] = None

    while candidate <= max_batch:
        print(f"🔍 Trying batch_size={candidate}")
        probe_kwargs = probe_base.copy()
        probe_kwargs['batch_size'] = candidate
        probe_kwargs['steps'] = probe_steps
        probe_kwargs['pressure_range'] = f"1.0,10.0,{candidate}"
        probe_kwargs['pressure_scale'] = 'linear'

        success = _run_training_once(**probe_kwargs)
        if success:
            last_good = candidate
            candidate *= 2
        else:
            break

    if last_good is None:
        raise RuntimeError("Failed to find a feasible batch size; try lowering start_batch_size")

    print(f"✅ Maximum feasible batch size found: {last_good}")
    return last_good


def profile_training(
    trace_dir: str = "/tmp/jax_trace",
    profile_steps: int = 100,
    start_step: int = 0,
    auto_batch: bool = False,
    start_batch_size: int = 16,
    max_batch_size: int = 512,
    **train_kwargs
):
    """Run training with JAX profiler enabled.

    Args:
        trace_dir: Directory to save profiling traces
        profile_steps: Number of steps to profile
        start_step: Step to start profiling (0 means start immediately)
        **train_kwargs: Arguments to pass to training
    """

    batch_size = train_kwargs.get('batch_size', 0)

    if auto_batch:
        search_kwargs = train_kwargs.copy()
        if batch_size <= 0:
            batch_size = start_batch_size
        batch_size = _probe_batch_size(search_kwargs, batch_size, max_batch_size)
        train_kwargs['batch_size'] = batch_size
    else:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0 (or enable --auto_batch)")

    # Disable checkpoint loading for profiling to avoid shape mismatches
    train_kwargs['resume'] = False
    train_kwargs['checkpoint_path'] = None

    print(f"📦 Using batch_size={train_kwargs['batch_size']}")

    if auto_batch:
        print("✅ Auto-batch search complete; rerun without --auto_batch to collect a profile.")
        print(
            "   For example: python profile_train.py --batch_size "
            f"{train_kwargs['batch_size']} --profile_steps {profile_steps}"
        )
        return

    # Auto-generate pressures based on batch size for profiling unless user overrode
    if 'pressure_range' not in train_kwargs:
        train_kwargs['pressure_range'] = f"1.0,10.0,{train_kwargs['batch_size']}"
        train_kwargs['pressure_scale'] = 'linear'

    train_kwargs.pop('pressures', None)

    print(f"🔍 Starting JAX profiler")
    print(f"📁 Trace directory: {trace_dir}")
    print(f"📊 Profiling steps: {start_step} to {start_step + profile_steps}")
    print(f"🎯 Generated {batch_size} pressure values for profiling (range: 1.0 to 10.0)")

    # Ensure trace directory exists
    os.makedirs(trace_dir, exist_ok=True)

    # Start JAX profiler
    try:
        jax.profiler.start_trace(trace_dir)
        print("✅ JAX profiler started successfully")
    except Exception as e:
        print(f"⚠️  JAX profiler start warning: {e}")
        print("   Profiling may still work, continuing...")

    try:
        # Override training steps for profiling
        original_steps = train_kwargs.get('steps', 500000)
        train_kwargs['steps'] = start_step + profile_steps

        print(f"🚀 Starting training with profiling enabled...")
        print(f"   Original steps: {original_steps}, Profiling steps: {train_kwargs['steps']}")

        # Build command line arguments for training script
        train_args = []

        for key, value in train_kwargs.items():
            if value is not None and value is not False:
                if isinstance(value, bool) and value:
                    # Handle boolean flags
                    train_args.append(f"--{key}")
                else:
                    # Handle key-value arguments
                    train_args.extend([f"--{key}", str(value)])

        print(f"📋 Training arguments: {' '.join(train_args)}")

        # Save original sys.argv and replace with our arguments
        original_argv = sys.argv[:]
        sys.argv = ["train.py"] + train_args

        try:
            # Run training (this will be profiled)
            train_main()
        finally:
            # Restore original sys.argv
            sys.argv = original_argv

    finally:
        # Stop profiler
        try:
            jax.profiler.stop_trace()
            print(f"✅ Profiling completed!")

            # Check if trace files were generated
            trace_files = list(Path(trace_dir).glob("*"))
            if trace_files:
                print(f"📊 Generated trace files: {[f.name for f in trace_files]}")
                print(f"📈 View results with: tensorboard --logdir {trace_dir} --port 6006")
                print(f"🔗 For remote servers:")
                print(f"   ssh -L 6006:localhost:6006 user@remote")
                print(f"   Then open: http://localhost:6006")
            else:
                print(f"⚠️  No trace files generated in {trace_dir}")
                print("   This might be due to:")
                print("   - Profiler not fully supported on this platform")
                print("   - Training steps too short to generate meaningful traces")
                print("   - JAX backend limitations (e.g., Metal on Apple Silicon)")
        except Exception as e:
            print(f"⚠️  Error stopping profiler: {e}")


def main():
    """Main profiler script with argument parsing."""
    parser = argparse.ArgumentParser(description="NNFE Training Profiler")

    # Profiling specific arguments
    parser.add_argument("--trace_dir", default="/tmp/jax_trace",
                       help="Directory to save profiling traces")
    parser.add_argument("--profile_steps", type=int, default=100,
                       help="Number of training steps to profile")
    parser.add_argument("--start_step", type=int, default=0,
                       help="Step to start profiling")

    # Training arguments (subset of most important ones)
    parser.add_argument("--nn_input_mode", default="coord_and_pressure",
                       choices=["coord_and_pressure", "pressure_only"],
                       help="Neural network input mode")
    parser.add_argument("--nn_architecture", default="global",
                       choices=["per_node", "global"],
                       help="Neural network architecture")
    parser.add_argument("--steps", type=int, default=500000,
                       help="Total training steps (will be overridden for profiling)")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size (ignored if --auto_batch is enabled)")
    parser.add_argument("--auto_batch", action='store_true',
                       help="Automatically search for the largest feasible batch size")
    parser.add_argument("--start_batch_size", type=int, default=16,
                       help="Initial batch size to try when auto-batching")
    parser.add_argument("--max_batch_size", type=int, default=512,
                       help="Maximum batch size to consider during auto-batching")
    parser.add_argument("--lr_init", type=float, default=3e-5,
                       help="Initial learning rate")
    parser.add_argument("--lr_final", type=float, default=1e-7,
                       help="Final learning rate")
    parser.add_argument("--lr_schedule", default="exponential",
                       choices=["exponential", "linear", "step_drop", "cosine", "manual_warmup"],
                       help="Learning rate schedule type")
    parser.add_argument("--layers", type=int, default=6,
                       help="Number of hidden layers")
    parser.add_argument("--width", type=int, default=256,
                       help="Hidden layer width")
    parser.add_argument("--optimizer", default="adam",
                       choices=["adam", "adamw", "sgd", "rmsprop", "adagrad", "adabelief"],
                       help="Optimizer type")
    parser.add_argument("--grad_clip", type=float, default=100.0,
                       help="Gradient clip norm")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")

    args = parser.parse_args()

    # Extract profiling args
    profile_args = {
        'trace_dir': args.trace_dir,
        'profile_steps': args.profile_steps,
        'start_step': args.start_step,
        'auto_batch': args.auto_batch,
        'start_batch_size': args.start_batch_size,
        'max_batch_size': args.max_batch_size,
    }

    # Extract remaining training args (remove the ones we consumed above)
    train_args = {
        k: v for k, v in vars(args).items()
        if k not in {
            'trace_dir', 'profile_steps', 'start_step',
            'auto_batch', 'start_batch_size', 'max_batch_size'
        }
    }

    profile_training(**profile_args, **train_args)


if __name__ == "__main__":
    main()
