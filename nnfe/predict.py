#!/usr/bin/env python3
"""
NNFE Prediction Script - Load checkpoint and predict displacements

This script loads a trained model checkpoint and predicts displacement fields
for specified pressure values, then computes the physics-based loss.
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Check for CUDA support and force CPU only if needed
try:
    import subprocess
    result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
    cuda_available = result.returncode == 0
except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
    cuda_available = False

if not cuda_available:
    os.environ["JAX_PLATFORMS"] = "cpu"
    print("🖥️  No CUDA detected, using CPU for prediction")
else:
    print("🚀 CUDA detected, using GPU for prediction")

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.core import FrozenDict

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).resolve().parents[1]))

from physics_jax_native import residual_loss_native_penalty_only
from feb_util import ReferenceData
from nnfe.train import MLP, setup_static_data
from nnfe.pressure_transform import PressureTransform
from nnfe.providers.base import LogPressureStats

DEFAULT_PRESSURES: Tuple[float, ...] = tuple(0.5 * i for i in range(1, 19))


@dataclass
class PredictorConfig:
    checkpoint: str
    feb_mesh_path: str
    pressure_mode: str = 'raw'
    layers: Optional[int] = None
    width: Optional[int] = None
    activation: str = 'elu'
    compare_true: bool = False
    nn_input_mode: str = 'pressure_only'
    nn_architecture: str = 'global'
    residual_normalize: bool = True
    output_dir: str = "temp"
    pressures: Tuple[float, ...] = DEFAULT_PRESSURES


def parse_pressure_list(raw: str) -> List[float]:
    """Parse a comma-separated pressure string into float values."""
    values: List[float] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        try:
            value = float(stripped)
        except ValueError as exc:
            raise ValueError(f"Invalid pressure value: {stripped}") from exc
        if value <= 0:
            raise ValueError(f"Pressure must be positive, got {value}")
        values.append(value)

    if not values:
        raise ValueError("No valid pressure values provided")
    return values


def ensure_param_collection(params: Any) -> Any:
    """Ensure parameters have the Flax 'params' collection for apply()."""
    if isinstance(params, FrozenDict):
        if "params" in params:
            return params
        return FrozenDict({"params": params})
    if isinstance(params, Mapping):
        if "params" in params:
            return params
        return {"params": params}
    raise TypeError(f"Unsupported params type: {type(params)}")


def format_pressure_label(pressure: float) -> str:
    """Format pressure for filesystem paths (e.g., 0.5 -> '0.5', 2.0 -> '2')."""
    if math.isclose(pressure, round(pressure), abs_tol=1e-9):
        return str(int(round(pressure)))
    text = f"{pressure}"
    if "e" in text or "E" in text:
        text = f"{pressure:.6f}"
    text = text.rstrip("0").rstrip(".")
    return text if text else str(pressure)


def save_displacement_to_file(U_pred: jnp.ndarray, pressure: float, output_dir: str) -> Path:
    """Persist displacement predictions for the given pressure."""
    pressure_label = format_pressure_label(pressure)
    base_dir = Path(output_dir) / pressure_label
    base_dir.mkdir(parents=True, exist_ok=True)
    file_path = base_dir / f"displacement_{pressure_label}.txt"

    displacements = np.asarray(U_pred, dtype=np.float64)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("node ux uy uz\n")
        for idx, (ux, uy, uz) in enumerate(displacements):
            f.write(f"{idx} {ux:.10e} {uy:.10e} {uz:.10e}\n")

    print(f"💾 Saved displacement for p={pressure} to {file_path}")
    return file_path


def create_pressure_transform_for_value(config: PredictorConfig, pressure: float) -> PressureTransform:
    """Create a pressure transform instance for a specific pressure value."""
    if config.pressure_mode == "raw":
        print(f"Using raw pressure mode (p={pressure})")
        log_stats = LogPressureStats(mean=0.0, std=1.0, mode="raw")
        return PressureTransform(mode="raw", log_stats=log_stats)

    if math.isclose(pressure, 20.0, rel_tol=0.0, abs_tol=1e-9):
        log_stats_mean = float(jnp.log10(20.0))
        log_stats_std = 1.0
        print(f"🔧 Using single-pressure log stats for p=20.0: mean={log_stats_mean:.6f}, std={log_stats_std}")
    else:
        log_stats_mean = 0.0
        log_stats_std = 1.0
        print(f"⚠️  Using default log stats for p={pressure}: mean={log_stats_mean}, std={log_stats_std}")
        print(f"    Note: This may not match training if a different pressure was used")

    log_stats = LogPressureStats(mean=log_stats_mean, std=log_stats_std, mode="log_normalized")
    return PressureTransform(mode="log_normalized", log_stats=log_stats)


def load_checkpoint(checkpoint_path: str) -> Tuple[Dict[str, Any], Optional[int]]:
    """Load model parameters from checkpoint file."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    with open(checkpoint_path, "rb") as f:
        checkpoint = pickle.load(f)

    params = checkpoint["params"]
    step = checkpoint.get("step")
    if step is not None:
        step = int(step)

    print(f"✅ Loaded checkpoint: {checkpoint_path}")
    if step is not None:
        print(f"   Training step (from checkpoint): {step}")
    else:
        print(f"   Training step metadata not present in checkpoint")

    return params, step


def infer_model_metadata(params: Dict[str, Any]) -> Tuple[int, Optional[int]]:
    param_dict = params.get("params", params)
    layer = 0
    while f"dense_{layer}" in param_dict:
        layer += 1
    width = None
    if "dense_0" in param_dict and "kernel" in param_dict["dense_0"]:
        width = param_dict["dense_0"]["kernel"].shape[-1]
    return layer, width


def create_model(config: PredictorConfig, node_count: int) -> MLP:
    """Create the neural network model."""
    out_dim = 3 if config.nn_architecture == 'per_node' else node_count * 3
    layers = config.layers if config.layers is not None else 6
    width = config.width if config.width is not None else 256
    model = MLP(
        layers=layers,
        width=width,
        out_dim=out_dim,
        activation=config.activation,
    )

    print(f"📊 Model configuration:")
    print(f"   Layers: {layers}")
    print(f"   Width: {width}")
    print(f"   Activation: {config.activation}")

    config.layers = layers
    config.width = width

    return model


def predict_displacement(
    model: MLP,
    params: Dict[str, Any],
    pressure: float,
    X_ref: jnp.ndarray,
    X_ref_norm: jnp.ndarray,
    pressure_transform: PressureTransform,
    config: PredictorConfig,
) -> jnp.ndarray:
    """Predict displacement for given pressure."""

    # Transform pressure input using consistent transformer
    p_transformed = pressure_transform.transform(pressure)

    node_count = X_ref.shape[0]
    model_params = ensure_param_collection(params)

    if config.nn_architecture == 'per_node':
        if config.nn_input_mode == 'pressure_only':
            node_inputs = jnp.full((node_count, 1), p_transformed, dtype=jnp.float64)
        else:
            p_column = jnp.full((node_count, 1), p_transformed, dtype=jnp.float64)
            node_inputs = jnp.concatenate([X_ref_norm, p_column], axis=1)
        U_pred = model.apply(model_params, node_inputs)
    else:
        inputs = jnp.asarray([[p_transformed]], dtype=jnp.float64)
        preds_flat = model.apply(model_params, inputs)
        U_pred = preds_flat.reshape(node_count, 3)

    return U_pred


def compute_loss_and_stats(
    U_pred: jnp.ndarray,
    pressure: float,
    static_data: Dict[str, Any],
    X_ref: jnp.ndarray,
    material_params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize_residual: bool,
) -> Tuple[float, float, Dict[str, Any]]:
    """Compute loss and physics statistics."""

    # 🔧 Apply boundary conditions (same as in train.py)
    mask_free = (~fixed_mask).astype(jnp.float64)[:, None]   # (N,1)
    mask_fix = (fixed_mask.astype(jnp.float64))[:, None]     # (N,1)
    Ub = jnp.zeros_like(U_pred)
    U_eff = U_pred * mask_free + jax.lax.stop_gradient(Ub) * mask_fix
    
    # Compute loss with normalize=False (using U_eff, same as train.py)
    loss_no_norm, aux_no_norm = residual_loss_native_penalty_only(
        static=static_data,
        X_ref=X_ref,
        U=U_eff,  # Use U_eff instead of U_pred
        p_ext=pressure,
        params=material_params,
        fixed_mask=fixed_mask,
        normalize=False
    )

    if normalize_residual:
        loss_norm, aux_norm = residual_loss_native_penalty_only(
            static=static_data,
            X_ref=X_ref,
            U=U_eff,
            p_ext=pressure,
            params=material_params,
            fixed_mask=fixed_mask,
            normalize=True,
        )
        loss_norm = float(loss_norm)
    else:
        loss_norm = float("nan")
        aux_norm = aux_no_norm

    return float(loss_no_norm), loss_norm, aux_no_norm


def compare_with_true_displacement(
    U_pred: jnp.ndarray,
    pressure: float,
    static_data: Dict[str, Any],
    X_ref: jnp.ndarray,
    material_params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize_residual: bool,
) -> Optional[Tuple[jnp.ndarray, float, float]]:
    """Compare with true displacement if available."""
    try:
        ref_data = ReferenceData.load_from_pressure(pressure, "data/1x16x10", require_ep_lk=False)
        U_true = jnp.asarray(ref_data.U_ref, dtype=jnp.float64)

        # 🔧 Apply boundary conditions to true displacement (same as in train.py)
        mask_free = (~fixed_mask).astype(jnp.float64)[:, None]   # (N,1)
        mask_fix = (fixed_mask.astype(jnp.float64))[:, None]     # (N,1)
        Ub = jnp.zeros_like(U_true)
        U_true_eff = U_true * mask_free + jax.lax.stop_gradient(Ub) * mask_fix

        # Compute loss for true displacement (using U_true_eff)
        loss_true_no_norm, _ = residual_loss_native_penalty_only(
            static=static_data,
            X_ref=X_ref,
            U=U_true_eff,  # Use U_true_eff instead of U_true
            p_ext=pressure,
            params=material_params,
            fixed_mask=fixed_mask,
            normalize=False
        )

        loss_true_norm = float("nan")
        if normalize_residual:
            loss_true_norm, _ = residual_loss_native_penalty_only(
                static=static_data,
                X_ref=X_ref,
                U=U_true_eff,
                p_ext=pressure,
                params=material_params,
                fixed_mask=fixed_mask,
                normalize=True,
            )

        return U_true, float(loss_true_no_norm), float(loss_true_norm)

    except Exception as e:
        print(f"⚠️  Could not load true displacement for p={pressure}: {e}")
        return None


def print_results(
    U_pred: jnp.ndarray,
    pressure: float,
    loss_no_norm: float,
    loss_norm: float,
    aux_info: Dict[str, Any],
    comparison_result: Optional[Tuple[jnp.ndarray, float, float]] = None
) -> None:
    """Print prediction results."""

    print(f"\n{'='*60}")
    print(f"PREDICTION RESULTS FOR PRESSURE p = {pressure}")
    print(f"{'='*60}")

    # Displacement predictions (first 11 nodes)
    print(f"\n📍 Displacement Predictions (first 11 nodes):")
    print(f"{'Node':>4} | {'X displacement':>15} | {'Y displacement':>15} | {'Z displacement':>15}")
    print(f"{'-'*4} | {'-'*15} | {'-'*15} | {'-'*15}")

    num_nodes_to_show = min(11, U_pred.shape[0])
    for i in range(num_nodes_to_show):
        ux, uy, uz = U_pred[i]
        print(f"{i:4d} | {float(ux):15.8f} | {float(uy):15.8f} | {float(uz):15.8f}")

    # Loss computation
    print(f"\n📊 Loss Computation:")
    print(f"   Loss (normalize=False): {loss_no_norm:.6e}")
    if jnp.isnan(loss_norm):
        print(f"   Loss (normalize=True):  N/A (disabled)")
    else:
        print(f"   Loss (normalize=True):  {loss_norm:.6e}")

    # Physics information
    print(f"\n🔬 Physics Information:")
    print(f"   ep_penalty_mean: {aux_info['ep_penalty_mean']:.6e}")
    print(f"   eJ_mean: {aux_info['eJ_mean']:.6f}")
    print(f"   lnJ_mean: {aux_info['lnJ_mean']:.6e}")
    print(f"   k_bulk: {aux_info['k_bulk']}")

    # Statistics
    U_rms = float(jnp.sqrt(jnp.mean(U_pred**2)))
    U_min = float(jnp.min(U_pred))
    U_max = float(jnp.max(U_pred))

    print(f"\n📈 Displacement Statistics:")
    print(f"   ||U_pred||_rms: {U_rms:.6e}")
    print(f"   U range: [{U_min:.6e}, {U_max:.6e}]")

    # Comparison with true displacement
    if comparison_result is not None:
        U_true, loss_true_no_norm, loss_true_norm = comparison_result

        print(f"\n🎯 Comparison with True Displacement:")
        print(f"   True displacement loss (normalize=False): {loss_true_no_norm:.6e}")
        if jnp.isnan(loss_norm) or jnp.isnan(loss_true_norm):
            print(f"   True displacement loss (normalize=True):  N/A")
        else:
            print(f"   True displacement loss (normalize=True):  {loss_true_norm:.6e}")

        # Compute relative errors
        diff = U_pred - U_true
        rel_error_rms = float(jnp.sqrt(jnp.mean(diff**2)) / jnp.sqrt(jnp.mean(U_true**2))) * 100
        loss_ratio_no_norm = loss_no_norm / loss_true_no_norm if loss_true_no_norm > 1e-12 else float('inf')
        if jnp.isnan(loss_norm) or jnp.isnan(loss_true_norm):
            loss_ratio_norm = float('nan')
        else:
            loss_ratio_norm = loss_norm / loss_true_norm if loss_true_norm > 1e-12 else float('inf')

        print(f"   Relative RMS error: {rel_error_rms:.2f}%")
        print(f"   Loss ratio (no norm): {loss_ratio_no_norm:.3e}")
        if jnp.isnan(loss_ratio_norm):
            print(f"   Loss ratio (norm): N/A")
        else:
            print(f"   Loss ratio (norm): {loss_ratio_norm:.3e}")

        # Show first few nodes comparison
        print(f"\n   First 5 nodes comparison:")
        print(f"   {'Node':>4} | {'Predicted':>30} | {'True':>30} | {'Difference':>30}")
        print(f"   {'-'*4} | {'-'*30} | {'-'*30} | {'-'*30}")
        for i in range(min(5, U_pred.shape[0])):
            pred_str = f"[{U_pred[i,0]:.3e}, {U_pred[i,1]:.3e}, {U_pred[i,2]:.3e}]"
            true_str = f"[{U_true[i,0]:.3e}, {U_true[i,1]:.3e}, {U_true[i,2]:.3e}]"
            diff_str = f"[{diff[i,0]:.3e}, {diff[i,1]:.3e}, {diff[i,2]:.3e}]"
            print(f"   {i:4d} | {pred_str:>30} | {true_str:>30} | {diff_str:>30}")


def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description="Predict displacements using trained NNFE model")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file")
    parser.add_argument("--pressure", type=float, help="Single pressure value for prediction")
    parser.add_argument("--pressures", type=str, help="Comma-separated list of pressures to evaluate")
    parser.add_argument("--pressure_mode", default="raw", choices=["log_normalized", "raw"], help="Pressure transformation mode")
    parser.add_argument("--layers", type=int, help="Number of hidden layers (auto-inferred if omitted)")
    parser.add_argument("--width", type=int, help="Hidden layer width (auto-inferred if omitted)")
    parser.add_argument("--activation", default="elu", help="Activation function")
    parser.add_argument("--compare_true", action="store_true", help="Compare with true displacement if available")
    parser.add_argument("--nn-input-mode", default="pressure_only", choices=["coord_and_pressure", "pressure_only"], help="Input mode of the network")
    parser.add_argument("--nn-architecture", default="global", choices=["per_node", "global"], help="Network architecture type")
    parser.add_argument("--no-residual-normalize", action="store_false", dest="residual_normalize", help="Disable residual normalization in evaluation")
    parser.add_argument("--feb-mesh-path", required=True, help="Path to FEB mesh file used for static data setup")
    parser.add_argument("--output-dir", default="temp", help="Base directory for predicted displacement files")
    parser.set_defaults(residual_normalize=True)

    args = parser.parse_args()

    pressure_values: List[float]
    if args.pressure is not None and args.pressures:
        parser.error("Specify either --pressure or --pressures, not both.")
    elif args.pressure is not None:
        pressure_values = [args.pressure]
    elif args.pressures:
        try:
            pressure_values = parse_pressure_list(args.pressures)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        pressure_values = list(DEFAULT_PRESSURES)

    config = PredictorConfig(
        checkpoint=args.checkpoint,
        pressure_mode=args.pressure_mode,
        layers=args.layers,
        width=args.width,
        activation=args.activation,
        compare_true=args.compare_true,
        nn_input_mode=args.nn_input_mode,
        nn_architecture=args.nn_architecture,
        residual_normalize=args.residual_normalize,
        feb_mesh_path=args.feb_mesh_path,
        output_dir=args.output_dir,
        pressures=tuple(pressure_values),
    )

    print(f"🔮 NNFE Displacement Prediction")
    print(f"Checkpoint: {config.checkpoint}")
    print("Pressures:", ", ".join(format_pressure_label(p) for p in config.pressures))

    try:
        # Load checkpoint
        params, step = load_checkpoint(config.checkpoint)
        inferred_layers, inferred_width = infer_model_metadata(params)
        if config.layers is None:
            config.layers = inferred_layers
            print(f"   Inferred layers from checkpoint: {config.layers}")
        if config.width is None:
            config.width = inferred_width
            print(f"   Inferred width from checkpoint: {config.width}")

        # Setup static data (same as in training)
        print(f"\n⚙️  Setting up physics data...")
        static_data, X_ref, X_ref_norm, material_params, fixed_mask = setup_static_data(
            config.feb_mesh_path,
            config,
        )
        node_count = X_ref.shape[0]

        # Create model
        model = create_model(config, node_count)

        print(f"\n🧠 Predicting displacement for {len(config.pressures)} pressure values...")

        for pressure in config.pressures:
            print(f"\n--- Processing pressure p={pressure} ---")
            pressure_transform = create_pressure_transform_for_value(config, pressure)
            print(f"Pressure transformation: {pressure_transform}")

            U_pred = predict_displacement(
                model=model,
                params=params,
                pressure=pressure,
                X_ref=X_ref,
                X_ref_norm=X_ref_norm,
                pressure_transform=pressure_transform,
                config=config,
            )

            # Compute loss and physics stats
            print(f"🧮 Computing physics-based loss for p={pressure}...")
            loss_no_norm, loss_norm, aux_info = compute_loss_and_stats(
                U_pred=U_pred,
                pressure=pressure,
                static_data=static_data,
                X_ref=X_ref,
                material_params=material_params,
                fixed_mask=fixed_mask,
                normalize_residual=config.residual_normalize,
            )

            # Compare with true displacement if requested
            comparison_result = None
            if config.compare_true:
                print(f"🎯 Loading true displacement for comparison (p={pressure})...")
                comparison_result = compare_with_true_displacement(
                    U_pred=U_pred,
                    pressure=pressure,
                    static_data=static_data,
                    X_ref=X_ref,
                    material_params=material_params,
                    fixed_mask=fixed_mask,
                    normalize_residual=config.residual_normalize,
                )

            # Print results
            print_results(
                U_pred=U_pred,
                pressure=pressure,
                loss_no_norm=loss_no_norm,
                loss_norm=loss_norm,
                aux_info=aux_info,
                comparison_result=comparison_result
            )

            # Persist displacements
            save_displacement_to_file(U_pred=U_pred, pressure=pressure, output_dir=config.output_dir)

        print(f"\n✅ Prediction completed successfully!")

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
