#!/usr/bin/env python3
"""
Inference script: Load trained checkpoint and predict U/Lk for given pressure values.

Usage:
    python infer_from_checkpoint.py <checkpoint_path> --pressure 0.01 0.05 0.1
    python infer_from_checkpoint.py <checkpoint_path> --pressure 0.001 --save predictions.npz
    python infer_from_checkpoint.py <checkpoint_path> --config configs/default.yaml --pressure 0.02
"""

import argparse
import pickle
import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path
from typing import List, Tuple, Dict, Any

from train_jax import load_checkpoint, MeshDataset
from train_nnfe import load_config as load_config_dict, setup_data
from models_jax import NNFE_MLP
from losses_jax import apply_dirichlet


def load_checkpoint_for_inference(checkpoint_path: str, config_path: str = None) -> Tuple[Any, Any, Dict]:
    """Load checkpoint and prepare for inference.
    
    Args:
        checkpoint_path: Path to checkpoint file
        config_path: Optional config path. If None, tries to load from checkpoint.
        
    Returns:
        state: Loaded training state
        dataset: Dataset for creating model inputs  
        config: Configuration dict
    """
    print(f"Loading checkpoint: {checkpoint_path}")

    # Load checkpoint blob first so we can infer model/settings robustly
    with open(checkpoint_path, 'rb') as f:
        ckpt_data = pickle.load(f)
    
    # Get config
    if config_path:
        print(f"Using provided config: {config_path}")
        # Use the same loader as training to preserve custom keys (pressure scaling, etc.)
        config_dict = load_config_dict(config_path)
    elif "config" in ckpt_data:
        # Fallback: checkpoint may only store TrainConfig; wrap minimal dict
        print("Using config from checkpoint (limited)")
        cfg = ckpt_data["config"]
        # Build a minimal dict to satisfy model creation when YAML not provided
        config_dict = {
            "model": {
                "hidden_dim": getattr(cfg, 'hidden_dim', 256),
                "depth": getattr(cfg, 'depth', 6),
                "dropout_rate": getattr(cfg, 'dropout_rate', 0.0),
                "use_ln": getattr(cfg, 'use_ln', False),
                "use_head_tanh": getattr(cfg, 'use_head_tanh', False),
                "u_head_scale": getattr(cfg, 'u_head_scale', 1e-3),
                "lk_head_scale": getattr(cfg, 'lk_head_scale', 1.0),
                "head_beta": getattr(cfg, 'head_beta', 0.25),
                "use_u_skip": getattr(cfg, 'use_u_skip', False),
                "u_skip_gate_init": getattr(cfg, 'u_skip_gate_init', 1e-2),
            },
            "data": {
                "mesh_path": "data/1x16x10/p2_1x16x10.feb",
                "pressure_range": [1e-4, 1e1],
                "num_pressure_points": 10,
                "pressure_scale": "log",
                "pressure_scale_range": [1e-4, 1e1],
                "pressure_gain": 1.0,
                "pressure_bias": 0.0,
                "coord_normalize": False,
            }
        }
    else:
        raise ValueError("No config found in checkpoint and no config path provided")

    # Sanitize numeric fields that may come in as strings from YAML dumps
    try:
        data_cfg = config_dict.setdefault("data", {})
        pr = data_cfg.get("pressure_range")
        if isinstance(pr, (list, tuple)) and len(pr) == 2:
            p0, p1 = pr[0], pr[1]
            try:
                p0 = float(p0)
                p1 = float(p1)
                data_cfg["pressure_range"] = [p0, p1]
            except Exception:
                pass
        if "num_pressure_points" in data_cfg:
            try:
                data_cfg["num_pressure_points"] = int(data_cfg["num_pressure_points"])
            except Exception:
                pass
        if "pressure_scale_range" in data_cfg:
            psr = data_cfg.get("pressure_scale_range")
            if isinstance(psr, (list, tuple)) and len(psr) == 2:
                try:
                    data_cfg["pressure_scale_range"] = [float(psr[0]), float(psr[1])]
                except Exception:
                    pass
        if "pressure_gain" in data_cfg:
            try:
                data_cfg["pressure_gain"] = float(data_cfg["pressure_gain"])
            except Exception:
                pass
        if "pressure_bias" in data_cfg:
            try:
                data_cfg["pressure_bias"] = float(data_cfg["pressure_bias"])
            except Exception:
                pass
    except Exception:
        pass
    
    # Create dataset and model (match training pipeline exactly for feature scaling)
    print("Creating dataset and model...")
    dataset = setup_data(config_dict)
    
    # Create model - prefer checkpoint or YAML model settings when available
    # 1) Base sizes
    # Model settings from config dict (same as training)
    mcfg = config_dict.get("model", {})
    hidden_dim = int(mcfg.get("hidden_dim", 256))
    depth = int(mcfg.get("depth", 6))
    dropout_rate = float(mcfg.get("dropout_rate", 0.0))
    use_ln = bool(mcfg.get("use_ln", False))
    use_head_tanh = bool(mcfg.get("use_head_tanh", False))
    u_head_scale = float(mcfg.get("u_head_scale", 1e-3))
    lk_head_scale = float(mcfg.get("lk_head_scale", 1.0))
    head_beta = float(mcfg.get("head_beta", 0.25))
    use_u_skip_cfg = bool(mcfg.get("use_u_skip", False))
    u_skip_gate_init = float(mcfg.get("u_skip_gate_init", 1e-2))

    # 2) If checkpoint params include U-skip keys, force-enable it to match tree
    try:
        params_tree = ckpt_data.get('params', None)
        if params_tree is not None:
            # Flatten dict keys to string path and look for u_skip params
            from flax.traverse_util import flatten_dict
            flat = flatten_dict({'params': params_tree}) if not (hasattr(params_tree, 'keys') and ('params' in params_tree)) else flatten_dict(params_tree)
            has_u_skip = any(k and k[-1] in ('u_skip_dense', 'u_skip_gate') for k in flat.keys())
            if has_u_skip and not use_u_skip_cfg:
                print("🔎 Detected u_skip parameters in checkpoint; enabling use_u_skip for inference")
                use_u_skip_cfg = True
    except Exception:
        pass

    model = NNFE_MLP(
        hidden=hidden_dim,
        depth=depth,
        use_ln=use_ln,
        dropout_rate=dropout_rate,
        use_head_tanh=use_head_tanh,
        u_head_scale=float(u_head_scale),
        lk_head_scale=float(lk_head_scale),
        head_beta=float(head_beta),
        use_u_skip=bool(use_u_skip_cfg),
        u_skip_gate_init=float(u_skip_gate_init),
    )
    
    # Create optimizer (needed for load_checkpoint)
    import optax
    # Handle learning rate from dict (consistent with training loader)
    tr_cfg = config_dict.get("training", {})
    learning_rate = float(tr_cfg.get("learning_rate", 1e-4))
    optimizer = optax.adam(learning_rate)
    
    # Load checkpoint with proper state reconstruction
    state, _, epoch, _ = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model_apply_fn=model.apply,
        optimizer=optimizer
    )
    
    print(f"✅ Loaded checkpoint from epoch {epoch}")
    print(f"   Model parameters: {len(jax.tree_util.tree_leaves(state.params))} arrays")
    
    return state, dataset, config_dict


def predict_for_pressure(state: Any, dataset: Any, pressure: float, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Predict U and Lk for given pressure.
    
    Args:
        state: Trained model state
        dataset: Dataset for creating model inputs
        pressure: Target pressure value
        
    Returns:
        U_pred: Predicted displacements (N, 3)
        Lk_pred: Predicted Lagrange multipliers (E,)
    """
    print(f"Predicting for pressure = {pressure}")
    
    # Create model inputs
    pressure_array = jnp.array([pressure], dtype=jnp.float32)
    model_inputs = dataset.create_model_inputs(pressure_array)
    
    # Get model variables; robustly normalize to exactly one 'params' layer
    params_tree = state.params
    try:
        # If checkpoint params already have an extra nested 'params', unwrap once
        if hasattr(params_tree, 'keys') and ('params' in params_tree):
            inner = params_tree['params']
            if hasattr(inner, 'keys') and ('params' in inner):
                params_tree = inner  # unwrap one layer
    except Exception:
        pass

    if hasattr(params_tree, 'keys') and ('params' in params_tree):
        variables = params_tree
    else:
        variables = {"params": params_tree}

    if hasattr(state, "batch_stats") and state.batch_stats is not None:
        variables = dict(variables)
        variables["batch_stats"] = state.batch_stats
    
    # Forward pass with RNG for dropout (inference mode)
    rng_key = jax.random.PRNGKey(42)  # Fixed seed for reproducible inference
    # Forward pass; provide dropout rng only if needed by model
    try:
        # Passing dropout rng is harmless even when deterministic
        model_outputs = state.apply_fn(variables, **model_inputs, rngs={'dropout': rng_key}, training=False)
    except TypeError:
        # Older apply signatures without rngs
        model_outputs = state.apply_fn(variables, **model_inputs, training=False)
    
    # Apply BC projection to match training diagnostic prints
    try:
        bc_mask = dataset.bc_mask
        U_bc = dataset.U_bc
    except Exception:
        bc_mask = jnp.zeros_like(model_outputs[0][0])  # fallback shape
        U_bc = jnp.zeros_like(model_outputs[0][0])

    # Handle both tuple and dict outputs
    if isinstance(model_outputs, tuple):
        U_pred, Lk_pred = model_outputs
    elif isinstance(model_outputs, dict):
        U_pred = model_outputs["U"]
        Lk_pred = model_outputs["Lk"]
    else:
        raise ValueError(f"Unknown model output format: {type(model_outputs)}")
    
    # Project BC like training’s U_proj
    U_proj = apply_dirichlet(U_pred, bc_mask, U_bc)
    
    # Convert to numpy
    U_pred_np = np.array(U_proj)
    Lk_pred_np = np.array(Lk_pred)
    
    print(f"   U shape: {U_pred_np.shape}, range: [{U_pred_np.min():.6e}, {U_pred_np.max():.6e}]")
    print(f"   Lk shape: {Lk_pred_np.shape}, range: [{Lk_pred_np.min():.6e}, {Lk_pred_np.max():.6e}]")
    
    # Verbose output in data/1x16x10/ format
    if verbose:
        print(f"\n   === VERBOSE OUTPUT FOR PRESSURE {pressure} ===")
        print_displacement_format(U_pred_np, pressure)
        print_lk_format(Lk_pred_np, pressure)
    
    return U_pred_np, Lk_pred_np


def print_displacement_format(U_pred: np.ndarray, pressure: float):
    """Print displacement in data/1x16x10/displacement_*.txt format."""
    print(f"\n   📄 Displacement format (displacement_{pressure}.txt):")
    print("   " + "="*60)
    
    # Remove batch dimension if present
    if U_pred.ndim == 3:
        U_pred = U_pred[0]  # (N, 3)
    
    # Print each node: node_id x_disp y_disp z_disp
    for node_id in range(U_pred.shape[0]):
        x_disp, y_disp, z_disp = U_pred[node_id]
        print(f"   {node_id + 1} {x_disp:.12g} {y_disp:.12g} {z_disp:.12g}")
    
    print("   " + "="*60)


def print_lk_format(Lk_pred: np.ndarray, pressure: float):
    """Print Lk in data/1x16x10/element_Lk.txt format."""
    print(f"\n   📄 Element Lk format (element_Lk.txt):")
    print("   " + "="*60)
    
    # Remove batch dimension if present
    if Lk_pred.ndim == 2:
        Lk_pred = Lk_pred[0]  # (E,)
    
    # Print as comma-separated single line (like original format)
    lk_values = [f"{val:.6g}" for val in Lk_pred]
    lk_line = ",".join(lk_values)
    print(f"   {lk_line}")
    
    print("   " + "="*60)


def save_predictions(predictions: Dict[str, Any], output_path: str):
    """Save predictions to file."""
    print(f"Saving predictions to: {output_path}")
    
    if output_path.endswith('.npz'):
        np.savez(output_path, **predictions)
    elif output_path.endswith('.pkl'):
        with open(output_path, 'wb') as f:
            pickle.dump(predictions, f)
    else:
        raise ValueError("Output format not supported. Use .npz or .pkl")
    
    print(f"✅ Saved {len(predictions)} prediction sets")


def compute_residual_loss(U_pred: np.ndarray, Lk_pred: np.ndarray, pressure: float) -> float:
    """Compute residual loss for predictions (optional verification)."""
    try:
        from working_native_fast_test import main as test_native
        # This is a placeholder - would need to implement actual residual computation
        # with the predicted U/Lk values
        print(f"   (Residual loss computation not implemented yet)")
        return 0.0
    except ImportError:
        return 0.0


def main():
    parser = argparse.ArgumentParser(description='Inference from trained checkpoint')
    parser.add_argument('checkpoint_path', type=str, help='Path to checkpoint file')
    parser.add_argument('--pressure', nargs='+', type=float, required=True,
                       help='Pressure values to predict for (e.g., --pressure 0.01 0.05 0.1)')
    parser.add_argument('--config', type=str, help='Config file path (optional, uses checkpoint config if not provided)')
    parser.add_argument('--save', type=str, help='Save predictions to file (.npz or .pkl)')
    parser.add_argument('--compute-residual', action='store_true', help='Compute residual loss for verification')
    parser.add_argument('--verbose', action='store_true', help='Print full U and Lk arrays in data/1x16x10/ format')
    
    args = parser.parse_args()
    
    print("🔮 NNFE Checkpoint Inference")
    print("=" * 50)
    
    try:
        # Load checkpoint
        state, dataset, config = load_checkpoint_for_inference(args.checkpoint_path, args.config)
        
        # Predict for all pressure values
        all_predictions = {}
        
        for i, pressure in enumerate(args.pressure):
            print(f"\n--- Prediction {i+1}/{len(args.pressure)} ---")
            
            U_pred, Lk_pred = predict_for_pressure(state, dataset, pressure, verbose=args.verbose)
            
            # Store predictions
            pred_key = f"p_{pressure:.6f}".replace('.', '_')
            all_predictions[f"{pred_key}_U"] = U_pred
            all_predictions[f"{pred_key}_Lk"] = Lk_pred
            all_predictions[f"{pred_key}_pressure"] = pressure
            
            # Optional: compute residual loss
            if args.compute_residual:
                residual = compute_residual_loss(U_pred, Lk_pred, pressure)
                all_predictions[f"{pred_key}_residual"] = residual
                print(f"   Residual loss: {residual:.6e}")
        
        # Save predictions if requested
        if args.save:
            save_predictions(all_predictions, args.save)
        
        # Summary
        print(f"\n{'='*50}")
        print("🎉 INFERENCE COMPLETED")
        print(f"   Checkpoint: {Path(args.checkpoint_path).name}")
        print(f"   Pressures: {args.pressure}")
        print(f"   Predictions: {len(args.pressure)} sets of (U, Lk)")
        if args.save:
            print(f"   Saved to: {args.save}")
            
    except Exception as e:
        print(f"❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
