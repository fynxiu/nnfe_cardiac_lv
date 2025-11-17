#!/usr/bin/env python3
"""
Adapter to integrate native JAX physics with existing training infrastructure.

This module provides compatibility layers to use the pure JAX physics
implementation with the existing training system.
"""

import jax.numpy as jnp
from typing import Dict, Any, Tuple
from losses_jax_native import compute_total_loss_native, anchor_u_loss, anchor_lk_loss, barrier_ej_loss
from physics_jax_native import preprocess_native_static, residual_loss_native_fast
import jax
import numpy as np


def adapt_data_for_native_jax(batch_data: Dict, static_data: Dict) -> Tuple[Dict, Dict, Dict]:
    """Adapt data format for native JAX physics implementation.
    
    Args:
        batch_data: Batch data from existing training system
        static_data: Static data from existing training system
        
    Returns:
        params_dict: Network parameters for native JAX
        static_adapted: Adapted static data
        batch_adapted: Adapted batch data
    """
    # Extract surfaces data and convert to native format
    surfaces = static_data["surfaces"]
    
    # Get the first (and typically only) surface for physics computation
    surface_name = list(surfaces.keys())[0]  # Usually 'PressureLoad1'
    surface_data = surfaces[surface_name]
    
    # Convert surface format to single faces array
    # From: {'quad4': array([[...]]), ...} 
    # To: single faces array for native JAX
    if isinstance(surface_data, dict):
        # Find the main element type (usually 'quad4')
        elem_types = list(surface_data.keys())
        main_type = elem_types[0]  # Use first available type
        surfaces_faces = surface_data[main_type]
    else:
        raise ValueError(f"Unexpected surface format: {type(surface_data)}")
    
    # Adapt static data for native JAX format
    static_adapted = {
        "X_ref": static_data["X_ref"],
        "elems_by_type": static_data["elems_by_type"],
        "surfaces_faces": surfaces_faces,  # Single faces array
        "fixed_mask": static_data["fixed_mask"],
        "params": static_data["params"],
        # Add boundary condition info
        "bc_mask": jnp.zeros_like(static_data["fixed_mask"]),
        "U_bc": jnp.zeros_like(static_data["X_ref"]),
    }
    
    # Adapt batch data for native JAX
    # Handle different pressure key names
    p_key = "p_ext" if "p_ext" in batch_data else "p_phys"
    pressure_data = batch_data[p_key]
    
    B = pressure_data.shape[0]
    N = static_data["X_ref"].shape[0] 
    E = sum(elem_conn.shape[0] for elem_conn in static_data["elems_by_type"].values())
    
    # Prefer unified keys; fall back for backward compatibility
    Lk_ref_src = batch_data.get("L_k_ref", batch_data.get("Lk_ref", None))
    Lk_mu_src = batch_data.get("Lk_mu", None)
    Lk_sigma_src = batch_data.get("Lk_sigma", None)

    batch_adapted = {
        "p_ext": pressure_data,  # Always use p_ext for native implementation
        "has_U_anchor": batch_data.get("has_U_anchor", batch_data.get("has_anchor", jnp.ones(B))),
        "has_Lk_anchor": batch_data.get("has_Lk_anchor", batch_data.get("has_anchor", jnp.ones(B))),
        "U_ref": batch_data.get("U_ref", jnp.zeros((B, N, 3))),
        "L_k_ref": Lk_ref_src if Lk_ref_src is not None else jnp.zeros((B, E)),
        # Optional precomputed per-anchor stats (to avoid recompute in loss)
        "Lk_mu": Lk_mu_src,
        "Lk_sigma": Lk_sigma_src,
    }
    
    # Create placeholder params_dict (will be filled by training loop)
    N = static_data["X_ref"].shape[0]
    E = sum(elem_conn.shape[0] for elem_conn in static_data["elems_by_type"].values())
    B = pressure_data.shape[0]
    
    params_dict = {
        "U": jnp.zeros((B, N, 3)),
        "L_k": jnp.zeros((B, E)),
    }
    
    return params_dict, static_adapted, batch_adapted


def compute_loss_with_adapter(
    U_pred: jnp.ndarray,
    L_k_pred: jnp.ndarray,
    batch_data: Dict,
    static_data: Dict,
    loss_weights: Dict[str, float],
    barrier_config: Dict[str, float],
) -> Tuple[float, Dict[str, float]]:
    """Compute loss using native JAX with adapted data formats.
    
    Args:
        U_pred: (B, N, 3) predicted displacements
        L_k_pred: (B, E) predicted Lagrange multipliers
        batch_data: Batch data from training system
        static_data: Static data from training system
        loss_weights: Loss component weights
        barrier_config: Barrier loss configuration
        
    Returns:
        total_loss: Scalar loss value
        metrics: Dictionary of loss components and diagnostics
    """
    # Adapt data formats
    params_dict, static_adapted, batch_adapted = adapt_data_for_native_jax(batch_data, static_data)
    
    # Update params_dict with actual predictions
    params_dict = {
        "U": U_pred,
        "L_k": L_k_pred,
    }
    
    # Try fast native path with preprocessed static + JIT batched computation
    X_ref = static_adapted["X_ref"]
    elems_by_type = static_adapted["elems_by_type"]
    faces = static_adapted["surfaces_faces"]
    fixed_mask = static_adapted["fixed_mask"]
    params = static_adapted["params"]

    # Prefer precomputed caches from original static_data (initialized outside JIT)
    native_static = static_data.get("_native_static")
    if native_static is None:
        raise RuntimeError(
            "Native fast static is missing inside JIT. Call ensure_native_fast_initialized(static_data) before JIT."
        )

    # Compute physics residuals for the batch
    p_batch = batch_adapted["p_ext"]
    U_pred_b = params_dict["U"]
    L_k_pred_b = params_dict["L_k"]

    # Apply BC projection (reuse native adapter bc fields)
    bc_mask = static_adapted.get("bc_mask", jnp.zeros_like(fixed_mask))
    U_bc = static_adapted.get("U_bc", jnp.zeros_like(X_ref))
    U_constrained = U_pred_b * (1.0 - bc_mask[None, :, :]) + U_bc[None, :, :] * bc_mask[None, :, :]

    # Vectorized compute without relying on cached function objects
    def _single(U_i, Lk_i, p_i):
        loss_i, metrics_i = residual_loss_native_fast(
            native_static,
            X_ref, U_i, Lk_i,
            p_i,
            params,
            fixed_mask,
            True,
        )
        return (
            loss_i,
            metrics_i['eJ'],
            metrics_i['R_norm'],
            metrics_i['f_int_norm'],
            metrics_i['f_ext_norm'],
            metrics_i['area_ref'],
        )

    loss_vec, eJ_vec, Rn_vec, fint_vec, fext_vec, area_vec = jax.vmap(_single)(
        U_constrained, L_k_pred_b, p_batch
    )

    # Aggregate physics residual loss
    # Residual aggregation with optional per-sample weighting to avoid fighting anchors
    has_U_anchor = batch_adapted.get("has_U_anchor", jnp.ones(U_pred_b.shape[0]))
    res_anchor_scale = float(loss_weights.get("w_res_anchor_scale", 1.0)) if isinstance(loss_weights, dict) else 1.0
    res_non_anchor_only = bool(loss_weights.get("res_on_non_anchor_only", False)) if isinstance(loss_weights, dict) else False

    if res_non_anchor_only:
        sample_w = 1.0 - has_U_anchor
    else:
        sample_w = has_U_anchor * res_anchor_scale + (1.0 - has_U_anchor)
    denom = jnp.maximum(jnp.sum(sample_w), 1.0)
    loss_residual = jnp.sum(loss_vec * sample_w) / denom

    # Barrier loss (per sample on eJ)
    def _barrier(eJ):
        return barrier_ej_loss(eJ, eJ_min=barrier_config['eJ_min'], eJ_max=barrier_config['eJ_max'], softness=barrier_config.get('softness', 50.0))
    loss_barrier = jnp.mean(jax.vmap(_barrier)(eJ_vec))

    # Anchor losses
    has_U_anchor = batch_adapted.get("has_U_anchor", jnp.ones(U_pred_b.shape[0]))
    has_Lk_anchor = batch_adapted.get("has_Lk_anchor", jnp.ones(L_k_pred_b.shape[0]))
    U_ref = batch_adapted.get("U_ref", jnp.zeros_like(U_pred_b))
    Lk_ref = batch_adapted.get("L_k_ref", jnp.zeros_like(L_k_pred_b))

    # Training U anchor loss (supports Huber + axis weights via weights dict)
    u_huber_delta = loss_weights.get("u_huber_delta", 0.0) if isinstance(loss_weights, dict) else 0.0
    u_axis_w = loss_weights.get("u_axis_weights", None) if isinstance(loss_weights, dict) else None
    loss_U_anchor = anchor_u_loss(
        U_pred_b, U_ref, bc_mask, has_U_anchor,
        huber_delta=u_huber_delta,
        axis_weights=jnp.asarray(u_axis_w) if u_axis_w is not None else None,
    )
    # L2-based MSE for RMSE metric
    loss_U_mse = anchor_u_loss(U_pred_b, U_ref, bc_mask, has_U_anchor, huber_delta=0.0)

    # -------------------------------
    # Lk loss (align with 4.2 semantics)
    # -------------------------------
    # Working copies
    Lk_pred_use = L_k_pred
    Lk_ref_use = Lk_ref

    # Aggregation branches
    # Compute flat per-anchor loss via vmap (branchless)
    B = Lk_pred_use.shape[0]
    has_b = has_Lk_anchor
    num_valid = jnp.maximum(jnp.sum(has_b), 1.0)

    def _flat_loss_for(P, R, use, mu_i, sd_i):
        # P, R: (E,), use: scalar, mu_i/sd_i: (1,) or (1,)
        # z-score if requested
        Pn = (P - mu_i) / sd_i
        Rn = (R - mu_i) / sd_i
        mse = jnp.mean((Pn - Rn) ** 2)
        return jnp.where(use > 0.5, mse, 0.0)

    # Per-anchor stats (prefer provided mu/sigma; else compute from R)
    mu_i = batch_adapted.get("Lk_mu", None)
    sd_i = batch_adapted.get("Lk_sigma", None)
    if (mu_i is None) or (sd_i is None):
        raise ValueError("Per-anchor stats Lk_mu and Lk_sigma must be provided in batch_data for flat loss.")

    losses_flat = jax.vmap(_flat_loss_for)(
        Lk_pred_use, Lk_ref_use, has_b, mu_i.squeeze(-1), sd_i.squeeze(-1)
    )
    L_Lk_flat = jnp.sum(losses_flat) / num_valid
    loss_Lk_anchor = L_Lk_flat

    U_RMSE = jnp.sqrt(jnp.maximum(loss_U_mse, 0.0))
    Lk_RMSE = jnp.sqrt(jnp.maximum(loss_Lk_anchor, 0.0))

    total_loss = (
        loss_weights["w_res"] * loss_residual +
        loss_weights["w_barrier"] * loss_barrier +
        loss_weights["w_U"] * loss_U_anchor +
        loss_weights["w_Lk"] * loss_Lk_anchor
    )

    # eJ stats for monitoring
    ej_min = jnp.min(eJ_vec) if eJ_vec.size > 0 else 0.0
    ej_max = jnp.max(eJ_vec) if eJ_vec.size > 0 else 0.0
    ej_mean = jnp.mean(eJ_vec) if eJ_vec.size > 0 else 0.0
    ej_std = jnp.std(eJ_vec) if eJ_vec.size > 0 else 0.0
    ej_viol = jnp.sum((eJ_vec < barrier_config['eJ_min']) | (eJ_vec > barrier_config['eJ_max'])) if eJ_vec.size > 0 else 0

    metrics = {
        "first_lk_pred": L_k_pred[0, 0],
        "loss_total": total_loss,
        "loss_residual": loss_residual,
        "loss_barrier": loss_barrier,
        "loss_U_anchor": loss_U_anchor,
        "loss_Lk_anchor": loss_Lk_anchor,
        "U_RMSE": U_RMSE,
        "Lk_RMSE": Lk_RMSE,
        "eJ_min": ej_min,
        "eJ_max": ej_max,
        "eJ_mean": ej_mean,
        "R_norm_mean": jnp.mean(Rn_vec),
        # For TrainingMonitor compatibility
        "eJ_stats": {
            "min": ej_min,
            "max": ej_max,
            "mean": ej_mean,
            "std": ej_std,
            "violations": ej_viol,
        },
    }

    return total_loss, metrics


def ensure_native_fast_initialized(static_data: Dict[str, Any]):
    """Prepare and cache native fast JIT function outside JIT context.

    Avoids Tracer→NumPy conversion during JIT tracing.
    """
    if "_native_static" in static_data and "_native_batched_fn" in static_data:
        return

    # Extract minimal fields
    X_ref = static_data["X_ref"]
    elems_by_type = static_data["elems_by_type"]
    fixed_mask = static_data.get("fixed_mask", jnp.zeros((X_ref.shape[0],), dtype=bool))
    params = static_data["params"]

    # Extract faces from surfaces
    surfaces = static_data.get("surfaces")
    if surfaces is None:
        faces = static_data.get("surfaces_faces", jnp.zeros((0, 4), dtype=jnp.int32))
    else:
        surface_name = list(surfaces.keys())[0]
        surface_data = surfaces[surface_name]
        if isinstance(surface_data, dict):
            main_type = list(surface_data.keys())[0]
            faces = surface_data[main_type]
        else:
            raise ValueError(f"Unexpected surface format: {type(surface_data)}")

    native_static = preprocess_native_static(
        {k: np.array(v) for k, v in elems_by_type.items()}, np.array(faces)
    )
    static_data["_native_static"] = native_static

    def _batched(U_b, Lk_b, p_b):
        def _single(U_i, Lk_i, p_i):
            loss_i, metrics_i = residual_loss_native_fast(
                native_static,
                X_ref, U_i, Lk_i,
                p_i,
                params,
                fixed_mask,
                True,
            )
            return (
                loss_i,
                metrics_i['eJ'],
                metrics_i['R_norm'],
                metrics_i['f_int_norm'],
                metrics_i['f_ext_norm'],
                metrics_i['area_ref'],
            )
        return jax.vmap(_single)(U_b, Lk_b, p_b)

    static_data["_native_batched_fn"] = jax.jit(_batched)
    
# Backward compatibility wrapper (pass-through all weights)
def compute_total_loss(
    U_pred: jnp.ndarray,
    Lk_pred: jnp.ndarray,  # Match original parameter name
    batch_data: Dict,
    static_data: Dict,
    weights: Dict[str, float] = None,  # Match original parameter name
    surface_name: str = "PressureLoad1",
    barrier_range: Tuple[float, float] = (0.5, 2.0),
    **kwargs
) -> Tuple[float, Dict[str, float]]:
    """Backward-compatible wrapper for existing training code.
    
    This function maintains compatibility with the existing training system
    while using the native JAX physics implementation under the hood.
    """
    # Pass-through all incoming weights; only set sane defaults if missing
    loss_weights = dict(weights or {})
    loss_weights.setdefault("w_res", 1.0)
    loss_weights.setdefault("w_barrier", 0.001)
    loss_weights.setdefault("w_U", 0.1)
    loss_weights.setdefault("w_Lk", 0.1)
    
    # Barrier configuration (allow overriding softness from weights if provided)
    barrier_config = {
        "eJ_min": barrier_range[0],
        "eJ_max": barrier_range[1],
        "softness": float(loss_weights.get("barrier_softness", 50.0)),
    }

    return compute_loss_with_adapter(
        U_pred, Lk_pred, batch_data, static_data,
        loss_weights, barrier_config,
    )


if __name__ == "__main__":
    print("🧪 Testing training adapter for native JAX...")
    
    # Create mock data similar to training system
    N, E, B = 4, 1, 2
    
    static_data = {
        "X_ref": jnp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=jnp.float32),
        "elems_by_type": {"hex8": jnp.array([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=jnp.int32)},
        "surfaces": {"PressureLoad1": {"quad4": jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)}},
        "fixed_mask": jnp.zeros((N, 3)),
        "params": {"c_10": 1.0, "k_bulk": 1000.0},
    }
    
    batch_data = {
        "p_ext": jnp.array([0.1, 0.2]),
        "has_U_anchor": jnp.ones(B),
        "has_Lk_anchor": jnp.ones(B),
    }
    
    U_pred = jnp.ones((B, N, 3)) * 0.1
    L_k_pred = jnp.ones((B, E)) * 1.0
    
    # Test adapter
    total_loss, metrics = compute_total_loss(
        U_pred, L_k_pred, batch_data, static_data
    )
    
    print(f"✅ Training adapter test successful!")
    print(f"   Total loss: {total_loss:.6f}")
    print(f"   Available metrics: {list(metrics.keys())}")
    print("🎉 Ready to integrate with training system!")
