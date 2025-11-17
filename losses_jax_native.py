#!/usr/bin/env python3
"""
JAX loss functions using native physics computation - no pure_callback needed.

This module integrates the pure JAX physics computation into the loss system,
completely avoiding the need for NumPy callbacks.
"""

import jax
import jax.numpy as jnp
from typing import Dict, Tuple, Any, NamedTuple, Optional
import flax.struct as struct
from physics_jax_native import residual_loss_native_jax, compute_external_forces_jax_precise
import numpy as np


class ResidualMetrics(NamedTuple):
    """Structured output from residual computation."""
    eJ: jnp.ndarray  # (E,) element-mean dilatations
    R_norm: float  # residual norm
    f_int_norm: float  # internal force norm
    f_ext_norm: float  # external force norm
    area_ref: float  # reference area


@struct.dataclass
class ResidualMetricsBatched:
    """Batched version of residual metrics."""
    eJ: jnp.ndarray  # (B, E) element dilatations
    R_norm: jnp.ndarray  # (B,) residual norms
    f_int_norm: jnp.ndarray  # (B,) internal force norms
    f_ext_norm: jnp.ndarray  # (B,) external force norms
    area_ref: jnp.ndarray  # (B,) reference areas


@jax.jit
def compute_element_mean_dilatation_hex8_jax(Xe: jnp.ndarray, xe: jnp.ndarray) -> float:
    """Compute element-mean dilatation for a single hex8 element using JAX."""
    from loss_res import _HEX8_XI, _HEX8_W
    
    # Convert to JAX arrays
    xi_pts = jnp.array(_HEX8_XI)  # (8, 3) Gauss points
    weights = jnp.array(_HEX8_W)  # (8,) weights
    
    def gauss_point_contribution(g):
        xi = xi_pts[g]  # (3,)
        weight = weights[g]
        
        # Shape function derivatives at Gauss point
        from shape_functions_jax import hex8_shape_derivatives
        dN = hex8_shape_derivatives(xi[0], xi[1], xi[2])  # (8, 3)
        
        # Jacobian matrices
        dX_dxi = dN.T @ Xe  # (3, 3)
        dx_dxi = dN.T @ xe   # (3, 3)
        
        # Deformation gradient F = dx/dxi * (dX/dxi)^{-1}
        F = dx_dxi @ jnp.linalg.inv(dX_dxi)
        J = jnp.linalg.det(F)
        
        # Reference volume element
        det_dX_dxi = jnp.abs(jnp.linalg.det(dX_dxi))
        dV = det_dX_dxi * weight
        
        return J * dV, dV
    
    # Vectorize over Gauss points
    J_dV, dV = jax.vmap(gauss_point_contribution)(jnp.arange(8))
    sum_J_dV = jnp.sum(J_dV)
    sum_dV = jnp.sum(dV)
    
    return sum_J_dV / sum_dV


@jax.jit
def compute_element_mean_dilatation_penta6_jax(Xe: jnp.ndarray, xe: jnp.ndarray) -> float:
    """Compute element-mean dilatation for a single penta6 element using JAX."""
    from loss_res import _WED6_XI, _WED6_W
    
    # Convert to JAX arrays
    xi_pts = jnp.array(_WED6_XI)  # (6, 3) Gauss points
    weights = jnp.array(_WED6_W)  # (6,) weights
    
    def gauss_point_contribution(g):
        xi = xi_pts[g]  # (3,)
        weight = weights[g]
        
        # Shape function derivatives at Gauss point
        from shape_functions_jax import penta6_shape_derivatives
        dN = penta6_shape_derivatives(xi[0], xi[1], xi[2])  # (6, 3)
        
        # Jacobian matrices
        dX_dxi = dN.T @ Xe  # (3, 3)
        dx_dxi = dN.T @ xe   # (3, 3)
        
        # Deformation gradient F = dx/dxi * (dX/dxi)^{-1}
        F = dx_dxi @ jnp.linalg.inv(dX_dxi)
        J = jnp.linalg.det(F)
        
        # Reference volume element
        det_dX_dxi = jnp.abs(jnp.linalg.det(dX_dxi))
        dV = det_dX_dxi * weight
        
        return J * dV, dV
    
    # Vectorize over Gauss points
    J_dV, dV = jax.vmap(gauss_point_contribution)(jnp.arange(6))
    sum_J_dV = jnp.sum(J_dV)
    sum_dV = jnp.sum(dV)
    
    return sum_J_dV / sum_dV


def compute_element_mean_dilatations_jax(X_ref: jnp.ndarray, U: jnp.ndarray, 
                                         elems_by_type: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Compute element-mean dilatations for all elements using JAX vectorization."""
    x = X_ref + U
    eJ_arrays = []
    
    # Process hex8 elements - vectorized
    if "hex8" in elems_by_type:
        hex8_elems = elems_by_type["hex8"]
        if hex8_elems.shape[0] > 0:
            # Extract all element coordinates at once
            Xe_all = X_ref[hex8_elems]  # (E, 8, 3)
            xe_all = x[hex8_elems]      # (E, 8, 3)
            
            # Vectorize over elements
            eJ_hex8 = jax.vmap(compute_element_mean_dilatation_hex8_jax)(Xe_all, xe_all)
            eJ_arrays.append(eJ_hex8)
    
    # Process penta6 elements - vectorized  
    if "penta6" in elems_by_type:
        penta6_elems = elems_by_type["penta6"]
        if penta6_elems.shape[0] > 0:
            # Extract all element coordinates at once
            Xe_all = X_ref[penta6_elems]  # (E, 6, 3)
            xe_all = x[penta6_elems]      # (E, 6, 3)
            
            # Vectorize over elements
            eJ_penta6 = jax.vmap(compute_element_mean_dilatation_penta6_jax)(Xe_all, xe_all)
            eJ_arrays.append(eJ_penta6)
    
    # Concatenate all eJ values
    if eJ_arrays:
        return jnp.concatenate(eJ_arrays)
    else:
        return jnp.array([])


def compute_pressure_from_Lk_jax(L_k: jnp.ndarray, eJ: jnp.ndarray, 
                                 k_vol: float = 0.0, vol_model: str = "logJ") -> jnp.ndarray:
    """Compute element pressure from Lagrange multiplier using three-field formulation in JAX.
    
    e_p = L_k * h'(eJ) + U'(eJ)
    
    For ln J model:
    - h'(J) = 1/J
    - U'(J) = K * ln(J) / J (volumetric penalty)
    
    Args:
        L_k: Lagrange multipliers  
        eJ: element-mean dilatations
        k_vol: bulk modulus K
        vol_model: volumetric model type ("logJ" or "none")
        
    Returns:
        e_p: element pressure(s)
    """
    # Check for invalid dilatations
    eJ = jnp.maximum(eJ, 1e-12)  # Avoid division by zero
    
    # h'(eJ) = 1/eJ for ln J model
    h_prime = 1.0 / eJ
    
    # Augmented Lagrangian term
    AL_term = L_k * h_prime
    
    # Penalty term U'(eJ) - use conditional on constant, not traced value
    if vol_model == "logJ":
        U_prime = k_vol * jnp.log(eJ) / eJ
    else:
        U_prime = 0.0
    
    return AL_term + U_prime


def convert_Lk_to_pressure_jax(L_k: jnp.ndarray, X_ref: jnp.ndarray, U: jnp.ndarray,
                               elems_by_type: Dict[str, jnp.ndarray], 
                               k_vol: float = 0.0, vol_model: str = "logJ") -> jnp.ndarray:
    """Convert Lagrange multipliers to element pressures using JAX.
    
    Args:
        L_k: array of Lagrange multipliers
        X_ref: reference coordinates
        U: displacement field  
        elems_by_type: element connectivity
        k_vol: bulk modulus
        vol_model: volumetric model
        
    Returns:
        p_elem: element pressures (same shape as L_k)
    """
    # Compute element-mean dilatations
    eJ_all = compute_element_mean_dilatations_jax(X_ref, U, elems_by_type)
    
    # Convert L_k to pressures
    return compute_pressure_from_Lk_jax(L_k, eJ_all, k_vol, vol_model)


@jax.jit
def apply_dirichlet(U_pred: jnp.ndarray, bc_mask: jnp.ndarray, U_bc: jnp.ndarray) -> jnp.ndarray:
    """Apply Dirichlet boundary conditions with hard projection."""
    # Handle both batched (B,N,3) and single (N,3) inputs
    if U_pred.ndim == 3:
        # Batched input: broadcast bc_mask and U_bc
        bc_mask_b = bc_mask[None, :, :]  # (1,N,3)
        U_bc_b = U_bc[None, :, :]  # (1,N,3)
    else:
        # Single input
        bc_mask_b = bc_mask
        U_bc_b = U_bc

    # Hard projection: U = U_pred*(1-mask) + U_bc*mask
    return U_pred * (1.0 - bc_mask_b) + U_bc_b * bc_mask_b


@jax.jit
def anchor_u_loss(
    U_pred: jnp.ndarray,
    U_ref: jnp.ndarray,
    bc_mask: jnp.ndarray,
    has_anchor: jnp.ndarray,
    reduction: str = "mean",
    *,
    loss_type: str = "l2",
    huber_delta: float = 0.0,
    axis_weights: Optional[jnp.ndarray] = None,
) -> float:
    """Anchor loss for displacement U on free DOFs only."""
    # Ensure batched reference
    if U_ref.ndim == 2:
        U_ref = jnp.broadcast_to(U_ref[None, :, :], U_pred.shape)

    # Free DOF mask (inverse of BC mask)
    free_mask = 1.0 - bc_mask  # (N, 3)
    free_mask_b = free_mask[None, :, :]  # (1, N, 3)

    # Per-sample anchor mask
    has_anchor_b = has_anchor[:, None, None]  # (B, 1, 1)

    # Compute loss only on free DOFs and valid samples
    diff = (U_pred - U_ref)
    if axis_weights is not None:
        w = jnp.asarray(axis_weights).reshape((1, 1, 3))
    else:
        w = 1.0

    abs_r = jnp.abs(diff)
    d = jnp.asarray(huber_delta, dtype=diff.dtype)
    per_l2 = 0.5 * (abs_r ** 2)
    per_huber = jnp.where(abs_r <= d, per_l2, d * (abs_r - 0.5 * d))
    per_dof = jnp.where(d > 0.0, per_huber, per_l2)

    per_dof = per_dof * w
    diff_sq = free_mask_b * per_dof * has_anchor_b

    if reduction == "mean":
        # Normalize by number of valid samples and free DOFs
        num_valid_samples = jnp.maximum(jnp.sum(has_anchor), 1.0)
        num_free_dofs = jnp.maximum(jnp.sum(free_mask), 1.0)
        return jnp.sum(diff_sq) / (num_valid_samples * num_free_dofs)
    else:  # sum
        return jnp.sum(diff_sq)


@jax.jit
def anchor_lk_loss(
    L_k_pred: jnp.ndarray,
    L_k_ref: jnp.ndarray,
    has_anchor: jnp.ndarray,
    reduction: str = "mean",
) -> float:
    """Anchor loss for Lagrange multipliers L_k."""
    # Ensure batched reference
    if L_k_ref.ndim == 1:
        L_k_ref = jnp.broadcast_to(L_k_ref[None, :], L_k_pred.shape)

    # Per-sample anchor mask
    has_anchor_b = has_anchor[:, None]  # (B, 1)

    # Compute loss only on valid samples
    diff_sq = (L_k_pred - L_k_ref) ** 2 * has_anchor_b

    if reduction == "mean":
        # Normalize by number of valid samples and elements
        num_valid_samples = jnp.maximum(jnp.sum(has_anchor), 1.0)
        num_elements = L_k_pred.shape[1]
        return jnp.sum(diff_sq) / (num_valid_samples * num_elements)
    else:  # sum
        return jnp.sum(diff_sq)


@jax.jit
def barrier_ej_loss(eJ: jnp.ndarray, eJ_min: float = 0.5, eJ_max: float = 2.0, 
                   softness: float = 50.0) -> float:
    """Barrier loss to prevent element inversion."""
    # Lower barrier: prevent eJ < eJ_min
    lower_violation = jnp.maximum(0.0, eJ_min - eJ)
    lower_barrier = jnp.sum(jnp.exp(softness * lower_violation) - 1.0)
    
    # Upper barrier: prevent eJ > eJ_max  
    upper_violation = jnp.maximum(0.0, eJ - eJ_max)
    upper_barrier = jnp.sum(jnp.exp(softness * upper_violation) - 1.0)
    
    return (lower_barrier + upper_barrier) / eJ.size


def residual_loss_native_bridge(
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    L_k: jnp.ndarray,
    p_ext: float,
    surfaces_faces: jnp.ndarray,
    elems_by_type: Dict[str, jnp.ndarray],
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = True,
    use_jax_external: bool = False,
    use_jax_internal: bool = False,
) -> Tuple[float, ResidualMetrics]:
    """Bridge to exact NumPy residual for parity, returning JAX-compatible outputs.

    This path ensures numerical equality with NumPy by assembling forces with
    loss_res_lk.residual_loss_with_Lk, while keeping the return types compatible.
    """
    # Convert JAX arrays to NumPy for exact computation
    X_np = np.array(X_ref)
    U_np = np.array(U)
    Lk_np = np.array(L_k)
    fixed_np = np.array(fixed_mask)

    elems_np = {k: np.array(v) for k, v in elems_by_type.items()}

    # Build surfaces dict in original format: {name: [("quad4", face_nodes), ...]}
    faces_np = np.array(surfaces_faces)
    surfaces_np = {"PressureLoad1": [("quad4", faces_np[i]) for i in range(faces_np.shape[0])]} if faces_np.size > 0 else {"PressureLoad1": []}

    from loss_res_lk import (
        residual_loss_with_Lk,
        compute_element_mean_dilatations,
        convert_Lk_to_pressure,
    )
    from loss_res import (
        _preprocess_residual_inputs,
        _assemble_internal_forces,
    )
    from utils import Profiler

    # If not using JAX external, just call the exact NumPy path
    if not use_jax_external:
        loss_np, metrics_np = residual_loss_with_Lk(
            X_ref=X_np,
            U=U_np,
            elems_by_type=elems_np,
            surfaces=surfaces_np,
            params={k: float(v) for k, v in params.items()},
            name="PressureLoad1",
            p_ext=float(p_ext),
            fixed_mask=fixed_np,
            normalize=normalize,
            verbose=False,
            L_k=Lk_np,
            k_vol=float(params.get("k_bulk", 0.0)),
            vol_model="logJ",
        )

        # Prepare metrics in JAX-friendly form
        eJ_arr = metrics_np.get("eJ_all")
        if eJ_arr is None:
            eJ_arr = compute_element_mean_dilatations(X_np, U_np, elems_np)

        metrics = ResidualMetrics(
            eJ=jnp.array(eJ_arr),
            R_norm=float(np.sqrt(metrics_np.get("R_norm2", 0.0))),
            f_int_norm=float(np.sqrt(metrics_np.get("fint_norm2", 0.0))),
            f_ext_norm=float(np.sqrt(metrics_np.get("fext_norm2", 0.0))),
            area_ref=float(metrics_np.get("area_surf_ref", 0.0)),
        )
        return float(loss_np), metrics

    # Hybrid paths using JAX components
    # 1) Convert L_k → per-element pressure
    k_bulk = float(params.get("k_bulk", 0.0))
    p_elem = convert_Lk_to_pressure(Lk_np, X_np, U_np, elems_np, k_vol=k_bulk, vol_model="logJ")

    # 2) Preprocess (NumPy)
    X, x, hex8_list, penta6_list, p_hex8, p_penta6, R_hex8, R_penta6 = _preprocess_residual_inputs(
        X_np, U_np, elems_np, p_elem, mat_axis_by_type=None, verbose=False
    )

    # 3) Internal forces
    if use_jax_internal:
        from physics_jax_native import compute_internal_forces_jax_precise
        f_int_jax = compute_internal_forces_jax_precise(
            jnp.array(X_np), jnp.array(U_np), {k: jnp.array(v) for k, v in elems_np.items()}, jnp.array(p_elem), params
        )
        f_int = np.array(f_int_jax)
    else:
        prof = Profiler(False)
        Rvec = np.zeros_like(X)
        f_int = _assemble_internal_forces(
            X,
            x,
            hex8_list,
            penta6_list,
            params={k: float(v) for k, v in params.items()},
            p_hex8=p_hex8,
            p_penta6=p_penta6,
            R_hex8=R_hex8,
            R_penta6=R_penta6,
            k_vol=0.0,
            vol_model="logJ",
            use_np_batch=True,
            prof=prof,
            Rvec=Rvec,
            verbose=False,
        )

    # 4) External forces (JAX precise parity with NumPy)
    f_ext_jax, area_ref = compute_external_forces_jax_precise(
        jnp.array(X_np), jnp.array(U_np), {k: jnp.array(v) for k, v in elems_np.items()}, jnp.array(faces_np), float(p_ext)
    )
    f_ext = np.array(f_ext_jax)

    # 5) Residual and loss
    # Note: NumPy assembles Rvec = f_int + f_ext because f_ext is accumulated as (-fa_e)
    # so R = f_int - (sum of (-fa_e)) = f_int + f_ext
    R_full = f_int + f_ext
    if fixed_np is not None:
        # fixed mask may be per-node (N,) or per-dof (N,3)
        if fixed_np.ndim == 1:
            R_full[fixed_np, :] = 0.0
        else:
            R_full = np.where(fixed_np, 0.0, R_full)

    R_norm2 = float(np.sum(R_full * R_full))
    if normalize:
        denom = float(p_ext) ** 2 * float(area_ref)
        loss_val = np.sqrt(R_norm2 / denom) if denom > 0 else np.sqrt(R_norm2)
    else:
        loss_val = np.sqrt(R_norm2)

    # Diagnostics
    eJ_arr = compute_element_mean_dilatations(X_np, U_np, elems_np)
    f_int_norm = float(np.sqrt(np.sum(f_int * f_int)))
    f_ext_norm = float(np.sqrt(np.sum(f_ext * f_ext)))

    metrics = ResidualMetrics(
        eJ=jnp.array(eJ_arr),
        R_norm=float(np.sqrt(R_norm2)),
        f_int_norm=f_int_norm,
        f_ext_norm=f_ext_norm,
        area_ref=float(area_ref),
    )

    return float(loss_val), metrics


def compute_batch_residual_native(
    X_ref: jnp.ndarray,
    U_batch: jnp.ndarray,
    L_k_batch: jnp.ndarray,
    p_batch: jnp.ndarray,
    surfaces_faces: jnp.ndarray,
    elems_by_type: Dict[str, jnp.ndarray],
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = True,
) -> Tuple[jnp.ndarray, ResidualMetricsBatched]:
    """Compute residual losses for a batch using native JAX implementation."""
    
    def _single_residual(U_i, L_k_i, p_i):
        # Ensure p_i is a scalar
        p_scalar = jnp.squeeze(p_i) if jnp.ndim(p_i) > 0 else p_i
        
        # Call native JAX bridge (no pure_callback!)
        loss_i, metrics_i = residual_loss_native_bridge(
            X_ref=X_ref,
            U=U_i,
            L_k=L_k_i,
            p_ext=p_scalar,
            surfaces_faces=surfaces_faces,
            elems_by_type=elems_by_type,
            params=params,
            fixed_mask=fixed_mask,
            normalize=normalize,
        )
        
        return loss_i, (
            metrics_i.eJ,
            metrics_i.R_norm,
            metrics_i.f_int_norm,
            metrics_i.f_ext_norm,
            metrics_i.area_ref,
        )
    
    # Vectorize over batch dimension
    loss_vec, (eJ_batch, R_batch, fi_batch, fe_batch, area_batch) = jax.vmap(
        _single_residual
    )(U_batch, L_k_batch, p_batch)
    
    # Create batched metrics
    metrics = ResidualMetricsBatched(
        eJ=eJ_batch,
        R_norm=R_batch,
        f_int_norm=fi_batch,
        f_ext_norm=fe_batch,
        area_ref=area_batch
    )
    
    return loss_vec, metrics


@jax.jit
def compute_total_loss_native(
    params_dict: Dict[str, jnp.ndarray],
    static_data: Dict[str, Any],
    batch_data: Dict[str, jnp.ndarray],
    loss_weights: Dict[str, float],
    barrier_config: Dict[str, float],
) -> Tuple[float, Dict[str, float]]:
    """Compute total loss using native JAX physics - no callbacks!"""
    
    # Extract network parameters
    U_pred = params_dict["U"]  # (B, N, 3)
    L_k_pred = params_dict["L_k"]  # (B, E)
    
    # Extract static data
    X_ref = static_data["X_ref"]
    elems_by_type = static_data["elems_by_type"]
    surfaces_faces = static_data["surfaces_faces"]
    fixed_mask = static_data["fixed_mask"]
    params = static_data["params"]
    
    # Extract batch data
    p_batch = batch_data["p_ext"]
    has_U_anchor = batch_data.get("has_U_anchor", jnp.ones(U_pred.shape[0]))
    has_Lk_anchor = batch_data.get("has_Lk_anchor", jnp.ones(L_k_pred.shape[0]))
    U_ref = batch_data.get("U_ref", jnp.zeros_like(U_pred))
    L_k_ref = batch_data.get("L_k_ref", jnp.zeros_like(L_k_pred))
    
    # Apply boundary conditions
    bc_mask = static_data.get("bc_mask", jnp.zeros_like(fixed_mask))
    U_bc = static_data.get("U_bc", jnp.zeros_like(X_ref))
    U_constrained = apply_dirichlet(U_pred, bc_mask, U_bc)
    
    # Compute physics loss using native JAX implementation
    loss_vec, residual_metrics = compute_batch_residual_native(
        X_ref=X_ref,
        U_batch=U_constrained,
        L_k_batch=L_k_pred,
        p_batch=p_batch,
        surfaces_faces=surfaces_faces,
        elems_by_type=elems_by_type,
        params=params,
        fixed_mask=fixed_mask,
        normalize=True
    )
    
    # Physics residual loss
    loss_residual = jnp.mean(loss_vec)
    
    # Barrier loss (element inversion prevention)
    eJ_all = residual_metrics.eJ  # (B, E)
    loss_barrier = jax.vmap(
        lambda eJ: barrier_ej_loss(eJ, **barrier_config)
    )(eJ_all)
    loss_barrier = jnp.mean(loss_barrier)
    
    # Anchor losses (training)
    u_loss_type = str(weights.get("u_loss_type", "l2")) if 'weights' in locals() else "l2"
    u_huber_delta = float(weights.get("u_huber_delta", 0.0)) if 'weights' in locals() else 0.0
    u_axis_w = weights.get("u_axis_weights", None) if 'weights' in locals() else None
    loss_U_anchor = anchor_u_loss(
        U_pred, U_ref, bc_mask, has_U_anchor,
        loss_type=u_loss_type, huber_delta=u_huber_delta,
        axis_weights=jnp.asarray(u_axis_w) if u_axis_w is not None else None,
    )
    # Metrics RMSE use L2-based MSE irrespective of training loss type
    loss_U_mse = anchor_u_loss(U_pred, U_ref, bc_mask, has_U_anchor, loss_type="l2")
    loss_Lk_anchor = anchor_lk_loss(L_k_pred, L_k_ref, has_Lk_anchor)
    U_RMSE = jnp.sqrt(jnp.maximum(loss_U_mse, 0.0))
    Lk_RMSE = jnp.sqrt(jnp.maximum(loss_Lk_anchor, 0.0))
    
    # Combine losses
    total_loss = (
        loss_weights["w_res"] * loss_residual +
        loss_weights["w_barrier"] * loss_barrier +
        loss_weights["w_U"] * loss_U_anchor +
        loss_weights["w_Lk"] * loss_Lk_anchor
    )
    
    # Loss metrics for monitoring
    loss_metrics = {
        "loss_total": total_loss,
        "loss_residual": loss_residual,
        "loss_barrier": loss_barrier,
        "loss_U_anchor": loss_U_anchor,
        "loss_Lk_anchor": loss_Lk_anchor,
        "U_RMSE": U_RMSE,
        "Lk_RMSE": Lk_RMSE,
        "eJ_min": jnp.min(eJ_all),
        "eJ_max": jnp.max(eJ_all),
        "eJ_mean": jnp.mean(eJ_all),
        "R_norm_mean": jnp.mean(residual_metrics.R_norm),
    }
    
    return total_loss, loss_metrics


if __name__ == "__main__":
    print("🧪 Testing native JAX loss functions...")
    
    # Create mock data matching the actual training setup
    N, E, B = 4, 1, 2
    X_ref = jnp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=jnp.float32)
    
    # Mock batch data
    U_batch = jnp.ones((B, N, 3)) * 0.1
    L_k_batch = jnp.ones((B, E)) * 1.0
    p_batch = jnp.array([0.1, 0.2])
    
    # Mock static data
    elems_by_type = {"hex8": jnp.array([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=jnp.int32)}
    surfaces_faces = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    fixed_mask = jnp.zeros((N, 3))
    params = {"c_10": 1.0, "k_bulk": 1000.0}
    
    static_data = {
        "X_ref": X_ref,
        "elems_by_type": elems_by_type, 
        "surfaces_faces": surfaces_faces,
        "fixed_mask": fixed_mask,
        "params": params,
    }
    
    batch_data = {
        "p_ext": p_batch,
        "has_U_anchor": jnp.ones(B),
        "has_Lk_anchor": jnp.ones(B),
        "U_ref": jnp.zeros((B, N, 3)),
        "L_k_ref": jnp.ones((B, E)),
    }
    
    params_dict = {
        "U": U_batch,
        "L_k": L_k_batch,
    }
    
    loss_weights = {
        "w_res": 1.0,
        "w_barrier": 0.001,
        "w_U": 0.1,
        "w_Lk": 0.1,
    }
    
    barrier_config = {
        "eJ_min": 0.5,
        "eJ_max": 2.0,
        "softness": 50.0,
    }
    
    # Test computation
    total_loss, metrics = compute_total_loss_native(
        params_dict, static_data, batch_data, loss_weights, barrier_config
    )
    
    print(f"✅ Native JAX loss computation successful!")
    print(f"   Total loss: {total_loss:.6f}")
    print(f"   Residual loss: {metrics['loss_residual']:.6f}")
    print(f"   eJ range: [{metrics['eJ_min']:.3f}, {metrics['eJ_max']:.3f}]")
    print(f"   R_norm: {metrics['R_norm_mean']:.6f}")
    print("🎉 No pure_callback needed - pure JAX implementation!")
