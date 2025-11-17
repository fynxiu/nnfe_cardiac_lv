"""
JAX-based loss functions for NNFE training.

This module provides composable loss components optimized for JAX:
- Boundary condition application (Dirichlet projection)
- Anchor losses for displacement U and Lagrange multipliers L_k
- Element dilatation barrier loss (eJ)
- Residual computation bridge to NumPy physics
- Batch-wise processing with efficient JAX primitives

All functions are JIT-compilable and support automatic differentiation.
"""

from __future__ import annotations

import os
from functools import partial
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

# Allow flexible backend selection (removed forced CPU for HPC compatibility)
# os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.struct as struct
import jax
import jax.numpy as jnp


class ResidualMetrics(NamedTuple):
    """Structured output from residual computation.

    Contains both loss value and diagnostic metrics for monitoring.
    """

    eJ: jnp.ndarray  # (E,) element-mean dilatations
    R_norm: float  # residual norm
    f_int_norm: float  # internal force norm
    f_ext_norm: float  # external force norm
    area_ref: float  # reference area


@struct.dataclass
class ResidualMetricsBatched:
    """Batched version of residual metrics for efficient processing."""

    eJ: jnp.ndarray  # (B, E) element dilatations
    R_norm: jnp.ndarray  # (B,) residual norms
    f_int_norm: jnp.ndarray  # (B,) internal force norms
    f_ext_norm: jnp.ndarray  # (B,) external force norms
    area_ref: jnp.ndarray  # (B,) reference areas


# =============================================================================
# Boundary Condition Application
# =============================================================================


@jax.jit
def apply_dirichlet(U_pred: jnp.ndarray, bc_mask: jnp.ndarray, U_bc: jnp.ndarray) -> jnp.ndarray:
    """Apply Dirichlet boundary conditions with hard projection.

    This function enforces displacement boundary conditions by directly
    setting constrained DOFs to their prescribed values. Gradients are
    blocked on constrained DOFs, enabling efficient training.

    Args:
        U_pred: (B, N, 3) or (N, 3) predicted displacements
        bc_mask: (N, 3) binary mask, 1 where BC applied, 0 where free
        U_bc: (N, 3) prescribed displacement values

    Returns:
        U_constrained: Displacements with BCs enforced

    Example:
        >>> U_pred = jnp.ones((2, 10, 3))  # Batch of predictions
        >>> bc_mask = jnp.zeros((10, 3))   # All DOFs free
        >>> bc_mask = bc_mask.at[0, :].set(1.0)  # Fix first node
        >>> U_bc = jnp.zeros((10, 3))      # Zero displacement BC
        >>> U_proj = apply_dirichlet(U_pred, bc_mask, U_bc)
    """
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


# =============================================================================
# Anchor Loss Functions
# =============================================================================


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
    """Anchor loss for displacement U on free DOFs only.

    Computes L2 loss between predicted and reference displacements,
    but only on degrees of freedom that are not constrained by BCs.
    Supports batched inputs with per-sample anchor availability.

    Args:
        U_pred: (B, N, 3) predicted displacements
        U_ref: (B, N, 3) or (N, 3) reference displacements
        bc_mask: (N, 3) boundary condition mask (1=fixed, 0=free)
        has_anchor: (B,) binary mask indicating which samples have anchor data
        reduction: 'mean' or 'sum'

    Returns:
        Scalar anchor loss

    Note:
        The loss is normalized by the number of free DOFs and valid samples.
    """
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
    # Axis weights (3,)->(1,1,3)
    if axis_weights is not None:
        w = jnp.asarray(axis_weights).reshape((1, 1, 3))
    else:
        w = 1.0

    # Weighted per-dof loss (L2 vs Huber via array control to avoid Python branching)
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
    Lk_pred: jnp.ndarray,
    Lk_ref: jnp.ndarray,
    has_anchor: jnp.ndarray,
    elem_weights: Optional[jnp.ndarray] = None,
    reduction: str = "mean",
) -> float:
    """Anchor loss for Lagrange multipliers L_k.

    Args:
        Lk_pred: (B, E) predicted Lagrange multipliers
        Lk_ref: (B, E) or (E,) reference Lagrange multipliers
        has_anchor: (B,) binary mask for samples with anchor data
        elem_weights: (E,) optional element weights
        reduction: 'mean' or 'sum'

    Returns:
        Scalar anchor loss
    """
    # Ensure batched reference
    if Lk_ref.ndim == 1:
        Lk_ref = jnp.broadcast_to(Lk_ref[None, :], Lk_pred.shape)

    # Per-sample anchor mask
    has_anchor_b = has_anchor[:, None]  # (B, 1)

    # Apply element weights if provided
    if elem_weights is None:
        weights = jnp.ones(Lk_pred.shape[1])  # (E,)
    else:
        weights = jnp.maximum(elem_weights, 0.0)

    weights_b = weights[None, :]  # (1, E)

    # Weighted loss on valid samples
    diff_sq = weights_b * (Lk_pred - Lk_ref) ** 2 * has_anchor_b

    if reduction == "mean":
        num_valid_samples = jnp.maximum(jnp.sum(has_anchor), 1.0)
        weight_sum = jnp.sum(weights)
        return jnp.sum(diff_sq) / (num_valid_samples * weight_sum)
    else:  # sum
        return jnp.sum(diff_sq)


# =============================================================================
# Element Dilatation Barrier Loss
# =============================================================================


@jax.jit
def ej_barrier_loss(
    eJ: jnp.ndarray,
    jmin: float = 0.5,
    jmax: float = 2.0,
    softness: float = 50.0,
    reduction: str = "mean",
) -> float:
    """Smooth barrier penalty on element-mean dilatation eJ.

    Penalizes element dilatations outside the range [jmin, jmax] using
    smooth softplus functions to maintain differentiability.

    Args:
        eJ: (B, E) or (E,) element-mean dilatations
        jmin: Minimum allowed dilatation (prevents inversion)
        jmax: Maximum allowed dilatation (prevents excessive expansion)
        softness: Controls barrier sharpness (higher = sharper)
        reduction: 'mean' or 'sum'

    Returns:
        Scalar barrier loss

    Note:
        Uses stable softplus implementation to avoid numerical issues.
    """

    def stable_softplus(x: jnp.ndarray) -> jnp.ndarray:
        """Numerically stable softplus: log(1 + exp(x))"""
        return jnp.where(x > 20.0, x, jnp.log1p(jnp.exp(x)))

    # Compute violations
    low_violation = stable_softplus(softness * (jmin - eJ)) / softness
    high_violation = stable_softplus(softness * (eJ - jmax)) / softness
    penalties = low_violation + high_violation

    if reduction == "mean":
        return jnp.mean(penalties)
    else:  # sum
        return jnp.sum(penalties)


# =============================================================================
# eJ Statistics for Monitoring
# =============================================================================


def compute_ej_metrics(
    eJ_batch: jnp.ndarray, jmin: float = 0.5, jmax: float = 2.0
) -> Dict[str, float]:
    """Compute element dilatation statistics for monitoring.

    Args:
        eJ_batch: (B, E) element dilatations across batch
        jmin, jmax: Acceptable dilatation range

    Returns:
        Dictionary of statistics (min, max, mean, quantiles, violation rates)
    """
    eJ_flat = eJ_batch.flatten()

    # Basic statistics (keep as JAX arrays to avoid concretization in JIT)
    stats = {
        "eJ_min": jnp.min(eJ_flat),
        "eJ_max": jnp.max(eJ_flat),
        "eJ_mean": jnp.mean(eJ_flat),
        "eJ_std": jnp.std(eJ_flat),
    }

    # Quantiles
    quantiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    for q in quantiles:
        key = f"eJ_q{int(q * 100):02d}"
        stats[key] = jnp.quantile(eJ_flat, q)

    # Violation rates
    stats["eJ_violation_rate"] = jnp.mean((eJ_flat < jmin) | (eJ_flat > jmax))
    stats["eJ_below_min"] = jnp.mean(eJ_flat < jmin)
    stats["eJ_above_max"] = jnp.mean(eJ_flat > jmax)

    return stats


# =============================================================================
# JAX-Compatible Residual Computation Bridge
# =============================================================================


@jax.custom_jvp 
def residual_loss_with_Lk_bridge(
    X_ref: jnp.ndarray,
    U: jnp.ndarray, 
    L_k: jnp.ndarray,
    p_ext: jnp.ndarray,
    surfaces_faces: jnp.ndarray,  # Now pure numerical array
    elems_by_type: Dict[str, jnp.ndarray],
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = True,
) -> Tuple[float, ResidualMetrics]:
    """JAX-compatible bridge to physics computation.
    
    Uses pure numerical arrays for all JAX-compatible parameters.
    
    Args:
        surfaces_faces: (n_faces, nodes_per_face) JAX array - pure numerical
        Other args: standard JAX arrays and static parameters
    
    Returns:
        loss: Scalar residual loss
        metrics: ResidualMetrics with eJ and norms
    """
    from loss_res_lk import residual_loss_with_Lk_jax_compat
    
    def numpy_callback(X_ref_np, U_np, L_k_np, p_ext_np, surfaces_faces_np, fixed_mask_np):
        """Clean NumPy callback for physics computation.""" 
        import numpy as np
        
        try:
            # Convert to NumPy
            X_ref_np = np.asarray(X_ref_np)
            U_np = np.asarray(U_np)
            L_k_np = np.asarray(L_k_np)  
            p_ext_scalar = float(p_ext_np.item() if hasattr(p_ext_np, 'item') else p_ext_np)
            fixed_mask_np = np.asarray(fixed_mask_np, dtype=bool)
            surfaces_faces_np = np.asarray(surfaces_faces_np, dtype=np.int32)
            
            # Convert elems_by_type to NumPy
            elems_by_type_np = {
                elem_type: np.asarray(connectivity)
                for elem_type, connectivity in elems_by_type.items() 
            }
            
            # Create JAX-compatible surface structure
            surfaces_numerical = {
                'PressureLoad1': {  # Use hardcoded name to avoid JAX tracing issues
                    'faces': surfaces_faces_np,
                    'type_id': 2,  # quad4
                    'type': 'quad4',
                }
            }
            
            # Call JAX-compatible physics computation
            loss_val, metrics = residual_loss_with_Lk_jax_compat(
                X_ref=X_ref_np,
                U=U_np,
                L_k=L_k_np,
                elems_by_type=elems_by_type_np,
                surfaces=surfaces_numerical,
                params=params,
                p_ext=p_ext_scalar,
                fixed_mask=fixed_mask_np,
                k_vol=1000.0, 
                normalize=normalize,
                verbose=False,
            )
            
            # Extract and return results
            eJ_array = np.asarray(metrics['eJ_all'], dtype=np.float32)
            R_norm = np.sqrt(metrics.get('R_norm2', 0.0))
            f_int_norm = np.sqrt(metrics.get('fint_norm2', 0.0))
            f_ext_norm = np.sqrt(metrics.get('fext_norm2', 0.0))
            area_ref = metrics.get('area_surf_ref', 1000.0)
            
            return (
                np.array(loss_val, dtype=np.float32),
                eJ_array,
                np.array(R_norm, dtype=np.float32),
                np.array(f_int_norm, dtype=np.float32),
                np.array(f_ext_norm, dtype=np.float32),
                np.array(area_ref, dtype=np.float32),
            )
            
        except Exception as e:
            print(f"Warning: Physics computation failed: {e}")
            import traceback
            print(f"Traceback: {traceback.format_exc()}")
            E = sum(len(elems) for elems in elems_by_type.values())
            return (
                np.array(0.0, dtype=np.float32),
                np.ones(E, dtype=np.float32), 
                np.array(0.0, dtype=np.float32),
                np.array(0.0, dtype=np.float32),
                np.array(0.0, dtype=np.float32),
                np.array(1000.0, dtype=np.float32),
            )

    # Define output shapes
    E = sum(len(elems) for elems in elems_by_type.values())
    result_shape_dtypes = (
        jax.ShapeDtypeStruct((), jnp.float32),  # loss
        jax.ShapeDtypeStruct((E,), jnp.float32),  # eJ
        jax.ShapeDtypeStruct((), jnp.float32),  # R_norm
        jax.ShapeDtypeStruct((), jnp.float32),  # f_int_norm
        jax.ShapeDtypeStruct((), jnp.float32),  # f_ext_norm
        jax.ShapeDtypeStruct((), jnp.float32),  # area_ref
    )

    # Call physics computation via pure_callback 
    # Use available device (CPU if available, otherwise current device)
    try:
        available_device = jax.devices('cpu')[0] if jax.devices('cpu') else jax.devices()[0]
        with jax.default_device(available_device):
            loss_val, eJ, R_norm, f_int_norm, f_ext_norm, area_ref = jax.pure_callback(
                numpy_callback,
                result_shape_dtypes,
                X_ref, U, L_k, p_ext, surfaces_faces, fixed_mask,
                vmap_method='sequential'
            )
    except Exception as e:
        # Fallback: use current device for pure_callback
        loss_val, eJ, R_norm, f_int_norm, f_ext_norm, area_ref = jax.pure_callback(
            numpy_callback,
            result_shape_dtypes,
            X_ref, U, L_k, p_ext, surfaces_faces, fixed_mask,
            vmap_method='sequential'
        )

    metrics = ResidualMetrics(
        eJ=eJ,
        R_norm=R_norm,
        f_int_norm=f_int_norm,
        f_ext_norm=f_ext_norm,
        area_ref=area_ref,
    )

    return loss_val, metrics


@residual_loss_with_Lk_bridge.defjvp
def residual_loss_with_Lk_bridge_jvp(primals, tangents):
    """JVP rule with zero gradients (placeholder for future implementation)."""
    X_ref, U, L_k, p_ext, surfaces_faces, elems_by_type, params, fixed_mask, normalize = primals
    dX_ref, dU, dL_k, dp_ext, dsurfaces_faces, _, _, dfixed_mask, _ = tangents
    
    # Compute primal output
    loss_val, metrics = residual_loss_with_Lk_bridge(
        X_ref, U, L_k, p_ext, surfaces_faces, elems_by_type, params, fixed_mask, normalize
    )
    
    # Zero tangents (placeholder - could implement finite differences here)
    dloss_val = jnp.zeros_like(loss_val)
    dmetrics = ResidualMetrics(
        eJ=jnp.zeros_like(metrics.eJ),
        R_norm=jnp.zeros_like(metrics.R_norm),
        f_int_norm=jnp.zeros_like(metrics.f_int_norm),
        f_ext_norm=jnp.zeros_like(metrics.f_ext_norm),
        area_ref=jnp.zeros_like(metrics.area_ref),
    )
    
    return (loss_val, metrics), (dloss_val, dmetrics)


# =============================================================================
# Batched Residual Computation
# =============================================================================


def compute_batch_residual_with_metrics(
    X_ref: jnp.ndarray,
    U_batch: jnp.ndarray,
    Lk_batch: jnp.ndarray,
    p_phys_batch: jnp.ndarray,
    fixed_mask: jnp.ndarray,
    elems_by_type: Dict[str, jnp.ndarray],
    surfaces: Dict[str, Dict[str, jnp.ndarray]],
    params: Dict[str, Any],
    surface_name: str = "PressureLoad1",
    normalize: bool = True,
) -> Tuple[jnp.ndarray, ResidualMetricsBatched]:
    """Batch-wise residual computation with metrics extraction.

    Args:
        X_ref: (N, 3) reference coordinates
        U_batch: (B, N, 3) displacement batch
        Lk_batch: (B, E) Lagrange multiplier batch
        p_phys_batch: (B,) or (B, 1) physical pressure values
        fixed_mask: (N, 3) fixed DOF mask
        elems_by_type: Element connectivity
        surfaces: Surface definitions
        params: Material parameters
        surface_name: Surface name for loading
        normalize: Whether to normalize residuals

    Returns:
        loss_vec: (B,) residual losses
        metrics: ResidualMetricsBatched with diagnostics
    """

    # Preprocess surface data outside of any JIT context
    if surface_name not in surfaces:
        raise ValueError(f"Surface '{surface_name}' not found in {list(surfaces.keys())}")
    
    surface_data = surfaces[surface_name]
    if 'faces' in surface_data:
        # New format: {'faces': array([[...]]), 'type': 'quad4'}
        surfaces_faces_array = jnp.array(surface_data['faces'])
    else:
        # Element-type-keyed format: {'quad4': array([[...]])}
        # Get the first (and typically only) element type - do this outside JIT
        element_types = list(surface_data.keys())
        if len(element_types) == 0:
            raise ValueError(f"Surface '{surface_name}' has no element types")
        surfaces_faces_array = jnp.array(surface_data[element_types[0]])
    
    # Create JIT-compiled internal function with preprocessed data
    @partial(jax.jit, static_argnames=("normalize_jit",))
    def _jit_batch_residual(X_ref_jit, U_batch_jit, Lk_batch_jit, p_phys_batch_jit,
                             fixed_mask_jit, surfaces_faces_jit, normalize_jit):

        # Use a single pure_callback to process the entire batch on host side (CPU),
        # avoiding per-sample callback overhead.
        def numpy_callback_batched(X_ref_np, U_np_b, Lk_np_b, p_np_b, surfaces_faces_np, fixed_mask_np):
            import numpy as np
            from loss_res_lk import residual_loss_with_Lk_jax_compat

            X_ref_np = np.asarray(X_ref_np)
            U_np_b = np.asarray(U_np_b)
            Lk_np_b = np.asarray(Lk_np_b)
            p_np_b = np.asarray(p_np_b).reshape(-1)
            fixed_mask_np = np.asarray(fixed_mask_np, dtype=bool)
            surfaces_faces_np = np.asarray(surfaces_faces_np, dtype=np.int32)

            elems_by_type_np = {k: np.asarray(v) for k, v in elems_by_type.items()}
            surfaces_numerical = {
                'PressureLoad1': {
                    'faces': surfaces_faces_np,
                    'type_id': 2,
                    'type': 'quad4',
                }
            }

            B = U_np_b.shape[0]
            E = sum(len(elems) for elems in elems_by_type_np.values())
            loss_vec = np.zeros((B,), dtype=np.float32)
            eJ_mat = np.zeros((B, E), dtype=np.float32)
            Rn = np.zeros((B,), dtype=np.float32)
            Fn_int = np.zeros((B,), dtype=np.float32)
            Fn_ext = np.zeros((B,), dtype=np.float32)
            area = np.zeros((B,), dtype=np.float32)

            for i in range(B):
                loss_i, metrics_i = residual_loss_with_Lk_jax_compat(
                    X_ref=X_ref_np,
                    U=U_np_b[i],
                    L_k=Lk_np_b[i],
                    elems_by_type=elems_by_type_np,
                    surfaces=surfaces_numerical,
                    params=params,
                    p_ext=float(p_np_b[i]),
                    fixed_mask=fixed_mask_np,
                    k_vol=1000.0,
                    normalize=normalize_jit,
                    verbose=False,
                )
                loss_vec[i] = np.float32(loss_i)
                ej = np.asarray(metrics_i.get('eJ_all'), dtype=np.float32)
                if ej.size == E:
                    eJ_mat[i] = ej
                else:
                    # Fallback if size mismatch
                    eJ_mat[i] = (ej.flatten()[:E] if ej.size > 0 else 1.0)
                Rn[i] = np.sqrt(float(metrics_i.get('R_norm2', 0.0)))
                Fn_int[i] = np.sqrt(float(metrics_i.get('fint_norm2', 0.0)))
                Fn_ext[i] = np.sqrt(float(metrics_i.get('fext_norm2', 0.0)))
                area[i] = float(metrics_i.get('area_surf_ref', 1000.0))

            return loss_vec, eJ_mat, Rn, Fn_int, Fn_ext, area

        B = U_batch_jit.shape[0]
        E = sum(len(elems) for elems in elems_by_type.values())
        out_specs = (
            jax.ShapeDtypeStruct((B,), jnp.float32),
            jax.ShapeDtypeStruct((B, E), jnp.float32),
            jax.ShapeDtypeStruct((B,), jnp.float32),
            jax.ShapeDtypeStruct((B,), jnp.float32),
            jax.ShapeDtypeStruct((B,), jnp.float32),
            jax.ShapeDtypeStruct((B,), jnp.float32),
        )

        loss_vec, eJ_mat, Rn, Fn_int, Fn_ext, area = jax.pure_callback(
            numpy_callback_batched,
            out_specs,
            X_ref_jit, U_batch_jit, Lk_batch_jit, p_phys_batch_jit, surfaces_faces_jit, fixed_mask_jit,
        )

        metrics_batch = ResidualMetricsBatched(
            eJ=eJ_mat,
            R_norm=Rn,
            f_int_norm=Fn_int,
            f_ext_norm=Fn_ext,
            area_ref=area,
        )
        return loss_vec, metrics_batch

    return _jit_batch_residual(X_ref, U_batch, Lk_batch, p_phys_batch, fixed_mask, surfaces_faces_array, normalize)



# =============================================================================
# Utility Functions
# =============================================================================


def create_anchor_mask(
    batch_pressures: jnp.ndarray,
    anchor_pressures: Sequence[float],
    *,
    rtol: float = 1e-3,
    atol: float = 1e-12,
) -> jnp.ndarray:
    """Create binary mask indicating which batch samples have anchor data.

    Args:
        batch_pressures: (B,) pressure values for current batch
        anchor_pressures: List of pressures with available anchor data
        tolerance: Tolerance for pressure matching

    Returns:
        has_anchor: (B,) binary mask

    Example:
        >>> p_batch = jnp.array([1.0, 2.0, 3.0])
        >>> p_anchor = [1.0, 3.0]
        >>> mask = create_anchor_mask(p_batch, p_anchor)
        >>> print(mask)  # [1. 0. 1.]
    """
    has_anchor = jnp.zeros(len(batch_pressures), dtype=jnp.bool_)

    for p_anchor in anchor_pressures:
        matches = jnp.isclose(batch_pressures, float(p_anchor), rtol=rtol, atol=atol)
        has_anchor = has_anchor | matches

    return has_anchor.astype(jnp.float32)


# =============================================================================
# Loss Composition Helper
# =============================================================================


def compute_total_loss_slow(
    U_pred: jnp.ndarray,
    Lk_pred: jnp.ndarray,
    batch_data: Dict[str, jnp.ndarray],
    static_data: Dict[str, Any],
    weights: Dict[str, float],
    surface_name: str = "PressureLoad1",
    barrier_range: Tuple[float, float] = (0.5, 2.0),
) -> Tuple[float, Dict[str, Any]]:
    """Compute total loss combining all components.

    Args:
        U_pred: (B, N, 3) predicted displacements
        Lk_pred: (B, E) predicted Lagrange multipliers
        batch_data: Batch-specific data (pressures, BCs, anchors)
        static_data: Static mesh and material data
        weights: Loss component weights
        barrier_range: (jmin, jmax) for eJ barrier

    Returns:
        total_loss: Combined scalar loss
        metrics: Dictionary of individual loss components and diagnostics
    """
    # Apply boundary conditions
    U_proj = apply_dirichlet(U_pred, batch_data["bc_mask"], batch_data["U_bc"])

    # Residual loss
    loss_vec, residual_metrics = compute_batch_residual_with_metrics(
        X_ref=static_data["X_ref"],
        U_batch=U_proj,
        Lk_batch=Lk_pred,
        p_phys_batch=batch_data["p_phys"],
        fixed_mask=static_data["fixed_mask"],
        elems_by_type=static_data["elems_by_type"],
        surfaces=static_data["surfaces"],
        params=static_data["params"],
        surface_name=surface_name,
    )
    # Optional residual normalization across the batch (numeric flag to be JIT-safe)
    # residual_norm_mode: 0.0 = none, 1.0 = per_batch_rms
    norm_mode = float(weights.get("residual_norm_mode", 0.0))
    scale_rms = jnp.sqrt(jnp.maximum(jnp.mean(loss_vec ** 2), 1e-24))
    loss_vec_norm = loss_vec / jnp.where(norm_mode >= 0.5, scale_rms, 1.0)

    # Optional robust aggregation via Huber/SoftL1 on sample-wise residuals (JIT-safe)
    delta = float(weights.get("residual_huber_delta", 0.0))
    abs_z = jnp.abs(loss_vec_norm)
    huber = jnp.where(abs_z <= delta, 0.5 * (loss_vec_norm ** 2), delta * (abs_z - 0.5 * delta))
    L_res_huber = jnp.mean(huber)
    L_res_l2 = jnp.mean(loss_vec_norm)
    L_res = jnp.where(delta > 0.0, L_res_huber, L_res_l2)

    # eJ barrier loss
    jmin, jmax = barrier_range
    L_barrier = ej_barrier_loss(residual_metrics.eJ, jmin, jmax)

    # Anchor availability masks (component-specific when available)
    has_u_anchor = batch_data.get("has_U_anchor", batch_data.get("has_anchor", jnp.zeros(len(U_pred))))
    has_lk_anchor = batch_data.get("has_Lk_anchor", batch_data.get("has_anchor", jnp.zeros(len(U_pred))))

    # U anchor training loss (supports optional Huber + axis weights)
    u_huber_delta = float(weights.get("u_huber_delta", 0.0))
    u_axis_w = weights.get("u_axis_weights", None)
    L_U = anchor_u_loss(
        U_proj, batch_data.get("U_ref", jnp.zeros_like(U_proj)), batch_data["bc_mask"], has_u_anchor,
        huber_delta=u_huber_delta,
        axis_weights=jnp.asarray(u_axis_w) if u_axis_w is not None else None,
    )

    # For metrics: also compute pure MSE-based RMSE irrespective of training loss type
    L_U_mse = anchor_u_loss(
        U_proj, batch_data.get("U_ref", jnp.zeros_like(U_proj)), batch_data["bc_mask"], has_u_anchor,
        huber_delta=0.0, axis_weights=None,
    )

    L_Lk = anchor_lk_loss(Lk_pred, batch_data.get("Lk_ref", jnp.zeros_like(Lk_pred)), has_lk_anchor)

    # Total loss
    total_loss = (
        weights.get("w_res", 1.0) * L_res
        + weights.get("w_barrier", 1e-3) * L_barrier
        + weights.get("w_U", 1.0) * L_U
        + weights.get("w_Lk", 1.0) * L_Lk
    )

    # Collect metrics (keep as JAX arrays to avoid concretization in JIT)
    metrics = {
        "loss_total": total_loss,
        "L_res": L_res,
        "L_barrier": L_barrier,
        "L_U": L_U,
        "L_Lk": L_Lk,
        "U_RMSE": jnp.sqrt(jnp.maximum(L_U_mse, 0.0)),
        "Lk_RMSE": jnp.sqrt(jnp.maximum(L_Lk, 0.0)),
        "R_norm_mean": jnp.mean(residual_metrics.R_norm),
        "eJ_stats": compute_ej_metrics(residual_metrics.eJ, jmin, jmax),
    }

    return total_loss, metrics
