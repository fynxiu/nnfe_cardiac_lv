"""Loss helpers for the v5.0.0 training loop."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from nnfe.physics.native_wrap import NativeResidualContext, residual_loss_native


def normalize_residual(R_norm: jnp.ndarray, f_int_norm: jnp.ndarray, f_ext_norm: jnp.ndarray, *, mode: str = "sym") -> jnp.ndarray:
    """Normalize residual using different approaches.

    Args:
        R_norm: Residual norm
        f_int_norm: Internal force norm
        f_ext_norm: External force norm
        mode: Normalization mode ('sym' for symmetric, 'fext' for external only)

    Returns:
        Normalized residual loss
    """
    denom_sym  = jnp.sqrt(f_int_norm**2 + f_ext_norm**2 + 1e-30)
    if mode == "sym":
        # Symmetric form: ||R|| / sqrt(||f_int||^2 + ||f_ext||^2 + ε)
        denom = denom_sym
    elif mode == "fext":
        # External force only, on the same FREE-DOF subspace as R.
        # Fallback to symmetric denom if external norm is pathologically small
        # (happens when almost all pressure DOFs are fixed).
        tiny = f_ext_norm < jnp.maximum(1e-12, 1e-3 * denom_sym)
        denom = jnp.where(tiny, denom_sym, f_ext_norm)
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")

    return R_norm / denom


@dataclass
class ResidualAggregation:
    value: jnp.ndarray
    weights: jnp.ndarray


def residual_per_sample(
    native_ctx: NativeResidualContext,
    X_ref: jnp.ndarray,
    params: Mapping[str, Any],
    fixed_mask: jnp.ndarray,
    U_batch: jnp.ndarray,
    Lk_batch: jnp.ndarray,
    pressures: jnp.ndarray,
    normalize: bool = True,
    norm_mode: str = "sym",
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Compute residual per sample with optimized single native call.

    Args:
        norm_mode: Normalization mode ('sym' for symmetric, 'fext' for external-only)
    """
    def single(U, Lk, p):
        # Only call native once with normalize=False to get all raw metrics
        loss_unnorm, metrics = residual_loss_native(
            native_ctx,
            X_ref,
            U,
            Lk,
            p,
            params,
            fixed_mask,
            normalize=False,
        )

        # Extract required norms
        R_norm = loss_unnorm  # When normalize=False, loss is just R_norm
        f_int_norm = metrics.get("f_int_norm", 0.0)
        f_ext_norm = metrics.get("f_ext_norm", 0.0)
        f_ext_norm_free = metrics.get("f_ext_norm_free", f_ext_norm)
        area_ref = metrics.get("area_ref", 1.0)

        # Compute normalized version using unified function
        if norm_mode == "fext":
            # Use FREE-DOF external force norm to be consistent with R_free
            loss_norm = normalize_residual(R_norm, f_int_norm, f_ext_norm_free, mode="fext")
        else:
            # Symmetric normalization uses FULL norms (stable even when free-DOF external is tiny)
            loss_norm = normalize_residual(R_norm, f_int_norm, f_ext_norm, mode="sym")

        # Return requested version as primary loss
        loss = loss_norm if normalize else loss_unnorm

        return (
            loss,
            R_norm,
            f_int_norm,
            f_ext_norm,
            f_ext_norm_free,
            area_ref,
            loss_norm,
            loss_unnorm,
        )

    losses, R_norm, f_int_norm, f_ext_norm, f_ext_norm_free, area_ref, losses_norm, losses_unnorm = jax.vmap(single)(
        U_batch, Lk_batch, pressures
    )
    metrics = {
        "R_norm": R_norm,
        "f_int_norm": f_int_norm,
        "f_ext_norm": f_ext_norm,
        "f_ext_norm_free": f_ext_norm_free,
        "area_ref": area_ref,
        "losses_normalized": losses_norm,
        "losses_unnormalized": losses_unnorm,
    }
    return losses, metrics


def aggregate_residuals(
    residuals: jnp.ndarray,
    method: str = "mean",
    *,
    tau: float = 1e-6,
    beta: float = 0.5,
) -> ResidualAggregation:
    if residuals.ndim != 1:
        raise ValueError("residuals must be a 1D array over the batch dimension")

    batch_size = residuals.shape[0]
    if batch_size == 0:
        raise ValueError("Cannot aggregate empty residual batch")

    if method == "mean":
        weights = jnp.full_like(residuals, 1.0 / batch_size)
    elif method == "adaptive":
        base = jax.lax.stop_gradient(residuals) + tau
        weights = base ** (-beta)
        weights = weights / jnp.maximum(jnp.sum(weights), 1e-12)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")

    value = jnp.sum(weights * residuals)
    return ResidualAggregation(value=value, weights=weights)


def residual_summary(residuals: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    """Lightweight residual summary without quantiles (to reduce jit compilation overhead)."""
    return {
        "res_mean": jnp.mean(residuals),
        "res_min": jnp.min(residuals),
        "res_max": jnp.max(residuals),
        # Quantiles removed to reduce jit compilation overhead
        # "res_p50": jnp.quantile(residuals, 0.5),
        # "res_p90": jnp.quantile(residuals, 0.9),
    }


def j_guard_penalty(J_values: jnp.ndarray, J_min: float = 0.95) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    violation = jax.nn.softplus(J_min - J_values)
    penalty = violation ** 2
    loss = jnp.mean(penalty)

    safe_J = jnp.clip(J_values, a_min=1e-12)
    dJ = safe_J - 1.0
    lnJ = jnp.where(jnp.abs(dJ) < 1e-6, jnp.log1p(dJ), jnp.log(safe_J))

    stats = {
        "J_loss": loss,
        "J_min": jnp.min(J_values),
        "J_mean": jnp.mean(J_values),
        "lnJ_mean": jnp.mean(lnJ),
        "lnJ_std": jnp.std(lnJ),
        "frac_J_clamped": jnp.mean((J_values < J_min).astype(jnp.float32)),
    }
    return loss, stats


__all__ = [
    "normalize_residual",
    "ResidualAggregation",
    "residual_per_sample",
    "aggregate_residuals",
    "residual_summary",
    "j_guard_penalty",
]
