"""Composable loss components for NNFE training.

Includes anchor losses (U/L_k/e_p) and a smooth barrier on element-mean
volume ratios (eJ) to discourage inversion and excessive dilation.

All functions operate on NumPy arrays and return scalars (float).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from geometry_volumes import VolumeContext, compute_volume_change


def _reduce(x: np.ndarray, reduction: str = "mean") -> float:
    if reduction == "mean":
        return float(np.mean(x)) if x.size > 0 else 0.0
    if reduction == "sum":
        return float(np.sum(x)) if x.size > 0 else 0.0
    raise ValueError(f"Unknown reduction: {reduction}")


def anchor_u_loss(
    U_hat: np.ndarray,
    U_ref: np.ndarray,
    fixed_mask: Optional[np.ndarray] = None,
    reduction: str = "mean",
) -> float:
    """Anchor loss on displacement U (projects to free DOFs).

    Args:
        U_hat: (N, 3) predicted displacement
        U_ref: (N, 3) reference displacement
        fixed_mask: (N,) bool for fixed nodes, or (N,3) bool; if None, all DOFs free
        reduction: 'mean' or 'sum'
    Returns:
        Scalar loss
    """
    U_hat = np.asarray(U_hat, dtype=float)
    U_ref = np.asarray(U_ref, dtype=float)
    assert U_hat.shape == U_ref.shape and U_hat.ndim == 2 and U_hat.shape[1] == 3

    if fixed_mask is None:
        free_mask = np.ones_like(U_hat, dtype=float)
    else:
        # Coerce to boolean mask to avoid bitwise inversion on integers
        fm = np.asarray(fixed_mask, dtype=bool)
        if fm.ndim == 1:
            # Expand node mask to DOF mask
            fm = np.broadcast_to(fm[:, None], U_hat.shape)
        assert fm.shape == U_hat.shape
        free_mask = (~fm).astype(float)

    diff2 = ((U_hat - U_ref) ** 2) * free_mask
    if reduction == "mean":
        denom = float(np.sum(free_mask))
        return float(np.sum(diff2) / denom) if denom > 0 else 0.0
    # sum reduction accumulates only free DOFs
    return float(np.sum(diff2))


def anchor_lk_loss(
    Lk_hat: np.ndarray,
    Lk_ref: np.ndarray,
    elem_weights: Optional[np.ndarray] = None,
    reduction: str = "mean",
) -> float:
    """Anchor loss for elementwise L_k.

    Args:
        Lk_hat, Lk_ref: (E,) arrays
        elem_weights: (E,) optional weights per element
        reduction: 'mean' or 'sum'
    """
    a = np.asarray(Lk_hat, dtype=float).ravel()
    b = np.asarray(Lk_ref, dtype=float).ravel()
    assert a.shape == b.shape
    w = np.ones_like(a)
    if elem_weights is not None:
        ew = np.asarray(elem_weights, dtype=float).ravel()
        assert ew.shape == a.shape
        w = ew
    diff2 = w * (a - b) ** 2
    # Normalize weights for mean reduction
    if reduction == "mean":
        denom = float(np.sum(w)) if np.sum(w) > 0 else len(a)
        return float(np.sum(diff2) / max(denom, 1.0))
    return _reduce(diff2, reduction)


# Note: Anchors are limited to U and L_k in the current project scope.


def barrier_ej_loss(
    eJ: np.ndarray,
    J_min: float = 0.6,
    J_max: float = 1.8,
    softness: float = 50.0,
    reduction: str = "mean",
) -> float:
    """Smooth barrier on element-mean dilatation eJ.

    Penalizes eJ below J_min (compression/inversion) and above J_max (excess dilation)
    with a smooth softplus to maintain differentiability.

    softplus(x) ~ log(1+exp(x)) with a scaling factor `softness` to control sharpness.
    """
    eJ = np.asarray(eJ, dtype=float).ravel()

    def softplus(x: np.ndarray) -> np.ndarray:
        # Stable softplus for large/small x
        return np.where(x > 20.0, x, np.log1p(np.exp(x)))

    low_violation = softplus(softness * (J_min - eJ)) / softness
    high_violation = softplus(softness * (eJ - J_max)) / softness
    penalties = low_violation + high_violation
    return _reduce(penalties, reduction)


def monotonic_volume_loss(
    X_ref: np.ndarray,
    U_batch: np.ndarray,  # (B,N,3)
    ctx: VolumeContext,
    pairs: Sequence[Tuple[int, int]],
    margin: float = 0.0,
    relative: bool = False,
    method: str = "deformed",
    use_softplus: bool = False,
    softness: float = 50.0,
    reduction: str = "mean",
) -> float:
    """Monotonicity regularizer on cavity/solid volume across pressures.

    For each pair (i,j) with i<j and p_i < p_j, penalize if V_i > V_j + tol,
    where tol = margin (absolute units) or tol = margin * V0 if `relative`.
    """
    assert U_batch.ndim == 3 and U_batch.shape[1] == X_ref.shape[0]
    dV, _ = compute_volume_change(X_ref, U_batch, ctx, method=method)
    V = ctx.V0 + dV  # absolute volume per sample

    tol = float(margin) * (float(ctx.V0) if relative else 1.0)
    viol = []
    for i, j in pairs:
        # Hinge on (V_i - V_j - tol) >= 0
        s = V[i] - V[j] - tol
        viol.append(s)
    if not viol:
        return 0.0
    v = np.asarray(viol, dtype=float)
    if use_softplus:
        sp = np.where(softness * v > 20.0, v, np.log1p(np.exp(softness * v)) / softness)
        return _reduce(sp, reduction)
    else:
        return _reduce(np.maximum(0.0, v), reduction)
