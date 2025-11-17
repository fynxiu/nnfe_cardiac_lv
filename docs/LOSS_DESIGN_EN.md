# NNFE Loss Design

This document summarizes the loss components and geometry utilities used for training in this repo. It complements the implementation in `losses.py`, `loss_res_lk.py`, and `geometry_volumes.py`.

## Overview
- Three-field formulation (`loss_res_lk.py`):
  - Element-mean dilatation: `eJ = compute_element_mean_dilatations(X_ref, U, elems_by_type)`
  - Pressure from multipliers: `e_p = L_k * h'(eJ) + U'(eJ)` with `h'(J)=1/J`, `U'(J)=K*ln(J)/J`
  - Residual loss: `residual_loss_with_Lk(...)`, normalized as `sqrt(||R||^2 / (p_ext^2 * A0))`
- Dirichlet BCs: project `U_pred` first via `apply_dirichlet(...)` (hard constraints) prior to residual evaluation.

## Anchors (small-data)
- `anchor_u_loss(U_hat, U_ref, fixed_mask=None, reduction='mean')`
  - Uses only free DOFs (via `fixed_mask`); `mean` averages over free DOFs
- `anchor_lk_loss(Lk_hat, Lk_ref, elem_weights=None, reduction='mean')`
  - Optional per-element weights; `mean` normalizes by weight sum
- Note: In this project we anchor only `U` and `L_k` (no `e_p` anchors)

## Barrier on Volume Ratio (eJ)
- `barrier_ej_loss(eJ, J_min=0.6, J_max=1.8, softness=50.0, reduction='mean')`
- Softplus penalty outside `[J_min, J_max]` to discourage inversion and excessive dilation
- Tune `J_min/J_max` per material; higher `softness` ≈ sharper hinge

## Volume Utilities & Monotonicity
- Geometry utilities (`geometry_volumes.py`):
  - `prepare_volume_context(...)` builds faces (boundary or named surface) and baseline volume `V0`
  - `compute_volume_change(X_ref, U, ctx, method='deformed') -> (dV, dV_over_V0)` supports batched `(B,N,3)`
- Monotonicity regularizer (`losses.py`):
  - `monotonic_volume_loss(X_ref, U_batch, ctx, pairs, margin=0.0, relative=False, method='deformed', use_softplus=False)`
  - For pairs `(i<j, p_i<p_j)`, penalizes if `V_i > V_j + tol`
  - `tol = margin` for absolute units; or `tol = margin * V0` when `relative=True`
  - Prefer `relative=True` with `margin ≈ 1e-3–1e-2` for stable scaling across cases

## Composition & Weights
- Total loss: `L = w_res*L_res + w_U*L_U + w_L*L_Lk + w_bar*L_bar + w_mono*L_mono`
- Suggested starting weights: `w_res=1.0`, `w_bar≈1e-3–1e-2`, `w_U=1.0`, `w_L=1.0`, `w_mono≈1e-3`
- Curriculum: stabilize residual + light barrier first; then add anchors and monotonicity

## Minimal Example
```python
# One-time volume context (cavity or boundary)
ctx = prepare_volume_context(X_ref, elems_by_type, mesh_path=FEB, node_ids=node_ids, surface='PressureLoad1')

# In a training step:
U_proj = apply_dirichlet(U_pred, bc_mask, U_bc)
loss_res, metrics = residual_loss_with_Lk(..., U=U_proj, L_k=Lk_pred)

# eJ barrier
eJ_all = compute_element_mean_dilatations(X_ref, U_proj, elems_by_type)
L_bar = barrier_ej_loss(eJ_all)

# Anchors
L_U = anchor_u_loss(U_proj, U_ref, fixed_mask=fixed_mask)
L_L = anchor_lk_loss(Lk_pred, Lk_ref)

# Monotonicity (over pairs in the batch)
# Prefer relative margin for robustness across geometries
L_mono = monotonic_volume_loss(
    X_ref, U_batch, ctx, pairs=[(i, j)], margin=1e-3, relative=True
)

L_total = w_res*loss_res + w_bar*L_bar + w_U*L_U + w_L*L_L + w_mono*L_mono
```

## Tests & References
- Unit: `tests/test_losses_anchors_barrier.py`, `tests/test_volume_utils.py`, `tests/test_lk_pressure.py`, `tests/test_dilatation.py`
- Integration: `tests/test_lk_formulation.py`, `tests/test_bc_projection.py`, `demos/demo_bc_projection.py`
