"""
Boundary condition handling for physics-informed neural networks.

This module provides functions to apply Dirichlet boundary conditions
directly to displacement fields before residual computation.
"""

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def apply_dirichlet_numpy(U_pred, bc_mask, U_bc):
    """
    Apply Dirichlet boundary conditions to predicted displacements (NumPy version).

    Args:
        U_pred: (N, 3) predicted displacements
        bc_mask: (N, 3) binary mask, 1 where BC is applied, 0 where free
        U_bc: (N, 3) prescribed displacement values

    Returns:
        U_constrained: (N, 3) displacements with BCs enforced
    """
    U_pred = np.asarray(U_pred)
    bc_mask = np.asarray(bc_mask)
    U_bc = np.asarray(U_bc)

    # Hard projection: U = U_pred*(1 - mask) + U_bc*mask
    return U_pred * (1.0 - bc_mask) + U_bc * bc_mask


def apply_dirichlet_torch(U_pred, bc_mask, U_bc):
    """
    Apply Dirichlet boundary conditions to predicted displacements (PyTorch version).

    Blocks gradients on constrained DOFs using detach().

    Args:
        U_pred: (N, 3) predicted displacements (torch.Tensor)
        bc_mask: (N, 3) binary mask, 1 where BC is applied, 0 where free
        U_bc: (N, 3) prescribed displacement values

    Returns:
        U_constrained: (N, 3) displacements with BCs enforced
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for apply_dirichlet_torch")

    # Ensure tensors
    if not isinstance(U_pred, torch.Tensor):
        U_pred = torch.tensor(U_pred, dtype=torch.float32)
    if not isinstance(bc_mask, torch.Tensor):
        bc_mask = torch.tensor(bc_mask, dtype=torch.float32)
    if not isinstance(U_bc, torch.Tensor):
        U_bc = torch.tensor(U_bc, dtype=torch.float32)

    # Hard projection with gradient blocking on constrained DOFs
    # detach() prevents gradients from flowing through prescribed values
    return U_pred * (1.0 - bc_mask) + U_bc.detach() * bc_mask


def apply_dirichlet(U_pred, bc_mask, U_bc, use_torch=None):
    """
    Apply Dirichlet boundary conditions to predicted displacements.

    Automatically selects NumPy or PyTorch implementation based on input type.

    Args:
        U_pred: (N, 3) predicted displacements
        bc_mask: (N, 3) binary mask, 1 where BC is applied, 0 where free
        U_bc: (N, 3) prescribed displacement values
        use_torch: Force PyTorch (True) or NumPy (False). Auto-detect if None.

    Returns:
        U_constrained: (N, 3) displacements with BCs enforced
    """
    # Auto-detect framework if not specified
    if use_torch is None:
        use_torch = HAS_TORCH and isinstance(U_pred, torch.Tensor if HAS_TORCH else type(None))

    if use_torch:
        return apply_dirichlet_torch(U_pred, bc_mask, U_bc)
    else:
        return apply_dirichlet_numpy(U_pred, bc_mask, U_bc)


def create_bc_mask_from_fixed_mask(fixed_mask, U_bc=None):
    """
    Create a boundary condition mask and values from a fixed node mask.

    Args:
        fixed_mask: (N,) or (N, 3) boolean array, True where nodes are fixed
        U_bc: (N, 3) prescribed displacement values (default: zeros)

    Returns:
        bc_mask: (N, 3) binary mask for apply_dirichlet
        U_bc: (N, 3) prescribed values
    """
    fixed_mask = np.asarray(fixed_mask)

    # Handle 1D mask (fixed nodes) -> 3D mask (fixed DOFs)
    if fixed_mask.ndim == 1:
        N = len(fixed_mask)
        bc_mask = np.zeros((N, 3), dtype=float)
        bc_mask[fixed_mask] = 1.0
    else:
        bc_mask = fixed_mask.astype(float)

    # Default to zero displacement for fixed nodes
    if U_bc is None:
        U_bc = np.zeros_like(bc_mask)

    return bc_mask, U_bc


def residual_loss_with_bc_projection(
    X_ref,
    U_pred,  # This is now the predicted displacement BEFORE BC projection
    elems_by_type,
    surfaces,
    params,
    bc_mask,  # Boundary condition mask
    U_bc=None,  # Prescribed BC values (default: zero)
    name="PressureLoad1",
    p_ext=0.0,
    normalize=True,
    verbose=False,
    L_k=None,
    use_torch=False,
    **kwargs,
):
    """
    Compute residual loss with Dirichlet BC projection applied to U first.

    This ensures the network learns in the space of admissible displacements.

    Args:
        U_pred: Raw predicted displacements from network (before BC enforcement)
        bc_mask: (N, 3) mask indicating constrained DOFs
        U_bc: (N, 3) prescribed displacement values
        Other args: Same as residual_loss_with_Lk
    """
    from loss_res_lk import residual_loss_with_Lk

    # Apply BC projection first
    U_constrained = apply_dirichlet(U_pred, bc_mask, U_bc, use_torch=use_torch)

    # Convert to NumPy for residual computation if needed
    if use_torch and HAS_TORCH and isinstance(U_constrained, torch.Tensor):
        U_np = U_constrained.detach().cpu().numpy()
    else:
        U_np = np.asarray(U_constrained)

    # Compute residual with BC-satisfied displacements
    # We still need the fixed_mask for proper residual computation (P_free projection)
    # even though BCs are already enforced, because the residual should only consider free DOFs

    # Create fixed_mask from bc_mask for compatibility
    fixed_nodes = np.any(bc_mask > 0.5, axis=1)

    loss, metrics = residual_loss_with_Lk(
        X_ref=X_ref,
        U=U_np,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        name=name,
        p_ext=p_ext,
        fixed_mask=fixed_nodes,  # Keep fixed_mask for P_free projection
        normalize=normalize,
        verbose=verbose,
        L_k=L_k,
        **kwargs,
    )

    return loss, metrics, U_constrained
