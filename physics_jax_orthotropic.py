#!/usr/bin/env python3
"""
JAX physics implementation with orthotropic Fung material model.
Direct port of the NumPy internal force computation with orthotropic stress.
"""

import jax
import jax.numpy as jnp
from typing import Dict, Tuple, Any
import numpy as np

from material_jax_orthotropic import dev_stress_febio_batch_jax
from shape_functions_jax import (
    hex8_volume_integration, penta6_volume_integration,
    compute_jacobian_hex8, compute_jacobian_penta6,
    hex8_shape_derivatives, penta6_shape_derivatives
)


# Gauss points and weights for hex8 (2x2x2 integration)
_HEX8_GP = np.array([
    [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
    [-1, -1,  1], [1, -1,  1], [-1,  1,  1], [1,  1,  1]
], dtype=np.float32) / np.sqrt(3.0)

_HEX8_W = np.ones(8, dtype=np.float32)  # All weights = 1 for 2x2x2


def hex8_shape_functions_and_derivatives(xi: float, eta: float, zeta: float):
    """Compute hex8 shape functions and derivatives at a point."""
    # Shape functions
    N = jnp.array([
        0.125 * (1 - xi) * (1 - eta) * (1 - zeta),
        0.125 * (1 + xi) * (1 - eta) * (1 - zeta), 
        0.125 * (1 + xi) * (1 + eta) * (1 - zeta),
        0.125 * (1 - xi) * (1 + eta) * (1 - zeta),
        0.125 * (1 - xi) * (1 - eta) * (1 + zeta),
        0.125 * (1 + xi) * (1 - eta) * (1 + zeta),
        0.125 * (1 + xi) * (1 + eta) * (1 + zeta),
        0.125 * (1 - xi) * (1 + eta) * (1 + zeta),
    ])
    
    # Derivatives w.r.t. xi, eta, zeta
    dN = jnp.array([
        [-0.125 * (1 - eta) * (1 - zeta), -0.125 * (1 - xi) * (1 - zeta), -0.125 * (1 - xi) * (1 - eta)],
        [ 0.125 * (1 - eta) * (1 - zeta), -0.125 * (1 + xi) * (1 - zeta), -0.125 * (1 + xi) * (1 - eta)],
        [ 0.125 * (1 + eta) * (1 - zeta),  0.125 * (1 + xi) * (1 - zeta), -0.125 * (1 + xi) * (1 + eta)],
        [-0.125 * (1 + eta) * (1 - zeta),  0.125 * (1 - xi) * (1 - zeta), -0.125 * (1 - xi) * (1 + eta)],
        [-0.125 * (1 - eta) * (1 + zeta), -0.125 * (1 - xi) * (1 + zeta),  0.125 * (1 - xi) * (1 - eta)],
        [ 0.125 * (1 - eta) * (1 + zeta), -0.125 * (1 + xi) * (1 + zeta),  0.125 * (1 + xi) * (1 - eta)],
        [ 0.125 * (1 + eta) * (1 + zeta),  0.125 * (1 + xi) * (1 + zeta),  0.125 * (1 + xi) * (1 + eta)],
        [-0.125 * (1 + eta) * (1 + zeta),  0.125 * (1 - xi) * (1 + zeta),  0.125 * (1 - xi) * (1 + eta)],
    ])
    
    return N, dN


def compute_hex8_internal_forces_jax(X_ref: jnp.ndarray, U: jnp.ndarray,
                                     hex8_conn: jnp.ndarray, L_k: jnp.ndarray,
                                     params: Dict[str, Any]) -> jnp.ndarray:
    """
    Fixed JAX hex8 internal forces that exactly matches NumPy algorithm.
    """
    if hex8_conn.shape[0] == 0:
        return jnp.zeros((0, 8, 3))
    
    E = hex8_conn.shape[0]
    x_current = X_ref + U
    
    # Extract element coordinates exactly like NumPy
    Xe = X_ref[hex8_conn]  # (E, 8, 3) reference
    xe = x_current[hex8_conn]  # (E, 8, 3) current
    
    # Use exactly the same Gauss points and weights as NumPy
    from loss_res import _HEX8_XI, _HEX8_W, _HEX8_dN
    
    # Convert NumPy arrays to JAX
    hex8_xi = jnp.array(_HEX8_XI)  # (8, 3) Gauss points
    hex8_w = jnp.array(_HEX8_W)    # (8,) weights
    hex8_dn = jnp.array(_HEX8_dN)  # (8, 8, 3) precomputed derivatives
    
    # Build ∂X/∂ξ and ∂x/∂ξ at Gauss points - EXACT NumPy algorithm
    dX = jnp.einsum("eni, gnj -> egij", Xe, hex8_dn)  # (E,8,3,3)
    dx = jnp.einsum("eni, gnj -> egij", xe, hex8_dn)  # (E,8,3,3)
    
    # F = (∂x/∂ξ) (∂X/∂ξ)^{-1} - EXACT NumPy algorithm
    dX_T = jnp.swapaxes(dX, -1, -2)
    dx_T = jnp.swapaxes(dx, -1, -2)
    F_T = jnp.linalg.solve(dX_T, dx_T)
    F = jnp.swapaxes(F_T, -1, -2)
    
    # J = det(F)
    J = jnp.linalg.det(F)
    J = jnp.maximum(J, 1e-12)  # Avoid division by zero
    valid = jnp.isfinite(J) & (J > 0.0)
    
    # F^{-T} via solve - EXACT NumPy algorithm
    I3 = jnp.eye(3)[jnp.newaxis, jnp.newaxis, :, :]  # (1,1,3,3)
    I3_broadcast = jnp.broadcast_to(I3, F.shape)
    Finv = jnp.linalg.solve(F, I3_broadcast)
    FinvT = jnp.swapaxes(Finv, -1, -2)
    
    # ∇_0 N = dN (∂X/∂ξ)^{-1} - EXACT NumPy algorithm
    B = jnp.swapaxes(hex8_dn, -1, -2)  # (8,3,8)
    B_broadcast = jnp.broadcast_to(B[jnp.newaxis, ...], dX_T.shape[:-2] + B.shape[-2:])  # (E,8,3,8)
    GradN_T = jnp.linalg.solve(dX_T, B_broadcast)
    GradN = jnp.swapaxes(GradN_T, -1, -2)  # (E,8,8,3)
    
    # Hydrostatic pressure (per-element)
    p_h = L_k[:, jnp.newaxis] * jnp.ones_like(J)  # (E,8)
    
    # Deviatoric stress using JAX material model
    s_dev = dev_stress_febio_batch_jax(F, params)  # (E,8,3,3)
    s_dev = jnp.where(valid[..., jnp.newaxis, jnp.newaxis], s_dev, 0.0)
    
    # P = J (s_dev + p I) F^{-T} - EXACT NumPy algorithm
    I3_stress = jnp.eye(3)
    P = (J[..., jnp.newaxis, jnp.newaxis]) * (s_dev + p_h[..., jnp.newaxis, jnp.newaxis] * I3_stress)
    P = jnp.einsum("egij, egjk -> egik", P, FinvT)
    
    # Reference measure dV0 = |det(∂X/∂ξ)| * w_g - EXACT NumPy algorithm
    dV0 = jnp.abs(jnp.linalg.det(dX)) * hex8_w[jnp.newaxis, :]
    dV0 = jnp.where(valid, dV0, 0.0)
    
    # Node contribution P:∇_0 N (Gauss) - EXACT NumPy algorithm
    fint_e_g = jnp.einsum("egnl, egjl -> egnj", GradN, P)  # (E,8,8,3)
    
    # Element internal force f_int^e = Σ_g (…) dV0 - EXACT NumPy algorithm
    fint_e = jnp.einsum("egnj, eg -> enj", fint_e_g, dV0)  # (E,8,3)
    
    return fint_e


def compute_penta6_internal_forces_jax(X_ref: jnp.ndarray, U: jnp.ndarray,
                                       penta6_conn: jnp.ndarray, L_k: jnp.ndarray,
                                       params: Dict[str, Any]) -> jnp.ndarray:
    """
    Fixed JAX penta6 internal forces that exactly matches NumPy algorithm.
    """
    if penta6_conn.shape[0] == 0:
        return jnp.zeros((0, 6, 3))
    
    E = penta6_conn.shape[0]
    x_current = X_ref + U
    
    # Extract element coordinates exactly like NumPy
    Xe = X_ref[penta6_conn]  # (E, 6, 3) reference
    xe = x_current[penta6_conn]  # (E, 6, 3) current
    
    # Use exactly the same Gauss points and weights as NumPy
    from loss_res import _WED6_XI, _WED6_W, _WED6_dN
    
    # Convert NumPy arrays to JAX
    wed6_xi = jnp.array(_WED6_XI)  # (6, 3) Gauss points
    wed6_w = jnp.array(_WED6_W)    # (6,) weights
    wed6_dn = jnp.array(_WED6_dN)  # (6, 6, 3) precomputed derivatives
    
    # Build ∂X/∂ξ and ∂x/∂ξ at Gauss points - EXACT NumPy algorithm
    dX = jnp.einsum("eni, gnj -> egij", Xe, wed6_dn)  # (E,6,3,3)
    dx = jnp.einsum("eni, gnj -> egij", xe, wed6_dn)  # (E,6,3,3)
    
    # F = (∂x/∂ξ) (∂X/∂ξ)^{-1} - EXACT NumPy algorithm
    dX_T = jnp.swapaxes(dX, -1, -2)
    dx_T = jnp.swapaxes(dx, -1, -2)
    F_T = jnp.linalg.solve(dX_T, dx_T)
    F = jnp.swapaxes(F_T, -1, -2)
    
    # J = det(F)
    J = jnp.linalg.det(F)
    J = jnp.maximum(J, 1e-12)  # Avoid division by zero
    valid = jnp.isfinite(J) & (J > 0.0)
    
    # F^{-T} via solve - EXACT NumPy algorithm
    I3 = jnp.eye(3)[jnp.newaxis, jnp.newaxis, :, :]  # (1,1,3,3)
    I3_broadcast = jnp.broadcast_to(I3, F.shape)
    Finv = jnp.linalg.solve(F, I3_broadcast)
    FinvT = jnp.swapaxes(Finv, -1, -2)
    
    # ∇_0 N = dN (∂X/∂ξ)^{-1} - EXACT NumPy algorithm
    B = jnp.swapaxes(wed6_dn, -1, -2)  # (6,3,6)
    B_broadcast = jnp.broadcast_to(B[jnp.newaxis, ...], dX_T.shape[:-2] + B.shape[-2:])  # (E,6,3,6)
    GradN_T = jnp.linalg.solve(dX_T, B_broadcast)
    GradN = jnp.swapaxes(GradN_T, -1, -2)  # (E,6,6,3)
    
    # Hydrostatic pressure (per-element)
    p_h = L_k[:, jnp.newaxis] * jnp.ones_like(J)  # (E,6)
    
    # Deviatoric stress using JAX material model
    s_dev = dev_stress_febio_batch_jax(F, params)  # (E,6,3,3)
    s_dev = jnp.where(valid[..., jnp.newaxis, jnp.newaxis], s_dev, 0.0)
    
    # P = J (s_dev + p I) F^{-T} - EXACT NumPy algorithm
    I3_stress = jnp.eye(3)
    P = (J[..., jnp.newaxis, jnp.newaxis]) * (s_dev + p_h[..., jnp.newaxis, jnp.newaxis] * I3_stress)
    P = jnp.einsum("egij, egjk -> egik", P, FinvT)
    
    # Reference measure dV0 = |det(∂X/∂ξ)| * w_g - EXACT NumPy algorithm
    dV0 = jnp.abs(jnp.linalg.det(dX)) * wed6_w[jnp.newaxis, :]
    dV0 = jnp.where(valid, dV0, 0.0)
    
    # Node contribution P:∇_0 N (Gauss) - EXACT NumPy algorithm
    fint_e_g = jnp.einsum("egnl, egjl -> egnj", GradN, P)  # (E,6,6,3)
    
    # Element internal force f_int^e = Σ_g (…) dV0 - EXACT NumPy algorithm
    fint_e = jnp.einsum("egnj, eg -> enj", fint_e_g, dV0)  # (E,6,3)
    
    return fint_e


def compute_internal_forces_orthotropic_jax(X_ref: jnp.ndarray, U: jnp.ndarray,
                                            elems_by_type: Dict[str, jnp.ndarray],
                                            L_k: jnp.ndarray,
                                            params: Dict[str, Any]) -> jnp.ndarray:
    """
    Compute internal forces using orthotropic material model.
    
    Args:
        X_ref: (N, 3) reference coordinates
        U: (N, 3) displacements
        elems_by_type: element connectivity by type
        L_k: (E,) Lagrange multipliers
        params: orthotropic material parameters
        
    Returns:
        f_int: (N, 3) global internal force vector
    """
    N = X_ref.shape[0]
    f_int = jnp.zeros((N, 3))
    
    elem_start = 0
    for elem_type, elem_conn in elems_by_type.items():
        E = elem_conn.shape[0]
        if E == 0:
            continue
            
        # Extract L_k for this element type
        L_k_elem = L_k[elem_start:elem_start + E]
        elem_start += E
        
        if elem_type == "hex8":
            f_int_elem = compute_hex8_internal_forces_jax(X_ref, U, elem_conn, L_k_elem, params)
            # Assemble into global vector
            for e in range(E):
                for i in range(8):
                    node_idx = elem_conn[e, i]
                    f_int = f_int.at[node_idx].add(f_int_elem[e, i])
                    
        elif elem_type == "penta6":
            f_int_elem = compute_penta6_internal_forces_jax(X_ref, U, elem_conn, L_k_elem, params)
            # Assemble into global vector
            for e in range(E):
                for i in range(6):
                    node_idx = elem_conn[e, i]
                    f_int = f_int.at[node_idx].add(f_int_elem[e, i])
    
    return f_int


# Test the implementation
if __name__ == "__main__":
    print("🧪 Testing JAX Orthotropic Internal Force Computation")
    
    # Create simple test case
    N = 8  # Single hex8 element
    X_ref = jnp.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
    ], dtype=jnp.float32)
    
    U = jnp.ones((N, 3)) * 0.01  # Small displacement
    hex8_conn = jnp.array([[0, 1, 2, 3, 4, 5, 6, 7]])  # Single element
    L_k = jnp.array([0.1])  # Single Lagrange multiplier
    
    params = {
        "E1": 10, "E2": 10, "E3": 10,
        "G12": 5, "G23": 5, "G31": 5,
        "v12": 0, "v23": 0, "v31": 0,
        "c_fung": 10
    }
    
    print(f"Test problem: {N} nodes, 1 hex8 element")
    print(f"L_k: {L_k}")
    
    # Test internal force computation
    f_int_elem = compute_hex8_internal_forces_jax(X_ref, U, hex8_conn, L_k, params)
    print(f"Element internal forces shape: {f_int_elem.shape}")
    print(f"Force magnitude: {jnp.linalg.norm(f_int_elem):.6f}")
    
    # Test global assembly
    elems_by_type = {"hex8": hex8_conn}
    f_int_global = compute_internal_forces_orthotropic_jax(X_ref, U, elems_by_type, L_k, params)
    print(f"Global internal forces shape: {f_int_global.shape}")
    print(f"Global force magnitude: {jnp.linalg.norm(f_int_global):.6f}")
    
    print("✅ JAX orthotropic internal force computation test complete!")