#!/usr/bin/env python3
"""
JAX implementation of finite element shape functions and derivatives.

This module provides shape functions for hex8 and penta6 elements,
implemented entirely in JAX for automatic differentiation support.
"""

import jax
import jax.numpy as jnp
from typing import Tuple


@jax.jit
def hex8_shape_functions(xi: float, eta: float, zeta: float) -> jnp.ndarray:
    """Compute hex8 shape functions at natural coordinates (xi, eta, zeta).
    
    Args:
        xi, eta, zeta: natural coordinates [-1, 1]
        
    Returns:
        N: (8,) shape function values
    """
    # Standard hex8 shape functions
    N = jnp.array([
        (1 - xi) * (1 - eta) * (1 - zeta) / 8,  # N1
        (1 + xi) * (1 - eta) * (1 - zeta) / 8,  # N2
        (1 + xi) * (1 + eta) * (1 - zeta) / 8,  # N3
        (1 - xi) * (1 + eta) * (1 - zeta) / 8,  # N4
        (1 - xi) * (1 - eta) * (1 + zeta) / 8,  # N5
        (1 + xi) * (1 - eta) * (1 + zeta) / 8,  # N6
        (1 + xi) * (1 + eta) * (1 + zeta) / 8,  # N7
        (1 - xi) * (1 + eta) * (1 + zeta) / 8,  # N8
    ])
    return N


@jax.jit
def hex8_shape_derivatives(xi: float, eta: float, zeta: float) -> jnp.ndarray:
    """Compute hex8 shape function derivatives at natural coordinates.
    
    Args:
        xi, eta, zeta: natural coordinates [-1, 1]
        
    Returns:
        dN: (8, 3) shape function derivatives [dN/dxi, dN/deta, dN/dzeta]
    """
    # Derivatives with respect to xi
    dN_dxi = jnp.array([
        -(1 - eta) * (1 - zeta) / 8,
         (1 - eta) * (1 - zeta) / 8,
         (1 + eta) * (1 - zeta) / 8,
        -(1 + eta) * (1 - zeta) / 8,
        -(1 - eta) * (1 + zeta) / 8,
         (1 - eta) * (1 + zeta) / 8,
         (1 + eta) * (1 + zeta) / 8,
        -(1 + eta) * (1 + zeta) / 8,
    ])
    
    # Derivatives with respect to eta
    dN_deta = jnp.array([
        -(1 - xi) * (1 - zeta) / 8,
        -(1 + xi) * (1 - zeta) / 8,
         (1 + xi) * (1 - zeta) / 8,
         (1 - xi) * (1 - zeta) / 8,
        -(1 - xi) * (1 + zeta) / 8,
        -(1 + xi) * (1 + zeta) / 8,
         (1 + xi) * (1 + zeta) / 8,
         (1 - xi) * (1 + zeta) / 8,
    ])
    
    # Derivatives with respect to zeta
    dN_dzeta = jnp.array([
        -(1 - xi) * (1 - eta) / 8,
        -(1 + xi) * (1 - eta) / 8,
        -(1 + xi) * (1 + eta) / 8,
        -(1 - xi) * (1 + eta) / 8,
         (1 - xi) * (1 - eta) / 8,
         (1 + xi) * (1 - eta) / 8,
         (1 + xi) * (1 + eta) / 8,
         (1 - xi) * (1 + eta) / 8,
    ])
    
    # Stack derivatives: (8, 3)
    dN = jnp.stack([dN_dxi, dN_deta, dN_dzeta], axis=1)
    return dN


@jax.jit
def compute_jacobian_hex8(X_elem: jnp.ndarray, xi: float, eta: float, zeta: float) -> Tuple[jnp.ndarray, float]:
    """Compute jacobian matrix and determinant for hex8 element.
    
    Args:
        X_elem: (8, 3) element node coordinates
        xi, eta, zeta: natural coordinates
        
    Returns:
        J: (3, 3) jacobian matrix
        det_J: jacobian determinant
    """
    # Get shape function derivatives in natural coordinates
    dN = hex8_shape_derivatives(xi, eta, zeta)  # (8, 3)
    
    # Compute jacobian: J = sum(X_i * dN_i)
    J = jnp.einsum('ij,ik->jk', X_elem, dN)  # (3, 3)
    
    # Compute determinant
    det_J = jnp.linalg.det(J)
    
    return J, det_J


@jax.jit
def hex8_volume_integration(X_elem: jnp.ndarray) -> float:
    """Compute element volume using Gaussian quadrature.
    
    Args:
        X_elem: (8, 3) element node coordinates
        
    Returns:
        volume: element volume
    """
    # 2x2x2 Gaussian quadrature
    gauss_points = jnp.array([-1/jnp.sqrt(3), 1/jnp.sqrt(3)])
    weights = jnp.array([1.0, 1.0])
    
    volume = 0.0
    
    for i in range(2):
        for j in range(2):
            for k in range(2):
                xi = gauss_points[i]
                eta = gauss_points[j] 
                zeta = gauss_points[k]
                w = weights[i] * weights[j] * weights[k]
                
                _, det_J = compute_jacobian_hex8(X_elem, xi, eta, zeta)
                volume += w * det_J
                
    return volume


@jax.jit
def penta6_shape_functions(xi: float, eta: float, zeta: float) -> jnp.ndarray:
    """Compute penta6 shape functions at natural coordinates.
    
    For pentahedral elements, we use:
    xi, eta ∈ [0,1] with xi + eta ≤ 1 (triangular face)
    zeta ∈ [-1,1] (linear in z-direction)
    
    Args:
        xi, eta: triangular coordinates [0,1]
        zeta: linear coordinate [-1,1]
        
    Returns:
        N: (6,) shape function values
    """
    # Linear functions in zeta direction
    N_zeta_minus = (1 - zeta) / 2
    N_zeta_plus = (1 + zeta) / 2
    
    # Triangular functions in xi-eta plane
    N_tri_1 = 1 - xi - eta
    N_tri_2 = xi
    N_tri_3 = eta
    
    # Combine for 6 nodes
    N = jnp.array([
        N_tri_1 * N_zeta_minus,  # Node 1 (bottom triangle)
        N_tri_2 * N_zeta_minus,  # Node 2 (bottom triangle)
        N_tri_3 * N_zeta_minus,  # Node 3 (bottom triangle)
        N_tri_1 * N_zeta_plus,   # Node 4 (top triangle)
        N_tri_2 * N_zeta_plus,   # Node 5 (top triangle) 
        N_tri_3 * N_zeta_plus,   # Node 6 (top triangle)
    ])
    
    return N


@jax.jit
def penta6_shape_derivatives(xi: float, eta: float, zeta: float) -> jnp.ndarray:
    """Compute penta6 shape function derivatives at natural coordinates.
    
    Returns:
        dN: (6, 3) shape function derivatives [dN/dxi, dN/deta, dN/dzeta]
    """
    # Linear functions and derivatives
    N_zeta_minus = (1 - zeta) / 2
    N_zeta_plus = (1 + zeta) / 2
    dN_zeta_minus = -1/2
    dN_zeta_plus = 1/2
    
    # Derivatives with respect to xi
    dN_dxi = jnp.array([
        -N_zeta_minus,  # Node 1
         N_zeta_minus,  # Node 2  
         0,             # Node 3
        -N_zeta_plus,   # Node 4
         N_zeta_plus,   # Node 5
         0,             # Node 6
    ])
    
    # Derivatives with respect to eta
    dN_deta = jnp.array([
        -N_zeta_minus,  # Node 1
         0,             # Node 2
         N_zeta_minus,  # Node 3
        -N_zeta_plus,   # Node 4
         0,             # Node 5
         N_zeta_plus,   # Node 6
    ])
    
    # Derivatives with respect to zeta
    dN_dzeta = jnp.array([
        (1 - xi - eta) * dN_zeta_minus,  # Node 1
        xi * dN_zeta_minus,              # Node 2
        eta * dN_zeta_minus,             # Node 3
        (1 - xi - eta) * dN_zeta_plus,   # Node 4
        xi * dN_zeta_plus,               # Node 5
        eta * dN_zeta_plus,              # Node 6
    ])
    
    # Stack derivatives: (6, 3)
    dN = jnp.stack([dN_dxi, dN_deta, dN_dzeta], axis=1)
    return dN


@jax.jit
def compute_jacobian_penta6(X_elem: jnp.ndarray, xi: float, eta: float, zeta: float) -> Tuple[jnp.ndarray, float]:
    """Compute jacobian matrix and determinant for penta6 element.
    
    Args:
        X_elem: (6, 3) element node coordinates
        xi, eta: triangular coordinates [0,1]
        zeta: linear coordinate [-1,1]
        
    Returns:
        J: (3, 3) jacobian matrix
        det_J: jacobian determinant
    """
    # Get shape function derivatives
    dN = penta6_shape_derivatives(xi, eta, zeta)  # (6, 3)
    
    # Compute jacobian
    J = jnp.einsum('ij,ik->jk', X_elem, dN)  # (3, 3)
    
    # Compute determinant
    det_J = jnp.linalg.det(J)
    
    return J, det_J


@jax.jit
def penta6_volume_integration(X_elem: jnp.ndarray) -> float:
    """Compute element volume using Gaussian quadrature.
    
    Args:
        X_elem: (6, 3) element node coordinates
        
    Returns:
        volume: element volume
    """
    # Triangular integration points (3-point rule)
    tri_points = jnp.array([
        [1/6, 1/6],
        [2/3, 1/6], 
        [1/6, 2/3]
    ])
    tri_weights = jnp.array([1/6, 1/6, 1/6])  # Total weight = 0.5 (triangle area)
    
    # Linear integration points (2-point Gauss)
    lin_points = jnp.array([-1/jnp.sqrt(3), 1/jnp.sqrt(3)])
    lin_weights = jnp.array([1.0, 1.0])
    
    volume = 0.0
    
    for i in range(3):  # Triangle points
        for j in range(2):  # Linear points
            xi = tri_points[i, 0]
            eta = tri_points[i, 1]
            zeta = lin_points[j]
            w = tri_weights[i] * lin_weights[j]
            
            _, det_J = compute_jacobian_penta6(X_elem, xi, eta, zeta)
            volume += w * det_J
            
    return volume


if __name__ == "__main__":
    print("🧪 Testing JAX shape functions...")
    
    # Test hex8 at center
    N = hex8_shape_functions(0.0, 0.0, 0.0)
    print(f"Hex8 shape functions at center: {N}")
    print(f"Sum: {jnp.sum(N):.6f} (should be 1.0)")
    
    # Test derivatives
    dN = hex8_shape_derivatives(0.0, 0.0, 0.0)
    print(f"Hex8 derivatives shape: {dN.shape}")
    
    # Test penta6
    N_penta = penta6_shape_functions(1/3, 1/3, 0.0)
    print(f"Penta6 shape functions at center: {N_penta}")
    print(f"Sum: {jnp.sum(N_penta):.6f} (should be 1.0)")
    
    print("✅ Shape functions test completed!")