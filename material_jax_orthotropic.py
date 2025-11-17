#!/usr/bin/env python3
"""
JAX implementation of orthotropic Fung material model.
Direct port of dev_stress_febio from loss_res.py.
"""

import jax.numpy as jnp
import jax
from typing import Dict, Any, Optional


def _prep_mu_lam_jax(params: Dict[str, Any]):
    """
    JAX version of _prep_mu_lam.
    Prepare shear moduli mu[i] and lambda-like coupling matrix (from compliance).
    """
    # Avoid forcing float32; use JAX default dtype (possibly float64) for parity
    E1, E2, E3 = jnp.asarray(params["E1"]), jnp.asarray(params["E2"]), jnp.asarray(params["E3"])
    G12, G23, G31 = jnp.asarray(params["G12"]), jnp.asarray(params["G23"]), jnp.asarray(params["G31"])
    v12, v23, v31 = jnp.asarray(params["v12"]), jnp.asarray(params["v23"]), jnp.asarray(params["v31"])
    
    mu0 = G12 + G31 - G23
    mu1 = G12 - G31 + G23
    mu2 = -G12 + G31 + G23
    mu = jnp.array([mu0, mu1, mu2])
    
    lam = jnp.array([
        [1.0 / E1, -v12 / E1, -v31 / E3],
        [-v12 / E1, 1.0 / E2, -v23 / E2],
        [-v31 / E3, -v23 / E2, 1.0 / E3],
    ])
    
    cinv = jnp.linalg.inv(lam)  # invert compliance to get stiffness-like
    lam = cinv.copy()
    lam = lam.at[0, 0].add(-2 * mu[0])
    lam = lam.at[1, 1].add(-2 * mu[1]) 
    lam = lam.at[2, 2].add(-2 * mu[2])
    
    # Enforce symmetry (matches NumPy path)
    lam = 0.5 * (lam + lam.T)
    return mu, lam


def dev_stress_febio_jax(F: jnp.ndarray, params: Dict[str, Any], Rloc: Optional[jnp.ndarray] = None):
    """
    JAX version of dev_stress_febio.
    Compute orthotropic deviatoric Cauchy stress (FEBio-inspired).
    
    Args:
        F: (3,3) deformation gradient
        params: dict with orthotropic parameters incl. 'c_fung'
        Rloc: (3,3) local material axes; columns are a1,a2,a3 (optional)
    
    Returns:
        s_dev: (3,3) deviatoric Cauchy stress
    """
    c_fung = jnp.asarray(params["c_fung"]) 
    mu, lam = _prep_mu_lam_jax(params)
    
    J = jnp.linalg.det(F)
    # JAX-safe check for bad J
    J = jnp.maximum(J, 1e-12)  # Avoid division by zero
    Jm13 = J ** (-1.0 / 3.0)
    Fd = F * Jm13
    
    b = Fd @ Fd.T
    c = Fd.T @ Fd
    c2 = c @ c
    eye3 = jnp.eye(3)
    
    Qax = eye3 if Rloc is None else Rloc
    
    # Compute K, L, A arrays
    K = jnp.zeros(3)
    L = jnp.zeros(3)
    A = jnp.zeros((3, 3, 3))  # Store A[i] matrices
    
    bmi = b - eye3
    
    for i in range(3):
        a0 = Qax[:, i]
        K_i = a0 @ (c @ a0)
        L_i = a0 @ (c2 @ a0)
        
        K = K.at[i].set(K_i)
        L = L.at[i].set(L_i)
        
        # Compute ai = (Fd @ a0) / sqrt(max(K[i], 1e-30))
        ai = (Fd @ a0) / jnp.sqrt(jnp.maximum(K_i, 1e-30))
        A_i = jnp.outer(ai, ai)
        A = A.at[i].set(A_i)
    
    # Compute Qv
    Qv = 0.0
    for i in range(3):
        Qv += 2.0 * mu[i] * (L[i] - 2.0 * K[i] + 1.0)
        for j in range(3):
            Qv += lam[i, j] * (K[i] - 1.0) * (K[j] - 1.0)
    
    # Guard against overflow in exponential: clip exponent to a safe range
    expo = Qv / (4.0 * c_fung)
    expo = jnp.clip(expo, -60.0, 60.0)
    eQ = jnp.exp(expo)
    
    # Compute stress
    s = jnp.zeros((3, 3))
    for i in range(3):
        # 2 * mu_i * K_i * sym(A_i * bmi)
        term1 = (A[i] @ bmi + bmi @ A[i].T) * (mu[i] * K[i])
        s += term1
        
        for j in range(3):
            term2 = 0.5 * lam[i, j] * ((K[i] - 1.0) * K[j] * A[j] + (K[j] - 1.0) * K[i] * A[i])
            s += term2
    
    s *= eQ / (2.0 * J)
    
    tr = jnp.trace(s)
    return s - (tr / 3.0) * eye3


def dev_stress_febio_batch_jax(F: jnp.ndarray, params: Dict[str, Any], R: Optional[jnp.ndarray] = None):
    """
    Batched JAX version of dev_stress_febio for multiple deformation gradients.
    
    Args:
        F: (..., 3, 3) deformation gradients
        params: dict with orthotropic parameters
        R: (..., 3, 3) local material axes (optional)
        
    Returns:
        s_dev: (..., 3, 3) deviatoric Cauchy stresses
    """
    # Get original shape and flatten to 2D
    original_shape = F.shape[:-2]  # All dimensions except last 2
    F_flat = F.reshape(-1, 3, 3)  # (N, 3, 3)
    
    if R is not None:
        R_flat = R.reshape(-1, 3, 3)  # (N, 3, 3)
        stress_flat = jax.vmap(lambda f, r: dev_stress_febio_jax(f, params, r))(F_flat, R_flat)
    else:
        stress_flat = jax.vmap(lambda f: dev_stress_febio_jax(f, params, None))(F_flat)
    
    # Reshape back to original shape
    return stress_flat.reshape(original_shape + (3, 3))


# Test function
if __name__ == "__main__":
    print("🧪 Testing JAX Orthotropic Fung Material Model")
    
    # Test parameters (same as t1_lk.py)
    params = {
        "E1": 10, "E2": 10, "E3": 10,
        "G12": 5, "G23": 5, "G31": 5, 
        "v12": 0, "v23": 0, "v31": 0,
        "c_fung": 10
    }
    
    # Test deformation gradient (small deformation)
    F = jnp.eye(3) + 0.01 * jnp.array([[0.1, 0.05, 0.02],
                                       [0.05, 0.1, 0.03],
                                       [0.02, 0.03, 0.1]])
    
    print(f"Test F:\n{F}")
    
    # Compute stress
    stress = dev_stress_febio_jax(F, params)
    print(f"JAX stress:\n{stress}")
    
    # Test batch version
    F_batch = jnp.stack([F, F * 1.1, F * 0.9])  # 3 different F matrices
    stress_batch = dev_stress_febio_batch_jax(F_batch, params)
    print(f"Batch stress shape: {stress_batch.shape}")
    print(f"Batch stress[0] matches single: {jnp.allclose(stress_batch[0], stress)}")
    
    print("✅ JAX orthotropic material model implementation complete!")
