#!/usr/bin/env python3
"""
Fix JAX integration by exactly matching NumPy implementation.
"""

import numpy as np
import jax.numpy as jnp
import sys

sys.path.append('.')

from test_identical_conditions import load_reference_data
from material_jax_orthotropic import dev_stress_febio_batch_jax


def compute_hex8_internal_forces_jax_fixed(X_ref: jnp.ndarray, U: jnp.ndarray,
                                           hex8_conn: jnp.ndarray, L_k: jnp.ndarray,
                                           params: dict) -> jnp.ndarray:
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


def test_fixed_implementation():
    """Test the fixed implementation against NumPy."""
    print("🧪 Testing Fixed JAX Implementation")
    print("=" * 50)
    
    # Load reference data
    X_ref, U_ref, L_k, elems_by_type, _, _, _, pressure, params = load_reference_data()
    
    # Extract first hex8 element
    hex8_conn = elems_by_type['hex8']
    first_elem = hex8_conn[0]
    L_k_first = L_k[0]
    
    print(f"Testing single element:")
    print(f"  Element: {first_elem}")
    print(f"  L_k: {L_k_first:.6f}")
    
    # NumPy reference
    from loss_res import assemble_internal_hex8_batch_np_fast
    hex8_single = np.array([first_elem])
    p_hex8_single = np.array([L_k_first])
    
    f_int_numpy = assemble_internal_hex8_batch_np_fast(
        X_ref, X_ref + U_ref, hex8_single, params,
        p_hex8=p_hex8_single, k_vol=0.0, vol_model="none"
    )
    f_int_numpy_norm = np.linalg.norm(f_int_numpy)
    
    print(f"NumPy force norm: {f_int_numpy_norm:.6f}")
    
    # Fixed JAX implementation
    X_ref_jax = jnp.array(X_ref)
    U_ref_jax = jnp.array(U_ref)
    hex8_single_jax = jnp.array(hex8_single)
    L_k_single_jax = jnp.array([L_k_first])
    
    f_int_jax_fixed = compute_hex8_internal_forces_jax_fixed(
        X_ref_jax, U_ref_jax, hex8_single_jax, L_k_single_jax, params
    )
    f_int_jax_fixed_norm = jnp.linalg.norm(f_int_jax_fixed)
    
    print(f"Fixed JAX force norm: {f_int_jax_fixed_norm:.6f}")
    
    # Compare
    ratio = float(f_int_jax_fixed_norm) / float(f_int_numpy_norm)
    print(f"Ratio (Fixed JAX/NumPy): {ratio:.6f}")
    
    # Element-wise comparison
    max_diff = jnp.max(jnp.abs(f_int_jax_fixed - jnp.array(f_int_numpy)))
    print(f"Max absolute difference: {max_diff:.2e}")
    
    success = abs(ratio - 1.0) < 0.01  # Less than 1% difference
    print(f"{'✅ SUCCESS' if success else '❌ STILL DIFFERENT'}: Fixed implementation")
    
    return success, ratio


def main():
    """Main function to test the fix."""
    success, ratio = test_fixed_implementation()
    
    if success:
        print(f"\n🎉 JAX implementation fixed!")
        print(f"   Ready to update physics_jax_orthotropic.py")
    else:
        print(f"\n🔍 Still investigating...")
        print(f"   Ratio: {ratio:.6f}")
        print(f"   Need to check remaining differences")


if __name__ == "__main__":
    main()