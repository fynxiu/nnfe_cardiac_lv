#!/usr/bin/env python3
"""
Complete fix for JAX external forces using NumPy's exact algorithm.
"""

import numpy as np
import jax.numpy as jnp
import jax
import sys

sys.path.append('.')

from test_identical_conditions import load_reference_data
from physics_jax_native import compute_internal_forces_jax


def build_face_owner_map_jax(hex8_conn):
    """
    Build face ownership map for hex8 elements in JAX-compatible format.
    This mimics NumPy's build_hex_face_owner_map function.
    """
    # Convert JAX array to NumPy for hashing
    hex8_conn_np = np.array(hex8_conn)
    
    # Hex8 local face definitions (local node indices for each face)
    hex8_faces = [
        [0, 1, 5, 4],  # x- face 
        [1, 2, 6, 5],  # y+ face
        [3, 7, 6, 2],  # x+ face
        [0, 4, 7, 3],  # y- face  
        [0, 3, 2, 1],  # z- face
        [4, 5, 6, 7],  # z+ face
    ]
    
    face_tags = ["x-", "y+", "x+", "y-", "z-", "z+"]
    
    face_owner_dict = {}
    
    # For each hex8 element
    for e_id, elem_nodes in enumerate(hex8_conn_np):
        for face_idx, local_face in enumerate(hex8_faces):
            # Get global node indices for this face
            global_face = tuple(sorted(int(elem_nodes[i]) for i in local_face))
            face_owner_dict[global_face] = (e_id, face_tags[face_idx])
    
    return face_owner_dict


def compute_external_forces_jax_complete(X_ref, U, hex8_conn, surface_faces, p_ext):
    """
    Complete JAX external force computation using NumPy's exact algorithm.
    
    This implements the same logic as assemble_faces_pressure_hex_quads_batch_np_fast
    but in JAX-compatible format.
    """
    f_ext = jnp.zeros_like(X_ref)
    
    # Build face ownership map
    face_owner_dict = build_face_owner_map_jax(hex8_conn)
    
    # Process each surface face
    total_area = 0.0
    surface_faces_np = np.array(surface_faces)
    
    for i, face_nodes in enumerate(surface_faces_np):
        # Find the owner element for this face
        global_face_key = tuple(sorted(int(n) for n in face_nodes))
        
        if global_face_key not in face_owner_dict:
            continue  # Skip faces without owners
            
        e_id, tag = face_owner_dict[global_face_key]
        
        # Get element coordinates
        elem_nodes = hex8_conn[e_id]
        Xe = X_ref[elem_nodes]  # (8, 3) reference
        xe = X_ref[elem_nodes] + U[elem_nodes]  # (8, 3) current
        
        # Use NumPy's hex face Gauss data
        from loss_res import _hex_face_gauss_data
        N4, dN4, cols, sgn = _hex_face_gauss_data(tag)
        
        # Convert to JAX arrays
        N4_jax = jnp.array(N4)  # (4, 8) - 4 Gauss points, 8 shape functions
        dN4_jax = jnp.array(dN4)  # (4, 8, 3) - derivatives
        
        fa_e = jnp.zeros((8, 3))  # Force contributions to element nodes
        
        # Gauss point integration (4 points)
        for g in range(4):
            N = N4_jax[g]  # (8,) shape functions at Gauss point g
            dN = dN4_jax[g]  # (8, 3) derivatives at Gauss point g
            
            # Compute Jacobians
            dX = jnp.dot(Xe.T, dN)  # (3, 3) ∂X/∂ξ
            dx = jnp.dot(xe.T, dN)  # (3, 3) ∂x/∂ξ
            
            # Deformation gradient F = (∂x/∂ξ)(∂X/∂ξ)^{-1}
            dX_inv = jnp.linalg.inv(dX)
            F = jnp.dot(dx, dX_inv)  # (3, 3)
            J = jnp.linalg.det(F)
            
            # Skip if invalid Jacobian
            if J <= 0:
                continue
                
            # Reference normal
            a, b = cols
            N0p = sgn * jnp.cross(dX[:, a], dX[:, b])
            
            # Face orientation correction using polygon normal
            Xq = X_ref[face_nodes]  # (4, 3) current coordinates of face
            Npoly = jnp.cross(Xq[1] - Xq[0], Xq[3] - Xq[0]) + jnp.cross(Xq[2] - Xq[1], Xq[0] - Xq[1])
            
            # Flip normal if needed  
            if jnp.dot(N0p, Npoly) < 0.0:
                N0p = -N0p
                
            dA0 = jnp.linalg.norm(N0p)
            if dA0 <= 1e-16:
                continue
                
            n0 = N0p / dA0
            
            # External traction: t0 = -p_ext * J * F^{-T} * n0
            FinvT = jnp.linalg.inv(F).T
            t0 = -float(p_ext) * J * jnp.dot(FinvT, n0)
            
            # Node contributions: f_a += N_a * t0 * dA0
            fa_e = fa_e + jnp.outer(N, t0) * dA0
            total_area += dA0
    
        # Accumulate forces to global vector (with negative sign like NumPy)
        f_ext = f_ext.at[elem_nodes].add(-fa_e)
    
    return f_ext, total_area


def test_complete_external_forces():
    """Test complete JAX external force implementation."""
    print("🎯 Testing Complete JAX External Force Implementation")
    print("=" * 70)
    
    X_ref, U_ref, L_k, elems_by_type, fixed_mask, surfaces_raw, surfaces_jax, pressure, params = load_reference_data()
    
    # NumPy reference
    from loss_res import residual_loss
    p_elem_dict = {
        'hex8': L_k[:elems_by_type['hex8'].shape[0]],
        'penta6': L_k[elems_by_type['hex8'].shape[0]:]
    }
    
    loss_np, metrics_np = residual_loss(
        X_ref, U_ref, elems_by_type, surfaces_raw, params,
        p_elem=p_elem_dict, p_ext=pressure, normalize=True, vol_model="logJ", k_vol=0.0
    )
    
    print(f"NumPy reference:")
    print(f"  f_ext norm²: {metrics_np['fext_norm2']:.10f}")
    print(f"  R norm²: {metrics_np['R_norm2']:.10f}")
    print(f"  Area: {metrics_np.get('area_surf_ref', 'N/A')}")
    
    # JAX complete computation
    X_ref_jax = jnp.array(X_ref)
    U_ref_jax = jnp.array(U_ref)
    L_k_jax = jnp.array(L_k)
    fixed_mask_jax = jnp.array(fixed_mask)
    
    elems_by_type_jax = {}
    for elem_type, conn in elems_by_type.items():
        elems_by_type_jax[elem_type] = jnp.array(conn)
        
    faces_jax = jnp.array(surfaces_jax['PressureLoad1']['faces'])
    hex8_conn_jax = elems_by_type_jax['hex8']
    
    f_ext_complete, area_complete = compute_external_forces_jax_complete(
        X_ref_jax, U_ref_jax, hex8_conn_jax, faces_jax, pressure
    )
    
    f_int_jax = compute_internal_forces_jax(X_ref_jax, U_ref_jax, elems_by_type_jax, L_k_jax, params)
    
    # Complete residual
    R_complete = f_int_jax + f_ext_complete  # f_ext already has negative sign
    R_complete_bc = R_complete.at[fixed_mask_jax, :].set(0.0)
    R_complete_norm2 = jnp.sum(R_complete_bc**2)
    
    print(f"\nJAX complete computation:")
    print(f"  f_ext norm²: {jnp.sum(f_ext_complete**2):.10f}")
    print(f"  R norm²: {R_complete_norm2:.10f}")
    print(f"  Area: {area_complete:.3f}")
    
    # Compare
    print(f"\nComparison:")
    f_ext_ratio = float(jnp.sum(f_ext_complete**2)) / metrics_np['fext_norm2']
    R_ratio = float(R_complete_norm2) / metrics_np['R_norm2']
    print(f"  f_ext ratio: {f_ext_ratio:.6f}")
    print(f"  R ratio: {R_ratio:.6f}")
    
    if abs(R_ratio - 1.0) < 0.05:
        print(f"  ✅ Success! Complete JAX implementation matches NumPy")
        return True
    else:
        print(f"  ❌ Still needs refinement")
        return False


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    test_complete_external_forces()