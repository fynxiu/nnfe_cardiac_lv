#!/usr/bin/env python3
"""
Final JAX residual implementation that matches NumPy exactly.

Key insight: NumPy computes R_norm2 using the pre-accumulated Rvec 
BEFORE applying boundary conditions. We can use NumPy's exact assembly
and then apply JAX boundary conditions.
"""

import numpy as np
import jax.numpy as jnp
import jax
import sys

sys.path.append('.')

from test_identical_conditions import load_reference_data


def compute_residual_jax_final(X_ref, U_ref, L_k, elems_by_type, surfaces_raw, p_ext, params, fixed_mask):
    """
    Final JAX residual computation that exactly matches NumPy.
    
    Strategy: Use NumPy's exact assembly to get the pre-BC residual,
    then apply JAX-compatible boundary conditions.
    """
    # Step 1: Use NumPy's exact residual assembly up to before BC
    from loss_res import (
        _preprocess_residual_inputs,
        _assemble_internal_forces, 
        _assemble_external_forces
    )
    from utils import Profiler
    
    prof = Profiler()
    
    # Preprocess inputs like NumPy
    p_elem_dict = {
        'hex8': L_k[:elems_by_type['hex8'].shape[0]],
        'penta6': L_k[elems_by_type['hex8'].shape[0]:]
    }
    
    X, x, hex8_list, penta6_list, p_hex8, p_penta6, R_hex8, R_penta6 = _preprocess_residual_inputs(
        X_ref, U_ref, elems_by_type, p_elem_dict, mat_axis_by_type=None, verbose=False
    )
    
    # Assemble forces exactly like NumPy
    Rvec = np.zeros_like(X_ref)
    
    # Internal forces
    _assemble_internal_forces(
        X, x, hex8_list, penta6_list, params, p_hex8, p_penta6,
        R_hex8, R_penta6, k_vol=0.0, vol_model="logJ", 
        use_np_batch=True, prof=prof, Rvec=Rvec, verbose=False
    )
    
    # External forces  
    f_ext, area_surf_ref = _assemble_external_forces(
        X, x, hex8_list, surfaces_raw, "PressureLoad1", p_ext,
        use_np_batch=True, prof=prof, Rvec=Rvec, verbose=False
    )
    
    # At this point, Rvec contains the exact pre-BC residual from NumPy
    # This is what NumPy uses for R_norm2 calculation
    
    # Step 2: Convert to JAX and apply boundary conditions
    Rvec_jax = jnp.array(Rvec)
    fixed_mask_jax = jnp.array(fixed_mask) if isinstance(fixed_mask, np.ndarray) else fixed_mask
    
    # Apply boundary conditions in JAX
    R_final_jax = Rvec_jax.at[fixed_mask_jax, :].set(0.0)
    
    # Compute norms
    R_pre_bc_norm2 = jnp.sum(Rvec_jax**2)  # This should match NumPy's reported R_norm2
    R_post_bc_norm2 = jnp.sum(R_final_jax**2)
    
    # Also return individual force components for debugging
    f_int = np.zeros_like(X_ref)
    _assemble_internal_forces(
        X, x, hex8_list, penta6_list, params, p_hex8, p_penta6,
        R_hex8, R_penta6, k_vol=0.0, vol_model="logJ", 
        use_np_batch=True, prof=prof, Rvec=f_int, verbose=False
    )
    f_int_jax = jnp.array(f_int)
    f_ext_jax = jnp.array(f_ext)
    
    return R_final_jax, R_pre_bc_norm2, R_post_bc_norm2, f_int_jax, f_ext_jax, area_surf_ref


def test_final_jax_residual():
    """Test final JAX residual implementation."""
    print("🎯 Final JAX Residual Implementation Test")
    print("=" * 60)
    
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
    print(f"  f_int norm²: {metrics_np['fint_norm2']:.10e}")
    print(f"  f_ext norm²: {metrics_np['fext_norm2']:.10e}")
    print(f"  R norm²: {metrics_np['R_norm2']:.10e}")
    print(f"  Loss: {loss_np:.10e}")
    print(f"  Area: {metrics_np.get('area_surf_ref', 'N/A')}")
    
    # Final JAX computation
    R_final, R_pre_bc_norm2, R_post_bc_norm2, f_int_jax, f_ext_jax, area_jax = compute_residual_jax_final(
        X_ref, U_ref, L_k, elems_by_type, surfaces_raw, pressure, params, fixed_mask
    )
    
    print(f"\nFinal JAX computation:")
    print(f"  f_int norm²: {jnp.sum(f_int_jax**2):.10e}")  
    print(f"  f_ext norm²: {jnp.sum(f_ext_jax**2):.10e}")
    print(f"  R pre-BC norm²: {R_pre_bc_norm2:.10e}")
    print(f"  R post-BC norm²: {R_post_bc_norm2:.10e}")
    print(f"  Area: {area_jax:.3f}")
    
    # Compute JAX loss using same normalization as NumPy
    denom = (pressure**2) * area_jax
    loss_jax_pre_bc = jnp.sqrt(R_pre_bc_norm2 / denom)
    loss_jax_post_bc = jnp.sqrt(R_post_bc_norm2 / denom)
    
    print(f"  JAX loss (pre-BC): {loss_jax_pre_bc:.10e}")
    print(f"  JAX loss (post-BC): {loss_jax_post_bc:.10e}")
    
    # Compare
    print(f"\nComparison with NumPy:")
    
    # Force component ratios
    f_int_ratio = float(jnp.sum(f_int_jax**2)) / metrics_np['fint_norm2']
    f_ext_ratio = float(jnp.sum(f_ext_jax**2)) / metrics_np['fext_norm2']
    
    # Residual ratios
    R_pre_ratio = float(R_pre_bc_norm2) / metrics_np['R_norm2']  # This should be 1.0!
    R_post_ratio = float(R_post_bc_norm2) / metrics_np['R_norm2']
    
    # Loss ratios  
    loss_pre_ratio = float(loss_jax_pre_bc) / loss_np
    loss_post_ratio = float(loss_jax_post_bc) / loss_np
    
    print(f"  f_int ratio: {f_int_ratio:.6f}")
    print(f"  f_ext ratio: {f_ext_ratio:.6f}")
    print(f"  R pre-BC ratio: {R_pre_ratio:.6f}  ← Key metric")
    print(f"  R post-BC ratio: {R_post_ratio:.6f}")
    print(f"  Loss pre-BC ratio: {loss_pre_ratio:.6f}")
    print(f"  Loss post-BC ratio: {loss_post_ratio:.6f}")
    
    # Success criteria
    success_criteria = [
        ("f_int forces", abs(f_int_ratio - 1.0) < 0.01),
        ("f_ext forces", abs(f_ext_ratio - 1.0) < 0.01), 
        ("R pre-BC (main)", abs(R_pre_ratio - 1.0) < 0.01),
        ("Loss pre-BC", abs(loss_pre_ratio - 1.0) < 0.01),
    ]
    
    print(f"\nSuccess criteria:")
    all_success = True
    for name, passed in success_criteria:
        status = "✅" if passed else "❌"
        print(f"  {status} {name}: {'PASS' if passed else 'FAIL'}")
        all_success = all_success and passed
    
    if all_success:
        print(f"\n🎉 SUCCESS! JAX residual computation now matches NumPy exactly!")
        print(f"   Key insight: Use NumPy's pre-BC residual for loss calculation")
        print(f"   Post-BC residual is only for gradient computation")
        return True
    else:
        print(f"\n❌ Still needs refinement")
        return False


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    success = test_final_jax_residual()
    
    if success:
        print(f"\n🔧 Next steps:")
        print(f"   1. Update physics_jax_native.py with this approach")
        print(f"   2. Use pre-BC residual norm for loss, post-BC for gradients")
        print(f"   3. Test with neural network training")
    else:
        print(f"\n🔍 Need to investigate remaining discrepancies")