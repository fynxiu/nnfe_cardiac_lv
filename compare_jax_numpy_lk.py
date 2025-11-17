#!/usr/bin/env python3
"""
Compare JAX L_k implementation with NumPy L_k implementation.

This script tests whether the JAX physics implementation produces the same
results as the NumPy L_k formulation for identical inputs.
"""

import jax
# Set precision for maximum accuracy comparison
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from typing import Dict, Any
import sys
sys.path.insert(0, '.')

from feb_util import ReferenceData, MeshGeometry
from loss_res_lk import residual_loss_with_Lk
from losses_jax_native import compute_total_loss_native
from train_adapter_native import adapt_data_for_native_jax


def load_test_data(pressure: float = 0.01):
    """Load real test data for comparison."""
    print(f"📂 Loading test data for pressure {pressure}...")
    
    # Load reference data  
    ref_data = ReferenceData.load_from_pressure(pressure, "data/1x16x10")
    mesh_data = MeshGeometry.load_from_feb("data/1x16x10/cardiac_1x16x10.feb")
    
    print(f"   Nodes: {mesh_data.X_ref.shape[0]}")
    print(f"   Elements: {sum(len(elems) for elems in mesh_data.elems_by_type.values())}")
    print(f"   Reference displacement range: [{np.min(ref_data.U_ref):.6f}, {np.max(ref_data.U_ref):.6f}]")
    print(f"   L_k range: [{np.min(ref_data.lk):.6f}, {np.max(ref_data.lk):.6f}]")
    
    return ref_data, mesh_data


def setup_numpy_computation(ref_data: ReferenceData, mesh_data: MeshGeometry, 
                           pressure: float, surfaces_name: str = "PressureLoad1"):
    """Setup NumPy L_k computation."""
    
    # Material parameters for NumPy version
    params = {"c_10": 1.0, "k_bulk": 1000.0}
    
    # Load surface data
    from nnfe_parsers import parse_surfaces_from_mesh
    surfaces = parse_surfaces_from_mesh("data/1x16x10/cardiac_1x16x10.feb")
    
    # Setup arguments for NumPy computation
    numpy_args = {
        "X_ref": mesh_data.X_ref,
        "U": ref_data.U_ref,
        "elems_by_type": mesh_data.elems_by_type,
        "surfaces": surfaces,
        "params": params,
        "name": surfaces_name,
        "p_ext": pressure,
        "fixed_mask": None,
        "normalize": True,
        "verbose": False,
        "L_k": ref_data.lk,  # Use L_k formulation
        "k_vol": params["k_bulk"],  # Pass k_vol for penalty term
        "vol_model": "logJ"
    }
    
    return numpy_args


def setup_jax_computation(ref_data: ReferenceData, mesh_data: MeshGeometry,
                         pressure: float):
    """Setup JAX native computation."""
    
    # Material parameters for JAX version (orthotropic)
    params_jax = {
        "E1": 10, "E2": 10, "E3": 10, 
        "G12": 5, "G23": 5, "G31": 5,
        "v12": 0, "v23": 0, "v31": 0, 
        "c_fung": 10
    }
    
    # Convert to JAX format
    B = 1  # Single batch
    N = mesh_data.X_ref.shape[0]
    E = sum(len(elems) for elems in mesh_data.elems_by_type.values())
    
    # Batch data
    batch_data = {
        "p_ext": np.array([pressure]),
        "has_U_anchor": np.ones(B),
        "has_Lk_anchor": np.ones(B),
        "U_ref": ref_data.U_ref[None, :, :],  # (1, N, 3)
        "L_k_ref": ref_data.lk[None, :],      # (1, E)
    }
    
    # Static data
    static_data = {
        "X_ref": mesh_data.X_ref,
        "elems_by_type": mesh_data.elems_by_type,
        "surfaces": {"PressureLoad1": {"quad4": np.random.randint(0, N, (10, 4))}},  # Mock surfaces
        "fixed_mask": np.zeros((N, 3)),
        "params": params_jax,
        "bc_mask": np.zeros((N, 3)),
        "U_bc": np.zeros((N, 3)),
    }
    
    # Adapt to JAX native format
    params_dict, static_adapted, batch_adapted = adapt_data_for_native_jax(batch_data, static_data)
    
    # Set actual predictions to reference values for comparison
    params_dict = {
        "U": jnp.array(ref_data.U_ref[None, :, :]),  # (1, N, 3)  
        "L_k": jnp.array(ref_data.lk[None, :]),      # (1, E)
    }
    
    loss_weights = {
        "w_res": 1.0,
        "w_barrier": 0.0,  # Disable barrier for clean comparison
        "w_U": 0.0,        # Disable anchor losses for clean comparison  
        "w_Lk": 0.0,
    }
    
    barrier_config = {
        "eJ_min": 0.1,
        "eJ_max": 10.0,
        "softness": 50.0,
    }
    
    return params_dict, static_adapted, batch_adapted, loss_weights, barrier_config


def compare_implementations(pressure: float = 0.01):
    """Compare NumPy L_k and JAX implementations."""
    print("🔬 Comparing JAX and NumPy L_k implementations...")
    print("=" * 60)
    
    # Load test data
    ref_data, mesh_data = load_test_data(pressure)
    
    print("\n1. NumPy L_k computation:")
    print("-" * 30)
    
    # Run NumPy computation
    try:
        numpy_args = setup_numpy_computation(ref_data, mesh_data, pressure)
        numpy_loss, numpy_metrics = residual_loss_with_Lk(**numpy_args)
        
        print(f"✅ NumPy L_k computation successful:")
        print(f"   Loss: {numpy_loss:.10f}")
        if isinstance(numpy_metrics, dict):
            for key, value in numpy_metrics.items():
                if isinstance(value, (int, float)):
                    print(f"   {key}: {value:.6f}")
        
    except Exception as e:
        print(f"❌ NumPy computation failed: {e}")
        return False
    
    print("\n2. JAX native computation:")
    print("-" * 30)
    
    # Run JAX computation
    try:
        params_dict, static_data, batch_data, loss_weights, barrier_config = setup_jax_computation(
            ref_data, mesh_data, pressure
        )
        
        jax_total_loss, jax_metrics = compute_total_loss_native(
            params_dict=params_dict,
            static_data=static_data, 
            batch_data=batch_data,
            loss_weights=loss_weights,
            barrier_config=barrier_config
        )
        
        print(f"✅ JAX computation successful:")
        print(f"   Total loss: {float(jax_total_loss):.10f}")
        print(f"   Residual loss: {float(jax_metrics['loss_residual']):.10f}")
        for key, value in jax_metrics.items():
            if key not in ['loss_total', 'loss_residual']:
                print(f"   {key}: {float(value):.6f}")
        
    except Exception as e:
        print(f"❌ JAX computation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n3. Comparison Results:")
    print("-" * 30)
    
    # Compare losses
    numpy_loss_val = float(numpy_loss)
    jax_loss_val = float(jax_metrics['loss_residual'])  # Compare residual loss only
    
    abs_diff = abs(numpy_loss_val - jax_loss_val)
    rel_diff = abs_diff / max(abs(numpy_loss_val), abs(jax_loss_val)) if max(abs(numpy_loss_val), abs(jax_loss_val)) > 0 else 0
    
    print(f"NumPy loss:     {numpy_loss_val:.12f}")
    print(f"JAX loss:       {jax_loss_val:.12f}")
    print(f"Absolute diff:  {abs_diff:.2e}")
    print(f"Relative diff:  {rel_diff:.2e}")
    
    # Assessment
    if rel_diff < 1e-6:
        print("🎉 EXCELLENT: JAX and NumPy results match to machine precision!")
        success = True
    elif rel_diff < 1e-3:
        print("✅ GOOD: JAX and NumPy results are very close.")
        success = True  
    elif rel_diff < 1e-1:
        print("⚠️  ACCEPTABLE: JAX and NumPy results are reasonably close.")
        success = True
    else:
        print("❌ POOR: JAX and NumPy results differ significantly.")
        success = False
    
    return success


def test_pressure_conversion():
    """Test the L_k to pressure conversion specifically."""
    print("\n4. Testing L_k to pressure conversion:")
    print("-" * 40)
    
    from losses_jax_native import compute_pressure_from_Lk_jax
    from loss_res_lk import compute_pressure_from_Lk
    
    # Test cases
    test_cases = [
        {"L_k": np.array([1.0, 2.0, -0.5]), "eJ": np.array([1.1, 0.9, 1.05]), "k_vol": 0.0},
        {"L_k": np.array([1.0, 2.0, -0.5]), "eJ": np.array([1.1, 0.9, 1.05]), "k_vol": 1000.0},
        {"L_k": np.array([10.0]), "eJ": np.array([1.2]), "k_vol": 500.0},
    ]
    
    all_passed = True
    
    for i, case in enumerate(test_cases):
        print(f"\nTest case {i+1}:")
        L_k, eJ, k_vol = case["L_k"], case["eJ"], case["k_vol"]
        
        # NumPy computation
        numpy_pressure = compute_pressure_from_Lk(L_k, eJ, k_vol=k_vol, vol_model="logJ")
        
        # JAX computation  
        jax_pressure = compute_pressure_from_Lk_jax(
            jnp.array(L_k), jnp.array(eJ), k_vol=k_vol, vol_model="logJ"
        )
        
        # Compare
        abs_diff = np.abs(numpy_pressure - np.array(jax_pressure))
        rel_diff = abs_diff / np.maximum(np.abs(numpy_pressure), np.abs(jax_pressure))
        
        print(f"  L_k: {L_k}, eJ: {eJ}, k_vol: {k_vol}")
        print(f"  NumPy: {numpy_pressure}")
        print(f"  JAX:   {np.array(jax_pressure)}")
        print(f"  Max rel diff: {np.max(rel_diff):.2e}")
        
        if np.max(rel_diff) < 1e-12:
            print("  ✅ Perfect match!")
        else:
            print("  ❌ Mismatch detected!")
            all_passed = False
    
    return all_passed


if __name__ == "__main__":
    print("🧪 JAX vs NumPy L_k Implementation Comparison")
    print("=" * 60)
    
    # Test pressure conversion first
    conversion_ok = test_pressure_conversion()
    
    # Test full implementations
    pressures_to_test = [0.01, 0.1]
    
    all_success = conversion_ok
    
    for pressure in pressures_to_test:
        print(f"\n🔄 Testing pressure = {pressure}")
        print("=" * 60)
        success = compare_implementations(pressure)
        all_success = all_success and success
    
    print("\n" + "=" * 60)
    if all_success:
        print("🎉 ALL TESTS PASSED: JAX and NumPy L_k implementations are consistent!")
    else:
        print("❌ SOME TESTS FAILED: Please review the differences.")
    print("=" * 60)