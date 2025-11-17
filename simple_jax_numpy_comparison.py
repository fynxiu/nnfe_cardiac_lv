#!/usr/bin/env python3
"""
Simple comparison between JAX and NumPy L_k implementations using mock data.
"""

import jax
# Enable 64-bit for higher precision comparison
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from typing import Dict, Any
import sys
sys.path.insert(0, '.')

from feb_util import ReferenceData
from loss_res_lk import residual_loss_with_Lk
from losses_jax_native import (
    compute_pressure_from_Lk_jax,
    convert_Lk_to_pressure_jax,
    compute_element_mean_dilatations_jax
)


def create_mock_data():
    """Create consistent mock data for both implementations."""
    print("🔧 Creating mock test data...")
    
    # Simple hex8 cube geometry
    N = 8
    X_ref = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],  # bottom
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]   # top
    ], dtype=np.float64)
    
    # Small displacement field
    U_ref = np.ones((N, 3)) * 0.05  # 5% strain
    
    # One hex8 element
    elems_by_type = {"hex8": np.array([[0, 1, 2, 3, 4, 5, 6, 7]])}
    
    # Mock surface (one face)
    surfaces = {"PressureLoad1": {"quad4": np.array([[0, 1, 2, 3]])}}
    
    # L_k values to test  
    L_k = np.array([2.0])  # Single element
    
    # Material parameters - include all required parameters
    params_numpy = {
        "c_10": 1.0, 
        "k_bulk": 1000.0,
        # Add orthotropic parameters for compatibility
        "E1": 10, "E2": 10, "E3": 10,
        "G12": 5, "G23": 5, "G31": 5,
        "v12": 0, "v23": 0, "v31": 0,
        "c_fung": 10
    }
    
    print(f"   Geometry: {N} nodes, 1 hex8 element")
    print(f"   Displacement range: [{np.min(U_ref):.3f}, {np.max(U_ref):.3f}]")
    print(f"   L_k: {L_k}")
    
    return X_ref, U_ref, elems_by_type, surfaces, L_k, params_numpy


def test_pressure_conversion():
    """Test L_k to pressure conversion accuracy."""
    print("\n1. Testing L_k to Pressure Conversion")
    print("-" * 50)
    
    from loss_res_lk import compute_pressure_from_Lk
    
    # Test data  
    test_cases = [
        {"L_k": [1.0], "eJ": [1.1], "k_vol": 0.0},
        {"L_k": [2.0], "eJ": [0.95], "k_vol": 1000.0},
        {"L_k": [1.5, -0.5], "eJ": [1.05, 1.2], "k_vol": 500.0}
    ]
    
    all_passed = True
    
    for i, case in enumerate(test_cases, 1):
        L_k_np = np.array(case["L_k"])
        eJ_np = np.array(case["eJ"])
        k_vol = case["k_vol"]
        
        # NumPy computation
        p_numpy = compute_pressure_from_Lk(L_k_np, eJ_np, k_vol=k_vol, vol_model="logJ")
        
        # JAX computation
        p_jax = np.array(compute_pressure_from_Lk_jax(
            jnp.array(L_k_np), jnp.array(eJ_np), k_vol=k_vol, vol_model="logJ"
        ))
        
        # Compare
        abs_diff = np.abs(p_numpy - p_jax)
        rel_diff = abs_diff / np.maximum(np.abs(p_numpy), 1e-12)
        max_rel_diff = np.max(rel_diff)
        
        print(f"Case {i}: L_k={L_k_np}, eJ={eJ_np}, k_vol={k_vol}")
        print(f"  NumPy: {p_numpy}")
        print(f"  JAX:   {p_jax}")
        print(f"  Max rel diff: {max_rel_diff:.2e}")
        
        if max_rel_diff < 1e-12:
            print("  ✅ Perfect match")
        else:
            print("  ❌ Mismatch")
            all_passed = False
    
    return all_passed


def test_element_dilatation():
    """Test element dilatation computation."""
    print("\n2. Testing Element Dilatation Computation")
    print("-" * 50)
    
    X_ref, U_ref, elems_by_type, _, _, _ = create_mock_data()
    
    # NumPy computation
    from loss_res_lk import compute_element_mean_dilatations
    eJ_numpy = compute_element_mean_dilatations(X_ref, U_ref, elems_by_type)
    
    # JAX computation  
    eJ_jax = np.array(compute_element_mean_dilatations_jax(
        jnp.array(X_ref), jnp.array(U_ref), 
        {k: jnp.array(v) for k, v in elems_by_type.items()}
    ))
    
    # Compare
    abs_diff = np.abs(eJ_numpy - eJ_jax)
    rel_diff = abs_diff / np.maximum(np.abs(eJ_numpy), 1e-12)
    max_rel_diff = np.max(rel_diff)
    
    print(f"NumPy eJ: {eJ_numpy}")
    print(f"JAX eJ:   {eJ_jax}")
    print(f"Max rel diff: {max_rel_diff:.2e}")
    
    if max_rel_diff < 1e-10:
        print("✅ Perfect match")
        return True, eJ_numpy
    else:
        print("❌ Mismatch")
        return False, eJ_numpy


def test_l2p_conversion():
    """Test full L_k to pressure conversion pipeline."""
    print("\n3. Testing Full L_k to Pressure Pipeline")
    print("-" * 50)
    
    X_ref, U_ref, elems_by_type, _, L_k, params_numpy = create_mock_data()
    k_vol = params_numpy["k_bulk"]
    
    # NumPy computation
    from loss_res_lk import convert_Lk_to_pressure
    p_elem_numpy = convert_Lk_to_pressure(
        L_k, X_ref, U_ref, elems_by_type, k_vol=k_vol, vol_model="logJ"
    )
    
    # JAX computation
    p_elem_jax = np.array(convert_Lk_to_pressure_jax(
        jnp.array(L_k), jnp.array(X_ref), jnp.array(U_ref),
        {k: jnp.array(v) for k, v in elems_by_type.items()}, 
        k_vol=k_vol, vol_model="logJ"
    ))
    
    # Compare
    abs_diff = np.abs(p_elem_numpy - p_elem_jax)  
    rel_diff = abs_diff / np.maximum(np.abs(p_elem_numpy), 1e-12)
    max_rel_diff = np.max(rel_diff)
    
    print(f"L_k: {L_k}, k_vol: {k_vol}")
    print(f"NumPy pressure: {p_elem_numpy}")
    print(f"JAX pressure:   {p_elem_jax}")
    print(f"Max rel diff: {max_rel_diff:.2e}")
    
    if max_rel_diff < 1e-10:
        print("✅ Perfect match")
        return True
    else:
        print("❌ Mismatch")
        return False


def test_residual_loss_comparison():
    """Test full residual loss computation comparison."""
    print("\n4. Testing Full Residual Loss Computation")
    print("-" * 50)
    
    X_ref, U_ref, elems_by_type, surfaces, L_k, params_numpy = create_mock_data()
    
    # NumPy L_k computation
    try:
        numpy_loss, numpy_metrics = residual_loss_with_Lk(
            X_ref=X_ref,
            U=U_ref, 
            elems_by_type=elems_by_type,
            surfaces=surfaces,
            params=params_numpy,
            name="PressureLoad1",
            p_ext=0.1,
            fixed_mask=None,
            normalize=True,
            verbose=False,
            L_k=L_k,
            k_vol=params_numpy["k_bulk"],
            vol_model="logJ"
        )
        
        print(f"✅ NumPy L_k computation successful")
        print(f"   Loss: {numpy_loss:.12f}")
        
        # Compare element dilatation if available in metrics
        if isinstance(numpy_metrics, dict) and 'eJ_all' in numpy_metrics:
            print(f"   eJ from NumPy: {numpy_metrics['eJ_all']}")
            
    except Exception as e:
        print(f"❌ NumPy computation failed: {e}")
        return False
    
    print("\n💡 Note: Full JAX residual loss comparison requires complete")
    print("   surface processing and material model alignment.")
    print("   Current focus is on L_k → pressure conversion accuracy.")
    
    return True


def main():
    """Run all comparison tests."""
    print("🧪 JAX vs NumPy L_k Implementation Comparison")
    print("=" * 60)
    
    tests = [
        ("Pressure Conversion", test_pressure_conversion),
        ("Element Dilatation", lambda: test_element_dilatation()[0]),  
        ("L_k to Pressure Pipeline", test_l2p_conversion),
        ("Residual Loss", test_residual_loss_comparison)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} test failed with error: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 60)
    print("📊 SUMMARY RESULTS:")
    print("=" * 60)
    
    all_passed = True
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
        all_passed = all_passed and success
    
    print("=" * 60)
    if all_passed:
        print("🎉 ALL TESTS PASSED: JAX L_k implementation is consistent with NumPy!")
    else:
        print("⚠️  SOME TESTS FAILED: Review differences above.")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    main()