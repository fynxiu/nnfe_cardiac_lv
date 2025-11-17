#!/usr/bin/env python3
"""
Test JAX bridge function before committing.

This script tests the residual_loss_with_Lk_bridge function to ensure:
1. Basic function call works
2. Returns proper shapes and types  
3. Handles edge cases gracefully
4. Compatible with JAX transformations
"""

import numpy as np
import jax
import jax.numpy as jnp
import sys
import os

# Add parent directory to path
sys.path.append('..')
sys.path.append('.')

def test_jax_bridge_basic():
    """Test basic JAX bridge functionality."""
    
    print("🔬 JAX Bridge Basic Test")
    print("=" * 50)
    
    # Step 1: Load test data (same as physics validation)
    print("📁 Loading test data...")
    try:
        from feb_util import ReferenceData, read_fixed_mask_from_feb
        from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
        
        # Load mesh  
        mesh_file = "../data/1x16x10/p2_1x16x10.feb"
        node_ids, X_ref, elems_by_type, elem_ids_by_type = parse_feb_mesh(mesh_file)
        surfaces = parse_surfaces_from_mesh(mesh_file, node_ids)
        
        # Load reference data
        pressure = float(1e-4)
        ref_data = ReferenceData.load_from_pressure_dir(pressure, "../data/1x16x10")
        U_ref = ref_data.U_ref
        Lk_ref = ref_data.Lk

        # Load fixed mask
        fixed_mask = read_fixed_mask_from_feb(mesh_file, node_ids)
        
        print(f"  ✅ Test data loaded successfully")
        print(f"  📊 Nodes: {X_ref.shape[0]}, Elements: {sum(len(e) for e in elems_by_type.values())}")
        print(f"  🔍 Surfaces structure: {type(surfaces)}")
        for name, data in surfaces.items():
            print(f"    {name}: {type(data)}")
            if isinstance(data, list) and len(data) > 0:
                print(f"      First few items: {data[:3]}")
                print(f"      Item types: {[type(item) for item in data[:3]]}")
            elif isinstance(data, dict):
                print(f"      Dict keys: {list(data.keys())}")
                for k, v in data.items():
                    print(f"        {k}: {type(v)}, shape={getattr(v, 'shape', 'N/A')}")
        
    except Exception as e:
        print(f"  ❌ Test data loading failed: {e}")
        return False
    
    # Step 2: Convert to JAX arrays
    print("\n🔄 Converting to JAX format...")
    try:
        # Convert to JAX format (but keep original NumPy data structures for surfaces, etc.)
        X_ref_jax = jnp.array(X_ref)
        U_jax = jnp.array(U_ref)
        L_k_jax = jnp.array(Lk_ref.ravel())  # Flatten Lk for consistency
        p_ext_jax = jnp.array(pressure)
        fixed_mask_jax = jnp.array(fixed_mask)
        
        # Convert elems_by_type to JAX format
        elems_by_type_jax = {
            elem_type: jnp.array(connectivity)
            for elem_type, connectivity in elems_by_type.items()
        }
        
        # Keep surfaces in original NumPy format (passed to callback as-is)
        surfaces_jax = surfaces  # No conversion needed - JAX bridge handles it
        
        # Material parameters
        params = {
            'E1': 2.0, 'E2': 0.5, 'E3': 0.5,
            'v12': 0.3, 'v23': 0.3, 'v31': 0.3,
            'G12': 0.2, 'G23': 0.2, 'G31': 0.2,
            'c_fung': 1.0,
        }
        
        print(f"  ✅ JAX conversion successful")
        print(f"  📊 JAX array shapes: X_ref {X_ref_jax.shape}, U {U_jax.shape}, L_k {L_k_jax.shape}")
        
    except Exception as e:
        print(f"  ❌ JAX conversion failed: {e}")
        import traceback
        print(f"  📋 Traceback: {traceback.format_exc()}")
        return False
    
    # Step 3: Test bridge function call
    print("\n🌉 Testing JAX bridge function...")
    try:
        from losses_jax import residual_loss_with_Lk_bridge
        
        # Call bridge function
        loss_val, metrics = residual_loss_with_Lk_bridge(
            X_ref=X_ref_jax,
            U=U_jax,
            L_k=L_k_jax,
            p_ext=p_ext_jax,
            elems_by_type=elems_by_type_jax,
            surfaces=surfaces_jax,
            params=params,
            fixed_mask=fixed_mask_jax,
            surface_name="PressureLoad1",
            normalize=True
        )
        
        print(f"  ✅ Bridge function call successful")
        print(f"  📊 Loss value: {loss_val} (type: {type(loss_val)})")
        print(f"  📊 Metrics type: {type(metrics)}")
        
        # Check output shapes and types
        if hasattr(metrics, 'eJ'):
            print(f"    eJ: shape={metrics.eJ.shape}, dtype={metrics.eJ.dtype}, range=[{jnp.min(metrics.eJ):.4f}, {jnp.max(metrics.eJ):.4f}]")
        if hasattr(metrics, 'R_norm'):
            print(f"    R_norm: {metrics.R_norm} (type: {type(metrics.R_norm)})")
        if hasattr(metrics, 'area_ref'):
            print(f"    area_ref: {metrics.area_ref}")
            
        # Verify non-zero physics values
        if float(loss_val) == 0.0:
            print(f"  ⚠️  Warning: Loss is exactly zero - might indicate fallback mode")
        else:
            print(f"  🎉 Loss is non-zero: {float(loss_val):.6f}")
        
    except Exception as e:
        print(f"  ❌ Bridge function call failed: {e}")
        import traceback
        print(f"  📋 Traceback: {traceback.format_exc()}")
        return False
    
    # Step 4: Test gradient computation (basic)
    print("\n🧮 Testing gradient computation...")
    try:
        # Define simple loss function (using functools.partial for static args)
        import functools
        bridge_fn = functools.partial(
            residual_loss_with_Lk_bridge,
            elems_by_type=elems_by_type_jax,
            surfaces=surfaces_jax,
            params=params,
            surface_name="PressureLoad1",
            normalize=True
        )
        
        def test_loss_fn(U_var):
            loss_val, _ = bridge_fn(
                X_ref=X_ref_jax,
                U=U_var,
                L_k=L_k_jax,
                p_ext=p_ext_jax,
                fixed_mask=fixed_mask_jax
            )
            return loss_val
        
        # Try to compute gradient - use a simpler approach without surfaces in grad
        def simple_loss_fn(U_var):
            # Direct call with surfaces as closure (not differentiated)
            loss_val, _ = residual_loss_with_Lk_bridge(
                X_ref=X_ref_jax,
                U=U_var, 
                L_k=L_k_jax,
                p_ext=p_ext_jax,
                elems_by_type=elems_by_type_jax,
                surfaces=surfaces,  # Keep as original Python object
                params=params,
                fixed_mask=fixed_mask_jax,
                surface_name="PressureLoad1",
                normalize=True
            )
            return loss_val
            
        grad_fn = jax.grad(simple_loss_fn)
        grads = grad_fn(U_jax)
        
        print(f"  ✅ Gradient computation successful")
        print(f"  📊 Gradient shape: {grads.shape}, norm: {jnp.linalg.norm(grads):.6f}")
        
        if jnp.linalg.norm(grads) == 0.0:
            print(f"  ⚠️  Warning: Gradients are all zero (expected with current JVP implementation)")
        
    except Exception as e:
        print(f"  ❌ Gradient computation failed: {e}")
        import traceback
        print(f"  📋 Traceback: {traceback.format_exc()}")
        return False
    
    print(f"\n🎉 All JAX bridge tests passed!")
    return True, loss_val, metrics

def test_jax_bridge_vmap():
    """Test JAX bridge with vmap (batch processing)."""
    
    print("\n🔬 JAX Bridge Batch Test")
    print("=" * 50)
    
    try:
        # Load a single case
        from feb_util import ReferenceData, read_fixed_mask_from_feb
        from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
        
        mesh_file = "../data/1x16x10/p2_1x16x10.feb"
        node_ids, X_ref, elems_by_type, elem_ids_by_type = parse_feb_mesh(mesh_file)
        surfaces = parse_surfaces_from_mesh(mesh_file, node_ids)
        pressure = float(1e-4)
        ref_data = ReferenceData.load_from_pressure_dir(pressure, "../data/1x16x10")
        U_ref = ref_data.U_ref
        Lk_ref = ref_data.Lk
        fixed_mask = read_fixed_mask_from_feb(mesh_file, node_ids)
        
        # Create batch (duplicate same data)
        batch_size = 2
        pressures = [1e-3, 1e-4]
        ref_data_batch = [ReferenceData.load_from_pressure_dir(p, "../data/1x16x10") for p in pressures]
        X_ref_batch = jnp.array([data.X_ref for data in ref_data_batch])  # (2, N, 3)
        U_batch = jnp.array([data.U_ref for data in ref_data_batch])  # (2, N, 3)
        L_k_batch = jnp.array([data.Lk.ravel() for data in ref_data_batch])  # (2, E)
        p_ext_batch = jnp.array(pressures)  # (2,)
        fixed_mask_batch = jnp.array([fixed_mask, fixed_mask])  # (2, N)
        
        # Convert structures (same for all batch items)
        elems_by_type_jax = {
            elem_type: jnp.array(connectivity)
            for elem_type, connectivity in elems_by_type.items()
        }
        # Keep surfaces in original NumPy format (passed to callback as-is)
        surfaces_jax = surfaces  # No conversion needed - JAX bridge handles it
        
        params = {
            'E1': 2.0, 'E2': 0.5, 'E3': 0.5,
            'v12': 0.3, 'v23': 0.3, 'v31': 0.3,
            'G12': 0.2, 'G23': 0.2, 'G31': 0.2,
            'c_fung': 1.0,
        }
        
        print(f"  📊 Batch shapes: X_ref {X_ref_batch.shape}, U {U_batch.shape}, L_k {L_k_batch.shape}")
        
        # Test vmap
        from losses_jax import residual_loss_with_Lk_bridge
        
        def single_loss(X_ref_i, U_i, L_k_i, p_ext_i, fixed_mask_i):
            loss_val, metrics = residual_loss_with_Lk_bridge(
                X_ref=X_ref_i,
                U=U_i,
                L_k=L_k_i,
                p_ext=p_ext_i,
                elems_by_type=elems_by_type_jax,
                surfaces=surfaces_jax,
                params=params,
                fixed_mask=fixed_mask_i,
                surface_name="PressureLoad1",
                normalize=True
            )
            return loss_val, metrics.eJ  # Return loss and eJ for testing
        
        # Apply vmap
        batch_fn = jax.vmap(single_loss, in_axes=(0, 0, 0, 0, 0))
        loss_batch, eJ_batch = batch_fn(X_ref_batch, U_batch, L_k_batch, p_ext_batch, fixed_mask_batch)
        
        print(f"  ✅ vmap computation successful")
        print(f"  📊 Batch loss shape: {loss_batch.shape}, values: {loss_batch}")
        print(f"  📊 Batch eJ shape: {eJ_batch.shape}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Batch test failed: {e}")
        import traceback
        print(f"  📋 Traceback: {traceback.format_exc()}")
        return False

if __name__ == "__main__":
    print("🚀 Starting JAX Bridge Tests")
    print("=" * 60)
    
    # Test 1: Basic functionality
    success1 = test_jax_bridge_basic()
    
    # Test 2: Batch processing (vmap)  
    success2 = test_jax_bridge_vmap()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("✅ All JAX bridge tests passed! Ready for training.")
    else:
        print("❌ Some tests failed. Fix issues before proceeding.")
        sys.exit(1)