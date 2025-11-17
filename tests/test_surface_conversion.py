#!/usr/bin/env python3
"""
Unit test for surface conversion functionality.

Test the complete pipeline from original surfaces to JAX-compatible format.
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append('..')
sys.path.append('.')

def test_surface_conversion_detailed():
    """Detailed test of surface conversion with debugging."""
    
    print("🔬 Detailed Surface Conversion Test")
    print("=" * 50)
    
    try:
        # Step 1: Load original surfaces
        from feb_util import ReferenceData, read_fixed_mask_from_feb
        from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
        
        mesh_file = "data/1x16x10/p2_1x16x10.feb"
        node_ids, X_ref, elems_by_type, elem_ids_by_type = parse_feb_mesh(mesh_file)
        surfaces_original = parse_surfaces_from_mesh(mesh_file, node_ids)
        
        print(f"✅ Step 1: Original surfaces loaded")
        print(f"   Keys: {list(surfaces_original.keys())}")
        print(f"   Types: {[type(v).__name__ for v in surfaces_original.values()]}")
        
        for name, data in surfaces_original.items():
            if isinstance(data, list) and len(data) > 0:
                print(f"   {name}: {len(data)} items, first item: {type(data[0])}")
                if isinstance(data[0], tuple):
                    elem_type, face_nodes = data[0]
                    print(f"     Sample: ({elem_type}, {type(face_nodes)} shape={getattr(face_nodes, 'shape', 'N/A')})")
                    
    except Exception as e:
        print(f"❌ Step 1 failed: {e}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return False
        
    try:
        # Step 2: Test surface conversion function
        from surface_utils import convert_surfaces_to_jax_format
        
        print(f"\n🔄 Step 2: Testing convert_surfaces_to_jax_format...")
        
        # Add debugging to the function call
        print(f"   Input surfaces: {list(surfaces_original.keys())}")
        for name, data in surfaces_original.items():
            print(f"   {name}: type={type(data)}, len={len(data) if hasattr(data, '__len__') else 'N/A'}")
        
        surfaces_jax_format = convert_surfaces_to_jax_format(surfaces_original)
        
        print(f"✅ Step 2: Conversion completed")
        print(f"   Output keys: {list(surfaces_jax_format.keys())}")
        
        if len(surfaces_jax_format) == 0:
            print(f"❌ WARNING: No surfaces were converted!")
            return False
            
        for name, data in surfaces_jax_format.items():
            print(f"   {name}: faces shape={data['faces'].shape}, type={data['type']}, type_id={data['type_id']}")
            
    except Exception as e:
        print(f"❌ Step 2 failed: {e}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return False
        
    try:
        # Step 3: Test JAX array conversion (with CPU to avoid cuDNN)
        import os
        os.environ["JAX_PLATFORMS"] = "cpu"
        
        import jax.numpy as jnp
        
        print(f"\n🔢 Step 3: Testing JAX array conversion...")
        
        surfaces_faces_jax = {}
        for surf_name, surf_data in surfaces_jax_format.items():
            faces_np = surf_data['faces']
            print(f"   Converting {surf_name}: {faces_np.shape} {faces_np.dtype}")
            
            faces_jax = jnp.array(faces_np)
            surfaces_faces_jax[surf_name] = faces_jax
            
            print(f"   Result: {faces_jax.shape} {faces_jax.dtype}")
            print(f"   Sample faces: {faces_jax[:2]}")
            
        print(f"✅ Step 3: JAX conversion completed")
        
    except Exception as e:
        print(f"❌ Step 3 failed: {e}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return False
        
    try:
        # Step 4: Test the bridge function signature
        print(f"\n🌉 Step 4: Testing bridge function compatibility...")
        
        # Prepare test data
        ref_data: ReferenceData = ReferenceData.load_from_pressure(1e-4, "data/1x16x10")
        U_ref = ref_data.U_ref
        Lk_ref = ref_data.lk
        fixed_mask = read_fixed_mask_from_feb(mesh_file, node_ids)
        
        # Test parameters
        params = {
            'E1': 2.0, 'E2': 0.5, 'E3': 0.5,
            'v12': 0.3, 'v23': 0.3, 'v31': 0.3,
            'G12': 0.2, 'G23': 0.2, 'G31': 0.2,
            'c_fung': 1.0,
        }
        
        # Convert to JAX arrays
        X_ref_jax = jnp.array(X_ref)
        U_jax = jnp.array(U_ref)
        L_k_jax = jnp.array(Lk_ref.ravel())
        p_ext_jax = jnp.array(1e-4)
        fixed_mask_jax = jnp.array(fixed_mask)
        
        elems_by_type_jax = {
            elem_type: jnp.array(connectivity)
            for elem_type, connectivity in elems_by_type.items()
        }
        
        # Test bridge function call
        from losses_jax import residual_loss_with_Lk_bridge
        
        surfaces_faces = surfaces_faces_jax['PressureLoad1']
        
        print(f"   Calling bridge function...")
        print(f"   Surfaces faces shape: {surfaces_faces.shape}")
        
        loss_val, metrics = residual_loss_with_Lk_bridge(
            X_ref=X_ref_jax,
            U=U_jax,
            L_k=L_k_jax,
            p_ext=p_ext_jax,
            surfaces_faces=surfaces_faces,
            elems_by_type=elems_by_type_jax,
            params=params,
            fixed_mask=fixed_mask_jax,
            normalize=True,
        )
        
        print(f"✅ Step 4: Bridge function call successful!")
        print(f"   Loss: {loss_val}")
        print(f"   eJ shape: {metrics.eJ.shape}, range: [{jnp.min(metrics.eJ):.4f}, {jnp.max(metrics.eJ):.4f}]")
        print(f"   R_norm: {metrics.R_norm}")
        
        return True
        
    except Exception as e:
        print(f"❌ Step 4 failed: {e}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return False

if __name__ == "__main__":
    success = test_surface_conversion_detailed()
    if success:
        print(f"\n🎉 All surface conversion tests passed!")
    else:
        print(f"\n❌ Surface conversion tests failed!")
        sys.exit(1)