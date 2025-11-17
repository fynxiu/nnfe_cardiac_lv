#!/usr/bin/env python3
"""
Compare JAX vs NumPy residual loss computation using real data from t1_lk.py.
This script loads the same data and parameters as t1_lk.py to compare JAX and NumPy implementations.
"""
import sys
import numpy as np
import jax
import jax.numpy as jnp

# Enable 64-bit for parity with NumPy
jax.config.update("jax_enable_x64", True)

def main():
    """Compare JAX and NumPy residual loss with real data."""
    print("🔬 JAX vs NumPy Residual Loss Comparison")
    print("=" * 60)
    print("Using real data from t1_lk.py to compare implementations")
    print("=" * 60)
    
    # 1. Load real data like t1_lk.py does
    print("\n1. Loading Real Data (same as t1_lk.py)")
    print("-" * 50)
    
    try:
        from feb_util import ReferenceData, read_fixed_mask_from_feb
        from loss_res_lk import residual_loss_with_Lk
        from losses_jax import residual_loss_with_Lk_bridge
        from physics_jax_native import residual_loss_native_precise, preprocess_native_static, residual_loss_native_fast, make_native_residual_fn
        from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
        
        # Load data exactly like t1_lk.py
        DATA_ROOT = "data/1x16x10"
        FEB_MESH_PATH = "data/1x16x10/p2_1x16x10.feb"
        p_ext = 0.01  # Test pressure
        
        # Load reference data
        ref_data = ReferenceData.load_from_pressure(p_ext, DATA_ROOT)
        assert ref_data.U_ref is not None, "No displacement reference found"
        assert ref_data.ep is not None, "No pressure reference found"
        assert ref_data.lk is not None, "No Lagrange multiplier reference found"
        
        # Load mesh
        node_ids, X_feb, elems_by_type, elem_ids_by_type = parse_feb_mesh(FEB_MESH_PATH)
        fixed_mask = read_fixed_mask_from_feb(FEB_MESH_PATH, node_ids=node_ids)
        surfaces = parse_surfaces_from_mesh(FEB_MESH_PATH, node_ids=node_ids)
        
        print(f"✅ Mesh loaded: {len(X_feb)} nodes, {sum(len(v) for v in elems_by_type.values())} elements")
        print(f"✅ Solution loaded: U shape={ref_data.U_ref.shape}, L_k shape={ref_data.lk.shape}")
        
        # Set parameters matching t1_lk.py
        params = dict(E1=10, E2=10, E3=10, G12=5, G23=5, G31=5, v12=0, v23=0, v31=0, c_fung=10)
        
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        print("Make sure 'data/1x16x10' directory exists with proper structure")
        return False
    
    # 2. NumPy residual loss computation
    print("\n2. NumPy Residual Loss Computation") 
    print("-" * 50)
    
    try:
        import time
        t_np0 = time.perf_counter()
        numpy_loss, numpy_metrics = residual_loss_with_Lk(
            X_ref=X_feb,
            U=ref_data.U_ref,
            elems_by_type=elems_by_type,
            surfaces=surfaces,
            params=params,
            name="PressureLoad1",
            p_ext=p_ext,
            fixed_mask=fixed_mask,
            normalize=True,
            verbose=False,
            L_k=ref_data.lk,
            k_vol=1000.0,  # Same as t1_lk.py
            vol_model="logJ"
        )
        t_np1 = time.perf_counter()
        
        print(f"✅ NumPy computation successful")
        print(f"   Residual loss: {numpy_loss:.12f}")
        if 'eJ_mean' in numpy_metrics:
            print(f"   Mean dilatation: {numpy_metrics['eJ_mean']:.6f}")
        if 'R_norm' in numpy_metrics:
            print(f"   Residual norm: {numpy_metrics['R_norm']:.6e}")
        print(f"   Time: {(t_np1 - t_np0)*1000:.2f} ms")
            
    except Exception as e:
        print(f"❌ NumPy computation failed: {e}")
        return False
    
    # 3. JAX native residual loss (precise internal + external)
    print("\n3. Comparison with t1_lk.py Expected Values")
    print("-" * 50)
    try:
        # Prepare inputs for native bridge
        faces_list = [arr for et, arr in surfaces.get("PressureLoad1", []) if et == "quad4"]
        faces = np.array(faces_list, dtype=int) if faces_list else np.zeros((0, 4), dtype=int)

        params_native = dict(params)
        params_native["k_bulk"] = 1000.0

        # Preprocess static arrays (once)
        static = preprocess_native_static(elems_by_type, faces)

        X_j = jnp.array(X_feb)
        U_j = jnp.array(ref_data.U_ref)
        Lk_j = jnp.array(ref_data.lk)
        fixed_j = jnp.array(fixed_mask)

        # Warmup precise (non-fast) for reference timing
        t_precise0 = time.perf_counter()
        jax_loss_prec, jax_metrics_prec = residual_loss_native_precise(
            X_ref=X_j,
            U=U_j,
            L_k=Lk_j,
            elems_by_type={k: jnp.array(v) for k, v in elems_by_type.items()},
            surface_faces=jnp.array(faces),
            p_ext=p_ext,
            params=params_native,
            fixed_mask=fixed_j,
            normalize=True,
        )
        # Force compute
        _ = float(jax_loss_prec)
        t_precise1 = time.perf_counter()

        # Fast native residual (no Python loops)
        t_fast0 = time.perf_counter()
        jax_loss, jax_metrics = residual_loss_native_fast(
            static=static,
            X_ref=X_j,
            U=U_j,
            L_k=Lk_j,
            p_ext=p_ext,
            params=params_native,
            fixed_mask=fixed_j,
            normalize=True,
        )
        _ = float(jax_loss)
        t_fast1 = time.perf_counter()

        # JIT-compiled fast residual via factory (captures static/params/p_ext)
        fast_fn = make_native_residual_fn(elems_by_type, faces, params_native, p_ext, True)

        # Warmup compile
        _ = fast_fn(X_j, U_j, Lk_j, fixed_j)
        _loss_w, _met_w = _
        _ = float(_loss_w)

        # Timed JIT runs
        t_jit0 = time.perf_counter()
        loss_jit, metrics_jit = fast_fn(X_j, U_j, Lk_j, fixed_j)
        _ = float(loss_jit)
        t_jit1 = time.perf_counter()

        print("✅ JAX native computation (fast) completed")
        print(f"   Residual loss: {jax_loss:.12f}")
        print(f"   Residual norm: {jax_metrics['R_norm']:.6e}")
        print(f"   Area(ref):     {jax_metrics['area_ref']:.6f}")
        print(f"   Time (precise): {(t_precise1 - t_precise0)*1000:.2f} ms")
        print(f"   Time (fast):    {(t_fast1 - t_fast0)*1000:.2f} ms")
        print(f"   Time (fast JIT): {(t_jit1 - t_jit0)*1000:.2f} ms")
    except Exception as e:
        print(f"❌ JAX native computation failed: {e}")
        return False
    
    # 4. Compare results
    print("\n4. Comparison Results")
    print("-" * 50)
    
    abs_diff = abs(numpy_loss - jax_loss)
    rel_diff = abs_diff / max(abs(numpy_loss), abs(jax_loss), 1e-12)
    
    print(f"NumPy loss:     {numpy_loss:.12f}")
    print(f"JAX loss:       {jax_loss:.12f}")
    print(f"Absolute diff:  {abs_diff:.2e}")
    print(f"Relative diff:  {rel_diff:.2e}")
    
    # Success criteria: small relative difference
    if rel_diff < 1e-6:
        print("✅ PERFECT MATCH")
        return True
    elif rel_diff < 1e-3:
        print("✅ GOOD MATCH")
        return True
    else:
        print("⚠️ Differences remain — review native assembly components")
        return False

if __name__ == "__main__":
    success = main()
    print("\n" + "=" * 60)
    if success:
        print("🎉 SUCCESS: JAX implementation verified against NumPy reference")
    else:
        print("⚠️ WARNING: JAX implementation needs review")
    print("=" * 60)
