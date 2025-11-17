#!/usr/bin/env python3
"""
深入调查残差计算算法差异
"""

import numpy as np
import jax.numpy as jnp
import sys

sys.path.append('.')

from test_identical_conditions import load_reference_data
from physics_jax_native import compute_internal_forces_jax, compute_external_forces_jax


def extract_numpy_residual_algorithm():
    """提取NumPy的残差计算算法"""
    print("🔧 提取NumPy残差计算算法")
    print("=" * 60)
    
    # 使用debug模式调用NumPy，观察内部计算
    X_ref, U_ref, L_k, elems_by_type, fixed_mask, surfaces_raw, surfaces_jax, pressure, params = load_reference_data()
    
    # 调用NumPy residual_loss，观察内部变量
    from loss_res import residual_loss
    
    p_elem_dict = {
        'hex8': L_k[:elems_by_type['hex8'].shape[0]],
        'penta6': L_k[elems_by_type['hex8'].shape[0]:]
    }
    
    print("调用NumPy residual_loss...")
    loss_np, metrics_np = residual_loss(
        X_ref, U_ref, elems_by_type, surfaces_raw, params,
        p_elem=p_elem_dict, p_ext=pressure, normalize=True, vol_model="logJ", k_vol=0.0
    )
    
    print(f"NumPy结果:")
    print(f"  loss: {loss_np:.10e}")
    print(f"  f_int norm²: {metrics_np['fint_norm2']:.10e}")  
    print(f"  f_ext norm²: {metrics_np['fext_norm2']:.10e}")
    print(f"  R norm²: {metrics_np['R_norm2']:.10e}")
    print(f"  area_surf_ref: {metrics_np.get('area_surf_ref', 'N/A')}")
    
    # 现在让我们手动重建NumPy的计算过程
    print(f"\n手动重建NumPy算法:")
    
    # 检查NumPy是否对f_int和f_ext有特殊处理
    f_int_from_metrics = np.sqrt(metrics_np['fint_norm2'])
    f_ext_from_metrics = np.sqrt(metrics_np['fext_norm2'])
    R_from_metrics = np.sqrt(metrics_np['R_norm2'])
    
    print(f"  从metrics推导:")
    print(f"    ||f_int|| = {f_int_from_metrics:.10f}")
    print(f"    ||f_ext|| = {f_ext_from_metrics:.10f}")  
    print(f"    ||R|| = {R_from_metrics:.10f}")
    
    # 如果R = f_int - f_ext，那么 ||R||² 应该等于什么？
    # 一般来说 ||a - b||² ≠ ||a||² - ||b||²
    # 但是让我们检查
    naive_R_norm2 = metrics_np['fint_norm2'] + metrics_np['fext_norm2'] - 2*f_int_from_metrics*f_ext_from_metrics
    print(f"    天真计算 ||R||²: {naive_R_norm2:.10e} (错误的)")
    
    # 真实的应该是什么？NumPy打印的信息告诉我们它计算了 f_int - f_ext
    actual_R_norm2 = metrics_np['R_norm2'] 
    print(f"    实际 ||R||²: {actual_R_norm2:.10e}")
    
    return metrics_np


def manual_numpy_calculation():
    """手动执行NumPy风格的计算"""
    print(f"\n🧮 手动NumPy风格计算")
    print("=" * 40)
    
    X_ref, U_ref, L_k, elems_by_type, fixed_mask, surfaces_raw, surfaces_jax, pressure, params = load_reference_data()
    
    # 使用NumPy的内部函数来计算forces
    from loss_res import (
        _preprocess_residual_inputs,
        _assemble_internal_forces, 
        _assemble_external_forces,
        _compute_residual_and_loss
    )
    
    try:
        # Step 1: 预处理
        print("Step 1: 预处理输入")
        X, x, hex8_list, penta6_list, p_hex8, p_penta6, R_hex8, R_penta6 = _preprocess_residual_inputs(
            X_ref, U_ref, elems_by_type, 
            p_elem={'hex8': L_k[:elems_by_type['hex8'].shape[0]], 'penta6': L_k[elems_by_type['hex8'].shape[0]:]}, 
            mat_axis_by_type=None, verbose=True
        )
        
        print(f"  X.shape: {X.shape}")
        print(f"  x.shape: {x.shape}")  
        print(f"  hex8_list.shape: {hex8_list.shape}")
        print(f"  penta6_list.shape: {penta6_list.shape}")
        
        # Step 2: 内力计算
        print("Step 2: 内力计算")
        Rvec = np.zeros_like(X)  # 残差向量，初始为零
        f_int = np.zeros_like(X)  # 内力向量
        
        _assemble_internal_forces(
            X, x, hex8_list, penta6_list, params, p_hex8, p_penta6,
            k_vol=0.0, vol_model="logJ", R_hex8=R_hex8, R_penta6=R_penta6,
            Rvec=Rvec, f_int=f_int, use_np_batch=True, verbose=True
        )
        
        f_int_norm2 = np.sum(f_int * f_int)
        print(f"  手动f_int norm²: {f_int_norm2:.10e}")
        
        # Step 3: 外力计算  
        print("Step 3: 外力计算")
        f_ext, area_surf_ref = _assemble_external_forces(
            X, x, hex8_list, surfaces_raw, "PressureLoad1", pressure, True, None, Rvec, True
        )
        
        f_ext_norm2 = np.sum(f_ext * f_ext)
        print(f"  手动f_ext norm²: {f_ext_norm2:.10e}")
        print(f"  面积: {area_surf_ref}")
        
        # Step 4: 残差计算
        print("Step 4: 残差和损失")
        Rvec_final, loss_manual, metrics_manual = _compute_residual_and_loss(
            Rvec, f_int, f_ext, fixed_mask, pressure, area_surf_ref, normalize=True, verbose=True
        )
        
        R_norm2_manual = np.sum(Rvec_final * Rvec_final)
        print(f"  手动R norm²: {R_norm2_manual:.10e}")
        print(f"  手动loss: {loss_manual:.10e}")
        
        return f_int, f_ext, Rvec_final, R_norm2_manual
        
    except Exception as e:
        print(f"手动计算失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None


def compare_with_jax_step_by_step():
    """逐步比较JAX计算"""
    print(f"\n⚡ JAX逐步计算对比")
    print("=" * 40)
    
    X_ref, U_ref, L_k, elems_by_type, fixed_mask, surfaces_raw, surfaces_jax, pressure, params = load_reference_data()
    
    # JAX计算
    X_ref_jax = jnp.array(X_ref)
    U_ref_jax = jnp.array(U_ref)
    L_k_jax = jnp.array(L_k)
    fixed_mask_jax = jnp.array(fixed_mask)
    
    elems_by_type_jax = {}
    for elem_type, conn in elems_by_type.items():
        elems_by_type_jax[elem_type] = jnp.array(conn)
    
    faces_jax = jnp.array(surfaces_jax['PressureLoad1']['faces'])
    
    print("JAX内力计算...")
    f_int_jax = compute_internal_forces_jax(X_ref_jax, U_ref_jax, elems_by_type_jax, L_k_jax, params)
    f_int_jax_norm2 = jnp.sum(f_int_jax**2)
    print(f"  JAX f_int norm²: {f_int_jax_norm2:.10e}")
    
    print("JAX外力计算...")
    f_ext_jax = compute_external_forces_jax(X_ref_jax, U_ref_jax, faces_jax, pressure)
    f_ext_jax_norm2 = jnp.sum(f_ext_jax**2)
    print(f"  JAX f_ext norm²: {f_ext_jax_norm2:.10e}")
    
    print("JAX残差计算...")
    R_jax = f_int_jax - f_ext_jax
    R_jax_fixed = R_jax.at[fixed_mask_jax, :].set(0.0)
    R_jax_norm2 = jnp.sum(R_jax_fixed**2)
    print(f"  JAX R norm²: {R_jax_norm2:.10e}")
    
    return f_int_jax, f_ext_jax, R_jax_fixed, R_jax_norm2


def main():
    """主调试函数"""
    print("🎯 深入调查残差计算差异")
    print("=" * 70)
    
    # 1. 提取NumPy算法
    numpy_metrics = extract_numpy_residual_algorithm()
    
    # 2. 手动NumPy计算
    f_int_np, f_ext_np, R_np, R_norm2_np = manual_numpy_calculation()
    
    # 3. JAX对比计算  
    f_int_jax, f_ext_jax, R_jax, R_norm2_jax = compare_with_jax_step_by_step()
    
    # 4. 详细对比
    if all([f_int_np is not None, f_ext_np is not None, R_np is not None]):
        print(f"\n📊 详细对比分析")
        print("=" * 40)
        
        print(f"内力对比:")
        f_int_diff = np.max(np.abs(np.array(f_int_jax) - f_int_np))
        print(f"  最大差异: {f_int_diff:.2e}")
        
        print(f"外力对比:")
        f_ext_diff = np.max(np.abs(np.array(f_ext_jax) - f_ext_np))  
        print(f"  最大差异: {f_ext_diff:.2e}")
        
        print(f"残差对比:")
        R_diff = np.max(np.abs(np.array(R_jax) - R_np))
        print(f"  最大差异: {R_diff:.2e}")
        print(f"  JAX R norm²: {float(R_norm2_jax):.10e}")
        print(f"  NumPy R norm²: {R_norm2_np:.10e}")
        print(f"  比值: {float(R_norm2_jax) / R_norm2_np:.6f}")
        
        if float(R_norm2_jax) / R_norm2_np > 5.0:
            print(f"  🚨 发现重大差异！需要进一步调查")
        else:
            print(f"  ✅ 差异在可接受范围内")


if __name__ == "__main__":
    main()