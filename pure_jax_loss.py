#!/usr/bin/env python3
"""
创建纯JAX版本的residual loss，用于梯度计算
"""

import numpy as np
import jax.numpy as jnp
import jax
import sys

sys.path.append('.')

from test_identical_conditions import load_reference_data
from physics_jax_native import compute_internal_forces_jax, compute_external_forces_jax


def pure_jax_residual_loss(X_ref_jax, U_jax, L_k_jax, elems_by_type_jax, surface_faces_jax, p_ext, params_jax, fixed_mask_jax, area_surf_ref, normalize=True):
    """
    纯JAX实现的residual loss，用于梯度计算
    
    注意：这个函数使用简化的外力计算（可能有小误差），
    但可以计算梯度。用于训练时的loss计算。
    """
    # 计算内力和外力
    f_int = compute_internal_forces_jax(X_ref_jax, U_jax, elems_by_type_jax, L_k_jax, params_jax)
    f_ext = compute_external_forces_jax(X_ref_jax, U_jax, surface_faces_jax, p_ext)
    
    # 残差计算
    R = f_int - f_ext
    
    # 应用边界条件
    R_bc = R.at[fixed_mask_jax, :].set(0.0)
    
    # 残差norm
    R_norm2 = jnp.sum(R_bc**2)
    
    # 归一化loss
    if normalize:
        denom = (p_ext**2) * area_surf_ref
        loss = jnp.sqrt(R_norm2 / denom)
    else:
        loss = jnp.sqrt(R_norm2)
    
    return loss


def hybrid_jax_residual_loss(X_ref, U_ref, L_k, elems_by_type, surfaces_raw, surface_faces_jax, p_ext, params, fixed_mask, normalize=True):
    """
    混合方法：
    1. 用NumPy计算精确的loss值（用于监控）
    2. 用纯JAX计算可微分的loss（用于梯度）
    """
    # 方法1：精确的NumPy计算（用于监控和验证）
    from loss_res import (
        _preprocess_residual_inputs,
        _assemble_internal_forces, 
        _assemble_external_forces
    )
    from utils import Profiler
    
    prof = Profiler()
    p_elem_dict = {
        'hex8': L_k[:elems_by_type['hex8'].shape[0]],
        'penta6': L_k[elems_by_type['hex8'].shape[0]:]
    }
    
    X, x, hex8_list, penta6_list, p_hex8, p_penta6, R_hex8, R_penta6 = _preprocess_residual_inputs(
        X_ref, U_ref, elems_by_type, p_elem_dict, mat_axis_by_type=None, verbose=False
    )
    
    Rvec = np.zeros_like(X_ref)
    _assemble_internal_forces(
        X, x, hex8_list, penta6_list, params, p_hex8, p_penta6,
        R_hex8, R_penta6, k_vol=0.0, vol_model="logJ", 
        use_np_batch=True, prof=prof, Rvec=Rvec, verbose=False
    )
    
    f_ext, area_surf_ref = _assemble_external_forces(
        X, x, hex8_list, surfaces_raw, "PressureLoad1", p_ext,
        use_np_batch=True, prof=prof, Rvec=Rvec, verbose=False
    )
    
    R_exact_norm2 = np.sum(Rvec**2)
    if normalize:
        loss_exact = np.sqrt(R_exact_norm2 / ((p_ext**2) * area_surf_ref))
    else:
        loss_exact = np.sqrt(R_exact_norm2)
    
    # 方法2：纯JAX计算（用于梯度）
    X_ref_jax = jnp.array(X_ref)
    U_ref_jax = jnp.array(U_ref) 
    L_k_jax = jnp.array(L_k)
    fixed_mask_jax = jnp.array(fixed_mask)
    
    elems_by_type_jax = {}
    for elem_type, conn in elems_by_type.items():
        elems_by_type_jax[elem_type] = jnp.array(conn)
    
    params_jax = {k: float(v) for k, v in params.items()}
    
    loss_jax = pure_jax_residual_loss(
        X_ref_jax, U_ref_jax, L_k_jax, elems_by_type_jax, surface_faces_jax, 
        p_ext, params_jax, fixed_mask_jax, area_surf_ref, normalize
    )
    
    return loss_exact, loss_jax, area_surf_ref


def test_pure_jax_loss():
    """测试纯JAX loss实现"""
    print("🧪 测试纯JAX Residual Loss实现")
    print("=" * 50)
    
    X_ref, U_ref, L_k, elems_by_type, fixed_mask, surfaces_raw, surfaces_jax, pressure, params = load_reference_data()
    
    # NumPy参考
    from loss_res import residual_loss
    p_elem_dict = {
        'hex8': L_k[:elems_by_type['hex8'].shape[0]],
        'penta6': L_k[elems_by_type['hex8'].shape[0]:]
    }
    
    loss_np, metrics_np = residual_loss(
        X_ref, U_ref, elems_by_type, surfaces_raw, params,
        p_elem=p_elem_dict, p_ext=pressure, normalize=True, vol_model="logJ", k_vol=0.0
    )
    
    print(f"NumPy参考:")
    print(f"  Loss: {loss_np:.10e}")
    print(f"  R norm²: {metrics_np['R_norm2']:.10e}")
    
    # 混合方法测试
    surface_faces_jax = jnp.array(surfaces_jax['PressureLoad1']['faces'])
    
    loss_exact, loss_jax, area_ref = hybrid_jax_residual_loss(
        X_ref, U_ref, L_k, elems_by_type, surfaces_raw, surface_faces_jax, 
        pressure, params, fixed_mask, normalize=True
    )
    
    print(f"\n混合方法:")
    print(f"  精确loss (NumPy): {loss_exact:.10e}")
    print(f"  JAX loss: {loss_jax:.10e}")
    print(f"  精确/NumPy比值: {loss_exact / loss_np:.10f}")
    print(f"  JAX/精确比值: {float(loss_jax) / loss_exact:.6f}")
    
    # 测试梯度
    print(f"\n🔄 测试JAX梯度计算:")
    
    X_ref_jax = jnp.array(X_ref)
    U_jax = jnp.array(U_ref)
    L_k_jax = jnp.array(L_k)
    fixed_mask_jax = jnp.array(fixed_mask)
    
    elems_by_type_jax = {}
    for elem_type, conn in elems_by_type.items():
        elems_by_type_jax[elem_type] = jnp.array(conn)
    
    params_jax = {k: float(v) for k, v in params.items()}
    
    # 创建loss函数
    def loss_fn(U_test):
        return pure_jax_residual_loss(
            X_ref_jax, U_test, L_k_jax, elems_by_type_jax, surface_faces_jax,
            pressure, params_jax, fixed_mask_jax, area_ref, normalize=True
        )
    
    try:
        # 计算梯度
        grad_fn = jax.grad(loss_fn)
        gradients = grad_fn(U_jax)
        grad_norm = jnp.linalg.norm(gradients)
        
        print(f"  ✅ 梯度计算成功")
        print(f"  梯度norm: {grad_norm:.6e}")
        print(f"  梯度shape: {gradients.shape}")
        
        # 检查梯度质量
        if jnp.any(jnp.isnan(gradients)) or jnp.any(jnp.isinf(gradients)):
            print(f"  ⚠️ 梯度包含NaN或Inf")
            gradient_ok = False
        elif grad_norm < 1e-15:
            print(f"  ⚠️ 梯度过小")
            gradient_ok = False
        else:
            print(f"  ✅ 梯度数值正常")
            gradient_ok = True
            
        # 测试Hessian-vector product (二阶梯度)
        def hvp_test(v):
            return jax.jvp(grad_fn, (U_jax,), (v,))[1]
        
        test_v = jnp.ones_like(U_jax) * 0.001
        hvp_result = hvp_test(test_v)
        hvp_norm = jnp.linalg.norm(hvp_result)
        
        print(f"  Hessian-vector product norm: {hvp_norm:.6e}")
        if hvp_norm > 1e-15:
            print(f"  ✅ 二阶梯度可用（适合优化器）")
        else:
            print(f"  ⚠️ 二阶梯度很小")
        
    except Exception as e:
        print(f"  ❌ 梯度计算失败: {e}")
        gradient_ok = False
        
    # 总结
    print(f"\n📊 总结:")
    exact_match = abs(loss_exact / loss_np - 1.0) < 1e-10
    jax_reasonable = abs(float(loss_jax) / loss_exact - 1.0) < 0.1  # JAX版本可能有小误差
    
    print(f"  精确loss匹配NumPy: {'✅' if exact_match else '❌'}")
    print(f"  JAX loss合理: {'✅' if jax_reasonable else '❌'} (误差 {abs(float(loss_jax)/loss_exact - 1.0)*100:.2f}%)")
    print(f"  梯度计算正常: {'✅' if gradient_ok else '❌'}")
    
    success = exact_match and jax_reasonable and gradient_ok
    
    if success:
        print(f"\n🎉 成功！JAX residual loss可以用于训练了！")
        print(f"   - 精确loss用于监控")
        print(f"   - JAX loss用于梯度和优化")
    else:
        print(f"\n⚠️ 可以部分使用，但需要注意误差")
        
    return success


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True) 
    success = test_pure_jax_loss()
    
    if success:
        print(f"\n✅ JAX residual loss现在可以看到并使用了！")
    else:
        print(f"\n🔧 可以使用但有限制")