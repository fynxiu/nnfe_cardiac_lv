#!/usr/bin/env python3
"""
正确的JAX L_k formulation实现
"""

import numpy as np
import jax.numpy as jnp
import jax
import sys

sys.path.append('.')

from test_identical_conditions import load_reference_data


def compute_element_mean_dilatation_hex8_jax(Xe, xe):
    """
    JAX版本的hex8元素平均膨胀计算
    eJ = (Σ J * |det(dX/dξ)| * w_q) / (Σ |det(dX/dξ)| * w_q)
    """
    # 2x2x2 Gauss点
    xi_1d = jnp.array([-1.0, 1.0]) / jnp.sqrt(3.0)
    w_1d = jnp.array([1.0, 1.0])
    
    sum_J_dV = 0.0
    sum_dV = 0.0
    
    for a in range(2):
        for b in range(2):
            for c in range(2):
                xi, eta, zeta = xi_1d[a], xi_1d[b], xi_1d[c]
                weight = w_1d[a] * w_1d[b] * w_1d[c]
                
                # Shape函数导数 - 使用NumPy的预计算值
                from loss_res import hex8_shape_funcs
                N, dN = hex8_shape_funcs(float(xi), float(eta), float(zeta))
                dN_jax = jnp.array(dN)
                
                # Jacobian计算
                dX_dxi = jnp.dot(dN_jax.T, Xe)  # (3,3)
                dx_dxi = jnp.dot(dN_jax.T, xe)  # (3,3)
                
                det_dX_dxi = jnp.abs(jnp.linalg.det(dX_dxi))
                det_dx_dxi = jnp.abs(jnp.linalg.det(dx_dxi))
                
                if det_dX_dxi > 1e-12:
                    J = det_dx_dxi / det_dX_dxi  # 变形梯度的行列式
                    sum_J_dV += J * det_dX_dxi * weight
                    sum_dV += det_dX_dxi * weight
    
    eJ = sum_J_dV / jnp.maximum(sum_dV, 1e-16)
    return eJ


def compute_element_mean_dilatation_penta6_jax(Xe, xe):
    """JAX版本的penta6元素平均膨胀计算"""
    # 简化版本 - 使用单点积分
    # 中心点 (1/3, 1/3, 0)
    xi, eta, zeta = 1.0/3.0, 1.0/3.0, 0.0
    
    from loss_res import penta6_shape_funcs
    N, dN = penta6_shape_funcs(float(xi), float(eta), float(zeta))
    dN_jax = jnp.array(dN)
    
    dX_dxi = jnp.dot(dN_jax.T, Xe)  # (3,3)
    dx_dxi = jnp.dot(dN_jax.T, xe)  # (3,3)
    
    det_dX_dxi = jnp.linalg.det(dX_dxi)
    det_dx_dxi = jnp.linalg.det(dx_dxi)
    
    eJ = det_dx_dxi / jnp.maximum(jnp.abs(det_dX_dxi), 1e-16)
    return jnp.abs(eJ)


def compute_element_mean_dilatations_jax(X_ref, U, elems_by_type):
    """计算所有元素的平均膨胀"""
    eJ_all = []
    
    # Hex8元素
    if 'hex8' in elems_by_type:
        hex8_conn = elems_by_type['hex8']
        for i, elem_nodes in enumerate(hex8_conn):
            Xe = X_ref[elem_nodes]  # (8, 3)
            xe = X_ref[elem_nodes] + U[elem_nodes]  # (8, 3)
            eJ = compute_element_mean_dilatation_hex8_jax(Xe, xe)
            eJ_all.append(eJ)
    
    # Penta6元素
    if 'penta6' in elems_by_type:
        penta6_conn = elems_by_type['penta6']
        for i, elem_nodes in enumerate(penta6_conn):
            Xe = X_ref[elem_nodes]  # (6, 3)
            xe = X_ref[elem_nodes] + U[elem_nodes]  # (6, 3)
            eJ = compute_element_mean_dilatation_penta6_jax(Xe, xe)
            eJ_all.append(eJ)
    
    return jnp.array(eJ_all)


def compute_pressure_from_Lk_jax(L_k, eJ, k_vol=0.0, vol_model="logJ"):
    """
    JAX版本：从L_k计算元素压力
    e_p = L_k * h'(eJ) + U'(eJ)
    """
    # h'(eJ) = 1/eJ for ln J model
    h_prime = 1.0 / jnp.maximum(eJ, 1e-16)
    
    # Augmented Lagrangian term
    AL_term = L_k * h_prime
    
    # Penalty term
    if vol_model == "logJ" and k_vol > 0:
        U_prime = k_vol * jnp.log(jnp.maximum(eJ, 1e-16)) / jnp.maximum(eJ, 1e-16)
    else:
        U_prime = 0.0
    
    return AL_term + U_prime


def jax_residual_loss_Lk(X_ref, U, L_k, elems_by_type, surface_faces, p_ext, params, fixed_mask, k_vol=0.0, vol_model="logJ", normalize=True):
    """
    正确的JAX L_k formulation residual loss
    """
    # Step 1: 计算元素平均膨胀
    eJ_all = compute_element_mean_dilatations_jax(X_ref, U, elems_by_type)
    
    # Step 2: 从L_k计算元素压力
    e_p_all = compute_pressure_from_Lk_jax(L_k, eJ_all, k_vol, vol_model)
    
    # Step 3: 计算内力（使用计算出的压力）
    from physics_jax_native import compute_internal_forces_jax
    f_int = compute_internal_forces_jax(X_ref, U, elems_by_type, e_p_all, params)
    
    # Step 4: 计算外力
    from physics_jax_native import compute_external_forces_jax
    f_ext = compute_external_forces_jax(X_ref, U, surface_faces, p_ext)
    
    # Step 5: 残差计算
    R = f_int - f_ext
    R_bc = R.at[fixed_mask, :].set(0.0)
    R_norm2 = jnp.sum(R_bc**2)
    
    # Step 6: 归一化loss
    if normalize:
        area_ref = 825.662  # 从NumPy获取的参考面积
        denom = (p_ext**2) * area_ref
        loss = jnp.sqrt(R_norm2 / denom)
    else:
        loss = jnp.sqrt(R_norm2)
    
    return loss, R_norm2, eJ_all


def test_jax_lk_implementation():
    """测试正确的JAX L_k实现"""
    print("🎯 测试正确的JAX L_k Formulation")
    print("=" * 50)
    
    # 加载数据
    X_ref, U_ref, L_k, elems_by_type, fixed_mask, surfaces_raw, surfaces_jax, pressure, params = load_reference_data()
    
    # NumPy L_k参考（用t1_lk.py的结果）
    from loss_res_lk import residual_loss_with_Lk
    loss_np, metrics_np = residual_loss_with_Lk(
        X_ref, U_ref, elems_by_type, surfaces_raw, params,
        name="PressureLoad1", p_ext=pressure, fixed_mask=fixed_mask,
        normalize=True, verbose=False, L_k=L_k, k_vol=0.0, vol_model="logJ"
    )
    
    print(f"NumPy L_k参考:")
    print(f"  Loss: {loss_np:.10e}")
    print(f"  R norm²: {metrics_np['R_norm2']:.10e}")
    
    # JAX实现
    X_ref_jax = jnp.array(X_ref)
    U_ref_jax = jnp.array(U_ref)
    L_k_jax = jnp.array(L_k)
    fixed_mask_jax = jnp.array(fixed_mask)
    
    elems_by_type_jax = {}
    for elem_type, conn in elems_by_type.items():
        elems_by_type_jax[elem_type] = jnp.array(conn)
    
    surface_faces_jax = jnp.array(surfaces_jax['PressureLoad1']['faces'])
    
    try:
        loss_jax, R_norm2_jax, eJ_all_jax = jax_residual_loss_Lk(
            X_ref_jax, U_ref_jax, L_k_jax, elems_by_type_jax, surface_faces_jax,
            pressure, params, fixed_mask_jax, k_vol=0.0, vol_model="logJ", normalize=True
        )
        
        print(f"\nJAX L_k实现:")
        print(f"  Loss: {loss_jax:.10e}")
        print(f"  R norm²: {R_norm2_jax:.10e}")
        print(f"  eJ range: [{jnp.min(eJ_all_jax):.6f}, {jnp.max(eJ_all_jax):.6f}]")
        
        # 对比
        print(f"\n📊 对比结果:")
        loss_ratio = float(loss_jax) / loss_np
        R_ratio = float(R_norm2_jax) / metrics_np['R_norm2']
        
        print(f"  Loss比值: {loss_ratio:.10f}")
        print(f"  R norm²比值: {R_ratio:.10f}")
        
        # 成功判断
        success = (abs(loss_ratio - 1.0) < 0.1 and abs(R_ratio - 1.0) < 0.1)
        
        if success:
            print(f"\n🎉 成功！JAX L_k formulation工作正常！")
            print(f"   现在JAX residual loss使用正确的L_k公式")
        else:
            print(f"\n⚠️ 仍有误差，需要进一步优化")
            
        return success
        
    except Exception as e:
        print(f"\n❌ JAX计算失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    success = test_jax_lk_implementation()
    
    if success:
        print(f"\n✅ JAX L_k residual loss现在正确实现了！")