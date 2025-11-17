#!/usr/bin/env python3
"""
解释两种方法的差异
"""

import sys
sys.path.append('.')

from test_identical_conditions import load_reference_data

print("🔍 解释R norm²差异的原因")
print("=" * 50)

# 加载数据
X_ref, U_ref, L_k, elems_by_type, fixed_mask, surfaces_raw, surfaces_jax, pressure, params = load_reference_data()

# 方法1：错误的方式（我在test_jax_loss_final.py中用的）
print("❌ 错误方法 (直接用p_elem):")
from loss_res import residual_loss
p_elem_dict = {
    'hex8': L_k[:elems_by_type['hex8'].shape[0]], 
    'penta6': L_k[elems_by_type['hex8'].shape[0]:]
}

loss_wrong, metrics_wrong = residual_loss(
    X_ref, U_ref, elems_by_type, surfaces_raw, params,
    p_elem=p_elem_dict,  # 直接用L_k作为p_elem
    p_ext=pressure, normalize=True, vol_model="logJ", k_vol=0.0
)

print(f"  R norm²: {metrics_wrong['R_norm2']:.10e}")
print(f"  Loss: {loss_wrong:.10e}")

# 方法2：正确的方式（t1.py和t1_lk.py中用的）
print("\n✅ 正确方法 (使用L_k formulation):")
from loss_res_lk import residual_loss_with_Lk

loss_correct, metrics_correct = residual_loss_with_Lk(
    X_ref, U_ref, elems_by_type, surfaces_raw, params,
    name="PressureLoad1", p_ext=pressure, fixed_mask=fixed_mask,
    normalize=True, verbose=False, L_k=L_k, k_vol=0.0, vol_model="logJ"
)

print(f"  R norm²: {metrics_correct['R_norm2']:.10e}")
print(f"  Loss: {loss_correct:.10e}")

# 对比
print(f"\n📊 差异对比:")
ratio = metrics_wrong['R_norm2'] / metrics_correct['R_norm2']
print(f"  错误/正确 R norm² 比值: {ratio:.2e}")
print(f"  差异倍数: {ratio:.0f}倍")

print(f"\n🧮 解释:")
print(f"  • 错误方法: 直接将L_k当作元素压力使用")
print(f"  • 正确方法: 通过三场公式 e_p = L_k * h'(eJ) + U'(eJ) 转换")
print(f"  • L_k是拉格朗日乘数，不等于元素压力")
print(f"  • 只有经过正确转换，残差才能达到平衡状态(≈0)")

print(f"\n✅ 结论: 我之前用错了NumPy函数，所以得到了错误的参考值!")