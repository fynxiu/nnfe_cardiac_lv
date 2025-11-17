# NNFE 损失设计（Loss Design）

本文档概述当前仓库中用于训练 NNFE 的损失项与配套工具，包含三场公式、锚点（anchors）、体积屏障（barrier）与体积单调约束（monotonicity）的设计与用法。

## 总览
- 三场公式：在 `loss_res_lk.py` 中使用 Lagrange 乘子表示各单元压力
  - 元素平均胀缩比：`eJ = compute_element_mean_dilatations(X_ref, U, elems_by_type)`
  - 压力恢复：`e_p = L_k * h'(eJ) + U'(eJ)`，其中 `h'(J)=1/J`，`U'(J)=K*ln(J)/J`
  - 残差损失：`residual_loss_with_Lk(...)`，已按 `sqrt(||R||^2 / (p_ext^2 * A0))` 规范化
- Dirichlet 约束（硬约束）：`apply_dirichlet(...)` 先将 `U_pred` 投影到可行域，再进入残差计算

## 锚点（Anchors）
文件：`losses.py`
- U 锚点：`anchor_u_loss(U_hat, U_ref, fixed_mask=None, reduction='mean')`
  - 仅对自由 DOF 计入误差（遵循 `fixed_mask`），`mean` 时按自由 DOF 个数均值化
- L_k 锚点：`anchor_lk_loss(Lk_hat, Lk_ref, elem_weights=None, reduction='mean')`
  - 可选元素权重 `elem_weights`；`mean` 时按权重和均值化
- 备注：本项目当前仅使用 U 与 L_k 的锚点（不对 e_p 做锚点）

## 体积屏障（Barrier）
- 函数：`barrier_ej_loss(eJ, J_min=0.6, J_max=1.8, softness=50.0, reduction='mean')`
- 对 `eJ` 越界（小于 `J_min` 或大于 `J_max`）以 softplus 方式平滑惩罚，鼓励避免单元翻转与过度涨缩
- 建议：`J_min` 与 `J_max` 可按材料与数据分布微调；`softness` 越大，近似 ReLU 越紧

## 体积工具与单调约束（Monotonicity）
文件：`geometry_volumes.py`、`losses.py`
- 体积工具：
  - `prepare_volume_context(X_ref, elems_by_type, mesh_path=None, node_ids=None, surface=None)` 预构建 `faces` 与基线体积 `V0`
  - `compute_volume_change(X_ref, U, ctx, method='deformed') -> (dV, dV_over_V0)` 支持批量 `(B,N,3)`
  - `surface` 指定时用于腔体/受压面；未指定时按整体边界
- 单调约束：`monotonic_volume_loss(X_ref, U_batch, ctx, pairs, margin=0.0, relative=False, method='deformed', use_softplus=False)`
  - 对成对载荷 `(i<j, p_i<p_j)`，若 `V_i > V_j + tol` 则惩罚
  - `tol = margin`（绝对体积单位）；或 `tol = margin * V0` 当 `relative=True`
  - 推荐使用 `relative=True`，`margin ≈ 1e-3~1e-2`，在不同几何/网格间更稳健

## 组合与权重（建议）
- 总损失：`L = w_res*L_res + w_U*L_U + w_L*L_Lk + w_bar*L_bar + w_mono*L_mono`
- 参考权重：`w_res=1.0`；`w_bar≈1e-3~1e-2`；`w_U、w_L` 从 `1.0` 起；`w_mono≈1e-3`
- 课程式：先收敛残差与轻量屏障，再引入锚点与单调正则

## 简要示例
```python
# 体积上下文（一次性）
ctx = prepare_volume_context(X_ref, elems_by_type, mesh_path=FEB, node_ids=node_ids, surface='PressureLoad1')

# 训练步内：
U_proj = apply_dirichlet(U_pred, bc_mask, U_bc)
loss_res, metrics = residual_loss_with_Lk(..., U=U_proj, L_k=Lk_pred)

# eJ 与 barrier
eJ_all = compute_element_mean_dilatations(X_ref, U_proj, elems_by_type)
L_bar = barrier_ej_loss(eJ_all)

# anchors
L_U = anchor_u_loss(U_proj, U_ref, fixed_mask=fixed_mask)
L_L = anchor_lk_loss(Lk_pred, Lk_ref)

# 单调（batch pair），推荐使用相对容差
L_mono = monotonic_volume_loss(
    X_ref, U_batch, ctx, pairs=[(i, j)], margin=1e-3, relative=True
)

L_total = w_res*loss_res + w_bar*L_bar + w_U*L_U + w_L*L_L + w_mono*L_mono
```

## 测试与参考
- 单测：`tests/test_losses_anchors_barrier.py`、`tests/test_volume_utils.py`、`tests/test_lk_pressure.py`、`tests/test_dilatation.py`
- 集成：`tests/test_lk_formulation.py`、`tests/test_bc_projection.py`、`demos/demo_bc_projection.py`
