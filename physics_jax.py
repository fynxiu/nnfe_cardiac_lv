#!/usr/bin/env python3
"""
Pure JAX implementation of physics computation - no pure_callback needed.

This module implements the core physics calculations directly in JAX,
avoiding the need for NumPy callbacks and format conversions.
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Dict, Tuple, Any
from shape_functions_jax import (
    hex8_volume_integration, penta6_volume_integration,
)
from material_jax_orthotropic import dev_stress_febio_batch_jax

# -------------------------
# Face tag helpers (hex8)
# -------------------------
_TAG_ORDER = ['z-', 'z+', 'y-', 'y+', 'x-', 'x+']

def _build_tag_tables():
    """Precompute N4/dN4/cols/sgn for each hex face tag.

    Returns:
        N4_by_tag: (6, 4, 8)
        dN4_by_tag: (6, 4, 8, 3)
        colA_by_tag: (6,)
        colB_by_tag: (6,)
        sgn_by_tag: (6,)
    """
    from loss_res import _hex_face_gauss_data
    N4_list, dN4_list, colA, colB, sgn_list = [], [], [], [], []
    for tag in _TAG_ORDER:
        N4, dN4, cols, sgn = _hex_face_gauss_data(tag)
        N4_list.append(N4)
        dN4_list.append(dN4)
        colA.append(cols[0])
        colB.append(cols[1])
        sgn_list.append(sgn)
    return (
        jnp.array(N4_list),
        jnp.array(dN4_list),
        jnp.array(colA),
        jnp.array(colB),
        jnp.array(sgn_list),
    )

def _precompute_face_owner_arrays(elems_by_type: Dict[str, np.ndarray], surface_faces: np.ndarray):
    """Map each face (quad4) to its owner hex8 element and tag id.

    Returns:
        owner_idx: (F,) int array of owner element indices
        tag_id: (F,) int array mapping to _TAG_ORDER
    """
    from loss_res import build_hex_face_owner_map
    hex8_conn = np.asarray(elems_by_type['hex8'], dtype=int)
    face_map = build_hex_face_owner_map(hex8_conn)
    tag_to_id = {t: i for i, t in enumerate(_TAG_ORDER)}

    owner_idx = []
    tag_ids = []
    for fnodes in np.asarray(surface_faces, dtype=int):
        key = frozenset(int(i) for i in fnodes.tolist())
        owner = face_map.get(key, None)
        if owner is None:
            owner_idx.append(-1)
            tag_ids.append(-1)
        else:
            e_id, tag = owner
            owner_idx.append(int(e_id))
            tag_ids.append(tag_to_id.get(tag, -1))
    return np.asarray(owner_idx, dtype=int), np.asarray(tag_ids, dtype=int)

def compute_element_jacobians_jax(X_ref: jnp.ndarray, U: jnp.ndarray, 
                                  elem_connectivity: jnp.ndarray, elem_type: str) -> jnp.ndarray:
    """Compute element jacobians using JAX operations.
    
    Args:
        X_ref: (N, 3) reference coordinates
        U: (N, 3) displacements
        elem_connectivity: (E, nodes_per_elem) element connectivity
        elem_type: element type ('hex8' or 'penta6')
        
    Returns:
        jac_det: (E,) determinant of jacobian for each element
    """
    if elem_type == 'hex8':
        return _compute_hex8_jacobians_jax(X_ref, U, elem_connectivity)
    elif elem_type == 'penta6':
        return _compute_penta6_jacobians_jax(X_ref, U, elem_connectivity) 
    else:
        raise ValueError(f"Unsupported element type: {elem_type}")


def _compute_hex8_jacobians_jax(X_ref: jnp.ndarray, U: jnp.ndarray, 
                                elem_conn: jnp.ndarray) -> jnp.ndarray:
    """Compute hex8 jacobians using precise shape functions."""
    
    def single_element_jac(elem_nodes):
        # Get element node coordinates
        X_elem = X_ref[elem_nodes]  # (8, 3)
        U_elem = U[elem_nodes]      # (8, 3)
        X_current = X_elem + U_elem  # Current configuration
        
        # Compute volumes using precise integration
        volume_ref = hex8_volume_integration(X_elem)
        volume_current = hex8_volume_integration(X_current)
        
        # Jacobian determinant = current_volume / reference_volume
        jac_det = volume_current / jnp.maximum(volume_ref, 1e-12)
        
        return jac_det
    
    # Vectorize over all elements
    jac_dets = jax.vmap(single_element_jac)(elem_conn)
    return jac_dets


def _compute_penta6_jacobians_jax(X_ref: jnp.ndarray, U: jnp.ndarray,
                                  elem_conn: jnp.ndarray) -> jnp.ndarray:
    """Compute penta6 jacobians using precise shape functions."""
    
    def single_element_jac(elem_nodes):
        X_elem = X_ref[elem_nodes]  # (6, 3)
        U_elem = U[elem_nodes]      # (6, 3)
        X_current = X_elem + U_elem
        
        # Compute volumes using precise integration
        volume_ref = penta6_volume_integration(X_elem)
        volume_current = penta6_volume_integration(X_current)
        
        # Jacobian determinant = current_volume / reference_volume
        jac_det = volume_current / jnp.maximum(volume_ref, 1e-12)
        
        return jac_det
    
    jac_dets = jax.vmap(single_element_jac)(elem_conn)
    return jac_dets


def compute_internal_forces_jax_precise(
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    elems_by_type: Dict[str, jnp.ndarray],
    p_elem: jnp.ndarray,
    params: Dict[str, Any],
) -> jnp.ndarray:
    """Exact internal force assembly (parity with NumPy TL formulation).

    Implements: P = J (s_dev + p I) F^{-T}, f_int = ∑_g (GradN @ P^T) dV0
    with the same Gauss rules and algebraic operations as loss_res.py.
    """
    Nn = int(X_ref.shape[0])
    f_int = jnp.zeros((Nn, 3), dtype=X_ref.dtype)

    x = X_ref + U

    elem_start = 0
    I3 = jnp.eye(3)

    # HEX8 block
    if 'hex8' in elems_by_type:
        hex8_conn = elems_by_type['hex8']
        E = int(hex8_conn.shape[0])
        if E > 0:
            Xe = X_ref[hex8_conn]  # (E,8,3)
            xe = x[hex8_conn]      # (E,8,3)

            # Gauss data (from NumPy tables)
            from loss_res import _HEX8_dN, _HEX8_W
            dN_tab = jnp.array(_HEX8_dN)     # (8,8,3)
            w8 = jnp.array(_HEX8_W)          # (8,)

            # Build ∂X/∂ξ and ∂x/∂ξ at Gauss points
            dX = jnp.einsum("eni, gnj -> egij", Xe, dN_tab)  # (E,8,3,3)
            dx = jnp.einsum("eni, gnj -> egij", xe, dN_tab)  # (E,8,3,3)

            # F via solve on transposed to match NumPy’s solve pattern
            dX_T = jnp.swapaxes(dX, -1, -2)
            dx_T = jnp.swapaxes(dx, -1, -2)
            F_T = jnp.linalg.solve(dX_T, dx_T)
            F = jnp.swapaxes(F_T, -1, -2)    # (E,8,3,3)

            # J and masks
            J = jnp.linalg.det(F)
            J = jnp.maximum(J, 1e-30)
            valid = jnp.isfinite(J) & (J > 0.0)

            # F^{-T}
            I3b = jnp.broadcast_to(I3, F.shape)
            Finv = jnp.linalg.solve(F, I3b)
            FinvT = jnp.swapaxes(Finv, -1, -2)

            # GradN = dN (∂X/∂ξ)^{-1}
            B = jnp.swapaxes(dN_tab, -1, -2)  # (8,3,8)
            B_b = jnp.broadcast_to(B[jnp.newaxis, ...], dX_T.shape[:-2] + B.shape[-2:])  # (E,8,3,8)
            GradN_T = jnp.linalg.solve(dX_T, B_b)
            GradN = jnp.swapaxes(GradN_T, -1, -2)  # (E,8,8,3)

            # Deviatoric stress (batched)
            s_dev = dev_stress_febio_batch_jax(F, params)  # (E,8,3,3)
            s_dev = jnp.where(valid[..., None, None], s_dev, 0.0)

            # Hydrostatic pressure per element (constant over Gauss)
            p_e = p_elem[elem_start:elem_start + E]  # (E,)
            p_gauss = jnp.broadcast_to(p_e[:, None], J.shape)  # (E,8)

            # First Piola
            P = (J[..., None, None]) * (s_dev + p_gauss[..., None, None] * I3)
            P = jnp.einsum("egij, egjk -> egik", P, FinvT)

            # Reference measure dV0 = |det(∂X/∂ξ)| * w_g
            dV0 = jnp.abs(jnp.linalg.det(dX)) * w8[jnp.newaxis, :]
            dV0 = jnp.where(valid, dV0, 0.0)

            # Node contribution and integrate over Gauss
            fint_e_g = jnp.einsum("egnl, egjl -> egnj", GradN, P)  # (E,8,6?) corrected dims -> (E,8,8,3)·(E,8,3,3)
            fint_e = jnp.einsum("egnj, eg -> enj", fint_e_g, dV0)   # (E,8,3)

            # Assemble to global via scatter-add
            idx_flat = hex8_conn.reshape(-1)
            forces_flat = fint_e.reshape(-1, 3)
            f_int = f_int.at[idx_flat].add(forces_flat)

            elem_start += E

    # PENTA6 block
    if 'penta6' in elems_by_type:
        penta6_conn = elems_by_type['penta6']
        E = int(penta6_conn.shape[0])
        if E > 0:
            Xe = X_ref[penta6_conn]  # (E,6,3)
            xe = x[penta6_conn]      # (E,6,3)

            from loss_res import _WED6_dN, _WED6_W
            dN_tab = jnp.array(_WED6_dN)  # (6,6,3)
            w6 = jnp.array(_WED6_W)       # (6,)

            dX = jnp.einsum("eni, gnj -> egij", Xe, dN_tab)
            dx = jnp.einsum("eni, gnj -> egij", xe, dN_tab)

            dX_T = jnp.swapaxes(dX, -1, -2)
            dx_T = jnp.swapaxes(dx, -1, -2)
            F_T = jnp.linalg.solve(dX_T, dx_T)
            F = jnp.swapaxes(F_T, -1, -2)

            J = jnp.linalg.det(F)
            J = jnp.maximum(J, 1e-30)
            valid = jnp.isfinite(J) & (J > 0.0)

            I3b = jnp.broadcast_to(I3, F.shape)
            Finv = jnp.linalg.solve(F, I3b)
            FinvT = jnp.swapaxes(Finv, -1, -2)

            B = jnp.swapaxes(dN_tab, -1, -2)  # (6,3,6)
            B_b = jnp.broadcast_to(B[jnp.newaxis, ...], dX_T.shape[:-2] + B.shape[-2:])
            GradN_T = jnp.linalg.solve(dX_T, B_b)
            GradN = jnp.swapaxes(GradN_T, -1, -2)  # (E,6,6,3)

            s_dev = dev_stress_febio_batch_jax(F, params)  # (E,6,3,3)
            s_dev = jnp.where(valid[..., None, None], s_dev, 0.0)

            p_e = p_elem[elem_start:elem_start + E]
            p_gauss = jnp.broadcast_to(p_e[:, None], J.shape)

            P = (J[..., None, None]) * (s_dev + p_gauss[..., None, None] * I3)
            P = jnp.einsum("egij, egjk -> egik", P, FinvT)

            dV0 = jnp.abs(jnp.linalg.det(dX)) * w6[jnp.newaxis, :]
            dV0 = jnp.where(valid, dV0, 0.0)

            fint_e_g = jnp.einsum("egnl, egjl -> egnj", GradN, P)
            fint_e = jnp.einsum("egnj, eg -> enj", fint_e_g, dV0)

            idx_flat = penta6_conn.reshape(-1)
            forces_flat = fint_e.reshape(-1, 3)
            f_int = f_int.at[idx_flat].add(forces_flat)

            elem_start += E

    return f_int


def compute_external_forces_jax_precise_fast(
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    static: Dict[str, Any],
    p_ext: float,
) -> Tuple[jnp.ndarray, float]:
    """Fast external force assembly using precomputed owners and tag tables.

    Vectorized across all faces; avoids dynamic indexing inside JIT.
    """
    N = int(X_ref.shape[0])
    f_ext = jnp.zeros((N, 3), dtype=X_ref.dtype)
    area_total = jnp.array(0.0, dtype=X_ref.dtype)

    faces = static['faces']         # (F, 4)
    owner = static['owner']         # (F,)
    tag_id = static['tag_id']       # (F,)
    if faces.shape[0] == 0:
        return f_ext, area_total

    hex8_conn = static['elems_by_type'].get('hex8', jnp.zeros((0, 8), dtype=jnp.int32))
    if hex8_conn.shape[0] == 0:
        return f_ext, area_total

    # Gather per-face data
    con8 = hex8_conn[owner]                         # (F,8)
    X = X_ref
    x = X_ref + U
    Xe = X[con8]                                    # (F,8,3)
    xe = x[con8]                                    # (F,8,3)
    Xq = x[faces]                                   # (F,4,3)

    # Tag tables per face
    N4_by_tag = static['N4_by_tag']                 # (6,4,8)
    dN4_by_tag = static['dN4_by_tag']               # (6,4,8,3)
    colA_by_tag = static['colA_by_tag']             # (6,)
    colB_by_tag = static['colB_by_tag']             # (6,)
    sgn_by_tag = static['sgn_by_tag']               # (6,)

    N4_f = N4_by_tag[tag_id]                        # (F,4,8)
    dN4_f = dN4_by_tag[tag_id]                      # (F,4,8,3)
    sgn_f = sgn_by_tag[tag_id]                      # (F,)
    colA_f = colA_by_tag[tag_id]                    # (F,)
    colB_f = colB_by_tag[tag_id]                    # (F,)

    # dX, dx: (F,4,3,3)
    dX = jnp.einsum('fni, fgnj -> fgij', Xe, dN4_f)
    dx = jnp.einsum('fni, fgnj -> fgij', xe, dN4_f)

    # F, J
    dX_T = jnp.swapaxes(dX, -1, -2)
    dx_T = jnp.swapaxes(dx, -1, -2)
    F_T = jnp.linalg.solve(dX_T, dx_T)
    F = jnp.swapaxes(F_T, -1, -2)
    J = jnp.linalg.det(F)

    # Select columns per face for normal computation
    def select_col(A, idx):
        # A: (4,3,3), idx: () int -> returns (4,3)
        idx_b = jnp.broadcast_to(idx, (4, 3))
        return jnp.take_along_axis(A, idx_b[..., None], axis=-1)[..., 0]

    def n0_face(dX_f, sgn, ca, cb, Xq_f):
        a = select_col(dX_f, ca)
        b = select_col(dX_f, cb)
        N0p = sgn * jnp.cross(a, b)                 # (4,3)
        Npoly = jnp.cross(Xq_f[1] - Xq_f[0], Xq_f[3] - Xq_f[0]) + \
                jnp.cross(Xq_f[2] - Xq_f[1], Xq_f[0] - Xq_f[1])
        flip = (jnp.einsum('gj,j->g', N0p, Npoly) < 0.0)[..., None]
        N0p = jnp.where(flip, -N0p, N0p)
        dA0 = jnp.linalg.norm(N0p, axis=-1)
        n0 = jnp.where(dA0[..., None] > 1e-16, N0p / jnp.maximum(dA0, 1e-30)[..., None], 0.0)
        return n0, dA0

    n0, dA0 = jax.vmap(n0_face)(dX, sgn_f, colA_f, colB_f, Xq)   # n0: (F,4,3), dA0: (F,4)

    # t0 = -p_ext * J * F^{-T} * n0
    I3 = jnp.eye(3)
    I3b = jnp.broadcast_to(I3, F.shape)
    Finv = jnp.linalg.solve(F, I3b)
    FinvT = jnp.swapaxes(Finv, -1, -2)
    p_val = jnp.asarray(p_ext)
    t0 = -p_val * jnp.einsum('fgij, fgj -> fgi', FinvT, n0) * J[..., None]

    # Assemble nodal forces
    fa_e = jnp.einsum('fgn, fgi, fg -> fni', N4_f, t0, dA0)
    idx_flat = con8.reshape(-1)
    forces_flat = (-fa_e).reshape(-1, 3)
    f_ext = f_ext.at[idx_flat].add(forces_flat)
    area_total = jnp.sum(dA0)

    return f_ext, area_total


def _compute_element_dilatations(static: Dict[str, Any], X_ref: jnp.ndarray, U: jnp.ndarray):
    elems = static['elems_by_type']
    eJ_blocks = []
    for elem_type, conn in elems.items():
        if conn.shape[0] > 0:
            eJ_blocks.append(compute_element_jacobians_jax(X_ref, U, conn, elem_type))
    eJ = jnp.concatenate(eJ_blocks) if eJ_blocks else jnp.array([])
    eJ = jnp.maximum(eJ, 1e-30)
    return eJ


def _residual_loss_native_fast_core(
    static: Dict[str, Any],
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    ep: jnp.ndarray,
    p_ext: float,
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool,
) -> Tuple[float, Dict[str, jnp.ndarray]]:
    elems = static['elems_by_type']
    p_cap = jnp.asarray(params.get("p_cap", 1e6))
    ep = jnp.clip(ep, -p_cap, p_cap)

    # Internal and external forces
    f_int = compute_internal_forces_jax_precise(X_ref, U, elems, ep, params)
    f_ext, area_ref = compute_external_forces_jax_precise_fast(X_ref, U, static, p_ext)

    R = f_int + f_ext

    # Apply mask to get free DOF components
    if fixed_mask.ndim == 1:
        mask_dof = jnp.broadcast_to(fixed_mask[:, None], R.shape)
    else:
        mask_dof = fixed_mask

    # Compute residual and external force on free DOFs only
    free_mask = 1.0 - mask_dof.astype(jnp.float64)  # 1=free, 0=fixed
    R_free = R * free_mask
    f_ext_free = f_ext * free_mask

    # FEBio uses the squared 2-norm (dot product) for convergence checks
    R_sq = jnp.vdot(R_free, R_free).real
    f_ext_sq_free = jnp.vdot(f_ext_free, f_ext_free).real

    R_norm = jnp.sqrt(R_sq)
    f_ext_norm_free = jnp.sqrt(f_ext_sq_free)

    if normalize:
        # stop-gradient keeps the scaling factor fixed
        denom_sq = jax.lax.stop_gradient(jnp.maximum(f_ext_sq_free, 1e-20))
        loss = R_sq / denom_sq
    else:
        loss = R_sq

    metrics = {
        'R_norm': R_norm,
        'R_sq': R_sq,
        'f_int_norm': jnp.linalg.norm(f_int),
        'f_ext_norm': jnp.linalg.norm(f_ext),
        'f_ext_norm_free': f_ext_norm_free,
        'f_ext_sq_free': f_ext_sq_free,
        'area_ref': area_ref,
        'area_eff': f_ext_norm_free / jnp.maximum(jnp.abs(p_ext), 1e-10),  # Effective area
        'f_ext': f_ext,
    }
    return loss, metrics

def residual_loss_native_fast(
    static: Dict[str, Any],
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    L_k: jnp.ndarray,
    p_ext: float,
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = True,
) -> Tuple[float, Dict[str, jnp.ndarray]]:
    """Fast native residual loss using precomputed static arrays (no Python loops)."""
    eJ = _compute_element_dilatations(static, X_ref, U)

    # Convert L_k -> per-element pressure
    k_bulk = jnp.asarray(params.get('k_bulk', 0.0))
    ep = L_k / eJ + k_bulk * jnp.log(eJ) / eJ

    return _residual_loss_native_fast_core(
        static,
        X_ref,
        U,
        ep,
        p_ext,
        params,
        fixed_mask,
        normalize,
    )


def residual_loss_native_penalty_only(
    static: Dict[str, Any],
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    p_ext: float,
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = False,
) -> Tuple[float, Dict[str, Any]]:
    """纯体积罚式方法的损失函数（不使用ep）.

    使用纯penalty方法：p = k_bulk * log(J) / J
    不需要Lagrange乘子或预先给定的ep值

    Args:
        static: 静态数据
        X_ref: 参考坐标 (N_nodes, 3)
        U: 位移场 (N_nodes, 3)
        p_ext: 外部压力
        params: 材料参数（必须包含k_bulk）
        fixed_mask: 固定节点掩码
        normalize: 是否归一化

    Returns:
        loss: 损失值
        aux: 辅助信息字典
    """
    # 1. 计算元素体积比 eJ = det(F)
    eJ = _compute_element_dilatations(static, X_ref, U)
    eJ = jnp.maximum(eJ, 1e-12)  # 数值稳定性

    # 2. 纯penalty方法：p = k_bulk * log(J) / J
    k_bulk = jnp.asarray(params.get('k_bulk', 1000), dtype=jnp.float64)
    ep_penalty = k_bulk * jnp.log(eJ) / eJ

    # 3. 使用penalty压力调用核心损失函数
    loss, aux = _residual_loss_native_fast_core(
        static, X_ref, U, ep_penalty, p_ext, params, fixed_mask, normalize
    )

    # 4. 计算J统计信息（用于训练稳定性监控）
    J_min = jnp.min(eJ)
    J_max = jnp.max(eJ)
    abs_log_J = jnp.abs(jnp.log(eJ))
    mean_abs_log_J = jnp.mean(abs_log_J)

    # 5. 添加penalty相关的辅助信息 (只包含JAX数组，避免vmap错误)
    aux_penalty = {
        'ep_penalty_mean': jnp.mean(ep_penalty),
        'eJ_mean': jnp.mean(eJ),
        'lnJ_mean': jnp.mean(jnp.log(eJ)),
        'k_bulk': k_bulk,
        # J统计信息（用于检测元素翻转和训练不稳定性）
        'J_min': J_min,
        'J_max': J_max,
        'mean_abs_log_J': mean_abs_log_J,
    }
    aux.update(aux_penalty)
    return loss, aux
