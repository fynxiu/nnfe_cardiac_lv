#!/usr/bin/env python3
"""
Pure JAX implementation of physics computation - no pure_callback needed.

This module implements the core physics calculations directly in JAX,
avoiding the need for NumPy callbacks and format conversions.
"""

import jax
import jax.numpy as jnp
from typing import Dict, Tuple, Any
import numpy as np
import numpy as np
from shape_functions_jax import (
    hex8_volume_integration, penta6_volume_integration,
    compute_jacobian_hex8, compute_jacobian_penta6,
    hex8_shape_derivatives, penta6_shape_derivatives
)
from material_jax_orthotropic import dev_stress_febio_jax
from physics_jax_orthotropic import compute_internal_forces_orthotropic_jax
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


def compute_internal_forces_jax(X_ref: jnp.ndarray, U: jnp.ndarray,
                                elems_by_type: Dict[str, jnp.ndarray],
                                L_k: jnp.ndarray,
                                params: Dict[str, Any]) -> jnp.ndarray:
    """Compute internal forces using orthotropic material model.

    Args:
        X_ref: (N, 3) reference coordinates
        U: (N, 3) displacements  
        elems_by_type: element connectivity by type
        L_k: (E,) Lagrange multipliers
        params: orthotropic material parameters
        
    Returns:
        f_int: (N, 3) internal force vector
    """
    # Convert L_k -> element pressure e_p using three-field formulation
    # e_p = L_k * h'(eJ) + U'(eJ) with h'(J)=1/J and U'(J)=K*ln(J)/J (logJ model)
    # Use JAX array for k_bulk to avoid Python float conversion under jit
    k_bulk = jnp.asarray(params.get('k_bulk', 0.0))

    N = X_ref.shape[0]
    f_int = jnp.zeros((N, 3))

    elem_start = 0
    for elem_type, elem_conn in elems_by_type.items():
        E = elem_conn.shape[0]
        if E == 0:
            continue

        # Slice L_k for this block
        L_k_elem = L_k[elem_start:elem_start + E]
        elem_start += E

        # Compute element-mean dilatation eJ for this block
        eJ_elem = compute_element_jacobians_jax(X_ref, U, elem_conn, elem_type)
        eJ_elem = jnp.maximum(eJ_elem, 1e-12)

        # Convert to pressure
        e_p_elem = L_k_elem / eJ_elem + k_bulk * jnp.log(eJ_elem) / eJ_elem

        # Compute internal forces for this block using e_p as hydrostatic pressure
        if elem_type == 'hex8':
            f_int_elem = compute_internal_forces_orthotropic_jax(
                X_ref, U, {elem_type: elem_conn}, e_p_elem, params
            )
        elif elem_type == 'penta6':
            f_int_elem = compute_internal_forces_orthotropic_jax(
                X_ref, U, {elem_type: elem_conn}, e_p_elem, params
            )
        else:
            raise ValueError(f"Unsupported element type: {elem_type}")

        # Accumulate
        f_int = f_int + f_int_elem

    return f_int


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


def _compute_element_forces_jax(X_ref: jnp.ndarray, U: jnp.ndarray,
                                elem_conn: jnp.ndarray, e_p: jnp.ndarray,
                                elem_type: str) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute element force contributions using JAX.
    
    Returns:
        node_indices: (total_nodes,) flattened node indices
        forces: (total_nodes, 3) corresponding forces
    """
    def single_element_force(elem_nodes, pressure):
        X_elem = X_ref[elem_nodes]
        U_elem = U[elem_nodes]
        
        # Simplified force computation
        nodes_per_elem = elem_nodes.shape[0]
        
        # Distribute pressure force to nodes
        force_magnitude = pressure / nodes_per_elem
        forces = jnp.ones((nodes_per_elem, 3)) * force_magnitude
        
        return elem_nodes, forces
    
    # Vectorize over all elements
    node_indices, elem_forces = jax.vmap(single_element_force)(elem_conn, e_p)
    
    # Flatten for scatter operations
    node_indices_flat = node_indices.flatten()
    forces_flat = elem_forces.reshape(-1, 3)
    
    return node_indices_flat, forces_flat


def compute_external_forces_jax(X_ref: jnp.ndarray, U: jnp.ndarray,
                                surface_faces: jnp.ndarray, p_ext: float) -> jnp.ndarray:
    """Compute external forces from pressure loading using JAX.
    Fixed version that avoids vmap issues and conditional logic.
    """
    N = X_ref.shape[0]
    f_ext = jnp.zeros((N, 3))
    
    # Assume all faces are quad4 (4 nodes per face) for simplicity
    # This matches our test data where all faces are quad4
    def single_quad4_force(face_nodes):
        # Get face coordinates
        X_face = X_ref[face_nodes]  # (4, 3)
        U_face = U[face_nodes]      # (4, 3)
        X_current = X_face + U_face
        
        # Compute face area and normal for quad4
        diag1 = X_current[2] - X_current[0]
        diag2 = X_current[3] - X_current[1]
        cross_prod = jnp.cross(diag1, diag2)
        area = jnp.linalg.norm(cross_prod) / 2.0
        normal = cross_prod / jnp.maximum(jnp.linalg.norm(cross_prod), 1e-12)
        
        # Distribute pressure force to face nodes
        total_force = p_ext * area * normal
        force_per_node = total_force / 4.0  # quad4 has 4 nodes
        
        # Return forces for each node
        return jnp.tile(force_per_node, (4, 1))
    
    # Compute forces for all faces using vmap
    face_forces = jax.vmap(single_quad4_force)(surface_faces)  # (F, 4, 3)
    
    # Assemble into global force vector
    face_node_indices = surface_faces.flatten()  # (F*4,)
    face_forces_flat = face_forces.reshape(-1, 3)  # (F*4, 3)
    
    f_ext = f_ext.at[face_node_indices].add(face_forces_flat)
    
    return f_ext


def _build_hex_face_owner_map_np(hex8_conn: np.ndarray) -> Dict[Tuple[int, ...], Tuple[int, str]]:
    """Build a face→(owner_element, tag) map using NumPy (helper for JAX parity).

    Tags follow loss_res._face_param_rule: 'z-', 'z+', 'y-', 'y+', 'x-', 'x+'.
    """
    # Reuse the exact mapping from loss_res to avoid inconsistencies
    from loss_res import build_hex_face_owner_map

    hex_list = np.asarray(hex8_conn, dtype=int)
    fmap = build_hex_face_owner_map(hex_list)

    # Convert frozenset keys to sorted tuple to simplify lookups
    out = {}
    for key, val in fmap.items():
        tup = tuple(sorted(int(i) for i in key))
        out[tup] = val
    return out


def compute_external_forces_jax_precise(
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    elems_by_type: Dict[str, jnp.ndarray],
    surface_faces: jnp.ndarray,
    p_ext: float,
) -> Tuple[jnp.ndarray, float]:
    """Vectorized external force assembly for hex8 quad faces (parity with NumPy)."""
    N = int(X_ref.shape[0])
    f_ext = jnp.zeros((N, 3), dtype=X_ref.dtype)
    area_total = 0.0

    if 'hex8' not in elems_by_type or elems_by_type['hex8'].shape[0] == 0 or surface_faces.shape[0] == 0:
        return f_ext, 0.0

    # Precompute mapping in NumPy (not jitted)
    owner_np, tag_np = _precompute_face_owner_arrays({k: np.array(v) for k, v in elems_by_type.items()}, np.array(surface_faces))
    valid_mask_np = owner_np >= 0
    owner = jnp.array(owner_np[valid_mask_np])
    tag_id = jnp.array(tag_np[valid_mask_np])
    faces = jnp.array(np.array(surface_faces)[valid_mask_np])
    hex8_conn = elems_by_type['hex8']

    # Tag tables
    N4_by_tag, dN4_by_tag, colA_by_tag, colB_by_tag, sgn_by_tag = _build_tag_tables()

    X = X_ref
    x = X_ref + U

    for t_idx in range(len(_TAG_ORDER)):
        mask = (tag_id == t_idx)
        idxs = jnp.where(mask)[0]
        Ft = idxs.shape[0]
        if Ft == 0:
            continue

        faces_t = faces[idxs]                # (Ft,4)
        owners_t = owner[idxs]               # (Ft,)
        con8 = hex8_conn[owners_t]           # (Ft,8)
        Xe = X[con8]                         # (Ft,8,3)
        xe = x[con8]                         # (Ft,8,3)
        Xq = x[faces_t]                      # (Ft,4,3)

        dN4 = dN4_by_tag[t_idx]              # (4,8,3)
        N4 = N4_by_tag[t_idx]                # (4,8)
        sgn = sgn_by_tag[t_idx]
        colA = int(colA_by_tag[t_idx])
        colB = int(colB_by_tag[t_idx])

        dX = jnp.einsum('fni, gnj -> fgij', Xe, dN4)
        dx = jnp.einsum('fni, gnj -> fgij', xe, dN4)

        dX_T = jnp.swapaxes(dX, -1, -2)
        dx_T = jnp.swapaxes(dx, -1, -2)
        F_T = jnp.linalg.solve(dX_T, dx_T)
        F = jnp.swapaxes(F_T, -1, -2)
        J = jnp.linalg.det(F)

        N0p = sgn * jnp.cross(dX[..., :, colA], dX[..., :, colB])  # (Ft,4,3)
        Npoly = jnp.cross(Xq[:, 1] - Xq[:, 0], Xq[:, 3] - Xq[:, 0]) + \
                jnp.cross(Xq[:, 2] - Xq[:, 1], Xq[:, 0] - Xq[:, 1])
        flip = (jnp.einsum('fgj,fj->fg', N0p, Npoly) < 0.0)[..., None]
        N0p = jnp.where(flip, -N0p, N0p)

        dA0 = jnp.linalg.norm(N0p, axis=-1)
        n0 = jnp.where(dA0[..., None] > 1e-16, N0p / jnp.maximum(dA0, 1e-30)[..., None], 0.0)

        I3 = jnp.eye(3)
        I3b = jnp.broadcast_to(I3, F.shape)
        Finv = jnp.linalg.solve(F, I3b)
        FinvT = jnp.swapaxes(Finv, -1, -2)
        t0 = -float(p_ext) * jnp.einsum('fgij, fgj -> fgi', FinvT, n0) * J[..., None]

        fa_e = jnp.einsum('gn, fgi, fg -> fni', N4, t0, dA0)
        idx_flat = con8.reshape(-1)
        forces_flat = (-fa_e).reshape(-1, 3)
        f_ext = f_ext.at[idx_flat].add(forces_flat)
        area_total += float(jnp.sum(dA0))

    return f_ext, area_total


def residual_loss_native_precise(
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    L_k: jnp.ndarray,
    elems_by_type: Dict[str, jnp.ndarray],
    surface_faces: jnp.ndarray,
    p_ext: float,
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = True,
) -> Tuple[float, Dict[str, jnp.ndarray]]:
    """Pure JAX residual loss using precise internal/external assembly.

    - L_k → p_elem via three-field: p = L_k / eJ + K ln(eJ)/eJ where eJ is mean dilatation
    - Internal: compute_internal_forces_jax_precise
    - External: compute_external_forces_jax_precise
    - Residual: R = f_int + f_ext, then apply Dirichlet mask
    """
    # Compute element-mean dilatation eJ via volume ratio (∫J dV0 / ∫ dV0)
    eJ_blocks = []
    for elem_type, conn in elems_by_type.items():
        if conn.shape[0] == 0:
            continue
        eJ_block = compute_element_jacobians_jax(X_ref, U, conn, elem_type)
        eJ_blocks.append(eJ_block)
    eJ = jnp.concatenate(eJ_blocks) if eJ_blocks else jnp.array([])
    eJ = jnp.maximum(eJ, 1e-30)

    # Convert L_k -> per-element pressure
    k_bulk = jnp.asarray(params.get("k_bulk", 0.0))
    p_elem = L_k / eJ + k_bulk * jnp.log(eJ) / eJ
    # Clamp hydrostatic pressure to avoid extreme values in early training
    p_cap = jnp.asarray(params.get("p_cap", 1e6))
    p_elem = jnp.clip(p_elem, -p_cap, p_cap)

    # Internal and external forces
    f_int = compute_internal_forces_jax_precise(X_ref, U, elems_by_type, p_elem, params)
    f_ext, area_ref = compute_external_forces_jax_precise(X_ref, U, elems_by_type, surface_faces, p_ext)

    # Residual
    R = f_int + f_ext

    # Apply Dirichlet BCs
    if fixed_mask.ndim == 1:
        mask_dof = jnp.broadcast_to(fixed_mask[:, None], R.shape)
        R = jnp.where(mask_dof, 0.0, R)
    else:
        R = jnp.where(fixed_mask, 0.0, R)

    R_norm = jnp.linalg.norm(R)

    # Normalization
    if normalize:
        denom = (p_ext ** 2) * area_ref
        loss = jnp.sqrt(R_norm ** 2 / jnp.maximum(denom, 1e-30))
    else:
        loss = R_norm

    metrics = {
        'eJ': eJ,
        'R_norm': R_norm,
        'f_int_norm': jnp.linalg.norm(f_int),
        'f_ext_norm': jnp.linalg.norm(f_ext),
        'area_ref': area_ref,
    }

    return loss, metrics


# -------------------------
# Preprocessing + fast path
# -------------------------

def preprocess_native_static(
    elems_by_type: Dict[str, np.ndarray],
    surface_faces: np.ndarray,
) -> Dict[str, Any]:
    """Precompute static arrays for fast native residual computation.

    Args:
        elems_by_type: dict of numpy arrays (hex8/penta6 connectivities)
        surface_faces: (F, 4) numpy array of quad4 faces

    Returns:
        static dict with JAX arrays for connectivities, face owners, and tag tables
    """
    # Ensure numpy arrays
    elems_np = {k: np.asarray(v, dtype=int) for k, v in elems_by_type.items()}
    faces_np = np.asarray(surface_faces, dtype=int)

    # Owner mapping for faces (quad4 only)
    if 'hex8' in elems_np and elems_np['hex8'].size > 0 and faces_np.size > 0:
        owner_np, tag_np = _precompute_face_owner_arrays(elems_np, faces_np)
        valid = owner_np >= 0
        owner_np = owner_np[valid]
        tag_np = tag_np[valid]
        faces_np = faces_np[valid]
    else:
        owner_np = np.zeros((0,), dtype=int)
        tag_np = np.zeros((0,), dtype=int)
        faces_np = np.zeros((0, 4), dtype=int)

    # Tag tables
    N4_by_tag, dN4_by_tag, colA_by_tag, colB_by_tag, sgn_by_tag = _build_tag_tables()

    static = {
        'elems_by_type': {k: jnp.array(v) for k, v in elems_np.items()},
        'faces': jnp.array(faces_np),
        'owner': jnp.array(owner_np),
        'tag_id': jnp.array(tag_np),
        'N4_by_tag': N4_by_tag,
        'dN4_by_tag': dN4_by_tag,
        'colA_by_tag': colA_by_tag,
        'colB_by_tag': colB_by_tag,
        'sgn_by_tag': sgn_by_tag,
    }
    return static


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


def residual_loss_native_fast_with_ep(
    static: Dict[str, Any],
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    ep: jnp.ndarray,
    p_ext: float,
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = True,
) -> Tuple[float, Dict[str, jnp.ndarray]]:
    """Fast residual loss variant that takes element pressures directly."""
    ep_arr = jnp.asarray(ep, dtype=jnp.float64)
    return _residual_loss_native_fast_core(
        static,
        X_ref,
        U,
        ep_arr,
        p_ext,
        params,
        fixed_mask,
        normalize,
    )

def residual_loss_native_fast_with_pi(
    static: Dict[str, Any],
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    pi: jnp.ndarray,
    p_ext: float,
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = True,
) -> Tuple[float, Dict[str, jnp.ndarray]]:
    """Fast native residual loss using precomputed static arrays (no Python loops)."""
    eJ = _compute_element_dilatations(static, X_ref, U)

    # Convert pi -> per-element pressure
    k_bulk = jnp.asarray(params.get('k_bulk', 0.0))
    ep = pi + k_bulk * jnp.log(eJ) / eJ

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


def make_native_residual_fn(
    elems_by_type_np: Dict[str, np.ndarray],
    surface_faces_np: np.ndarray,
    params: Dict[str, Any],
    p_ext: float,
    normalize: bool = True,
):
    """Factory: returns a JIT-compiled function to compute native residual loss.

    Usage:
        fn = make_native_residual_fn(elems_by_type, faces, params, p_ext)
        loss, metrics = fn(X_ref, U, L_k, fixed_mask)

    Notes:
        - Preprocesses static arrays (owners, tag tables) once
        - JIT-compiles the fast native path capturing static data by closure
        - First call includes compilation time; subsequent calls are fast
    """
    static = preprocess_native_static(elems_by_type_np, surface_faces_np)
    params_local = dict(params)
    p_local = float(p_ext)
    norm_local = bool(normalize)

    def _call(X_ref: jnp.ndarray, U: jnp.ndarray, L_k: jnp.ndarray, fixed_mask: jnp.ndarray):
        return residual_loss_native_fast(static, X_ref, U, L_k, p_local, params_local, fixed_mask, norm_local)

    return jax.jit(_call)


def make_native_residual_fn_from_mesh(
    feb_mesh_path: str,
    surface_name: str,
    params: Dict[str, Any],
    p_ext: float,
    normalize: bool = True,
):
    """High-level factory: parse FEB mesh + surfaces, return a ready-to-use JIT loss fn.

    Returns a callable(U, L_k) -> (loss, metrics) that captures X_ref and fixed_mask.

    Example:
        fn = make_native_residual_fn_from_mesh('data/.../mesh.feb', 'PressureLoad1', params, p)
        loss, metrics = fn(U_pred, Lk_pred)

    Notes:
        - The first call incurs compilation (warmup). Subsequent calls reuse compiled code.
        - Surfaces currently support quad4 faces for pressure.
    """
    # Local imports to avoid import-time cycles
    from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
    from feb_util import read_fixed_mask_from_feb

    node_ids, X_ref_np, elems_by_type_np, _ = parse_feb_mesh(feb_mesh_path)
    fixed_mask_np = read_fixed_mask_from_feb(feb_mesh_path, node_ids=node_ids)
    surfaces = parse_surfaces_from_mesh(feb_mesh_path, node_ids=node_ids)
    face_list = [arr for et, arr in surfaces.get(surface_name, []) if et == 'quad4']
    faces_np = np.array(face_list, dtype=int) if face_list else np.zeros((0, 4), dtype=int)

    # Build jitted base function that expects (X_ref, U, L_k, fixed_mask)
    base_fn = make_native_residual_fn(elems_by_type_np, faces_np, params, p_ext, normalize)

    # Capture static X_ref and fixed_mask; convert to JAX arrays once
    X_ref_j = jnp.array(X_ref_np)
    fixed_j = jnp.array(fixed_mask_np) if fixed_mask_np is not None else jnp.zeros((X_ref_np.shape[0],), dtype=bool)

    def _wrapped(U: jnp.ndarray, L_k: jnp.ndarray):
        return base_fn(X_ref_j, U, L_k, fixed_j)

    return _wrapped


@jax.jit
def residual_loss_native_jax(
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    L_k: jnp.ndarray,
    elems_by_type: Dict[str, jnp.ndarray],
    surface_faces: jnp.ndarray,
    p_ext: float,
    params: Dict[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = True
) -> Tuple[float, Dict[str, jnp.ndarray]]:
    """Pure JAX implementation of residual loss computation.
    
    This function computes the physics-based residual loss entirely in JAX,
    without requiring pure_callback or NumPy conversions.
    
    Args:
        X_ref: (N, 3) reference coordinates
        U: (N, 3) displacements
        L_k: (E,) Lagrange multipliers
        elems_by_type: element connectivity by type
        surface_faces: (F, 4) surface face connectivity
        p_ext: external pressure
        params: material parameters
        fixed_mask: (N, 3) boundary condition mask
        normalize: whether to normalize the residual
        
    Returns:
        loss: scalar residual loss
        metrics: dict with diagnostics
    """
    # Compute internal forces
    f_int = compute_internal_forces_jax(X_ref, U, elems_by_type, L_k, params)
    
    # Compute external forces
    f_ext = compute_external_forces_jax(X_ref, U, surface_faces, p_ext)
    
    # Compute residual: R = f_int - f_ext
    R = f_int - f_ext
    
    # Apply boundary conditions: zero residual at fixed DOFs (exactly like NumPy)
    # Use masking (jnp.where) rather than boolean indexed updates to keep indices concrete.
    if fixed_mask.ndim == 1:
        # fixed_mask is per-node; broadcast to per-DOF mask (N,3)
        mask_dof = jnp.broadcast_to(fixed_mask[:, None], R.shape)
        R_free = jnp.where(mask_dof, 0.0, R)
    else:
        # fixed_mask is per-DOF; apply directly
        R_free = jnp.where(fixed_mask, 0.0, R)
    
    # Compute residual norm
    R_norm = jnp.linalg.norm(R_free)
    
    # Compute reference area for normalization
    def face_area(face_nodes):
        X_face = X_ref[face_nodes]
        # Assume quad4 faces for now (can extend for mixed types)
        diag1 = X_face[2] - X_face[0]
        diag2 = X_face[3] - X_face[1]
        return jnp.linalg.norm(jnp.cross(diag1, diag2)) / 2.0
    
    areas = jax.vmap(face_area)(surface_faces)
    area_ref = jnp.sum(areas)
    
    # Use jnp.where for JAX-compatible conditional
    normalization = p_ext**2 * area_ref
    normalized_loss = jnp.sqrt(R_norm**2 / jnp.maximum(normalization, 1e-12))
    loss = jnp.where(normalize, normalized_loss, R_norm)
    
    # Compute diagnostics
    f_int_norm = jnp.linalg.norm(f_int)
    f_ext_norm = jnp.linalg.norm(f_ext)
    
    # Compute element jacobians for eJ metric
    eJ_list = []
    for elem_type, elem_conn in elems_by_type.items():
        jac_dets = compute_element_jacobians_jax(X_ref, U, elem_conn, elem_type)
        eJ_list.append(jac_dets)
    eJ = jnp.concatenate(eJ_list)
    
    metrics = {
        'eJ': eJ,
        'R_norm': R_norm,
        'f_int_norm': f_int_norm,
        'f_ext_norm': f_ext_norm,
        'area_ref': area_ref
    }
    
    return loss, metrics


if __name__ == "__main__":
    # Test with simple data
    print("🧪 Testing pure JAX physics computation...")
    
    # Mock data
    X_ref = jnp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=jnp.float32)
    U = jnp.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]], dtype=jnp.float32)
    L_k = jnp.array([1.0], dtype=jnp.float32)
    
    elems_by_type = {
        'hex8': jnp.array([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=jnp.int32)  # Mock hex8 element
    }
    surface_faces = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    fixed_mask = jnp.zeros((4, 3), dtype=jnp.float32)
    params = {'c_10': 1.0, 'k_bulk': 1000.0}
    
    loss, metrics = residual_loss_native_jax(
        X_ref, U, L_k, elems_by_type, surface_faces, 
        p_ext=0.1, params=params, fixed_mask=fixed_mask
    )
    
    print(f"✅ Pure JAX computation successful!")
    print(f"   Loss: {loss:.6f}")
    print(f"   eJ range: {jnp.min(metrics['eJ']):.3f} - {jnp.max(metrics['eJ']):.3f}")
    print(f"   R_norm: {metrics['R_norm']:.6f}")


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
