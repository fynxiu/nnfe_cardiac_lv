"""
Finite element residual and loss computation with Lagrange multipliers (L_k).

This module extends loss_res.py to use the three-field formulation where:
- Element pressure: e_p = L_k * h'(eJ) + U'(eJ)
- h'(J) = 1/J for the ln J model
- U'(J) = K * ln(J) / J for volumetric penalty term
- eJ = element-mean dilatation
"""

import numpy as np

from loss_res import hex8_shape_funcs, penta6_shape_funcs
from loss_res import residual_loss as residual_loss_original


def compute_element_mean_dilatation_hex8(Xe, xe):
    """
    Compute element-mean dilatation eJ for a hex8 element.

    eJ = (Σ J * |det(dX/dξ)| * w_q) / (Σ |det(dX/dξ)| * w_q)

    where J = det(F) is the Jacobian of deformation gradient.

    Args:
        Xe: (8,3) reference coordinates
        xe: (8,3) current coordinates

    Returns:
        eJ: scalar element-mean dilatation (volume ratio)
    """
    # 2x2x2 Gauss quadrature points and weights
    xi_1d = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    w_1d = np.array([1.0, 1.0])

    sum_J_dV = 0.0  # Σ J * |det(dX/dξ)| * weight
    sum_dV = 0.0  # Σ |det(dX/dξ)| * weight

    for a in range(2):
        for b in range(2):
            for c in range(2):
                xi, eta, zeta = xi_1d[a], xi_1d[b], xi_1d[c]
                weight = w_1d[a] * w_1d[b] * w_1d[c]

                # Shape functions and derivatives
                N, dN = hex8_shape_funcs(xi, eta, zeta)

                # Jacobian of mapping from natural to reference coords
                dX_dxi = dN.T @ Xe  # (3,3) = dX/dξ
                det_dX_dxi = abs(np.linalg.det(dX_dxi))

                # Jacobian of mapping from natural to current coords
                dx_dxi = dN.T @ xe  # (3,3) = dx/dξ

                # Deformation gradient F = dx/dX
                F = dx_dxi @ np.linalg.inv(dX_dxi)
                J = np.linalg.det(F)  # Jacobian of deformation

                # Accumulate weighted integrals
                dV = det_dX_dxi * weight  # Reference volume element
                sum_J_dV += J * dV
                sum_dV += dV

    return sum_J_dV / sum_dV if sum_dV > 0 else 1.0


def compute_element_mean_dilatation_penta6(Xe, xe):
    """
    Compute element-mean dilatation eJ for a penta6 (wedge) element.

    eJ = (Σ J * |det(dX/dξ)| * w_q) / (Σ |det(dX/dξ)| * w_q)

    Args:
        Xe: (6,3) reference coordinates
        xe: (6,3) current coordinates

    Returns:
        eJ: scalar element-mean dilatation
    """
    # Quadrature points for triangular base
    r_pts = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
    s_pts = np.array([1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0])
    # Quadrature points in thickness direction
    t_pts = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    w_tri = 1.0 / 3.0  # Weight for triangle quadrature
    w_t = 1.0  # Weight for thickness quadrature

    sum_J_dV = 0.0
    sum_dV = 0.0

    for i in range(3):  # Triangle points
        for j in range(2):  # Thickness points
            r, s, t = r_pts[i], s_pts[i], t_pts[j]
            weight = w_tri * w_t

            N, dN = penta6_shape_funcs(r, s, t)

            # Jacobian of mapping from natural to reference coords
            dX_dxi = dN.T @ Xe
            det_dX_dxi = abs(np.linalg.det(dX_dxi))

            # Jacobian of mapping from natural to current coords
            dx_dxi = dN.T @ xe

            # Deformation gradient
            F = dx_dxi @ np.linalg.inv(dX_dxi)
            J = np.linalg.det(F)

            # Accumulate weighted integrals
            dV = det_dX_dxi * weight
            sum_J_dV += J * dV
            sum_dV += dV

    return sum_J_dV / sum_dV if sum_dV > 0 else 1.0


def compute_element_mean_dilatations(X_ref, U, elems_by_type):
    """
    Compute element-mean dilatations for all elements.

    Args:
        X_ref: (N, 3) reference coordinates
        U: (N, 3) displacement field
        elems_by_type: dict with element connectivity

    Returns:
        eJ_all: array of element-mean dilatations (hex8 first, then penta6)
    """
    x = X_ref + U
    eJ_list = []

    # Process hex8 elements
    hex8_elems = elems_by_type.get("hex8", [])
    for elem in hex8_elems:
        elem = np.asarray(elem, dtype=int)
        Xe = X_ref[elem]
        xe = x[elem]
        eJ = compute_element_mean_dilatation_hex8(Xe, xe)
        eJ_list.append(eJ)

    # Process penta6 elements
    penta6_elems = elems_by_type.get("penta6", [])
    for elem in penta6_elems:
        elem = np.asarray(elem, dtype=int)
        Xe = X_ref[elem]
        xe = x[elem]
        eJ = compute_element_mean_dilatation_penta6(Xe, xe)
        eJ_list.append(eJ)

    return np.array(eJ_list) if eJ_list else np.array([])


def compute_pressure_from_Lk(L_k, eJ, k_vol=0.0, vol_model="logJ"):
    """
    Compute element pressure from Lagrange multiplier using three-field formulation.

    e_p = L_k * h'(eJ) + U'(eJ)

    For ln J model:
    - h'(J) = 1/J
    - U'(J) = K * ln(J) / J (volumetric penalty)

    Args:
        L_k: scalar or array of Lagrange multipliers
        eJ: scalar or array of element-mean dilatations
        k_vol: bulk modulus K
        vol_model: volumetric model type ("logJ" or "none")

    Returns:
        e_p: element pressure(s)
    """
    eJ = np.asarray(eJ)
    L_k = np.asarray(L_k)

    # Check for invalid dilatations
    if np.any(eJ <= 0):
        raise ValueError(f"Invalid dilatation eJ (must be positive): min={np.min(eJ)}")

    # h'(eJ) = 1/eJ for ln J model
    h_prime = 1.0 / eJ

    # Augmented Lagrangian term
    AL_term = L_k * h_prime

    # Penalty term U'(eJ)
    if vol_model == "logJ" and k_vol > 0:
        U_prime = k_vol * np.log(eJ) / eJ
    else:
        U_prime = 0.0

    return AL_term + U_prime


def convert_Lk_to_pressure(L_k, X_ref, U, elems_by_type, k_vol=0.0, vol_model="logJ"):
    """
    Convert Lagrange multipliers to element pressures.

    Args:
        L_k: array or dict of Lagrange multipliers
        X_ref: reference coordinates
        U: displacement field
        elems_by_type: element connectivity
        k_vol: bulk modulus
        vol_model: volumetric model

    Returns:
        p_elem: element pressures in same format as L_k
    """
    # Compute element-mean dilatations
    eJ_all = compute_element_mean_dilatations(X_ref, U, elems_by_type)

    if isinstance(L_k, dict):
        # Split eJ for hex8 and penta6
        n_hex8 = len(elems_by_type.get("hex8", []))
        n_penta6 = len(elems_by_type.get("penta6", []))

        p_elem = {}
        if "hex8" in L_k and n_hex8 > 0:
            eJ_hex8 = eJ_all[:n_hex8]
            p_elem["hex8"] = compute_pressure_from_Lk(L_k["hex8"], eJ_hex8, k_vol, vol_model)

        if "penta6" in L_k and n_penta6 > 0:
            eJ_penta6 = eJ_all[n_hex8 : n_hex8 + n_penta6]
            p_elem["penta6"] = compute_pressure_from_Lk(L_k["penta6"], eJ_penta6, k_vol, vol_model)

        return p_elem
    else:
        # Array format
        L_k = np.asarray(L_k).ravel()
        if len(L_k) != len(eJ_all):
            raise ValueError(f"L_k length {len(L_k)} != number of elements {len(eJ_all)}")

        return compute_pressure_from_Lk(L_k, eJ_all, k_vol, vol_model)


def residual_loss_with_Lk(
    X_ref,
    U,
    elems_by_type,
    surfaces,
    params,
    name="PressureLoad1",
    p_ext=0.0,
    fixed_mask=None,
    normalize=True,
    verbose=True,
    L_k=None,  # Lagrange multipliers instead of p_elem
    profile=False,
    use_np_batch=False,
    mat_axis_by_type=None,
    k_vol=0.0,
    vol_model="logJ",
):
    """
    Compute residual loss using Lagrange multipliers (L_k) in the three-field formulation.

    This function converts L_k to element pressures using:
    e_p = L_k * h'(eJ) + U'(eJ)

    Then calls the original residual_loss function.

    Args:
        L_k: Lagrange multipliers (array or dict) - replaces p_elem
        k_vol: bulk modulus for penalty term
        vol_model: volumetric model ("logJ" or "none")
        Other args: same as original residual_loss

    Returns:
        loss: normalized residual loss
        metrics: dict with additional metrics including eJ values
    """
    # Convert L_k to element pressures if provided
    if L_k is not None:
        p_elem = convert_Lk_to_pressure(L_k, X_ref, U, elems_by_type, k_vol, vol_model)

        if verbose:
            # Report conversion details
            L_k_flat = (
                np.asarray(L_k).ravel()
                if not isinstance(L_k, dict)
                else np.concatenate(list(L_k.values()))
            )
            p_elem_flat = (
                np.asarray(p_elem).ravel()
                if not isinstance(p_elem, dict)
                else np.concatenate(list(p_elem.values()))
            )
            print(f"[L_k -> e_p] L_k range: [{np.min(L_k_flat):.3e}, {np.max(L_k_flat):.3e}]")
            print(f"[L_k -> e_p] e_p range: [{np.min(p_elem_flat):.3e}, {np.max(p_elem_flat):.3e}]")
    else:
        p_elem = None

    # Call original residual_loss with computed pressures
    loss, metrics = residual_loss_original(
        X_ref=X_ref,
        U=U,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        name=name,
        p_ext=p_ext,
        fixed_mask=fixed_mask,
        normalize=normalize,
        verbose=verbose,
        p_elem=p_elem,
        profile=profile,
        use_np_batch=use_np_batch,
        mat_axis_by_type=mat_axis_by_type,
        k_vol=k_vol,
        vol_model=vol_model,
    )

    # Add element-mean dilatations to metrics
    eJ_all = compute_element_mean_dilatations(X_ref, U, elems_by_type)
    if len(eJ_all) > 0:
        metrics["eJ_min"] = np.min(eJ_all)
        metrics["eJ_max"] = np.max(eJ_all)
        metrics["eJ_mean"] = np.mean(eJ_all)
        metrics["eJ_all"] = eJ_all

    return loss, metrics


def residual_loss_with_Lk_jax_compat(
    X_ref,
    U,
    elems_by_type,
    surfaces,  # Now in numerical format: {surface_name: {faces: array, type_id: int, type: str}}
    params,
    name="PressureLoad1",
    p_ext=0.0,
    fixed_mask=None,
    normalize=True,
    verbose=True,
    L_k=None,
    profile=False,
    use_np_batch=False,
    mat_axis_by_type=None,
    k_vol=0.0,
    vol_model="logJ",
):
    """
    JAX-compatible version of residual_loss_with_Lk.
    
    This function accepts surfaces in numerical format instead of mixed string/array format.
    
    Args:
        surfaces: Dict in format {surface_name: {'faces': array, 'type_id': int, 'type': str}}
                 instead of {surface_name: [('quad4', array), ...]}
        Other args: same as original residual_loss_with_Lk
        
    Returns:
        loss: normalized residual loss
        metrics: dict with additional metrics including eJ values
    """
    
    # Convert numerical surfaces back to original format for physics computation
    surfaces_original_format = {}
    
    for surf_name, surf_data in surfaces.items():
        if 'faces' not in surf_data:
            continue
            
        faces_array = surf_data['faces']  # (n_faces, nodes_per_face)
        elem_type = surf_data.get('type', 'quad4')  # Default to quad4
        
        # Convert back to list of tuples format expected by physics functions
        face_list = []
        for i in range(faces_array.shape[0]):
            face_nodes = faces_array[i]  # nodes for this face
            face_list.append((elem_type, face_nodes))
            
        surfaces_original_format[surf_name] = face_list
        
        if verbose:
            print(f"[JAX-compat] Converted surface {surf_name}: {faces_array.shape} -> {len(face_list)} {elem_type} faces")
    
    # Call original function with converted surfaces
    return residual_loss_with_Lk(
        X_ref=X_ref,
        U=U,
        L_k=L_k,
        elems_by_type=elems_by_type,
        surfaces=surfaces_original_format,
        params=params,
        name=name,
        p_ext=p_ext,
        fixed_mask=fixed_mask,
        normalize=normalize,
        verbose=verbose,
        profile=profile,
        use_np_batch=use_np_batch,
        mat_axis_by_type=mat_axis_by_type,
        k_vol=k_vol,
        vol_model=vol_model,
    )
