"""
Finite element residual and loss computation for nonlinear elasticity.

This module provides functions for assembling internal and external forces
in the Total Lagrangian (TL) formulation, and computing normalized residual loss.

Key functions:
- residual_loss(): Main entry point for residual and loss computation
- assemble_internal_*_batch_np_fast(): Vectorized internal force assembly
- assemble_faces_pressure_*_batch_np_fast(): Vectorized external force assembly

Dependencies:
- utils: Colors and Profiler classes
- numpy: All numerical computations
"""

import numpy as np

from utils import Colors, Profiler

# ============================================================
# Report ↔ Code equation mapping index
# ============================================================
# Residual equation:     R = f_int - f_ext                    → residual_loss()
# Internal stress:       P = J (s_dev + p I) F^{-T}          → assemble_internal_*_batch_np_fast()
# External traction:     t0 = -p_ext J F^{-T} n0             → assemble_faces_pressure_*_batch_np_fast()
# Normalized loss:       L = sqrt(||R||^2 / (p_ext^2 * A0))  → _compute_residual_and_loss()
# ============================================================


# ============================================================
# Shape functions and basic geometry helpers
# ============================================================


def penta6_shape_funcs(r, s, t):
    """
    Linear penta6 (penta6) shape functions at local coords (r, s, t):
    - domain: r >= 0, s >= 0, r + s <= 1, t in [-1, 1]
    Returns:
        N  : (6,) shape function values
        dN : (6,3) derivatives w.r.t (r, s, t)
    """
    a = 0.5 * (1.0 - t)
    b = 0.5 * (1.0 + t)
    N = np.array(
        [
            a * (1.0 - r - s),  # 0
            a * r,  # 1
            a * s,  # 2
            b * (1.0 - r - s),  # 3
            b * r,  # 4
            b * s,  # 5
        ],
        dtype=float,
    )
    # dN/dr, dN/ds, dN/dt
    dN = np.array(
        [
            [-a, -a, -0.5 * (1.0 - r - s)],  # 0
            [a, 0.0, -0.5 * r],  # 1
            [0.0, a, -0.5 * s],  # 2
            [-b, -b, 0.5 * (1.0 - r - s)],  # 3
            [b, 0.0, 0.5 * r],  # 4
            [0.0, b, 0.5 * s],  # 5
        ],
        dtype=float,
    )
    return N, dN  # (6,), (6,3) w.r.t (r,s,t)


def hex8_shape_funcs(xi, eta, zeta):
    """
    Linear hexahedral (hex8) shape functions at (xi, eta, zeta) in [-1,1]^3.
    Returns:
        N  : (8,)
        dN : (8,3) derivatives w.r.t (xi, eta, zeta)
    """
    N = 0.125 * np.array(
        [
            (1 - xi) * (1 - eta) * (1 - zeta),
            (1 + xi) * (1 - eta) * (1 - zeta),
            (1 + xi) * (1 + eta) * (1 - zeta),
            (1 - xi) * (1 + eta) * (1 - zeta),
            (1 - xi) * (1 - eta) * (1 + zeta),
            (1 + xi) * (1 - eta) * (1 + zeta),
            (1 + xi) * (1 + eta) * (1 + zeta),
            (1 - xi) * (1 + eta) * (1 + zeta),
        ],
        float,
    )
    dN = 0.125 * np.array(
        [
            [-(1 - eta) * (1 - zeta), -(1 - xi) * (1 - zeta), -(1 - xi) * (1 - eta)],
            [+(1 - eta) * (1 - zeta), -(1 + xi) * (1 - zeta), -(1 + xi) * (1 - eta)],
            [+(1 + eta) * (1 - zeta), +(1 + xi) * (1 - zeta), -(1 + xi) * (1 + eta)],
            [-(1 + eta) * (1 - zeta), +(1 - xi) * (1 - zeta), -(1 - xi) * (1 + eta)],
            [-(1 - eta) * (1 + zeta), -(1 - xi) * (1 + zeta), +(1 - xi) * (1 - eta)],
            [+(1 - eta) * (1 + zeta), -(1 + xi) * (1 + zeta), +(1 + xi) * (1 - eta)],
            [+(1 + eta) * (1 + zeta), +(1 + xi) * (1 + zeta), +(1 + xi) * (1 + eta)],
            [-(1 + eta) * (1 + zeta), +(1 - xi) * (1 + zeta), +(1 - xi) * (1 + eta)],
        ],
        float,
    )
    return N, dN  # (8,), (8,3)


# ============================================================
# Face owners and parametrization rules
# ============================================================


def build_penta6_face_owner_map(penta6_list):
    """
    Build owner map for penta6 faces.
    Local node convention (common penta6):
      bottom tri: [0,1,2],  top tri: [3,4,5]
      side quads: [0,1,4,3] (s=0), [1,2,5,4] (r+s=1), [2,0,3,5] (r=0)
    Returns:
        dict[frozenset(nodes)] -> (element_id, tag)
        tags: "t-" (t=-1), "t+" (t=+1), "s0", "rs1", "r0"
    """
    fmap = {}
    for e, conn in enumerate(np.asarray(penta6_list, int)):
        tri0 = frozenset(int(conn[i]) for i in (0, 1, 2))
        tri1 = frozenset(int(conn[i]) for i in (3, 4, 5))
        q_s0 = frozenset(int(conn[i]) for i in (0, 1, 4, 3))
        q_rs = frozenset(int(conn[i]) for i in (1, 2, 5, 4))
        q_r0 = frozenset(int(conn[i]) for i in (2, 0, 3, 5))
        fmap[tri0] = (e, "t-")  # t = -1
        fmap[tri1] = (e, "t+")  # t = +1
        fmap[q_s0] = (e, "s0")  # s = 0
        fmap[q_rs] = (e, "rs1")  # r + s = 1
        fmap[q_r0] = (e, "r0")  # r = 0
    return fmap


def build_hex_face_owner_map(hex8_list):
    """
    Build owner map for hex8 faces with tags aligned to axis-aligned faces.
    Returns:
        dict[frozenset(nodes)] -> (element_id, tag)
        tags: "z-", "z+", "y-", "y+", "x-", "x+"
    """
    faces = {
        "z-": [0, 1, 2, 3],
        "z+": [4, 5, 6, 7],
        "y-": [0, 1, 5, 4],
        "y+": [3, 2, 6, 7],
        "x-": [0, 4, 7, 3],
        "x+": [1, 2, 6, 5],
    }
    fmap = {}
    for e, conn in enumerate(hex8_list):
        con = np.asarray(conn, int)
        for tag, loc in faces.items():
            key = frozenset(int(con[i]) for i in loc)
            fmap[key] = (e, tag)
    return fmap


def _face_param_rule(tag):
    """
    For a tagged hex8 face, return a tuple describing parametrization:
    (fixed_axis, fixed_sign, (colA, colB))
    """
    if tag == "z+":
        return ("z", +1.0, (0, 1))
    if tag == "z-":
        return ("z", -1.0, (0, 1))
    if tag == "y+":
        return ("y", +1.0, (0, 2))
    if tag == "y-":
        return ("y", -1.0, (0, 2))
    if tag == "x+":
        return ("x", +1.0, (1, 2))
    if tag == "x-":
        return ("x", -1.0, (1, 2))
    raise ValueError(tag)


# ============================================================
# Quadrature rules
# ============================================================

# Precomputed Gauss data for hex8 (2x2x2)
_HEX8_GL = (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0))
_HEX8_XI = np.array(
    [(i, j, k) for i in _HEX8_GL for j in _HEX8_GL for k in _HEX8_GL], dtype=float
)  # (8,3)
_HEX8_W = np.ones((8,), dtype=float)  # weights for 2x2x2 rule
_HEX8_dN = np.empty((8, 8, 3), dtype=float)
for g, (xi, eta, zeta) in enumerate(_HEX8_XI):
    N, dN = hex8_shape_funcs(xi, eta, zeta)
    _HEX8_dN[g] = dN

# Precomputed Gauss data for penta6 (3x2 points)
_WED6_TRI_RS = np.array(
    [(1.0 / 6.0, 1.0 / 6.0), (2.0 / 3.0, 1.0 / 6.0), (1.0 / 6.0, 2.0 / 3.0)], dtype=float
)
_WED6_TRI_W = np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0], dtype=float)
_WED6_T = np.array([-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0)], dtype=float)
_WED6_T_W = np.array([1.0, 1.0], dtype=float)
_WED6_XI = np.array([(r, s, t) for (r, s) in _WED6_TRI_RS for t in _WED6_T], dtype=float)
_WED6_W = np.array([wr * wt for wr in _WED6_TRI_W for wt in _WED6_T_W], dtype=float)
_WED6_dN = np.empty((6, 6, 3), dtype=float)
for g, (r, s, t) in enumerate(_WED6_XI):
    N, dN = penta6_shape_funcs(r, s, t)
    _WED6_dN[g] = dN


# ============================================================
# Low-level helpers
# ============================================================


def _gradN_ref(dN, dX):
    """Return Grad_N = dN * (∂X/∂ξ)^(-1) (derivatives w.r.t reference X)."""
    return dN @ np.linalg.inv(dX)


def _pressure_from_J(J, k_vol, vol_model):
    """Hydrostatic Cauchy pressure p(J) from volumetric penalty model.
    k_vol must be in the same unit as pressure (e.g., N/mm^2). The formulas
    are consistent with TL form P = J*(s_dev + p*I)*F^{-T} used here:
      - "lnJ":   p = k_vol * ln(J) / J      (FEBio uncoupled default U = 0.5*K*(lnJ)^2)
      - "Jm1":   p = k_vol * (J - 1) / J   (Cauchy-consistent variant)
      - "none":  p = 0
    """
    if vol_model == "lnJ":
        return float(k_vol) * (np.log(J) / J)
    if vol_model == "Jm1":
        return float(k_vol) * ((J - 1.0) / J)
    return 0.0  # "none"


def _split_p_elem(p_elem, hex8_list, penta6_list):
    """
    Split per-element pressure array/dict into (p_hex8, p_penta6).
    Rules:
      - If dict: look for keys 'hex8' and 'penta6'/'penta6'.
      - If ndarray-like: assume concatenation [hex-part, penta6-part].
    Returns:
      (p_hex8, p_penta6), each can be None.
    """
    nhex = int(hex8_list.shape[0]) if hex8_list is not None else 0
    nwed = int(penta6_list.shape[0]) if penta6_list is not None else 0
    p_hex8 = None
    p_penta6 = None

    if p_elem is None:
        return None, None

    if isinstance(p_elem, dict):
        p_hex8 = p_elem.get("hex8", None)
        p_penta6 = p_elem.get("penta6", p_elem.get("penta6", None))
        if (p_hex8 is not None) and (len(p_hex8) != nhex):
            raise ValueError(f"p_elem['hex8'] length {len(p_hex8)} != hex8 count {nhex}")
        if (p_penta6 is not None) and (len(p_penta6) != nwed):
            raise ValueError(
                f"p_elem['penta6'/'penta6'] length {len(p_penta6)} != penta6 count {nwed}"
            )
        return p_hex8, p_penta6

    p_elem = np.asarray(p_elem, dtype=float).ravel()
    if len(p_elem) != (nhex + nwed):
        raise ValueError(
            f"p_elem length {len(p_elem)} != total elems {nhex + nwed} (hex={nhex}, penta6={nwed})"
        )
    if nhex > 0:
        p_hex8 = p_elem[:nhex]
    if nwed > 0:
        p_penta6 = p_elem[nhex : nhex + nwed]
    return p_hex8, p_penta6


# ============================================================
# Material: orthotropic deviatoric Cauchy stress (FEBio-like)
# ============================================================


def _prep_mu_lam(params):
    """
    Prepare shear moduli mu[i] and lambda-like coupling matrix (from compliance).
    The input follows FEBio's orthotropic parameterization:
      E1,E2,E3, G12,G23,G31, v12,v23,v31
    Returns:
      mu : (3,)
      lam: (3,3) symmetric
    """
    E1, E2, E3 = params["E1"], params["E2"], params["E3"]
    G12, G23, G31 = params["G12"], params["G23"], params["G31"]
    v12, v23, v31 = params["v12"], params["v23"], params["v31"]

    mu0 = G12 + G31 - G23
    mu1 = G12 - G31 + G23
    mu2 = -G12 + G31 + G23
    mu = np.array([mu0, mu1, mu2], float)

    lam = np.array(
        [
            [1.0 / E1, -v12 / E1, -v31 / E3],
            [-v12 / E1, 1.0 / E2, -v23 / E2],
            [-v31 / E3, -v23 / E2, 1.0 / E3],
        ],
        float,
    )
    cinv = np.linalg.inv(lam)  # invert compliance to get stiffness-like
    lam = cinv.copy()
    lam[0, 0] -= 2 * mu[0]
    lam[1, 1] -= 2 * mu[1]
    lam[2, 2] -= 2 * mu[2]
    lam = 0.5 * (lam + lam.T)  # enforce symmetry
    return mu, lam


def dev_stress_febio(F, params, Rloc=None):
    """
    Compute orthotropic deviatoric Cauchy stress (FEBio-inspired).
    Uses isochoric split Fd = F / J^(1/3), then constructs
    s_dev proportional to exp(Q) * [...] and finally removes the hydrostatic part.
    Args:
        F     : (3,3) deformation gradient
        params: dict with orthotropic parameters incl. 'c_fung'
        Rloc  : (3,3) local material axes; columns are a1,a2,a3 (optional)
    Returns:
        s_dev : (3,3) deviatoric Cauchy stress
    """
    c_fung = float(params["c_fung"])
    mu, lam = _prep_mu_lam(params)

    J = np.linalg.det(F)
    if not np.isfinite(J) or J <= 0:
        raise RuntimeError(f"bad J={J}")
    Jm13 = J ** (-1.0 / 3.0)
    Fd = F * Jm13

    b = Fd @ Fd.T
    c = Fd.T @ Fd
    c2 = c @ c
    eye3 = np.eye(3)

    Qax = np.eye(3) if Rloc is None else Rloc

    K = np.zeros(3)
    L = np.zeros(3)
    A = [None] * 3
    bmi = b - eye3
    for i in range(3):
        a0 = Qax[:, i]
        K[i] = a0 @ (c @ a0)
        L[i] = a0 @ (c2 @ a0)
        ai = (Fd @ a0) / np.sqrt(max(K[i], 1e-30))
        A[i] = np.outer(ai, ai)

    Qv = 0.0
    for i in range(3):
        Qv += 2.0 * mu[i] * (L[i] - 2.0 * K[i] + 1.0)
        for j in range(3):
            Qv += lam[i, j] * (K[i] - 1.0) * (K[j] - 1.0)
    eQ = np.exp(Qv / (4.0 * c_fung))

    s = np.zeros((3, 3), float)
    for i in range(3):
        s += (A[i] @ bmi + bmi @ A[i].T) * (mu[i] * K[i])  # 2 * mu_i * K_i * sym(A_i * bmi)
        for j in range(3):
            s += 0.5 * lam[i, j] * ((K[i] - 1.0) * K[j] * A[j] + (K[j] - 1.0) * K[i] * A[i])
    s *= eQ / (2.0 * J)

    tr = np.trace(s)
    return s - (tr / 3.0) * np.eye(3)


# ============================================================
# Batched deviatoric stress (NumPy; vectorized over leading dims)
# ============================================================


def dev_stress_febio_batch_np(F, params, R=None):
    """Vectorized orthotropic deviatoric Cauchy stress (FEBio-inspired), NumPy version.
    Args:
        F : (...,3,3) ndarray, deformation gradients
        params : dict (E1,E2,E3,G12,G23,G31,v12,v23,v31,c_fung)
        R : (...,3,3) ndarray of local axes (optional), columns are a1,a2,a3
    Returns:
        s_dev : (...,3,3) ndarray, deviatoric Cauchy stress
    """
    F = np.asarray(F, dtype=float)
    leading = F.shape[:-2]
    I3 = np.eye(3, dtype=float)

    E1, E2, E3 = params["E1"], params["E2"], params["E3"]
    G12, G23, G31 = params["G12"], params["G23"], params["G31"]
    v12, v23, v31 = params["v12"], params["v23"], params["v31"]
    c_fung = float(params.get("c_fung", 1.0))

    mu = np.array([G12 + G31 - G23, G12 - G31 + G23, -G12 + G31 + G23], dtype=float)
    S = np.array(
        [
            [1.0 / E1, -v12 / E1, -v31 / E3],
            [-v12 / E1, 1.0 / E2, -v23 / E2],
            [-v31 / E3, -v23 / E2, 1.0 / E3],
        ],
        dtype=float,
    )
    C = np.linalg.inv(S)
    C[0, 0] -= 2.0 * mu[0]
    C[1, 1] -= 2.0 * mu[1]
    C[2, 2] -= 2.0 * mu[2]
    C = 0.5 * (C + C.T)

    J = np.linalg.det(F)
    Js = np.clip(J, 1e-30, None)
    Fd = F * (Js ** (-1.0 / 3.0))[..., None, None]
    b = Fd @ np.swapaxes(Fd, -1, -2)
    c = np.swapaxes(Fd, -1, -2) @ Fd
    c2 = c @ c

    if R is None:
        Qax = np.broadcast_to(I3, leading + (3, 3))
    else:
        Qax = np.asarray(R, dtype=float)
        if Qax.shape != leading + (3, 3):
            Qax = np.broadcast_to(Qax, leading + (3, 3))

    a0 = [Qax[..., :, i] for i in range(3)]

    def quad(v, M):
        return np.einsum("...i,...ij,...j->...", v, M, v)

    K = np.stack([quad(a0[i], c) for i in range(3)], axis=-1)
    L = np.stack([quad(a0[i], c2) for i in range(3)], axis=-1)

    eps = 1e-30
    ai = [
        np.einsum("...ij,...j->...i", Fd, a0[i]) / np.sqrt(np.maximum(K[..., i], eps))[..., None]
        for i in range(3)
    ]
    A = np.stack(
        [np.einsum("...i,...j->...ij", ai[i], ai[i]) for i in range(3)], axis=-3
    )  # (...,3,3,3)

    term1 = 2.0 * np.sum(mu * (L - 2.0 * K + 1.0), axis=-1)
    Km1 = K - 1.0
    term2 = np.einsum("ij,...i,...j->...", C, Km1, Km1)
    Qv = term1 + term2
    eQ = np.exp(Qv / (4.0 * c_fung))[..., None, None]

    bmi = b - I3
    s = np.zeros(leading + (3, 3), dtype=float)
    for i in range(3):
        s += (A[..., i, :, :] @ bmi + bmi @ A[..., i, :, :]) * (mu[i] * K[..., i])[..., None, None]
        for j in range(3):
            s += (
                0.5
                * C[i, j]
                * (
                    ((K[..., i] - 1.0) * K[..., j])[..., None, None] * A[..., j, :, :]
                    + ((K[..., j] - 1.0) * K[..., i])[..., None, None] * A[..., i, :, :]
                )
            )

    s = s * (eQ / (2.0 * Js[..., None, None]))
    tr = np.trace(s, axis1=-2, axis2=-1)[..., None, None]
    return s - (tr / 3.0) * I3


# ============================================================
# Vectorized internal force assembly for hex8 (NumPy batch)
# ============================================================


def assemble_internal_hex8_batch_np_fast(
    X,
    x,
    hex8_list,
    params,
    *,
    p_hex8=None,
    k_vol=1.0,
    vol_model="lnJ",
    R_hex8=None,
):
    """Vectorized internal force assembly for hex8 using NumPy batched linalg and batched stress.
    Returns (E,8,3).
    """
    if hex8_list.size == 0:
        return np.zeros((0, 8, 3), dtype=float)

    Xe = X[hex8_list]  # (E,8,3)
    xe = x[hex8_list]  # (E,8,3)

    # Build ∂X/∂ξ and ∂x/∂ξ at Gauss points (Jacobian in ref/current).
    dX = np.einsum("eni, gnj -> egij", Xe, _HEX8_dN)  # (E,G,3,3)
    dx = np.einsum("eni, gnj -> egij", xe, _HEX8_dN)  # (E,G,3,3)

    # F = (∂x/∂ξ) (∂X/∂ξ)^{-1}.
    dX_T = np.swapaxes(dX, -1, -2)
    dx_T = np.swapaxes(dx, -1, -2)
    F_T = np.linalg.solve(dX_T, dx_T)
    F = np.swapaxes(F_T, -1, -2)

    # J = det(F).
    J = np.linalg.det(F)
    valid = np.isfinite(J) & (J > 0.0)

    # F^{-T} via solve; used in P and traction.
    I3 = np.eye(3, dtype=float)[None, None, :, :]
    Finv = np.linalg.solve(F, np.broadcast_to(I3, F.shape))
    FinvT = np.swapaxes(Finv, -1, -2)

    # ∇_0 N = dN (∂X/∂ξ)^{-1}.
    B = np.swapaxes(_HEX8_dN, -1, -2)  # (G,3,8)
    B = np.broadcast_to(B[None, ...], dX_T.shape[:-2] + B.shape[-2:])  # (E,G,3,8)
    GradN_T = np.linalg.solve(dX_T, B)
    GradN = np.swapaxes(GradN_T, -1, -2)  # (E,G,8,3)

    # Hydrostatic p: per-element (p_hex8) or from volumetric model p(J).
    if p_hex8 is None:
        Js = np.clip(J, 1e-30, None)
        if vol_model == "lnJ":
            p_h = k_vol * (np.log(Js) / Js)
        elif vol_model == "Jm1":
            p_h = k_vol * ((Js - 1.0) / Js)
        else:
            p_h = np.zeros_like(Js)
    else:
        p_h = np.asarray(p_hex8, dtype=float)[:, None] * np.ones_like(J)

    # Local axes broadcast
    R_b = None
    if R_hex8 is not None and isinstance(R_hex8, np.ndarray) and R_hex8.ndim == 3:
        R_b = R_hex8[:, None, :, :]  # (E,1,3,3) → broadcast to (E,G,3,3)

    # Deviatoric Cauchy s_dev(F) (material).
    s_dev = dev_stress_febio_batch_np(F, params, R=R_b)  # (E,G,3,3)
    s_dev = np.where(valid[..., None, None], s_dev, 0.0)

    # P = J (s_dev + p I) F^{-T} (Report Eq.).
    P = (J[..., None, None]) * (s_dev + p_h[..., None, None] * I3)
    P = np.einsum("egij, egjk -> egik", P, FinvT)

    # Reference measure dV0 = |det(∂X/∂ξ)| * w_g.
    dV0 = np.abs(np.linalg.det(dX)) * _HEX8_W[None, :]
    dV0 = np.where(valid, dV0, 0.0)

    # Node contribution P:∇_0 N (Gauss).
    fint_e_g = np.einsum("egnl, egjl -> egnj", GradN, P)  # (E,G,8,3)
    # Element internal force f_int^e = Σ_g (…) dV0.
    fint_e = np.einsum("egnj, eg -> enj", fint_e_g, dV0)  # (E,8,3)
    return fint_e


# ============================================================
# Vectorized internal force assembly for penta6 (NumPy batch)
# ============================================================


def assemble_internal_penta6_batch_np_fast(
    X,
    x,
    penta6_list,
    params,
    *,
    p_penta6=None,
    k_vol=1.0,
    vol_model="lnJ",
    R_penta6=None,
):
    """Vectorized internal force assembly for penta6.

    Uses NumPy batched linalg and batched stress computations.
    """
    if penta6_list.size == 0:
        return np.zeros((0, 6, 3), dtype=float)

    Xe = X[penta6_list]  # (E,6,3)
    xe = x[penta6_list]  # (E,6,3)

    # Build ∂X/∂ξ and ∂x/∂ξ at Gauss points (Jacobian in ref/current).
    dX = np.einsum("eni, gnj -> egij", Xe, _WED6_dN)
    dx = np.einsum("eni, gnj -> egij", xe, _WED6_dN)

    # F = (∂x/∂ξ) (∂X/∂ξ)^{-1}.
    dX_T = np.swapaxes(dX, -1, -2)
    dx_T = np.swapaxes(dx, -1, -2)
    F_T = np.linalg.solve(dX_T, dx_T)
    F = np.swapaxes(F_T, -1, -2)

    # J = det(F).
    J = np.linalg.det(F)
    valid = np.isfinite(J) & (J > 0.0)

    # F^{-T} via solve; used in P and traction.
    I3 = np.eye(3, dtype=float)[None, None, :, :]
    Finv = np.linalg.solve(F, np.broadcast_to(I3, F.shape))
    FinvT = np.swapaxes(Finv, -1, -2)

    # ∇_0 N = dN (∂X/∂ξ)^{-1}.
    B = np.swapaxes(_WED6_dN, -1, -2)  # (G,3,6)
    B = np.broadcast_to(B[None, ...], dX_T.shape[:-2] + B.shape[-2:])  # (E,G,3,6)
    GradN_T = np.linalg.solve(dX_T, B)
    GradN = np.swapaxes(GradN_T, -1, -2)  # (E,G,6,3)

    # Hydrostatic p: per-element (p_penta6) or from volumetric model p(J).
    if p_penta6 is None:
        Js = np.clip(J, 1e-30, None)
        if vol_model == "lnJ":
            p_h = k_vol * (np.log(Js) / Js)
        elif vol_model == "Jm1":
            p_h = k_vol * ((Js - 1.0) / Js)
        else:
            p_h = np.zeros_like(Js)
    else:
        p_h = np.asarray(p_penta6, float)[:, None] * np.ones_like(J)

    R_b = None
    if R_penta6 is not None and isinstance(R_penta6, np.ndarray) and R_penta6.ndim == 3:
        R_b = R_penta6[:, None, :, :]

    # Deviatoric Cauchy s_dev(F) (material).
    s_dev = dev_stress_febio_batch_np(F, params, R=R_b)
    s_dev = np.where(valid[..., None, None], s_dev, 0.0)

    # P = J (s_dev + p I) F^{-T} (Report Eq.).
    P = (J[..., None, None]) * (s_dev + p_h[..., None, None] * I3)
    P = np.einsum("egij, egjk -> egik", P, FinvT)

    # Reference measure dV0 = |det(∂X/∂ξ)| * w_g.
    dV0 = np.abs(np.linalg.det(dX)) * _WED6_W[None, :]
    dV0 = np.where(valid, dV0, 0.0)
    # Node contribution P:∇_0 N (Gauss).
    fint_e_g = np.einsum("egnl, egjl -> egnj", GradN, P)
    # Element internal force f_int^e = Σ_g (…) dV0.
    fint_e = np.einsum("egnj, eg -> enj", fint_e_g, dV0)
    return fint_e


# ============================================================
# Vectorized external pressure on hex8 quad faces (NumPy batch)
# ============================================================


def _hex_face_gauss_data(tag):
    """Return (N4, dN4, cols, sgn) for a given hex face tag.
    N4 : (4,8) shape values at 2x2 Gauss on the face
    dN4: (4,8,3) gradients w.r.t. (xi,eta,zeta) on the face
    cols: (colA, colB) axis indices used to build reference normal via cross(dX[:,A], dX[:,B])
    sgn : +1 or -1 orientation for parameter normal
    """
    gp = (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0))
    N4 = np.empty((4, 8), float)
    dN4 = np.empty((4, 8, 3), float)
    fixed_axis, sgn, cols = _face_param_rule(tag)
    g = 0
    for s in gp:
        for t in gp:
            if fixed_axis == "z":
                xi, eta, zeta = s, t, 1.0 * sgn
            elif fixed_axis == "y":
                xi, eta, zeta = s, 1.0 * sgn, t
            else:  # x
                xi, eta, zeta = 1.0 * sgn, s, t
            N, dN = hex8_shape_funcs(xi, eta, zeta)
            N4[g] = N
            dN4[g] = dN
            g += 1
    return N4, dN4, cols, sgn


def _assemble_single_hex_face_pressure(Xe, xe, tag, p_ext, quad_nodes, hex8_conn):
    """
    Assemble external pressure force for a single hex8 face (JAX-compatible).

    Args:
        Xe: (8,3) reference coordinates of hex8 element nodes
        xe: (8,3) current coordinates of hex8 element nodes
        tag: face tag (e.g., "z+", "x-", etc.)
        p_ext: external pressure magnitude
        quad_nodes: (4,) global face node indices (for orientation checking)
        hex8_conn: (8,) global node indices of the hex8 element

    Returns:
        fa_e: (8,3) external force contributions to element nodes
        area_face: scalar reference area of the face

    Eq. (external pressure): t0 = -p_ext J F^{-T} n0 (TL form)
    """
    N4, dN4, cols, sgn = _hex_face_gauss_data(tag)

    fa_e = np.zeros((8, 3), dtype=float)
    area_face = 0.0

    # Get face node coordinates for orientation checking
    # Find local indices of quad_nodes in the hex8 element
    quad_local_idx = []
    for global_node in quad_nodes:
        local_idx = np.where(hex8_conn == global_node)[0]
        if len(local_idx) > 0:
            quad_local_idx.append(local_idx[0])
        else:
            # This shouldn't happen if face ownership is correct
            quad_local_idx.append(0)  # fallback
    quad_local_idx = np.array(quad_local_idx, dtype=int)
    Xq = xe[quad_local_idx]  # (4,3) - current coordinates of face nodes

    # Gauss point integration (2x2 points on face)
    for g in range(4):
        N = N4[g]  # (8,) shape functions at Gauss point
        dN = dN4[g]  # (8,3) gradients w.r.t (xi,eta,zeta)

        # Jacobians at this Gauss point
        dX = Xe.T @ dN  # (3,3) ∂X/∂ξ
        dx = xe.T @ dN  # (3,3) ∂x/∂ξ

        # Deformation gradient F = (∂x/∂ξ)(∂X/∂ξ)^{-1}
        try:
            dX_inv = np.linalg.inv(dX)
        except np.linalg.LinAlgError:
            continue
        F = dx @ dX_inv
        J = np.linalg.det(F)
        if not np.isfinite(J) or J <= 0:
            continue

        # Reference normal from cross product (before orientation correction)
        a, b = cols
        N0p = sgn * np.cross(dX[:, a], dX[:, b])

        # Orientation correction using face polygon normal (key missing step!)
        Npoly = np.cross(Xq[1] - Xq[0], Xq[3] - Xq[0]) + np.cross(Xq[2] - Xq[1], Xq[0] - Xq[1])
        if np.dot(N0p, Npoly) < 0.0:
            N0p = -N0p

        dA0 = np.linalg.norm(N0p)
        if dA0 <= 1e-16:
            continue
        n0 = N0p / dA0

        # External traction: t0 = -p_ext * J * F^{-T} * n0
        FinvT = np.linalg.inv(F).T
        t0 = -float(p_ext) * J * (FinvT @ n0)

        # Node contributions: f_a += N_a * t0 * dA0
        fa_e += np.outer(N, t0) * dA0
        area_face += dA0

    return fa_e, area_face


def _assemble_single_hex8_internal(
    Xe, xe, params, p_elem=None, k_vol=0.0, vol_model="none", Rloc=None
):
    """
    Assemble internal force for a single hex8 element (JAX-compatible).

    Args:
        Xe: (8,3) reference coordinates of hex8 element nodes
        xe: (8,3) current coordinates of hex8 element nodes
        params: material parameter dict
        p_elem: optional scalar hydrostatic pressure for this element
        k_vol: volumetric penalty parameter
        vol_model: volumetric model ("lnJ", "Jm1", "none")
        Rloc: (3,3) local material axes (optional)

    Returns:
        fint_e: (8,3) internal force contributions to element nodes

    Eq. (internal): P = J (s_dev + p I) F^{-T}
    """
    if Rloc is None:
        Rloc = np.eye(3)

    fint_e = np.zeros((8, 3), dtype=float)
    gp = (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0))
    w8 = (1.0, 1.0)

    # 2x2x2 Gauss integration
    for a in range(2):
        for b in range(2):
            for cidx in range(2):
                xi, eta, zeta = gp[a], gp[b], gp[cidx]
                N, dN = hex8_shape_funcs(xi, eta, zeta)  # (8,), (8,3)
                dX = Xe.T @ dN
                dx = xe.T @ dN
                try:
                    dX_inv = np.linalg.inv(dX)
                except np.linalg.LinAlgError:
                    continue
                F = dx @ dX_inv
                J = np.linalg.det(F)
                if not np.isfinite(J) or J <= 0:
                    continue

                # Deviatoric Cauchy stress and hydrostatic pressure
                s_dev = dev_stress_febio(F, params, Rloc=Rloc)
                if p_elem is not None:
                    p_h = float(p_elem)
                else:
                    p_h = _pressure_from_J(J, k_vol, vol_model)

                FinvT = np.linalg.inv(F).T
                P = J * (s_dev + p_h * np.eye(3)) @ FinvT

                # Reference volume weight
                dV0 = abs(np.linalg.det(dX)) * w8[a] * w8[b] * w8[cidx]

                # Grad N (w.r.t X)
                GradN = _gradN_ref(dN, dX)  # (8,3)
                fint_e += (GradN @ P.T) * dV0

    return fint_e


def _assemble_single_penta6_internal(
    Xe, xe, params, p_elem=None, k_vol=0.0, vol_model="none", Rloc=None
):
    """
    Assemble internal force for a single penta6 element (JAX-compatible).

    Args:
        Xe: (6,3) reference coordinates of penta6 element nodes
        xe: (6,3) current coordinates of penta6 element nodes
        params: material parameter dict
        p_elem: optional scalar hydrostatic pressure for this element
        k_vol: volumetric penalty parameter
        vol_model: volumetric model ("lnJ", "Jm1", "none")
        Rloc: (3,3) local material axes (optional)

    Returns:
        fint_e: (6,3) internal force contributions to element nodes

    Eq. (internal): P = J (s_dev + p I) F^{-T}
    """
    if Rloc is None:
        Rloc = np.eye(3)

    fint_e = np.zeros((6, 3), dtype=float)

    # 3x2 Gauss integration (triangle x line)
    for i, (r_tri, s_tri) in enumerate(_WED6_TRI_RS):
        w_tri = _WED6_TRI_W[i]
        for j, t_lin in enumerate(_WED6_T):
            w_lin = _WED6_T_W[j]
            N, dN = penta6_shape_funcs(r_tri, s_tri, t_lin)
            dX = Xe.T @ dN
            dx = xe.T @ dN
            try:
                dX_inv = np.linalg.inv(dX)
            except np.linalg.LinAlgError:
                continue
            F = dx @ dX_inv
            J = np.linalg.det(F)
            if not np.isfinite(J) or J <= 0:
                continue

            s_dev = dev_stress_febio(F, params, Rloc=Rloc)
            if p_elem is not None:
                p_h = float(p_elem)
            else:
                p_h = _pressure_from_J(J, k_vol, vol_model)

            FinvT = np.linalg.inv(F).T
            P = J * (s_dev + p_h * np.eye(3)) @ FinvT

            dV0 = abs(np.linalg.det(dX)) * (w_tri * w_lin)
            GradN = _gradN_ref(dN, dX)
            fint_e += (GradN @ P.T) * dV0

    return fint_e


def assemble_faces_pressure_hex_quads_batch_np_fast(
    X,
    x,
    hex8_list,
    quad_entries,
    face2owneR_hex8,
    p_ext,
):
    """Batch external pressure assembly for hex8 quad faces (TL traction)."""
    if quad_entries is None or len(quad_entries) == 0:
        return (np.zeros((0, 8), int), np.zeros((0, 8, 3), float), 0.0, set())

    faces = np.asarray(quad_entries, dtype=int).reshape(-1, 4)

    owners = []
    processed = []
    for fnodes in faces:
        key = frozenset(int(i) for i in fnodes.tolist())
        owner = face2owneR_hex8.get(key, None)
        if owner is not None:
            owners.append(owner)
            processed.append(key)
        else:
            owners.append(None)
            processed.append(None)
    processed_keys = set(k for k in processed if k is not None)
    n_missing = sum(1 for o in owners if o is None)
    if n_missing > 0:
        raise RuntimeError(f"{n_missing} quad4 faces are not owned by any hex8 element.")

    tag_to_idx = {}
    for idx, own in enumerate(owners):
        if own is None:
            continue
        _, tag = own
        tag_to_idx.setdefault(tag, []).append(idx)

    con_all_list, fa_all_list = [], []
    area_sum = 0.0

    for tag, idxs in tag_to_idx.items():
        idxs = np.asarray(idxs, dtype=int)
        e_ids = np.array([owners[i][0] for i in idxs], dtype=int)
        con8 = np.asarray(hex8_list[e_ids], dtype=int)  # (Ftag,8)
        Xe = X[con8]  # (Ftag,8,3)
        xe = x[con8]  # (Ftag,8,3)
        Xq = X[faces[idxs]]  # (Ftag,4,3)

        N4, dN4, cols, sgn = _hex_face_gauss_data(tag)

        # Face ∂X/∂ξ, ∂x/∂ξ using face Gauss points.
        dX = np.einsum("fni, gnj -> fgij", Xe, dN4)
        dx = np.einsum("fni, gnj -> fgij", xe, dN4)

        # F and F^{-T} evaluated at face Gauss.
        dX_T = np.swapaxes(dX, -1, -2)
        dx_T = np.swapaxes(dx, -1, -2)
        F_T = np.linalg.solve(dX_T, dx_T)
        F = np.swapaxes(F_T, -1, -2)

        J = np.linalg.det(F)
        valid = np.isfinite(J) & (J > 0.0)

        I3 = np.eye(3, dtype=float)[None, None, :, :]
        Finv = np.linalg.solve(F, np.broadcast_to(I3, F.shape))
        FinvT = np.swapaxes(Finv, -1, -2)

        # Reference normal n0 and area weight dA0 from cross(∂X/∂ξ).
        a, b = cols
        N0p = sgn * np.cross(dX[..., :, a], dX[..., :, b])
        Npoly = np.cross(Xq[:, 1] - Xq[:, 0], Xq[:, 3] - Xq[:, 0]) + np.cross(
            Xq[:, 2] - Xq[:, 1], Xq[:, 0] - Xq[:, 1]
        )
        flip = (np.einsum("fgj,fj->fg", N0p, Npoly) < 0.0)[..., None]
        N0p = np.where(flip, -N0p, N0p)
        dA0 = np.linalg.norm(N0p, axis=-1)
        ok = (dA0 > 1e-16) & valid
        n0 = np.where(ok[..., None], N0p / np.maximum(dA0, 1e-30)[..., None], 0.0)

        # t0 = - p_ext * J * F^{-T} * n0 (Report Eq.).
        t0 = -float(p_ext) * np.einsum("fgij,fgj->fgi", FinvT, n0) * J[..., None]
        t0 = np.where(ok[..., None], t0, 0.0)

        # Assemble face traction via N4 and integrate over dA0.
        fa_g = np.einsum("gn, fgi -> fgni", N4, t0)
        fa_e = np.einsum("fgni, fg -> fni", fa_g, dA0)
        fa_e = np.where(np.isfinite(fa_e), fa_e, 0.0)

        con_all_list.append(con8)
        fa_all_list.append(fa_e)
        area_sum += float(np.sum(dA0))

    if con_all_list:
        con_all = np.concatenate(con_all_list, axis=0)
        fa_all = np.concatenate(fa_all_list, axis=0)
    else:
        con_all = np.zeros((0, 8), dtype=int)
        fa_all = np.zeros((0, 8, 3), dtype=float)

    return con_all, fa_all, area_sum, processed_keys


# ============================================================
# Residual assembly (TL form): R = f_int - f_ext
# ============================================================


def _preprocess_residual_inputs(X_ref, U, elems_by_type, p_elem, mat_axis_by_type, verbose=True):
    """
    Preprocess inputs for residual computation.

    Returns:
        X, x, hex8_list, penta6_list, p_hex8, p_penta6, R_hex8, R_penta6
    """
    # X is undeformed, U is displacement, x is deformed
    X = np.asarray(X_ref, float)
    Uxyz = np.asarray(U, float).reshape(-1, 3)
    x = X + Uxyz

    # ---- elements
    hex8_list = np.asarray(elems_by_type.get("hex8", []), int)
    penta6_list = np.asarray(elems_by_type.get("penta6", []), int)
    if hex8_list.size == 0 and penta6_list.size == 0:
        raise RuntimeError("no elements: neither hex8 nor penta6 found")

    p_hex8, p_penta6 = _split_p_elem(p_elem, hex8_list, penta6_list)
    if verbose:
        if p_hex8 is not None:
            print(f"[residual] p_hex8: {np.asarray(p_hex8).shape}")
        if p_penta6 is not None:
            print(f"[residual] p_penta6: {np.asarray(p_penta6).shape}")

    # ---- material axes (optional)
    R_hex8 = None
    R_penta6 = None
    if isinstance(mat_axis_by_type, dict):
        if "hex8" in mat_axis_by_type:
            R_hex8 = mat_axis_by_type["hex8"]
        elif "penta6" in mat_axis_by_type:
            R_penta6 = mat_axis_by_type["penta6"]

    return X, x, hex8_list, penta6_list, p_hex8, p_penta6, R_hex8, R_penta6


def _assemble_internal_forces(
    X,
    x,
    hex8_list,
    penta6_list,
    params,
    p_hex8,
    p_penta6,
    R_hex8,
    R_penta6,
    k_vol,
    vol_model,
    use_np_batch,
    prof,
    Rvec,
    verbose=True,
):
    """
    Assemble internal forces for all elements.
    Two implementations available:
    - Batch mode (use_np_batch=True): Vectorized NumPy processing for performance
    - Element mode (use_np_batch=False): JAX-compatible element-by-element processing

    Eq. (internal): f_int[a] += ∫_Ω P : ∇_0 N_a dV0, with P = J (s_dev + p I) F^{-T}.

    Args:
        Rvec: residual vector to accumulate internal forces into

    Returns:
        f_int (N, 3): internal force vector
    """
    Nn = X.shape[0]
    f_int = np.zeros((Nn, 3), dtype=float)

    # ---------------- Internal force: hex8 (2x2x2 Gauss) ----------------
    if hex8_list.size > 0:
        if use_np_batch:
            with prof.section("int_hex_total"):
                fint_hex = assemble_internal_hex8_batch_np_fast(
                    X,
                    x,
                    hex8_list,
                    params,
                    p_hex8=p_hex8,
                    k_vol=k_vol,
                    vol_model=vol_model,
                    R_hex8=R_hex8,
                )
                np.add.at(
                    Rvec, hex8_list.ravel(), fint_hex.reshape(-1, 3)
                )  # Original logic: add to Rvec
                np.add.at(f_int, hex8_list.ravel(), fint_hex.reshape(-1, 3))
        else:
            for e_id, conn in enumerate(hex8_list):
                con = np.asarray(conn, int)
                Xe = X[con]  # (8,3)
                xe = x[con]  # (8,3)
                Rloc = (
                    R_hex8[e_id] if (isinstance(R_hex8, np.ndarray) and R_hex8.ndim == 3) else None
                )
                p_elem = p_hex8[e_id] if p_hex8 is not None else None

                # Single element internal force assembly (JAX-compatible)
                fint_e = _assemble_single_hex8_internal(
                    Xe, xe, params, p_elem=p_elem, k_vol=k_vol, vol_model=vol_model, Rloc=Rloc
                )

                np.add.at(Rvec, con, fint_e)  # Original logic: add to Rvec
                np.add.at(f_int, con, fint_e)

    # ---------------- Internal force: penta6 (3x2 Gauss) ----------------
    if penta6_list.size > 0:
        if verbose:
            print(f"[residual] penta6 count = {penta6_list.shape[0]}")
        if use_np_batch:
            with prof.section("int_penta6_total"):
                fint_wed = assemble_internal_penta6_batch_np_fast(
                    X,
                    x,
                    penta6_list,
                    params,
                    p_penta6=p_penta6,
                    k_vol=k_vol,
                    vol_model=vol_model,
                    R_penta6=R_penta6,
                )
                np.add.at(
                    Rvec, penta6_list.ravel(), fint_wed.reshape(-1, 3)
                )  # Original logic: add to Rvec
                np.add.at(f_int, penta6_list.ravel(), fint_wed.reshape(-1, 3))
        else:
            for e_id, conn in enumerate(penta6_list):
                con = np.asarray(conn, int)
                Xe = X[con]  # (6,3)
                xe = x[con]  # (6,3)
                Rloc = (
                    R_penta6[e_id]
                    if (isinstance(R_penta6, np.ndarray) and R_penta6.ndim == 3)
                    else None
                )
                p_elem = p_penta6[e_id] if p_penta6 is not None else None

                # Single element internal force assembly (JAX-compatible)
                fint_e = _assemble_single_penta6_internal(
                    Xe, xe, params, p_elem=p_elem, k_vol=k_vol, vol_model=vol_model, Rloc=Rloc
                )

                np.add.at(Rvec, con, fint_e)  # Original logic: add to Rvec
                np.add.at(f_int, con, fint_e)

    return f_int


def _assemble_external_forces(
    X, x, hex8_list, surfaces, name, p_ext, use_np_batch, prof, Rvec, verbose=True
):
    """
    Assemble external forces from pressure boundaries.

    Eq. (external pressure): f_ext[a] += ∫_Γ N_a t0 dA0, with t0 = -p_ext J F^{-T} n0 (TL).

    Args:
        Rvec: residual vector to subtract external forces from

    Returns:
        f_ext (N, 3): external force vector
        area_surf_ref: reference area of loaded surfaces
    """
    Nn = X.shape[0]
    f_ext = np.zeros((Nn, 3), dtype=float)

    # ---------------- External force: pressure faces ----------------
    entries = surfaces.get(name, [])
    if isinstance(entries, np.ndarray):
        entries = entries.tolist()
    # Hard check: only hex8-owned quad4 faces are supported for external pressure
    others = [(et, conn) for et, conn in entries if et != "quad4"]
    if len(others) > 0:
        raise RuntimeError(
            f"Only hex8 quad4 faces are supported for pressure, but got {len(others)} non-quad4 entries."
        )

    face2owneR_hex8 = build_hex_face_owner_map(hex8_list) if hex8_list.size > 0 else {}
    area_surf_ref = 0.0

    if verbose:
        et4 = sum(1 for et, _ in entries if et == "quad4")
        et3 = sum(1 for et, _ in entries if et == "tri3")
        unk = sum(1 for et, _ in entries if et not in ("quad4", "tri3"))
        print(f"[residual] faces: quad4={et4}, tri3={et3}, unknown={unk}")

    # External force assembly for hex8 quad4 faces
    # Two implementations available:
    # - Batch mode (use_np_batch=True): Vectorized NumPy processing for performance
    # - Element mode (use_np_batch=False): JAX-compatible element-by-element processing
    with prof.section("ext_faces_total"):
        processed_keys = set()
        if len(entries) > 0 and hex8_list.size > 0:
            quad_list = [conn for et, conn in entries if et == "quad4"]
            if len(quad_list) > 0:
                if use_np_batch:
                    # Vectorized batch processing (NumPy optimized)
                    con_all, fa_all, area_sum, processed_keys = (
                        assemble_faces_pressure_hex_quads_batch_np_fast(
                            X,
                            x,
                            hex8_list,
                            np.asarray(quad_list, dtype=int),
                            face2owneR_hex8,
                            p_ext,
                        )
                    )
                    if con_all.shape[0] > 0:
                        np.add.at(Rvec, con_all.ravel(), -fa_all.reshape(-1, 3))
                        np.add.at(f_ext, con_all.ravel(), -fa_all.reshape(-1, 3))
                        area_surf_ref += float(area_sum)
                else:
                    # Non-batch processing: JAX-compatible element-by-element assembly
                    area_sum = 0.0
                    for quad_nodes in quad_list:
                        quad_nodes = np.asarray(quad_nodes, dtype=int)
                        key = frozenset(int(i) for i in quad_nodes.tolist())
                        processed_keys.add(key)

                        owner = face2owneR_hex8.get(key, None)
                        if owner is None:
                            continue

                        e_id, tag = owner
                        con8 = np.asarray(hex8_list[e_id], dtype=int)
                        Xe = X[con8]  # (8,3)
                        xe = x[con8]  # (8,3)

                        # Single face external force assembly (JAX-compatible)
                        fa_e, area_face = _assemble_single_hex_face_pressure(
                            Xe, xe, tag, p_ext, quad_nodes, con8
                        )

                        # Accumulate forces
                        np.add.at(Rvec, con8, -fa_e)
                        np.add.at(f_ext, con8, -fa_e)
                        area_sum += area_face

                    area_surf_ref += area_sum

    # Remaining faces are ignored since we only support hex8 quad4 faces in this setup
    if verbose:
        others = [(et, conn) for et, conn in entries if et != "quad4"]
        if len(others) > 0:
            print(f"[residual] warning: {len(others)} non-quad4 faces ignored")

    return f_ext, area_surf_ref


def _compute_residual_and_loss(
    Rvec, f_int, f_ext, fixed_mask, p_ext, area_surf_ref, normalize=True, verbose=True
):
    """
    Compute final residual and normalized loss.

    Args:
        Rvec: pre-accumulated residual vector (already contains f_int - f_ext)

    Returns:
        Rvec, loss, metrics_dict
    """
    # Dirichlet BC: zero residual at fixed dofs.
    if fixed_mask is not None:
        Rvec[fixed_mask, :] = 0.0
        f_ext_free = f_ext.copy()
        f_ext_free[fixed_mask, :] = 0.0
        f_int_free = f_int.copy()
        f_int_free[fixed_mask, :] = 0.0
    else:
        f_ext_free = f_ext
        f_int_free = f_int
    if verbose:
        print(
            f"{Colors.BLUE}[residual] ||f_int_free||={float(np.sum(f_int_free))}"
            f", ||f_ext_free||={float(np.sum(f_ext_free))}{Colors.END}"
        )

    # Compute normalized loss
    if normalize:


        R_norm = np.linalg.norm(Rvec)
        f_ext_norm_free = np.linalg.norm(f_ext_free)

        # Normalized loss: ||R_free|| / ||F_ext_free||
        # This ensures both are in the same subspace with consistent scaling
        loss = R_norm / np.maximum(f_ext_norm_free, 1e-10)
    else:
        R_norm = np.linalg.norm(Rvec)
        loss = R_norm

    # For backwards compatibility, keep R_norm2
    R_norm2 = float(np.sum(Rvec * Rvec))

    metrics = dict(
        area_surf_ref=float(area_surf_ref),
        R_norm2=R_norm2,
        loss=float(loss),
        p_ext=float(p_ext),
        fint_norm2=float(np.sum(f_int_free * f_int_free)),
        fext_norm2=float(np.sum(f_ext_free * f_ext_free)),
    )

    return Rvec, loss, metrics


def residual_loss(
    X_ref,
    U,
    elems_by_type,
    surfaces,
    params,
    *,
    mat_axis_by_type=None,
    name="PressureLoad1",
    p_ext=10.0,
    k_vol=0,
    vol_model="none",
    fixed_mask=None,
    normalize=True,
    verbose=True,
    p_elem=None,
    profile=False,
    use_np_batch=False,
    return_vectors: bool = False,
):
    """
    Assemble the displacement equation residual in TL form:
        R = f_int - f_ext  (reference domain integration)
    Internal:  P = J * (s_dev + p I) * F^{-T}
    External (pressure face): t0 = -p_ext * J * F^{-T} n0
    Supports hex8 + penta6.

    Report mapping: R = f_int - f_ext (TL). Internal: P = J (s_dev + p I) F^{-T}.
    External: t0 = -p_ext J F^{-T} n0. Loss: L = sqrt(||R||^2 / (p_ext^2 * A0)).

    Args:
        X_ref            : (N,3) reference coordinates
        U                : (N,3) displacements
        elems_by_type    : dict with keys 'hex8' and/or 'penta6'/'penta6'
        surfaces         : dict[name] -> list of (etype, conn) where etype in {'quad4','tri3'}
        params           : material parameter dict for dev_stress_febio
        mat_axis_by_type : optional dict of local axes per element type
        name             : surface name for the pressure load
        p_ext            : scalar pressure magnitude
        k_vol            : volumetric penalty
        vol_model        : 'lnJ' | 'Jm1' | 'none'
        fixed_mask       : optional mask of fixed nodes (N,)
        normalize        : normalize residual by (p_ext^2 * area_ref)
        verbose          : print summary information
        p_elem           : optional per-element hydrostatic pressures (array or dict)
        profile       : enable lightweight internal timing
        use_np_batch  : use vectorized NumPy assembly for hex8 and penta6 (opt-in)

    Returns:
        loss, metrics dict
    """
    prof = Profiler(profile)

    # Step 1: Preprocess inputs
    X, x, hex8_list, penta6_list, p_hex8, p_penta6, R_hex8, R_penta6 = _preprocess_residual_inputs(
        X_ref, U, elems_by_type, p_elem, mat_axis_by_type, verbose
    )

    # Initialize residual vector (will be accumulated during assembly)
    Nn = X.shape[0]
    Rvec = np.zeros((Nn, 3), dtype=float)

    # Step 2: Assemble internal forces (accumulates into Rvec)
    f_int = _assemble_internal_forces(
        X,
        x,
        hex8_list,
        penta6_list,
        params,
        p_hex8,
        p_penta6,
        R_hex8,
        R_penta6,
        k_vol,
        vol_model,
        use_np_batch,
        prof,
        Rvec,
        verbose,
    )

    # Step 3: Assemble external forces (subtracts from Rvec)
    f_ext, area_surf_ref = _assemble_external_forces(
        X, x, hex8_list, surfaces, name, p_ext, use_np_batch, prof, Rvec, verbose
    )

    # Step 4: Compute final residual and loss
    Rvec, loss, metrics = _compute_residual_and_loss(
        Rvec, f_int, f_ext, fixed_mask, p_ext, area_surf_ref, normalize, verbose
    )

    # Add additional metrics
    entries = surfaces.get(name, [])
    metrics.update(
        dict(
            faces_checked=len(entries),
            k_vol=float(k_vol),
            vol_model=str(vol_model),
        )
    )

    if verbose:
        print(f"[residual] area(ref) ≈ {area_surf_ref:.6g}")
        print(
            f"[residual] ||R||^2 = {metrics['R_norm2']:.6g}  (p={p_ext}, model={vol_model}, k_vol={k_vol})"
        )

    # Attach profiling metrics when requested
    if profile:
        timings = prof.result()
        metrics["timings"] = timings
        if verbose:
            for k in ("int_hex_total", "int_penta6_total", "ext_faces_total"):
                if k in timings:
                    print(f"[profile] {k} = {timings[k]:.4f}s")

    if return_vectors:
        return loss, metrics, f_int, f_ext, Rvec
    return loss, metrics
