#!/usr/bin/env python3
"""
Demo: Toggle JAX external forces in the residual loss bridge and compare results.

Runs two modes of losses_jax_native.residual_loss_native_bridge:
- use_jax_external=False (pure NumPy assembly)  → exact reference
- use_jax_external=True  (JAX external, NumPy internal) → hybrid path

Prints losses, area, and simple diffs to help validate external parity.
"""

import numpy as np
import jax
import jax.numpy as jnp

from feb_util import ReferenceData, read_fixed_mask_from_feb
from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
from losses_jax_native import residual_loss_native_bridge


def main():
    jax.config.update("jax_enable_x64", True)

    # Load data (same as test_jax_numpy_final_comparison)
    DATA_ROOT = "data/1x16x10"
    FEB_MESH_PATH = "data/1x16x10/p2_1x16x10.feb"
    p_ext = 0.01

    ref = ReferenceData.load_from_pressure(p_ext, DATA_ROOT)
    node_ids, X_feb, elems_by_type, elem_ids_by_type = parse_feb_mesh(FEB_MESH_PATH)
    fixed_mask = read_fixed_mask_from_feb(FEB_MESH_PATH, node_ids=node_ids)
    surfaces = parse_surfaces_from_mesh(FEB_MESH_PATH, node_ids=node_ids)

    # Extract quad4 faces only
    faces_list = [arr for et, arr in surfaces.get("PressureLoad1", []) if et == "quad4"]
    faces = np.array(faces_list, dtype=int) if faces_list else np.zeros((0, 4), dtype=int)

    # Material
    params = dict(E1=10, E2=10, E3=10, G12=5, G23=5, G31=5, v12=0, v23=0, v31=0, c_fung=10, k_bulk=1000.0)

    # JAX arrays
    X_j = jnp.array(X_feb)
    U_j = jnp.array(ref.U_ref)
    Lk_j = jnp.array(ref.lk)
    faces_j = jnp.array(faces)
    elems_j = {k: jnp.array(v) for k, v in elems_by_type.items()}
    fixed_j = jnp.array(fixed_mask)

    # Reference (pure NumPy assembly via bridge)
    loss_ref, m_ref = residual_loss_native_bridge(
        X_ref=X_j,
        U=U_j,
        L_k=Lk_j,
        p_ext=p_ext,
        surfaces_faces=faces_j,
        elems_by_type=elems_j,
        params=params,
        fixed_mask=fixed_j,
        normalize=True,
        use_jax_external=False,
    )

    # Hybrid (JAX external + NumPy internal)
    loss_hyb, m_hyb = residual_loss_native_bridge(
        X_ref=X_j,
        U=U_j,
        L_k=Lk_j,
        p_ext=p_ext,
        surfaces_faces=faces_j,
        elems_by_type=elems_j,
        params=params,
        fixed_mask=fixed_j,
        normalize=True,
        use_jax_external=True,
    )

    # Report
    print("Reference (NumPy):")
    print(f"  loss     : {loss_ref:.12e}")
    print(f"  R_norm   : {m_ref.R_norm:.12e}")
    print(f"  area_ref : {m_ref.area_ref:.6f}")

    print("\nHybrid (JAX external, NumPy internal):")
    print(f"  loss     : {loss_hyb:.12e}")
    print(f"  R_norm   : {m_hyb.R_norm:.12e}")
    print(f"  area_ref : {m_hyb.area_ref:.6f}")

    # Simple diffs
    print("\nDiffs:")
    print(f"  |loss_ref - loss_hyb| : {abs(loss_ref - loss_hyb):.3e}")
    print(f"  |R_ref   - R_hyb  | : {abs(m_ref.R_norm - m_hyb.R_norm):.3e}")

    # Hint: area parity typically matches already; R_norm parity depends on full internal parity


if __name__ == "__main__":
    main()

