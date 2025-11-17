#!/usr/bin/env python3
"""
Test script to verify the L_k (Lagrange multiplier) formulation.

Tests:
1. Backward compatibility - L_k values used as pressures
2. Pressure conversion formula - e_p = L_k * h'(eJ) + U'(eJ)
3. Element-mean dilatation computation
"""
import os

import numpy as np

from feb_util import (
    ReferenceData,
    read_fixed_mask_from_feb,
)
from loss_res import residual_loss as residual_loss_original
from loss_res_lk import (
    compute_element_mean_dilatation_hex8,
    compute_pressure_from_Lk,
    residual_loss_with_Lk,
)
from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
from utils import Colors


def test_backward_compatibility():
    """Test that using p_elem values as L_k gives same results."""

    DATA_ROOT = "data/1x16x10"
    FEB_MESH_PATH = "data/1x16x10/p2_1x16x10.feb"
    pressure = 0.01

    # Load data
    ref_data: ReferenceData = ReferenceData.load_from_pressure(pressure, DATA_ROOT)
    U_ref = ref_data.U_ref
    p_ref = ref_data.ep
    lk_ref = ref_data.lk
    assert U_ref is not None, "No displacement reference found"
    assert p_ref is not None, "No pressure reference found"
    assert lk_ref is not None, "No L_k reference found"

    node_ids, X_feb, elems_by_type, elem_ids_by_type = parse_feb_mesh(FEB_MESH_PATH)
    fixed_mask = read_fixed_mask_from_feb(FEB_MESH_PATH, node_ids=node_ids)
    surfaces = parse_surfaces_from_mesh(FEB_MESH_PATH, node_ids=node_ids)

    params = dict(E1=10, E2=10, E3=10, G12=5, G23=5, G31=5, v12=0, v23=0, v31=0, c_fung=10)

    print(f"{Colors.BLUE}Testing backward compatibility...{Colors.END}")

    # Original function
    loss_orig, metrics_orig = residual_loss_original(
        X_ref=X_feb,
        U=U_ref,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        name="PressureLoad1",
        p_ext=pressure,
        fixed_mask=fixed_mask,
        normalize=True,
        verbose=False,
        p_elem=p_ref,
        profile=False,
        use_np_batch=True,
    )

    # Refactored function with L_k (using p_ref as L_k for backward compatibility)
    loss_refactor, metrics_refactor = residual_loss_with_Lk(
        X_ref=X_feb,
        U=U_ref,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        name="PressureLoad1",
        p_ext=pressure,
        fixed_mask=fixed_mask,
        normalize=True,
        verbose=False,
        L_k=lk_ref,
        vol_model="logJ",
        k_vol=1000.0,
        profile=False,
        use_np_batch=True,
    )

    print(f"Original loss:    {loss_orig:.10e}")
    print(f"Refactored loss:  {loss_refactor:.10e}")
    print(f"Difference:       {abs(loss_orig - loss_refactor):.10e}")

    # Check if results match (small tolerance for numerical precision)
    tolerance = 2e-7
    assert abs(loss_orig - loss_refactor) < tolerance, "Backward compatibility check failed"
    print(f"{Colors.GREEN}✓ Backward compatibility test PASSED{Colors.END}")


def test_Lk_to_pressure_conversion():
    """Test the L_k to pressure conversion formula."""

    print(f"\n{Colors.BLUE}Testing L_k to pressure conversion...{Colors.END}")

    # Test values
    L_k = 1.0
    eJ = 0.95  # Slight compression
    k_vol = 100.0

    # Compute pressure
    e_p = compute_pressure_from_Lk(L_k, eJ, k_vol, vol_model="logJ")

    # Expected values
    h_prime = 1.0 / eJ  # h'(J) = 1/J
    U_prime = k_vol * np.log(eJ) / eJ  # U'(J) = K * ln(J) / J
    expected_p = L_k * h_prime + U_prime

    print(f"L_k = {L_k}, eJ = {eJ}, K = {k_vol}")
    print(f"h'(eJ) = 1/eJ = {h_prime:.6f}")
    print(f"U'(eJ) = K*ln(eJ)/eJ = {U_prime:.6f}")
    print(f"Expected e_p = {expected_p:.6f}")
    print(f"Computed e_p = {e_p:.6f}")
    print(f"Difference: {abs(e_p - expected_p):.10e}")

    assert abs(e_p - expected_p) < 1e-10, "L_k to pressure conversion mismatch"
    print(f"{Colors.GREEN}✓ Pressure conversion test PASSED{Colors.END}")


def test_element_mean_dilatation():
    """Test element-mean dilatation computation."""

    print(f"\n{Colors.BLUE}Testing element-mean dilatation computation...{Colors.END}")

    # Create a simple hex8 element (unit cube)
    Xe = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=float,
    )

    # No deformation (should give eJ = 1)
    xe = Xe.copy()
    eJ = compute_element_mean_dilatation_hex8(Xe, xe)
    print(f"No deformation: eJ = {eJ:.10f} (expected 1.0)")

    # Uniform expansion by 10%
    xe = Xe * 1.1
    eJ = compute_element_mean_dilatation_hex8(Xe, xe)
    expected_eJ = 1.1**3  # Volume scales as length^3
    print(f"10% expansion: eJ = {eJ:.10f} (expected {expected_eJ:.10f})")

    # Check tolerance
    assert abs(eJ - expected_eJ) < 1e-10, "Element-mean dilatation computation mismatch"
    print(f"{Colors.GREEN}✓ Dilatation test PASSED{Colors.END}")


if __name__ == "__main__":
    # Prefer running via pytest: `pytest -q tests/test_lk_formulation.py`
    print("Please run via pytest (e.g., `pytest -q`).")
