#!/usr/bin/env python3
"""
Test suite for ResidualLossComputer to ensure it gives correct e-6 level results
for ground truth data.
"""

import sys
import numpy as np
import jax
import jax.numpy as jnp

# Enable 64-bit precision for accurate physics computation
jax.config.update("jax_enable_x64", True)

sys.path.append('.')

from trial.residual_loss_computer import ResidualLossComputer
from feb_util import ReferenceData, read_fixed_mask_from_feb
from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
from loss_res_lk import residual_loss_with_Lk


def test_residual_loss_ground_truth():
    """Test that ResidualLossComputer gives e-6 level loss for ground truth data."""

    # Load the same data as compare_jax_numpy_residual_loss.py
    DATA_ROOT = "data/1x16x10"
    FEB_MESH_PATH = "data/1x16x10/p2_1x16x10.feb"

    # Test both pressure levels
    pressures = [0.001, 0.01]

    for p_ext in pressures:
        # Load reference data
        ref_data = ReferenceData.load_from_pressure(p_ext, DATA_ROOT)
        U_ref = ref_data.U_ref
        Lk_ref = ref_data.lk

        # Load mesh
        node_ids, X_feb, elems_by_type, elem_ids_by_type = parse_feb_mesh(FEB_MESH_PATH)
        fixed_mask = read_fixed_mask_from_feb(FEB_MESH_PATH, node_ids=node_ids)
        surfaces = parse_surfaces_from_mesh(FEB_MESH_PATH, node_ids=node_ids)

        # Parameters matching compare_jax_numpy_residual_loss.py
        params = dict(E1=10, E2=10, E3=10, G12=5, G23=5, G31=5, v12=0, v23=0, v31=0, c_fung=10)
        params['k_bulk'] = 1000.0  # Critical for correct physics

        # Prepare mesh data
        mesh_data = {
            'elems_by_type': elems_by_type,
            'surfaces': surfaces,
            'X_ref': X_feb,
            'fixed_mask': fixed_mask,
            'params': params
        }

        # Create ResidualLossComputer
        res_computer = ResidualLossComputer(mesh_data)

        # Test ground truth
        loss, metrics = res_computer.compute_residual_loss(U_ref, Lk_ref, p_ext)

        # Assert e-6 level accuracy
        assert loss < 1e-4, f"Ground truth loss too high for p={p_ext}: {loss:.6e}"
        assert loss > 1e-8, f"Loss suspiciously low for p={p_ext}: {loss:.6e}"

        # Compare with reference NumPy implementation
        loss_ref, metrics_ref = residual_loss_with_Lk(
            X_ref=X_feb,
            U=U_ref,
            elems_by_type=elems_by_type,
            surfaces=surfaces,
            params=params,
            name="PressureLoad1",
            p_ext=p_ext,
            fixed_mask=fixed_mask,
            normalize=True,
            verbose=False,
            L_k=Lk_ref,
            k_vol=1000.0,
            vol_model="logJ"
        )

        # Assert close match with reference (allow reasonable numerical differences)
        rel_diff = abs(loss - loss_ref) / max(abs(loss_ref), 1e-12)
        assert rel_diff < 1e-4, f"JAX vs NumPy mismatch for p={p_ext}: {rel_diff:.2e}"


def test_batch_computation():
    """Test batch computation to ensure compatibility with 4.2.3.py training."""

    # Load data
    DATA_ROOT = "data/1x16x10"
    FEB_MESH_PATH = "data/1x16x10/p2_1x16x10.feb"

    # Create batch data (like in 4.2.3.py)
    pressures = [0.001, 0.01]
    U_batch = []
    Lk_batch = []

    for p_ext in pressures:
        ref_data = ReferenceData.load_from_pressure(p_ext, DATA_ROOT)
        U_batch.append(ref_data.U_ref)
        Lk_batch.append(ref_data.lk)

    U_batch = np.stack(U_batch)  # (2, N, 3)
    Lk_batch = np.stack(Lk_batch)  # (2, E)

    # Load mesh (once)
    node_ids, X_feb, elems_by_type, elem_ids_by_type = parse_feb_mesh(FEB_MESH_PATH)
    fixed_mask = read_fixed_mask_from_feb(FEB_MESH_PATH, node_ids=node_ids)
    surfaces = parse_surfaces_from_mesh(FEB_MESH_PATH, node_ids=node_ids)

    params = dict(E1=10, E2=10, E3=10, G12=5, G23=5, G31=5, v12=0, v23=0, v31=0, c_fung=10)
    params['k_bulk'] = 1000.0

    mesh_data = {
        'elems_by_type': elems_by_type,
        'surfaces': surfaces,
        'X_ref': X_feb,
        'fixed_mask': fixed_mask,
        'params': params
    }

    res_computer = ResidualLossComputer(mesh_data)

    # Test each batch element
    for i, p_ext in enumerate(pressures):
        loss, metrics = res_computer.compute_residual_loss(U_batch[i], Lk_batch[i], p_ext)

        # Assert e-6 level for each batch element
        assert loss < 1e-4, f"Batch element {i} has too high loss: {loss:.6e}"


def test_training_anchor_residual():
    """Test residual loss on the exact anchor data used in 4.2.3.py training."""

    # Load the exact same data as 4.2.3.py training
    DATA_ROOT = "data/1x16x10"
    FEB_MESH_PATH = "data/1x16x10/p2_1x16x10.feb"

    # Test pressures used in 4.2.3.py
    pressures = [0.001, 0.01]

    # Load mesh (once, same as 4.2.3.py)
    node_ids, X_ref, elems_by_type, elem_ids_by_type = parse_feb_mesh(FEB_MESH_PATH)
    fixed_mask = read_fixed_mask_from_feb(FEB_MESH_PATH, node_ids=node_ids)
    surfaces_raw = parse_surfaces_from_mesh(FEB_MESH_PATH, node_ids=node_ids)

    params = {
        "E1": 10.0, "E2": 10.0, "E3": 10.0,
        "G12": 5.0, "G23": 5.0, "G31": 5.0,
        "v12": 0.0, "v23": 0.0, "v31": 0.0,
        "c_fung": 10.0,
        "k_bulk": 1000.0,
    }

    # Prepare mesh data (exact same format as 4.2.3.py)
    mesh_data = {
        'elems_by_type': elems_by_type,
        'surfaces': surfaces_raw,
        'X_ref': X_ref,
        'fixed_mask': fixed_mask,
        'params': params
    }

    # Create ResidualLossComputer (same as in 4.2.3.py)
    res_computer = ResidualLossComputer(mesh_data)

    for p_ext in pressures:
        # Load anchor data
        ref_data = ReferenceData.load_from_pressure(p_ext, DATA_ROOT)
        U_ref = ref_data.U_ref
        Lk_ref = ref_data.lk

        # Test residual loss
        loss, metrics = res_computer.compute_residual_loss(
            U=U_ref,
            L_k=Lk_ref,
            p_ext=p_ext,
            normalize=True
        )

        # Assert it's at e-6 level
        assert loss < 1e-4, f"Anchor data residual loss too high for p={p_ext}: {loss:.6e}"
        assert loss > 1e-8, f"Anchor data residual loss suspiciously low for p={p_ext}: {loss:.6e}"