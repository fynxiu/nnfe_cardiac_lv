#!/usr/bin/env python3
"""
Test boundary condition projection for displacement fields.
"""
import os

import numpy as np
import pytest

from boundary_conditions import (
    apply_dirichlet_numpy,
    create_bc_mask_from_fixed_mask,
    residual_loss_with_bc_projection,
)
from feb_util import (
    ReferenceData,
    read_fixed_mask_from_feb,
)
from loss_res import residual_loss as residual_loss_original
from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
from utils import Colors


def test_bc_projection():
    """Test that BC projection produces correct constrained displacements."""

    print(f"{Colors.BLUE}Testing BC projection...{Colors.END}")

    # Create test data
    N = 10
    U_pred = np.random.randn(N, 3)  # Random predicted displacements

    # Fix nodes 0, 1, 2 completely
    bc_mask = np.zeros((N, 3))
    bc_mask[0:3, :] = 1.0

    # Prescribed values for fixed nodes
    U_bc = np.zeros((N, 3))
    U_bc[0:3, :] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    # Apply projection
    U_constrained = apply_dirichlet_numpy(U_pred, bc_mask, U_bc)

    # Check that fixed nodes have prescribed values
    assert np.allclose(U_constrained[0], [1, 0, 0]), "Node 0 not correctly constrained"
    assert np.allclose(U_constrained[1], [0, 1, 0]), "Node 1 not correctly constrained"
    assert np.allclose(U_constrained[2], [0, 0, 1]), "Node 2 not correctly constrained"

    # Check that free nodes are unchanged
    assert np.allclose(U_constrained[3:], U_pred[3:]), "Free nodes were modified"

    print(f"{Colors.GREEN}✓ BC projection test PASSED{Colors.END}")


def test_bc_mask_creation():
    """Test conversion from fixed node mask to BC mask."""

    print(f"\n{Colors.BLUE}Testing BC mask creation...{Colors.END}")

    # 1D fixed mask (node-level)
    N = 5
    fixed_mask = np.array([True, True, False, False, True])

    bc_mask, U_bc = create_bc_mask_from_fixed_mask(fixed_mask)

    # Check shape
    assert bc_mask.shape == (N, 3), f"Wrong shape: {bc_mask.shape}"

    # Check fixed nodes have all DOFs constrained
    assert np.all(bc_mask[0] == 1.0), "Node 0 not fully constrained"
    assert np.all(bc_mask[1] == 1.0), "Node 1 not fully constrained"
    assert np.all(bc_mask[4] == 1.0), "Node 4 not fully constrained"

    # Check free nodes
    assert np.all(bc_mask[2] == 0.0), "Node 2 should be free"
    assert np.all(bc_mask[3] == 0.0), "Node 3 should be free"

    # Check default BC values are zero
    assert np.all(U_bc == 0.0), "Default BC values should be zero"

    print(f"{Colors.GREEN}✓ BC mask creation test PASSED{Colors.END}")


def test_residual_with_bc_projection():
    """Test residual computation with BC projection."""

    print(f"\n{Colors.BLUE}Testing residual with BC projection...{Colors.END}")

    DATA_ROOT = "data/1x16x10"
    FEB_MESH_PATH = "data/1x16x10/p2_1x16x10.feb"
    pressure = 0.01

    # Load reference data
    ref_data = ReferenceData.load_from_pressure(float(pressure))
    U_ref = ref_data.U_ref
    p_ref = ref_data.ep
    Lk_ref = ref_data.lk

    node_ids, X_feb, elems_by_type, elem_ids_by_type = parse_feb_mesh(FEB_MESH_PATH)
    fixed_mask = read_fixed_mask_from_feb(FEB_MESH_PATH, node_ids=node_ids)
    surfaces = parse_surfaces_from_mesh(FEB_MESH_PATH, node_ids=node_ids)

    params = dict(E1=10, E2=10, E3=10, G12=5, G23=5, G31=5, v12=0, v23=0, v31=0, c_fung=10)

    # Create BC mask from fixed nodes
    bc_mask, U_bc = create_bc_mask_from_fixed_mask(fixed_mask)

    # Test 1: With exact reference displacement (should satisfy BCs already)
    loss_bc, metrics_bc, U_final = residual_loss_with_bc_projection(
        X_ref=X_feb,
        U_pred=U_ref,  # Using reference as "predicted"
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        bc_mask=bc_mask,
        U_bc=U_bc,
        p_ext=pressure,
        normalize=True,
        verbose=False,
        L_k=Lk_ref,
    )

    # Compare with original (should be nearly identical since U_ref already satisfies BCs)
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
    )

    print(f"Loss with BC projection: {loss_bc:.6e}")
    print(f"Original loss:           {loss_orig:.6e}")
    print(f"Difference:              {abs(loss_bc - loss_orig):.6e}")

    # Test 2: With perturbed displacement (violating BCs)
    U_perturbed = U_ref + np.random.randn(*U_ref.shape) * 0.001

    loss_pert, metrics_pert, U_corrected = residual_loss_with_bc_projection(
        X_ref=X_feb,
        U_pred=U_perturbed,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        bc_mask=bc_mask,
        U_bc=U_bc,
        p_ext=pressure,
        normalize=True,
        verbose=False,
        L_k=Lk_ref,
    )

    # Check that BCs are enforced in corrected solution
    fixed_nodes = np.where(fixed_mask)[0]
    for node in fixed_nodes:
        assert np.allclose(
            U_corrected[node], U_bc[node], atol=1e-10
        ), f"Node {node} not properly constrained"

    print(f"Loss with perturbed U:   {loss_pert:.6e}")
    print(f"BC enforcement verified on {len(fixed_nodes)} fixed nodes")

    assert abs(loss_bc - loss_orig) < 1e-6, "Residual with BC projection deviates from original"
    print(f"{Colors.GREEN}✓ Residual with BC projection test PASSED{Colors.END}")


def test_gradient_blocking():
    """Test that gradients are blocked on constrained DOFs (requires PyTorch)."""

    print(f"\n{Colors.BLUE}Testing gradient blocking...{Colors.END}")

    try:
        import torch

        from boundary_conditions import apply_dirichlet_torch
    except ImportError:
        pytest.skip("PyTorch not available; skipping gradient test")

    # Create test tensors with gradients
    N = 5
    U_pred = torch.randn(N, 3, requires_grad=True)
    bc_mask = torch.zeros(N, 3)
    bc_mask[0] = 1.0  # Fix first node

    U_bc = torch.zeros(N, 3)
    U_bc[0] = torch.tensor([1.0, 2.0, 3.0])

    # Apply BC projection
    U_constrained = apply_dirichlet_torch(U_pred, bc_mask, U_bc)

    # Compute a simple loss
    loss = U_constrained.sum()
    loss.backward()

    # Check gradients
    grad = U_pred.grad

    # Gradients should be zero for constrained DOFs
    assert torch.allclose(grad[0], torch.zeros(3)), "Gradients not blocked on constrained DOFs"

    # Gradients should be non-zero for free DOFs
    assert torch.all(grad[1:] != 0), "Gradients incorrectly blocked on free DOFs"

    print(f"Gradient on fixed node:  {grad[0].numpy()}")
    print(f"Gradient on free node:   {grad[1].numpy()}")
    print(f"{Colors.GREEN}✓ Gradient blocking test PASSED{Colors.END}")


if __name__ == "__main__":
    # Prefer running via pytest: `pytest -q tests/test_bc_projection.py`
    print("Please run via pytest (e.g., `pytest -q`).")
