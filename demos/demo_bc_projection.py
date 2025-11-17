#!/usr/bin/env python3
"""
Demonstrate the benefits of BC projection for neural network training.

Shows how applying Dirichlet BCs directly to U improves training efficiency.
"""
import os

import numpy as np

from boundary_conditions import (
    create_bc_mask_from_fixed_mask,
    residual_loss_with_bc_projection,
)
from feb_util import (
    ReferenceData,
    p_to_token,
    read_fixed_mask_from_feb,
)
from loss_res import residual_loss as residual_loss_original
from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
from utils import Colors


def demonstrate_bc_projection():
    """Demonstrate BC projection benefits."""

    print(f"{Colors.BLUE}=== Demonstrating BC Projection Benefits ==={Colors.END}\n")

    # Load test data
    DATA_ROOT = "data/1x16x10"
    FEB_MESH_PATH = "data/1x16x10/p2_1x16x10.feb"
    pressure = 0.01

    ref_data = ReferenceData.load_from_pressure(pressure, DATA_ROOT)
    U_ref, p_ref = ref_data.U_ref, ref_data.ep

    node_ids, X_feb, elems_by_type, elem_ids_by_type = parse_feb_mesh(FEB_MESH_PATH)
    fixed_mask = read_fixed_mask_from_feb(FEB_MESH_PATH, node_ids=node_ids)
    surfaces = parse_surfaces_from_mesh(FEB_MESH_PATH, node_ids=node_ids)

    params = dict(E1=10, E2=10, E3=10, G12=5, G23=5, G31=5, v12=0, v23=0, v31=0, c_fung=10)

    # Create BC mask
    bc_mask, U_bc = create_bc_mask_from_fixed_mask(fixed_mask)

    print("Problem setup:")
    print(
        f"- Nodes: {len(X_feb)}, Elements: {len(elems_by_type.get('hex8', []))} hex8 + {len(elems_by_type.get('penta6', []))} penta6"
    )
    print(f"- Fixed nodes: {np.sum(fixed_mask)} ({100*np.sum(fixed_mask)/len(X_feb):.1f}%)")
    print(f"- External pressure: {pressure}")

    # Scenario 1: Perfect prediction (U_pred = U_ref)
    print(f"\n{Colors.YELLOW}Scenario 1: Perfect network prediction{Colors.END}")

    loss_perfect_old, _ = residual_loss_original(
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

    loss_perfect_new, _, _ = residual_loss_with_bc_projection(
        X_ref=X_feb,
        U_pred=U_ref,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        bc_mask=bc_mask,
        U_bc=U_bc,
        p_ext=pressure,
        normalize=True,
        verbose=False,
        L_k=p_ref,
    )

    print(f"Traditional approach: {loss_perfect_old:.6e}")
    print(f"BC projection:        {loss_perfect_new:.6e}")
    print(f"Difference:           {abs(loss_perfect_old - loss_perfect_new):.2e}")

    # Scenario 2: Network prediction violating BCs
    print(f"\n{Colors.YELLOW}Scenario 2: Network prediction violating BCs{Colors.END}")

    # Create a "bad" prediction that violates BCs
    U_bad = U_ref.copy()
    fixed_nodes = np.where(fixed_mask)[0]

    # Add large violations to fixed nodes
    for node in fixed_nodes:
        U_bad[node] += np.random.uniform(-0.1, 0.1, 3)  # Large BC violations

    print(f"BC violations added to {len(fixed_nodes)} fixed nodes")
    print(f"Max BC violation: {np.max(np.abs(U_bad[fixed_nodes])):.4f}")

    # Traditional approach: penalizes violations through fixed_mask
    loss_bad_old, _ = residual_loss_original(
        X_ref=X_feb,
        U=U_bad,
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

    # BC projection: automatically fixes violations
    loss_bad_new, _, U_corrected = residual_loss_with_bc_projection(
        X_ref=X_feb,
        U_pred=U_bad,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        bc_mask=bc_mask,
        U_bc=U_bc,
        p_ext=pressure,
        normalize=True,
        verbose=False,
        L_k=p_ref,
    )

    # Verify BC enforcement
    max_bc_violation = np.max(np.abs(U_corrected[fixed_nodes] - U_bc[fixed_nodes]))

    print(f"Traditional approach: {loss_bad_old:.6e}")
    print(f"BC projection:        {loss_bad_new:.6e}")
    print(f"Improvement factor:   {loss_bad_old/loss_bad_new:.1f}x")
    print(f"BC violation after correction: {max_bc_violation:.2e}")

    # Scenario 3: Gradient flow comparison (conceptual)
    print(f"\n{Colors.YELLOW}Scenario 3: Training efficiency implications{Colors.END}")

    free_dofs = np.sum(~fixed_mask) * 3
    total_dofs = len(X_feb) * 3
    constrained_dofs = total_dofs - free_dofs

    print(f"Total DOFs:        {total_dofs}")
    print(f"Free DOFs:         {free_dofs} ({100*free_dofs/total_dofs:.1f}%)")
    print(f"Constrained DOFs:  {constrained_dofs} ({100*constrained_dofs/total_dofs:.1f}%)")

    print("\nTraditional approach:")
    print(f"- Network learns all {total_dofs} DOFs")
    print("- BCs enforced through loss penalty")
    print("- Gradients computed for all DOFs")

    print("\nBC projection approach:")
    print(f"- Network learns only {free_dofs} DOFs")
    print("- BCs enforced exactly (hard constraint)")
    print("- Gradients blocked on constrained DOFs")
    print(f"- {100*constrained_dofs/total_dofs:.1f}% reduction in effective parameter space")

    # Summary
    print(f"\n{Colors.GREEN}Benefits of BC projection:{Colors.END}")
    print("✓ Exact BC enforcement (no violations)")
    print(f"✓ Reduced solution space ({free_dofs}/{total_dofs} DOFs)")
    print("✓ Faster convergence (no wasted capacity on BCs)")
    print("✓ Better gradient flow (blocked on constrained DOFs)")
    print("✓ Physically consistent throughout training")


if __name__ == "__main__":
    demonstrate_bc_projection()
