"""Unit tests for anchor and barrier losses."""

import numpy as np

from losses import anchor_lk_loss, anchor_u_loss, barrier_ej_loss


def test_anchor_u_respects_fixed_mask():
    U_hat = np.array(
        [
            [1.0, 0.0, 0.0],  # fixed
            [0.0, 1.0, 0.0],  # fixed
            [0.5, 0.2, -0.1],  # free
            [-0.1, 0.0, 0.3],  # free
        ]
    )
    U_ref = np.zeros_like(U_hat)
    fixed = np.array([True, True, False, False])

    # Only free DOFs contribute (nodes 2 and 3)
    expected = np.mean((U_hat[2:] - 0.0) ** 2)
    loss = anchor_u_loss(U_hat, U_ref, fixed_mask=fixed, reduction="mean")
    assert abs(loss - expected) < 1e-12


def test_anchor_u_accepts_int_mask_equivalent_to_bool():
    U_hat = np.array(
        [
            [1.0, 0.0, 0.0],  # fixed
            [0.0, 1.0, 0.0],  # fixed
            [0.5, 0.2, -0.1],  # free
            [-0.1, 0.0, 0.3],  # free
        ]
    )
    U_ref = np.zeros_like(U_hat)
    fixed_bool = np.array([True, True, False, False])
    fixed_int = np.array([1, 1, 0, 0], dtype=int)

    expected = np.mean((U_hat[2:] - 0.0) ** 2)
    loss_bool = anchor_u_loss(U_hat, U_ref, fixed_mask=fixed_bool, reduction="mean")
    loss_int = anchor_u_loss(U_hat, U_ref, fixed_mask=fixed_int, reduction="mean")
    assert abs(loss_bool - expected) < 1e-12
    assert abs(loss_int - expected) < 1e-12


def test_anchor_lk_basic():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 1.5, 3.5])
    # (0^2 + 0.5^2 + (-0.5)^2)/3 = (0 + 0.25 + 0.25)/3 = 0.1666...
    expected = (0.0 + 0.25 + 0.25) / 3.0
    loss_lk = anchor_lk_loss(a, b, reduction="mean")
    assert abs(loss_lk - expected) < 1e-12


def test_anchor_lk_with_weights():
    a = np.array([1.0, 2.0])
    b = np.array([0.0, 4.0])
    w = np.array([2.0, 1.0])
    # weighted mean of squared error: (2*(1^2) + 1*(2^2)) / (2+1) = (2 + 4)/3 = 2.0
    loss = anchor_lk_loss(a, b, elem_weights=w, reduction="mean")
    assert abs(loss - 2.0) < 1e-12


def test_barrier_zero_inside_bounds():
    eJ = np.array([0.9, 1.0, 1.1])
    loss = barrier_ej_loss(eJ, J_min=0.8, J_max=1.2, softness=100.0)
    # Near-zero (softplus ~0 when inside bounds); allow tiny numerical residue
    assert loss < 1e-6


def test_barrier_increases_with_violation():
    eJ1 = np.array([0.7])  # slight violation if J_min=0.8
    eJ2 = np.array([0.5])  # larger violation
    l1 = barrier_ej_loss(eJ1, J_min=0.8, J_max=1.2, softness=50.0)
    l2 = barrier_ej_loss(eJ2, J_min=0.8, J_max=1.2, softness=50.0)
    assert l2 > l1 > 0.0
