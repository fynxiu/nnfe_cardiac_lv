"""Tests for volume utilities and monotonicity regularizer."""

import numpy as np

from geometry_volumes import compute_volume_change, prepare_volume_context
from losses import monotonic_volume_loss


def _make_hex8_unit_cube():
    # 8 nodes of a unit cube
    X = np.array(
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
    conn = {"hex8": np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=int)}
    return X, conn


def test_compute_volume_change_boundary_uniform_scale():
    X, conn = _make_hex8_unit_cube()
    ctx = prepare_volume_context(X, conn, surface=None)
    s = 1.1
    U = (s - 1.0) * X
    dV, dV_over = compute_volume_change(X, U, ctx, method="deformed")
    assert dV.shape == (1,)
    assert abs(dV_over[0] - (s**3 - 1.0)) < 1e-10


def test_monotonic_volume_loss_pairs():
    X, conn = _make_hex8_unit_cube()
    ctx = prepare_volume_context(X, conn, surface=None)
    s1, s2 = 1.0, 1.1
    U1 = (s1 - 1.0) * X
    U2 = (s2 - 1.0) * X
    U_batch = np.stack([U1, U2], axis=0)
    # i=0 (s1) < j=1 (s2): volume should increase → near-zero loss
    loss_forward = monotonic_volume_loss(X, U_batch, ctx, pairs=[(0, 1)], margin=0.0)
    assert loss_forward < 1e-12
    # reversed: should incur positive penalty
    loss_reverse = monotonic_volume_loss(
        X, U_batch, ctx, pairs=[(1, 0)], margin=0.0, use_softplus=False
    )
    assert loss_reverse > 0.0


def test_monotonic_volume_loss_relative_margin():
    X, conn = _make_hex8_unit_cube()
    ctx = prepare_volume_context(X, conn, surface=None)

    s1, s2 = 1.0, 1.1
    U1 = (s1 - 1.0) * X
    U2 = (s2 - 1.0) * X
    U_batch = np.stack([U1, U2], axis=0)

    # Reverse pair would normally be penalized; with small relative margin it remains positive
    loss_small_tol = monotonic_volume_loss(
        X, U_batch, ctx, pairs=[(1, 0)], margin=0.1, relative=True
    )
    assert loss_small_tol > 0.0

    # With a larger relative margin (>= volume difference fraction), penalty should vanish
    loss_large_tol = monotonic_volume_loss(
        X, U_batch, ctx, pairs=[(1, 0)], margin=0.4, relative=True
    )
    assert loss_large_tol < 1e-12
