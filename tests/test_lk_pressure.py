"""Unit tests for L_k to pressure conversion helpers."""

import numpy as np

from loss_res_lk import compute_pressure_from_Lk


def test_lk_to_pressure_logJ_scalar():
    L_k = 1.0
    eJ = 0.95
    K = 100.0
    e_p = compute_pressure_from_Lk(L_k, eJ, k_vol=K, vol_model="logJ")

    h_prime = 1.0 / eJ
    U_prime = K * np.log(eJ) / eJ
    expected = L_k * h_prime + U_prime
    assert abs(e_p - expected) < 1e-12


def test_lk_to_pressure_vectorized():
    L_k = np.array([0.5, 1.0, 2.0])
    eJ = np.array([0.9, 1.0, 1.1])
    K = 50.0
    e_p = compute_pressure_from_Lk(L_k, eJ, k_vol=K, vol_model="logJ")
    expected = L_k / eJ + K * np.log(eJ) / eJ
    assert np.allclose(e_p, expected)


def test_lk_to_pressure_invalid_eJ():
    # Non-positive eJ should raise
    try:
        compute_pressure_from_Lk(1.0, 0.0)
        assert False, "Expected ValueError for non-positive eJ"
    except ValueError:
        pass
