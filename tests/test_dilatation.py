"""Unit tests for element-mean dilatation (volume ratio) helpers.

Covers hex8 and penta6 elements for identity and uniform scaling cases.
"""

import numpy as np

from loss_res_lk import (
    compute_element_mean_dilatation_hex8,
    compute_element_mean_dilatation_penta6,
)


def test_hex8_dilatation_identity():
    # Unit cube hex8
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
    xe = Xe.copy()
    eJ = compute_element_mean_dilatation_hex8(Xe, xe)
    assert abs(eJ - 1.0) < 1e-12


def test_hex8_dilatation_uniform_scale():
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
    s = 1.1
    xe = Xe * s
    eJ = compute_element_mean_dilatation_hex8(Xe, xe)
    assert abs(eJ - s**3) < 1e-10


def test_penta6_dilatation_identity():
    # Simple wedge (right prism over unit right triangle)
    Xe = np.array(
        [
            [0.0, 0.0, 0.0],  # tri base
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],  # top face
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    xe = Xe.copy()
    eJ = compute_element_mean_dilatation_penta6(Xe, xe)
    assert abs(eJ - 1.0) < 1e-12


def test_penta6_dilatation_uniform_scale():
    Xe = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    s = 0.9
    xe = Xe * s
    eJ = compute_element_mean_dilatation_penta6(Xe, xe)
    assert abs(eJ - s**3) < 1e-10
