from __future__ import annotations

import re
import numpy as np
import jax.numpy as jnp

from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
from train_jax import MeshDataset, load_anchor_data_from_dirs
from losses_jax import anchor_lk_loss


def _load_vec(path: str) -> np.ndarray:
    s = open(path).read().strip()
    vals = [float(t) for t in re.split(r"[\s,]+", s) if t]
    return np.asarray(vals, float)


def test_lk_anchor_ref_matches_file_and_rmse_with_npz():
    # Mesh and anchors from repo data
    mesh_path = "data/1x16x10/p2_1x16x10.feb"
    anchor_dirs = ["data/1x16x10/1e-3", "data/1x16x10/1e-2"]
    anchor_pressures = [1e-3, 1e-2]

    # Parse mesh (only need topology; physics not used here)
    node_ids, X_ref, elems_by_type, elem_ids = parse_feb_mesh(mesh_path)
    surfaces = parse_surfaces_from_mesh(mesh_path, node_ids)

    # Load anchor data via training loader
    anchor_data = load_anchor_data_from_dirs(anchor_dirs, anchor_pressures)

    # Build dataset
    ds = MeshDataset(
        X_ref=X_ref,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params={"c_10": 1.0, "k_bulk": 1000.0},
        pressure_sequence=[1e-3],
        fixed_mask=None,
        anchor_data=anchor_data,
        pressure_scale="log",
        pressure_scale_range=(1e-3, 1e-2),
        pressure_gain=1.0,
        pressure_bias=0.0,
        coord_normalize=True,
    )

    # Create a batch at the first anchor pressure
    ap = jnp.array([1e-3], dtype=jnp.float32)
    data = ds.create_batch(ap)
    batch = data["batch_data"]

    # The dataset should provide Lk_ref that matches the file content
    Lk_ref_batch = np.array(batch["Lk_ref"])  # (B,E)
    assert Lk_ref_batch.shape[0] == 1
    E = Lk_ref_batch.shape[1]
    file_ref = _load_vec("data/1x16x10/1e-3/element_Lk.txt")
    assert file_ref.shape == (E,)
    assert np.allclose(Lk_ref_batch[0], file_ref)

    # has_Lk_anchor must be 1 for this batch
    has_lk = np.array(batch.get("has_Lk_anchor", batch.get("has_anchor")))
    assert has_lk.shape == (1,)
    assert has_lk[0] == 1.0

    # Now check RMSE using saved npz predictions at this pressure
    npz = np.load("runs/anchor_overfit_v9.4_old/lk_pred_data.npz")
    epochs = npz["epochs"]
    preds = npz["lk_predictions"]  # (K,E)
    # Use last checkpoint in npz
    lk_pred = preds[-1]
    assert lk_pred.shape == (E,)
    # Compute RMSE with training loss function and manual formula
    mse_jax = float(anchor_lk_loss(jnp.asarray(lk_pred)[None, :], jnp.asarray(Lk_ref_batch[0]), jnp.asarray([1.0])))
    rmse_jax = float(np.sqrt(mse_jax))
    rmse_manual = float(np.sqrt(np.mean((lk_pred - Lk_ref_batch[0]) ** 2)))
    # Tiny floating discrepancy depending on platform; keep a generous tolerance
    assert np.isclose(rmse_jax, rmse_manual, rtol=1e-7, atol=1e-12)
    # Known value from quick calculation ~5.994e-04
    assert 5.8e-4 < rmse_manual < 6.2e-4
