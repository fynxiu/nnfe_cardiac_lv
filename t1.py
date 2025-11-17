"""
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python t1.py --use_jax_penalty --data_root data/2x36x16 --feb_mesh_filename p2_2x36x16.feb --e_scale 20 --g_scale 20
"""
import os
import sys

import numpy as np

from feb_util import (
    ReferenceData,
    read_fixed_mask_from_feb,
)
from loss_res import residual_loss
from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
from utils import Colors

import os
if os.getenv("WAIT_FOR_DEBUG") == "1":
    import debugpy
    print("Waiting for debugger to attach (pid={})...".format(os.getpid()), file=sys.stderr)
    debugpy.listen(5678)
    debugpy.wait_for_client()
    print("Debugger attached, continuing...", file=sys.stderr)


def _find_ref_by_pressure(p: float, data_root: str, require_ep_lk: bool = True):
    ref_data = ReferenceData.load_from_pressure(p, data_root, require_ep_lk=require_ep_lk)
    return ref_data.U_ref, ref_data.ep


def parse_args(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Run residual checks and probes (configurable)")
    p.add_argument(
        "--p",
        type=float,
        default=0.01,
        help="Scalar pressure value to pick matching reference files (optional)",
    )
    p.add_argument(
        "--use_np_batch", default=False, action="store_true", help="Use NumPy batch processing"
    )
    p.add_argument(
        "--use_jax_penalty", default=False, action="store_true", help="Use JAX pure penalty method"
    )
    p.add_argument(
        "--data_root",
        default="data/1x16x10",
        help="Directory containing reference FEB displacement data",
    )
    p.add_argument(
        "--feb_mesh_filename",
        default="p2_1x16x10.feb",
        help="Path to FEB mesh (.feb). Defaults to p2_1x16x10.feb",
    )
    p.add_argument(
        "--e_scale",
        type=float,
        default=1.0,
        help="Scale factor applied to E1/E2/E3 material parameters",
    )
    p.add_argument(
        "--g_scale",
        type=float,
        default=1.0,
        help="Scale factor applied to G12/G23/G31 material parameters",
    )
    return p.parse_args(argv)


args = parse_args(sys.argv[1:])

DATA_ROOT = args.data_root
FEB_MESH_PATH = os.path.join(DATA_ROOT, args.feb_mesh_filename)

if not os.path.exists(FEB_MESH_PATH):
    raise FileNotFoundError(f"FEB mesh not found at {FEB_MESH_PATH}")

require_ep_lk = not args.use_jax_penalty

node_ids, X_feb, elems_by_type, elem_ids_by_type = parse_feb_mesh(FEB_MESH_PATH)
fixed_mask = read_fixed_mask_from_feb(FEB_MESH_PATH, node_ids=node_ids)
surfaces = parse_surfaces_from_mesh(FEB_MESH_PATH, node_ids=node_ids)
node_count = X_feb.shape[0]

U_ref = None
p_ref = None
if args.p is not None:
    try:
        ref_data = ReferenceData.load_from_pressure(
            float(args.p),
            DATA_ROOT,
            require_ep_lk=require_ep_lk,
        )
        U_ref = np.asarray(ref_data.U_ref, dtype=np.float64)
        if U_ref.shape != (node_count, 3):
            raise ValueError(
                f"Reference displacement shape {U_ref.shape} does not match mesh node count {node_count}"
            )
        if not args.use_jax_penalty:
            p_ref = float(args.p)
    except Exception as exc:  # noqa: BLE001
        print(
            f"Warning: failed to load reference displacement for pressure {args.p}: {exc}. "
            "Falling back to zeros.",
            file=sys.stderr,
        )
if U_ref is None:
    U_ref = np.zeros((node_count, 3), dtype=np.float64)

e_scale = float(args.e_scale)
g_scale = float(args.g_scale)

params = dict(
    E1=10 * e_scale,
    E2=10 * e_scale,
    E3=10 * e_scale,
    G12=5 * g_scale,
    G23=5 * g_scale,
    G31=5 * g_scale,
    v12=0,
    v23=0,
    v31=0,
    c_fung=10,
)

U_zero = np.zeros_like(X_feb)
pressure = args.p

# Choose computation method
if args.use_jax_penalty:
    print(f"{Colors.BLUE}Using JAX pure penalty method{Colors.END}")

    # Setup JAX data
    from nnfe.train import TrainingConfig  # local import to avoid heavy dependency on globals

    jax_config = TrainingConfig(feb_mesh_path=FEB_MESH_PATH, e_scale=args.e_scale, g_scale=args.g_scale)
    static_data, X_ref_jax, X_ref_norm, material_params, fixed_mask_jax = setup_static_data(
        FEB_MESH_PATH,
        jax_config,
    )
    U_ref_jax = jnp.asarray(U_ref, dtype=jnp.float64)

    for pressure in [0.0001, 0.0002, 0.001, 0.002, 0.01, 0.02, 0.1, 0.2, 1.0, 2.0, 10.0]:
        U_ref, _ = _find_ref_by_pressure(pressure, DATA_ROOT, require_ep_lk=require_ep_lk)
        # noise_eps = 1e-4
        # U_ref = (U_ref + noise_eps * np.random.randn(*U_ref.shape)).astype(np.float64)
        # U_ref = np.random.uniform(-1.0, 1.0, size=(322, 3)).astype(np.float64)
        U_ref_jax = jnp.asarray(U_ref, dtype=jnp.float64)
        # Compute using JAX pure penalty method
        for normalize in [True, False]:
            loss, aux = residual_loss_native_penalty_only(
                static=static_data,
                X_ref=X_ref_jax,
                U=U_ref_jax,
                p_ext=pressure,
                params=material_params,
                fixed_mask=fixed_mask_jax,
                normalize=normalize,
            )
            print(f"  p_ext={pressure:>6}: loss({normalize})={loss:.6g}")


    # # Convert JAX results for printing
    # metrics = {
    #     'area_surf_ref': 0.0,  # Not computed in JAX version yet
    #     'R_norm2': aux.get('R_norm', 0.0)**2,
    #     'p_ext': pressure,
    #     'vol_model': 'pure_penalty',
    #     'k_vol': float(aux['k_bulk']),
    #     'ep_penalty_mean': float(aux['ep_penalty_mean']),
    #     'eJ_mean': float(aux['eJ_mean']),
    # }

    # # Extract external forces for comparison
    # f_ext_jax = aux.get('f_ext', None)

else:
    print(f"{Colors.BLUE}Using NumPy residual_loss method{Colors.END}")

    # Compute residual loss and print equation-aligned summary
    loss, metrics = residual_loss(
        X_ref=X_feb,
        U=U_ref,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        name="PressureLoad1",
        p_ext=pressure,
        fixed_mask=fixed_mask,
        normalize=True,
        verbose=True,
        p_elem=p_ref,
        profile=False,
        use_np_batch=args.use_np_batch,
    )
# print(f"{Colors.BLUE}loss (normalized) = {loss:.6g}{Colors.END}")
# print(f"A0(ref) = {metrics['area_surf_ref']:.6g}")
# print(
#     f"||R||^2 = {metrics['R_norm2']:.6g}; p_ext = {metrics['p_ext']}; vol_model = {metrics['vol_model']}; k_vol = {metrics['k_vol']}"
# )

# # Additional info for JAX penalty method
# if args.use_jax_penalty:
#     print(f"{Colors.BLUE}JAX Penalty Method Details:{Colors.END}")
#     print(f"  ep_penalty_mean = {metrics['ep_penalty_mean']:.6g}")
#     print(f"  eJ_mean = {metrics['eJ_mean']:.6g}")

#     if f_ext_jax is not None:
#         print(f"{Colors.BLUE}External Force Comparison:{Colors.END}")

#         import numpy as np

#         quad_faces = [entry[1] for entry in surfaces['PressureLoad1'] if entry[0] == 'quad4']
#         if not quad_faces:
#             print("  Surface 'PressureLoad1' contains no quad4 faces", file=sys.stderr)
#         else:
#             faces = np.asarray(quad_faces, dtype=int)
#             X_current = X_feb + U_ref
#             f_ext_ref, area_ref = assemble_pressure_forces(X_feb, X_current, elems_by_type['hex8'], faces, pressure)

#             jax_array = np.asarray(f_ext_jax)
#             ref_array = np.asarray(f_ext_ref)

#             jax_mag = float(np.linalg.norm(jax_array))
#             ref_mag = float(np.linalg.norm(ref_array))
#             ratio = jax_mag / ref_mag if ref_mag > 0 else float('inf')
#             diff = float(np.max(np.abs(np.abs(jax_array) - np.abs(ref_array))))

#             print(f"  NNFE JAX ||f_ext|| = {jax_mag:.6e}")
#             print(f"  FEB reference ||f_ext|| = {ref_mag:.6e}")
#             print(f"  Magnitude ratio = {ratio:.6e}")
#             print(f"  Max |force| abs diff = {diff:.6e}")
#             print(f"  Reference surface area = {area_ref:.6e}")

# np.savetxt("/tmp/fext_jax.txt", jax_array, fmt="%.12e")
exit()
# ------------------------------------------------------------
# Experimental probes: how loss responds to changes in U and p fields
# ------------------------------------------------------------


def compute_loss(U_in, p_ext_val, p_elem_val, normalize=True):
    """Helper to evaluate the residual loss with fixed config and variable loads."""
    return residual_loss(
        X_ref=X_feb,
        U=U_in,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        name="PressureLoad1",
        p_ext=p_ext_val,
        fixed_mask=fixed_mask,
        normalize=normalize,
        verbose=False,
        p_elem=p_elem_val,
        profile=False,
        use_np_batch=True,
    )


# 1) U-only scaling (p fixed)
alphas = [0.001, 0.01, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.99, 0.9999, 1.0, 1.0001, 1.01, 1.1, 1.5]
print("\n[Sweep] loss vs global scale α on U (normalize=True) — p fixed")
for a in alphas:
    loss_a, _ = compute_loss(U_ref * a, pressure, p_ref, normalize=True)
    print(f"  α={a:>4}: loss={loss_a:.6g}")

# 2) p-only scaling (U fixed)
print("\n[Sweep] loss vs p scale β (normalize=True) — U fixed")
for b in alphas:
    loss_b, _ = compute_loss(U_ref, pressure, p_ref * b, normalize=True)
    print(f"  β={b:>4}: loss={loss_b:.6g}")

# 3) Co-scale U and p together
print("\n[Sweep] loss vs co-scale γ on (U, p_ext, p_elem) (normalize=True)")
for g in alphas:
    loss_g, _ = compute_loss(U_ref * g, pressure, p_ref * g, normalize=True)
    print(f"  γ={g:>4}: loss={loss_g:.6g}")
