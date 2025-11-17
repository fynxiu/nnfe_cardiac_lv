#!/usr/bin/env python3
"""
Compute volume change from nodal displacements for multiple pext cases.

Inputs assumed:
- Mesh: data/p2_simple.feb (FEBio mesh with hex8 and penta6 elements)
- Displacements: data/<case>/displacement_<case>.txt with rows: "id ux uy uz"

Output: Prints baseline volume V0 and, for each case, dV and dV/V0.
Methods:
- linear  : ΔV ≈ ∮ u·n dS (first‑order surface integral)
- deformed: ΔV = V(X+U) − V(X) (recompute boundary volume)
"""
from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh

Face = Tuple[int, ...]  # ordered node indices (0-based)


HEX8_FACES: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),  # bottom
    (4, 5, 6, 7),  # top
    (0, 4, 5, 1),  # sides
    (1, 5, 6, 2),
    (2, 6, 7, 3),
    (3, 7, 4, 0),
)

PENTA6_FACES: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2),  # bottom tri
    (3, 4, 5),  # top tri
    (0, 3, 4, 1),  # quads around
    (1, 4, 5, 2),
    (2, 5, 3, 0),
)


@dataclass
class BoundaryFace:
    nodes: Face  # ordered nodes (0-based indices into X)
    owner_center: np.ndarray  # (3,) element center that exposed this face (reference)
    sign: int  # +1 if stored order yields outward normal at reference, else -1


def _area_vector_for_polygon(X: np.ndarray, idxs: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (area_vec, centroid) for a polygon with vertices in the given order.

    area_vec encodes outward normal times area; centroid is average of vertices.
    For quads, triangulate as (a,b,c) and (a,c,d). For tris, use one cross.
    """
    pts = X[np.asarray(idxs, dtype=int), :]
    centroid = pts.mean(axis=0)
    if len(idxs) == 3:
        a, b, c = pts
        area_vec = 0.5 * np.cross(b - a, c - a)
    elif len(idxs) == 4:
        a, b, c, d = pts
        # Use consistent orientation for both triangles: (a,b,c) and (a,c,d)
        area_vec = 0.5 * np.cross(b - a, c - a) + 0.5 * np.cross(c - a, d - a)
    else:
        raise ValueError("Only tri or quad faces are supported")
    return area_vec, centroid


def _collect_boundary_faces(
    elems_by_type: Dict[str, np.ndarray], X: np.ndarray
) -> List[BoundaryFace]:
    # Map canonical face key to face info
    face_map: Dict[Tuple[int, ...], BoundaryFace | None] = {}

    def add_or_cancel(face_nodes: Sequence[int], elem_center: np.ndarray):
        key = tuple(sorted(face_nodes))
        if key in face_map:
            # Seen twice: internal face, cancel
            face_map[key] = None
        else:
            face_map[key] = BoundaryFace(tuple(face_nodes), elem_center, sign=0)

    for etype, conn in elems_by_type.items():
        et = etype.lower()
        if et == "hex8":
            faces_def = HEX8_FACES
        elif et == "penta6":
            faces_def = PENTA6_FACES
        else:
            # Skip unsupported types
            continue
        for e_nodes in conn:
            e_nodes = np.asarray(e_nodes, dtype=int)
            c = X[e_nodes, :].mean(axis=0)
            for fdef in faces_def:
                add_or_cancel([int(e_nodes[i]) for i in fdef], c)

    # Keep only faces seen once and assign fixed outward sign using reference geometry
    out: List[BoundaryFace] = []
    for key, bf in face_map.items():
        if bf is None:
            continue
        area_vec_ref, centroid_ref = _area_vector_for_polygon(X, bf.nodes)
        s = 1.0
        if float(np.dot(area_vec_ref, centroid_ref - bf.owner_center)) < 0.0:
            s = -1.0
        bf.sign = int(np.sign(s) or 1)
        out.append(bf)
    return out


def compute_baseline_volume(boundary_faces: List[BoundaryFace], X: np.ndarray) -> float:
    V = 0.0
    for bf in boundary_faces:
        area_vec, centroid = _area_vector_for_polygon(X, bf.nodes)
        area_vec *= bf.sign
        V += float(np.dot(area_vec, centroid)) / 3.0
    return abs(V)


def compute_delta_volume_linear(
    boundary_faces: List[BoundaryFace], X: np.ndarray, U: np.ndarray
) -> float:
    dV = 0.0
    for bf in boundary_faces:
        area_vec, centroid = _area_vector_for_polygon(X, bf.nodes)
        area_vec *= bf.sign
        u_avg = U[np.asarray(bf.nodes, dtype=int), :].mean(axis=0)
        dV += float(np.dot(u_avg, area_vec))
    return dV


def compute_volume(boundary_faces: List[BoundaryFace], X: np.ndarray) -> float:
    V = 0.0
    # Recompute area vectors in current configuration, but keep outward
    # orientation relative to the stored owner element center (in reference).
    for bf in boundary_faces:
        area_vec, centroid = _area_vector_for_polygon(X, bf.nodes)
        area_vec *= bf.sign
        V += float(np.dot(area_vec, centroid)) / 3.0
    return abs(V)


def _collect_surface_faces(
    mesh_path: str, node_ids: np.ndarray, surface_name: str
) -> List[Tuple[str, np.ndarray]]:
    faces = parse_surfaces_from_mesh(mesh_path, node_ids)
    if surface_name not in faces:
        avail = ", ".join(sorted(faces.keys()))
        raise RuntimeError(f"Surface '{surface_name}' not found. Available: {avail}")
    # Each entry: (tag, idxs)
    return faces[surface_name]


def _surface_volume(X: np.ndarray, faces: List[Tuple[str, np.ndarray]]) -> float:
    # Use a stable outward orientation by referencing the surface centroid
    all_pts = np.unique(np.concatenate([f[1] for f in faces]).ravel())
    c_surf = X[all_pts, :].mean(axis=0)
    V = 0.0
    for tag, idxs in faces:
        idxs = np.asarray(idxs, dtype=int)
        if tag.endswith("tri3") or len(idxs) == 3:
            area_vec, centroid = _area_vector_for_polygon(X, idxs)
            # orient away from surface centroid
            if float(np.dot(area_vec, centroid - c_surf)) < 0.0:
                area_vec = -area_vec
            V += float(np.dot(area_vec, centroid)) / 3.0
        elif tag.endswith("quad4") or len(idxs) == 4:
            a, b, c, d = idxs
            # triangulate quad
            for tri in [(a, b, c), (a, c, d)]:
                area_vec, centroid = _area_vector_for_polygon(X, tri)
                if float(np.dot(area_vec, centroid - c_surf)) < 0.0:
                    area_vec = -area_vec
                V += float(np.dot(area_vec, centroid)) / 3.0
        else:
            raise ValueError(f"Unsupported face tag '{tag}' for surface volume")
    return abs(V)


def _surface_delta_volume_linear(
    X: np.ndarray, U: np.ndarray, faces: List[Tuple[str, np.ndarray]]
) -> float:
    all_pts = np.unique(np.concatenate([f[1] for f in faces]).ravel())
    c_surf = X[all_pts, :].mean(axis=0)
    dV = 0.0
    for tag, idxs in faces:
        idxs = np.asarray(idxs, dtype=int)
        if tag.endswith("tri3") or len(idxs) == 3:
            area_vec, centroid = _area_vector_for_polygon(X, idxs)
            if float(np.dot(area_vec, centroid - c_surf)) < 0.0:
                area_vec = -area_vec
            u_avg = U[idxs, :].mean(axis=0)
            dV += float(np.dot(u_avg, area_vec))
        elif tag.endswith("quad4") or len(idxs) == 4:
            a, b, c, d = idxs
            for tri in [(a, b, c), (a, c, d)]:
                area_vec, centroid = _area_vector_for_polygon(X, tri)
                if float(np.dot(area_vec, centroid - c_surf)) < 0.0:
                    area_vec = -area_vec
                u_avg = U[np.asarray(tri, dtype=int), :].mean(axis=0)
                dV += float(np.dot(u_avg, area_vec))
        else:
            raise ValueError(f"Unsupported face tag '{tag}' for surface delta volume")
    return dV


def load_displacements(path: str, n_nodes: int) -> np.ndarray:
    arr = np.loadtxt(path, dtype=float)
    if arr.shape[1] != 4:
        raise RuntimeError(f"Expected 4 columns in {path}, got {arr.shape[1]}")
    ids = arr[:, 0].astype(int)
    if ids.min() != 1 or ids.max() != n_nodes:
        raise RuntimeError(
            f"ID range {ids.min()}..{ids.max()} does not match mesh nodes 1..{n_nodes}"
        )
    U = np.zeros((n_nodes, 3), dtype=float)
    U[ids - 1, :] = arr[:, 1:4]
    return U


def find_cases(data_dir: str) -> List[Tuple[str, str]]:
    cases = []
    for d in sorted(os.listdir(data_dir)):
        dp = os.path.join(data_dir, d)
        if not os.path.isdir(dp):
            continue
        cands = glob.glob(os.path.join(dp, "displacement_*.txt"))
        if not cands:
            continue
        # Pick the first match
        cases.append((d, cands[0]))

    # Sort by numeric pext if possible
    def case_key(t: Tuple[str, str]):
        name = t[0].replace("e-", "e-")
        try:
            return float(name.replace("e0", "e0").replace("_", ""))
        except Exception:
            return float("inf")

    return sorted(cases, key=lambda t: t[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", default="data/1x16x10/p2_1x16x10.feb", help="Path to FEB mesh file")
    ap.add_argument("--data-dir", default="data/1x16x10", help="Directory containing case folders")
    ap.add_argument(
        "--method",
        choices=["linear", "deformed"],
        default="linear",
        help="linear uses ∮u·n dS; deformed uses V(X+U)−V(X)",
    )
    ap.add_argument(
        "--surface",
        default=None,
        help="If set, compute volume over this named Surface (e.g., PressureLoad1) instead of solid boundary",
    )
    args = ap.parse_args()

    node_ids, X, elems_by_type, _ = parse_feb_mesh(args.mesh)
    # Decide domain: cavity surface vs. whole boundary
    if args.surface:
        surface_faces = _collect_surface_faces(args.mesh, node_ids, args.surface)
        V0 = _surface_volume(X, surface_faces)
    else:
        boundary_faces = _collect_boundary_faces(elems_by_type, X)
        V0 = compute_baseline_volume(boundary_faces, X)

    print(f"Baseline volume V0: {V0:.6g}")
    print("case,dV,dV/V0")

    for case_name, disp_path in find_cases(args.data_dir):
        try:
            U = load_displacements(disp_path, n_nodes=len(node_ids))
        except Exception as e:
            print(f"{case_name},error: {e}")
            continue
        if args.surface:
            if args.method == "linear":
                dV = _surface_delta_volume_linear(X, U, surface_faces)
            else:
                V1 = _surface_volume(X + U, surface_faces)
                dV = V1 - V0
        else:
            if args.method == "linear":
                dV = compute_delta_volume_linear(boundary_faces, X, U)
            else:
                V1 = compute_volume(boundary_faces, X + U)
                dV = V1 - V0
        print(f"{case_name},{dV:.6g},{(dV / V0):.6g}")


if __name__ == "__main__":
    main()
