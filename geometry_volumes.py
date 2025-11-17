"""Geometry volume utilities for training and evaluation.

Provides reusable functions to compute baseline volume and volume change
from nodal displacements, using either the solid boundary or a named
surface (e.g., a cavity boundary), and supports batch inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from nnfe_parsers import parse_surfaces_from_mesh

Face = Tuple[int, ...]  # ordered node indices (0-based)


HEX8_FACES: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 4, 5, 1),
    (1, 5, 6, 2),
    (2, 6, 7, 3),
    (3, 7, 4, 0),
)

PENTA6_FACES: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (0, 3, 4, 1),
    (1, 4, 5, 2),
    (2, 5, 3, 0),
)


@dataclass
class BoundaryFace:
    nodes: Face  # ordered nodes (0-based)
    owner_center: np.ndarray  # (3,) center of the owning element in reference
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


def collect_boundary_faces(
    elems_by_type: Dict[str, Iterable[Sequence[int]]], X: np.ndarray
) -> List[BoundaryFace]:
    """Collect exterior boundary faces (seen exactly once) with outward orientation.

    Returns BoundaryFace objects with a fixed outward sign determined in reference.
    """
    face_map: Dict[Tuple[int, ...], BoundaryFace | None] = {}

    def add_or_cancel(face_nodes: Sequence[int], elem_center: np.ndarray):
        key = tuple(sorted(face_nodes))
        if key in face_map:
            face_map[key] = None  # interior face
        else:
            face_map[key] = BoundaryFace(tuple(face_nodes), elem_center, sign=0)

    for etype, conn in elems_by_type.items():
        et = etype.lower()
        if et == "hex8":
            faces_def = HEX8_FACES
        elif et == "penta6":
            faces_def = PENTA6_FACES
        else:
            continue
        for e_nodes in conn:
            e_nodes = np.asarray(e_nodes, dtype=int)
            c = X[e_nodes, :].mean(axis=0)
            for fdef in faces_def:
                add_or_cancel([int(e_nodes[i]) for i in fdef], c)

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


def baseline_volume_boundary(boundary_faces: List[BoundaryFace], X: np.ndarray) -> float:
    V = 0.0
    for bf in boundary_faces:
        area_vec, centroid = _area_vector_for_polygon(X, bf.nodes)
        area_vec *= bf.sign
        V += float(np.dot(area_vec, centroid)) / 3.0
    return abs(V)


def volume_boundary(boundary_faces: List[BoundaryFace], X: np.ndarray) -> float:
    V = 0.0
    for bf in boundary_faces:
        area_vec, centroid = _area_vector_for_polygon(X, bf.nodes)
        area_vec *= bf.sign
        V += float(np.dot(area_vec, centroid)) / 3.0
    return abs(V)


def delta_volume_linear_boundary(
    boundary_faces: List[BoundaryFace], X: np.ndarray, U: np.ndarray
) -> float:
    dV = 0.0
    for bf in boundary_faces:
        area_vec, _ = _area_vector_for_polygon(X, bf.nodes)
        area_vec *= bf.sign
        u_avg = U[np.asarray(bf.nodes, dtype=int), :].mean(axis=0)
        dV += float(np.dot(u_avg, area_vec))
    return dV


def collect_surface_faces(
    mesh_path: str, node_ids: np.ndarray, surface_name: str
) -> List[Tuple[str, np.ndarray]]:
    faces = parse_surfaces_from_mesh(mesh_path, node_ids)
    if surface_name not in faces:
        avail = ", ".join(sorted(faces.keys()))
        raise RuntimeError(f"Surface '{surface_name}' not found. Available: {avail}")
    return faces[surface_name]  # list of (tag, idxs)


def volume_surface(X: np.ndarray, faces: List[Tuple[str, np.ndarray]]) -> float:
    all_pts = np.unique(np.concatenate([f[1] for f in faces]).ravel())
    c_surf = X[all_pts, :].mean(axis=0)
    V = 0.0
    for tag, idxs in faces:
        idxs = np.asarray(idxs, dtype=int)
        if tag.endswith("tri3") or len(idxs) == 3:
            area_vec, centroid = _area_vector_for_polygon(X, idxs)
            if float(np.dot(area_vec, centroid - c_surf)) < 0.0:
                area_vec = -area_vec
            V += float(np.dot(area_vec, centroid)) / 3.0
        elif tag.endswith("quad4") or len(idxs) == 4:
            a, b, c, d = idxs
            for tri in [(a, b, c), (a, c, d)]:
                area_vec, centroid = _area_vector_for_polygon(X, tri)
                if float(np.dot(area_vec, centroid - c_surf)) < 0.0:
                    area_vec = -area_vec
                V += float(np.dot(area_vec, centroid)) / 3.0
        else:
            raise ValueError(f"Unsupported face tag '{tag}' for surface volume")
    return abs(V)


def delta_volume_linear_surface(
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


@dataclass
class VolumeContext:
    kind: str  # 'boundary' or 'surface'
    faces: object  # List[BoundaryFace] or List[(tag, idxs)]
    V0: float


def prepare_volume_context(
    X: np.ndarray,
    elems_by_type: Dict[str, Iterable[Sequence[int]]],
    mesh_path: str | None = None,
    node_ids: np.ndarray | None = None,
    surface: str | None = None,
) -> VolumeContext:
    """Prepare faces and baseline volume for subsequent volume change queries."""
    if surface:
        assert mesh_path is not None and node_ids is not None
        faces = collect_surface_faces(mesh_path, node_ids, surface)
        V0 = volume_surface(X, faces)
        return VolumeContext(kind="surface", faces=faces, V0=V0)
    else:
        bfaces = collect_boundary_faces(elems_by_type, X)
        V0 = baseline_volume_boundary(bfaces, X)
        return VolumeContext(kind="boundary", faces=bfaces, V0=V0)


def compute_volume_change(
    X: np.ndarray,
    U: np.ndarray,
    ctx: VolumeContext,
    method: str = "deformed",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dV and dV/V0 for U of shape (N,3) or (B,N,3).

    Returns arrays shaped (B,) if batch, else scalars wrapped as (1,) for uniformity.
    """
    if U.ndim == 2:
        U_batch = U[None, ...]
    elif U.ndim == 3:
        U_batch = U
    else:
        raise ValueError("U must have shape (N,3) or (B,N,3)")

    dV_list = []
    for Ub in U_batch:
        if ctx.kind == "surface":
            if method == "linear":
                dV = delta_volume_linear_surface(X, Ub, ctx.faces)  # type: ignore[arg-type]
            else:
                V1 = volume_surface(X + Ub, ctx.faces)  # type: ignore[arg-type]
                dV = V1 - ctx.V0
        else:
            if method == "linear":
                dV = delta_volume_linear_boundary(ctx.faces, X, Ub)  # type: ignore[arg-type]
            else:
                V1 = volume_boundary(ctx.faces, X + Ub)  # type: ignore[arg-type]
                dV = V1 - ctx.V0
        dV_list.append(dV)

    dV_arr = np.asarray(dV_list, dtype=float)
    dV_over_V0 = dV_arr / float(ctx.V0) if ctx.V0 > 0 else np.zeros_like(dV_arr)
    return dV_arr, dV_over_V0
