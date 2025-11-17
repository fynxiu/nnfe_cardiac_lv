import glob
import math
import os
import re
from typing import List, Tuple, Dict, Union, Any, Optional
from dataclasses import dataclass, field

import numpy as np


def _read_nodeset_lids_from_feb(feb_path, set_name="FixedDisplacement1"):
    """
    Read comma/whitespace-separated integer list from <NodeSet name="..."> ... </NodeSet>
    in .feb file, return LID list (int).
    """
    txt = open(feb_path, encoding="utf-8").read()
    m = re.search(
        rf'<NodeSet[^>]*name="{re.escape(set_name)}"[^>]*>(.*?)</NodeSet>', txt, flags=re.S
    )
    if not m:
        raise ValueError(f"NodeSet '{set_name}' not found in {feb_path}")
    block = m.group(1)
    lids = [int(s) for s in re.findall(r"-?\d+", block)]
    return lids


def read_fixed_mask_from_feb(feb_mesh_path, node_ids, nodeset_name="FixedDisplacement1"):
    """Read fixed NodeSet and map to 0-based row indices exactly matching node_ids.

    Notes:
    - We require exact ID matches; no off-by-one fallback. If there are mismatches,
      we warn and skip those IDs so the mask is not silently wrong.
    - node_ids must be the FEB node IDs array returned by parse_feb_mesh (ascending order).
    """
    fixed_mask = None
    try:
        fixed_lids = _read_nodeset_lids_from_feb(feb_mesh_path, nodeset_name)
        ids = np.asarray(node_ids, int).ravel()
        id2idx = {int(n): i for i, n in enumerate(ids)}
        fixed_mask = np.zeros(ids.shape[0], dtype=bool)

        missing = []
        for lid in fixed_lids:
            lid_i = int(lid)
            idx = id2idx.get(lid_i, None)
            if idx is None:
                missing.append(lid_i)
            else:
                fixed_mask[idx] = True
        if missing:
            print(f"[warn] NodeSet '{nodeset_name}': {len(missing)} node IDs not found in mesh node_ids. Examples: {missing[:10]}")
    except Exception as e:
        print(f"[warn] read NodeSet failed: {e} (continuing without mask)")
    return fixed_mask


def read_displacements_from_log(txt_path, *, ignore_first_col=True, dtype=np.float64):
    """
    Read text format like:
        1 0.234901893368 -6.00976671105e-15 -9.54389430432
        2 0.471348719796 -4.56162964421e-15 -9.55551322901
        ...
    Return U:(N,3). By default ignore first column (row number/ID).
    """
    rows = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("#"):  # Empty line / comment
                continue
            parts = s.split()
            if ignore_first_col:
                if len(parts) < 4:
                    raise ValueError(f"Row format insufficient 4 columns: {s}")
                ux, uy, uz = map(float, parts[1:4])
            else:
                if len(parts) < 3:
                    raise ValueError(f"Row format insufficient 3 columns: {s}")
                ux, uy, uz = map(float, parts[0:3])
            rows.append((ux, uy, uz))
    U = np.asarray(rows, dtype=dtype)
    if U.ndim != 2 or U.shape[1] != 3:
        raise ValueError(f"Incorrect dimensions after reading: {U.shape}")
    return U


def load_element_ep(path):
    """
    Read element_ep.txt: one line of comma-separated floats.
    Return 1D numpy array (Ne_total,)
    """
    with open(path, "r", encoding="utf-8") as f:
        line = ""
        for ln in f:
            ln = ln.strip()
            if ln:
                line = ln
                break
    if not line:
        raise ValueError(f"No data in {path}")
    vals = [float(tok) for tok in line.replace(";", ",").split(",") if tok.strip()]
    return np.asarray(vals, dtype=float)


def guess_unit_from_bbox(nodes_xyz):
    """
    nodes_xyz: (N,3) array of node coordinates as loaded from mesh.
    Returns bbox size and a rough unit guess (mm/cm/m).
    """
    xyz_min = nodes_xyz.min(axis=0)
    xyz_max = nodes_xyz.max(axis=0)
    D = np.linalg.norm(xyz_max - xyz_min)  # bbox diagonal length (same unit as input)
    # Heuristic thresholds for a human heart-sized model
    if 30 <= D <= 300:  # e.g., 50-120 typical
        unit = "mm (likely)"
    elif 3 <= D <= 30:  # e.g., 5-12 typical
        unit = "cm (likely)"
    elif 0.03 <= D <= 0.3:
        unit = "m (likely)"
    else:
        unit = "uncertain"
    return D, unit


# move to a more appropriate location
def p_to_token(p: float) -> str:
    """convert 0.05 -> '5e-2', 0.1 -> '1e-1'"""
    if p == 0:
        return "0"
    p = float(p)
    exp = int(math.floor(math.log10(abs(p))))
    mant = p / (10.0**exp)
    mant_sig = round(mant, 1)
    if mant_sig >= 10.0:
        mant_sig = 1.0
        exp += 1
    # remove insignificant trailing zeros
    mant_str = f"{mant_sig:g}"
    return f"{mant_str}e{exp}"


# Legacy function for backward compatibility - will be deprecated
def load_ref_pair_from_dir(dir_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    DEPRECATED: Use ReferenceData.load_from_pressure() instead.
    Load reference pairs of U and p from the specified directory.
    """
    U_ref, ep, _ = ReferenceData._load_triplet_from_dir(dir_path)
    return U_ref, ep


# =============================================================================
# Structured Data Classes for Better Type Safety and Extensibility
# =============================================================================

@dataclass
class ReferenceData:
    """
    Structured container for finite element reference data.
    
    Attributes:
        U_ref: (N, 3) Reference displacement field from simulation
        ep: (E,) Element pressures from simulation
        lk: (E,) Lagrange multipliers from simulation
    """
    U_ref: np.ndarray                                    # (N, 3) nodal displacements
    ep: Optional[np.ndarray]                             # (E,) element pressures (optional)
    lk: Optional[np.ndarray]                             # (E,) Lagrange multipliers (optional)

    def __post_init__(self):
        """Validate data consistency after initialization."""
        # Validate U_ref shape
        if self.U_ref.ndim != 2 or self.U_ref.shape[1] != 3:
            raise ValueError(f"U_ref must be (N, 3), got {self.U_ref.shape}")

        # Validate lk and ep consistency (only if both are provided)
        if self.lk is not None and self.ep is not None:
            if self.lk.ndim != 1:
                raise ValueError(f"lk must be 1D array, got shape {self.lk.shape}")

            if self.ep.ndim != 1:
                raise ValueError(f"ep must be 1D array, got shape {self.ep.shape}")

            if len(self.lk) != len(self.ep):
                raise ValueError(f"lk length {len(self.lk)} != ep length {len(self.ep)}")
    
    @staticmethod
    def _load_triplet_from_dir(dir_path: str, require_ep_lk: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Internal method to load reference triplet of U, ep, and lk from directory.

        Args:
            dir_path: Directory containing the data files
            require_ep_lk: If True, require ep and lk files; if False, they are optional

        Returns:
            U_ref: (N, 3) nodal displacements
            ep: (E,) element pressures (None if not found and not required)
            lk: (E,) Lagrange multipliers (None if not found and not required)
        """
        # U file
        u_patterns = ["*displacement*.txt", "*U*.txt", "*u*.txt"]
        u_files: List[str] = []
        for pat in u_patterns:
            u_files.extend(sorted(glob.glob(os.path.join(dir_path, pat))))
            if u_files:
                break
        if not u_files:
            raise FileNotFoundError(f"No displacement file found under {dir_path}")
        u_path = u_files[0]

        # ep file
        p_patterns = ["*element_ep*.txt", "*ep*.txt"]
        p_files: List[str] = []
        for pat in p_patterns:
            p_files.extend(sorted(glob.glob(os.path.join(dir_path, pat))))
            if p_files:
                break
        if not p_files:
            if require_ep_lk:
                raise FileNotFoundError(f"No element pressure file found under {dir_path}")
            p_path = None
        else:
            p_path = p_files[0]

        # lk file
        lk_patterns = ["*element_Lk*.txt", "*Lk*.txt"]
        lk_files: List[str] = []
        for pat in lk_patterns:
            lk_files.extend(sorted(glob.glob(os.path.join(dir_path, pat))))
            if lk_files:
                break
        if not lk_files:
            if require_ep_lk:
                raise FileNotFoundError(f"No Lagrange multiplier file found under {dir_path}")
            lk_path = None
        else:
            lk_path = lk_files[0]

        # Load using existing parsers
        U_ref = read_displacements_from_log(u_path)
        ep = load_element_ep(p_path) if p_path is not None else None
        lk = load_element_ep(lk_path) if lk_path is not None else None
        return U_ref, ep, lk

    @classmethod
    def load_from_pressure(
        cls,
        pressure: float,
        data_root: str = "data/1x16x10",
        require_ep_lk: bool = True
    ) -> "ReferenceData":
        """
        Load reference data for a specific pressure value.
        
        Args:
            pressure: External pressure value to load reference for
            data_root: Root directory containing pressure-specific subdirectories
            
        Returns:
            ReferenceData instance with loaded U_ref, ep, lk
            
        Example:
            >>> ref_data = ReferenceData.load_from_pressure(0.01)
            >>> loss = compute_loss(ref_data.U_ref, ref_data.lk)
        """
        token = p_to_token(pressure)
        ref_dir = os.path.join(data_root, token)
        U_ref, ep, lk = cls._load_triplet_from_dir(ref_dir, require_ep_lk=require_ep_lk)
        return cls(U_ref=U_ref, ep=ep, lk=lk)


@dataclass  
class MeshGeometry:
    """
    Container for mesh geometry and topology data.
    """
    X_ref: np.ndarray                           # (N, 3) reference nodal coordinates
    node_ids: np.ndarray                        # (N,) global node IDs from mesh
    elems_by_type: Dict[str, np.ndarray]        # element connectivity by type
    elem_ids_by_type: Dict[str, np.ndarray]     # global element IDs by type
    fixed_mask: np.ndarray                      # (N,) boolean mask for Dirichlet BC
    surfaces: Dict[str, Any]                    # surface definitions for pressure BC
    
    def __post_init__(self):
        """Validate mesh data consistency."""
        N = self.X_ref.shape[0]
        
        if len(self.node_ids) != N:
            raise ValueError(f"node_ids length {len(self.node_ids)} != coordinates {N}")
        
        if len(self.fixed_mask) != N:
            raise ValueError(f"fixed_mask length {len(self.fixed_mask)} != nodes {N}")
        
        # Validate supported element types
        supported_types = {'hex8', 'penta6'}
        for elem_type in self.elems_by_type:
            if elem_type not in supported_types:
                raise ValueError(f"Unsupported element type: {elem_type}")
    
    @classmethod
    def load_from_feb(
        cls,
        feb_mesh_path: str = "data/1x16x10/p2_1x16x10.feb"
    ) -> "MeshGeometry":
        """
        Load mesh geometry and topology from FEB mesh file.
        
        Args:
            feb_mesh_path: Path to FEB mesh file with geometry and BC definitions
            
        Returns:
            MeshGeometry instance with loaded mesh data
            
        Example:
            >>> mesh_data = MeshGeometry.load_from_feb()
            >>> print(f"Nodes: {mesh_data.X_ref.shape[0]}")
        """
        # Import dependencies here to avoid circular imports
        from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
        
        # Load mesh geometry and topology
        node_ids, X_ref, elems_by_type, elem_ids_by_type = parse_feb_mesh(feb_mesh_path)
        fixed_mask = read_fixed_mask_from_feb(feb_mesh_path, node_ids=node_ids)
        surfaces = parse_surfaces_from_mesh(feb_mesh_path, node_ids=node_ids)
        
        return cls(
            X_ref=X_ref,
            node_ids=node_ids,
            elems_by_type=elems_by_type,
            elem_ids_by_type=elem_ids_by_type,
            fixed_mask=fixed_mask,
            surfaces=surfaces
        )


# Convenience function for backward compatibility
def load_reference_data_structured(
    pressure: float,
    data_root: str = "data/1x16x10", 
    feb_mesh_path: str = "data/1x16x10/p2_1x16x10.feb"
) -> Tuple[ReferenceData, MeshGeometry]:
    """
    DEPRECATED: Use ReferenceData.load_from_pressure() and MeshGeometry.load_from_feb() instead.
    Load reference data using structured data classes.
    """
    ref_data = ReferenceData.load_from_pressure(pressure, data_root)
    mesh_data = MeshGeometry.load_from_feb(feb_mesh_path)
    return ref_data, mesh_data
