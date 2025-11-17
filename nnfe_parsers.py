import xml.etree.ElementTree as ET
from typing import Optional

import numpy as np


def _floats_from_text(txt: Optional[str]) -> np.ndarray:
    """
    Robust float parser:
      - Supports scientific notation (e.g., 1.23e-4, -5.2E+03)
      - Accepts both commas and whitespace as separators
      - Returns NumPy array of dtype float
    """
    if not txt:
        return np.array([], dtype=float)
    # Replace commas with spaces
    s = txt.replace(",", " ")
    # NumPy parser handles scientific notation and mixed spacing
    return np.fromstring(s, sep=" ", dtype=float)


def parse_feb_mesh(feb_mesh_path):
    """
    Returns:
        node_ids:        (N,) int array of FEB node IDs (ascending)
        X_feb:           (N,3) float array of node coordinates
        elems_by_type:   dict[str -> (n_elem, n_per_elem) int array], 0-based rows into X_feb
        elem_ids_by_type:dict[str -> (n_elem,) int array], original FEB element IDs (as in the file)
    """
    import re
    import xml.etree.ElementTree as ET

    import numpy as np

    tree = ET.parse(feb_mesh_path)
    root = tree.getroot()

    def findall_any(elem, tag):
        res = list(elem.findall(tag))
        if res:
            return res
        res = []
        for child in elem.iter():
            if str(child.tag).endswith(tag):
                res.append(child)
        return res

    # Nodes
    nodes_blk = None
    for cand in findall_any(root, "Nodes"):
        nodes_blk = cand
        break
    if nodes_blk is None:
        raise RuntimeError(f"Could not find <Nodes> in {feb_mesh_path}")

    node_records = []
    for nd in list(nodes_blk):
        tg = str(getattr(nd, "tag", "")).lower()
        if not tg.endswith("node"):
            continue
        nid = nd.attrib.get("id")
        if nid is None:
            raise RuntimeError("Encountered <node> without id")
        nid = int(nid)
        if {"x", "y", "z"}.issubset(nd.attrib):
            # Attributes already support scientific notation via float()
            x = float(nd.attrib["x"])
            y = float(nd.attrib["y"])
            z = float(nd.attrib["z"])
        else:
            vals = _floats_from_text(nd.text)
            if vals.size < 3:
                raise RuntimeError(f"Node id={nid} missing coordinates")
            x, y, z = float(vals[0]), float(vals[1]), float(vals[2])
        node_records.append((nid, x, y, z))

    node_records.sort(key=lambda t: t[0])
    node_ids = np.array([r[0] for r in node_records], dtype=int)
    X_feb = np.array([[r[1], r[2], r[3]] for r in node_records], dtype=float)
    id2row = {nid: i for i, nid in enumerate(node_ids)}

    # Elements (keep both connectivity and original element IDs)
    elems_by_type = {}
    elem_ids_by_type = {}
    for eblk in findall_any(root, "Elements"):
        etype = eblk.attrib.get("type", "").strip().lower() or "unknown"
        conn_rows = []
        elem_ids_this = []
        for el in list(eblk):
            tg = str(getattr(el, "tag", "")).lower()
            if not tg.endswith("elem"):
                continue
            # element id in file (used by ElementData)
            eid_attr = el.attrib.get("id")
            if eid_attr is None:
                raise RuntimeError("Encountered <elem> without id")
            eid = int(eid_attr)

            raw = el.text or ""
            nids = [int(v) for v in re.findall(r"\d+", raw)]
            try:
                idxs = [id2row[nid] for nid in nids]
            except KeyError as e:
                raise RuntimeError(f"Element references unknown node id {e}")
            conn_rows.append(idxs)
            elem_ids_this.append(eid)

        if conn_rows:
            arr = np.array(conn_rows, dtype=int)
            elems_by_type.setdefault(etype, []).append(arr)
            elem_ids_by_type.setdefault(etype, []).append(np.array(elem_ids_this, dtype=int))

    for k, v in list(elems_by_type.items()):
        elems_by_type[k] = np.vstack(v)
    for k, v in list(elem_ids_by_type.items()):
        elem_ids_by_type[k] = np.concatenate(v, axis=0)

    return node_ids, X_feb, elems_by_type, elem_ids_by_type


def parse_surfaces_from_mesh(feb_mesh_path: str, node_ids: np.ndarray):
    id2row = {int(nid): i for i, nid in enumerate(node_ids)}
    out = {}
    tree = ET.parse(feb_mesh_path)
    root = tree.getroot()
    for s in root.findall(".//Surface"):
        name = s.attrib.get("name")
        if not name:
            continue
        faces = []
        for ch in s:
            tag = str(ch.tag).lower()
            if tag.endswith(("tri3", "tri6", "quad4", "quad8")):
                arr = np.fromstring(("".join(ch.itertext())).replace(",", " "), sep=" ", dtype=int)
                idxs = np.array([id2row[int(n)] for n in arr], dtype=int)
                faces.append((tag[-5:], idxs))
        out[name] = faces
    return out
