"""Thin wrappers around native residual loss helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional

import jax.numpy as jnp
import numpy as np

from physics_jax_native import (
    preprocess_native_static as _preprocess_native_static,
    residual_loss_native_fast as _residual_loss_native_fast,
)


def _as_array_faces(item: Any) -> Optional[np.ndarray]:
    if item is None:
        return None
    arr = np.asarray(item)
    if arr.size == 0:
        return None
    # Handle both 1D (single face) and 2D (multiple faces) arrays
    if arr.ndim == 1:
        if arr.shape[0] != 4:
            return None
        arr = arr.reshape(1, 4)  # Convert single face to 2D
    elif arr.ndim != 2 or arr.shape[1] != 4:
        return None
    return arr.astype(np.int32, copy=False)


def _collect_quad4_faces(surfaces: Mapping[str, Any], surface_name: Optional[str]) -> np.ndarray:
    faces: List[np.ndarray] = []

    def maybe_add(value: Any) -> None:
        arr = _as_array_faces(value)
        if arr is not None:
            faces.append(arr)

    items: Iterable = surfaces.items() if surface_name is None else (
        [(surface_name, surfaces[surface_name])] if surface_name in surfaces else []
    )

    for _, surf_data in items:
        if isinstance(surf_data, Mapping):
            maybe_add(surf_data.get("quad4"))
        elif isinstance(surf_data, Iterable):
            for entry in surf_data:
                if isinstance(entry, tuple) and len(entry) == 2:
                    etype, arr = entry
                    if etype == "quad4":
                        maybe_add(arr)
    if not faces:
        return np.zeros((0, 4), dtype=np.int32)
    return np.concatenate(faces, axis=0)


@dataclass
class NativeResidualContext:
    """Preprocessed data required by the native residual kernel."""

    static: Dict[str, Any]
    faces: jnp.ndarray

    def to_dict(self) -> Dict[str, Any]:
        return {"static": self.static, "faces": self.faces}


def build_native_context(
    elems_by_type: Mapping[str, np.ndarray],
    surfaces: Mapping[str, Any],
    surface_name: Optional[str] = None,
) -> NativeResidualContext:
    faces_np = _collect_quad4_faces(surfaces, surface_name)
    static = _preprocess_native_static(elems_by_type, faces_np)
    return NativeResidualContext(static=static, faces=jnp.array(faces_np, dtype=jnp.int32))


def residual_loss_native(
    native_ctx: NativeResidualContext,
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
    L_k: jnp.ndarray,
    p_ext: float,
    params: Mapping[str, Any],
    fixed_mask: jnp.ndarray,
    normalize: bool = True,
):
    return _residual_loss_native_fast(
        native_ctx.static,
        X_ref,
        U,
        L_k,
        p_ext,
        dict(params),
        fixed_mask,
        normalize=normalize,
    )


__all__ = ["NativeResidualContext", "build_native_context", "residual_loss_native"]
