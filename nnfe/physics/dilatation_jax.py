"""JAX helpers for computing element mean dilatations."""
from __future__ import annotations

from typing import Dict, Any

import jax
import jax.numpy as jnp

from losses_jax_native import compute_element_mean_dilatations_jax as _compute_eJ


def compute_element_mean_dilatations_jax(
    static: Dict[str, Any],
    X_ref: jnp.ndarray,
    U: jnp.ndarray,
) -> jnp.ndarray:
    elems_by_type = static.get("elems_by_type", {})
    return _compute_eJ(X_ref, U, elems_by_type)


def batched_element_mean_dilatations(
    static: Dict[str, Any],
    X_ref: jnp.ndarray,
    U_batch: jnp.ndarray,
) -> jnp.ndarray:
    fn = lambda disp: compute_element_mean_dilatations_jax(static, X_ref, disp)
    return jax.vmap(fn)(U_batch)


__all__ = ["compute_element_mean_dilatations_jax", "batched_element_mean_dilatations"]
