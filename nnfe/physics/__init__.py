"""Physics helpers for NNFE training."""

from .dilatation_jax import (
    batched_element_mean_dilatations,
    compute_element_mean_dilatations_jax,
)
from .native_wrap import (
    NativeResidualContext,
    build_native_context,
    residual_loss_native,
)

__all__ = [
    "batched_element_mean_dilatations",
    "compute_element_mean_dilatations_jax",
    "NativeResidualContext",
    "build_native_context",
    "residual_loss_native",
]
