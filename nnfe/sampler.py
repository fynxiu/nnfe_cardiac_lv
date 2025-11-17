"""Sampling utilities for batched log-uniform pressure draws."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class SamplerState:
    """Immutable sampler state tracked across steps."""

    base_seed: int
    step: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {"base_seed": int(self.base_seed), "step": int(self.step)}

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> "SamplerState":
        return cls(base_seed=int(data["base_seed"]), step=int(data.get("step", 0)))


@dataclass
class LogUniformPressureSampler:
    """Draw log-uniform pressures with optional endpoint anchoring."""

    p_min: float
    p_max: float
    batch_size: int
    include_endpoints: bool = True

    def init_state(self, seed: int, step: int = 0) -> SamplerState:
        return SamplerState(base_seed=int(seed), step=int(step))

    def sample(self, state: SamplerState) -> Tuple[SamplerState, jnp.ndarray]:
        if self.p_min <= 0.0 or self.p_max <= 0.0:
            raise ValueError("Pressures must be strictly positive for log-uniform sampling.")
        if self.p_min >= self.p_max:
            raise ValueError("p_min must be smaller than p_max.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        key = jax.random.PRNGKey(state.base_seed)
        key = jax.random.fold_in(key, state.step)

        batch = int(self.batch_size)
        include_endpoints = self.include_endpoints and batch >= 2
        num_random = batch - 2 if include_endpoints else batch

        if num_random > 0:
            u = jax.random.uniform(key, shape=(num_random,), dtype=jnp.float64)
            log_min = jnp.log(self.p_min)
            log_max = jnp.log(self.p_max)
            random_pressures = jnp.exp(log_min + u * (log_max - log_min))
        else:
            random_pressures = jnp.empty((0,), dtype=jnp.float64)

        if include_endpoints:
            anchors = jnp.array([self.p_min, self.p_max], dtype=jnp.float64)
            pressures = jnp.concatenate([anchors, random_pressures], axis=0)
        elif self.include_endpoints and batch == 1:
            pressures = jnp.array([self.p_min], dtype=jnp.float64)
        else:
            pressures = random_pressures

        new_state = SamplerState(base_seed=state.base_seed, step=state.step + 1)
        return new_state, pressures


__all__ = ["LogUniformPressureSampler", "SamplerState"]
