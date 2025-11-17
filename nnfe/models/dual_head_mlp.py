"""Dual-head MLP for simultaneous displacement and multiplier prediction."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import flax.linen as nn
import jax.numpy as jnp


def _scaled_initializer(scale: float):
    base_init = nn.initializers.lecun_normal()

    def init(key, shape, dtype=jnp.float32):
        return scale * base_init(key, shape, dtype)

    return init


@dataclass
class TowerConfig:
    width: int = 256
    depth: int = 6
    use_layer_norm: bool = True
    final_scale: float = 0.1
    dtype: jnp.dtype = jnp.float64
    param_dtype: jnp.dtype = jnp.float64


class _Tower(nn.Module):
    config: TowerConfig
    out_dim: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        cfg = self.config
        kernel_init = nn.initializers.variance_scaling(1.0, "fan_in", "truncated_normal")
        for _ in range(cfg.depth):
            x = nn.Dense(
                cfg.width,
                dtype=cfg.dtype,
                param_dtype=cfg.param_dtype,
                kernel_init=kernel_init,
            )(x)
            if cfg.use_layer_norm:
                x = nn.LayerNorm(dtype=cfg.dtype, param_dtype=cfg.param_dtype)(x)
            x = nn.silu(x)
        head_init = _scaled_initializer(cfg.final_scale)
        x = nn.Dense(
            self.out_dim,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            kernel_init=head_init,
        )(x)
        return x


class DualHeadMLP(nn.Module):
    node_cfg: TowerConfig = field(default_factory=TowerConfig)
    elem_cfg: TowerConfig = field(default_factory=TowerConfig)

    @nn.compact
    def __call__(
        self,
        node_inputs: jnp.ndarray,
        elem_inputs: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        node_tower = _Tower(self.node_cfg, out_dim=3)
        elem_tower = _Tower(self.elem_cfg, out_dim=1)
        U_pred = node_tower(node_inputs)
        Lk_pred = elem_tower(elem_inputs)
        Lk_pred = jnp.squeeze(Lk_pred, axis=-1)
        return U_pred, Lk_pred


def default_config(width: int = 256, depth: int = 6) -> Tuple[TowerConfig, TowerConfig]:
    node_cfg = TowerConfig(width=width, depth=depth)
    elem_cfg = TowerConfig(width=width, depth=depth)
    return node_cfg, elem_cfg


__all__ = ["DualHeadMLP", "TowerConfig", "default_config"]
