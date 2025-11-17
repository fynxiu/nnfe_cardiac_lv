#!/usr/bin/env python3
"""
Pressure transformation utilities for NNFE training

This module provides unified handling of pressure value transformations
between raw values and neural network inputs.
"""

from __future__ import annotations
from typing import Optional
import numpy as np

try:
    import jax.numpy as jnp
except ImportError:
    import numpy as jnp

from nnfe.providers.base import LogPressureStats


class PressureTransform:
    """
    Unified pressure transformation for neural network inputs.

    Supports multiple transformation modes:
    - "log_normalized": log10 transformation with z-score normalization (default)
    - "raw": raw pressure values without transformation
    """

    def __init__(self, mode: str = "log_normalized", log_stats: Optional[LogPressureStats] = None):
        """
        Initialize pressure transformer.

        Args:
            mode: Transformation mode ("log_normalized" or "raw")
            log_stats: Statistics for log normalization (required for log_normalized mode)
        """
        if mode not in ["log_normalized", "raw"]:
            raise ValueError(f"Unknown mode: {mode}. Supported: 'log_normalized', 'raw'")

        self.mode = mode
        self.log_stats = log_stats

        if self.mode == "log_normalized" and self.log_stats is None:
            raise ValueError("log_stats required for log_normalized mode")

    def transform(self, pressure: float) -> float:
        """
        Transform raw pressure to neural network input.

        Args:
            pressure: Raw pressure value (must be positive)

        Returns:
            Transformed pressure for neural network input
        """
        if pressure <= 0:
            raise ValueError(f"Pressure must be positive, got: {pressure}")

        if self.mode == "raw":
            return float(pressure)
        elif self.mode == "log_normalized":
            log_p = np.log10(pressure)
            return float((log_p - self.log_stats.mean) / self.log_stats.safe_std())
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def inverse_transform(self, transformed: float) -> float:
        """
        Transform neural network input back to raw pressure.

        Args:
            transformed: Transformed pressure value from neural network

        Returns:
            Raw pressure value
        """
        if self.mode == "raw":
            return float(transformed)
        elif self.mode == "log_normalized":
            log_p = transformed * self.log_stats.safe_std() + self.log_stats.mean
            return float(10 ** log_p)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def transform_batch(self, pressures: list) -> list:
        """
        Transform a batch of raw pressures.

        Args:
            pressures: List of raw pressure values

        Returns:
            List of transformed pressure values
        """
        return [self.transform(p) for p in pressures]

    def inverse_transform_batch(self, transformed: list) -> list:
        """
        Transform a batch of neural network inputs back to raw pressures.

        Args:
            transformed: List of transformed pressure values

        Returns:
            List of raw pressure values
        """
        return [self.inverse_transform(t) for t in transformed]

    def create_jax_transform_fn(self):
        """
        Create JAX-compatible transform function.

        Returns:
            JAX function for pressure transformation
        """
        if self.mode == "raw":
            def jax_transform(pressure):
                return pressure
        elif self.mode == "log_normalized":
            mean = self.log_stats.mean
            std = self.log_stats.safe_std()
            def jax_transform(pressure):
                return (jnp.log10(pressure) - mean) / std
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        return jax_transform

    def create_jax_inverse_transform_fn(self):
        """
        Create JAX-compatible inverse transform function.

        Returns:
            JAX function for inverse pressure transformation
        """
        if self.mode == "raw":
            def jax_inverse_transform(transformed):
                return transformed
        elif self.mode == "log_normalized":
            mean = self.log_stats.mean
            std = self.log_stats.safe_std()
            def jax_inverse_transform(transformed):
                return 10 ** (transformed * std + mean)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        return jax_inverse_transform

    def get_input_range(self, pressure_min: float, pressure_max: float) -> tuple:
        """
        Get the range of transformed values for given pressure range.

        Args:
            pressure_min: Minimum pressure value
            pressure_max: Maximum pressure value

        Returns:
            Tuple of (transformed_min, transformed_max)
        """
        t_min = self.transform(pressure_min)
        t_max = self.transform(pressure_max)
        return (t_min, t_max)

    def __str__(self) -> str:
        """String representation of the transformer."""
        if self.mode == "raw":
            return "PressureTransform(mode=raw)"
        elif self.mode == "log_normalized":
            return f"PressureTransform(mode=log_normalized, mean={self.log_stats.mean:.3f}, std={self.log_stats.std:.3f})"
        else:
            return f"PressureTransform(mode={self.mode})"

    def __repr__(self) -> str:
        """Detailed string representation."""
        return self.__str__()


def create_pressure_transform(mode: str, log_stats: Optional[LogPressureStats] = None) -> PressureTransform:
    """
    Factory function to create PressureTransform instances.

    Args:
        mode: Transformation mode
        log_stats: Log statistics for normalization

    Returns:
        PressureTransform instance
    """
    return PressureTransform(mode=mode, log_stats=log_stats)