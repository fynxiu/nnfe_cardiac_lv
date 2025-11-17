"""
List-based pressure provider for pure penalty method.
"""
from __future__ import annotations

from typing import List, Tuple, Optional, Union
import numpy as np

from .base import PressureProvider, DataSample, LogPressureStats


class ListProvider(PressureProvider):
    """
    Pressure provider that uses a specified list of pressure values.

    This provider is designed for pure penalty method where we don't need
    to load ep data from files - pressures are computed directly from
    displacements using k_bulk * ln(J) / J.
    """

    def __init__(self,
                 pressures: Union[List[float], np.ndarray],
                 weights: Optional[Union[List[float], np.ndarray]] = None,
                 description: Optional[str] = None,
                 mode: str = "log_normalized"):
        """
        Initialize ListProvider with pressure values.

        Args:
            pressures: List or array of pressure values to use in training
            weights: Optional weights for each pressure (default: all 1.0)
            description: Optional description for this provider
            mode: Pressure transformation mode ("log_normalized" or "raw")
        """
        if mode not in ["log_normalized", "raw"]:
            raise ValueError(f"Unknown mode: {mode}. Supported: 'log_normalized', 'raw'")

        self.pressures = np.asarray(pressures, dtype=np.float64).tolist()
        self.mode = mode

        if weights is None:
            self.weights = [1.0] * len(self.pressures)
        else:
            weights_array = np.asarray(weights, dtype=np.float64)
            if len(weights_array) != len(self.pressures):
                raise ValueError(f"Weights length {len(weights_array)} != pressures length {len(self.pressures)}")
            self.weights = weights_array.tolist()

        self._description = description or f"ListProvider with {len(self.pressures)} pressures ({mode} mode)"

        # Validate pressures
        if len(self.pressures) == 0:
            raise ValueError("Pressures list cannot be empty")
        if any(p <= 0 for p in self.pressures):
            raise ValueError("All pressures must be positive")

    def get_samples(self) -> Tuple[List[DataSample], LogPressureStats]:
        """
        Generate DataSample objects for each pressure value.

        Returns:
            Tuple of (samples, log_pressure_stats)
        """
        samples = []

        for pressure, weight in zip(self.pressures, self.weights):
            samples.append(DataSample(
                pressure=pressure,
                weight=weight
            ))

        # Create pressure statistics based on mode
        if self.mode == "raw":
            # Raw mode: no transformation, use dummy statistics
            stats = LogPressureStats(mean=0.0, std=1.0, mode="raw")
        elif self.mode == "log_normalized":
            # Log-normalized mode: compute log statistics
            log_pressures = [np.log10(p) for p in self.pressures]
            log_array = np.array(log_pressures, dtype=np.float64)
            mean = float(np.mean(log_array))
            std = float(np.std(log_array))

            # Ensure std is not too small for numerical stability
            if std < 1e-6:
                std = 1.0

            stats = LogPressureStats(mean=mean, std=std, mode="log_normalized")
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        # Sort samples by pressure for consistency
        samples.sort(key=lambda x: x.pressure)

        return samples, stats

    def get_description(self) -> str:
        """Return description of this provider."""
        min_p = min(self.pressures)
        max_p = max(self.pressures)
        return f"{self._description} (range: {min_p:.3f} to {max_p:.3f})"

    @classmethod
    def from_range(cls,
                   min_pressure: float,
                   max_pressure: float,
                   num_samples: int,
                   scale: str = "log",
                   weights: Optional[List[float]] = None,
                   mode: str = "log_normalized") -> "ListProvider":
        """
        Create ListProvider from a pressure range.

        Args:
            min_pressure: Minimum pressure value
            max_pressure: Maximum pressure value
            num_samples: Number of pressure samples to generate
            scale: "linear", "log", or "quadratic"
            weights: Optional weights for each sample
            mode: Pressure transformation mode ("log_normalized" or "raw")

        Returns:
            ListProvider instance
        """
        if min_pressure <= 0 or max_pressure <= 0:
            raise ValueError("Pressures must be positive")
        if min_pressure >= max_pressure:
            raise ValueError("min_pressure must be less than max_pressure")
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1")

        if scale == "linear":
            pressures = np.linspace(min_pressure, max_pressure, num_samples)
        elif scale == "log":
            log_min = np.log10(min_pressure)
            log_max = np.log10(max_pressure)
            log_pressures = np.linspace(log_min, log_max, num_samples)
            pressures = 10 ** log_pressures
        elif scale == "quadratic":
            # Quadratic spacing (more samples at lower pressures)
            t = np.linspace(0, 1, num_samples)
            pressures = min_pressure + (max_pressure - min_pressure) * t**2
        else:
            raise ValueError(f"Unknown scale: {scale}. Use 'linear', 'log', or 'quadratic'")

        description = f"Range({scale}, {num_samples} samples)"
        return cls(pressures=pressures, weights=weights, description=description, mode=mode)

    @classmethod
    def from_values(cls, *pressures: float, weights: Optional[List[float]] = None, mode: str = "log_normalized") -> "ListProvider":
        """
        Create ListProvider from individual pressure values.

        Args:
            *pressures: Individual pressure values
            weights: Optional weights for each pressure
            mode: Pressure transformation mode (\"log_normalized\" or \"raw\")

        Returns:
            ListProvider instance
        """
        return cls(pressures=list(pressures), weights=weights,
                  description=f"Values({len(pressures)} pressures)", mode=mode)

    def __repr__(self) -> str:
        return f"ListProvider({len(self.pressures)} pressures: {self.pressures})"