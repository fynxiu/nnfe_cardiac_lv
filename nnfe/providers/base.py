"""
Base classes for pressure providers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np

try:
    import jax.numpy as jnp
except ImportError:
    import numpy as jnp


@dataclass
class DataSample:
    """Single training sample for pure penalty method."""
    pressure: float
    weight: float = 1.0
    # For pure penalty method, we don't need ep_data or ep_path
    # The pressure is used directly in the penalty formulation


@dataclass(frozen=True)
class LogPressureStats:
    """Statistics for pressure transformations."""
    mean: float
    std: float
    mode: str = "log_normalized"  # "log_normalized" or "raw"

    def safe_std(self) -> float:
        """Return std, ensuring it's not too small for numerical stability."""
        if self.mode == "raw":
            return 1.0  # Raw mode doesn't use std
        return self.std if self.std > 1e-6 else 1.0


class PressureProvider(ABC):
    """Abstract base class for providing pressure samples."""

    @abstractmethod
    def get_samples(self) -> Tuple[List[DataSample], LogPressureStats]:
        """
        Return list of pressure samples and their log-pressure statistics.

        Returns:
            Tuple of (samples, stats) where:
            - samples: List of DataSample objects
            - stats: LogPressureStats for normalization
        """
        pass

    @abstractmethod
    def get_description(self) -> str:
        """Return a human-readable description of this provider."""
        pass