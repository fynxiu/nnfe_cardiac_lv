"""
Utility classes and functions for the finite element assembly code.
"""

import time
from contextlib import contextmanager


# ------------------------------------------------------------
# ANSI Color codes for terminal output
# ------------------------------------------------------------
class Colors:
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    END = "\033[0m"  # Reset to default color


class Profiler:
    """Lightweight profiler for timing code sections."""

    __slots__ = ("enabled", "acc")

    def __init__(self, enabled: bool = False):
        self.enabled = bool(enabled)
        self.acc = {}

    @contextmanager
    def section(self, key: str):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.acc[key] = self.acc.get(key, 0.0) + (time.perf_counter() - t0)

    def result(self):
        return {k: float(v) for k, v in self.acc.items()}
