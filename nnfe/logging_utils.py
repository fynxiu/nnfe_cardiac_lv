#!/usr/bin/env python3
"""
Logging utilities for NNFE training

This module provides structured logging for training metrics, physics diagnostics,
and gradient information to help monitor and debug training stability.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import jax
import jax.numpy as jnp
import numpy as np


class TrainingLogger:
    """Structured logger for NNFE training with file and console output."""

    def __init__(self, log_dir: str = "logs", experiment_name: str = "train"):
        """Initialize training logger.

        Args:
            log_dir: Directory to save log files
            experiment_name: Name for the log file
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

        # Create unique log filename
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"{experiment_name}_{timestamp}.log"

        # Setup logger
        self.logger = logging.getLogger(f"nnfe_{experiment_name}")
        self.logger.setLevel(logging.INFO)

        # Remove existing handlers
        self.logger.handlers = []

        # File handler
        fh = logging.FileHandler(self.log_file)
        fh.setLevel(logging.INFO)

        # Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter('%(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        self.logger.addHandler(fh)
        self.logger.addHandler(ch)

        self.logger.info(f"Logging to: {self.log_file}")

    def log_training_step(
        self,
        step: int,
        loss: float,
        res_loss: float,
        l2_loss: float,
        lr: float,
        pressures: list,
        grad_norm_pre_clip: float,
        grad_norm_post_clip: float,
        grad_norm_clipped_only: Optional[float] = None,
        u_pred_rms: Optional[float] = None,
        j_stats: Optional[Dict[str, float]] = None,
        gradient_clipped: bool = False,
        loss_delta_last: Optional[float] = None,
        loss_delta_window: Optional[float] = None,
    ):
        """Log training step metrics.

        Args:
            step: Training step number
            loss: Total loss value
            res_loss: Residual loss value
            l2_loss: L2 regularization loss
            lr: Current learning rate
            pressures: List of pressure values used
            grad_norm_pre_clip: Gradient norm before clipping
            grad_norm_post_clip: Gradient norm after clipping
            grad_norm_clipped_only: Gradient norm before clipping stage (e.g. Adam-only)
            u_pred_rms: RMS of predicted displacement (optional)
            j_stats: Jacobian statistics (optional)
            gradient_clipped: Whether gradient was clipped
            loss_delta_last: Loss decrease since previous log entry
            loss_delta_window: Loss decrease across sliding window
        """
        # Format pressure values
        if not pressures:
            pressure_str = "[]"
        else:
            p_array = np.asarray(pressures, dtype=np.float64)
            p_min = float(np.min(p_array))
            p_max = float(np.max(p_array))
            if np.allclose(p_min, p_max):
                pressure_str = f"{p_min:.3f}"
            else:
                p_med = float(np.median(p_array))
                pressure_str = f"min={p_min:.3f}, med={p_med:.3f}, max={p_max:.3f}"

        # Basic metrics
        msg = (
            f"Step {step:6d} | "
            f"Loss: {loss:.3e} | "
            f"Residual: {res_loss:.3e} | "
            f"L2: {l2_loss:.3e} | "
            f"LR: {lr:.2e} | "
            f"P: {pressure_str}"
        )

        # Gradient information with detailed breakdown
        msg += f" | Grad: {grad_norm_post_clip:.3e}"
        if grad_norm_clipped_only is not None:
            msg += f" (pre-clip: {grad_norm_clipped_only:.3e}, raw: {grad_norm_pre_clip:.3e})"
        if gradient_clipped:
            msg += " [CLIPPED]"

        if loss_delta_last is not None:
            msg += f" | Δloss(last): {loss_delta_last:.3e}"
        if loss_delta_window is not None:
            msg += f" | Δloss(win): {loss_delta_window:.3e}"

        # Optional U_pred RMS
        if u_pred_rms is not None:
            msg += f" | ||U||_rms: {u_pred_rms:.3e}"

        # Jacobian statistics
        if j_stats:
            msg += (
                f" | J: [{j_stats['J_min']:.3f}, {j_stats['J_max']:.3f}] "
                f"mean|log|: {j_stats['mean_abs_log_J']:.3f}"
            )

            # Warnings for problematic J values
            if j_stats['J_min'] < 0.1:
                msg += " ⚠️ J_min < 0.1!"
            elif j_stats['J_min'] < 0.5:
                msg += " ⚠️ J_min < 0.5"

            if j_stats['J_min'] <= 0:
                msg += " 🔴 ELEMENT INVERSION!"

        self.logger.info(msg)

    def log_validation(
        self,
        step: int,
        val_loss: float,
        val_res_loss: float,
        val_pressures: list
    ):
        """Log validation metrics.

        Args:
            step: Training step number
            val_loss: Validation total loss
            val_res_loss: Validation residual loss
            val_pressures: List of validation pressure values
        """
        msg = (
            f"[VAL] Step {step:6d} | "
            f"Loss: {val_loss:.3e} | "
            f"Residual: {val_res_loss:.3e} | "
            f"Pressures: {val_pressures}"
        )
        self.logger.info(msg)

    def log_checkpoint(self, step: int, checkpoint_path: str):
        """Log checkpoint save event.

        Args:
            step: Training step number
            checkpoint_path: Path where checkpoint was saved
        """
        self.logger.info(f"💾 Checkpoint saved at step {step}: {checkpoint_path}")

    def log_info(self, message: str):
        """Log an informational message.

        Args:
            message: Message to log
        """
        self.logger.info(message)

    def log_warning(self, message: str):
        """Log a warning message.

        Args:
            message: Warning message to log
        """
        self.logger.warning(f"⚠️ WARNING: {message}")

    def log_error(self, message: str):
        """Log an error message.

        Args:
            message: Error message to log
        """
        self.logger.error(f"❌ ERROR: {message}")

    def log_physics_diagnostics(
        self,
        step: int,
        aux_data: Dict[str, Any]
    ):
        """Log detailed physics diagnostics from auxiliary data.

        Args:
            step: Training step number
            aux_data: Auxiliary data from loss computation
        """
        msg = f"[PHYSICS] Step {step:6d} | "

        if 'ep_penalty_mean' in aux_data:
            msg += f"ep_mean: {aux_data['ep_penalty_mean']:.3e} | "

        if 'eJ_mean' in aux_data:
            msg += f"eJ_mean: {aux_data['eJ_mean']:.3f} | "

        if 'lnJ_mean' in aux_data:
            msg += f"lnJ_mean: {aux_data['lnJ_mean']:.3e} | "

        if 'k_bulk' in aux_data:
            msg += f"k_bulk: {aux_data['k_bulk']}"

        self.logger.info(msg)

    def close(self):
        """Close all handlers."""
        for handler in self.logger.handlers:
            handler.close()
            self.logger.removeHandler(handler)


def extract_j_statistics(aux_data: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """Extract Jacobian statistics from auxiliary loss data.

    Args:
        aux_data: Auxiliary data from residual_loss_native_penalty_only

    Returns:
        Dictionary with J_min, J_max, and mean_abs_log_J, or None if not available
    """
    j_stats = {}

    if 'J_min' in aux_data:
        j_stats['J_min'] = float(aux_data['J_min'])

    if 'J_max' in aux_data:
        j_stats['J_max'] = float(aux_data['J_max'])

    if 'mean_abs_log_J' in aux_data:
        j_stats['mean_abs_log_J'] = float(aux_data['mean_abs_log_J'])

    return j_stats if j_stats else None


def compute_gradient_diagnostics(grads) -> Dict[str, float]:
    """Compute gradient diagnostics for monitoring.

    Args:
        grads: Gradient tree from JAX

    Returns:
        Dictionary with gradient statistics
    """
    # Flatten all gradients
    flat_grads = []
    for g in jax.tree_util.tree_leaves(grads):
        if g is not None:
            flat_grads.append(g.ravel())

    if flat_grads:
        all_grads = jnp.concatenate(flat_grads)

        return {
            'norm': float(jnp.linalg.norm(all_grads)),
            'max': float(jnp.max(jnp.abs(all_grads))),
            'mean': float(jnp.mean(jnp.abs(all_grads))),
            'std': float(jnp.std(all_grads))
        }

    return {'norm': 0.0, 'max': 0.0, 'mean': 0.0, 'std': 0.0}
