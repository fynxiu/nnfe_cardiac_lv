"""
Monitoring utilities for NNFE training.

This module provides host-side monitoring, logging, and visualization utilities
for neural network finite element (NNFE) training.
"""

import os
import time
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import logging
import sys
from dataclasses import dataclass, asdict
from collections import defaultdict, deque

import jax
import jax.numpy as jnp


class HighPrecisionEncoder(json.JSONEncoder):
    """Custom JSON encoder that preserves precision for small floating point numbers."""
    
    def encode(self, obj):
        if isinstance(obj, float):
            if obj == 0.0:
                return "0.0"
            elif abs(obj) < 1e-10:
                return f"{obj:.15e}"
            elif abs(obj) < 1e-6:
                return f"{obj:.12e}"
            elif abs(obj) < 1e-3:
                return f"{obj:.10f}"
            else:
                return f"{obj:.8f}"
        return super().encode(obj)
    
    def iterencode(self, obj, _one_shot=False):
        """Encode object while preserving precision for floats."""
        if isinstance(obj, dict):
            first = True
            yield '{'
            for key, value in obj.items():
                if first:
                    first = False
                else:
                    yield ', '
                yield f'"{key}": '
                yield from self.iterencode(value, True)
            yield '}'
        elif isinstance(obj, list):
            first = True
            yield '['
            for value in obj:
                if first:
                    first = False
                else:
                    yield ', '
                yield from self.iterencode(value, True)
            yield ']'
        elif isinstance(obj, str):
            yield json.dumps(obj)
        elif isinstance(obj, bool):
            yield 'true' if obj else 'false'
        elif obj is None:
            yield 'null'
        elif isinstance(obj, int):
            yield str(obj)
        elif isinstance(obj, float):
            if obj == 0.0:
                yield "0.0"
            elif abs(obj) < 1e-10:
                yield f"{obj:.15e}"
            elif abs(obj) < 1e-6:
                yield f"{obj:.12e}"
            elif abs(obj) < 1e-3:
                yield f"{obj:.10f}"
            else:
                yield f"{obj:.8f}"
        else:
            yield json.dumps(obj, cls=HighPrecisionEncoder)


# =============================================================================
# Configuration and Data Structures
# =============================================================================

@dataclass
class MonitoringConfig:
    """Configuration for training monitoring."""
    # Logging settings
    log_every: int = 10  # Log every N epochs
    plot_every: int = 100  # Plot every N epochs
    save_every: int = 500  # Save metrics every N epochs
    
    # Output directories
    output_dir: str = "runs"
    experiment_name: str = "nnfe_experiment"
    
    # Metrics tracking
    track_gradients: bool = True
    track_eJ_stats: bool = True
    track_loss_components: bool = True
    
    # Plotting settings
    plot_width: int = 12
    plot_height: int = 8
    plot_dpi: int = 150
    max_plot_points: int = 1000  # Downsample if more points
    
    # Early stopping
    patience: int = 0  # 0 = no early stopping
    min_delta: float = 1e-6  # Minimum improvement to count as progress
    # Which metric to monitor for early stopping: 'loss_total' or 'u_rmse'
    early_stop_metric: str = "loss_total"


@dataclass
class TrainingMetrics:
    """Container for training metrics at a single epoch."""
    epoch: int
    timestamp: float
    
    # Loss components
    loss_total: float
    loss_residual: float
    loss_U: float = 0.0
    loss_Lk: float = 0.0
    loss_barrier: float = 0.0
    loss_monotonic: float = 0.0
    # Optional RMSE views for interpretability
    u_rmse: float = 0.0
    lk_rmse: float = 0.0
    # Anchor coverage in current batch (0..1), optional
    anchor_cov: float = 0.0
    # Optional per-axis RMSE for U (anchors)
    u_rmse_x: float = 0.0
    u_rmse_y: float = 0.0
    u_rmse_z: float = 0.0
    
    # Element dilatation stats
    eJ_mean: float = 0.0
    eJ_std: float = 0.0
    eJ_min: float = 0.0
    eJ_max: float = 0.0
    eJ_violations: int = 0  # Number of elements outside acceptable range
    
    # Gradient stats (optional)
    grad_norm: float = 0.0
    grad_max: float = 0.0
    
    # Learning rate and optimizer stats
    learning_rate: float = 0.0
    step: int = 0

    # Optional: skip gate monitoring
    u_skip_gate: float = 0.0
    u_skip_gate_eff: float = 0.0

    # Optional: gradient probes
    gU: float = 0.0
    gLk: float = 0.0
    gRes: float = 0.0
    g_cos_U_Res: float = 0.0
    g_cos_U_Lk: float = 0.0
    g_cos_Lk_Res: float = 0.0
    g_signpos_U_Res: float = 0.0
    g_signpos_U_Lk: float = 0.0
    g_signpos_Lk_Res: float = 0.0
    
    # Dynamic weight balancer diagnostics
    dyn_ema_g_U: float = 0.0
    dyn_ema_g_Lk: float = 0.0
    dyn_ema_g_Res: float = 0.0
    dyn_w_U: float = 0.0
    dyn_w_Lk: float = 0.0
    dyn_w_res: float = 0.0
    dyn_protection_active: float = 0.0
    dyn_ramp_progress: float = 0.0
    # Effective pushing force (weight × gradient norm) - shows actual contribution to parameter updates
    dyn_effective_force_U: float = 0.0
    dyn_effective_force_Lk: float = 0.0
    dyn_effective_force_Res: float = 0.0
    # Boundary warnings from dynamic weight system
    dyn_boundary_warnings: Optional[list] = None

    # Effective absolute weights actually used this step (base × dynamic factor)
    eff_w_U: float = 0.0
    eff_w_Lk: float = 0.0
    eff_w_res: float = 0.0
    
    # Validation metrics (if available)
    val_loss: Optional[float] = None
    val_residual: Optional[float] = None


# =============================================================================
# Host-side Metric Conversion
# =============================================================================

def convert_jax_metrics_to_host(metrics: Dict[str, Any]) -> Dict[str, float]:
    """Convert JAX arrays in metrics to host-side Python floats.
    
    Args:
        metrics: Dictionary containing JAX arrays and other values
        
    Returns:
        Dictionary with JAX arrays converted to Python floats
    """
    converted = {}
    
    for key, value in metrics.items():
        if key == "eJ_stats":
            # Handle eJ_stats specially - it's a dict of JAX arrays
            if isinstance(value, dict):
                converted[key] = {
                    stat_name: float(jax.device_get(stat_value))
                    for stat_name, stat_value in value.items()
                }
            else:
                converted[key] = value
        elif hasattr(value, '__jax_array__') or isinstance(value, jnp.ndarray):
            # Convert JAX arrays to Python floats
            converted[key] = float(jax.device_get(value))
        elif isinstance(value, (list, tuple)):
            # Convert lists/tuples of JAX arrays
            converted[key] = [
                float(jax.device_get(v)) if (hasattr(v, '__jax_array__') or isinstance(v, jnp.ndarray)) else v
                for v in value
            ]
        else:
            # Keep non-JAX values as-is
            converted[key] = value
    
    return converted


def extract_training_metrics(
    epoch: int,
    metrics: Dict[str, Any],
    learning_rate: float = 0.0,
    step: int = 0
) -> TrainingMetrics:
    """Extract TrainingMetrics from raw metrics dictionary.
    
    Args:
        epoch: Current training epoch
        metrics: Raw metrics from training step (may contain JAX arrays)
        learning_rate: Current learning rate
        step: Current training step
        
    Returns:
        TrainingMetrics with host-side values
    """
    # Convert JAX arrays to host values
    host_metrics = convert_jax_metrics_to_host(metrics)
    
    # Extract eJ stats
    eJ_stats = host_metrics.get("eJ_stats", {})
    
    # Map alias keys if needed (adapter names)
    loss_U_val = host_metrics.get("loss_U", host_metrics.get("loss_U_anchor", host_metrics.get("L_U", 0.0)))
    loss_Lk_val = host_metrics.get("loss_Lk", host_metrics.get("loss_Lk_anchor", host_metrics.get("L_Lk", 0.0)))
    loss_res_val = host_metrics.get("loss_residual", host_metrics.get("L_res", 0.0))
    u_rmse_val = host_metrics.get("U_RMSE", 0.0)
    lk_rmse_val = host_metrics.get("Lk_RMSE", 0.0)
    # Per-axis (if provided)
    u_rx = host_metrics.get("U_RMSE_X", 0.0)
    u_ry = host_metrics.get("U_RMSE_Y", 0.0)
    u_rz = host_metrics.get("U_RMSE_Z", 0.0)

    return TrainingMetrics(
        epoch=epoch,
        timestamp=time.time(),
        loss_total=host_metrics.get("loss_total", 0.0),
        loss_residual=loss_res_val,
        loss_U=loss_U_val,
        loss_Lk=loss_Lk_val,
        loss_barrier=host_metrics.get("loss_barrier", host_metrics.get("L_barrier", 0.0)),
        loss_monotonic=host_metrics.get("loss_monotonic", 0.0),
        eJ_mean=eJ_stats.get("mean", 0.0),
        eJ_std=eJ_stats.get("std", 0.0),
        eJ_min=eJ_stats.get("min", 0.0),
        eJ_max=eJ_stats.get("max", 0.0),
        eJ_violations=int(eJ_stats.get("violations", 0)),
        grad_norm=host_metrics.get("grad_norm", 0.0),
        grad_max=host_metrics.get("grad_max", 0.0),
        learning_rate=learning_rate,
        step=step,
        u_rmse=u_rmse_val,
        lk_rmse=lk_rmse_val,
        anchor_cov=float(host_metrics.get("anchor_cov", 0.0)),
        u_rmse_x=u_rx,
        u_rmse_y=u_ry,
        u_rmse_z=u_rz,
        u_skip_gate=host_metrics.get("u_skip_gate", 0.0),
        u_skip_gate_eff=host_metrics.get("u_skip_gate_eff", 0.0),
        gU=host_metrics.get("gU", 0.0),
        gLk=host_metrics.get("gLk", 0.0),
        gRes=host_metrics.get("gRes", 0.0),
        g_cos_U_Res=host_metrics.get("g_cos_U_Res", 0.0),
        g_cos_U_Lk=host_metrics.get("g_cos_U_Lk", 0.0),
        g_cos_Lk_Res=host_metrics.get("g_cos_Lk_Res", 0.0),
        g_signpos_U_Res=host_metrics.get("g_signpos_U_Res", 0.0),
        g_signpos_U_Lk=host_metrics.get("g_signpos_U_Lk", 0.0),
        g_signpos_Lk_Res=host_metrics.get("g_signpos_Lk_Res", 0.0),
        # Dynamic weight balancer diagnostics  
        dyn_ema_g_U=host_metrics.get("dyn_ema_g_U", 0.0),
        dyn_ema_g_Lk=host_metrics.get("dyn_ema_g_Lk", 0.0),
        dyn_ema_g_Res=host_metrics.get("dyn_ema_g_Res", 0.0),
        dyn_w_U=host_metrics.get("dyn_w_U", 0.0),
        dyn_w_Lk=host_metrics.get("dyn_w_Lk", 0.0),
        dyn_w_res=host_metrics.get("dyn_w_res", 0.0),
        dyn_protection_active=host_metrics.get("dyn_protection_active", 0.0),
        dyn_ramp_progress=host_metrics.get("dyn_ramp_progress", 0.0),
        # Effective pushing force (weight × gradient norm) - shows actual contribution to parameter updates
        dyn_effective_force_U=host_metrics.get("dyn_effective_force_U", 0.0),
        dyn_effective_force_Lk=host_metrics.get("dyn_effective_force_Lk", 0.0),
        dyn_effective_force_Res=host_metrics.get("dyn_effective_force_Res", 0.0),
        # Boundary warnings from dynamic weight system
        dyn_boundary_warnings=host_metrics.get("dyn_boundary_warnings", []),
        # Effective absolute weights (if provided)
        eff_w_U=host_metrics.get("eff_w_U", 0.0),
        eff_w_Lk=host_metrics.get("eff_w_Lk", 0.0),
        eff_w_res=host_metrics.get("eff_w_res", 0.0),
    )


# =============================================================================
# Training Monitor
# =============================================================================

class TrainingMonitor:
    """Comprehensive training monitor with logging, plotting, and early stopping."""
    
    def __init__(self, config: MonitoringConfig):
        self.config = config
        self.metrics_history: List[TrainingMetrics] = []
        self.val_metrics_history: List[TrainingMetrics] = []
        
        # Setup output directories
        self.run_dir = Path(config.output_dir) / config.experiment_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
        
        # Early stopping state
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.should_stop = False
        
        # Performance tracking
        self.start_time = time.time()
        self.epoch_times: deque = deque(maxlen=100)  # Track recent epoch times
        
        self.logger.info(f"Training monitor initialized: {self.run_dir}")
        self.logger.info(f"Config: {asdict(config)}")
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_file = self.run_dir / "training.log"
        
        # Create logger
        self.logger = logging.getLogger(f"nnfe_monitor_{self.config.experiment_name}")
        self.logger.setLevel(logging.INFO)
        
        # Remove existing handlers
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
        
        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        # Console to stdout (so SLURM .log captures normal training output)
        console_handler = logging.StreamHandler(stream=sys.stdout)
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def update(
        self,
        epoch: int,
        train_metrics: Dict[str, Any],
        learning_rate: float = 0.0,
        step: int = 0,
        val_metrics: Optional[Dict[str, Any]] = None,
        epoch_time: Optional[float] = None
    ) -> bool:
        """Update monitor with new metrics.
        
        Args:
            epoch: Current epoch number
            train_metrics: Training metrics from current epoch
            learning_rate: Current learning rate
            step: Current training step
            val_metrics: Optional validation metrics
            epoch_time: Time taken for this epoch (seconds)
            
        Returns:
            True if training should continue, False if early stopping triggered
        """
        # Track epoch timing
        if epoch_time is not None:
            self.epoch_times.append(epoch_time)
        
        # Extract training metrics
        train_metric_obj = extract_training_metrics(
            epoch, train_metrics, learning_rate, step
        )
        self.metrics_history.append(train_metric_obj)
        
        # Extract validation metrics if provided
        if val_metrics is not None:
            val_metric_obj = extract_training_metrics(epoch, val_metrics)
            val_metric_obj.val_loss = val_metric_obj.loss_total
            val_metric_obj.val_residual = val_metric_obj.loss_residual
            self.val_metrics_history.append(val_metric_obj)
        
        # Logging
        if epoch % self.config.log_every == 0:
            self._log_progress(epoch, train_metric_obj, val_metrics is not None)
        
        # Plotting
        if epoch % self.config.plot_every == 0 and epoch > 0:
            self._create_plots()
        
        # Save metrics
        if epoch % self.config.save_every == 0:
            self._save_metrics()
        
        # Early stopping check
        if self.config.patience > 0:
            metric_name = (self.config.early_stop_metric or "loss_total").lower()
            if metric_name == "u_rmse" and hasattr(train_metric_obj, "u_rmse"):
                value = float(train_metric_obj.u_rmse)
            else:
                value = float(train_metric_obj.loss_total)
            self._check_early_stopping(value)
        
        return not self.should_stop
    
    def _log_progress(self, epoch: int, metrics: TrainingMetrics, has_validation: bool):
        """Log training progress."""
        # Calculate ETA
        eta_str = "N/A"
        if len(self.epoch_times) > 0:
            avg_epoch_time = np.mean(self.epoch_times)
            # Assume we want to train to epoch 1000 as default
            remaining_epochs = max(0, 1000 - epoch)
            eta_seconds = remaining_epochs * avg_epoch_time
            eta_str = f"{eta_seconds:.1f}s"
        
        # Log main metrics
        self.logger.info(
            f"Epoch {epoch:4d} | "
            f"Loss: {metrics.loss_total:.6e} | "
            f"Residual: {metrics.loss_residual:.6e} | "
            f"eJ: {metrics.eJ_mean:.4f}±{metrics.eJ_std:.4f} | "
            f"LR: {metrics.learning_rate:.2e} | "
            f"ETA: {eta_str}"
        )
        
        # Log loss components if significant
        components = []
        if metrics.loss_U > 1e-12:
            components.append(f"U: {metrics.loss_U:.6e}")
        if metrics.loss_Lk > 1e-12:
            components.append(f"Lk: {metrics.loss_Lk:.6e}")
        if metrics.loss_barrier > 1e-12:
            components.append(f"Barrier: {metrics.loss_barrier:.6e}")
        if metrics.loss_monotonic > 1e-12:
            components.append(f"Mono: {metrics.loss_monotonic:.6e}")
        # Include grad norm (if tracked) for context
        if metrics.grad_norm is not None and metrics.grad_norm > 0:
            components.append(f"Grad: {metrics.grad_norm:.2e}")
        # Add RMSE readouts if present
        if metrics.u_rmse > 0:
            components.append(f"U_RMSE: {metrics.u_rmse:.6e}")
        if metrics.lk_rmse > 0:
            components.append(f"Lk_RMSE: {metrics.lk_rmse:.6e}")
        # Per-axis RMSE if available
        if (metrics.u_rmse_x > 0) or (metrics.u_rmse_y > 0) or (metrics.u_rmse_z > 0):
            components.append(
                f"U_RMSE_xyz: ({metrics.u_rmse_x:.2e},{metrics.u_rmse_y:.2e},{metrics.u_rmse_z:.2e})"
            )
        
        # Anchor coverage together with components
        if metrics.anchor_cov > 0:
            components.append(f"Cov: {metrics.anchor_cov:.1%}")
        if components:
            self.logger.info(f"         Components: {' | '.join(components)}")
        # Log GradEMA if available (monitoring only)
        try:
            if hasattr(metrics, 'grad_norm') and metrics.grad_norm > 0:
                if not hasattr(self, '_grad_ema'):
                    self._grad_ema = float(metrics.grad_norm)
                    self._grad_ema_beta = 0.9
                else:
                    self._grad_ema = self._grad_ema_beta * self._grad_ema + (1 - self._grad_ema_beta) * float(metrics.grad_norm)
                self.logger.info(f"         GradEMA: {self._grad_ema:.2e}")
        except Exception:
            pass

        # Log optional probes succinctly when present
        probe_parts = []
        if metrics.u_skip_gate > 0 or metrics.u_skip_gate_eff > 0:
            eff = metrics.u_skip_gate_eff if metrics.u_skip_gate_eff > 0 else metrics.u_skip_gate
            probe_parts.append(f"skip_gate: {metrics.u_skip_gate:.2e} (eff {eff:.2e})")
        if metrics.gU > 0 or metrics.gLk > 0 or metrics.gRes > 0:
            probe_parts.append(f"gU/Lk/Res: {metrics.gU:.2e}/{metrics.gLk:.2e}/{metrics.gRes:.2e}")
        if metrics.g_cos_U_Res or metrics.g_cos_U_Lk or metrics.g_cos_Lk_Res:
            probe_parts.append(
                f"cos(U,Res)={metrics.g_cos_U_Res:.2f} | cos(U,Lk)={metrics.g_cos_U_Lk:.2f} | cos(Lk,Res)={metrics.g_cos_Lk_Res:.2f}"
            )
        if metrics.g_signpos_U_Res or metrics.g_signpos_U_Lk or metrics.g_signpos_Lk_Res:
            probe_parts.append(
                f"sign+(U·Res)={metrics.g_signpos_U_Res:.2f} | sign+(U·Lk)={metrics.g_signpos_U_Lk:.2f} | sign+(Lk·Res)={metrics.g_signpos_Lk_Res:.2f}"
            )
        if probe_parts:
            self.logger.info(f"         Probe: {' | '.join(probe_parts)}")
        
        # Log dynamic weight balancer info if active
        dyn_parts = []
        if (metrics.dyn_w_U > 0 or metrics.dyn_w_Lk > 0 or metrics.dyn_w_res > 0):
            dyn_parts.append(f"w_U={metrics.dyn_w_U:.3f}")
            dyn_parts.append(f"w_Lk={metrics.dyn_w_Lk:.3f}")
            dyn_parts.append(f"w_res={metrics.dyn_w_res:.2e}")
            if metrics.dyn_ema_g_U > 0:
                dyn_parts.append(f"EMA_g: U={metrics.dyn_ema_g_U:.2e}, Lk={metrics.dyn_ema_g_Lk:.2e}, Res={metrics.dyn_ema_g_Res:.2e}")
                # Show effective pushing force (weight × gradient) - the actual contribution to parameter updates
                dyn_parts.append(f"Eff_force: U={metrics.dyn_effective_force_U:.3e}, Lk={metrics.dyn_effective_force_Lk:.3e}, Res={metrics.dyn_effective_force_Res:.3e}")
            if metrics.dyn_protection_active > 0:
                dyn_parts.append("PROTECTED")
            if metrics.dyn_ramp_progress > 0:
                dyn_parts.append(f"ramp={metrics.dyn_ramp_progress:.1%}")
        if dyn_parts:
            # Optionally append adjustment basis and shares if present
            try:
                if hasattr(metrics, 'dyn_adjust_basis') or ('dyn_adjust_basis' in getattr(metrics, '__dict__', {})):
                    basis = getattr(metrics, 'dyn_adjust_basis', 0.0)
                    bstr = 'eff' if basis >= 0.5 else 'raw'
                    qU = getattr(metrics, 'dyn_q_share_U', None)
                    qLk = getattr(metrics, 'dyn_q_share_Lk', None)
                    qR = getattr(metrics, 'dyn_q_share_Res', None)
                    tU = getattr(metrics, 'dyn_target_share_U', None)
                    tLk = getattr(metrics, 'dyn_target_share_Lk', None)
                    tR = getattr(metrics, 'dyn_target_share_Res', None)
                    if all(v is not None for v in (qU, qLk, qR, tU, tLk, tR)):
                        dyn_parts.append(f"basis={bstr} q=[{qU:.2f},{qLk:.2f},{qR:.2f}] target=[{tU:.2f},{tLk:.2f},{tR:.2f}]")
            except Exception:
                pass
            self.logger.info(f"         DynWeights: {' | '.join(dyn_parts)}")

        # Log effective absolute weights used this step, if available
        try:
            if (getattr(metrics, 'eff_w_U', 0.0) > 0) or (getattr(metrics, 'eff_w_Lk', 0.0) > 0) or (getattr(metrics, 'eff_w_res', 0.0) > 0):
                # Use scientific notation for potentially tiny physics weight
                eff_parts = [
                    f"U={metrics.eff_w_U:.3f}",
                    f"Lk={metrics.eff_w_Lk:.3f}",
                    f"Res={metrics.eff_w_res:.2e}",
                ]
                self.logger.info(f"         Eff_w: {' | '.join(eff_parts)}")
        except Exception:
            pass
        
        # Log dynamic weight boundary warnings if any
        if metrics.dyn_boundary_warnings:
            for warning in metrics.dyn_boundary_warnings:
                self.logger.warning(f"         ⚠️  Dynamic weight boundary: {warning}")
            # Add suggestion after all warnings
            self.logger.info("         💡 Consider adjusting bounds or target ratios in dynamic_weights config")
        
        # Log eJ violations if any
        if metrics.eJ_violations > 0:
            self.logger.warning(
                f"         eJ violations: {metrics.eJ_violations} elements "
                f"(range: [{metrics.eJ_min:.4f}, {metrics.eJ_max:.4f}])"
            )
    
    def _create_plots(self):
        """Create training progress plots."""
        if not self.metrics_history:
            return
        
        # Prepare data
        epochs = [m.epoch for m in self.metrics_history]
        
        # Downsample if too many points
        if len(epochs) > self.config.max_plot_points:
            step = len(epochs) // self.config.max_plot_points
            epochs = epochs[::step]
            history = self.metrics_history[::step]
        else:
            history = self.metrics_history
        
        # Create plots
        fig, axes = plt.subplots(2, 3, figsize=(self.config.plot_width, self.config.plot_height))
        fig.suptitle(f'Training Progress - {self.config.experiment_name}', fontsize=16)
        
        # Loss curves
        axes[0, 0].semilogy([m.epoch for m in history], [m.loss_total for m in history], 'b-', label='Total')
        axes[0, 0].semilogy([m.epoch for m in history], [m.loss_residual for m in history], 'r-', label='Residual')
        if any(m.val_loss for m in self.val_metrics_history if m.val_loss):
            val_epochs = [m.epoch for m in self.val_metrics_history if m.val_loss]
            val_losses = [m.val_loss for m in self.val_metrics_history if m.val_loss]
            axes[0, 0].semilogy(val_epochs, val_losses, 'g--', label='Val Total')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Loss components
        axes[0, 1].semilogy([m.epoch for m in history], [max(1e-10, m.loss_U) for m in history], label='U Loss')
        axes[0, 1].semilogy([m.epoch for m in history], [max(1e-10, m.loss_Lk) for m in history], label='Lk Loss')
        axes[0, 1].semilogy([m.epoch for m in history], [max(1e-10, m.loss_barrier) for m in history], label='Barrier')
        axes[0, 1].semilogy([m.epoch for m in history], [max(1e-10, m.loss_monotonic) for m in history], label='Monotonic')
        axes[0, 1].set_title('Loss Components')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # eJ statistics
        axes[0, 2].plot([m.epoch for m in history], [m.eJ_mean for m in history], 'b-', label='Mean')
        axes[0, 2].fill_between(
            [m.epoch for m in history],
            [m.eJ_mean - m.eJ_std for m in history],
            [m.eJ_mean + m.eJ_std for m in history],
            alpha=0.3, color='blue', label='±1 std'
        )
        axes[0, 2].plot([m.epoch for m in history], [m.eJ_min for m in history], 'r-', alpha=0.7, label='Min')
        axes[0, 2].plot([m.epoch for m in history], [m.eJ_max for m in history], 'g-', alpha=0.7, label='Max')
        axes[0, 2].axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='Reference')
        axes[0, 2].set_title('Element Dilatation (eJ)')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('eJ')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # eJ violations
        axes[1, 0].plot([m.epoch for m in history], [m.eJ_violations for m in history], 'r-')
        axes[1, 0].set_title('eJ Violations')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Number of Elements')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Gradient norms
        if any(m.grad_norm > 0 for m in history):
            axes[1, 1].semilogy([m.epoch for m in history], [max(1e-10, m.grad_norm) for m in history], 'b-', label='Norm')
            axes[1, 1].semilogy([m.epoch for m in history], [max(1e-10, m.grad_max) for m in history], 'r-', label='Max')
            axes[1, 1].set_title('Gradient Statistics')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Gradient')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'Gradient tracking disabled', ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Gradient Statistics')
        
        # Learning rate
        axes[1, 2].plot([m.epoch for m in history], [m.learning_rate for m in history], 'g-')
        axes[1, 2].set_title('Learning Rate')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Learning Rate')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.run_dir / f"training_progress_epoch_{epochs[-1]:06d}.png"
        plt.savefig(plot_path, dpi=self.config.plot_dpi, bbox_inches='tight')
        plt.close()
        
        # Also save latest plot with fixed name for easy viewing
        latest_plot_path = self.run_dir / "latest_progress.png"
        fig.savefig(latest_plot_path, dpi=self.config.plot_dpi, bbox_inches='tight')
        plt.close()
    
    def _convert_to_python_float(self, obj):
        """Convert JAX/NumPy arrays and scalars to Python floats."""
        if isinstance(obj, (jnp.ndarray, np.ndarray)):
            return float(obj)
        elif hasattr(obj, 'item'):  # NumPy scalar
            return float(obj.item())
        elif isinstance(obj, (int, float)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: self._convert_to_python_float(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_python_float(item) for item in obj]
        else:
            return obj

    def _save_metrics(self):
        """Save metrics to JSON file."""
        # Convert metrics to dict and ensure all numbers are Python floats
        training_metrics_dict = []
        for m in self.metrics_history:
            metric_dict = asdict(m)
            metric_dict = self._convert_to_python_float(metric_dict)
            training_metrics_dict.append(metric_dict)
        
        val_metrics_dict = []
        for m in self.val_metrics_history:
            metric_dict = asdict(m)
            metric_dict = self._convert_to_python_float(metric_dict)
            val_metrics_dict.append(metric_dict)
        
        metrics_data = {
            "config": self._convert_to_python_float(asdict(self.config)),
            "training_metrics": training_metrics_dict,
            "validation_metrics": val_metrics_dict,
            "summary": {
                "total_epochs": len(self.metrics_history),
                "total_time": time.time() - self.start_time,
                "best_loss": float(min(m.loss_total for m in self.metrics_history)) if self.metrics_history else float('inf'),
                "final_loss": float(self.metrics_history[-1].loss_total) if self.metrics_history else float('inf'),
            }
        }
        
        metrics_file = self.run_dir / "metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump(metrics_data, f, indent=2, cls=HighPrecisionEncoder)
    
    def _check_early_stopping(self, current_loss: float):
        """Check if training should stop early."""
        if current_loss < self.best_loss - self.config.min_delta:
            self.best_loss = current_loss
            self.patience_counter = 0
        else:
            self.patience_counter += 1
            
        if self.patience_counter >= self.config.patience:
            self.logger.info(
                f"Early stopping triggered after {self.patience_counter} epochs "
                f"without improvement (min_delta={self.config.min_delta})"
            )
            self.should_stop = True
    
    def finalize(self):
        """Finalize monitoring - save final metrics and plots."""
        self._save_metrics()
        if self.metrics_history:
            self._create_plots()
        
        total_time = time.time() - self.start_time
        final_loss = self.metrics_history[-1].loss_total if self.metrics_history else float('inf')
        # Compute best loss from history even if early stopping is disabled
        hist_best = (
            min(m.loss_total for m in self.metrics_history)
            if self.metrics_history
            else float('inf')
        )
        # Keep internal best_loss in sync if it was never updated
        if not np.isfinite(self.best_loss) or hist_best < self.best_loss:
            self.best_loss = hist_best

        self.logger.info(f"Training completed!")
        self.logger.info(f"Total time: {total_time:.1f}s")
        self.logger.info(f"Total epochs: {len(self.metrics_history)}")
        self.logger.info(f"Best loss: {self.best_loss:.6f}")
        self.logger.info(f"Final loss: {final_loss:.6f}")


# =============================================================================
# Utility Functions
# =============================================================================

def create_run_name(base_name: str = "nnfe", timestamp: bool = True) -> str:
    """Create a unique run name for experiments."""
    if timestamp:
        time_str = time.strftime("%Y%m%d_%H%M%S")
        return f"{base_name}_{time_str}"
    return base_name


def load_metrics_from_file(metrics_file: str) -> Dict[str, Any]:
    """Load training metrics from JSON file."""
    with open(metrics_file, 'r') as f:
        return json.load(f)


def compare_runs(run_dirs: List[str], metric: str = "loss_total") -> plt.Figure:
    """Compare training runs by plotting specified metric."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for run_dir in run_dirs:
        metrics_file = Path(run_dir) / "metrics.json"
        if not metrics_file.exists():
            continue
            
        data = load_metrics_from_file(str(metrics_file))
        training_metrics = data["training_metrics"]
        
        epochs = [m["epoch"] for m in training_metrics]
        values = [m.get(metric, 0) for m in training_metrics]
        
        run_name = Path(run_dir).name
        ax.semilogy(epochs, values, label=run_name)
    
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric)
    ax.set_title(f"Training Comparison: {metric}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig
