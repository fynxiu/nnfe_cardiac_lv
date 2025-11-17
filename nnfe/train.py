#!/usr/bin/env python3
"""
NNFE Training Script following Motiwale et al. 2024 approach.

Physics-informed neural network training for finite element problems using pure
virtual work principle without FEM supervision.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import pickle
import re
import sys
from collections import deque
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

# Check for CUDA support and force CPU only if CUDA is not available - MUST be before JAX import
try:
    import subprocess
    result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
    cuda_available = result.returncode == 0
except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
    cuda_available = False

if not cuda_available:
    # Force JAX to use CPU to avoid M3 GPU compatibility issues
    os.environ["JAX_PLATFORMS"] = "cpu"
    print("🖥️  No CUDA detected, using CPU for training")
else:
    print("🚀 CUDA detected, using GPU for training")
from jax import config as jax_config
jax_config.update("jax_enable_x64", True)

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax.training import train_state

# Add parent directory to path for imports
if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from physics_jax_native import residual_loss_native_penalty_only
from feb_util import ReferenceData
from nnfe.providers import ListProvider, DataSample, LogPressureStats
from nnfe.pressure_transform import PressureTransform
from nnfe.logging_utils import TrainingLogger, extract_j_statistics

if os.getenv("WAIT_FOR_DEBUG") == "1":
    import debugpy
    debugpy.listen(("0.0.0.0", 5678))   # 或 ("localhost", 5678)
    print("Waiting for debug client on port 5678 ...")
    debugpy.wait_for_client()


@dataclass
class TrainingConfig:
    """Training configuration."""
    pressures: str = "0.001,0.01,0.1,1.0,10.0,20.0"
    pressure_scale: str = "manual"
    pressure_range: str = "0.001,20.0,20"
    pressure_mode: str = "log_normalized"  # "log_normalized" or "raw"
    nn_input_mode: str = "pressure_only"  # "coord_and_pressure" or "pressure_only"
    nn_architecture: str = "global"  # "per_node" or "global"
    steps: int = 500000
    batch_size: Optional[int] = 0  # 0 or None means use all samples
    lr_init: float = 3e-5
    lr_final: float = 1e-7
    lr_schedule: str = "exponential"  # "exponential", "linear", "step_drop", "cosine", "manual_warmup"
    lr_drop_step: Optional[int] = None  # For step_drop schedule
    lr_warmup_steps: int = 1000  # Steps for warmup in manual_warmup schedule
    lr_mid: float = 1e-5  # Mid learning rate for manual_warmup schedule
    lr_plateau_end: int = 120000  # End of plateau in manual_warmup schedule
    layers: int = 6
    width: int = 256
    activation: str = "elu"
    l2_reg: float = 1e-5
    seed: int = 42
    log_interval: int = 100
    ckpt_dir: str = ""  # Auto-generated based on timestamp
    save_every: int = 5000
    resume: bool = False
    reset_optimizer: bool = False  # Reset optimizer state on resume
    override_lr_init: Optional[float] = None  # Override learning rate on resume
    checkpoint_path: Optional[str] = None  # Specific checkpoint file to resume from
    weight_high_p: Optional[str] = None  # Format: "p>=10:2.0"
    debug_level: int = 0  # 0=none, 1, 2, 3=most verbose
    grad_clip: float = 0.1  # Increased to allow natural gradient flow
    optimizer: str = "adam" # "adam", "adamw", "sgd", "rmsprop", "adagrad", or "adabelief"
    weight_decay: float = 0.0 # Only used if optimizer is "adamw"
    sgd_momentum: float = 0.0 # Only used if optimizer is "sgd"
    residual_normalize: bool = True
    residual_area_floor: float = 0.0  # 0 -> auto compute from surface area
    residual_force_scale: float = 0.0  # 0 -> auto compute using area * max pressure
    preview_pressure: Optional[float] = None
    feb_mesh_path: str = "data/1x16x10/p2_1x16x10.feb"
    e_scale: float = 1.0
    g_scale: float = 1.0


# DataSample and LogPressureStats are now imported from providers


def _determine_model_dimensions(config: TrainingConfig, node_count: int) -> Tuple[int, int]:
    """Compute input and output dimensions for the neural network."""

    if node_count <= 0:
        raise ValueError("node_count must be positive")

    arch = config.nn_architecture.lower()
    input_mode = config.nn_input_mode.lower()

    if arch == "per_node":
        if input_mode == "pressure_only":
            input_dim = 1
        elif input_mode == "coord_and_pressure":
            input_dim = 4  # 3 coordinates + 1 pressure
        else:
            raise ValueError(f"Unknown nn_input_mode: {config.nn_input_mode}")
        output_dim = 3
    elif arch == "global":
        if input_mode != "pressure_only":
            raise ValueError("Global architecture currently supports only 'pressure_only' nn_input_mode")
        input_dim = 1
        output_dim = node_count * 3
    else:
        raise ValueError(f"Unknown nn_architecture: {config.nn_architecture}")

    return input_dim, output_dim


def _get_git_commit_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


class MLP(nn.Module):
    """Multi-layer perceptron with zero displacement initialization."""

    layers: int
    width: int
    out_dim: int
    activation: str = "elu"

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        if self.activation == "elu":
            act_fn = nn.elu
        elif self.activation == "relu":
            act_fn = nn.relu
        elif self.activation == "tanh":
            act_fn = nn.tanh
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

        for i in range(self.layers):
            x = nn.Dense(
                self.width,
                dtype=jnp.float64,
                param_dtype=jnp.float64,
                kernel_init=nn.initializers.lecun_normal(),
                bias_init=nn.initializers.zeros,
                name=f"dense_{i}",
            )(x)
            x = act_fn(x)

        x = nn.Dense(
            self.out_dim,
            dtype=jnp.float64,
            param_dtype=jnp.float64,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            name="final_dense",
        )(x)

        return x


# File parsing functions removed - now using ListProvider


# File-based loading functions removed - now using ListProvider


def apply_pressure_weights(samples: List[DataSample], weight_spec: Optional[str]) -> None:
    """Apply pressure-based weighting to samples."""
    if weight_spec is None:
        return

    # Parse weight specification: "p>=10:2.0"
    match = re.match(r'p([><=]+)([0-9]*\.?[0-9]+):([0-9]*\.?[0-9]+)', weight_spec)
    if not match:
        print(f"Warning: Invalid weight specification: {weight_spec}")
        return

    op, threshold_str, weight_str = match.groups()
    threshold = float(threshold_str)
    weight = float(weight_str)

    for sample in samples:
        if op == ">=" and sample.pressure >= threshold:
            sample.weight = weight
        elif op == ">" and sample.pressure > threshold:
            sample.weight = weight
        elif op == "<=" and sample.pressure <= threshold:
            sample.weight = weight
        elif op == "<" and sample.pressure < threshold:
            sample.weight = weight
        elif op == "==" and abs(sample.pressure - threshold) < 1e-10:
            sample.weight = weight

    print(f"Applied pressure weighting: {weight_spec}")


# File loading functions removed - now using pure penalty method without ep files


def create_batch_iterator(samples: List[DataSample],
                         batch_size: Optional[int],
                         rng_key: jax.random.PRNGKey,
                         num_buckets: int = 8) -> Iterator[List[DataSample]]:
    """Create batch iterator that stratifies sampling over log-pressure buckets."""

    n_samples = len(samples)
    if n_samples == 0:
        raise ValueError("No samples available for batching.")

    log_vals = np.array([np.log10(s.pressure) for s in samples], dtype=np.float64)
    all_indices_np = np.arange(n_samples, dtype=np.int32)

    if np.allclose(log_vals.max(), log_vals.min()):
        bucket_arrays_np = [all_indices_np]
    else:
        bucket_edges = np.linspace(log_vals.min(), log_vals.max(), num_buckets + 1)
        bucket_arrays_np = []
        for i in range(num_buckets):
            low = bucket_edges[i]
            high = bucket_edges[i + 1]
            if i < num_buckets - 1:
                mask = (log_vals >= low) & (log_vals < high)
            else:
                mask = (log_vals >= low) & (log_vals <= high)
            idxs = np.where(mask)[0]
            if idxs.size > 0:
                bucket_arrays_np.append(idxs.astype(np.int32))
        if not bucket_arrays_np:
            bucket_arrays_np = [all_indices_np]

    bucket_count = len(bucket_arrays_np)
    # Handle batch_size=0 or None (full batch) case
    effective_batch_size = batch_size if batch_size is not None and batch_size > 0 else n_samples
    counts = np.full(bucket_count, effective_batch_size // bucket_count, dtype=int)
    counts[: effective_batch_size % bucket_count] += 1

    key_box = [rng_key]
    offset_box = [0]

    def iterator() -> Iterator[List[DataSample]]:
        while True:
            if batch_size is None or batch_size == 0 or batch_size >= n_samples:
                # Always yield the full dataset as one batch
                yield samples
                continue
            rolled_counts = np.roll(counts, offset_box[0]) if bucket_count > 1 else counts
            offset_box[0] = (offset_box[0] + 1) % bucket_count

            selections_np: List[np.ndarray] = []
            for bucket_np, take in zip(bucket_arrays_np, rolled_counts):
                if take <= 0:
                    continue
                pool = bucket_np if bucket_np.size > 0 else all_indices_np
                replace = pool.size < take
                key_box[0], subkey = jax.random.split(key_box[0])
                chosen = np.array(
                    jax.random.choice(
                        subkey, jnp.asarray(pool, dtype=jnp.int32), shape=(take,), replace=replace
                    )
                )
                selections_np.append(chosen.astype(np.int32))

            if not selections_np:
                key_box[0], subkey = jax.random.split(key_box[0])
                indices = np.array(
                    jax.random.choice(
                        subkey, jnp.asarray(all_indices_np, dtype=jnp.int32), shape=(batch_size,), replace=True
                    )
                ).astype(np.int32)
                yield [samples[int(i)] for i in indices]
                continue

            concat = np.concatenate(selections_np, axis=0)
            key_box[0], subkey = jax.random.split(key_box[0])
            permuted = np.array(jax.random.permutation(subkey, jnp.asarray(concat, dtype=jnp.int32))).astype(np.int32)

            if permuted.size < batch_size:
                deficit = batch_size - permuted.size
                key_box[0], subkey = jax.random.split(key_box[0])
                supplement = np.array(
                    jax.random.choice(
                        subkey, jnp.asarray(all_indices_np, dtype=jnp.int32), shape=(deficit,), replace=True
                    )
                ).astype(np.int32)
                indices = np.concatenate([permuted, supplement], axis=0)
            else:
                indices = permuted[:batch_size]

            yield [samples[int(i)] for i in indices]

    return iterator()


def create_lr_schedule(lr_init: float, lr_final: float, total_steps: int,
                      schedule_type: str = "exponential", drop_step: Optional[int] = None,
                      warmup_steps: int = 1000, lr_mid: float = 1e-5,
                      plateau_end: int = 120000) -> optax.Schedule:
    """Create learning rate schedule with multiple strategies.

    Args:
        lr_init: Initial learning rate
        lr_final: Final learning rate
        total_steps: Total training steps
        schedule_type: Type of schedule ("exponential", "linear", "step_drop", "cosine", "manual_warmup")
        drop_step: For "step_drop", the step at which to drop to lr_final
        warmup_steps: Steps for warmup in manual_warmup schedule
        lr_mid: Mid learning rate for manual_warmup schedule
        plateau_end: End of plateau in manual_warmup schedule

    Returns:
        Learning rate schedule function
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be > 0")

    if schedule_type == "manual_warmup":
        # Manual warmup schedule: warm-up -> plateau -> decay
        def manual_schedule(step):
            step = jnp.asarray(step, dtype=jnp.float64)
            # Warmup: linear from lr_init to lr_mid over warmup_steps
            lr = jnp.where(step < warmup_steps,
                          lr_init + (lr_mid - lr_init) * step / warmup_steps,
                          lr_mid)
            # Decay: linear from lr_mid to lr_final after plateau_end
            lr = jnp.where(step >= plateau_end,
                          lr_mid + (lr_final - lr_mid) * (step - plateau_end) / (total_steps - plateau_end),
                          lr)
            return lr
        return manual_schedule

    elif schedule_type == "exponential":
        # Original exponential decay
        ratio = lr_final / lr_init
        def schedule(step):
            step = jnp.asarray(step, dtype=jnp.float64)
            progress = step / float(total_steps)
            return jnp.asarray(lr_init, dtype=jnp.float64) * jnp.power(jnp.asarray(ratio, dtype=jnp.float64), progress)
        return schedule

    elif schedule_type == "linear":
        # Linear decay
        def schedule(step):
            step = jnp.asarray(step, dtype=jnp.float64)
            progress = jnp.minimum(step / float(total_steps), 1.0)
            return jnp.asarray(lr_init, dtype=jnp.float64) * (1.0 - progress) + jnp.asarray(lr_final, dtype=jnp.float64) * progress
        return schedule

    elif schedule_type == "step_drop":
        # Step drop at specific step
        if drop_step is None:
            drop_step = total_steps // 2  # Default to halfway
        def schedule(step):
            step = jnp.asarray(step, dtype=jnp.float64)
            return jnp.where(step < drop_step,
                           jnp.asarray(lr_init, dtype=jnp.float64),
                           jnp.asarray(lr_final, dtype=jnp.float64))
        return schedule

    elif schedule_type == "cosine":
        # Cosine annealing with optional stop step
        def schedule(step):
            step = jnp.asarray(step, dtype=jnp.float64)
            # If a drop/stop step is provided, run cosine only up to that step,
            # then clamp to lr_final afterwards. Otherwise, use total_steps as before.
            stop_step = float(drop_step) if (drop_step is not None and drop_step > 0) else float(total_steps)
            # progress in [0, 1]
            progress = jnp.minimum(step / stop_step, 1.0)
            cosine_factor = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
            lr_cos = jnp.asarray(lr_final, dtype=jnp.float64) + \
                     (jnp.asarray(lr_init, dtype=jnp.float64) - jnp.asarray(lr_final, dtype=jnp.float64)) * cosine_factor
            # If we stopped early, hold at lr_final after stop_step
            return jnp.where(step <= stop_step, lr_cos, jnp.asarray(lr_final, dtype=jnp.float64))
        return schedule

    else:
        raise ValueError(f"Unknown schedule_type: {schedule_type}. Supported: 'exponential', 'linear', 'step_drop', 'cosine', 'manual_warmup'")


def create_train_state(config: TrainingConfig,
                      rng_key: jax.random.PRNGKey,
                      node_count: int) -> train_state.TrainState:
    """Create initial training state."""
    input_dim, output_dim = _determine_model_dimensions(config, node_count)

    model = MLP(
        layers=config.layers,
        width=config.width,
        out_dim=output_dim,
        activation=config.activation,
    )

    # Initialize with dummy input
    dummy_input = jnp.zeros((1, input_dim), dtype=jnp.float64)
    params = model.init(rng_key, dummy_input)

    # Create learning rate schedule
    lr_schedule = create_lr_schedule(config.lr_init, config.lr_final, config.steps,
                                   config.lr_schedule, config.lr_drop_step,
                                   config.lr_warmup_steps, config.lr_mid, config.lr_plateau_end)
    transforms = []
    opt_name = str(config.optimizer).lower()
    if opt_name == "adam":
        transforms.append(optax.scale_by_adam())
    elif opt_name == "adamw":
        transforms.append(optax.scale_by_adam())
        if config.weight_decay:
            transforms.append(optax.add_decayed_weights(config.weight_decay))
    elif opt_name == "sgd":
        if config.sgd_momentum:
            transforms.append(optax.trace(decay=config.sgd_momentum, nesterov=False))
    elif opt_name == "rmsprop":
        transforms.append(optax.scale_by_rms(decay=0.95, eps=1e-8))
    elif opt_name == "adagrad":
        transforms.append(optax.scale_by_adagrad(initial_accumulator_value=1e-6, eps=1e-10))
    elif opt_name == "adabelief":
        transforms.append(optax.scale_by_belief(eps=1e-12))
    else:
        raise ValueError(
            f"Unknown optimizer '{config.optimizer}'. Use 'adam', 'adamw', 'sgd', 'rmsprop', 'adagrad', or 'adabelief'."
        )

    if not transforms:
        transforms.append(optax.identity())

    if config.grad_clip and config.grad_clip > 0:
        transforms.insert(0, optax.clip_by_global_norm(config.grad_clip))

    transforms.append(optax.scale_by_schedule(lr_schedule))
    transforms.append(optax.scale(-1.0))

    optimizer = optax.chain(*transforms)

    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer
    )

def compute_batch_loss(params: Dict[str, Any],
                      apply_fn: Any,
                      batch_data: Dict[str, Any],
                      nn_input_mode: str = "coord_and_pressure",
                      nn_architecture: str = "per_node",
                      normalize_residual: bool = True) -> Tuple[float, Dict[str, float]]:
    """Compute loss for a batch using pure penalty method."""
    # Extract batch data
    p_inputs = batch_data["p_inputs"]  # (B, 1)
    weights = batch_data["weights"]  # (B,)
    pressures = batch_data["pressures"]  # (B,)
    static_data = batch_data["static_data"]
    X_ref = batch_data["X_ref"]
    X_ref_norm = batch_data["X_ref_norm"]
    material_params = batch_data["material_params"]
    fixed_mask = batch_data["fixed_mask"]
    l2_reg = batch_data["l2_reg"]

    batch_size = p_inputs.shape[0]
    node_count = X_ref.shape[0]

    arch = nn_architecture.lower()

    if arch == "per_node":
        def build_node_inputs(p_scalar: jnp.ndarray) -> jnp.ndarray:
            if nn_input_mode == "pressure_only":
                return jnp.full((node_count, 1), p_scalar, dtype=jnp.float64)
            elif nn_input_mode == "coord_and_pressure":
                p_column = jnp.full((node_count, 1), p_scalar, dtype=jnp.float64)
                return jnp.concatenate([X_ref_norm, p_column], axis=1)
            else:
                raise ValueError(f"Unknown nn_input_mode: {nn_input_mode}")

        node_inputs = jax.vmap(build_node_inputs)(jnp.squeeze(p_inputs, axis=-1))
        input_dim = node_inputs.shape[-1]
        node_inputs_flat = node_inputs.reshape(batch_size * node_count, input_dim)

        U_pred_flat = apply_fn(params, node_inputs_flat)
        U_pred = U_pred_flat.reshape(batch_size, node_count, 3)

    elif arch == "global":
        # Global model maps pressure scalars directly to flattened displacement fields
        if nn_input_mode != "pressure_only":
            raise ValueError("Global architecture expects nn_input_mode='pressure_only'")

        U_pred_flat = apply_fn(params, p_inputs)
        if U_pred_flat.ndim == 1:
            U_pred_flat = U_pred_flat[None, :]
        U_pred = U_pred_flat.reshape(batch_size, node_count, 3)
    else:
        raise ValueError(f"Unknown nn_architecture: {nn_architecture}")

    # Get loss scale factor from batch_data if available

    def residual_fn(U_sample, p_ext_sample):
        loss, aux = residual_loss_native_penalty_only(
            static=static_data,
            X_ref=X_ref,
            U=U_sample,
            p_ext=p_ext_sample,
            params=material_params,
            fixed_mask=fixed_mask,
            normalize=normalize_residual,
        )
        return loss, aux


    mask_free = (~fixed_mask).astype(jnp.float64)[:, None]   # (N,1)
    mask_fix  = (fixed_mask.astype(jnp.float64))[:, None]    # (N,1)
    Ub = jnp.zeros_like(U_pred)
    U_eff = U_pred * mask_free + jax.lax.stop_gradient(Ub) * mask_fix

    # Get both losses and aux data
    losses_and_aux = jax.vmap(residual_fn)(U_eff, pressures)
    residual_losses = losses_and_aux[0]  # Extract losses
    aux_data_batch = losses_and_aux[1]   # Extract aux data

    weighted_losses = residual_losses * weights
    total_weight = jnp.sum(weights)
    weighted_sum = jnp.sum(weighted_losses)
    avg_residual_loss = weighted_sum / jnp.maximum(total_weight, 1e-12)

    # Aggregate J statistics across batch (using the first sample as representative)
    j_min = aux_data_batch["J_min"][0] if "J_min" in aux_data_batch else jnp.nan
    j_max = aux_data_batch["J_max"][0] if "J_max" in aux_data_batch else jnp.nan
    mean_abs_log_j = aux_data_batch["mean_abs_log_J"][0] if "mean_abs_log_J" in aux_data_batch else jnp.nan

    leaves = [jnp.ravel(p) for p in jax.tree_util.tree_leaves(params)]
    if leaves:
        flattened = jnp.concatenate(leaves)
        l2_loss_total = jnp.mean(flattened ** 2) * l2_reg
    else:
        l2_loss_total = jnp.asarray(0.0, dtype=jnp.float64)

    total_loss = avg_residual_loss + l2_loss_total

    metrics = {
        "loss_total": total_loss,
        "loss_residual": avg_residual_loss,
        "loss_l2": l2_loss_total,
        "residual_min": jnp.min(residual_losses),
        "residual_max": jnp.max(residual_losses),
        "residual_mean": jnp.mean(residual_losses),
        # J statistics for stability monitoring
        "J_min": j_min,
        "J_max": j_max,
        "mean_abs_log_J": mean_abs_log_j,
    }

    return total_loss, metrics

def train_step_jit_factory(nn_input_mode: str, nn_architecture: str, normalize_residual: bool):
    """Factory to create JIT-compiled training step with captured nn_input_mode."""
    @jax.jit
    def train_step_jit(state: train_state.TrainState,
                       batch_data: Dict[str, Any]) -> Tuple[train_state.TrainState, Dict[str, float]]:
        """JIT-compiled training step for cached data (no file I/O)."""

        def loss_fn(params):
            return compute_batch_loss(
                params=params,
                apply_fn=state.apply_fn,
                batch_data=batch_data,
                nn_input_mode=nn_input_mode,
                nn_architecture=nn_architecture,
                normalize_residual=normalize_residual,
            )

        params = state.params
        opt_state = state.opt_state

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)

        # Gradient norm before any processing (raw gradients)
        grad_norm_raw = optax.global_norm(grads)

        transforms = getattr(state.tx, "inner", ())
        updates = grads
        grad_norm_pre_clip_stage = None

        if transforms:
            # Ensure iterable of states matches transforms
            opt_state_inner = opt_state if isinstance(opt_state, (tuple, list)) else (opt_state,)
            new_states: List[Any] = []
            for idx, transform in enumerate(transforms):
                if hasattr(transform, "max_norm"):
                    grad_norm_pre_clip_stage = optax.global_norm(updates)
                state_slice = opt_state_inner[idx] if idx < len(opt_state_inner) else optax.EmptyState()
                updates, new_state = transform.update(updates, state_slice, params)
                new_states.append(new_state)
            new_opt_state = tuple(new_states)
        else:
            updates, new_opt_state = state.tx.update(updates, opt_state, params)

        grad_norm_final = optax.global_norm(updates)

        if grad_norm_pre_clip_stage is None:
            grad_norm_pre_clip_stage = grad_norm_final

        gradient_clipped = (grad_norm_pre_clip_stage - grad_norm_final) > (1e-6 * grad_norm_pre_clip_stage)

        new_params = optax.apply_updates(params, updates)
        state = state.replace(
            step=state.step + 1,
            params=new_params,
            opt_state=new_opt_state,
        )

        # Add comprehensive gradient diagnostics to metrics
        metrics["grad_norm_raw"] = grad_norm_raw  # Original gradients
        metrics["grad_norm_clipped_only"] = grad_norm_pre_clip_stage  # After Adam, before clipping
        metrics["grad_norm_pre_clip_stage"] = grad_norm_pre_clip_stage
        metrics["grad_norm_final"] = grad_norm_final  # After full optimizer chain
        metrics["gradient_clipped"] = gradient_clipped

        # Maintain backward compatibility
        metrics["grad_norm_pre_clip"] = grad_norm_raw
        metrics["grad_norm_post_clip"] = grad_norm_final
        metrics["grad_norm"] = grad_norm_final

        return state, metrics

    return train_step_jit


def prepare_batch_data(batch: List[DataSample],
                      static_data: Dict[str, Any],
                      X_ref: jnp.ndarray,
                      X_ref_norm: jnp.ndarray,
                      material_params: Dict[str, Any],
                      fixed_mask: jnp.ndarray,
                      l2_reg: float,
                      pressure_transform: PressureTransform) -> Dict[str, Any]:
    """Prepare batch data for pure penalty method (no ep files needed)."""
    p_inputs: List[jnp.ndarray] = []
    weights: List[float] = []
    pressures: List[float] = []

    for sample in batch:
        # Use pressure transformer for consistent transformation
        p_transformed = pressure_transform.transform(sample.pressure)
        p_input = jnp.array([[p_transformed]], dtype=jnp.float64)

        p_inputs.append(p_input)
        weights.append(sample.weight)
        pressures.append(sample.pressure)

    p_inputs_arr = jnp.concatenate(p_inputs, axis=0)
    weights_arr = jnp.asarray(weights, dtype=jnp.float64)
    pressures_arr = jnp.asarray(pressures, dtype=jnp.float64)

    return {
        "p_inputs": p_inputs_arr,
        "weights": weights_arr,
        "pressures": pressures_arr,
        "static_data": static_data,
        "X_ref": X_ref,
        "X_ref_norm": X_ref_norm,
        "material_params": material_params,
        "fixed_mask": fixed_mask,
        "l2_reg": jnp.asarray(l2_reg, dtype=jnp.float64),
    }


def save_checkpoint(state: train_state.TrainState,
                   step: int,
                   rng_key: jax.random.PRNGKey,
                   ckpt_dir: str,
                   logger: Optional[TrainingLogger] = None) -> str:
    """Save training checkpoint.

    Returns:
        Path to saved checkpoint file
    """
    os.makedirs(ckpt_dir, exist_ok=True)

    checkpoint = {
        "params": state.params,
        "opt_state": state.opt_state,
        "step": step,
        "rng_key": rng_key,
    }

    ckpt_path = os.path.join(ckpt_dir, f"checkpoint_step_{step:06d}.pkl")
    with open(ckpt_path, "wb") as f:
        pickle.dump(checkpoint, f)

    if logger:
        logger.log_checkpoint(step, ckpt_path)
    else:
        print(f"Saved checkpoint: {ckpt_path}")

    return ckpt_path


def load_checkpoint(ckpt_dir_or_path: str, specific_checkpoint: Optional[str] = None) -> Optional[Tuple[Dict[str, Any], Any, int, jax.random.PRNGKey]]:
    """Load checkpoint from directory or specific file.

    Args:
        ckpt_dir_or_path: Directory containing checkpoints OR path to specific checkpoint file
        specific_checkpoint: Optional specific checkpoint filename (only used if ckpt_dir_or_path is a directory)

    Returns:
        Tuple of (params, opt_state, step, rng_key) or None if no checkpoint found
    """
    # Case 1: Direct checkpoint file path provided
    if ckpt_dir_or_path.endswith('.pkl') and os.path.isfile(ckpt_dir_or_path):
        checkpoint_path = ckpt_dir_or_path

    # Case 2: Directory provided
    elif os.path.isdir(ckpt_dir_or_path):
        if specific_checkpoint:
            # Load specific checkpoint from directory
            checkpoint_path = os.path.join(ckpt_dir_or_path, specific_checkpoint)
            if not os.path.exists(checkpoint_path):
                print(f"Specific checkpoint not found: {checkpoint_path}")
                return None
        else:
            # Load latest checkpoint from directory (original behavior)
            ckpt_files = glob.glob(os.path.join(ckpt_dir_or_path, "checkpoint_step_*.pkl"))
            if not ckpt_files:
                print(f"No checkpoint files found in directory: {ckpt_dir_or_path}")
                return None
            checkpoint_path = max(ckpt_files, key=lambda x: int(re.search(r'step_(\d+)', x).group(1)))

    else:
        print(f"Invalid checkpoint path: {ckpt_dir_or_path}")
        return None

    try:
        with open(checkpoint_path, "rb") as f:
            checkpoint = pickle.load(f)

        print(f"✅ Loaded checkpoint: {checkpoint_path}")
        return checkpoint["params"], checkpoint["opt_state"], checkpoint["step"], checkpoint["rng_key"]

    except Exception as e:
        print(f"❌ Error loading checkpoint {checkpoint_path}: {e}")
        return None


def setup_static_data(
    mesh_path: str,
    config: Optional[TrainingConfig] = None,
) -> Tuple[Dict[str, Any], jnp.ndarray, jnp.ndarray, Dict[str, Any], jnp.ndarray]:
    """Setup static data required for physics computation."""
    # Import required modules
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from nnfe_parsers import parse_feb_mesh, parse_surfaces_from_mesh
    from surface_data import process_surfaces_for_jax
    from feb_util import read_fixed_mask_from_feb

    # Load mesh data
    mesh_path = os.fspath(mesh_path)
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(f"FEB mesh not found at {mesh_path}")

    print(f"Loading mesh from: {mesh_path}")
    node_ids, X_ref, elems_by_type, elem_ids_by_type = parse_feb_mesh(mesh_path)
    fixed_mask = read_fixed_mask_from_feb(mesh_path, node_ids=node_ids)
    surfaces_raw = parse_surfaces_from_mesh(mesh_path, node_ids=node_ids)
    surfaces_standard, surfaces_jax = process_surfaces_for_jax(surfaces_raw)

    # Convert to JAX arrays
    X_ref_jax = jnp.asarray(X_ref, dtype=jnp.float64)
    fixed_mask_jax = jnp.asarray(fixed_mask.ravel(), dtype=bool)
    elems_by_type_jax = {k: jnp.asarray(v, dtype=jnp.int32) for k, v in elems_by_type.items()}
    elem_ids_by_type_jax = {k: jnp.asarray(v, dtype=jnp.int32) for k, v in elem_ids_by_type.items()}

    # Precompute X_ref normalization (avoid repeated computation in batch preparation)
    x_min = jnp.min(X_ref_jax, axis=0)
    x_max = jnp.max(X_ref_jax, axis=0)
    x_center = 0.5 * (x_min + x_max)
    x_scale = 0.5 * (x_max - x_min) + 1e-12
    X_ref_norm = (X_ref_jax - x_center) / x_scale

    material_params: Dict[str, Any] = {
        "E1": jnp.asarray(10.0, dtype=jnp.float64),
        "E2": jnp.asarray(10.0, dtype=jnp.float64),
        "E3": jnp.asarray(10.0, dtype=jnp.float64),
        "G12": jnp.asarray(5.0, dtype=jnp.float64),
        "G23": jnp.asarray(5.0, dtype=jnp.float64),
        "G31": jnp.asarray(5.0, dtype=jnp.float64),
        "v12": jnp.asarray(0.0, dtype=jnp.float64),
        "v23": jnp.asarray(0.0, dtype=jnp.float64),
        "v31": jnp.asarray(0.0, dtype=jnp.float64),
        "c_fung": jnp.asarray(10.0, dtype=jnp.float64),
        "k_bulk": jnp.asarray(1000.0, dtype=jnp.float64),
    }

    # Apply optional scaling to Young's and shear moduli.
    e_scale = jnp.asarray(getattr(config, "e_scale", 1.0) if config else 1.0, dtype=jnp.float64)
    g_scale = jnp.asarray(getattr(config, "g_scale", 1.0) if config else 1.0, dtype=jnp.float64)
    for key, scale in (
        ("E1", e_scale),
        ("E2", e_scale),
        ("E3", e_scale),
        ("G12", g_scale),
        ("G23", g_scale),
        ("G31", g_scale),
    ):
        material_params[key] = material_params[key] * scale

    # Prepare surface data for physics computation
    surface_faces = surfaces_jax["PressureLoad1"]["faces"]  # (F, 4)

    # Import the face processing functions
    from physics_jax_native import _precompute_face_owner_arrays, _build_tag_tables

    # Precompute face owner mapping
    owner_np, tag_np = _precompute_face_owner_arrays(
        {k: np.array(v) for k, v in elems_by_type.items()},
        np.array(surface_faces)
    )
    valid_mask_np = owner_np >= 0

    # Build tag tables
    N4_by_tag, dN4_by_tag, colA_by_tag, colB_by_tag, sgn_by_tag = _build_tag_tables()

    # Static data structure for physics computation
    faces_jax = jnp.array(np.array(surface_faces)[valid_mask_np])
    owner_jax = jnp.array(owner_np[valid_mask_np])
    tag_jax = jnp.array(tag_np[valid_mask_np])

    static_data = {
        "elems_by_type": elems_by_type_jax,
        "elem_ids_by_type": elem_ids_by_type_jax,
        "faces": faces_jax,
        "owner": owner_jax,
        "tag_id": tag_jax,
        "N4_by_tag": N4_by_tag,
        "dN4_by_tag": dN4_by_tag,
        "colA_by_tag": colA_by_tag,
        "colB_by_tag": colB_by_tag,
        "sgn_by_tag": sgn_by_tag,
    }

    print(f"Loaded mesh: {X_ref.shape[0]} nodes, "
          f"{len(elems_by_type.get('hex8', []))} hex8 elements, "
          f"{len(elems_by_type.get('penta6', []))} penta6 elements")

    from physics_jax_native import compute_external_forces_jax_precise_fast

    zero_disp = jnp.zeros_like(X_ref_jax)
    _, area_ref_total = compute_external_forces_jax_precise_fast(X_ref_jax, zero_disp, static_data, 1.0)
    area_ref_total = float(area_ref_total)

    area_floor_value = area_ref_total
    material_params["residual_area_floor"] = area_floor_value

    return static_data, X_ref_jax, X_ref_norm, material_params, fixed_mask_jax


def main():
    """Main training loop."""
    parser = argparse.ArgumentParser(description="NNFE Training - Motiwale et al. 2024 Style")
    parser.add_argument("--pressures", default="0.001,0.01,0.1,1.0,10.0", help="Comma-separated pressure values")
    parser.add_argument("--pressure_scale", default="linear", choices=["linear", "log", "quadratic", "manual"], help="Pressure scaling method")
    parser.add_argument("--pressure_range", default="0.005,0.016,512", help="min,max,count for automatic pressure generation")
    parser.add_argument("--pressure_mode", default="raw", choices=["log_normalized", "raw"], help="Pressure transformation mode")
    parser.add_argument("--nn_input_mode", default="pressure_only", choices=["coord_and_pressure", "pressure_only"], help="Neural network input mode")
    parser.add_argument("--nn_architecture", default="global", choices=["per_node", "global"], help="Neural network architecture: per-node shared MLP or global field output")
    parser.add_argument("--steps", type=int, default=500000, help="Total training steps")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (0 or None for all samples)")
    parser.add_argument("--lr_init", type=float, default=3e-5, help="Initial learning rate")
    parser.add_argument("--lr_final", type=float, default=1e-7, help="Final learning rate")
    parser.add_argument("--lr_schedule", default="exponential", choices=["exponential", "linear", "step_drop", "cosine", "manual_warmup"],
                       help="Learning rate schedule type")
    parser.add_argument("--lr_drop_step", type=int,
                        help="Step at which to drop/stop: for step_drop it switches to lr_final; for cosine it stops the cosine at this step and then holds lr at lr_final")
    parser.add_argument("--lr_warmup_steps", type=int, default=1000, help="Steps for warmup in manual_warmup schedule")
    parser.add_argument("--lr_mid", type=float, default=1e-5, help="Mid learning rate for manual_warmup schedule")
    parser.add_argument("--lr_plateau_end", type=int, default=120000, help="End of plateau in manual_warmup schedule")
    parser.add_argument("--layers", type=int, default=6, help="Number of hidden layers")
    parser.add_argument("--width", type=int, default=256, help="Hidden layer width")
    parser.add_argument("--activation", default="elu", help="Activation function")
    parser.add_argument("--l2_reg", type=float, default=0, help="L2 regularization weight")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log_interval", type=int, default=100, help="Logging interval")
    parser.add_argument("--ckpt_dir", default="", help="Checkpoint directory (auto-generated if empty)")
    parser.add_argument("--save_every", type=int, default=5000, help="Checkpoint save interval")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--reset_optimizer", action="store_true", help="Reset optimizer state on resume")
    parser.add_argument("--override_lr_init", type=float, help="Override learning rate on resume")
    parser.add_argument("--checkpoint_path", help="Specific checkpoint file path to resume from (alternative to auto-finding latest)")
    parser.add_argument("--weight_high_p", help="High pressure weighting (e.g., 'p>=10:2.0')")
    parser.add_argument("--debug-level", type=int, default=1, help="Debug level (0=none, 1, 2, 3=most verbose)")
    parser.add_argument("--grad_clip", type=float, default=0.1, help="Gradient clip norm (applied after optimizer)")
    parser.add_argument("--e_scale", type=float, default=1.0, help="Scale factor applied to E1/E2/E3")
    parser.add_argument("--g_scale", type=float, default=1.0, help="Scale factor applied to G12/G23/G31")
    parser.add_argument(
        "--optimizer",
        default="adam",
        choices=["adam", "adamw", "sgd", "rmsprop", "adagrad", "adabelief"],
        help="Optimizer type"
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay coefficient (AdamW)")
    parser.add_argument("--sgd_momentum", type=float, default=0.0, help="Momentum factor for SGD")
    parser.add_argument("--preview_pressure", type=float, default=2.0,
                        help="Pressure value (raw units) used for logging preview displacements")
    parser.add_argument("--feb_mesh_path", default="data/1x16x10/p2_1x16x10.feb",
                        help="Path to FEB mesh file used for static data setup")
    parser.add_argument("--no-residual-normalize", action="store_false", dest="residual_normalize", help="Disable residual normalization")
    parser.set_defaults(residual_normalize=True)

    args = parser.parse_args()
    config = TrainingConfig(**vars(args))

    # Auto-generate checkpoint directory with timestamp if not provided
    if not config.ckpt_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config.ckpt_dir = f"runs/{timestamp}"
        print(f"Auto-generated checkpoint directory: {config.ckpt_dir}")

    # Initialize logger
    logger = TrainingLogger(log_dir="logs", experiment_name="train")
    commit_hash = _get_git_commit_hash()
    logger.log_info(f"Git commit hash: {commit_hash}")
    print(f"Git commit hash: {commit_hash}")
    logger.log_info(f"Starting training with config: {config}")

    # Set random seed
    rng_key = jax.random.PRNGKey(config.seed)

    # Create pressure provider
    print("Creating pressure provider...")
    if config.pressure_scale == "manual":
        pressures = [float(p.strip()) for p in config.pressures.split(",")]
        provider = ListProvider.from_values(*pressures, mode=config.pressure_mode)
    else:
        range_parts = config.pressure_range.split(",")
        if len(range_parts) != 3:
            print("Error: pressure_range must be 'min,max,count'")
            return
        min_p, max_p, count = float(range_parts[0]), float(range_parts[1]), int(range_parts[2])
        provider = ListProvider.from_range(min_p, max_p, count, scale=config.pressure_scale, mode=config.pressure_mode)

    samples, log_stats = provider.get_samples()
    print(f"Generated {len(samples)} pressure samples: {provider.get_description()}")
    if not samples:
        print("Error: No valid samples found!")
        return

    if config.residual_force_scale > 0.0:
        material_params["residual_force_scale"] = float(config.residual_force_scale)

    # Create pressure transformer
    pressure_transform = PressureTransform(mode=config.pressure_mode, log_stats=log_stats)
    print(f"Pressure transformation: {pressure_transform}")

    # ✅ 验证log压力统计和标准化
    print("\n=== PRESSURE STATISTICS VERIFICATION ===")
    raw_pressures = [s.pressure for s in samples]
    print(f"Raw pressures: {raw_pressures}")
    print(f"Log stats - mean: {log_stats.mean:.6f}, std: {log_stats.std:.6f}")
    print(f"Safe std (used for normalization): {log_stats.safe_std():.6f}")

    if config.pressure_mode == "log_normalized":
        log_pressures = [np.log10(p) for p in raw_pressures]
        print(f"Log pressures (log10): {log_pressures}")
        normalized_vals = [
            (np.log10(s.pressure) - log_stats.mean) / log_stats.safe_std()
            for s in samples
        ]
    else:
        normalized_vals = [pressure_transform.transform(s.pressure) for s in samples]

    print(f"Transformed pressures: {normalized_vals}")
    print(f"Range: [{min(normalized_vals):.3f}, {max(normalized_vals):.3f}]")

    if any(not np.isfinite(val) for val in normalized_vals):
        print("❌ WARNING: Found NaN/Inf values in transformed pressures!")
    elif all(abs(val) < 1e-10 for val in normalized_vals):
        print("⚠️  NOTE: All transformed pressures are ~0 (check pressure distribution)")
    else:
        print("✅ Transformed pressures look normal")
    print("=" * 50)

    # Apply pressure weighting
    apply_pressure_weights(samples, config.weight_high_p)

    # Setup static data for physics computation
    static_data, X_ref, X_ref_norm, material_params, fixed_mask = setup_static_data(
        config.feb_mesh_path,
        config,
    )

    n_nodes = X_ref.shape[0]

    # Initialize training state
    rng_key, init_key = jax.random.split(rng_key)
    state = create_train_state(config, init_key, n_nodes)

    input_dim, output_dim = _determine_model_dimensions(config, n_nodes)
    print(
        "Model initialized (nodes: {nodes}, in_dim={in_dim}, out_dim={out_dim}, "
        "mode={mode}, arch={arch})".format(
            nodes=n_nodes,
            in_dim=input_dim,
            out_dim=output_dim,
            mode=config.nn_input_mode,
            arch=config.nn_architecture,
        )
    )

    start_step = 0
    optimizer_step_offset = 0

    # Resume from checkpoint if requested or if checkpoint_path is provided
    if config.resume or config.checkpoint_path:
        # Determine checkpoint source
        if config.checkpoint_path:
            # Use specific checkpoint file
            ckpt_data = load_checkpoint(config.checkpoint_path)
            source_info = f"specific checkpoint: {config.checkpoint_path}"
        else:
            # Use latest checkpoint from directory (original behavior)
            ckpt_data = load_checkpoint(config.ckpt_dir)
            source_info = f"latest checkpoint in: {config.ckpt_dir}"

        if ckpt_data is not None:
            params, opt_state, step, rng_key_ckpt = ckpt_data

            # Handle optimizer reset and learning rate override
            if config.reset_optimizer:
                # Create new optimizer state, keeping only params
                if config.override_lr_init:
                    # Update config for new learning rate
                    config_copy = TrainingConfig(**{**vars(config), 'lr_init': config.override_lr_init})
                    new_state = create_train_state(config_copy, jax.random.PRNGKey(config.seed), n_nodes)
                    logger.log_info(f"🔄 Reset optimizer state with new lr_init={config.override_lr_init}")
                    # Keep config in sync for logging and later schedules
                    config.lr_init = config.override_lr_init
                else:
                    new_state = create_train_state(config, jax.random.PRNGKey(config.seed), n_nodes)
                    logger.log_info("🔄 Reset optimizer state with original config")

                state = new_state.replace(params=params, step=step)
                logger.log_info("✅ Resumed with fresh optimizer state")
                optimizer_step_offset = step
            else:
                state = state.replace(params=params, opt_state=opt_state, step=step)
                logger.log_info("✅ Resumed with complete state (params + optimizer)")

            start_step = step
            rng_key = rng_key_ckpt
            logger.log_info(f"📂 Source: {source_info}")
        else:
            logger.log_warning(f"❌ No checkpoint found for: {source_info}")
            logger.log_info("Starting fresh training from step 0")
    else:
        logger.log_info(f"Starting fresh training from step 0")

    # Create batch iterator
    rng_key, data_key = jax.random.split(rng_key)
    bucket_count = min(8, len(samples))
    batch_iter = create_batch_iterator(samples, config.batch_size, data_key, num_buckets=bucket_count)

    # Create JIT-compiled training step with nn_input_mode
    train_step_jit = train_step_jit_factory(config.nn_input_mode, config.nn_architecture, config.residual_normalize)

    # Training loop
    train_log = []
    base_lr_schedule_fn = create_lr_schedule(
        config.lr_init,
        config.lr_final,
        config.steps,
        config.lr_schedule,
        config.lr_drop_step,
        config.lr_warmup_steps,
        config.lr_mid,
        config.lr_plateau_end,
    )

    def lr_schedule_fn(global_step: int) -> jnp.ndarray:
        local_step = max(global_step - optimizer_step_offset, 0)
        return base_lr_schedule_fn(local_step)
    loss_window = deque(maxlen=10)
    prev_logged_loss: Optional[float] = None

    for step in range(start_step, config.steps):
        # Get next batch
        batch = next(batch_iter)

        # Prepare batch data by loading all eps files
        batch_data = prepare_batch_data(
            batch=batch,
            static_data=static_data,
            X_ref=X_ref,
            X_ref_norm=X_ref_norm,
            material_params=material_params,
            fixed_mask=fixed_mask,
            l2_reg=config.l2_reg,
            pressure_transform=pressure_transform,
        )

        # ✅ 验证第一个batch的p_inputs值（只在第一步打印）
        if step == start_step:
            print(f"\n=== FIRST BATCH P_INPUTS VERIFICATION ===")
            p_inputs_vals = np.asarray(batch_data["p_inputs"]).flatten()
            batch_pressures = [s.pressure for s in batch]
            print(f"Batch pressures: {batch_pressures}")
            print(f"p_inputs values: {p_inputs_vals}")
            print(f"p_inputs range: [{p_inputs_vals.min():.6f}, {p_inputs_vals.max():.6f}]")

            # 检查数值问题
            if np.any(~np.isfinite(p_inputs_vals)):
                print("❌ ERROR: Found NaN/Inf in p_inputs!")
            elif np.all(np.abs(p_inputs_vals) < 1e-10):
                print("⚠️  WARNING: All p_inputs are ~0 - network sees no pressure variation!")
            elif np.abs(p_inputs_vals.max() - p_inputs_vals.min()) < 1e-10:
                print("⚠️  WARNING: p_inputs have no variation - network sees constant pressure!")
            else:
                print("✅ p_inputs look normal with proper variation")

            # 🧪 真实位移验证信息
            print(f"\n🧪 TRUE DISPLACEMENT VERIFICATION:")
            print(f"Using true U from p=20.0 data instead of network prediction")
            print(f"This should result in loss ~1.19e-6 (normalize=True)")
            print("=" * 50)

        # Training step (use JIT if data is preloaded)
        state, metrics = train_step_jit(state, batch_data)

        metrics = {k: float(np.asarray(v)) for k, v in metrics.items()}

        # Logging
        if step % config.log_interval == 0:
            # Add step info
            metrics["step"] = step
            # Get current learning rate
            lr = float(np.asarray(lr_schedule_fn(step)))
            metrics["lr"] = lr

            # Add pressure statistics
            pressures = [s.pressure for s in batch]
            metrics["p_min"] = min(pressures)
            metrics["p_max"] = max(pressures)
            metrics["p_mean"] = np.mean(pressures)

            current_loss = metrics['loss_total']
            last_loss = prev_logged_loss
            loss_delta_last = 0.0 if last_loss is None else last_loss - current_loss
            prev_logged_loss = current_loss

            loss_window.append((step, current_loss))
            loss_delta_window = 0.0
            if len(loss_window) == loss_window.maxlen:
                loss_delta_window = loss_window[0][1] - loss_window[-1][1]

            metrics["loss_delta_last"] = loss_delta_last
            metrics["loss_delta_window"] = loss_delta_window

            train_log.append(metrics)

            # Extract J statistics from aux data if available
            j_stats = extract_j_statistics(metrics) if 'J_min' in metrics else None

            # Use structured logger
            logger.log_training_step(
                step=step,
                loss=metrics['loss_total'],
                res_loss=metrics['loss_residual'],
                l2_loss=metrics['loss_l2'],
                lr=lr,
                pressures=pressures,
                grad_norm_pre_clip=metrics.get('grad_norm_pre_clip', metrics['grad_norm']),
                grad_norm_post_clip=metrics['grad_norm_post_clip'],
                grad_norm_clipped_only=metrics.get('grad_norm_clipped_only'),
                u_pred_rms=metrics.get('u_pred_rms'),
                j_stats=j_stats,
                gradient_clipped=metrics.get('gradient_clipped', False),
                loss_delta_last=metrics.get('loss_delta_last'),
                loss_delta_window=metrics.get('loss_delta_window'),
            )

            # Inspect displacement prediction at a reference pressure
            pressures_np = np.asarray(batch_data["pressures"])
            if pressures_np.size > 0:
                if config.preview_pressure is not None:
                    preview_pressure = float(config.preview_pressure)
                else:
                    preview_pressure = float(pressures_np[0])

                preview_input_val = float(pressure_transform.transform(preview_pressure))
                if preview_pressure < pressures_np.min() or preview_pressure > pressures_np.max():
                    print(
                        f"  ⚠️ Preview pressure {preview_pressure:.3e} outside batch range "
                        f"[{pressures_np.min():.3e}, {pressures_np.max():.3e}]",
                        flush=True,
                    )
                X_ref_norm_local = batch_data["X_ref_norm"]
                node_count_local = X_ref_norm_local.shape[0]

                def predict_nodes(p_input_value: float) -> np.ndarray:
                    if config.nn_architecture == "global":
                        inputs = jnp.full((1, 1), p_input_value, dtype=jnp.float64)
                        preds_flat = state.apply_fn(state.params, inputs)
                        preds_arr = jnp.asarray(preds_flat)
                        if preds_arr.ndim == 1:
                            preds_arr = preds_arr[None, :]
                        return np.asarray(preds_arr).reshape(node_count_local, 3)

                    # per-node shared network path
                    p_column = jnp.full((node_count_local, 1), p_input_value, dtype=jnp.float64)
                    if config.nn_input_mode == "pressure_only":
                        node_inputs = p_column
                    else:  # coord_and_pressure
                        node_inputs = jnp.concatenate([X_ref_norm_local, p_column], axis=1)
                    preds = state.apply_fn(state.params, node_inputs)
                    return np.asarray(preds).reshape(node_count_local, 3)

                U_sample = predict_nodes(preview_input_val)

                num_nodes_preview = min(11, U_sample.shape[0])
                print(
                    f"  U predictions (first {num_nodes_preview} nodes, p={preview_pressure:.3e}, input={preview_input_val:.3e}):",
                    flush=True,
                )
                for node_idx in range(num_nodes_preview):
                    ux, uy, uz = U_sample[node_idx]
                    print(
                        f"    node {node_idx:2d}: [{ux:12.8f}, {uy:12.8f}, {uz:12.8f}]",
                        flush=True,
                    )

                # RMS norms for representative pressures
                order = np.argsort(pressures_np)
                reps = [
                    ("min", int(order[0])),
                    ("median", int(order[len(order) // 2])),
                    ("max", int(order[-1])),
                ]
                for label, idx in reps:
                    p_val = float(pressures_np[idx])
                    p_input_val = float(batch_data["p_inputs"][idx, 0])
                    U_local = U_sample if np.isclose(p_input_val, preview_input_val) else predict_nodes(p_input_val)
                    rms = float(np.sqrt(np.mean(np.square(U_local))))
                    print(
                        f"  ||U_pred||_rms ({label} p={p_val:.3e}) = {rms:.3e}",
                        flush=True,
                    )

        if step > 0 and step % config.save_every == 0:
            rng_key, save_key = jax.random.split(rng_key)
            save_checkpoint(state, step, save_key, config.ckpt_dir, logger)

    # Final save
    save_checkpoint(state, config.steps, rng_key, config.ckpt_dir, logger)

    # Save final model parameters
    params_path = os.path.join(config.ckpt_dir, "model_params.pkl")
    with open(params_path, "wb") as f:
        pickle.dump(jax.device_get(state.params), f)
    print(f"Saved final model params: {params_path}")

    # Export training log
    log_path = os.path.join(config.ckpt_dir, "training_log.csv")
    if train_log:
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=train_log[0].keys())
            writer.writeheader()
            writer.writerows(train_log)
        print(f"Saved training log: {log_path}")

    logger.log_info("Training completed!")
    logger.close()


if __name__ == "__main__":
    main()
