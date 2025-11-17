#!/usr/bin/env python3
"""
NNFE Training Script following Motiwale et al. 2024 approach.

Physics-informed neural network training for finite element problems using pure
virtual work principle without FEM supervision.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from collections import deque
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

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

from physics_jax import residual_loss_native_penalty_only
from nnfe.logging_utils import TrainingLogger, extract_j_statistics




@dataclass
class TrainingConfig:
    """Simplified training configuration."""

    pressure_min: float = 0.001
    pressure_max: float = 5.0
    pressure_count: int = 64
    steps: int = 200000
    batch_size: Optional[int] = None  # None -> full batch each step
    lr_init: float = 1e-5
    lr_mid: float = 1e-5
    lr_final: float = 1e-6
    lr_warmup_steps: int = 1000
    lr_plateau_end: int = 50000
    layers: int = 6
    width: int = 256
    activation: str = "elu"
    seed: int = 42
    log_interval: int = 100
    ckpt_dir: str = ""
    save_every: int = 5000
    resume: bool = False
    reset_optimizer: bool = False
    override_lr_init: Optional[float] = None
    checkpoint_path: Optional[str] = None
    grad_clip: float = 0.05
    l2_reg: float = 1e-5
    residual_normalize: bool = True
    residual_pressure_floor: float = 1.0
    residual_area_floor: float = 0.0
    preview_pressure: Optional[float] = 2.0
    feb_mesh_path: str = "data/1x16x10/p2_1x16x10.feb"

class MLP(nn.Module):
    """DenseNet style MLP used for pressure-only global network."""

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

        features = [x]
        for i in range(self.layers):
            concat_inputs = jnp.concatenate(features, axis=-1)
            h = nn.Dense(
                self.width,
                dtype=jnp.float64,
                param_dtype=jnp.float64,
                kernel_init=nn.initializers.lecun_normal(),
                bias_init=nn.initializers.zeros,
                name=f"dense_{i}"
            )(concat_inputs)
            h = act_fn(h)
            features.append(h)

        final_feat = jnp.concatenate(features, axis=-1)
        x = nn.Dense(
            self.out_dim,
            dtype=jnp.float64,
            param_dtype=jnp.float64,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            name="final_dense"
        )(final_feat)

        return x



def create_pressure_batches(pressures: np.ndarray,
                            batch_size: Optional[int],
                            rng_key: jax.random.PRNGKey) -> Iterator[np.ndarray]:
    """Yield pressure batches with simple shuffling."""

    pressures = np.asarray(pressures, dtype=np.float64)
    pressures_jnp = jnp.asarray(pressures)
    n = pressures.size
    if n == 0:
        raise ValueError("No pressure samples provided")

    def iterator() -> Iterator[np.ndarray]:
        nonlocal rng_key
        full_batch = batch_size is None or batch_size <= 0 or batch_size >= n
        while True:
            rng_key, subkey = jax.random.split(rng_key)
            perm = np.array(jax.random.permutation(subkey, pressures_jnp))
            if full_batch:
                yield perm
            else:
                for start in range(0, n, batch_size):
                    yield perm[start:start + batch_size]

    return iterator()


def create_lr_schedule(config: TrainingConfig) -> optax.Schedule:
    """Manual warmup + plateau + decay schedule."""

    lr_init = config.lr_init
    lr_mid = config.lr_mid
    lr_final = config.lr_final
    warmup_steps = max(config.lr_warmup_steps, 1)
    plateau_end = max(config.lr_plateau_end, warmup_steps)
    total_steps = max(config.steps, plateau_end + 1)

    def schedule(step: int) -> jnp.ndarray:
        step = jnp.asarray(step, dtype=jnp.float64)
        lr = jnp.where(step < warmup_steps,
                        lr_init + (lr_mid - lr_init) * step / warmup_steps,
                        lr_mid)
        lr = jnp.where(step >= plateau_end,
                        lr_mid + (lr_final - lr_mid) * (step - plateau_end) / (total_steps - plateau_end),
                        lr)
        return lr

    return schedule


def create_train_state(config: TrainingConfig,
                      rng_key: jax.random.PRNGKey,
                      node_count: int) -> train_state.TrainState:
    """Create initial training state."""
    input_dim, output_dim = 1, node_count * 3

    model = MLP(
        layers=config.layers,
        width=config.width,
        out_dim=output_dim,
        activation=config.activation
    )

    # Initialize with dummy input
    dummy_input = jnp.zeros((1, input_dim), dtype=jnp.float64)
    params = model.init(rng_key, dummy_input)

    # Create learning rate schedule
    lr_schedule = create_lr_schedule(config)
    transforms = [optax.scale_by_adam()]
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
                      normalize_residual: bool = True) -> Tuple[float, Dict[str, float]]:
    """Compute loss for a batch using pure penalty method."""
    # Extract batch data
    p_inputs = batch_data["p_inputs"]  # (B, 1)
    pressures = batch_data["pressures"]  # (B,)
    static_data = batch_data["static_data"]
    X_ref = batch_data["X_ref"]
    X_ref_norm = batch_data["X_ref_norm"]
    material_params = batch_data["material_params"]
    fixed_mask = batch_data["fixed_mask"]
    l2_reg = batch_data["l2_reg"]

    batch_size = pressures.shape[0]
    node_count = X_ref.shape[0]


    U_pred_flat = apply_fn(params, p_inputs)
    if U_pred_flat.ndim == 1:
        U_pred_flat = U_pred_flat[None, :]
    U_pred = U_pred_flat.reshape(batch_size, node_count, 3)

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

    avg_residual_loss = jnp.mean(residual_losses)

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
        "residual_by_pressure": jnp.stack([pressures, residual_losses], axis=1),
    }

    return total_loss, metrics

@jax.jit
def train_step_jit(state: train_state.TrainState,
                    batch_data: Dict[str, Any]) -> Tuple[train_state.TrainState, Dict[str, float]]:
    """JIT-compiled training step for cached data (no file I/O)."""

    def loss_fn(params):
        return compute_batch_loss(
            params=params,
            apply_fn=state.apply_fn,
            batch_data=batch_data,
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
        new_states = []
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



def prepare_batch_data(batch: np.ndarray,
                      static_data: Dict[str, Any],
                      X_ref: jnp.ndarray,
                      X_ref_norm: jnp.ndarray,
                      material_params: Dict[str, Any],
                      fixed_mask: jnp.ndarray,
                      l2_reg: float) -> Dict[str, Any]:
    """Prepare batch data for pure penalty method (no ep files needed)."""

    pressures_arr = jnp.asarray(batch, dtype=jnp.float64).reshape(-1)
    p_inputs_arr = pressures_arr[:, None]

    return {
        "p_inputs": p_inputs_arr,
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

    # Material parameters (compatible with physics_jax)
    residual_pressure_floor = 1.0 if config is None else config.residual_pressure_floor
    residual_area_floor_cfg = 0.0 if config is None else config.residual_area_floor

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
        "residual_pressure_floor": float(residual_pressure_floor),
    }

    # Prepare surface data for physics computation
    surface_faces = surfaces_jax["PressureLoad1"]["faces"]  # (F, 4)

    # Import the face processing functions
    from physics_jax import _precompute_face_owner_arrays, _build_tag_tables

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

    if residual_area_floor_cfg > 0.0:
        area_floor_value = float(residual_area_floor_cfg)
    else:
        area_floor_value = area_ref_total
    material_params["residual_area_floor"] = area_floor_value

    return static_data, X_ref_jax, X_ref_norm, material_params, fixed_mask_jax


def main():
    """Main training loop."""
    parser = argparse.ArgumentParser(description="Simplified NNFE training")
    parser.add_argument("--pressure-min", type=float, default=0.1, help="Minimum pressure (MPa)")
    parser.add_argument("--pressure-max", type=float, default=10, help="Maximum pressure (MPa)")
    parser.add_argument("--pressure-count", type=int, default=512, help="Number of pressure samples")
    parser.add_argument("--steps", type=int, default=500000, help="Total training steps")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (0 or negative for full batch)")
    parser.add_argument("--lr-init", type=float, default=1e-5, help="Initial learning rate")
    parser.add_argument("--lr-mid", type=float, default=1e-5, help="Plateau learning rate")
    parser.add_argument("--lr-final", type=float, default=1e-6, help="Final learning rate")
    parser.add_argument("--lr-warmup-steps", type=int, default=1000, help="Warmup steps")
    parser.add_argument("--lr-plateau-end", type=int, default=50000, help="End of plateau steps")
    parser.add_argument("--layers", type=int, default=6, help="Number of hidden layers")
    parser.add_argument("--width", type=int, default=256, help="Hidden layer width")
    parser.add_argument("--activation", default="elu", help="Activation function")
    parser.add_argument("--l2-reg", type=float, default=1e-5, help="L2 regularization weight")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log-interval", type=int, default=100, help="Logging interval")
    parser.add_argument("--ckpt-dir", default="", help="Checkpoint directory (auto-generated if empty)")
    parser.add_argument("--save-every", type=int, default=5000, help="Checkpoint save interval")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--reset-optimizer", action="store_true", help="Reset optimizer state on resume")
    parser.add_argument("--override-lr-init", type=float, help="Override learning rate on resume")
    parser.add_argument("--checkpoint-path", help="Specific checkpoint file path to resume from")
    parser.add_argument("--grad-clip", type=float, default=0.05, help="Gradient clip norm")
    parser.add_argument("--residual-pressure-floor", type=float, default=1.0, help="Minimum pressure used for residual normalization")
    parser.add_argument("--residual-area-floor", type=float, default=0.0, help="Minimum area used for residual normalization (0=auto)")
    parser.add_argument("--no-residual-normalize", action="store_false", dest="residual_normalize", help="Disable residual normalization")
    parser.add_argument("--preview-pressure", type=float, default=2.0, help="Pressure value used for preview logging")
    parser.add_argument("--feb-mesh-path", default="data/1x16x10/p2_1x16x10.feb", help="Path to FEB mesh file used for static data setup")
    parser.set_defaults(residual_normalize=True)

    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size <= 0:
        args.batch_size = None
    config = TrainingConfig(**vars(args))

    # Auto-generate checkpoint directory with timestamp if not provided
    if not config.ckpt_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config.ckpt_dir = f"runs/{timestamp}"
        print(f"Auto-generated checkpoint directory: {config.ckpt_dir}")

    # Initialize logger
    logger = TrainingLogger(log_dir="logs", experiment_name="train")
    logger.log_info(f"Starting training with config: {config}")

    # Set random seed
    rng_key = jax.random.PRNGKey(config.seed)

    # Create pressure samples (uniform grid)
    pressures = np.linspace(
        float(config.pressure_min),
        float(config.pressure_max),
        int(config.pressure_count),
        dtype=np.float64,
    )

    # Setup static data for physics computation
    static_data, X_ref, X_ref_norm, material_params, fixed_mask = setup_static_data(
        config.feb_mesh_path,
        config,
    )

    n_nodes = X_ref.shape[0]

    # Initialize training state
    rng_key, init_key = jax.random.split(rng_key)
    state = create_train_state(config, init_key, n_nodes)

    input_dim, output_dim = 1, 3 * n_nodes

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
    batch_iter = create_pressure_batches(pressures, config.batch_size, data_key)

    # Training loop
    base_lr_schedule_fn = create_lr_schedule(config)

    def lr_schedule_fn(step: int) -> jnp.ndarray:
        local_step = max(step - optimizer_step_offset, 0)
        return base_lr_schedule_fn(local_step)
    loss_window = deque(maxlen=10)
    prev_logged_loss: Optional[float] = None

    for step in range(start_step, config.steps):
        # Get next batch
        pressure_batch = next(batch_iter)

        # Prepare batch data by loading all eps files
        batch_data = prepare_batch_data(
            batch=pressure_batch,
            static_data=static_data,
            X_ref=X_ref,
            X_ref_norm=X_ref_norm,
            material_params=material_params,
            fixed_mask=fixed_mask,
            l2_reg=config.l2_reg,
        )

        # ✅ 验证第一个batch的p_inputs值（只在第一步打印）
        if step == start_step:
            print(f"\n=== FIRST BATCH P_INPUTS VERIFICATION ===")
            print(f"Batch pressures: {pressure_batch}")
            print(f"=========================================\n")

        # Training step (use JIT if data is preloaded)
        state, step_metrics = train_step_jit(state, batch_data)

        metrics: Dict[str, float] = {}
        array_metrics: Dict[str, np.ndarray] = {}
        for key, value in step_metrics.items():
            value_np = np.asarray(value)
            if value_np.ndim == 0:
                metrics[key] = float(value_np)
            else:
                array_metrics[key] = value_np

        # Logging
        if step % config.log_interval == 0:
            # Add step info
            metrics["step"] = step
            # Get current learning rate
            lr = float(np.asarray(lr_schedule_fn(step)))
            metrics["lr"] = lr

            # Add pressure statistics
            pressures = pressure_batch
            metrics["p_min"] = float(np.min(pressures))
            metrics["p_max"] = float(np.max(pressures))
            metrics["p_mean"] = float(np.mean(pressures))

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

            # Extract J statistics from aux data if available
            j_stats = extract_j_statistics(metrics) if 'J_min' in metrics else None

            # Use structured logger
            logger.log_training_step(
                step=step,
                loss=metrics['loss_total'],
                res_loss=metrics['loss_residual'],
                l2_loss=metrics['loss_l2'],
                lr=lr,
                pressures=pressures.tolist(),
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

                if preview_pressure < pressures_np.min() or preview_pressure > pressures_np.max():
                    logger.log_info(
                        f"  ⚠️ Preview pressure {preview_pressure:.3e} outside batch range "
                        f"[{pressures_np.min():.3e}, {pressures_np.max():.3e}]"
                    )

                node_count_local = batch_data["X_ref_norm"].shape[0]

                def predict_nodes(p_value: float) -> np.ndarray:
                    inputs = jnp.asarray([[p_value]], dtype=jnp.float64)
                    preds_flat = state.apply_fn(state.params, inputs)
                    preds_arr = jnp.asarray(preds_flat)
                    if preds_arr.ndim == 1:
                        preds_arr = preds_arr[None, :]
                    return np.asarray(preds_arr).reshape(node_count_local, 3)

                U_sample = predict_nodes(preview_pressure)

                num_nodes_preview = min(11, U_sample.shape[0])
                logger.log_info(f"  U predictions (first {num_nodes_preview} nodes, p={preview_pressure:.3e}):")
                for node_idx in range(num_nodes_preview):
                    ux, uy, uz = U_sample[node_idx]
                    logger.log_info(f"    node {node_idx:2d}: [{ux:12.8f}, {uy:12.8f}, {uz:12.8f}]")

                residual_pairs = array_metrics.get('residual_by_pressure')
                if residual_pairs is not None:
                    for p_val, res_val in sorted(residual_pairs.tolist(), key=lambda t: t[0]):
                        logger.log_info(f"  loss_by_p: p={p_val:.6e} -> {res_val:.6e}")

        if step > 0 and step % config.save_every == 0:
            rng_key, save_key = jax.random.split(rng_key)
            save_checkpoint(state, step, save_key, config.ckpt_dir, logger)

    # Final save
    save_checkpoint(state, config.steps, rng_key, config.ckpt_dir, logger)

    logger.log_info("Training completed!")
    logger.close()


if __name__ == "__main__":
    main()
