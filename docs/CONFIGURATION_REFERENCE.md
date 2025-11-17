# Configuration Reference

This document provides a comprehensive reference for all configuration options in the NNFE training system. Configurations are specified in YAML format and support hierarchical inheritance through the `base_config` mechanism.

## Configuration File Structure

The configuration system supports the following top-level sections:
- `model` - Neural network architecture settings
- `training` - Training process parameters
- `loss_weights` - Loss component weighting for curriculum learning
- `loss` - Loss function specific parameters  
- `barrier` - Element dilatation barrier settings
- `data` - Dataset and mesh configuration
- `monitoring` - Logging and visualization settings
- `dynamic_weights` - Dynamic gradient-based weight balancing
- `grad_conflict` - Gradient conflict resolution for multi-task learning

## 1. Model Configuration (`model`)

Controls the neural network architecture and model-specific parameters.

| Key | Default | Description |
|-----|---------|-------------|
| `hidden_dim` | 256 | Hidden layer width for MLP towers |
| `depth` | 6 | Number of hidden layers |
| `dropout_rate` | 0.0 | Dropout probability (0.0 = disabled) |
| `use_ln` | false | Enable LayerNorm in hidden layers |
| `use_head_tanh` | false | Apply tanh activation to output heads |
| `u_head_scale` | 1e-3 | Scaling factor for displacement (U) head |
| `lk_head_scale` | 1.0 | Scaling factor for Lagrange multiplier (Lk) head |
| `head_beta` | 0.25 | Softplus β parameter for output heads |
| `use_u_skip` | false | Enable U-skip gate connection for physics learning |
| `u_skip_gate_init` | 1e-2 | Initial value for skip gate parameter |
| `u_skip_l2` | 0.0 | L2 regularization coefficient for skip gate |

### Example:
```yaml
model:
  hidden_dim: 512
  depth: 8
  use_u_skip: true
  u_skip_l2: 1e-4
```

## 2. Training Configuration (`training`)

Core training process parameters including optimization and scheduling.

| Key | Default | Description |
|-----|---------|-------------|
| `num_epochs` | 2000 | Total number of training epochs |
| `batch_size` | 8 | Batch size (number of pressure samples) |
| `learning_rate` | 1e-3 | Base learning rate |
| `warmup_epochs` | 100 | Learning rate warmup period |
| `optimizer` | "adamw" | Optimizer type: adamw, adam, sgd |
| `weight_decay` | 1e-4 | Weight decay for regularization |
| `gradient_clip_norm` | 1.0 | Gradient clipping threshold (null = disabled) |
| `lr_schedule` | "cosine" | LR schedule: constant, cosine, exponential |
| `lr_min` | 0.0 | Minimum LR for cosine schedule |
| `use_curriculum` | true | Enable curriculum learning for loss weights |
| `anchor_min_multiplier` | 0.3 | Minimum anchor weight multiplier in late training |
| `anchor_boost` | true | Apply early anchor weight boosting |
| `extra_epochs` | 100 | Extra epochs when resuming beyond target |

### Training Control Parameters:
| Key | Default | Description |
|-----|---------|-------------|
| `debug_inputs` | false | Print batch pressures and scaled inputs |
| `debug_anchor_overfit_print` | false | Print anchor predictions vs reference (one-time) |
| `debug_anchor_periodic_print` | false | Print anchor summary every 100 epochs |
| `compute_anchor_axis_rmse` | false | Compute per-axis RMSE for anchors |
| `print_node_indices` | null | Specify node indices or count for diagnostics |
| `topk_error_print` | false | Print nodes with highest errors |
| `topk_error_every` | 100 | Frequency of top-K error printing |
| `topk_error_k` | 5 | Number of nodes in top-K error print |

### Gradient Analysis:
| Key | Default | Description |
|-----|---------|-------------|
| `probe_gradients` | false | Enable gradient probing (expensive: 3x backward passes) |
| `probe_every` | 200 | Gradient probe interval in steps |
| `probe_alignment` | false | Compute gradient alignment metrics (cosine, sign) |

### Gate Control:
| Key | Default | Description |
|-----|---------|-------------|
| `u_skip_gate_cap` | 0.0 | Cap U-skip gate value during training |
| `u_skip_gate_cap_steps` | 0 | Number of steps to apply gate cap (0 = always) |

### Anchor Sampling:
| Key | Default | Description |
|-----|---------|-------------|
| `anchor_min_per_batch` | 1 | Minimum number of anchor pressures per batch |

## 3. Loss Weights Configuration (`loss_weights`)

Curriculum learning schedule for loss component weights.

| Key | Default | Description |
|-----|---------|-------------|
| `w_res_initial` / `w_res_final` | 1.0 / 1.0 | Residual (physics) loss weight schedule |
| `w_barrier_initial` / `w_barrier_final` | 0.0 / 1e-3 | Volume barrier loss weight |
| `w_U_initial` / `w_U_final` | 0.0 / 1.0 | Displacement anchor loss weight |
| `w_Lk_initial` / `w_Lk_final` | 0.0 / 1.0 | Lagrange multiplier anchor loss weight |

### Example:
```yaml
loss_weights:
  w_U_initial: 1.0    # Start with anchors
  w_U_final: 2.0      # Maintain strong anchor supervision
  w_res_initial: 0.1  # Gradual physics introduction
  w_res_final: 1.0    # Full physics by end
```

## 4. Loss Function Details (`loss`)

Fine-grained control over loss function behavior.

| Key | Default | Description |
|-----|---------|-------------|
| `u_loss_type` | "l2" | Displacement loss type: l2, huber |
| `u_huber_delta` | 0.0 | Huber loss smooth region (0.0 = pure L2) |
| `u_axis_weights` | null | Per-axis weights for displacement loss [x, y, z] |
| `residual_huber_delta` | 0.0 | Huber smoothing for residual loss |
| `residual_normalization` | "none" | Residual normalization: none, per_batch_rms, per_comp_rms |

### Example:
```yaml
loss:
  u_loss_type: huber
  u_huber_delta: 1e-4
  u_axis_weights: [1.0, 1.0, 1.2]  # Emphasize Z-direction
  residual_normalization: per_batch_rms
```

## 5. Barrier Configuration (`barrier`)

Element dilatation barrier to prevent element inversion.

| Key | Default | Description |
|-----|---------|-------------|
| `eJ_min` | 0.5 | Minimum allowed element dilatation ratio |
| `eJ_max` | 2.0 | Maximum allowed element dilatation ratio |
| `softness` | 50.0 | Barrier softness parameter (higher = sharper transition) |

## 6. Data Configuration (`data`)

Dataset loading and preprocessing parameters.

| Key | Default | Description |
|-----|---------|-------------|
| `mesh_path` | "data/1x16x10/p2_1x16x10.feb" | Path to FEBio mesh file |
| `pressure_range` | [1e-4, 10.0] | Training pressure range (log-uniform sampling) |
| `num_pressure_points` | 50 | Number of pressure samples for training |
| `pressure_scale` | "log" | Pressure scaling: log, linear |
| `pressure_scale_range` | [1e-4, 20.0] | Reference range for normalization |
| `pressure_gain` | 1.0 | Pressure feature gain multiplier |
| `pressure_bias` | 0.0 | Pressure feature bias offset |
| `coord_normalize` | false | Enable coordinate normalization |
| `anchor_dirs` | ["data/1x16x10/1e-4", "data/1x16x10/1e-3"] | Anchor data directories |
| `anchor_pressures` | [1e-4, 1e-3] | Corresponding anchor pressure values |
| `anchor_min_per_batch` | 1 | Minimum anchors sampled per batch |

## 7. Monitoring Configuration (`monitoring`)

Logging, visualization, and early stopping parameters.

| Key | Default | Description |
|-----|---------|-------------|
| `log_every` | 10 | Log progress every N epochs |
| `plot_every` | 100 | Create plots every N epochs |
| `save_every` | 500 | Save metrics every N epochs |
| `track_gradients` | true | Track gradient norm statistics |
| `track_eJ_stats` | true | Track element dilatation statistics |
| `track_loss_components` | true | Record individual loss components |

### Plotting Parameters:
| Key | Default | Description |
|-----|---------|-------------|
| `plot_width` / `plot_height` / `plot_dpi` | 12 / 8 / 150 | Plot dimensions and DPI |
| `max_plot_points` | 1000 | Downsample threshold for plots |

### Early Stopping:
| Key | Default | Description |
|-----|---------|-------------|
| `patience` | 0 | Early stopping patience (0 = disabled) |
| `min_delta` | 1e-6 | Minimum improvement threshold |
| `early_stop_metric` | "loss_total" | Metric to monitor: loss_total, u_rmse |

## 8. Dynamic Weights Configuration (`dynamic_weights`)

Gradient-based automatic weight balancing for multi-task learning.

| Key | Default | Description |
|-----|---------|-------------|
| `enable` | false | Enable dynamic weight balancing |
| `target_ratio_U` / `target_ratio_Lk` / `target_ratio_Res` | 1.0 / 0.3 / 0.3 | Target gradient magnitude ratios |
| `ema_beta` | 0.95 | EMA smoothing coefficient for gradient norms |
| `update_every` | 10 | Weight update frequency in steps |
| `eta_w` | 0.1 | Log-domain update learning rate |
| `max_correction` | 0.4 | Maximum single-step log correction |

### Weight Bounds:
| Key | Default | Description |
|-----|---------|-------------|
| `w_U_bounds` | [0.5, 2.0] | U weight multiplicative factor bounds |
| `w_Lk_bounds` | [0.3, 3.0] | Lk weight bounds |
| `w_res_bounds` | [0.1, 10.0] | Residual weight bounds |

### Residual Ramp:
| Key | Default | Description |
|-----|---------|-------------|
| `w_res_ramp_factor` / `w_res_ramp_steps` | 1.05 / 500 | Gradual residual weight increase |

### Anchor Protection:
| Key | Default | Description |
|-----|---------|-------------|
| `max_rel_degradation` | 0.3 | Maximum relative anchor RMSE degradation before protection |
| `protection_freeze_steps` | 100 | Steps to freeze weights when protection triggers |
| `protection_check_window` | 50 | Window size for baseline comparison |
| `protection_grace_steps` | 200 | Grace period before protection becomes active |
| `protection_baseline_mode` | "best" | Baseline computation: best, window_min, percentile |
| `protection_baseline_percentile` | 20 | Percentile for baseline (when mode=percentile) |
| `protection_activation_patience` | 2 | Consecutive threshold breaches needed to trigger protection |

### Boundary Monitoring:
| Key | Default | Description |
|-----|---------|-------------|
| `boundary_warning_threshold` | 50 | Warning when weight hits boundary for N updates |
| `boundary_warning_cooldown` | 200 | Cooldown period between warnings |

### Advanced Options:
| Key | Default | Description |
|-----|---------|-------------|
| `adjust_on_effective_grads` | true | Use effective gradients for weight adjustments |
| `force_probe_init_steps` | 1 | Forced probe steps to seed EMA at startup |
| `reset_protection_on_resume` | false | Reset protection baseline when resuming training |

### Example:
```yaml
dynamic_weights:
  enable: true
  target_ratio_U: 1.0
  target_ratio_Lk: 0.3
  target_ratio_Res: 0.15
  update_every: 5
  w_res_bounds: [0.01, 10.0]
  protection_grace_steps: 500
  max_rel_degradation: 0.35
```

## 9. Gradient Conflict Resolution (`grad_conflict`)

Multi-task gradient conflict mitigation using various algorithms.

| Key | Default | Description |
|-----|---------|-------------|
| `enable` | false | Enable gradient conflict resolution |
| `warmup_epochs` / `warmup` | 0 | Epochs before conflict resolution becomes active |
| `every` | 0 | Apply conflict resolution every N epochs (0 = disabled) |
| `method` | "none" | Algorithm: none, pcgrad, gradvac, mgda_fw, cagrad_simplified |
| `log_stats_every` | null | Log conflict statistics every N steps |
| `params` | {} | Method-specific parameters |

### Method-Specific Parameters:

#### PCGrad:
```yaml
params:
  pcgrad:
    pair_shuffle: true  # Randomize projection order
```

#### GradVac:
```yaml
params:
  gradvac:
    beta: 0.5          # Conflict removal intensity [0,1]
```

#### MGDA-FW:
```yaml
params:
  mgda_fw:
    iters: 20          # Frank-Wolfe iterations
    tol: 1.0e-8        # Convergence tolerance
```

#### CAGrad-Simplified:
```yaml
params:
  cagrad_simplified:
    gamma: 0.05        # Regularization weight
    steps: 30          # Gradient descent steps
    lr: 0.2            # Learning rate
```

### Example:
```yaml
grad_conflict:
  enable: true
  method: "pcgrad"
  every: 5              # Apply every 5 epochs
  log_stats_every: 100
  params:
    pcgrad:
      pair_shuffle: true
```

## Configuration Inheritance

The system supports hierarchical configuration inheritance through `base_config`:

```yaml
base_config: configs/default.yaml

experiment:
  name: "my_experiment"
  
# Override specific settings
training:
  learning_rate: 5e-4
  num_epochs: 5000

model:
  hidden_dim: 512
```

The inheritance system performs deep merging where the child configuration overrides specific fields while inheriting all others from the base.

## Best Practices

### 1. Start with Default Configuration
```yaml
base_config: configs/default.yaml
experiment:
  name: "my_baseline"
```

### 2. Gradual Complexity Introduction
```yaml
# Phase 1: Anchor-only training
loss_weights:
  w_U_initial: 1.0
  w_res_initial: 0.0

# Phase 2: Add physics gradually
# loss_weights:
#   w_res_initial: 0.1
#   w_res_final: 1.0
```

### 3. Monitor Gradient Conflicts
```yaml
training:
  probe_gradients: true
  probe_every: 100
  probe_alignment: true

# Add conflict resolution if needed
grad_conflict:
  enable: true
  method: "pcgrad"
```

### 4. Use Dynamic Weight Balancing
```yaml
dynamic_weights:
  enable: true
  target_ratio_U: 1.0
  target_ratio_Res: 0.3
  protection_grace_steps: 300
```

This configuration system provides fine-grained control over all aspects of NNFE training while maintaining sensible defaults and supporting incremental complexity introduction through inheritance.

## Troubleshooting & FAQ

### Dynamic Weights Protection Issues

**Q: Why is "PROTECTED" being triggered frequently?**

A: The dynamic protection mechanism is too sensitive. The v10.4.4/5/6 experiments have relaxed settings:
- `protection_grace_steps: 500` (extended grace period)
- `protection_freeze_steps: 50` (shorter freeze duration)
- `max_rel_degradation: 0.35` (more tolerant of RMSE degradation)
- `protection_baseline_percentile: 50` (use median instead of best)
- `protection_activation_patience: 4` (require more consecutive breaches)
- `protection_check_window: 100` (larger comparison window)

For even more aggressive physics training, consider further relaxing:
```yaml
dynamic_weights:
  protection_grace_steps: 1000      # Longer grace period
  protection_freeze_steps: 30       # Shorter freeze
  max_rel_degradation: 0.5          # 50% degradation tolerance
  protection_baseline_percentile: 70 # Use 70th percentile baseline
  protection_activation_patience: 6  # Require 6 consecutive breaches
```

**Q: My w_res weight reached 100% in v10.4.6 - is this expected?**

A: Yes, this indicates successful ramping. With relaxed protection, the system can increase physics weights more aggressively while maintaining anchor quality.

### Gradient Probing and Alignment

**Q: Why don't I see cos/sign alignment metrics in my logs?**

A: Gradient alignment metrics require both conditions:
1. `probe_gradients: true` - Enables gradient probing (expensive)
2. `probe_alignment: true` - Enables alignment computation

Example configuration:
```yaml
training:
  probe_gradients: true    # Enable gradient probing
  probe_every: 200        # Probe every 200 steps
  probe_alignment: true   # Compute cos/sign alignment
```

The alignment metrics appear as:
```
g_cos_U_Res=-0.23 g_signpos_U_Res=0.34 g_cos_U_Lk=0.67 g_signpos_U_Lk=0.82
```

**Note**: Gradient probing adds significant computational overhead (3x backward passes) and should be used judiciously.

### Configuration Inheritance Issues

**Q: My base_config changes aren't being applied**

A: Ensure the path is correct and the inheritance chain is valid:
```yaml
base_config: configs/default.yaml  # Correct path
# OR
base_config: v10.4.1.yaml         # Relative to configs/
```

Deep merging means child configs only need to specify overrides, not complete sections.