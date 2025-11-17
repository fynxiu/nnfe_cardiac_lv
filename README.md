# NNFE Cardiac LV - Physics-Informed Neural Network Training

Neural Network Finite Element (NNFE) training system for physics-informed cardiac mechanics using **pure virtual work principle** (penalty method) without FEM supervision. Implemented with JAX/Flax following Motiwale et al. 2024 approach.

## Key Features

✅ **Pure Physics-Informed Method**: No pre-computed training data required - learns from virtual work residuals only
✅ **Flexible Architectures**: Global field output or per-node shared MLP with pressure-only or coordinate inputs
✅ **Advanced Optimizers**: Adam, AdamW, SGD, RMSprop, Adagrad, AdaBelief with gradient clipping
✅ **Learning Rate Schedules**: Exponential, linear, step drop, cosine annealing, manual warmup
✅ **Automatic GPU/CPU Detection**: Seamless CUDA support with CPU fallback
✅ **Pressure Sampling Strategies**: Manual lists, linear/log spacing, log-normalized inputs
✅ **Stability Monitoring**: Real-time Jacobian tracking to prevent element inversion
✅ **Checkpoint Management**: Resume training with optional optimizer reset and LR override

## Quick Start

### Environment Setup
```bash
# Create Python 3.11+ environment (Conda recommended)
conda create -n nnfe python=3.11 -y
conda activate nnfe

# Install dependencies
pip install -r requirements/cpu.txt        # For CPU-only training
# OR
pip install -r requirements/gpu-cu121.txt  # For GPU training (CUDA 12.1)
```

### Verify Installation
```bash
# Run smoke tests to verify setup
python run_test.py --smoke

# Run full test suite
python run_test.py
```

## Training NNFE Models

### Basic Training

The training script uses command-line arguments (no YAML config required):

```bash
# Quick test with default settings (global architecture, 500k steps)
python nnfe/train.py \
  --pressures "0.001,0.01,0.1,1.0,10.0,20.0" \
  --steps 100000 \
  --lr_init 3e-5 \
  --lr_final 1e-7

# Full training with manual pressure range
python nnfe/train.py \
  --pressure_scale manual \
  --pressures "0.001,0.01,0.1,1.0,10.0,20.0" \
  --steps 500000 \
  --layers 6 \
  --width 256 \
  --batch_size 0
```

### Network Architecture Options

**Architecture Modes:**
- `--nn_architecture global` (default): Single network mapping pressure → full displacement field
- `--nn_architecture per_node`: Per-node shared MLP (requires more memory)

**Input Modes:**
- `--nn_input_mode pressure_only` (default): Network input is only pressure scalar
- `--nn_input_mode coord_and_pressure`: Input includes normalized coordinates + pressure

**Pressure Transformation:**
- `--pressure_mode log_normalized` (default): Log-scale normalization of pressures
- `--pressure_mode raw`: Use raw pressure values

### Key Training Parameters

**Model Configuration:**
- `--layers 6` - Number of hidden layers (default: 6)
- `--width 256` - Hidden layer width (default: 256)
- `--activation elu` - Activation function: elu, relu, tanh (default: elu)

**Training Settings:**
- `--steps 500000` - Total training steps (default: 500k)
- `--batch_size 0` - Batch size (0 = use all samples, default: 0)
- `--lr_init 3e-5` - Initial learning rate (default: 3e-5)
- `--lr_final 1e-7` - Final learning rate (default: 1e-7)
- `--lr_schedule exponential` - LR schedule: exponential, linear, step_drop, cosine, manual_warmup

**Optimizer Options:**
- `--optimizer adam` - Optimizer: adam, adamw, sgd, rmsprop, adagrad, adabelief (default: adam)
- `--grad_clip 0.1` - Gradient clipping norm (default: 0.1)
- `--l2_reg 1e-5` - L2 regularization weight (default: 1e-5)

**Physics Parameters:**
- `--e_scale 1.0` - Scale factor for Young's moduli E1/E2/E3
- `--g_scale 1.0` - Scale factor for shear moduli G12/G23/G31
- `--residual_normalize` - Enable residual normalization (enabled by default)
- `--no-residual-normalize` - Disable residual normalization

**Pressure Generation:**
- `--pressure_scale manual` - Manual pressure list (use with `--pressures`)
- `--pressure_scale linear` - Linear spacing (use with `--pressure_range`)
- `--pressure_scale log` - Logarithmic spacing
- `--pressures "0.001,0.01,0.1,1.0,10.0,20.0"` - Comma-separated pressure values
- `--pressure_range "0.001,20.0,20"` - Format: min,max,count

### Checkpoint Management

```bash
# Training with checkpoints (auto-generated directory)
python nnfe/train.py --save_every 5000

# Resume from latest checkpoint
python nnfe/train.py --resume --ckpt_dir runs/20250117_143000

# Resume from specific checkpoint
python nnfe/train.py --checkpoint_path runs/20250117_143000/checkpoint_step_050000.pkl

# Resume with optimizer reset and new learning rate
python nnfe/train.py --resume --reset_optimizer --override_lr_init 1e-5
```

### Training Outputs

Training outputs are saved to `runs/YYYYMMDD_HHMMSS/`:
```
runs/20250117_143000/
├── checkpoint_step_005000.pkl    # Periodic checkpoints
├── checkpoint_step_010000.pkl
├── ...
├── checkpoint_step_500000.pkl    # Final checkpoint
├── model_params.pkl              # Final model parameters only
└── training_log.csv              # Complete training metrics
```

**Training Log Metrics:**
- **Loss Components**: `loss_total`, `loss_residual`, `loss_l2`
- **Jacobian Statistics**: `J_min`, `J_max`, `mean_abs_log_J` (element stability)
- **Gradient Norms**: `grad_norm_raw`, `grad_norm_clipped_only`, `grad_norm_final`
- **Pressure Stats**: `p_min`, `p_max`, `p_mean` (per batch)
- **Training Progress**: `step`, `lr`, `loss_delta_last`, `loss_delta_window`

## Inference / Prediction

Use `nnfe/prediction.py` to load a checkpoint from `nnfe/train.py` and produce displacement predictions (and residual metrics) for specific pressures:

```bash
python nnfe/prediction.py \
  --checkpoint runs/full_training/final_checkpoint.pkl \
  --feb-mesh data/1x16x10/p2_1x16x10.feb \
  --pressure 0.5 \
  --output-dir outputs/preds_0p5
```

Key flags:
- `--pressure` or `--pressures 0.5,1,2` to select evaluation pressures (defaults to a sweep)
- `--layers / --width / --activation` to override architecture metadata if it differs from checkpoint hints
- `--compare-true` to compute physics residuals against FEBio references
- `--output-dir` to control where displacement text dumps are saved (`outputs/preds_*` by default)

The script shares the same CUDA/CPU auto-detection logic as training and writes per-pressure displacement files plus optional residual summaries.

### Advanced Training Examples

**Custom Architecture Training:**
```bash
# Larger model with per-node architecture
python nnfe/train.py \
  --nn_architecture per_node \
  --nn_input_mode coord_and_pressure \
  --layers 8 \
  --width 512 \
  --activation tanh \
  --steps 1000000

# High-pressure weighting for better accuracy at extreme loads
python nnfe/train.py \
  --pressures "0.001,0.01,0.1,1.0,10.0,20.0,30.0" \
  --weight_high_p "p>=10:2.0" \
  --steps 500000
```

**Different Learning Rate Schedules:**
```bash
# Cosine annealing with early stopping
python nnfe/train.py \
  --lr_schedule cosine \
  --lr_init 1e-4 \
  --lr_final 1e-6 \
  --lr_drop_step 300000 \
  --steps 500000

# Manual warmup schedule
python nnfe/train.py \
  --lr_schedule manual_warmup \
  --lr_init 3e-5 \
  --lr_mid 1e-5 \
  --lr_final 1e-7 \
  --lr_warmup_steps 1000 \
  --lr_plateau_end 120000 \
  --steps 500000
```

**Alternative Optimizers:**
```bash
# AdamW with weight decay
python nnfe/train.py \
  --optimizer adamw \
  --weight_decay 1e-4 \
  --lr_init 1e-4

# SGD with momentum
python nnfe/train.py \
  --optimizer sgd \
  --sgd_momentum 0.9 \
  --lr_init 1e-3 \
  --lr_final 1e-5
```

**Multi-GPU Training:**
```bash
# JAX will automatically detect and use available GPUs
# Force GPU if available:
JAX_PLATFORMS=gpu python nnfe/train.py --steps 500000

# Force CPU-only (useful for debugging):
JAX_PLATFORMS=cpu python nnfe/train.py --steps 10000
```

**Material Parameter Scaling:**
```bash
# Scale Young's modulus and shear modulus
python nnfe/train.py \
  --e_scale 2.0 \
  --g_scale 1.5 \
  --steps 500000
```

## Debugging and Monitoring

### Training Inspection

The training script provides detailed real-time monitoring:

```bash
# Enable debug output with preview at specific pressure
python nnfe/train.py \
  --debug_level 1 \
  --preview_pressure 2.0 \
  --log_interval 100

# More verbose debugging
python nnfe/train.py \
  --debug_level 3 \
  --log_interval 50
```

**Debug Levels:**

- `0`: Minimal output (loss only)
- `1`: Standard training metrics (default)
- `2`: Detailed gradient and displacement statistics
- `3`: Most verbose with per-node displacement previews

**Preview Displacement Output** (printed every `log_interval` steps):

```
U predictions (first 11 nodes, p=2.000e+00, input=1.234e-01):
  node  0: [  0.00123456,   0.00234567,   0.00345678]
  node  1: [  0.00456789,   0.00567890,   0.00678901]
  ...
||U_pred||_rms (min p=1.000e-03) = 1.234e-04
||U_pred||_rms (median p=1.000e+00) = 5.678e-03
||U_pred||_rms (max p=2.000e+01) = 2.345e-02
```

### Training Logs

The training log CSV contains comprehensive metrics:

```python
import pandas as pd
log = pd.read_csv("runs/20250117_143000/training_log.csv")

# Plot loss curves
import matplotlib.pyplot as plt
plt.plot(log['step'], log['loss_total'], label='Total Loss')
plt.plot(log['step'], log['loss_residual'], label='Residual Loss')
plt.xlabel('Training Step')
plt.ylabel('Loss')
plt.legend()
plt.yscale('log')
plt.show()

# Check stability (Jacobian determinants)
plt.plot(log['step'], log['J_min'], label='J_min')
plt.plot(log['step'], log['J_max'], label='J_max')
plt.axhline(y=0, color='r', linestyle='--', label='Inversion threshold')
plt.legend()
plt.show()
```

### Remote Debugging

For VSCode remote debugging:

```bash
# Set environment variable before training
WAIT_FOR_DEBUG=1 python nnfe/train.py --steps 10000

# Then attach VSCode debugger to port 5678
```

## Development and Testing

### Unit Tests
```bash
# Run all tests
pytest -q

# Test specific modules
pytest -q tests/test_models_jax.py     # Neural network models
pytest -q tests/test_losses_jax.py     # Physics-informed losses  
pytest -q tests/test_train_jax.py      # Training infrastructure
pytest -q tests/test_config.py         # Configuration system
pytest -q tests/test_monitoring.py     # Training monitoring

# Test specific functionality
pytest -q tests/test_volume_utils.py::test_monotonic_volume_loss_pairs
```

### Code Quality
```bash
# Format code
black .

# Lint code  
ruff check .

# Type checking (if using mypy)
mypy . --ignore-missing-imports
```

### Integration Tests
```bash
# Quick smoke test
python run_test.py --smoke

# Full integration test suite
python run_test.py
```

## Evaluation Tools

### Interpolation Error Report

Use `tools/interpolation_error_report.py` to quantify how NNFE predictions compare to FEBio results across training and interpolation pressures:

```bash
python tools/interpolation_error_report.py \
  --pred-dir temp/prediction/10_1x16x10 \
  --ref-dir temp/febio/10_1x16x10 \
  --train-pressures 1,2,3,4,5,6,7,8 \
  --output-dir temp/analysis/interpolation
```

The script produces:
- `per_pressure_metrics.csv` with mean/max/RMS errors for every pressure
- `category_summary.csv` and `interpolation_report.md` comparing training vs interpolation pressures
- Mean/max error plots (can be skipped via `--no-plots`)

## System Requirements

- **Python**: 3.11+
- **Dependencies**: JAX, Flax, Optax, NumPy, matplotlib, PyYAML
- **Hardware**: CPU training supported, GPU recommended for large models
- **Memory**: ~4GB RAM for default configuration
- **Storage**: ~100MB for model outputs per experiment

## Data Format and Physics

### Required Mesh Data

The training system uses **pure penalty method** and only requires mesh geometry:

```
data/
└── 1x16x10/
    └── p2_1x16x10.feb            # FEBio mesh file (required)
```

**Mesh Requirements:**

- **Format**: FEBio (.feb) XML format
- **Elements**: Supports hex8 (8-node hexahedral) and penta6 (6-node pentahedral) elements
- **Boundary Conditions**: NodeSet definitions for Dirichlet BCs (fixed nodes)
- **Surface Loading**: Named surfaces for pressure loading (e.g., "PressureLoad1")
- **Coordinates**: Reference coordinates for all nodes

**No Training Data Required**: Unlike supervised methods, this implementation does not require:

- Pre-computed displacement solutions (`displacement_*.txt`)
- Element pressure fields (`element_ep.txt`)
- Lagrange multipliers (`element_Lk.txt`)

### Physics-Informed Loss

The training uses **pure virtual work principle** (penalty method):

```python
# Physics loss computed from virtual work residual
loss_residual = residual_loss_native_penalty_only(
    X_ref=X_ref,           # Reference coordinates
    U=U_pred,              # Predicted displacements
    p_ext=p_ext,           # External pressure
    params=material_params, # Material properties
    fixed_mask=fixed_mask, # Boundary conditions
)
```

**Material Parameters** (default values in code):

- **Orthotropic Young's moduli**: E1, E2, E3 = 10.0 MPa
- **Shear moduli**: G12, G23, G31 = 5.0 MPa
- **Poisson's ratios**: ν12, ν23, ν31 = 0.0
- **Fung parameter**: c_fung = 10.0
- **Bulk modulus**: k_bulk = 1000.0 MPa

These can be scaled using `--e_scale` and `--g_scale` flags.

**Stability Monitoring**:

- **Jacobian determinant (J)**: Tracked per element to ensure mesh validity
- J > 0 for all elements ensures no inverted elements
- `mean_abs_log_J` measures deviation from volume preservation

For detailed mathematical formulation, see the paper: Motiwale et al. 2024.
