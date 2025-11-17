# NNFE Project

Neural Network Finite Element (NNFE) training system for physics-informed cardiac mechanics using three-field formulation with JAX/Flax.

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

### Quick Training Test
```bash
# Test training pipeline with minimal configuration
python train_nnfe.py --config configs/quick_test.yaml --experiment my_test_run

# This runs for 50 epochs with a small 64x2 model to verify everything works
```

### Full Training
```bash
# Train with default configuration (2000 epochs, 256x6 model)
python train_nnfe.py --config configs/default.yaml --experiment full_training

# Train with custom parameters
python train_nnfe.py --config configs/default.yaml \
    --experiment custom_run \
    --epochs 1000 \
    --lr 5e-4 \
    --batch-size 16
```

### Configuration Options

**Pre-defined Configurations:**
- `configs/default.yaml` - Full training setup (256x6 MLP, 2000 epochs)
- `configs/quick_test.yaml` - Fast testing setup (64x2 MLP, 50 epochs)

**Command Line Options:**
- `--config path/to/config.yaml` - Load configuration file
- `--experiment name` - Set experiment name for outputs
- `--epochs N` - Override number of training epochs  
- `--lr X` - Override learning rate
- `--batch-size N` - Override batch size
- `--device cpu|gpu|auto` - Force device selection
- `--output-dir path` - Set output directory (default: `runs/`)
- `--resume path/to/checkpoint.pkl` - Resume from checkpoint

### Training Outputs

Training outputs are saved to `runs/experiment_name/`:
```
runs/my_experiment/
├── training.log                    # Detailed training logs
├── latest_progress.png            # Real-time training plots  
├── training_progress_epoch_*.png  # Periodic progress snapshots
├── metrics.json                   # Complete training metrics
├── checkpoint_epoch_*.pkl         # Periodic checkpoints
└── final_checkpoint.pkl          # Final model state
```

**Key Training Metrics:**
- **Loss Components**: Residual, anchor (U, L_k), barrier, monotonic losses
- **Element Dilatation (eJ)**: Mean, std, min, max, violation count
- **Physics Constraints**: Volume preservation, incompressibility
- **Training Stats**: Learning rate, gradient norms, timing

### Advanced Training

**Custom Configuration:**
```yaml
# my_config.yaml
model:
  hidden_dim: 512
  depth: 8
  dropout_rate: 0.1

training:  
  num_epochs: 3000
  batch_size: 12
  learning_rate: 2e-3
  optimizer: "adam"

# ... see configs/default.yaml for full options
```

**Multi-GPU Training:**
```bash
# Set GPU backend (if available)
JAX_PLATFORMS=gpu python train_nnfe.py --config configs/default.yaml
```

**Resume Training:**
```bash
# Resume from checkpoint  
python train_nnfe.py --resume runs/my_experiment/checkpoint_epoch_001000.pkl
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

## Data Format

**Required Data Structure:**
```
data/
└── 1x16x10/                      # Main dataset
    ├── p2_1x16x10.feb            # Reference mesh (FEBio format)
    ├── 1e-4/                     # Pressure case 1e-4
    │   ├── displacement_*.txt    # Reference displacements
    │   ├── element_ep.txt        # Reference element pressures
    │   └── element_Lk.txt        # Reference Lagrange multipliers
    ├── 1e-3/                     # Pressure case 1e-3 (similar structure)
    ├── 1e-2/                     # Additional pressure cases...
    └── ...
```

The system supports:
- **Mesh Formats**: FEBio (.feb) with hex8 and penta6 elements
- **Boundary Conditions**: NodeSet definitions for Dirichlet BCs
- **Surface Loading**: Named surfaces (e.g., "PressureLoad1")
- **Anchor Data**: Reference solutions for supervised learning

For detailed mathematical formulation, see `docs/LOSS_DESIGN_EN.md`.
