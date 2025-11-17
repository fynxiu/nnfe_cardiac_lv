# Configuration Files

This directory contains YAML configuration files for NNFE training experiments.

## Version Control Policy

- **Tracked files** (committed to git):
  - `default.yaml` - Default configuration template
  - `quick_test.yaml` - Quick test configuration for development
  - `README.md` - This documentation

- **Ignored files** (not committed):
  - All other `*.yaml` files in this directory
  - Personal/experimental configurations
  - Generated configuration files

## Usage Patterns

### 1. Using Default Configuration
```bash
python train_nnfe.py --config configs/default.yaml
```

### 2. Creating Personal Configs
Create your own config files for experiments (they won't be committed):
```bash
cp configs/default.yaml configs/my_experiment.yaml
# Edit configs/my_experiment.yaml as needed
python train_nnfe.py --config configs/my_experiment.yaml --experiment my_run
```

Alternatively, you can provide a minimal override file and let the loader
deep‑merge it with `configs/default.yaml` (override wins). You can also
specify a different base config via `base_config`:
```bash
cat > configs/custom.yaml <<'EOF'
training:
  num_epochs: 50
  batch_size: 4
model:
  hidden_dim: 64
EOF

# This will load default.yaml as base and apply configs/custom.yaml overrides
python train_nnfe.py --config configs/custom.yaml --experiment my_run

# Use another config as the base (recursive bases allowed):
cat > configs/custom_from_base.yaml <<'EOF'
base_config: configs/anchor_overfit_v8.1_wU5.yaml

training:
  num_epochs: 1000  # only list differences
EOF

# Final = default.yaml + anchor_overfit_v8.1_wU5.yaml + above overrides (later wins)
python train_nnfe.py --config configs/custom_from_base.yaml --experiment my_run2

# HPC submission also works the same way
sbatch submit_job.sh configs/custom.yaml my_run
```

### 3. HPC Job Submission
```bash
sbatch submit_job.sh configs/default.yaml my_experiment_name
```

### 4. Auto-Generated Experiment Names
If you don't specify `--experiment`, the system generates intelligent names:
- `h256d6_0903_1425` (default config)
- `h512d8_lr1e-4_bs16_0903_1425` (non-default parameters included)

## Configuration Structure

All configs follow the structure defined in `config.py`:

```yaml
model:
  hidden_dim: 256
  depth: 6
  dropout_rate: 0.0
  use_ln: false

training:
  num_epochs: 2000
  batch_size: 8
  learning_rate: 1e-3
  warmup_epochs: 100
  optimizer: "adamw"
  weight_decay: 1e-4
  gradient_clip_norm: 1.0

loss_weights:
  w_res_initial: 1.0
  w_res_final: 1.0
  w_barrier_initial: 0.0
  w_barrier_final: 1e-3
  w_U_initial: 0.0
  w_U_final: 1.0
  w_Lk_initial: 0.0
  w_Lk_final: 1.0

barrier:
  eJ_min: 0.5
  eJ_max: 2.0
  softness: 50.0

data:
  mesh_path: "data/1x16x10/p2_1x16x10.feb"
  pressure_range: [1e-4, 10.0]
  num_pressure_points: 50
  anchor_dirs: ["data/1x16x10/1e-4", "data/1x16x10/1e-3"]
  anchor_pressures: [1e-4, 1e-3]

monitoring:
  log_every: 10
  plot_every: 100
  save_every: 500
  track_gradients: true
  patience: 0
```

## Best Practices

1. **Start with templates**: Copy `default.yaml` or `quick_test.yaml`
2. **Use descriptive names**: `configs/ablation_study_dropout.yaml`
3. **Don't commit personal configs**: They're automatically ignored
4. **Use experiment management**: Let the system track your runs
5. **Document major changes**: Update templates when architecture changes
