# Experiment Management System

## Overview

The NNFE project includes a comprehensive experiment management system that automatically:
- **Prevents duplicate experiments** by detecting identical configurations
- **Generates intelligent experiment names** based on key parameters
- **Tracks experiment history** with SQLite database
- **Provides configuration summaries** for easy comparison

## Key Features

### 1. Automatic Duplicate Detection

When you run training, the system checks if the same configuration has been run before:

```bash
# If this exact config was run before, you'll see:
python train_nnfe.py --config configs/default.yaml

⚠️  Similar experiment found: h256d6_0903_1205
   Status: completed | Loss: 0.003421  
   Output: runs/h256d6_0903_1205
💡 Consider using --experiment to specify a unique name, or check previous results
```

### 2. Intelligent Naming

Experiment names automatically reflect key configuration differences:

```bash
# Default config gets basic name
h256d6_0903_1205

# Different learning rate 
h256d6_lr5e-04_0903_1206  

# Different architecture with features
h512d8_drop0.1_ln_lr2e-03_0903_1207

# Different data setup
h256d6_p1e-05_1e-01_barrier1e-04_0903_1208
```

### 3. Configuration Hash System

Each configuration gets a unique 16-character hash based on **training-relevant parameters only**:
- Model architecture (hidden_dim, depth, dropout_rate, use_ln)
- Training parameters (learning_rate, batch_size, optimizer, etc.)
- Loss weights and barrier configuration
- Data setup (mesh_path, pressure_range, anchor configuration)

**Excluded from hash**: Output directories, logging frequencies, experiment names

## Using the System

### Training Integration

The experiment management is **automatically integrated** into `train_nnfe.py`:

```bash
# Normal training - automatic experiment management
python train_nnfe.py --config configs/default.yaml

# Specify custom experiment name to override automatic naming
python train_nnfe.py --config configs/default.yaml --experiment my_custom_name

# Training output includes experiment tracking info
📊 Setting up experiment management...
🏷️  Experiment: h256d6_0903_1215
🔍 Config hash: 9fb79890...
```

### Command Line Interface

Use `experiment_cli.py` for experiment management tasks:

```bash
# List recent experiments
python experiment_cli.py list --limit 10

# Check if config would be duplicate before running
python experiment_cli.py check configs/my_config.yaml

# Generate experiment name without running
python experiment_cli.py name configs/my_config.yaml --show-summary

# Find similar experiments to current config
python experiment_cli.py similar configs/my_config.yaml

# Compare two experiments by hash
python experiment_cli.py compare abc12345 def67890

# Export all experiment data for analysis
python experiment_cli.py export my_experiments.json
```

### Example Workflow

```bash
# 1. Check if your configuration would be duplicate
python experiment_cli.py check configs/my_config.yaml

# 2. If not duplicate, generate preview of experiment name
python experiment_cli.py name configs/my_config.yaml --show-summary

# 3. Run training (experiment automatically registered)
python train_nnfe.py --config configs/my_config.yaml

# 4. Later, find similar experiments for comparison
python experiment_cli.py similar configs/my_config.yaml --limit 5
```

## Database Storage

Experiments are stored in `experiments.db` (SQLite) with:
- Configuration hash and full config JSON
- Experiment name and output directory  
- Start/end times and final metrics
- Status tracking (running/completed/failed/interrupted)
- Notes and metadata

## Configuration Summary Format

Each experiment config gets summarized for easy comparison:

```json
{
  "model_architecture": "256×6 MLP",
  "training_setup": {
    "epochs": 2000,
    "batch_size": 8, 
    "learning_rate": 0.001,
    "optimizer": "adamw"
  },
  "model_features": {
    "dropout_rate": 0.0,
    "layer_norm": false
  },
  "loss_weights": {
    "residual": "1.0 → 1.0",
    "barrier": "0.0 → 0.001", 
    "anchor_U": "0.0 → 1.0",
    "anchor_Lk": "0.0 → 1.0"
  },
  "data_setup": {
    "mesh_path": "data/1x16x10/p2_1x16x10.feb",
    "pressure_range": [0.0001, 1.0],
    "anchor_data": true
  }
}
```

## Benefits

✅ **No more duplicate work** - automatically prevents running identical configs  
✅ **Clear experiment tracking** - see what you've tried and what worked  
✅ **Intelligent organization** - names reflect what's different about each experiment  
✅ **Easy comparison** - find and compare similar experiments  
✅ **Persistent history** - never lose track of previous results  
✅ **Configuration validation** - catch config errors before long training runs

The system addresses key experiment management challenges:
- Eliminates need for manual configuration version control
- Provides automatic duplicate detection with result previews  
- Creates intuitive experiment names that reflect configuration differences