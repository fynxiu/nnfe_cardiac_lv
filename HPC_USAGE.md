# HPC Usage Guide for NNFE Training

This guide provides comprehensive instructions for running NNFE training experiments on HPC clusters with SLURM job scheduler.

## Quick Start

### 1. Initial Setup on HPC

```bash
# Clone and setup project (example - use your actual repo name)
cd /data/$USER
git clone <your-repo-url> <your-project-name>
cd <your-project-name>

# Create conda environment
conda create -n nnfe python=3.11 -y
conda activate nnfe
pip install -r requirements.txt

# Create necessary directories
mkdir -p logs runs
```

### 2. Submit Your First Job

The job submission script automatically finds your project directory, so you can submit from anywhere:

```bash
# Submit from project directory (most common)
cd /data/$USER/your-project-name
sbatch submit_job.sh

# Or submit from anywhere - it will auto-detect the project location
sbatch /data/$USER/your-project-name/submit_job.sh configs/default.yaml my_experiment
```

**Flexible submission options**:
```bash
# Submit with default configuration
sbatch submit_job.sh

# Submit with specific experiment name
sbatch submit_job.sh configs/default.yaml my_first_experiment

# Submit quick test
sbatch submit_job.sh configs/quick_test.yaml quick_test --epochs 100
```

### 3. Smart Project Directory Detection

The system automatically locates your NNFE project using multiple detection methods:

**Detection Priority Order**:
1. **SLURM Submit Directory**: Uses `$SLURM_SUBMIT_DIR` (most reliable)
2. **Current Directory**: Checks if current directory contains `train_nnfe.py`
3. **Search `/data/$USER`**: Scans subdirectories for NNFE projects
4. **Common Names**: Checks `nnfe_loss`, `nnfe`, `PMG` directories

**Benefits**:
- ✅ Submit jobs from any directory
- ✅ Multiple project locations supported  
- ✅ No hardcoded paths to maintain
- ✅ Detailed error messages if project not found

**Usage Examples**:
```bash
# All of these work automatically:
cd /data/$USER/my_nnfe_project && sbatch submit_job.sh
cd /data/$USER/research/cardiac_ml && sbatch submit_job.sh  
cd /home/$USER && sbatch /data/$USER/any_project_name/submit_job.sh
```

### 4. Monitor Jobs

```bash
# Source utilities (recommended: add to ~/.bashrc)
source job_utils.sh

# Watch your jobs
watch_jobs --watch

# Follow logs in real-time
follow_job <job_id>
```

## Configuration Management

### Automatic Experiment Naming

If you don't specify `--experiment`, the system generates intelligent names:

```bash
# This will generate names like: h256d6_0903_1425
sbatch submit_job.sh configs/default.yaml

# This will generate: h512d8_lr1e-4_bs16_0903_1425
sbatch submit_job.sh configs/high_capacity.yaml
```

**Naming Convention**:
- `h{hidden_dim}d{depth}` - Model architecture
- `lr{rate}` - Learning rate (if non-default)
- `bs{size}` - Batch size (if non-default)
- `drop{rate}` - Dropout (if > 0)
- `ln` - Layer normalization (if enabled)
- `barrier{weight}` - Barrier weight (if non-default)
- `MMDD_HHMM` - Timestamp

### Version Control Strategy

**Tracked files** (committed to git):
- `configs/default.yaml` - Base template
- `configs/quick_test.yaml` - Development template
- `configs/README.md` - Documentation

**Personal configs** (ignored by git):
```bash
# Create your own configs (automatically ignored)
cp configs/default.yaml configs/my_ablation_study.yaml
# Edit configs/my_ablation_study.yaml
sbatch submit_job.sh configs/my_ablation_study.yaml ablation_dropout
```

## Job Management

### Job Submission Scripts

#### Basic Submission
```bash
# submit_job.sh [config_file] [experiment_name] [additional_args]
sbatch submit_job.sh
sbatch submit_job.sh configs/default.yaml
sbatch submit_job.sh configs/default.yaml my_exp
sbatch submit_job.sh configs/default.yaml my_exp --epochs 1000 --lr 1e-4
```

#### Job Script Configuration
The `submit_job.sh` script includes:
```bash
#SBATCH --time=24:00:00          # 24 hours max
#SBATCH --gres=gpu:1             # 1 GPU
#SBATCH --mem=32G                # 32GB RAM
#SBATCH --cpus-per-task=4        # 4 CPU cores
```

**Adjust these parameters** based on your experiment needs.

### Job Monitoring Utilities

Source the utilities for enhanced job management:
```bash
# Add to ~/.bashrc for persistent access
echo "source /data/$USER/nnfe_loss/job_utils.sh" >> ~/.bashrc
```

#### Available Commands

**Job Control**:
```bash
submit_job [config] [name] [args]     # Submit new job
watch_jobs [--watch]                  # Monitor jobs
cancel_job <job_id>                   # Cancel job
job_info <job_id>                     # Job details
```

**Log Management**:
```bash
job_logs <job_id> [lines]             # Show recent logs
follow_job <job_id>                   # Real-time log following
clean_logs [days]                     # Clean old logs
```

**Experiment Tracking**:
```bash
list_experiments [limit]              # List recent experiments
show_experiment <hash>                # Show experiment details
compare_experiments <hash1> <hash2>   # Compare experiments
```

**Cluster Information**:
```bash
gpu_status                           # GPU availability
list_configs                         # Available configs
show_help                           # Show all commands
```

## Experiment Management

### Tracking and Comparison

The system automatically tracks all experiments:

```bash
# List recent experiments
list_experiments 10

# Show specific experiment
show_experiment 1af94e2b

# Compare two experiments
compare_experiments 1af94e2b 2bc8f5a1
```

### Duplicate Detection

The system prevents duplicate experiments:
```bash
# If configuration already exists, you'll see:
⚠️  Similar experiment found: h256d6_0902_1423
   Status: completed | Loss: 0.003421
   Output: runs/h256d6_0902_1423
💡 Consider using --experiment to specify a unique name
```

## Best Practices

### 1. Environment Management

```bash
# Always activate environment in job scripts
conda activate nnfe

# Set GPU preferences
export JAX_PLATFORMS=gpu
```

### 2. Resource Planning

**Quick tests** (< 1 hour):
```bash
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
```

**Full training** (8-24 hours):
```bash
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
```

**Large scale** (> 1 day):
```bash
#SBATCH --time=72:00:00
#SBATCH --gres=gpu:2  # Requires approval
#SBATCH --mem=64G
```

### 3. Configuration Strategy

```bash
# Development phase - use quick tests
sbatch submit_job.sh configs/quick_test.yaml dev_test --epochs 50

# Hyperparameter search - create multiple configs
for lr in 1e-3 1e-4 5e-4; do
    config="configs/lr_${lr}.yaml"
    cp configs/default.yaml "$config"
    # Edit learning rate in $config
    sbatch submit_job.sh "$config" "lr_study_${lr}"
done

# Production runs - use descriptive names
sbatch submit_job.sh configs/final_model.yaml paper_results_v1
```

### 4. Log Management

```bash
# Monitor training progress
follow_job 12345

# Check for errors
job_logs 12345 100 | grep -i error

# Clean old logs regularly
clean_logs 7  # Remove logs older than 7 days
```

### 5. Result Organization

```bash
# Results are automatically organized:
runs/
├── h256d6_0903_1425/
│   ├── checkpoints/
│   ├── plots/
│   └── config.yaml
├── my_experiment_0903_1430/
│   ├── checkpoints/
│   ├── plots/
│   └── config.yaml
└── ...

# Access results
ls runs/my_experiment_0903_1430/
python experiment_cli.py show 1af94e2b
```

## Troubleshooting

### Common Issues

**Job fails immediately**:
```bash
# Check logs
job_logs <job_id>

# Common causes:
# 1. Wrong conda environment
# 2. Missing data files
# 3. GPU not available
# 4. Incorrect paths
```

**GPU not detected**:
```bash
# In job script, check:
nvidia-smi
echo $CUDA_VISIBLE_DEVICES

# Set fallback
export JAX_PLATFORMS=cpu
```

**Out of memory**:
```bash
# Reduce batch size in config
training:
  batch_size: 4  # Instead of 8

# Or request more memory
#SBATCH --mem=64G
```

**Long queue times**:
```bash
# Check cluster status
squeue
gpu_status

# Use shorter time limits for quicker scheduling
#SBATCH --time=04:00:00  # Instead of 24:00:00
```

### Getting Help

1. **Check job status**: `squeue -u $USER`
2. **View job logs**: `job_logs <job_id>`
3. **Check cluster resources**: `gpu_status`
4. **List available partitions**: `sinfo`
5. **Contact HPC support** with job ID and error logs

## Advanced Usage

### Batch Experiments

```bash
# Submit multiple experiments
for config in configs/experiment_*.yaml; do
    name=$(basename "$config" .yaml)
    sbatch submit_job.sh "$config" "$name"
done
```

### Custom Job Scripts

Create specialized job scripts for different scenarios:

```bash
# quick_job.sh - for development
#SBATCH --time=01:00:00
#SBATCH --mem=16G

# long_job.sh - for production
#SBATCH --time=72:00:00 
#SBATCH --mem=64G

# multi_gpu_job.sh - for large models (requires approval)
#SBATCH --gres=gpu:2
```

### Integration with External Tools

```bash
# Use with Weights & Biases
export WANDB_PROJECT="nnfe-hpc"
python train_nnfe.py --config configs/default.yaml

# Use with TensorBoard
tensorboard --logdir runs/ --host 0.0.0.0
```

## Summary

This HPC setup provides:

1. **Automated job submission** with intelligent defaults
2. **Experiment tracking** and duplicate prevention
3. **Comprehensive monitoring** tools
4. **Flexible configuration** management
5. **Best practices** for cluster usage

The system handles experiment naming, configuration management, and result tracking automatically, letting you focus on research rather than infrastructure.