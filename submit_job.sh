#!/bin/bash

# ======== SLURM Job Configuration ========
#SBATCH --job-name=NNFE-training          # Name of the job
#SBATCH --time=24:00:00                   # Max wall time (24 hours for full training)
#SBATCH --open-mode=append                # Append to logs instead of overwriting
#SBATCH --output=logs/nnfe-%j.log         # Standard output log (%j = job ID)
#SBATCH --error=logs/nnfe-%j.err          # Standard error log
#SBATCH --gres=gpu:1                      # Request 1 GPU
#SBATCH --partition=slurmpartition        # Use default partition with GPU access
#SBATCH --mem=32G                         # Memory request
#SBATCH --cpus-per-task=4                 # CPU cores

# ======== Environment Setup ========
echo "=========================================="
echo "SLURM Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "=========================================="

# Dynamically find project directory
# Priority order: 1) ENV variable, 2) SLURM_SUBMIT_DIR, 3) current dir, 4) search in /data/$USER
PROJECT_DIR=""

# Method 0: Use environment variable if set
if [ -n "$NNFE_PROJECT_DIR" ] && [ -f "$NNFE_PROJECT_DIR/train_nnfe.py" ]; then
    PROJECT_DIR="$NNFE_PROJECT_DIR"
    echo "Using environment variable NNFE_PROJECT_DIR: $PROJECT_DIR"

# Method 1: Use SLURM submit directory (most reliable)
elif [ -n "$SLURM_SUBMIT_DIR" ] && [ -f "$SLURM_SUBMIT_DIR/train_nnfe.py" ]; then
    PROJECT_DIR="$SLURM_SUBMIT_DIR"
    echo "Using SLURM submit directory: $PROJECT_DIR"

# Method 2: Check if we're already in the project directory
elif [ -f "./train_nnfe.py" ] && [ -f "./submit_job.sh" ]; then
    PROJECT_DIR="$(pwd)"
    echo "Using current directory: $PROJECT_DIR"

# Method 3: Search for project in /data/$USER
else
    echo "Searching for NNFE project in /data/$USER..."
    for candidate in /data/$USER/*/train_nnfe.py; do
        if [ -f "$candidate" ]; then
            PROJECT_DIR="$(dirname "$candidate")"
            echo "Found project at: $PROJECT_DIR"
            break
        fi
    done
    
    # Last resort: check common directory names
    if [ -z "$PROJECT_DIR" ]; then
        for dir_name in nnfe_loss nnfe PMG; do
            if [ -f "/data/$USER/$dir_name/train_nnfe.py" ]; then
                PROJECT_DIR="/data/$USER/$dir_name"
                echo "Found project at: $PROJECT_DIR"
                break
            fi
        done
    fi
fi

# Validate project directory
if [ -z "$PROJECT_DIR" ] || [ ! -f "$PROJECT_DIR/train_nnfe.py" ]; then
    echo "ERROR: Could not locate NNFE project directory!"
    echo "Searched locations:"
    echo "  - SLURM submit dir: ${SLURM_SUBMIT_DIR:-'not set'}"
    echo "  - Current dir: $(pwd)"
    echo "  - /data/$USER/*/train_nnfe.py"
    echo "  - Common names: nnfe_loss, nnfe, PMG"
    echo ""
    echo "Please ensure:"
    echo "  1. You're submitting from the project directory, OR"
    echo "  2. The project is in /data/$USER/, OR"
    echo "  3. Set PROJECT_DIR environment variable"
    exit 1
fi

# Navigate to project directory
cd "$PROJECT_DIR" || {
    echo "ERROR: Cannot access project directory: $PROJECT_DIR"
    exit 1
}

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate conda environment
echo "Activating conda environment..."
source ~/.bashrc
conda activate nnfe || {
    echo "ERROR: Failed to activate conda environment 'nnfe'"
    echo "Available environments:"
    conda env list
    exit 1
}

# Verify GPU availability
echo "=========================================="
echo "GPU Information:"
nvidia-smi || {
    echo "WARNING: nvidia-smi not available, continuing with CPU"
    export JAX_PLATFORMS=cpu
}
echo "=========================================="

# Set environment variables for GPU training
export JAX_PLATFORMS=cuda
export JAX_ENABLE_X64=1
# XLA memory behavior (avoid preallocating all GPU memory; cap fraction)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID:-0}

# Ensure correct cuDNN library path (system has cuDNN 9.12.0)
export LD_LIBRARY_PATH="/usr/lib64:${LD_LIBRARY_PATH}"
export CUDNN_PATH="/usr/lib64"

# Force JAX to use CUDA backend explicitly
export JAX_BACKEND=cuda

# Parse command line arguments
CONFIG_FILE=${1:-"configs/default.yaml"}
EXPERIMENT_NAME=${2:-""}
ADDITIONAL_ARGS=${@:3}

echo "Configuration file: $CONFIG_FILE"
echo "Experiment name: $EXPERIMENT_NAME"
echo "Additional arguments: $ADDITIONAL_ARGS"

# Verify config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Configuration file not found: $CONFIG_FILE"
    echo "Available configs:"
    ls -la configs/
    exit 1
fi

# ======== Job Execution ========
echo "Starting NNFE training..."
echo "=========================================="

# Run the training script with error handling
if [ -n "$EXPERIMENT_NAME" ]; then
    python train_nnfe.py \
        --config "$CONFIG_FILE" \
        --experiment "$EXPERIMENT_NAME" \
        --output-dir "runs" \
        --device gpu \
        $ADDITIONAL_ARGS
else
    # Auto-generate experiment name based on config
    python train_nnfe.py \
        --config "$CONFIG_FILE" \
        --output-dir "runs" \
        --device gpu \
        $ADDITIONAL_ARGS
fi

# Capture exit status
EXIT_STATUS=$?

echo "=========================================="
echo "Job completed with exit status: $EXIT_STATUS"
echo "End Time: $(date)"

# Show final results if training succeeded
if [ $EXIT_STATUS -eq 0 ]; then
    echo "Training completed successfully!"
    echo "Results saved to: runs/"
    
    # Show experiment summary
    if command -v python &> /dev/null; then
        echo "Recent experiments:"
        python experiment_cli.py list --limit 3
    fi
else
    echo "Training failed with exit code: $EXIT_STATUS"
fi

echo "=========================================="
exit $EXIT_STATUS
