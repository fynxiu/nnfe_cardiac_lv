#!/bin/bash

# ======== SLURM Job Configuration ========
#SBATCH --job-name=temp-job                # Will be updated based on script name
#SBATCH --time=12:00:00                   # Max wall time (12 hours)
#SBATCH --open-mode=append                # Append to logs instead of overwriting
#SBATCH --output=/dev/null                # Disable default SLURM output (we handle it in script)
#SBATCH --error=/dev/null                 # Disable default SLURM error (we handle it in script)
#SBATCH --gres=gpu:1                      # Request 1 GPU
#SBATCH --partition=slurmpartition        # Use default partition with GPU access
#SBATCH --mem=32G                         # Memory request
#SBATCH --cpus-per-task=4                 # CPU cores

# ======== Usage Information ========
usage() {
    echo "Usage: sbatch submit_python.sh <python_script> [arguments...]"
    echo ""
    echo "Examples:"
    echo "  sbatch submit_python.sh temp/final_perfect_alignment_test.py"
    echo "  sbatch submit_python.sh train_nnfe.py --config configs/default.yaml"
    echo "  sbatch submit_python.sh temp/test_script.py --param1 value1 --param2 value2"
    echo ""
    echo "Log files will be named: logs/<job_id>-<script_name>.log and logs/<job_id>-<script_name>.err"
    echo "Note: Output is redirected within the script, not through SLURM directives"
    echo ""
    echo "Options:"
    echo "  --cpu          Use CPU only (no GPU)"
    echo "  --time=HH:MM   Set custom time limit (default: 12:00:00)"
    echo "  --mem=XG       Set custom memory limit (default: 32G)"
    exit 1
}

# Parse command line arguments
if [ $# -lt 1 ]; then
    echo "ERROR: No Python script specified!"
    usage
fi

PYTHON_SCRIPT=$1
shift  # Remove first argument, keep the rest
SCRIPT_ARGS=$@

# Extract script name (without path and extension) for job name
SCRIPT_NAME=$(basename "$PYTHON_SCRIPT" .py)

# Set up proper log file names and redirect output
if [ -n "$SLURM_JOB_ID" ]; then
    # Update the job name in SLURM
    scontrol update JobId=$SLURM_JOB_ID JobName="$SCRIPT_NAME" 2>/dev/null || echo "Warning: Could not update job name"
    
    # Define target log files
    LOG_FILE="logs/${SLURM_JOB_ID}-${SCRIPT_NAME}.log"
    ERR_FILE="logs/${SLURM_JOB_ID}-${SCRIPT_NAME}.err"
    
    echo "Redirecting output to: $LOG_FILE and $ERR_FILE"
    
    # Redirect all subsequent output to our target files
    exec 1> >(tee -a "$LOG_FILE")
    exec 2> >(tee -a "$ERR_FILE" >&2)
else
    echo "Warning: SLURM_JOB_ID not set, using default output"
fi

# Check for special options
USE_GPU=true
for arg in "$@"; do
    case $arg in
        --cpu)
            USE_GPU=false
            shift
            ;;
    esac
done

# ======== Environment Setup ========
echo "=========================================="
echo "SLURM Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "Python Script: $PYTHON_SCRIPT"
echo "Script Arguments: $SCRIPT_ARGS"
echo "=========================================="

# Dynamically find project directory (same logic as original submit_job.sh)
PROJECT_DIR=""

# Method 0: Use environment variable if set
if [ -n "$NNFE_PROJECT_DIR" ] && [ -d "$NNFE_PROJECT_DIR" ]; then
    PROJECT_DIR="$NNFE_PROJECT_DIR"
    echo "Using environment variable NNFE_PROJECT_DIR: $PROJECT_DIR"

# Method 1: Use SLURM submit directory (most reliable)
elif [ -n "$SLURM_SUBMIT_DIR" ] && [ -d "$SLURM_SUBMIT_DIR" ]; then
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
            if [ -d "/data/$USER/$dir_name" ]; then
                PROJECT_DIR="/data/$USER/$dir_name"
                echo "Found project at: $PROJECT_DIR"
                break
            fi
        done
    fi
fi

# If project directory not found, use submit directory or current directory
if [ -z "$PROJECT_DIR" ]; then
    PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
    echo "Using fallback directory: $PROJECT_DIR"
fi

# Navigate to project directory
cd "$PROJECT_DIR" || {
    echo "ERROR: Cannot access project directory: $PROJECT_DIR"
    exit 1
}

# Verify Python script exists
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "ERROR: Python script not found: $PYTHON_SCRIPT"
    echo "Available files in current directory:"
    ls -la
    echo ""
    echo "Available files in temp/ directory:"
    ls -la temp/ 2>/dev/null || echo "temp/ directory not found"
    exit 1
fi

# Create logs directory if it doesn't exist
# NOTE: This directory should also exist at job submission time for SLURM output redirection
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

# GPU/CPU configuration
if [ "$USE_GPU" = true ]; then
    echo "=========================================="
    echo "GPU Information:"
    nvidia-smi || {
        echo "WARNING: nvidia-smi not available, falling back to CPU"
        USE_GPU=false
    }
    echo "=========================================="
fi

if [ "$USE_GPU" = true ]; then
    echo "Configuring for GPU execution..."
    
    # Find available GPU with lowest memory usage
    if command -v nvidia-smi &> /dev/null; then
        AVAILABLE_GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
                       awk -F',' '{print $1 " " $2}' | \
                       sort -k2 -n | \
                       head -1 | \
                       awk '{print $1}')
        
        if [ -n "$AVAILABLE_GPU" ]; then
            echo "Auto-selected GPU $AVAILABLE_GPU (lowest memory usage)"
            export CUDA_VISIBLE_DEVICES=$AVAILABLE_GPU
        else
            echo "Could not auto-select GPU, using SLURM assignment or GPU 0"
            export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID:-0}
        fi
    else
        echo "nvidia-smi not available, using SLURM assignment or GPU 0"
        export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID:-0}
    fi
    
    # Set environment variables for GPU training
    export JAX_PLATFORMS=cuda
    export JAX_ENABLE_X64=1
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
    
    # Ensure correct cuDNN library path
    export LD_LIBRARY_PATH="/usr/lib64:${LD_LIBRARY_PATH}"
    export CUDNN_PATH="/usr/lib64"
    export JAX_BACKEND=cuda
else
    echo "Configuring for CPU execution..."
    export JAX_PLATFORMS=cpu
    export JAX_ENABLE_X64=1
fi

# ======== Job Execution ========
echo "Starting Python script execution..."
echo "=========================================="

# Run the Python script with all arguments
python "$PYTHON_SCRIPT" $SCRIPT_ARGS

# Capture exit status
EXIT_STATUS=$?

echo "=========================================="
echo "Script completed with exit status: $EXIT_STATUS"
echo "End Time: $(date)"

if [ $EXIT_STATUS -eq 0 ]; then
    echo "Python script executed successfully!"
else
    echo "Python script failed with exit code: $EXIT_STATUS"
fi

echo "=========================================="
exit $EXIT_STATUS