#!/bin/bash

# NNFE HPC Job Management Utilities
# Usage: source job_utils.sh

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to find NNFE project directory
find_project_dir() {
    # Method 1: Check current directory
    if [ -f "./train_nnfe.py" ] && [ -f "./submit_job.sh" ]; then
        echo "$(pwd)"
        return 0
    fi
    
    # Method 2: Search in /data/$USER
    for candidate in /data/$USER/*/train_nnfe.py; do
        if [ -f "$candidate" ]; then
            dirname "$candidate"
            return 0
        fi
    done
    
    # Method 3: Check common directory names
    for dir_name in nnfe_loss nnfe PMG; do
        if [ -f "/data/$USER/$dir_name/train_nnfe.py" ]; then
            echo "/data/$USER/$dir_name"
            return 0
        fi
    done
    
    return 1
}

# Function to ensure we're in the project directory
ensure_project_dir() {
    local project_dir
    project_dir=$(find_project_dir)
    
    if [ $? -ne 0 ] || [ -z "$project_dir" ]; then
        echo -e "${RED}ERROR: Cannot locate NNFE project directory!${NC}"
        echo "Please run this from the project directory or ensure the project is in /data/$USER/"
        return 1
    fi
    
    if [ "$(pwd)" != "$project_dir" ]; then
        echo -e "${YELLOW}Changing to project directory: $project_dir${NC}"
        cd "$project_dir" || return 1
    fi
    
    return 0
}

# Function to submit a job
submit_job() {
    local config_file=${1:-"configs/default.yaml"}
    local experiment_name=${2:-""}
    local additional_args=${@:3}
    
    # Ensure we're in the project directory
    ensure_project_dir || return 1
    
    echo -e "${BLUE}Submitting NNFE training job...${NC}"
    echo "Config: $config_file"
    echo "Experiment: $experiment_name"
    echo "Additional args: $additional_args"
    
    # Check if config file exists
    if [ ! -f "$config_file" ]; then
        echo -e "${RED}ERROR: Config file not found: $config_file${NC}"
        return 1
    fi
    
    # Submit job
    sbatch submit_job.sh "$config_file" "$experiment_name" $additional_args
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}Job submitted successfully!${NC}"
        echo "Monitor with: watch_jobs"
    else
        echo -e "${RED}Job submission failed!${NC}"
        return 1
    fi
}

# Function to watch jobs
watch_jobs() {
    echo -e "${BLUE}Current SLURM jobs for user $USER:${NC}"
    squeue -u $USER --format="%.10i %.12j %.8T %.10M %.6D %R"
    
    if [ "$1" == "--watch" ] || [ "$1" == "-w" ]; then
        echo -e "${YELLOW}Watching jobs (Ctrl+C to exit)...${NC}"
        watch -n 5 "squeue -u $USER --format='%.10i %.12j %.8T %.10M %.6D %R'"
    fi
}

# Function to cancel jobs
cancel_job() {
    if [ -z "$1" ]; then
        echo -e "${RED}Usage: cancel_job <job_id>${NC}"
        return 1
    fi
    
    echo -e "${YELLOW}Cancelling job $1...${NC}"
    scancel $1
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}Job $1 cancelled successfully!${NC}"
    else
        echo -e "${RED}Failed to cancel job $1${NC}"
    fi
}

# Function to show job details
job_info() {
    if [ -z "$1" ]; then
        echo -e "${RED}Usage: job_info <job_id>${NC}"
        return 1
    fi
    
    echo -e "${BLUE}Job details for $1:${NC}"
    scontrol show job $1
}

# Function to show job logs
job_logs() {
    if [ -z "$1" ]; then
        echo -e "${RED}Usage: job_logs <job_id> [tail_lines]${NC}"
        return 1
    fi
    
    local job_id=$1
    local tail_lines=${2:-50}
    
    echo -e "${BLUE}Recent logs for job $job_id (last $tail_lines lines):${NC}"
    echo -e "${YELLOW}=== STDOUT ===${NC}"
    if [ -f "logs/nnfe-$job_id.log" ]; then
        tail -n $tail_lines "logs/nnfe-$job_id.log"
    else
        echo "Log file not found: logs/nnfe-$job_id.log"
    fi
    
    echo -e "${YELLOW}=== STDERR ===${NC}"
    if [ -f "logs/nnfe-$job_id.err" ]; then
        tail -n $tail_lines "logs/nnfe-$job_id.err"
    else
        echo "Error file not found: logs/nnfe-$job_id.err"
    fi
}

# Function to follow job logs in real-time
follow_job() {
    if [ -z "$1" ]; then
        echo -e "${RED}Usage: follow_job <job_id>${NC}"
        return 1
    fi
    
    local job_id=$1
    echo -e "${BLUE}Following logs for job $job_id (Ctrl+C to exit)...${NC}"
    
    if [ -f "logs/nnfe-$job_id.log" ]; then
        tail -f "logs/nnfe-$job_id.log"
    else
        echo "Waiting for log file: logs/nnfe-$job_id.log"
        # Wait for file to appear
        while [ ! -f "logs/nnfe-$job_id.log" ]; do
            sleep 1
        done
        tail -f "logs/nnfe-$job_id.log"
    fi
}

# Function to list recent experiments
list_experiments() {
    local limit=${1:-10}
    ensure_project_dir || return 1
    echo -e "${BLUE}Recent experiments:${NC}"
    python experiment_cli.py list --limit $limit
}

# Function to show experiment details
show_experiment() {
    if [ -z "$1" ]; then
        echo -e "${RED}Usage: show_experiment <config_hash>${NC}"
        return 1
    fi
    
    ensure_project_dir || return 1
    echo -e "${BLUE}Experiment details:${NC}"
    python experiment_cli.py show $1
}

# Function to compare experiments
compare_experiments() {
    if [ -z "$1" ] || [ -z "$2" ]; then
        echo -e "${RED}Usage: compare_experiments <hash1> <hash2>${NC}"
        return 1
    fi
    
    ensure_project_dir || return 1
    echo -e "${BLUE}Comparing experiments:${NC}"
    python experiment_cli.py compare $1 $2
}

# Function to show available configs
list_configs() {
    ensure_project_dir || return 1
    echo -e "${BLUE}Available configuration files:${NC}"
    ls -la configs/*.yaml 2>/dev/null || echo "No config files found in configs/"
}

# Function to show GPU usage on the cluster
gpu_status() {
    echo -e "${BLUE}GPU usage on cluster:${NC}"
    sinfo -o "%.15N %.10c %.10G %.15C %.10O %.10l %.15a" --partition=gpu 2>/dev/null || {
        echo "GPU partition info not available"
        echo "Available partitions:"
        sinfo -o "%.15P %.10a %.10l %.15s %.4r %.8R"
    }
}

# Function to clean old logs
clean_logs() {
    local days_old=${1:-7}
    echo -e "${YELLOW}Cleaning log files older than $days_old days...${NC}"
    
    if [ -d "logs" ]; then
        find logs -name "*.log" -mtime +$days_old -delete
        find logs -name "*.err" -mtime +$days_old -delete
        echo -e "${GREEN}Old log files cleaned!${NC}"
    else
        echo "No logs directory found"
    fi
}

# Show help
show_help() {
    echo -e "${BLUE}NNFE HPC Job Management Utilities${NC}"
    echo ""
    echo -e "${YELLOW}Job Management:${NC}"
    echo "  submit_job [config] [experiment_name] [args]  - Submit training job"
    echo "  watch_jobs [-w/--watch]                       - Show current jobs"
    echo "  cancel_job <job_id>                          - Cancel a job"
    echo "  job_info <job_id>                            - Show job details"
    echo "  job_logs <job_id> [lines]                    - Show job logs"
    echo "  follow_job <job_id>                          - Follow job logs in real-time"
    echo ""
    echo -e "${YELLOW}Experiment Management:${NC}"
    echo "  list_experiments [limit]                     - List recent experiments"
    echo "  show_experiment <hash>                       - Show experiment details"
    echo "  compare_experiments <hash1> <hash2>          - Compare two experiments"
    echo ""
    echo -e "${YELLOW}Utilities:${NC}"
    echo "  list_configs                                 - Show available configs"
    echo "  gpu_status                                   - Show cluster GPU status"
    echo "  clean_logs [days]                           - Clean old log files"
    echo "  show_help                                    - Show this help"
    echo ""
    echo -e "${YELLOW}Examples:${NC}"
    echo "  submit_job configs/default.yaml my_experiment --epochs 1000"
    echo "  watch_jobs --watch"
    echo "  follow_job 12345"
    echo "  show_experiment 1af94e2b"
}

# If script is run directly (not sourced), show help
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    show_help
fi