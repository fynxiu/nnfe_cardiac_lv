#!/usr/bin/env python3
"""
Monitor SLURM job training progress by parsing log files.

Usage:
    python scripts/monitor_jobs.py --jobs 2112 2113 2114 2115 2116 2117
    python scripts/monitor_jobs.py --runs v10.5.1 v10.5.2 v10.5.3
    python scripts/monitor_jobs.py --all  # Monitor all active jobs
"""

import argparse
import glob
import re
from pathlib import Path
import subprocess
import time
from typing import List, Dict, Optional, Tuple
from datetime import datetime

def get_active_jobs() -> List[str]:
    """Get list of active SLURM job IDs for current user."""
    try:
        result = subprocess.run(['squeue', '-u', '$USER', '-h', '-o', '%A'], 
                              capture_output=True, text=True, shell=True)
        if result.returncode == 0:
            return [job_id.strip() for job_id in result.stdout.strip().split('\n') if job_id.strip()]
        return []
    except Exception:
        return []

def parse_log_file(log_path: Path) -> Dict[str, any]:
    """Parse training log file and extract progress information."""
    info = {
        'job_id': None,
        'experiment': None,
        'status': 'Unknown',
        'warmup_time': None,
        'epoch_range': None,
        'current_epoch': None,
        'total_epochs': None,
        'progress_pct': 0.0,
        'last_loss': None,
        'last_residual': None,
        'last_update': None,
        'completed': False,
        'error': False
    }
    
    if not log_path.exists():
        info['status'] = 'Log not found'
        return info
        
    try:
        with open(log_path, 'r') as f:
            lines = f.readlines()
            
        # Extract job ID from filename
        job_match = re.search(r'nnfe-(\d+)\.log', str(log_path))
        if job_match:
            info['job_id'] = job_match.group(1)
            
        for line in lines:
            line = line.strip()
            
            # Experiment name
            if 'nnfe_monitor_' in line and info['experiment'] is None:
                exp_match = re.search(r'nnfe_monitor_([^-\s]+)', line)
                if exp_match:
                    info['experiment'] = exp_match.group(1)
            
            # Warmup completion
            if 'Warmup compile finished in' in line:
                time_match = re.search(r'finished in ([\d.]+) ms', line)
                if time_match:
                    info['warmup_time'] = float(time_match.group(1))
                    info['status'] = 'Training'
                    
            # Epoch range
            if 'Epochs:' in line:
                range_match = re.search(r'Epochs: (\d+) → (\d+)', line)
                if range_match:
                    start_epoch = int(range_match.group(1))
                    end_epoch = int(range_match.group(2))
                    info['epoch_range'] = (start_epoch, end_epoch)
                    info['total_epochs'] = end_epoch - start_epoch
                    
            # Current epoch and metrics
            epoch_match = re.search(r'Epoch (\d+) \| Loss: ([\d.e+-]+) \| Residual: ([\d.e+-]+)', line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                loss = float(epoch_match.group(2))
                residual = float(epoch_match.group(3))
                
                info['current_epoch'] = current_epoch
                info['last_loss'] = loss
                info['last_residual'] = residual
                
                # Calculate progress
                if info['epoch_range']:
                    start_epoch, end_epoch = info['epoch_range']
                    progress = (current_epoch - start_epoch) / (end_epoch - start_epoch) * 100
                    info['progress_pct'] = min(100.0, max(0.0, progress))
                    
                # Extract timestamp
                time_match = re.search(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})', line)
                if time_match:
                    info['last_update'] = time_match.group(1)
                    
            # Completion status
            if 'Training completed successfully!' in line:
                info['status'] = 'Completed'
                info['completed'] = True
                info['progress_pct'] = 100.0
                
            # Error detection
            if any(error_keyword in line.lower() for error_keyword in ['error', 'failed', 'exception']):
                if 'Training completed' not in line:  # Don't mark as error if it's just mentioning completion
                    info['error'] = True
                    info['status'] = 'Error'
                    
    except Exception as e:
        info['status'] = f'Parse error: {str(e)}'
        info['error'] = True
        
    return info

def format_progress_bar(progress_pct: float, width: int = 20) -> str:
    """Create a visual progress bar."""
    filled = int(progress_pct / 100 * width)
    bar = '█' * filled + '░' * (width - filled)
    return f"[{bar}] {progress_pct:5.1f}%"

def format_time_since(timestamp_str: Optional[str]) -> str:
    """Calculate time since last update."""
    if not timestamp_str:
        return "Unknown"
        
    try:
        last_time = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S')
        now = datetime.now()
        delta = now - last_time
        
        if delta.total_seconds() < 60:
            return f"{int(delta.total_seconds())}s ago"
        elif delta.total_seconds() < 3600:
            return f"{int(delta.total_seconds() / 60)}m ago"
        else:
            return f"{int(delta.total_seconds() / 3600)}h ago"
    except:
        return "Unknown"

def monitor_jobs(job_ids: List[str] = None, run_names: List[str] = None, 
                show_all: bool = False, continuous: bool = False):
    """Monitor specified jobs or runs."""
    
    log_dir = Path("logs")
    if not log_dir.exists():
        print("❌ Logs directory not found")
        return
        
    while True:
        # Clear screen for continuous monitoring
        if continuous:
            subprocess.run(['clear'])
            
        print(f"🔍 Training Progress Monitor - {datetime.now().strftime('%H:%M:%S')}")
        print("=" * 100)
        
        # Determine which logs to check
        log_files = []
        
        if show_all:
            log_files = list(log_dir.glob("nnfe-*.log"))
        elif job_ids:
            for job_id in job_ids:
                log_file = log_dir / f"nnfe-{job_id}.log"
                log_files.append(log_file)
        elif run_names:
            # Find job IDs from run directories
            for run_name in run_names:
                run_dir = Path("runs") / run_name
                if run_dir.exists():
                    # Try to find corresponding log (this is a heuristic)
                    for log_file in log_dir.glob("nnfe-*.log"):
                        info = parse_log_file(log_file)
                        if info['experiment'] == run_name:
                            log_files.append(log_file)
                            break
        
        if not log_files:
            print("❌ No log files found to monitor")
            if not continuous:
                return
                
        # Parse and display information
        jobs_info = []
        for log_file in sorted(log_files):
            info = parse_log_file(log_file)
            if info['job_id']:  # Only include if we found a job ID
                jobs_info.append(info)
                
        if not jobs_info:
            print("❌ No valid job information found")
            if not continuous:
                return
                
        # Display table header
        print(f"{'Job':<8} {'Experiment':<12} {'Status':<12} {'Progress':<25} {'Epoch':<15} {'Loss':<12} {'Residual':<12} {'Last Update':<12}")
        print("-" * 100)
        
        # Display each job
        for info in jobs_info:
            job_id = info['job_id'] or 'N/A'
            experiment = info['experiment'] or 'Unknown'
            status = info['status']
            
            # Format progress
            progress_bar = format_progress_bar(info['progress_pct'])
            
            # Format epoch info
            if info['current_epoch'] and info['epoch_range']:
                start, end = info['epoch_range']
                epoch_info = f"{info['current_epoch']}/{end}"
            else:
                epoch_info = "N/A"
                
            # Format metrics
            loss_str = f"{info['last_loss']:.2e}" if info['last_loss'] else "N/A"
            residual_str = f"{info['last_residual']:.2e}" if info['last_residual'] else "N/A"
            
            # Time since last update
            time_since = format_time_since(info['last_update'])
            
            # Color coding for status
            if info['completed']:
                status = f"✅ {status}"
            elif info['error']:
                status = f"❌ {status}"
            elif info['status'] == 'Training':
                status = f"🏃 {status}"
            else:
                status = f"⏳ {status}"
                
            print(f"{job_id:<8} {experiment:<12} {status:<12} {progress_bar:<25} {epoch_info:<15} {loss_str:<12} {residual_str:<12} {time_since:<12}")
            
        print("-" * 100)
        print(f"📊 Total jobs: {len(jobs_info)} | Active: {len([j for j in jobs_info if not j['completed'] and not j['error']])} | Completed: {len([j for j in jobs_info if j['completed']])} | Errors: {len([j for j in jobs_info if j['error']])}")
        
        if not continuous:
            break
            
        time.sleep(30)  # Update every 30 seconds

def main():
    parser = argparse.ArgumentParser(description='Monitor SLURM job training progress')
    parser.add_argument('--jobs', nargs='+', help='Job IDs to monitor')
    parser.add_argument('--runs', nargs='+', help='Run names to monitor') 
    parser.add_argument('--all', action='store_true', help='Monitor all jobs')
    parser.add_argument('--continuous', '-c', action='store_true', help='Continuous monitoring (refresh every 30s)')
    
    args = parser.parse_args()
    
    if not any([args.jobs, args.runs, args.all]):
        print("❌ Please specify --jobs, --runs, or --all")
        return
        
    try:
        monitor_jobs(job_ids=args.jobs, run_names=args.runs, show_all=args.all, continuous=args.continuous)
    except KeyboardInterrupt:
        print("\n👋 Monitoring stopped by user")

if __name__ == "__main__":
    main()