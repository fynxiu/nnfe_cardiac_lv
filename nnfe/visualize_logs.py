#!/usr/bin/env python3
"""
Log Visualization Tool for NNFE Training

This tool provides a GUI to:
1. List all log files in the logs directory
2. Plot loss curves when a log file is selected
"""

import os
import re
import sys
import tkinter as tk
from tkinter import ttk, scrolledtext
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np


class LogData:
    """Container for parsed log data."""

    def __init__(self):
        self.steps: List[int] = []
        self.total_loss: List[float] = []
        self.residual_loss: List[float] = []
        self.l2_loss: List[float] = []
        self.learning_rate: List[float] = []
        self.grad_norm: List[float] = []
        self.grad_norm_pre_clip: List[float] = []
        self.gradient_clipped: List[bool] = []
        self.j_min: List[float] = []
        self.j_max: List[float] = []
        self.j_mean_abs_log: List[float] = []
        self.u_pred_rms: List[float] = []

    def add_step(self, step: int, data: Dict[str, float]):
        """Add data for a single training step."""
        self.steps.append(step)
        self.total_loss.append(data.get('total_loss', np.nan))
        self.residual_loss.append(data.get('residual_loss', np.nan))
        self.l2_loss.append(data.get('l2_loss', np.nan))
        self.learning_rate.append(data.get('lr', np.nan))
        self.grad_norm.append(data.get('grad_norm', np.nan))
        self.grad_norm_pre_clip.append(data.get('grad_norm_pre_clip', np.nan))
        self.gradient_clipped.append(data.get('gradient_clipped', False))
        self.j_min.append(data.get('j_min', np.nan))
        self.j_max.append(data.get('j_max', np.nan))
        self.j_mean_abs_log.append(data.get('j_mean_abs_log', np.nan))
        self.u_pred_rms.append(data.get('u_pred_rms', np.nan))


class LogParser:
    """Parser for NNFE training log files."""

    @staticmethod
    def parse_log_file(filepath: str) -> LogData:
        """Parse a log file and extract training metrics."""
        log_data = LogData()

        with open(filepath, 'r') as f:
            for line in f:
                # Skip non-training lines
                if 'Step' not in line:
                    continue

                # Parse step number
                step_match = re.search(r'Step\s+(\d+)', line)
                if not step_match:
                    continue
                step = int(step_match.group(1))

                # Parse metrics
                data = {}

                # Try two formats: new format (Loss:) and old format (loss=)
                # Total loss
                loss_match = re.search(r'(?:Loss:|loss[=:])\s*([\d.e+-]+)', line, re.IGNORECASE)
                if loss_match:
                    data['total_loss'] = float(loss_match.group(1))

                # Residual loss
                res_loss_match = re.search(r'(?:Residual:|res_loss[=:])\s*([\d.e+-]+)', line, re.IGNORECASE)
                if res_loss_match:
                    data['residual_loss'] = float(res_loss_match.group(1))

                # L2 loss
                l2_match = re.search(r'(?:L2:|l2[=:])\s*([\d.e+-]+)', line, re.IGNORECASE)
                if l2_match:
                    data['l2_loss'] = float(l2_match.group(1))

                # Learning rate
                lr_match = re.search(r'(?:LR:|lr[=:])\s*([\d.e+-]+)', line, re.IGNORECASE)
                if lr_match:
                    data['lr'] = float(lr_match.group(1))

                # Gradient norm and clipping info
                # Format: Grad: 1.248e-04 (pre-clip: 4.441e+01, CLIPPED)
                grad_match = re.search(r'Grad:\s*([\d.e+-]+)(?:\s*\(pre-clip:\s*([\d.e+-]+)(?:,\s*(CLIPPED))?\))?', line)
                if grad_match:
                    data['grad_norm'] = float(grad_match.group(1))
                    if grad_match.group(2):  # pre-clip norm exists
                        data['grad_norm_pre_clip'] = float(grad_match.group(2))
                        data['gradient_clipped'] = grad_match.group(3) is not None  # CLIPPED keyword present

                # J statistics: J: [0.993, 0.995] mean|log|: 0.005
                j_match = re.search(r'J:\s*\[([\d.e+-]+),\s*([\d.e+-]+)\]\s*mean\|log\|:\s*([\d.e+-]+)', line)
                if j_match:
                    data['j_min'] = float(j_match.group(1))
                    data['j_max'] = float(j_match.group(2))
                    data['j_mean_abs_log'] = float(j_match.group(3))

                # U_pred RMS
                u_rms_match = re.search(r'\|\|U_pred\|\|_rms[=:]\s*([\d.e+-]+)', line)
                if u_rms_match:
                    data['u_pred_rms'] = float(u_rms_match.group(1))

                log_data.add_step(step, data)

        return log_data


class LogVisualizer(tk.Tk):
    """Main GUI application for log visualization."""

    def __init__(self):
        super().__init__()

        self.title("NNFE Training Log Visualizer")
        self.geometry("1400x800")

        # Configure grid weights
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=3)

        # Create main frames
        self.create_widgets()

        # Load log files
        self.refresh_log_list()

    def create_widgets(self):
        """Create all GUI widgets."""

        # Left frame for file list
        left_frame = ttk.Frame(self, padding="10")
        left_frame.grid(row=0, column=0, sticky="nsew")
        left_frame.grid_rowconfigure(1, weight=1)

        # Title for file list
        ttk.Label(left_frame, text="Log Files", font=("Arial", 14, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 5)
        )

        # Refresh button
        ttk.Button(left_frame, text="Refresh", command=self.refresh_log_list).grid(
            row=0, column=1, sticky="e", pady=(0, 5), padx=(5, 0)
        )

        # Listbox with scrollbar
        list_frame = ttk.Frame(left_frame)
        list_frame.grid(row=1, column=0, columnspan=2, sticky="nsew")
        list_frame.grid_rowconfigure(0, weight=1)
        list_frame.grid_columnconfigure(0, weight=1)

        self.log_listbox = tk.Listbox(list_frame, width=40)
        self.log_listbox.grid(row=0, column=0, sticky="nsew")
        self.log_listbox.bind('<<ListboxSelect>>', self.on_select_log)

        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.log_listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_listbox.config(yscrollcommand=scrollbar.set)

        # Info label
        self.info_label = ttk.Label(left_frame, text="", font=("Arial", 10))
        self.info_label.grid(row=2, column=0, columnspan=2, sticky="w", pady=(5, 0))

        # Right frame for plots
        right_frame = ttk.Frame(self, padding="10")
        right_frame.grid(row=0, column=1, sticky="nsew")
        right_frame.grid_rowconfigure(0, weight=1)
        right_frame.grid_columnconfigure(0, weight=1)

        # Create matplotlib figure
        self.figure = Figure(figsize=(10, 8), dpi=80)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # Options frame
        options_frame = ttk.Frame(right_frame)
        options_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))

        ttk.Label(options_frame, text="Display:").grid(row=0, column=0, sticky="w", padx=(0, 5))

        self.show_total = tk.BooleanVar(value=True)
        self.show_residual = tk.BooleanVar(value=True)
        self.show_l2 = tk.BooleanVar(value=True)
        self.show_lr = tk.BooleanVar(value=False)
        self.show_grad = tk.BooleanVar(value=False)
        self.show_j_stats = tk.BooleanVar(value=False)
        self.show_urms = tk.BooleanVar(value=False)
        self.use_log_scale = tk.BooleanVar(value=True)

        ttk.Checkbutton(options_frame, text="Total Loss", variable=self.show_total,
                       command=self.update_plot).grid(row=0, column=1, sticky="w", padx=5)
        ttk.Checkbutton(options_frame, text="Residual Loss", variable=self.show_residual,
                       command=self.update_plot).grid(row=0, column=2, sticky="w", padx=5)
        ttk.Checkbutton(options_frame, text="L2 Loss", variable=self.show_l2,
                       command=self.update_plot).grid(row=0, column=3, sticky="w", padx=5)
        ttk.Checkbutton(options_frame, text="Learning Rate", variable=self.show_lr,
                       command=self.update_plot).grid(row=1, column=1, sticky="w", padx=5)
        ttk.Checkbutton(options_frame, text="Grad Norm", variable=self.show_grad,
                       command=self.update_plot).grid(row=1, column=2, sticky="w", padx=5)
        ttk.Checkbutton(options_frame, text="J Statistics", variable=self.show_j_stats,
                       command=self.update_plot).grid(row=1, column=3, sticky="w", padx=5)
        ttk.Checkbutton(options_frame, text="U RMS", variable=self.show_urms,
                       command=self.update_plot).grid(row=1, column=4, sticky="w", padx=5)
        ttk.Checkbutton(options_frame, text="Log Scale", variable=self.use_log_scale,
                       command=self.update_plot).grid(row=1, column=5, sticky="w", padx=(20, 5))

        # Store current data
        self.current_log_data: Optional[LogData] = None
        self.current_log_file: Optional[str] = None

    def refresh_log_list(self):
        """Refresh the list of log files."""
        self.log_listbox.delete(0, tk.END)

        # Find logs directory
        logs_dir = Path("logs")
        if not logs_dir.exists():
            self.info_label.config(text="logs directory not found")
            return

        # Find all log files
        log_files = []
        for file in logs_dir.glob("*.log"):
            # Get file info
            size = file.stat().st_size / 1024  # KB
            mtime = file.stat().st_mtime
            log_files.append((file.name, size, mtime))

        # Sort by modification time (newest first)
        log_files.sort(key=lambda x: x[2], reverse=True)

        # Add to listbox
        for filename, size, _ in log_files:
            display_text = f"{filename} ({size:.1f} KB)"
            self.log_listbox.insert(tk.END, display_text)

        self.info_label.config(text=f"Found {len(log_files)} log files")

    def on_select_log(self, event):
        """Handle log file selection."""
        selection = self.log_listbox.curselection()
        if not selection:
            return

        # Get filename from display text
        display_text = self.log_listbox.get(selection[0])
        filename = display_text.split(" (")[0]

        # Parse log file
        log_path = Path("logs") / filename
        if not log_path.exists():
            self.info_label.config(text=f"File not found: {filename}")
            return

        try:
            self.current_log_data = LogParser.parse_log_file(str(log_path))
            self.current_log_file = filename

            # Update info
            num_steps = len(self.current_log_data.steps)
            if num_steps > 0:
                last_step = self.current_log_data.steps[-1]
                last_loss = self.current_log_data.total_loss[-1]
                self.info_label.config(
                    text=f"Loaded: {filename} | Steps: {num_steps} | Last: {last_step} (loss={last_loss:.2e})"
                )
            else:
                self.info_label.config(text=f"No training data found in {filename}")

            # Update plot
            self.update_plot()

        except Exception as e:
            self.info_label.config(text=f"Error parsing {filename}: {str(e)}")

    def update_plot(self):
        """Update the plot with current data and settings."""
        if self.current_log_data is None:
            return

        # Clear figure
        self.figure.clear()

        # Create subplots
        num_plots = sum([
            self.show_total.get() or self.show_residual.get() or self.show_l2.get(),
            self.show_lr.get(),
            self.show_grad.get(),
            self.show_j_stats.get(),
            self.show_urms.get()
        ])

        if num_plots == 0:
            self.canvas.draw()
            return

        axes = []
        plot_idx = 1

        # Loss plot
        if self.show_total.get() or self.show_residual.get() or self.show_l2.get():
            ax = self.figure.add_subplot(num_plots, 1, plot_idx)
            axes.append(ax)
            plot_idx += 1

            if self.show_total.get() and len(self.current_log_data.total_loss) > 0:
                valid_mask = ~np.isnan(self.current_log_data.total_loss)
                if np.any(valid_mask):
                    steps = np.array(self.current_log_data.steps)[valid_mask]
                    values = np.array(self.current_log_data.total_loss)[valid_mask]
                    ax.plot(steps, values, label="Total Loss", linewidth=2)

            if self.show_residual.get() and len(self.current_log_data.residual_loss) > 0:
                valid_mask = ~np.isnan(self.current_log_data.residual_loss)
                if np.any(valid_mask):
                    steps = np.array(self.current_log_data.steps)[valid_mask]
                    values = np.array(self.current_log_data.residual_loss)[valid_mask]
                    ax.plot(steps, values, label="Residual Loss", linewidth=2)

            if self.show_l2.get() and len(self.current_log_data.l2_loss) > 0:
                valid_mask = ~np.isnan(self.current_log_data.l2_loss)
                if np.any(valid_mask):
                    steps = np.array(self.current_log_data.steps)[valid_mask]
                    values = np.array(self.current_log_data.l2_loss)[valid_mask]
                    ax.plot(steps, values, label="L2 Loss", linewidth=2)

            ax.set_xlabel("Step")
            ax.set_ylabel("Loss")
            ax.set_title(f"Training Losses - {self.current_log_file}")
            # Only show legend if there are lines with labels
            if ax.get_lines():
                ax.legend()
            ax.grid(True, alpha=0.3)

            if self.use_log_scale.get():
                ax.set_yscale('log')

        # Learning rate plot
        if self.show_lr.get() and len(self.current_log_data.learning_rate) > 0:
            ax = self.figure.add_subplot(num_plots, 1, plot_idx)
            axes.append(ax)
            plot_idx += 1

            valid_mask = ~np.isnan(self.current_log_data.learning_rate)
            if np.any(valid_mask):
                steps = np.array(self.current_log_data.steps)[valid_mask]
                values = np.array(self.current_log_data.learning_rate)[valid_mask]
                ax.plot(steps, values, label="Learning Rate", color="green", linewidth=2)
                ax.set_xlabel("Step")
                ax.set_ylabel("Learning Rate")
                ax.set_title("Learning Rate Schedule")
                ax.grid(True, alpha=0.3)
                if self.use_log_scale.get():
                    ax.set_yscale('log')

        # Gradient norm plot
        if self.show_grad.get() and len(self.current_log_data.grad_norm) > 0:
            ax = self.figure.add_subplot(num_plots, 1, plot_idx)
            axes.append(ax)
            plot_idx += 1

            # Plot post-clip gradient norm (current behavior)
            valid_mask = ~np.isnan(self.current_log_data.grad_norm)
            if np.any(valid_mask):
                steps = np.array(self.current_log_data.steps)[valid_mask]
                values = np.array(self.current_log_data.grad_norm)[valid_mask]
                ax.plot(steps, values, label="Grad Norm (post-clip)", color="red", linewidth=2)

            # Plot pre-clip gradient norm if available
            if hasattr(self.current_log_data, 'grad_norm_pre_clip') and len(self.current_log_data.grad_norm_pre_clip) > 0:
                valid_mask_pre = ~np.isnan(self.current_log_data.grad_norm_pre_clip)
                if np.any(valid_mask_pre):
                    steps_pre = np.array(self.current_log_data.steps)[valid_mask_pre]
                    values_pre = np.array(self.current_log_data.grad_norm_pre_clip)[valid_mask_pre]
                    ax.plot(steps_pre, values_pre, label="Grad Norm (pre-clip)", color="orange", linewidth=2, alpha=0.7)

            # Highlight clipped steps
            if hasattr(self.current_log_data, 'gradient_clipped'):
                clipped_steps = []
                clipped_values = []
                for i, (step, clipped) in enumerate(zip(self.current_log_data.steps, self.current_log_data.gradient_clipped)):
                    if clipped and not np.isnan(self.current_log_data.grad_norm[i]):
                        clipped_steps.append(step)
                        clipped_values.append(self.current_log_data.grad_norm[i])
                if clipped_steps:
                    ax.scatter(clipped_steps, clipped_values, color="red", s=20, alpha=0.6, label="Clipped steps", zorder=5)

            ax.set_xlabel("Step")
            ax.set_ylabel("Gradient Norm")
            ax.set_title("Gradient Norm & Clipping")
            ax.grid(True, alpha=0.3)
            ax.legend()
            if self.use_log_scale.get():
                ax.set_yscale('log')

        # J Statistics plot
        if self.show_j_stats.get() and hasattr(self.current_log_data, 'j_min') and len(self.current_log_data.j_min) > 0:
            ax = self.figure.add_subplot(num_plots, 1, plot_idx)
            axes.append(ax)
            plot_idx += 1

            # Plot J_min and J_max
            valid_mask_min = ~np.isnan(self.current_log_data.j_min)
            valid_mask_max = ~np.isnan(self.current_log_data.j_max)
            valid_mask_log = ~np.isnan(self.current_log_data.j_mean_abs_log)

            if np.any(valid_mask_min):
                steps = np.array(self.current_log_data.steps)[valid_mask_min]
                j_min_values = np.array(self.current_log_data.j_min)[valid_mask_min]
                ax.plot(steps, j_min_values, label="J_min", color="blue", linewidth=2)

            if np.any(valid_mask_max):
                steps = np.array(self.current_log_data.steps)[valid_mask_max]
                j_max_values = np.array(self.current_log_data.j_max)[valid_mask_max]
                ax.plot(steps, j_max_values, label="J_max", color="green", linewidth=2)

            # Add warning lines for problematic J values
            ax.axhline(y=0.1, color='red', linestyle='--', alpha=0.7, label='J=0.1 (warning)')
            ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='J=0.5 (caution)')
            ax.axhline(y=1.0, color='gray', linestyle='-', alpha=0.5, label='J=1.0 (reference)')

            ax.set_xlabel("Step")
            ax.set_ylabel("Jacobian (J)")
            ax.set_title("Jacobian Statistics (Element Stability)")
            ax.grid(True, alpha=0.3)
            ax.legend()

            # Create secondary y-axis for mean|log(J)|
            if np.any(valid_mask_log):
                ax2 = ax.twinx()
                steps_log = np.array(self.current_log_data.steps)[valid_mask_log]
                log_values = np.array(self.current_log_data.j_mean_abs_log)[valid_mask_log]
                ax2.plot(steps_log, log_values, label="mean|log(J)|", color="purple", linewidth=1, alpha=0.8)
                ax2.set_ylabel("mean|log(J)|", color="purple")
                ax2.tick_params(axis='y', labelcolor='purple')

        # U RMS plot
        if self.show_urms.get() and len(self.current_log_data.u_pred_rms) > 0:
            ax = self.figure.add_subplot(num_plots, 1, plot_idx)
            axes.append(ax)
            plot_idx += 1

            valid_mask = ~np.isnan(self.current_log_data.u_pred_rms)
            if np.any(valid_mask):
                steps = np.array(self.current_log_data.steps)[valid_mask]
                values = np.array(self.current_log_data.u_pred_rms)[valid_mask]
                ax.plot(steps, values, label="||U_pred||_rms", color="purple", linewidth=2)
                ax.set_xlabel("Step")
                ax.set_ylabel("||U_pred||_rms")
                ax.set_title("Predicted Displacement RMS")
                ax.grid(True, alpha=0.3)

        # Adjust layout and redraw
        self.figure.tight_layout()
        self.canvas.draw()


def main():
    """Main entry point."""
    app = LogVisualizer()
    app.mainloop()


if __name__ == "__main__":
    main()