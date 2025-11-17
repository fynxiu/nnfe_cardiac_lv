#!/usr/bin/env python3
"""
PyQt5-based Log Visualization Tool for NNFE Training

This tool provides a modern GUI to:
1. List all log files in the logs directory
2. Plot loss curves when a log file is selected
3. Display gradient clipping and Jacobian statistics

Uses PyQt5 for better cross-platform compatibility and UI responsiveness.
"""

import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QSplitter, QListWidget, QCheckBox, QPushButton, QLabel,
        QGroupBox, QGridLayout, QMessageBox, QListWidgetItem
    )
    from PyQt5.QtCore import Qt, pyqtSignal
    from PyQt5.QtGui import QFont
except ImportError:
    print("PyQt5 not found. Please install it with: pip install PyQt5")
    sys.exit(1)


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
                # Format: Grad: 1.248e-04 (pre-clip: 4.441e+01, raw: 5.894e+07, CLIPPED)
                grad_match = re.search(r'Grad:\s*([\d.e+-]+)(?:\s*\(pre-clip:\s*([\d.e+-]+)(?:,\s*raw:\s*[\d.e+-]+)?(?:,\s*(CLIPPED))?\))?', line)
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


class MplCanvas(FigureCanvas):
    """Matplotlib canvas for PyQt5 integration."""

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)


class LogVisualizerQt(QMainWindow):
    """Main PyQt5 application for log visualization."""

    def __init__(self):
        super().__init__()
        self.current_log_data: Optional[LogData] = None
        self.current_log_file: Optional[str] = None
        self.init_ui()
        self.refresh_log_list()

    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle("NNFE Training Log Visualizer (Qt5)")
        self.setGeometry(100, 100, 1400, 800)

        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Create splitter for resizable panes
        splitter = QSplitter(Qt.Horizontal)
        central_widget_layout = QHBoxLayout(central_widget)
        central_widget_layout.addWidget(splitter)

        # Left panel for file list
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)

        # Right panel for plots
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)

        # Set splitter proportions
        splitter.setSizes([400, 1000])

    def create_left_panel(self):
        """Create the left panel with file list."""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Title and refresh button
        title_layout = QHBoxLayout()
        title_label = QLabel("Log Files")
        title_label.setFont(QFont("Arial", 14, QFont.Bold))
        title_layout.addWidget(title_label)

        refresh_btn = QPushButton("🔄 Refresh")
        refresh_btn.clicked.connect(self.refresh_log_list)
        title_layout.addWidget(refresh_btn)
        title_layout.addStretch()

        layout.addLayout(title_layout)

        # File list
        self.log_list = QListWidget()
        self.log_list.itemClicked.connect(self.on_select_log)
        layout.addWidget(self.log_list)

        # Info label
        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        return panel

    def create_right_panel(self):
        """Create the right panel with plots and controls."""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Matplotlib canvas
        self.canvas = MplCanvas(panel, width=10, height=8, dpi=80)
        layout.addWidget(self.canvas)

        # Control panel
        controls = self.create_controls()
        layout.addWidget(controls)

        return panel

    def create_controls(self):
        """Create the control panel with checkboxes."""
        group = QGroupBox("Display Options")
        layout = QGridLayout(group)

        # Create checkboxes
        self.show_total = QCheckBox("Total Loss")
        self.show_total.setChecked(True)
        self.show_total.stateChanged.connect(self.update_plot)

        self.show_residual = QCheckBox("Residual Loss")
        self.show_residual.setChecked(True)
        self.show_residual.stateChanged.connect(self.update_plot)

        self.show_l2 = QCheckBox("L2 Loss")
        self.show_l2.setChecked(True)
        self.show_l2.stateChanged.connect(self.update_plot)

        self.show_lr = QCheckBox("Learning Rate")
        self.show_lr.stateChanged.connect(self.update_plot)

        self.show_grad = QCheckBox("Grad Norm")
        self.show_grad.stateChanged.connect(self.update_plot)

        self.show_j_stats = QCheckBox("J Statistics")
        self.show_j_stats.stateChanged.connect(self.update_plot)

        self.show_urms = QCheckBox("U RMS")
        self.show_urms.stateChanged.connect(self.update_plot)

        self.use_log_scale = QCheckBox("Log Scale")
        self.use_log_scale.setChecked(True)
        self.use_log_scale.stateChanged.connect(self.update_plot)

        # Layout checkboxes
        layout.addWidget(self.show_total, 0, 0)
        layout.addWidget(self.show_residual, 0, 1)
        layout.addWidget(self.show_l2, 0, 2)
        layout.addWidget(self.show_lr, 1, 0)
        layout.addWidget(self.show_grad, 1, 1)
        layout.addWidget(self.show_j_stats, 1, 2)
        layout.addWidget(self.show_urms, 2, 0)
        layout.addWidget(self.use_log_scale, 2, 2)

        return group

    def refresh_log_list(self):
        """Refresh the list of log files."""
        self.log_list.clear()

        # Find logs directory
        logs_dir = Path("logs")
        if not logs_dir.exists():
            self.info_label.setText("No 'logs' directory found")
            return

        # Find log files
        log_files = list(logs_dir.glob("*.log"))
        if not log_files:
            self.info_label.setText("No log files found in logs/")
            return

        # Sort by modification time (newest first)
        log_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)

        # Add to list
        for log_file in log_files:
            item = QListWidgetItem(log_file.name)
            item.setData(Qt.UserRole, str(log_file))
            self.log_list.addItem(item)

        self.info_label.setText(f"Found {len(log_files)} log files")

    def on_select_log(self, item):
        """Handle log file selection."""
        log_path = item.data(Qt.UserRole)
        try:
            self.current_log_data = LogParser.parse_log_file(log_path)
            self.current_log_file = log_path

            # Update info
            num_steps = len(self.current_log_data.steps)
            file_name = Path(log_path).name
            self.info_label.setText(f"Loaded {file_name}\n{num_steps} training steps")

            self.update_plot()

        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to parse log file:\n{str(e)}")

    def update_plot(self):
        """Update the plots based on selected options."""
        if self.current_log_data is None:
            return

        # Clear figure
        self.canvas.fig.clear()

        # Count plots to show
        plots_to_show = []
        if self.show_total.isChecked() or self.show_residual.isChecked() or self.show_l2.isChecked():
            plots_to_show.append("loss")
        if self.show_lr.isChecked():
            plots_to_show.append("lr")
        if self.show_grad.isChecked():
            plots_to_show.append("grad")
        if self.show_j_stats.isChecked():
            plots_to_show.append("j_stats")
        if self.show_urms.isChecked():
            plots_to_show.append("urms")

        if not plots_to_show:
            self.canvas.draw()
            return

        num_plots = len(plots_to_show)
        plot_idx = 1

        # Loss plot
        if "loss" in plots_to_show:
            ax = self.canvas.fig.add_subplot(num_plots, 1, plot_idx)
            plot_idx += 1

            if self.show_total.isChecked() and len(self.current_log_data.total_loss) > 0:
                valid_mask = ~np.isnan(self.current_log_data.total_loss)
                if np.any(valid_mask):
                    steps = np.array(self.current_log_data.steps)[valid_mask]
                    values = np.array(self.current_log_data.total_loss)[valid_mask]
                    ax.plot(steps, values, label="Total Loss", linewidth=2)

            if self.show_residual.isChecked() and len(self.current_log_data.residual_loss) > 0:
                valid_mask = ~np.isnan(self.current_log_data.residual_loss)
                if np.any(valid_mask):
                    steps = np.array(self.current_log_data.steps)[valid_mask]
                    values = np.array(self.current_log_data.residual_loss)[valid_mask]
                    ax.plot(steps, values, label="Residual Loss", linewidth=2)

            if self.show_l2.isChecked() and len(self.current_log_data.l2_loss) > 0:
                valid_mask = ~np.isnan(self.current_log_data.l2_loss)
                if np.any(valid_mask):
                    steps = np.array(self.current_log_data.steps)[valid_mask]
                    values = np.array(self.current_log_data.l2_loss)[valid_mask]
                    ax.plot(steps, values, label="L2 Loss", linewidth=2)

            ax.set_xlabel("Step")
            ax.set_ylabel("Loss")
            ax.set_title("Training Loss")
            ax.grid(True, alpha=0.3)
            ax.legend()
            if self.use_log_scale.isChecked():
                ax.set_yscale('log')

        # Learning rate plot
        if "lr" in plots_to_show and len(self.current_log_data.learning_rate) > 0:
            ax = self.canvas.fig.add_subplot(num_plots, 1, plot_idx)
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
                if self.use_log_scale.isChecked():
                    ax.set_yscale('log')

        # Gradient norm plot
        if "grad" in plots_to_show and len(self.current_log_data.grad_norm) > 0:
            ax = self.canvas.fig.add_subplot(num_plots, 1, plot_idx)
            plot_idx += 1

            # Plot post-clip gradient norm
            valid_mask = ~np.isnan(self.current_log_data.grad_norm)
            if np.any(valid_mask):
                steps = np.array(self.current_log_data.steps)[valid_mask]
                values = np.array(self.current_log_data.grad_norm)[valid_mask]
                ax.plot(steps, values, label="Grad Norm (post-clip)", color="red", linewidth=2)

            # Plot pre-clip gradient norm if available
            if len(self.current_log_data.grad_norm_pre_clip) > 0:
                valid_mask_pre = ~np.isnan(self.current_log_data.grad_norm_pre_clip)
                if np.any(valid_mask_pre):
                    steps_pre = np.array(self.current_log_data.steps)[valid_mask_pre]
                    values_pre = np.array(self.current_log_data.grad_norm_pre_clip)[valid_mask_pre]
                    ax.plot(steps_pre, values_pre, label="Grad Norm (pre-clip)", color="orange", linewidth=2, alpha=0.7)

            # Highlight clipped steps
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
            if self.use_log_scale.isChecked():
                ax.set_yscale('log')

        # J Statistics plot
        if "j_stats" in plots_to_show and len(self.current_log_data.j_min) > 0:
            ax = self.canvas.fig.add_subplot(num_plots, 1, plot_idx)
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
        if "urms" in plots_to_show and len(self.current_log_data.u_pred_rms) > 0:
            ax = self.canvas.fig.add_subplot(num_plots, 1, plot_idx)
            plot_idx += 1

            valid_mask = ~np.isnan(self.current_log_data.u_pred_rms)
            if np.any(valid_mask):
                steps = np.array(self.current_log_data.steps)[valid_mask]
                values = np.array(self.current_log_data.u_pred_rms)[valid_mask]
                ax.plot(steps, values, label="||U_pred||_rms", color="purple", linewidth=2)
                ax.set_xlabel("Step")
                ax.set_ylabel("||U_pred||_rms")
                ax.set_title("RMS Displacement Prediction")
                ax.grid(True, alpha=0.3)

        # Adjust layout and refresh
        self.canvas.fig.tight_layout()
        self.canvas.draw()


def main():
    """Main function to run the Qt5 log visualizer."""
    app = QApplication(sys.argv)

    # Set application properties
    app.setApplicationName("NNFE Log Visualizer")
    app.setApplicationVersion("1.0")

    # Create and show main window
    window = LogVisualizerQt()
    window.show()

    # Run application
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()