"""Tests for monitoring utilities.

This test suite covers:
- Host-side metric conversion from JAX arrays
- Training metrics extraction and structuring
- Training monitor logging and plotting functionality
- Configuration and data structures
- File I/O for metrics and plots
"""

import os

# Force CPU platform for testing
os.environ["JAX_PLATFORMS"] = "cpu"

import tempfile
import json
from pathlib import Path
from dataclasses import asdict

import numpy as np
import pytest
from typing import Dict, Any

import jax
import jax.numpy as jnp

from monitoring import (
    MonitoringConfig,
    TrainingMetrics,
    TrainingMonitor,
    convert_jax_metrics_to_host,
    extract_training_metrics,
    create_run_name,
    load_metrics_from_file,
)


class TestMetricConversion:
    """Test JAX metric conversion utilities."""
    
    def test_convert_jax_metrics_to_host(self):
        """Test conversion of JAX arrays to host-side values."""
        # Create test metrics with JAX arrays
        metrics = {
            "loss_total": jnp.array(0.5),
            "loss_residual": jnp.array(0.3),
            "learning_rate": 0.001,  # Regular Python float
            "epoch": 42,  # Regular Python int
            "eJ_stats": {
                "mean": jnp.array(1.0),
                "std": jnp.array(0.1),
                "min": jnp.array(0.8),
                "max": jnp.array(1.2),
            },
            "batch_losses": [jnp.array(0.1), jnp.array(0.2), jnp.array(0.3)],
        }
        
        converted = convert_jax_metrics_to_host(metrics)
        
        # Check basic conversions
        assert isinstance(converted["loss_total"], float)
        assert abs(converted["loss_total"] - 0.5) < 1e-6
        assert isinstance(converted["loss_residual"], float)
        assert abs(converted["loss_residual"] - 0.3) < 1e-6
        
        # Check non-JAX values are preserved
        assert converted["learning_rate"] == 0.001
        assert converted["epoch"] == 42
        
        # Check eJ_stats conversion
        ej_stats = converted["eJ_stats"]
        assert isinstance(ej_stats["mean"], float)
        assert abs(ej_stats["mean"] - 1.0) < 1e-6
        assert isinstance(ej_stats["std"], float)
        assert abs(ej_stats["std"] - 0.1) < 1e-6
        
        # Check list conversion
        batch_losses = converted["batch_losses"]
        assert len(batch_losses) == 3
        assert all(isinstance(loss, float) for loss in batch_losses)
        assert abs(batch_losses[0] - 0.1) < 1e-6
    
    def test_convert_empty_metrics(self):
        """Test conversion with empty metrics."""
        metrics = {}
        converted = convert_jax_metrics_to_host(metrics)
        assert converted == {}
    
    def test_convert_nested_structures(self):
        """Test conversion with nested structures."""
        metrics = {
            "nested": {
                "inner": jnp.array(42.0),
                "regular": "string_value"
            },
            "tuple_data": (jnp.array(1.0), jnp.array(2.0), "text")
        }
        
        converted = convert_jax_metrics_to_host(metrics)
        
        # Regular nested dict should be preserved as-is (not specifically handled)
        assert "nested" in converted
        # Tuples should be converted element-wise
        assert len(converted["tuple_data"]) == 3
        assert converted["tuple_data"][2] == "text"


class TestTrainingMetrics:
    """Test TrainingMetrics extraction and handling."""
    
    def test_extract_training_metrics(self):
        """Test extraction of training metrics from raw data."""
        raw_metrics = {
            "loss_total": jnp.array(0.5),
            "loss_residual": jnp.array(0.3),
            "loss_U": jnp.array(0.1),
            "loss_Lk": jnp.array(0.05),
            "loss_barrier": jnp.array(0.001),
            "eJ_stats": {
                "mean": jnp.array(1.0),
                "std": jnp.array(0.1),
                "min": jnp.array(0.8),
                "max": jnp.array(1.2),
                "violations": jnp.array(5),
            },
            "grad_norm": jnp.array(0.001),
            "grad_max": jnp.array(0.01),
        }
        
        metrics = extract_training_metrics(
            epoch=42,
            metrics=raw_metrics,
            learning_rate=0.001,
            step=1000
        )
        
        assert metrics.epoch == 42
        assert abs(metrics.loss_total - 0.5) < 1e-6
        assert abs(metrics.loss_residual - 0.3) < 1e-6
        assert abs(metrics.loss_U - 0.1) < 1e-6
        assert abs(metrics.loss_Lk - 0.05) < 1e-6
        assert abs(metrics.loss_barrier - 0.001) < 1e-6
        
        assert abs(metrics.eJ_mean - 1.0) < 1e-6
        assert abs(metrics.eJ_std - 0.1) < 1e-6
        assert abs(metrics.eJ_min - 0.8) < 1e-6
        assert abs(metrics.eJ_max - 1.2) < 1e-6
        assert metrics.eJ_violations == 5
        
        assert abs(metrics.grad_norm - 0.001) < 1e-6
        assert abs(metrics.grad_max - 0.01) < 1e-6
        
        assert abs(metrics.learning_rate - 0.001) < 1e-6
        assert metrics.step == 1000
        assert isinstance(metrics.timestamp, float)
    
    def test_extract_minimal_metrics(self):
        """Test extraction with minimal required metrics."""
        raw_metrics = {
            "loss_total": jnp.array(0.5),
        }
        
        metrics = extract_training_metrics(epoch=10, metrics=raw_metrics)
        
        assert metrics.epoch == 10
        assert abs(metrics.loss_total - 0.5) < 1e-6
        assert metrics.loss_residual == 0.0  # Default value
        assert metrics.eJ_mean == 0.0  # Default value
        assert metrics.learning_rate == 0.0  # Default value
        assert metrics.step == 0  # Default value


class TestMonitoringConfig:
    """Test monitoring configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = MonitoringConfig()
        
        assert config.log_every == 10
        assert config.plot_every == 100
        assert config.save_every == 500
        assert config.output_dir == "runs"
        assert config.experiment_name == "nnfe_experiment"
        assert config.track_gradients is True
        assert config.track_eJ_stats is True
        assert config.patience == 0  # No early stopping by default
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = MonitoringConfig(
            log_every=5,
            experiment_name="test_experiment",
            patience=100,
            min_delta=1e-4,
        )
        
        assert config.log_every == 5
        assert config.experiment_name == "test_experiment"
        assert config.patience == 100
        assert config.min_delta == 1e-4


class TestTrainingMonitor:
    """Test training monitor functionality."""
    
    @pytest.fixture
    def temp_output_dir(self):
        """Create temporary directory for monitor output."""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield temp_dir
    
    @pytest.fixture
    def monitor_config(self, temp_output_dir):
        """Create monitoring configuration with temp directory."""
        return MonitoringConfig(
            output_dir=temp_output_dir,
            experiment_name="test_run",
            log_every=5,
            plot_every=10,
            save_every=15,
            patience=0,  # No early stopping for tests
        )
    
    def test_monitor_initialization(self, monitor_config):
        """Test monitor initialization."""
        monitor = TrainingMonitor(monitor_config)
        
        assert monitor.config == monitor_config
        assert len(monitor.metrics_history) == 0
        assert len(monitor.val_metrics_history) == 0
        assert monitor.best_loss == float('inf')
        assert monitor.patience_counter == 0
        assert not monitor.should_stop
        
        # Check that output directory was created
        run_dir = Path(monitor_config.output_dir) / monitor_config.experiment_name
        assert run_dir.exists()
        assert run_dir.is_dir()
        
        # Check that log file was created
        log_file = run_dir / "training.log"
        assert log_file.exists()
    
    def test_monitor_update_basic(self, monitor_config):
        """Test basic monitor update functionality."""
        monitor = TrainingMonitor(monitor_config)
        
        # Create sample metrics
        train_metrics = {
            "loss_total": jnp.array(0.5),
            "loss_residual": jnp.array(0.3),
            "eJ_stats": {
                "mean": jnp.array(1.0),
                "std": jnp.array(0.1),
            }
        }
        
        # Update monitor
        should_continue = monitor.update(
            epoch=5,
            train_metrics=train_metrics,
            learning_rate=0.001,
            step=100,
            epoch_time=1.5
        )
        
        assert should_continue is True
        assert len(monitor.metrics_history) == 1
        assert len(monitor.epoch_times) == 1
        
        # Check recorded metrics
        recorded = monitor.metrics_history[0]
        assert recorded.epoch == 5
        assert abs(recorded.loss_total - 0.5) < 1e-6
        assert abs(recorded.learning_rate - 0.001) < 1e-6
        assert recorded.step == 100
    
    def test_monitor_with_validation(self, monitor_config):
        """Test monitor with validation metrics."""
        monitor = TrainingMonitor(monitor_config)
        
        train_metrics = {"loss_total": jnp.array(0.5)}
        val_metrics = {"loss_total": jnp.array(0.4)}
        
        monitor.update(
            epoch=10,
            train_metrics=train_metrics,
            val_metrics=val_metrics
        )
        
        assert len(monitor.metrics_history) == 1
        assert len(monitor.val_metrics_history) == 1
        
        val_recorded = monitor.val_metrics_history[0]
        assert val_recorded.epoch == 10
        assert abs(val_recorded.loss_total - 0.4) < 1e-6
        assert abs(val_recorded.val_loss - 0.4) < 1e-6
    
    def test_early_stopping(self, temp_output_dir):
        """Test early stopping functionality."""
        config = MonitoringConfig(
            output_dir=temp_output_dir,
            experiment_name="early_stop_test",
            patience=3,
            min_delta=1e-3,
            log_every=1,
        )
        
        monitor = TrainingMonitor(config)
        
        # Simulate training with no improvement
        losses = [1.0, 1.0001, 1.0002, 1.0001, 1.0003]  # No real improvement, some noise
        
        should_continue = True
        for epoch, loss in enumerate(losses):
            train_metrics = {"loss_total": jnp.array(loss)}
            should_continue = monitor.update(epoch, train_metrics)
            
            if not should_continue:
                break
        
        # Should have stopped early
        assert not should_continue
        assert monitor.should_stop
        assert monitor.patience_counter >= 3
    
    def test_metrics_saving(self, monitor_config):
        """Test metrics saving functionality."""
        monitor = TrainingMonitor(monitor_config)
        
        # Add some metrics
        for epoch in range(20):
            train_metrics = {
                "loss_total": jnp.array(1.0 - epoch * 0.01),  # Decreasing loss
                "eJ_stats": {"mean": jnp.array(1.0 + epoch * 0.001)}
            }
            monitor.update(epoch, train_metrics)
        
        # Save should have been triggered at epoch 15 (save_every=15)
        metrics_file = Path(monitor_config.output_dir) / monitor_config.experiment_name / "metrics.json"
        assert metrics_file.exists()
        
        # Load and verify saved metrics
        with open(metrics_file, 'r') as f:
            saved_data = json.load(f)
        
        assert "config" in saved_data
        assert "training_metrics" in saved_data
        assert "summary" in saved_data
        
        # The file was saved at epoch 15, so it only contains epochs 0-15 (16 total)
        assert len(saved_data["training_metrics"]) >= 16
        # total_epochs should match the actual saved metrics count
        assert saved_data["summary"]["total_epochs"] >= 16
    
    def test_finalize(self, monitor_config):
        """Test monitor finalization."""
        monitor = TrainingMonitor(monitor_config)
        
        # Add some metrics
        train_metrics = {"loss_total": jnp.array(0.1)}
        monitor.update(10, train_metrics)
        
        # Finalize
        monitor.finalize()
        
        # Check that final metrics are saved
        metrics_file = Path(monitor_config.output_dir) / monitor_config.experiment_name / "metrics.json"
        assert metrics_file.exists()


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_create_run_name(self):
        """Test run name generation."""
        # Test with timestamp
        name_with_time = create_run_name("test", timestamp=True)
        assert name_with_time.startswith("test_")
        assert len(name_with_time) > 5  # Should include timestamp
        
        # Test without timestamp
        name_no_time = create_run_name("test", timestamp=False)
        assert name_no_time == "test"
    
    def test_load_metrics_from_file(self):
        """Test loading metrics from JSON file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            test_data = {
                "config": {"experiment_name": "test"},
                "training_metrics": [{"epoch": 0, "loss_total": 1.0}],
                "summary": {"total_epochs": 1}
            }
            json.dump(test_data, f)
            temp_file = f.name
        
        try:
            loaded_data = load_metrics_from_file(temp_file)
            assert loaded_data == test_data
        finally:
            os.unlink(temp_file)


if __name__ == "__main__":
    pytest.main([__file__])