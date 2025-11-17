"""
Tests for configuration management.

This test suite ensures that configuration loading, validation, and mapping
work correctly across all scenarios.
"""

import tempfile
import yaml
from pathlib import Path
import pytest
from typing import Dict, Any

from config import (
    ModelConfig,
    TrainingConfig,
    LossWeightsConfig,
    BarrierConfig,
    DataConfig,
    MonitoringConfig,
    NNFEConfig,
    load_config_from_dict,
    load_config_from_yaml,
    validate_config,
    create_default_config,
    save_config_to_yaml,
)


class TestConfigDataClasses:
    """Test individual config dataclasses."""
    
    def test_model_config_defaults(self):
        """Test ModelConfig default values."""
        config = ModelConfig()
        assert config.hidden_dim == 256
        assert config.depth == 6
        assert config.dropout_rate == 0.0
        assert config.use_ln is False
    
    def test_model_config_custom(self):
        """Test ModelConfig with custom values."""
        config = ModelConfig(
            hidden_dim=512,
            depth=8,
            dropout_rate=0.1,
            use_ln=True
        )
        assert config.hidden_dim == 512
        assert config.depth == 8
        assert config.dropout_rate == 0.1
        assert config.use_ln is True
    
    def test_training_config_defaults(self):
        """Test TrainingConfig default values."""
        config = TrainingConfig()
        assert config.num_epochs == 2000
        assert config.batch_size == 8
        assert config.learning_rate == 1e-3
        assert config.warmup_epochs == 100
        assert config.optimizer == "adamw"
        assert config.weight_decay == 1e-4
        assert config.gradient_clip_norm == 1.0
    
    def test_loss_weights_config_defaults(self):
        """Test LossWeightsConfig default values."""
        config = LossWeightsConfig()
        assert config.w_res_initial == 1.0
        assert config.w_res_final == 1.0
        assert config.w_barrier_initial == 0.0
        assert config.w_barrier_final == 1e-3
        assert config.w_U_initial == 0.0
        assert config.w_U_final == 1.0
        assert config.w_Lk_initial == 0.0
        assert config.w_Lk_final == 1.0
    
    def test_barrier_config_defaults(self):
        """Test BarrierConfig default values."""
        config = BarrierConfig()
        assert config.eJ_min == 0.5
        assert config.eJ_max == 2.0
        assert config.softness == 50.0
    
    def test_data_config_defaults(self):
        """Test DataConfig default values."""
        config = DataConfig()
        assert config.mesh_path == "data/1x16x10/p2_1x16x10.feb"
        assert config.pressure_range == [1e-4, 10.0]
        assert config.num_pressure_points == 50
        assert config.anchor_dirs == ["data/1x16x10/1e-4", "data/1x16x10/1e-3"]
        assert config.anchor_pressures == [1e-4, 1e-3]
    
    def test_monitoring_config_defaults(self):
        """Test MonitoringConfig default values."""
        config = MonitoringConfig()
        assert config.log_every == 10
        assert config.plot_every == 100
        assert config.save_every == 500
        assert config.track_gradients is True
        assert config.patience == 0


class TestConfigLoading:
    """Test configuration loading from various sources."""
    
    def test_load_from_empty_dict(self):
        """Test loading from empty dictionary uses all defaults."""
        config = load_config_from_dict({})
        
        # Check that all sub-configs use defaults
        assert config.model.hidden_dim == 256
        assert config.training.num_epochs == 2000
        assert config.loss_weights.w_res_initial == 1.0
        assert config.barrier.eJ_min == 0.5
        assert config.data.mesh_path == "data/1x16x10/p2_1x16x10.feb"
        assert config.monitoring.log_every == 10
    
    def test_load_from_partial_dict(self):
        """Test loading from partial dictionary."""
        config_dict = {
            "model": {
                "hidden_dim": 512,
                "depth": 4,
            },
            "training": {
                "num_epochs": 1000,
                "learning_rate": 5e-4,
            },
            # Other sections missing - should use defaults
        }
        
        config = load_config_from_dict(config_dict)
        
        # Check overridden values
        assert config.model.hidden_dim == 512
        assert config.model.depth == 4
        assert config.training.num_epochs == 1000
        assert config.training.learning_rate == 5e-4
        
        # Check defaults are preserved
        assert config.model.dropout_rate == 0.0  # default
        assert config.training.batch_size == 8  # default
        assert config.loss_weights.w_res_initial == 1.0  # default
        assert config.barrier.eJ_min == 0.5  # default
    
    def test_load_from_complete_dict(self):
        """Test loading from complete dictionary."""
        config_dict = {
            "model": {
                "hidden_dim": 128,
                "depth": 3,
                "dropout_rate": 0.2,
                "use_ln": True,
            },
            "training": {
                "num_epochs": 500,
                "batch_size": 16,
                "learning_rate": 2e-3,
                "warmup_epochs": 50,
                "optimizer": "adam",
                "weight_decay": 5e-5,
                "gradient_clip_norm": 0.5,
            },
            "loss_weights": {
                "w_res_initial": 0.5,
                "w_res_final": 2.0,
                "w_barrier_initial": 0.1,
                "w_barrier_final": 0.01,
                "w_U_initial": 0.2,
                "w_U_final": 0.8,
                "w_Lk_initial": 0.3,
                "w_Lk_final": 1.2,
            },
            "barrier": {
                "eJ_min": 0.3,
                "eJ_max": 3.0,
                "softness": 100.0,
            },
            "data": {
                "mesh_path": "custom/path/mesh.feb",
                "pressure_range": [1e-5, 10.0],
                "num_pressure_points": 50,
                "anchor_dirs": ["dir1", "dir2"],
                "anchor_pressures": [1e-4, 1e-2],
            },
            "monitoring": {
                "log_every": 5,
                "plot_every": 50,
                "save_every": 200,
                "track_gradients": False,
                "patience": 100,
            }
        }
        
        config = load_config_from_dict(config_dict)
        
        # Verify all values are correctly loaded
        assert config.model.hidden_dim == 128
        assert config.model.depth == 3
        assert config.model.dropout_rate == 0.2
        assert config.model.use_ln is True
        
        assert config.training.num_epochs == 500
        assert config.training.batch_size == 16
        assert config.training.learning_rate == 2e-3
        assert config.training.warmup_epochs == 50
        assert config.training.optimizer == "adam"
        assert config.training.weight_decay == 5e-5
        assert config.training.gradient_clip_norm == 0.5
        
        assert config.loss_weights.w_res_initial == 0.5
        assert config.loss_weights.w_res_final == 2.0
        assert config.loss_weights.w_barrier_initial == 0.1
        assert config.loss_weights.w_barrier_final == 0.01
        assert config.loss_weights.w_U_initial == 0.2
        assert config.loss_weights.w_U_final == 0.8
        assert config.loss_weights.w_Lk_initial == 0.3
        assert config.loss_weights.w_Lk_final == 1.2
        
        assert config.barrier.eJ_min == 0.3
        assert config.barrier.eJ_max == 3.0
        assert config.barrier.softness == 100.0
        
        assert config.data.mesh_path == "custom/path/mesh.feb"
        assert config.data.pressure_range == [1e-5, 10.0]
        assert config.data.num_pressure_points == 50
        assert config.data.anchor_dirs == ["dir1", "dir2"]
        assert config.data.anchor_pressures == [1e-4, 1e-2]
        
        assert config.monitoring.log_every == 5
        assert config.monitoring.plot_every == 50
        assert config.monitoring.save_every == 200
        assert config.monitoring.track_gradients is False
        assert config.monitoring.patience == 100
    
    def test_load_from_yaml_file(self):
        """Test loading from YAML file."""
        config_dict = {
            "model": {"hidden_dim": 64, "depth": 2},
            "training": {"num_epochs": 100, "batch_size": 4},
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config_dict, f)
            temp_path = f.name
        
        try:
            config = load_config_from_yaml(temp_path)
            assert config.model.hidden_dim == 64
            assert config.model.depth == 2
            assert config.training.num_epochs == 100
            assert config.training.batch_size == 4
            # Check defaults are preserved
            assert config.model.dropout_rate == 0.0
            assert config.training.learning_rate == 1e-3
        finally:
            Path(temp_path).unlink()
    
    def test_load_from_nonexistent_yaml_file(self):
        """Test error handling for nonexistent YAML file."""
        with pytest.raises(FileNotFoundError):
            load_config_from_yaml("/nonexistent/path/config.yaml")


class TestConfigValidation:
    """Test configuration validation."""
    
    def test_valid_default_config(self):
        """Test that default config is valid."""
        config = create_default_config()
        errors = validate_config(config)
        
        # Should have no errors since mesh file exists and all defaults are valid
        assert len(errors) == 0
    
    def test_model_validation_errors(self):
        """Test model validation errors."""
        config = create_default_config()
        
        # Test invalid hidden_dim
        config.model.hidden_dim = -10
        errors = validate_config(config)
        assert any("hidden_dim must be positive" in error for error in errors)
        
        # Test invalid depth
        config.model.hidden_dim = 256  # Reset
        config.model.depth = 0
        errors = validate_config(config)
        assert any("depth must be positive" in error for error in errors)
        
        # Test invalid dropout_rate
        config.model.depth = 6  # Reset
        config.model.dropout_rate = 1.5
        errors = validate_config(config)
        assert any("dropout_rate must be in [0.0, 1.0)" in error for error in errors)
    
    def test_training_validation_errors(self):
        """Test training validation errors."""
        config = create_default_config()
        
        # Test invalid num_epochs
        config.training.num_epochs = -100
        errors = validate_config(config)
        assert any("num_epochs must be positive" in error for error in errors)
        
        # Test invalid learning_rate
        config.training.num_epochs = 1000  # Reset
        config.training.learning_rate = -0.001
        errors = validate_config(config)
        assert any("learning_rate must be positive" in error for error in errors)
        
        # Test invalid optimizer
        config.training.learning_rate = 1e-3  # Reset
        config.training.optimizer = "invalid_optimizer"
        errors = validate_config(config)
        assert any("optimizer must be one of" in error for error in errors)
    
    def test_barrier_validation_errors(self):
        """Test barrier validation errors."""
        config = create_default_config()
        
        # Test invalid eJ_min
        config.barrier.eJ_min = -0.5
        errors = validate_config(config)
        assert any("eJ_min must be positive" in error for error in errors)
        
        # Test eJ_max <= eJ_min
        config.barrier.eJ_min = 2.0
        config.barrier.eJ_max = 1.5
        errors = validate_config(config)
        assert any("eJ_max must be greater than eJ_min" in error for error in errors)
    
    def test_data_validation_errors(self):
        """Test data validation errors."""
        config = create_default_config()
        
        # Test invalid pressure_range
        config.data.pressure_range = [1.0, 0.5]  # min > max
        errors = validate_config(config)
        assert any("pressure_range[0] must be less than pressure_range[1]" in error for error in errors)
        
        # Test mismatched anchor arrays
        config.data.pressure_range = [1e-4, 10.0]  # Reset
        config.data.anchor_dirs = ["dir1", "dir2", "dir3"]
        config.data.anchor_pressures = [1e-4, 1e-3]  # Different length
        errors = validate_config(config)
        assert any("anchor_dirs and anchor_pressures must have same length" in error for error in errors)
    
    def test_monitoring_validation_errors(self):
        """Test monitoring validation errors."""
        config = create_default_config()
        
        # Test invalid log_every
        config.monitoring.log_every = 0
        errors = validate_config(config)
        assert any("log_every must be positive" in error for error in errors)
        
        # Test invalid patience
        config.monitoring.log_every = 10  # Reset
        config.monitoring.patience = -10
        errors = validate_config(config)
        assert any("patience must be non-negative" in error for error in errors)


class TestConfigSaving:
    """Test configuration saving."""
    
    def test_save_and_reload_config(self):
        """Test saving config to YAML and reloading it."""
        # Create custom config
        original_config = NNFEConfig(
            model=ModelConfig(hidden_dim=512, depth=8, dropout_rate=0.1),
            training=TrainingConfig(num_epochs=1500, batch_size=16, learning_rate=5e-4),
            loss_weights=LossWeightsConfig(w_res_initial=0.5, w_U_final=2.0),
            barrier=BarrierConfig(eJ_min=0.3, eJ_max=3.0),
            data=DataConfig(mesh_path="custom/mesh.feb", num_pressure_points=30),
            monitoring=MonitoringConfig(log_every=5, patience=50),
        )
        
        with tempfile.TemporaryDirectory() as temp_dir:
            yaml_path = Path(temp_dir) / "test_config.yaml"
            
            # Save config
            save_config_to_yaml(original_config, yaml_path)
            assert yaml_path.exists()
            
            # Reload config
            reloaded_config = load_config_from_yaml(yaml_path)
            
            # Verify all values match
            assert reloaded_config.model.hidden_dim == 512
            assert reloaded_config.model.depth == 8
            assert reloaded_config.model.dropout_rate == 0.1
            
            assert reloaded_config.training.num_epochs == 1500
            assert reloaded_config.training.batch_size == 16
            assert reloaded_config.training.learning_rate == 5e-4
            
            assert reloaded_config.loss_weights.w_res_initial == 0.5
            assert reloaded_config.loss_weights.w_U_final == 2.0
            
            assert reloaded_config.barrier.eJ_min == 0.3
            assert reloaded_config.barrier.eJ_max == 3.0
            
            assert reloaded_config.data.mesh_path == "custom/mesh.feb"
            assert reloaded_config.data.num_pressure_points == 30
            
            assert reloaded_config.monitoring.log_every == 5
            assert reloaded_config.monitoring.patience == 50


class TestConfigIntegration:
    """Test integration with existing YAML configs."""
    
    def test_load_default_yaml_config(self):
        """Test loading the actual default.yaml config file."""
        default_config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        
        if default_config_path.exists():
            config = load_config_from_yaml(default_config_path)
            
            # Basic sanity checks
            assert isinstance(config.model.hidden_dim, int)
            assert config.model.hidden_dim > 0
            assert isinstance(config.training.learning_rate, float)
            assert config.training.learning_rate > 0
            assert config.training.optimizer in ["adamw", "adam", "sgd"]
            assert len(config.data.pressure_range) == 2
            assert config.data.pressure_range[0] < config.data.pressure_range[1]
    
    def test_load_quick_test_yaml_config(self):
        """Test loading the actual quick_test.yaml config file."""
        quick_test_config_path = Path(__file__).parent.parent / "configs" / "quick_test.yaml"
        
        if quick_test_config_path.exists():
            config = load_config_from_yaml(quick_test_config_path)
            
            # Should be a smaller config for testing
            assert config.training.num_epochs <= 100  # Should be small for testing
            assert config.model.hidden_dim <= 128     # Should be small for testing


if __name__ == "__main__":
    pytest.main([__file__])