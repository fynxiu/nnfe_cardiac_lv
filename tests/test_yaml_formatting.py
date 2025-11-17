#!/usr/bin/env python3
"""
Test cases for HighPrecisionYAMLDumper to ensure correct content and formatting.

This test verifies that our custom YAML dumper:
1. Preserves all values accurately (roundtrip test)
2. Formats numbers for readability:
   - Scientific notation for very small/large numbers (1e-05, 2e-07)
   - Clean decimals for normal range (0.1, 0.95, 1.0, 2.0)
   - Integers formatted as floats for consistency (4.0, 150.0)
3. Removes excessive precision while maintaining accuracy
"""

import pytest
import yaml
import numpy as np
from train_nnfe import HighPrecisionYAMLDumper


class TestYAMLFormatting:
    """Test cases for YAML formatting."""
    
    @pytest.fixture
    def sample_config(self):
        """Sample configuration data with various numeric types."""
        return {
            "training": {
                "learning_rate": 1.0e-5,      # Small scientific 
                "batch_size": 4,              # Integer -> 4.0
                "weight_decay": 1.0e-6,       # Very small scientific
                "gradient_clip_norm": 1.0,    # Clean decimal
            },
            "loss_weights": {
                "w_U_initial": 2.0,           # Clean decimal
                "w_res_initial": 1.0e-4,      # Small scientific
                "w_barrier_final": 1.0e-5,    # Very small scientific
            },
            "dynamic_weights": {
                "eta_w": 0.1,                 # Clean decimal 
                "ema_beta": 0.95,             # Clean decimal
                "target_ratio_U": 1.0,        # Clean decimal
                "target_ratio_Res": 0.3,      # Clean decimal
            },
            "monitoring": {
                "min_delta": 2.0e-7,          # Very small scientific
                "patience": 150,              # Integer -> 150.0
            },
            "edge_cases": {
                "zero": 0.0,                  # Exact zero
                "tiny": 1e-12,                # Extremely small
                "large": 1000.0,              # Large number
                "huge": 1e6,                  # Very large
            }
        }
    
    def test_roundtrip_accuracy(self, sample_config):
        """Test that values are preserved exactly through dump -> load cycle."""
        yaml_output = yaml.dump(sample_config, Dumper=HighPrecisionYAMLDumper, default_flow_style=False)
        loaded_config = yaml.safe_load(yaml_output)
        
        def compare_values(original, loaded, path=""):
            """Recursively compare original and loaded values."""
            if isinstance(original, dict) and isinstance(loaded, dict):
                for key in original:
                    assert key in loaded, f"Missing key: {path}.{key}"
                    compare_values(original[key], loaded[key], f"{path}.{key}")
            elif isinstance(original, (int, float)) and isinstance(loaded, (int, float)):
                assert abs(original - loaded) <= 1e-15, f"Value mismatch at {path}: {original} != {loaded}"
            else:
                assert original == loaded, f"Value mismatch at {path}: {original} != {loaded}"
        
        compare_values(sample_config, loaded_config)
    
    def test_scientific_notation_formatting(self, sample_config):
        """Test that small and large numbers use scientific notation."""
        yaml_output = yaml.dump(sample_config, Dumper=HighPrecisionYAMLDumper, default_flow_style=False)
        lines = yaml_output.split('\\n')
        
        # Check that small numbers use scientific notation
        assert any("learning_rate: 1.0e-05" in line for line in lines), "learning_rate should use scientific notation"
        assert any("weight_decay: 1.0e-06" in line for line in lines), "weight_decay should use scientific notation"
        assert any("w_res_initial: 1.0e-04" in line for line in lines), "w_res_initial should use scientific notation"
        assert any("w_barrier_final: 1.0e-05" in line for line in lines), "w_barrier_final should use scientific notation"
        assert any("min_delta: 2.0e-07" in line for line in lines), "min_delta should use scientific notation"
        assert any("tiny: 1.0e-12" in line for line in lines), "tiny should use scientific notation"
        
        # Check that large numbers use scientific notation
        assert any("large: 1.00e+03" in line for line in lines), "large should use scientific notation"
        assert any("huge: 1.00e+06" in line for line in lines), "huge should use scientific notation"
    
    def test_clean_decimal_formatting(self, sample_config):
        """Test that normal range numbers use clean decimal format.""" 
        yaml_output = yaml.dump(sample_config, Dumper=HighPrecisionYAMLDumper, default_flow_style=False)
        lines = yaml_output.split('\\n')
        
        # Check clean decimal formatting
        assert any("gradient_clip_norm: 1.0" in line for line in lines), "gradient_clip_norm should be clean decimal"
        assert any("w_U_initial: 2.0" in line for line in lines), "w_U_initial should be clean decimal"
        assert any("eta_w: 0.1" in line for line in lines), "eta_w should be clean decimal"
        assert any("ema_beta: 0.95" in line for line in lines), "ema_beta should be clean decimal"
        assert any("target_ratio_U: 1.0" in line for line in lines), "target_ratio_U should be clean decimal"
        assert any("target_ratio_Res: 0.3" in line for line in lines), "target_ratio_Res should be clean decimal"
        assert any("zero: 0.0" in line for line in lines), "zero should be formatted as 0.0"
    
    def test_integer_to_float_conversion(self, sample_config):
        """Test that integers are formatted as floats for consistency."""
        yaml_output = yaml.dump(sample_config, Dumper=HighPrecisionYAMLDumper, default_flow_style=False)
        lines = yaml_output.split('\\n')
        
        # Check that integers get .0 suffix
        assert any("batch_size: 4.0" in line for line in lines), "integers should have .0 suffix"
        assert any("patience: 150.0" in line for line in lines), "large integers should have .0 suffix"
    
    def test_no_excessive_precision(self, sample_config):
        """Test that we don't have excessive trailing zeros or precision."""
        yaml_output = yaml.dump(sample_config, Dumper=HighPrecisionYAMLDumper, default_flow_style=False)
        
        # Should not contain excessive precision like 0.10000000 or 2.00000000
        assert "0.10000000" not in yaml_output, "Should not have excessive precision"
        assert "2.00000000" not in yaml_output, "Should not have excessive precision"
        assert "1.00000000" not in yaml_output, "Should not have excessive precision"
    
    def test_comparison_with_standard_dumper(self, sample_config):
        """Test that our formatter produces cleaner output than standard dumper."""
        custom_output = yaml.dump(sample_config, Dumper=HighPrecisionYAMLDumper, default_flow_style=False)
        standard_output = yaml.dump(sample_config, Dumper=yaml.SafeDumper, default_flow_style=False)
        
        # Our formatter should handle small numbers better
        assert "1.0e-04" in custom_output, "Custom formatter should use scientific notation for 0.0001"
        assert "0.0001" in standard_output, "Standard formatter uses decimal for 0.0001"
        
        # Our formatter should make integers consistent 
        assert "4.0" in custom_output, "Custom formatter should format integers as floats"
        assert "batch_size: 4\n" in standard_output, "Standard formatter keeps integers as integers"


def test_yaml_formatting_manual():
    """Manual test function that can be run directly."""
    # Create sample config directly (not using fixture)
    sample_config = {
        "training": {
            "learning_rate": 1.0e-5,
            "batch_size": 4,
            "weight_decay": 1.0e-6,
            "gradient_clip_norm": 1.0,
        },
        "loss_weights": {
            "w_U_initial": 2.0,
            "w_res_initial": 1.0e-4,
            "w_barrier_final": 1.0e-5,
        },
        "dynamic_weights": {
            "eta_w": 0.1,
            "ema_beta": 0.95,
            "target_ratio_U": 1.0,
            "target_ratio_Res": 0.3,
        },
        "monitoring": {
            "min_delta": 2.0e-7,
            "patience": 150,
        },
        "edge_cases": {
            "zero": 0.0,
            "tiny": 1e-12,
            "large": 1000.0,
            "huge": 1e6,
        }
    }
    
    print("=== Testing HighPrecisionYAMLDumper ===")
    yaml_output = yaml.dump(sample_config, Dumper=HighPrecisionYAMLDumper, default_flow_style=False)
    print("YAML Output:")
    print(yaml_output)
    
    # Run manual tests
    test_instance = TestYAMLFormatting()
    test_instance.test_roundtrip_accuracy(sample_config)
    test_instance.test_scientific_notation_formatting(sample_config)
    test_instance.test_clean_decimal_formatting(sample_config)
    test_instance.test_integer_to_float_conversion(sample_config)
    test_instance.test_no_excessive_precision(sample_config)
    test_instance.test_comparison_with_standard_dumper(sample_config)
    
    print("✅ All tests passed!")


if __name__ == "__main__":
    test_yaml_formatting_manual()