"""
Tests for JAX neural network models.

Test coverage:
- Model initialization and parameter shapes
- Forward pass correctness
- Batch processing  
- Precision handling (fp32/bfloat16)
- Residual connections
- Dropout behavior
- Gradient flow
"""
import pytest
import os

# Force JAX to use CPU backend (Metal support is experimental)
os.environ['JAX_PLATFORMS'] = 'cpu'

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

# Skip all tests if JAX not available
jax = pytest.importorskip("jax")

# Import the models to test
from models_jax import ResidualBlock, MLPTower, NNFE_MLP, count_parameters, get_model_summary


class TestResidualBlock:
    """Test ResidualBlock component"""
    
    def test_basic_forward_pass(self):
        """Test basic forward pass with correct shapes"""
        model = ResidualBlock(width=64)
        rng = jr.PRNGKey(42)
        
        # Test input
        x = jnp.ones((2, 64))  # (batch, width)
        
        # Initialize and run
        params = model.init(rng, x, training=False)
        output = model.apply(params, x, training=False)
        
        # Check shape preservation
        assert output.shape == x.shape
        
        # Check output is different from input (not identity)
        assert not jnp.allclose(output, x, atol=1e-6)
    
    def test_layer_normalization(self):
        """Test with layer normalization enabled"""
        model = ResidualBlock(width=64, use_ln=True)
        rng = jr.PRNGKey(42)
        
        x = jnp.ones((2, 64))
        params = model.init(rng, x, training=False)
        output = model.apply(params, x, training=False)
        
        assert output.shape == x.shape
        assert jnp.isfinite(output).all()
    
    def test_dropout_training_vs_eval(self):
        """Test dropout behavior in training vs evaluation mode"""
        model = ResidualBlock(width=64, dropout_rate=0.5)
        rng = jr.PRNGKey(42)
        
        x = jnp.ones((2, 64))
        params = model.init(rng, x, training=True)
        
        # Multiple forward passes in training mode should differ
        out1 = model.apply(params, x, training=True, rngs={'dropout': jr.PRNGKey(1)})
        out2 = model.apply(params, x, training=True, rngs={'dropout': jr.PRNGKey(2)})
        
        # Should be different due to dropout
        assert not jnp.allclose(out1, out2, rtol=1e-6)
        
        # Eval mode should be deterministic
        out3 = model.apply(params, x, training=False)
        out4 = model.apply(params, x, training=False)
        
        assert jnp.allclose(out3, out4)
    
    def test_dtype_consistency(self):
        """Test dtype handling"""
        model = ResidualBlock(width=64, dtype=jnp.float32)
        rng = jr.PRNGKey(42)
        
        x = jnp.ones((2, 64), dtype=jnp.float32)
        params = model.init(rng, x, training=False)
        output = model.apply(params, x, training=False)
        
        assert output.dtype == jnp.float32


class TestMLPTower:
    """Test MLPTower component"""
    
    def test_basic_architecture(self):
        """Test basic tower architecture"""
        model = MLPTower(widths=(128, 128, 64), out_dim=3)
        rng = jr.PRNGKey(42)
        
        x = jnp.ones((2, 4))  # (batch, input_dim)
        params = model.init(rng, x, training=False)
        output = model.apply(params, x, training=False)
        
        assert output.shape == (2, 3)  # (batch, out_dim)
        assert jnp.isfinite(output).all()
    
    def test_residual_connections(self):
        """Test residual connections when enabled"""
        # Same width throughout for residual connections
        model_residual = MLPTower(widths=(64, 64, 64), out_dim=3, use_residual=True)
        model_no_residual = MLPTower(widths=(64, 64, 64), out_dim=3, use_residual=False)
        
        rng = jr.PRNGKey(42)
        x = jnp.ones((2, 4))
        
        # Initialize with same key for fair comparison
        params_res = model_residual.init(rng, x, training=False)
        params_no_res = model_no_residual.init(rng, x, training=False)
        
        out_res = model_residual.apply(params_res, x, training=False)
        out_no_res = model_no_residual.apply(params_no_res, x, training=False)
        
        # Both should work
        assert out_res.shape == (2, 3)
        assert out_no_res.shape == (2, 3)
        assert jnp.isfinite(out_res).all()
        assert jnp.isfinite(out_no_res).all()
    
    def test_mixed_precision(self):
        """Test mixed precision: fp32 params, bfloat16 forward"""
        model = MLPTower(
            widths=(64, 64), out_dim=3,
            dtype=jnp.bfloat16, param_dtype=jnp.float32
        )
        rng = jr.PRNGKey(42)
        
        x = jnp.ones((2, 4), dtype=jnp.bfloat16)
        params = model.init(rng, x, training=False)
        output = model.apply(params, x, training=False)
        
        # Check parameter precision
        def check_params_dtype(params_tree):
            leaves = jax.tree_util.tree_leaves(params_tree)
            return all(leaf.dtype == jnp.float32 for leaf in leaves)
        
        assert check_params_dtype(params), "Parameters should be fp32"
        assert output.dtype == jnp.bfloat16, "Output should be bfloat16"
        assert output.shape == (2, 3)
    
    def test_activation_functions(self):
        """Test different activation functions"""
        from flax import linen as nn
        activations = [nn.silu, nn.relu, nn.gelu, nn.tanh]
        
        for act_fn in activations:
            model = MLPTower(widths=(32, 32), out_dim=2, act=act_fn)
            rng = jr.PRNGKey(42)
            
            x = jnp.ones((1, 4))
            params = model.init(rng, x, training=False)
            output = model.apply(params, x, training=False)
            
            assert output.shape == (1, 2)
            assert jnp.isfinite(output).all()
    
    def test_variable_widths(self):
        """Test tower with variable layer widths"""
        model = MLPTower(widths=(32, 64, 128, 64, 32), out_dim=3)
        rng = jr.PRNGKey(42)
        
        x = jnp.ones((2, 4))
        params = model.init(rng, x, training=False)
        output = model.apply(params, x, training=False)
        
        assert output.shape == (2, 3)
        assert jnp.isfinite(output).all()


class TestNNFE_MLP:
    """Test main NNFE_MLP model"""
    
    def test_dual_tower_forward(self):
        """Test dual-tower architecture"""
        model = NNFE_MLP(hidden=64, depth=3)
        rng = jr.PRNGKey(42)
        
        # Mock inputs
        B, N, E = 2, 10, 5
        x_nodes = jnp.ones((B, N, 4))  # Node features
        x_elems = jnp.ones((B, E, 4))  # Element features
        
        params = model.init(rng, x_nodes, x_elems, training=False)
        U_pred, Lk_pred = model.apply(params, x_nodes, x_elems, training=False)
        
        # Check output shapes
        assert U_pred.shape == (B, N, 3), f"Expected U shape (B,N,3), got {U_pred.shape}"
        assert Lk_pred.shape == (B, E), f"Expected Lk shape (B,E), got {Lk_pred.shape}"
        
        # Check finite outputs
        assert jnp.isfinite(U_pred).all()
        assert jnp.isfinite(Lk_pred).all()
    
    def test_input_validation(self):
        """Test input shape validation"""
        model = NNFE_MLP(hidden=32, depth=2)
        rng = jr.PRNGKey(42)
        
        B, N, E = 2, 10, 5
        
        # Wrong feature dimensions should raise AssertionError
        with pytest.raises(AssertionError, match="Node features should have 4 dims"):
            x_nodes = jnp.ones((B, N, 3))  # Wrong: only 3 features
            x_elems = jnp.ones((B, E, 4))
            model.init(rng, x_nodes, x_elems, training=False)
        
        with pytest.raises(AssertionError, match="Element features should have 4 dims"):
            x_nodes = jnp.ones((B, N, 4))
            x_elems = jnp.ones((B, E, 5))  # Wrong: 5 features
            model.init(rng, x_nodes, x_elems, training=False)
        
        with pytest.raises(AssertionError, match="Batch sizes must match"):
            x_nodes = jnp.ones((B, N, 4))
            x_elems = jnp.ones((B+1, E, 4))  # Wrong batch size
            model.init(rng, x_nodes, x_elems, training=False)
    
    def test_parameter_count(self):
        """Test parameter count is reasonable"""
        model = NNFE_MLP(hidden=128, depth=4)
        rng = jr.PRNGKey(42)
        
        B, N, E = 1, 100, 50
        x_nodes = jnp.ones((B, N, 4))
        x_elems = jnp.ones((B, E, 4))
        
        params = model.init(rng, x_nodes, x_elems, training=False)
        
        # Count parameters
        param_count = count_parameters(params)
        print(f"Model parameter count: {param_count:,}")
        
        # Reasonable bounds (should be in hundreds of thousands)
        assert 10_000 < param_count < 10_000_000, f"Parameter count {param_count} seems unreasonable"
    
    def test_different_batch_sizes(self):
        """Test model works with different batch sizes"""
        model = NNFE_MLP(hidden=32, depth=2)
        rng = jr.PRNGKey(42)
        
        N, E = 20, 15
        
        # Initialize with batch size 1
        x_nodes_init = jnp.ones((1, N, 4))
        x_elems_init = jnp.ones((1, E, 4))
        params = model.init(rng, x_nodes_init, x_elems_init, training=False)
        
        # Test different batch sizes
        for B in [1, 3, 8]:
            x_nodes = jnp.ones((B, N, 4))
            x_elems = jnp.ones((B, E, 4))
            
            U_pred, Lk_pred = model.apply(params, x_nodes, x_elems, training=False)
            
            assert U_pred.shape == (B, N, 3)
            assert Lk_pred.shape == (B, E)
    
    def test_training_vs_eval_mode(self):
        """Test training vs evaluation mode differences"""
        model = NNFE_MLP(hidden=32, depth=2, dropout_rate=0.1)
        rng = jr.PRNGKey(42)
        
        B, N, E = 2, 10, 5
        x_nodes = jnp.ones((B, N, 4))
        x_elems = jnp.ones((B, E, 4))
        
        params = model.init(rng, x_nodes, x_elems, training=True)
        
        # Training mode (with dropout)
        U1, Lk1 = model.apply(
            params, x_nodes, x_elems, training=True, 
            rngs={'dropout': jr.PRNGKey(1)}
        )
        U2, Lk2 = model.apply(
            params, x_nodes, x_elems, training=True,
            rngs={'dropout': jr.PRNGKey(2)}
        )
        
        # Should differ due to dropout
        assert not jnp.allclose(U1, U2, rtol=1e-6)
        assert not jnp.allclose(Lk1, Lk2, rtol=1e-6)
        
        # Eval mode should be deterministic
        U3, Lk3 = model.apply(params, x_nodes, x_elems, training=False)
        U4, Lk4 = model.apply(params, x_nodes, x_elems, training=False)
        
        assert jnp.allclose(U3, U4)
        assert jnp.allclose(Lk3, Lk4)
    
    def test_gradient_flow(self):
        """Test that gradients flow properly through both towers"""
        model = NNFE_MLP(hidden=32, depth=2)
        rng = jr.PRNGKey(42)
        
        B, N, E = 2, 5, 3
        x_nodes = jnp.ones((B, N, 4))
        x_elems = jnp.ones((B, E, 4))
        
        def loss_fn(params):
            U_pred, Lk_pred = model.apply(params, x_nodes, x_elems, training=False)
            # Simple loss: sum of squares
            return jnp.sum(U_pred**2) + jnp.sum(Lk_pred**2)
        
        params = model.init(rng, x_nodes, x_elems, training=False)
        
        # Check gradient computation
        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        
        # Loss should be positive
        assert loss_val > 0
        
        # All gradients should be finite
        def check_grads_finite(grad_tree):
            leaves = jax.tree_util.tree_leaves(grad_tree)
            return all(jnp.isfinite(leaf).all() for leaf in leaves)
        
        assert check_grads_finite(grads), "Some gradients are not finite"
        
        # Some gradients should be non-zero
        grad_norms = [jnp.linalg.norm(leaf) for leaf in jax.tree_util.tree_leaves(grads)]
        assert any(norm > 1e-6 for norm in grad_norms), "All gradients are effectively zero"
    
    def test_different_mesh_sizes(self):
        """Test model works with different mesh sizes (N, E)"""
        model = NNFE_MLP(hidden=16, depth=2)
        rng = jr.PRNGKey(42)
        
        B = 2
        
        # Test various mesh sizes
        mesh_sizes = [(10, 5), (50, 25), (100, 80)]
        
        for N, E in mesh_sizes:
            x_nodes = jnp.ones((B, N, 4))
            x_elems = jnp.ones((B, E, 4))
            
            # Should work regardless of mesh size
            params = model.init(rng, x_nodes, x_elems, training=False)
            U_pred, Lk_pred = model.apply(params, x_nodes, x_elems, training=False)
            
            assert U_pred.shape == (B, N, 3)
            assert Lk_pred.shape == (B, E)
            assert jnp.isfinite(U_pred).all()
            assert jnp.isfinite(Lk_pred).all()


class TestModelUtilities:
    """Test utility functions"""
    
    def test_count_parameters(self):
        """Test parameter counting function"""
        model = NNFE_MLP(hidden=32, depth=2)
        rng = jr.PRNGKey(42)
        
        B, N, E = 1, 10, 5
        x_nodes = jnp.ones((B, N, 4))
        x_elems = jnp.ones((B, E, 4))
        
        params = model.init(rng, x_nodes, x_elems, training=False)
        param_count = count_parameters(params)
        
        assert isinstance(param_count, int)
        assert param_count > 0
    
    def test_get_model_summary(self):
        """Test model summary function"""
        model = NNFE_MLP(hidden=32, depth=2)
        rng = jr.PRNGKey(42)
        
        input_shapes = {
            'nodes': (2, 10, 4),
            'elems': (2, 5, 4)
        }
        
        summary = get_model_summary(model, input_shapes, rng)
        
        assert 'total_parameters' in summary
        assert 'input_shapes' in summary
        assert 'output_shapes' in summary
        assert summary['output_shapes']['U_pred'] == (2, 10, 3)
        assert summary['output_shapes']['Lk_pred'] == (2, 5)


class TestModelIntegration:
    """Integration tests for model components"""
    
    def test_model_serialization(self):
        """Test that model can be serialized/deserialized"""
        model = NNFE_MLP(hidden=32, depth=2)
        rng = jr.PRNGKey(42)
        
        B, N, E = 1, 10, 5
        x_nodes = jnp.ones((B, N, 4))
        x_elems = jnp.ones((B, E, 4))
        
        # Initialize and get output
        params = model.init(rng, x_nodes, x_elems, training=False)
        U_orig, Lk_orig = model.apply(params, x_nodes, x_elems, training=False)
        
        # Serialize parameters (convert to numpy and back)
        params_np = jax.tree_util.tree_map(np.array, params)
        params_restored = jax.tree_util.tree_map(jnp.array, params_np)
        
        # Check that restored model gives same output
        U_restored, Lk_restored = model.apply(params_restored, x_nodes, x_elems, training=False)
        
        assert jnp.allclose(U_orig, U_restored)
        assert jnp.allclose(Lk_orig, Lk_restored)
    
    def test_model_determinism(self):
        """Test model gives consistent outputs"""
        model = NNFE_MLP(hidden=16, depth=2)
        rng = jr.PRNGKey(42)
        
        B, N, E = 1, 5, 3
        x_nodes = jnp.ones((B, N, 4))
        x_elems = jnp.ones((B, E, 4))
        
        params = model.init(rng, x_nodes, x_elems, training=False)
        
        # Get reference output
        U_ref, Lk_ref = model.apply(params, x_nodes, x_elems, training=False)
        
        # Test multiple times should give same result (deterministic)
        for _ in range(3):
            U_test, Lk_test = model.apply(params, x_nodes, x_elems, training=False)
            assert jnp.allclose(U_ref, U_test)
            assert jnp.allclose(Lk_ref, Lk_test)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])