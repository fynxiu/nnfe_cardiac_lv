"""Tests for JAX training utilities.

This test suite covers:
- Training configuration and state management
- Data loading and batching functionality
- Optimizer creation and learning rate scheduling
- Training and evaluation step functions
- Curriculum learning weight progression
- Checkpoint saving and loading
- Dataset creation and batch generation
- Integration with models and loss functions

The tests use mock data to avoid dependencies on actual mesh files.
"""

import os

# IMPORTANT: Set CPU backend BEFORE importing JAX
os.environ["JAX_PLATFORMS"] = "cpu"

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models_jax import NNFE_MLP
from train_jax import (
    MeshDataset,
    TrainConfig,
    TrainState,
    create_optimizer,
    create_pressure_batches,
    curriculum_weights,
    eval_step,
    load_checkpoint,
    save_checkpoint,
    train_step,
)


class TestTrainConfig:
    """Test training configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = TrainConfig()

        assert config.hidden_dim == 256
        assert config.depth == 6
        assert config.learning_rate == 1e-3
        assert config.batch_size == 8
        assert config.num_epochs == 1000
        assert config.optimizer == "adamw"

    def test_custom_config(self):
        """Test custom configuration."""
        config = TrainConfig(
            learning_rate=1e-4,
            batch_size=16,
            num_epochs=500,
            optimizer="adam",
        )

        assert config.learning_rate == 1e-4
        assert config.batch_size == 16
        assert config.num_epochs == 500
        assert config.optimizer == "adam"


class TestOptimizer:
    """Test optimizer creation."""

    def test_adamw_optimizer(self):
        """Test AdamW optimizer creation."""
        config = TrainConfig(optimizer="adamw", learning_rate=1e-3)
        optimizer = create_optimizer(config)

        # Test that it's a valid gradient transformation
        dummy_params = {"w": jnp.ones((5, 3))}
        dummy_grads = {"w": jnp.ones((5, 3))}

        opt_state = optimizer.init(dummy_params)
        updates, new_opt_state = optimizer.update(dummy_grads, opt_state, dummy_params)

        assert updates["w"].shape == dummy_grads["w"].shape
        assert new_opt_state is not None

    def test_adam_optimizer(self):
        """Test Adam optimizer creation."""
        config = TrainConfig(optimizer="adam", learning_rate=1e-3)
        optimizer = create_optimizer(config)

        dummy_params = {"w": jnp.ones((3, 2))}
        dummy_grads = {"w": jnp.ones((3, 2))}

        opt_state = optimizer.init(dummy_params)
        updates, new_opt_state = optimizer.update(dummy_grads, opt_state, dummy_params)

        assert updates["w"].shape == dummy_grads["w"].shape

    def test_sgd_optimizer(self):
        """Test SGD optimizer creation."""
        config = TrainConfig(optimizer="sgd", learning_rate=1e-2)
        optimizer = create_optimizer(config)

        dummy_params = {"w": jnp.ones((2, 4))}
        dummy_grads = {"w": jnp.ones((2, 4))}

        opt_state = optimizer.init(dummy_params)
        updates, new_opt_state = optimizer.update(dummy_grads, opt_state, dummy_params)

        assert updates["w"].shape == dummy_grads["w"].shape

    def test_gradient_clipping(self):
        """Test gradient clipping."""
        config = TrainConfig(gradient_clip_norm=1.0)
        optimizer = create_optimizer(config)

        # Test with large gradients
        dummy_params = {"w": jnp.ones((3, 3))}
        large_grads = {"w": jnp.ones((3, 3)) * 10.0}  # Large gradients

        opt_state = optimizer.init(dummy_params)
        updates, new_opt_state = optimizer.update(large_grads, opt_state, dummy_params)

        # Check that gradient clipping is working by checking total gradient norm
        update_norm = jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(updates)))
        grad_norm = jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(large_grads)))

        # The update should be scaled down if gradients were large
        assert update_norm < grad_norm


class TestCurriculumLearning:
    """Test curriculum learning weight progression."""

    def test_initial_weights(self):
        """Test weights at the beginning of training."""
        config = TrainConfig(num_epochs=1000)
        weights = curriculum_weights(0, config)

        # At epoch 0, should focus on residual with minimal other losses
        assert weights["w_res"] == 1.0  # Residual loss active from start
        assert weights["w_barrier"] == 0.0
        assert weights["w_U"] == 0.0
        assert weights["w_Lk"] == 0.0

    def test_mid_training_weights(self):
        """Test weights in middle of training."""
        config = TrainConfig(num_epochs=1000, warmup_epochs=50)
        weights = curriculum_weights(500, config)

        # Should have all components active
        assert weights["w_res"] > 0
        assert weights["w_barrier"] > 0
        assert weights["w_U"] > 0
        assert weights["w_Lk"] > 0

    def test_final_weights(self):
        """Test weights at end of training."""
        config = TrainConfig(
            num_epochs=1000,
            warmup_epochs=50,
            w_res_final=1.0,
            w_barrier_final=1e-3,
            w_U_final=1.0,
            w_Lk_final=1.0,
        )
        weights = curriculum_weights(999, config)

        # Should be close to final values
        assert abs(weights["w_res"] - 1.0) < 0.1
        assert abs(weights["w_barrier"] - 1e-3) < 1e-4
        
        # Anchor weights should be maintained at minimum level to prevent drift
        # At final epoch, anchor_multiplier = 0.3 (late_anchor_maintain)
        expected_w_U = 1.0 * 0.3  # w_U_final * late_anchor_maintain
        expected_w_Lk = 1.0 * 0.3  # w_Lk_final * late_anchor_maintain
        assert abs(weights["w_U"] - expected_w_U) < 0.1
        assert abs(weights["w_Lk"] - expected_w_Lk) < 0.1

    def test_warmup_progression(self):
        """Test warmup progression."""
        config = TrainConfig(num_epochs=1000, warmup_epochs=100)

        # Early warmup
        weights_early = curriculum_weights(25, config)  # 25% through warmup
        # Late warmup
        weights_late = curriculum_weights(75, config)  # 75% through warmup

        # Later in warmup should have higher anchor weights (w_res stays constant)
        assert weights_late["w_U"] > weights_early["w_U"]
        assert weights_late["w_Lk"] > weights_early["w_Lk"]
        assert weights_late["w_res"] == weights_early["w_res"]  # w_res constant during warmup


class TestMeshDataset:
    """Test mesh dataset functionality."""

    @pytest.fixture
    def mock_mesh_data(self):
        """Create mock mesh data for testing."""
        N, E = 8, 1  # 8 nodes for hex8 element, 1 element

        X_ref = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32)  # Valid hex8 nodes
        elems_by_type = {"hex8": np.array([[0, 1, 2, 3, 4, 5, 2, 3]], dtype=np.int32)}  # Valid hex8 connectivity
        surfaces = {"PressureLoad1": [('quad4', np.array([0, 1, 2, 3]))]}
        params = {"E1": 10, "E2": 10, "E3": 10, "G12": 5, "G23": 5, "G31": 5, "v12": 0, "v23": 0, "v31": 0, "c_fung": 10}
        pressure_sequence = [0.1, 0.5, 1.0, 2.0]
        fixed_mask = np.zeros((N, 3))
        fixed_mask[0] = 1.0  # Fix first node

        return {
            "X_ref": X_ref,
            "elems_by_type": elems_by_type,
            "surfaces": surfaces,
            "params": params,
            "pressure_sequence": pressure_sequence,
            "fixed_mask": fixed_mask,
        }

    def test_dataset_creation(self, mock_mesh_data):
        """Test dataset creation."""
        dataset = MeshDataset(**mock_mesh_data)

        assert dataset.N == 8
        assert dataset.E == 1
        assert len(dataset.pressure_sequence) == 4
        assert dataset.X_ref.shape == (8, 3)
        assert dataset.bc_mask.shape == (8, 3)

    def test_batch_creation(self, mock_mesh_data):
        """Test batch data creation."""
        dataset = MeshDataset(**mock_mesh_data)
        batch_pressures = jnp.array([0.1, 0.5, 1.0])

        data = dataset.create_batch(batch_pressures)

        assert "batch_data" in data
        assert "static_data" in data

        batch_data = data["batch_data"]
        assert batch_data["p_phys"].shape == (3,)
        assert batch_data["has_anchor"].shape == (3,)
        assert batch_data["bc_mask"].shape == (8, 3)

        static_data = data["static_data"]
        assert static_data["X_ref"].shape == (8, 3)
        assert "elems_by_type" in static_data
        assert "surfaces" in static_data

    def test_model_inputs_creation(self, mock_mesh_data):
        """Test model input tensor creation."""
        dataset = MeshDataset(**mock_mesh_data)
        batch_size = 4

        inputs = dataset.create_model_inputs(batch_size)

        assert "x_nodes" in inputs
        assert "x_elems" in inputs
        assert inputs["x_nodes"].shape == (batch_size, 8, 4)  # (B, N, 4)
        assert inputs["x_elems"].shape == (batch_size, 1, 4)  # (B, E, 4)

        # Check that features are properly constructed
        # Node features should end with 1.0
        assert jnp.allclose(inputs["x_nodes"][:, :, 3], 1.0)
        # Element features should end with 1.0
        assert jnp.allclose(inputs["x_elems"][:, :, 3], 1.0)

    def test_anchor_data_handling(self, mock_mesh_data):
        """Test anchor data handling."""
        # Add anchor data
        anchor_data = {
            0.1: {"U_ref": np.random.rand(8, 3), "Lk_ref": np.random.rand(1)},
            1.0: {"U_ref": np.random.rand(8, 3), "Lk_ref": np.random.rand(1)},
        }
        mock_mesh_data["anchor_data"] = anchor_data

        dataset = MeshDataset(**mock_mesh_data)
        batch_pressures = jnp.array([0.1, 0.5, 1.0])  # 0.5 has no anchor

        data = dataset.create_batch(batch_pressures)
        batch_data = data["batch_data"]

        # Should have anchor data
        assert "U_ref" in batch_data
        assert "Lk_ref" in batch_data
        # Has anchor should be [1, 0, 1] for pressures [0.1, 0.5, 1.0]
        expected_has_anchor = jnp.array([1.0, 0.0, 1.0])
        assert jnp.allclose(batch_data["has_anchor"], expected_has_anchor)


class TestPressureBatching:
    """Test pressure sequence batching."""

    def test_pressure_batching(self):
        """Test pressure sequence batching."""
        pressures = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        batch_size = 3

        batches = create_pressure_batches(pressures, batch_size, shuffle=False)

        assert len(batches) == 3  # 7 pressures / 3 batch_size = 2 full + 1 padded
        assert batches[0].shape == (3,)  # [0.1, 0.2, 0.3]
        assert batches[1].shape == (3,)  # [0.4, 0.5, 0.6]
        assert batches[2].shape == (3,)  # [0.7, 0.7, 0.7] (padded)

    def test_pressure_batching_exact_division(self):
        """Test batching when pressure count divides evenly."""
        pressures = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        batch_size = 2

        batches = create_pressure_batches(pressures, batch_size, shuffle=False)

        assert len(batches) == 3  # Exactly 3 batches
        assert all(batch.shape == (2,) for batch in batches)

    def test_pressure_shuffling(self):
        """Test pressure shuffling."""
        pressures = [0.1, 0.2, 0.3, 0.4]
        batch_size = 2
        rng = jax.random.PRNGKey(42)

        batches_shuffled = create_pressure_batches(pressures, batch_size, shuffle=True, rng=rng)
        batches_unshuffled = create_pressure_batches(pressures, batch_size, shuffle=False)

        # Should have same total elements but potentially different order
        all_shuffled = jnp.concatenate(batches_shuffled)
        all_unshuffled = jnp.concatenate(batches_unshuffled)

        assert len(all_shuffled) == len(all_unshuffled)
        # With high probability, order should be different (unless very unlucky)


class TestTrainingSteps:
    """Test training and evaluation steps."""

    @pytest.fixture
    def mock_training_setup(self):
        """Create mock training setup."""
        N, E, B = 8, 1, 3  # 8 nodes, 1 element for valid hex8

        # Create model
        model = NNFE_MLP(
            hidden=16,
            depth=2,
            dropout_rate=0.0,
            use_ln=False,
        )

        # Initialize model parameters
        rng = jax.random.PRNGKey(42)
        X_nodes = jnp.ones((B, N, 4))
        X_elems = jnp.ones((B, E, 4))
        params = model.init(rng, x_nodes=X_nodes, x_elems=X_elems)

        # Create training state
        config = TrainConfig(learning_rate=1e-3)
        optimizer = create_optimizer(config)
        state = TrainState.create(
            apply_fn=model.apply,
            params=params,
            tx=optimizer,
            epoch=0,
            best_loss=float("inf"),
            metrics_history={},
        )

        # Mock data
        model_inputs = {"x_nodes": X_nodes, "x_elems": X_elems}
        batch_data = {
            "bc_mask": jnp.zeros((N, 3)),
            "U_bc": jnp.zeros((N, 3)),
            "p_phys": jnp.array([1.0, 2.0, 3.0]),
            "has_anchor": jnp.zeros(B),
        }
        static_data = {
            "X_ref": jnp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=jnp.float32),  # Valid hex8 geometry
            "fixed_mask": jnp.zeros((N, 3)),
            "elems_by_type": {"hex8": jnp.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=int)},  # Valid hex8 element
            "surfaces": {"PressureLoad1": {"quad4": jnp.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=int)}},  # Valid quad4 faces
            "params": {"E1": 10, "E2": 10, "E3": 10, "G12": 5, "G23": 5, "G31": 5, "v12": 0, "v23": 0, "v31": 0, "c_fung": 10},
        }
        loss_weights = {"w_res": 1.0, "w_barrier": 1e-3, "w_U": 0.1, "w_Lk": 0.1}

        return {
            "state": state,
            "model_inputs": model_inputs,
            "batch_data": batch_data,
            "static_data": static_data,
            "loss_weights": loss_weights,
        }

    def test_train_step(self, mock_training_setup):
        """Test training step execution."""
        setup = mock_training_setup

        new_state, metrics, _ = train_step(
            state=setup["state"],
            batch_data=setup["batch_data"],
            static_data=setup["static_data"],
            model_inputs=setup["model_inputs"],
            loss_weights=setup["loss_weights"],
        )

        # Check that state was updated
        assert new_state.step == setup["state"].step + 1

        # Check metrics structure
        assert "loss_total" in metrics
        assert "loss_residual" in metrics
        assert "loss_barrier" in metrics
        assert "loss_U_anchor" in metrics
        assert "loss_Lk_anchor" in metrics
        assert "grad_norm" in metrics

        # Check that loss is finite
        assert jnp.isfinite(metrics["loss_total"])
        assert metrics["loss_total"] > 0

    def test_eval_step(self, mock_training_setup):
        """Test evaluation step execution."""
        setup = mock_training_setup

        metrics = eval_step(
            state=setup["state"],
            batch_data=setup["batch_data"],
            static_data=setup["static_data"],
            model_inputs=setup["model_inputs"],
            loss_weights=setup["loss_weights"],
        )

        # Check metrics structure
        assert "loss_total" in metrics
        assert "loss_residual" in metrics
        assert "eJ_min" in metrics
        assert "eJ_max" in metrics
        assert "eJ_mean" in metrics

        # Check that loss is finite
        assert jnp.isfinite(metrics["loss_total"])
        assert metrics["loss_total"] > 0

    def test_gradient_flow(self, mock_training_setup):
        """Test that gradients flow correctly through training step."""
        setup = mock_training_setup

        # Get initial parameters
        initial_params = setup["state"].params

        # Execute training step
        new_state, metrics, _ = train_step(
            state=setup["state"],
            batch_data=setup["batch_data"],
            static_data=setup["static_data"],
            model_inputs=setup["model_inputs"],
            loss_weights=setup["loss_weights"],
        )

        # Check that parameters have changed by comparing global norms
        initial_norm = jnp.sqrt(
            sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(initial_params))
        )
        final_norm = jnp.sqrt(
            sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(new_state.params))
        )

        # Parameters should have changed (norms should be different)
        param_diff = abs(float(initial_norm - final_norm))
        assert param_diff > 1e-6, "Parameters should change during training step"

        # Gradient norm should be reasonable
        assert 0 < metrics["grad_norm"] < 1000  # Should be finite and reasonable


class TestCheckpointing:
    """Test checkpoint saving and loading."""

    def test_checkpoint_save_load(self):
        """Test checkpoint saving and loading."""
        # Create mock training state
        config = TrainConfig(learning_rate=1e-3)
        model = NNFE_MLP(hidden=8, depth=2)

        rng = jax.random.PRNGKey(42)
        X_nodes = jnp.ones((2, 5, 4))
        X_elems = jnp.ones((2, 3, 4))
        params = model.init(rng, x_nodes=X_nodes, x_elems=X_elems)

        optimizer = create_optimizer(config)
        original_state = TrainState.create(
            apply_fn=model.apply,
            params=params,
            tx=optimizer,
            epoch=42,
            best_loss=0.5,
            metrics_history={"loss": [1.0, 0.8, 0.5]},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            # Save checkpoint
            checkpoint_path = save_checkpoint(original_state, config, temp_dir, epoch=42)

            assert checkpoint_path.exists()
            assert "checkpoint_epoch_000042.pkl" in str(checkpoint_path)

            # Load checkpoint
            loaded_state, loaded_config, loaded_epoch = load_checkpoint(
                checkpoint_path, model_apply_fn=model.apply, optimizer=optimizer
            )

            # Check that loaded state matches original
            assert loaded_epoch == 42
            assert loaded_state.epoch == original_state.epoch
            assert loaded_state.best_loss == original_state.best_loss

            # Check config
            assert loaded_config.learning_rate == config.learning_rate

    def test_checkpoint_path_creation(self):
        """Test checkpoint path creation with proper state."""
        config = TrainConfig(learning_rate=1e-3)
        model = NNFE_MLP(hidden=4, depth=1)

        rng = jax.random.PRNGKey(42)
        X_nodes = jnp.ones((1, 2, 4))
        X_elems = jnp.ones((1, 1, 4))
        params = model.init(rng, x_nodes=X_nodes, x_elems=X_elems)

        optimizer = create_optimizer(config)
        state = TrainState.create(
            apply_fn=model.apply,
            params=params,
            tx=optimizer,
            epoch=123,
            best_loss=1.0,
            metrics_history={},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = save_checkpoint(state, config, temp_dir, epoch=123)

            expected_name = "checkpoint_epoch_000123.pkl"
            assert expected_name in str(checkpoint_path)
            assert checkpoint_path.parent == Path(temp_dir)


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_training_components_integration(self):
        """Test that all training components work together."""
        # Create small mock dataset
        N, E = 8, 1  # 8 nodes, 1 element for valid hex8
        X_ref = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32)  # Valid hex8 nodes
        elems_by_type = {"hex8": np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)}  # Valid hex8 connectivity
        surfaces = {"PressureLoad1": [('quad4', np.array([0, 1, 2, 3]))]}
        params = {"E1": 10, "E2": 10, "E3": 10, "G12": 5, "G23": 5, "G31": 5, "v12": 0, "v23": 0, "v31": 0, "c_fung": 10}
        pressure_sequence = [0.5, 1.0, 1.5]

        dataset = MeshDataset(
            X_ref=X_ref,
            elems_by_type=elems_by_type,
            surfaces=surfaces,
            params=params,
            pressure_sequence=pressure_sequence,
        )

        # Create model and config
        config = TrainConfig(
            hidden_dim=8,
            depth=2,
            batch_size=2,
            num_epochs=5,  # Short training
        )

        model = NNFE_MLP(
            hidden=config.hidden_dim,
            depth=config.depth,
            dropout_rate=0.0,
        )

        # Initialize state
        rng = jax.random.PRNGKey(42)
        input_shapes = {"x_nodes": (config.batch_size, N, 4), "x_elems": (config.batch_size, E, 4)}

        state = TrainState.create_from_config(config, model, input_shapes, rng)

        # Test that we can run a few training steps
        barrier_range = (config.eJ_min, config.eJ_max)

        for epoch in range(3):  # Short test
            # Create batch
            batch_pressures = jnp.array([0.5, 1.0])
            data = dataset.create_batch(batch_pressures)
            model_inputs = dataset.create_model_inputs(len(batch_pressures))

            # Get curriculum weights
            loss_weights = curriculum_weights(epoch, config)

            # Training step
            new_state, metrics, _ = train_step(
                state=state,
                batch_data=data["batch_data"],
                static_data=data["static_data"],
                model_inputs=model_inputs,
                loss_weights=loss_weights,
                barrier_range=barrier_range,
            )

            # Check that training progresses
            assert new_state.step == state.step + 1
            assert jnp.isfinite(metrics["loss_total"])

            state = new_state

        # Test evaluation
        eval_metrics = eval_step(
            state=state,
            batch_data=data["batch_data"],
            static_data=data["static_data"],
            model_inputs=model_inputs,
            loss_weights=loss_weights,
            barrier_range=barrier_range,
        )

        assert jnp.isfinite(eval_metrics["loss_total"])
        assert "eJ_min" in eval_metrics
        assert "eJ_max" in eval_metrics
        assert "eJ_mean" in eval_metrics


def test_load_anchor_data_from_dirs(tmp_path):
    """Test anchor data loading from temporary directories."""
    from train_jax import load_anchor_data_from_dirs
    
    # Create a temporary directory with displacement data
    temp_dir = tmp_path / "test_case"
    temp_dir.mkdir()
    
    # Create a simple displacement file
    disp_file = temp_dir / "displacement_test.txt"
    disp_data = "1 0.01 0.02 0.03\n2 0.04 0.05 0.06\n3 0.07 0.08 0.09\n"
    disp_file.write_text(disp_data)
    
    # Test loading from temp directory
    anchor_data = load_anchor_data_from_dirs([str(temp_dir)], [5e-4])
    
    assert 5e-4 in anchor_data
    assert "U_ref" in anchor_data[5e-4]
    assert "Lk_ref" in anchor_data[5e-4]
    assert "source_dir" in anchor_data[5e-4]
    
    # U_ref should be loaded successfully
    U_ref = anchor_data[5e-4]["U_ref"]
    assert U_ref.shape == (3, 3)  # 3 nodes × 3 dimensions
    assert U_ref.dtype == np.float64
    
    # Lk_ref should be None (no Lk file in temp dir)
    assert anchor_data[5e-4]["Lk_ref"] is None
    
    # Test error handling for non-existent directory
    with pytest.raises(FileNotFoundError, match="Anchor directory not found"):
        load_anchor_data_from_dirs(["/nonexistent/path"], [5e-4])


def test_mesh_dataset_with_anchor_data(tmp_path):
    """Test MeshDataset with anchor data."""
    from train_jax import MeshDataset, load_anchor_data_from_dirs
    
    # Create temporary directory with displacement data
    temp_dir = tmp_path / "anchor_case"
    temp_dir.mkdir()
    
    # Create displacement file with right number of nodes
    N, E = 8, 1  # 8 nodes, 1 element for testing
    disp_file = temp_dir / "displacement_test.txt"
    disp_lines = []
    for i in range(N):
        ux, uy, uz = 0.01 * i, 0.02 * i, 0.03 * i
        disp_lines.append(f"{i+1} {ux:.6f} {uy:.6f} {uz:.6f}")
    disp_file.write_text("\n".join(disp_lines))
    
    # Create minimal dataset components
    X_ref = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32)  # Valid hex8 nodes
    elems_by_type = {"hex8": np.random.randint(0, N, (E, 8))}
    surfaces = {"boundary": [('quad4', np.random.randint(0, N, 4)) for _ in range(4)]}
    params = {"E1": 10, "E2": 10, "E3": 10, "G12": 5, "G23": 5, "G31": 5, "v12": 0, "v23": 0, "v31": 0, "c_fung": 10}
    pressure_sequence = [0.1, 0.5, 1.0]
    
    # Load anchor data
    anchor_data = load_anchor_data_from_dirs([str(temp_dir)], [0.5])
    
    # Create dataset with anchor data
    dataset = MeshDataset(
        X_ref=X_ref,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        pressure_sequence=pressure_sequence,
        fixed_mask=None,
        anchor_data=anchor_data,
    )
    
    # Test batch creation
    batch_pressures = jnp.array([0.1, 0.5])  # 0.5 should have anchor data
    data = dataset.create_batch(batch_pressures)
    
    # Check that anchor data is included
    assert "U_ref" in data["batch_data"]
    assert "Lk_ref" in data["batch_data"]
    assert "has_anchor" in data["batch_data"]
    
    # Check shapes
    U_ref = data["batch_data"]["U_ref"]
    has_anchor = data["batch_data"]["has_anchor"]
    assert U_ref.shape == (N, 3)
    assert has_anchor.shape == (len(batch_pressures),)
    
    # Check anchor mask: only second sample (p=0.5) should have anchor
    expected_anchor = jnp.array([False, True])
    np.testing.assert_array_equal(has_anchor, expected_anchor)


if __name__ == "__main__":
    pytest.main([__file__])


# -----------------------------------------------------------------------------
# Regressions for param structure handling and skip-param resume
# -----------------------------------------------------------------------------


def _fake_total_loss(U_pred, Lk_pred, batch_data, static_data, weights, surface_name="PressureLoad1", barrier_range=(0.5, 2.0)):
    """Simple JAX loss used to bypass heavy physics during tests.

    Returns a scalar loss and a minimal metrics dict with JAX arrays.
    """
    loss_u = jnp.mean(U_pred**2)
    loss_lk = jnp.mean(Lk_pred**2)
    total = loss_u + loss_lk
    # Minimal metrics
    return total, {
        "loss_total": total,
        "u_rmse": jnp.sqrt(loss_u + 1e-12),
    }


def test_train_step_with_nested_params(monkeypatch):
    """Train step succeeds when state.params already includes top-level 'params'."""
    import train_jax as tj

    # Patch out heavy physics
    monkeypatch.setattr(tj, "compute_total_loss", _fake_total_loss)

    # Minimal dataset
    N, E, B = 8, 1, 2
    X_ref = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=np.float32,
    )
    elems_by_type = {"hex8": np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)}
    surfaces = {"PressureLoad1": [("quad4", np.array([0, 1, 2, 3]))]}
    params = {"E1": 10.0, "E2": 10.0, "E3": 10.0, "G12": 5.0, "G23": 5.0, "G31": 5.0, "v12": 0.0, "v23": 0.0, "v31": 0.0, "c_fung": 10.0}
    pressure_sequence = [0.1, 1.0]

    dataset = tj.MeshDataset(
        X_ref=X_ref,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        pressure_sequence=pressure_sequence,
        fixed_mask=np.zeros((N, 3), dtype=np.float32),
    )

    # Model and state with nested 'params'
    model = NNFE_MLP(hidden=64, depth=2, dropout_rate=0.0, use_ln=False, use_head_tanh=False)
    rng = jax.random.PRNGKey(0)
    dummy = dataset.create_model_inputs(jnp.array([pressure_sequence[0]], dtype=jnp.float32))
    init_vars = model.init(rng, **dummy)
    raw_params = init_vars["params"]

    optimizer = create_optimizer(TrainConfig(optimizer="adam", learning_rate=1e-3))
    state = TrainState.create(
        apply_fn=model.apply,
        params={"params": raw_params},  # nested
        tx=optimizer,
        epoch=0,
        best_loss=1e9,
        metrics_history={},
    )

    # Prepare one batch
    batch_pressures = jnp.array([0.1, 1.0], dtype=jnp.float32)
    data = dataset.create_batch(batch_pressures)
    model_inputs = dataset.create_model_inputs(batch_pressures)

    # Call train_step
    new_state, metrics, _ = train_step(
        state=state,
        batch_data=data["batch_data"],
        static_data=data["static_data"],
        model_inputs=model_inputs,
        loss_weights={"w_res": 1.0, "w_barrier": 0.0, "w_U": 0.0, "w_Lk": 0.0},
        barrier_range=(0.5, 2.0),
    )

    assert new_state.step == state.step + 1
    assert np.isfinite(metrics["loss_total"])  # converted to float


def test_eval_step_with_nested_params(monkeypatch):
    """Eval step succeeds when state.params already includes top-level 'params'."""
    import train_jax as tj

    monkeypatch.setattr(tj, "compute_total_loss", _fake_total_loss)

    # Minimal dataset
    N, E, B = 8, 1, 1
    X_ref = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=np.float32,
    )
    elems_by_type = {"hex8": np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)}
    surfaces = {"PressureLoad1": [("quad4", np.array([0, 1, 2, 3]))]}
    params = {"E1": 10.0, "E2": 10.0, "E3": 10.0, "G12": 5.0, "G23": 5.0, "G31": 5.0, "v12": 0.0, "v23": 0.0, "v31": 0.0, "c_fung": 10.0}
    pressure_sequence = [0.1]

    dataset = tj.MeshDataset(
        X_ref=X_ref,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        pressure_sequence=pressure_sequence,
        fixed_mask=np.zeros((N, 3), dtype=np.float32),
    )

    # Model and state with nested 'params'
    model = NNFE_MLP(hidden=64, depth=2, dropout_rate=0.0, use_ln=False, use_head_tanh=False)
    rng = jax.random.PRNGKey(1)
    dummy = dataset.create_model_inputs(jnp.array([pressure_sequence[0]], dtype=jnp.float32))
    init_vars = model.init(rng, **dummy)
    raw_params = init_vars["params"]

    optimizer = create_optimizer(TrainConfig(optimizer="adam", learning_rate=1e-3))
    state = TrainState.create(
        apply_fn=model.apply,
        params={"params": raw_params},  # nested
        tx=optimizer,
        epoch=0,
        best_loss=1e9,
        metrics_history={},
    )

    # Prepare batch
    batch_pressures = jnp.array([0.1], dtype=jnp.float32)
    data = dataset.create_batch(batch_pressures)
    model_inputs = dataset.create_model_inputs(batch_pressures)

    # Call eval_step
    metrics = eval_step(
        state=state,
        batch_data=data["batch_data"],
        static_data=data["static_data"],
        model_inputs=model_inputs,
        loss_weights={"w_res": 1.0, "w_barrier": 0.0, "w_U": 0.0, "w_Lk": 0.0},
        barrier_range=(0.5, 2.0),
    )

    assert np.isfinite(metrics["loss_total"])  # converted to float


def test_merge_missing_u_skip_params_allows_forward():
    """Simulate resume: merge missing u-skip params into an older tree and ensure forward works.

    This mirrors the logic used during resume in train_nnfe.py without invoking the CLI.
    """
    # Minimal dataset to derive shapes
    N, E = 8, 1
    X_ref = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=np.float32,
    )
    elems_by_type = {"hex8": np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)}
    surfaces = {"PressureLoad1": [("quad4", np.array([0, 1, 2, 3]))]}
    params = {"E1": 10.0, "E2": 10.0, "E3": 10.0, "G12": 5.0, "G23": 5.0, "G31": 5.0, "v12": 0.0, "v23": 0.0, "v31": 0.0, "c_fung": 10.0}
    pressure_sequence = [0.1]

    dataset = MeshDataset(
        X_ref=X_ref,
        elems_by_type=elems_by_type,
        surfaces=surfaces,
        params=params,
        pressure_sequence=pressure_sequence,
        fixed_mask=np.zeros((N, 3), dtype=np.float32),
    )

    # Two models: old (no skip) and new (with skip)
    model_old = NNFE_MLP(hidden=32, depth=2, dropout_rate=0.0, use_ln=False, use_head_tanh=False, use_u_skip=False)
    model_new = NNFE_MLP(hidden=32, depth=2, dropout_rate=0.0, use_ln=False, use_head_tanh=False, use_u_skip=True)

    rng_old = jax.random.PRNGKey(2)
    rng_new = jax.random.PRNGKey(3)
    dummy = dataset.create_model_inputs(jnp.array([pressure_sequence[0]], dtype=jnp.float32))

    vars_old = model_old.init(rng_old, **dummy)
    vars_new = model_new.init(rng_new, **dummy)

    params_old = {**vars_old["params"]}  # simulate loaded checkpoint without skip params
    params_new = vars_new["params"]

    # Merge missing skip params into old tree
    keys_needed = ["u_skip_dense", "u_skip_gate"]
    for k in keys_needed:
        if k in params_new and k not in params_old:
            params_old[k] = params_new[k]

    # Forward must succeed using the new model with merged params
    variables = {"params": params_old}
    x_nodes = dummy["x_nodes"]
    x_elems = dummy["x_elems"]
    U_pred, Lk_pred = model_new.apply(variables, x_nodes, x_elems)

    assert U_pred.shape[-1] == 3
    assert Lk_pred.ndim == 2
