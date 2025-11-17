"""
Tests for JAX loss functions.

Test coverage:
- Boundary condition application
- Anchor losses (U and L_k)
- Element dilatation barrier loss
- Residual computation bridge
- Batch processing
- Loss composition
- Utility functions
"""
import pytest
import os

# Force JAX to use CPU backend
os.environ['JAX_PLATFORMS'] = 'cpu'

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

# Skip all tests if JAX not available
jax = pytest.importorskip("jax")

# Import functions to test
from losses_jax import (
    apply_dirichlet,
    anchor_u_loss, 
    anchor_lk_loss,
    ej_barrier_loss,
    compute_ej_metrics,
    create_anchor_mask,
    compute_total_loss,
    ResidualMetrics,
    ResidualMetricsBatched
)


class TestBoundaryConditions:
    """Test boundary condition application functions"""
    
    def test_apply_dirichlet_single(self):
        """Test Dirichlet BC application on single displacement field"""
        N = 10
        U_pred = jnp.ones((N, 3))  # All ones
        bc_mask = jnp.zeros((N, 3))
        bc_mask = bc_mask.at[0, :].set(1.0)  # Fix first node
        bc_mask = bc_mask.at[1, 0].set(1.0)  # Fix x-component of second node
        U_bc = jnp.zeros((N, 3))  # Zero displacement BC
        
        U_proj = apply_dirichlet(U_pred, bc_mask, U_bc)
        
        # Check that BCs are enforced
        assert jnp.allclose(U_proj[0, :], 0.0), "First node should be zero"
        assert jnp.allclose(U_proj[1, 0], 0.0), "Second node x should be zero"
        assert jnp.allclose(U_proj[1, 1:], 1.0), "Second node y,z should be free"
        assert jnp.allclose(U_proj[2:, :], 1.0), "Other nodes should be free"
    
    def test_apply_dirichlet_batch(self):
        """Test Dirichlet BC application on batch of displacement fields"""
        B, N = 3, 8
        U_pred = jnp.ones((B, N, 3)) * jnp.arange(B)[:, None, None]  # Different values per batch
        bc_mask = jnp.zeros((N, 3))
        bc_mask = bc_mask.at[0, :].set(1.0)  # Fix first node
        U_bc = jnp.ones((N, 3)) * 5.0  # BC value = 5.0
        
        U_proj = apply_dirichlet(U_pred, bc_mask, U_bc)
        
        # Check that BCs are enforced for all batch items
        assert jnp.allclose(U_proj[:, 0, :], 5.0), "First node should be 5.0 for all batches"
        
        # Check that free DOFs retain original values
        for b in range(B):
            assert jnp.allclose(U_proj[b, 1:, :], b), f"Free DOFs should be {b} for batch {b}"
    
    def test_apply_dirichlet_gradients(self):
        """Test that gradients are properly handled through BC application"""
        def loss_fn(U_pred):
            bc_mask = jnp.zeros((3, 3))
            bc_mask = bc_mask.at[0, :].set(1.0)
            U_bc = jnp.zeros((3, 3))
            U_proj = apply_dirichlet(U_pred, bc_mask, U_bc)
            return jnp.sum(U_proj**2)
        
        U_pred = jnp.ones((3, 3))
        
        # Compute gradients
        loss_val, grads = jax.value_and_grad(loss_fn)(U_pred)
        
        # Gradients should be zero for constrained DOFs
        assert jnp.allclose(grads[0, :], 0.0), "Gradients should be zero for fixed node"
        assert not jnp.allclose(grads[1:, :], 0.0), "Gradients should be non-zero for free nodes"


class TestAnchorLosses:
    """Test anchor loss functions"""
    
    def test_anchor_u_loss_basic(self):
        """Test basic displacement anchor loss"""
        B, N = 2, 5
        U_pred = jnp.ones((B, N, 3))
        U_ref = jnp.zeros((N, 3))  # Target is zero
        bc_mask = jnp.zeros((N, 3))  # All DOFs free
        has_anchor = jnp.ones(B)  # All samples have anchors
        
        loss = anchor_u_loss(U_pred, U_ref, bc_mask, has_anchor)
        
        # Should be mean squared error: (1-0)^2 = 1
        expected = 1.0
        assert jnp.isclose(loss, expected), f"Expected {expected}, got {loss}"
    
    def test_anchor_u_loss_with_bc(self):
        """Test displacement anchor loss with boundary conditions"""
        B, N = 2, 4
        U_pred = jnp.ones((B, N, 3))
        U_ref = jnp.zeros((N, 3))
        bc_mask = jnp.zeros((N, 3))
        bc_mask = bc_mask.at[0, :].set(1.0)  # Fix first node
        has_anchor = jnp.ones(B)
        
        loss = anchor_u_loss(U_pred, U_ref, bc_mask, has_anchor)
        
        # Loss should only consider free DOFs (3 nodes * 3 DOFs = 9 free DOFs)
        # Each has error (1-0)^2 = 1, so total error = 9, mean = 1
        assert jnp.isclose(loss, 1.0, rtol=1e-5)
    
    def test_anchor_u_loss_partial_anchors(self):
        """Test displacement anchor loss with partial anchor availability"""
        B, N = 3, 4
        U_pred = jnp.ones((B, N, 3))
        U_ref = jnp.zeros((N, 3))
        bc_mask = jnp.zeros((N, 3))
        has_anchor = jnp.array([1.0, 0.0, 1.0])  # Only batches 0 and 2 have anchors
        
        loss = anchor_u_loss(U_pred, U_ref, bc_mask, has_anchor)
        
        # Should only consider batches with anchors
        # 2 valid batches * 4 nodes * 3 DOFs = 24 terms, each = 1
        # Normalized by (2 valid samples * 12 free DOFs) = 1.0
        assert jnp.isclose(loss, 1.0, rtol=1e-5)
    
    def test_anchor_lk_loss_basic(self):
        """Test basic Lagrange multiplier anchor loss"""
        B, E = 2, 6
        Lk_pred = jnp.ones((B, E))
        Lk_ref = jnp.zeros(E)  # Single reference
        has_anchor = jnp.ones(B)
        
        loss = anchor_lk_loss(Lk_pred, Lk_ref, has_anchor)
        
        # MSE: (1-0)^2 = 1
        assert jnp.isclose(loss, 1.0)
    
    def test_anchor_lk_loss_with_weights(self):
        """Test Lagrange multiplier anchor loss with element weights"""
        B, E = 1, 4
        Lk_pred = jnp.ones((B, E))
        Lk_ref = jnp.zeros(E)
        has_anchor = jnp.ones(B)
        elem_weights = jnp.array([1.0, 2.0, 3.0, 4.0])  # Different weights
        
        loss = anchor_lk_loss(Lk_pred, Lk_ref, has_anchor, elem_weights)
        
        # Weighted MSE: (1*1 + 2*1 + 3*1 + 4*1) / (1 * (1+2+3+4)) = 10/10 = 1.0
        assert jnp.isclose(loss, 1.0)
    
    def test_anchor_lk_loss_no_anchors(self):
        """Test Lagrange multiplier anchor loss with no anchor data"""
        B, E = 2, 4
        Lk_pred = jnp.ones((B, E))
        Lk_ref = jnp.zeros(E)
        has_anchor = jnp.zeros(B)  # No anchors
        
        loss = anchor_lk_loss(Lk_pred, Lk_ref, has_anchor)
        
        # Should be zero when no anchors available
        assert jnp.isclose(loss, 0.0)


class TestBarrierLoss:
    """Test element dilatation barrier loss"""
    
    def test_ej_barrier_loss_within_bounds(self):
        """Test barrier loss when all eJ values are within bounds"""
        eJ = jnp.array([0.8, 1.0, 1.2, 1.5])  # All within [0.5, 2.0]
        loss = ej_barrier_loss(eJ, jmin=0.5, jmax=2.0)
        
        # Should be very small (but not exactly zero due to softplus)
        assert loss < 1e-3, f"Loss should be small, got {loss}"
    
    def test_ej_barrier_loss_violations(self):
        """Test barrier loss with clear violations"""
        eJ = jnp.array([0.1, 3.0])  # Below jmin=0.5 and above jmax=2.0
        loss = ej_barrier_loss(eJ, jmin=0.5, jmax=2.0, softness=10.0)
        
        # Should be positive and significant
        assert loss > 0.1, f"Loss should be significant for violations, got {loss}"
    
    def test_ej_barrier_loss_softness(self):
        """Test that higher softness creates sharper transitions"""
        # For small violations, higher softness gives lower penalty (sharper transition)
        eJ_small = jnp.array([0.48, 2.02])  # Small violations (0.02 from boundaries)
        loss_soft_small = ej_barrier_loss(eJ_small, jmin=0.5, jmax=2.0, softness=10.0)
        loss_sharp_small = ej_barrier_loss(eJ_small, jmin=0.5, jmax=2.0, softness=100.0)
        
        # For small violations, higher softness gives lower penalty
        assert loss_sharp_small < loss_soft_small, "Higher softness gives lower loss for small violations"
        
        # For large violations, higher softness converges to linear penalty
        eJ_large = jnp.array([0.2, 2.5])  # Large violations (0.3 from boundaries)  
        loss_soft_large = ej_barrier_loss(eJ_large, jmin=0.5, jmax=2.0, softness=10.0)
        loss_sharp_large = ej_barrier_loss(eJ_large, jmin=0.5, jmax=2.0, softness=100.0)
        
        # For large violations, losses should be similar (both approach linear penalty)
        assert abs(loss_soft_large - loss_sharp_large) < 0.1, "Large violations converge to similar penalties"
    
    def test_ej_barrier_loss_batch(self):
        """Test barrier loss with batched input"""
        B, E = 3, 4
        eJ = jnp.ones((B, E))
        eJ = eJ.at[0, 0].set(0.3)  # One violation
        eJ = eJ.at[1, :].set(2.5)  # Many violations
        
        loss = ej_barrier_loss(eJ)
        
        # Should be positive due to violations
        assert loss > 0, f"Should have positive loss, got {loss}"


class TestEJMetrics:
    """Test eJ statistics computation"""
    
    def test_compute_ej_metrics_basic(self):
        """Test basic eJ metrics computation"""
        B, E = 2, 10
        eJ = jnp.linspace(0.5, 2.0, B * E).reshape(B, E)
        
        metrics = compute_ej_metrics(eJ, jmin=0.6, jmax=1.8)
        
        # Check that all expected keys are present
        expected_keys = [
            "eJ_min", "eJ_max", "eJ_mean", "eJ_std",
            "eJ_q01", "eJ_q05", "eJ_q25", "eJ_q50", "eJ_q75", "eJ_q95", "eJ_q99",
            "eJ_violation_rate", "eJ_below_min", "eJ_above_max"
        ]
        
        for key in expected_keys:
            assert key in metrics, f"Missing key: {key}"
        
        # Check basic statistics
        assert jnp.isclose(metrics["eJ_min"], 0.5, rtol=1e-3)
        assert jnp.isclose(metrics["eJ_max"], 2.0, rtol=1e-3)
        assert jnp.isclose(metrics["eJ_mean"], 1.25, rtol=1e-2)
    
    def test_compute_ej_metrics_violations(self):
        """Test eJ metrics with known violations"""
        eJ = jnp.array([[0.4, 1.0, 2.2]])  # 2 out of 3 violate [0.5, 2.0]
        
        metrics = compute_ej_metrics(eJ, jmin=0.5, jmax=2.0)
        
        assert jnp.isclose(metrics["eJ_violation_rate"], 2.0/3.0, rtol=1e-3)
        assert jnp.isclose(metrics["eJ_below_min"], 1.0/3.0, rtol=1e-3)
        assert jnp.isclose(metrics["eJ_above_max"], 1.0/3.0, rtol=1e-3)


class TestUtilityFunctions:
    """Test utility functions"""
    
    def test_create_anchor_mask_exact_match(self):
        """Test anchor mask creation with exact pressure matches"""
        p_batch = jnp.array([1.0, 2.0, 3.0, 4.0])
        p_anchor = [1.0, 3.0]
        
        mask = create_anchor_mask(p_batch, p_anchor)
        expected = jnp.array([1.0, 0.0, 1.0, 0.0])
        
        assert jnp.allclose(mask, expected), f"Expected {expected}, got {mask}"
    
    def test_create_anchor_mask_tolerance(self):
        """Test anchor mask creation with tolerance"""
        p_batch = jnp.array([1.001, 2.0, 2.999])
        p_anchor = [1.0, 3.0]
        
        mask = create_anchor_mask(p_batch, p_anchor, tolerance=1e-2)
        expected = jnp.array([1.0, 0.0, 1.0])
        
        assert jnp.allclose(mask, expected), f"Expected {expected}, got {mask}"
    
    def test_create_anchor_mask_no_matches(self):
        """Test anchor mask when no pressures match"""
        p_batch = jnp.array([1.5, 2.5, 3.5])
        p_anchor = [1.0, 3.0]
        
        mask = create_anchor_mask(p_batch, p_anchor, tolerance=1e-3)
        expected = jnp.zeros(3)
        
        assert jnp.allclose(mask, expected), f"Expected {expected}, got {mask}"


class TestResidualStructures:
    """Test residual metric data structures"""
    
    def test_residual_metrics_creation(self):
        """Test ResidualMetrics named tuple creation"""
        E = 5
        eJ = jnp.ones(E)
        
        metrics = ResidualMetrics(
            eJ=eJ,
            R_norm=1.5,
            f_int_norm=2.0,
            f_ext_norm=0.5,
            area_ref=100.0
        )
        
        assert metrics.eJ.shape == (E,)
        assert metrics.R_norm == 1.5
        assert metrics.f_int_norm == 2.0
        assert metrics.f_ext_norm == 0.5
        assert metrics.area_ref == 100.0
    
    def test_residual_metrics_batched(self):
        """Test ResidualMetricsBatched structure"""
        B, E = 3, 5
        eJ = jnp.ones((B, E))
        
        metrics = ResidualMetricsBatched(
            eJ=eJ,
            R_norm=jnp.array([1.0, 1.5, 2.0]),
            f_int_norm=jnp.array([0.8, 1.2, 1.6]),
            f_ext_norm=jnp.array([0.2, 0.3, 0.4]),
            area_ref=jnp.array([100.0, 100.0, 100.0])
        )
        
        assert metrics.eJ.shape == (B, E)
        assert metrics.R_norm.shape == (B,)
        assert len(metrics.f_int_norm) == B


class TestLossComposition:
    """Test total loss composition"""
    
    def test_compute_total_loss_structure(self):
        """Test that total loss computation returns proper structure"""
        # Mock data
        B, N, E = 2, 8, 5
        U_pred = jnp.ones((B, N, 3))
        Lk_pred = jnp.ones((B, E))
        
        batch_data = {
            "bc_mask": jnp.zeros((N, 3)),
            "U_bc": jnp.zeros((N, 3)),
            "p_phys": jnp.array([1000.0, 2000.0]),
            "has_anchor": jnp.zeros(B),
        }
        
        static_data = {
            "X_ref": jnp.ones((N, 3)),
            "fixed_mask": jnp.zeros((N, 3)),
            "elems_by_type": {"hex8": jnp.ones((E, 8), dtype=int)},
            "surfaces": {"PressureLoad1": {"faces": jnp.ones((2, 4), dtype=int), "type": "quad4", "type_id": 2}},
            "params": {"E": 1000.0, "nu": 0.3}
        }
        
        weights = {"w_res": 1.0, "w_barrier": 1e-3, "w_U": 0.1, "w_Lk": 0.1}
        
        total_loss, metrics = compute_total_loss(
            U_pred, Lk_pred, batch_data, static_data, weights
        )
        
        # Check return types
        assert isinstance(total_loss, (float, jnp.ndarray))
        assert isinstance(metrics, dict)
        
        # Check metrics structure
        expected_keys = ["loss_total", "L_res", "L_barrier", "L_U", "L_Lk", "R_norm_mean", "eJ_stats"]
        for key in expected_keys:
            assert key in metrics, f"Missing metric: {key}"
        
        # Check that individual losses are finite
        for key in ["L_res", "L_barrier", "L_U", "L_Lk"]:
            assert jnp.isfinite(metrics[key]), f"{key} should be finite"


class TestGradientCompatibility:
    """Test that all functions work with JAX autodiff"""
    
    def test_anchor_u_loss_gradients(self):
        """Test gradients through anchor U loss"""
        def loss_fn(U_pred):
            U_ref = jnp.zeros((5, 3))
            bc_mask = jnp.zeros((5, 3))
            has_anchor = jnp.ones(2)
            return anchor_u_loss(U_pred, U_ref, bc_mask, has_anchor)
        
        U_pred = jnp.ones((2, 5, 3))
        
        loss_val, grads = jax.value_and_grad(loss_fn)(U_pred)
        
        assert jnp.isfinite(loss_val)
        assert jnp.isfinite(grads).all()
        assert grads.shape == U_pred.shape
    
    def test_ej_barrier_loss_gradients(self):
        """Test gradients through barrier loss"""
        def loss_fn(eJ):
            return ej_barrier_loss(eJ, jmin=0.5, jmax=2.0)
        
        eJ = jnp.array([0.3, 1.0, 2.5])  # Include violations
        
        loss_val, grads = jax.value_and_grad(loss_fn)(eJ)
        
        assert jnp.isfinite(loss_val)
        assert jnp.isfinite(grads).all()
        assert grads.shape == eJ.shape
        
        # Gradients should be larger for violations
        assert abs(grads[0]) > abs(grads[1])  # 0.3 vs 1.0
        assert abs(grads[2]) > abs(grads[1])  # 2.5 vs 1.0
    
    def test_apply_dirichlet_gradients(self):
        """Test gradients through Dirichlet application"""
        def loss_fn(U_pred):
            bc_mask = jnp.zeros((3, 3))
            bc_mask = bc_mask.at[0, :].set(1.0)
            U_bc = jnp.zeros((3, 3))
            U_proj = apply_dirichlet(U_pred, bc_mask, U_bc)
            return jnp.sum(U_proj**2)
        
        U_pred = jnp.ones((2, 3, 3))
        
        loss_val, grads = jax.value_and_grad(loss_fn)(U_pred)
        
        assert jnp.isfinite(loss_val)
        assert jnp.isfinite(grads).all()
        
        # Check that gradients are zero for constrained DOFs
        assert jnp.allclose(grads[:, 0, :], 0.0), "Constrained DOFs should have zero gradients"


class TestJITCompilation:
    """Test that functions compile with JIT"""
    
    def test_jit_apply_dirichlet(self):
        """Test JIT compilation of apply_dirichlet"""
        @jax.jit
        def jit_apply_dirichlet(U_pred, bc_mask, U_bc):
            return apply_dirichlet(U_pred, bc_mask, U_bc)
        
        U_pred = jnp.ones((2, 5, 3))
        bc_mask = jnp.zeros((5, 3))
        U_bc = jnp.zeros((5, 3))
        
        # Should not raise any compilation errors
        result = jit_apply_dirichlet(U_pred, bc_mask, U_bc)
        assert result.shape == U_pred.shape
    
    def test_jit_anchor_losses(self):
        """Test JIT compilation of anchor losses"""
        @jax.jit
        def jit_anchor_losses(U_pred, Lk_pred):
            U_ref = jnp.zeros((5, 3))
            bc_mask = jnp.zeros((5, 3))
            has_anchor = jnp.ones(2)
            
            L_u = anchor_u_loss(U_pred, U_ref, bc_mask, has_anchor)
            
            Lk_ref = jnp.zeros(4)
            L_lk = anchor_lk_loss(Lk_pred, Lk_ref, has_anchor)
            
            return L_u, L_lk
        
        U_pred = jnp.ones((2, 5, 3))
        Lk_pred = jnp.ones((2, 4))
        
        # Should compile and run
        L_u, L_lk = jit_anchor_losses(U_pred, Lk_pred)
        assert jnp.isfinite(L_u)
        assert jnp.isfinite(L_lk)
    
    def test_jit_barrier_loss(self):
        """Test JIT compilation of barrier loss"""
        jit_barrier = jax.jit(ej_barrier_loss)
        
        eJ = jnp.array([[0.8, 1.2, 1.5]])
        loss = jit_barrier(eJ)
        
        assert jnp.isfinite(loss)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])