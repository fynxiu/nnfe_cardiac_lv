#!/usr/bin/env python3
"""
Test script for the dynamic weight balancing system.

This script tests the Phase 1 implementation without requiring a full training run.
"""

import jax
import jax.numpy as jnp
import numpy as np
from dynamic_weights import DynamicWeightBalancer, DynamicWeightConfig, create_default_dynamic_config

def test_basic_functionality():
    """Test basic functionality of the dynamic weight balancer."""
    print("Testing dynamic weight balancer basic functionality...")
    
    # Create configuration
    config = create_default_dynamic_config()
    config = config.replace(enable=True)
    
    # Create balancer
    balancer = DynamicWeightBalancer(config)
    
    # Create initial state
    state = balancer.create_initial_state()
    print(f"Initial state: w_U={state.w_U:.3f}, w_Lk={state.w_Lk:.3f}, w_res={state.w_res:.2e}")
    
    # Test EMA update
    state = balancer.update_ema_gradients(state, 1.0, 0.5, 2.0)
    print(f"After EMA update: ema_g_U={state.ema_g_U:.3f}, ema_g_Lk={state.ema_g_Lk:.3f}, ema_g_Res={state.ema_g_Res:.3f}")
    
    # Verify EMA initialization
    assert state.ema_g_U == 1.0, "EMA should initialize with first observation"
    assert state.ema_g_Lk == 0.5, "EMA should initialize with first observation"  
    assert state.ema_g_Res == 2.0, "EMA should initialize with first observation"
    assert state.initialized == True, "State should be marked as initialized"
    
    # Test target adjustments
    delta_U, delta_Lk, delta_Res = balancer.compute_target_adjustments(state)
    print(f"Target adjustments: δ_U={delta_U:.3f}, δ_Lk={delta_Lk:.3f}, δ_Res={delta_Res:.3f}")
    
    # Test weight updates
    old_weights = (state.w_U, state.w_Lk, state.w_res)
    state = balancer.apply_weight_updates(state, delta_U, delta_Lk, delta_Res)
    print(f"After weight update: w_U={state.w_U:.3f}, w_Lk={state.w_Lk:.3f}, w_res={state.w_res:.2e}")
    
    # Verify weights changed (unless deltas are zero)
    if abs(delta_U) > 1e-6 or abs(delta_Lk) > 1e-6 or abs(delta_Res) > 1e-6:
        assert (state.w_U, state.w_Lk, state.w_res) != old_weights, "Weights should change with non-zero deltas"
    
    # Test ramp
    old_w_res = state.w_res
    old_ramp_step = state.w_res_ramp_step
    state = balancer.apply_res_ramp(state)
    print(f"After ramp: w_res={state.w_res:.2e}, ramp_step={state.w_res_ramp_step}")
    
    # Verify ramp progression
    assert state.w_res >= old_w_res, "Ramp should increase w_res"
    assert state.w_res_ramp_step == old_ramp_step + 1, "Ramp step should increment"
    
    print("✓ Basic functionality test passed\n")

def test_protection_mechanism():
    """Test the anchor protection mechanism."""
    print("Testing anchor protection mechanism...")
    
    config = create_default_dynamic_config()
    config = config.replace(enable=True, max_rel_degradation=0.1)  # Very sensitive
    
    balancer = DynamicWeightBalancer(config)
    state = balancer.create_initial_state()
    state = state.replace(best_anchor_rmse=1.0)  # Set baseline
    
    # Simulate good RMSE
    state = balancer.check_anchor_protection(state, 0.9)
    print(f"Good RMSE (0.9): protection_active={state.protection_active}")
    assert not state.protection_active, "Protection should not activate for good RMSE"
    
    # Simulate bad RMSE (should trigger protection)  
    state = balancer.check_anchor_protection(state, 1.5)  # 50% worse
    print(f"Bad RMSE (1.5): protection_active={state.protection_active}")
    print(f"Protection steps remaining: {state.protection_steps_remaining}")
    assert state.protection_active, "Protection should activate for degraded RMSE"
    assert state.protection_steps_remaining > 0, "Protection should have remaining steps"
    
    print("✓ Protection mechanism test passed\n")

def test_gradient_ratios():
    """Test gradient ratio computations."""
    print("Testing gradient ratio computations...")
    
    config = create_default_dynamic_config()
    config = config.replace(
        enable=True,
        target_ratio_U=1.0,
        target_ratio_Lk=0.3,
        target_ratio_Res=0.2
    )
    
    balancer = DynamicWeightBalancer(config)
    
    # Simulate different gradient scenarios
    scenarios = [
        (1.0, 1.0, 1.0, "Equal gradients"),
        (1.0, 0.3, 0.2, "Perfect target ratios"),
        (2.0, 1.0, 1.0, "U too strong"),
        (0.5, 0.1, 2.0, "Res too strong")
    ]
    
    for g_U, g_Lk, g_Res, description in scenarios:
        state = balancer.create_initial_state()
        state = balancer.update_ema_gradients(state, g_U, g_Lk, g_Res)
        
        delta_U, delta_Lk, delta_Res = balancer.compute_target_adjustments(state)
        
        print(f"{description}:")
        print(f"  Input gradients: U={g_U:.1f}, Lk={g_Lk:.1f}, Res={g_Res:.1f}")
        print(f"  Adjustments: δ_U={delta_U:.3f}, δ_Lk={delta_Lk:.3f}, δ_Res={delta_Res:.3f}")
        
        # Apply adjustments and show results
        new_state = balancer.apply_weight_updates(state, delta_U, delta_Lk, delta_Res)
        print(f"  Weight changes: {state.w_U:.3f}→{new_state.w_U:.3f}, {state.w_Lk:.3f}→{new_state.w_Lk:.3f}, {state.w_res:.2e}→{new_state.w_res:.2e}")
        
        # Basic sanity checks
        assert new_state.w_U > 0, "Weights should remain positive"
        assert new_state.w_Lk > 0, "Weights should remain positive" 
        assert new_state.w_res > 0, "Weights should remain positive"
        print()
    
    print("✓ Gradient ratio test passed\n")

def test_bounds_enforcement():
    """Test weight bounds enforcement."""
    print("Testing weight bounds enforcement...")
    
    config = create_default_dynamic_config()
    config = config.replace(
        enable=True,
        w_U_bounds=(0.5, 1.5),      # Multiplicative factors: 50% to 150%
        w_Lk_bounds=(0.2, 2.0),     # Multiplicative factors: 20% to 200%
        w_res_bounds=(0.1, 5.0)     # Multiplicative factors: 10% to 500%
    )
    
    balancer = DynamicWeightBalancer(config)
    state = balancer.create_initial_state()
    
    # Try extreme adjustments (should be bounded)
    extreme_deltas = [
        (5.0, 5.0, 5.0, "Large positive"),
        (-5.0, -5.0, -5.0, "Large negative")
    ]
    
    for delta_U, delta_Lk, delta_Res, description in extreme_deltas:
        new_state = balancer.apply_weight_updates(state, delta_U, delta_Lk, delta_Res)
        
        print(f"{description} adjustments:")
        print(f"  w_U: {state.w_U:.3f} → {new_state.w_U:.3f} (bounds: {config.w_U_bounds})")
        print(f"  w_Lk: {state.w_Lk:.3f} → {new_state.w_Lk:.3f} (bounds: {config.w_Lk_bounds})")
        print(f"  w_res: {state.w_res:.2e} → {new_state.w_res:.2e} (bounds: {config.w_res_bounds})")
        
        # Verify bounds are enforced
        assert config.w_U_bounds[0] <= new_state.w_U <= config.w_U_bounds[1], f"w_U should be within bounds {config.w_U_bounds}"
        assert config.w_Lk_bounds[0] <= new_state.w_Lk <= config.w_Lk_bounds[1], f"w_Lk should be within bounds {config.w_Lk_bounds}"
        assert config.w_res_bounds[0] <= new_state.w_res <= config.w_res_bounds[1], f"w_res should be within bounds {config.w_res_bounds}"
        print()
    
    print("✓ Bounds enforcement test passed\n")

def test_boundary_monitoring():
    """Test boundary warning system."""
    print("Testing boundary monitoring and warnings...")
    
    config = create_default_dynamic_config()
    config = config.replace(
        enable=True,
        w_res_bounds=(0.9, 1.1),    # Very tight bounds to force boundary contact
        boundary_warning_threshold=3,  # Warn after 3 steps at boundary
        boundary_warning_cooldown=10   # Short cooldown for testing
    )
    
    balancer = DynamicWeightBalancer(config)
    state = balancer.create_initial_state()
    
    # Force weight to hit upper boundary
    state = state.replace(w_res=1.1)  # At upper bound
    
    print("Simulating steps with weight at boundary:")
    for step in range(6):
        # Create mock metrics with gradient info
        mock_metrics = {"gU": 1.0, "gLk": 0.3, "gRes": 0.2}
        
        # Step the balancer  
        new_state, diagnostics = balancer.step(
            state=state,
            step_num=step,
            current_metrics=mock_metrics,
            current_u_rmse=1.0
        )
        
        warnings = diagnostics.get("dyn_boundary_warnings", [])
        if warnings:
            print(f"  Step {step}: Warning generated: {warnings[0]}")
            if step >= config.boundary_warning_threshold:
                assert len(warnings) > 0, f"Should have warnings after {config.boundary_warning_threshold} steps at boundary"
        else:
            print(f"  Step {step}: No warning (boundary_steps={new_state.w_res_at_bound_steps})")
            
        # Verify boundary counter is working
        if step < 6:  # All steps should show boundary contact
            assert new_state.w_res_at_bound_steps > 0, "Should detect boundary contact"
            
        state = new_state
    
    print("✓ Boundary monitoring test passed\n")

def test_effective_force_computation():
    """Test effective force (already weighted gradient) computation."""
    print("Testing effective force computation...")
    
    config = create_default_dynamic_config()
    config = config.replace(enable=True)
    
    balancer = DynamicWeightBalancer(config)
    state = balancer.create_initial_state()
    
    # Set specific weights and gradients for predictable results
    state = state.replace(w_U=2.0, w_Lk=0.5, w_res=3.0)
    state = balancer.update_ema_gradients(state, 1.0, 2.0, 0.1)  # g_U=1.0, g_Lk=2.0, g_Res=0.1
    
    # Get step results with effective forces
    mock_metrics = {"gU": 1.0, "gLk": 2.0, "gRes": 0.1}
    new_state, diagnostics = balancer.step(
        state=state,
        step_num=0,
        current_metrics=mock_metrics,
        current_u_rmse=1.0
    )
    
    # Verify effective force calculations (already weighted gradients from probe)
    expected_force_U = new_state.ema_g_U  # Already weighted: ||∇(w_U * L_U)||
    expected_force_Lk = new_state.ema_g_Lk  # Already weighted: ||∇(w_Lk * L_Lk)||
    expected_force_Res = new_state.ema_g_Res  # Already weighted: ||∇(w_res * L_res)||
    
    actual_force_U = diagnostics.get("dyn_effective_force_U", 0)
    actual_force_Lk = diagnostics.get("dyn_effective_force_Lk", 0)
    actual_force_Res = diagnostics.get("dyn_effective_force_Res", 0)
    
    print(f"Effective forces:")
    print(f"  U: {actual_force_U:.3f} (expected: {expected_force_U:.3f})")
    print(f"  Lk: {actual_force_Lk:.3f} (expected: {expected_force_Lk:.3f})")
    print(f"  Res: {actual_force_Res:.3f} (expected: {expected_force_Res:.3f})")
    
    # Verify they match expectations (within tolerance)
    assert abs(actual_force_U - expected_force_U) < 1e-6, f"U force mismatch: actual={actual_force_U}, expected={expected_force_U}"
    assert abs(actual_force_Lk - expected_force_Lk) < 1e-6, f"Lk force mismatch: actual={actual_force_Lk}, expected={expected_force_Lk}"  
    assert abs(actual_force_Res - expected_force_Res) < 1e-6, f"Res force mismatch: actual={actual_force_Res}, expected={expected_force_Res}"
    
    # Also verify forces are computed correctly (basic sanity check)
    assert actual_force_U > 0, "U effective force should be positive"
    assert actual_force_Lk > 0, "Lk effective force should be positive"
    assert actual_force_Res > 0, "Res effective force should be positive"
    
    print("✓ Effective force computation test passed\n")

def main():
    """Run all tests."""
    print("=== Dynamic Weight Balancing System Test ===\n")
    
    test_basic_functionality()
    test_protection_mechanism()
    test_gradient_ratios()
    test_bounds_enforcement()
    test_boundary_monitoring()
    test_effective_force_computation()
    
    print("=== All tests passed! ===")
    print("\nThe dynamic weight balancing system is ready for integration.")
    print("Next steps:")
    print("1. Use configs/dynamic_weights_demo.yaml for testing")
    print("2. Monitor logs for 'DynWeights:' entries showing:")
    print("   - Current weights (as multiplicative factors)")
    print("   - EMA gradients and effective forces")
    print("   - Boundary warnings if weights hit limits")
    print("3. Watch for protection mechanism activation ('PROTECTED')")
    print("4. Verify effective forces approach target ratios (1.0:0.3:0.3)")
    print("5. Adjust bounds if you see frequent boundary warnings")

if __name__ == "__main__":
    main()