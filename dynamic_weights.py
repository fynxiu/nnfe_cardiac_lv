#!/usr/bin/env python3
"""
Dynamic gradient-based weight balancing for NNFE training.

This module implements Phase 1 of the dynamic weight balancing system that:
1. Monitors "effective gradients" (weighted gradient norms) for U, Lk, and Res loss components
2. Uses EMA smoothing to reduce noise
3. Adjusts weights in log-domain to maintain target gradient ratios
4. Includes protection mechanisms to prevent anchor degradation
5. Provides slow ramp-up for physics weights (w_res)

Based on the advisor's recommendations for stable gradient balance.
"""

from __future__ import annotations
from typing import Dict, Tuple, Optional, Any
import jax
import jax.numpy as jnp
import flax
import optax
from flax.traverse_util import flatten_dict
import numpy as np


@flax.struct.dataclass
class DynamicWeightConfig:
    """Configuration for dynamic gradient-based weight balancing."""
    
    # Enable/disable dynamic balancing
    enable: bool = False
    
    # Target gradient ratio (U : Lk : Res)
    target_ratio_U: float = 1.0
    target_ratio_Lk: float = 0.3
    target_ratio_Res: float = 0.3
    
    # EMA smoothing factor for gradient norms
    ema_beta: float = 0.95
    
    # Update frequency (steps)
    update_every: int = 10
    
    # Log-domain update rate
    eta_w: float = 0.1
    
    # Maximum single-step correction (log domain)
    max_correction: float = 0.4
    
    # Weight bounds as multiplicative factors (keep consistent with docs/defaults)
    w_U_bounds: Tuple[float, float] = (0.5, 2.0)
    w_Lk_bounds: Tuple[float, float] = (0.3, 3.0)
    w_res_bounds: Tuple[float, float] = (0.1, 10.0)
    
    # Slow ramp for w_res
    w_res_ramp_factor: float = 1.05
    w_res_ramp_steps: int = 500
    
    # Protection mechanism
    max_rel_degradation: float = 0.3  # Max relative RMSE degradation (30% worse than best)
    protection_freeze_steps: int = 100
    protection_check_window: int = 50
    # Grace period to accumulate baseline before enabling protection (in steps)
    protection_grace_steps: int = 200
    # Baseline computation mode after grace: 'best' | 'window_min' | 'percentile'
    protection_baseline_mode: str = "best"
    # Percentile for 'percentile' mode (e.g., 20 for P20 within window)
    protection_baseline_percentile: int = 20
    # Require multiple consecutive breaches to activate protection (hysteresis)
    protection_activation_patience: int = 2
    
    # Boundary monitoring and warnings
    boundary_warning_threshold: int = 50  # Warn if at boundary for N consecutive updates  
    boundary_warning_cooldown: int = 200  # Min steps between boundary warnings
    
    # Use effective gradients (EMA × dynamic factor) for ratio adjustments
    adjust_on_effective_grads: bool = True


@flax.struct.dataclass
class DynamicWeightState:
    """State for dynamic weight balancing system."""
    
    # EMA smoothed gradient norms
    ema_g_U: float = 0.0
    ema_g_Lk: float = 0.0  
    ema_g_Res: float = 0.0
    
    # Current dynamic weights (multiplicative factors applied to curriculum weights)
    w_U: float = 1.0      # 1.0 = no adjustment to curriculum weight
    w_Lk: float = 1.0     # 1.0 = no adjustment to curriculum weight
    w_res: float = 1.0    # 1.0 = no adjustment to curriculum weight
    
    # Ramp state for w_res
    w_res_ramp_step: int = 0
    
    # Protection state
    protection_active: bool = False
    protection_steps_remaining: int = 0
    anchor_rmse_history: jnp.ndarray = None  # Last N RMSE values
    best_anchor_rmse: float = float('inf')
    
    # Initialization tracking
    initialized: bool = False
    warmup_steps_remaining: int = 100
    
    # Boundary monitoring - tracks how long weights stay at bounds
    w_U_at_bound_steps: int = 0     # Steps at min/max bound
    w_Lk_at_bound_steps: int = 0    # Steps at min/max bound  
    w_res_at_bound_steps: int = 0   # Steps at min/max bound
    last_boundary_warning_step: int = -1000  # Last step when boundary warning was issued
    # Internal: count consecutive breach steps (for patience)
    protection_breach_streak: int = 0
    # Internal: grace counter counts down each step to delay protection checks
    protection_grace_remaining: int = 0


class DynamicWeightBalancer:
    """Main class for dynamic gradient-based weight balancing."""
    
    def __init__(self, config: DynamicWeightConfig):
        self.config = config
    
    def create_initial_state(
        self, 
        initial_w_U: float = 1.0,     # Multiplicative factor (1.0 = no adjustment)
        initial_w_Lk: float = 1.0,    # Multiplicative factor (1.0 = no adjustment)
        initial_w_res: float = 1.0    # Multiplicative factor (1.0 = no adjustment)
    ) -> DynamicWeightState:
        """Create initial dynamic weight state."""
        return DynamicWeightState(
            ema_g_U=0.0,
            ema_g_Lk=0.0,
            ema_g_Res=0.0,
            w_U=initial_w_U,
            w_Lk=initial_w_Lk,
            w_res=initial_w_res,
            w_res_ramp_step=0,
            protection_active=False,
            protection_steps_remaining=0,
            anchor_rmse_history=jnp.array([]),
            best_anchor_rmse=float('inf'),
            initialized=False,
            warmup_steps_remaining=100,
            w_U_at_bound_steps=0,
            w_Lk_at_bound_steps=0,
            w_res_at_bound_steps=0,
            last_boundary_warning_step=-1000,
            protection_breach_streak=0,
            protection_grace_remaining=0,
        )
    
    def get_effective_gradients_from_metrics(
        self,
        metrics: Dict[str, float]
    ) -> Tuple[float, float, float]:
        """Get effective gradient norms from existing probe metrics.
        
        This reuses gradient computations from the existing probe system,
        avoiding expensive re-computation.
        
        Returns:
            g_U, g_Lk, g_Res: Gradient norms for weighted individual losses
        """
        g_U = metrics.get("gU", 0.0)
        g_Lk = metrics.get("gLk", 0.0) 
        g_Res = metrics.get("gRes", 0.0)
        
        return g_U, g_Lk, g_Res
    
    def update_ema_gradients(
        self, 
        state: DynamicWeightState,
        g_U: float, 
        g_Lk: float, 
        g_Res: float
    ) -> DynamicWeightState:
        """Update EMA smoothed gradient norms."""
        if not state.initialized:
            # Initialize EMA with first observation
            return state.replace(
                ema_g_U=g_U,
                ema_g_Lk=g_Lk,
                ema_g_Res=g_Res,
                initialized=True
            )
        else:
            # Update EMA
            beta = self.config.ema_beta
            return state.replace(
                ema_g_U=beta * state.ema_g_U + (1 - beta) * g_U,
                ema_g_Lk=beta * state.ema_g_Lk + (1 - beta) * g_Lk,
                ema_g_Res=beta * state.ema_g_Res + (1 - beta) * g_Res,
            )
    
    def compute_target_adjustments(
        self, 
        state: DynamicWeightState
    ) -> Tuple[float, float, float]:
        """Compute log-domain weight adjustments to match target ratios."""
        # Choose gradient basis: raw EMA (base-probe) or effective (scaled by current dynamic factors)
        if getattr(self.config, "adjust_on_effective_grads", True):
            g_U = state.ema_g_U * max(state.w_U, 1e-12)
            g_Lk = state.ema_g_Lk * max(state.w_Lk, 1e-12)
            g_Res = state.ema_g_Res * max(state.w_res, 1e-12)
        else:
            g_U = state.ema_g_U
            g_Lk = state.ema_g_Lk  
            g_Res = state.ema_g_Res
        
        # Avoid division by zero
        if g_U < 1e-12 or g_Lk < 1e-12 or g_Res < 1e-12:
            return 0.0, 0.0, 0.0
        
        # Target ratios (normalized)
        r_U = self.config.target_ratio_U
        r_Lk = self.config.target_ratio_Lk
        r_Res = self.config.target_ratio_Res
        r_sum = r_U + r_Lk + r_Res
        p_U = r_U / r_sum
        p_Lk = r_Lk / r_sum  
        p_Res = r_Res / r_sum
        
        # Current proportions
        g_sum = g_U + g_Lk + g_Res
        q_U = g_U / g_sum
        q_Lk = g_Lk / g_sum
        q_Res = g_Res / g_sum
        
        # Log-domain corrections (δ_i = log(p_i/q_i))
        delta_U = jnp.log(jnp.maximum(p_U / q_U, 1e-6))
        delta_Lk = jnp.log(jnp.maximum(p_Lk / q_Lk, 1e-6))
        delta_Res = jnp.log(jnp.maximum(p_Res / q_Res, 1e-6))
        
        # Clip corrections
        max_corr = self.config.max_correction
        delta_U = jnp.clip(delta_U, -max_corr, max_corr)
        delta_Lk = jnp.clip(delta_Lk, -max_corr, max_corr)
        delta_Res = jnp.clip(delta_Res, -max_corr, max_corr)
        
        return float(delta_U), float(delta_Lk), float(delta_Res)
    
    def apply_weight_updates(
        self,
        state: DynamicWeightState,
        delta_U: float,
        delta_Lk: float, 
        delta_Res: float
    ) -> DynamicWeightState:
        """Apply log-domain weight updates with bounds checking."""
        eta = self.config.eta_w
        
        # Update in log domain
        log_w_U = jnp.log(state.w_U) + eta * delta_U
        log_w_Lk = jnp.log(state.w_Lk) + eta * delta_Lk
        log_w_res = jnp.log(state.w_res) + eta * delta_Res
        
        # Convert back and apply bounds
        new_w_U = float(jnp.exp(log_w_U))
        new_w_Lk = float(jnp.exp(log_w_Lk))
        new_w_res = float(jnp.exp(log_w_res))
        
        # Apply bounds
        new_w_U = jnp.clip(new_w_U, self.config.w_U_bounds[0], self.config.w_U_bounds[1])
        new_w_Lk = jnp.clip(new_w_Lk, self.config.w_Lk_bounds[0], self.config.w_Lk_bounds[1])
        new_w_res = jnp.clip(new_w_res, self.config.w_res_bounds[0], self.config.w_res_bounds[1])
        
        # Update weights and boundary counters
        new_state = state.replace(
            w_U=float(new_w_U),
            w_Lk=float(new_w_Lk),
            w_res=float(new_w_res)
        )
        
        return self._update_boundary_counters(new_state)
    
    def apply_res_ramp(self, state: DynamicWeightState) -> DynamicWeightState:
        """Apply slow ramp-up for w_res with protection."""
        if state.protection_active or state.w_res_ramp_step >= self.config.w_res_ramp_steps:
            return state
        
        # Apply ramp factor with full bounds checking
        ramp_factor = self.config.w_res_ramp_factor
        new_w_res = state.w_res * ramp_factor
        new_w_res = float(jnp.clip(new_w_res, self.config.w_res_bounds[0], self.config.w_res_bounds[1]))
        
        new_state = state.replace(
            w_res=new_w_res,
            w_res_ramp_step=state.w_res_ramp_step + 1
        )
        
        # Update boundary counter for w_res after ramp change
        return self._update_boundary_counters(new_state)
    
    def _update_boundary_counters(self, state: DynamicWeightState) -> DynamicWeightState:
        """Update boundary counters for all weights. Called after any weight change."""
        tolerance = 1e-6  # Small tolerance for floating point comparison
        
        # Check if each weight is at boundary
        w_U_at_bound = (abs(state.w_U - self.config.w_U_bounds[0]) < tolerance or 
                        abs(state.w_U - self.config.w_U_bounds[1]) < tolerance)
        w_Lk_at_bound = (abs(state.w_Lk - self.config.w_Lk_bounds[0]) < tolerance or
                         abs(state.w_Lk - self.config.w_Lk_bounds[1]) < tolerance)
        w_res_at_bound = (abs(state.w_res - self.config.w_res_bounds[0]) < tolerance or
                          abs(state.w_res - self.config.w_res_bounds[1]) < tolerance)
        
        # Update boundary counters
        new_w_U_at_bound_steps = state.w_U_at_bound_steps + 1 if w_U_at_bound else 0
        new_w_Lk_at_bound_steps = state.w_Lk_at_bound_steps + 1 if w_Lk_at_bound else 0
        new_w_res_at_bound_steps = state.w_res_at_bound_steps + 1 if w_res_at_bound else 0
        
        return state.replace(
            w_U_at_bound_steps=new_w_U_at_bound_steps,
            w_Lk_at_bound_steps=new_w_Lk_at_bound_steps,
            w_res_at_bound_steps=new_w_res_at_bound_steps
        )
    
    def check_anchor_protection(
        self, 
        state: DynamicWeightState,
        current_u_rmse: float
    ) -> DynamicWeightState:
        """Check and update anchor degradation protection."""
        # Update best RMSE
        new_best_rmse = min(state.best_anchor_rmse, current_u_rmse)
        
        # Update RMSE history
        max_history = self.config.protection_check_window
        if state.anchor_rmse_history is None:
            new_history = jnp.array([current_u_rmse])
        elif len(state.anchor_rmse_history) >= max_history:
            # Remove oldest entry
            new_history = jnp.concatenate([state.anchor_rmse_history[1:], jnp.array([current_u_rmse])])
        else:
            new_history = jnp.concatenate([state.anchor_rmse_history, jnp.array([current_u_rmse])])
        
        # Compute baseline per config
        mode = getattr(self.config, "protection_baseline_mode", "best") or "best"
        if mode == "window_min":
            baseline_rmse = float(jnp.min(new_history))
        elif mode == "percentile":
            pct = float(getattr(self.config, "protection_baseline_percentile", 20))
            baseline_rmse = float(jnp.percentile(new_history, pct))
        else:  # 'best'
            baseline_rmse = float(new_best_rmse)
        
        # Recent performance and breach detection
        degradation_threshold = self.config.max_rel_degradation
        recent_rmse = float(jnp.mean(new_history[-10:]) if len(new_history) >= 10 else current_u_rmse)
        breach = (baseline_rmse > 0) and (recent_rmse > baseline_rmse * (1 + degradation_threshold))
        # Hysteresis: require consecutive breaches
        patience = int(getattr(self.config, "protection_activation_patience", 1))
        new_streak = state.protection_breach_streak + 1 if breach else 0
        should_activate_protection = breach and (new_streak >= max(1, patience))
        
        # Update protection state
        if state.protection_steps_remaining > 0:
            # Currently in protection mode
            return state.replace(
                best_anchor_rmse=new_best_rmse,
                anchor_rmse_history=new_history,
                protection_steps_remaining=state.protection_steps_remaining - 1,
                protection_active=state.protection_steps_remaining > 1,
                protection_breach_streak=new_streak if breach else 0,
            )
        elif should_activate_protection and not state.protection_active:
            # Activate protection and reduce w_res (with bounds clipping)
            new_w_res = state.w_res * 0.5
            clipped_w_res = float(jnp.clip(new_w_res, self.config.w_res_bounds[0], self.config.w_res_bounds[1]))
            
            new_state = state.replace(
                best_anchor_rmse=new_best_rmse,
                anchor_rmse_history=new_history,
                protection_active=True,
                protection_steps_remaining=self.config.protection_freeze_steps,
                # Reduce w_res when protection activates (with bounds enforcement)
                w_res=clipped_w_res,
                protection_breach_streak=0,
            )
            # Update boundary counters after weight change
            return self._update_boundary_counters(new_state)
        else:
            # Normal state
            return state.replace(
                best_anchor_rmse=new_best_rmse,
                anchor_rmse_history=new_history,
                protection_active=False,
                protection_steps_remaining=0,
                protection_breach_streak=new_streak if breach else 0,
            )
    
    def check_boundary_warnings(
        self,
        state: DynamicWeightState,
        step_num: int
    ) -> Tuple[DynamicWeightState, list]:
        """Check for boundary violations and generate warnings."""
        warnings = []
        
        # Check if enough time has passed since last warning
        time_since_warning = step_num - state.last_boundary_warning_step
        if time_since_warning < self.config.boundary_warning_cooldown:
            return state, warnings
        
        threshold = self.config.boundary_warning_threshold
        
        # Check each weight for prolonged boundary contact
        if state.w_U_at_bound_steps >= threshold:
            bound_type = "lower" if abs(state.w_U - self.config.w_U_bounds[0]) < 1e-6 else "upper"
            warnings.append(f"w_U stuck at {bound_type} bound ({state.w_U:.3f}) for {state.w_U_at_bound_steps} steps")
            
        if state.w_Lk_at_bound_steps >= threshold:
            bound_type = "lower" if abs(state.w_Lk - self.config.w_Lk_bounds[0]) < 1e-6 else "upper"
            warnings.append(f"w_Lk stuck at {bound_type} bound ({state.w_Lk:.3f}) for {state.w_Lk_at_bound_steps} steps")
            
        if state.w_res_at_bound_steps >= threshold:
            bound_type = "lower" if abs(state.w_res - self.config.w_res_bounds[0]) < 1e-6 else "upper"
            warnings.append(f"w_res stuck at {bound_type} bound ({state.w_res:.2e}) for {state.w_res_at_bound_steps} steps")
            
        # Update warning timestamp if any warnings were generated
        new_warning_step = step_num if warnings else state.last_boundary_warning_step
        new_state = state.replace(last_boundary_warning_step=new_warning_step)
        
        return new_state, warnings
    
    def step(
        self,
        state: DynamicWeightState,
        step_num: int,
        current_metrics: Dict[str, float],
        current_u_rmse: float = 0.0
    ) -> Tuple[DynamicWeightState, Dict[str, Any]]:
        """Main step function for dynamic weight balancing.
        
        Args:
            state: Current dynamic weight state
            step_num: Current training step number
            current_metrics: Current training metrics (may contain gU, gLk, gRes)
            current_u_rmse: Current U RMSE for protection mechanism
        
        Returns:
            updated_state: New dynamic weight state
            diagnostics: Diagnostic information for logging (includes boundary warnings)
        """
        if not self.config.enable:
            return state, {}
        
        # Protection handling with internal grace counter (robust across resume)
        if state.protection_grace_remaining <= 0:
            state = self.check_anchor_protection(state, current_u_rmse)
        else:
            # Grace window: update baseline/history without activating protection
            try:
                new_best_rmse = min(state.best_anchor_rmse, current_u_rmse)
                max_history = int(self.config.protection_check_window)
                if state.anchor_rmse_history is None:
                    new_history = jnp.array([current_u_rmse])
                elif len(state.anchor_rmse_history) >= max_history:
                    new_history = jnp.concatenate([state.anchor_rmse_history[1:], jnp.array([current_u_rmse])])
                else:
                    new_history = jnp.concatenate([state.anchor_rmse_history, jnp.array([current_u_rmse])])
                state = state.replace(
                    best_anchor_rmse=new_best_rmse,
                    anchor_rmse_history=new_history,
                    protection_active=False,
                    protection_steps_remaining=0,
                    protection_grace_remaining=max(0, state.protection_grace_remaining - 1),
                )
            except Exception:
                pass
        
        # Apply ramp for w_res
        state = self.apply_res_ramp(state)
        
        # Check if we have gradient information available this step
        has_gradient_info = all(k in current_metrics for k in ["gU", "gLk", "gRes"])
        
        # Check if it's time to update weights (allow using last EMA if no fresh probe)
        should_update = (step_num % self.config.update_every) == 0
        should_update = should_update and state.warmup_steps_remaining <= 0
        
        # Precompute target shares and basis for diagnostics
        r_U = self.config.target_ratio_U
        r_Lk = self.config.target_ratio_Lk
        r_Res = self.config.target_ratio_Res
        r_sum = max(r_U + r_Lk + r_Res, 1e-12)
        tU = r_U / r_sum
        tLk = r_Lk / r_sum
        tRes = r_Res / r_sum
        use_eff = bool(getattr(self.config, "adjust_on_effective_grads", True))

        if should_update:
            # Use existing gradient information (no re-computation!)
            try:
                if has_gradient_info:
                    g_U, g_Lk, g_Res = self.get_effective_gradients_from_metrics(current_metrics)
                    # Update EMA with fresh probe data
                    state = self.update_ema_gradients(state, g_U, g_Lk, g_Res)
                
                # Compute adjustments using EMA (skip if not initialized or protection active)
                if state.initialized and not state.protection_active:
                    delta_U, delta_Lk, delta_Res = self.compute_target_adjustments(state)
                    state = self.apply_weight_updates(state, delta_U, delta_Lk, delta_Res)
                
            except Exception:
                # Graceful degradation if gradient processing fails
                pass
        
        # Update warmup
        if state.warmup_steps_remaining > 0:
            state = state.replace(warmup_steps_remaining=state.warmup_steps_remaining - 1)
        
        # Always update boundary counters each step (regardless of weight updates)
        state = self._update_boundary_counters(state)
        
        # Check for boundary warnings
        state, boundary_warnings = self.check_boundary_warnings(state, step_num)
        
        # Prepare diagnostics (no longer include weights, they're in the state)
        # Note on forces: probe EMA uses base weights (pre-dynamic) by design to avoid feedback loops.
        # To approximate actual contribution used in this step, scale EMA by dynamic factors.
        # Compute shares used for adjustment basis
        try:
            gU_used = state.ema_g_U * (state.w_U if use_eff else 1.0)
            gLk_used = state.ema_g_Lk * (state.w_Lk if use_eff else 1.0)
            gRes_used = state.ema_g_Res * (state.w_res if use_eff else 1.0)
            gsum = max(gU_used + gLk_used + gRes_used, 1e-12)
            qU = gU_used / gsum
            qLk = gLk_used / gsum
            qRes = gRes_used / gsum
        except Exception:
            qU = qLk = qRes = 0.0
        diagnostics = {
            "dyn_ema_g_U": state.ema_g_U,
            "dyn_ema_g_Lk": state.ema_g_Lk,
            "dyn_ema_g_Res": state.ema_g_Res,
            "dyn_protection_active": 1.0 if state.protection_active else 0.0,
            "dyn_ramp_progress": min(1.0, state.w_res_ramp_step / max(1, self.config.w_res_ramp_steps)),
            # Effective pushing force (approx): base-probe EMA × dynamic factor
            "dyn_effective_force_U": state.ema_g_U * state.w_U,
            "dyn_effective_force_Lk": state.ema_g_Lk * state.w_Lk,
            "dyn_effective_force_Res": state.ema_g_Res * state.w_res,
            # Shares and basis used for adjustment
            "dyn_adjust_basis": 1.0 if use_eff else 0.0,
            "dyn_q_share_U": float(qU),
            "dyn_q_share_Lk": float(qLk),
            "dyn_q_share_Res": float(qRes),
            "dyn_target_share_U": float(tU),
            "dyn_target_share_Lk": float(tLk),
            "dyn_target_share_Res": float(tRes),
            # Boundary warnings for monitoring system
            "dyn_boundary_warnings": boundary_warnings,
        }
        
        return state, diagnostics


def create_default_dynamic_config() -> DynamicWeightConfig:
    """Create default configuration for dynamic weight balancing."""
    return DynamicWeightConfig(
        enable=False,  # Disabled by default for safety
        target_ratio_U=1.0,
        target_ratio_Lk=0.3,
        target_ratio_Res=0.3,
        ema_beta=0.95,
        update_every=10,
        eta_w=0.1,
        max_correction=0.4,
        w_U_bounds=(0.5, 2.0),      # Multiplicative factors: 50% to 200% of curriculum
        w_Lk_bounds=(0.3, 3.0),     # Multiplicative factors: 30% to 300% of curriculum
        w_res_bounds=(0.1, 10.0),   # Multiplicative factors: 10% to 1000% of curriculum
        w_res_ramp_factor=1.05,
        w_res_ramp_steps=500,
        max_rel_degradation=0.3,
        protection_freeze_steps=100,
        protection_check_window=50,
        protection_grace_steps=200,
        protection_baseline_mode="best",
        protection_baseline_percentile=20,
        protection_activation_patience=2,
        boundary_warning_threshold=50,
        boundary_warning_cooldown=200,
        adjust_on_effective_grads=True
    )
