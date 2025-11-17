# Dynamic Weight Balancing - Phase 1 Implementation

This document describes the Phase 1 implementation of the dynamic gradient-based weight balancing system for NNFE training, based on advisor recommendations.

## Problem Addressed

The core issue was that physics residual loss (`w_res`) required extremely small values (1e-8 or less) to prevent training instability, while anchor losses needed much larger weights. This forced manual hyperparameter tuning and made it difficult to gradually introduce physics constraints.

**Root Cause Analysis:**
- Physics loss normalized by `(p_ext² × area_ref) ≈ 1.6e-7` amplifies gradients ~2500x
- Gradient magnitude imbalance: `∥∇_θ(physics)∥ >> ∥∇_θ(anchor)∥`
- Manual weight tuning is brittle and doesn't adapt to training dynamics

## Phase 1 Solution

Implemented a **stable, conservative** dynamic weight balancing system with:

### 1. Effective Gradient Monitoring
- Tracks "effective gradients": `g_i = ∥∇_θ(w_i × L_i)∥₂`
- Measures actual impact on parameter updates, not raw loss values
- Uses EMA smoothing (β=0.95) to reduce noise

### 2. Target Ratio Balancing
- Maintains target gradient ratios: `U : Lk : Res = 1.0 : 0.3 : 0.3`
- Physics gets 30% of total gradient contribution (adjustable)
- Avoids forcing exact equality (which causes oscillations)

### 3. Log-Domain Updates
- Weights updated as: `log w_i ← log w_i + η × clip(δ_i, -d, +d)`
- Stable across multiple orders of magnitude
- Single-step corrections limited to prevent overshoot

### 4. Protection Mechanisms
- **Anchor Protection**: Freezes adjustments if U_RMSE degrades >30%
- **Weight Bounds**: Hard limits prevent extreme values (now as multiplicative factors)
- **Slow Ramp**: `w_res` increases gradually (5% per update) with pausing on anchor degradation
- **Boundary Monitoring**: Detects and warns when weights stuck at bounds for extended periods

### 5. Multiplicative Composition Strategy  
- **With Curriculum**: `effective_weight = curriculum_base × dynamic_factor`
- **Without Curriculum**: `effective_weight = config_final × dynamic_factor`
- Preserves curriculum learning shapes while enabling dynamic adjustments
- Dynamic weights now represent relative adjustments (1.0 = no change)

### 6. Graceful Integration
- Built as separate `dynamic_weights.py` module
- Backward compatible with existing training code
- Fail-safe: gracefully degrades if gradient computation fails
- Reuses existing gradient computations from probe system (no performance overhead)
- Uses base weights for probe system to avoid feedback loops with dynamic adjustments

## Implementation Files

```
dynamic_weights.py              # Core implementation
├── DynamicWeightConfig        # Configuration dataclass  
├── DynamicWeightState         # State management
└── DynamicWeightBalancer      # Main logic class

monitoring.py                  # Enhanced monitoring
├── TrainingMetrics           # Added dynamic weight fields
└── logging                   # Shows "DynWeights:" entries

train_jax.py                  # Integration point  
├── train_step()              # Extended with dynamic weights
├── train_step_legacy()       # Backward compatibility
└── compatibility layer      # Maintains existing behavior

configs/dynamic_weights_demo.yaml  # Example configuration
test_dynamic_weights.py       # Verification tests
```

## Configuration

Example configuration in `configs/dynamic_weights_demo.yaml`:

```yaml
dynamic_weights:
  enable: true
  
  # Target ratios (U : Lk : Res = 1.0 : 0.3 : 0.3)
  target_ratio_U: 1.0
  target_ratio_Lk: 0.3  
  target_ratio_Res: 0.3
  
  # EMA and update settings
  ema_beta: 0.95
  update_every: 10
  eta_w: 0.1
  max_correction: 0.4
  
  # Weight bounds as multiplicative factors (critical for stability)
  w_U_bounds: [0.5, 2.0]      # 50% to 200% of curriculum/config value
  w_Lk_bounds: [0.3, 3.0]     # 30% to 300% of curriculum/config value  
  w_res_bounds: [0.1, 10.0]   # 10% to 1000% of curriculum/config value
  
  # Slow ramp and protection
  w_res_ramp_factor: 1.05
  w_res_ramp_steps: 500
  max_rel_degradation: 0.3    # Relative RMSE degradation threshold
  protection_freeze_steps: 100
  
  # Boundary monitoring and warnings  
  boundary_warning_threshold: 50   # Warn if stuck at boundary for N updates
  boundary_warning_cooldown: 200   # Min steps between warnings
```

## Monitoring

Training logs will show:

```
Epoch 1250 | Loss: 2.34e-03 | Residual: 1.45e-03 | ...
         Components: U: 1.23e-03 | Lk: 4.56e-04 | ...
         Probe: gU/Lk/Res: 2.1e-02/6.3e-03/4.2e-03 | ...
         DynWeights: w_U=1.225 | w_Lk=0.800 | w_res=5.23e+00 | EMA_g: U=2.1e-02, Lk=6.3e-03, Res=4.2e-03 | Eff_force: U=2.573e-02, Lk=5.040e-03, Res=2.197e-02 | ramp=85%
         ⚠️ Dynamic weight boundary: w_res stuck at upper bound (10.000e+00) for 67 steps
         💡 Consider adjusting bounds or target ratios in dynamic_weights config
```

Key indicators:
- `w_*` values show current dynamic weights (as multiplicative factors)
- `EMA_g` shows smoothed effective gradients  
- `Eff_force` shows actual parameter update contributions (already-weighted gradients from probe system)
- `PROTECTED` appears when anchor protection is active
- `ramp=X%` shows w_res ramp progress
- ⚠️ **Boundary warnings** indicate when weights are constrained by bounds

## Benefits

1. **Eliminates Manual Tuning**: System finds appropriate weight ratios automatically
2. **Stable Training**: Protection mechanisms prevent anchor degradation
3. **Adaptive**: Adjusts to changing training dynamics
4. **Gradual Physics Introduction**: Slow ramp allows anchors to stabilize first  
5. **Curriculum Compatible**: Preserves curriculum learning while enabling dynamic adjustments
6. **Self-Monitoring**: Automatic detection of boundary violations and optimization issues
7. **Diagnostic Rich**: Comprehensive monitoring of gradient balance and effective contributions

## Usage

### For New Experiments:
```python
from dynamic_weights import DynamicWeightBalancer, DynamicWeightConfig

# Create config
config = DynamicWeightConfig(enable=True, ...)
balancer = DynamicWeightBalancer(config)
state = balancer.create_initial_state()

# In training loop
new_state, metrics, dynamic_state = train_step(
    ..., 
    dynamic_weight_balancer=balancer,
    dynamic_weight_state=dynamic_state
)
```

### For Existing Code:
No changes needed - backward compatibility maintained. Dynamic weights integrate seamlessly with existing training pipelines.

## Testing

Run verification tests:
```bash
python test_dynamic_weights.py
```

## Recent Fixes (Production Ready)

### Key Issues Resolved:
1. **Weight Bounds Semantic Consistency**: Default bounds now use multiplicative factors consistently
2. **Effective Force Double-Weighting**: Fixed calculation to avoid w² scaling
3. **Checkpoint State Persistence**: DynamicWeightState now saves/restores across training resume  
4. **Probe System Isolation**: Uses base weights for gradients to prevent feedback loops

### Checkpoint Support:
The dynamic weight state now persists automatically:
```python
# Saving (automatic in train_nnfe.py)
checkpoint_path = save_checkpoint(state, config, checkpoint_dir, epoch, dynamic_state)

# Loading (automatic in train_nnfe.py) 
state, config, epoch, dynamic_state = load_checkpoint(checkpoint_path, model.apply, optimizer)
```

## Next Steps (Phase 2)

When Phase 1 proves stable:
1. **Per-pressure balancing**: Different ratios for different pressure levels
2. **PCGrad integration**: Handle gradient direction conflicts  
3. **Learning rate coupling**: Coordinate with LR scheduling
4. **Advanced diagnostics**: Gradient direction analysis

## Expected Results

The system should:
- Allow `w_res` multiplicative factors to adapt (e.g., 1.0 → 10.0) without instability
- Maintain anchor U_RMSE and Lk_RMSE accuracy through protection mechanisms
- Show balanced effective gradients approaching target ratios (1.0:0.3:0.3)
- Display balanced "effective forces" indicating proper parameter update contributions
- Warn when weights hit bounds, suggesting configuration adjustments
- Reduce manual hyperparameter sensitivity significantly
- Enable successful gradual physics constraint introduction

This addresses the core "why w_res needs to be so low" problem by automatically managing the gradient imbalance that forced manual extreme weight settings.