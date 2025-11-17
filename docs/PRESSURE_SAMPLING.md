# Pressure Sampling Logic Documentation

This document describes the complete pressure sampling and batch generation logic in the NNFE training system.

## Overview

The training system combines two types of data in each batch:
1. **Anchor samples**: Pre-computed reference solutions at specific pressure points
2. **Physics samples**: Randomly sampled pressure points for physics-informed learning

The sampling strategy ensures anchor data appears frequently enough for supervised learning while allowing physics-informed loss to learn from diverse pressure points.

## Configuration Parameters

### Core Pressure Configuration
```yaml
data:
  # Physics sampling range and density
  pressure_range: [1.0e-3, 1.0e-2]    # Min and max pressure for physics sampling
  num_pressure_points: 20             # Number of discrete points in physics sequence
  
  # Anchor data specification  
  anchor_dirs: [                       # Directories containing pre-computed solutions
    "data/1x16x10/1e-3", 
    "data/1x16x10/1e-2"
  ]
  anchor_pressures: [1.0e-3, 1.0e-2]  # Corresponding pressure values for anchor dirs
  
  # Batch composition control
  anchor_min_per_batch: 1              # Minimum anchor samples guaranteed per batch
  
  # Model input scaling (affects neural network inputs, NOT physics)
  pressure_scale: "log"                # Scaling method: "linear" or "log"/"log10"
  pressure_scale_range: [1.0e-3, 1.0e-2]  # Range for input scaling normalization
  pressure_gain: 1.0                   # Multiplicative scaling factor
  pressure_bias: 0.0                   # Additive bias for pressure features
  
  # Coordinate normalization (affects model inputs only)
  coord_normalize: true                # Whether to normalize spatial coordinates
```

### Training Configuration
```yaml
training:
  batch_size: 4                        # Total samples per batch
  debug_inputs: true                   # Enable pressure debug printing
```

## Sampling Process

### Step 1: Physics Pressure Sequence Generation

```python
# Generate logarithmically-spaced physics pressure points
p_min, p_max = config["data"]["pressure_range"]  # [1e-3, 1e-2]
num_points = config["data"]["num_pressure_points"]  # 20

pressure_sequence = np.logspace(np.log10(p_min), np.log10(p_max), num_points)
# Result: [1e-3, 1.047e-3, 1.096e-3, ..., 9.55e-3, 1e-2] (20 points)
```

**Key Point**: This creates a continuous spectrum of pressure values for physics-informed learning, not just the anchor points.

### Step 2: Batch Composition Logic

The `_sample_pressures_with_anchors()` function constructs each training batch:

```python
def _sample_pressures_with_anchors(batch_size: int) -> jnp.ndarray:
    pressures_all = dataset.pressure_sequence  # Physics sequence from Step 1
    anchor_list = [1e-3, 1e-2]               # From config.anchor_pressures
    ensure_each = config["data"]["anchor_min_per_batch"]  # e.g., 1
    
    # Phase 1: Force inclusion of anchor samples
    selected = []
    for anchor_pressure in anchor_list:        # For each anchor pressure
        for _ in range(ensure_each):           # Add it 'ensure_each' times
            selected.append(anchor_pressure)
    # Result: [1e-3, 1e-2] if ensure_each=1
    
    # Phase 2: Fill remaining slots with physics samples
    remaining = batch_size - len(selected)    # e.g., 4 - 2 = 2
    if remaining > 0:
        extra = np.random.choice(pressures_all, size=remaining, replace=True)
        selected.extend(extra)
    # Result: [1e-3, 1e-2, 1.234e-3, 8.765e-3] (example)
    
    # Phase 3: Shuffle to avoid ordering bias
    selected = np.random.shuffle(selected)
    return jnp.array(selected)
```

### Step 3: Anchor vs Physics Classification

The `create_anchor_mask()` function determines which samples have anchor data:

```python
def create_anchor_mask(batch_pressures, anchor_pressures, rtol=1e-3, atol=1e-12):
    """Create binary mask indicating which samples have anchor reference data."""
    has_anchor = np.zeros(len(batch_pressures), dtype=bool)
    
    for p_anchor in anchor_pressures:
        # Check if any batch pressure matches this anchor (with tolerance)
        matches = np.isclose(batch_pressures, p_anchor, rtol=rtol, atol=atol)
        has_anchor |= matches
    
    return has_anchor
```

## Batch Composition Analysis

### Example Configurations and Results

#### Configuration 1: Balanced Mixed Training
```yaml
anchor_min_per_batch: 1    # At least 1 anchor per batch
batch_size: 4             # Total batch size
anchor_pressures: [1e-3, 1e-2]  # 2 anchor points
```

**Typical batch result:**
```
pressures: [1.0e-3, 4.234e-3, 1.0e-2, 7.891e-3]
has_anchor: [True, False, True, False]
coverage: 50.0%  # 2 anchor + 2 physics samples
```

#### Configuration 2: Anchor-Heavy Training  
```yaml
anchor_min_per_batch: 2    # At least 2 anchors per batch
batch_size: 4             # Total batch size  
anchor_pressures: [1e-3, 1e-2]  # 2 anchor points
```

**Typical batch result:**
```
pressures: [1.0e-3, 1.0e-3, 1.0e-2, 1.0e-2]
has_anchor: [True, True, True, True]  
coverage: 100.0%  # 4 anchor + 0 physics samples
```

**⚠️ Warning**: This configuration provides maximum anchor supervision but still computes physics residual loss for all samples!

#### Configuration 3: Physics-Heavy Training
```yaml
anchor_min_per_batch: 0    # No guaranteed anchors
batch_size: 4             # Total batch size
anchor_pressures: [1e-3, 1e-2]  # 2 anchor points  
```

**Typical batch result:**
```
pressures: [2.345e-3, 6.789e-3, 4.567e-3, 8.234e-3]
has_anchor: [False, False, False, False]
coverage: 0.0%  # 0 anchor + 4 physics samples
```

**⚠️ Warning**: This eliminates supervised anchor learning!

## Model Input Preprocessing

### Pressure Feature Scaling

The model receives a 4th feature channel with scaled pressure values:

```python
def create_model_inputs(self, pressures: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    if self.pressure_scale == "log":
        # Logarithmic scaling to [0, 1]
        p_lo = self._p_min  # From pressure_scale_range[0]
        p_hi = self._p_max  # From pressure_scale_range[1] 
        logp = jnp.log10(jnp.clip(pressures, a_min=1e-16))
        p_scaled = (logp - jnp.log10(p_lo)) / (jnp.log10(p_hi) - jnp.log10(p_lo))
    else:  # linear
        p_scaled = pressures / self._p_max
    
    # Apply gain and bias
    p_scaled = self._p_gain * p_scaled + self._p_bias
    
    # Attach to node and element coordinates
    x_nodes = jnp.concatenate([X_ref_batch, p_scaled[:, None, None]], axis=-1)  # (B, N, 4)
    x_elems = jnp.concatenate([X_elem_batch, p_scaled[:, None, None]], axis=-1)  # (B, E, 4)
```

### Coordinate Normalization

If `coord_normalize: true`:
```python
# Normalize spatial coordinates to [-1, 1] cube (for model input only)
bmin, bmax = X_ref.min(axis=0), X_ref.max(axis=0)
center = 0.5 * (bmin + bmax)
scale = 2.0 / (bmax - bmin).max()  # Preserve aspect ratio
X_ref_norm = (X_ref - center) * scale
```

**Important**: Coordinate normalization only affects neural network inputs. Physics computations always use original coordinates.

## Coverage Calculation

Coverage represents the percentage of batch samples that have anchor reference data:

```python
coverage_percent = (num_anchor_samples / batch_size) * 100.0
```

**Coverage Guidelines:**
- **0-25%**: Physics-heavy training, good for learning physical constraints
- **25-50%**: Balanced training, recommended for most cases  
- **50-75%**: Anchor-heavy training, good for fine-tuning accuracy
- **75-100%**: Anchor-dominant training, essentially supervised learning

## Best Practices

### Recommended Configurations

#### For Initial Physics Learning
```yaml
anchor_min_per_batch: 1        # Ensure some supervision
batch_size: 8                  # Larger batches for stability
pressure_range: [1e-4, 1e-1]   # Wide range for generalization
num_pressure_points: 50        # Dense physics sampling
```

#### For Anchor Fine-tuning  
```yaml
anchor_min_per_batch: 2        # More anchor focus
batch_size: 4                  # Smaller batches acceptable
pressure_range: [1e-3, 1e-2]   # Match anchor range
num_pressure_points: 20        # Moderate physics sampling
```

#### For Dynamic Weight Balancing
```yaml
anchor_min_per_batch: 1        # Ensure anchor+physics mix
batch_size: 4                  # Standard size
# Avoid anchor_min_per_batch * len(anchor_pressures) >= batch_size
```

### Common Configuration Errors

#### Error 1: Unintended Maximum Anchor Coverage
```yaml
# CAUTION: This creates 100% anchor coverage!
anchor_min_per_batch: 2
anchor_pressures: [1e-3, 1e-2]  # 2 pressures  
batch_size: 4                   # 2×2 = 4 = batch_size
# Result: All samples have anchor supervision (physics loss still computes for all)
```

#### Error 2: Physics-Anchor Range Mismatch
```yaml  
# WRONG: Physics can never reach anchors!
pressure_range: [1e-4, 1e-3]   # Physics range
anchor_pressures: [1e-2, 1e-1] # Anchor range (no overlap)
```

#### Error 3: Inconsistent Scaling Ranges
```yaml
# WRONG: Scaling range doesn't match sampling ranges
pressure_range: [1e-3, 1e-2]        # Sampling range
pressure_scale_range: [1e-4, 1e-1]   # Scaling range (different!)
```

## Debugging and Monitoring

### Debug Output
Enable debug printing to monitor batch composition:
```yaml
training:
  debug_inputs: true
```

This prints for each batch:
```
🔎 Debug (train batch) pressures: [0.001 0.004234 0.01 0.007891]  
🔎 Debug (train batch) p_scaled: [0. 0.342 1. 0.789]
```

### Coverage Monitoring
Watch the `Cov:` percentage in training logs:
```
Components: U: 1.23e-07 | Lk: 4.56e-06 | ... | Cov: 50.0%
```

**Coverage interpretation:**
- Consistent 25-50%: Balanced supervision quality
- Fluctuating 0-100%: Unstable supervision, check `anchor_min_per_batch`  
- Constant 100%: Maximum supervision consistency (physics residual loss still active)
- Constant 0%: No anchor supervision (pure physics-informed learning)

## Integration with Loss Functions

**IMPORTANT**: The sampling logic affects supervision availability, but physics residual loss is ALWAYS computed for all samples.

```python
# For ALL samples (both anchor and physics):
total_physics_loss += compute_residual_loss(U_pred[i], Lk_pred[i], p_phys[i])

# Additionally, for samples with anchor data:
if has_anchor[i]:  
    anchor_loss += compute_anchor_losses(U_pred[i], U_ref[i], Lk_pred[i], Lk_ref[i])
```

**Key insight**: Even with 100% anchor coverage, physics residual loss still exists and competes with anchor supervision loss. Coverage affects the **quality and consistency of supervision**, not the presence of physics constraints.

This means dynamic weight balancing systems must handle the anchor-physics competition regardless of coverage percentage.