# Gradient Conflict Resolution

This document describes the gradient conflict resolution system in the NNFE project, designed to mitigate gradient conflicts between different loss components in multi-task learning.

## Overview

In physics-informed neural network training, we simultaneously optimize multiple objectives:
- **U**: Anchor displacement loss
- **Lk**: Lagrange multiplier loss  
- **Res**: Residual physics loss
- **Bar**: Barrier loss

The gradients from these different tasks may conflict (negative correlation), leading to training instability or convergence difficulties. The gradient conflict resolution system uses various algorithms to mitigate these conflicts and improve training performance.

## Supported Methods

### 1. PCGrad (Project Conflicting Gradients)
- **Principle**: When two task gradients have negative correlation, project one gradient onto the orthogonal space of the other
- **Characteristics**: Completely eliminates negative interference, but may be overly aggressive
- **Parameters**:
  - `pair_shuffle`: Whether to randomize projection order (default: true)

### 2. GradVac (Gradient Vaccination) 
- **Principle**: Softened version of PCGrad that only partially removes conflicts
- **Characteristics**: Controllable conflict removal intensity, more gentle approach
- **Parameters**:
  - `beta`: Conflict removal intensity, range [0,1] (default: 0.5)
    - β=0: No operation
    - β=1: Equivalent to PCGrad single projection

### 3. MGDA-FW (Multi-Gradient Descent Algorithm with Frank-Wolfe)
- **Principle**: Uses Frank-Wolfe optimization on simplex to find Pareto-optimal task weights
- **Characteristics**: Theoretically optimal, finds descent direction for all tasks
- **Parameters**:
  - `iters`: Frank-Wolfe iteration count (default: 20)
  - `tol`: Convergence tolerance (default: 1e-8)

### 4. CAGrad-Simplified (Conflict-Averse Gradient descent)
- **Principle**: Minimizes gradient norm while regularizing towards uniform weights, balancing optimality and stability
- **Characteristics**: Balances between minimal norm and uniform weighting
- **Parameters**:
  - `gamma`: Regularization weight (default: 0.05)
  - `steps`: Gradient descent steps (default: 30)
  - `lr`: Learning rate (default: 0.2)

## Configuration

Add a `grad_conflict` section to your YAML configuration:

```yaml
# Gradient conflict resolution configuration
grad_conflict:
  enable: true                     # Enable gradient conflict resolution
  method: "pcgrad"                 # Method: none, pcgrad, gradvac, mgda_fw, cagrad_simplified
  log_stats_every: 100             # Log conflict statistics every N steps
  params:                          # Method-specific parameters
    pcgrad:
      pair_shuffle: true           # PCGrad randomize projection order
    gradvac:
      beta: 0.5                    # GradVac conflict removal intensity
    mgda_fw:
      iters: 20                    # MGDA-FW iteration count
      tol: 1.0e-8                  # MGDA-FW convergence tolerance
    cagrad_simplified:
      gamma: 0.05                  # CAGrad regularization weight
      steps: 30                    # CAGrad gradient descent steps
      lr: 0.2                      # CAGrad learning rate
```

## Usage Examples

### Basic Enablement
```yaml
grad_conflict:
  enable: true
  method: "pcgrad"
```

### Advanced Configuration
```yaml
grad_conflict:
  enable: true
  method: "gradvac"
  log_stats_every: 50
  params:
    gradvac:
      beta: 0.3  # Gentler conflict removal
```

### Combined with Dynamic Weights
```yaml
# Dynamic weight balancing
dynamic_weights:
  enable: true
  target_ratio_U: 1.0
  target_ratio_Lk: 0.3
  target_ratio_Res: 0.15
  # ... other dynamic weight configs

# Gradient conflict resolution
grad_conflict:
  enable: true
  method: "mgda_fw"
  log_stats_every: 100
```

## Monitoring and Debugging

### Log Output
When enabled, training logs will display conflict statistics:
```
GradConflict: Pairwise: cos(U,Lk)=0.23 cos(U,Res)=-0.45 cos(Lk,Res)=0.12 | SignPos: sign+(U·Lk)=0.67 sign+(U·Res)=0.34 sign+(Lk·Res)=0.58 | Merged: cos(merged,U)=0.89 cos(merged,Lk)=0.76 cos(merged,Res)=0.52
```

**Metric Meanings**:
- `cos(i,j)`: Cosine similarity between task i and j gradients (-1 to 1)
  - Near 1: Strong positive correlation (aligned gradients)
  - Near 0: No correlation
  - Near -1: Strong negative correlation (conflicting gradients)
- `sign+(i·j)`: Fraction of coordinates with positive element-wise product (0 to 1)
  - Near 1: Most parameters have aligned gradient directions
  - Near 0: Most parameters have opposing gradient directions
- `cos(merged,i)`: Similarity between merged gradient and each task gradient

### Metrics Monitoring
The following metrics are added to training monitoring:
- `conflict_cos_U_Lk`: U and Lk gradient cosine similarity
- `conflict_cos_U_Res`: U and Res gradient cosine similarity
- `conflict_cos_Lk_Res`: Lk and Res gradient cosine similarity
- `conflict_signpos_U_Lk`: U and Lk gradient sign consistency
- `conflict_signpos_U_Res`: U and Res gradient sign consistency
- `conflict_signpos_Lk_Res`: Lk and Res gradient sign consistency

## Method Selection Guidelines

### When to Use
1. **Observed gradient conflicts**: Probe shows strong negative correlation between task gradients
2. **Training instability**: Loss oscillations or convergence difficulties
3. **Ineffective dynamic weights**: Weight adjustments cannot resolve task conflicts

### Method Selection Recommendations
- **PCGrad**: Strong solution for severe conflicts, good for initial attempts
- **GradVac**: When gentler adjustments needed, fine control via β parameter
- **MGDA-FW**: Pursuing theoretical optimality, but higher computational cost
- **CAGrad-Simplified**: Balancing performance and stability, suitable for production

### Parameter Tuning
1. **Start simple**: Test with PCGrad using default parameters
2. **Monitor logs**: Watch cos and sign+ metric changes
3. **Gradual tuning**: Adjust method-specific parameters based on training performance
4. **Combine with dynamic weights**: Gradient conflict resolution and dynamic weights are complementary

## Performance Impact

- **Computational overhead**: Requires separate gradient computation for each task, roughly 2-3x gradient computation time
- **Memory usage**: Temporary storage of multiple gradient copies
- **Compilation time**: Slightly increased JIT compilation time

Recommend enabling only when actually needed - not all training requires gradient conflict resolution.

## FAQ

### Q: When do I need to enable gradient conflict resolution?
A: When observing:
- Training probe shows strong negative gradient correlation (cos < -0.3)
- Dynamic weight system cannot effectively balance tasks
- Severe loss oscillations during training

### Q: Relationship with dynamic weights?
A: They are complementary:
- Dynamic weights adjust task importance
- Gradient conflict resolution optimizes gradient directions
- Can enable both simultaneously for best results

### Q: How to choose log_stats_every frequency?
A: Recommend setting to 1-2x probe_every to avoid excessive performance impact while monitoring conflict changes.

### Q: Is the performance overhead acceptable?
A: For complex physics models, gradient computation is relatively cheap. 2-3x gradient computation overhead is usually acceptable, especially if it significantly improves training stability.

## Implementation Details

### Architecture
- `grad_conflict_resolver.py`: Core algorithm implementations
- `train_jax.py`: Training step integration and task gradient separation
- `train_nnfe.py`: Configuration parsing and system initialization

### Extensibility
The system is designed to be pluggable. Adding new methods requires:
1. Implement new `method_xxx` function in `grad_conflict_resolver.py`
2. Add branch in `GradConflictResolver.resolve`
3. Add parameter documentation in configuration docs

For more technical details, refer to detailed comments in the source code.