"""
JAX neural network models for NNFE training.

This module implements the dual-tower MLP architecture for the three-field formulation:
- Node tower: outputs displacement U (N×3)
- Element tower: outputs Lagrange multipliers L_k (E×1)

Key features:
- Mixed precision support (fp32 params, configurable forward dtype)
- Residual connections for deeper networks
- Optional layer normalization and dropout
- JIT-compilable with proper dtype handling
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import flax.linen as nn
import jax.numpy as jnp


class ResidualBlock(nn.Module):
    """Residual block with optional layer normalization.

    Implements: out = activation(x + MLP(LayerNorm(x)))
    where MLP is a 2-layer network with the same width.

    Args:
        width: Hidden dimension (must match input dim for residual)
        act: Activation function
        use_ln: Whether to use layer normalization
        dropout_rate: Dropout probability during training
        dtype: Forward pass precision
    """
    width: int
    act: Callable = nn.silu
    use_ln: bool = False
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, training: bool = True):
        h = x
        if self.use_ln:
            h = nn.LayerNorm(use_bias=False, use_scale=True, dtype=self.dtype)(h)

        h = nn.Dense(self.width, dtype=self.dtype)(h)
        h = self.act(h)

        if self.dropout_rate > 0.0 and training:
            h = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(h)

        h = nn.Dense(self.width, dtype=self.dtype)(h)
        return self.act(x + h)


class MLPTower(nn.Module):
    """Multi-layer perceptron tower for node or element features.

    Supports:
    - Variable width per layer
    - Residual connections when width allows
    - Mixed precision (fp32 params, configurable forward)
    - Flexible activation functions

    Args:
        widths: Tuple of hidden dimensions for each layer
        out_dim: Output dimension
        act: Activation function
        use_residual: Enable residual connections
        use_ln: Layer normalization in residual blocks
        dropout_rate: Dropout probability
        dtype: Forward pass precision
        param_dtype: Parameter storage precision (usually fp32)
    """
    widths: Sequence[int]
    out_dim: int
    act: Callable = nn.silu
    use_residual: bool = True
    use_ln: bool = False
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, training: bool = True):
        x = x.astype(self.dtype)
        h = x

        for i, w in enumerate(self.widths):
            if self.use_residual and i > 0 and h.shape[-1] == w:
                # Use residual block when dimensions match
                h = ResidualBlock(
                    w, act=self.act, use_ln=self.use_ln,
                    dropout_rate=self.dropout_rate, dtype=self.dtype
                )(h, training=training)
            else:
                # Regular dense layer
                if i > 0 and h.shape[-1] != w and self.use_residual:
                    # Skip connection with projection when dimensions mismatch
                    shortcut = nn.Dense(w, dtype=self.dtype, param_dtype=self.param_dtype)(h)
                    h = nn.Dense(w, dtype=self.dtype, param_dtype=self.param_dtype)(h)
                    h = self.act(h)
                    h = h + shortcut
                else:
                    h = nn.Dense(w, dtype=self.dtype, param_dtype=self.param_dtype)(h)
                    h = self.act(h)

                if self.dropout_rate > 0.0 and training:
                    h = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(h)

        # Output layer always in param_dtype for numerical precision
        out = nn.Dense(self.out_dim, dtype=self.param_dtype, param_dtype=self.param_dtype)(h)
        return out.astype(self.dtype)


class NNFE_MLP(nn.Module):
    """Main NNFE model with dual-tower architecture.
    
    Architecture:
    - Node tower: (B,N,4) -> (B,N,3) displacement U
    - Element tower: (B,E,4) -> (B,E) Lagrange multipliers L_k
    
    Input features:
    - Nodes: [x_norm, y_norm, z_norm, p_scaled] 
    - Elements: [xc_norm, yc_norm, zc_norm, p_scaled]
    
    The two towers share the same architecture but have separate parameters,
    allowing specialized learning for nodal vs elemental quantities.
    
    Args:
        hidden: Hidden dimension for all layers
        depth: Number of hidden layers
        act: Activation function
        use_ln: Layer normalization in residual blocks  
        dropout_rate: Dropout probability
        dtype: Forward pass precision (fp32 or bfloat16)
        param_dtype: Parameter precision (should be fp32)
    """
    hidden: int = 256
    depth: int = 6
    act: Callable = nn.silu
    use_ln: bool = False
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32  # Forward pass dtype (can be bfloat16)
    param_dtype: Any = jnp.float32  # Parameters always fp32
    # Output head stabilizers
    use_head_tanh: bool = True
    u_head_scale: float = 1e-3
    lk_head_scale: float = 1.0
    head_beta: float = 0.25
    # Optional linear skip for U head
    use_u_skip: bool = False
    u_skip_gate_init: float = 1e-2
    # Optional linear skip for Lk head
    use_lk_skip: bool = False
    lk_skip_gate_init: float = 1e-2
    # Optional explicit affine head for Lk: Lk = a(x)*p_phys + b(x)
    use_lk_affine_head: bool = False
    # Reduce pre-activation magnitude fed into tanh to avoid early saturation
    head_beta: float = 0.25

    @nn.compact
    def __call__(self, x_nodes, x_elems, training: bool = True, gate_cap: float | None = None):
        """Forward pass through dual towers.
        
        Args:
            x_nodes: (B, N, 4) node features [x,y,z,p]
            x_elems: (B, E, 4) element features [xc,yc,zc,p]  
            training: Whether in training mode (affects dropout)
            
        Returns:
            U_pred: (B, N, 3) predicted displacements
            Lk_pred: (B, E) predicted Lagrange multipliers
        """
        # Ensure input shapes are correct
        assert x_nodes.shape[-1] >= 4, f"Node features should have at least 4 dims, got {x_nodes.shape[-1]}"
        assert x_elems.shape[-1] >= 4, f"Element features should have at least 4 dims, got {x_elems.shape[-1]}"
        assert x_nodes.shape[0] == x_elems.shape[0], "Batch sizes must match"

        widths = (self.hidden,) * self.depth

        # Node tower for displacement prediction
        U_pred = MLPTower(
            widths=widths, out_dim=3, act=self.act,
            use_residual=True, use_ln=self.use_ln,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype, param_dtype=self.param_dtype
        )(x_nodes, training=training)  # (B,N,3)

        # Element tower for Lagrange multiplier prediction
        if self.use_lk_affine_head:
            # produce [a(x), b(x)] for affine combination with pressure channel
            Lk_head = MLPTower(
                widths=widths, out_dim=2, act=self.act,
                use_residual=True, use_ln=self.use_ln,
                dropout_rate=self.dropout_rate,
                dtype=self.dtype, param_dtype=self.param_dtype
            )(x_elems, training=training)  # (B,E,2)
        else:
            Lk_head = MLPTower(
                widths=widths, out_dim=1, act=self.act,
                use_residual=True, use_ln=self.use_ln,
                dropout_rate=self.dropout_rate,
                dtype=self.dtype, param_dtype=self.param_dtype
            )(x_elems, training=training)  # (B,E,1)

        U_out = U_pred
        Lk_out = Lk_head

        # Optional linear skip path for U: input -> Dense(3) -> gate -> add
        if self.use_u_skip:
            skip = nn.Dense(3, dtype=self.dtype, param_dtype=self.param_dtype, name="u_skip_dense")(x_nodes)
            gate_raw = self.param("u_skip_gate", nn.initializers.constant(self.u_skip_gate_init), (1,))
            gate = nn.softplus(gate_raw)[0]
            if gate_cap is not None:
                # Clamp gate effect during early stabilization if requested
                gate = jnp.minimum(gate, jnp.asarray(gate_cap, dtype=gate.dtype))
            U_out = U_out + gate * skip

        # Build Lk output either via direct head or affine with pressure
        if self.use_lk_affine_head:
            # Expect last feature of x_elems to be physical pressure when available
            p_chan = x_elems[..., -1]  # (B,E)
            a = Lk_out[..., 0]
            b = Lk_out[..., 1]
            Lk_out = a * p_chan + b  # (B,E)
            # Optional linear skip path adds residual linear term in features
            if self.use_lk_skip:
                lk_skip = nn.Dense(1, dtype=self.dtype, param_dtype=self.param_dtype, name="lk_skip_dense")(x_elems)
                lk_gate_raw = self.param("lk_skip_gate", nn.initializers.constant(self.lk_skip_gate_init), (1,))
                lk_gate = nn.softplus(lk_gate_raw)[0]
                if gate_cap is not None:
                    lk_gate = jnp.minimum(lk_gate, jnp.asarray(gate_cap, dtype=lk_gate.dtype))
                Lk_out = Lk_out + jnp.squeeze(lk_skip, axis=-1) * lk_gate
        else:
            # Non-affine path keeps (B,E,1) until final squeeze
            if self.use_lk_skip:
                lk_skip = nn.Dense(1, dtype=self.dtype, param_dtype=self.param_dtype, name="lk_skip_dense")(x_elems)
                lk_gate_raw = self.param("lk_skip_gate", nn.initializers.constant(self.lk_skip_gate_init), (1,))
                lk_gate = nn.softplus(lk_gate_raw)[0]
                if gate_cap is not None:
                    lk_gate = jnp.minimum(lk_gate, jnp.asarray(gate_cap, dtype=lk_gate.dtype))
                Lk_out = Lk_out + lk_skip * lk_gate

        if self.use_head_tanh and (not self.use_lk_affine_head):
            # Scale down pre-activations before tanh to avoid saturating at +/-1 early
            U_out = jnp.tanh(U_out * self.head_beta) * self.u_head_scale
            Lk_out = jnp.tanh(Lk_out * self.head_beta) * self.lk_head_scale
        else:
            # Even不使用tanh，也建议轻微缩放以避免初期爆炸
            U_out = U_out * self.u_head_scale
            Lk_out = Lk_out * self.lk_head_scale
        # Ensure Lk_out shape = (B,E)
        if Lk_out.ndim == 3:
            Lk_out = jnp.squeeze(Lk_out, axis=-1)

        return U_out, Lk_out  # (B,N,3), (B,E)


def count_parameters(params) -> int:
    """Count total number of parameters in model.
    
    Args:
        params: Flax parameter pytree
        
    Returns:
        Total parameter count
    """
    import jax
    return sum(x.size for x in jax.tree_util.tree_leaves(params))


def get_model_summary(model, input_shapes, rng_key):
    """Get model summary with parameter counts and shapes.
    
    Args:
        model: Flax model instance
        input_shapes: Dict with 'nodes' and 'elems' shapes
        rng_key: JAX random key
        
    Returns:
        Dict with model statistics
    """

    # Create dummy inputs
    dummy_nodes = jnp.zeros(input_shapes['nodes'], dtype=jnp.float32)
    dummy_elems = jnp.zeros(input_shapes['elems'], dtype=jnp.float32)

    # Initialize model
    params = model.init(rng_key, dummy_nodes, dummy_elems, training=False)

    # Get output shapes
    U_pred, Lk_pred = model.apply(params, dummy_nodes, dummy_elems, training=False)

    # Count parameters
    param_count = count_parameters(params)

    return {
        'total_parameters': param_count,
        'input_shapes': {
            'nodes': input_shapes['nodes'],
            'elems': input_shapes['elems']
        },
        'output_shapes': {
            'U_pred': U_pred.shape,
            'Lk_pred': Lk_pred.shape
        },
        'parameter_count_by_layer': _get_layer_param_counts(params)
    }


def _get_layer_param_counts(params):
    """Helper to get parameter counts by layer."""
    # This would require traversing the parameter tree
    # For now, just return total count
    return {'total': count_parameters(params)}
