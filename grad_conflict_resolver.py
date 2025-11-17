# grad_conflict_resolver.py
"""
Pluggable gradient conflict resolution for multi-task learning in JAX.
Supports PCGrad, GradVac, MGDA-FW, CAGrad-simplified, and more.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional, List
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import itertools
import math
import random

PyTree = Any

# ---------------------------
# Utilities: pytree <-> vector
# ---------------------------
def pytree_to_vec(tree: PyTree):
    flat, unravel = ravel_pytree(tree)
    return flat, unravel

def vec_dot(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return jnp.dot(a, b)

def safe_norm(x: jnp.ndarray, eps: float = 1e-12) -> jnp.ndarray:
    return jnp.sqrt(jnp.maximum(jnp.sum(x * x), eps))

def cos_sim(a: jnp.ndarray, b: jnp.ndarray, eps: float = 1e-12) -> jnp.ndarray:
    return vec_dot(a, b) / (safe_norm(a, eps) * safe_norm(b, eps))

# ---------------------------
# Statistics: cos/sign matrix (compatible with existing logs)
# ---------------------------
def pairwise_stats(vs: Dict[str, jnp.ndarray]) -> Dict[str, Any]:
    keys = list(vs.keys())
    cos = {}
    sign_pos = {}
    for i, j in itertools.combinations(keys, 2):
        vi, vj = vs[i], vs[j]
        cij = float(cos_sim(vi, vj))
        cos[(i, j)] = cij
        # Fraction of coordinates with positive product (alignment ratio)
        try:
            frac = float(jnp.mean((vi * vj) > 0))
        except Exception:
            frac = float(vec_dot(vi, vj) > 0.0)
        sign_pos[(i, j)] = frac
    return {"cos": cos, "sign_pos": sign_pos}

# ---------------------------
# Method: None (simple weighted average)
# ---------------------------
def method_none(task_vecs: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Simple average: can be modified to use configurable weights"""
    stacked = jnp.stack([v for v in task_vecs.values()], axis=0)
    return jnp.mean(stacked, axis=0)

# ---------------------------
# Method: PCGrad
# ---------------------------
def method_pcgrad(task_vecs: Dict[str, jnp.ndarray],
                  pair_shuffle: bool = True,
                  rng_key: Optional[int] = None) -> jnp.ndarray:
    """PCGrad: Project conflicting gradients to remove negative interference"""
    keys = list(task_vecs.keys())
    vecs = {k: task_vecs[k].copy() for k in keys}

    order = list(keys)
    if pair_shuffle:
        random.Random(rng_key).shuffle(order)

    for i_idx in range(len(order)):
        for j_idx in range(len(order)):
            if i_idx == j_idx: continue
            i, j = order[i_idx], order[j_idx]
            gi, gj = vecs[i], vecs[j]
            dot = vec_dot(gi, gj)
            if float(dot) < 0.0:
                # Project to remove conflict
                denom = jnp.maximum(vec_dot(gj, gj), 1e-12)
                vecs[i] = gi - (dot / denom) * gj

    merged = jnp.mean(jnp.stack(list(vecs.values()), axis=0), axis=0)
    return merged

# ---------------------------
# Method: GradVac ("soft PCGrad")
# beta=1 equivalent to PCGrad single projection; beta<1 only removes partial conflict
# ---------------------------
def method_gradvac(task_vecs: Dict[str, jnp.ndarray], beta: float = 0.5) -> jnp.ndarray:
    """GradVac: Softer version of PCGrad with controllable conflict removal intensity"""
    keys = list(task_vecs.keys())
    vecs = {k: task_vecs[k].copy() for k in keys}

    for i, j in itertools.permutations(keys, 2):
        gi, gj = vecs[i], vecs[j]
        dot = vec_dot(gi, gj)
        if float(dot) < 0.0:
            denom = jnp.maximum(vec_dot(gj, gj), 1e-12)
            vecs[i] = gi - beta * (dot / denom) * gj

    merged = jnp.mean(jnp.stack(list(vecs.values()), axis=0), axis=0)
    return merged

# ---------------------------
# Method: MGDA - Frank-Wolfe (minimize ||G w||^2 on simplex)
# Based on MGDA/PCGrad family, finds compromise direction where all tasks descend
# ---------------------------
def project_to_simplex(w: jnp.ndarray) -> jnp.ndarray:
    """Euclidean projection onto simplex {w>=0, sum w = 1}"""
    u = jnp.sort(w)[::-1]
    cssv = jnp.cumsum(u)
    rho = jnp.max(jnp.nonzero(u * jnp.arange(1, u.shape[0] + 1) > (cssv - 1.0), size=1)[0])
    theta = (cssv[rho] - 1.0) / (rho + 1)
    w_proj = jnp.maximum(w - theta, 0.0)
    return w_proj

def method_mgda_fw(task_vecs: Dict[str, jnp.ndarray], iters: int = 20, tol: float = 1e-8) -> jnp.ndarray:
    """MGDA with Frank-Wolfe: Find Pareto-optimal task weighting"""
    vec_list = [task_vecs[k] for k in task_vecs]
    G = jnp.stack(vec_list, axis=1)  # shape: [D, T]
    T = G.shape[1]
    # Initialize uniform weights
    w = jnp.ones((T,)) / T

    for _ in range(iters):
        g = G @ w                    # current composite gradient
        grad_w = 2.0 * (G.T @ g)     # gradient w.r.t. w: ∂||G w||^2 / ∂w = 2 G^T G w = 2 G^T g

        # Linear subproblem: min_s <grad_w, s> s.t. s in simplex
        # Optimal s concentrates mass on coordinate with smallest grad_w
        s = jnp.zeros_like(w)
        idx = jnp.argmin(grad_w)
        s = s.at[idx].set(1.0)

        # FW step size (standard: 2/(k+2) or line search, here fixed 0.2 for simplicity)
        gamma = 0.2

        w_new = (1 - gamma) * w + gamma * s
        w_new = project_to_simplex(w_new)
        if jnp.linalg.norm(w_new - w) < tol:
            w = w_new
            break
        w = w_new

    merged = G @ w
    return merged

# ---------------------------
# Method: CAGrad simplified (stable approximation)
# Idea: minimize ||G w||^2 + gamma * ||w - 1/T||^2, s.t. w in simplex
# Uses projected gradient descent approximation
# ---------------------------
def method_cagrad_simplified(task_vecs: Dict[str, jnp.ndarray], gamma: float = 0.05, steps: int = 30, lr: float = 0.2) -> jnp.ndarray:
    """CAGrad simplified: Balance minimal norm with uniform weighting regularization"""
    vec_list = [task_vecs[k] for k in task_vecs]
    G = jnp.stack(vec_list, axis=1)  # [D, T]
    T = G.shape[1]
    w = jnp.ones((T,)) / T
    w0 = w

    for _ in range(steps):
        g = G @ w
        grad_w = 2.0 * (G.T @ g) + 2.0 * gamma * (w - w0)
        w = w - lr * grad_w
        w = project_to_simplex(w)

    merged = G @ w
    return merged

# ---------------------------
# Resolver configuration and main class
# ---------------------------
@dataclass
class ResolverConfig:
    method: str = "none"
    log_stats_every: Optional[int] = None
    params: Dict[str, Any] = None

class GradConflictResolver:
    """Main gradient conflict resolver with pluggable methods"""
    
    def __init__(self, cfg: ResolverConfig):
        self.cfg = cfg

    @staticmethod
    def from_config(cfg_dict: Dict[str, Any]) -> "GradConflictResolver":
        """Create resolver from config dictionary"""
        method = cfg_dict.get("method", "none")
        log_stats_every = cfg_dict.get("log_stats_every", None)
        params = cfg_dict.get("params", {}) or {}
        return GradConflictResolver(ResolverConfig(method=method, log_stats_every=log_stats_every, params=params))

    def resolve(self,
                grads_by_task: Dict[str, PyTree],
                params: PyTree,
                step_idx: Optional[int] = None
                ) -> Tuple[PyTree, Optional[Dict[str, Any]]]:
        """
        Resolve gradient conflicts and return merged gradient with optional statistics
        
        Args:
            grads_by_task: Dictionary mapping task names to gradient pytrees
            params: Model parameters pytree (unused but kept for interface compatibility)
            step_idx: Current step index for logging statistics
            
        Returns:
            merged_grad: Conflict-resolved gradient pytree
            stats: Optional statistics dictionary for logging
        """
        # Flatten gradients to vectors
        flat = {}
        unravel = None
        for k, g in grads_by_task.items():
            v, unravel = pytree_to_vec(g) if unravel is None else (pytree_to_vec(g)[0], unravel)
            flat[k] = v

        # Apply conflict resolution method
        method = self.cfg.method.lower()
        p = self.cfg.params.get(method, {}) if self.cfg.params else {}

        if method == "none":
            merged_vec = method_none(flat)
        elif method == "pcgrad":
            merged_vec = method_pcgrad(flat, pair_shuffle=bool(p.get("pair_shuffle", True)))
        elif method == "gradvac":
            merged_vec = method_gradvac(flat, beta=float(p.get("beta", 0.5)))
        elif method == "mgda_fw":
            merged_vec = method_mgda_fw(flat, iters=int(p.get("iters", 20)), tol=float(p.get("tol", 1e-8)))
        elif method == "cagrad_simplified":
            merged_vec = method_cagrad_simplified(flat, gamma=float(p.get("gamma", 0.05)))
        elif method == "nash_mtl":
            raise NotImplementedError("Nash-MTL requires heavier solver/second-order info, suggest future extension.")
        else:
            raise ValueError(f"Unknown grad conflict method: {self.cfg.method}")

        # Unflatten back to pytree
        merged_grad = unravel(merged_vec)

        # Compute statistics (optional)
        stats = None
        if self.cfg.log_stats_every is not None and step_idx is not None:
            if (step_idx % int(self.cfg.log_stats_every)) == 0:
                # Statistics based on original task gradients
                raw_stats = pairwise_stats(flat)
                # Also compute merged vs each task cos/sign
                merged_stats = {
                    f"cos(merged,{k})": float(cos_sim(merged_vec, v))
                    for k, v in flat.items()
                }
                stats = {"pairwise": raw_stats, "merged": merged_stats}

        return merged_grad, stats

# ---------------------------
# Utility functions for integration
# ---------------------------
def format_conflict_stats(stats: Dict[str, Any]) -> str:
    """Format statistics for logging in a format compatible with existing logs"""
    if stats is None:
        return ""
    
    lines = []
    
    # Pairwise statistics
    if "pairwise" in stats:
        pairwise = stats["pairwise"]
        cos_items = []
        sign_items = []
        
        for (i, j), cos_val in pairwise["cos"].items():
            cos_items.append(f"cos({i},{j})={cos_val:.2f}")
            sign_val = pairwise["sign_pos"][(i, j)]
            sign_items.append(f"sign+({i}·{j})={sign_val:.2f}")
        
        lines.append("Pairwise: " + " | ".join(cos_items))
        lines.append("SignPos: " + " | ".join(sign_items))
    
    # Merged statistics  
    if "merged" in stats:
        merged_items = [f"{k}={v:.2f}" for k, v in stats["merged"].items()]
        lines.append("Merged: " + " | ".join(merged_items))
    
    return " | ".join(lines)
