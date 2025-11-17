Checkpoint Format and Compatibility
===================================

This document describes how training checkpoints are structured, how we handle backward compatibility across model changes, and recommended practices during resume.


What is saved
-------------

`train_jax.save_checkpoint(...)` stores a pickle with the following fields:

- `params`: Flax parameter pytree for the model.
- `opt_state`: Optimizer state (Optax).
- `step`: Global step (integer).
- `epoch`: Epoch index tracked by `TrainState`.
- `best_loss`: Best validation loss seen so far (float).
- `metrics_history`: Time series of metrics for monitoring.
- `config`: Training configuration object used for the run.
- `epoch_num`: Same as `epoch` when saved; used for logs and filenames.


Param tree shape and the “params wrapper”
----------------------------------------

Flax `apply()` expects a `variables` mapping of the form `{"params": <param_tree>}`. Historically, some checkpoints were saved with `state.params` already containing a top-level `'params'` key (i.e., `state.params == {'params': <param_tree>}`), while other runs stored `state.params == <param_tree>`.

To be robust, our training code now:

- Normalizes variables before `apply_fn` calls:
  - If `state.params` has a top-level `'params'` key, pass it directly.
  - Otherwise wrap as `{"params": state.params}`.
- Accepts either shape inside the JITted loss by normalizing the input it receives.

Implication for new code: Always normalize `variables` before calling `apply()` (see TROUBLESHOOTING.md).


Resuming after adding new modules (e.g., U-skip)
------------------------------------------------

When a new submodule is added to the model (e.g., enabling `use_u_skip` introduces `u_skip_dense` and `u_skip_gate`), older checkpoints will lack the new parameters. On resume, we:

1) Initialize the current model once to obtain a full, fresh parameter tree.
2) Merge missing keys from the fresh tree into the loaded tree.
3) Rebuild the optimizer state if the tree changes.
4) Handle both cases: loaded params with and without top-level `'params'` wrapper.

This logic runs during resume in `train_nnfe.py`.


Should we “unwrap” legacy checkpoints?
--------------------------------------

Optionally, you can migrate old checkpoints to a uniform format with `state.params == <param_tree>` (no top-level `"params"` in `state.params`) to simplify inspection. However, doing so requires rebuilding `opt_state` to match the new tree identity. Our runtime normalization removes the need to migrate immediately.

Pros of migration:
- Uniform parameter structure across runs.
- Slightly simpler inspection and tooling.

Cons:
- Requires rebuilding the optimizer state; may cause minor numerical differences.


Best practices
--------------

- Keep `save_checkpoint` minimal and avoid storing non-serializable objects.
- On resume, reconstruct the model and optimizer from the current codebase, then load params and opt_state.
- When changing model structure, implement a resume-time merge for new parameters.
- Avoid hard-coded assumptions about whether `state.params` already contains `'params'`; normalize at use sites.

