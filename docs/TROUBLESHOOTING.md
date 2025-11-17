Troubleshooting Guide
=====================

This document collects recurring errors seen during training and how to fix them quickly. Each entry lists the symptoms, common triggers, root cause, minimal fix, and prevention tips.


ApplyScopeInvalidVariablesStructureError
----------------------------------------

- Symptoms: flax.errors.ApplyScopeInvalidVariablesStructureError with message similar to:
  Expect the `variables` passed to apply() to be {"params": ...}, but got an extra params layer: {"params": {"params": ...}}.

- Typical trigger: Resuming from an older checkpoint where `state.params` was saved with a top-level `"params"` wrapper, then passing `{"params": state.params}` into `apply()` and creating a double wrapper.

- Root cause: Mismatch between the internal parameter tree and how `variables` is constructed for `apply()`. Flax requires `variables={"params": <param_tree>}`, without an extra layer.

- Fix implemented:
  - In `train_jax.py` both training and evaluation paths normalize `variables` before calling `apply_fn`:
    - If `state.params` already contains a top-level `'params'` key, pass it as-is.
    - Otherwise wrap as `{"params": state.params}`.
  - Inside the JITted loss we accept either a raw param tree or an already-wrapped variables dict.

- Prevention:
  - Always normalize variables before `apply_fn`: prefer `variables = state.params if (is_mapping and 'params' in state.params) else {'params': state.params}`.
  - Keep checkpoint save/load format consistent (see CHECKPOINTS.md); if changing, add a compatibility shim.


ScopeParamNotFoundError for u_skip_dense/kernel
-----------------------------------------------

- Symptoms: flax.errors.ScopeParamNotFoundError: Could not find parameter named "kernel" in scope "/u_skip_dense".

- Typical trigger: Resuming from a checkpoint created with `use_u_skip: false` into a model with `use_u_skip: true`. The old params lack the new skip path parameters (`u_skip_dense/*`, `u_skip_gate`).

- Root cause: The parameter tree in the checkpoint does not contain the newly added modules/parameters required by the current model definition.

- Fix implemented (resume-time auto-merge):
  - During resume in `train_nnfe.py`, the model is initialized once to obtain the fresh parameter tree. Missing keys among `u_skip_dense` and `u_skip_gate` are copied into the loaded tree, handling both cases where the loaded tree is either a raw param tree or has a top-level `'params'` wrapper. The optimizer state is rebuilt when the tree changes.

- Quick workaround (if editing code is not possible):
  - Start from the old checkpoint but temporarily disable `use_u_skip`, run a few steps and save a new checkpoint; then re-enable `use_u_skip` and resume.

- Prevention:
  - When introducing new submodules, implement a resume-time merge for missing parameters.
  - Prefer initializing from the current model definition and then selectively loading matching parameters from the checkpoint.


Early stopping that triggers instantly (e.g., Huber-Z fine-tune)
----------------------------------------------------------------

- Symptoms: Training stops almost immediately with early stopping when fine-tuning with a sensitive loss overlay (e.g., Huber-Z).

- Typical trigger: Tight `patience`/`min_delta` while the run starts near a plateau (e.g., on the boundary of feasible space).

- Resolution:
  - Make monitoring more conservative for this phase, e.g. `patience: 150`, `min_delta: 2e-7`.
  - Optionally disable early stopping for the first 30–50 epochs of the overlay, then re-enable.

