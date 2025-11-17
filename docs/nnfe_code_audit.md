# NNFE Code Inventory

Purpose: give a concise map of which parts of the repository currently depend on the `nnfe` package so the unrelated code can be isolated or removed confidently.

## How the inventory was produced

- Search scope: every text-like file under the repository root (Python, scripts, Markdown, YAML/TOML/JSON configs, etc.).
- Method: `rg -q "nnfe"` for quick checks and a Python helper to count, per top-level entry, how many files mention `nnfe`.
- Command (rerunnable):

  ```bash
  python docs/scripts/nnfe_inventory.py
  ```

  The helper prints a TSV with `entry / type / with_nnfe / no_nnfe`. (If you do not want to keep the script, inline the logic below and remove the file once finished.)

## High-level stats

- Files that reference `nnfe`: **100**
- Files with no direct `nnfe` reference: **108**
- Directories that mix both kinds: `configs`, `demos`, `docs`, `geom`, `nnfe`, `scripts`, `tests`, `tools`, `trial`

## Cleanly NNFE-linked entries (every scanned file mentions `nnfe`)

`EXPERIMENT_MANAGEMENT.md`, `HPC_USAGE.md`, `README.md`, `README_visualizer.md`, `__init__.py`, `compare_jax_numpy_lk.py`, `compare_jax_numpy_residual_loss.py`, `config.py`, `dynamic_weights.py`, `experiment_cli.py`, `experiment_manager.py`, `feb_util.py`, `geometry_volumes.py`, `infer_from_checkpoint.py`, `job_utils.sh`, `jobs.yaml.example`, `losses.py`, `losses_jax.py`, `models_jax.py`, `monitoring.py`, `physics_jax_native.py`, `profile_train.py`, `pyproject.toml`, `run_test.py`, `setup_remote_server.sh`, `submit_job.sh`, `submit_python.sh`, `surface_utils.py`, `t1.py`, `t1_lk.py`, `test_identical_conditions.py`, `test_jax_numpy_final_comparison.py`, `test_penalty_physics.py`, `train_jax.py`, `train_nnfe.py`, `volume_change_from_displacements.py`.

> These files can safely be considered part of the NNFE stack; nothing else references them.

## Entries with no NNFE references (candidates for archiving/removal)

`Makefile`, `boundary_conditions.py`, `data`, `experiments.db`, `explain_difference.py`, `final_jax_residual_fix.py`, `fix_jax_external_complete.py`, `fix_jax_external_forces.py`, `fix_jax_integration.py`, `grad_conflict_resolver.py`, `investigate_residual_algorithm.py`, `jax_lk_implementation.py`, `jax_residual_loss.py`, `loss_res.py`, `loss_res_lk.py`, `losses_jax_native.py`, `material_jax_orthotropic.py`, `nnfe_parsers.py`, `physics_jax.py`, `physics_jax_orthotropic.py`, `pure_jax_loss.py`, `requirements`, `shape_functions_jax.py`, `simple_jax_numpy_comparison.py`, `surface_data.py`, `test_exp_mgmt.py`, `test_jax_loss_final.py`, `test_lk_core_functions.py`, `train_adapter_native.py`, `utils.py`.  (Several previously unused helpers/tests in `scripts/`, `configs/`, `demos/`, `trial/`, and `tests/` have been deleted.)

> Files and directories listed here never mention `nnfe`; they are strong suspects for legacy or alternative pipelines. Audit/delete/move them first when trimming the repo.

## Mixed entries (counts to guide deeper cleanup)

| Entry | `nnfe` refs | no `nnfe` refs | Notes |
| --- | --- | --- | --- |
| `configs/` | 3 | 1 | Mostly NNFE configs, plus one generic template. |
| `demos/` | 2 | 1 | One legacy demo never invoking NNFE. |
| `docs/` | 9 | 0 | All remaining docs reference NNFE. |
| `geom/` | 1 | 1 | `geometry_volumes.py` references NNFE; other helpers do not. |
| `nnfe/` | 12 | 7 | Core package lives here, but a few utilities (e.g., logging helpers) never mention `nnfe`. Keep everything. |
| `scripts/` | 3 | 3 | Half aim at NNFE experiments; half are generic cluster helpers. |
| `tests/` | 11 | 12 | Split between NNFE and legacy finite-element validations. |
| `tools/` | 5 | 1 | Mostly NNFE monitoring tools; one general-purpose helper. |
| `trial/` | 17 | 7 | Many experiment artefacts import NNFE, but several archived notebooks/configs do not. |

### Suggested workflow to finish the cleanup

1. Start deleting or moving the entries listed in the “no NNFE references” section.
2. For each mixed directory, open the handful of “no NNFE” files (counts above) and either delete or relocate them. The `rg -l "nnfe" dir` command will highlight the ones that still belong.
3. When removing directories, update `pyproject.toml`, `Makefile`, and `scripts` to strip references to the deleted modules to avoid import failures.
