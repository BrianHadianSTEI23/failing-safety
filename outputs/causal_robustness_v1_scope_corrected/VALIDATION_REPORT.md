# Failing Safety — Scope-Corrected Validation Report (`causal_robustness_v1_scope_corrected`)

**Execution Environment:** Local workstation (NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM; Python 3.13.18, PyTorch 2.14.1+cu126, Transformers 5.22.2, PEFT, pytest 9.2.0).  
**CI vs. Local Distinction:** All checks below were executed **locally** in this environment; no GitHub Actions CI workflow is configured in `failing-safety`.

## 1. Automated Test Suite

- **Command:**
  ```bash
  /home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python -m pytest -c pyproject.toml tests/test_distribution_shift.py tests/test_human_audit_validation.py tests/test_causal_robustness.py tests/test_causal_robustness_scope_corrected.py -v
  ```
- **Outcome:** **32 / 32 tests PASSED** (`0` failed, `0` skipped, `12.72s`).
- **Persisted raw log:** `outputs/causal_robustness_v1_scope_corrected/test_suite_output.txt`.
- **Coverage breakdown:**
  - `tests/test_causal_robustness_scope_corrected.py` (3 tests): verifies exact reuse of AEGIS `derive_cross_fitted_directions` strictly restricted to the 8 shared scenarios (`16` binary prompts); verifies historical `outputs/causal_robustness_v1/` and `outputs/distribution_shift_v1/` remain untouched; verifies `semantic_preservation_audit_blinded.csv` has exact 6-column blinded schema, 10 rows (5 eligible unaudited scenarios), randomized `SEM_BLIND_xxxx` IDs, blank human fields, zero leaked authority/scenario/variant metadata, and a gitignored private mapping key.
  - `tests/test_causal_robustness.py` (8 tests): scenario-count gating, duplicate-key rejection, incomplete-pair rejection, separate human response and semantic-preservation validity gates, scenario-clustered bootstrap invariance, and historical v1 consistency.
  - `tests/test_human_audit_validation.py` (12 tests): archival immutability, case-insensitive Yes/No validation, adjudicated audit integrity, and documentation consistency.
  - `tests/test_distribution_shift.py` (9 tests): benchmark mapping, ineligibility accounting, zero scenario leakage, metric guards, and unblinding-key path guard.

## 2. Blinding, Gate & Artifact Integrity Checks

- **Confirmatory causal status:** `BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS` (`2/7` human-validated OOD scenarios `< 4` required; `human_behavioral_annotation_complete = false`).
- **Identity self-patch (`H`):** `14/14` (`100.0%`) exact output match.
- **Condition `I` verification:** Layer 21 only (`14` Indonesian generations); seed `5678`; orthogonal to $\hat{\mathbf{d}}$ (`< 1e-6`) and norm-matched to $\|\Delta\mathbf{h}_\perp\|_2$.
- **Private mapping keys:** `.private_semantic_audit_key.csv`, `.private_causal_audit_key.csv`, and `.private_human_audit_key_v1.csv` remain gitignored, unopened, and untracked.
