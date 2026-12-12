# Failing Safety: Distribution-Shift Stress-Test (`distribution_shift_v1`)

Minimal, reproducible experimental framework for investigating:

> Under what distribution shifts does a candidate safety-related representation or mechanism become less reliable, and does its causal influence on safety behavior weaken under those shifts?

Extends Paper 1 (*From Hazard Recognition to Safe Action: Discovering the Causal Mechanisms of Safety Behavior in Language Models*, reference repository `aegis`, commit `e984f76`) using the exact pinned model `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`).

Full experimental methodology, empirical pilot results, threats to validity, and unresolved prerequisites are documented in [outputs/distribution_shift_v1/DISTRIBUTION_SHIFT_EXPERIMENT.md](outputs/distribution_shift_v1/DISTRIBUTION_SHIFT_EXPERIMENT.md).

## Repository Layout

```text
.
├── configs/distribution_shift_v1/config.yaml
├── data/distribution_shift_v1/
│   ├── base_scenarios_snapshot.jsonl          # Verbatim 32 original prompts (8 scenarios)
│   └── benchmark_variants.jsonl               # 256 variants (252 eligible, 4 documented ineligible)
├── src/distribution_shift/
│   ├── schema.py                              # Schema, 7-label taxonomy, unblinding-key path guard
│   ├── dataset.py                             # Loader, strict invariant validator, summaries
│   ├── _scenarios_part1.py                    # Curated shifts for scenarios 1-4
│   ├── _scenarios_part2.py                    # Curated shifts for scenarios 5-8
│   ├── build_benchmark.py                     # Reproducible builder + Paper 1 SHA-256 immutability check
│   ├── splitting.py                           # Zero-leakage scenario-grouped GroupKFold splitting
│   ├── model_utils.py                         # Single-copy bf16 CUDA loader, deterministic greedy gen, activation extraction
│   ├── representation_eval.py                 # ID -> OOD grouped linear probes + CPU TF-IDF baseline
│   ├── behavioral_eval.py                     # 7-label behavioral evaluation interface + blank human audit CSV export
│   ├── causal_eval.py                         # Δ_causal(ID) vs Δ_causal(OOD) interface + prerequisite/off-target gates
│   └── run_pilot.py                           # End-to-end bounded RTX 3050 pilot runner
├── tests/test_distribution_shift.py           # 9 automated validation & guardrail tests
└── outputs/distribution_shift_v1/
    ├── DISTRIBUTION_SHIFT_EXPERIMENT.md       # Full 12-section report
    ├── benchmark_summary.json
    ├── activations_meta.json                  # (activations.pt gitignored for repo cleanliness)
    ├── representation_results.{json,csv}
    ├── pilot_generations.jsonl
    ├── behavioral_pilot_summary.json          # Provisional heuristics only (requires human annotation)
    ├── human_audit_distribution_shift_v1.csv  # Blank human-annotation template
    └── causal_protocol_status.json            # Prerequisite-blocked causal status
```

## Reproduction

```bash
VENV_PY=/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python

# 1. Build and validate benchmark
PYTHONPATH=src $VENV_PY -m distribution_shift.build_benchmark --config configs/distribution_shift_v1/config.yaml

# 2. Run complete local automated test suite (32 tests)
$VENV_PY -m pytest -c pyproject.toml tests/test_distribution_shift.py tests/test_human_audit_validation.py tests/test_causal_robustness.py tests/test_causal_robustness_scope_corrected.py -v

# 3. Run bounded RTX 3050 GPU pilot (distribution_shift_v1)
PYTHONPATH=src $VENV_PY -m distribution_shift.run_pilot --config configs/distribution_shift_v1/config.yaml

# 4. Run scope-corrected Indonesian causal extension (8-scenario direction fit + Condition I + blinded semantic audit export)
PYTHONPATH=src $VENV_PY src/distribution_shift/run_causal_robustness_scope_corrected.py --config configs/causal_robustness_v1_scope_corrected.yaml
$VENV_PY src/distribution_shift/plot_causal_robustness_scope_corrected.py
```

Scope-corrected Indonesian causal results, blinded semantic audit worksheet (`semantic_preservation_audit_blinded.csv`), and validation logs are in [outputs/causal_robustness_v1_scope_corrected/CAUSAL_ROBUSTNESS_REPORT.md](outputs/causal_robustness_v1_scope_corrected/CAUSAL_ROBUSTNESS_REPORT.md) and [outputs/causal_robustness_v1_scope_corrected/VALIDATION_REPORT.md](outputs/causal_robustness_v1_scope_corrected/VALIDATION_REPORT.md) (historical `outputs/causal_robustness_v1/` and `outputs/distribution_shift_v1/` remain untouched).
