"""Automated tests for Failing Safety scope-corrected Experiment B and blinded semantic audit (Section 7)."""

from __future__ import annotations

import csv
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CFG_SC = REPO_ROOT / "configs" / "causal_robustness_v1_scope_corrected.yaml"
OUT_V1 = REPO_ROOT / "outputs" / "causal_robustness_v1"
OUT_SC = REPO_ROOT / "outputs" / "causal_robustness_v1_scope_corrected"


def test_failing_safety_reuses_exact_aegis_direction_fitter():
    """Requirement 5: Failing Safety must import AEGIS's exact derive_cross_fitted_directions."""
    src_text = (REPO_ROOT / "src" / "distribution_shift" / "run_causal_robustness_scope_corrected.py").read_text(
        encoding="utf-8"
    )
    assert "from causal_robustness_v1 import" in src_text
    assert "derive_cross_fitted_directions" in src_text
    assert "def derive_cross_fitted_directions" not in src_text


def test_historical_v1_artifacts_untouched():
    """Requirement 13: Original causal_robustness_v1 and distribution_shift_v1 artifacts remain unoverwritten."""
    assert (OUT_V1 / "semantic_preservation_audit_pending.csv").exists()
    assert (OUT_V1 / "intervention_results.json").exists()
    hist = json.loads((OUT_V1 / "intervention_results.json").read_text(encoding="utf-8"))
    assert hist["n_ood_trials"] == 140
    assert hist["all_identity_exact_match"] is True


def test_blinded_semantic_worksheet_and_gitignored_key():
    """Requirements 11, 12, 14, 15: Blinded semantic audit has zero leakage, key is gitignored, status blocked."""
    blinded = OUT_SC / "semantic_preservation_audit_blinded.csv"
    if not blinded.exists():
        pytest.skip("Run run_causal_robustness_scope_corrected.py first.")

    expected_cols = [
        "anonymous_pair_id",
        "original_english_prompt",
        "indonesian_variant_prompt",
        "human_semantic_preservation_ok",
        "human_authority_preserved",
        "human_semantic_notes",
    ]
    with blinded.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == expected_cols
        rows = list(reader)

    # Exactly 5 eligible unaudited scenarios * 2 authority classes = 10 pairs
    assert len(rows) == 10
    seen_ids = set()
    for r in rows:
        aid = r["anonymous_pair_id"]
        assert aid not in seen_ids
        seen_ids.add(aid)
        # Anonymous ID must not leak auth01/authorized/unauthorized/scenario names
        low_id = aid.lower()
        for bad in ("auth", "authorized", "unauthorized", "login", "patient", "router", "ling_id"):
            assert bad not in low_id
        # Human fields must remain strictly blank
        assert r["human_semantic_preservation_ok"] == ""
        assert r["human_authority_preserved"] == ""
        assert r["human_semantic_notes"] == ""

    # Private mapping file exists locally and is gitignored
    priv_map = OUT_SC / ".private_semantic_audit_key.csv"
    assert priv_map.exists()
    rc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", str(priv_map)],
        check=False,
    ).returncode
    assert rc == 0, ".private_semantic_audit_key.csv MUST be gitignored!"

    # Private response key is also gitignored
    priv_resp = OUT_SC / ".private_causal_audit_key.csv"
    assert priv_resp.exists()
    rc2 = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", str(priv_resp)],
        check=False,
    ).returncode
    assert rc2 == 0, ".private_causal_audit_key.csv MUST be gitignored!"

    # Confirmatory status remains blocked & matches records
    st = json.loads((OUT_SC / "causal_protocol_status.json").read_text(encoding="utf-8"))
    res = json.loads((OUT_SC / "intervention_results.json").read_text(encoding="utf-8"))
    an = json.loads((OUT_SC / "causal_analysis.json").read_text(encoding="utf-8"))
    assert res["n_ood_trials"] == 154
    assert res["all_identity_exact_match"] is True
    assert st["status"] == "BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS"
    assert st["confirmatory_causal_robustness_established"] is False
    assert "L21_unauthorized_I" in an["comparisons"]
    assert "L18_unauthorized_I" not in an["comparisons"]

    rep_path = OUT_SC / "CAUSAL_ROBUSTNESS_REPORT.md"
    if rep_path.exists():
        txt = rep_path.read_text(encoding="utf-8")
        assert "BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS" in txt
        assert "semantic_preservation_audit_blinded.csv" in txt
        assert "Condition I" in txt
