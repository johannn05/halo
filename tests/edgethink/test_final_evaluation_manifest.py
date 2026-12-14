"""CPU validation tests for configs/edgethink/final_evaluation_manifest.json."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "configs" / "edgethink" / "final_evaluation_manifest.json"


def test_final_evaluation_manifest_schema_and_outcome_parity():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    g1_cfg = yaml.safe_load((REPO_ROOT / "configs" / "edgethink" / "wave_g_g1_curated.yaml").read_text(encoding="utf-8"))
    plan = json.loads((REPO_ROOT / "configs" / "edgethink" / "wave_g_training_plan.json").read_text(encoding="utf-8"))
    sub = yaml.safe_load((REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))

    assert manifest["competition"]["track"] == sub["track"] == "ft-gemma"
    assert manifest["competition"]["base_commit"] == sub["base_commit"]
    assert manifest["competition"]["final_review_flag"] is False
    assert sub["final_review"] is False

    # Outcome A (H3-QAT-4) hash consistency
    oa = manifest["outcomes"]["outcome_a_h3_qat_4_flagship"]["checkpoint"]
    assert oa["serialized_model_safetensors_bytes"] == 5_914_469_108
    assert oa["served_decoder_linear_sha256"] == g1_cfg["wave_g"]["step0_fake_quant_sha256"]
    assert oa["decoder_master_sha256"] == g1_cfg["wave_g"]["start_master_sha256"]
    assert oa["affine_params_sha256"] == g1_cfg["wave_g"]["affine_params_sha256"]

    # Outcome B (G1 v4) hash consistency (and v3 preservation)
    assert plan["curated_v3"]["contamination_gate"]["status"] == "PASSED"
    ob = manifest["outcomes"]["outcome_b_g1_curated_flagship"]["checkpoint"]["training_dataset"]
    assert ob["dataset_sha256"] == g1_cfg["wave_g"]["dataset_sha256"] == plan["curated_v4"]["dataset_sha256"]
    assert ob["contamination_gate_status"] == "PASSED"
    assert ob["contamination_report_sha256"] == plan["curated_v4"]["contamination_gate"]["report_sha256"]
    assert ob["rows"] == 1200 and ob["steps"] == 150 and ob["supervised_tokens"] == 1_193_371

    # Command compliance rules (AGENTS.md)
    cmds = manifest["competition_submission_commands"]
    for key in ("run_command_template", "finetune_eval_command_template"):
        cmd = cmds[key]
        assert cmd.startswith(("python ", "python3 "))
        assert "--report_to=none" in cmd
        assert "/tmp/" in cmd
        assert "HF_TOKEN" not in cmd and "BASETEN_API_KEY" not in cmd
