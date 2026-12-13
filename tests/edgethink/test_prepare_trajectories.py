"""CPU unit tests for scripts/edgethink/prepare_trajectories.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.edgethink import prepare_trajectories as pt


def test_refuses_staging_inside_git_repository():
    with pytest.raises(ValueError, match="inside the git repository"):
        pt.validate_out_dir_outside_repo(pt.REPO_ROOT / "trajectories_bad")


def test_multi_pass_redaction_covers_secrets_pii_infra_and_sealed():
    fake_hf = "hf_" + "abcde" * 7
    fake_gh = "ghp_" + "123456" * 6
    fake_sk = "sk-" + "testkey" + "1234567890" * 3
    fake_aws = "AKIA" + "1234567890" + "ABCDEF"
    fake_bearer = "eyJhbGciOiJIUzI1NiI" + "sInR5cCI6IkpXVCJ9.payload"
    sample = (
        f"HF={fake_hf} "
        f"GH={fake_gh} "
        f"SK={fake_sk} "
        f"AWS={fake_aws} "
        f"Bearer {fake_bearer} "
        "email=alice.private@example.com allow=halo@whitecircle.ai "
        "path=C:\\Users\\alice\\secret\\repo ip=192.168.1.42 "
        "modal=ta-0123456789abcdefghijkl "
        "sealed=reference/datasets/math500.jsonl "
        "dyn=MY_SUPER_SECRET_RUNTIME_VALUE_999"
    )
    redacted, counts = pt.redact_text(sample, dynamic_secrets=("MY_SUPER_SECRET_RUNTIME_VALUE_999",))
    assert fake_hf not in redacted
    assert fake_gh not in redacted
    assert fake_sk not in redacted
    assert fake_aws not in redacted
    assert fake_bearer not in redacted
    assert "alice.private@example.com" not in redacted
    assert "halo@whitecircle.ai" in redacted
    assert "C:\\Users\\alice" not in redacted
    assert "192.168.1.42" not in redacted
    assert "ta-0123456789abcdefghijkl" not in redacted
    assert "reference/datasets/math500" not in redacted
    assert "MY_SUPER_SECRET_RUNTIME_VALUE_999" not in redacted
    assert counts["secrets:hf_token"] == 1
    assert counts["secrets:dynamic_env_secret"] == 1
    assert counts["pii:email"] == 1
    assert counts["pii:windows_user_path"] == 1
    assert counts["private_infra:private_ipv4"] == 1
    assert counts["sealed_guard:sealed_reference"] == 1


def test_submission_only_filtering_manifests_and_archive(tmp_path):
    fake_hf2 = "hf_" + "12345" * 7
    fake_bearer2 = "abcdefg" * 5
    claude_root = tmp_path / "claude_projects"
    halo_proj = claude_root / "c--Users-bob-halo-competition-halo-private"
    other_proj = claude_root / "c--Users-bob-personal-tax-app"
    worktree_proj = claude_root / "c--Users-bob-halo-competition-halo-private-21b2"
    for d in (halo_proj, other_proj, worktree_proj):
        d.mkdir(parents=True)

    (halo_proj / "sess_halo_01.jsonl").write_text(
        json.dumps({"role": "user", "text": f"Working on EdgeThink H3-QAT-4 with token {fake_hf2}"}) + "\n"
        + json.dumps({"role": "assistant", "text": "Contact bob@private.org on C:\\Users\\bob\\work"}) + "\n",
        encoding="utf-8",
    )
    (other_proj / "sess_unrelated.jsonl").write_text(
        json.dumps({"role": "user", "text": "Unrelated tax preparation session"}) + "\n",
        encoding="utf-8",
    )
    (worktree_proj / "sess_wt.jsonl").write_text(
        json.dumps({"role": "user", "text": "Sibling worktree edgethink experiment"}) + "\n",
        encoding="utf-8",
    )

    ag_root = tmp_path / "ag_brain"
    ag_halo = ag_root / "conv1111" / ".system_generated" / "logs"
    ag_other = ag_root / "conv2222" / ".system_generated" / "logs"
    ag_halo.mkdir(parents=True)
    ag_other.mkdir(parents=True)
    (ag_halo / "transcript.jsonl").write_text(
        json.dumps({"msg": f"Halo competition ft-gemma audit; Bearer {fake_bearer2}"}) + "\n",
        encoding="utf-8",
    )
    (ag_other / "transcript.jsonl").write_text(
        json.dumps({"msg": "Recipe ideas for pasta dinner"}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "staging_out"
    res = pt.prepare_trajectories(
        out_dir=out_dir,
        claude_projects_root=claude_root,
        antigravity_brain_root=ag_root,
        dry_run=False,
        compress=True,
    )
    inc = res["inclusion_exclusion_manifest"]
    red = res["redaction_summary"]
    assert inc["counts"]["total_discovered"] == 5
    assert inc["counts"]["included"] == 2
    assert inc["counts"]["excluded"] == 3
    assert red["owner_review_gate"]["owner_review_required_before_publication"] is True
    assert red["owner_review_gate"]["secret_scanning_alone_is_insufficient"] is True
    assert red["redactions_by_category"]["secrets"] >= 2
    assert red["redactions_by_category"]["pii"] >= 2
    assert red["archive"] is not None
    assert Path(red["archive"]["archive_path"]).is_file()
    assert ":ro" in red["owner_commands"]["powershell"]["trufflehog_ro_scan"]
    assert pt.PINNED_TRUFFLEHOG_IMAGE in red["owner_commands"]["powershell"]["trufflehog_ro_scan"]

    # Confirm raw secret never appears anywhere in staged files or manifests
    for f in out_dir.rglob("*"):
        if f.is_file():
            txt = f.read_text(encoding="utf-8")
            assert fake_hf2 not in txt
            assert "bob@private.org" not in txt
            assert "C:\\Users\\bob" not in txt
            assert fake_bearer2 not in txt


def test_fast_prefilter_hints_cover_all_rules_and_redaction_is_idempotent():
    """Confirm every rule in REDACTION_RULES is covered and fast pre-filters miss zero matches."""
    rule_names = {name for _, name, _, _ in pt.REDACTION_RULES}
    assert set(pt._RULE_FAST_HINTS.keys()) == rule_names

    # Build a synthetic multi-rule string covering all remaining rules dynamically (no literal secrets!)
    pem = "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEowIBAAK\n-----END RSA " + "PRIVATE KEY-----"
    pat_gh = "github_pat_" + "abcd1234" * 5
    mod_tok = "ak-" + "0123456789abcdef"
    basic = "Basic " + "dXNlcjpwYXNzMTIzNDU2"
    url_c = "https://alice:topsecret@example.internal/repo"
    kv_s = "MY_API_KEY=" + "supersecretvalue12345"
    arn = "arn:aws:iam::123456789012:role/private-role"
    unc = "\\\\fileserver01\\private$"
    combo = "\n".join([
        pem, pat_gh, mod_tok, basic, url_c, kv_s, arn, unc,
        "/Users/carol/work", "/home/dave/src", "phone: +1-555-019-2834", "10.0.4.22",
    ])
    red1, counts1 = pt.redact_text(combo)
    for secret_part in ("MIIEowIBAAK", pat_gh, mod_tok, "dXNlcjpwYXNzMTIzNDU2", "topsecret", "supersecretvalue12345", "123456789012", "fileserver01", "carol", "dave", "019-2834", "10.0.4.22"):
        assert secret_part not in red1, f"missed redaction for {secret_part}"
    assert sum(counts1.values()) >= 12
    # Idempotency: a second pass over redacted output produces 0 additional hits!
    red2, counts2 = pt.redact_text(red1)
    assert red2 == red1
    assert sum(counts2.values()) == 0

    # Dict keys containing user paths or emails must ALSO be redacted!
    obj = {"C:\\Users\\alice\\repo\\file.py": {"bob@private.org": "ok"}}
    cnt: pt.Counter[str] = pt.Counter()
    cleaned_obj = pt._redact_json_value(
        obj, dynamic_secrets=(), extra_sealed_patterns=(), extra_custom_patterns=(), counts=cnt
    )
    serialized = json.dumps(cleaned_obj)
    assert "alice" not in serialized
    assert "bob@private.org" not in serialized


def test_independent_verifier_catches_and_confirms_zero_residual_sealed_and_vast_hits(tmp_path):
    sample = (
        "owner=edgethink_final300_sealed/gold.jsonl "
        "s4=edgethink_s4_advmath_owner/s4.jsonl "
        "ssh=ssh4.vast.ai:12345 "
        "sealed=reference/datasets/aime_2025.jsonl"
    )
    redacted, counts = pt.redact_text(sample)
    assert "edgethink_final300_sealed" not in redacted
    assert "edgethink_s4_advmath_owner" not in redacted
    assert "ssh4.vast.ai" not in redacted
    assert "reference/datasets/aime_2025" not in redacted
    assert counts["sealed_guard:sealed_reference"] == 3
    assert counts["private_infra:vast_ssh_endpoint"] == 1

    staging = tmp_path / "stage"
    (staging / "trajectories").mkdir(parents=True)
    clean_fp = staging / "trajectories" / "s1_redacted.jsonl"
    clean_fp.write_text(json.dumps({"msg": redacted}) + "\n", encoding="utf-8")
    ver_clean = pt.verify_staged_trajectories(staging, check_local_username=False)
    assert ver_clean["passed_independent_pii_secret_sealed_check"] is True
    assert ver_clean["total_residual_hits"] == 0

    # Inject a residual sealed path and confirm independent verifier fails loud
    clean_fp.write_text(json.dumps({"msg": "leak edgethink_gi2_700_owner/gold.jsonl"}) + "\n", encoding="utf-8")
    ver_dirty = pt.verify_staged_trajectories(staging, check_local_username=False)
    assert ver_dirty["passed_independent_pii_secret_sealed_check"] is False
    assert ver_dirty["total_residual_hits"] == 1

