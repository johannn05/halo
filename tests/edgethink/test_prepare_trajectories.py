"""CPU unit tests for scripts/edgethink/prepare_trajectories.py."""

from __future__ import annotations

import json
import sqlite3
import tarfile
from pathlib import Path

import pytest

from scripts.edgethink import prepare_trajectories as pt


def _create_ag_db(db_path: Path, rows: list[tuple[str, str, str, str]]) -> None:
    """Create a minimal Antigravity conversation_summaries.db for testing.

    Each row is (conversation_id, workspace_uris_json, parent_conversation_id, project_id).
    """
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE conversation_summaries ("
        "conversation_id TEXT PRIMARY KEY, title TEXT DEFAULT '', preview TEXT DEFAULT '', "
        "last_modified_time TEXT DEFAULT '', workspace_uris TEXT NOT NULL, "
        "project_id TEXT DEFAULT '', parent_conversation_id TEXT DEFAULT '')"
    )
    conn.execute("CREATE TABLE conversation_parents (conversation_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL)")
    for cid, ws_json, parent_id, proj_id in rows:
        conn.execute(
            "INSERT INTO conversation_summaries (conversation_id, workspace_uris, parent_conversation_id, project_id) "
            "VALUES (?, ?, ?, ?)",
            (cid, ws_json, parent_id, proj_id),
        )
        if parent_id:
            conn.execute("INSERT INTO conversation_parents (conversation_id, parent_id) VALUES (?, ?)", (cid, parent_id))
    conn.commit()
    conn.close()


def test_refuses_staging_inside_git_repository():
    with pytest.raises(ValueError, match="inside the git repository"):
        pt.validate_out_dir_outside_repo(pt.REPO_ROOT / "trajectories_bad")


def test_strict_canonical_workspace_containment_rejects_prefix_siblings(tmp_path):
    permitted = tmp_path / "halo-competition" / "halo-private"
    subdir = permitted / "logs" / "21q"
    sibling_backup = tmp_path / "halo-competition" / "halo-private-backup"
    sibling_wt = tmp_path / "halo-competition" / "halo-private-21b2"
    parent_dir = tmp_path / "halo-competition"
    other_proj = tmp_path / "project 3"
    for d in (subdir, sibling_backup, sibling_wt, other_proj):
        d.mkdir(parents=True)

    assert pt.is_within_permitted_workspace(str(permitted), permitted) is True
    assert pt.is_within_permitted_workspace(str(subdir), permitted) is True
    assert pt.is_within_permitted_workspace(str(permitted).replace("\\", "/"), permitted) is True
    assert pt.is_within_permitted_workspace(permitted.as_uri(), permitted) is True
    assert pt.is_within_permitted_workspace(str(permitted) + "/logs/../logs/21q", permitted) is True

    # Prefix-similar siblings, parent directory, and unrelated projects MUST fail containment
    assert pt.is_within_permitted_workspace(str(sibling_backup), permitted) is False
    assert pt.is_within_permitted_workspace(str(sibling_wt), permitted) is False
    assert pt.is_within_permitted_workspace(str(parent_dir), permitted) is False
    assert pt.is_within_permitted_workspace(str(other_proj), permitted) is False
    assert pt.is_within_permitted_workspace("", permitted) is False


def test_multi_pass_redaction_covers_secrets_pii_infra_sealed_and_unrelated():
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
        "slug=C--Users-alice-Downloads-other-proj "
        "keep_slug=c--Users-alice-Downloads-halo-competition-halo-private "
        "venv=C:\\Users\\alice\\Downloads\\other-proj\\.venv\\Scripts\\modal.exe "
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
    assert "other-proj" not in redacted
    assert "MY_SUPER_SECRET_RUNTIME_VALUE_999" not in redacted
    assert counts["secrets:hf_token"] == 1
    assert counts["secrets:dynamic_env_secret"] == 1
    assert counts["pii:email"] == 1
    assert counts["pii:windows_user_path"] >= 1
    assert counts["private_infra:private_ipv4"] == 1
    assert counts["sealed_guard:sealed_reference"] == 1
    assert counts["unrelated_content:unrelated_claude_project_slug"] == 1
    assert counts["unrelated_content:external_downloads_venv_dir"] == 1


def test_structural_parent_claude_md_and_dir_dump_redaction(tmp_path):
    permitted = tmp_path / "Downloads" / "halo-competition" / "halo-private"
    permitted.mkdir(parents=True)
    parent_claude = tmp_path / "Downloads" / "CLAUDE.md"
    in_scope_claude = permitted / "CLAUDE.md"

    obj = {
        "attachment": {
            "type": "instructions",
            "files": [
                {"path": str(parent_claude), "type": "Project", "content": "# Secret Unrelated Project\nDetails here."},
                {"path": str(in_scope_claude), "type": "Project", "content": "# Halo Competition Rules"},
            ],
        },
        "reminder": (
            f"Contents of {parent_claude} (project instructions, checked into the codebase):\n\n"
            "# Secret Unrelated Project\nDo not leak this.\n\n"
            f"Contents of {in_scope_claude} (project instructions, checked into the codebase):\n\n"
            "# Halo Competition Rules"
        ),
        "dir_dump": (
            "FolderA/\nFolderB/\nFolderC/\nFolderD/\nFolderE/\nFolderF/\nFolderG/\n"
            "/c/Users/alice/Downloads/other-app/.venv/pyvenv.cfg\n"
            "Shell cwd was reset to c:\\Users\\alice\\Downloads\\halo-competition\\halo-private"
        ),
    }
    cnt: pt.Counter[str] = pt.Counter()
    cleaned = pt._redact_json_value(
        obj,
        dynamic_secrets=(),
        extra_sealed_patterns=(),
        extra_custom_patterns=(),
        counts=cnt,
        permitted_workspace=permitted,
    )
    serialized = json.dumps(cleaned)
    assert "Secret Unrelated Project" not in serialized
    assert "Do not leak this" not in serialized
    assert "FolderA/" not in serialized
    assert "other-app" not in serialized
    assert "Halo Competition Rules" in serialized
    assert cnt["unrelated_content:parent_claude_md_attachment"] == 1
    assert cnt["unrelated_content:parent_claude_md_block"] == 1
    assert cnt["unrelated_content:parent_directory_listing"] == 1


def test_strict_workspace_discovery_manifests_and_archive_validation(tmp_path):
    permitted = tmp_path / "halo-competition" / "halo-private"
    permitted_sub = permitted / "logs" / "21q"
    sibling_wt = tmp_path / "halo-competition" / "halo-private-21b2"
    other_proj = tmp_path / "project 3"
    for d in (permitted_sub, sibling_wt, other_proj):
        d.mkdir(parents=True)

    fake_hf2 = "hf_" + "12345" * 7
    fake_bearer2 = "abcdefg" * 5

    # Claude Code projects: verify actual JSONL cwd + subagent parent provenance
    claude_root = tmp_path / "claude_projects"
    halo_proj = claude_root / "c--Users-bob-halo-competition-halo-private"
    other_claude = claude_root / "c--Users-bob-personal-tax-app"
    halo_proj.mkdir(parents=True)
    other_claude.mkdir(parents=True)

    # Valid top-level in-scope session
    (halo_proj / "parent1111.jsonl").write_text(
        json.dumps({"cwd": str(permitted), "sessionId": "parent1111", "text": f"EdgeThink token {fake_hf2}"}) + "\n"
        + json.dumps({"cwd": str(permitted_sub), "sessionId": "parent1111", "text": "Contact bob@private.org on C:\\Users\\bob\\work"}) + "\n",
        encoding="utf-8",
    )
    # Valid subagent belonging to parent1111 with in-scope cwd
    sub_ok = halo_proj / "parent1111" / "subagents"
    sub_ok.mkdir(parents=True)
    (sub_ok / "agent-aaa.jsonl").write_text(
        json.dumps({"cwd": str(permitted), "sessionId": "parent1111", "text": "Subagent in halo-private"}) + "\n",
        encoding="utf-8",
    )
    # Spoofed session inside halo-private slug whose actual cwd is sibling worktree -> MUST be excluded!
    (halo_proj / "spoof_wt.jsonl").write_text(
        json.dumps({"cwd": str(sibling_wt), "sessionId": "spoof_wt", "text": "Worked in halo-private-21b2"}) + "\n",
        encoding="utf-8",
    )
    # Session missing cwd metadata -> MUST be excluded!
    (halo_proj / "no_cwd.jsonl").write_text(
        json.dumps({"role": "user", "text": "Mentions halo-private but has no cwd"}) + "\n",
        encoding="utf-8",
    )
    # Unrelated project session + subagent
    (other_claude / "tax1.jsonl").write_text(
        json.dumps({"cwd": str(other_proj), "sessionId": "tax1", "text": "Unrelated project"}) + "\n",
        encoding="utf-8",
    )
    sub_other = other_claude / "tax1" / "subagents"
    sub_other.mkdir(parents=True)
    (sub_other / "agent-bbb.jsonl").write_text(
        json.dumps({"cwd": str(other_proj), "sessionId": "tax1", "text": "Unrelated subagent"}) + "\n",
        encoding="utf-8",
    )

    # Antigravity brain + authoritative conversation_summaries.db
    ag_parent = tmp_path / "antigravity"
    ag_brain = ag_parent / "brain"
    for cid, body in (
        ("conv_in", f"Halo competition ft-gemma audit; Bearer {fake_bearer2}"),
        ("conv_sub_in", "In-scope Antigravity subagent"),
        ("conv_out_proj3", "Mentions halo-private and edgethink but workspace is project 3!"),
        ("conv_missing_db", "Mentions halo-private but missing from conversation_summaries.db"),
    ):
        d = ag_brain / cid / ".system_generated" / "logs"
        d.mkdir(parents=True)
        (d / "transcript.jsonl").write_text(json.dumps({"msg": body}) + "\n", encoding="utf-8")

    ag_db = ag_parent / "conversation_summaries.db"
    _create_ag_db(
        ag_db,
        [
            ("conv_in", json.dumps([permitted.as_uri()]), "", "proj-halo"),
            ("conv_sub_in", json.dumps([permitted.as_uri()]), "conv_in", "proj-halo"),
            ("conv_out_proj3", json.dumps([other_proj.as_uri()]), "", "proj-other"),
        ],
    )

    out_dir = tmp_path / "staging_out"
    priv_audit = tmp_path / "private_owner_audit.json"
    res = pt.prepare_trajectories(
        out_dir=out_dir,
        permitted_workspace=permitted,
        private_audit_path=priv_audit,
        claude_projects_root=claude_root,
        antigravity_brain_root=ag_brain,
        antigravity_db_path=ag_db,
        include_claude_subagents=True,
        dry_run=False,
        compress=True,
    )
    inc = res["inclusion_exclusion_manifest"]
    red = res["redaction_summary"]
    assert inc["counts"]["total_discovered"] == 10
    assert inc["counts"]["included"] == 4  # parent1111, agent-aaa, conv_in, conv_sub_in
    assert inc["counts"]["excluded"] == 6
    assert inc["counts"]["excluded_outside_workspace"] == 4  # spoof_wt, tax1, agent-bbb, conv_out_proj3
    assert inc["counts"]["excluded_missing_metadata"] == 2  # no_cwd, conv_missing_db
    assert inc["zero_out_of_scope_included"] is True
    assert priv_audit.is_file()
    assert red["archive"] is not None
    assert red["archive"]["tar_validation_passed"] is True
    assert red["archive"]["tar_member_file_count"] == 4

    # Confirm raw secret and out-of-scope session content never appear in staged files
    for f in out_dir.rglob("*"):
        if f.is_file():
            txt = f.read_text(encoding="utf-8")
            assert fake_hf2 not in txt
            assert "bob@private.org" not in txt
            assert "C:\\Users\\bob" not in txt
            assert fake_bearer2 not in txt
            assert "conv_out_proj3" not in txt
            assert "personal-tax-app" not in txt


def test_validate_trajectory_archive_rejects_traversal_and_unexpected_files(tmp_path):
    bad_tar = tmp_path / "bad.tar.gz"
    dummy = tmp_path / "a.txt"
    dummy.write_text("hi", encoding="utf-8")
    with tarfile.open(bad_tar, "w:gz") as tar:
        tar.add(dummy, arcname="../evil.jsonl")
        tar.add(dummy, arcname="trajectories/not_approved.txt")
    res = pt.validate_trajectory_archive(bad_tar)
    assert res["passed"] is False
    assert any("path_traversal" in e for e in res["errors"])
    assert any("unexpected_file" in e for e in res["errors"])


def test_fast_prefilter_hints_cover_all_rules_and_redaction_is_idempotent():
    """Confirm every rule in REDACTION_RULES is covered and fast pre-filters miss zero matches."""
    rule_names = {name for _, name, _, _ in pt.REDACTION_RULES}
    assert set(pt._RULE_FAST_HINTS.keys()) == rule_names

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
    red2, counts2 = pt.redact_text(red1)
    assert red2 == red1
    assert sum(counts2.values()) == 0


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

    clean_fp.write_text(json.dumps({"msg": "leak edgethink_gi2_700_owner/gold.jsonl"}) + "\n", encoding="utf-8")
    ver_dirty = pt.verify_staged_trajectories(staging, check_local_username=False)
    assert ver_dirty["passed_independent_pii_secret_sealed_check"] is False
    assert ver_dirty["total_residual_hits"] == 1
