"""Read-only Public Submission Compliance & Clean-Branch Readiness Auditor ($0.00 CPU).

Checks current checkout against Halo competition rules (`AGENTS.md`, `base_commit`, and
`FETCH_HEAD:competition/submission.yaml`) WITHOUT modifying any git history, pushing anything,
or setting `final_review: true`.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_BASE_COMMIT = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
PROTECTED_PATHS = ("AGENTS.md", "CLAUDE.md", "pyproject.toml", "uv.lock", ".gitignore")
WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\s\"'`]+")
SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{40,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{32,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _collect_schema_keys(obj: Any, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            keys.add(full)
            if full != "extra":  # extra holds user-defined string keys
                keys |= _collect_schema_keys(v, full)
    return keys


def audit_repo() -> dict[str, Any]:
    # 1. Check submission.yaml YAML parse + key parity vs base_commit template
    local_yaml_text = (REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8")
    base_yaml_text = _git("show", f"{EXPECTED_BASE_COMMIT}:competition/submission.yaml").stdout
    local_doc = yaml.safe_load(local_yaml_text)
    base_doc = yaml.safe_load(base_yaml_text)

    local_keys = _collect_schema_keys(local_doc)
    base_keys = _collect_schema_keys(base_doc)
    missing_keys = sorted(base_keys - local_keys)
    extra_keys = sorted(local_keys - base_keys)

    # Check empty required fields still pending before final_review: true
    pending_fields: list[str] = []
    for path_str in (
        "run.command",
        "run.minutes",
        "result.baseline",
        "result.value",
        "finetune.checkpoint",
        "finetune.command",
        "finetune.dataset",
        "finetune.eval_command",
        "finetune.eval_data",
        "finetune.post",
        "writeup",
        "trajectories",
        "builds_on",
        "artifacts",
    ):
        cur: Any = local_doc
        for part in path_str.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur in (None, "", [], {}):
            pending_fields.append(path_str)

    # 2. Check clean-branch footprint (all files changed vs base_commit in HEAD tree)
    diff_files = [
        ln for ln in _git("diff", "--name-only", f"{EXPECTED_BASE_COMMIT}..HEAD").stdout.splitlines() if ln.strip()
    ]
    total_clean_bytes = 0
    over_10mb: list[tuple[str, int]] = []
    win_path_files: list[str] = []
    secret_files: list[str] = []
    for rel in diff_files:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        sz = p.stat().st_size
        total_clean_bytes += sz
        if sz > 10_000_000:
            over_10mb.append((rel, sz))
        if sz <= 2_000_000:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if WINDOWS_PATH_RE.search(txt):
                win_path_files.append(rel)
            if any(pat.search(txt) for pat in SECRET_PATTERNS):
                secret_files.append(rel)

    # 3. Check protected paths never modified vs base_commit
    protected_changed = [
        f for f in PROTECTED_PATHS if _git("diff", "--quiet", EXPECTED_BASE_COMMIT, "--", f, check=False).returncode != 0
    ]

    # 4. Check competition/SUBMISSION.md length (must stay <= 1 page / concise)
    sub_md = (REPO_ROOT / "competition" / "SUBMISSION.md").read_text(encoding="utf-8")
    sub_md_lines = len(sub_md.splitlines())

    return {
        "schema": "edgethink.public_submission_readiness_audit.v1",
        "head_commit": _git("rev-parse", "HEAD").stdout.strip(),
        "base_commit_recorded": local_doc.get("base_commit"),
        "base_commit_matches": local_doc.get("base_commit") == EXPECTED_BASE_COMMIT,
        "final_review": local_doc.get("final_review"),
        "submission_yaml_schema_parity": {
            "valid_yaml": True,
            "missing_keys": missing_keys,
            "unexpected_keys": extra_keys,
            "parity_ok": not missing_keys and not extra_keys,
            "pending_fields_before_final_review": pending_fields,
        },
        "clean_branch_projection": {
            "files_added_or_modified_vs_base": len(diff_files),
            "projected_clean_branch_bytes": total_clean_bytes,
            "projected_clean_branch_mb": round(total_clean_bytes / 1e6, 2),
            "under_100mb_limit": total_clean_bytes < 100_000_000,
            "files_over_10mb": over_10mb,
            "protected_files_changed": protected_changed,
            "secret_pattern_hits": secret_files,
            "files_containing_local_windows_paths": win_path_files,
            "files_containing_local_windows_paths_count": len(win_path_files),
        },
        "submission_md_lines": sub_md_lines,
    }


def main() -> int:
    print(json.dumps(audit_repo(), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
