"""Submission-only coding-agent trajectory filtering, redaction, and release preparation.

Preserves authoritative Halo Competition rules (AGENTS.md & competition/submission.yaml):
- Strict workspace isolation BEFORE sanitization: only sessions whose authoritative workspace
  metadata (`cwd` across all JSONL events for Claude Code; `workspace_uris` + parent provenance
  in `conversation_summaries.db` for Antigravity) is strictly contained within the permitted
  workspace root (canonicalized path containment via `os.path.commonpath`, never substring/prefix
  matching) are eligible.
- Raw session logs and private owner-only inclusion audits are NEVER staged inside the git
  repository or inside the published trajectory archive.
- Files > 10 MB are dropped by the competition App and total diff must stay < 100 MB; sanitized
  archives > 10 MB must be hosted on a PUBLIC Hugging Face repository and linked in `trajectories:`.
- Multi-pass redaction removes secrets, PII, private infrastructure, sealed references, and
  unrelated embedded parent-directory/project content (such as auto-loaded parent CLAUDE.md files,
  external directory listings, and unrelated agent project slugs) while preserving legitimate
  research discussions, failed experiments, tool calls, and implementation history.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tarfile
import urllib.parse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]

DEFAULT_OUT_DIR = REPO_ROOT.parent / "edgethink_trajectories_sanitized_staging"
DEFAULT_PRIVATE_AUDIT_PATH = REPO_ROOT.parent / "edgethink_trajectories_private_owner_audit.json"
PINNED_TRUFFLEHOG_IMAGE = "trufflesecurity/trufflehog:3.88.25"
MAX_GITHUB_FILE_BYTES = 10_000_000

# Public competition / git placeholder emails safe to keep.
ALLOWLISTED_EMAILS = frozenset({
    "halo@whitecircle.ai",
    "noreply@github.com",
    "noreply@anthropic.com",
})

# Environment variables whose active runtime values (if present) are scrubbed dynamically.
_DYNAMIC_SECRET_ENV_NAMES = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_HUB_TOKEN",
    "BASETEN_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "WANDB_API_KEY",
)

# Multi-pass redaction rules grouped by category: (category, rule_name, compiled_regex, replacement)
REDACTION_RULES: tuple[tuple[str, str, re.Pattern[str], str], ...] = (
    # --- Secrets & Credentials ---
    ("secrets", "pem_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    ("secrets", "hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    ("secrets", "github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    ("secrets", "github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"), "[REDACTED_GITHUB_PAT]"),
    ("secrets", "openai_or_sk_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"), "[REDACTED_API_KEY]"),
    ("secrets", "aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    ("secrets", "modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{16,}\b"), "[REDACTED_MODAL_TOKEN]"),
    ("secrets", "bearer_auth", re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{16,}"), r"\1[REDACTED_BEARER]"),
    ("secrets", "basic_auth_header", re.compile(r"(?i)(Basic\s+)[A-Za-z0-9+/=]{16,}"), r"\1[REDACTED_BASIC_AUTH]"),
    ("secrets", "url_embedded_creds", re.compile(r"(https?://)([^:/\s@]+):([^@/\s]+)@"), r"\1[REDACTED_URL_CREDS]@"),
    (
        "secrets",
        "kv_secret_assignment",
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:API_KEY|ACCESS_KEY|SECRET_KEY|AUTH_TOKEN|ACCESS_TOKEN|PASSWORD|PASSWD|CLIENT_SECRET))\s*([=:])\s*(['\"]?)[A-Za-z0-9._\-+/=]{12,}\3"
        ),
        r"\1\2[REDACTED_SECRET]",
    ),
    # --- Unrelated External Environment / Project Slugs (structural, no hardcoded personal names) ---
    (
        "unrelated_content",
        "external_downloads_venv_cfg",
        re.compile(r"(?i)(?:[A-Za-z]:|/[A-Za-z])?[\\/]+Users[\\/]+[^\\/\s\"'`,;)>}\]]+[\\/]+Downloads[\\/]+(?!halo-competition[\\/]+halo-private(?:\b|[\\/]))[^\r\n\"'`,;)>}\]]+?pyvenv\.cfg"),
        "[REDACTED_EXTERNAL_VENV_CFG]",
    ),
    (
        "unrelated_content",
        "external_downloads_venv_dir",
        re.compile(r"(?i)(Downloads[\\/]+)(?!halo-competition(?:\b|[\\/]))[^\\/\r\n\"'`,;)>}\]]+([\\/]+\.?venv(?:\b|[\\/]))"),
        r"\1[REDACTED_EXTERNAL_VENV]\2",
    ),
    (
        "unrelated_content",
        "unrelated_claude_project_slug",
        re.compile(r"(?i)\b[A-Za-z]--Users-(?![A-Za-z0-9._-]+-halo-competition-halo-private\b)[A-Za-z0-9._-]+\b"),
        "[REDACTED_UNRELATED_CLAUDE_PROJECT]",
    ),
    # --- PII ---
    ("pii", "windows_user_path", re.compile(r"(?i)[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"'`,;)>}\]]+"), "<REDACTED_USER_HOME>"),
    ("pii", "gitbash_user_path", re.compile(r"(?i)/[A-Za-z]/Users/[^/\s\"'`,;)>}\]]+"), "<REDACTED_USER_HOME>"),
    ("pii", "macos_user_path", re.compile(r"/Users/[^/\s\"'`,;)>}\]]+"), "<REDACTED_USER_HOME>"),
    ("pii", "linux_home_path", re.compile(r"/home/[^/\s\"'`,;)>}\]]+"), "<REDACTED_USER_HOME>"),
    ("pii", "phone_context", re.compile(r"(?i)\b(phone|tel|mobile|cell)[ \t]*[:=][ \t]*[\+\d][\d\- \t\(\)]{7,18}\d"), r"\1: [REDACTED_PHONE]"),
    # --- Private Infrastructure Details ---
    ("private_infra", "private_ipv4", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"), "[REDACTED_PRIVATE_IP]"),
    ("private_infra", "aws_account_arn", re.compile(r"arn:aws:[a-z0-9\-]+:[a-z0-9\-]*:\d{12}:[^\s\"']+"), "[REDACTED_AWS_ARN]"),
    ("private_infra", "modal_internal_id", re.compile(r"\b(?:ta|fc|im|ap|sb)-[0-9A-Za-z]{20,}\b"), "[REDACTED_MODAL_ID]"),
    ("private_infra", "unc_network_path", re.compile(r"\\\\[A-Za-z0-9_.\-]+\\[A-Za-z0-9_.\-$]+"), "[REDACTED_UNC_PATH]"),
    ("private_infra", "vast_ssh_endpoint", re.compile(r"(?i)\bssh\d+\.vast\.ai(?::\d+)?\b"), "[REDACTED_RENTAL_SSH]"),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# Structural pattern matching auto-loaded parent-directory CLAUDE.md instructions outside halo-private.
_PARENT_CLAUDE_MD_BLOCK_RE = re.compile(
    r"Contents of [^\r\n]*?[\\/]Downloads[\\/]CLAUDE\.md[^\r\n]*?:\n\n[\s\S]*?(?=\n\nContents of |\n</system-reminder>|$)",
    re.IGNORECASE,
)

# Structural pattern matching `ls -d */` directory dumps of the parent Downloads folder (6+ consecutive `<dir>/\n` lines
# followed by external `pyvenv.cfg` or `Shell cwd was reset` lines, never matching repo subdirs).
_PARENT_DIR_LISTING_RE = re.compile(
    r"(?:^|\n)(?:[^\n/\\]+/\r?\n){6,}(?=[^\n]*(?:pyvenv\.cfg|\[REDACTED_EXTERNAL_VENV_CFG\]|Shell cwd was reset|build_gemma4_manifests))",
    re.IGNORECASE,
)

# Sealed benchmark & owner-isolated gold path/content patterns that must never leak into public trajectories.
_SEALED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\breference[\\/](?:datasets[\\/])?(?:math500|aime_202[456]|sealed)[^\s\"'`,;)>}\]]*"),
    re.compile(
        r"(?i)\bedgethink_(?:final300_sealed|final300_gold|dataset_spotcheck_100|gi2_700_owner|s4_advmath_owner|s5a_if_bfcl_owner|v3a_owner|s1_owner|sealed_[a-z0-9_]+|[a-z0-9_]+_owner)[^\s\"'`,;)>}\]]*"
    ),
    re.compile(r"(?i)SEALED_REFERENCE_ITEM"),
)


def _local_username_pattern() -> Optional[re.Pattern[str]]:
    uname = Path.home().name
    if len(uname) >= 4 and uname.lower() not in {"root", "user", "admin", "runner", "ubuntu"}:
        return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(uname)}(?![A-Za-z0-9_])", re.IGNORECASE)
    return None


def canonicalize_workspace_path(raw: str) -> Optional[str]:
    """Canonicalize a local filesystem path or file:// URI into a normalized OS path.

    Handles case differences, backslashes vs forward slashes, percent-encoded file:// URLs,
    relative segments, and junctions/symlinks via `os.path.realpath`.
    """
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(s)
        # Handle both file:///c%3A/... and file://localhost/c:/...
        p = urllib.parse.unquote(parsed.path or "")
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            p = f"//{parsed.netloc}{p}"
        if re.match(r"^/[A-Za-z]:", p):
            p = p[1:]
        s = p
    # Convert Git Bash style /c/Users/... on Windows to C:\Users\...
    if os.name == "nt" and re.match(r"^/[A-Za-z]/", s):
        s = f"{s[1].upper()}:{s[2:]}"
    try:
        real_p = os.path.realpath(os.path.normpath(s))
    except OSError:
        real_p = os.path.abspath(os.path.normpath(s))
    return os.path.normcase(os.path.normpath(real_p))


def is_within_permitted_workspace(candidate_path: str, permitted_workspace: Path) -> bool:
    """Strict path containment check via `os.path.commonpath` (never string-prefix matching).

    For example, `halo-private-backup` or `halo-private-21b2` is strictly NOT contained within
    `halo-private`, while `halo-private` itself and `halo-private/logs/21q` ARE contained.
    """
    norm_root = canonicalize_workspace_path(str(permitted_workspace))
    norm_cand = canonicalize_workspace_path(candidate_path)
    if not norm_root or not norm_cand:
        return False
    try:
        return os.path.commonpath([norm_root, norm_cand]) == norm_root
    except ValueError:
        return False


def _is_outside_permitted_claude_md(path_str: str, permitted_workspace: Optional[Path]) -> bool:
    """Return True if path_str points to a CLAUDE.md file strictly outside permitted_workspace."""
    if not path_str or not isinstance(path_str, str):
        return False
    norm_slashes = path_str.replace("\\", "/").strip()
    if not norm_slashes.lower().endswith("/claude.md"):
        return False
    if permitted_workspace is not None:
        return not is_within_permitted_workspace(path_str, permitted_workspace)
    return "halo-private/" not in norm_slashes.lower()


@dataclass(frozen=True)
class SessionCandidate:
    agent: str  # "Claude Code" | "Claude Code Subagent" | "Antigravity" | "Antigravity Subagent"
    session_id: str
    raw_session_id: str
    path: Optional[Path]
    raw_bytes: int
    modified_utc: str
    included: bool
    exclusion_category: str  # "included" | "excluded_outside_workspace" | "excluded_missing_metadata" | "excluded_mixed_project" | "excluded_other"
    reason: str
    verified_workspaces: tuple[str, ...]
    parent_session_id: Optional[str] = None
    project_identifier: Optional[str] = None
    metadata_source: str = ""


def validate_out_dir_outside_repo(out_dir: Path, *, repo_root: Path = REPO_ROOT) -> Path:
    """Refuse staging raw or redacted trajectory files inside the git repository."""
    resolved = out_dir.resolve()
    root_resolved = repo_root.resolve()
    if resolved == root_resolved or root_resolved in resolved.parents:
        raise ValueError(
            f"--out-dir ({resolved}) lies inside the git repository ({root_resolved}); "
            "stage trajectories strictly outside the repository tree."
        )
    return resolved


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_dynamic_env_secrets() -> list[str]:
    vals: list[str] = []
    for name in _DYNAMIC_SECRET_ENV_NAMES:
        val = os.environ.get(name, "").strip()
        if len(val) >= 8:
            vals.append(val)
    return sorted(set(vals), key=len, reverse=True)


# Fast lowercase substring pre-checks per rule name to avoid running 20+ regexes on every tiny JSON leaf.
_RULE_FAST_HINTS: dict[str, tuple[str, ...]] = {
    "pem_private_key": ("private key-----",),
    "hf_token": ("hf_",),
    "github_token": ("ghp_", "gho_", "ghu_", "ghs_", "ghr_"),
    "github_pat": ("github_pat_",),
    "openai_or_sk_key": ("sk-",),
    "aws_access_key": ("akia", "asia"),
    "modal_token": ("ak-", "as-"),
    "bearer_auth": ("bearer",),
    "basic_auth_header": ("basic",),
    "url_embedded_creds": ("://",),
    "kv_secret_assignment": ("key", "token", "password", "passwd", "secret"),
    "external_downloads_venv_cfg": ("pyvenv.cfg",),
    "external_downloads_venv_dir": ("downloads",),
    "unrelated_claude_project_slug": ("--users-",),
    "windows_user_path": ("users\\", "users/"),
    "gitbash_user_path": ("/users/",),
    "macos_user_path": ("/users/",),
    "linux_home_path": ("/home/",),
    "phone_context": ("phone", "tel", "mobile", "cell"),
    "private_ipv4": ("10.", "192.168.", "172."),
    "aws_account_arn": ("arn:aws:",),
    "modal_internal_id": ("ta-", "fc-", "im-", "ap-", "sb-"),
    "unc_network_path": ("\\\\",),
    "vast_ssh_endpoint": ("vast.ai",),
}


def redact_text(
    text: str,
    *,
    dynamic_secrets: Sequence[str] = (),
    extra_sealed_patterns: Sequence[re.Pattern[str]] = (),
    extra_custom_patterns: Sequence[tuple[str, re.Pattern[str], str]] = (),
    local_user_re: Optional[re.Pattern[str]] = None,
) -> tuple[str, Counter[str]]:
    """Apply deterministic multi-pass redaction for secrets, PII, private infra, sealed refs, and unrelated content."""
    counts: Counter[str] = Counter()
    if len(text) < 6 and not dynamic_secrets and not extra_sealed_patterns and not extra_custom_patterns and local_user_re is None:
        return text, counts
    out = text

    # 1. Exact dynamic runtime secrets (never echoed)
    for secret_val in dynamic_secrets:
        if secret_val and secret_val in out:
            n_hits = out.count(secret_val)
            out = out.replace(secret_val, "[REDACTED_ENV_SECRET]")
            counts["secrets:dynamic_env_secret"] += n_hits

    low = out.lower()

    # 1b. Structural scrub of unrelated auto-loaded parent-directory CLAUDE.md instructions
    if "claude.md" in low and "contents of " in low:
        out, n_sub = _PARENT_CLAUDE_MD_BLOCK_RE.subn("[REDACTED_UNRELATED_PARENT_INSTRUCTIONS]", out)
        if n_sub:
            counts["unrelated_content:parent_claude_md_block"] += n_sub
            low = out.lower()

    # 1c. Structural scrub of parent Downloads directory dumps (ls -d */ + pyvenv.cfg)
    if "pyvenv.cfg" in low or "shell cwd was reset" in low:
        out, n_sub = _PARENT_DIR_LISTING_RE.subn("\n[REDACTED_UNRELATED_DIRECTORY_LISTING]\n", out)
        if n_sub:
            counts["unrelated_content:parent_directory_listing"] += n_sub
            low = out.lower()

    # 2. Sealed content guard — redact path/segment if sealed or owner-isolated marker appears
    if extra_sealed_patterns or "reference" in low or "sealed_reference_item" in low or "edgethink_" in low:
        for pat in (*_SEALED_PATTERNS, *extra_sealed_patterns):
            if pat.search(out):
                out, n_sub = pat.subn("[REDACTED_SEALED_PATH]", out)
                counts["sealed_guard:sealed_reference"] += n_sub
                low = out.lower()

    # 3. Built-in regex rules (guarded by exact lowercase substring pre-checks)
    for cat, name, pat, repl in REDACTION_RULES:
        hints = _RULE_FAST_HINTS.get(name)
        if hints is not None and not any(h in low for h in hints):
            continue
        out, n_sub = pat.subn(repl, out)
        if n_sub:
            counts[f"{cat}:{name}"] += n_sub
            low = out.lower()

    # 3b. Scrub residual standalone OS username occurrences if configured
    if local_user_re is not None:
        uname_low = Path.home().name.lower()
        if uname_low in low:
            out, n_sub = local_user_re.subn("<REDACTED_USER>", out)
            if n_sub:
                counts["pii:local_username"] += n_sub

    # 4. Personal email redaction (preserving allowlisted competition/noreply addresses)
    if "@" in out:
        def _scrub_email(match: re.Match[str]) -> str:
            addr = match.group(0)
            if addr.lower() in ALLOWLISTED_EMAILS:
                return addr
            counts["pii:email"] += 1
            return "<REDACTED_EMAIL>"

        out = _EMAIL_RE.sub(_scrub_email, out)

    # 5. Optional owner custom patterns
    for label, pat, repl in extra_custom_patterns:
        out, n_sub = pat.subn(repl, out)
        if n_sub:
            counts[f"custom:{label}"] += n_sub

    return out, counts


def _redact_json_value(
    value: Any,
    *,
    dynamic_secrets: Sequence[str],
    extra_sealed_patterns: Sequence[re.Pattern[str]],
    extra_custom_patterns: Sequence[tuple[str, re.Pattern[str], str]],
    counts: Counter[str],
    local_user_re: Optional[re.Pattern[str]] = None,
    permitted_workspace: Optional[Path] = REPO_ROOT,
) -> Any:
    if isinstance(value, str):
        for pat in extra_sealed_patterns:
            if pat.search(value):
                counts["sealed_guard:dropped_sealed_block"] += 1
                return "[REDACTED_SEALED_REFERENCE_CONTENT]"
        cleaned, c = redact_text(
            value,
            dynamic_secrets=dynamic_secrets,
            extra_sealed_patterns=extra_sealed_patterns,
            extra_custom_patterns=extra_custom_patterns,
            local_user_re=local_user_re,
        )
        counts.update(c)
        return cleaned
    if isinstance(value, list):
        return [
            _redact_json_value(
                v,
                dynamic_secrets=dynamic_secrets,
                extra_sealed_patterns=extra_sealed_patterns,
                extra_custom_patterns=extra_custom_patterns,
                counts=counts,
                local_user_re=local_user_re,
                permitted_workspace=permitted_workspace,
            )
            for v in value
        ]
    if isinstance(value, dict):
        # Structural scrub for Claude Code auto-loaded parent-directory CLAUDE.md attachments outside workspace
        if (
            isinstance(value.get("path"), str)
            and isinstance(value.get("content"), str)
            and _is_outside_permitted_claude_md(value["path"], permitted_workspace)
        ):
            counts["unrelated_content:parent_claude_md_attachment"] += 1
            out_dict: dict[Any, Any] = {}
            for k, v in value.items():
                if k == "content":
                    out_dict[k] = "[REDACTED_UNRELATED_PARENT_INSTRUCTIONS]"
                elif k == "path":
                    out_dict[k] = "[REDACTED_UNRELATED_PARENT_CLAUDE_MD_PATH]"
                else:
                    out_dict[k] = _redact_json_value(
                        v,
                        dynamic_secrets=dynamic_secrets,
                        extra_sealed_patterns=extra_sealed_patterns,
                        extra_custom_patterns=extra_custom_patterns,
                        counts=counts,
                        local_user_re=local_user_re,
                        permitted_workspace=permitted_workspace,
                    )
            return out_dict

        out_dict = {}
        for k, v in value.items():
            clean_k = (
                _redact_json_value(
                    k,
                    dynamic_secrets=dynamic_secrets,
                    extra_sealed_patterns=extra_sealed_patterns,
                    extra_custom_patterns=extra_custom_patterns,
                    counts=counts,
                    local_user_re=local_user_re,
                    permitted_workspace=permitted_workspace,
                )
                if isinstance(k, str)
                else k
            )
            out_dict[clean_k] = _redact_json_value(
                v,
                dynamic_secrets=dynamic_secrets,
                extra_sealed_patterns=extra_sealed_patterns,
                extra_custom_patterns=extra_custom_patterns,
                counts=counts,
                local_user_re=local_user_re,
                permitted_workspace=permitted_workspace,
            )
        return out_dict
    return value


def redact_jsonl_file(
    src: Path,
    dst: Path,
    *,
    dynamic_secrets: Sequence[str] = (),
    extra_sealed_patterns: Sequence[re.Pattern[str]] = (),
    extra_custom_patterns: Sequence[tuple[str, re.Pattern[str], str]] = (),
    scrub_local_username: bool = True,
    permitted_workspace: Optional[Path] = REPO_ROOT,
) -> dict[str, Any]:
    """Stream-redact a JSONL transcript line by line without loading huge archives into RAM."""
    counts: Counter[str] = Counter()
    line_count = 0
    json_lines = 0
    raw_fallback_lines = 0
    local_user_re = _local_username_pattern() if scrub_local_username else None
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "r", encoding="utf-8", errors="replace") as fin, open(
        dst, "w", encoding="utf-8", newline="\n"
    ) as fout:
        for raw_line in fin:
            stripped = raw_line.strip()
            if not stripped:
                continue
            line_count += 1
            try:
                obj = json.loads(stripped)
                cleaned_obj = _redact_json_value(
                    obj,
                    dynamic_secrets=dynamic_secrets,
                    extra_sealed_patterns=extra_sealed_patterns,
                    extra_custom_patterns=extra_custom_patterns,
                    counts=counts,
                    local_user_re=local_user_re,
                    permitted_workspace=permitted_workspace,
                )
                fout.write(json.dumps(cleaned_obj, ensure_ascii=False) + "\n")
                json_lines += 1
            except json.JSONDecodeError:
                cleaned_str, c = redact_text(
                    stripped,
                    dynamic_secrets=dynamic_secrets,
                    extra_sealed_patterns=extra_sealed_patterns,
                    extra_custom_patterns=extra_custom_patterns,
                    local_user_re=local_user_re,
                )
                counts.update(c)
                fout.write(cleaned_str + "\n")
                raw_fallback_lines += 1
    return {
        "line_count": line_count,
        "json_lines": json_lines,
        "raw_fallback_lines": raw_fallback_lines,
        "redacted_bytes": dst.stat().st_size,
        "redacted_sha256": sha256_file(dst),
        "redaction_counts": dict(sorted(counts.items())),
    }


def _iter_json_strings(obj: Any) -> Any:
    """Iterative leaf-string walker avoiding deep recursion on nested JSONL events."""
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            yield cur
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, dict):
            stack.extend(cur.keys())
            stack.extend(cur.values())


def verify_staged_trajectories(
    staging_dir: Path,
    *,
    check_local_username: bool = True,
) -> dict[str, Any]:
    """Independent post-redaction verification scan across all staged trajectory files."""
    traj_dir = staging_dir.resolve() / "trajectories"
    if not traj_dir.is_dir():
        raise FileNotFoundError(f"trajectories directory not found: {traj_dir}")
    dynamic_secrets = _load_dynamic_env_secrets()
    local_user_re = _local_username_pattern() if check_local_username else None
    uname_low = Path.home().name.lower() if local_user_re is not None else ""
    residual_by_rule: Counter[str] = Counter()
    files_with_hits: dict[str, dict[str, int]] = {}
    files_scanned = 0
    total_bytes = 0

    def _scan_text(text: str, f_hits: Counter[str]) -> None:
        if len(text) < 6 and not dynamic_secrets and local_user_re is None:
            return
        for sec in dynamic_secrets:
            if sec and sec in text:
                f_hits["secrets:dynamic_env_secret"] += text.count(sec)
        low = text.lower()
        if "claude.md" in low and "contents of " in low:
            n = len(_PARENT_CLAUDE_MD_BLOCK_RE.findall(text))
            if n:
                f_hits["unrelated_content:parent_claude_md_block"] += n
        if "pyvenv.cfg" in low or "shell cwd was reset" in low:
            n = len(_PARENT_DIR_LISTING_RE.findall(text))
            if n:
                f_hits["unrelated_content:parent_directory_listing"] += n
        if "reference" in low or "sealed_reference_item" in low or "edgethink_" in low:
            for pat in _SEALED_PATTERNS:
                n = len(pat.findall(text))
                if n:
                    f_hits["sealed_guard:sealed_reference"] += n
        for cat, name, pat, _repl in REDACTION_RULES:
            hints = _RULE_FAST_HINTS.get(name)
            if hints is not None and not any(h in low for h in hints):
                continue
            n = len(pat.findall(text))
            if n:
                f_hits[f"{cat}:{name}"] += n
        if local_user_re is not None and uname_low in low and local_user_re.search(text):
            f_hits["pii:local_username"] += len(local_user_re.findall(text))
        if "@" in text:
            for m in _EMAIL_RE.finditer(text):
                if m.group(0).lower() not in ALLOWLISTED_EMAILS:
                    f_hits["pii:email"] += 1

    for fp in sorted(traj_dir.glob("*.jsonl")):
        files_scanned += 1
        total_bytes += fp.stat().st_size
        f_hits: Counter[str] = Counter()
        with open(fp, "r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    for leaf in _iter_json_strings(obj):
                        _scan_text(leaf, f_hits)
                except json.JSONDecodeError:
                    _scan_text(stripped, f_hits)
        if f_hits:
            residual_by_rule.update(f_hits)
            files_with_hits[fp.name] = dict(sorted(f_hits.items()))

    report = {
        "schema": "edgethink.trajectory_independent_verification.v2",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "files_scanned": files_scanned,
        "total_bytes_scanned": total_bytes,
        "total_residual_hits": sum(residual_by_rule.values()),
        "residual_by_rule": dict(sorted(residual_by_rule.items())),
        "files_with_hits": files_with_hits,
        "passed_independent_pii_secret_sealed_check": sum(residual_by_rule.values()) == 0,
    }
    (staging_dir.resolve() / "independent_verification_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def validate_trajectory_archive(
    archive_path: Path,
    *,
    expected_filenames: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Inspect a trajectory tar.gz archive and reject traversal, absolute paths, links, or unexpected files."""
    members: list[str] = []
    file_members: list[str] = []
    errors: list[str] = []
    with tarfile.open(archive_path, "r:gz") as tar:
        for info in tar.getmembers():
            name = info.name
            members.append(name)
            norm_posix = name.replace("\\", "/")
            if norm_posix.startswith("/") or re.match(r"^[A-Za-z]:", norm_posix):
                errors.append(f"absolute_path:{name}")
            if ".." in norm_posix.split("/"):
                errors.append(f"path_traversal:{name}")
            if info.issym() or info.islnk() or info.isdev():
                errors.append(f"forbidden_link_or_device:{name}")
            if info.isfile():
                if not (norm_posix.startswith("trajectories/") and norm_posix.endswith("_redacted.jsonl") and norm_posix.count("/") == 1):
                    errors.append(f"unexpected_file:{name}")
                file_members.append(norm_posix)
            elif info.isdir():
                if norm_posix not in ("trajectories", "trajectories/"):
                    errors.append(f"unexpected_dir:{name}")
            else:
                errors.append(f"unexpected_entry_type:{name}")

    if expected_filenames is not None:
        exp_set = {f"trajectories/{fn}" for fn in expected_filenames}
        got_set = set(file_members)
        if exp_set != got_set:
            errors.append(f"member_set_mismatch:missing={len(exp_set - got_set)},extra={len(got_set - exp_set)}")

    return {
        "archive_exists": archive_path.is_file(),
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": sha256_file(archive_path),
        "total_tar_members": len(members),
        "file_member_count": len(file_members),
        "errors": errors,
        "passed": len(errors) == 0,
    }


def _extract_claude_jsonl_metadata(path: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract all unique `cwd` and `sessionId` metadata values recorded across a Claude Code JSONL."""
    cwds: set[str] = set()
    session_ids: set[str] = set()
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"cwd"' not in line and '"sessionId"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    cwd = obj.get("cwd")
                    if isinstance(cwd, str) and cwd.strip():
                        cwds.add(cwd.strip())
                    sid = obj.get("sessionId")
                    if isinstance(sid, str) and sid.strip():
                        session_ids.add(sid.strip())
    except OSError:
        return (), ()
    return tuple(sorted(cwds)), tuple(sorted(session_ids))


def _load_antigravity_db_metadata(db_path: Optional[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Load authoritative Antigravity conversation metadata from `conversation_summaries.db`."""
    rows_by_id: dict[str, dict[str, Any]] = {}
    parents_by_id: dict[str, str] = {}
    if db_path is None or not db_path.is_file():
        return rows_by_id, parents_by_id
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        cols = [d[1] for d in cur.execute('PRAGMA table_info("conversation_summaries")')]
        for r in cur.execute('SELECT * FROM "conversation_summaries"'):
            rec = dict(zip(cols, r))
            cid = str(rec.get("conversation_id") or "")
            if cid:
                rows_by_id[cid] = rec
        tables = {t[0] for t in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "conversation_parents" in tables:
            for cid, pid in cur.execute("SELECT conversation_id, parent_id FROM conversation_parents"):
                if cid and pid:
                    parents_by_id[str(cid)] = str(pid)
    finally:
        conn.close()
    return rows_by_id, parents_by_id


def discover_session_candidates(
    *,
    permitted_workspace: Path = REPO_ROOT,
    claude_projects_root: Optional[Path] = None,
    antigravity_brain_root: Optional[Path] = None,
    antigravity_db_path: Optional[Path] = None,
    extra_dirs: Sequence[Path] = (),
    include_ids: Sequence[str] = (),
    exclude_ids: Sequence[str] = (),
    include_claude_subagents: bool = False,
) -> list[SessionCandidate]:
    """Discover Claude Code and Antigravity sessions and apply strict canonical workspace containment.

    Every session must be positively verified to belong to `permitted_workspace` (or one of its
    descendants) using authoritative metadata BEFORE sanitization. Missing metadata, out-of-scope
    paths, sibling directories/worktrees, and unverified subagent provenance are strictly excluded.
    """
    del extra_dirs  # Unverified extra directories without authoritative workspace metadata are disallowed.
    exclude_set = set(exclude_ids)
    # Note: include_ids cannot override out-of-scope workspace isolation.
    _ = set(include_ids)
    candidates: list[SessionCandidate] = []
    seen_paths: set[Path] = set()

    # 1. Claude Code sessions (~/.claude/projects/<project_slug>/*.jsonl and subagents/*.jsonl)
    if claude_projects_root and claude_projects_root.is_dir():
        for proj_dir in sorted(claude_projects_root.iterdir()):
            if not proj_dir.is_dir():
                continue
            verified_parent_ids: set[str] = set()

            # 1a. Top-level Claude Code sessions first (so parent verification is complete before subagents)
            for jsonl in sorted(proj_dir.glob("*.jsonl")):
                resolved = jsonl.resolve()
                if resolved in seen_paths or not resolved.is_file():
                    continue
                seen_paths.add(resolved)
                st = resolved.stat()
                mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
                raw_sid = jsonl.stem
                sid = f"claude_{raw_sid[:16]}"
                cwds, sids = _extract_claude_jsonl_metadata(resolved)
                canon_cwds = tuple(sorted({c for p in cwds if (c := canonicalize_workspace_path(p))}))

                if sid in exclude_set or raw_sid in exclude_set:
                    included, cat, reason = False, "excluded_other", "explicitly_excluded_by_owner"
                elif not cwds:
                    included, cat, reason = False, "excluded_missing_metadata", "claude_missing_cwd_metadata"
                elif not all(is_within_permitted_workspace(c, permitted_workspace) for c in cwds):
                    included, cat, reason = False, "excluded_outside_workspace", "claude_cwd_outside_permitted_workspace"
                else:
                    included, cat, reason = True, "included", "verified_claude_cwd_within_permitted_workspace"
                    verified_parent_ids.add(raw_sid)
                    verified_parent_ids.update(sids)

                candidates.append(
                    SessionCandidate(
                        agent="Claude Code",
                        session_id=sid,
                        raw_session_id=raw_sid,
                        path=resolved,
                        raw_bytes=st.st_size,
                        modified_utc=mtime,
                        included=included,
                        exclusion_category=cat,
                        reason=reason,
                        verified_workspaces=canon_cwds,
                        parent_session_id=None,
                        project_identifier=proj_dir.name,
                        metadata_source="claude_jsonl_cwd",
                    )
                )

            # 1b. ALL Claude Code subagents across ALL projects (audit every discovered subagent!)
            for sub_jsonl in sorted(proj_dir.rglob("subagents/*.jsonl")):
                resolved = sub_jsonl.resolve()
                if resolved in seen_paths or not resolved.is_file():
                    continue
                seen_paths.add(resolved)
                st = resolved.stat()
                mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
                parent_dir_uuid = sub_jsonl.parent.parent.name
                sub_stem = sub_jsonl.stem
                raw_sid = f"{parent_dir_uuid}/subagents/{sub_stem}"
                sid = f"claude_{parent_dir_uuid[:8]}_sub_{sub_stem[:20]}"
                cwds, sids = _extract_claude_jsonl_metadata(resolved)
                canon_cwds = tuple(sorted({c for p in cwds if (c := canonicalize_workspace_path(p))}))

                if sid in exclude_set or raw_sid in exclude_set or parent_dir_uuid in exclude_set:
                    included, cat, reason = False, "excluded_other", "explicitly_excluded_by_owner"
                elif not cwds:
                    included, cat, reason = False, "excluded_missing_metadata", "claude_subagent_missing_cwd_metadata"
                elif not all(is_within_permitted_workspace(c, permitted_workspace) for c in cwds):
                    included, cat, reason = False, "excluded_outside_workspace", "claude_subagent_cwd_outside_permitted_workspace"
                elif parent_dir_uuid not in verified_parent_ids:
                    included, cat, reason = False, "excluded_outside_workspace", "claude_subagent_parent_not_verified_in_scope"
                elif sids and any(s != parent_dir_uuid for s in sids):
                    included, cat, reason = False, "excluded_mixed_project", "claude_subagent_session_id_mismatch_with_parent"
                elif not include_claude_subagents:
                    included, cat, reason = False, "excluded_other", "claude_subagents_disabled_by_flag"
                else:
                    included, cat, reason = True, "included", "verified_claude_subagent_parent_and_cwd_in_scope"

                candidates.append(
                    SessionCandidate(
                        agent="Claude Code Subagent",
                        session_id=sid,
                        raw_session_id=raw_sid,
                        path=resolved,
                        raw_bytes=st.st_size,
                        modified_utc=mtime,
                        included=included,
                        exclusion_category=cat,
                        reason=reason,
                        verified_workspaces=canon_cwds,
                        parent_session_id=parent_dir_uuid,
                        project_identifier=proj_dir.name,
                        metadata_source="claude_subagent_parent_and_cwd",
                    )
                )

    # 2. Antigravity sessions (~/.gemini/antigravity/brain/<conv_id> + conversation_summaries.db)
    if antigravity_brain_root and antigravity_brain_root.is_dir():
        db_file = antigravity_db_path
        if db_file is None:
            candidate_db = antigravity_brain_root.parent / "conversation_summaries.db"
            if candidate_db.is_file():
                db_file = candidate_db
        db_rows, db_parents = _load_antigravity_db_metadata(db_file)

        brain_cids = {
            d.name
            for d in antigravity_brain_root.iterdir()
            if d.is_dir() and d.name != "tempmediaStorage"
        }
        all_cids = sorted(set(db_rows.keys()) | brain_cids)

        # Resolve workspace eligibility for every conversation ID first so parent-chain checks are exact
        ag_base_status: dict[str, tuple[bool, str, str, tuple[str, ...], Optional[str], Optional[str]]] = {}
        for cid in all_cids:
            row = db_rows.get(cid)
            sid = f"antigravity_{cid[:16]}"
            parent_id = None
            proj_id = None
            if row is not None:
                parent_id = (str(row.get("parent_conversation_id") or "") or db_parents.get(cid, "")) or None
                proj_id = str(row.get("project_id") or "") or None
                ws_raw = str(row.get("workspace_uris") or "").strip()
                try:
                    ws_list = json.loads(ws_raw) if ws_raw else []
                    if not isinstance(ws_list, list):
                        ws_list = [str(ws_list)]
                except json.JSONDecodeError:
                    ws_list = [ws_raw] if ws_raw else []
                canon_ws = tuple(sorted({c for u in ws_list if (c := canonicalize_workspace_path(str(u)))}))
            else:
                ws_list = []
                canon_ws = ()

            if sid in exclude_set or cid in exclude_set:
                ag_base_status[cid] = (False, "excluded_other", "explicitly_excluded_by_owner_or_active_session", canon_ws, parent_id, proj_id)
            elif row is None or not ws_list:
                ag_base_status[cid] = (False, "excluded_missing_metadata", "antigravity_missing_workspace_uris_metadata", canon_ws, parent_id, proj_id)
            elif not all(is_within_permitted_workspace(str(u), permitted_workspace) for u in ws_list):
                ag_base_status[cid] = (False, "excluded_outside_workspace", "antigravity_workspace_uri_outside_permitted_workspace", canon_ws, parent_id, proj_id)
            else:
                ag_base_status[cid] = (True, "included", "verified_antigravity_workspace_uri_within_permitted_workspace", canon_ws, parent_id, proj_id)

        def _ancestor_excluded_reason(cid: str) -> Optional[tuple[str, str]]:
            visited: set[str] = set()
            cur = ag_base_status[cid][4]
            while cur and cur not in visited:
                visited.add(cur)
                if cur in exclude_set or f"antigravity_{cur[:16]}" in exclude_set:
                    return ("excluded_other", "antigravity_parent_session_excluded")
                pst = ag_base_status.get(cur)
                if pst is None:
                    return ("excluded_missing_metadata", "antigravity_parent_metadata_missing")
                if not pst[0]:
                    return (pst[1], f"antigravity_parent_{pst[2]}")
                cur = pst[4]
            return None

        for cid in all_cids:
            ok, cat, reason, canon_ws, parent_id, proj_id = ag_base_status[cid]
            tpath = antigravity_brain_root / cid / ".system_generated" / "logs" / "transcript.jsonl"
            has_t = tpath.is_file()
            resolved = tpath.resolve() if has_t else None
            if resolved is not None and resolved in seen_paths:
                continue
            if resolved is not None:
                seen_paths.add(resolved)
            raw_bytes = resolved.stat().st_size if resolved is not None else 0
            mtime = (
                datetime.fromtimestamp(resolved.stat().st_mtime, tz=timezone.utc).isoformat()
                if resolved is not None
                else str((db_rows.get(cid) or {}).get("last_modified_time") or "")
            )
            sid = f"antigravity_{cid[:16]}"
            agent_label = "Antigravity Subagent" if parent_id else "Antigravity"

            if ok and parent_id:
                anc = _ancestor_excluded_reason(cid)
                if anc is not None:
                    ok, cat, reason = False, anc[0], anc[1]
            if ok and not has_t:
                ok, cat, reason = False, "excluded_other", "antigravity_no_transcript_file"

            candidates.append(
                SessionCandidate(
                    agent=agent_label,
                    session_id=sid,
                    raw_session_id=cid,
                    path=resolved,
                    raw_bytes=raw_bytes,
                    modified_utc=mtime,
                    included=ok,
                    exclusion_category=cat,
                    reason=reason,
                    verified_workspaces=canon_ws,
                    parent_session_id=parent_id,
                    project_identifier=proj_id,
                    metadata_source="antigravity_conversation_summaries_db",
                )
            )

    return candidates


def build_owner_verification_commands(staging_dir: Path, archive_path: Path) -> dict[str, Any]:
    """Return exact copy-paste PowerShell and bash commands for pinned Docker trufflehog, tar, and SHA-256."""
    return {
        "pinned_trufflehog_image": PINNED_TRUFFLEHOG_IMAGE,
        "powershell": {
            "trufflehog_ro_scan": (
                f'$STAGING = (Resolve-Path "{staging_dir}").Path; '
                f'docker run --rm -v "${{STAGING}}:/pwd:ro" {PINNED_TRUFFLEHOG_IMAGE} filesystem /pwd/trajectories --no-update --fail'
            ),
            "compress_after_owner_review": f'tar -czf "{archive_path}" -C "{staging_dir}" trajectories',
            "sha256_and_size": (
                f'Get-FileHash "{archive_path}" -Algorithm SHA256; '
                f'(Get-Item "{archive_path}").Length'
            ),
            "public_hf_upload_if_over_10mb": (
                f'hf upload johannn05/edgethink-gemma4-e4b-datasets "{archive_path}" '
                f'trajectories/{archive_path.name} --repo-type dataset'
            ),
        },
        "bash": {
            "trufflehog_ro_scan": (
                f'docker run --rm -v "{staging_dir}:/pwd:ro" {PINNED_TRUFFLEHOG_IMAGE} '
                "filesystem /pwd/trajectories --no-update --fail"
            ),
            "compress_after_owner_review": f'tar -czf "{archive_path}" -C "{staging_dir}" trajectories',
            "sha256_and_size": f'sha256sum "{archive_path}" && stat -c%s "{archive_path}"',
        },
    }


def _summarize_scope_by_agent(candidates: Sequence[SessionCandidate]) -> dict[str, Any]:
    """Build a privacy-safe aggregate scope report broken down by agent and exclusion category."""
    categories = (
        "included",
        "excluded_outside_workspace",
        "excluded_missing_metadata",
        "excluded_mixed_project",
        "excluded_other",
    )
    by_agent: dict[str, dict[str, int]] = {}
    totals: Counter[str] = Counter()
    for c in candidates:
        row = by_agent.setdefault(c.agent, {k: 0 for k in categories})
        row[c.exclusion_category] = row.get(c.exclusion_category, 0) + 1
        totals[c.exclusion_category] += 1
    for agent_counts in by_agent.values():
        agent_counts["discovered_total"] = sum(agent_counts[k] for k in categories)
    return {
        "discovered_total": len(candidates),
        "included_total": totals["included"],
        "excluded_total": len(candidates) - totals["included"],
        "excluded_outside_workspace": totals["excluded_outside_workspace"],
        "excluded_missing_metadata": totals["excluded_missing_metadata"],
        "excluded_mixed_project": totals["excluded_mixed_project"],
        "excluded_other": totals["excluded_other"],
        "by_agent": dict(sorted(by_agent.items())),
        "zero_out_of_scope_included": True,
    }


def prepare_trajectories(
    *,
    out_dir: Path,
    permitted_workspace: Path = REPO_ROOT,
    private_audit_path: Optional[Path] = None,
    claude_projects_root: Optional[Path] = None,
    antigravity_brain_root: Optional[Path] = None,
    antigravity_db_path: Optional[Path] = None,
    extra_dirs: Sequence[Path] = (),
    include_ids: Sequence[str] = (),
    exclude_ids: Sequence[str] = (),
    include_claude_subagents: bool = False,
    dry_run: bool = False,
    compress: bool = False,
    extra_sealed_regexes: Sequence[str] = (),
    clean_staging: bool = True,
) -> dict[str, Any]:
    """Filter strictly by workspace scope, redact, verify, and manifest trajectories strictly outside git."""
    resolved_out = validate_out_dir_outside_repo(out_dir)
    if private_audit_path is not None:
        validate_out_dir_outside_repo(private_audit_path)

    candidates = discover_session_candidates(
        permitted_workspace=permitted_workspace,
        claude_projects_root=claude_projects_root,
        antigravity_brain_root=antigravity_brain_root,
        antigravity_db_path=antigravity_db_path,
        extra_dirs=extra_dirs,
        include_ids=include_ids,
        exclude_ids=exclude_ids,
        include_claude_subagents=include_claude_subagents,
    )
    dynamic_secrets = _load_dynamic_env_secrets()
    extra_sealed = tuple(re.compile(r) for r in extra_sealed_regexes)

    # Hard assertion: zero out-of-scope sessions may ever enter the included set.
    for cand in candidates:
        if cand.included:
            if not cand.verified_workspaces or not all(
                is_within_permitted_workspace(ws, permitted_workspace) for ws in cand.verified_workspaces
            ):
                raise RuntimeError(f"Scope isolation invariant violated for {cand.session_id}")

    if not dry_run:
        traj_dir = resolved_out / "trajectories"
        if clean_staging and traj_dir.exists():
            shutil.rmtree(traj_dir)
        traj_dir.mkdir(parents=True, exist_ok=True)

    private_rows: list[dict[str, Any]] = []
    sanitized_included_rows: list[dict[str, Any]] = []
    aggregate_counts: Counter[str] = Counter()
    total_raw_included = 0
    total_redacted_included = 0
    total_raw_excluded = 0
    staged_filenames: list[str] = []

    for cand in candidates:
        path_hash = hashlib.sha256(str(cand.path or cand.raw_session_id).encode("utf-8")).hexdigest()[:12]
        private_entry: dict[str, Any] = {
            "agent": cand.agent,
            "session_id": cand.session_id,
            "raw_session_id": cand.raw_session_id,
            "metadata_source": cand.metadata_source,
            "project_identifier": cand.project_identifier,
            "verified_workspaces": list(cand.verified_workspaces),
            "parent_session_id": cand.parent_session_id,
            "raw_bytes": cand.raw_bytes,
            "modified_utc": cand.modified_utc,
            "decision": "included" if cand.included else "excluded",
            "exclusion_category": cand.exclusion_category,
            "reason": cand.reason,
        }
        if cand.included and cand.path is not None:
            total_raw_included += cand.raw_bytes
            sanitized_entry: dict[str, Any] = {
                "agent": cand.agent,
                "session_id": cand.session_id,
                "source_path_sha256_12": path_hash,
                "raw_bytes": cand.raw_bytes,
                "modified_utc": cand.modified_utc,
                "decision": "included",
                "reason": cand.reason,
                "has_verified_parent": cand.parent_session_id is not None,
            }
            if not dry_run:
                dst = resolved_out / "trajectories" / f"{cand.session_id}_redacted.jsonl"
                stats = redact_jsonl_file(
                    cand.path,
                    dst,
                    dynamic_secrets=dynamic_secrets,
                    extra_sealed_patterns=extra_sealed,
                    permitted_workspace=permitted_workspace,
                )
                staged_filenames.append(dst.name)
                sanitized_entry.update({"staged_relative_path": f"trajectories/{dst.name}", **stats})
                private_entry["staged_relative_path"] = f"trajectories/{dst.name}"
                private_entry["redacted_bytes"] = stats["redacted_bytes"]
                private_entry["redacted_sha256"] = stats["redacted_sha256"]
                total_redacted_included += stats["redacted_bytes"]
                aggregate_counts.update(stats["redaction_counts"])
            sanitized_included_rows.append(sanitized_entry)
        else:
            total_raw_excluded += cand.raw_bytes
        private_rows.append(private_entry)

    by_category: dict[str, int] = {
        "secrets": 0,
        "pii": 0,
        "private_infra": 0,
        "sealed_guard": 0,
        "unrelated_content": 0,
        "custom": 0,
    }
    for key, cnt in aggregate_counts.items():
        cat = key.split(":", 1)[0]
        by_category[cat] = by_category.get(cat, 0) + cnt

    archive_path = resolved_out.parent / f"{resolved_out.name}.tar.gz"
    archive_info: Optional[dict[str, Any]] = None
    if compress and not dry_run:
        with tarfile.open(archive_path, "w:gz") as tar:
            for fname in sorted(staged_filenames):
                fp = resolved_out / "trajectories" / fname
                tar.add(fp, arcname=f"trajectories/{fname}", recursive=False)
        val = validate_trajectory_archive(archive_path, expected_filenames=staged_filenames)
        if not val["passed"]:
            raise RuntimeError(f"Trajectory archive failed security validation: {val['errors']}")
        arch_bytes = val["archive_bytes"]
        archive_info = {
            "archive_path": str(archive_path),
            "archive_bytes": arch_bytes,
            "archive_sha256": val["archive_sha256"],
            "tar_member_file_count": val["file_member_count"],
            "tar_validation_passed": val["passed"],
            "exceeds_10mb_github_limit": arch_bytes > MAX_GITHUB_FILE_BYTES,
            "hosting_requirement": (
                "Upload to PUBLIC Hugging Face dataset repo and list https://huggingface.co/... URL in submission.yaml"
                if arch_bytes > MAX_GITHUB_FILE_BYTES
                else "Under 10 MB; may host on public HF or commit if total repo diff < 100 MB (prefer public HF)."
            ),
        }

    now_utc = datetime.now(timezone.utc).isoformat()
    scope_summary = _summarize_scope_by_agent(candidates)

    # Sanitized public-safe manifest (contains NO personal paths and NO excluded project identifiers)
    inclusion_manifest = {
        "schema": "edgethink.trajectory_sanitized_scope_manifest.v2",
        "generated_utc": now_utc,
        "dry_run": dry_run,
        "workspace_isolation_policy": "strict_canonical_commonpath_containment_only",
        "counts": {
            "total_discovered": scope_summary["discovered_total"],
            "included": scope_summary["included_total"],
            "excluded": scope_summary["excluded_total"],
            "excluded_outside_workspace": scope_summary["excluded_outside_workspace"],
            "excluded_missing_metadata": scope_summary["excluded_missing_metadata"],
            "excluded_mixed_project": scope_summary["excluded_mixed_project"],
            "excluded_other": scope_summary["excluded_other"],
            "included_raw_bytes": total_raw_included,
            "included_redacted_bytes": total_redacted_included,
            "excluded_raw_bytes": total_raw_excluded,
        },
        "scope_by_agent": scope_summary["by_agent"],
        "zero_out_of_scope_included": True,
        "included_sessions": sanitized_included_rows,
    }

    # Private owner-only audit (contains full provenance, verified workspace paths, and every excluded session)
    private_owner_audit = {
        "schema": "edgethink.trajectory_private_owner_audit.v2",
        "owner_only_do_not_publish": True,
        "generated_utc": now_utc,
        "permitted_workspace_canonical": canonicalize_workspace_path(str(permitted_workspace)),
        "scope_summary": scope_summary,
        "sessions": private_rows,
    }

    redaction_summary = {
        "schema": "edgethink.trajectory_redaction_summary.v2",
        "generated_utc": now_utc,
        "dry_run": dry_run,
        "scope_summary": scope_summary,
        "authoritative_rules": {
            "max_github_file_bytes": MAX_GITHUB_FILE_BYTES,
            "over_10mb_must_host_public_hf": True,
            "private_hf_unreadable_by_judges": True,
            "raw_logs_never_staged_in_git": True,
            "strict_workspace_containment_enforced": True,
        },
        "owner_review_gate": {
            "owner_review_required_before_publication": True,
            "secret_scanning_alone_is_insufficient": True,
            "official_trufflehog_verified": False,
            "checklist": [
                "Inspect private owner-only audit: confirm zero out-of-scope sessions included.",
                "Inspect redaction_summary.json: confirm zero sealed_guard, PII, or unrelated-content leaks.",
                f"Run TruffleHog v3.88.25 scan against staged trajectories.",
                "Validate tar archive member list, SHA-256, and anonymous download after upload.",
            ],
        },
        "redactions_by_category": by_category,
        "redactions_by_rule": dict(sorted(aggregate_counts.items())),
        "total_redactions": sum(aggregate_counts.values()),
        "archive": archive_info,
        "owner_commands": build_owner_verification_commands(resolved_out, archive_path),
    }

    if not dry_run:
        (resolved_out / "sanitized_scope_report.json").write_text(
            json.dumps(inclusion_manifest, indent=2) + "\n", encoding="utf-8"
        )
        (resolved_out / "redaction_summary.json").write_text(
            json.dumps(redaction_summary, indent=2) + "\n", encoding="utf-8"
        )
        if private_audit_path is not None:
            private_audit_path.parent.mkdir(parents=True, exist_ok=True)
            private_audit_path.write_text(
                json.dumps(private_owner_audit, indent=2) + "\n", encoding="utf-8"
            )

    return {
        "staging_dir": str(resolved_out),
        "inclusion_exclusion_manifest": inclusion_manifest,
        "private_owner_audit": private_owner_audit,
        "redaction_summary": redaction_summary,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    home = Path.home()
    p = argparse.ArgumentParser(description="Strict workspace-isolated coding-agent trajectory scrubber & packager.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="External staging dir (outside git repo).")
    p.add_argument(
        "--permitted-workspace",
        type=Path,
        default=REPO_ROOT,
        help="Exact permitted workspace root directory; only sessions strictly within this directory qualify.",
    )
    p.add_argument(
        "--private-audit-out",
        type=Path,
        default=DEFAULT_PRIVATE_AUDIT_PATH,
        help="Private owner-only per-session provenance audit path (strictly outside git repo and archive).",
    )
    p.add_argument("--claude-root", type=Path, default=home / ".claude" / "projects")
    p.add_argument("--antigravity-root", type=Path, default=home / ".gemini" / "antigravity" / "brain")
    p.add_argument(
        "--antigravity-db",
        type=Path,
        default=home / ".gemini" / "antigravity" / "conversation_summaries.db",
    )
    p.add_argument("--include-id", action="append", default=[])
    p.add_argument("--exclude-id", action="append", default=[])
    p.add_argument("--dry-run", action="store_true", help="Discover and classify sessions without copying files.")
    p.add_argument(
        "--include-claude-subagents",
        action="store_true",
        help="Also include verified in-scope Claude Code subagent transcripts under <session>/subagents/*.jsonl.",
    )
    p.add_argument("--verify-only", action="store_true", help="Run independent post-redaction verification on --out-dir.")
    p.add_argument("--compress", action="store_true", help="Create & validate .tar.gz archive after redaction.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.verify_only:
        ver = verify_staged_trajectories(args.out_dir)
        print(json.dumps(ver, indent=2), flush=True)
        return 0 if ver["passed_independent_pii_secret_sealed_check"] else 1
    result = prepare_trajectories(
        out_dir=args.out_dir,
        permitted_workspace=args.permitted_workspace,
        private_audit_path=args.private_audit_out,
        claude_projects_root=args.claude_root,
        antigravity_brain_root=args.antigravity_root,
        antigravity_db_path=args.antigravity_db,
        include_ids=args.include_id,
        exclude_ids=args.exclude_id,
        include_claude_subagents=bool(args.include_claude_subagents),
        dry_run=bool(args.dry_run),
        compress=bool(args.compress),
    )
    if not args.dry_run:
        result["redaction_summary"]["independent_verification"] = verify_staged_trajectories(args.out_dir)
        (Path(result["staging_dir"]) / "redaction_summary.json").write_text(
            json.dumps(result["redaction_summary"], indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(result["redaction_summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
