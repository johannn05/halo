"""Submission-only coding-agent trajectory filtering, redaction, and release preparation.

Preserves authoritative Halo Competition rules (AGENTS.md & competition/submission.yaml):
- Raw session logs are NEVER staged inside the git repository.
- Files > 10 MB are dropped by the competition App and total diff must stay < 100 MB; sanitized
  archives > 10 MB must be hosted on a PUBLIC Hugging Face repository and linked in `trajectories:`.
- Secret scanning alone is insufficient: this tool builds submission-only filtering, multi-pass
  redaction (secrets, PII, private infrastructure, sealed references), inclusion/exclusion manifests,
  redaction summaries, and exact pinned Docker trufflehog (:ro mount), compression, and checksum
  commands, requiring explicit owner review before any publication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tarfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]

DEFAULT_OUT_DIR = REPO_ROOT.parent / "edgethink_trajectories_sanitized_staging"
PINNED_TRUFFLEHOG_IMAGE = "trufflesecurity/trufflehog:3.88.25"
MAX_GITHUB_FILE_BYTES = 10_000_000

# Submission markers used to separate Halo Competition sessions from unrelated projects.
SUBMISSION_KEYWORDS = (
    "halo-competition",
    "halo-private",
    "edgethink",
    "h3-qat-4",
    "h3_qat_4",
    "ft-gemma",
    "whitecircle/halo",
    "gemma-4-e4b-it",
)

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
    # --- PII ---
    ("pii", "windows_user_path", re.compile(r"(?i)[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"'`,;)>}\]]+"), "<REDACTED_USER_HOME>"),
    ("pii", "macos_user_path", re.compile(r"/Users/[^/\s\"'`,;)>}\]]+"), "<REDACTED_USER_HOME>"),
    ("pii", "linux_home_path", re.compile(r"/home/[^/\s\"'`,;)>}\]]+"), "<REDACTED_USER_HOME>"),
    ("pii", "phone_context", re.compile(r"(?i)\b(phone|tel|mobile|cell)[ \t]*[:=][ \t]*[\+\d][\d\- \t\(\)]{7,18}\d"), r"\1: [REDACTED_PHONE]"),
    # --- Private Infrastructure Details ---
    ("private_infra", "private_ipv4", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"), "[REDACTED_PRIVATE_IP]"),
    ("private_infra", "aws_account_arn", re.compile(r"arn:aws:[a-z0-9\-]+:[a-z0-9\-]*:\d{12}:[^\s\"']+"), "[REDACTED_AWS_ARN]"),
    ("private_infra", "modal_internal_id", re.compile(r"\b(?:ta|fc|im|ap|sb)-[0-9A-Za-z]{20,}\b"), "[REDACTED_MODAL_ID]"),
    ("private_infra", "unc_network_path", re.compile(r"\\\\[A-Za-z0-9_.\-]+\\[A-Za-z0-9_.\-$]+"), "[REDACTED_UNC_PATH]"),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# Sealed benchmark file/content patterns that must never leak into public trajectories.
_SEALED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\breference[\\/](?:datasets[\\/])?(?:math500|aime_202[456]|sealed)"),
    re.compile(r"(?i)SEALED_REFERENCE_ITEM"),
)


@dataclass(frozen=True)
class SessionCandidate:
    agent: str  # "Claude Code" | "Antigravity"
    session_id: str
    path: Path
    raw_bytes: int
    modified_utc: str
    included: bool
    reason: str
    matched_markers: tuple[str, ...]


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
# A rule runs ONLY if None (always run) or at least one token matches in `out.lower()`.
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
    "windows_user_path": ("users\\", "users/"),
    "macos_user_path": ("/users/",),
    "linux_home_path": ("/home/",),
    "phone_context": ("phone", "tel", "mobile", "cell"),
    "private_ipv4": ("10.", "192.168.", "172."),
    "aws_account_arn": ("arn:aws:",),
    "modal_internal_id": ("ta-", "fc-", "im-", "ap-", "sb-"),
    "unc_network_path": ("\\\\",),
}


def redact_text(
    text: str,
    *,
    dynamic_secrets: Sequence[str] = (),
    extra_sealed_patterns: Sequence[re.Pattern[str]] = (),
    extra_custom_patterns: Sequence[tuple[str, re.Pattern[str], str]] = (),
) -> tuple[str, Counter[str]]:
    """Apply deterministic multi-pass redaction for secrets, PII, private infra, and sealed refs."""
    counts: Counter[str] = Counter()
    if len(text) < 6 and not dynamic_secrets and not extra_sealed_patterns and not extra_custom_patterns:
        return text, counts
    out = text

    # 1. Exact dynamic runtime secrets (never echoed)
    for secret_val in dynamic_secrets:
        if secret_val and secret_val in out:
            n_hits = out.count(secret_val)
            out = out.replace(secret_val, "[REDACTED_ENV_SECRET]")
            counts["secrets:dynamic_env_secret"] += n_hits

    low = out.lower()

    # 2. Sealed content guard — redact line/segment if sealed marker appears
    if extra_sealed_patterns or "reference" in low or "sealed_reference_item" in low:
        for pat in (*_SEALED_PATTERNS, *extra_sealed_patterns):
            if pat.search(out):
                out, n_sub = pat.subn("[REDACTED_SEALED_PATH]", out)
                counts["sealed_guard:sealed_reference"] += n_sub
                low = out.lower()

    # 3. Built-in regex rules (guarded by exact lowercase substring pre-checks for 20x speedup)
    for cat, name, pat, repl in REDACTION_RULES:
        hints = _RULE_FAST_HINTS.get(name)
        if hints is not None and not any(h in low for h in hints):
            continue
        out, n_sub = pat.subn(repl, out)
        if n_sub:
            counts[f"{cat}:{name}"] += n_sub
            low = out.lower()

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
) -> Any:
    if isinstance(value, str):
        # If a string carries a sealed reference payload marker, scrub whole payload cleanly.
        for pat in extra_sealed_patterns:
            if pat.search(value):
                counts["sealed_guard:dropped_sealed_block"] += 1
                return "[REDACTED_SEALED_REFERENCE_CONTENT]"
        cleaned, c = redact_text(
            value,
            dynamic_secrets=dynamic_secrets,
            extra_sealed_patterns=extra_sealed_patterns,
            extra_custom_patterns=extra_custom_patterns,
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
            )
            for v in value
        ]
    if isinstance(value, dict):
        out_dict: dict[Any, Any] = {}
        for k, v in value.items():
            clean_k = (
                _redact_json_value(
                    k,
                    dynamic_secrets=dynamic_secrets,
                    extra_sealed_patterns=extra_sealed_patterns,
                    extra_custom_patterns=extra_custom_patterns,
                    counts=counts,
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
) -> dict[str, Any]:
    """Stream-redact a JSONL transcript line by line without loading huge archives into RAM."""
    counts: Counter[str] = Counter()
    line_count = 0
    json_lines = 0
    raw_fallback_lines = 0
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
                )
                fout.write(json.dumps(cleaned_obj, ensure_ascii=False) + "\n")
                json_lines += 1
            except json.JSONDecodeError:
                cleaned_str, c = redact_text(
                    stripped,
                    dynamic_secrets=dynamic_secrets,
                    extra_sealed_patterns=extra_sealed_patterns,
                    extra_custom_patterns=extra_custom_patterns,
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


def _inspect_submission_relevance(path: Path, *, max_probe_bytes: int = 262_144) -> tuple[bool, tuple[str, ...]]:
    """Inspect head+tail chunks + path slug to decide whether a session belongs to this submission."""
    low_path = str(path).lower()
    matched: set[str] = set()
    for kw in SUBMISSION_KEYWORDS:
        if kw in low_path:
            matched.add(kw)
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            head = fh.read(max_probe_bytes).decode("utf-8", errors="replace").lower()
            tail = ""
            if size > max_probe_bytes:
                fh.seek(max(0, size - max_probe_bytes))
                tail = fh.read(max_probe_bytes).decode("utf-8", errors="replace").lower()
        sample = head + "\n" + tail
        for kw in SUBMISSION_KEYWORDS:
            if kw in sample:
                matched.add(kw)
    except OSError:
        return False, ()
    # Require explicit Halo/EdgeThink submission markers to avoid pulling unrelated sessions.
    strong = {"halo-competition", "halo-private", "edgethink", "h3-qat-4", "h3_qat_4", "ft-gemma", "whitecircle/halo"}
    is_submission = bool(matched & strong)
    return is_submission, tuple(sorted(matched))


def discover_session_candidates(
    *,
    claude_projects_root: Optional[Path] = None,
    antigravity_brain_root: Optional[Path] = None,
    extra_dirs: Sequence[Path] = (),
    include_ids: Sequence[str] = (),
    exclude_ids: Sequence[str] = (),
) -> list[SessionCandidate]:
    """Discover Claude Code and Antigravity session JSONLs and classify submission inclusion/exclusion."""
    include_set = set(include_ids)
    exclude_set = set(exclude_ids)
    candidates: list[SessionCandidate] = []
    seen_paths: set[Path] = set()

    def _add(agent: str, session_id: str, path: Path, default_reason_excl: Optional[str] = None) -> None:
        resolved = path.resolve()
        if resolved in seen_paths or not resolved.is_file():
            return
        seen_paths.add(resolved)
        st = resolved.stat()
        mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
        is_rel, markers = _inspect_submission_relevance(resolved)
        if session_id in exclude_set:
            included, reason = False, "explicitly_excluded_by_owner"
        elif session_id in include_set:
            included, reason = True, "explicitly_included_by_owner"
        elif default_reason_excl is not None:
            included, reason = False, default_reason_excl
        elif is_rel:
            included, reason = True, f"matched_submission_markers({','.join(markers[:4])})"
        else:
            included, reason = False, "unrelated_session_no_submission_markers"
        candidates.append(
            SessionCandidate(
                agent=agent,
                session_id=session_id,
                path=resolved,
                raw_bytes=st.st_size,
                modified_utc=mtime,
                included=included,
                reason=reason,
                matched_markers=markers,
            )
        )

    # 1. Claude Code sessions (~/.claude/projects/<project_slug>/*.jsonl)
    if claude_projects_root and claude_projects_root.is_dir():
        for proj_dir in sorted(claude_projects_root.iterdir()):
            if not proj_dir.is_dir():
                continue
            slug_low = proj_dir.name.lower()
            is_halo_slug = "halo-competition" in slug_low or "halo-private" in slug_low
            # Exclude sibling experimental worktree dirs unless explicitly included
            is_other_worktree = "halo-private-" in slug_low
            for jsonl in sorted(proj_dir.glob("*.jsonl")):
                sid = f"claude_{jsonl.stem[:16]}"
                if is_other_worktree:
                    _add("Claude Code", sid, jsonl, default_reason_excl="excluded_sibling_worktree_project")
                elif not is_halo_slug:
                    _add("Claude Code", sid, jsonl, default_reason_excl="excluded_unrelated_claude_project")
                else:
                    _add("Claude Code", sid, jsonl)

    # 2. Antigravity sessions (~/.gemini/antigravity/brain/<conv_id>/.system_generated/logs/transcript.jsonl)
    if antigravity_brain_root and antigravity_brain_root.is_dir():
        for conv_dir in sorted(antigravity_brain_root.iterdir()):
            if not conv_dir.is_dir():
                continue
            tpath = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
            if tpath.is_file():
                sid = f"antigravity_{conv_dir.name[:16]}"
                _add("Antigravity", sid, tpath)

    # 3. Extra explicit directories (e.g. previously exported external staging folder)
    for extra in extra_dirs:
        if extra.is_dir():
            for jsonl in sorted(extra.glob("*.jsonl")):
                agent = "Antigravity" if "antigravity" in jsonl.name.lower() else "Claude Code"
                sid = jsonl.stem[:32]
                _add(agent, sid, jsonl)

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


def prepare_trajectories(
    *,
    out_dir: Path,
    claude_projects_root: Optional[Path] = None,
    antigravity_brain_root: Optional[Path] = None,
    extra_dirs: Sequence[Path] = (),
    include_ids: Sequence[str] = (),
    exclude_ids: Sequence[str] = (),
    dry_run: bool = False,
    compress: bool = False,
    extra_sealed_regexes: Sequence[str] = (),
) -> dict[str, Any]:
    """Filter, redact, and manifest submission-only trajectories strictly outside the git tree."""
    resolved_out = validate_out_dir_outside_repo(out_dir)
    candidates = discover_session_candidates(
        claude_projects_root=claude_projects_root,
        antigravity_brain_root=antigravity_brain_root,
        extra_dirs=extra_dirs,
        include_ids=include_ids,
        exclude_ids=exclude_ids,
    )
    dynamic_secrets = _load_dynamic_env_secrets()
    extra_sealed = tuple(re.compile(r) for r in extra_sealed_regexes)

    manifest_rows: list[dict[str, Any]] = []
    aggregate_counts: Counter[str] = Counter()
    total_raw_included = 0
    total_redacted_included = 0
    total_raw_excluded = 0

    if not dry_run:
        (resolved_out / "trajectories").mkdir(parents=True, exist_ok=True)

    for cand in candidates:
        # Never record raw local username paths in manifests: keep sanitized relative/hashed source id.
        path_hash = hashlib.sha256(str(cand.path).encode("utf-8")).hexdigest()[:12]
        entry: dict[str, Any] = {
            "agent": cand.agent,
            "session_id": cand.session_id,
            "source_basename": cand.path.name,
            "source_path_sha256_12": path_hash,
            "raw_bytes": cand.raw_bytes,
            "modified_utc": cand.modified_utc,
            "decision": "included" if cand.included else "excluded",
            "reason": cand.reason,
            "matched_markers": list(cand.matched_markers),
        }
        if cand.included:
            total_raw_included += cand.raw_bytes
            if not dry_run:
                dst = resolved_out / "trajectories" / f"{cand.session_id}_redacted.jsonl"
                stats = redact_jsonl_file(
                    cand.path,
                    dst,
                    dynamic_secrets=dynamic_secrets,
                    extra_sealed_patterns=extra_sealed,
                )
                entry.update(
                    {
                        "staged_relative_path": f"trajectories/{dst.name}",
                        **stats,
                    }
                )
                total_redacted_included += stats["redacted_bytes"]
                aggregate_counts.update(stats["redaction_counts"])
        else:
            total_raw_excluded += cand.raw_bytes
        manifest_rows.append(entry)

    by_category: dict[str, int] = {"secrets": 0, "pii": 0, "private_infra": 0, "sealed_guard": 0, "custom": 0}
    for key, cnt in aggregate_counts.items():
        cat = key.split(":", 1)[0]
        by_category[cat] = by_category.get(cat, 0) + cnt

    archive_path = resolved_out.parent / f"{resolved_out.name}.tar.gz"
    archive_info: Optional[dict[str, Any]] = None
    if compress and not dry_run:
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(resolved_out / "trajectories", arcname="trajectories")
        arch_bytes = archive_path.stat().st_size
        archive_info = {
            "archive_path": str(archive_path),
            "archive_bytes": arch_bytes,
            "archive_sha256": sha256_file(archive_path),
            "exceeds_10mb_github_limit": arch_bytes > MAX_GITHUB_FILE_BYTES,
            "hosting_requirement": (
                "Upload to PUBLIC Hugging Face dataset repo and list https://huggingface.co/... URL in submission.yaml"
                if arch_bytes > MAX_GITHUB_FILE_BYTES
                else "Under 10 MB; may host on public HF or commit if total repo diff < 100 MB (prefer public HF)."
            ),
        }

    now_utc = datetime.now(timezone.utc).isoformat()
    inclusion_manifest = {
        "schema": "edgethink.trajectory_inclusion_manifest.v1",
        "generated_utc": now_utc,
        "dry_run": dry_run,
        "counts": {
            "total_discovered": len(manifest_rows),
            "included": sum(1 for r in manifest_rows if r["decision"] == "included"),
            "excluded": sum(1 for r in manifest_rows if r["decision"] == "excluded"),
            "included_raw_bytes": total_raw_included,
            "included_redacted_bytes": total_redacted_included,
            "excluded_raw_bytes": total_raw_excluded,
        },
        "sessions": manifest_rows,
    }
    redaction_summary = {
        "schema": "edgethink.trajectory_redaction_summary.v1",
        "generated_utc": now_utc,
        "dry_run": dry_run,
        "authoritative_rules": {
            "max_github_file_bytes": MAX_GITHUB_FILE_BYTES,
            "over_10mb_must_host_public_hf": True,
            "private_hf_unreadable_by_judges": True,
            "raw_logs_never_staged_in_git": True,
        },
        "owner_review_gate": {
            "owner_review_required_before_publication": True,
            "secret_scanning_alone_is_insufficient": True,
            "official_trufflehog_verified": False,
            "checklist": [
                "Inspect inclusion_exclusion_manifest.json: verify zero unrelated projects/sessions included.",
                "Inspect redaction_summary.json: verify zero sealed_guard leaks or unexpected private infra.",
                f"Run pinned Docker trufflehog (:ro mount): {PINNED_TRUFFLEHOG_IMAGE}.",
                "Manually spot-check redacted transcripts before compressing or uploading anywhere.",
            ],
        },
        "redactions_by_category": by_category,
        "redactions_by_rule": dict(sorted(aggregate_counts.items())),
        "total_redactions": sum(aggregate_counts.values()),
        "archive": archive_info,
        "owner_commands": build_owner_verification_commands(resolved_out, archive_path),
    }

    if not dry_run:
        (resolved_out / "inclusion_exclusion_manifest.json").write_text(
            json.dumps(inclusion_manifest, indent=2) + "\n", encoding="utf-8"
        )
        (resolved_out / "redaction_summary.json").write_text(
            json.dumps(redaction_summary, indent=2) + "\n", encoding="utf-8"
        )

    return {
        "staging_dir": str(resolved_out),
        "inclusion_exclusion_manifest": inclusion_manifest,
        "redaction_summary": redaction_summary,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    home = Path.home()
    p = argparse.ArgumentParser(description="Submission-only coding-agent trajectory scrubber & packager.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="External staging dir (outside git repo).")
    p.add_argument("--claude-root", type=Path, default=home / ".claude" / "projects")
    p.add_argument("--antigravity-root", type=Path, default=home / ".gemini" / "antigravity" / "brain")
    p.add_argument("--extra-dir", type=Path, action="append", default=[])
    p.add_argument("--include-id", action="append", default=[])
    p.add_argument("--exclude-id", action="append", default=[])
    p.add_argument("--dry-run", action="store_true", help="Discover and classify sessions without copying files.")
    p.add_argument("--compress", action="store_true", help="Create .tar.gz archive after redaction (still requires trufflehog + owner review).")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = prepare_trajectories(
        out_dir=args.out_dir,
        claude_projects_root=args.claude_root,
        antigravity_brain_root=args.antigravity_root,
        extra_dirs=args.extra_dir,
        include_ids=args.include_id,
        exclude_ids=args.exclude_id,
        dry_run=bool(args.dry_run),
        compress=bool(args.compress),
    )
    print(json.dumps(result["redaction_summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
