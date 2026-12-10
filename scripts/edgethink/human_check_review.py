"""Local strictly blinded human-review CLI and localhost web UI for human_check_30.jsonl.

Displays ONE problem and trajectory at a time with ZERO model identities, ZERO LLM auditor
labels (Flash/Pro), and ZERO gold answers or scores. Records derivation validity, final-answer
correctness, primary/secondary error category, error location stage & verbatim quote, self-correction,
uncertainty, ambiguity, and free-text notes.

Supports atomic save/resume to a separate completed JSONL file (preserving the input packet's
SHA-256 unchanged) and writes a tamper-evident lockfile before `--score-human-check` may reveal
auditor results.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]

DEFAULT_PACKET = REPO_ROOT / "artifacts" / "mechanistic_audit" / "human_check_30.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "artifacts" / "mechanistic_audit" / "human_check_30_completed.jsonl"
DEFAULT_LOCK = REPO_ROOT / "artifacts" / "mechanistic_audit" / "human_check_30_locked.json"

ALLOWED_LABELS = (
    "valid_reasoning",
    "setup_misread",
    "algebraic_manipulation",
    "arithmetic_slip",
    "logic_leap",
    "loop_degeneration",
    "premature_abandonment",
    "format_box_failure",
)
FINAL_ANSWER_STATES = ("correct", "incorrect", "missing_or_unboxed", "uncertain")
ERROR_LOCATION_STAGES = ("none", "early_0_25pct", "mid_25_60pct", "late_60_100pct", "final_answer_only")
SELF_CORRECTION_STATES = ("none", "successful_self_correction", "failed_self_correction", "introduced_error")
UNCERTAINTY_LEVELS = ("low", "medium", "high")

# Strict allowlist of fields shown to the human reviewer (prevents accidental blinding leaks).
BLIND_DISPLAY_FIELDS = frozenset({
    "blind_id",
    "suite",
    "problem",
    "trajectory",
    "trajectory_truncated_for_audit",
    "raw_num_tokens",
    "raw_truncated_flag",
    "allowed_labels",
})
FORBIDDEN_BLIND_KEYS = frozenset({
    "model_id",
    "model",
    "gold",
    "gold_answer",
    "gold_strict_correct",
    "flash_label",
    "pro_label",
    "auditor_label",
    "judge_model",
    "rationale",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_packet_strictly_blind(rows: Sequence[Mapping[str, Any]]) -> None:
    """Fail loud if any forbidden unblinded key appears in the review packet."""
    for idx, row in enumerate(rows):
        bad = set(row.keys()) & FORBIDDEN_BLIND_KEYS
        if bad:
            raise ValueError(f"blinding violation at row {idx} ({row.get('blind_id')}): forbidden keys {sorted(bad)}")


def load_blind_packet(packet_path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in packet_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert_packet_strictly_blind(rows)
    return rows


def load_saved_annotations(out_path: Path) -> dict[str, dict[str, Any]]:
    if not out_path.is_file():
        return {}
    saved: dict[str, dict[str, Any]] = {}
    for ln in out_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        saved[str(rec["blind_id"])] = rec
    return saved


def validate_human_annotation(ann: Mapping[str, Any], trajectory: str = "") -> dict[str, Any]:
    """Validate and normalize one blinded human annotation record."""
    label = ann.get("human_label")
    if label not in ALLOWED_LABELS:
        raise ValueError(f"human_label must be one of {ALLOWED_LABELS}, got {label!r}")
    sec = ann.get("human_secondary_label")
    if sec is not None and sec != "" and sec not in ALLOWED_LABELS:
        raise ValueError(f"human_secondary_label must be None or one of {ALLOWED_LABELS}, got {sec!r}")
    if sec == "":
        sec = None

    deriv_valid = ann.get("human_derivation_valid")
    if not isinstance(deriv_valid, bool):
        raise ValueError("human_derivation_valid must be a boolean")

    final_ans = ann.get("human_final_answer_correct")
    if final_ans not in FINAL_ANSWER_STATES:
        raise ValueError(f"human_final_answer_correct must be one of {FINAL_ANSWER_STATES}, got {final_ans!r}")

    stage = ann.get("human_error_location_stage", "none" if label == "valid_reasoning" else "mid_25_60pct")
    if stage not in ERROR_LOCATION_STAGES:
        raise ValueError(f"human_error_location_stage must be one of {ERROR_LOCATION_STAGES}, got {stage!r}")

    self_corr = ann.get("human_self_correction", "none")
    if self_corr not in SELF_CORRECTION_STATES:
        raise ValueError(f"human_self_correction must be one of {SELF_CORRECTION_STATES}, got {self_corr!r}")

    uncertainty = ann.get("human_uncertainty", "low")
    if uncertainty not in UNCERTAINTY_LEVELS:
        raise ValueError(f"human_uncertainty must be one of {UNCERTAINTY_LEVELS}, got {uncertainty!r}")

    ambiguous = bool(ann.get("human_ambiguous", uncertainty == "high"))
    quote_raw = ann.get("human_first_error_quote")
    quote = str(quote_raw).strip() if quote_raw else None
    quote_exact_match = bool(quote and trajectory and quote in trajectory) if quote else None
    notes = str(ann.get("human_notes") or "").strip()

    return {
        "blind_id": str(ann["blind_id"]),
        "suite": str(ann.get("suite") or ""),
        "human_derivation_valid": deriv_valid,
        "human_final_answer_correct": final_ans,
        "human_label": label,
        "human_secondary_label": sec,
        "human_error_location_stage": stage,
        "human_first_error_quote": quote,
        "human_quote_exact_match": quote_exact_match,
        "human_self_correction": self_corr,
        "human_uncertainty": uncertainty,
        "human_ambiguous": ambiguous,
        "human_notes": notes,
        "annotated_utc": str(ann.get("annotated_utc") or datetime.now(timezone.utc).isoformat()),
    }


def save_annotations_atomic(
    packet_rows: Sequence[Mapping[str, Any]],
    annotations: Mapping[str, Mapping[str, Any]],
    out_path: Path,
    lock_path: Path,
) -> None:
    """Atomically write current annotations in packet order; refuses writes once locked."""
    if lock_path.is_file():
        raise RuntimeError(
            f"Human annotations are LOCKED at {lock_path}. Do not edit labels after locking/revealing auditor results."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for row in packet_rows:
            bid = str(row["blind_id"])
            if bid in annotations:
                fh.write(json.dumps(annotations[bid], ensure_ascii=False) + "\n")
    tmp.replace(out_path)


def lock_human_annotations(
    packet_path: Path,
    completed_path: Path,
    lock_path: Path,
    *,
    reviewer: str = "@johannn05",
) -> dict[str, Any]:
    """Verify 100% completion and write tamper-evident lockfile prior to revealing Flash/Pro results."""
    if lock_path.is_file():
        return json.loads(lock_path.read_text(encoding="utf-8"))
    packet = load_blind_packet(packet_path)
    saved = load_saved_annotations(completed_path)
    missing = [str(r["blind_id"]) for r in packet if str(r["blind_id"]) not in saved]
    if missing:
        raise ValueError(
            f"Cannot lock human review: {len(missing)}/{len(packet)} items incomplete "
            f"(first missing: {missing[:3]}). Complete all items before locking."
        )
    # Re-validate every row
    for row in packet:
        validate_human_annotation(saved[str(row["blind_id"])], trajectory=str(row.get("trajectory") or ""))
    lock_doc = {
        "schema": "edgethink.human_check_lock.v1",
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer,
        "count": len(packet),
        "packet_sha256": sha256_file(packet_path),
        "completed_file": str(completed_path.name),
        "completed_sha256": sha256_file(completed_path),
        "locked_before_auditor_reveal": True,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_doc, indent=2) + "\n", encoding="utf-8")
    return lock_doc


def verify_lock_integrity(completed_path: Path, lock_path: Path) -> dict[str, Any]:
    """Verify that the human lockfile exists and matches the completed JSONL SHA-256."""
    if not lock_path.is_file():
        raise RuntimeError(
            f"Human lockfile missing ({lock_path}). Lock completed human labels with "
            "`python scripts/edgethink/human_check_review.py --lock` BEFORE revealing auditor results."
        )
    if not completed_path.is_file():
        raise FileNotFoundError(f"Completed human annotations not found: {completed_path}")
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(completed_path)
    if actual_sha != lock_doc.get("completed_sha256"):
        raise ValueError(
            f"Human annotations modified after locking! SHA-256 {actual_sha} != locked {lock_doc.get('completed_sha256')}"
        )
    return lock_doc


def _prompt_choice(prompt: str, choices: Sequence[str], default: Optional[str] = None) -> str:
    numbered = ", ".join(f"{i+1}={c}" for i, c in enumerate(choices))
    while True:
        suffix = f" [default={default}]" if default else ""
        raw = input(f"{prompt} ({numbered}){suffix}: ").strip()
        if not raw and default is not None:
            return default
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(choices):
                return choices[idx]
        if raw in choices:
            return raw
        print(f"  Invalid choice {raw!r}; pick 1..{len(choices)} or exact name.")


def _prompt_bool(prompt: str, default: Optional[bool] = None) -> bool:
    d_txt = "y" if default is True else ("n" if default is False else "")
    while True:
        raw = input(f"{prompt} (y/n){f' [{d_txt}]' if d_txt else ''}: ").strip().lower()
        if not raw and default is not None:
            return default
        if raw in ("y", "yes", "true", "1"):
            return True
        if raw in ("n", "no", "false", "0"):
            return False
        print("  Enter y or n.")


def run_cli_review(packet_path: Path, out_path: Path, lock_path: Path) -> int:
    """Interactive terminal review loop: one blinded trajectory at a time with save/resume."""
    if lock_path.is_file():
        print(f"Review is already LOCKED at {lock_path}. No further edits permitted.")
        return 0
    packet = load_blind_packet(packet_path)
    saved = load_saved_annotations(out_path)
    idx = next((i for i, r in enumerate(packet) if str(r["blind_id"]) not in saved), 0)

    while True:
        row = packet[idx]
        bid = str(row["blind_id"])
        existing = saved.get(bid)
        done_count = len(saved)
        print("\n" + "=" * 88)
        print(
            f"BLINDED HUMAN REVIEW | Item {idx + 1}/{len(packet)} | Completed: {done_count}/{len(packet)} | "
            f"ID: {bid} | Suite: {row['suite']} | Raw tokens: {row.get('raw_num_tokens')} | "
            f"Raw truncated: {row.get('raw_truncated_flag')} | Audit truncated: {row.get('trajectory_truncated_for_audit')}"
        )
        print("STRICT BLINDING ACTIVE: No model identity, LLM label, or gold answer/score is loaded.")
        if existing:
            print(f"[SAVED LABEL: {existing['human_label']} | deriv_valid={existing['human_derivation_valid']} | ans={existing['human_final_answer_correct']}]")
        print("=" * 88)
        print("\n--- PROBLEM ---\n")
        print(str(row["problem"]))
        print("\n--- MODEL TRAJECTORY ---\n")
        print(str(row["trajectory"]))
        print("\n" + "-" * 88)
        action = input(
            "Action: [a]nnotate/edit, [n]ext, [p]rev, [u]nreviewed next, [j]ump #, [l]ock (when 30/30), [q]uit & save: "
        ).strip().lower()

        if action in ("q", "quit"):
            save_annotations_atomic(packet, saved, out_path, lock_path)
            print(f"Saved {len(saved)}/{len(packet)} annotations to {out_path}.")
            return 0
        if action in ("n", "next"):
            idx = (idx + 1) % len(packet)
            continue
        if action in ("p", "prev"):
            idx = (idx - 1) % len(packet)
            continue
        if action in ("u", "unreviewed"):
            nxt = next((i for i, r in enumerate(packet) if str(r["blind_id"]) not in saved), None)
            if nxt is None:
                print("All 30/30 items are annotated! Enter 'l' to lock.")
            else:
                idx = nxt
            continue
        if action.startswith("j"):
            num_s = action[1:].strip() or input(f"Jump to item (1..{len(packet)}): ").strip()
            if num_s.isdigit() and 1 <= int(num_s) <= len(packet):
                idx = int(num_s) - 1
            continue
        if action in ("l", "lock"):
            save_annotations_atomic(packet, saved, out_path, lock_path)
            try:
                lock_doc = lock_human_annotations(packet_path, out_path, lock_path)
                print(f"LOCKED {lock_doc['count']}/{len(packet)} labels -> {lock_path} (SHA-256 {lock_doc['completed_sha256']}).")
                print(
                    "Now score against Flash/Pro:\n"
                    f"  python scripts/edgethink/mechanistic_error_audit.py --score-human-check "
                    f"--human-completed {out_path} --human-lock {lock_path}"
                )
                return 0
            except ValueError as exc:
                print(f"Lock refused: {exc}")
                continue
        if action in ("a", "annotate", ""):
            deriv_valid = _prompt_bool(
                "1. Is the reasoning derivation valid (no decisive math/logic error)?",
                default=existing["human_derivation_valid"] if existing else None,
            )
            final_ans = _prompt_choice(
                "2. Final answer correctness (judge independently from derivation/problem)",
                FINAL_ANSWER_STATES,
                default=existing["human_final_answer_correct"] if existing else None,
            )
            default_lbl = existing["human_label"] if existing else ("valid_reasoning" if deriv_valid else None)
            primary = _prompt_choice("3. Primary category", ALLOWED_LABELS, default=default_lbl)
            sec_raw = input(
                f"4. Secondary category (optional; Enter for none; choices: {', '.join(ALLOWED_LABELS)}): "
            ).strip()
            sec = sec_raw if sec_raw in ALLOWED_LABELS else None
            default_stage = "none" if primary == "valid_reasoning" else (existing["human_error_location_stage"] if existing else "mid_25_60pct")
            stage = _prompt_choice("5. First-error location stage", ERROR_LOCATION_STAGES, default=default_stage)
            quote = input("6. Exact verbatim quote of first error (optional; Enter to skip): ").strip() or None
            if quote and quote not in str(row["trajectory"]):
                print("  Note: quote was not an exact substring of the displayed trajectory (recorded anyway).")
            self_corr = _prompt_choice(
                "7. Self-correction behavior",
                SELF_CORRECTION_STATES,
                default=existing["human_self_correction"] if existing else "none",
            )
            uncertainty = _prompt_choice(
                "8. Your rating uncertainty",
                UNCERTAINTY_LEVELS,
                default=existing["human_uncertainty"] if existing else "low",
            )
            ambiguous = _prompt_bool(
                "9. Mark item as ambiguous/borderline?",
                default=existing["human_ambiguous"] if existing else (uncertainty == "high"),
            )
            notes = input("10. Free-text notes (optional): ").strip()
            ann = validate_human_annotation(
                {
                    "blind_id": bid,
                    "suite": row["suite"],
                    "human_derivation_valid": deriv_valid,
                    "human_final_answer_correct": final_ans,
                    "human_label": primary,
                    "human_secondary_label": sec,
                    "human_error_location_stage": stage,
                    "human_first_error_quote": quote,
                    "human_self_correction": self_corr,
                    "human_uncertainty": uncertainty,
                    "human_ambiguous": ambiguous,
                    "human_notes": notes,
                },
                trajectory=str(row["trajectory"]),
            )
            saved[bid] = ann
            save_annotations_atomic(packet, saved, out_path, lock_path)
            print(f"Saved {bid} ({len(saved)}/{len(packet)} complete).")
            nxt = next((i for i in range(idx + 1, len(packet)) if str(packet[i]["blind_id"]) not in saved), None)
            if nxt is not None:
                idx = nxt


def _render_web_page(
    packet: Sequence[Mapping[str, Any]],
    saved: Mapping[str, Mapping[str, Any]],
    idx: int,
    locked: bool,
    message: str = "",
) -> str:
    row = packet[idx]
    bid = str(row["blind_id"])
    cur = saved.get(bid, {})

    def _opts(values: Sequence[str], selected: Optional[str], include_blank: bool = False) -> str:
        parts = ['<option value="">-- none --</option>'] if include_blank else []
        for v in values:
            sel = " selected" if v == selected else ""
            parts.append(f'<option value="{html.escape(v)}"{sel}>{html.escape(v)}</option>')
        return "".join(parts)

    dis = " disabled" if locked else ""
    msg_html = f'<div class="msg">{html.escape(message)}</div>' if message else ""
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Blinded Human Audit ({idx+1}/{len(packet)})</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:20px auto;padding:0 16px;background:#fafafa;color:#111}}
.bar{{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;background:#1e293b;color:#fff;border-radius:6px}}
.box{{background:#fff;border:1px solid #d1d5db;border-radius:6px;padding:14px;margin:12px 0}}
pre{{white-space:pre-wrap;word-break:break-word;max-height:460px;overflow:auto;background:#f8fafc;padding:12px;border-radius:4px;font-size:13px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
label{{display:block;font-weight:600;margin-bottom:4px;font-size:13px}}
select,input[type=text],textarea{{width:100%;padding:6px;border:1px solid #9ca3af;border-radius:4px;box-sizing:border-box}}
button,a.btn{{display:inline-block;padding:8px 14px;border-radius:4px;text-decoration:none;border:none;cursor:pointer;font-weight:600}}
.primary{{background:#2563eb;color:#fff}} .lock{{background:#b91c1c;color:#fff}} .nav{{background:#e5e7eb;color:#111}}
.msg{{background:#ecfdf5;border:1px solid #10b981;padding:10px;border-radius:6px;margin:10px 0}}
</style></head><body>
<div class="bar">
  <div><strong>BLINDED HUMAN AUDIT</strong> — Item {idx+1}/{len(packet)} ({len(saved)}/{len(packet)} completed) | <code>{html.escape(bid)}</code> | {html.escape(str(row['suite']))}</div>
  <div>Tokens: {row.get('raw_num_tokens')} | Truncated: {row.get('raw_truncated_flag')} | Audit-trunc: {row.get('trajectory_truncated_for_audit')}</div>
</div>
<div style="margin:10px 0;font-size:13px;color:#374151">
  Strict blinding active: zero model names, zero LLM auditor labels, zero gold scores loaded.
  <a class="btn nav" href="/?idx={(idx-1)%len(packet)}">Prev</a>
  <a class="btn nav" href="/?idx={(idx+1)%len(packet)}">Next</a>
</div>
{msg_html}
<div class="box"><h3>Problem</h3><pre>{html.escape(str(row['problem']))}</pre></div>
<div class="box"><h3>Model Trajectory</h3><pre>{html.escape(str(row['trajectory']))}</pre></div>
<div class="box">
<form method="POST" action="/save?idx={idx}">
  <input type="hidden" name="blind_id" value="{html.escape(bid)}">
  <div class="grid">
    <div><label>Derivation Valid?</label>
      <select name="human_derivation_valid"{dis}>
        <option value="true"{' selected' if cur.get('human_derivation_valid') is True else ''}>true (valid reasoning)</option>
        <option value="false"{' selected' if cur.get('human_derivation_valid') is False else ''}>false (contains error)</option>
      </select></div>
    <div><label>Final Answer Correctness</label>
      <select name="human_final_answer_correct"{dis}>{_opts(FINAL_ANSWER_STATES, cur.get('human_final_answer_correct'))}</select></div>
    <div><label>Primary Category</label>
      <select name="human_label"{dis}>{_opts(ALLOWED_LABELS, cur.get('human_label'))}</select></div>
    <div><label>Secondary Category (optional)</label>
      <select name="human_secondary_label"{dis}>{_opts(ALLOWED_LABELS, cur.get('human_secondary_label'), include_blank=True)}</select></div>
    <div><label>First-Error Location Stage</label>
      <select name="human_error_location_stage"{dis}>{_opts(ERROR_LOCATION_STAGES, cur.get('human_error_location_stage', 'none'))}</select></div>
    <div><label>Self-Correction Behavior</label>
      <select name="human_self_correction"{dis}>{_opts(SELF_CORRECTION_STATES, cur.get('human_self_correction', 'none'))}</select></div>
    <div><label>Uncertainty</label>
      <select name="human_uncertainty"{dis}>{_opts(UNCERTAINTY_LEVELS, cur.get('human_uncertainty', 'low'))}</select></div>
    <div><label>Ambiguous / Borderline?</label>
      <select name="human_ambiguous"{dis}>
        <option value="false"{' selected' if not cur.get('human_ambiguous') else ''}>false</option>
        <option value="true"{' selected' if cur.get('human_ambiguous') else ''}>true</option>
      </select></div>
  </div>
  <div style="margin-top:10px"><label>Verbatim First-Error Quote (optional)</label>
    <input type="text" name="human_first_error_quote" value="{html.escape(str(cur.get('human_first_error_quote') or ''))}"{dis}></div>
  <div style="margin-top:10px"><label>Notes</label>
    <textarea name="human_notes" rows="3"{dis}>{html.escape(str(cur.get('human_notes') or ''))}</textarea></div>
  <div style="margin-top:12px">
    <button class="primary" type="submit"{dis}>Save &amp; Next Unreviewed</button>
  </div>
</form>
<form method="POST" action="/lock" style="margin-top:10px">
  <button class="lock" type="submit"{dis}>Lock 30/30 Labels Before Revealing Auditor Results</button>
</form>
</div></body></html>"""


def run_web_review(packet_path: Path, out_path: Path, lock_path: Path, host: str = "127.0.0.1", port: int = 8765) -> int:
    """Start localhost-only blinded review UI (pure Python stdlib, zero external network requests)."""
    packet = load_blind_packet(packet_path)
    saved = load_saved_annotations(out_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_html(self, body: str, status: int = 200) -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            idx = int(qs.get("idx", ["0"])[0]) % len(packet)
            msg = qs.get("msg", [""])[0]
            self._send_html(_render_web_page(packet, saved, idx, lock_path.is_file(), message=msg))

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            form = {k: v[0] for k, v in urllib.parse.parse_qs(raw_body, keep_blank_values=True).items()}
            if parsed.path == "/lock":
                try:
                    lock_doc = lock_human_annotations(packet_path, out_path, lock_path)
                    msg = f"LOCKED 30/30 labels! SHA-256={lock_doc['completed_sha256']}"
                except Exception as exc:  # noqa: BLE001
                    msg = f"Lock failed: {exc}"
                self._send_html(_render_web_page(packet, saved, 0, lock_path.is_file(), message=msg))
                return
            qs = urllib.parse.parse_qs(parsed.query)
            idx = int(qs.get("idx", ["0"])[0]) % len(packet)
            row = packet[idx]
            try:
                ann = validate_human_annotation(
                    {
                        "blind_id": row["blind_id"],
                        "suite": row["suite"],
                        "human_derivation_valid": form.get("human_derivation_valid") == "true",
                        "human_final_answer_correct": form.get("human_final_answer_correct"),
                        "human_label": form.get("human_label"),
                        "human_secondary_label": form.get("human_secondary_label") or None,
                        "human_error_location_stage": form.get("human_error_location_stage"),
                        "human_first_error_quote": form.get("human_first_error_quote") or None,
                        "human_self_correction": form.get("human_self_correction"),
                        "human_uncertainty": form.get("human_uncertainty"),
                        "human_ambiguous": form.get("human_ambiguous") == "true",
                        "human_notes": form.get("human_notes") or "",
                    },
                    trajectory=str(row["trajectory"]),
                )
                saved[str(row["blind_id"])] = ann
                save_annotations_atomic(packet, saved, out_path, lock_path)
                nxt = next((i for i in range(len(packet)) if str(packet[i]["blind_id"]) not in saved), (idx + 1) % len(packet))
                msg = f"Saved {row['blind_id']} ({len(saved)}/{len(packet)} complete)."
                idx = nxt
            except Exception as exc:  # noqa: BLE001
                msg = f"Save error: {exc}"
            self._send_html(_render_web_page(packet, saved, idx, lock_path.is_file(), message=msg))

    srv = HTTPServer((host, port), Handler)
    print(f"Blinded human review web UI listening strictly locally at http://{host}:{port}/ (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strictly blinded local human-review CLI/UI for human_check_30.jsonl.")
    p.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK)
    p.add_argument("--ui", choices=("cli", "web"), default="cli")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--status", action="store_true", help="Print blind completion status without revealing auditor data.")
    p.add_argument("--lock", action="store_true", help="Verify 30/30 completion and lock labels prior to scoring.")
    p.add_argument("--reviewer", default="@johannn05")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.status:
        packet = load_blind_packet(args.packet)
        saved = load_saved_annotations(args.out)
        status = {
            "packet": str(args.packet),
            "packet_sha256": sha256_file(args.packet),
            "total_items": len(packet),
            "completed_items": len(saved),
            "remaining_items": len(packet) - len(saved),
            "locked": args.lock_file.is_file(),
            "lock_file": str(args.lock_file),
            "blinding_verified": True,
        }
        print(json.dumps(status, indent=2), flush=True)
        return 0
    if args.lock:
        lock_doc = lock_human_annotations(args.packet, args.out, args.lock_file, reviewer=args.reviewer)
        print(json.dumps(lock_doc, indent=2), flush=True)
        return 0
    if args.ui == "web":
        return run_web_review(args.packet, args.out, args.lock_file, port=args.port)
    return run_cli_review(args.packet, args.out, args.lock_file)


if __name__ == "__main__":
    raise SystemExit(main())
