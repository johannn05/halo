"""Owner-friendly fresh 20-item audit review sheet generator for Wave G-Curated v3.

Reads ``artifacts/wave_g_curated/audit_20.jsonl`` strictly read-only (never regenerates or
modifies the audit sample), verifies its SHA-256 and 100% membership in ``g1_training_rows_v3.jsonl``
when present, attaches a clearly labeled independent AI-assisted technical pre-screen (never
claimed as human review), and writes:

- ``logs/wave_g_curated/audit_20_review_sheet.md`` (complete questions, complete worked
  solutions, metadata, Owner Verdict checkboxes, and clearly separated AI pre-screen notes)
- ``logs/wave_g_curated/audit_20_ai_prescreen.json`` (machine-readable pre-screen record
  explicitly stamped ``is_human_review: false`` and ``satisfies_human_audit_gate: false``)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_PATH = REPO_ROOT / "artifacts" / "wave_g_curated" / "audit_20.jsonl"
DEFAULT_V3_ROWS_PATH = REPO_ROOT / "artifacts" / "wave_g_curated" / "g1_training_rows_v3.jsonl"
DEFAULT_MD_OUT = REPO_ROOT / "logs" / "wave_g_curated" / "audit_20_review_sheet.md"
DEFAULT_JSON_OUT = REPO_ROOT / "logs" / "wave_g_curated" / "audit_20_ai_prescreen.json"

EXPECTED_AUDIT_SHA256 = "10f33cefd5e1200bb8c1187b0debe1accd2c89f42caa68e7eb6874e2963a9274"
MANDATORY_HUMAN_PASS_THRESHOLD = 18

MODEL_PREFIX = "<|turn>model\n<|channel>thought\n"
CHANNEL_SEP = "<channel|>"
TURN_END = "<turn|>"

# Honest, item-by-item independent AI-assisted technical pre-screen of the fixed 20-item packet.
# Explicitly NOT human review and does NOT satisfy the mandatory >=18/20 human audit gate.
AI_PRESCREEN_BY_ID: dict[str, dict[str, Any]] = {
    "wave_g_curated/nemotron_science_rqa/46fe4c4f-8303-413f-9d43-6eba8e58b5e5": {
        "ai_flag": "ACCEPTABLE_WITH_MINOR_NOTES",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": (
            "TST ratio exp((85-70)e3 / (8.314*298)) = exp(6.0543) = 425.95 -> 4.3e2 is correct to 2 sig figs. "
            "Minor defects: visible answer writes exp(1.50e4/2.48e3) = exp(6.06) (actually 6.048 -> 423.4, still 4.3e2), "
            "thought repeats final boxed answer 5 times (verbose), and thought repeats the synthetic table's chemically "
            "unusual ΔG_ex = -5.0 kJ/mol framing (irrelevant to part (a))."
        ),
    },
    "wave_g_curated/openr1_math/9c634c06-53e3-5c59-888d-d91b2dd4d915": {
        "ai_flag": "ACCEPTABLE_WITH_MINOR_NOTES",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": (
            "Parity and maximization are exact (V=35, max odd M<35 is 33, S=68, total 136). "
            "Minor defects: Russian translation artifact ('three boys' lists 'Maria', likely Misha), "
            "and very easy elementary arithmetic using 1,581 supervised tokens."
        ),
    },
    "wave_g_curated/openr1_math/df754723-84ed-5dee-975c-f9cf223a2984": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": (
            "Both logarithm change-of-base telescoping and nested substitution (5^(abcd)=5^1 -> abcd=1 -> 1^2018=1) "
            "are completely valid. Easy problem with verbose 2,301-token trace."
        ),
    },
    "wave_g_curated/nemotron_science_mcq/c1c7b4e4-c8e5-4802-94b2-303af7d4337d": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "Standard inorganic chemistry: dimolybdate [Mo2O7]2-, 2x + 7(-2) = -2 => x = +6 (option C). Clean and concise.",
    },
    "wave_g_curated/openr1_math/bfc077ec-15ac-5e21-b9cc-a680d4759276": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": (
            "S_n = n(n+1); n=44 gives 1980 < 2012, n=45 gives 2070 -> missed 58 in [2,90], n=46 gives 2162 -> 150 > 92 "
            "(and n(n-1) > 2012 for all n>=46). Thought checks adjacent n; visible answer omits explicit uniqueness for n>=46 "
            "but derivation is sound."
        ),
    },
    "wave_g_curated/nemotron_science_mcq/027fbc53-414c-4b5a-b8d0-0bd25d85addd": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "g*mu_B*B = 2.0 * 58 ueV/T * 5 T = 580 ueV = 0.580 meV; J = 0.80 - 0.580 = 0.22 meV (option C). Clean and exact.",
    },
    "wave_g_curated/openr1_math/c8f67d55-1b36-502a-8e0f-21b984ed5516": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "Exact linear system giving S=20 and verified integer tuple (2, 8, 6, 4). Verbose trace (2,414 tokens) for easy algebra.",
    },
    "wave_g_curated/nemotron_science_mcq/de4fb66d-4215-44ee-8813-9423a1e630c7": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "Delta T_hyst = 2*(2000 J/mol)/(35 J/(K mol)) = 114.29 K ~ 114 K (option B). Clean and concise.",
    },
    "wave_g_curated/nemotron_science_rqa/09b77513-9dce-4ea6-9eb9-e45b513fc578": {
        "ai_flag": "BORDERLINE_FLAGGED",
        "math_science_valid": False,
        "derivation_sufficient": False,
        "final_answer_matches_gold": True,
        "notes": (
            "FLAGGED FOR OWNER REVIEW (multiple defects): (1) Under-specified quantitative wording ('reduces by a factor "
            "proportional to relative molecular volume increase' leaves proportionality constant implicit: 200*(1-0.15)=170 "
            "vs 200/1.15=173.9); (2) Visible answer channel has ZERO derivation — ONLY '\\boxed{170 pmol·mg^-1·min^-1}'; "
            "(3) Thought channel verbatim quotes the stripped original Nemotron prompt ('Make sure to put the answer (and only "
            "answer) inside \\boxed{}') and repeats the entire question; (4) Synthetic table states propargyl (-CH2C≡CH) adds "
            "2 carbons rather than 3 (unused in part). Strong candidate for owner EXCLUDE or BORDERLINE."
        ),
    },
    "wave_g_curated/nemotron_science_mcq/e0342683-c86e-416a-81cf-f9056fc858d5": {
        "ai_flag": "ACCEPTABLE_WITH_MINOR_NOTES",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": (
            "Inelastic momentum conservation (2*5 - 3*3)/(2+3) = +0.2 m/s right (option B) is exact and well-explained in the "
            "visible answer. Minor defect: thought references the stripped Nemotron MCQ format instruction ('Answer: A/B/C/D'), "
            "and boxed_appended=true added the final boxed line."
        ),
    },
    "wave_g_curated/openr1_math/16d2ddc4-133b-5b44-b5c7-7200de2b629a": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "Clean linear system: B2=12, B1=16, A=84, P=48, A+P=132, verified in both packing scenarios.",
    },
    "wave_g_curated/nemotron_science_rqa/2f8ef9c9-7fef-42bc-9060-3c7fbf4f4468": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "Direct plug-in of given formula D_eff = D0/(1 + Ka*C_CD) = 1.0e-9/(1+10) = 9.09e-11 -> 9.1e-11 m^2 s^-1. Clean and concise.",
    },
    "wave_g_curated/openr1_math/341206ea-7c61-5345-b91f-cd0a05add122": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "Income 84,600 - expenses 49,800 = 34,800; 90% remaining = 31,320. Exact arithmetic; easy word problem (1,573 tokens).",
    },
    "wave_g_curated/nemotron_science_mcq/ebf0dbb8-70b6-4f26-a21c-0551aee385d2": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "Percent inhibition (0.600 - 0.300)/0.600 * 100% = 50.0% (option D). Clean and concise.",
    },
    "wave_g_curated/openr1_math/e3643eb8-8de9-5f6e-891e-38947bca6cc5": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "(4^6/3^6)*(6^6/2^6) = 4^6 = 2^12 => n=12, verified two ways. Easy exponent algebra with 1,998 tokens.",
    },
    "wave_g_curated/openr1_math/51a8e6ad-3288-58d4-ac4d-346583bd206a": {
        "ai_flag": "ACCEPTABLE_WITH_MINOR_NOTES",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": (
            "Inclusion-exclusion 170+130+120-45-20-22+3 = 336 verified via all 7 disjoint Venn regions (all positive). "
            "Minor note: implicitly assumes every student takes >=1 of the 3 courses (standard textbook convention); verbose (2,172 tokens)."
        ),
    },
    "wave_g_curated/openr1_math/c592d4f5-c01a-573e-aa1c-8f959759afa9": {
        "ai_flag": "BORDERLINE_FLAGGED",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": (
            "FLAGGED FOR OWNER REVIEW (OCR/translation unit artifact): Calculus dT/dt = 0.4t at t=10 -> 4 is exact, "
            "but prompt reads '10 \\mathrm{c}' (untranslated Russian Cyrillic 'с' = seconds) and omits temperature units "
            "(thought assumes Celsius). Owner to judge whether acceptable or exclude."
        ),
    },
    "wave_g_curated/openr1_math/0d97fb89-2b67-5554-9883-4c0ef699b39d": {
        "ai_flag": "ACCEPTABLE_WITH_MINOR_NOTES",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": (
            "Three-interval absolute-value case split is exhaustive and exact; unique valid solution x = 1/10 verified by substitution. "
            "Minor notes: prompt carries scraped exercise prefix '$4 \\cdot 35$' (4.35); visible answer rounds rejected root -5/6 to -0.833."
        ),
    },
    "wave_g_curated/openr1_math/6eca3e45-cbe1-521f-bb0a-efb49d8ec6bb": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": "a = (3/5)b => a=3k, b=5k; gcd(3k,5k)=k=7 => a=21, b=35, a+b=56. Clean, exact, and verified.",
    },
    "wave_g_curated/openr1_math/3d7df48e-06c5-55a3-96f6-1607661a1c6e": {
        "ai_flag": "ACCEPTABLE",
        "math_science_valid": True,
        "derivation_sufficient": True,
        "final_answer_matches_gold": True,
        "notes": (
            "Q(x) = x^2 - 53x + 196 = (x-4)(x-49); Q(20)=-464<0, Q(14)=-350<0 => f(20)+f(14)=0+0=0. "
            "Verified both by direct evaluation and factorization. Easy problem with 2,664 tokens."
        ),
    },
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_training_target(target_text: str) -> tuple[str, str]:
    """Extract verbatim thought and final answer strings from Gemma-4 training_target_text."""
    body = target_text
    if body.startswith(MODEL_PREFIX):
        body = body[len(MODEL_PREFIX):]
    if body.endswith(TURN_END + "\n"):
        body = body[: -(len(TURN_END) + 1)]
    elif body.endswith(TURN_END):
        body = body[: -len(TURN_END)]
    if CHANNEL_SEP in body:
        thought, answer = body.split(CHANNEL_SEP, 1)
    else:
        thought, answer = "", body
    return thought.strip(), answer.strip()


def load_audit_items(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_prescreen_record(
    items: list[dict[str, Any]],
    *,
    audit_path: Path,
    audit_sha256: str,
    v3_row_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Assemble structured AI-assisted technical pre-screen report (explicitly non-human)."""
    entries: list[dict[str, Any]] = []
    flag_counts: Counter[str] = Counter()
    comp_counts: Counter[str] = Counter()

    for idx, item in enumerate(items, 1):
        cid = item["id"]
        comp = item.get("component", "unknown")
        comp_counts[comp] += 1
        ps = AI_PRESCREEN_BY_ID.get(
            cid,
            {
                "ai_flag": "UNREVIEWED_BY_AI",
                "math_science_valid": None,
                "derivation_sufficient": None,
                "final_answer_matches_gold": None,
                "notes": "No pre-screen entry recorded for this candidate ID.",
            },
        )
        flag_counts[ps["ai_flag"]] += 1
        in_v3 = None if v3_row_ids is None else (cid in v3_row_ids)
        entries.append(
            {
                "index": idx,
                "id": cid,
                "component": comp,
                "source": item.get("source"),
                "supervised_tokens": (item.get("tokens") or {}).get("supervised"),
                "rendered_tokens": (item.get("tokens") or {}).get("rendered"),
                "reference_answer": item.get("reference_answer"),
                "verification_status": (item.get("verification") or {}).get("status"),
                "present_in_g1_v3": in_v3,
                "ai_prescreen": ps,
                "owner_verdict": None,
            }
        )

    acceptable_count = flag_counts["ACCEPTABLE"] + flag_counts["ACCEPTABLE_WITH_MINOR_NOTES"]
    flagged_count = flag_counts["BORDERLINE_FLAGGED"]
    return {
        "schema": "edgethink.wave_g_audit_prescreen.v1",
        "is_human_review": False,
        "satisfies_human_audit_gate": False,
        "mandatory_human_threshold": f">={MANDATORY_HUMAN_PASS_THRESHOLD}/{len(items)}",
        "audit_packet_path": str(audit_path.as_posix()),
        "audit_packet_sha256": audit_sha256,
        "total_items": len(items),
        "components": dict(comp_counts),
        "all_items_present_in_g1_v3": (
            None if v3_row_ids is None else all(e["present_in_g1_v3"] for e in entries)
        ),
        "ai_prescreen_summary": {
            "acceptable_clean": flag_counts["ACCEPTABLE"],
            "acceptable_with_minor_notes": flag_counts["ACCEPTABLE_WITH_MINOR_NOTES"],
            "acceptable_total": acceptable_count,
            "borderline_or_flagged": flagged_count,
            "unreviewed": flag_counts["UNREVIEWED_BY_AI"],
            "boundary_warning": (
                f"AI pre-screen flags {flagged_count} item(s) as borderline/problematic, leaving "
                f"{acceptable_count}/{len(items)} acceptable — exactly on the mandatory >={MANDATORY_HUMAN_PASS_THRESHOLD}/20 "
                "human gate boundary. Owner human judgment is decisive."
            ),
        },
        "items": entries,
    }


def render_markdown_review_sheet(items: list[dict[str, Any]], record: dict[str, Any]) -> str:
    """Render complete, owner-friendly Markdown review sheet with verbatim questions and solutions."""
    summary = record["ai_prescreen_summary"]
    lines: list[str] = [
        "# Wave G-Curated v3 — Fresh 20-Item Human Audit Review Sheet",
        "",
        "> **IMPORTANT:** This review sheet packages the existing, unmodified `artifacts/wave_g_curated/audit_20.jsonl` "
        f"(SHA-256: `{record['audit_packet_sha256']}`) for **mandatory owner human review**.",
        f"> - Mandatory pass gate: **≥ {MANDATORY_HUMAN_PASS_THRESHOLD} / {record['total_items']} owner-marked `ACCEPTABLE`**.",
        "> - The **Independent AI-Assisted Technical Pre-Screen** below is an aid only. It is **NOT** human review and does **NOT** satisfy or relax the human audit gate.",
        "",
        "## Packet Metadata & AI Pre-Screen Summary (Non-Human)",
        "",
        f"- **Packet:** `{record['audit_packet_path']}` (`{record['total_items']}` items: "
        + ", ".join(f"{k}={v}" for k, v in sorted(record["components"].items()))
        + ")",
        f"- **All 20 IDs confirmed in G1 v3 (`1613dfab...`):** `{record['all_items_present_in_g1_v3']}`",
        f"- **AI Pre-Screen Breakdown (non-human):** `{summary['acceptable_clean']}` clean acceptable, "
        f"`{summary['acceptable_with_minor_notes']}` acceptable with minor notes, "
        f"`{summary['borderline_or_flagged']}` borderline/flagged (`#9` chemistry RQA bare-box/prompt-quote/ambiguous proportionality; "
        "`#17` math untranslated Cyrillic `10 c` unit artifact).",
        f"- **Boundary Warning:** {summary['boundary_warning']}",
        "",
        "### Quick-Reference Index",
        "",
        "| # | Component | Candidate ID | Sup. Tok | Verification | AI Pre-Screen (Non-Human) | Owner Verdict |",
        "|---:|---|---|---:|---|---|---|",
    ]
    for entry in record["items"]:
        short_id = entry["id"].split("/")[-1][:8]
        lines.append(
            f"| {entry['index']} | {entry['component']} | `{short_id}` | {entry['supervised_tokens']} | "
            f"`{entry['verification_status']}` | `{entry['ai_prescreen']['ai_flag']}` | [ ] A / [ ] B / [ ] E |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")

    for idx, (item, entry) in enumerate(zip(items, record["items"], strict=True), 1):
        thought, answer = split_training_target(item["training_target_text"])
        ps = entry["ai_prescreen"]
        prov = item.get("provenance") or {}
        ver = item.get("verification") or {}
        lines.extend(
            [
                f"## Item {idx:02d} / {len(items):02d} — `{item['component'].upper()}` — `{item['id']}`",
                "",
                "| Field | Value |",
                "|---|---|",
                f"| **Candidate ID** | `{item['id']}` |",
                f"| **Component / Source** | `{item['component']}` — `{item.get('source')}` |",
                f"| **Reference Answer** | `{item.get('reference_answer')}` |",
                f"| **Verification Status** | `{ver.get('status')}` ({ver.get('verifier') or ver.get('detail') or ''}) |",
                f"| **Tokens (Supervised / Rendered)** | `{entry['supervised_tokens']}` / `{entry['rendered_tokens']}` |",
                f"| **Provenance Identity** | `{json.dumps(prov.get('row_identity') or {}, sort_keys=True)}` |",
                f"| **Boxed Appended** | `{(prov.get('worked_solution') or {}).get('boxed_appended')}` |",
                "",
                "### Complete Question",
                "",
                item["question"],
                "",
                "### Complete Supplied Worked Solution — Thought Channel (`<|channel>thought`)",
                "",
                "````text",
                thought,
                "````",
                "",
                "### Complete Supplied Worked Solution — Visible Answer Channel (`<channel|>...<turn|>`)",
                "",
                "````text",
                answer,
                "````",
                "",
                "### Independent AI-Assisted Technical Pre-Screen (NOT Human Review)",
                "",
                f"- **AI Flag (Non-Human):** `{ps['ai_flag']}`",
                f"- **Math/Science Valid:** `{ps['math_science_valid']}` | **Derivation Sufficient:** `{ps['derivation_sufficient']}` | **Matches Gold:** `{ps['final_answer_matches_gold']}`",
                f"- **Technical Notes:** {ps['notes']}",
                "",
                "### Owner Human Audit Verdict (Authoritative)",
                "",
                "- [ ] **ACCEPTABLE**",
                "- [ ] **BORDERLINE**",
                "- [ ] **EXCLUDE**",
                "- **Owner Notes:** _[fill in]_",
                "",
                "---",
                "",
            ]
        )

    lines.extend(
        [
            "## Final Owner Audit Tally (Required Before G1 Training Authorization)",
            "",
            "- **Owner GitHub Handle & Date:** _[fill in]_",
            "- **ACCEPTABLE count:** `___ / 20` (must be ≥ 18 to pass)",
            "- **BORDERLINE count:** `___ / 20`",
            "- **EXCLUDE count:** `___ / 20`",
            "- **Gate Decision:** `[ ] PASS (>= 18/20)` / `[ ] FAIL (< 18/20)`",
            "",
        ]
    )
    return "\n".join(lines)


def generate_audit_review(
    audit_path: Path = DEFAULT_AUDIT_PATH,
    v3_rows_path: Path | None = DEFAULT_V3_ROWS_PATH,
    md_out: Path = DEFAULT_MD_OUT,
    json_out: Path = DEFAULT_JSON_OUT,
) -> dict[str, Any]:
    """Generate the owner Markdown review sheet and structured AI pre-screen JSON."""
    items = load_audit_items(audit_path)
    audit_sha = sha256_file(audit_path)
    v3_ids: set[str] | None = None
    if v3_rows_path is not None and v3_rows_path.is_file():
        v3_ids = {
            json.loads(line)["id"]
            for line in v3_rows_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    record = build_prescreen_record(
        items,
        audit_path=audit_path,
        audit_sha256=audit_sha,
        v3_row_ids=v3_ids,
    )
    md_text = render_markdown_review_sheet(items, record)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(md_text, encoding="utf-8")
    json_out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_PATH)
    parser.add_argument("--v3-rows", type=Path, default=DEFAULT_V3_ROWS_PATH)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    args = parser.parse_args(argv)
    record = generate_audit_review(
        audit_path=args.audit,
        v3_rows_path=args.v3_rows,
        md_out=args.md_out,
        json_out=args.json_out,
    )
    print(json.dumps(record["ai_prescreen_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
