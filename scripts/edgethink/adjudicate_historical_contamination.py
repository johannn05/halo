"""Owner-only local adjudication tool for the three historical near-duplicate matches.

    python scripts/edgethink/adjudicate_historical_contamination.py --repo-root . --out <sanitized.json>

Reads the three pinned sanitized audit reports, their candidate/source-text bundles, and the owner's local
reference files in memory using the unmodified 5-level matching engine of ``wave_g_sealed_check.py`` and
``configs/edgethink/wave_g_pool.json``. Prints private candidate-vs-reference pair diagnostics strictly to
``stderr`` for the owner's eyes only, records closed-vocabulary owner classifications, verifies zero
reference leakage, and emits ONLY classifications and aggregate findings to ``stdout`` and ``--out``.

NEVER executed by coding agents. NEVER writes reference text, answers, IDs, filenames, n-grams, or hashes.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, TextIO

SCRIPTS_DIR = Path(__file__).resolve().parent
CHECKOUT_ROOT = SCRIPTS_DIR.parents[1]
for _entry in (str(CHECKOUT_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import wave_f_pool as wave_f  # noqa: E402
import wave_g_candidates as candidates_policy  # noqa: E402
import wave_g_pool as wave_g  # noqa: E402
import wave_g_sealed_check as sealed  # noqa: E402
from data.dedup import normalize_prompt_text  # noqa: E402
from evaluation.parsing import extract_boxed_answer  # noqa: E402

SCHEMA_VERSION = "edgethink.historical_contamination_adjudication.v1"
CLASSIFICATIONS: tuple[str, ...] = (
    "genuine_duplication",
    "materially_equivalent",
    "template_similarity",
    "false_positive",
    "unresolved",
)
CLASSIFICATION_DESCRIPTIONS: Mapping[str, str] = {
    "genuine_duplication": (
        "Same underlying problem (identical or trivially reworded wording, same mathematical object/word/parameters "
        "and same answer)."
    ),
    "materially_equivalent": (
        "Mathematically isomorphic/equivalent problem (trivial relabeling/rescaling or bijection with identical "
        "structure and solution path, e.g., a different word with the exact same length and letter-multiplicity "
        "pattern yielding the same factorial/multinomial formula)."
    ),
    "template_similarity": (
        "Shared boilerplate phrasing (e.g., standard anagram-counting stem) applied to a genuinely distinct problem "
        "with different structure, multiplicity pattern, parameters, or solution complexity."
    ),
    "false_positive": "Unrelated problem colliding purely due to short-text 5-word shingle overlap.",
    "unresolved": "Uncertain or deferred; treated conservatively as potentially contaminated until resolved.",
}
ANSWER_RELATION_VALUES: tuple[str, ...] = ("yes", "no", "na")
REFERENCE_ANSWER_KEYS: tuple[str, ...] = ("answer", "gold", "final_answer", "Answer", "solution")


@dataclasses.dataclass(frozen=True)
class FlaggedCaseSpec:
    """One pinned flagged near-duplicate case from the historical contamination audit."""

    case_id: str
    bundle_tag: str
    origin_split: str
    origin_role: str
    corpus: str
    candidate_id: str
    report_relpath: str
    report_sha256: str
    candidates_relpath: str
    candidates_sha256: str
    source_texts_relpath: str
    source_texts_sha256: str
    reference_relpath: str
    reference_sha256: str


DEFAULT_CASES: tuple[FlaggedCaseSpec, ...] = (
    FlaggedCaseSpec(
        case_id="h3_sft_train_dev_math",
        bundle_tag="h3_sft_train",
        origin_split="shortest_natural_sft/dataset[train]",
        origin_role="train",
        corpus="dev_math",
        candidate_id="sft20a/train_math_v4/38597/g1",
        report_relpath="logs/historical_audit/sealed_h3_sft_train_dev_math.json",
        report_sha256="3b9a8bb51ed394bbbf31464980af35dda2814f057ae15d25021129a892d1afda",
        candidates_relpath="artifacts/historical_audit/h3_sft_train_candidates.jsonl",
        candidates_sha256="9f0e1f9813fd93abba5e21f10bf85ea7d85c64e2f170639526e8c49970a83c58",
        source_texts_relpath="artifacts/historical_audit/h3_sft_train_source_texts.jsonl",
        source_texts_sha256="f71c111b17e7beaabd8dae7369228676e0469bbb81e3aea1b0b66eef9eac0dea",
        reference_relpath="reference/datasets/splits/dev_math.jsonl",
        reference_sha256="342d8b310e9fd33ab137732aa4b515795e7f7f950eda2a5ec6dfeff843cf6238",
    ),
    FlaggedCaseSpec(
        case_id="h3_cal_test_math500",
        bundle_tag="h3_cal_test",
        origin_split="shortest_natural_sft/dataset[test]",
        origin_role="heldout_test",
        corpus="math500",
        candidate_id="sft_test::train_math/35022/s0",
        report_relpath="logs/historical_audit/sealed_h3_cal_test_math500.json",
        report_sha256="1dfd37336ab3b7134b74e15ad8ebe4922ded654291fee035e7df74e4169f4818",
        candidates_relpath="artifacts/historical_audit/h3_cal172_and_test137_candidates.jsonl",
        candidates_sha256="5e95361457a353a73991103fcbd5f8a927f09230b7ce090f9891a96ff34f8688",
        source_texts_relpath="artifacts/historical_audit/h3_cal172_and_test137_source_texts.jsonl",
        source_texts_sha256="b234cb37933a04b533621eb48d21bba3899b993df48415d507db6ac6f819a971",
        reference_relpath="reference/datasets/math500/test.jsonl",
        reference_sha256="35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    ),
    FlaggedCaseSpec(
        case_id="g0_v4_dev_math",
        bundle_tag="g0_v4",
        origin_split="g0_training_rows_v4.jsonl",
        origin_role="train",
        corpus="dev_math",
        candidate_id="sft20a/train_math_v4/38597/g1",
        report_relpath="logs/wave_g_curated/sealed_g0_v4_dev_math.json",
        report_sha256="7b8da6678c48d4b9d3e8b321db53e6f9e7eafaaeed3618783edbd74dab833d2f",
        candidates_relpath="artifacts/wave_g_curated/g0_training_rows_v4.jsonl",
        candidates_sha256="ed685ff5fc03734549237c6a065e4bf0cea984e2ce21955dfe145db4045f1023",
        source_texts_relpath="artifacts/wave_g_curated/g0_source_texts_v4.jsonl",
        source_texts_sha256="8e558ae6a6e81d4d7ed74e0e8d57b8b0f9b9a70e65b95a779d8b66efc61088f2",
        reference_relpath="reference/datasets/splits/dev_math.jsonl",
        reference_sha256="342d8b310e9fd33ab137732aa4b515795e7f7f950eda2a5ec6dfeff843cf6238",
    ),
)


@dataclasses.dataclass(frozen=True)
class PrivateMatchDetail:
    """In-memory diagnostic of one matched reference record. Never written to sanitized output."""

    ref_line_number: int
    ref_record_id: Optional[str]
    ref_text: str
    ref_answer_preview: Optional[str]
    level: str
    ref_shingle_count: int
    per_variant: tuple[dict[str, Any], ...]


@dataclasses.dataclass(frozen=True)
class CaseInspection:
    """In-memory result of reproducing one flagged match against its local reference file."""

    spec: FlaggedCaseSpec
    candidate_texts: tuple[str, ...]
    candidate_user_sha256: str
    candidate_assistant_sha256: Optional[str]
    candidate_boxed_answer: Optional[str]
    report_sha256: str
    candidates_sha256: str
    source_texts_sha256: str
    matches: tuple[PrivateMatchDetail, ...]
    all_reference_texts: tuple[str, ...]
    all_reference_leak_tokens: frozenset[str]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_file_pin(path: Path, expected_sha256: str, label: str, *, pin: bool, redact_name: bool = False) -> str:
    if not path.is_file():
        shown = label if redact_name else f"{label} ({path})"
        raise ValueError(f"missing required file for {shown}; adjudication stopped")
    actual = _sha256_file(path)
    if pin and actual != expected_sha256:
        shown = label if redact_name else f"{label} ({path})"
        raise ValueError(f"SHA-256 mismatch for {shown}: got {actual}, expected {expected_sha256}")
    return actual


def _assistant_metadata(row: Mapping[str, Any]) -> tuple[str, Optional[str], Optional[str]]:
    messages = row.get("messages")
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list):
        raise ValueError(f"candidate {row.get('id')!r} has no list messages field")
    user_text = next(
        (str(turn["content"]) for turn in messages if isinstance(turn, Mapping) and turn.get("role") == "user"),
        None,
    )
    if user_text is None:
        raise ValueError(f"candidate {row.get('id')!r} has no user message")
    assistants = [
        str(turn.get("content") or "")
        for turn in messages
        if isinstance(turn, Mapping) and turn.get("role") == "assistant"
    ]
    assistant_text = assistants[-1] if assistants else None
    assistant_sha = wave_g.sha256_text(assistant_text) if assistant_text is not None else None
    boxed = extract_boxed_answer(assistant_text) if assistant_text else None
    return wave_g.sha256_text(user_text), assistant_sha, boxed


def _extract_reference_answer_preview(record: Mapping[str, Any]) -> Optional[str]:
    for key in REFERENCE_ANSWER_KEYS:
        val = record.get(key)
        if val is None:
            continue
        text = str(val).strip()
        if not text:
            continue
        if key == "solution":
            boxed = extract_boxed_answer(text)
            if boxed is not None:
                return f"boxed={boxed!r}"
        return text if len(text) <= 240 else text[:237] + "..."
    return None


def _read_reference_records(path: Path) -> list[Any]:
    form = sealed.FORMATS.get(path.suffix)
    if form is None:
        raise ValueError("unsupported reference file format; adjudication stopped")
    try:
        return sealed._records(path, form)
    except Exception as error:  # noqa: BLE001 - fail closed without echoing reference content or path
        raise ValueError(f"failed to parse {form} reference file ({type(error).__name__}); adjudication stopped") from None


def _five_word_windows(text: str) -> set[str]:
    windows: set[str] = set()
    for form in (text, normalize_prompt_text(text)):
        words = form.split()
        windows |= {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}
    return windows


def _variant_label(text: str, user_sha256: str) -> str:
    return "wrapped" if wave_g.sha256_text(text) == user_sha256 else "raw"


def inspect_case(
    spec: FlaggedCaseSpec,
    repo_root: Path,
    config: Mapping[str, Any],
    *,
    pin: bool = True,
) -> CaseInspection:
    """Verify pins, confirm the sanitized report's flagged ID, and reproduce the exact match in memory."""
    report_path = repo_root / spec.report_relpath
    cand_path = repo_root / spec.candidates_relpath
    src_path = repo_root / spec.source_texts_relpath
    ref_path = repo_root / spec.reference_relpath

    report_sha = _verify_file_pin(report_path, spec.report_sha256, f"{spec.case_id} report", pin=pin)
    cand_sha = _verify_file_pin(cand_path, spec.candidates_sha256, f"{spec.case_id} candidates", pin=pin)
    src_sha = _verify_file_pin(src_path, spec.source_texts_sha256, f"{spec.case_id} source_texts", pin=pin)
    _verify_file_pin(ref_path, spec.reference_sha256, f"{spec.case_id} reference", pin=pin, redact_name=True)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    excluded = {k: report.get("reasons", {}).get(k) for k, v in report.get("decisions", {}).items() if v != "keep"}
    if excluded != {spec.candidate_id: "overlap:near_duplicate"}:
        raise ValueError(
            f"{spec.case_id}: sanitized report excluded entries {excluded!r} do not match expected "
            f"{{{spec.candidate_id!r}: 'overlap:near_duplicate'}}"
        )

    cand_rows = [row for row in wave_f.read_jsonl(cand_path) if str(row.get("id")) == spec.candidate_id]
    if len(cand_rows) != 1:
        raise ValueError(f"{spec.case_id}: expected 1 candidate row for {spec.candidate_id!r}, found {len(cand_rows)}")
    src_rows = [row for row in wave_f.read_jsonl(src_path) if str(row.get("id")) == spec.candidate_id]
    if len(src_rows) != 1:
        raise ValueError(f"{spec.case_id}: expected 1 source-texts row for {spec.candidate_id!r}, found {len(src_rows)}")

    source_map = candidates_policy.load_source_texts(src_rows)
    (screened,) = candidates_policy.screen_rows(cand_rows, source_map)
    if not screened.valid:
        raise ValueError(f"{spec.case_id}: candidate {spec.candidate_id!r} failed screening ({screened.reason})")

    user_sha, assistant_sha, boxed_ans = _assistant_metadata(cand_rows[0])

    near = config["near_duplicate"]
    structural = config["structural"]
    sw = int(near["shingle_words"])
    min_jacc = float(near["min_jaccard"])
    min_cont = float(near["min_containment"])
    min_shingles = int(near["min_shingles_for_containment"])
    match_opts = {
        "min_jaccard": min_jacc,
        "min_containment": min_cont,
        "min_shingles_for_containment": min_shingles,
    }

    index = wave_f.GramIndex(sw)
    index.add(0, list(screened.texts))
    cand_shapes = {
        key
        for text in screened.texts
        for key in (wave_g.skeleton(text),)
        if len(key) >= int(structural["min_tokens"])
        and sum(tok[0].isdigit() for tok in key) >= int(structural["min_numbers"])
    }
    cand_shingles_by_variant = [wave_f.shingles(text, sw) for text in screened.texts]

    records = _read_reference_records(ref_path)
    matches: list[PrivateMatchDetail] = []
    all_ref_texts: list[str] = []
    leak_tokens: set[str] = {
        ref_path.name,
        str(ref_path),
        ref_path.as_posix(),
        str(ref_path.parent),
        ref_path.parent.as_posix(),
    }

    for line_no, record in enumerate(records, start=1):
        if not isinstance(record, (str, Mapping)):
            continue
        rec_id = str(record["id"]) if isinstance(record, Mapping) and record.get("id") is not None else None
        ref_texts = sealed._texts_of(record)
        for ref_text in ref_texts:
            all_ref_texts.append(ref_text)
            found = dict(index.match(ref_text, **match_opts))
            if wave_g.skeleton(ref_text) in cand_shapes:
                found.setdefault(0, "structural")
            if 0 not in found:
                continue
            theirs = wave_f.shingles(ref_text, sw)
            per_variant: list[dict[str, Any]] = []
            for v_idx, (cand_text, mine) in enumerate(zip(screened.texts, cand_shingles_by_variant)):
                shared = len(mine & theirs)
                union = len(mine) + len(theirs) - shared
                jacc = shared / union if union else 0.0
                cont = shared / len(mine) if len(mine) >= min_shingles else 0.0
                triggered = []
                if jacc >= min_jacc:
                    triggered.append("jaccard")
                if cont >= min_cont:
                    triggered.append("containment")
                per_variant.append({
                    "variant_index": v_idx,
                    "variant_kind": _variant_label(cand_text, user_sha),
                    "cand_shingles": len(mine),
                    "shared_shingles": shared,
                    "jaccard": jacc,
                    "containment": cont,
                    "triggered_by": triggered,
                })
            matches.append(
                PrivateMatchDetail(
                    ref_line_number=line_no,
                    ref_record_id=rec_id,
                    ref_text=ref_text,
                    ref_answer_preview=_extract_reference_answer_preview(record) if isinstance(record, Mapping) else None,
                    level=found[0],
                    ref_shingle_count=len(theirs),
                    per_variant=tuple(per_variant),
                )
            )

    if not all_ref_texts:
        raise ValueError(f"{spec.case_id}: reference file yielded no question text; adjudication stopped")
    if not matches:
        raise ValueError(f"{spec.case_id}: failed to reproduce any overlap for {spec.candidate_id!r}; adjudication stopped")
    rank = {level: pos for pos, level in enumerate(wave_g.LEVELS)}
    strongest = min((m.level for m in matches), key=rank.__getitem__)
    if strongest != "near_duplicate":
        raise ValueError(
            f"{spec.case_id}: reproduced strongest level {strongest!r}, expected 'near_duplicate'; adjudication stopped"
        )

    return CaseInspection(
        spec=spec,
        candidate_texts=screened.texts,
        candidate_user_sha256=user_sha,
        candidate_assistant_sha256=assistant_sha,
        candidate_boxed_answer=boxed_ans,
        report_sha256=report_sha,
        candidates_sha256=cand_sha,
        source_texts_sha256=src_sha,
        matches=tuple(matches),
        all_reference_texts=tuple(all_ref_texts),
        all_reference_leak_tokens=frozenset(leak_tokens),
    )


def render_private_inspection(
    case_index: int,
    total_cases: int,
    inspection: CaseInspection,
    config: Mapping[str, Any],
    *,
    stream: TextIO,
    same_as_case1: Optional[bool] = None,
) -> None:
    """Print private side-by-side match diagnostics to ``stream`` (owner terminal ``stderr`` ONLY)."""
    near = config["near_duplicate"]
    sw = int(near["shingle_words"])
    spec = inspection.spec
    print("=" * 88, file=stream)
    print(f"[PRIVATE OWNER-ONLY VIEW — DO NOT PASTE TO AGENTS]  CASE {case_index}/{total_cases}: {spec.case_id}", file=stream)
    print("=" * 88, file=stream)
    print(f"  Bundle / Corpus : {spec.bundle_tag}  vs  {spec.corpus}", file=stream)
    print(f"  Origin Split    : {spec.origin_split}  (role={spec.origin_role})", file=stream)
    print(f"  Candidate ID    : {spec.candidate_id}", file=stream)
    if inspection.candidate_boxed_answer is not None:
        print(f"  Candidate Boxed : {inspection.candidate_boxed_answer}", file=stream)
    if same_as_case1 is not None:
        print(f"  Same candidate + matched reference(s) as Case 1 (h3_sft_train_dev_math): {same_as_case1}", file=stream)
    for idx, text in enumerate(inspection.candidate_texts):
        kind = _variant_label(text, inspection.candidate_user_sha256)
        n_sh = len(wave_f.shingles(text, sw))
        print(f"  CAND_TEXT[{idx}] ({kind}, {n_sh} {sw}-shingles):", file=stream)
        print(f"    {text}", file=stream)

    raw_cand = next(
        (t for t in inspection.candidate_texts if _variant_label(t, inspection.candidate_user_sha256) == "raw"),
        inspection.candidate_texts[0],
    )
    cand_words = normalize_prompt_text(raw_cand).split()

    print("-" * 88, file=stream)
    print(f"  Matched reference record(s): {len(inspection.matches)}", file=stream)
    for m_idx, match in enumerate(inspection.matches, start=1):
        print(
            f"  MATCH #{m_idx} | level={match.level} | ref_line={match.ref_line_number} | ref_id={match.ref_record_id}",
            file=stream,
        )
        print(f"    REF_TEXT ({match.ref_shingle_count} {sw}-shingles):", file=stream)
        print(f"      {match.ref_text}", file=stream)
        if match.ref_answer_preview is not None:
            print(f"    REF_ANSWER: {match.ref_answer_preview}", file=stream)
        ref_words = normalize_prompt_text(match.ref_text).split()
        cand_only = [w for w in cand_words if w not in ref_words]
        ref_only = [w for w in ref_words if w not in cand_words]
        print(f"    WORD DIFF (normalized): cand_only={cand_only} | ref_only={ref_only}", file=stream)
        for pv in match.per_variant:
            trig = ",".join(pv["triggered_by"]) if pv["triggered_by"] else "none"
            print(
                f"    vs CAND_TEXT[{pv['variant_index']}] ({pv['variant_kind']}): "
                f"shared={pv['shared_shingles']}/{pv['cand_shingles']} "
                f"jaccard={pv['jaccard']:.4f} (min={near['min_jaccard']}) "
                f"containment={pv['containment']:.4f} (min={near['min_containment']}) "
                f"triggered={trig}",
                file=stream,
            )
    print("", file=stream)


def prompt_owner_decision(
    case_id: str,
    *,
    stream: TextIO,
    input_fn: Callable[[str], str] = input,
    inherit_default: Optional[dict[str, str]] = None,
) -> dict[str, str]:
    """Prompt the owner interactively for closed-vocabulary classification (no free text)."""
    print("  Select classification:", file=stream)
    for idx, label in enumerate(CLASSIFICATIONS, start=1):
        print(f"    [{idx}] {label}: {CLASSIFICATION_DESCRIPTIONS[label]}", file=stream)
    if inherit_default is not None:
        print(
            f"    [Enter] inherit Case 1 classification ({inherit_default['classification']}, "
            f"same_answer_or_isomorphic={inherit_default['same_answer_or_isomorphic']})",
            file=stream,
        )

    choice_map = {str(i): name for i, name in enumerate(CLASSIFICATIONS, start=1)}
    choice_map.update({name: name for name in CLASSIFICATIONS})

    classification: Optional[str] = None
    while classification is None:
        stream.write(f"  Classification for {case_id} [1-5]: ")
        stream.flush()
        raw = input_fn("").strip().lower()
        if not raw and inherit_default is not None:
            return dict(inherit_default)
        if raw in choice_map:
            classification = choice_map[raw]
        else:
            print("    Invalid selection. Enter 1-5 or an exact label.", file=stream)

    ans_map = {"y": "yes", "yes": "yes", "n": "no", "no": "no", "na": "na", "n/a": "na"}
    same_ans: Optional[str] = None
    while same_ans is None:
        stream.write("  Same final answer or mathematically isomorphic? [y/n/na]: ")
        stream.flush()
        raw = input_fn("").strip().lower()
        if raw in ans_map:
            same_ans = ans_map[raw]
        else:
            print("    Invalid selection. Enter y, n, or na.", file=stream)

    return {"classification": classification, "same_answer_or_isomorphic": same_ans}


def validate_decisions(decisions: Mapping[str, Mapping[str, Any]], cases: Sequence[FlaggedCaseSpec]) -> dict[str, dict[str, str]]:
    """Require one closed-vocabulary decision per flagged case; refuse extra keys or free text."""
    expected_ids = [case.case_id for case in cases]
    if set(decisions) != set(expected_ids):
        raise ValueError(f"decisions keys {sorted(decisions)} must match expected cases {sorted(expected_ids)}")
    validated: dict[str, dict[str, str]] = {}
    for case_id in expected_ids:
        entry = decisions[case_id]
        if not isinstance(entry, Mapping):
            raise ValueError(f"decision for {case_id} must be an object")
        extra = set(entry) - {"classification", "same_answer_or_isomorphic"}
        if extra:
            raise ValueError(f"decision for {case_id} contains disallowed fields {sorted(extra)} (closed vocabulary only)")
        cls = entry.get("classification")
        rel = entry.get("same_answer_or_isomorphic")
        if cls not in CLASSIFICATIONS:
            raise ValueError(f"decision for {case_id}: classification {cls!r} not in {CLASSIFICATIONS}")
        if rel not in ANSWER_RELATION_VALUES:
            raise ValueError(f"decision for {case_id}: same_answer_or_isomorphic {rel!r} not in {ANSWER_RELATION_VALUES}")
        validated[case_id] = {"classification": str(cls), "same_answer_or_isomorphic": str(rel)}
    return validated


def _case_sanitized_summary(inspection: CaseInspection, decision: Mapping[str, str]) -> dict[str, Any]:
    spec = inspection.spec
    all_variants = [pv for m in inspection.matches for pv in m.per_variant]
    triggered_variants = [pv for pv in all_variants if pv["triggered_by"]]
    active = triggered_variants or all_variants
    triggered_by = sorted({rule for pv in active for rule in pv["triggered_by"]})
    matched_kinds = sorted({pv["variant_kind"] for pv in active})
    variant_label = "both" if len(matched_kinds) > 1 else matched_kinds[0]
    return {
        "case_id": spec.case_id,
        "bundle_tag": spec.bundle_tag,
        "origin_split": spec.origin_split,
        "origin_role": spec.origin_role,
        "corpus": spec.corpus,
        "candidate_id": spec.candidate_id,
        "report_path": spec.report_relpath,
        "report_sha256": inspection.report_sha256,
        "candidates_sha256": inspection.candidates_sha256,
        "source_texts_sha256": inspection.source_texts_sha256,
        "candidate_user_sha256": inspection.candidate_user_sha256,
        "candidate_assistant_sha256": inspection.candidate_assistant_sha256,
        "strongest_level": "near_duplicate",
        "matched_reference_count": len(inspection.matches),
        "matched_candidate_variant": variant_label,
        "triggered_by": triggered_by,
        "max_jaccard": round(max(float(pv["jaccard"]) for pv in active), 4),
        "max_containment": round(max(float(pv["containment"]) for pv in active), 4),
        "classification": decision["classification"],
        "same_answer_or_isomorphic": decision["same_answer_or_isomorphic"],
    }


def _assert_closed_sanitized_schema(payload: Mapping[str, Any], inspections: Sequence[CaseInspection]) -> None:
    """Verify every string in ``payload`` comes strictly from known non-sealed metadata or closed enums."""
    allowed_top = {
        "schema",
        "adjudicated_at_utc",
        "all_pinned_hashes_verified",
        "matching_config",
        "cases",
        "cross_case_equivalence",
        "aggregate",
        "sanitization_guarantee",
    }
    if set(payload) != allowed_top:
        raise RuntimeError(f"sanitized payload keys {sorted(payload)} differ from closed schema {sorted(allowed_top)}")
    allowed_case_keys = {
        "case_id",
        "bundle_tag",
        "origin_split",
        "origin_role",
        "corpus",
        "candidate_id",
        "report_path",
        "report_sha256",
        "candidates_sha256",
        "source_texts_sha256",
        "candidate_user_sha256",
        "candidate_assistant_sha256",
        "strongest_level",
        "matched_reference_count",
        "matched_candidate_variant",
        "triggered_by",
        "max_jaccard",
        "max_containment",
        "classification",
        "same_answer_or_isomorphic",
    }
    by_id = {insp.spec.case_id: insp for insp in inspections}
    for case_id, rec in payload["cases"].items():
        if set(rec) != allowed_case_keys:
            raise RuntimeError(f"sanitized case {case_id} keys differ from closed schema")
        spec = by_id[case_id].spec
        if rec["candidate_id"] != spec.candidate_id or rec["report_path"] != spec.report_relpath:
            raise RuntimeError(f"sanitized case {case_id} identity mismatch")
        if rec["classification"] not in CLASSIFICATIONS or rec["same_answer_or_isomorphic"] not in ANSWER_RELATION_VALUES:
            raise RuntimeError(f"sanitized case {case_id} holds out-of-vocabulary decision")
        if rec["matched_candidate_variant"] not in ("raw", "wrapped", "both"):
            raise RuntimeError(f"sanitized case {case_id} holds unexpected variant label")
        if not set(rec["triggered_by"]) <= {"jaccard", "containment"}:
            raise RuntimeError(f"sanitized case {case_id} holds unexpected trigger labels")


def _assert_zero_reference_leakage(serialized: str, inspections: Sequence[CaseInspection]) -> None:
    """Fail closed if any reference text window, full text, filename, path, or hash appears in sanitized output."""
    leaks: set[str] = set()
    for insp in inspections:
        leaks |= set(insp.all_reference_leak_tokens)
        for text in insp.all_reference_texts:
            leaks |= _five_word_windows(text)
            if len(text) >= 20:
                leaks.add(text)
            norm = normalize_prompt_text(text)
            if len(norm) >= 20:
                leaks.add(norm)
            leaks.add(wave_g.sha256_text(text))
            leaks.add(wave_g.sha256_text(norm))
    found = [token for token in leaks if token and token in serialized]
    if found:
        raise RuntimeError(
            f"zero-leakage guard blocked sanitized output ({len(found)} reference-derived token(s) matched); "
            "nothing was written"
        )


def build_sanitized_report(
    inspections: Sequence[CaseInspection],
    decisions: Mapping[str, Mapping[str, str]],
    config: Mapping[str, Any],
    *,
    pins_verified: bool,
) -> dict[str, Any]:
    """Assemble the sanitized agent-safe adjudication report and verify zero reference leakage."""
    by_id = {insp.spec.case_id: insp for insp in inspections}
    validated = validate_decisions(decisions, [insp.spec for insp in inspections])
    case_records = {
        insp.spec.case_id: _case_sanitized_summary(insp, validated[insp.spec.case_id]) for insp in inspections
    }

    h3_train = by_id.get("h3_sft_train_dev_math")
    g0_v4 = by_id.get("g0_v4_dev_math")
    cross_case: dict[str, Any] = {}
    if h3_train is not None and g0_v4 is not None:
        h3_ref_lines = {m.ref_line_number for m in h3_train.matches}
        g0_ref_lines = {m.ref_line_number for m in g0_v4.matches}
        cross_case = {
            "h3_sft_train_and_g0_v4_same_candidate_id": h3_train.spec.candidate_id == g0_v4.spec.candidate_id,
            "h3_sft_train_and_g0_v4_same_candidate_user_sha256": (
                h3_train.candidate_user_sha256 == g0_v4.candidate_user_sha256
            ),
            "h3_sft_train_and_g0_v4_same_candidate_assistant_sha256": (
                h3_train.candidate_assistant_sha256 == g0_v4.candidate_assistant_sha256
            ),
            "h3_sft_train_and_g0_v4_same_matched_references": h3_ref_lines == g0_ref_lines,
        }

    cls_counts = Counter(rec["classification"] for rec in case_records.values())
    by_corpus: dict[str, dict[str, int]] = {}
    for corpus in sorted({rec["corpus"] for rec in case_records.values()}):
        sub = Counter(rec["classification"] for rec in case_records.values() if rec["corpus"] == corpus)
        by_corpus[corpus] = {label: sub.get(label, 0) for label in CLASSIFICATIONS}

    by_origin: dict[str, dict[str, int]] = {
        "calibration_172": {"flagged": 0},
    }
    for role in sorted({rec["origin_role"] for rec in case_records.values()}):
        sub = Counter(rec["classification"] for rec in case_records.values() if rec["origin_role"] == role)
        by_origin[role] = {"flagged": sum(sub.values()), **{label: sub.get(label, 0) for label in CLASSIFICATIONS}}

    severe = {"genuine_duplication", "materially_equivalent"}
    unique_candidates = len({(insp.spec.corpus, insp.candidate_user_sha256) for insp in inspections})
    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "adjudicated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "all_pinned_hashes_verified": bool(pins_verified),
        "matching_config": {
            "near_duplicate": dict(config["near_duplicate"]),
            "structural": dict(config["structural"]),
        },
        "cases": case_records,
        "cross_case_equivalence": cross_case,
        "aggregate": {
            "total_flagged_cases": len(inspections),
            "unique_flagged_candidate_corpus_pairs": unique_candidates,
            "counts_by_classification": {label: cls_counts.get(label, 0) for label in CLASSIFICATIONS},
            "counts_by_corpus": by_corpus,
            "counts_by_origin": by_origin,
            "any_genuine_or_equivalent_in_train": any(
                rec["origin_role"] == "train" and rec["classification"] in severe for rec in case_records.values()
            ),
            "any_genuine_or_equivalent_in_calibration": False,
            "any_genuine_or_equivalent_in_heldout_test": any(
                rec["origin_role"] == "heldout_test" and rec["classification"] in severe for rec in case_records.values()
            ),
            "any_genuine_or_equivalent_in_sealed_math500": any(
                rec["corpus"] == "math500" and rec["classification"] in severe for rec in case_records.values()
            ),
            "any_unresolved": any(rec["classification"] == "unresolved" for rec in case_records.values()),
        },
        "sanitization_guarantee": (
            "Closed-vocabulary owner classifications and aggregate scores only; contains zero reference text, "
            "answers, IDs, line numbers, filenames, n-grams, shingles, or reference hashes."
        ),
    }

    _assert_closed_sanitized_schema(payload, inspections)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    _assert_zero_reference_leakage(serialized, inspections)
    return payload


def _load_decisions_arg(spec: str) -> dict[str, dict[str, str]]:
    path = Path(spec)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(spec)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    cases: Sequence[FlaggedCaseSpec] = DEFAULT_CASES,
    input_fn: Callable[[str], str] = input,
    private_stream: Optional[TextIO] = None,
    public_stream: Optional[TextIO] = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root holding logs/, artifacts/, reference/, and configs/ (default: current directory).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write the sanitized agent-safe adjudication JSON (never contains reference content).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Display private pairs to stderr without prompting for classifications or writing any file.",
    )
    parser.add_argument(
        "--decisions",
        default=None,
        help="Optional JSON string or path holding pre-entered closed-vocabulary classifications (skips prompt).",
    )
    parser.add_argument(
        "--no-pin",
        action="store_true",
        help="Skip SHA-256 pin verification (synthetic unit tests only; NEVER pass for real adjudication).",
    )
    args = parser.parse_args(argv)
    priv = private_stream if private_stream is not None else sys.stderr
    pub = public_stream if public_stream is not None else sys.stdout

    repo_root = args.repo_root.resolve()
    cfg_path = repo_root / "configs" / "edgethink" / "wave_g_pool.json"
    if not cfg_path.is_file():
        cfg_path = CHECKOUT_ROOT / "configs" / "edgethink" / "wave_g_pool.json"
    config = wave_g.load_config(cfg_path)
    pin = not args.no_pin

    try:
        inspections = [inspect_case(case, repo_root, config, pin=pin) for case in cases]
    except (ValueError, json.JSONDecodeError) as error:
        print(f"stopped: {error}", file=priv)
        return 2

    by_id = {insp.spec.case_id: insp for insp in inspections}
    h3_train = by_id.get("h3_sft_train_dev_math")
    g0_v4 = by_id.get("g0_v4_dev_math")
    g0_same_as_h3 = (
        h3_train is not None
        and g0_v4 is not None
        and h3_train.spec.candidate_id == g0_v4.spec.candidate_id
        and h3_train.candidate_user_sha256 == g0_v4.candidate_user_sha256
        and {m.ref_line_number for m in h3_train.matches} == {m.ref_line_number for m in g0_v4.matches}
    )

    preloaded = _load_decisions_arg(args.decisions) if args.decisions else None
    decisions: dict[str, dict[str, str]] = {}

    for idx, insp in enumerate(inspections, start=1):
        same_flag = g0_same_as_h3 if insp.spec.case_id == "g0_v4_dev_math" else None
        render_private_inspection(idx, len(inspections), insp, config, stream=priv, same_as_case1=same_flag)
        if args.inspect_only:
            continue
        if preloaded is not None:
            continue
        inherit = decisions.get("h3_sft_train_dev_math") if same_flag else None
        decisions[insp.spec.case_id] = prompt_owner_decision(
            insp.spec.case_id, stream=priv, input_fn=input_fn, inherit_default=inherit
        )

    if args.inspect_only:
        print("Inspect-only complete (no classifications recorded; no files written).", file=priv)
        return 0

    if preloaded is not None:
        decisions = preloaded

    try:
        sanitized = build_sanitized_report(inspections, decisions, config, pins_verified=pin)
    except (ValueError, RuntimeError) as error:
        print(f"stopped: {error}", file=priv)
        return 2

    serialized = json.dumps(sanitized, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(serialized.encode("utf-8"))
        print(f"Wrote sanitized agent-safe adjudication JSON to: {args.out}", file=priv)

    print("=== BEGIN SANITIZED AGENT-SAFE ADJUDICATION JSON (SAFE TO SHARE) ===", file=priv)
    pub.write(serialized)
    pub.flush()
    print("=== END SANITIZED AGENT-SAFE ADJUDICATION JSON ===", file=priv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
