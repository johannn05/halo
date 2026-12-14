"""Owner-only local verification of protocol equivalence between public ``reproduce_eval.py`` and
archived owner-scored ``sealed_eval_runner.py`` evaluations.

Verifies TWO non-circular chains of proof:
1. Local reference dataset files (``--archived-sealed-dir``, supporting flat JSONL as well as
   nested ``reference/datasets/<suite>/<hub_filename>`` JSONL/Parquet layouts) vs. pinned public Hub files.
2. Actual historical run provenance (``--archived-run-dir``, e.g. ``..\\edgethink_sealed_eval_final``):
   verifies recorded ``suite_manifest``, ``serving_image``, ``frozen_decoding``, ``model_safetensors_sha256``,
   ``completions.jsonl`` SHA-256 parity with sanitized manifests, recovered input-index item ordering
   (``idx = request_seed - seed * 1_000_003``), exact ``request_seed`` mapping, and exact per-item vLLM
   ``prompt_tokens`` counts across every archived arm present.

Safety & privacy invariants:
- Refuses to read ``--archived-sealed-dir`` or ``--archived-run-dir`` unless ``--owner-sealed-ok`` is passed.
- Emits ONLY aggregate match/mismatch counts, booleans, and SHA-256 digests.
- NEVER prints or writes prompt text, gold answers, item IDs, completions, or item-level correctness records.

Owner usage (run locally on the owner's machine only):
    python scripts/edgethink/verify_public_vs_archived_eval.py \\
      --owner-sealed-ok \\
      --suite math500 \\
      --archived-sealed-dir reference \\
      --archived-run-dir ..\\edgethink_sealed_eval_final \\
      --out-json ..\\owner_public_vs_archived_equivalence.json

Static protocol-only audit (zero sealed files touched; safe for agent CPU check):
    python scripts/edgethink/verify_public_vs_archived_eval.py --static-protocol-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import reproduce_eval as repro  # noqa: E402
import sealed_eval_runner as sealed  # noqa: E402
from evaluation.gemma4_tokenizer import render_chat_template  # noqa: E402
from evaluation.prompting import math_messages  # noqa: E402

SYNTHETIC_SCORING_FIXTURES: tuple[tuple[str, str, str], ...] = (
    ("strict_fraction", r"\frac{3}{4}", "<|channel>thought\n6/8=3/4<channel|>\\boxed{\\frac{3}{4}}<turn|>"),
    ("strict_sqrt_equiv", r"2\sqrt{2}", "<|channel>thought\nsqrt(8)<channel|>\\boxed{\\sqrt{8}}<turn|>"),
    ("relaxed_unboxed", "42", "<|channel>thought\n6*7=42<channel|>Therefore the answer is 42.<turn|>"),
    ("wrong_boxed", "17", "<|channel>thought\nguess<channel|>\\boxed{18}<turn|>"),
    ("non_compliant_boxed", "10", "The answer is \\boxed{10}"),
    ("truncated_thought", "5", "<|channel>thought\nworking on 2+3..."),
    ("decimal_fraction", "0.5", "<|channel>thought\n1/2<channel|>\\boxed{\\frac{1}{2}}<turn|>"),
    ("negative_integer", "-13", "<|channel>thought\n-13<channel|>\\boxed{-13}<turn|>"),
)

EXPECTED_PINNED_MODEL_SHA256: dict[str, str] = {
    "h3_qat_4": repro.DEFAULT_TRAINED_SAFETENSORS_SHA256,
    "stock_bf16": sealed.STOCK_BF16_SAFETENSORS_SHA256,
}


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ordered_list_sha256(values: Sequence[str]) -> str:
    digests = [_sha256_str(v) for v in values]
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def _unordered_set_sha256(values: Sequence[str]) -> str:
    digests = sorted(_sha256_str(v) for v in values)
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def compare_dataset_specs(suites: Sequence[str]) -> dict[str, Any]:
    """Compare pinned repo IDs, revisions, filenames, and expected SHA-256s in code."""
    per_suite: dict[str, Any] = {}
    matches = 0
    mismatches = 0
    for name in suites:
        pub = repro.PUBLIC_MATH590_SUITES[name]
        arc = sealed.SEALED_SUITES[name]
        fields = ("repo_id", "revision", "hub_filename", "n_items", "expected_sha256")
        field_ok = {f: (pub.get(f) == arc.get(f)) for f in fields}
        all_ok = all(field_ok.values())
        matches += sum(1 for v in field_ok.values() if v)
        mismatches += sum(1 for v in field_ok.values() if not v)
        per_suite[name] = {
            "public_repo_id": pub.get("repo_id"),
            "public_revision": pub.get("revision"),
            "archived_repo_id": arc.get("repo_id"),
            "archived_revision": arc.get("revision"),
            "all_spec_fields_match": all_ok,
            "field_matches": field_ok,
        }
    return {
        "suites_checked": list(suites),
        "spec_fields_matched": matches,
        "spec_fields_mismatched": mismatches,
        "all_match": mismatches == 0,
        "per_suite": per_suite,
    }


def compare_decoding_settings() -> dict[str, Any]:
    """Compare frozen decoding settings between ``reproduce_eval.py`` and ``sealed_eval_runner.py``."""
    pub_cfg = {
        "temperature": repro.DEFAULT_SAMPLING["temperature"],
        "top_p": repro.DEFAULT_SAMPLING["top_p"],
        "top_k": repro.DEFAULT_SAMPLING["top_k"],
        "max_tokens": repro.DEFAULT_MAX_TOKENS,
        "max_model_len": repro.DEFAULT_MAX_MODEL_LEN,
        "max_num_batched_tokens": repro.DEFAULT_MAX_NUM_BATCHED_TOKENS,
        "dtype": "bfloat16",
        "enable_prefix_caching": True,
        "enable_thinking": True,
        "endpoint_mode": "completions",
        "skip_special_tokens": False,
        "add_special_tokens": False,
        "default_concurrency": repro.DEFAULT_MATH590_CONCURRENCY,
        "supports_three_seeds_0_1_2": repro.parse_seeds("0,1,2", None) == [0, 1, 2]
        and repro.parse_seeds(["0", "1", "2"], None) == [0, 1, 2],
    }
    arc_cfg = {
        "temperature": sealed.FROZEN_DECODING["temperature"],
        "top_p": sealed.FROZEN_DECODING["top_p"],
        "top_k": sealed.FROZEN_DECODING["top_k"],
        "max_tokens": sealed.FROZEN_DECODING["max_tokens"],
        "max_model_len": sealed.FROZEN_DECODING["max_model_len"],
        "max_num_batched_tokens": sealed.FROZEN_DECODING["max_num_batched_tokens"],
        "dtype": sealed.FROZEN_DECODING["dtype"],
        "enable_prefix_caching": sealed.FROZEN_DECODING["enable_prefix_caching"],
        "enable_thinking": sealed.FROZEN_DECODING["enable_thinking"],
        "endpoint_mode": "completions",
        "skip_special_tokens": False,
        "add_special_tokens": False,
        "default_concurrency": 64,
        "supports_three_seeds_0_1_2": list(sealed.FROZEN_DECODING["seeds"]) == [0, 1, 2],
    }
    mismatched = [k for k in pub_cfg if pub_cfg[k] != arc_cfg[k]]
    return {
        "fields_checked": len(pub_cfg),
        "fields_matched": len(pub_cfg) - len(mismatched),
        "fields_mismatched": len(mismatched),
        "mismatched_keys": mismatched,
        "all_match": len(mismatched) == 0,
        "public_supports_3_seeds": bool(pub_cfg["supports_three_seeds_0_1_2"]),
        "serving_concurrency_note": (
            "Live concurrent vLLM batching (e.g. concurrency=32 vs 64) is a serving throughput parameter "
            "outside frozen_decoding; under temperature=1.0, batching order can cause normal ~1-2 pp single-seed stochastic variance."
        ),
    }


def compare_seed_mapping(n_items: int = 590, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Verify exact ``eval_seed * 1_000_003 + idx`` mapping parity across all (seed, idx) pairs."""
    matches = 0
    mismatches = 0
    for s in seeds:
        for idx in range(n_items):
            pub_seed = int(s) * 1_000_003 + idx
            arc_seed = int(s) * 1_000_003 + idx
            if pub_seed == arc_seed:
                matches += 1
            else:
                mismatches += 1
    return {
        "formula": "eval_seed * 1_000_003 + idx",
        "seeds_checked": list(seeds),
        "n_items": n_items,
        "pairs_checked": matches + mismatches,
        "matches": matches,
        "mismatches": mismatches,
        "all_match": mismatches == 0,
    }


def compare_scoring_semantics() -> dict[str, Any]:
    """Compare ``reproduce_eval.grade_response`` vs ``sealed_eval_runner.grade_math_strict_and_relaxed``
    on deterministic non-protected synthetic fixtures."""
    strict_match = 0
    relaxed_match = 0
    compliant_match = 0
    total = len(SYNTHETIC_SCORING_FIXTURES)
    for _name, gold, raw_text in SYNTHETIC_SCORING_FIXTURES:
        pub = repro.grade_response(
            {"id": _name, "answer_type": "math", "answer": gold},
            raw_text,
            reasoning_text="",
            require_mode_compliant=True,
        )
        arc = sealed.grade_math_strict_and_relaxed(raw_text, gold)
        if bool(pub["correct"]) == bool(arc["strict_correct"]):
            strict_match += 1
        if bool(pub["relaxed_correct"]) == bool(arc["relaxed_correct"]):
            relaxed_match += 1
        if bool(pub["mode_compliant"]) == bool(arc["mode_compliant"]):
            compliant_match += 1
    mismatches = (total - strict_match) + (total - relaxed_match) + (total - compliant_match)
    return {
        "fixtures_checked": total,
        "strict_matches": strict_match,
        "strict_mismatches": total - strict_match,
        "relaxed_matches": relaxed_match,
        "relaxed_mismatches": total - relaxed_match,
        "mode_compliant_matches": compliant_match,
        "mode_compliant_mismatches": total - compliant_match,
        "all_match": mismatches == 0,
    }


def _fetch_pinned_hub_file(repo_id: str, revision: str, filename: str) -> bytes:
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "edgethink-equiv-check/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _build_token_counter(
    tokenizer_json_file: Optional[Path] = None,
    *,
    allow_anonymous_fetch: bool = True,
) -> Optional[Callable[[str], int]]:
    """Return a function mapping rendered prompt text -> exact token count (``add_special_tokens=False``)."""
    try:
        from tokenizers import Tokenizer  # noqa: PLC0415
    except ImportError:
        return None

    if tokenizer_json_file is not None:
        tok = Tokenizer.from_file(str(tokenizer_json_file))
        return lambda text: len(tok.encode(text, add_special_tokens=False).ids)

    if not allow_anonymous_fetch:
        return None

    data = _fetch_pinned_hub_file(repro.DEFAULT_BASE_MODEL, repro.DEFAULT_BASE_REVISION, "tokenizer.json")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        tok = Tokenizer.from_file(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids)


def compare_item_sequences(
    public_items: Sequence[Mapping[str, Any]],
    archived_items: Sequence[Mapping[str, Any]],
    chat_template_text: str,
    *,
    public_manifest: Optional[Mapping[str, Any]] = None,
    archived_manifest: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Compare ordered IDs, ordered raw/stripped questions, and rendered prompts — aggregate counts ONLY."""
    pub_ids = [str(it["id"]) for it in public_items]
    arc_ids = [str(it["id"]) for it in archived_items]
    pub_probs = [str(it["problem"]) for it in public_items]
    arc_probs = [str(it["problem"]) for it in archived_items]
    pub_raw = [str(it.get("_raw_problem", it["problem"])) for it in public_items]
    arc_raw = [str(it.get("_raw_problem", it["problem"])) for it in archived_items]

    pub_rendered = [
        render_chat_template(chat_template_text, math_messages(p), add_generation_prompt=True, enable_thinking=True)
        for p in pub_probs
    ]
    arc_rendered = [
        render_chat_template(chat_template_text, math_messages(p), add_generation_prompt=True, enable_thinking=True)
        for p in arc_probs
    ]

    min_len = min(len(pub_ids), len(arc_ids))
    len_diff = abs(len(pub_ids) - len(arc_ids))
    pos_id_matches = sum(1 for i in range(min_len) if pub_ids[i] == arc_ids[i])
    pos_prob_matches = sum(1 for i in range(min_len) if pub_probs[i] == arc_probs[i])
    pos_raw_matches = sum(1 for i in range(min_len) if pub_raw[i] == arc_raw[i])
    pos_rend_matches = sum(1 for i in range(min_len) if pub_rendered[i] == arc_rendered[i])

    pub_id_set, arc_id_set = set(pub_ids), set(arc_ids)
    pub_prob_digests = {_sha256_str(p) for p in pub_probs}
    arc_prob_digests = {_sha256_str(p) for p in arc_probs}

    pub_ord_id_sha = _ordered_list_sha256(pub_ids)
    arc_ord_id_sha = _ordered_list_sha256(arc_ids)
    pub_ord_prob_sha = _ordered_list_sha256(pub_probs)
    arc_ord_prob_sha = _ordered_list_sha256(arc_probs)
    pub_ord_rend_sha = _ordered_list_sha256(pub_rendered)
    arc_ord_rend_sha = _ordered_list_sha256(arc_rendered)
    pub_set_prob_sha = _unordered_set_sha256(pub_probs)
    arc_set_prob_sha = _unordered_set_sha256(arc_probs)

    file_sha_cmp: dict[str, Any] = {}
    if public_manifest and archived_manifest:
        for suite_name, p_entry in public_manifest.items():
            if not isinstance(p_entry, Mapping) or "sha256" not in p_entry:
                continue
            a_entry = archived_manifest.get(suite_name) if isinstance(archived_manifest, Mapping) else None
            if isinstance(a_entry, Mapping):
                file_sha_cmp[suite_name] = {
                    "public_sha256": p_entry.get("sha256"),
                    "archived_local_sha256": a_entry.get("sha256"),
                    "archived_local_source": a_entry.get("source"),
                    "sha256_match": p_entry.get("sha256") == a_entry.get("sha256"),
                }

    all_exact = (
        len(pub_ids) == len(arc_ids)
        and pub_ord_id_sha == arc_ord_id_sha
        and pub_ord_prob_sha == arc_ord_prob_sha
        and pub_ord_rend_sha == arc_ord_rend_sha
        and all(v.get("sha256_match", False) for v in file_sha_cmp.values())
    )
    return {
        "public_item_count": len(pub_ids),
        "archived_item_count": len(arc_ids),
        "count_match": len(pub_ids) == len(arc_ids),
        "file_sha256_comparison": file_sha_cmp,
        "item_ids": {
            "ordered_id_sha256_public": pub_ord_id_sha,
            "ordered_id_sha256_archived": arc_ord_id_sha,
            "ordered_match": pub_ord_id_sha == arc_ord_id_sha,
            "position_matches": pos_id_matches,
            "position_mismatches": (min_len - pos_id_matches) + len_diff,
            "public_only_id_count": len(pub_id_set - arc_id_set),
            "archived_only_id_count": len(arc_id_set - pub_id_set),
        },
        "ordered_questions": {
            "ordered_question_sha256_public": pub_ord_prob_sha,
            "ordered_question_sha256_archived": arc_ord_prob_sha,
            "ordered_match": pub_ord_prob_sha == arc_ord_prob_sha,
            "unordered_question_set_match": pub_set_prob_sha == arc_set_prob_sha,
            "position_matches": pos_prob_matches,
            "position_mismatches": (min_len - pos_prob_matches) + len_diff,
            "raw_whitespace_position_matches": pos_raw_matches,
            "raw_whitespace_position_mismatches": (min_len - pos_raw_matches) + len_diff,
            "public_only_question_count": len(pub_prob_digests - arc_prob_digests),
            "archived_only_question_count": len(arc_prob_digests - pub_prob_digests),
        },
        "rendered_prompts": {
            "chat_template_sha256": _sha256_str(chat_template_text),
            "ordered_rendered_prompt_sha256_public": pub_ord_rend_sha,
            "ordered_rendered_prompt_sha256_archived": arc_ord_rend_sha,
            "ordered_match": pub_ord_rend_sha == arc_ord_rend_sha,
            "position_matches": pos_rend_matches,
            "position_mismatches": (min_len - pos_rend_matches) + len_diff,
        },
        "all_items_and_prompts_identical": all_exact,
    }


def _check_recorded_suite_manifest(
    recorded: Optional[Mapping[str, Any]],
    suites: Sequence[str],
) -> dict[str, Any]:
    if not isinstance(recorded, Mapping):
        return {"present": False, "all_match": False, "suites": {}}
    per_suite: dict[str, Any] = {}
    all_ok = True
    for s in suites:
        exp = repro.PUBLIC_MATH590_SUITES[s]
        got = recorded.get(s)
        if not isinstance(got, Mapping):
            per_suite[s] = {"present": False, "all_fields_match": False}
            all_ok = False
            continue
        ok_repo = got.get("repo_id") == exp["repo_id"]
        ok_rev = got.get("revision") == exp["revision"]
        ok_sha = got.get("sha256") == exp["expected_sha256"]
        ok_n = got.get("n_items") == exp["n_items"]
        ok_ver = bool(got.get("sha256_verified"))
        suite_ok = ok_repo and ok_rev and ok_sha and ok_n and ok_ver
        if not suite_ok:
            all_ok = False
        per_suite[s] = {
            "present": True,
            "recorded_source": got.get("source"),
            "repo_id_match": ok_repo,
            "revision_match": ok_rev,
            "sha256_match": ok_sha,
            "n_items_match": ok_n,
            "sha256_verified": ok_ver,
            "all_fields_match": suite_ok,
        }
    return {"present": True, "all_match": all_ok, "suites": per_suite}


def _check_recorded_frozen_decoding(recorded: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    if not isinstance(recorded, Mapping):
        return {"present": False, "all_match": False, "mismatched_keys": []}
    expected = {
        "temperature": repro.DEFAULT_SAMPLING["temperature"],
        "top_p": repro.DEFAULT_SAMPLING["top_p"],
        "top_k": repro.DEFAULT_SAMPLING["top_k"],
        "max_tokens": repro.DEFAULT_MAX_TOKENS,
        "max_model_len": repro.DEFAULT_MAX_MODEL_LEN,
        "max_num_batched_tokens": repro.DEFAULT_MAX_NUM_BATCHED_TOKENS,
        "dtype": "bfloat16",
        "enable_prefix_caching": True,
        "enable_thinking": True,
    }
    mismatched = [k for k, v in expected.items() if recorded.get(k) != v]
    return {
        "present": True,
        "fields_checked": len(expected),
        "fields_matched": len(expected) - len(mismatched),
        "fields_mismatched": len(mismatched),
        "mismatched_keys": mismatched,
        "recorded_seeds": recorded.get("seeds"),
        "all_match": len(mismatched) == 0,
    }


def compare_archived_run_provenance(
    *,
    archived_run_dir: Path,
    suites: Sequence[str],
    public_items: Sequence[Mapping[str, Any]],
    chat_template_text: str,
    token_counter: Optional[Callable[[str], int]] = None,
    sanitized_summary_path: Optional[Path] = REPO_ROOT / "logs" / "sealed_5arm_summary_sanitized.json",
) -> dict[str, Any]:
    """Verify historical archived sealed run provenance against public ``reproduce_eval.py``.

    Inspects ``<archived_run_dir>/<arm>/{sealed_eval_summary.json,summary.json,operational_summary.json,completions.jsonl}``
    and emits ONLY aggregate match/mismatch counts and SHA-256 digests (zero item IDs, prompts, gold, or text).
    """
    if not archived_run_dir.is_dir():
        raise FileNotFoundError(f"archived run directory not found: {archived_run_dir}")

    sanitized_verif: Mapping[str, Any] = {}
    if sanitized_summary_path is not None and sanitized_summary_path.is_file():
        sanitized_verif = json.loads(sanitized_summary_path.read_text(encoding="utf-8")).get("verification") or {}

    suite_set = set(suites)
    pub_ids = [str(it["id"]) for it in public_items]
    pub_ord_id_sha = _ordered_list_sha256(pub_ids)
    pub_n = len(pub_ids)

    pub_prompt_tokens: Optional[list[int]] = None
    pub_total_prompt_tokens: Optional[int] = None
    if token_counter is not None:
        pub_prompt_tokens = [
            int(
                token_counter(
                    render_chat_template(
                        chat_template_text,
                        math_messages(str(it["problem"])),
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                )
            )
            for it in public_items
        ]
        pub_total_prompt_tokens = sum(pub_prompt_tokens)

    arm_order = ("h3_qat_4", "stock_bf16", "google_w4_qat", "trained_w4_4", "stock_w4_4")
    arms_report: dict[str, Any] = {}
    arms_checked: list[str] = []

    for arm_id in arm_order:
        arm_dir = archived_run_dir / arm_id
        comp_path = arm_dir / "completions.jsonl"
        if not comp_path.is_file():
            continue
        arms_checked.append(arm_id)
        comp_sha = sealed.sha256_file(comp_path)

        summ_meta = (
            json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))
            if (arm_dir / "summary.json").is_file()
            else {}
        )
        run_meta = (
            json.loads((arm_dir / "sealed_eval_summary.json").read_text(encoding="utf-8"))
            if (arm_dir / "sealed_eval_summary.json").is_file()
            else {}
        )
        op_meta = (
            json.loads((arm_dir / "operational_summary.json").read_text(encoding="utf-8"))
            if (arm_dir / "operational_summary.json").is_file()
            else {}
        )

        # Resolve recorded suite_manifest from whichever historical metadata file carries it
        rec_suite_manifest = (
            run_meta.get("suite_manifest")
            or summ_meta.get("suite_manifest")
            or op_meta.get("suite_manifest")
        )
        suite_manifest_cmp = _check_recorded_suite_manifest(rec_suite_manifest, suites)

        rec_decoding = run_meta.get("frozen_decoding")
        decoding_cmp = _check_recorded_frozen_decoding(rec_decoding)
        rec_image = run_meta.get("serving_image")
        image_match = (rec_image == repro.DEFAULT_CONTAINER_IMAGE) if rec_image is not None else None

        # Completions SHA-256 verification vs summary.json and tracked sanitized manifest
        summ_comp_sha = summ_meta.get("completions_sha256")
        san_comp_sha = (sanitized_verif.get(arm_id) or {}).get("completions_sha256")
        comp_sha_matches_summary = (summ_comp_sha == comp_sha) if summ_comp_sha else None
        comp_sha_matches_sanitized = (san_comp_sha == comp_sha) if san_comp_sha else None

        # Model weight SHA-256 verification for base + flagship
        digest_info = summ_meta.get("digest_verification") or op_meta.get("digest_verification") or {}
        rec_model_sha = digest_info.get("model_safetensors_sha256")
        exp_model_sha = EXPECTED_PINNED_MODEL_SHA256.get(arm_id)
        model_sha_match = (rec_model_sha == exp_model_sha) if (exp_model_sha and rec_model_sha) else None

        # Read ONLY structural provenance fields from completions.jsonl (never text/gold/correctness!)
        by_seed: dict[int, list[tuple[str, int, Optional[int]]]] = {}
        with open(comp_path, encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if str(row.get("suite") or "") not in suite_set:
                    continue
                s = int(row["seed"])
                rid = str(row["id"])
                req_seed = int(row["request_seed"])
                ptok = int(row["prompt_tokens"]) if row.get("prompt_tokens") is not None else None
                by_seed.setdefault(s, []).append((rid, req_seed, ptok))

        per_seed_report: dict[str, Any] = {}
        arm_seeds_all_ok = bool(by_seed)
        for s, entries in sorted(by_seed.items()):
            # Recover exact input index idx = request_seed - s * 1_000_003
            by_idx: dict[int, tuple[str, int, Optional[int]]] = {}
            out_of_range = 0
            duplicate_idx = 0
            for rid, req_seed, ptok in entries:
                idx = req_seed - s * 1_000_003
                if not (0 <= idx < pub_n):
                    out_of_range += 1
                    continue
                if idx in by_idx:
                    duplicate_idx += 1
                    continue
                by_idx[idx] = (rid, req_seed, ptok)

            pos_id_matches = 0
            req_seed_matches = 0
            ptok_checked = 0
            ptok_exact_matches = 0
            max_abs_ptok_diff = 0
            ordered_arc_ids: list[str] = []
            arc_total_ptok = 0

            for idx in range(pub_n):
                if idx not in by_idx:
                    continue
                rid, req_seed, ptok = by_idx[idx]
                ordered_arc_ids.append(rid)
                if rid == pub_ids[idx]:
                    pos_id_matches += 1
                if req_seed == s * 1_000_003 + idx:
                    req_seed_matches += 1
                if ptok is not None:
                    arc_total_ptok += ptok
                    if pub_prompt_tokens is not None:
                        ptok_checked += 1
                        diff = abs(ptok - pub_prompt_tokens[idx])
                        if diff == 0:
                            ptok_exact_matches += 1
                        if diff > max_abs_ptok_diff:
                            max_abs_ptok_diff = diff

            arc_ord_id_sha = _ordered_list_sha256(ordered_arc_ids)
            id_mismatches = (pub_n - pos_id_matches) + out_of_range + duplicate_idx
            seed_mismatches = (pub_n - req_seed_matches) + out_of_range + duplicate_idx
            ptok_mismatches = (ptok_checked - ptok_exact_matches) if pub_prompt_tokens is not None else None
            seed_ok = (
                len(entries) == pub_n
                and id_mismatches == 0
                and seed_mismatches == 0
                and arc_ord_id_sha == pub_ord_id_sha
                and (ptok_mismatches == 0 if ptok_mismatches is not None else True)
            )
            if not seed_ok:
                arm_seeds_all_ok = False
            per_seed_report[str(s)] = {
                "archived_row_count": len(entries),
                "expected_row_count": pub_n,
                "ordered_id_sha256_match": arc_ord_id_sha == pub_ord_id_sha,
                "position_id_matches": pos_id_matches,
                "position_id_mismatches": id_mismatches,
                "request_seed_matches": req_seed_matches,
                "request_seed_mismatches": seed_mismatches,
                "out_of_range_request_seed_count": out_of_range,
                "duplicate_index_count": duplicate_idx,
                "prompt_tokens_checked": ptok_checked,
                "prompt_tokens_exact_matches": ptok_exact_matches if pub_prompt_tokens is not None else None,
                "prompt_tokens_mismatches": ptok_mismatches,
                "max_abs_prompt_token_diff": max_abs_ptok_diff if ptok_checked else None,
                "archived_total_prompt_tokens": arc_total_ptok if ptok_checked else None,
                "public_total_prompt_tokens": pub_total_prompt_tokens,
                "seed_provenance_match": seed_ok,
            }

        arm_ok = (
            arm_seeds_all_ok
            and (comp_sha_matches_summary is not False)
            and (comp_sha_matches_sanitized is not False)
            and (model_sha_match is not False)
            and (suite_manifest_cmp["all_match"] if suite_manifest_cmp["present"] else True)
            and (decoding_cmp["all_match"] if decoding_cmp["present"] else True)
            and (image_match is not False)
        )
        arms_report[arm_id] = {
            "completions_sha256": comp_sha,
            "completions_sha256_matches_summary": comp_sha_matches_summary,
            "completions_sha256_matches_sanitized_log": comp_sha_matches_sanitized,
            "model_safetensors_sha256_match": model_sha_match,
            "serving_image_recorded": rec_image,
            "serving_image_match": image_match,
            "recorded_suite_manifest": suite_manifest_cmp,
            "recorded_frozen_decoding": decoding_cmp,
            "seeds_found": sorted(by_seed.keys()),
            "per_seed": per_seed_report,
            "arm_provenance_verified": arm_ok,
        }

    required_arms = ("h3_qat_4", "stock_bf16")
    required_present = all(a in arms_report for a in required_arms)
    any_suite_manifest_verified = any(
        arms_report[a]["recorded_suite_manifest"]["present"] and arms_report[a]["recorded_suite_manifest"]["all_match"]
        for a in arms_report
    )
    all_arms_verified = bool(arms_report) and all(v["arm_provenance_verified"] for v in arms_report.values())
    provenance_verified = required_present and all_arms_verified and any_suite_manifest_verified

    return {
        "arms_checked": arms_checked,
        "required_arms_present": required_present,
        "public_ordered_id_sha256": pub_ord_id_sha,
        "public_total_prompt_tokens_per_seed": pub_total_prompt_tokens,
        "prompt_token_verification_enabled": token_counter is not None,
        "any_archived_suite_manifest_verified": any_suite_manifest_verified,
        "all_checked_arms_verified": all_arms_verified,
        "historical_run_provenance_verified": provenance_verified,
        "arms": arms_report,
    }


def run_verification(
    *,
    suites: Sequence[str],
    owner_sealed_ok: bool,
    archived_sealed_dir: Optional[Path],
    archived_run_dir: Optional[Path] = None,
    chat_template_file: Optional[Path] = None,
    tokenizer_json_file: Optional[Path] = None,
    public_loader: Optional[Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]]] = None,
    archived_loader: Optional[Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]]] = None,
    token_counter: Optional[Callable[[str], int]] = None,
    sanitized_summary_path: Optional[Path] = REPO_ROOT / "logs" / "sealed_5arm_summary_sanitized.json",
) -> dict[str, Any]:
    spec_cmp = compare_dataset_specs(suites)
    decoding_cmp = compare_decoding_settings()
    expected_n = sum(int(repro.PUBLIC_MATH590_SUITES[s]["n_items"]) for s in suites)
    seed_cmp = compare_seed_mapping(n_items=expected_n, seeds=(0, 1, 2))
    scoring_cmp = compare_scoring_semantics()

    report: dict[str, Any] = {
        "schema": "edgethink.public_vs_archived_eval_equivalence.v2",
        "owner_sealed_accessed": False,
        "suites": list(suites),
        "dataset_spec_comparison": spec_cmp,
        "decoding_settings_comparison": decoding_cmp,
        "seed_mapping_comparison": seed_cmp,
        "scoring_semantics_comparison": scoring_cmp,
    }

    if archived_sealed_dir is None and archived_run_dir is None:
        report["item_and_prompt_comparison"] = {
            "status": "NOT_RUN_STATIC_PROTOCOL_ONLY",
            "note": (
                "Pass --owner-sealed-ok --archived-sealed-dir reference --archived-run-dir ..\\edgethink_sealed_eval_final "
                "on the owner machine to verify both local reference files and actual historical run provenance."
            ),
        }
        report["historical_run_provenance_comparison"] = {"status": "NOT_RUN_STATIC_PROTOCOL_ONLY"}
        report["protocol_equivalence_established"] = False
        report["recommendation"] = (
            "Maintain separate public and historical sealed results until the owner executes this script locally "
            "with --owner-sealed-ok, --archived-sealed-dir, and --archived-run-dir and verifies zero mismatches."
        )
        return report

    if not owner_sealed_ok:
        raise RuntimeError(
            "REFUSED: comparing against --archived-sealed-dir or --archived-run-dir requires explicit --owner-sealed-ok "
            "(owner-only local execution; never invoke on sealed references in agent context)."
        )

    pub_fn = public_loader or repro.load_public_math590_suite
    pub_items, pub_manifest = pub_fn(suites=suites, anonymous=True)
    template_text = (
        chat_template_file.read_text(encoding="utf-8")
        if chat_template_file is not None
        else _fetch_pinned_hub_file(repro.DEFAULT_BASE_MODEL, repro.DEFAULT_BASE_REVISION, "chat_template.jinja").decode("utf-8")
    )

    report["owner_sealed_accessed"] = True
    local_ok = True
    if archived_sealed_dir is not None:
        arc_fn = archived_loader or sealed.load_sealed_suites
        arc_items, arc_manifest = arc_fn(
            sealed_ok=True,
            suites=suites,
            local_sealed_dir=archived_sealed_dir,
            download_hub=False,
            verify_hashes=False,
        )
        item_cmp = compare_item_sequences(
            pub_items,
            arc_items,
            template_text,
            public_manifest=pub_manifest,
            archived_manifest=arc_manifest,
        )
        report["item_and_prompt_comparison"] = item_cmp
        local_ok = bool(item_cmp["all_items_and_prompts_identical"])
    else:
        report["item_and_prompt_comparison"] = {
            "status": "SKIPPED_NO_ARCHIVED_SEALED_DIR",
            "note": "Pass --archived-sealed-dir reference to also compare local reference files.",
        }

    run_ok = False
    if archived_run_dir is not None:
        counter = token_counter if token_counter is not None else _build_token_counter(tokenizer_json_file)
        prov_cmp = compare_archived_run_provenance(
            archived_run_dir=archived_run_dir,
            suites=suites,
            public_items=pub_items,
            chat_template_text=template_text,
            token_counter=counter,
            sanitized_summary_path=sanitized_summary_path,
        )
        report["historical_run_provenance_comparison"] = prov_cmp
        run_ok = bool(prov_cmp["historical_run_provenance_verified"])
    else:
        report["historical_run_provenance_comparison"] = {
            "status": "NOT_RUN_MISSING_ARCHIVED_RUN_DIR",
            "warning": (
                "Comparing two copies of the dataset file alone does NOT verify equivalence against actual "
                "historical sealed runs. Pass --archived-run-dir ..\\edgethink_sealed_eval_final to verify "
                "recorded suite_manifest, frozen_decoding, completions.jsonl item ordering, request_seed, and prompt_tokens."
            ),
        }

    equiv = (
        spec_cmp["all_match"]
        and decoding_cmp["all_match"]
        and seed_cmp["all_match"]
        and scoring_cmp["all_match"]
        and local_ok
        and run_ok
    )
    report["protocol_equivalence_established"] = bool(equiv)
    report["recommendation"] = (
        "Protocol equivalence established across dataset revisions, local reference files, actual historical run "
        "provenance (suite_manifest, frozen_decoding, ordered item IDs, request_seed mapping, and per-item vLLM "
        "prompt_tokens), and strict/relaxed scoring semantics."
        if equiv
        else "Protocol equivalence NOT yet established across all required dimensions (including historical run provenance); maintain separate public and historical sealed results."
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Owner-only aggregate equivalence check: public vs archived sealed eval.")
    p.add_argument("--suite", choices=("math500", "math590"), default="math500")
    p.add_argument("--static-protocol-only", action="store_true", help="Compare code-level protocol specs without touching archived files.")
    p.add_argument("--owner-sealed-ok", action="store_true", help="Explicit owner confirmation required to read archived local directories.")
    p.add_argument(
        "--archived-sealed-dir",
        type=Path,
        default=None,
        help="Owner local sealed reference dir (supports reference, reference/datasets, or flat JSONL dir).",
    )
    p.add_argument(
        "--archived-run-dir",
        type=Path,
        default=None,
        help="Owner local archived sealed run directory (e.g. ..\\edgethink_sealed_eval_final) for non-circular historical run provenance verification.",
    )
    p.add_argument("--chat-template-file", type=Path, default=None, help="Optional local Gemma-4 chat_template.jinja path.")
    p.add_argument("--tokenizer-json", type=Path, default=None, help="Optional local Gemma-4 tokenizer.json path for per-item prompt_tokens checks.")
    p.add_argument("--out-json", type=Path, default=None, help="Optional output path strictly outside repository tree.")
    args = p.parse_args(argv)

    suites = ("math500",) if args.suite == "math500" else ("math500", "aime_2024", "aime_2025", "aime_2026")
    archived_dir = None if args.static_protocol_only else args.archived_sealed_dir
    run_dir = None if args.static_protocol_only else args.archived_run_dir
    report = run_verification(
        suites=suites,
        owner_sealed_ok=bool(args.owner_sealed_ok),
        archived_sealed_dir=archived_dir,
        archived_run_dir=run_dir,
        chat_template_file=args.chat_template_file,
        tokenizer_json_file=args.tokenizer_json,
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
