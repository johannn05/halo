"""Synthetic-fixture CPU unit tests for scripts/edgethink/adjudicate_historical_contamination.py.

Zero access to real ``reference/`` or real audit artifacts: verifies exact 3-case near-duplicate reproduction,
SHA-256 fail-closed pin checks, interactive inheritance for shared H3/G0 matches, closed-vocabulary validation,
and strict zero-leakage guarantees on both stdout and ``--out``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for _entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import adjudicate_historical_contamination as adj  # noqa: E402
import wave_f_pool as wave_f  # noqa: E402
import wave_g_pool as wave_g  # noqa: E402
import wave_g_sealed_check as sealed  # noqa: E402
from data.dedup import normalize_prompt_text  # noqa: E402

SECRET_DEV = "quokka_secret_dev_marker_991"
SECRET_MATH500 = "narwhal_secret_m500_marker_772"
MATH_SUFFIX = "\n\nPut your final answer in \\boxed{}."


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _five_word_windows(text: str) -> set[str]:
    out: set[str] = set()
    for form in (text, normalize_prompt_text(text)):
        words = form.split()
        out |= {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}
    return out


def _build_synthetic_workspace(tmp_path: Path) -> tuple[Path, tuple[adj.FlaggedCaseSpec, ...], dict[str, str]]:
    """Create a complete synthetic 3-case fixture mimicking H3 train, H3 aux test, and G0 v4."""
    cfg_src = REPO_ROOT / "configs" / "edgethink" / "wave_g_pool.json"
    cfg_dst = tmp_path / "configs" / "edgethink" / "wave_g_pool.json"
    cfg_dst.parent.mkdir(parents=True, exist_ok=True)
    cfg_dst.write_bytes(cfg_src.read_bytes())

    cand_monkey_raw = 'How many distinct arrangements of the letters in the word "monkey"\' are there?'
    cand_monkey_wrapped = cand_monkey_raw + MATH_SUFFIX
    cand_comb_raw = "Determine the number of ways to arrange the letters of the word COMBINATION."
    cand_comb_wrapped = cand_comb_raw + MATH_SUFFIX
    clean_prompt = "Describe two practical differences between synchronous and asynchronous I/O in Python."

    # Synthetic references: dev_math has a template-similar anagram word; math500 has a materially identical phrasing.
    ref_dev_match = 'How many distinct arrangements of the letters in the word "quartz" are there?'
    ref_dev_other = f"Unrelated {SECRET_DEV} geometry riddle about heptagons and regular prisms."
    ref_m500_match = "Find the number of ways to arrange the letters of the word COMBINATION?"
    ref_m500_other = f"Unrelated {SECRET_MATH500} number theory question about modular inverses."

    ref_dev_path = tmp_path / "reference" / "datasets" / "splits" / "dev_math.jsonl"
    ref_dev_path.parent.mkdir(parents=True, exist_ok=True)
    ref_dev_path.write_text(
        json.dumps({"id": "dev_math-1", "problem": ref_dev_other, "answer": "false"}) + "\n"
        + json.dumps({"id": f"{SECRET_DEV}-row2", "problem": ref_dev_match, "answer": "720"}) + "\n",
        encoding="utf-8",
    )

    ref_m500_path = tmp_path / "reference" / "datasets" / "math500" / "test.jsonl"
    ref_m500_path.parent.mkdir(parents=True, exist_ok=True)
    ref_m500_path.write_text(
        json.dumps({"id": "test-1", "problem": ref_m500_other, "answer": "12345"}) + "\n"
        + json.dumps({
            "id": f"{SECRET_MATH500}-row2",
            "problem": ref_m500_match,
            "answer": "4989600",
            "solution": "There are 11 letters -> \\boxed{4989600}.",
        }) + "\n",
        encoding="utf-8",
    )

    row_monkey = {
        "id": "sft20a/train_math_v4/38597/g1",
        "category": "math",
        "source": "student:pilot_b1",
        "messages": [
            {"role": "user", "content": cand_monkey_wrapped},
            {"role": "assistant", "content": "6! = \\boxed{720}."},
        ],
    }
    row_comb = {
        "id": "sft_test::train_math/35022/s0",
        "category": "math",
        "source": "teacher:gemma4",
        "messages": [
            {"role": "user", "content": cand_comb_wrapped},
            {"role": "assistant", "content": "11!/(2!2!2!) = \\boxed{4989600}."},
        ],
    }
    row_clean = {
        "id": "general_qa/clean_1",
        "category": "general_qa",
        "source": "ultrachat",
        "messages": [
            {"role": "user", "content": clean_prompt},
            {"role": "assistant", "content": "Synchronous blocks; asynchronous yields."},
        ],
    }
    row_cal_clean = {
        "id": "wave_c_cal::general_qa/clean_1",
        "category": "general_qa",
        "source": "ultrachat",
        "messages": row_clean["messages"],
    }

    def write_bundle(cand_rel: str, src_rel: str, rows: list[dict], src_rows: list[dict]) -> tuple[Path, Path]:
        cp = tmp_path / cand_rel
        sp = tmp_path / src_rel
        wave_f.write_jsonl(cp, rows)
        wave_f.write_jsonl(sp, src_rows)
        return cp, sp

    src_monkey = {
        "id": row_monkey["id"],
        "text_sha256": wave_g.sha256_text(cand_monkey_wrapped),
        "texts": [cand_monkey_wrapped, cand_monkey_raw],
    }
    src_comb = {
        "id": row_comb["id"],
        "text_sha256": wave_g.sha256_text(cand_comb_wrapped),
        "texts": [cand_comb_wrapped, cand_comb_raw],
    }
    src_clean = {"id": row_clean["id"], "text_sha256": wave_g.sha256_text(clean_prompt), "texts": [clean_prompt]}
    src_cal_clean = {"id": row_cal_clean["id"], "text_sha256": wave_g.sha256_text(clean_prompt), "texts": [clean_prompt]}

    h3_cand, h3_src = write_bundle(
        "artifacts/historical_audit/h3_sft_train_candidates.jsonl",
        "artifacts/historical_audit/h3_sft_train_source_texts.jsonl",
        [row_clean, row_monkey],
        [src_clean, src_monkey],
    )
    aux_cand, aux_src = write_bundle(
        "artifacts/historical_audit/h3_cal172_and_test137_candidates.jsonl",
        "artifacts/historical_audit/h3_cal172_and_test137_source_texts.jsonl",
        [row_cal_clean, row_comb],
        [src_cal_clean, src_comb],
    )
    g0_cand, g0_src = write_bundle(
        "artifacts/wave_g_curated/g0_training_rows_v4.jsonl",
        "artifacts/wave_g_curated/g0_source_texts_v4.jsonl",
        [row_clean, row_monkey],
        [src_clean, src_monkey],
    )

    rep_h3 = tmp_path / "logs/historical_audit/sealed_h3_sft_train_dev_math.json"
    rep_aux = tmp_path / "logs/historical_audit/sealed_h3_cal_test_math500.json"
    rep_g0 = tmp_path / "logs/wave_g_curated/sealed_g0_v4_dev_math.json"

    assert sealed.main(["--candidates", str(h3_cand), "--source-texts", str(h3_src), "--reference-dir", str(ref_dev_path.parent), "--out", str(rep_h3)]) == 0
    assert sealed.main(["--candidates", str(aux_cand), "--source-texts", str(aux_src), "--reference-dir", str(ref_m500_path.parent), "--out", str(rep_aux)]) == 0
    assert sealed.main(["--candidates", str(g0_cand), "--source-texts", str(g0_src), "--reference-dir", str(ref_dev_path.parent), "--out", str(rep_g0)]) == 0

    cases = (
        adj.FlaggedCaseSpec(
            case_id="h3_sft_train_dev_math",
            bundle_tag="h3_sft_train",
            origin_split="shortest_natural_sft/dataset[train]",
            origin_role="train",
            corpus="dev_math",
            candidate_id=row_monkey["id"],
            report_relpath="logs/historical_audit/sealed_h3_sft_train_dev_math.json",
            report_sha256=_sha_file(rep_h3),
            candidates_relpath="artifacts/historical_audit/h3_sft_train_candidates.jsonl",
            candidates_sha256=_sha_file(h3_cand),
            source_texts_relpath="artifacts/historical_audit/h3_sft_train_source_texts.jsonl",
            source_texts_sha256=_sha_file(h3_src),
            reference_relpath="reference/datasets/splits/dev_math.jsonl",
            reference_sha256=_sha_file(ref_dev_path),
        ),
        adj.FlaggedCaseSpec(
            case_id="h3_cal_test_math500",
            bundle_tag="h3_cal_test",
            origin_split="shortest_natural_sft/dataset[test]",
            origin_role="heldout_test",
            corpus="math500",
            candidate_id=row_comb["id"],
            report_relpath="logs/historical_audit/sealed_h3_cal_test_math500.json",
            report_sha256=_sha_file(rep_aux),
            candidates_relpath="artifacts/historical_audit/h3_cal172_and_test137_candidates.jsonl",
            candidates_sha256=_sha_file(aux_cand),
            source_texts_relpath="artifacts/historical_audit/h3_cal172_and_test137_source_texts.jsonl",
            source_texts_sha256=_sha_file(aux_src),
            reference_relpath="reference/datasets/math500/test.jsonl",
            reference_sha256=_sha_file(ref_m500_path),
        ),
        adj.FlaggedCaseSpec(
            case_id="g0_v4_dev_math",
            bundle_tag="g0_v4",
            origin_split="g0_training_rows_v4.jsonl",
            origin_role="train",
            corpus="dev_math",
            candidate_id=row_monkey["id"],
            report_relpath="logs/wave_g_curated/sealed_g0_v4_dev_math.json",
            report_sha256=_sha_file(rep_g0),
            candidates_relpath="artifacts/wave_g_curated/g0_training_rows_v4.jsonl",
            candidates_sha256=_sha_file(g0_cand),
            source_texts_relpath="artifacts/wave_g_curated/g0_source_texts_v4.jsonl",
            source_texts_sha256=_sha_file(g0_src),
            reference_relpath="reference/datasets/splits/dev_math.jsonl",
            reference_sha256=_sha_file(ref_dev_path),
        ),
    )
    secrets = {
        "ref_dev_match": ref_dev_match,
        "ref_dev_other": ref_dev_other,
        "ref_m500_match": ref_m500_match,
        "ref_m500_other": ref_m500_other,
        "ref_dev_file": ref_dev_path.name,
        "ref_m500_file": ref_m500_path.name,
    }
    return tmp_path, cases, secrets


def test_interactive_adjudication_all_three_cases_and_zero_leakage(tmp_path: Path) -> None:
    ws, cases, secrets = _build_synthetic_workspace(tmp_path)
    out_path = tmp_path / "sanitized_adjudication.json"

    # Interactive inputs:
    # Case 1 (h3_sft_train_dev_math): [2] materially_equivalent, same_answer=y
    # Case 2 (h3_cal_test_math500):   [1] genuine_duplication, same_answer=y
    # Case 3 (g0_v4_dev_math):        "" (press Enter to inherit Case 1 since candidate + matched ref are identical)
    answers = iter(["2", "y", "1", "y", ""])
    priv = io.StringIO()
    pub = io.StringIO()

    code = adj.main(
        ["--repo-root", str(ws), "--out", str(out_path)],
        cases=cases,
        input_fn=lambda _: next(answers),
        private_stream=priv,
        public_stream=pub,
    )
    assert code == 0
    assert out_path.is_file()

    # Private stderr stream DOES show matched reference pairs for the owner:
    priv_text = priv.getvalue()
    assert secrets["ref_dev_match"] in priv_text
    assert secrets["ref_m500_match"] in priv_text
    assert "4989600" in priv_text
    assert "Same candidate + matched reference(s) as Case 1 (h3_sft_train_dev_math): True" in priv_text

    # Public stdout AND written --out file are identical sanitized JSON with ZERO reference leakage:
    pub_text = pub.getvalue()
    file_text = out_path.read_text(encoding="utf-8")
    assert pub_text == file_text
    parsed = json.loads(file_text)

    assert parsed["schema"] == adj.SCHEMA_VERSION
    assert parsed["all_pinned_hashes_verified"] is True
    assert parsed["cases"]["h3_sft_train_dev_math"]["classification"] == "materially_equivalent"
    assert parsed["cases"]["h3_cal_test_math500"]["classification"] == "genuine_duplication"
    assert parsed["cases"]["g0_v4_dev_math"]["classification"] == "materially_equivalent"
    assert parsed["cross_case_equivalence"] == {
        "h3_sft_train_and_g0_v4_same_candidate_id": True,
        "h3_sft_train_and_g0_v4_same_candidate_user_sha256": True,
        "h3_sft_train_and_g0_v4_same_candidate_assistant_sha256": True,
        "h3_sft_train_and_g0_v4_same_matched_references": True,
    }
    assert parsed["aggregate"]["total_flagged_cases"] == 3
    assert parsed["aggregate"]["unique_flagged_candidate_corpus_pairs"] == 2
    assert parsed["aggregate"]["counts_by_origin"]["calibration_172"] == {"flagged": 0}
    assert parsed["aggregate"]["any_genuine_or_equivalent_in_train"] is True
    assert parsed["aggregate"]["any_genuine_or_equivalent_in_calibration"] is False
    assert parsed["aggregate"]["any_genuine_or_equivalent_in_heldout_test"] is True
    assert parsed["aggregate"]["any_genuine_or_equivalent_in_sealed_math500"] is True
    assert parsed["aggregate"]["any_unresolved"] is False

    # Zero-leakage audit across both stdout and --out:
    forbidden = {
        SECRET_DEV,
        SECRET_MATH500,
        "quartz",
        "COMBINATION",
        "monkey",
        "4989600",
        secrets["ref_dev_file"],
        secrets["ref_m500_file"],
        "reference/",
    }
    for key in ("ref_dev_match", "ref_dev_other", "ref_m500_match", "ref_m500_other"):
        txt = secrets[key]
        forbidden |= _five_word_windows(txt)
        forbidden.add(wave_g.sha256_text(txt))
        forbidden.add(wave_g.sha256_text(normalize_prompt_text(txt)))
    leaked = [tok for tok in forbidden if tok in file_text or tok in pub_text]
    assert not leaked, f"unexpected reference leakage in sanitized output: {leaked}"


def test_sha256_pin_mismatch_fails_closed_without_writing_output(tmp_path: Path) -> None:
    ws, cases, _ = _build_synthetic_workspace(tmp_path)
    tampered = (
        dataclasses.replace(cases[0], reference_sha256="0" * 64),
        cases[1],
        cases[2],
    )
    out_path = tmp_path / "should_not_exist.json"
    priv = io.StringIO()
    pub = io.StringIO()
    code = adj.main(["--repo-root", str(ws), "--out", str(out_path)], cases=tampered, private_stream=priv, public_stream=pub)
    assert code == 2
    assert not out_path.exists()
    assert pub.getvalue() == ""
    assert "SHA-256 mismatch" in priv.getvalue()
    assert "dev_math.jsonl" not in priv.getvalue()


def test_inspect_only_writes_no_files_and_empty_stdout(tmp_path: Path) -> None:
    ws, cases, secrets = _build_synthetic_workspace(tmp_path)
    out_path = tmp_path / "should_not_exist.json"
    priv = io.StringIO()
    pub = io.StringIO()
    code = adj.main(
        ["--repo-root", str(ws), "--out", str(out_path), "--inspect-only"],
        cases=cases,
        private_stream=priv,
        public_stream=pub,
    )
    assert code == 0
    assert not out_path.exists()
    assert pub.getvalue() == ""
    assert secrets["ref_dev_match"] in priv.getvalue()
    assert secrets["ref_m500_match"] in priv.getvalue()


def test_decisions_flag_rejects_free_text_and_accepts_closed_vocabulary(tmp_path: Path) -> None:
    ws, cases, _ = _build_synthetic_workspace(tmp_path)
    out_path = tmp_path / "out.json"
    bad = {
        c.case_id: {"classification": "template_similarity", "same_answer_or_isomorphic": "no", "notes": "secret"}
        for c in cases
    }
    priv, pub = io.StringIO(), io.StringIO()
    code = adj.main(
        ["--repo-root", str(ws), "--out", str(out_path), "--decisions", json.dumps(bad)],
        cases=cases,
        private_stream=priv,
        public_stream=pub,
    )
    assert code == 2
    assert not out_path.exists()
    assert "disallowed fields" in priv.getvalue()

    good = {
        "h3_sft_train_dev_math": {"classification": "template_similarity", "same_answer_or_isomorphic": "no"},
        "h3_cal_test_math500": {"classification": "false_positive", "same_answer_or_isomorphic": "no"},
        "g0_v4_dev_math": {"classification": "template_similarity", "same_answer_or_isomorphic": "no"},
    }
    priv, pub = io.StringIO(), io.StringIO()
    code = adj.main(
        ["--repo-root", str(ws), "--out", str(out_path), "--decisions", json.dumps(good)],
        cases=cases,
        private_stream=priv,
        public_stream=pub,
    )
    assert code == 0
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["aggregate"]["any_genuine_or_equivalent_in_train"] is False
    assert parsed["aggregate"]["any_genuine_or_equivalent_in_sealed_math500"] is False
    assert parsed["aggregate"]["counts_by_classification"] == {
        "genuine_duplication": 0,
        "materially_equivalent": 0,
        "template_similarity": 2,
        "false_positive": 1,
        "unresolved": 0,
    }


def test_default_cases_pins_match_real_non_sealed_artifacts() -> None:
    """Verify non-sealed report, candidate, and source-text SHA-256 constants match the main checkout's files
    (never touches reference/)."""
    main_repo = REPO_ROOT.parent / "halo-private"
    if not (main_repo / "logs" / "historical_audit").is_dir():
        pytest.skip("main checkout non-sealed logs not present beside worktree")
    for case in adj.DEFAULT_CASES:
        assert _sha_file(main_repo / case.report_relpath) == case.report_sha256
        assert _sha_file(main_repo / case.candidates_relpath) == case.candidates_sha256
        assert _sha_file(main_repo / case.source_texts_relpath) == case.source_texts_sha256


def test_powershell_invocation_separates_private_stderr_from_sanitized_stdout(tmp_path: Path) -> None:
    """Verify live Windows PowerShell 5.1 CLI invocation writes ONLY sanitized JSON to --out and stdout."""
    import shutil
    import subprocess

    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    if ps_exe is None:
        pytest.skip("PowerShell not available on host")

    ws, _, secrets = _build_synthetic_workspace(tmp_path)
    out_path = tmp_path / "ps_sanitized.json"
    decisions = {
        "h3_sft_train_dev_math": {"classification": "template_similarity", "same_answer_or_isomorphic": "no"},
        "h3_cal_test_math500": {"classification": "genuine_duplication", "same_answer_or_isomorphic": "yes"},
        "g0_v4_dev_math": {"classification": "template_similarity", "same_answer_or_isomorphic": "no"},
    }
    dec_path = tmp_path / "decisions.json"
    dec_path.write_text(json.dumps(decisions), encoding="utf-8")

    script_path = REPO_ROOT / "scripts" / "edgethink" / "adjudicate_historical_contamination.py"
    ps_cmd = (
        f'& {{ $ErrorActionPreference = "Stop"; '
        f'python "{script_path}" --repo-root "{ws}" --no-pin --decisions "{dec_path}" --out "{out_path}"; '
        f'if ($LASTEXITCODE -ne 0) {{ throw "failed $LASTEXITCODE" }} }}'
    )
    proc = subprocess.run([ps_exe, "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert out_path.is_file()
    out_text = out_path.read_text(encoding="utf-8")
    parsed = json.loads(proc.stdout)
    assert parsed == json.loads(out_text)
    assert secrets["ref_dev_match"] in proc.stderr
    assert secrets["ref_m500_match"] in proc.stderr
    assert secrets["ref_dev_match"] not in proc.stdout
    assert secrets["ref_m500_match"] not in proc.stdout
    assert "4989600" not in proc.stdout and "4989600" not in out_text
    assert "dev_math.jsonl" not in proc.stdout and "test.jsonl" not in proc.stdout

