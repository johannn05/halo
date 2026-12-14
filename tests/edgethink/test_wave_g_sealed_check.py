"""Wave G sealed check on synthetic fixtures only: every candidate schema the pipeline writes, fail-closed reasons
kept apart from overlap levels, every overlap level, reference coverage per format, loud failure on an unparseable
or textless reference file, and an output that carries nothing of the references."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_g_pool  # noqa: E402
import wave_g_sealed_check as sealed  # noqa: E402
from data.dedup import normalize_prompt_text  # noqa: E402

CONFIG = wave_g_pool.load_config()
SECRET = "zebracornsecretmarker"
EXACT = "Dummy problem: a zork has 17 legs and a blip has 4 legs; how many legs do 3 zorks and 5 blips have together?"
NORMALIZED_STEM = "Dummy question about the quibble constant and the frobnication rate of a single standard widget line"
OPTIONS = ["three quibbles", "four quibbles", "five quibbles"]
FUZZY_RUN = "the lantern keeper counted every heron that crossed the marsh before the autumn tide arrived"
FUZZY = f"Story setup for a counting puzzle: {FUZZY_RUN}; how many herons would be counted in a week of dry weather?"
NEAR = "Find the smallest positive integer whose digits multiply to forty"
SHAPE = "If 12 + 15 = x and x * 3 = y, then what is y - 9 equal to?"
CLEAN = "Completely unrelated dummy text about pelicans, lighthouses, marmalade and the colour of autumn ferns at dusk"
REFERENCE_TEXTS = {
    "exact": EXACT,
    "normalized": f"  {NORMALIZED_STEM.upper()} ! ",
    "fuzzy": f"Orchard riddle {SECRET} quietly: {FUZZY_RUN} and then asked the miller how many fish swam upstream.",
    "near": f"Puzzle {SECRET} variant: {NEAR} and then report that integer in base nine please.",
    "shape": "Suppose 12 + 15 = p; p * 3 = q. Find q - 9.",
    "filler": f"{SECRET} reference only sentence with walrus tangerine quartz and violin",
}


def item(identifier: str, problem, **extra) -> dict:
    return {"id": identifier, "answer_type": "numeric", "problem": problem, "gold": "42", **extra}


CANDIDATES = [
    item("c/exact", EXACT),
    {"id": "c/normalized", "answer_type": "mcq", "question": NORMALIZED_STEM, "options": OPTIONS, "gold": "B"},
    {"id": "c/fuzzy", "messages": [{"role": "user", "content": FUZZY}, {"role": "assistant", "content": "42"}]},
    {"id": "c/near", "texts": [NEAR]},
    item("c/shape", SHAPE),
    item("c/clean", CLEAN, text_sha256=wave_g_pool.sha256_text(CLEAN)),
    item("c/missing", None),
    item("c/empty", "  "),
    item("c/nonstring", 1234),
    {"id": "c/struct", "messages": [{"role": "user", "content": [{"type": "text", "text": EXACT}]}]},
    item("c/dup", CLEAN),
    item("c/dup", EXACT),
    item("c/hash", CLEAN, text_sha256="0" * 64),
    item(None, CLEAN),
]
EXPECTED = {
    "c/exact": "overlap:exact", "c/normalized": "overlap:normalized", "c/fuzzy": "overlap:fuzzy_13gram",
    "c/near": "overlap:near_duplicate", "c/shape": "overlap:structural", "c/clean": "clean",
    "c/missing": "missing_text", "c/empty": "empty_text", "c/nonstring": "non_string_text",
    "c/struct": "unsupported_structure", "c/dup": "duplicate_id", "c/hash": "text_hash_unverifiable",
    "row:14": "missing_id",
}  # fmt: skip


@pytest.fixture
def reference_dir(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    folder = tmp_path / "dummy_sealed_set"
    (folder / "nested_private_dir").mkdir(parents=True)
    (folder / "part_one_hidden_name.jsonl").write_text(
        json.dumps({"problem": REFERENCE_TEXTS["exact"], "answer": "71", "id": f"{SECRET}-1"}) + "\n"
        + json.dumps({"problem": REFERENCE_TEXTS["filler"]}) + "\n"
        + json.dumps({"answer": "only an answer", "id": f"{SECRET}-2"}) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    (folder / "part_two.csv").write_text(
        "Question,Answer\n" + f'"{REFERENCE_TEXTS["normalized"]}",7\n', encoding="utf-8"
    )  # fmt: skip
    (folder / "part_three.json").write_text(
        json.dumps([{"prompt": REFERENCE_TEXTS["shape"]}, 17, {"messages": [{"role": "user", "content": REFERENCE_TEXTS["near"]}]}]),
        encoding="utf-8",
    )  # fmt: skip
    pd.DataFrame([{"question": REFERENCE_TEXTS["fuzzy"], "id": f"{SECRET}-3"}]).to_parquet(
        folder / "nested_private_dir" / "part_four.parquet"
    )
    (folder / "README.md").write_text("notes", encoding="utf-8")
    return folder


def write_jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def run(tmp_path, reference_dir, rows=CANDIDATES, *extra):
    out = tmp_path / "decisions.json"
    candidates = write_jsonl(tmp_path / "candidates.jsonl", rows)
    code = sealed.main(["--candidates", str(candidates), "--reference-dir", str(reference_dir), "--out", str(out), *extra])
    return code, out


def test_every_candidate_gets_one_decision_and_reason(reference_dir, tmp_path):
    code, out = run(tmp_path, reference_dir)
    assert code == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["reasons"] == EXPECTED
    assert result["decisions"] == {key: "keep" if reason == "clean" else "exclude" for key, reason in EXPECTED.items()}


def test_aggregate_keeps_invalid_reasons_apart_from_overlaps(reference_dir, tmp_path):
    _, out = run(tmp_path, reference_dir)
    aggregate = json.loads(out.read_text(encoding="utf-8"))["aggregate"]
    assert aggregate["candidates"] == len(CANDIDATES) and aggregate["decided_ids"] == len(EXPECTED)
    assert aggregate["kept"] == 1 and aggregate["excluded"] == len(EXPECTED) - 1
    assert aggregate["excluded_without_text"] == 4 and aggregate["excluded_hash"] == 1 and aggregate["excluded_id"] == 3
    assert aggregate["excluded_overlap"] == 5
    assert aggregate["overlap_by_level"] == {
        "exact": 1, "normalized": 1, "fuzzy_13gram": 1, "near_duplicate": 1, "structural": 1,
    }  # fmt: skip
    assert aggregate["invalid_by_reason"]["duplicate_id"] == 2 and aggregate["invalid_by_reason"]["missing_id"] == 1
    assert aggregate["schemas"] == {"item": 11, "messages": 2, "texts": 1}
    assert aggregate["text_hash"] == {"absent": 5, "failed": 1, "unchecked": 7, "verified": 1}


def test_reference_coverage_per_format(reference_dir, tmp_path):
    _, out = run(tmp_path, reference_dir)
    aggregate = json.loads(out.read_text(encoding="utf-8"))["aggregate"]
    assert aggregate["reference_coverage"] == {
        "files_read": 4,
        "files_by_format": {"csv": 1, "json": 1, "jsonl": 1, "parquet": 1},
        "records_parsed_by_format": {"csv": 1, "json": 2, "jsonl": 3, "parquet": 1},
        "records_skipped_unparseable_by_format": {"json": 1},
        "records_without_text_by_format": {"jsonl": 1},
        "texts_by_format": {"csv": 1, "json": 2, "jsonl": 2, "parquet": 1},
        "files_ignored_unsupported_format": 1,
    }
    assert aggregate["reference_texts_scanned"] == 6


def test_the_pilot_schema_regression_reads_problem_and_mcq_question(reference_dir, tmp_path):
    """Pool items carry no ``texts`` field: ``problem`` rows and mcq rows (``question`` + ``options``, no
    ``problem``) are both read, so a well-formed pilot file has no row excluded as without text."""
    stem = "Dummy mcq stem about dormice and tulips with no overlap anywhere"
    raw = stem + "\nA. one\nB. two\nC. three"
    rows = [item("p/1", CLEAN, text_sha256=wave_g_pool.sha256_text(CLEAN)),
            {"id": "p/2", "answer_type": "mcq", "question": stem, "options": ["one", "two", "three"], "gold": "A",
             "text_sha256": wave_g_pool.sha256_text(raw)}]  # fmt: skip
    source = write_jsonl(tmp_path / "source.jsonl", [{"id": "p/2", "texts": [raw, stem, stem + "\none\ntwo\nthree"]}])
    code, out = run(tmp_path, reference_dir, rows, "--source-texts", str(source))
    result = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and result["decisions"] == {"p/1": "keep", "p/2": "keep"}
    assert result["aggregate"]["excluded_without_text"] == 0
    assert result["aggregate"]["text_hash"] == {"verified": 1, "verified_with_source": 1}
    code, out = run(tmp_path, reference_dir, rows)
    assert json.loads(out.read_text(encoding="utf-8"))["reasons"]["p/2"] == "text_hash_unverifiable"


def five_word_windows(text: str) -> set[str]:
    windows = set()
    for form in (text, normalize_prompt_text(text)):
        words = form.split()
        windows |= {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}
    return windows


def test_output_holds_nothing_of_the_references(reference_dir, tmp_path, capsys):
    code, out = run(tmp_path, reference_dir)
    assert code == 0
    body = out.read_text(encoding="utf-8") + capsys.readouterr().out
    leaks = {SECRET, "part_one_hidden_name", "part_two", "part_three", "part_four", "nested_private_dir",
             "dummy_sealed_set", "README", '"71"', "only an answer", str(reference_dir)}  # fmt: skip
    for text in REFERENCE_TEXTS.values():
        leaks |= five_word_windows(text)
        leaks |= {hashlib.sha256(form.encode("utf-8")).hexdigest() for form in (text, normalize_prompt_text(text))}
    assert not [leak for leak in leaks if leak in body]
    assert set(json.loads(out.read_text(encoding="utf-8"))) == {"decisions", "reasons", "aggregate", "procedure"}


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("bad.jsonl", f'{{"problem": "{SECRET}"\n'),
        ("bad.json", f'[{{"problem": "{SECRET}"}}'),
        ("empty.jsonl", ""),
        ("empty.json", "[]"),
        ("textless.jsonl", json.dumps({"answer": SECRET}) + "\n"),
        ("header_only.csv", "Question,Answer\n"),
    ],
)
def test_unparseable_or_textless_reference_file_stops_loudly(tmp_path, capsys, name, body):
    folder = tmp_path / "refs"
    folder.mkdir()
    (folder / "good.jsonl").write_text(json.dumps({"problem": "a fine reference text here"}) + "\n", encoding="utf-8")
    (folder / name).write_text(body, encoding="utf-8")
    code, out = run(tmp_path, folder)
    printed = capsys.readouterr().out
    assert code == 2 and not out.exists()
    assert printed.startswith("stopped:") and SECRET not in printed and name not in printed


def test_no_readable_reference_file_stops(tmp_path):
    folder = tmp_path / "refs"
    folder.mkdir()
    (folder / "notes.txt").write_text("text", encoding="utf-8")
    code, out = run(tmp_path, folder)
    assert code == 2 and not out.exists()


def test_malformed_candidate_or_source_file_stops(reference_dir, tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "problem": "unterminated\n', encoding="utf-8")
    out = tmp_path / "out.json"
    assert sealed.main(["--candidates", str(bad), "--reference-dir", str(reference_dir), "--out", str(out)]) == 2
    duplicated = write_jsonl(tmp_path / "source.jsonl", [{"id": "a", "texts": ["x"]}, {"id": "a", "texts": ["y"]}])
    code, out = run(tmp_path, reference_dir, CANDIDATES, "--source-texts", str(duplicated))
    assert code == 2 and not out.exists()


def test_decision_vocabulary_is_what_the_pool_reads():
    """``wave_g_pool.build`` treats an id missing from the decisions as excluded and reads only ``keep``."""
    result = sealed.check(CANDIDATES[:1], iter(["nothing alike at all in this one"]), CONFIG)
    assert set(result["decisions"].values()) <= {"keep", "exclude"}
    with pytest.raises(ValueError):
        sealed.check(CANDIDATES[:1], iter([]), CONFIG)


def test_messages_source_texts_catches_short_wrapped_math_and_stops_on_hash_only_map(tmp_path, capsys):
    raw_short = "Compute $\\dbinom{17}{5}$."
    wrapped_short = raw_short + "\n\nPut your final answer in \\boxed{}."
    rows = [
        {"id": "g0/math/1", "messages": [{"role": "user", "content": wrapped_short}, {"role": "assistant", "content": "6188"}]},
        {"id": "g0/replay/1", "messages": [{"role": "user", "content": CLEAN}, {"role": "assistant", "content": "ok"}]},
    ]
    refs = tmp_path / "synthetic_refs"
    refs.mkdir()
    (refs / "ref.jsonl").write_text(json.dumps({"problem": raw_short}) + "\n", encoding="utf-8")

    # Without --source-texts, the boxed suffix hides the short problem from exact/normalized/13-gram matching.
    code, out = run(tmp_path, refs, rows)
    without_src = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and without_src["decisions"]["g0/math/1"] == "keep"
    assert without_src["aggregate"]["candidate_texts_indexed"] == 2

    # With texts-schema --source-texts supplying the unwrapped raw problem, exact overlap is caught.
    source = write_jsonl(
        tmp_path / "g0_source_texts.jsonl",
        [
            {"id": "g0/math/1", "text_sha256": wave_g_pool.sha256_text(wrapped_short), "texts": [wrapped_short, raw_short]},
            {"id": "g0/replay/1", "text_sha256": wave_g_pool.sha256_text(CLEAN), "texts": [CLEAN]},
        ],
    )
    code, out = run(tmp_path, refs, rows, "--source-texts", str(source))
    with_src = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert with_src["decisions"] == {"g0/math/1": "exclude", "g0/replay/1": "keep"}
    assert with_src["reasons"]["g0/math/1"] == "overlap:exact"
    assert with_src["aggregate"]["candidate_texts_indexed"] == 3
    assert with_src["aggregate"]["text_hash"] == {"absent_with_source": 2}

    # Missing a candidate id from --source-texts fails closed as source_texts_mismatch.
    partial = write_jsonl(tmp_path / "partial.jsonl", [{"id": "g0/math/1", "texts": [wrapped_short, raw_short]}])
    code, out = run(tmp_path, refs, rows, "--source-texts", str(partial))
    partial_res = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and partial_res["reasons"]["g0/replay/1"] == "source_texts_mismatch"
    assert partial_res["aggregate"]["excluded_hash"] == 1 and partial_res["aggregate"]["kept"] == 0

    # A fingerprint-only map (no texts list) stops loudly with exit 2 and writes no decisions.
    hash_only = write_jsonl(
        tmp_path / "hash_only.jsonl",
        [{"id": "g0/math/1", "category": "math", "source": "s", "text_sha256": wave_g_pool.sha256_text(wrapped_short)}],
    )
    out_bad = tmp_path / "out_bad.json"
    cands = write_jsonl(tmp_path / "cands.jsonl", rows)
    capsys.readouterr()
    code = sealed.main(["--candidates", str(cands), "--source-texts", str(hash_only), "--reference-dir", str(refs), "--out", str(out_bad)])
    assert code == 2 and not out_bad.exists()
    assert "source-texts row 1 has no unique id or no texts list" in capsys.readouterr().out

    # A missing reference directory stops loudly without echoing the path.
    missing_dir = tmp_path / f"missing_{SECRET}_folder"
    out_missing = tmp_path / "out_missing.json"
    code = sealed.main(["--candidates", str(cands), "--source-texts", str(source), "--reference-dir", str(missing_dir), "--out", str(out_missing)])
    printed = capsys.readouterr().out
    assert code == 2 and not out_missing.exists()
    assert "reference directory does not exist" in printed and SECRET not in printed


def _extract_protocol_g0_v5_powershell() -> str:
    import re

    doc = (Path(__file__).resolve().parents[2] / "docs" / "WAVE_G_G0_75STEP_PROTOCOL.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```powershell\r?\n(.*?)\r?\n```", doc, flags=re.S)
    matches = [b for b in blocks if "sealed_g0_v5_dev_math.json" in b]
    assert len(matches) == 1, f"expected 1 G0 v5 PowerShell block, found {len(matches)}"
    return matches[0]


def test_powershell_g0_protocol_never_prints_pass_on_synthetic_failing_fixture(tmp_path):
    """Test the actual G0 v5 PowerShell protocol block from docs/WAVE_G_G0_75STEP_PROTOCOL.md against synthetic
    failing and passing fixtures (both -File and interactive stdin paste modes) with zero access to reference/."""
    import shutil
    import subprocess

    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    if ps_exe is None:
        pytest.skip("PowerShell not available on host")

    ps_block = _extract_protocol_g0_v5_powershell()
    # Structural paste-safety invariant: entire block wrapped in single & { ... } and PASS strictly inside else.
    stripped_lines = [ln for ln in ps_block.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert stripped_lines[0].strip() == "& {" and stripped_lines[-1].strip() == "}"
    assert "else {" in ps_block

    raw_math = 'How many distinct arrangements of the letters in the word "monkey" are there?'
    wrapped_math = raw_math + "\n\nPut your final answer in \\boxed{}."
    cands = [
        {"id": "sft20a/train_math_v4/1/g0", "category": "math", "source": "s",
         "messages": [{"role": "user", "content": wrapped_math}, {"role": "assistant", "content": "720"}]},
        {"id": "general_qa/1", "category": "general_qa", "source": "s",
         "messages": [{"role": "user", "content": CLEAN}, {"role": "assistant", "content": "ok"}]},
    ]
    id_map = [
        {"id": c["id"], "category": c["category"], "source": c["source"],
         "text_sha256": wave_g_pool.sha256_text(c["messages"][0]["content"])}
        for c in cands
    ]
    src_rows = [
        {"id": cands[0]["id"], "category": "math", "source": "s", "text_sha256": id_map[0]["text_sha256"], "texts": [wrapped_math, raw_math]},
        {"id": cands[1]["id"], "category": "general_qa", "source": "s", "text_sha256": id_map[1]["text_sha256"], "texts": [CLEAN]},
    ]
    ds_rows = [
        {"id": c["id"], "category": c["category"], "source": c["source"],
         "messages": json.dumps(c["messages"]), "tools": None}
        for c in cands
    ]
    p_rows = write_jsonl(tmp_path / "g0_training_rows_v5.jsonl", cands)
    p_map = write_jsonl(tmp_path / "g0_id_text_map_v5.jsonl", id_map)
    p_src = write_jsonl(tmp_path / "g0_source_texts_v5.jsonl", src_rows)
    ds_dir = tmp_path / "g0_dataset_v5"
    ds_dir.mkdir()
    p_ds_rows = write_jsonl(ds_dir / "rows.jsonl", ds_rows)
    fake_ds_sha = "a" * 64
    p_ds_man = ds_dir / "manifest.json"
    p_ds_man.write_text(json.dumps({"dataset_sha256": fake_ds_sha}), encoding="utf-8")

    def make_refs(root: Path, dev_problem: str) -> dict[str, Path]:
        files = {
            "math500": root / "math500" / "test.jsonl",
            "aime_2024": root / "aime_2024" / "data" / "train-00000-of-00001.jsonl",
            "aime_2025": root / "aime_2025" / "data" / "train-00000-of-00001.jsonl",
            "aime_2026": root / "aime_2026" / "data" / "train-00000-of-00001.jsonl",
            "dev_math": root / "splits" / "dev_math.jsonl",
        }
        for name, path in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            txt = dev_problem if name == "dev_math" else f"Unrelated synthetic question for {name} about glass marbles."
            path.write_text(json.dumps({"problem": txt}) + "\n", encoding="utf-8")
        return files

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def build_adapted_ps(ref_root: Path, files: dict[str, Path], out_dir: Path) -> str:
        # Adapt ONLY fixture paths, hashes, and tiny synthetic counts; keep all check & PASS/FAIL logic verbatim!
        adapted = ps_block
        replacements = [
            ("artifacts/wave_g_curated/g0_training_rows_v5.jsonl", str(p_rows).replace("\\", "/")),
            ("artifacts/wave_g_curated/g0_id_text_map_v5.jsonl", str(p_map).replace("\\", "/")),
            ("artifacts/wave_g_curated/g0_source_texts_v5.jsonl", str(p_src).replace("\\", "/")),
            ("artifacts/wave_g_curated/g0_dataset_v5/rows.jsonl", str(p_ds_rows).replace("\\", "/")),
            ("artifacts/wave_g_curated/g0_dataset_v5/manifest.json", str(p_ds_man).replace("\\", "/")),
            ("reference/datasets", str(ref_root).replace("\\", "/")),
            ("logs/wave_g_curated/", str(out_dir).replace("\\", "/") + "/"),
            ("9736b24615c6326d8d8d7c9a9ed4708f847548a1cff35bbad193689039b5b57e", fake_ds_sha),
            ("121016b42850709b09cb6b5820672dbb87d36c5f0bc7eb7e889d5701f2281391", sha(p_rows)),
            ("154275039c421f1613c093153e87f2f8e23c29454e8bde1af3af054f6c73bcec", sha(p_map)),
            ("ed04f27c13371bdd49b4831349e80311049a50ad4b307cc846ded80d02020164", sha(p_src)),
            ("70505100a27934ad93988f85c6f2837505546bf5d0992cab7b341dcfb7be2391", sha(p_ds_rows)),
            ("35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132", sha(files["math500"])),
            ("26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf", sha(files["aime_2024"])),
            ("9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d", sha(files["aime_2025"])),
            ("ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e", sha(files["aime_2026"])),
            ("342d8b310e9fd33ab137732aa4b515795e7f7f950eda2a5ec6dfeff843cf6238", sha(files["dev_math"])),
            ("train-00000-of-00001.parquet", "train-00000-of-00001.jsonl"),
            ("$EXPECTED_CANDS  = 1200", "$EXPECTED_CANDS  = 2"),
            ("$EXPECTED_TEXTS  = 1746", "$EXPECTED_TEXTS  = 3"),
            ("ExpectedRefs = 500", "ExpectedRefs = 1"),
            ("ExpectedRefs = 30", "ExpectedRefs = 1"),
            ("ExpectedRefs = 150", "ExpectedRefs = 1"),
        ]
        for old, new in replacements:
            assert old in adapted, f"missing expected literal {old!r} in protocol block"
            adapted = adapted.replace(old, new)
        return adapted

    repo_root = Path(__file__).resolve().parents[2]

    # Case 1: Synthetic FAILING fixture (dev_math has near_duplicate overlap: "donkey" vs "monkey").
    fail_refs = tmp_path / "refs_fail"
    fail_files = make_refs(fail_refs, 'How many distinct arrangements of the letters in the word "donkey" are there?')
    fail_out = tmp_path / "out_fail"
    fail_out.mkdir()
    fail_script = tmp_path / "run_fail.ps1"
    fail_code = build_adapted_ps(fail_refs, fail_files, fail_out)
    fail_script.write_text(fail_code, encoding="utf-8")

    # 1a. Run via -File: must exit non-zero, print FAIL naming dev_math, and NEVER print PASS:
    proc_file = subprocess.run([ps_exe, "-NoProfile", "-File", str(fail_script)], cwd=str(repo_root), capture_output=True, text=True)
    combined_file = proc_file.stdout + "\n" + proc_file.stderr
    assert proc_file.returncode != 0
    assert "FAIL: G0 v5 contamination clearance FAILED on: dev_math (4/5 passed)" in combined_file
    assert "PASS: All" not in combined_file and "checks cleared" not in combined_file

    # 1b. Simulate interactive multi-line paste via stdin into PowerShell: must exit non-zero and NEVER print PASS:
    proc_paste = subprocess.run([ps_exe, "-NoProfile", "-Command", "-"], input=fail_code + "\n\n", cwd=str(repo_root), capture_output=True, text=True)
    combined_paste = proc_paste.stdout + "\n" + proc_paste.stderr
    assert proc_paste.returncode != 0
    assert "FAIL: G0 v5 contamination clearance FAILED on: dev_math (4/5 passed)" in combined_paste
    assert "PASS: All" not in combined_paste and "checks cleared" not in combined_paste

    # Case 2: Synthetic PASSING fixture (all 5 corpora 0 overlaps): must exit 0 and print PASS:
    pass_refs = tmp_path / "refs_pass"
    pass_files = make_refs(pass_refs, "Unrelated synthetic question about botanical ferns and moss.")
    pass_out = tmp_path / "out_pass"
    pass_out.mkdir()
    pass_script = tmp_path / "run_pass.ps1"
    pass_script.write_text(build_adapted_ps(pass_refs, pass_files, pass_out), encoding="utf-8")
    proc_pass = subprocess.run([ps_exe, "-NoProfile", "-File", str(pass_script)], cwd=str(repo_root), capture_output=True, text=True)
    assert proc_pass.returncode == 0, proc_pass.stdout + "\n" + proc_pass.stderr
    assert "PASS: All 5 G0 v5 owner-only scoped checks cleared" in proc_pass.stdout
    assert "FAIL:" not in proc_pass.stdout

    # Case 3: Verify the Section 4A owner-only adjudication PowerShell snippet works on the synthetic near-duplicate:
    import re
    doc = (repo_root / "docs" / "WAVE_G_G0_75STEP_PROTOCOL.md").read_text(encoding="utf-8")
    adj_blocks = [b for b in re.findall(r"```powershell\r?\n(.*?)\r?\n```", doc, flags=re.S) if "TOTAL_MATCHES=" in b]
    assert len(adj_blocks) == 1
    adj_code = adj_blocks[0]
    for old, new in [
        ("artifacts/wave_g_curated/g0_source_texts_v4.jsonl", str(p_src).replace("\\", "/")),
        ("reference/datasets/splits/dev_math.jsonl", str(fail_files["dev_math"]).replace("\\", "/")),
        ("8e558ae6a6e81d4d7ed74e0e8d57b8b0f9b9a70e65b95a779d8b66efc61088f2", sha(p_src)),
        ("342d8b310e9fd33ab137732aa4b515795e7f7f950eda2a5ec6dfeff843cf6238", sha(fail_files["dev_math"])),
        ("sft20a/train_math_v4/38597/g1", cands[0]["id"]),
    ]:
        assert old in adj_code, f"missing expected literal {old!r} in adjudication block"
        adj_code = adj_code.replace(old, new)
    adj_script = tmp_path / "run_adj.ps1"
    adj_script.write_text(adj_code, encoding="utf-8")
    proc_adj = subprocess.run([ps_exe, "-NoProfile", "-File", str(adj_script)], cwd=str(repo_root), capture_output=True, text=True)
    assert proc_adj.returncode == 0, proc_adj.stdout + "\n" + proc_adj.stderr
    assert "level=near_duplicate" in proc_adj.stdout and "TOTAL_MATCHES=1" in proc_adj.stdout


