"""Wave G pool: the registered partition rule, gold eligibility, candidate filters, fail-closed decontamination,
the end-to-end build on synthetic sources, and (when built) the shipped pilot and validation files."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_f_pool  # noqa: E402
import wave_g_pool as pool  # noqa: E402
import wave_g_verify as verify  # noqa: E402

pytest.importorskip("sympy")
CONFIG = pool.load_config()
WEB = CONFIG["sources"]["webinstruct_verified"]
WORDS = [f"w{chr(97 + i % 26)}{chr(97 + (i // 26) % 26)}{i}" for i in range(600)]


def tokenizer_or_skip():
    try:
        from evaluation.gemma4_tokenizer import load_gemma4_tokenizer

        return load_gemma4_tokenizer()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"the Gemma 4 tokenizer is not available here: {error}")


# ---------------------------------------------------------------------------
# Partition rule and allocation
# ---------------------------------------------------------------------------


def test_partition_is_a_registered_function_of_the_normalized_text():
    rule = CONFIG["partition"]
    text = "A 16.0 L gas cylinder is filled with 9.20 moles of gas."
    digest = hashlib.sha256(f"{rule['salt']}:{pool.normalize_prompt_text(text)}".encode()).hexdigest()
    assert pool.partition_bucket(text, rule["salt"], rule["buckets"]) == int(digest, 16) % 100
    assert pool.partition_of(text, rule) == pool.partition_of("  a 16.0 l GAS cylinder is filled with 9.20 moles of gas ", rule)


def test_partitions_tile_the_buckets_and_split_texts_in_proportion():
    rule = CONFIG["partition"]
    counts = Counter(pool.partition_of(f"question number {i} about {WORDS[i % 600]}", rule) for i in range(6000))
    assert set(counts) == {"pilot_180", "validation_160", "future_scaled"}
    assert abs(counts["pilot_180"] / 6000 - 0.34) < 0.03 and abs(counts["validation_160"] / 6000 - 0.33) < 0.03
    broken = {**rule, "ranges": {"pilot_180": [0, 34], "validation_160": [30, 67], "future_scaled": [67, 100]}}
    with pytest.raises(ValueError):
        pool.partition_of("x", broken)


def test_the_registered_allocation_sums_to_the_spec():
    for partition, total, stem in (("pilot_180", 180, (30, 24, 24, 12)), ("validation_160", 160, (27, 21, 21, 11))):
        cells = CONFIG["partitions"][partition]
        assert sum(cells["stem"].values()) == sum(cells["math"].values()) == total // 2
        assert tuple(cells["stem"][d] for d in ("chemistry", "engineering", "physics", "economics")) == stem
    assert CONFIG["partitions"]["pilot_180"]["math"]["hendrycks_math_l5_train"] == 20
    assert CONFIG["partitions"]["pilot_180"]["math"]["b1_600_all_wrong"] == 10
    assert sum(v for k, v in CONFIG["partitions"]["pilot_180"]["math"].items() if k.startswith("big_math/")) == 60
    assert CONFIG["max_tokens"] == {"stem": 4096, "math": 6144}


# ---------------------------------------------------------------------------
# Golds and candidates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "ok"),
    [("\\frac{1}{75}", True), ("2\\sqrt{3}", True), ("-$1000", True), ("x^2+1", True), ("v0^2/g", False),
     ("-1 \\leq a \\leq 1", False), ("(1, 2)", False), ("kq^2/4r^2", False), ("", False), ("1" * 61, False)],
)  # fmt: skip
def test_math_golds_must_be_values_the_locked_grader_reads(answer, ok):
    assert pool.math_gold_checkable(answer, 60) is ok


def test_stem_golds_map_to_checkable_types():
    assert pool.stem_gold("13.3 atm", "Float", CONFIG) == {"answer_type": "numeric", "gold": "13.3 atm", "tolerance": 0.01, "gold_unit": "atm"}
    assert pool.stem_gold("1,929", "Integer", CONFIG) == {"answer_type": "integer", "gold": "1929"}
    assert pool.stem_gold("6601 years", "Integer", CONFIG)["answer_type"] == "numeric"
    assert pool.stem_gold("4%", "Percentage", CONFIG) is None  # one significant figure: tolerance over 5%
    assert pool.stem_gold("3/2 mv^2", "Expression", CONFIG) is None  # a letter "unit" is not a number; ambiguous
    assert pool.stem_gold("F = kQ/d", "Expression", CONFIG) == {"answer_type": "symbolic", "gold": "kQ/d"}
    assert pool.stem_gold("785.39d^2v^2", "Expression", CONFIG) is None
    assert pool.stem_gold("$2 billion", "Integer", CONFIG) is None
    assert pool.stem_gold("81.187 degrees north of west", "Float", CONFIG) is None


@pytest.mark.parametrize(
    "problem",
    ["Which is it? $\\textbf{(A)}\\ 12 \\qquad \\textbf{(B)}\\ 13$", "Pick one: (A) 1 (B) 2 (C) 3",
     "Which value?\nA. 12\nB. 13\nC. 14"],
)  # fmt: skip
def test_choice_remnants_in_open_math_problems_are_detected(problem):
    assert pool.CHOICE_REMNANT.search(problem)
    assert not pool.CHOICE_REMNANT.search("Let A) be a set and compute (A + B) for A = 2.")


def test_mcq_parsing_needs_lettered_trailing_options_and_a_key():
    question = "Which is largest?\n\nA. 1\n\nB. 2\n\nC. 3\n\nD. 4"
    assert pool.parse_mcq(question, "d") == {"question": "Which is largest?", "options": ["1", "2", "3", "4"], "answer": "D"}
    assert pool.parse_mcq(question, "E") is None
    assert pool.parse_mcq("Which?\nA. 1\nC. 2\nD. 3", "A") is None
    assert pool.parse_mcq("Which?\nA. 1\nB. 1\nC. 3", "A") is None
    assert pool.parse_mcq(question + "\nExplain your choice.", "A") is None


def web_row(question, answer="13.3 atm", category="Chemistry", answer_type="Float", difficulty="University"):
    return {"id": "1", "question": question, "answer": answer, "answer_type": answer_type, "category": category, "difficulty": difficulty}


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        (web_row("Using the table below, compute the molar mass of the gas sample."), "references_figure_or_table"),
        (web_row("Explain why the pressure of the gas rises when it is heated."), "asks_for_judgment_or_proof"),
        (web_row("A gas is heated. (a) Find the pressure. (b) Find the volume."), "multi_part"),
        (web_row("HURRY brainliest: what is the pressure of 9.20 mol in 16.0 L?"), "forum_noise_or_disputed_answer"),
        (web_row("What current is produced at #sf(0^@C)# and 1 atm by the fuel cell?"), "unrendered_markup_or_link"),
        (web_row("What is the pressure of 9.20 mol of gas in 16.0 L at 280 K?", category="History"), "category"),
        (web_row("What is the pressure of 9.20 mol of gas in 16.0 L at 280 K?", difficulty="Primary School"), "difficulty"),
        (web_row("What is the pressure of 9.20 mol of gas in 16.0 L at 280 K?", answer="about 13"), "gold_not_checkable"),
    ],
)
def test_webinstruct_rows_are_refused_with_a_reason(row, reason):
    assert pool.webinstruct_candidate(row, WEB, CONFIG) == (None, reason)


def test_engineering_lexicon_and_domains():
    row = web_row("A steel shaft transmits 25 horsepower at 1750 rpm. Find its minimum diameter in mm.", "22.4 mm", "Physics")
    candidate, reason = pool.webinstruct_candidate(row, WEB, CONFIG)
    assert reason == "ok" and candidate["domain"] == "engineering" and candidate["domain_rule"].startswith("engineering_lexicon:")
    business = web_row("A truck costs $11,011 with a salvage value of $4,142 after five years. Find its AEC.", "3810.79", "Business")
    assert pool.webinstruct_candidate(business, WEB, CONFIG)[0]["domain"] == "engineering"
    assert pool.webinstruct_candidate({**business, "question": "A firm earns $5,000 a year. Find its profit."}, WEB, CONFIG)[1] == "category"
    plain = pool.webinstruct_candidate(web_row("What is the pressure of 9.20 mol of gas in 16.0 L at 280 K?"), WEB, CONFIG)[0]
    assert plain["domain"] == "chemistry" and plain["domain_rule"] == "webinstruct_category"


def test_study_com_math_tags_become_dollar_delimiters():
    assert pool.clean_question("Find {eq}x^2 \n\n{/eq} now") == "Find $x^2$ now"


# ---------------------------------------------------------------------------
# Decontamination
# ---------------------------------------------------------------------------


def words(seed: int, count: int = 30) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(count))


def cand(identifier: str, problem: str, **extra) -> dict:
    return {"id": identifier, "row_id": identifier, "raw_text": problem, "problem": problem, "answer_type": "math", **extra}


def test_every_check_removes_fail_closed_and_counts_every_match():
    base = [words(seed) for seed in range(8)]
    skeleton_text = "If 12 + 15 = x and x * 3 = y, then what is y - 9 equal to?"
    candidates = [
        cand("exact", base[0]), cand("normalized", base[1]), cand("gram", base[2]), cand("near", base[3]),
        cand("shape", skeleton_text), cand("reused", base[4], deepscaler_index=7), cand("clean", base[5]),
        cand("dupe", base[5] + " extra"),
    ]  # fmt: skip
    near_copy = " ".join(base[3].split()[:24]) + " " + words(99, 6)
    groups = {
        "public_benchmark": {"bench": [base[0], base[1].upper() + " ."]},
        "dev": {"suite": [words(50, 5) + " " + " ".join(base[2].split()[:13]) + " " + words(51, 5), near_copy]},
        "train": {"mix": ["Suppose 12 + 15 = p; p * 3 = q. Find q - 9.", base[0]]},
    }  # fmt: skip
    removed, report = pool.decontaminate(candidates, groups, {7}, CONFIG)
    by_id = {c["id"]: r for c, r in zip(candidates, removed)}
    assert by_id["reused"] == {"check": "source_row_reused"}
    assert by_id["exact"] == {"check": "public_benchmark:bench", "level": "exact"}
    assert by_id["normalized"] == {"check": "public_benchmark:bench", "level": "normalized"}
    assert by_id["gram"]["level"] == "fuzzy_13gram" and by_id["near"]["level"] in ("near_duplicate", "fuzzy_13gram")
    assert by_id["shape"] == {"check": "train:mix", "level": "structural"}
    assert by_id["clean"] is None and by_id["dupe"]["check"] == "internal"
    assert report["references"]["train:mix"]["matched_by_level"]["exact"] == 1  # counted though removed earlier
    assert report["references"]["train:mix"]["removed_first"] == 1


def test_short_or_number_poor_skeletons_never_match():
    assert pool.structural_matches([["add 2 and 3"]], ["sum 2 and 3"], min_tokens=8, min_numbers=4) == [False]
    text = "If 12 + 15 = x and x * 3 = y, then y - 9 is what?"
    other = "Suppose 12 + 15 = p; p * 3 = q. Find q - 9."
    assert pool.structural_matches([[text]], [other], min_tokens=8, min_numbers=4) == [True]
    assert pool.structural_matches([[text]], [other.replace("12", "13")], min_tokens=8, min_numbers=4) == [False]


# ---------------------------------------------------------------------------
# End-to-end build on synthetic sources
# ---------------------------------------------------------------------------


def synthetic_rows(cell: str, source: str, stratum: str, count: int, seed: int) -> list[dict]:
    rows = []
    for i in range(count):
        text = f"{cell} {words(seed * 1000 + i)} find the value"
        row = {"row_id": f"{seed}-{i}", "raw_text": text, "stratum": stratum, "cell": cell, "source": source,
               "domain": cell if stratum == "stem" else "math", "upstream": {}}  # fmt: skip
        if stratum == "stem" and i % 4 == 0:
            row.update(answer_type="mcq", question=text, options=["one", "two", "three"], gold="B")
        elif stratum == "stem":
            row.update(answer_type="numeric", problem=text, gold="12.5 m", tolerance=0.01, gold_unit="m")
        else:
            row.update(answer_type="math", problem=text, gold=str(i + 2))
        if source == "big_math":
            row["upstream"] = {"problem_sha256": pool.sha256_text(text), "source": "olympiads", "llama8b_solve_rate": 0.5}
        rows.append(row)
    return rows


@pytest.fixture
def small_build(tmp_path):
    config = copy.deepcopy(CONFIG)
    config["partitions"] = {
        "pilot_180": {"stem": {"chemistry": 3}, "math": {"big_math/olympiads": 2, "b1_600_all_wrong": 2}},
        "validation_160": {"stem": {"chemistry": 2}, "math": {"big_math/olympiads": 2, "b1_600_all_wrong": 1}},
    }
    stem = synthetic_rows("chemistry", "webinstruct_verified", "stem", 60, 1)
    big = synthetic_rows("big_math/olympiads", "big_math", "math", 60, 2)
    b1 = synthetic_rows("b1_600_all_wrong", "b1_600_all_wrong", "math", 4, 3)
    contaminated = stem[0]
    loaders = {
        "webinstruct_verified": lambda *a: (stem, Counter({"category": 5})),
        "big_math": lambda *a: (big, Counter(), {"rows": 60}),
        "hendrycks_math_l5_train": lambda *a: ([], Counter()),
        "b1_600_all_wrong": lambda *a: (b1, Counter()),
    }
    references = ({"public_benchmark": {"bench": [contaminated["raw_text"]]}, "dev": {}, "train": {}}, set(), {})
    out, report = tmp_path / "wave_g", tmp_path / "logs" / "decontam_report.json"
    tokenizer = tokenizer_or_skip()

    def run(decisions=None):
        return pool.build(tmp_path, config=config, loaders=loaders, references=references, tokenizer=tokenizer,
                          sealed_decisions=decisions, out_dir=out, report_file=report)  # fmt: skip

    return run, out, report, config, contaminated


def test_build_writes_disjoint_registered_partitions(small_build):
    run, out, report_file, config, contaminated = small_build
    manifest = run()
    pilot = wave_f_pool.read_jsonl(out / "pilot_180.jsonl")
    validation = wave_f_pool.read_jsonl(out / "validation_160.jsonl")
    assert len(pilot) == 7 and len(validation) == 5
    assert not {i["id"] for i in pilot} & {i["id"] for i in validation}
    for partition, items in (("pilot_180", pilot), ("validation_160", validation)):
        texts = {row["id"]: row for row in items}
        assert all(item["partition"] == partition for item in items)
        assert manifest[partition]["pool"]["sha256"] == wave_f_pool.file_sha256(out / f"{partition}.jsonl")
        assert len(texts) == len(items)
    assert f"wave_g/webinstruct_verified/{contaminated['row_id']}" not in {i["id"] for i in pilot + validation}
    ledger = {row["id"]: row for row in wave_f_pool.read_jsonl(out / "candidates_ledger.jsonl")}
    if f"wave_g/webinstruct_verified/{contaminated['row_id']}" in ledger:
        assert ledger[f"wave_g/webinstruct_verified/{contaminated['row_id']}"]["status"] == "excluded"
    registration = json.loads((out / "validation_160_registration.json").read_text(encoding="utf-8"))
    assert registration["ids"] == [i["id"] for i in validation]
    assert manifest["validation_registration"]["sha256"] == wave_f_pool.file_sha256(out / "validation_160_registration.json")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["sealed"].startswith("unresolved")


def test_b1_shortfall_is_substituted_from_big_math_and_recorded(small_build):
    run, out, *_ = small_build
    run()
    items = wave_f_pool.read_jsonl(out / "pilot_180.jsonl") + wave_f_pool.read_jsonl(out / "validation_160.jsonl")
    b1 = [i for i in items if i["cell"] == "b1_600_all_wrong"]
    substitutes = [i for i in items if i.get("substituted_for") == "b1_600_all_wrong"]
    assert len(b1) + len(substitutes) == 3 and all(i["source"] == "big_math" for i in substitutes)


def test_requests_follow_the_wave_f_layout_with_per_row_caps(small_build):
    run, out, _, config, _ = small_build
    run()
    wave_f_keys = {"id", "max_tokens", "prompt", "prompt_tokens", "seed", "thinking"}
    items = {i["id"]: i for i in wave_f_pool.read_jsonl(out / "pilot_180.jsonl")}
    requests = wave_f_pool.read_jsonl(out / "pilot_requests.jsonl")
    for index, row in enumerate(requests):
        item = items[row["id"]]
        assert set(row) == wave_f_keys and row["thinking"] is True
        assert row["seed"] == config["request_seed_base"]["pilot_180"] + index
        assert row["max_tokens"] == {"stem": 4096, "math": 6144}[item["stratum"]]
        tail = "The answer is (X)" if item["answer_type"] == "mcq" else "Put your final answer in \\boxed{}."
        assert tail.split("(X)")[0] in row["prompt"] and row["prompt"].endswith("<|turn>model\n")


def test_sealed_decisions_exclude_every_unlisted_or_excluded_id(small_build):
    run, out, *_ = small_build
    run()
    first = [i["id"] for i in wave_f_pool.read_jsonl(out / "pilot_180.jsonl")]
    sealed = wave_f_pool.read_jsonl(out / "sealed_candidates.jsonl")
    decisions = {row["id"]: "keep" for row in sealed}
    decisions[first[0]] = "exclude"
    run(decisions)
    second = [i["id"] for i in wave_f_pool.read_jsonl(out / "pilot_180.jsonl")]
    assert first[0] not in second and len(second) == len(first)
    with pytest.raises(ValueError):
        run({first[1]: "keep"})  # every other id unlisted, so excluded: the cells fall short


# ---------------------------------------------------------------------------
# The shipped files (when built)
# ---------------------------------------------------------------------------

BUILT = REPO_ROOT / "artifacts" / "wave_g" / "manifest.json"


@pytest.mark.skipif(not BUILT.is_file(), reason="artifacts/wave_g has not been built here")
def test_built_pool_matches_its_manifest_partition_and_allocation():
    manifest = json.loads(BUILT.read_text(encoding="utf-8"))
    seen: set[str] = set()
    for partition, total in (("pilot_180", 180), ("validation_160", 160)):
        path = REPO_ROOT / manifest[partition]["pool"]["path"]
        assert wave_f_pool.file_sha256(path) == manifest[partition]["pool"]["sha256"]
        requests = REPO_ROOT / manifest[partition]["requests"]["path"]
        assert wave_f_pool.file_sha256(requests) == manifest[partition]["requests"]["sha256"]
        items = wave_f_pool.read_jsonl(path)
        assert len(items) == total and not seen & {i["id"] for i in items}
        seen |= {i["id"] for i in items}
        stems = Counter(i["domain"] for i in items if i["stratum"] == "stem")
        assert stems == Counter(CONFIG["partitions"][partition]["stem"])
        assert sum(i["stratum"] == "math" for i in items) == total // 2
        for item in items:
            assert item["partition"] == partition
            assert item["provenance"]["revision"] and item["provenance"]["licence"] and item["text_sha256"]


@pytest.mark.skipif(not BUILT.is_file(), reason="artifacts/wave_g has not been built here")
def test_every_built_gold_is_accepted_by_the_verifier():
    for name in ("pilot_180.jsonl", "validation_160.jsonl"):
        for item in wave_f_pool.read_jsonl(REPO_ROOT / "artifacts" / "wave_g" / name):
            answer = f"The answer is ({item['gold']})" if item["answer_type"] == "mcq" else f"\\boxed{{{item['gold']}}}"
            result = verify.verify_answer(item, f"<|channel>thought\nwork<channel|>{answer}")
            assert result["correct"], (item["id"], result)


@pytest.mark.skipif(not BUILT.is_file(), reason="artifacts/wave_g has not been built here")
def test_built_math_requests_render_like_the_frozen_dev_math_prompts():
    tokenizer = tokenizer_or_skip()
    from evaluation.generation import GenerationRequest, render_prompt
    from evaluation.prompting import math_messages

    items = {i["id"]: i for i in wave_f_pool.read_jsonl(REPO_ROOT / "artifacts" / "wave_g" / "pilot_180.jsonl")}
    for row in wave_f_pool.read_jsonl(REPO_ROOT / "artifacts" / "wave_g" / "pilot_requests.jsonl")[:20]:
        item = items[row["id"]]
        if item["answer_type"] == "mcq":
            continue
        expected = render_prompt(tokenizer, GenerationRequest(id=row["id"], messages=math_messages(item["problem"]), thinking=True))
        assert row["prompt"] == expected
