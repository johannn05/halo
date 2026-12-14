"""Wave F pilot: Type-I classification, stratified yield, the mining job's cap arithmetic and the pool's
decontamination."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_f_mining as mining  # noqa: E402
import wave_f_pool as pool  # noqa: E402
from data.dedup import deduplicate_against_sealed  # noqa: E402

NEAR = {"shingle_words": 5, "min_jaccard": 0.5, "min_containment": 0.7, "min_shingles_for_containment": 4}
MATH = {"id": "wave_f/m/1", "stratum": "math", "source": "m", "answer": "5"}
MC = {"id": "wave_f/k/1", "stratum": "knowledge", "source": "k", "options": ["w", "x", "y", "z"], "answer": "C"}


def completion(answer: str, *, tokens: int = 100, truncated: bool = False, thought: str = "work it out") -> dict:
    return {"text": f"<|channel>thought\n{thought}<channel|>{answer}", "num_tokens": tokens, "truncated": truncated}


BOXED_RIGHT = completion("So the answer is \\boxed{5}.")
BOXED_WRONG = completion("So the answer is \\boxed{7}.")
UNBOXED_RIGHT = completion("The answer is 5.")
LETTER_RIGHT = completion("The answer is (C)")
LETTER_WRONG = completion("The answer is (A)")


# ---------------------------------------------------------------------------
# Grading and Type-I classification
# ---------------------------------------------------------------------------


def test_grade_math_strict_relaxed_and_missing():
    assert mining.grade(MATH, BOXED_RIGHT)["correct"] is True
    wrong = mining.grade(MATH, BOXED_WRONG)
    assert wrong["correct"] is False and wrong["correct_relaxed"] is False and wrong["valid_format"] is True
    unboxed = mining.grade(MATH, UNBOXED_RIGHT)
    assert unboxed["correct"] is False and unboxed["correct_relaxed"] is True
    truncated = mining.grade(MATH, completion("The answer is 5.", truncated=True))
    assert truncated["correct_relaxed"] is False
    for missing in (None, {"id": "x", "error": "boom"}):
        graded = mining.grade(MATH, missing)
        assert graded["missing"] is True and graded["correct"] is False and graded["correct_relaxed"] is False


def test_grade_multiple_choice_reads_the_letter_after_the_thought():
    assert mining.grade(MC, LETTER_RIGHT)["correct"] is True
    assert mining.grade(MC, LETTER_WRONG)["correct"] is False
    # a letter only inside the thought block, with no closer, is not an answer
    assert mining.grade(MC, {"text": "<|channel>thought\nThe answer is (C)", "num_tokens": 9})["correct"] is False


@pytest.mark.parametrize(
    ("reference", "candidate", "expected"),
    [((True, False), None, "type_i"), ((False, True), None, "type_ii"), ((True, True), None, "both_correct"),
     ((False, False), None, "both_wrong")],
)  # fmt: skip
def test_classify(reference, candidate, expected):
    assert mining.classify(*reference) == expected


@pytest.mark.parametrize(
    ("stock", "h3", "expected"),
    [
        (BOXED_RIGHT, BOXED_WRONG, "type_i"),
        (BOXED_RIGHT, UNBOXED_RIGHT, "both_correct"),  # H3 knew the answer and did not box it: not a gap
        (UNBOXED_RIGHT, BOXED_WRONG, "type_i_relaxed_only"),  # stock carries no boxed target
        (BOXED_WRONG, BOXED_RIGHT, "type_ii"),
        (BOXED_WRONG, UNBOXED_RIGHT, "type_ii_relaxed_only"),
        (BOXED_WRONG, BOXED_WRONG, "both_wrong"),
    ],
)
def test_math_type_i_needs_a_boxed_stock_answer_and_a_real_h3_miss(stock, h3, expected):
    assert mining.type_i_class(MATH, mining.grade(MATH, stock), mining.grade(MATH, h3)) == expected


def test_multiple_choice_type_i():
    assert mining.type_i_class(MC, mining.grade(MC, LETTER_RIGHT), mining.grade(MC, LETTER_WRONG)) == "type_i"
    assert mining.type_i_class(MC, mining.grade(MC, LETTER_WRONG), mining.grade(MC, LETTER_RIGHT)) == "type_ii"


def test_target_screen_reasons():
    graded = mining.grade(MATH, BOXED_RIGHT)
    assert mining.target_screen(MATH, graded, BOXED_RIGHT) == {"eligible": True, "reasons": []}
    long = completion("\\boxed{5}", tokens=mining.TARGET_MAX_TOKENS["math"] + 1)
    assert "over_token_cap" in mining.target_screen(MATH, mining.grade(MATH, long), long)["reasons"]
    loop = completion("\\boxed{5}", thought=" ".join(["a b c d e f g h"] * 6))
    assert "degenerate_loop" in mining.target_screen(MATH, mining.grade(MATH, loop), loop)["reasons"]
    wrong = mining.target_screen(MATH, mining.grade(MATH, BOXED_WRONG), BOXED_WRONG)
    assert wrong["eligible"] is False and "not_strictly_correct" in wrong["reasons"]
    twice = {**BOXED_RIGHT, "text": "<|channel>thought\na<channel|><|channel>thought\nb<channel|>\\boxed{5}"}
    assert "not_exactly_one_thought_block" in mining.target_screen(MATH, mining.grade(MATH, twice), twice)["reasons"]


# ---------------------------------------------------------------------------
# Stratified yield
# ---------------------------------------------------------------------------


def _items_and_completions():
    items, stock, h3 = [], {}, {}
    plan = [("math", "a", BOXED_RIGHT, BOXED_WRONG)] * 3 + [("math", "a", BOXED_RIGHT, BOXED_RIGHT)] * 7
    plan += [("knowledge", "b", LETTER_RIGHT, LETTER_WRONG)] * 1 + [("knowledge", "b", LETTER_RIGHT, LETTER_RIGHT)] * 8
    plan += [("knowledge", "b", LETTER_RIGHT, None)]  # unpaired: the candidate did not answer
    for index, (stratum, source, s, c) in enumerate(plan):
        item = {**(MATH if stratum == "math" else MC), "id": f"wave_f/{source}/{index}", "source": source}
        items.append(item)
        stock[item["id"]] = s
        if c is not None:
            h3[item["id"]] = c
    return items, stock, h3


def test_yield_by_stratum_counts_paired_rows_only():
    items, stock, h3 = _items_and_completions()
    rows = mining.score_rows(items, stock, h3)
    math_rows = [row for row in rows if row["stratum"] == "math"]
    knowledge = [row for row in rows if row["stratum"] == "knowledge"]
    math_summary, knowledge_summary = mining.summarize(math_rows), mining.summarize(knowledge)
    assert (math_summary["paired"], math_summary["type_i"], math_summary["type_i_yield"]) == (10, 3, 0.3)
    assert math_summary["eligible_type_i"] == 3 and math_summary["accuracy"] == {"reference": 1.0, "candidate": 0.7}
    assert (knowledge_summary["prompts"], knowledge_summary["paired"], knowledge_summary["type_i"]) == (10, 9, 1)
    assert knowledge_summary["type_i_yield"] == round(1 / 9, 4)
    low, high = knowledge_summary["type_i_yield_ci95"]
    assert 0 < low < 1 / 9 < high < 1
    overall = mining.summarize(rows)
    assert overall["type_i"] == math_summary["type_i"] + knowledge_summary["type_i"]


def test_score_command_writes_strata(tmp_path):
    items, stock, h3 = _items_and_completions()
    paths = {name: tmp_path / f"{name}.jsonl" for name in ("pool", "stock", "h3")}
    paths["pool"].write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    for name, table in (("stock", stock), ("h3", h3)):
        paths[name].write_text("".join(json.dumps({"id": k, **v}) + "\n" for k, v in table.items()), encoding="utf-8")
    out = tmp_path / "score.json"
    assert mining.main(["score", "--pool", str(paths["pool"]), "--reference", str(paths["stock"]),
                        "--candidate", str(paths["h3"]), "--out", str(out)]) == 0  # fmt: skip
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["by_stratum"]["math"]["type_i"] == 3 and result["by_stratum"]["knowledge"]["type_i"] == 1
    assert result["by_source"]["b"]["paired"] == 9 and len(result["type_i_ids"]) == 4


def test_requests_for_target():
    assert mining.requests_for_target(1000, 0.08) == 12500
    assert mining.requests_for_target(800, 0.3) == 2667
    with pytest.raises(ValueError):
        mining.requests_for_target(1000, 0.0)


# ---------------------------------------------------------------------------
# Cap arithmetic
# ---------------------------------------------------------------------------


def test_timeout_and_worst_case_stay_under_the_hard_cap():
    assert mining.timeout_minutes(140) == 36
    assert mining.worst_case_dollars(36) == pytest.approx(36 * 2.75 / 60)
    assert mining.require_hard_cap(36) == pytest.approx(1.65)
    for requests in (1, mining.MAX_REQUESTS):
        assert mining.worst_case_dollars(mining.timeout_minutes(requests)) <= mining.HF_CAP_DOLLARS
    with pytest.raises(ValueError):
        mining.timeout_minutes(mining.MAX_REQUESTS + 1)
    with pytest.raises(ValueError):
        mining.timeout_minutes(0)
    with pytest.raises(ValueError, match="over the"):
        mining.require_hard_cap(36, spent_dollars=0.40)
    with pytest.raises(ValueError, match="over the"):
        mining.require_hard_cap(44)  # 44 minutes is $2.02 at $2.75/h


def test_job_bundle_holds_the_cap_and_the_request_digest():
    pytest.importorskip("torch")
    bundle = mining.job_bundle("ab" * 32, 140)
    assert bundle.timeout_minutes == 36 and bundle.cap_dollars == mining.HF_CAP_DOLLARS
    assert bundle.flavor == "rtx-pro-6000" and bundle.remote == "wave_f/pilot/mining_seed0"
    assert f"--requests-sha256 {'ab' * 32}" in bundle.shell and "--budget-seconds 2040" in bundle.shell
    assert "/outputs/h3_qat_23/train" in bundle.shell
    assert mining.bundles.require_within_cap(bundle, 0.0) == pytest.approx(1.65)
    with pytest.raises(ValueError):
        mining.bundles.require_within_cap(bundle, 0.5)


def test_requests_strata_refuses_unknown_and_repeated_ids():
    items = {"a": {"stratum": "math"}, "b": {"stratum": "knowledge"}}
    assert mining.requests_strata([{"id": "a"}, {"id": "b"}], items) == {"math": 1, "knowledge": 1}
    with pytest.raises(ValueError, match="not items"):
        mining.requests_strata([{"id": "c"}], items)
    with pytest.raises(ValueError, match="repeats"):
        mining.requests_strata([{"id": "a"}, {"id": "a"}], items)


# ---------------------------------------------------------------------------
# Decontamination of the pool
# ---------------------------------------------------------------------------

LONG = "a train leaves the station at noon and travels west at sixty miles per hour toward the coast"


def _candidates():
    texts = {
        "exact": "What is the capital of France?",
        "normalized": "  WHAT is $x$ when 2x = 6 ?",
        "fuzzy": f"Consider this. {LONG}. How far has it gone by three?",
        "near": "Plants make food from sunlight water and carbon dioxide in their green leaves daily",
        "train_only": "Solve for y in the equation three y plus four equals nineteen exactly now",
        "clean": "Which gas do humans exhale most of besides nitrogen in ordinary breathing?",
        "dup": "Which gas do humans exhale most of besides nitrogen in ordinary breathing?",
    }
    return [{"id": f"wave_f/s/{key}", "source": "s", "problem": text} for key, text in texts.items()]


GROUPS = {
    "sealed": {"S": ["What is the capital of France?", "what is x when 2x = 6", f"Old text: {LONG} and more."]},
    "public_test": {"P": ["Plants make food from sunlight water and carbon dioxide in their leaves daily"]},
    "dev": {"D": []},
    "train": {"T": ["Solve for y in the equation three y plus four equals nineteen exactly now",
                    "What is the capital of France?"]},
}  # fmt: skip


def test_decontaminate_removes_each_kind_and_attributes_the_first_group():
    candidates = _candidates()
    keep, counts, removed = pool.decontaminate(candidates, GROUPS, set(), NEAR)
    by_id = {entry["id"].rsplit("/", 1)[1]: entry for entry in removed}
    assert [c["id"].rsplit("/", 1)[1] for c, ok in zip(candidates, keep) if ok] == ["clean"]
    assert by_id["exact"] == {"id": "wave_f/s/exact", "check": "sealed:S", "level": "exact"}
    assert by_id["normalized"]["level"] == "normalized" and by_id["fuzzy"]["level"] == "fuzzy_13gram"
    assert by_id["near"] == {"id": "wave_f/s/near", "check": "public_test:P", "level": "near_duplicate"}
    assert by_id["train_only"]["check"] == "train:T"
    assert by_id["dup"]["check"] == "internal"
    assert counts["sealed:S"]["total"] == 3 and counts["train:T"]["total"] == 1  # France is attributed to sealed


def test_decontaminate_drops_reused_deepscaler_rows():
    candidates = [{"id": "wave_f/d/7", "source": "d", "problem": "unique words here only", "deepscaler_index": 7},
                  {"id": "wave_f/d/8", "source": "d", "problem": "other unique words there", "deepscaler_index": 8}]  # fmt: skip
    keep, counts, _ = pool.decontaminate(candidates, {"sealed": {}}, {7}, NEAR)
    assert keep == [False, True] and counts["source_row_reused"] == 1


def test_scan_agrees_with_the_repo_procedure_on_exact_normalized_and_13grams():
    candidates = [c for c in _candidates() if c["id"].rsplit("/", 1)[1] in ("exact", "normalized", "fuzzy", "clean")]
    refs = GROUPS["sealed"]["S"]
    levels = pool.scan_references([pool.candidate_texts(c) for c in candidates], refs, **NEAR)
    _, report = deduplicate_against_sealed([{"prompt": c["problem"]} for c in candidates], {"S": refs})
    repo = {entry["index"]: entry["match_type"] for entry in report["removed"] if entry["matched"] == "S"}
    assert {i: level for i, level in enumerate(levels) if level is not None} == repo


def test_multiple_choice_matched_on_stem_and_options():
    item = pool.mc_item("Which is a mammal?", ["shark", "whale", "trout", "eel"], 1)
    assert item == {"question": "Which is a mammal?", "options": ["shark", "whale", "trout", "eel"], "answer": "B"}
    assert pool.candidate_texts(item)[1].endswith("trout\neel")
    assert pool.mc_item("Which is shown in the diagram below?", ["a", "b"], 0) is None
    assert pool.mc_item("Q?", ["a", "A"], 0) is None  # options that read the same
    assert pool.mc_item("Q?", ["a", "b"], 2) is None


def test_deepscaler_ids_of_every_used_row_form():
    assert pool.deepscaler_index("dev_math::dev_math-18033") == 18033
    assert pool.deepscaler_index("train_math_v4/34723/s0") == 34723
    assert pool.deepscaler_index("train_math/10047/g0") == 10047
    assert pool.deepscaler_index("h3qat_screen/math/580") == 580
    assert pool.deepscaler_index("mmlu_pro_non_math::mmlu-87") is None


def test_math_gold_must_grade_against_itself():
    assert pool.math_gold_is_gradable("\\frac{1}{2}", 60)
    assert not pool.math_gold_is_gradable("", 60)
    assert not pool.math_gold_is_gradable("x" * 61, 60)


def test_pilot_prompts_render_as_the_frozen_queue():
    frozen_path = REPO_ROOT / "artifacts" / "generation" / "retention" / "requests.jsonl"
    suites = REPO_ROOT / "artifacts" / "retention_suites"
    if not frozen_path.is_file() or not (suites / "dev_math.jsonl").is_file():
        pytest.skip("the frozen queue is not in this checkout")
    from evaluation.gemma4_tokenizer import load_gemma4_tokenizer

    frozen = {row["id"]: row for row in pool.read_jsonl(frozen_path)}
    math_item = pool.read_jsonl(suites / "dev_math.jsonl")[0]
    mc = pool.read_jsonl(suites / "mmlu_pro_non_math.jsonl")[0]
    items = [{"id": "m", "stratum": "math", "problem": math_item["problem"]},
             {"id": "k", "stratum": "knowledge", "question": mc["question"], "options": mc["options"]}]  # fmt: skip
    rows = pool.request_rows(items, load_gemma4_tokenizer(), seed_base=10, max_tokens=8192)
    for row, key in zip(rows, (f"dev_math::{math_item['id']}", f"mmlu_pro_non_math::{mc['id']}")):
        assert row["prompt"] == frozen[key]["prompt"] and row["prompt_tokens"] == frozen[key]["prompt_tokens"]
        assert row["thinking"] is True and row["max_tokens"] == 8192
    assert [row["seed"] for row in rows] == [10, 11]
