"""Wave G Pilot 2 pool: the registered partition rule reused unchanged, source parsing and gold checks, the
inferred-domain rule, item schema validation (fail closed), decontamination exclusion, the end-to-end build on
synthetic sources, request rendering parity, and (when built) the shipped files."""

from __future__ import annotations

import copy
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
import wave_g2_pool as pool  # noqa: E402
import wave_g_pool  # noqa: E402

pytest.importorskip("sympy")
CONFIG = pool.load_config()
WORDS = [f"w{chr(97 + i % 26)}{chr(97 + (i // 26) % 26)}{i}" for i in range(600)]


def tokenizer_or_skip():
    try:
        from evaluation.gemma4_tokenizer import load_gemma4_tokenizer

        return load_gemma4_tokenizer()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"the Gemma 4 tokenizer is not available here: {error}")


# ---------------------------------------------------------------------------
# Registered rules
# ---------------------------------------------------------------------------


def test_partition_rule_is_the_registered_wave_g_rule():
    assert CONFIG["partition"]["salt"] == wave_g_pool.load_config()["partition"]["salt"]
    assert CONFIG["partition"]["buckets"] == wave_g_pool.load_config()["partition"]["buckets"]
    assert CONFIG["partition"]["ranges"] == wave_g_pool.load_config()["partition"]["ranges"]
    assert CONFIG["partitions"]["pilot2"]["range"] == "pilot_180"
    assert CONFIG["partitions"]["validation_160_v2"]["range"] == "validation_160"
    assert CONFIG["partition"]["ranges"]["pilot_180"] == [0, 34] and CONFIG["partition"]["ranges"]["validation_160"] == [34, 67]


def test_allocations_seeds_and_caps():
    pilot, validation = CONFIG["partitions"]["pilot2"], CONFIG["partitions"]["validation_160_v2"]
    assert sum(pilot["math"].values()) == 60 and 120 <= sum(pilot["math"].values()) + sum(pilot["stem"].values()) <= 160
    assert sum(validation["math"].values()) == 80 and sum(validation["stem"].values()) == 80
    assert set(validation["stem"]) == set(pilot["stem"]) and set(validation["math"]) == set(pilot["math"])
    assert CONFIG["request_seed_base"] == {"pilot2": 9_200_000, "validation_160_v2": 9_300_000}
    assert CONFIG["max_tokens"] == {"stem": 4096, "math": 6144}
    for cell in pilot["math"]:
        assert cell in CONFIG["sources"]["openr1_math"]["cells"]


def test_excluded_math_sources_are_never_allowed():
    spec = CONFIG["sources"]["openr1_math"]
    assert not {"amc_aime", "aops_forum", "olympiads_ref"} & set(spec["allowed_sources"])
    assert all(source in spec["allowed_sources"] for rule in spec["cells"].values() for source in rule["sources"])


# ---------------------------------------------------------------------------
# Parsing and golds
# ---------------------------------------------------------------------------

MCQ_PROMPT = (
    "Answer the following multiple choice question. The last line of your response should be in the following "
    "format: 'Answer: A/B/C/D' (e.g. 'Answer: A').\n\n"
    "A supersonic aircraft travels at 700 m/s where the speed of sound is 340 m/s. What is its Mach number?\n\n"
    "A) 1.50\nB) 1.75\nC) 2.06\nD) 2.50"
)


def test_mcq_prompt_parsing_strips_instructions_and_keeps_raw_options():
    parsed = pool.parse_nemotron_mcq(MCQ_PROMPT)
    assert parsed["question"].startswith("A supersonic aircraft") and "Answer the following" not in parsed["question"]
    assert parsed["options"] == ["1.50", "1.75", "2.06", "2.50"]
    assert parsed["raw_text"].endswith("A) 1.50\nB) 1.75\nC) 2.06\nD) 2.50")
    assert pool.parse_nemotron_mcq(MCQ_PROMPT + "\n\nThe molar mass is 12 g.") is None  # trailing non-instruction text
    assert pool.parse_nemotron_mcq(MCQ_PROMPT.replace("C) 2.06", "D) 2.06")) is None  # letters out of order


@pytest.mark.parametrize(
    ("text", "key"),
    [("... so **Answer: C**", "C"), ("Answer: \\boxed{B}", "B"), ("The Best Answer is D.", "D"), ("((G))", "G"),
     ("\\boxed{\\text{A}}", "A"), ("Answer: A ... Answer: B", None), ("no letter here", None)],
)  # fmt: skip
def test_mcq_key_needs_exactly_one_letter(text, key):
    assert pool.mcq_key(text) == key


def test_boxed_contents_balance_braces():
    assert pool.boxed_contents("x \\boxed{\\frac{1}{2}} y \\boxed{3 \\text{ m}}") == ["\\frac{1}{2}", "3 \\text{ m}"]
    assert pool.boxed_contents("\\boxed{unclosed") == []


@pytest.mark.parametrize(
    ("answer", "ok"),
    [("2.80 eV", True), ("1.33\\times10^{5} J K^{-1} m^{-3}", True), ("-46 kJ mol^{-1}", True), ("0.48 (approximately)", False),
     ("92% ee (R)", False), ("1.35 valence units (approximately)", False), ("-9.8 kcal mol^{-1} (strong)", False),
     ("\\rho \\approx +1.6", True), ("5 north", False), ("two", False)],
)  # fmt: skip
def test_quantity_golds_refuse_remarks_in_the_unit(answer, ok):
    assert (pool.quantity_gold(answer, CONFIG) is not None) == ok


def test_number_in_text_matches_whole_numbers_only():
    assert pool.number_in_text("2.06", "so the Mach number is 2.06.")
    assert not pool.number_in_text("2.06", "the Mach number is 12.061")
    assert pool.number_in_text("0.12 ppm", "| La(fod)3 | 0.12 |")


@pytest.mark.parametrize(
    ("stem", "domain"),
    [("A 4 ohm resistor and a 6 ohm resistor carry a current of 2 A. What is the voltage?", "physics"),
     ("A packed bed reactor with residence time 20 s converts the feed stream; what is the throughput?", "engineering"),
     ("What is the pH of a buffer of 0.1 M acetic acid and 0.1 M acetate (pKa 4.76)?", "chemistry"),
     ("How many codons can a gene with six bases form in this organism?", None),
     ("What is the value?", None)],
)  # fmt: skip
def test_inferred_domain_rule(stem, domain):
    found, tag = pool.infer_domain(stem, CONFIG["domain_rule"])
    assert found == domain, tag


# ---------------------------------------------------------------------------
# Source candidates
# ---------------------------------------------------------------------------


def openr1_row(**over):
    row = {
        "problem": "Find the smallest positive integer n such that n^2 + 1 is divisible by 1105 and n > 20.",
        "solution": "We factor 1105 = 5 * 13 * 17 and solve n^2 = -1 modulo each prime factor, " * 3,
        "answer": "47", "problem_type": "Number Theory", "question_type": "math-word-problem", "source": "olympiads",
        "uuid": "u-1", "is_reasoning_complete": [True, True], "correctness_math_verify": [True, False],
        "correctness_llama": [], "finish_reasons": ["stop", "stop"], "correctness_count": 1, "shard": 0, "row_in_shard": 5,
    }  # fmt: skip
    row.update(over)
    return row


@pytest.mark.parametrize(
    ("over", "reason"),
    [({"source": "amc_aime"}, "source:amc_aime"), ({"source": "aops_forum"}, "source:aops_forum"),
     ({"question_type": "MCQ"}, "question_type:MCQ"), ({"answer": "proof"}, "gold_not_checkable"),
     ({"solution": "short"}, "no_reference_solution"),
     ({"correctness_math_verify": [False, False]}, "no_complete_math_verify_generation"),
     ({"finish_reasons": ["length", "stop"]}, "no_complete_math_verify_generation"),
     ({"problem": "(1) Find x if x + 2 = 5 and x is an integer. (2) Find y if y - 2 = 7 here."}, "multi_part"),
     ({"problem": "As shown in the figure, find the area of the triangle with sides 3, 4 and 5."}, "references_figure_or_link")],
)  # fmt: skip
def test_openr1_rows_are_refused_with_a_reason(over, reason):
    candidate, found = pool.openr1_candidate(openr1_row(**over), CONFIG["sources"]["openr1_math"], CONFIG)
    assert candidate is None and found == reason


def test_openr1_cells_follow_the_r1_pass_fraction_and_record_provenance():
    spec = CONFIG["sources"]["openr1_math"]
    split, _ = pool.openr1_candidate(openr1_row(), spec, CONFIG)
    full, _ = pool.openr1_candidate(openr1_row(correctness_math_verify=[True, True]), spec, CONFIG)
    contest, _ = pool.openr1_candidate(openr1_row(source="cn_contest", correctness_math_verify=[True, True]), spec, CONFIG)
    assert (split["cell"], full["cell"], contest["cell"]) == ("openr1/olympiads_r1_split", "openr1/olympiads_r1_all", "openr1/cn_contest")
    assert split["reference_solution"]["verified_model_traces"]["indices"] == [0]
    assert split["reference_solution"]["model_generated"] is False
    assert split["row_identity"] == {"uuid": "u-1", "file": spec["files"][0], "row": 5}


def mcq_record(prompt=MCQ_PROMPT, answer="700/340 = 2.06, so **Answer: C**", uuid="m-1"):
    return {"byte_offset": 123, "line_sha256": "ab" * 32,
            "row": {"uuid": uuid, "license": "cc-by-4.0", "used_in": ["nano_v3"],
                    "messages": [{"role": "user", "content": prompt},
                                 {"role": "assistant", "content": answer, "reasoning_content": "ratio"}]}}  # fmt: skip


def test_open_posable_quantitative_mcq_becomes_numeric_with_its_options_kept():
    candidate, reason = pool.nemotron_mcq_candidate(mcq_record(), CONFIG["sources"]["nemotron_science_mcq"], CONFIG)
    assert reason == "ok" and candidate["answer_type"] == "numeric" and candidate["gold"] == "2.06"
    assert candidate["converted_from_mcq"]["key"] == "C" and candidate["converted_from_mcq"]["options"][2] == "2.06"
    assert candidate["domain"] == "physics" and candidate["row_identity"]["byte_offset"] == 123


def test_mcq_that_refers_to_its_options_stays_mcq():
    prompt = MCQ_PROMPT.replace("What is its Mach number?", "Which of the following is its Mach number?")
    candidate, _ = pool.nemotron_mcq_candidate(mcq_record(prompt), CONFIG["sources"]["nemotron_science_mcq"], CONFIG)
    assert candidate["answer_type"] == "mcq" and candidate["gold"] == "C" and candidate["options"][2] == "2.06"


@pytest.mark.parametrize(
    ("prompt", "answer", "reason"),
    [(MCQ_PROMPT, "I pick **Answer: C** because it is fast", "key_value_absent_from_solution"),
     (MCQ_PROMPT, "Answer: C or Answer: D", "key_not_unique"),
     (MCQ_PROMPT.replace("1.75", "fast"), "2.06 Answer: C", "not_quantitative"),
     (MCQ_PROMPT.replace("A supersonic aircraft", "The described aircraft"), "2.06 Answer: C", "references_missing_context")],
)  # fmt: skip
def test_mcq_rows_are_refused_with_a_reason(prompt, answer, reason):
    candidate, found = pool.nemotron_mcq_candidate(mcq_record(prompt, answer), CONFIG["sources"]["nemotron_science_mcq"], CONFIG)
    assert candidate is None and found == reason


RQA_PROMPT = ("Solve the following problem. Make sure to put the answer (and only answer) inside \x08oxed{}.\n\n"
              "A gas sample of 2.00 mol is held at 300 K in a rigid 10.0 L vessel. Using the ideal gas law with "
              "R = 0.08206 L atm mol^-1 K^-1, compute the pressure in atm.")  # fmt: skip


def rqa_record(answer="P = nRT/V = \\boxed{4.92\\ \\text{atm}}", prompt=RQA_PROMPT):
    return {"byte_offset": 7, "line_sha256": "cd" * 32,
            "row": {"uuid": "r-1", "license": "cc-by-4.0", "used_in": ["nano_v3"],
                    "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}}  # fmt: skip


def test_rqa_rows_become_chemistry_numeric_with_the_prefix_removed():
    candidate, reason = pool.nemotron_rqa_candidate(rqa_record(), CONFIG["sources"]["nemotron_science_rqa"], CONFIG)
    assert reason == "ok" and candidate["problem"].startswith("A gas sample") and "oxed" not in candidate["problem"]
    assert candidate["answer_type"] == "numeric" and candidate["gold_unit"] == "atm" and candidate["domain"] == "chemistry"
    assert candidate["reference_solution"]["model_generated"] is True


@pytest.mark.parametrize(
    ("answer", "reason"),
    [("\\boxed{4.92 atm} and \\boxed{5.0 atm}", "not_one_boxed_answer"), ("\\boxed{2.00 mol}", "gold_stated_in_question"),
     ("\\boxed{about four atm}", "gold_not_one_quantity")],
)  # fmt: skip
def test_rqa_rows_are_refused_with_a_reason(answer, reason):
    candidate, found = pool.nemotron_rqa_candidate(rqa_record(answer), CONFIG["sources"]["nemotron_science_rqa"], CONFIG)
    assert candidate is None and found == reason


# ---------------------------------------------------------------------------
# Items: schema validation fails closed
# ---------------------------------------------------------------------------


def make_candidate(cell, index, partition, *, mcq=False, text=None):
    stratum = "math" if cell.startswith("openr1/") else "stem"
    source = "openr1_math" if stratum == "math" else ("nemotron_science_rqa" if cell == "chemistry/rqa" else "nemotron_science_mcq")
    text = text or f"{cell} {' '.join(random.Random(index).choice(WORDS) for _ in range(30))} find the value {index}"
    row = {"row_id": f"{cell.replace('/', '-')}-{index}", "raw_text": text, "stratum": stratum, "cell": cell, "source": source,
           "domain": "math" if stratum == "math" else cell.split("/")[0], "domain_rule": "test", "domain_label_origin": "test",
           "partition": partition, "upstream": {},
           "reference_solution": {"text": "worked solution", "origin": "test", "model_generated": False},
           "row_identity": {"uuid": f"u{index}"}}  # fmt: skip
    if mcq:
        row.update(answer_type="mcq", question=text, options=["1.0 m", "2.0 m", "3.0 m"], gold="B")
    elif stratum == "stem":
        row.update(answer_type="numeric", problem=text, gold="12.5 m", tolerance=0.01, gold_unit="m")
    else:
        row.update(answer_type="math", problem=text, gold=str(index + 2))
    return row


def valid_item(**over):
    text = next(t for t in (f"probe text {i} {WORDS[i]}" for i in range(500))
                if wave_g_pool.partition_of(t, CONFIG["partition"]) == "pilot_180")  # fmt: skip
    item = pool.pool_item(make_candidate("physics/mcq", 1, "pilot2", mcq=True, text=text), CONFIG)
    item.update(over)
    return item


def test_a_valid_mcq_item_carries_one_text_field_and_passes():
    item = valid_item()
    assert pool.validate_item(item, CONFIG) == []
    assert item["problem"].startswith(item["question"]) and "B. 2.0 m" in item["problem"]
    assert item["text_sha256"] == wave_g_pool.sha256_text(item["raw_text"])


@pytest.mark.parametrize(
    "over",
    [{"problem": ""}, {"gold": "D"}, {"options": ["1.0 m", "1.0 m", "3.0 m"]}, {"max_tokens": 6144}, {"text_sha256": "0" * 64},
     {"partition_bucket": 80}, {"reference_solution": {"text": "", "origin": "x"}}, {"answer_type": "essay"},
     {"provenance": {"revision": "main", "licence": "x", "row_identity": {"a": 1}}}],
)  # fmt: skip
def test_malformed_items_are_refused(over):
    assert pool.validate_item(valid_item(**over), CONFIG)


def test_validate_items_raises_on_any_problem_or_duplicate():
    item = valid_item()
    pool.validate_items([item], CONFIG)
    with pytest.raises(ValueError):
        pool.validate_items([item, dict(item)], CONFIG)
    with pytest.raises(ValueError):
        pool.validate_items([valid_item(gold="Z")], CONFIG)


# ---------------------------------------------------------------------------
# End-to-end build on synthetic sources
# ---------------------------------------------------------------------------


def synthetic(cell, count, seed, mcq_every=0):
    rows = []
    for i in range(count):
        row = make_candidate(cell, seed * 1000 + i, None, mcq=bool(mcq_every) and i % mcq_every == 0)
        del row["partition"]
        rows.append(row)
    return rows


@pytest.fixture
def small_build(tmp_path):
    config = copy.deepcopy(CONFIG)
    config["partitions"] = {
        "pilot2": {"range": "pilot_180", "stem": {"physics/mcq": 3, "chemistry/rqa": 2}, "math": {"openr1/olympiads_r1_split": 3}},
        "validation_160_v2": {"range": "validation_160", "stem": {"physics/mcq": 2, "chemistry/rqa": 2},
                              "math": {"openr1/olympiads_r1_split": 2}},
    }  # fmt: skip
    physics, chemistry, math = synthetic("physics/mcq", 60, 1, mcq_every=2), synthetic("chemistry/rqa", 40, 2), synthetic("openr1/olympiads_r1_split", 60, 3)
    pilot_physics = [r for r in physics if wave_g_pool.partition_of(r["raw_text"], config["partition"]) == "pilot_180"]
    random.Random(f"{config['seed']}:pilot2:physics/mcq").shuffle(order := sorted(pilot_physics, key=lambda r: r["row_id"]))
    contaminated = order[0]
    loaders = {
        "openr1_math": lambda *a: (math, Counter({"source:amc_aime": 3})),
        "nemotron_science_mcq": lambda *a: (physics, Counter()),
        "nemotron_science_rqa": lambda *a: (chemistry, Counter()),
    }
    references = ({"public_benchmark": {"bench": [contaminated["raw_text"]]}, "dev": {}, "train": {}}, set(), {})
    out, report = tmp_path / "wave_g2", tmp_path / "logs" / "decontam_report.json"
    tokenizer = tokenizer_or_skip()

    def run(cfg=config, decisions=None):
        return pool.build(tmp_path, config=cfg, loaders=loaders, references=references, tokenizer=tokenizer,
                          sealed_decisions=decisions, out_dir=out, report_file=report)  # fmt: skip

    return run, out, report, config, contaminated


def test_build_draws_each_partition_from_its_registered_buckets_only(small_build):
    run, out, report_file, config, contaminated = small_build
    manifest = run()
    pilot = wave_f_pool.read_jsonl(out / "pilot2_candidates.jsonl")
    validation = wave_f_pool.read_jsonl(out / "validation_160_v2.jsonl")
    assert len(pilot) == 8 and len(validation) == 6 and not {i["id"] for i in pilot} & {i["id"] for i in validation}
    assert all(0 <= i["partition_bucket"] < 34 and i["partition_range"] == "pilot_180" for i in pilot)
    assert all(34 <= i["partition_bucket"] < 67 and i["partition_range"] == "validation_160" for i in validation)
    for item in pilot + validation:
        assert pool.validate_item(item, config) == []
        assert wave_g_pool.partition_bucket(item["raw_text"], config["partition"]["salt"], 100) == item["partition_bucket"]
    assert manifest["pilot2"]["pool"]["sha256"] == wave_f_pool.file_sha256(out / "pilot2_candidates.jsonl")
    registration = json.loads((out / "validation_160_v2_registration.json").read_text(encoding="utf-8"))
    assert registration["ids"] == [i["id"] for i in validation] and registration["bucket_bounds"] == [34, 67]
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["sealed"].startswith("unresolved") and report["eligible_and_refused_by_source"]["openr1_math"]["refused"]


def test_decontaminated_candidate_is_excluded_and_listed_in_the_reserve_with_its_reason(small_build):
    run, out, _, _, contaminated = small_build
    run()
    identifier = f"wave_g2/nemotron_science_mcq/{contaminated['row_id']}"
    assert identifier not in {i["id"] for i in wave_f_pool.read_jsonl(out / "pilot2_candidates.jsonl")}
    reserve = {row["id"]: row for row in wave_f_pool.read_jsonl(out / "pilot2_reserve.jsonl")}
    assert reserve[identifier]["status"] == "excluded"
    assert reserve[identifier]["excluded_by"] == {"check": "public_benchmark:bench", "level": "exact"}
    assert all(row["status"] in ("reserve", "excluded") for row in reserve.values())


def test_requests_render_like_pilot_1(small_build):
    run, out, _, config, _ = small_build
    run()
    from evaluation.generation import GenerationRequest, render_prompt
    from evaluation.prompting import math_messages, mmlu_messages

    tokenizer = tokenizer_or_skip()
    items = {i["id"]: i for i in wave_f_pool.read_jsonl(out / "pilot2_candidates.jsonl")}
    for index, row in enumerate(wave_f_pool.read_jsonl(out / "pilot2_requests.jsonl")):
        item = items[row["id"]]
        assert set(row) == {"id", "max_tokens", "prompt", "prompt_tokens", "seed", "thinking"} and row["thinking"] is True
        assert row["seed"] == 9_200_000 + index and row["max_tokens"] == {"stem": 4096, "math": 6144}[item["stratum"]]
        messages = mmlu_messages(item) if item["answer_type"] == "mcq" else math_messages(item["problem"])
        assert row["prompt"] == render_prompt(tokenizer, GenerationRequest(id=row["id"], messages=messages, thinking=True))


def test_a_short_cell_fails_closed_and_writes_nothing(small_build, tmp_path):
    run, out, _, config, _ = small_build
    greedy = copy.deepcopy(config)
    greedy["partitions"]["pilot2"]["stem"]["chemistry/rqa"] = 500
    with pytest.raises(ValueError, match="short of their quota"):
        run(greedy)
    assert not out.exists()


def test_sealed_decisions_exclude_unlisted_ids(small_build):
    run, out, *_ = small_build
    run()
    first = [i["id"] for i in wave_f_pool.read_jsonl(out / "pilot2_candidates.jsonl")]
    decisions = {row["id"]: "keep" for row in wave_f_pool.read_jsonl(out / "sealed_candidates.jsonl")}
    decisions[first[0]] = "exclude"
    run(decisions=decisions)
    second = [i["id"] for i in wave_f_pool.read_jsonl(out / "pilot2_candidates.jsonl")]
    assert first[0] not in second and len(second) == len(first)


# ---------------------------------------------------------------------------
# The shipped files (when built)
# ---------------------------------------------------------------------------

BUILT = REPO_ROOT / "artifacts" / "wave_g2" / "manifest.json"


@pytest.mark.skipif(not BUILT.is_file(), reason="artifacts/wave_g2 has not been built here")
def test_built_files_match_the_manifest_rules_and_schema():
    manifest = json.loads(BUILT.read_text(encoding="utf-8"))
    seen: set[str] = set()
    for partition, (lo, hi) in (("pilot2", (0, 34)), ("validation_160_v2", (34, 67))):
        path, requests = REPO_ROOT / manifest[partition]["pool"]["path"], REPO_ROOT / manifest[partition]["requests"]["path"]
        assert wave_f_pool.file_sha256(path) == manifest[partition]["pool"]["sha256"]
        assert wave_f_pool.file_sha256(requests) == manifest[partition]["requests"]["sha256"]
        items = wave_f_pool.read_jsonl(path)
        pool.validate_items(items, CONFIG)
        assert not seen & {i["id"] for i in items}
        seen |= {i["id"] for i in items}
        assert all(lo <= i["partition_bucket"] < hi for i in items)
        quotas = {**CONFIG["partitions"][partition]["stem"], **CONFIG["partitions"][partition]["math"]}
        assert Counter(i["cell"] for i in items) == Counter(quotas)
        rows = wave_f_pool.read_jsonl(requests)
        assert [r["id"] for r in rows] == [i["id"] for i in items]
        assert [r["seed"] for r in rows] == [CONFIG["request_seed_base"][partition] + k for k in range(len(rows))]
    pilot1_keys = set(json.loads((REPO_ROOT / "artifacts" / "wave_g" / "pilot_requests.jsonl").open(encoding="utf-8").readline()))
    assert set(wave_f_pool.read_jsonl(REPO_ROOT / manifest["pilot2"]["requests"]["path"])[0]) == pilot1_keys
    registration = json.loads((REPO_ROOT / manifest["validation_v2_registration"]["path"]).read_text(encoding="utf-8"))
    assert registration["preserves"]["sha256"] == wave_f_pool.file_sha256(REPO_ROOT / "artifacts" / "wave_g" / "validation_160.jsonl")


@pytest.mark.skipif(not BUILT.is_file(), reason="artifacts/wave_g2 has not been built here")
def test_every_built_gold_is_accepted_by_the_verifier():
    verify = pool.verify
    check = getattr(verify, "verify_answer", None) or getattr(verify, "verify_answer_v1", None)
    if check is None:
        pytest.skip("wave_g_verify exposes no answer checker here")
    for name in ("pilot2_candidates.jsonl", "validation_160_v2.jsonl"):
        for item in wave_f_pool.read_jsonl(REPO_ROOT / "artifacts" / "wave_g2" / name):
            answer = f"The answer is ({item['gold']})" if item["answer_type"] == "mcq" else f"\\boxed{{{item['gold']}}}"
            result = check(item, f"<|channel>thought\nwork<channel|>{answer}")
            assert result["correct"], (item["id"], result)
