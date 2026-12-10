"""CPU tests for the retention pipeline: official IFEval ids, the suite builder, and the eval driver.

The builder is exercised on synthetic splits laid out like the public repositories; nothing is downloaded. The
frozen manifest is checked for shape and for holding no benchmark text.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from evaluation import (
    IFEVAL_CHECKERS,
    OFFICIAL_IFEVAL_CHECKERS,
    OFFICIAL_IFEVAL_INSTRUCTION_IDS,
    UnsupportedIFEvalInstruction,
    check_ifeval_instruction,
    map_official_ifeval_instruction,
    map_official_ifeval_row,
    official_ifeval_row_supported,
    parse_gemma4_tool_calls,
    tool_calls_match,
)
from evaluation.generation import GenerationRequest, GenerationSettings, ToyBackend, build_backend, render_prompt
from evaluation.prompting import (
    MATH_ANSWER_INSTRUCTION,
    math_messages,
    mmlu_messages,
    render_gemma4_tool_call,
    retention_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "manifests" / "retention_suites_sha256.json"


def _load(name: str):
    script = REPO_ROOT / "scripts" / "edgethink" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


builder = _load("build_retention_suites")
runner = _load("run_retention_eval")


# ---------------------------------------------------------------------------
# Official IFEval instruction ids
# ---------------------------------------------------------------------------

# (instruction id, kwargs as the Hub rows carry them, a response that follows it, one that does not)
OFFICIAL_CASES = [
    ("keywords:existence", {"keywords": ["alpha", "beta"]}, "Alpha then BETA.", "alpha only"),
    ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, "cat cat", "cat"),
    ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "less than"}, "cat", "cat cat"),
    ("keywords:forbidden_words", {"forbidden_words": ["never"]}, "always", "Never again"),
    ("keywords:letter_frequency", {"letter": "z", "let_frequency": 3, "let_relation": "at least"}, "Zzz", "zz"),
    ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "less than"}, "One.", "One. Two."),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 3}, "a\n***\nb\n***\nc", "a\n***\nb"),
    ("length_constraints:number_words", {"num_words": 4, "relation": "at least"}, "one two three four", "one two"),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Second"},
        "First part.\n\n\"second,\" it began.",
        "First part.\n\nThen the second.",
    ),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "[name] at [address]", "[name] only"),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Body.\nP.S. one more thing", "Body. PS nothing"),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, "Body.\nP.P.S more", "Body.\nP.S. more"),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n- two", "* one\n- two\n* three"),
    ("detectable_format:constrained_response", {}, "Well. My answer is maybe.", "Possibly."),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*one* and **two**", "*one* and * *"),
    (
        "detectable_format:multiple_sections",
        {"section_spliter": "SECTION", "num_sections": 2},
        "SECTION 1\na\nSECTION 2\nb",
        "SECTION 1\na",
    ),
    ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "a: 1"),
    ("detectable_format:title", {}, "<<A Title>>\nbody", "<< >>\nbody"),
    ("combination:two_responses", {}, "first ****** second", "same ****** same"),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi"}, "say hi\nHi!", "Hi! Say hi"),
    (
        "startend:end_checker",
        {"end_phrase": "Any other questions?"},
        "Done. any other questions?",
        "Any other questions? No.",
    ),
    (
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "less than"},
        "one LOUD word",
        "TWO LOUD words",
    ),
    ("change_case:english_capital", {}, "ALL CAPS HERE.", "Not All Caps"),
    ("change_case:english_lowercase", {}, "all lower here.", "Not lower"),
    ("punctuation:no_comma", {}, "no commas here", "one, two"),
    ("startend:quotation", {}, '"wrapped"', "not wrapped"),
]


@pytest.mark.parametrize("instruction_id, kwargs, followed, violated", OFFICIAL_CASES)
def test_official_ifeval_instruction_mapping(instruction_id, kwargs, followed, violated):
    padded = {**kwargs, "language": None, "num_words": kwargs.get("num_words")}
    padded["prompt_to_repeat"] = kwargs.get("prompt_to_repeat")
    spec = map_official_ifeval_instruction(instruction_id, padded)   # None entries of the Hub export are ignored
    assert spec["official_id"] == instruction_id
    assert spec["kind"] in IFEVAL_CHECKERS or spec["kind"] in OFFICIAL_IFEVAL_CHECKERS
    assert check_ifeval_instruction(followed, spec) is True
    assert check_ifeval_instruction(violated, spec) is False
    assert check_ifeval_instruction(None, spec) is False


def test_official_ifeval_coverage_and_refusals():
    assert {case[0] for case in OFFICIAL_CASES} == set(OFFICIAL_IFEVAL_INSTRUCTION_IDS)
    assert len(OFFICIAL_IFEVAL_INSTRUCTION_IDS) == 24
    assert len(IFEVAL_CHECKERS) == 15 and not set(IFEVAL_CHECKERS) & set(OFFICIAL_IFEVAL_CHECKERS)
    # Every id named in the task is covered.
    for required in (
        "length_constraints:number_words", "length_constraints:number_sentences",
        "length_constraints:number_paragraphs",
        "keywords:existence", "keywords:forbidden_words", "keywords:frequency", "keywords:letter_frequency",
        "change_case:english_lowercase", "change_case:english_capital", "detectable_format:json_format",
        "detectable_format:number_bullet_lists", "detectable_format:number_highlighted_sections",
        "detectable_format:title", "startend:end_checker", "startend:quotation", "punctuation:no_comma",
        "combination:repeat_prompt", "detectable_content:number_placeholders", "detectable_content:postscript",
    ):  # fmt: skip
        assert required in OFFICIAL_IFEVAL_INSTRUCTION_IDS

    with pytest.raises(UnsupportedIFEvalInstruction):
        map_official_ifeval_instruction("language:response_language", {"language": "fr"})
    with pytest.raises(UnsupportedIFEvalInstruction):
        map_official_ifeval_instruction("made:up", {})
    with pytest.raises(ValueError, match="needs \\['num_words'\\]"):
        map_official_ifeval_instruction("length_constraints:number_words", {"relation": "at least", "num_words": None})
    with pytest.raises(ValueError, match="relation must be one of"):
        map_official_ifeval_instruction("length_constraints:number_words", {"relation": "about", "num_words": 5})
    with pytest.raises(ValueError):
        bad_letter = {"letter": "ab", "let_frequency": 1, "let_relation": "at least"}
        map_official_ifeval_instruction("keywords:letter_frequency", bad_letter)

    row = {
        "key": 7,
        "prompt": "p",
        "instruction_id_list": ["punctuation:no_comma", "length_constraints:number_words"],
        "kwargs": [{}, {"relation": "less than", "num_words": 5}],
    }
    assert [spec["kind"] for spec in map_official_ifeval_row(row)] == ["no_commas", "word_count"]
    assert official_ifeval_row_supported(row)
    assert not official_ifeval_row_supported({**row, "instruction_id_list": ["language:response_language", "x:y"]})
    with pytest.raises(ValueError, match="one kwargs entry per instruction"):
        map_official_ifeval_row({**row, "kwargs": [{}]})


def test_official_divider_and_paragraph_edge_cases():
    spec = map_official_ifeval_instruction("length_constraints:number_paragraphs", {"num_paragraphs": 2})
    assert check_ifeval_instruction("***\na\n***\nb\n***", spec)        # empty first and last pieces do not count
    assert not check_ifeval_instruction("a\n***\n\n***\nb", spec)       # an empty piece in the middle fails
    bullets = map_official_ifeval_instruction("detectable_format:number_bullet_lists", {"num_bullets": 1})
    assert check_ifeval_instruction("**bold** text\n* the one bullet", bullets)   # a bold line is not a bullet
    two = map_official_ifeval_instruction("combination:two_responses", {})
    assert not check_ifeval_instruction("a ****** b ****** c", two)


# ---------------------------------------------------------------------------
# Prompts and the toy backend
# ---------------------------------------------------------------------------


def test_prompts_and_tool_call_rendering_round_trip():
    expected = [{"role": "user", "content": f"What is 1+1?\n\n{MATH_ANSWER_INSTRUCTION}"}]
    assert math_messages(" What is 1+1? ") == expected
    content = mmlu_messages({"question": "Pick.", "options": ["x", "y", "z"]})[0]["content"]
    assert "A. x\nB. y\nC. z" in content and 'The answer is (X)' in content
    with pytest.raises(ValueError):
        mmlu_messages({"question": "Pick.", "options": ["only"]})

    # The rendering pinned by Halo's own template test, and the parser reads it back.
    text = render_gemma4_tool_call("run_code", {"language": "python", "code": "print(1)"})
    assert text == '<|tool_call>call:run_code{code:<|"|>print(1)<|"|>,language:<|"|>python<|"|>}<tool_call|>'
    nested = {"b": [1, "x"], "a": {"k": False}}
    arguments = {"n": 3, "ratio": 2.5, "ok": True, "none": None, "nested": nested, "items": []}
    parsed = parse_gemma4_tool_calls(render_gemma4_tool_call("tool.name", arguments))
    assert parsed.native_format and parsed.calls[0].arguments == arguments
    assert render_gemma4_tool_call("ping") == "<|tool_call>call:ping{}<tool_call|>"

    prompt = retention_prompt("ifeval", {"prompt": "Write.", "thinking": False})
    assert prompt == {"messages": [{"role": "user", "content": "Write."}], "thinking": False, "tools": None}
    tools = [{"type": "function", "function": {"name": "f"}}]
    prompt = retention_prompt("bfcl_tool_use", {"question": [{"role": "user", "content": "Do."}], "tools": tools})
    assert prompt["tools"] == tools and prompt["thinking"] is True
    assert retention_prompt("dev_math", {"problem": "P"})["messages"] == math_messages("P")
    with pytest.raises(ValueError):
        retention_prompt("trivia", {})


def test_toy_backend_is_deterministic_and_marks_truncation():
    meta = {"kind": "math", "answer": "4"}
    requests = [GenerationRequest(id=f"m{i}", messages=math_messages("?"), meta=meta) for i in range(200)]
    settings = GenerationSettings(max_new_tokens=8192, seed=1)
    first = ToyBackend(skill=0.6, seed=3).generate(requests, settings)
    assert first == ToyBackend(skill=0.6, seed=3).generate(requests, settings)
    assert first != ToyBackend(skill=0.6, seed=4).generate(requests, settings)
    assert first != ToyBackend(skill=0.6, seed=3).generate(requests, GenerationSettings(seed=2))
    correct = sum("\\boxed{4}" in c["text"] for c in first)
    assert 90 <= correct <= 150 and not any(c["truncated"] for c in first)
    assert all(c["text"].endswith("<turn|>") and 16 <= c["num_tokens"] <= 3000 for c in first)

    short = ToyBackend(skill=1.0).generate(requests, GenerationSettings(max_new_tokens=512))
    cut = [c for c in short if c["truncated"]]
    assert cut and all(c["num_tokens"] == 512 and "<channel|>" not in c["text"] for c in cut)
    quiet = GenerationRequest("x", math_messages("?"), thinking=False, meta=meta)
    off = ToyBackend(skill=1.0).generate([quiet], settings)
    assert "<|channel>" not in off[0]["text"]

    with pytest.raises(ValueError):
        ToyBackend(skill=1.5)
    with pytest.raises(ValueError):
        ToyBackend().generate([GenerationRequest("x", math_messages("?"), meta={"kind": "poetry"})], settings)
    with pytest.raises(ValueError):
        GenerationSettings(temperature=0.0)
    for bad in ({"cpu_toy": True, "w3_grid": True}, {}, {"model": "m", "vllm_url": "http://x", "w3_grid": True}):
        with pytest.raises(ValueError):
            build_backend(**bad)
    assert isinstance(build_backend(cpu_toy=True), ToyBackend)


def test_render_prompt_passes_thinking_and_tools_to_the_chat_template():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            self.seen = (messages, kwargs)
            return "rendered"

    tokenizer = Tokenizer()
    tools = [{"type": "function", "function": {"name": "f"}}]
    request = GenerationRequest("a", math_messages("?"), thinking=False, tools=tools)
    assert render_prompt(tokenizer, request) == "rendered"
    messages, kwargs = tokenizer.seen
    assert kwargs == {"tools": tools, "add_generation_prompt": True, "tokenize": False, "enable_thinking": False}
    render_prompt(tokenizer, GenerationRequest("a", math_messages("?")))
    assert tokenizer.seen[1]["enable_thinking"] is True and tokenizer.seen[1]["tools"] is None


# ---------------------------------------------------------------------------
# Suite builder on synthetic splits
# ---------------------------------------------------------------------------


def _synthetic_sources(tmp_path: Path, *, shuffle: bool = False) -> Path:
    """Files laid out like the three Hub repositories, with made-up rows."""
    root = tmp_path / "sources"
    groups = ["keywords:existence", "punctuation:no_comma", "change_case:english_lowercase", "startend:quotation"]
    ifeval = []
    for index in range(40):
        instruction = groups[index % 4]
        kwargs = {"keywords": [f"word{index}"]} if instruction == "keywords:existence" else {}
        ifeval.append({"key": 1000 + index, "prompt": f"Write about topic {index}, briefly.",
                       "instruction_id_list": [instruction], "kwargs": [kwargs]})
    ifeval += [{"key": 2000 + i, "prompt": "Répondez.", "instruction_id_list": ["language:response_language"],
                "kwargs": [{"language": "fr"}]} for i in range(5)]
    categories = ["law", "biology", "physics", "math", "history"]
    mmlu = [{"question_id": index, "question": f"Question {index}?",
             "options": [f"o{j}" for j in range(4 + index % 3)],
             "answer": "ABCD"[index % 4], "answer_index": index % 4, "category": categories[index % 5], "src": "s"}
            for index in range(100)]

    def bfcl(prefix: str, count: int) -> list[dict]:
        return [{"id": f"{prefix}_{i}", "question": [[{"role": "user", "content": f"Do task {prefix} {i}."}]],
                 "function": [{"name": f"tool_{prefix}", "description": "d", "parameters": {
                     "type": "dict", "properties": {"x": {"type": "float"}, "mode": {"type": "string"}},
                     "required": ["x"]}}]} for i in range(count)]

    def answers(prefix: str, count: int) -> list[dict]:
        return [{"id": f"{prefix}_{i}",
                 "ground_truth": [{f"tool_{prefix}": {"x": [i, float(i)], "mode": ["fast", ""]}}]}
                for i in range(count)]

    files = {
        "IFEval/ifeval_input_data.jsonl": ifeval,
        "MMLU-Pro/data/test-00000-of-00001.parquet": mmlu,
        "Berkeley-Function-Calling-Leaderboard/BFCL_v3_simple.json": bfcl("simple", 20),
        "Berkeley-Function-Calling-Leaderboard/BFCL_v3_multiple.json": bfcl("multiple", 12),
        "Berkeley-Function-Calling-Leaderboard/BFCL_v3_irrelevance.json": bfcl("irrelevance", 10),
        "Berkeley-Function-Calling-Leaderboard/possible_answer/BFCL_v3_simple.json": answers("simple", 20),
        "Berkeley-Function-Calling-Leaderboard/possible_answer/BFCL_v3_multiple.json": answers("multiple", 12),
    }  # fmt: skip
    for relative, rows in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq.write_table(pa.Table.from_pylist(rows), path)
        else:
            path.write_bytes(builder.canonical_jsonl(rows))
    return root


SMALL = {
    "ifeval_per_mode": 8,
    "mmlu": 12,
    "dev_math": 6,
    "bfcl_call_quotas": {"simple": 6, "multiple": 4},
    "bfcl_irrelevance": 4,
}
DEV_MATH = [{"answer": str(i * i), "prompt": f"What is {i} squared?", "source_index": 100 + i} for i in range(6)]


def test_suite_builder_is_deterministic_and_stratified(tmp_path):
    pytest.importorskip("pyarrow")
    sources, provenance = builder.load_sources(_synthetic_sources(tmp_path))
    suites, selections = builder.build_suites(sources, DEV_MATH, seed=11, sizes=SMALL)
    again, _ = builder.build_suites(sources, DEV_MATH, seed=11, sizes=SMALL)
    other, _ = builder.build_suites(sources, DEV_MATH, seed=12, sizes=SMALL)
    assert suites == again
    assert [i["id"] for i in other["ifeval"]] != [i["id"] for i in suites["ifeval"]]
    manifest = builder.build_manifest(suites, selections, provenance, 11)
    assert manifest == builder.build_manifest(again, selections, provenance, 11)

    ifeval = suites["ifeval"]
    assert len(ifeval) == 16 and sum(i["thinking"] for i in ifeval) == 8
    assert selections["ifeval"]["ineligible_rows"] == 5                       # the language rows have no checker
    assert not any("language" in i["instruction_id_list"][0] for i in ifeval)
    assert selections["ifeval"]["quotas"] == {"change_case": 4, "keywords": 4, "punctuation": 4, "startend": 4}
    assert all(spec["official_id"] == i["instruction_id_list"][0] for i in ifeval for spec in i["instructions"])

    mmlu = suites["mmlu_pro_non_math"]
    assert len(mmlu) == 12 and {i["category"] for i in mmlu} == {"law", "biology", "physics", "history"}
    assert selections["mmlu_pro_non_math"]["quotas"] == {"biology": 3, "history": 3, "law": 3, "physics": 3}
    assert selections["mmlu_pro_non_math"]["excluded_math_rows"] == 20

    bfcl = suites["bfcl_tool_use"]
    assert [bool(i["expected_calls"]) for i in bfcl].count(True) == 10 and len(bfcl) == 14
    call = next(i for i in bfcl if i["bfcl_category"] == "simple")
    n = int(call["source_key"].split("_")[1])
    assert call["expected_calls"] == [
        {
            "name": "tool_simple",
            "arguments": {"x": n, "mode": "fast"},
            "alternatives": {"x": [float(n)]},
            "optional": ["mode"],
        }
    ]
    assert call["tools"][0]["function"]["parameters"]["type"] == "object"       # BFCL's "dict"
    assert call["tools"][0]["function"]["parameters"]["properties"]["x"]["type"] == "number"
    assert call["question"] == [{"role": "user", "content": f"Do task simple {n}."}]
    rendered = render_gemma4_tool_call("tool_simple", {"x": n})                 # the optional argument left out
    assert tool_calls_match(parse_gemma4_tool_calls(rendered).calls, call["expected_calls"])

    assert [i["id"] for i in suites["dev_math"]] == [f"dev_math-{100 + i}" for i in range(6)]
    third = {"id": "dev_math-102", "source_key": 102, "problem": "What is 2 squared?", "answer": "4"}
    assert suites["dev_math"][2] == third

    # The manifest carries keys and checksums, never the text.
    dumped = json.dumps(manifest)
    assert "Write about topic" not in dumped and "squared" not in dumped and "Question" not in dumped
    entry = manifest["suites"]["ifeval"]
    assert entry["num_items"] == 16 and entry["num_thinking_on"] == 8 == entry["num_thinking_off"]
    assert entry["jsonl_sha256"] == builder.sha256_bytes(builder.canonical_jsonl(ifeval))
    assert manifest["suites"]["bfcl_tool_use"]["num_irrelevance_items"] == 4
    assert manifest["sources"]["mmlu_pro"]["revision"] == builder.SOURCES["mmlu_pro"]["revision"]

    with pytest.raises(ValueError, match="outside the harness range"):
        builder.check_frozen_sizes(suites)  # the small test suites are not the frozen sizes
    with pytest.raises(ValueError, match="cannot select"):
        builder.build_ifeval(sources["ifeval"]["rows"], 11, per_mode=40)
    with pytest.raises(ValueError, match="expected the frozen"):
        builder.build_dev_math(DEV_MATH[:5], 6)


def test_quota_allocation():
    assert builder.allocate_quotas({"a": 10, "b": 30}, 8) == {"a": 2, "b": 6}
    assert builder.allocate_quotas({"a": 10, "b": 30}, 8, equal=True) == {"a": 4, "b": 4}
    # A stratum smaller than its equal share is capped and the rest is refilled; ties go by name.
    assert builder.allocate_quotas({"a": 1, "b": 30, "c": 30}, 9, equal=True) == {"a": 1, "b": 4, "c": 4}
    assert builder.allocate_quotas({"a": 3, "b": 3, "c": 3}, 4, equal=True) == {"a": 2, "b": 1, "c": 1}
    assert sum(builder.allocate_quotas({"x": 7, "y": 5, "z": 3}, 11).values()) == 11
    assert builder.allocate_quotas({"a": 0, "b": 4}, 4) == {"b": 4}
    with pytest.raises(ValueError):
        builder.allocate_quotas({"a": 2}, 3)


def test_expected_call_conversion_and_dev_math_checksum(tmp_path):
    call = builder.expected_call({"f": {"a": [[1, 2]], "b": ["", True], "c": [""], "d": ["x", "y", ""]}})
    assert call == {
        "name": "f",
        "arguments": {"a": [1, 2], "b": True, "d": "x"},
        "alternatives": {"d": ["y"]},
        "optional": ["b", "d"],
    }
    path = tmp_path / "dev.jsonl"
    path.write_bytes(builder.canonical_jsonl(DEV_MATH))
    assert builder.load_dev_math(path, builder.sha256_bytes(path.read_bytes())) == DEV_MATH
    with pytest.raises(ValueError, match="frozen dev_math split"):
        builder.load_dev_math(path, "0" * 64)
    with pytest.raises(FileNotFoundError, match="--download"):
        builder.load_sources(tmp_path / "nowhere")


def test_builder_cli_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pyarrow")
    root = _synthetic_sources(tmp_path)
    dev = tmp_path / "dev.jsonl"
    dev.write_bytes(builder.canonical_jsonl(DEV_MATH))
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"splits": {"dev_math": {"jsonl_sha256": builder.sha256_bytes(dev.read_bytes())}}}))
    monkeypatch.setattr(builder, "SPLITS_MANIFEST", splits)
    real_build = builder.build_suites
    small_build = lambda sources, rows, seed: real_build(sources, rows, seed, sizes=SMALL)  # noqa: E731
    monkeypatch.setattr(builder, "build_suites", small_build)
    monkeypatch.setattr(builder, "check_frozen_sizes", lambda suites: None)
    out, manifest = tmp_path / "suites", tmp_path / "manifest.json"
    common = ["--sources-dir", str(root), "--dev-math-jsonl", str(dev), "--out-dir", str(out)]
    common += ["--manifest", str(manifest)]

    assert builder.main(common + ["--dry-run"]) == 0
    assert not out.exists() and not manifest.exists()
    assert "dry run: nothing written" in capsys.readouterr().out

    assert builder.main(common) == 0
    written = json.loads(manifest.read_text())
    for name, filename in builder.SUITE_FILES.items():
        assert builder.sha256_bytes((out / filename).read_bytes()) == written["suites"][name]["jsonl_sha256"]
    assert builder.main(common + ["--verify"]) == 0
    assert builder.main(common + ["--verify", "--seed", "5"]) == 1               # another seed is another selection



# ---------------------------------------------------------------------------
# Eval driver, end to end on the toy backend
# ---------------------------------------------------------------------------


def _small_suites(tmp_path: Path) -> Path:
    sources, _ = builder.load_sources(_synthetic_sources(tmp_path))
    suites, _ = builder.build_suites(sources, DEV_MATH, seed=11, sizes=SMALL)
    out = tmp_path / "suites"
    builder.write_suites(suites, out)
    return out


def test_run_retention_eval_cpu_toy_end_to_end(tmp_path, capsys):
    pytest.importorskip("pyarrow")
    suites_dir = _small_suites(tmp_path)
    base_out, arm_out = tmp_path / "bf16", tmp_path / "arm"
    common = ["--cpu-toy", "--suites-dir", str(suites_dir), "--allow-small-suites"]

    assert runner.main(common + ["--toy-skill", "1.0", "--out", str(base_out)]) == 0
    summary = json.loads((base_out / "summary.json").read_text())
    assert summary["label"] == "bf16" and summary["is_mock_backend"] is True and summary["retention"] is None
    assert summary["num_items"] == {"ifeval": 16, "mmlu_pro_non_math": 12, "dev_math": 6, "bfcl_tool_use": 14}
    reports = summary["reports"]
    assert reports["mmlu_pro_non_math"]["accuracy"] == 1.0 and reports["dev_math"]["accuracy"] == 1.0
    assert reports["bfcl_tool_use"]["accuracy"] == 1.0 and reports["bfcl_tool_use"]["structural_format_rate"] == 1.0
    assert reports["dev_math"]["tokens_per_correct"] > 0 and "items" not in reports["dev_math"]
    # The echo reply follows the lower-case and no-comma instructions and misses the keyword and quotation ones.
    assert reports["ifeval"]["ifeval_overall"] == 0.5
    assert reports["ifeval"]["n_thinking_on"] == 8 and reports["ifeval"]["thinking_mode_compliance"] == 1.0
    assert "MOCK BACKEND" in capsys.readouterr().out

    lines = (base_out / "completions_ifeval.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == 16 and sum(row["thinking"] for row in rows) == 8
    assert all(("<|channel>thought" in row["text"]) == row["thinking"] for row in rows)   # mode respected per item
    assert set(rows[0]) == {"id", "text", "num_tokens", "truncated", "thinking"}
    per_item = json.loads((base_out / "reports.json").read_text())
    assert len(per_item["bfcl_tool_use"]["items"]) == 14

    # A weaker arm against that baseline: each category is compared on its own, and the run can fail on a flag.
    baseline = ["--baseline-report", str(base_out / "summary.json")]
    arguments = common + ["--toy-skill", "0.5", "--label", "w3_ptq"] + baseline
    assert runner.main(arguments + ["--out", str(arm_out), "--fail-on-flag"]) == 2
    arm = json.loads((arm_out / "summary.json").read_text())
    retention = arm["retention"]
    assert retention["baseline"] == "bf16" and set(retention["arms"]) == {"bf16", "w3_ptq"}
    flagged = retention["arms"]["w3_ptq"]["flagged_categories"]
    assert flagged and "ifeval" not in flagged                                    # the echo reply is skill-independent
    assert retention["arms"]["w3_ptq"]["categories"]["ifeval"]["relative_retention"] == 1.0
    assert "BELOW THE FLOOR" in capsys.readouterr().out
    assert runner.main(arguments + ["--out", str(arm_out)]) == 0  # reported, not fatal, without the flag

    with pytest.raises(ValueError, match="is the baseline"):
        runner.main(common + baseline + ["--label", "bf16", "--out", str(arm_out)])
    with pytest.raises(ValueError, match="needs 150-200 items"):
        runner.main(["--cpu-toy", "--suites-dir", str(suites_dir), "--out", str(arm_out)])  # sizes are enforced
    with pytest.raises(FileNotFoundError, match="build_retention_suites"):
        runner.main(["--cpu-toy", "--suites-dir", str(tmp_path / "none"), "--out", str(arm_out)])


def test_backend_that_drops_or_reorders_completions_is_refused(tmp_path):
    pytest.importorskip("pyarrow")
    suites = runner.load_suites(_small_suites(tmp_path))

    class Shuffling(ToyBackend):
        def generate(self, requests, settings):
            return list(reversed(super().generate(requests, settings)))

    with pytest.raises(RuntimeError, match="out of order or incomplete"):
        runner.run_retention_eval(
            Shuffling(), suites, GenerationSettings(), tmp_path / "out", label="bf16", enforce_size=False
        )


# ---------------------------------------------------------------------------
# The frozen manifest
# ---------------------------------------------------------------------------


def test_frozen_retention_manifest():
    if not MANIFEST.exists():
        pytest.skip("manifests/retention_suites_sha256.json has not been frozen")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    suites = manifest["suites"]
    assert {name: suites[name]["num_items"] for name in suites} == {
        "ifeval": 160, "mmlu_pro_non_math": 240, "dev_math": 150, "bfcl_tool_use": 160,
    }  # fmt: skip
    assert suites["ifeval"]["num_thinking_on"] == 80 == suites["ifeval"]["num_thinking_off"]
    assert (suites["bfcl_tool_use"]["num_call_items"], suites["bfcl_tool_use"]["num_irrelevance_items"]) == (120, 40)
    assert "math" not in suites["mmlu_pro_non_math"]["selection"]["quotas"]
    assert sum(suites["mmlu_pro_non_math"]["selection"]["quotas"].values()) == 240
    for name, spec in builder.SOURCES.items():
        assert manifest["sources"][name]["revision"] == spec["revision"] and len(spec["revision"]) == 40
        assert manifest["sources"][name]["license"] == spec["license"]
    splits = json.loads((REPO_ROOT / "manifests" / "dataset_splits_sha256.json").read_text(encoding="utf-8"))
    assert manifest["sources"]["dev_math"]["jsonl_sha256"] == splits["splits"]["dev_math"]["jsonl_sha256"]
    assert suites["dev_math"]["selection"]["source_keys"] == splits["splits"]["dev_math"]["source_indices"]
    for entry in suites.values():
        assert len(entry["jsonl_sha256"]) == 64 and len(set(entry["selection"]["source_keys"])) == entry["num_items"]
    assert MANIFEST.stat().st_size < 200_000                                      # keys and checksums only
    # No field of the manifest is long enough to be a prompt.
    def longest(value) -> int:
        if isinstance(value, dict):
            return max((longest(v) for v in value.values()), default=0)
        if isinstance(value, list):
            return max((longest(v) for v in value), default=0)
        return len(value) if isinstance(value, str) else 0
    assert longest(manifest) <= 100
