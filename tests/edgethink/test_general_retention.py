"""CPU tests for the four-category general retention harness.

Covers ``evaluation/general_retention.py``: the thinking-mode split, every
IFEval constraint checker, strict MMLU-Pro option extraction with the math
exclusion, ``dev_math`` grading and token cost, Gemma 4 tool-call parsing with
canonical argument equality, and the per-category retention decision.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

import evaluation
from evaluation import (
    IFEVAL_CHECKERS,
    MIN_RELATIVE_RETENTION,
    RETENTION_CATEGORIES,
    RETENTION_PRIMARY_METRIC,
    RETENTION_SUITE_SIZES,
    ToolCall,
    assert_non_math_mmlu_pro,
    canonicalize_argument,
    check_ifeval_instruction,
    evaluate_general_retention,
    extract_option_letter,
    parse_gemma4_tool_calls,
    score_bfcl,
    score_dev_math,
    score_ifeval,
    score_mmlu_pro,
    score_retention_suite,
    split_thinking_response,
    tool_call_matches,
    tool_calls_match,
    validate_ifeval_items,
)
from evaluation.parsing import THOUGHT_END, THOUGHT_START

Q = '<|"|>'


def think(answer: str, thought: str = "reasoning") -> str:
    return f"{THOUGHT_START}{thought}{THOUGHT_END}{answer}<turn|>"


def call(name: str, body: str) -> str:
    return f"<|tool_call>call:{name}{{{body}}}<tool_call|>"


# ---------------------------------------------------------------------------
# Constants and exports
# ---------------------------------------------------------------------------


def test_constants_and_exports():
    assert RETENTION_CATEGORIES == ("ifeval", "mmlu_pro_non_math", "dev_math", "bfcl_tool_use")
    assert MIN_RELATIVE_RETENTION == 0.95
    assert RETENTION_SUITE_SIZES == {
        "ifeval": (150, 200),
        "mmlu_pro_non_math": (200, 250),
        "dev_math": (150, 150),
        "bfcl_tool_use": (150, 200),
    }
    assert set(RETENTION_PRIMARY_METRIC) == set(RETENTION_CATEGORIES)
    assert evaluation.RETENTION_BASELINE == "bf16"
    assert evaluation.RETENTION_CHECKPOINT_ORDER == ("bf16", "w3_ptq", "qad", "opd", "grpo")
    for name in ("evaluate_general_retention", "score_ifeval", "score_mmlu_pro", "score_dev_math", "score_bfcl"):
        assert name in evaluation.__all__
    # dev_math has the size of the frozen split.
    assert RETENTION_SUITE_SIZES["dev_math"] == (150, 150)


# ---------------------------------------------------------------------------
# Thinking mode
# ---------------------------------------------------------------------------


def test_split_thinking_response_on_and_off():
    on = split_thinking_response(think("The answer."), thinking=True)
    assert (on.response, on.mode_compliant, on.thinking) == ("The answer.", True, True)

    # Thinking on, but no thought channel, an unclosed thought, or a repeated marker: no response at all.
    for raw in ("The answer.", f"{THOUGHT_START}still thinking", think("a") + think("b")):
        bad = split_thinking_response(raw, thinking=True)
        assert bad.response is None and not bad.mode_compliant

    off = split_thinking_response("Plain reply.<turn|><eos>", thinking=False)
    assert (off.response, off.mode_compliant, off.thinking) == ("Plain reply.", True, False)

    # Thinking off, but the model thought anyway: flagged, and the answer is still scoreable.
    leaked = split_thinking_response(think("Plain reply."), thinking=False)
    assert leaked.response == "Plain reply." and not leaked.mode_compliant
    # A stray closer or an unclosed thought with thinking off has no scoreable answer.
    for raw in (f"{THOUGHT_START}never closed", f"oops {THOUGHT_END}"):
        broken = split_thinking_response(raw, thinking=False)
        assert not broken.mode_compliant
    assert split_thinking_response(f"{THOUGHT_START}never closed", thinking=False).response is None

    empty = split_thinking_response("  <turn|>", thinking=False)
    assert empty.response is None and not empty.mode_compliant


# ---------------------------------------------------------------------------
# 1. IFEval
# ---------------------------------------------------------------------------

IFEVAL_CASES = [
    ({"kind": "word_count", "relation": "at_least", "n": 3}, "one two three", "one two"),
    ({"kind": "word_count", "relation": "less_than", "n": 3}, "one two", "one two three"),
    ({"kind": "word_count", "relation": "exactly", "n": 2}, "don't stop", "one"),
    ({"kind": "sentence_count", "relation": "exactly", "n": 2}, "First one. Second one!", "Only one."),
    ({"kind": "sentence_count", "relation": "at_most", "n": 1}, "Just this?", "One. Two."),
    ({"kind": "paragraph_count", "relation": "exactly", "n": 3}, "a\n\nb\n \nc", "a\nb\nc"),
    ({"kind": "keywords_include", "keywords": ["alpha", "Beta"]}, "ALPHA and beta.", "alphabet and beta"),
    ({"kind": "keywords_include", "keywords": ["x1", "y2"], "match": "any"}, "has y2", "has neither"),
    ({"kind": "keywords_exclude", "keywords": ["forbidden"]}, "all clear", "This is Forbidden."),
    ({"kind": "keyword_frequency", "keyword": "cat", "relation": "exactly", "n": 2}, "cat, Cat, category", "cat"),
    ({"kind": "letter_case", "case": "lower"}, "all lower 123.", "Not lower"),
    ({"kind": "letter_case", "case": "upper"}, "ALL UPPER 123!", "NOT uPPER"),
    ({"kind": "capital_word_count", "relation": "at_least", "n": 2}, "This is VERY LOUD", "This is quiet"),
    ({"kind": "json_format"}, '```json\n{"a": [1, 2]}\n```', "{a: 1}"),
    ({"kind": "json_format"}, "[1, 2, 3]", "3"),
    ({"kind": "markdown_heading_count", "relation": "exactly", "n": 2}, "# One\ntext\n## Two", "# One\n#notaheading"),
    ({"kind": "markdown_heading_count", "relation": "exactly", "n": 1, "level": 2}, "# A\n## B", "# A\n### C"),
    ({"kind": "bullet_count", "relation": "exactly", "n": 3}, "* a\n- b\n  + c\ntext", "* a\n*b\n-"),
    ({"kind": "starts_with", "text": "Dear team"}, "  dear TEAM, hello", "Hello, dear team"),
    ({"kind": "starts_with", "text": "Dear", "case_sensitive": True}, "Dear all", "dear all"),
    ({"kind": "ends_with", "text": "Is there anything else?"}, "Done. Is there anything else?\n", "Is there anything else? No."),
    ({"kind": "no_commas"}, "no commas here", "one, two"),
    ({"kind": "wrapped_in_quotes"}, '"quoted text"', 'not "quoted" fully'),
]


@pytest.mark.parametrize("instruction, followed, violated", IFEVAL_CASES)
def test_ifeval_checkers(instruction, followed, violated):
    assert check_ifeval_instruction(followed, instruction) is True
    assert check_ifeval_instruction(violated, instruction) is False
    assert check_ifeval_instruction(None, instruction) is False


def test_ifeval_checker_registry_is_fully_exercised_and_fails_loud():
    assert {case[0]["kind"] for case in IFEVAL_CASES} == set(IFEVAL_CHECKERS)
    assert check_ifeval_instruction("", {"kind": "letter_case", "case": "lower"}) is False  # no letters
    with pytest.raises(ValueError, match="unknown IFEval instruction kind"):
        check_ifeval_instruction("text", {"kind": "rhymes"})
    for malformed in (
        {"kind": "word_count", "relation": "roughly", "n": 3},
        {"kind": "word_count", "relation": "at_least", "n": -1},
        {"kind": "word_count", "relation": "at_least", "n": True},
        {"kind": "keywords_include", "keywords": "alpha"},
        {"kind": "keywords_include", "keywords": []},
        {"kind": "keywords_include", "keywords": ["a"], "match": "most"},
        {"kind": "keyword_frequency", "keyword": " ", "relation": "exactly", "n": 1},
        {"kind": "letter_case", "case": "title"},
        {"kind": "markdown_heading_count", "relation": "exactly", "n": 1, "level": 7},
        {"kind": "starts_with", "text": ""},
    ):
        with pytest.raises(ValueError):
            check_ifeval_instruction("some text", malformed)
        with pytest.raises(ValueError):  # a bad specification is not hidden by a missing response
            check_ifeval_instruction(None, malformed)


def _ifeval_items(n_on: int, n_off: int):
    items = []
    for index in range(n_on + n_off):
        items.append(
            {
                "id": f"if-{index}",
                "thinking": index < n_on,
                "instructions": [
                    {"kind": "word_count", "relation": "at_least", "n": 2},
                    {"kind": "ends_with", "text": "done"},
                ],
            }
        )
    return items


def test_score_ifeval_reports_modes_separately():
    items = _ifeval_items(2, 2)
    completions = [
        think("all good and done"),            # on: correct, compliant
        "no thought channel but done",         # on: non-compliant -> no response -> wrong
        "plain reply that is done",            # off: correct, compliant
        {"text": think("thought anyway, not finished")},  # off: non-compliant, fails ends_with
    ]
    report = score_ifeval(items, completions, enforce_size=False)
    assert report["n"] == 4 and (report["n_thinking_on"], report["n_thinking_off"]) == (2, 2)
    assert report["ifeval_overall"] == 0.5
    assert report["ifeval_thinking_on"] == 0.5
    assert report["ifeval_thinking_off"] == 0.5
    assert report["thinking_mode_compliance"] == 0.5
    assert report["thinking_on_compliance"] == 0.5 and report["thinking_off_compliance"] == 0.5
    # 8 instructions; followed: 2 + 0 + 2 + 1 (word count holds, ending does not).
    assert report["ifeval_instruction_accuracy"] == 5 / 8
    assert [row["correct"] for row in report["items"]] == [True, False, True, False]

    # A mode can collapse while the overall number still looks acceptable.
    on_only = [think("all good and done"), think("also good and done"), "x", "y"]
    skewed = score_ifeval(items, on_only, enforce_size=False)
    assert (skewed["ifeval_thinking_on"], skewed["ifeval_thinking_off"], skewed["ifeval_overall"]) == (1.0, 0.0, 0.5)


def test_ifeval_split_and_size_validation():
    assert validate_ifeval_items(_ifeval_items(75, 75)) == {"thinking_on": 75, "thinking_off": 75}
    assert validate_ifeval_items(_ifeval_items(88, 87)) == {"thinking_on": 88, "thinking_off": 87}
    with pytest.raises(ValueError, match="50/50"):
        validate_ifeval_items(_ifeval_items(90, 80))
    with pytest.raises(ValueError, match="150-200"):
        validate_ifeval_items(_ifeval_items(70, 70))
    with pytest.raises(ValueError, match="150-200"):
        validate_ifeval_items(_ifeval_items(101, 100))
    missing_flag = _ifeval_items(1, 1)
    del missing_flag[0]["thinking"]
    with pytest.raises(ValueError, match="boolean 'thinking'"):
        validate_ifeval_items(missing_flag, enforce_size=False)
    no_instructions = _ifeval_items(1, 1)
    no_instructions[1]["instructions"] = []
    with pytest.raises(ValueError, match="no instructions"):
        validate_ifeval_items(no_instructions, enforce_size=False)

    items = _ifeval_items(1, 1)
    with pytest.raises(ValueError, match="2 items but 1 completions"):
        score_ifeval(items, ["x"], enforce_size=False)
    with pytest.raises(ValueError, match="not unique"):
        score_ifeval([items[0], dict(items[1], id=items[0]["id"])], ["x", "y"], enforce_size=False)
    with pytest.raises(TypeError):
        score_ifeval(items, "xy", enforce_size=False)
    with pytest.raises(TypeError, match="string 'text'"):
        score_ifeval(items, [{"completion": "x"}, "y"], enforce_size=False)


# ---------------------------------------------------------------------------
# 2. MMLU-Pro
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("C", "C"),
        ("(C)", "C"),
        ("C.", "C"),
        ("**J**", "J"),
        ("The answer is (B).", "B"),
        ("the ANSWER IS: D", "D"),
        ("I first thought the answer is A, but the answer is (E).", "E"),
        ("Answer: F", "F"),
        ("Final\nAnswer: **G**", "G"),
        ("So \\boxed{H}", "H"),
        ("So \\boxed{\\text{I}}", "I"),
        # Rejected: lowercase, no explicit form, beyond A-J, a word starting with a letter.
        ("the answer is c", None),
        ("Probably option C is best", None),
        ("The answer is K", None),
        ("The answer is Apple", None),
        ("Answer: Cats", None),
        ("", None),
        (None, None),
    ],
)
def test_extract_option_letter_is_strict(text, expected):
    assert extract_option_letter(text) == expected


def test_extract_option_letter_respects_option_count():
    assert extract_option_letter("The answer is (D).", num_options=4) == "D"
    assert extract_option_letter("The answer is (E).", num_options=4) is None
    for bad in (1, 11):
        with pytest.raises(ValueError):
            extract_option_letter("A", num_options=bad)


def _mmlu_item(index: int, answer: str = "B", category: str = "law", n_options: int = 10, **extra):
    return {
        "id": f"mm-{index}",
        "category": category,
        "question": "?",
        "options": [f"option {i}" for i in range(n_options)],
        "answer": answer,
        **extra,
    }


def test_score_mmlu_pro_exact_match_after_thought_closer():
    items = [
        _mmlu_item(0, "B"),
        _mmlu_item(1, "C", category="Biology"),
        _mmlu_item(2, "A", category="biology"),
        _mmlu_item(3, "D", n_options=4),
        _mmlu_item(4, "E", thinking=False),
        _mmlu_item(5, "B"),
    ]
    completions = [
        think("The answer is (B)."),                               # correct
        think("The answer is (D)."),                               # valid, wrong
        think("It could be A or B."),                              # no valid extraction
        think("The answer is (E)."),                               # letter outside the 4 options
        "Answer: E",                                               # thinking off, correct
        f"{THOUGHT_START}The answer is (B). I never close this",   # letter only inside the thought
    ]
    report = score_mmlu_pro(items, completions, enforce_size=False)
    assert [row["correct"] for row in report["items"]] == [True, False, False, False, True, False]
    assert [row["predicted"] for row in report["items"]] == ["B", "D", None, None, "E", None]
    assert report["accuracy"] == pytest.approx(2 / 6)
    assert report["valid_format_rate"] == pytest.approx(3 / 6)
    assert report["thinking_mode_compliance"] == pytest.approx(5 / 6)
    assert report["accuracy_by_subject"] == {"biology": 0.0, "law": pytest.approx(2 / 4)}


def test_mmlu_pro_math_categories_are_refused():
    assert_non_math_mmlu_pro([_mmlu_item(0), _mmlu_item(1, category="physics")])
    for category in ("math", "Math", " mathematics "):
        with pytest.raises(ValueError, match="math category"):
            assert_non_math_mmlu_pro([_mmlu_item(0), _mmlu_item(1, category=category)])
        with pytest.raises(ValueError, match="math category"):
            score_mmlu_pro([_mmlu_item(0, category=category)], [think("B")], enforce_size=False)
    with pytest.raises(ValueError, match="no category"):
        assert_non_math_mmlu_pro([{"id": "x", "options": ["a", "b"], "answer": "A"}])

    with pytest.raises(ValueError, match="outside its options"):
        score_mmlu_pro([_mmlu_item(0, "E", n_options=4)], [think("E")], enforce_size=False)
    with pytest.raises(ValueError, match="2 to 10 options"):
        score_mmlu_pro([_mmlu_item(0, "A", n_options=1)], [think("A")], enforce_size=False)
    with pytest.raises(ValueError, match="200-250"):
        score_mmlu_pro([_mmlu_item(i) for i in range(199)], [think("B")] * 199)
    full = score_mmlu_pro([_mmlu_item(i) for i in range(200)], [think("B")] * 200)
    assert full["accuracy"] == 1.0 and full["n"] == 200


# ---------------------------------------------------------------------------
# 3. dev_math
# ---------------------------------------------------------------------------


def test_score_dev_math_accuracy_format_and_token_cost():
    items = [{"id": f"dm-{i}", "answer": answer} for i, answer in enumerate(["1/2", "42", "7", "3", "5"])]
    completions = [
        {"text": think("So \\boxed{0.5}"), "num_tokens": 100},                     # correct by value
        {"text": think("So \\boxed{41}"), "num_tokens": 300},                      # valid, wrong
        {"text": think("The answer is 7"), "num_tokens": 50},                      # no boxed answer
        {"text": "\\boxed{3}", "num_tokens": 20},                                   # boxed, but no thinking format
        {"text": f"{THOUGHT_START}\\boxed{{5}} and on and on", "num_tokens": 530},  # boxed only inside the thought
    ]
    report = score_dev_math(items, completions, enforce_size=False)
    assert [row["correct"] for row in report["items"]] == [True, False, False, False, False]
    assert [row["valid_format"] for row in report["items"]] == [True, True, False, False, False]
    assert report["accuracy"] == 0.2
    assert report["valid_format_rate"] == 0.4
    assert report["thinking_mode_compliance"] == 0.6
    assert report["tokens_per_correct"] == 1000.0  # all tokens of all completions over one correct
    assert report["mean_tokens"] == 200.0

    none_correct = score_dev_math(items[1:3], completions[1:3], enforce_size=False)
    assert none_correct["accuracy"] == 0.0 and math.isinf(none_correct["tokens_per_correct"])

    with pytest.raises(ValueError, match="no num_tokens"):
        score_dev_math(items[:1], [think("\\boxed{0.5}")], enforce_size=False)
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="non-negative integer"):
            score_dev_math(items[:1], [{"text": "x", "num_tokens": bad}], enforce_size=False)
    with pytest.raises(ValueError, match="no gold answer"):
        score_dev_math([{"id": "x", "answer": " "}], [{"text": "x", "num_tokens": 1}], enforce_size=False)
    with pytest.raises(ValueError, match="needs 150 items"):
        score_dev_math(items, completions)


# ---------------------------------------------------------------------------
# 4. BFCL tool use
# ---------------------------------------------------------------------------


def test_parse_native_tool_call_as_the_template_renders_it():
    # The exact rendering pinned by tests/cpu/config/test_gemma4_effort_template.py.
    parsed = parse_gemma4_tool_calls(call("run_code", f"code:{Q}print(1){Q},language:{Q}python{Q}"))
    assert parsed.calls == (ToolCall("run_code", {"code": "print(1)", "language": "python"}),)
    assert parsed.native_format and not parsed.used_json_fallback and not parsed.malformed

    body = (
        f"count:3,ratio:-2.5e1,flag:true,off:false,nothing:null,"
        f"nested:{{inner:{Q}a, b{Q},deep:{{k:[1,2,{Q}x}}y{Q}]}}}},empty:{{}},items:[],{Q}quoted key{Q}:1"
    )
    rich = parse_gemma4_tool_calls(call("tool.name-v2", body) + "<|tool_response>")
    assert rich.native_format and not rich.malformed
    assert rich.calls[0].name == "tool.name-v2"
    assert rich.calls[0].arguments == {
        "count": 3,
        "ratio": -25.0,
        "flag": True,
        "off": False,
        "nothing": None,
        "nested": {"inner": "a, b", "deep": {"k": [1, 2, "x}y"]}},
        "empty": {},
        "items": [],
        "quoted key": 1,
    }
    assert type(rich.calls[0].arguments["count"]) is int and type(rich.calls[0].arguments["ratio"]) is float

    no_arguments = parse_gemma4_tool_calls(call("ping", ""))
    assert no_arguments.calls == (ToolCall("ping", {}),) and no_arguments.native_format

    two = parse_gemma4_tool_calls(call("a", "x:1") + "\n" + call("b", f"y:{Q}z{Q}"))
    assert [c.name for c in two.calls] == ["a", "b"] and two.native_format


def test_parse_tool_call_deviations_and_malformed_blocks():
    # Readable, but not the template's rendering: JSON quotes or an undelimited word.
    for body in ('city:"Paris"', "city:Paris", '"city":"Paris"'):
        lenient = parse_gemma4_tool_calls(call("weather", body))
        assert lenient.calls == (ToolCall("weather", {"city": "Paris"}),)
        assert not lenient.native_format and not lenient.malformed

    malformed_cases = [
        "<|tool_call>call:weather{city:1}",                       # no closer
        "call:weather{city:1}<tool_call|>",                       # no opener
        "<|tool_call>weather{city:1}<tool_call|>",                # no call: prefix
        "<|tool_call>call:weather<tool_call|>",                   # no argument object
        call("weather", "city:"),                                 # missing value
        call("weather", "city 1"),                                # missing colon
        call("weather", "a:1,a:2"),                               # duplicate key
        call("weather", f"city:{Q}Paris"),                        # unterminated string
        call("weather", "a:[1,2"),                                # unterminated list
        call("weather", "a:1") + " trailing }<tool_call|>",       # unbalanced markers
        "<|tool_call>call:weather{a:1} extra<tool_call|>",        # text after the object
    ]
    for text in malformed_cases:
        parsed = parse_gemma4_tool_calls(text)
        assert parsed.malformed and not parsed.native_format, text

    # A good block next to a broken one keeps the good call but is not structurally compliant.
    mixed = parse_gemma4_tool_calls(call("a", "x:1") + "<|tool_call>call:b{<tool_call|>")
    assert [c.name for c in mixed.calls] == ["a"] and mixed.malformed and not mixed.native_format

    for empty in (None, "", "Just a sentence, no call."):
        parsed = parse_gemma4_tool_calls(empty)
        assert parsed.calls == () and not parsed.malformed and not parsed.native_format


def test_json_fallback_forms():
    forms = [
        '{"name": "weather", "arguments": {"city": "Paris", "days": 2}}',
        '```json\n{"name": "weather", "parameters": {"city": "Paris", "days": 2}}\n```',
        '<tool_call>{"name": "weather", "arguments": {"city": "Paris", "days": 2}}</tool_call>',
        '{"function": {"name": "weather", "arguments": "{\\"city\\": \\"Paris\\", \\"days\\": 2}"}}',
        '[{"name": "weather", "arguments": {"city": "Paris", "days": 2}}]',
    ]
    for text in forms:
        parsed = parse_gemma4_tool_calls(text)
        assert parsed.calls == (ToolCall("weather", {"city": "Paris", "days": 2}),), text
        assert parsed.used_json_fallback and not parsed.native_format and not parsed.malformed
    assert parse_gemma4_tool_calls('{"name": "ping"}').calls == (ToolCall("ping", {}),)

    # JSON that is not a call, and JSON buried in prose, are not calls.
    for text in ('{"city": "Paris"}', '{"name": 3, "arguments": {}}', '{"name": "w", "arguments": [1]}',
                 'Sure: {"name": "weather", "arguments": {}}', "[]", '[{"name": "a"}, 5]'):
        parsed = parse_gemma4_tool_calls(text)
        assert parsed.calls == () and not parsed.used_json_fallback, text


def test_canonical_argument_equality():
    same = [
        ({"a": 1, "b": {"c": 2, "d": [1, 2]}}, {"b": {"d": [1, 2], "c": 2}, "a": 1}),  # key order
        (3, 3.0),
        (1000, 1e3),
        (0.1, 0.1),
        ("  New   York ", "new york"),
        ([1, "A"], (1.0, "a")),
        (None, None),
    ]
    for left, right in same:
        assert canonicalize_argument(left) == canonicalize_argument(right), (left, right)
    different = [
        (1, True),
        (0, False),
        (3, "3"),
        (None, "null"),
        ([1, 2], [2, 1]),
        ({"a": 1}, {"a": 1, "b": None}),
        (0.1, 0.2),
        ("new york", "newyork"),
    ]
    for left, right in different:
        assert canonicalize_argument(left) != canonicalize_argument(right), (left, right)
    assert canonicalize_argument(2.5) == ("num", Fraction(5, 2))
    assert canonicalize_argument(float("inf")) != canonicalize_argument(float("-inf"))
    with pytest.raises(TypeError):
        canonicalize_argument({1, 2})


def test_tool_call_matching_alternatives_optional_and_order():
    expected = {
        "name": "weather",
        "arguments": {"city": "Paris", "days": 3, "units": "metric"},
        "alternatives": {"city": ["Paris, France"]},
        "optional": ["units"],
    }
    assert tool_call_matches(ToolCall("weather", {"days": 3.0, "city": "paris", "units": "Metric"}), expected)
    assert tool_call_matches(ToolCall("weather", {"city": "Paris, France", "days": 3}), expected)  # optional omitted
    assert not tool_call_matches(ToolCall("forecast", {"city": "Paris", "days": 3}), expected)      # wrong name
    assert not tool_call_matches(ToolCall("weather", {"city": "Paris"}), expected)                  # required missing
    assert not tool_call_matches(ToolCall("weather", {"city": "Lyon", "days": 3}), expected)        # wrong value
    assert not tool_call_matches(ToolCall("weather", {"city": "Paris", "days": "3"}), expected)     # string for number
    assert not tool_call_matches(ToolCall("weather", {"city": "Paris", "days": 3, "units": "imperial"}), expected)
    assert not tool_call_matches(ToolCall("weather", {"city": "Paris", "days": 3, "lang": "fr"}), expected)  # extra
    with pytest.raises(ValueError, match="missing from 'arguments'"):
        tool_call_matches(ToolCall("weather", {}), {"name": "weather", "arguments": {}, "optional": ["x"]})

    a = {"name": "f", "arguments": {"x": 1}}
    b = {"name": "f", "arguments": {"x": 2}}
    c1, c2 = ToolCall("f", {"x": 1}), ToolCall("f", {"x": 2})
    assert tool_calls_match([c2, c1], [a, b])          # parallel calls in any order
    assert not tool_calls_match([c1, c1], [a, b])      # one-to-one, not "each expected has some match"
    assert not tool_calls_match([c1], [a, b]) and not tool_calls_match([c1, c2, c1], [a, b])
    assert tool_calls_match([], [])
    # Backtracking: the first call fits both expectations, the second only the stricter one.
    loose = {"name": "f", "arguments": {"x": 1}, "alternatives": {"x": [2]}}
    assert tool_calls_match([c1, c2], [loose, a]) and tool_calls_match([c2, c1], [a, loose])


def test_score_bfcl_accuracy_structure_and_irrelevance():
    weather = {"name": "weather", "arguments": {"city": "Paris", "days": 2}}
    items = [
        {"id": "b0", "expected_calls": [weather]},
        {"id": "b1", "expected_calls": [weather]},
        {"id": "b2", "expected_calls": [weather]},
        {"id": "b3", "expected_calls": [weather], "thinking": False},
        {"id": "b4", "expected_calls": []},
        {"id": "b5", "expected_calls": []},
        {"id": "b6", "expected_calls": [weather]},
        {"id": "b7", "expected_calls": []},
    ]
    good = call("weather", f"days:2.0,city:{Q}paris{Q}")
    completions = [
        think(good + "<|tool_response>"),                                    # native, correct
        think('{"name": "weather", "arguments": {"days": 2, "city": "Paris"}}'),  # JSON fallback, correct
        think(call("weather", f"city:{Q}Lyon{Q},days:2")),                  # native, wrong value
        good,                                                                # thinking off, native, correct
        think("I cannot help with that using these tools."),                # irrelevance, correct
        think(call("weather", f"city:{Q}Paris{Q},days:2")),                 # irrelevance, but it called
        good,                                                                # thinking on without a thought channel
        think("No tool fits. <|tool_call>call:weather{"),                   # irrelevance with a broken fragment
    ]
    report = score_bfcl(items, completions, enforce_size=False)
    assert [row["correct"] for row in report["items"]] == [True, True, False, True, True, False, False, False]
    assert [row["structural_format"] for row in report["items"]] == [True, False, True, True, True, False, False, False]
    assert (report["n_call_items"], report["n_irrelevance_items"]) == (5, 3)
    assert report["accuracy"] == pytest.approx(4 / 8)
    assert report["call_accuracy"] == pytest.approx(3 / 5)
    assert report["irrelevance_accuracy"] == pytest.approx(1 / 3)
    assert report["structural_format_rate"] == pytest.approx(4 / 8)
    assert report["json_fallback_rate"] == pytest.approx(1 / 8)
    assert report["thinking_mode_compliance"] == pytest.approx(7 / 8)

    with pytest.raises(ValueError, match="expected_calls"):
        score_bfcl([{"id": "x"}], ["y"], enforce_size=False)
    with pytest.raises(ValueError, match="150-200"):
        score_bfcl(items, completions)


# ---------------------------------------------------------------------------
# 5. Suite and retention
# ---------------------------------------------------------------------------


def _reports(**accuracies):
    """{category: bare accuracy}, defaulting every category to 0.80."""
    return {category: accuracies.get(category, 0.80) for category in RETENTION_CATEGORIES}


def test_retention_flags_a_single_category_hidden_by_the_mean():
    reports = {
        "bf16": _reports(),
        # Three categories improve and one drops to 90% of baseline: the mean stays above 0.95.
        "w3_ptq": _reports(ifeval=0.88, mmlu_pro_non_math=0.88, dev_math=0.88, bfcl_tool_use=0.72),
        "qad": _reports(ifeval=0.77, mmlu_pro_non_math=0.80, dev_math=0.84, bfcl_tool_use=0.78),
    }
    result = evaluate_general_retention(reports)
    assert result["baseline"] == "bf16" and result["min_relative_retention"] == 0.95
    assert list(result["arms"]) == ["bf16", "w3_ptq", "qad"]

    ptq = result["arms"]["w3_ptq"]
    assert ptq["mean_relative_retention"] == pytest.approx((1.1 + 1.1 + 1.1 + 0.9) / 4)
    assert ptq["mean_relative_retention"] > 0.95                      # the aggregate would have passed
    assert ptq["flagged_categories"] == ["bfcl_tool_use"]
    assert not ptq["passes"] and not result["passes"]
    assert ptq["worst_category"] == "bfcl_tool_use"
    assert ptq["min_relative_retention"] == pytest.approx(0.9)
    entry = ptq["categories"]["bfcl_tool_use"]
    assert entry["relative_retention"] == pytest.approx(0.72 / 0.80)
    assert (entry["accuracy"], entry["baseline_accuracy"]) == (0.72, 0.80)
    assert entry["flagged"] and entry["reason"] == "below_min_relative_retention"
    assert entry["metric"] == "accuracy" and ptq["categories"]["ifeval"]["metric"] == "ifeval_overall"

    qad = result["arms"]["qad"]
    assert qad["passes"] and qad["flagged_categories"] == []
    assert qad["categories"]["ifeval"]["relative_retention"] == pytest.approx(0.9625)

    assert result["flags"] == [
        {
            "checkpoint": "w3_ptq",
            "category": "bfcl_tool_use",
            "accuracy": 0.72,
            "baseline_accuracy": 0.80,
            "relative_retention": pytest.approx(0.9),
            "reason": "below_min_relative_retention",
        }
    ]
    base = result["arms"]["bf16"]
    assert base["is_baseline"] and base["passes"]
    assert all(entry["relative_retention"] == 1.0 for entry in base["categories"].values())
    assert "mean is a diagnostic only" in result["decision_rule"]


def test_retention_boundary_is_strict_and_configurable():
    # Exact binary fractions, so the boundary is not blurred by rounding: 0.4375 / 0.5 = 0.875.
    reports = {"bf16": _reports(dev_math=0.5), "opd": _reports(dev_math=0.4375)}
    at_floor = evaluate_general_retention(reports, min_relative_retention=0.875)
    assert at_floor["arms"]["opd"]["categories"]["dev_math"]["relative_retention"] == 0.875
    assert at_floor["passes"]  # equal to the floor is not below it
    below = evaluate_general_retention(reports, min_relative_retention=0.90)
    assert below["arms"]["opd"]["flagged_categories"] == ["dev_math"]
    default = evaluate_general_retention(reports)
    assert default["arms"]["opd"]["flagged_categories"] == ["dev_math"]
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            evaluate_general_retention(reports, min_relative_retention=bad)


def test_retention_zero_baseline_missing_category_and_bad_values_fail_closed():
    zero = evaluate_general_retention({"bf16": _reports(bfcl_tool_use=0.0), "grpo": _reports(bfcl_tool_use=0.0)})
    entry = zero["arms"]["grpo"]["categories"]["bfcl_tool_use"]
    assert math.isnan(entry["relative_retention"]) and entry["flagged"]
    assert entry["reason"] == "baseline_accuracy_is_zero"
    assert not zero["passes"]
    assert zero["arms"]["grpo"]["mean_relative_retention"] == pytest.approx(1.0)  # over the three defined ratios

    incomplete = {"bf16": _reports(), "qad": {k: v for k, v in _reports().items() if k != "ifeval"}}
    with pytest.raises(ValueError, match="never skipped"):
        evaluate_general_retention(incomplete)
    with pytest.raises(ValueError, match="baseline checkpoint 'bf16' is missing"):
        evaluate_general_retention({"qad": _reports()})
    for bad in (1.2, -0.1, float("nan"), None, "0.8", True):
        with pytest.raises(ValueError):
            evaluate_general_retention({"bf16": _reports(), "qad": _reports(dev_math=bad)})
    with pytest.raises(ValueError, match="unknown or empty categories"):
        evaluate_general_retention({"bf16": _reports()}, categories=("ifeval", "trivia"))

    # A subset of categories can be requested explicitly; it is never inferred.
    subset = evaluate_general_retention(incomplete, categories=("dev_math", "bfcl_tool_use"))
    assert subset["categories"] == ["dev_math", "bfcl_tool_use"] and subset["passes"]


def test_retention_orders_pipeline_checkpoints_and_reports_sub_metrics():
    def ifeval(overall, on, off):
        return {"ifeval_overall": overall, "ifeval_thinking_on": on, "ifeval_thinking_off": off}

    base = dict(_reports(), ifeval=ifeval(0.80, 0.80, 0.80))
    arm = dict(_reports(), ifeval=ifeval(0.78, 0.90, 0.66))  # the overall holds, thinking-off does not
    result = evaluate_general_retention({"grpo": arm, "extra_arm": base, "bf16": base, "opd": base})
    assert list(result["arms"]) == ["bf16", "opd", "grpo", "extra_arm"]

    entry = result["arms"]["grpo"]["categories"]["ifeval"]
    assert entry["relative_retention"] == pytest.approx(0.975) and not entry["flagged"]
    assert entry["sub_metrics"]["ifeval_thinking_off"]["relative_retention"] == pytest.approx(0.825)
    assert entry["sub_metrics"]["ifeval_thinking_on"]["relative_retention"] == pytest.approx(1.125)
    assert result["passes"]  # sub-metrics warn, the four categories decide
    assert result["sub_metric_warnings"] == [
        {
            "checkpoint": "grpo",
            "category": "ifeval",
            "metric": "ifeval_thinking_off",
            "relative_retention": pytest.approx(0.825),
            "reason": "below_min_relative_retention",
        }
    ]


def test_score_retention_suite_end_to_end():
    weather = {"name": "weather", "arguments": {"city": "Paris"}}
    items = {
        "ifeval": _ifeval_items(1, 1),
        "mmlu_pro_non_math": [_mmlu_item(0, "B"), _mmlu_item(1, "C")],
        "dev_math": [{"id": "d0", "answer": "4"}, {"id": "d1", "answer": "9"}],
        "bfcl_tool_use": [{"id": "t0", "expected_calls": [weather]}, {"id": "t1", "expected_calls": []}],
    }
    native = call("weather", f"city:{Q}Paris{Q}")
    bf16 = {
        "ifeval": [think("this is done"), "this is done"],
        "mmlu_pro_non_math": [think("The answer is (B)."), think("The answer is (C).")],
        "dev_math": [{"text": think("\\boxed{4}"), "num_tokens": 10}, {"text": think("\\boxed{9}"), "num_tokens": 30}],
        "bfcl_tool_use": [think(native), think("No tool applies.")],
    }
    w3 = {
        "ifeval": [think("this is done"), "this is done"],
        "mmlu_pro_non_math": [think("The answer is (B)."), think("The answer is (C).")],
        "dev_math": [{"text": think("\\boxed{4}"), "num_tokens": 10}, {"text": think("\\boxed{8}"), "num_tokens": 90}],
        "bfcl_tool_use": [think(native), think("No tool applies.")],
    }
    reports = {
        "bf16": score_retention_suite(items, bf16, enforce_size=False),
        "w3_ptq": score_retention_suite(items, w3, enforce_size=False),
    }
    assert set(reports["bf16"]) == set(RETENTION_CATEGORIES)
    assert reports["bf16"]["dev_math"]["tokens_per_correct"] == 20.0
    assert reports["w3_ptq"]["dev_math"]["tokens_per_correct"] == 100.0

    result = evaluate_general_retention(reports)
    arm = result["arms"]["w3_ptq"]
    assert arm["flagged_categories"] == ["dev_math"]
    assert arm["categories"]["dev_math"]["relative_retention"] == 0.5
    assert [arm["categories"][c]["relative_retention"] for c in ("ifeval", "mmlu_pro_non_math", "bfcl_tool_use")] == [
        1.0,
        1.0,
        1.0,
    ]
    assert arm["mean_relative_retention"] == 0.875 and not arm["passes"]

    with pytest.raises(ValueError, match="missing category 'bfcl_tool_use'"):
        score_retention_suite({k: v for k, v in items.items() if k != "bfcl_tool_use"}, bf16, enforce_size=False)
    with pytest.raises(ValueError, match="needs 150-200 items"):
        score_retention_suite(items, bf16)  # sizes are enforced by default
