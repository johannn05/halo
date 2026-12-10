"""CPU tests of the non-math pool builder and of the mixer's handling of rows in Halo's schema."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from evaluation.gemma4_tokenizer import GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION, LocalGemma4Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_training_pools as pools  # noqa: E402
import token_balanced_mix as mixer  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current stock price of a company",
            "parameters": {
                "type": "object",
                "properties": {"company": {"type": "string", "description": "The name of the company"}},
                "required": ["company"],
            },
        },
    }
]


def _dialogue(*turns, tools=TOOLS):
    conversations = [{"from": speaker, "value": value} for speaker, value in turns]
    return {"conversations": conversations, "tools": json.dumps(tools)}


def _call(name="get_stock_price", **arguments):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


def _reply(name="get_stock_price", **content):
    return "<tool_response>\n" + json.dumps({"name": name, "content": content}) + "\n</tool_response>"


GOOD = _dialogue(
    ("system", "You are a function calling AI model. <tools>...</tools>"),
    ("human", "What is Apple's stock price?"),
    ("gpt", _call(company="Apple")),
    ("tool", _reply(stock_price="$150.75")),
    ("gpt", "Apple is at $150.75."),
    ("human", "And Microsoft?"),
    ("gpt", _call(company="Microsoft")),
    ("tool", _reply(stock_price="$210.22")),
    ("gpt", "Microsoft is at $210.22."),
)


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return LocalGemma4Tokenizer.from_pretrained(GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION, local_files_only=True)
    except Exception:
        pytest.skip("google/gemma-4-E4B-it's tokenizer files are not in the local cache")


def test_sources_are_pinned_public_and_permissively_licensed():
    assert set(pools.SOURCES) == {"instruction_following", "general_qa", "tool_calling"}
    for spec in pools.SOURCES.values():
        assert len(spec["revision"]) == 40 and int(spec["revision"], 16) >= 0   # a full commit hash, not a branch
        assert spec["license"] in ("odc-by", "mit", "apache-2.0") and spec["files"]
    assert pools.SOURCES["tool_calling"]["repo_id"] == "NousResearch/hermes-function-calling-v1"


def test_a_tool_dialogue_becomes_halo_schema_messages():
    converted, reason = pools.convert_tool_dialogue(GOOD)
    assert reason == "" and converted["tools"] == TOOLS
    messages = converted["messages"]
    assert [message["role"] for message in messages] == [
        "user", "assistant", "tool", "assistant", "user", "assistant", "tool", "assistant"
    ]                                                                         # the source's system prompt is dropped
    first_call = messages[1]["tool_calls"][0]
    assert first_call == {
        "type": "function", "id": "call_0", "function": {"name": "get_stock_price", "arguments": {"company": "Apple"}}
    }                                                                         # a mapping, as Gemma's template needs
    assert messages[2] == {
        "role": "tool", "tool_call_id": "call_0", "name": "get_stock_price", "content": '{"stock_price": "$150.75"}'
    }
    assert messages[5]["tool_calls"][0]["id"] == "call_1" and messages[-1]["content"] == "Microsoft is at $210.22."


@pytest.mark.parametrize(
    "dialogue, reason",
    [
        (_dialogue(("human", "Hi"), ("gpt", "Hello.")), "no tool is called"),
        (_dialogue(("human", "Price?"), ("gpt", _call(company="Apple"))), "ends on an unanswered call"),
        (
            _dialogue(("human", "Price?"), ("gpt", _call(company="Apple")), ("tool", _reply(price=1))),
            "end on an answer",
        ),
        (
            _dialogue(("human", "Price?"), ("gpt", _call("get_weather", city="Paris")), ("tool", "x"), ("gpt", "Ok.")),
            "undeclared tool",
        ),
        (
            _dialogue(("human", "Price?"), ("gpt", "<tool_call>\n{name: get_stock_price\n</tool_call>")),
            "not a JSON object",
        ),
        (
            _dialogue(("human", "Price?"), ("gpt", _call(company="Apple")), ("tool", "no block"), ("gpt", "Ok.")),
            "replies do not match",
        ),
        (
            _dialogue(("human", "Price?"), ("gpt", _call(company="Apple")), ("human", "Hello?"), ("gpt", "Ok.")),
            "interrupts a tool call",
        ),
        (_dialogue(("human", "Price?"), ("gpt", "Sure."), tools=[]), "no tools declared"),
    ],
)
def test_dialogues_that_cannot_be_converted_say_why(dialogue, reason):
    converted, why = pools.convert_tool_dialogue(dialogue)
    assert converted is None and reason in why


def test_converted_tool_rows_render_native_calls_and_pass_the_mask_check(tokenizer):
    converted, _ = pools.convert_tool_dialogue(GOOD)
    row = {"id": "tool_calling/x", "thinking": True, **converted}
    validate = mixer.make_rendered_tool_validator(tokenizer)
    validate(row)                                                             # raises on any violation
    text = tokenizer.decode(mixer.render_row(tokenizer, row))
    assert text.count('<|tool_call>call:get_stock_price{company:<|"|>') == 2
    assert text.count("<|tool_response>response:get_stock_price{") == 2 and "Microsoft is at $210.22.<turn|>" in text
    # What the loss supervises: both calls and both answers, not the tool replies and not the user turns.
    tokens = mixer.Gemma4MaskTokens.from_tokenizer(tokenizer)
    ids = mixer.render_row(tokenizer, row)
    labels = mixer.build_gemma4_multiturn_assistant_mask(ids, tokens)
    supervised = tokenizer.decode([token for token, label in zip(ids, labels) if label != mixer.IGNORE_INDEX])
    assert "call:get_stock_price" in supervised and "Apple is at $150.75." in supervised
    assert "$210.22" in supervised and "stock_price:" not in supervised and "And Microsoft?" not in supervised
    assert mixer.make_tokenizer_counter(tokenizer)(row) == sum(label != mixer.IGNORE_INDEX for label in labels)

    for broken, message in (
        ({**row, "tools": []}, "declares no tools"),
        ({**row, "thinking": None}, "does not say whether thinking is on"),
        ({**row, "messages": row["messages"][:2]}, "tool"),
    ):
        with pytest.raises(Exception, match=message):
            validate(broken)


def test_pools_are_sampled_deterministically_and_math_like_qa_is_left_out():
    rows = [{"id": f"general_qa/{index}"} for index in range(50)]
    first, again = pools.sample(rows, 10, seed=3), pools.sample(list(reversed(rows)), 10, seed=3)
    assert first == again and len(first) == 10 and first != pools.sample(rows, 10, seed=4)
    assert pools.MATH_LIKE.search("Please solve for x in the equation") and pools.MATH_LIKE.search("$x^2 + 1$")
    assert not pools.MATH_LIKE.search("Tell me about the history of jazz in New Orleans.")


def _mix_rows(category, count, tokens, **extra):
    words = " ".join(["word"] * tokens)
    return [
        {
            "id": f"{category}/{index}",
            "messages": [{"role": "user", "content": f"{category} question {index}"},
                         {"role": "assistant", "content": words}],
            "thinking": True,
            **extra,
        }
        for index in range(count)
    ]


def test_mixer_reaches_75_25_without_a_thinking_split_and_with_a_tool_validator():
    rows = {
        "math": _mix_rows("math", 400, 300),
        "instruction_following": _mix_rows("instruction_following", 400, 60),
        "general_qa": _mix_rows("general_qa", 400, 50),
        "tool_calling": _mix_rows("tool_calling", 400, 40, tools=[{"type": "function"}]),
    }
    shares = {"math": 0.75, "instruction_following": 0.10, "general_qa": 0.08, "tool_calling": 0.07}
    seen: Counter = Counter()

    def validator(row):
        seen[row["id"].split("/")[0]] += 1

    with pytest.raises(ValueError):                                           # the text check finds no native call
        mixer.build_mix(rows, mixer.count_supervised_tokens_whitespace, shares=shares, thinking_split=False)
    with pytest.raises(ValueError):                                           # all rows think: no 50/50 split
        mixer.build_mix(
            rows, mixer.count_supervised_tokens_whitespace, shares=shares, tool_row_validator=lambda row: None
        )
    selected, manifest = mixer.build_mix(
        rows, mixer.count_supervised_tokens_whitespace, shares=shares, thinking_split=False,
        tool_row_validator=validator,
    )
    balance = manifest["balance"]["categories"]
    assert abs(balance["math"]["share"] - 0.75) <= 0.01
    non_math = sum(balance[name]["share"] for name in ("instruction_following", "general_qa", "tool_calling"))
    assert abs(non_math - 0.25) <= 0.01
    assert manifest["instruction_following_thinking_split"] is False
    assert manifest["tool_rows_validated"] == "rendered tokens" and seen == {"tool_calling": 400}
    assert len({row["id"] for row in selected}) == len(selected)


def test_half_of_a_category_is_marked_thinking_off_by_seed_and_row_id():
    rows = _mix_rows("general_qa", 101, 20)
    marked = mixer.assign_thinking(rows, off_fraction=0.5, seed=7)
    off = {row["id"] for row in marked if not row["thinking"]}
    assert len(off) == round(0.5 * 101) and [row["id"] for row in marked] == [row["id"] for row in rows]
    # The same rows whatever order they arrive in, and other rows for another seed.
    assert {r["id"] for r in mixer.assign_thinking(rows[::-1], off_fraction=0.5, seed=7) if not r["thinking"]} == off
    assert {r["id"] for r in mixer.assign_thinking(rows, off_fraction=0.5, seed=8) if not r["thinking"]} != off
    assert all(row["thinking"] for row in mixer.assign_thinking(rows, off_fraction=0.0, seed=7))
    reasoned = [{**rows[0], "messages": [*rows[0]["messages"][:-1],
                                         {**rows[0]["messages"][-1], "reasoning_content": "thinking"}]}]
    with pytest.raises(ValueError, match="cannot be a thinking-off row"):
        mixer.assign_thinking(reasoned, off_fraction=1.0, seed=7)
    with pytest.raises(ValueError):
        mixer.assign_thinking(rows, off_fraction=1.5)

    assert mixer.split_categories(True) == ("instruction_following",) and mixer.split_categories(False) == ()
    assert mixer.split_categories(["instruction_following", "general_qa"]) == ("instruction_following", "general_qa")
    with pytest.raises(ValueError, match="unknown categories"):
        mixer.split_categories(["poetry"])


def test_mixer_selects_two_categories_half_thinking_on_half_off():
    rows = {
        "math": _mix_rows("math", 400, 300),
        "instruction_following": mixer.assign_thinking(_mix_rows("instruction_following", 400, 60), seed=3),
        "general_qa": mixer.assign_thinking(_mix_rows("general_qa", 400, 50), seed=3),
        "tool_calling": _mix_rows("tool_calling", 400, 40, tools=[{"type": "function"}]),
    }
    shares = {"math": 0.75, "instruction_following": 0.10, "general_qa": 0.08, "tool_calling": 0.07}
    split = ("instruction_following", "general_qa")
    selected, manifest = mixer.build_mix(
        rows, mixer.count_supervised_tokens_whitespace, shares=shares, thinking_split=split,
        tool_row_validator=lambda row: None,
    )
    balance = manifest["balance"]["categories"]
    assert abs(balance["math"]["share"] - 0.75) <= 0.01 and manifest["thinking_split_categories"] == list(split)
    for category in split:
        assert abs(balance[category]["thinking_on_token_fraction"] - 0.5) <= 0.05
        chosen = [row for row in selected if row["id"].startswith(category)]
        assert 0.4 <= sum(not row["thinking"] for row in chosen) / len(chosen) <= 0.6
    assert all(row["thinking"] for row in selected if row["id"].startswith(("math", "tool_calling")))
    # A split category whose rows all think has no thinking-off half to select from.
    with pytest.raises(mixer.InsufficientTokensError):
        mixer.build_mix(
            {**rows, "general_qa": _mix_rows("general_qa", 400, 50)}, mixer.count_supervised_tokens_whitespace,
            shares=shares, thinking_split=split, tool_row_validator=lambda row: None,
        )


# ---------------------------------------------------------------------------
# The file Halo reads, and the tracked manifest of mix_75_25_v2
# ---------------------------------------------------------------------------


def test_rows_stored_for_halo_render_exactly_as_they_were_selected(tokenizer):
    import finalize_training_mix as finalize  # noqa: PLC0415

    converted, _ = pools.convert_tool_dialogue(GOOD)
    tool_row = {"id": "tool_calling/x", "thinking": True, "source": "s", **converted}
    math_row = {
        "id": "train_math/7/s0",
        "thinking": True,
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "It is 4.", "reasoning_content": "Adding two and two."},
        ],
    }
    for row, category in ((tool_row, "tool_calling"), (math_row, "math")):
        stored = finalize.to_halo_row(row)
        assert stored["category"] == category and isinstance(stored["messages"], str)   # JSON text: no nested schema
        assert (stored["tools"] is None) == (category == "math")
        round_trip = finalize.from_halo_row(json.loads(json.dumps(stored)))
        assert mixer.render_row(tokenizer, round_trip) == mixer.render_row(tokenizer, row)
    assert json.loads(finalize.to_halo_row(tool_row)["tools"]) == TOOLS

    # A thinking-off row is stored with the sentinel in front, comes back without it, and is rendered by the
    # pinned training template (as Halo renders it) to exactly the hub template's thinking-off row.
    off_row = {
        "id": "general_qa/9",
        "thinking": False,
        "messages": [{"role": "user", "content": "Name a river."}, {"role": "assistant", "content": "The Rhine."}],
    }
    stored = finalize.to_halo_row(off_row)
    assert json.loads(stored["messages"])[0] == {"role": "system", "content": "__EDGETHINK_NO_THINK__"}
    restored = finalize.from_halo_row(json.loads(json.dumps(stored)))
    assert restored["thinking"] is False and restored["messages"] == off_row["messages"]
    template = finalize.train_template_text()
    hub = mixer.render_row(tokenizer, off_row)
    assert finalize.render_as_halo(tokenizer, stored, template) == hub and 98 not in hub        # no <|think|>
    on_row = {**off_row, "thinking": True}
    assert finalize.render_as_halo(tokenizer, finalize.to_halo_row(on_row), template) == mixer.render_row(
        tokenizer, on_row
    )
    # A math row with reasoning is the hub's row up to its thought, then one newline token shorter.
    trained = finalize.render_as_halo(tokenizer, finalize.to_halo_row(math_row), template)
    hub_math = mixer.render_row(tokenizer, math_row)
    assert len(trained) == len(hub_math) - 1 and finalize.common_prefix(trained, hub_math) > hub_math.index(100)
    assert finalize.has_reasoning(math_row) and not finalize.has_reasoning(off_row)


def test_tracked_mix_manifest_is_75_25_by_supervised_tokens_and_clean():
    manifest = json.loads((REPO_ROOT / "manifests" / "training_mix_sha256.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "mix_75_25_v4" and manifest["tokenizer"].startswith("google/gemma-4-E4B-it@4ecc2ba6")
    assert manifest["supersedes"]["name"] == "mix_75_25_v3" and len(manifest["supersedes"]["files"]["mix.jsonl"]) == 64
    assert 22_000_000 <= manifest["supervised_tokens"] <= 25_000_000
    # The evaluation split is the 137 rows the v3 run held out; none of them, nor a repeat of one, is trained on.
    held = manifest["held_out"]
    assert held["file"] == "heldout.jsonl" and held["rows"] == 137 and held["selected_rows_left_out_of_training"] > 0
    thinking = manifest["thinking"]
    assert thinking["split_categories"] == ["instruction_following", "general_qa"]
    for category in thinking["split_categories"]:
        tokens = thinking["supervised_tokens"][category]
        assert 0.45 <= tokens["off"] / (tokens["on"] + tokens["off"]) <= 0.55        # half and half by tokens
    assert thinking["rows"]["math"]["off"] == 0 and thinking["rows"]["tool_calling"]["off"] == 0
    # Every row is a completion the teacher sampled in the row's own thinking mode: no thinking-on row is
    # without a thought, and every row is its sampled tokens (the math rows of v1: all but whitespace cases).
    assert thinking["thinking_on_rows_without_a_thought"] == 0 and thinking["thoughts_required"] is True
    sampled = manifest["rows_rendering_back_to_the_teachers_sampled_tokens"]
    for category in ("instruction_following", "general_qa", "tool_calling"):
        assert sampled[category] == manifest["categories"][category]["rows"]
    assert sampled["math"] >= 0.9 * manifest["categories"]["math"]["rows"]
    tool_rows = manifest["tool_rows"]
    assert tool_rows["single_turn"] is True and tool_rows["with_a_call"] > tool_rows["without_a_call"] > 0
    assert tool_rows["with_a_call"] + tool_rows["without_a_call"] == manifest["categories"]["tool_calling"]["rows"]
    report = manifest["sources"]["onpolicy_non_math_v3"]["filter_report"]
    assert set(report["requests"]) == {
        "general_qa/off", "general_qa/on", "instruction_following/off", "instruction_following/on",
        "tool_calling/on",
    }
    fresh = manifest["sources"]["onpolicy_v4"]["filter_report"]
    assert fresh["fresh_math"]["requests"] == 4200 and fresh["fresh_math"]["kept_with_exactly_one_thought"] > 3000
    assert held["repeated_rows"] > 0 and held["repeated_rows"] < manifest["categories"]["tool_calling"]["rows"]
    parity = thinking["token_id_parity_with_the_hub_template"]
    assert parity["thinking_off_rows_identical_to_the_hub_rendering"] == thinking["rows_thinking_off"] > 0
    assert sum(parity.values()) == manifest["rows"] == thinking["rows_thinking_on"] + thinking["rows_thinking_off"]
    probe = manifest["vram_probe_rows"]["rendered_tokens"]
    assert len(probe) == 16 and all(7500 <= length <= 8192 for length in probe)
    shares = {name: entry["share_of_supervised_tokens"] for name, entry in manifest["categories"].items()}
    assert abs(shares["math"] - 0.75) <= 0.01 and abs(sum(shares.values()) - 1.0) < 1e-4
    assert abs(manifest["non_math_share_of_supervised_tokens"] - 0.25) <= 0.01
    for name, entry in manifest["categories"].items():
        assert abs(entry["share_of_supervised_tokens"] - entry["target_share"]) <= manifest["share_tolerance"], name
        assert entry["rows"] > 0 and entry["supervised_tokens"] > 0
    assert manifest["rows"] == sum(entry["rows"] for entry in manifest["categories"].values())
    dedup = manifest["dedup"]
    # Every selected row was rechecked against the evaluation splits; the held-out ones were then taken out.
    rechecked = manifest["rows"] + manifest["held_out"]["selected_rows_left_out_of_training"]
    assert dedup["surviving_overlaps"] == 0 and dedup["selected_rows_rechecked"] == rechecked
    assert set(dedup["eval_sets"]) == {
        "MATH-500", "AIME-2024-2026", "dev_math", "ifeval_frozen_160", "mmlu_pro_non_math_frozen_240",
        "bfcl_frozen_160",
    }
    assert manifest["tool_rows_validated"] == "rendered tokens"
    assert manifest["halo_schema"]["rows_rendering_identically_to_their_selected_form"] == manifest["rows"]
    files = {entry["file"]: entry for entry in manifest["files"]}
    assert {"mix.jsonl", "smoke8.jsonl", "mix_rows.jsonl", "grpo_fixture.jsonl", "grpo_fixture_smoke.jsonl",
            "vram8192_qad.jsonl", "vram8192_grpo.jsonl", "row_stats.jsonl", "heldout.jsonl"} <= set(files)
    assert files["mix.jsonl"]["rows"] == manifest["rows"] and files["smoke8.jsonl"]["rows"] == 8
    assert all(len(entry["sha256"]) == 64 for entry in files.values())
    sources = manifest["sources"]
    for pool in ("instruction_following", "general_qa", "tool_calling"):
        assert len(sources[pool]["revision"]) == 40 and sources[pool]["license"] in ("odc-by", "mit", "apache-2.0")
    # The math rows are teacher completions: the first batch (train_math) and the fresh problems of v4.
    teacher_rows = sources["math"]["teacher_statistics"]["rows"] + fresh["fresh_math"]["kept_with_exactly_one_thought"]
    assert teacher_rows >= manifest["categories"]["math"]["rows"]
