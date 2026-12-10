"""Token-level parity between how prompts are rendered for evaluation and how Halo renders training rows.

Evaluation and rollouts render with the hub chat template and pass ``enable_thinking`` explicitly. Halo's
distillation and offline-GRPO loaders pass no ``enable_thinking`` at all, so the training recipes pin Halo's own RL
template (``jinja-templates/gemma4/gemma4-reasoning-effort.jinja``), which turns thinking on when the variable is
absent. These tests hold the two together with the real tokenizer: they run when ``tokenizer.json`` and
``chat_template.jinja`` of ``google/gemma-4-E4B-it`` are in the local Hugging Face cache, and never download.
"""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path

import pytest

from evaluation.gemma4_tokenizer import (
    EDGETHINK_TRAIN_TEMPLATE,
    GEMMA4_MODEL_ID,
    GEMMA4_MODEL_REVISION,
    HALO_RL_TEMPLATE,
    NO_THINK_SENTINEL,
    LocalGemma4Tokenizer,
    assistant_message_from_generated,
    compile_chat_template,
    completion_text,
    edgethink_train_template,
    generated_roundtrips,
    prompt_text,
    render_chat_template,
    split_training_messages,
    training_messages,
)
from evaluation.generation import GenerationRequest, render_prompt
from evaluation.prompting import MATH_ANSWER_INSTRUCTION, math_messages, retention_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES = REPO_ROOT / "configs" / "edgethink" / "recipes"

BOS_ID, THINK_ID, CHANNEL_START_ID, CHANNEL_END_ID, TURN_START_ID, TURN_END_ID = 2, 98, 100, 101, 105, 106
TOOL_CALL_ID, TOOL_CALL_END_ID, TOOL_RESPONSE_ID, TOOL_RESPONSE_END_ID = 48, 49, 50, 51

PROBLEM = "What is the remainder when $7^{2026}$ is divided by 5?"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        },
    }
]
TOOL_ROW = [
    {"role": "user", "content": "Weather in Paris for two days?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}}
        ],
    },
    {"role": "tool", "name": "get_weather", "content": json.dumps({"temp": 18})},
    {"role": "assistant", "content": "It is 18 degrees."},
]
CONVERSATIONS = {
    "math": (math_messages(PROBLEM), None),
    "system": ([{"role": "system", "content": "Be brief."}, *math_messages(PROBLEM)], None),
    "multi_turn": (
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}, *math_messages(PROBLEM)],
        None,
    ),
    "tools": ([{"role": "user", "content": "Weather in Paris for two days?"}], TOOLS),
}
ROWS = {
    "math_with_reasoning": (
        [*math_messages(PROBLEM), {"role": "assistant", "content": "\\boxed{4}", "reasoning_content": "7^4 = 1."}],
        None,
    ),
    "plain_answer": ([*math_messages(PROBLEM), {"role": "assistant", "content": "The answer is \\boxed{4}."}], None),
    "tool_call_and_response": (TOOL_ROW, TOOLS),
}


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return LocalGemma4Tokenizer.from_pretrained(GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION, local_files_only=True)
    except Exception:
        pytest.skip("google/gemma-4-E4B-it's tokenizer.json and chat_template.jinja are not in the local cache")


@pytest.fixture(scope="module")
def halo_template():
    return HALO_RL_TEMPLATE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def train_template():
    return EDGETHINK_TRAIN_TEMPLATE.read_text(encoding="utf-8")


def test_training_template_is_halos_with_two_documented_changes(halo_template, train_template):
    halo_text = halo_template.replace("\r\n", "\n")
    assert train_template.replace("\r\n", "\n") == edgethink_train_template(halo_text)
    halo_lines, train_lines = halo_text.splitlines(), train_template.splitlines()
    header = 7
    assert train_lines[0].startswith("{#- Gemma EdgeThink training template") and train_lines[header] == halo_lines[0]
    removed, added = [], []
    for line in difflib.ndiff(halo_lines, train_lines[header:]):
        if line.startswith("- "):
            removed.append(line[2:])
        elif line.startswith("+ "):
            added.append(line[2:])
    assert removed == [
        "{%- set thinking = enable_thinking is not defined or enable_thinking is not false -%}",
        "        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}",
        "        {%- if not thinking -%}",
    ]
    assert added == [
        "{%- set no_think_row = messages and messages[0]['role'] == 'system'"
        " and messages[0]['content'] == '__EDGETHINK_NO_THINK__' -%}",
        "{%- if no_think_row -%}",
        "    {%- set messages = messages[1:] -%}",
        "{%- endif -%}",
        "{%- set thinking = not no_think_row and (enable_thinking is not defined or enable_thinking is not false) -%}",
        "        {{- '<|channel>thought\\n' + thinking_text + '<channel|>' -}}",
        "        {%- if not thinking and not no_think_row -%}",
    ]
    assert NO_THINK_SENTINEL == "__EDGETHINK_NO_THINK__"
    with pytest.raises(ValueError, match="no longer renders reasoning as expected"):
        edgethink_train_template("{{ messages }}")
    for needle, what in (
        ("{%- set loop_messages = messages -%}", "sets up thinking"),
        ("        {%- if not thinking -%}", "writes the generation prompt"),
    ):
        with pytest.raises(ValueError, match=f"no longer {what} as expected"):
            edgethink_train_template(halo_text.replace(needle, needle.replace("-%}", " -%}")))


def halo_training_render(tokenizer, halo_template, messages, tools, *, add_generation_prompt=False):
    """A row as Halo's loader renders it under the pinned template: no ``enable_thinking`` is passed at all."""
    text = compile_chat_template(halo_template).render(
        messages=[dict(message) for message in messages],
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        bos_token="<bos>",
        eos_token="<eos>",
    )
    return tokenizer.encode(text)


THINKING_OFF_ROWS = {
    "instruction_following": [
        {"role": "user", "content": "Write two sentences about rivers. Do not use the letter z."},
        {"role": "assistant", "content": "Rivers carry rain to the sea. They shape every valley they cross."},
    ],
    "general_qa_two_exchanges": [
        {"role": "user", "content": "What is photosynthesis?"},
        {"role": "assistant", "content": "The process by which plants turn light, water and CO2 into sugar."},
        {"role": "user", "content": "Where in the cell does it happen?"},
        {"role": "assistant", "content": "In the chloroplasts."},
    ],
    "with_a_system_message": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Name a prime number."},
        {"role": "assistant", "content": "7"},
    ],
}


@pytest.mark.parametrize("name", sorted(THINKING_OFF_ROWS))
def test_a_thinking_off_row_is_token_identical_to_the_hub_rendering(tokenizer, train_template, name):
    conversation = THINKING_OFF_ROWS[name]
    stored = training_messages(conversation, thinking=False)
    assert stored[0] == {"role": "system", "content": NO_THINK_SENTINEL} and stored[1:] == conversation
    assert split_training_messages(stored) == (conversation, False)
    assert split_training_messages(conversation) == (conversation, True)
    assert training_messages(conversation, thinking=True) == conversation
    with pytest.raises(ValueError, match="already starts with the thinking-off sentinel"):
        training_messages(stored, thinking=False)

    # The whole row, as Halo's loader renders it (no enable_thinking), is the hub's thinking-off row.
    trained = halo_training_render(tokenizer, train_template, stored, None)
    assert trained == tokenizer.apply_chat_template(conversation, tokenize=True, enable_thinking=False)
    assert THINK_ID not in trained and CHANNEL_START_ID not in trained and CHANNEL_END_ID not in trained
    assert NO_THINK_SENTINEL not in tokenizer.decode(trained)

    # Before every assistant answer, the row is exactly the prompt evaluation sends for that turn with thinking off.
    marker = tokenizer.encode("<|turn>model\n")
    for index, message in enumerate(conversation):
        if message["role"] != "assistant":
            continue
        hub_prompt = tokenizer.apply_chat_template(
            conversation[:index], tokenize=True, enable_thinking=False, add_generation_prompt=True
        )
        answer = tokenizer.encode(message["content"])
        assert trained[: len(hub_prompt)] == hub_prompt and hub_prompt[-len(marker):] == marker
        assert trained[len(hub_prompt): len(hub_prompt) + len(answer) + 1] == [*answer, TURN_END_ID]
        # The same prompt comes out of the training template when the row is cut there.
        cut = halo_training_render(tokenizer, train_template, stored[: index + 1], None, add_generation_prompt=True)
        assert cut == hub_prompt


def test_the_assistant_turn_mask_supervises_a_thinking_off_answer_and_nothing_before_it(tokenizer, train_template):
    scripts = str(Path(__file__).resolve().parents[2] / "scripts" / "edgethink")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import token_balanced_mix as mixer  # noqa: PLC0415

    conversation = THINKING_OFF_ROWS["general_qa_two_exchanges"]
    trained = halo_training_render(tokenizer, train_template, training_messages(conversation, thinking=False), None)
    marker = tokenizer.encode("<|turn>model\n")                              # Halo's assistant_message_template
    starts = [i for i in range(len(trained)) if trained[i: i + len(marker)] == marker]
    assert len(starts) == 2                                                  # one marker per assistant turn
    labels = mixer.build_gemma4_multiturn_assistant_mask(trained, mixer.Gemma4MaskTokens.from_tokenizer(tokenizer))
    supervised = [i for i, label in enumerate(labels) if label != mixer.IGNORE_INDEX]
    expected = []
    for start, message in zip(starts, (conversation[1], conversation[3])):
        first = start + len(marker)
        answer = tokenizer.encode(message["content"])
        assert trained[first: first + len(answer)] == answer                # the answer follows the marker directly
        expected += list(range(first, first + len(answer) + 1))             # the answer and its <turn|>
    assert supervised == expected
    assert all(labels[i] == mixer.IGNORE_INDEX for i in range(starts[0] + len(marker)))   # the user prompt
    assert mixer.make_tokenizer_counter(tokenizer)({"messages": conversation, "thinking": False}) == len(expected)


@pytest.mark.parametrize("name", sorted(ROWS))
def test_rows_without_the_sentinel_render_as_before_the_switch(tokenizer, halo_template, train_template, name):
    # The switch is the only change since the template the first smoke runs used, which is Halo's with the one
    # thought line changed.
    messages, tools = ROWS[name]
    before = halo_template.replace("\r\n", "\n").replace(
        "{{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}",
        "{{- '<|channel>thought\\n' + thinking_text + '<channel|>' -}}",
    )
    for generation in (False, True):
        assert halo_training_render(
            tokenizer, train_template, messages, tools, add_generation_prompt=generation
        ) == halo_training_render(tokenizer, before, messages, tools, add_generation_prompt=generation)
    # A user message that merely mentions the sentinel, and a system message that is not exactly it, change nothing.
    mention = [{"role": "user", "content": f"What does {NO_THINK_SENTINEL} mean?"}]
    assert THINK_ID in halo_training_render(tokenizer, train_template, mention, None)
    other = [{"role": "system", "content": NO_THINK_SENTINEL + " "}, *mention]
    assert THINK_ID in halo_training_render(tokenizer, train_template, other, None)


def test_special_token_ids_are_the_ones_the_project_assumes(tokenizer):
    expected = {
        "<bos>": BOS_ID, "<|think|>": THINK_ID, "<|channel>": CHANNEL_START_ID, "<channel|>": CHANNEL_END_ID,
        "<|turn>": TURN_START_ID, "<turn|>": TURN_END_ID, "<|tool_call>": TOOL_CALL_ID,
        "<tool_call|>": TOOL_CALL_END_ID, "<|tool_response>": TOOL_RESPONSE_ID,
        "<tool_response|>": TOOL_RESPONSE_END_ID, "<pad>": 0,
    }
    assert {token: tokenizer.convert_tokens_to_ids(token) for token in expected} == expected


def test_math_prompt_carries_the_boxed_instruction_in_the_user_turn(tokenizer):
    assert MATH_ANSWER_INSTRUCTION == "Put your final answer in \\boxed{}."
    messages = math_messages(PROBLEM)
    assert [message["role"] for message in messages] == ["user"]             # no system prompt: the user asks
    assert messages[0]["content"] == f"{PROBLEM}\n\n{MATH_ANSWER_INSTRUCTION}"
    on = prompt_text(tokenizer, messages, thinking=True)
    off = prompt_text(tokenizer, messages, thinking=False)
    asked = f"<|turn>user\n{messages[0]['content']}<turn|>\n<|turn>model\n"
    assert on == f"<bos><|turn>system\n<|think|>\n<turn|>\n{asked}"
    assert off == f"<bos>{asked}"
    ids = tokenizer.encode(on)
    assert ids[:3] == [BOS_ID, TURN_START_ID, tokenizer.encode("system")[0]] and ids.count(THINK_ID) == 1
    assert THINK_ID not in tokenizer.encode(off) and tokenizer.encode(off)[0] == BOS_ID
    # The same question, the same tokens, wherever it is asked: the retention suite and the competition evaluation.
    retention = retention_prompt("dev_math", {"problem": PROBLEM})
    request = GenerationRequest(id="x", messages=retention["messages"], thinking=retention["thinking"])
    assert tokenizer.encode(render_prompt(tokenizer, request)) == ids


def test_enable_thinking_is_never_left_to_a_template_default(tokenizer, halo_template):
    with pytest.raises(TypeError, match="enable_thinking must be passed explicitly"):
        tokenizer.apply_chat_template(math_messages(PROBLEM), add_generation_prompt=True, tokenize=False)
    # Why: left out, the two templates in use disagree. The hub's turns thinking off, Halo's turns it on.
    hub_default = compile_chat_template(tokenizer.chat_template).render(
        messages=math_messages(PROBLEM), add_generation_prompt=True, bos_token="<bos>"
    )
    halo_default = compile_chat_template(halo_template).render(
        messages=math_messages(PROBLEM), add_generation_prompt=True, bos_token="<bos>"
    )
    assert "<|think|>" not in hub_default and "<|think|>" in halo_default


@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
def test_thinking_on_prompts_are_token_identical_under_all_templates(tokenizer, halo_template, train_template, name):
    messages, tools = CONVERSATIONS[name]
    evaluation = tokenizer.encode(prompt_text(tokenizer, messages, thinking=True, tools=tools))
    explicit = tokenizer.encode(
        render_chat_template(halo_template, messages, enable_thinking=True, tools=tools, add_generation_prompt=True)
    )
    halo = halo_training_render(tokenizer, halo_template, messages, tools, add_generation_prompt=True)
    training = halo_training_render(tokenizer, train_template, messages, tools, add_generation_prompt=True)
    assert evaluation == explicit == halo == training                        # what a rollout was sampled from
    assert evaluation.count(THINK_ID) == 1 and evaluation[-3] == TURN_START_ID


@pytest.mark.parametrize("name", sorted(ROWS))
def test_finished_rows_under_the_hub_halo_and_training_templates(tokenizer, halo_template, train_template, name):
    messages, tools = ROWS[name]
    for thinking in (True, False):
        hub = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, enable_thinking=thinking)
        halo = tokenizer.encode(render_chat_template(halo_template, messages, enable_thinking=thinking, tools=tools))
        assert hub == halo, f"thinking={thinking}"
    # Halo's loader, which passes nothing, renders the row as evaluation renders it with thinking on.
    hub_on = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, enable_thinking=True)
    assert halo_training_render(tokenizer, halo_template, messages, tools) == hub_on
    # The training template differs only where a turn carries reasoning: one newline token fewer.
    training = halo_training_render(tokenizer, train_template, messages, tools)
    if name == "math_with_reasoning":
        newline = tokenizer.encode("\n")
        at = hub_on.index(CHANNEL_END_ID)
        assert hub_on[at - 1 : at] == newline and training == hub_on[: at - 1] + hub_on[at:]
    else:
        assert training == hub_on


def test_training_row_starts_with_exactly_the_evaluation_prompt(tokenizer, train_template):
    """The prefix of a distillation row, up to the assistant marker, is the prompt the completion was sampled from,
    and the supervised part starts at the marker Halo is told to look for."""
    messages, _ = ROWS["math_with_reasoning"]
    row = halo_training_render(tokenizer, train_template, messages, None)
    prompt = tokenizer.encode(prompt_text(tokenizer, messages[:-1], thinking=True))
    assert row[: len(prompt)] == prompt
    marker = tokenizer.encode("<|turn>model\n")
    assert prompt[-len(marker):] == marker                                   # assistant_message_template
    completion = row[len(prompt):]
    assert completion[0] == CHANNEL_START_ID and CHANNEL_END_ID in completion and TURN_END_ID in completion


def test_the_one_place_the_templates_differ_is_the_thinking_off_generation_prompt(tokenizer, halo_template):
    messages = math_messages(PROBLEM)
    hub = tokenizer.encode(prompt_text(tokenizer, messages, thinking=False))
    halo = tokenizer.encode(
        render_chat_template(halo_template, messages, enable_thinking=False, add_generation_prompt=True)
    )
    empty_thought = tokenizer.encode("<|channel>thought\n<channel|>")
    assert halo == hub + empty_thought and empty_thought[0] == CHANNEL_START_ID and empty_thought[-1] == CHANNEL_END_ID
    # Evaluation renders thinking-off prompts with the hub template: no empty thought channel is prefilled.
    request = GenerationRequest(id="x", messages=messages, thinking=False)
    assert tokenizer.encode(render_prompt(tokenizer, request)) == hub


def test_tool_rows_render_gemma4_native_calls_and_responses(tokenizer):
    ids = tokenizer.apply_chat_template(TOOL_ROW, tools=TOOLS, tokenize=True, enable_thinking=True)
    text = tokenizer.decode(ids)
    assert '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,days:2}<tool_call|>' in text
    assert "<|tool_response>response:get_weather{" in text and text.rstrip().endswith("It is 18 degrees.<turn|>")
    counts = [ids.count(token) for token in (TOOL_CALL_ID, TOOL_CALL_END_ID, TOOL_RESPONSE_ID, TOOL_RESPONSE_END_ID)]
    assert counts == [1, 1, 1, 1]
    # The call, the response and the final answer sit in one model turn.
    assert ids.count(TURN_START_ID) == 3                                      # system, user, model


def test_a_sampled_completion_becomes_the_message_that_renders_back_to_it(tokenizer, halo_template):
    messages = math_messages(PROBLEM)
    # As Gemma 4 samples it: the channel closes straight after the thought, with no newline between.
    native = "<|channel>thought\n7^4 = 2401, so the cycle has length 4.<channel|>The remainder is \\boxed{4}."
    message = assistant_message_from_generated(native + "<turn|>")
    assert message == {
        "role": "assistant",
        "content": "The remainder is \\boxed{4}.",
        "reasoning_content": "7^4 = 2401, so the cycle has length 4.",
    }
    assert generated_roundtrips(tokenizer, messages, native, thinking=True)
    sampled = tokenizer.encode(native + "<turn|>")
    assert generated_roundtrips(tokenizer, messages, native, thinking=True, sampled_ids=sampled)
    assert generated_roundtrips(tokenizer, messages, native, thinking=True, sampled_ids=sampled[:-1])
    plain = "The remainder is \\boxed{4}."
    assert assistant_message_from_generated(plain) == {"role": "assistant", "content": plain}
    assert generated_roundtrips(tokenizer, messages, plain, thinking=False)
    # A thought that does end in a newline is kept as it is, too.
    with_newline = native.replace("4.<channel|>", "4.\n<channel|>")
    assert generated_roundtrips(tokenizer, messages, with_newline, thinking=True)
    # Under Halo's unchanged template the row holds a newline that was never sampled: the reason for the change.
    assert not generated_roundtrips(tokenizer, messages, native, thinking=True, train_template=halo_template)
    # Where the row cannot be the sampled tokens the check says so: an answer with outer whitespace is trimmed.
    assert not generated_roundtrips(tokenizer, messages, native + "\n\n", thinking=True)
    assert not generated_roundtrips(tokenizer, messages, native, thinking=True, sampled_ids=sampled[:-3])


def test_completion_text_ends_on_the_turn_token():
    assert completion_text("\\boxed{4}") == "\\boxed{4}<turn|>"
    assert completion_text("\\boxed{4}<turn|>") == "\\boxed{4}<turn|>"


def test_training_recipes_pin_the_template_and_carry_no_system_prompt():
    yaml = pytest.importorskip("yaml")
    for name in ("qad_w3_g64.yaml", "qad_w3_g128.yaml", "grpo_path_b_offline.yaml"):
        recipe = yaml.safe_load((RECIPES / name).read_text(encoding="utf-8"))
        assert recipe["chat_template"] == "configs/edgethink/gemma4_edgethink_train.jinja", name
        assert recipe["force_chat_template"] is True, name
        assert (REPO_ROOT / recipe["chat_template"]).is_file()
    for path in sorted(RECIPES.glob("*.yaml")):
        recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
        # The instruction is part of the user message everywhere; a system prompt would add a turn evaluation lacks.
        assert "system_prompt" not in recipe, path.name
        assert "enable_thinking" not in recipe and "chat_template_kwargs" not in recipe, path.name
