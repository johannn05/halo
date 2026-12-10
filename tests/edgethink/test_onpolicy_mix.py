"""CPU tests of the on-policy pools of mix_75_25_v3, the gradient-share simulation, the learning-rate selection and
the v3 step-250 gate. No model: completions are written by hand, and the tokenizer is the cached Gemma 4 one."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from evaluation.gemma4_tokenizer import GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION, LocalGemma4Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gate4_health as gate4  # noqa: E402
import gradient_share  # noqa: E402
import lr_sweep  # noqa: E402
import onpolicy_pools as pools  # noqa: E402
import token_balanced_mix as mixer  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]
CALL = '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return LocalGemma4Tokenizer.from_pretrained(GEMMA4_MODEL_ID, GEMMA4_MODEL_REVISION, local_files_only=True)
    except Exception:
        pytest.skip("google/gemma-4-E4B-it's tokenizer.json and chat_template.jinja are not in the local cache")


def test_a_completion_becomes_a_row_only_in_its_own_thinking_mode():
    thought = "<|channel>thought\nThe user wants a greeting.<channel|>"
    message, reason = pools.assistant_message(thought + "Hello.<turn|>", True, False)
    assert reason == "" and message == {
        "role": "assistant", "content": "Hello.", "reasoning_content": "The user wants a greeting.",
    }
    assert pools.assistant_message("Hello.", False, False)[0] == {"role": "assistant", "content": "Hello."}
    cases = [
        ("Hello.", True, False, "thinking on: no thought channel"),
        ("<|channel>thought\n<|channel>thought\nx<channel|>Hi", True, False, "repeated or unclosed thought markers"),
        ("<|channel>thought\nstill thinking", True, False, "repeated or unclosed thought markers"),
        ("<|channel>thought\n \n<channel|>Hi", True, False, "thinking on: empty thought"),
        (thought + "Hello.", False, False, "thinking off: a channel token in the answer"),
        (thought + CALL, True, False, "a tool call where no tool is declared"),
        (thought + "<|tool_call>call:get_weather{city:Paris", True, True, "tool call not in native form"),
        (thought + CALL + CALL, True, True, "more than one tool call in the turn"),
        (thought, True, False, "empty answer"),
    ]
    for text, thinking, tools, expected in cases:
        message, reason = pools.assistant_message(text, thinking, tools)
        assert message is None and expected in reason, text
    message, _ = pools.assistant_message(thought + CALL + "<|tool_response>", True, True)
    assert message["content"] == "" and message["reasoning_content"] == "The user wants a greeting."
    assert message["tool_calls"] == [
        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
    ]


def _pool(category, count, tools=None):
    rows = []
    for index in range(count):
        row = {"id": f"{category}/{index}", "source": "s", "license": "mit", "messages": [
            {"role": "user", "content": f"Question {index} about {category}?"},
            {"role": "assistant", "content": "a dataset answer"},
            {"role": "user", "content": "a follow-up"},
            {"role": "assistant", "content": "another"},
        ]}
        if tools:
            row["tools"] = tools
        rows.append(row)
    return rows


def test_requests_use_each_prompt_once_and_only_its_first_turn(tokenizer):
    source = {
        "instruction_following": _pool("instruction_following", 12),
        "general_qa": _pool("general_qa", 12),
        "tool_calling": [*_pool("tool_calling", 5, TOOLS), *_pool("tool_calling", 2, TOOLS)],   # two duplicates
    }
    plan = {("instruction_following", True): 4, ("instruction_following", False): 6, ("general_qa", True): 3,
            ("general_qa", False): 5, ("tool_calling", True): None}
    requests = pools.build_requests(source, tokenizer, plan=plan, seed=1)
    by_key = {}
    for request in requests:
        by_key.setdefault((request["category"], request["thinking"]), []).append(request)
    assert {key: len(value) for key, value in by_key.items()} == {
        ("general_qa", True): 3, ("general_qa", False): 5, ("instruction_following", True): 4,
        ("instruction_following", False): 6, ("tool_calling", True): 5,
    }
    prompts = [request["prompt"] for request in requests if request["category"] != "tool_calling"]
    assert len(set(prompts)) == len(prompts)                               # on and off halves share no prompt
    assert len({request["seed"] for request in requests}) == len(requests) == len({r["id"] for r in requests})
    for request in requests:
        assert [m["role"] for m in request["messages"]] == ["user"] and request["max_tokens"] == 4096
        assert request["prompt"].endswith("<|turn>model\n") and "dataset answer" not in request["prompt"]
        assert ("<|think|>" in request["prompt"]) == request["thinking"]
        assert request["prompt_tokens"] == len(tokenizer.encode(request["prompt"]))
        assert ("<|tool>declaration:get_weather" in request["prompt"]) == (request["category"] == "tool_calling")
    assert requests == pools.build_requests(source, tokenizer, plan=plan, seed=1)
    with pytest.raises(ValueError, match="prompts asked"):
        pools.build_requests(source, tokenizer, plan={("general_qa", True): 13}, seed=1)


def test_rows_are_kept_only_when_they_are_the_sampled_tokens(tokenizer):
    source = {"instruction_following": _pool("instruction_following", 4), "general_qa": _pool("general_qa", 2),
              "tool_calling": _pool("tool_calling", 5, TOOLS)}
    plan = {("instruction_following", True): 2, ("instruction_following", False): 2, ("general_qa", False): 2,
            ("tool_calling", True): None}
    requests = pools.build_requests(source, tokenizer, plan=plan, seed=3)
    thought = "<|channel>thought\nThinking it through.<channel|>"

    def sampled(text, stop):
        return {"text": text, "token_ids": tokenizer.encode(text + stop), "truncated": False,
                "num_tokens": len(tokenizer.encode(text + stop))}

    answers = {}
    tool, on, off, qa = (
        [r for r in requests if r["category"] == "tool_calling"],
        [r for r in requests if r["category"] == "instruction_following" and r["thinking"]],
        [r for r in requests if r["category"] == "instruction_following" and not r["thinking"]],
        [r for r in requests if r["category"] == "general_qa"],
    )
    answers[on[0]["id"]] = sampled(thought + "A fine answer.", "<turn|>")            # kept, exact
    answers[on[1]["id"]] = sampled("A fine answer.", "<turn|>")                      # no thought: left out
    answers[off[0]["id"]] = sampled("A fine answer.", "<turn|>")                     # kept, exact
    answers[off[1]["id"]] = sampled(" An answer with outer whitespace. ", "<turn|>")  # the template trims it
    answers[qa[0]["id"]] = {**sampled("Cut off", "<turn|>"), "truncated": True}
    answers[tool[0]["id"]] = sampled(thought + CALL, "<eos>")                        # the teacher's usual stop
    answers[tool[1]["id"]] = sampled(thought + CALL, "<|tool_response>")             # kept, exact
    answers[tool[2]["id"]] = sampled(thought + "No tool fits; here is the answer.", "<turn|>")
    answers[tool[3]["id"]] = sampled(thought + "Calling it. " + CALL, "<eos>")       # text before the call
    completions = [{"id": key, **value} for key, value in answers.items()]

    rows, report = pools.build_rows(requests, completions, tokenizer)
    kept = {row["id"]: row for category_rows in rows.values() for row in category_rows}
    assert set(kept) == {on[0]["id"], off[0]["id"], tool[0]["id"], tool[1]["id"], tool[2]["id"]}
    assert kept[tool[0]["id"]]["meta"]["renders_back_to_sampled_tokens"] == "up to the final stop token"
    assert kept[tool[1]["id"]]["meta"]["renders_back_to_sampled_tokens"] == "exact"
    assert kept[tool[2]["id"]]["meta"]["tool_calls"] == 0 and kept[tool[0]["id"]]["meta"]["tool_calls"] == 1
    assert kept[on[0]["id"]]["messages"][-1]["reasoning_content"] == "Thinking it through."
    assert kept[off[0]["id"]]["thinking"] is False and "tools" not in kept[off[0]["id"]]
    left = report["left_out"]
    assert left["instruction_following/on"] == {"thinking on: no thought channel": 1}
    assert left["instruction_following/off"] == {"does not render back to the sampled tokens": 1}
    assert left["general_qa/off"] == {"hit the token limit": 1, "no completion": 1}
    assert left["tool_calling/on"] == {"does not render back to the sampled tokens": 1, "no completion": 1}

    # The single-turn check of the mixer: a row may end on its call, or make none; a row of the old kind may not.
    validate = mixer.make_rendered_tool_validator(tokenizer, single_turn=True)
    assert validate(kept[tool[0]["id"]])["num_tool_calls"] == 1
    assert validate(kept[tool[2]["id"]])["num_tool_calls"] == 0
    with pytest.raises(ValueError, match="ends on a tool call"):
        mixer.make_rendered_tool_validator(tokenizer)(kept[tool[0]["id"]])
    with pytest.raises(ValueError, match="declares no tools"):
        validate({**kept[tool[0]["id"]], "tools": None})

    math = [{"id": "m/1", "messages": [{"role": "user", "content": "q"},
                                       {"role": "assistant", "content": "4", "reasoning_content": "2+2"}]},
            {"id": "m/2", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "4"}]}]
    with_thoughts, counts = pools.math_rows_with_thoughts(math)
    assert [row["id"] for row in with_thoughts] == ["m/1"] and counts["left_out_without_a_thought"] == 1


def test_a_used_up_pool_is_repeated_under_new_ids_and_fresh_prompts_skip_the_used_ones(tokenizer):
    rows = [{"id": "tool_calling/a/on", "messages": []}, {"id": "tool_calling/b/on", "messages": []}]
    copies = pools.repeated(rows, 3)
    assert [row["id"] for row in copies] == [
        "tool_calling/a/on", "tool_calling/b/on", "tool_calling/a/on#2", "tool_calling/b/on#2",
        "tool_calling/a/on#3", "tool_calling/b/on#3",
    ]
    assert copies[2]["repeat_of"] == "tool_calling/a/on" and "repeat_of" not in copies[0]
    assert pools.repeated(rows, 1) == rows

    source = {"general_qa": _pool("general_qa", 12)}
    first = pools.build_requests(source, tokenizer, plan={("general_qa", True): 3, ("general_qa", False): 3}, seed=5)
    later = pools.build_requests(
        source, tokenizer, plan={("general_qa", True): 2, ("general_qa", False): 4}, seed=5,
        skip={"general_qa": 6}, index_offset=1000,
    )
    assert not {r["prompt"] for r in first} & {r["prompt"] for r in later} and len(later) == 6
    assert not {r["seed"] for r in first} & {r["seed"] for r in later}
    assert pools.V3_PROMPTS_USED == {"instruction_following": 2800, "general_qa": 2000}

    # A fresh math completion becomes a row only with exactly one opened and closed thought.
    problems = [{"prompt": f"What is {n}+{n}?", "answer": str(2 * n), "source_index": n} for n in (1, 2, 3)]
    import offline_generation  # noqa: PLC0415

    requests = offline_generation.math_requests(problems, tokenizer, split=pools.V4_MATH_SPLIT, seed=1)
    texts = [
        "<|channel>thought\nAdding.<channel|>\\boxed{2}",
        "\\boxed{4}",
        "<|channel>thought\n<|channel>thought\nAdding.<channel|>\\boxed{6}",
    ]
    completions = [
        {"id": request["id"], "text": text, "truncated": False, "num_tokens": len(tokenizer.encode(text)) + 1,
         "token_ids": [*tokenizer.encode(text), 106]}
        for request, text in zip(requests, texts)
    ]
    kept, stats = pools.fresh_math_rows(requests, completions, tokenizer)
    assert [row["id"] for row in kept] == [f"{pools.V4_MATH_SPLIT}/1/s0"]
    assert stats["kept_with_exactly_one_thought"] == 1 and stats["left_out_without_one"] == 2


def test_batching_rows_together_weighs_them_by_their_tokens():
    math = {"category": "math", "supervised_tokens": 3000, "rendered_tokens": 3100}
    tool = {"category": "tool", "supervised_tokens": 300, "rendered_tokens": 500}
    rows = [{"id": f"m{i}", **math} for i in range(100)] + [{"id": f"t{i}", **tool} for i in range(300)]
    one, four, all_rows = (gradient_share.simulate(rows, size, epochs=40, seed=1) for size in (1, 4, 400))
    assert one["gradient_share"]["math"] == pytest.approx(0.25)             # one row per batch: the share of rows
    assert one["share_of_rows"]["math"] == 0.25 and one["padded_tokens_per_real_token"] == 1.0
    assert one["share_of_supervised_tokens"]["math"] == pytest.approx(300000 / 390000)
    assert 0.25 < four["gradient_share"]["math"] < all_rows["gradient_share"]["math"]
    assert all_rows["gradient_share"]["math"] == pytest.approx(300000 / 390000)   # one batch: the share of tokens
    assert four["padded_tokens_per_real_token"] > 1.5 and four["largest_padded_micro_batch_tokens"] == 4 * 3100
    assert sum(four["gradient_share"].values()) == pytest.approx(1.0)
    # A row longer than the training length is dropped by the trainer and by the simulation.
    long_row = {"id": "x", "category": "math", "supervised_tokens": 9000, "rendered_tokens": 9000}
    assert gradient_share.simulate([*rows, long_row], 1)["share_of_rows"]["math"] == 0.25
    with pytest.raises(ValueError):
        gradient_share.simulate(rows[:2], 4)


def _logs(eval_losses, train=None):
    train = train or {step: 0.8 if step <= 20 else 0.3 for step in range(1, 101)}
    entries = [{"step": s, "loss": v} for s, v in train.items()]
    return entries + [{"step": s, "eval_loss": v} for s, v in eval_losses.items()]


def test_the_learning_rate_is_chosen_by_rules_fixed_before_the_arms_ran():
    codes = {"share_of_codes_changed": 0.08, "share_of_group_scales_changed": 0.9}
    falling = {0: 1.5, 25: 0.40, 50: 0.30, 75: 0.25, 100: 0.22}
    good = lr_sweep.describe_arm(1.5e-4, _logs(falling), codes)
    assert good["eligible"] and good["final_eval_loss"] == 0.22 and good["train_loss_spike_steps"] == []
    better = lr_sweep.describe_arm(3e-4, _logs({**falling, 100: 0.20}), codes)
    cases = {
        "final_held_out_loss_below_0.25": lr_sweep.describe_arm(6e-5, _logs({**falling, 75: 0.27, 100: 0.26}), codes),
        "held_out_loss_never_rises_more_than_1_percent": lr_sweep.describe_arm(
            6e-5, _logs({0: 1.5, 25: 0.22, 50: 0.20, 75: 0.24, 100: 0.21}), codes
        ),
        "more_than_3_percent_of_codes_changed": lr_sweep.describe_arm(
            6e-5, _logs(falling), {"share_of_codes_changed": 0.02}
        ),
        "training_loss_did_not_diverge": lr_sweep.describe_arm(
            6e-5, _logs(falling, {s: 0.3 if s <= 75 else 0.6 for s in range(1, 101)}), codes
        ),
        "losses_finite": lr_sweep.describe_arm(
            6e-5, _logs(falling, {s: float("nan") if s == 60 else 0.3 for s in range(1, 101)}), codes
        ),
    }
    for check, arm in cases.items():
        assert not arm["eligible"] and arm["checks"][check] is False, check
    # A rise inside the 1% allowance is not an oscillation; one spike is reported and decides nothing.
    wobble = lr_sweep.describe_arm(6e-5, _logs({0: 1.5, 25: 0.240, 50: 0.242, 75: 0.230, 100: 0.229}), codes)
    assert wobble["eligible"]
    spiky = lr_sweep.describe_arm(6e-5, _logs(falling, {s: 1.2 if s == 60 else 0.3 for s in range(1, 101)}), codes)
    assert spiky["train_loss_spike_steps"] == [60] and spiky["eligible"]

    result = lr_sweep.select([cases["final_held_out_loss_below_0.25"], good, better])
    assert result["winner"] == 3e-4 and result["eligible_learning_rates"] == [3e-4, 1.5e-4] and not result["hard_stop"]
    stopped = lr_sweep.select(list(cases.values()))
    assert stopped["winner"] is None and stopped["hard_stop"] is True
    table = lr_sweep.table(result)
    assert "held-out loss, step 100" in table and "| 3.0e-04 |" in table and "8.00%" in table and "no: final" in table


def test_the_downward_sweep_picks_the_lowest_loss_that_beats_no_training():
    codes = {"share_of_codes_changed": 0.01}

    def arm(name, losses, rate=1.5e-5):
        return {**lr_sweep.describe_arm(rate, _logs(losses), codes), "name": name}

    falling = {0: 1.03, 25: 0.50, 50: 0.45, 75: 0.42, 100: 0.400}
    best = arm("a", falling)
    close_but_wobbly = arm("b", {0: 1.03, 25: 0.50, 50: 0.40, 75: 0.43, 100: 0.398})   # 0.002 lower, rose late
    worse = arm("c", {**falling, 100: 0.47})
    no_better_than_untrained = arm("d", {0: 1.03, 25: 1.2, 50: 1.1, 75: 1.08, 100: 1.05})
    result = lr_sweep.select_downward([worse, close_but_wobbly, best, no_better_than_untrained])
    assert result["winner"] == "a" and result["tied_for_best"] == ["b", "a"] and not result["hard_stop"]
    assert result["qualifying"] == ["c", "b", "a"]                         # no 0.25 bar and no bar on the codes
    by_name = {entry["name"]: entry for entry in result["arms"]}
    assert by_name["b"]["late_rise"] == pytest.approx(0.03) and by_name["a"]["late_rise"] == 0.0
    assert by_name["a"]["drop_from_step_50"] == pytest.approx(0.05) and by_name["d"]["qualifies"] is False
    # Outside the 0.005 tie the lower loss wins, wobble or not.
    clear = arm("e", {0: 1.03, 25: 0.50, 50: 0.38, 75: 0.41, 100: 0.39})
    assert lr_sweep.select_downward([best, clear])["winner"] == "e"
    nan = {**lr_sweep.describe_arm(5e-6, _logs(falling, {s: float("nan") for s in range(1, 101)}), codes), "name": "n"}
    stopped = lr_sweep.select_downward([no_better_than_untrained, nan])
    assert stopped["winner"] is None and stopped["hard_stop"] is True
    table = lr_sweep.table(result)
    assert "| a |" in table and "| d |" in table and table.count("| yes |") == 3 and table.count("| no |") == 1


def test_the_v3_step_250_gate_also_counts_reopened_thoughts(tmp_path):
    lines = [
        '{"id": "bfcl_tool_use::a", "text": "<|channel>thought\\n<|channel>thought\\ncall"}',
        '{"id": "bfcl_tool_use::b", "text": "<|channel>thought\\nplan<channel|>call"}',
        '{"id": "ifeval::c", "text": "<|channel>thought\\n<|channel>thought\\n"}',
        '{"id": "dev_math::d", "text": "no thought"}',
    ]
    (tmp_path / "completions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert gate4.double_open_thoughts(tmp_path / "completions.jsonl") == {
        "dev_math": 0, "ifeval": 1, "mmlu_pro_non_math": 0, "bfcl_tool_use": 1,
    }

    def arm(dev, ifeval, bfcl, stutters):
        categories = {"dev_math": {"score": dev}, "ifeval": {"score": ifeval}, "bfcl_tool_use": {"score": bfcl}}
        counted = {"bfcl_tool_use": stutters}
        return {"label": "qad_v3_step250", "categories": categories, "double_open_thoughts": counted}

    history = [{"step": s, "loss": 0.3} for s in range(1, 251)]
    history += [{"step": s, "eval_loss": v} for s, v in {50: 0.30, 100: 0.27, 150: 0.25, 200: 0.24, 250: 0.23}.items()]
    passed = gate4.evaluate_stage4a(arm(0.30, 0.60, 0.55, 3), history, rules="v3")
    assert passed["go"] and passed["rules"] == "v3" and len(passed["checks"]) == 6
    assert gate4.evaluate_stage4a(arm(0.24, 0.60, 0.55, 3), history, rules="v3")["go"] is False    # dev_math < 25%
    assert gate4.evaluate_stage4a(arm(0.24, 0.60, 0.55, 3), history, rules="v2")["go"] is True     # the old 20%
    assert gate4.evaluate_stage4a(arm(0.30, 0.60, 0.55, 14), history, rules="v3")["go"] is True
    stuttering = gate4.evaluate_stage4a(arm(0.30, 0.60, 0.55, 15), history, rules="v3")
    assert stuttering["go"] is False and "twice in a row" in stuttering["failed"][0]
    assert gate4.evaluate_stage4a(arm(0.30, 0.60, 0.55, None), history, rules="v3")["go"] is False  # not counted
