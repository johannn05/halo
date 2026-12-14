"""CPU tests for ``scripts/edgethink/token_balanced_mix.py``.

The balancer is tested with categories whose rows differ tenfold in length, so that a balance by row count and a
balance by supervised tokens give visibly different mixes. The mask is tested on token-id sequences laid out as
the Gemma 4 chat template renders a tool round.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from evaluation.prompting import render_gemma4_tool_call

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "token_balanced_mix_under_test", REPO_ROOT / "scripts" / "edgethink" / "token_balanced_mix.py"
)
mix = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mix
_spec.loader.exec_module(mix)

IGNORE = mix.IGNORE_INDEX
# Mean supervised tokens per row: math rows are ten times longer than the general-QA rows.
ROW_TOKENS = {"math": 400, "instruction_following": 120, "general_qa": 40, "tool_calling": 60}
ROW_COUNTS = {"math": 400, "instruction_following": 300, "general_qa": 600, "tool_calling": 400}


def _row(category: str, index: int, tokens: int) -> dict:
    row = {
        "id": f"{category}-{index}",
        "source": f"synthetic/{category}",
        "license": "apache-2.0",
        "messages": [
            {
                "role": "user",
                "content": f"request number {index} for the {category} pool with its own wording {index * 7919}",
            },
        ],
    }
    if category == "tool_calling":
        call = render_gemma4_tool_call("lookup", {"key": f"k{index}"})
        filler = " ".join(["w"] * (tokens - 2))
        row["messages"].append({"role": "assistant", "content": f"{call}<|tool_response> {filler}"})
    else:
        row["messages"].append({"role": "assistant", "content": " ".join(["w"] * tokens)})
    if category == "instruction_following":
        row["thinking"] = index % 2 == 0
    return row


def _pools(counts=ROW_COUNTS, tokens=ROW_TOKENS) -> dict[str, list[dict]]:
    # Lengths vary around the category mean, so no pool is a set of identical rows.
    return {
        category: [_row(category, i, tokens[category] + (i % 7) - 3) for i in range(counts[category])]
        for category in mix.CATEGORIES
    }


def test_defaults_and_ranges():
    assert mix.CATEGORY_SHARES == {
        "math": (0.75, 0.80, 0.77),
        "instruction_following": (0.08, 0.10, 0.09),
        "general_qa": (0.07, 0.08, 0.075),
        "tool_calling": (0.05, 0.07, 0.065),
    }
    assert sum(mix.DEFAULT_SHARES.values()) == pytest.approx(1.0)
    assert mix.SHARE_TOLERANCE == 0.01
    assert mix.validate_shares(mix.DEFAULT_SHARES) == mix.DEFAULT_SHARES
    for bad in (
        {**mix.DEFAULT_SHARES, "math": 0.82, "tool_calling": 0.015},     # outside two ranges
        {**mix.DEFAULT_SHARES, "math": 0.75},                            # in range, but no longer sums to 1
        {"math": 1.0},
    ):
        with pytest.raises(ValueError):
            mix.validate_shares(bad)
    assert mix.validate_shares({"math": 0.80, "instruction_following": 0.08, "general_qa": 0.07, "tool_calling": 0.05})


def test_balance_is_by_supervised_tokens_not_rows():
    pools = _pools()
    selected, summary = mix.balance_by_supervised_tokens(pools, mix.count_supervised_tokens_whitespace, seed=3)
    categories = summary["categories"]
    for category, target in mix.DEFAULT_SHARES.items():
        assert abs(categories[category]["share"] - target) <= 0.01, category
        assert categories[category]["target_share"] == target
    assert sum(entry["share"] for entry in categories.values()) == pytest.approx(1.0)
    assert summary["supervised_tokens"] == sum(mix.count_supervised_tokens_whitespace(row) for row in selected)
    assert summary["balanced_by"] == "supervised assistant tokens"

    # Row shares are nowhere near the token shares: general QA holds more rows than its 7.5% of the tokens suggests.
    rows = {category: categories[category]["rows"] for category in mix.CATEGORIES}
    total_rows = sum(rows.values())
    assert rows["general_qa"] / total_rows > 2 * categories["general_qa"]["share"]
    assert rows["math"] / total_rows < categories["math"]["share"] - 0.2
    assert categories["math"]["mean_tokens_per_row"] > 9 * categories["general_qa"]["mean_tokens_per_row"]

    # Instruction following is half thinking on and half off, by tokens.
    split = categories["instruction_following"]
    assert abs(split["thinking_on_token_fraction"] - 0.5) <= 0.05
    assert split["pools"]["thinking_on"]["rows"] > 0 and split["pools"]["thinking_off"]["rows"] > 0

    # Deterministic for a seed, different for another, and every row is used at most once.
    again, _ = mix.balance_by_supervised_tokens(pools, mix.count_supervised_tokens_whitespace, seed=3)
    other, _ = mix.balance_by_supervised_tokens(pools, mix.count_supervised_tokens_whitespace, seed=4)
    assert [r["id"] for r in again] == [r["id"] for r in selected] != [r["id"] for r in other]
    assert len({row["id"] for row in selected}) == len(selected)


def test_requested_budget_and_custom_shares():
    pools = _pools()
    shares = {"math": 0.80, "instruction_following": 0.08, "general_qa": 0.07, "tool_calling": 0.05}
    _, summary = mix.balance_by_supervised_tokens(
        pools, mix.count_supervised_tokens_whitespace, shares=shares, total_tokens=100_000
    )
    assert abs(summary["supervised_tokens"] - 100_000) <= 1_000
    for category, target in shares.items():
        assert abs(summary["categories"][category]["share"] - target) <= 0.01
    assert summary["largest_feasible_total_tokens"] >= 100_000

    # A pluggable counter decides what a supervised token is: counting every row as one token balances by rows.
    _, by_rows = mix.balance_by_supervised_tokens(pools, lambda row: 1)
    rows = {category: by_rows["categories"][category]["rows"] for category in mix.CATEGORIES}
    assert abs(rows["math"] / sum(rows.values()) - 0.77) <= 0.01


def test_a_category_short_of_tokens_raises_loudly():
    pools = _pools(counts={**ROW_COUNTS, "tool_calling": 60})
    with pytest.raises(mix.InsufficientTokensError, match="tool_calling/all"):
        mix.balance_by_supervised_tokens(pools, mix.count_supervised_tokens_whitespace, total_tokens=100_000)
    # Without a requested budget the mix shrinks to what the scarcest category supports, and says so.
    _, summary = mix.balance_by_supervised_tokens(pools, mix.count_supervised_tokens_whitespace)
    assert summary["requested_total_tokens"] == summary["largest_feasible_total_tokens"] < 60_000
    assert summary["categories"]["tool_calling"]["rows"] >= 58        # the scarce pool is used almost entirely

    only_on = _pools()
    for row in only_on["instruction_following"]:
        row["thinking"] = True
    with pytest.raises(mix.InsufficientTokensError):
        mix.balance_by_supervised_tokens(only_on, mix.count_supervised_tokens_whitespace)      # no thinking-off rows

    # Rows too long to land inside the tolerance are refused rather than accepted off target.
    coarse = _pools(counts={**ROW_COUNTS, "math": 3}, tokens={**ROW_TOKENS, "math": 40_000})
    with pytest.raises(mix.InsufficientTokensError, match="too coarse"):
        mix.balance_by_supervised_tokens(coarse, mix.count_supervised_tokens_whitespace, total_tokens=60_000)

    with pytest.raises(mix.InsufficientTokensError):
        mix.balance_by_supervised_tokens({**_pools(), "math": []}, mix.count_supervised_tokens_whitespace)
    missing = _pools()
    del missing["general_qa"]
    with pytest.raises(ValueError, match="exactly"):
        mix.balance_by_supervised_tokens(missing, mix.count_supervised_tokens_whitespace)
    duplicated = _pools()
    duplicated["general_qa"][1]["id"] = duplicated["general_qa"][0]["id"]
    with pytest.raises(ValueError, match="occurs twice"):
        mix.balance_by_supervised_tokens(duplicated, mix.count_supervised_tokens_whitespace)
    unflagged = _pools()
    del unflagged["instruction_following"][0]["thinking"]
    with pytest.raises(ValueError, match="boolean 'thinking'"):
        mix.balance_by_supervised_tokens(unflagged, mix.count_supervised_tokens_whitespace)


def test_tool_rows_need_exact_native_syntax():
    good = _row("tool_calling", 0, 30)
    mix.validate_tool_row_syntax(good)

    def reply(content: str) -> dict:
        return {**good, "messages": [good["messages"][0], {"role": "assistant", "content": content}]}

    json_call = reply('{"name": "lookup", "arguments": {}}')
    no_stop = reply(render_gemma4_tool_call("lookup"))
    broken = reply("<|tool_call>call:lookup{<|tool_response>")
    for bad, reason in ((json_call, "well-formed native"), (no_stop, "tool_response"), (broken, "well-formed native")):
        with pytest.raises(ValueError, match=reason):
            mix.validate_tool_row_syntax(bad)
    pools = _pools()
    pools["tool_calling"][3] = {**json_call, "id": "tool_calling-3"}
    with pytest.raises(ValueError, match="tool-calling row 'tool_calling-3'"):
        mix.balance_by_supervised_tokens(pools, mix.count_supervised_tokens_whitespace)


LEAK = "Let n be the smallest positive integer such that the sum of its digits and the product of its digits agree"


def test_dedup_blocks_leaks_from_every_eval_set():
    pools = _pools()
    exact, normalized, fuzzy = pools["math"][0], pools["math"][1], pools["general_qa"][0]
    exact["messages"][0]["content"] = LEAK
    normalized["messages"][0]["content"] = f"  {LEAK.upper()}!! "
    fuzzy["messages"][0]["content"] = f"Consider this. {LEAK}, and then explain the answer in your own words please."
    eval_sets = {
        "MATH-500": [LEAK],
        "AIME-2024-2026": ["an unrelated sealed problem"],
        "dev_math": ["another held out prompt"],
        "ifeval": [pools["instruction_following"][5]["messages"][0]["content"]],
    }
    selected, manifest = mix.build_mix(pools, mix.count_supervised_tokens_whitespace, eval_sets=eval_sets, seed=1)
    ids = {row["id"] for row in selected}
    assert not ids & {exact["id"], normalized["id"], fuzzy["id"], "instruction_following-5"}

    dedup = manifest["dedup"]
    assert dedup["ngram_size"] == 13 and dedup["surviving_overlaps"] == 0
    assert dedup["eval_sets"] == {"MATH-500": 1, "AIME-2024-2026": 1, "dev_math": 1, "ifeval": 1}
    assert dedup["categories"]["math"]["removed"] == 2 and dedup["categories"]["general_qa"]["removed"] == 1
    assert dedup["categories"]["instruction_following"]["removed"] == 1
    math_detail = dedup["categories"]["math"]["detail"]["benchmarks"]["MATH-500"]
    assert (math_detail["exact"], math_detail["normalized"]) == (1, 1)
    assert dedup["categories"]["general_qa"]["detail"]["benchmarks"]["MATH-500"]["fuzzy_13gram"] == 1
    assert dedup["selected_rows_rechecked"] == len(selected)

    # Rows that share a template with each other are not leaks: both stay, and the report counts them.
    templated = _pools()
    stem = "Using the standard procedure described in the course notes for this unit please compute the value of item"
    templated["general_qa"][0]["messages"][0]["content"] = f"{stem} 17"
    templated["general_qa"][1]["messages"][0]["content"] = f"{stem} 23"
    kept, report = mix.remove_eval_overlap(templated, eval_sets)
    assert len(kept["general_qa"]) == len(templated["general_qa"])
    assert report["categories"]["general_qa"]["similar_training_rows_kept"] == 1
    assert report["categories"]["general_qa"]["removed"] == 0

    # The fail-closed check on its own: a leaking row in a finished mix is an error, an internal duplicate is not.
    mix.assert_no_eval_overlap(selected, eval_sets)
    mix.assert_no_eval_overlap(selected + [selected[0]], eval_sets)
    with pytest.raises(mix.EvalLeakError, match="math-0"):
        mix.assert_no_eval_overlap(selected + [exact], eval_sets)
    with pytest.raises(mix.EvalLeakError):
        mix.assert_no_eval_overlap([fuzzy], eval_sets)
    mix.assert_no_eval_overlap([exact], {})


def test_build_mix_manifest_provenance_and_cli(tmp_path, capsys):
    pools = _pools()
    for row in pools["math"][:50]:
        row["source"], row["license"] = "synthetic/math-b", "mit"
    selected, manifest = mix.build_mix(
        pools, mix.count_supervised_tokens_whitespace, seed=2, counter_name="whitespace"
    )
    assert manifest["supervised_token_counter"] == "whitespace"
    assert manifest["share_ranges"]["math"] == [0.75, 0.80]
    provenance = manifest["provenance"]
    assert set(provenance) == {f"synthetic/{c}" for c in mix.CATEGORIES} | {"synthetic/math-b"}
    assert provenance["synthetic/math-b"]["license"] == "mit"
    assert provenance["synthetic/math"]["license"] == "apache-2.0"
    assert sum(entry["rows"] for entry in provenance.values()) == len(selected) == manifest["balance"]["rows"]
    assert sum(e["supervised_tokens"] for e in provenance.values()) == manifest["balance"]["supervised_tokens"]
    assert len(manifest["jsonl_sha256"]) == 64
    clash = [dict(selected[0], license="gpl"), selected[0]]
    with pytest.raises(ValueError, match="two licenses"):
        mix.provenance(clash, mix.count_supervised_tokens_whitespace)

    arguments = []
    for category, rows in _pools().items():
        path = tmp_path / f"{category}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        arguments += ["--input", f"{category}={path}"]
    sealed = tmp_path / "sealed.jsonl"
    sealed.write_text(json.dumps({"problem": _pools()["math"][7]["messages"][0]["content"]}) + "\n", encoding="utf-8")
    out, manifest_path = tmp_path / "mix.jsonl", tmp_path / "mix.json"
    arguments += ["--eval-set", f"MATH-500={sealed}:problem", "--out", str(out), "--manifest", str(manifest_path)]
    assert mix.main(arguments + ["--whitespace-counter", "--share", "math=0.78", "--share", "general_qa=0.07",
                                 "--share", "tool_calling=0.06"]) == 0
    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert written["balance"]["categories"]["math"]["target_share"] == 0.78
    assert written["dedup"]["categories"]["math"]["removed"] == 1
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert "math-7" not in {row["id"] for row in rows} and len(rows) == written["balance"]["rows"]
    printed = capsys.readouterr().out
    assert "math:" in printed and "(target 0.78)" in printed and f"wrote {len(rows)} rows" in printed
    with pytest.raises(SystemExit, match="exactly one of"):
        mix.main(arguments)
    with pytest.raises(SystemExit, match="name=value"):
        mix.main(["--input", "math", "--out", str(out), "--manifest", str(manifest_path), "--whitespace-counter"])


# ---------------------------------------------------------------------------
# Multi-turn assistant mask
# ---------------------------------------------------------------------------

BOS, USER, MODEL, NEWLINE = 2, 9001, 9002, 107
TURN, END_TURN, CALL, END_CALL, RESPONSE, END_RESPONSE = 105, 106, 48, 49, 50, 51
CHANNEL, END_CHANNEL, THOUGHT = 100, 101, 45518
TOKENS = mix.Gemma4MaskTokens(model_role_ids=(MODEL, NEWLINE))


def _tool_round() -> tuple[list[int], dict[str, list[int]]]:
    """``<bos><|turn>user ... <turn|> <|turn>model <call> <|tool_response> reply <tool_response|> answer <turn|>``."""
    parts = {
        "prompt": [BOS, TURN, USER, NEWLINE, 11, 12, 13, END_TURN, NEWLINE],
        "header": [TURN, MODEL, NEWLINE],
        "call": [CALL, 21, 22, 23, END_CALL, RESPONSE],
        "reply": [31, 32, 33, END_RESPONSE],
        "answer": [41, 42, 43, END_TURN],
        "tail": [NEWLINE],
    }
    ids = [token for part in parts.values() for token in part]
    return ids, parts


def _spans(parts: dict[str, list[int]]) -> dict[str, range]:
    spans, start = {}, 0
    for name, tokens in parts.items():
        spans[name] = range(start, start + len(tokens))
        start += len(tokens)
    return spans


def test_multiturn_mask_supervises_call_stop_and_answer_only():
    ids, parts = _tool_round()
    spans = _spans(parts)
    labels = mix.build_gemma4_multiturn_assistant_mask(ids, TOKENS)
    assert len(labels) == len(ids)
    for name in ("prompt", "header", "reply", "tail"):
        assert all(labels[i] == IGNORE for i in spans[name]), name
    for name in ("call", "answer"):
        assert [labels[i] for i in spans[name]] == parts[name], name
    assert labels[spans["call"][-1]] == RESPONSE          # the stop a served turn ends on is trained
    assert labels[spans["reply"][-1]] == IGNORE           # <tool_response|> closes the reply and is masked with it
    assert labels[spans["answer"][-1]] == END_TURN

    report = mix.validate_gemma4_tool_call_mask(ids, labels, TOKENS)
    assert report == {
        "num_tool_calls": 1,
        "num_tool_replies": 1,
        "supervised_tokens": len(parts["call"]) + len(parts["answer"]),
        "masked_tokens": len(ids) - len(parts["call"]) - len(parts["answer"]),
        "final_answer_tokens": 4,
    }


def test_multiturn_mask_variants():
    # Two tool rounds in one model turn, then the answer.
    ids = [BOS, TURN, USER, NEWLINE, 11, END_TURN, NEWLINE, TURN, MODEL, NEWLINE,
           CALL, 21, END_CALL, RESPONSE, 31, END_RESPONSE,
           CALL, 22, END_CALL, RESPONSE, 32, 33, END_RESPONSE,
           41, 42, END_TURN]  # fmt: skip
    labels = mix.build_gemma4_multiturn_assistant_mask(ids, TOKENS)
    supervised = [i for i, label in enumerate(labels) if label != IGNORE]
    expected = [CALL, 21, END_CALL, RESPONSE, CALL, 22, END_CALL, RESPONSE, 41, 42, END_TURN]
    assert [ids[i] for i in supervised] == expected
    assert mix.validate_gemma4_tool_call_mask(ids, labels, TOKENS)["num_tool_calls"] == 2

    # A thought channel is the model's own output and is trained; a second user turn is masked again.
    ids = [TURN, USER, NEWLINE, 11, END_TURN, NEWLINE,
           TURN, MODEL, NEWLINE, CHANNEL, THOUGHT, NEWLINE, 61, END_CHANNEL, 41, END_TURN, NEWLINE,
           TURN, USER, NEWLINE, 12, END_TURN, NEWLINE,
           TURN, MODEL, NEWLINE, 42, END_TURN]  # fmt: skip
    labels = mix.build_gemma4_multiturn_assistant_mask(ids, TOKENS)
    expected = [CHANNEL, THOUGHT, NEWLINE, 61, END_CHANNEL, 41, END_TURN, 42, END_TURN]
    assert [l for l in labels if l != IGNORE] == expected

    # With thinking off the template writes an empty closed thought channel after the header: not the model's.
    prefix = (CHANNEL, THOUGHT, NEWLINE, END_CHANNEL)
    off = mix.Gemma4MaskTokens(model_role_ids=(MODEL, NEWLINE), unsupervised_turn_prefixes=(prefix,))
    ids = [TURN, USER, NEWLINE, 11, END_TURN, NEWLINE, TURN, MODEL, NEWLINE, *prefix, 41, END_TURN]
    assert [l for l in mix.build_gemma4_multiturn_assistant_mask(ids, off) if l != IGNORE] == [41, END_TURN]
    assert sum(l != IGNORE for l in mix.build_gemma4_multiturn_assistant_mask(ids, TOKENS)) == 6

    # A row that ends on the call trains the call and its stop, and nothing else.
    ids = [TURN, USER, NEWLINE, 11, END_TURN, NEWLINE, TURN, MODEL, NEWLINE, CALL, 21, END_CALL, RESPONSE]
    labels = mix.build_gemma4_multiturn_assistant_mask(ids, TOKENS)
    assert [l for l in labels if l != IGNORE] == [CALL, 21, END_CALL, RESPONSE]
    assert mix.validate_gemma4_tool_call_mask(ids, labels, TOKENS, require_final_answer=False)["num_tool_replies"] == 0
    with pytest.raises(ValueError, match="ends on a tool call"):
        mix.validate_gemma4_tool_call_mask(ids, labels, TOKENS)

    # No model turn at all, and a turn whose role is not the model's: nothing is supervised.
    assert set(mix.build_gemma4_multiturn_assistant_mask([TURN, USER, NEWLINE, 11, END_TURN], TOKENS)) == {IGNORE}
    with pytest.raises(ValueError):
        mix.Gemma4MaskTokens(model_role_ids=())


def test_validator_rejects_each_wrong_mask():
    ids, parts = _tool_round()
    spans = _spans(parts)
    good = mix.build_gemma4_multiturn_assistant_mask(ids, TOKENS)

    def broken(position: int, value: int) -> list[int]:
        labels = list(good)
        labels[position] = value
        return labels

    cases = [
        (broken(spans["call"][1], IGNORE), "tool call tokens are masked"),
        (broken(spans["call"][-1], IGNORE), "tool call tokens are masked"),           # the <|tool_response> stop
        (broken(spans["reply"][0], ids[spans["reply"][0]]), "tool reply tokens are supervised"),
        (broken(spans["reply"][-1], END_RESPONSE), "tool reply tokens are supervised"),
        (broken(spans["prompt"][4], ids[spans["prompt"][4]]), "outside the model's own output"),
        (broken(spans["header"][1], MODEL), "outside the model's own output"),
        (broken(spans["answer"][1], IGNORE), "a token the model writes is masked"),
        (broken(spans["answer"][-1], IGNORE), "a token the model writes is masked"),   # the closing <turn|>
        (broken(spans["answer"][0], 999), "label differs from its input id"),
    ]
    for labels, reason in cases:
        with pytest.raises(ValueError, match=reason):
            mix.validate_gemma4_tool_call_mask(ids, labels, TOKENS)
    with pytest.raises(ValueError, match="labels"):
        mix.validate_gemma4_tool_call_mask(ids, good[:-1], TOKENS)

    plain = [TURN, USER, NEWLINE, 11, END_TURN, NEWLINE, TURN, MODEL, NEWLINE, 41, END_TURN]
    with pytest.raises(ValueError, match="holds no tool call"):
        mix.validate_gemma4_tool_call_mask(plain, mix.build_gemma4_multiturn_assistant_mask(plain, TOKENS), TOKENS)
    unclosed = [TURN, MODEL, NEWLINE, CALL, 21]
    with pytest.raises(ValueError, match="never closed"):
        unclosed_labels = mix.build_gemma4_multiturn_assistant_mask(unclosed, TOKENS)
        mix.validate_gemma4_tool_call_mask(unclosed, unclosed_labels, TOKENS)
    no_stop = [TURN, MODEL, NEWLINE, CALL, 21, END_CALL, 41, END_TURN]
    with pytest.raises(ValueError, match="not followed by"):
        mix.validate_gemma4_tool_call_mask(no_stop, mix.build_gemma4_multiturn_assistant_mask(no_stop, TOKENS), TOKENS)
    # The answer must run through <turn|>.
    cut = ids[: spans["answer"][-1]]
    with pytest.raises(ValueError, match="not supervised through"):
        mix.validate_gemma4_tool_call_mask(cut, mix.build_gemma4_multiturn_assistant_mask(cut, TOKENS), TOKENS)


def test_tokenizer_counter_counts_unmasked_labels():
    ids, parts = _tool_round()

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            known = {"model\n": [MODEL, NEWLINE]}
            known["<|channel>thought\n<channel|>"] = [CHANNEL, THOUGHT, NEWLINE, END_CHANNEL]
            return known[text]

        def convert_tokens_to_ids(self, token):
            return {"<|turn>": TURN, "<turn|>": END_TURN, "<|tool_call>": CALL, "<tool_call|>": END_CALL,
                    "<|tool_response>": RESPONSE, "<tool_response|>": END_RESPONSE}[token]

        def apply_chat_template(self, messages, **kwargs):
            self.kwargs = kwargs
            return ids

    tokenizer = Tokenizer()
    tokens = mix.Gemma4MaskTokens.from_tokenizer(tokenizer)
    assert tokens.model_role_ids == (MODEL, NEWLINE) and tokens.tool_response_end == END_RESPONSE
    assert tokens.unsupervised_turn_prefixes == ((CHANNEL, THOUGHT, NEWLINE, END_CHANNEL),)
    count = mix.make_tokenizer_counter(tokenizer)
    row = {"id": "t", "messages": [{"role": "user", "content": "q"}], "thinking": False}
    row["tools"] = [{"type": "function"}]
    assert count(row) == len(parts["call"]) + len(parts["answer"])
    assert tokenizer.kwargs == {
        "tokenize": True, "add_generation_prompt": False, "tools": [{"type": "function"}], "enable_thinking": False,
    }  # fmt: skip
