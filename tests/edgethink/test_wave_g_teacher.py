"""Wave G teacher client: the dollar cap, the gold never leaving the host, the key never written, and the native
Gemma 4 training row a teacher response becomes."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_g_teacher as teacher  # noqa: E402
from evaluation.gemma4_tokenizer import NO_THINK_SENTINEL  # noqa: E402

FAKE_KEY = "tst_" + "k" * 41
GOLD = "GOLD-SENTINEL-913"
ITEMS = [{"id": f"q{i}", "question": f"What is {i} + {i}?", "gold": GOLD} for i in range(6)]


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv(teacher.KEY_ENV, FAKE_KEY)


class FakeApi:
    """Records every byte a request would send and answers with a fixed usage."""

    def __init__(self, usage=None, status=200, raise_first=False, echo_key=False):
        self.sent: list[str] = []
        self.usage = usage or {"prompt_tokens": 40, "completion_tokens": 100}
        self.status = status
        self.raise_first = raise_first
        self.echo_key = echo_key
        self.lock = threading.Lock()

    def __call__(self, url, headers, payload, timeout):
        with self.lock:
            self.sent.append(url + json.dumps(headers) + json.dumps(payload))
            first = len(self.sent) == 1
        if self.raise_first and first:
            raise TimeoutError("read timed out")
        if self.status != 200:
            return self.status, {"error": "busy " + (FAKE_KEY if self.echo_key else "")}
        message = {"role": "assistant", "content": "The sum is \\boxed{2}.", "reasoning_content": "Add them."}
        if self.echo_key:
            message["content"] += " " + FAKE_KEY
        return 200, {"choices": [{"message": message, "finish_reason": "stop"}], "usage": self.usage}


def test_worst_case_is_prompt_byte_bound_plus_max_tokens_at_list_price():
    messages = teacher.request_messages({"id": "a", "question": "What is 1 + 1?"})
    bound = sum(len(m["content"].encode("utf-8")) for m in messages) + teacher.PROMPT_TOKEN_OVERHEAD
    assert teacher.prompt_token_bound(messages) == bound
    expected = (bound * 0.30 + 1000 * 1.20) / 1e6
    assert teacher.worst_case_usd(teacher.CHEAP_MODEL, messages, 1000) == pytest.approx(expected)
    assert teacher.cost_from_usage(teacher.PRO_MODEL, {"prompt_tokens": 10**6, "completion_tokens": 10**6}) == \
        pytest.approx(1.32 + 3.96)


def test_budget_never_lets_spent_plus_reserved_pass_the_cap():
    budget = teacher.Budget(1.0)
    assert budget.reserve(0.6)
    assert not budget.reserve(0.5)            # 0.6 + 0.5 > 1.0
    budget.settle(0.6, 0.1)
    assert budget.reserve(0.9) and not budget.reserve(0.01)
    assert budget.refused == 2 and budget.spent == pytest.approx(0.1)


def test_run_sends_no_request_whose_worst_case_would_pass_the_cap(tmp_path):
    worst = teacher.worst_case_usd(teacher.CHEAP_MODEL, teacher.request_messages(ITEMS[0]), 2000)
    cap = worst * 2.5                                    # room for two reservations, never a third at once
    api = FakeApi(usage={"prompt_tokens": 40, "completion_tokens": 2000})  # each costs about its worst case
    ledger = teacher.run(ITEMS, out_dir=tmp_path, model=teacher.CHEAP_MODEL, cap_usd=cap, max_tokens=2000,
                         concurrency=4, launch=True, post=api)
    assert ledger["spent_usd"] <= cap
    assert ledger["succeeded"] == len(api.sent) == 2
    assert ledger["refused_by_cap"] >= 4


def test_a_retry_is_reserved_and_counted_against_the_cap(tmp_path):
    item = ITEMS[:1]
    worst = teacher.worst_case_usd(teacher.CHEAP_MODEL, teacher.request_messages(item[0]), 500)
    api = FakeApi(raise_first=True)
    ledger = teacher.run(item, out_dir=tmp_path, model=teacher.CHEAP_MODEL, cap_usd=1.0, max_tokens=500,
                         concurrency=1, launch=True, post=api)
    record = json.loads((tmp_path / "responses.jsonl").read_text(encoding="utf-8"))
    assert record["attempts"] == 2 and len(api.sent) == 2
    actual = teacher.cost_from_usage(teacher.CHEAP_MODEL, api.usage)
    assert ledger["spent_usd"] == pytest.approx(worst + actual)   # the timed-out attempt is charged its worst case
    # With room for only one attempt the retry is not sent.
    api2 = FakeApi(raise_first=True)
    teacher.run(item, out_dir=tmp_path / "tight", model=teacher.CHEAP_MODEL, cap_usd=worst * 1.5, max_tokens=500,
                concurrency=1, launch=True, post=api2)
    assert len(api2.sent) == 1


def test_at_most_one_retry(tmp_path):
    api = FakeApi(status=503)
    teacher.run(ITEMS[:1], out_dir=tmp_path, model=teacher.CHEAP_MODEL, cap_usd=1.0, max_tokens=100,
                concurrency=1, launch=True, post=api)
    assert len(api.sent) == 1 + teacher.MAX_RETRIES == 2


def test_gold_is_never_sent(tmp_path):
    api = FakeApi()
    teacher.run(ITEMS, out_dir=tmp_path, model=teacher.CHEAP_MODEL, cap_usd=1.0, max_tokens=100, launch=True, post=api)
    assert len(api.sent) == len(ITEMS)
    assert all(GOLD not in sent for sent in api.sent)
    assert all(set(json.loads(line)["request"]) == {"messages", "max_tokens", "temperature"}
               for line in (tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines())


def test_dry_run_sends_nothing(tmp_path):
    api = FakeApi()
    ledger = teacher.run(ITEMS, out_dir=tmp_path, model=teacher.CHEAP_MODEL, cap_usd=1.0, max_tokens=100, post=api)
    assert api.sent == [] and not (tmp_path / "responses.jsonl").exists()
    assert ledger["to_query"] == len(ITEMS) and ledger["worst_case_usd_with_retries"] > 0


@pytest.mark.parametrize("status", [200, 503])
def test_key_is_never_written_even_when_the_service_echoes_it(tmp_path, status):
    api = FakeApi(status=status, echo_key=True)
    teacher.run(ITEMS[:2], out_dir=tmp_path, model=teacher.CHEAP_MODEL, cap_usd=1.0, max_tokens=100,
                launch=True, post=api)
    assert any(FAKE_KEY in sent for sent in api.sent)              # the header did carry it
    for path in tmp_path.iterdir():
        assert FAKE_KEY not in path.read_text(encoding="utf-8")


def test_finished_items_are_not_queried_again(tmp_path):
    api = FakeApi()
    teacher.run(ITEMS[:3], out_dir=tmp_path, model=teacher.CHEAP_MODEL, cap_usd=1.0, max_tokens=100,
                launch=True, post=api)
    teacher.run(ITEMS[:3], out_dir=tmp_path, model=teacher.CHEAP_MODEL, cap_usd=1.0, max_tokens=100,
                launch=True, post=api)
    assert len(api.sent) == 3


def test_think_tags_are_parsed_when_no_reasoning_field():
    assert teacher.parse_message({"content": "<think>work</think>The answer"}) == ("work", "The answer")
    assert teacher.parse_message({"content": "x", "reasoning_content": "r"}) == ("r", "x")


RESPONSE = {"model": teacher.CHEAP_MODEL, "error": None, "finish_reason": "stop",
            "reasoning": "\nAdd 3 and 3 to get 6.\n", "answer": "The sum is \\boxed{6}.\n"}


def test_training_row_is_a_native_gemma4_thinking_turn():
    item = {"id": "q3", "question": "What is 3 + 3?", "gold": GOLD}
    row = teacher.to_gemma_training_row(item, RESPONSE)
    assert row["thinking"] is True and row["messages"][0]["role"] == "user"
    assert row["messages"][0]["content"] != NO_THINK_SENTINEL
    assert row["messages"][-1] == {"role": "assistant", "content": "The sum is \\boxed{6}.",
                                   "reasoning_content": "Add 3 and 3 to get 6."}
    assert GOLD not in json.dumps(row)
    text = teacher.render_training_row(row)
    teacher.check_rendered_row(text)
    model_turn = text.split("<|turn>model\n", 1)[1]
    assert model_turn == "<|channel>thought\nAdd 3 and 3 to get 6.<channel|>The sum is \\boxed{6}.<turn|>\n"


def test_check_rendered_row_rejects_broken_structure():
    good = "<bos><|turn>user\nq<turn|>\n<|turn>model\n<|channel>thought\nr<channel|>a<turn|>\n"
    teacher.check_rendered_row(good)
    for bad in (
        good.replace("<|turn>model\n", "<|turn>model\n<|turn>model\n"),         # duplicate header
        good.replace("<|channel>thought\nr<channel|>", ""),                      # no thought channel
        good.replace("a<turn|>", "a<channel|><turn|>"),                          # second channel closer
        good.replace("a<turn|>", "a<eos><turn|>"),                               # eos inside the turn
        good.replace("a<turn|>\n", "a"),                                         # no turn end
    ):
        with pytest.raises(ValueError):
            teacher.check_rendered_row(bad)


@pytest.mark.parametrize("change", [
    {"error": "HTTP 503"},
    {"finish_reason": "length"},
    {"reasoning": "  "},
    {"answer": ""},
    {"answer": "x<turn|>"},
    {"reasoning": "a<channel|>b"},
])
def test_converter_refuses_responses_that_cannot_be_clean_turns(change):
    with pytest.raises(ValueError):
        teacher.to_gemma_training_row({"id": "q", "question": "q?"}, {**RESPONSE, **change})


def test_scrub_removes_the_key():
    assert teacher.scrub(f"a {FAKE_KEY} b") == "a [REDACTED] b"
