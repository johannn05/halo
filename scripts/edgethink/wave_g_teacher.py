"""Wave G teacher client: expert corrections from a Baseten-hosted DeepSeek model, under a hard dollar cap.

Dry run by default; ``--launch`` spends. Before every request (a retry included) the worst-case cost of that request,
an upper bound on its prompt tokens plus ``max_tokens`` at the output price, is reserved against ``--cap-usd``; a
request whose reservation would pass the cap is not sent. The item's gold answer is never sent and the API key is
never written: it is read from ``BASETEN_API_KEY`` inside this process and scrubbed from every saved record.

    python scripts/edgethink/wave_g_teacher.py --items ITEMS.jsonl --out-dir logs/wave_g/teacher_run1 \
        --cap-usd 0.50 --max-tokens 4096 [--launch] [--model deepseek-ai/DeepSeek-V4-Pro-0813 --allow-pro]

Items JSONL: ``{"id": ..., "question": ... (or "prompt"), "gold": ...}``. Outputs in ``--out-dir``:
``responses.jsonl`` (one record per item: request messages, reasoning, answer, usage, cost) and ``ledger.json``.
``to_gemma_training_row`` turns a teacher response into a native Gemma 4 thinking-on training row.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

REPO = Path(__file__).resolve().parents[2]
for path in (REPO, REPO / "scripts" / "edgethink"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluation.gemma4_tokenizer import (  # noqa: E402
    CHANNEL_END,
    CHANNEL_START,
    EDGETHINK_TRAIN_TEMPLATE,
    EOS,
    MODEL_TURN_PREFIX,
    THOUGHT_PREFIX,
    TURN_END,
    TURN_START,
    assistant_message_from_generated,
    render_chat_template,
)
from evaluation.prompting import math_messages  # noqa: E402

INFERENCE_URL = "https://inference.baseten.co/v1"
KEY_ENV = "BASETEN_API_KEY"
CHEAP_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
PRO_MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
# USD per million tokens, read 2026-12-07 from PRICE_SOURCE. Cached input is cheaper; the cap uses the full price.
PRICES_USD_PER_MTOK: dict[str, dict[str, float]] = {
    CHEAP_MODEL: {"input": 0.30, "output": 1.20},
    PRO_MODEL: {"input": 1.32, "output": 3.96},
}
PRICE_SOURCE = "https://www.baseten.co/pricing (Model APIs), read 2026-12-07"
# Chat-template tokens around the user's text; a byte-level BPE never yields more tokens than UTF-8 bytes.
PROMPT_TOKEN_OVERHEAD = 64
MAX_CONCURRENCY = 4
MAX_RETRIES = 1
SPECIAL_MARKERS = (CHANNEL_START, CHANNEL_END, TURN_START, TURN_END, EOS, "<|think|>")


def require_key() -> str:
    key = os.environ.get(KEY_ENV, "")
    if not key:
        raise SystemExit(f"{KEY_ENV} is not set")
    return key


def scrub(text: str) -> str:
    """``text`` with the API key, if set, replaced."""
    key = os.environ.get(KEY_ENV, "")
    return text.replace(key, "[REDACTED]") if len(key) >= 8 else text


def cost_from_usage(model: str, usage: Mapping[str, Any]) -> float:
    price = PRICES_USD_PER_MTOK[model]
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    return (prompt * price["input"] + completion * price["output"]) / 1e6


def item_question(item: Mapping[str, Any]) -> str:
    question = item.get("question", item.get("prompt"))
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"item {item.get('id')!r} has no question or prompt text")
    return question


def request_messages(item: Mapping[str, Any]) -> list[dict[str, str]]:
    """What the teacher sees: the question in the project's math wording, and nothing else of the item."""
    return math_messages(item_question(item))


def prompt_token_bound(messages: list[dict[str, str]]) -> int:
    return sum(len(m["content"].encode("utf-8")) for m in messages) + PROMPT_TOKEN_OVERHEAD


def worst_case_usd(model: str, messages: list[dict[str, str]], max_tokens: int) -> float:
    price = PRICES_USD_PER_MTOK[model]
    return (prompt_token_bound(messages) * price["input"] + max_tokens * price["output"]) / 1e6


class Budget:
    """Reserve-then-settle accounting. ``spent + reserved`` never exceeds ``cap``."""

    def __init__(self, cap_usd: float) -> None:
        self.cap = cap_usd
        self.spent = 0.0
        self.reserved = 0.0
        self.refused = 0
        self._lock = threading.Lock()

    def reserve(self, amount: float) -> bool:
        with self._lock:
            if self.spent + self.reserved + amount > self.cap + 1e-12:
                self.refused += 1
                return False
            self.reserved += amount
            return True

    def settle(self, reserved: float, actual: float) -> None:
        """Release a reservation and charge what the request cost. A request that may have been billed without a
        usage report is charged its whole reservation."""
        with self._lock:
            self.reserved -= reserved
            self.spent += actual


def build_payload(model: str, item: Mapping[str, Any], max_tokens: int, temperature: float) -> dict[str, Any]:
    return {"model": model, "messages": request_messages(item), "max_tokens": max_tokens, "temperature": temperature}


def parse_message(message: Mapping[str, Any]) -> tuple[str, str]:
    """``(reasoning, answer)`` of a chat message: ``reasoning_content`` (or ``reasoning``), else ``<think>`` tags."""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    content = message.get("content") or ""
    if not reasoning and "</think>" in content:
        head, content = content.split("</think>", 1)
        reasoning = head.replace("<think>", "", 1)
    return reasoning, content


def post_with_requests(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float):
    import requests  # noqa: PLC0415

    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    try:
        body = response.json()
    except ValueError:
        body = {"text": response.text[:500]}
    return response.status_code, body


def query_item(
    item: Mapping[str, Any],
    *,
    model: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    budget: Budget,
    post: Callable[..., tuple[int, Any]],
) -> dict[str, Any]:
    payload = build_payload(model, item, max_tokens, temperature)
    worst = worst_case_usd(model, payload["messages"], max_tokens)
    record: dict[str, Any] = {
        "id": item["id"], "model": model, "request": {k: v for k, v in payload.items() if k != "model"},
        "worst_case_usd_per_attempt": worst, "attempts": 0, "cost_usd": 0.0,
    }
    for attempt in range(1 + MAX_RETRIES):
        if not budget.reserve(worst):
            record["error"] = "cap: worst-case reservation would exceed --cap-usd; not sent"
            break
        record["attempts"] = attempt + 1
        started = time.monotonic()
        try:
            status, body = post(f"{INFERENCE_URL}/chat/completions",
                                {"Authorization": f"Api-Key {require_key()}"}, payload, timeout)
        except Exception as error:  # a timeout may still have been billed: charge the reservation
            budget.settle(worst, worst)
            record["cost_usd"] += worst
            record["error"] = f"{type(error).__name__}: {scrub(str(error))[:300]}"
            continue
        record["latency_s"] = round(time.monotonic() - started, 3)
        record["http_status"] = status
        usage = body.get("usage") if isinstance(body, dict) else None
        if status == 200 and isinstance(usage, dict):
            actual = cost_from_usage(model, usage)
            budget.settle(worst, actual)
            record["cost_usd"] += actual
            choice = (body.get("choices") or [{}])[0]
            reasoning, answer = parse_message(choice.get("message") or {})
            record.update(usage=usage, finish_reason=choice.get("finish_reason"), reasoning=reasoning,
                          answer=answer, error=None)
            return record
        # 4xx before generation is not billed; anything else without usage is charged its reservation.
        charged = 0.0 if status in (400, 401, 403, 404, 422, 429) else worst
        budget.settle(worst, charged)
        record["cost_usd"] += charged
        record["error"] = f"HTTP {status}: {scrub(json.dumps(body))[:300]}"
    return record


def read_items(path: Path) -> list[dict[str, Any]]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [item.get("id") for item in items]
    if None in ids or len(set(ids)) != len(ids):
        raise ValueError("every item needs a unique id")
    for item in items:
        item_question(item)
    return items


def run(
    items: list[dict[str, Any]],
    *,
    out_dir: Path,
    model: str,
    cap_usd: float,
    max_tokens: int,
    temperature: float = 0.6,
    concurrency: int = MAX_CONCURRENCY,
    timeout: float = 600.0,
    launch: bool = False,
    post: Optional[Callable[..., tuple[int, Any]]] = None,
) -> dict[str, Any]:
    if model not in PRICES_USD_PER_MTOK:
        raise ValueError(f"no price for {model!r}")
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(f"concurrency must be 1..{MAX_CONCURRENCY}")
    out_dir.mkdir(parents=True, exist_ok=True)
    responses_path = out_dir / "responses.jsonl"
    done = set()
    if responses_path.exists():
        for line in responses_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("error") is None:
                done.add(rec["id"])
    todo = [item for item in items if item["id"] not in done]
    worst_each = [worst_case_usd(model, request_messages(item), max_tokens) for item in todo]
    ledger: dict[str, Any] = {
        "model": model, "price_usd_per_mtok": PRICES_USD_PER_MTOK[model], "price_source": PRICE_SOURCE,
        "cap_usd": cap_usd, "max_tokens": max_tokens, "temperature": temperature, "concurrency": concurrency,
        "items": len(items), "already_done": len(done), "to_query": len(todo),
        "worst_case_usd_no_retries": sum(worst_each), "worst_case_usd_with_retries": sum(worst_each) * (1 + MAX_RETRIES),
        "launch": launch, "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    if launch and todo:
        require_key()
        budget = Budget(cap_usd)
        lock = threading.Lock()
        records: list[dict[str, Any]] = []

        def work(item: dict[str, Any]) -> None:
            rec = query_item(item, model=model, max_tokens=max_tokens, temperature=temperature, timeout=timeout,
                             budget=budget, post=post or post_with_requests)
            with lock:
                records.append(rec)
                with responses_path.open("a", encoding="utf-8") as handle:
                    handle.write(scrub(json.dumps(rec, ensure_ascii=False)) + "\n")

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(work, todo))
        ok = [r for r in records if r.get("error") is None]
        ledger.update(
            sent_requests=sum(r["attempts"] for r in records), succeeded=len(ok), failed=len(records) - len(ok),
            refused_by_cap=budget.refused, spent_usd=budget.spent,
            prompt_tokens=sum(r["usage"].get("prompt_tokens", 0) for r in ok),
            completion_tokens=sum(r["usage"].get("completion_tokens", 0) for r in ok),
            truncated=sum(r.get("finish_reason") == "length" for r in ok),
        )
    ledger["ended_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (out_dir / "ledger.json").write_text(scrub(json.dumps(ledger, indent=2)) + "\n", encoding="utf-8")
    return ledger


def to_gemma_training_row(item: Mapping[str, Any], teacher_response: Mapping[str, Any]) -> dict[str, Any]:
    """A thinking-on training row in the stored SFT form: the user turn in the project's math wording, then an
    assistant message whose ``reasoning_content`` the training template writes into Gemma 4's thought channel.

    Raises ``ValueError`` for a response that cannot be a clean native turn: an error, a truncated generation, an
    empty thought or answer, or text holding Gemma 4's own control tokens."""
    if teacher_response.get("error") is not None:
        raise ValueError("teacher response carries an error")
    if teacher_response.get("finish_reason") not in (None, "stop"):
        raise ValueError(f"teacher response finished with {teacher_response.get('finish_reason')!r}, not stop")
    reasoning = (teacher_response.get("reasoning") or "").strip()
    answer = (teacher_response.get("answer") or "").strip()
    if not reasoning or not answer:
        raise ValueError("teacher response needs a non-empty reasoning and answer")
    for marker in SPECIAL_MARKERS:
        if marker in reasoning or marker in answer:
            raise ValueError(f"teacher text holds the Gemma 4 control token {marker!r}")
    message = assistant_message_from_generated(f"{THOUGHT_PREFIX}{reasoning}{CHANNEL_END}{answer}")
    messages = [*request_messages(item), message]
    return {"id": f"wave_g/{item['id']}", "source": f"teacher:{teacher_response.get('model')}", "thinking": True,
            "messages": messages}


def render_training_row(row: Mapping[str, Any]) -> str:
    """The row as the pinned training template writes it."""
    template = EDGETHINK_TRAIN_TEMPLATE.read_bytes().decode("utf-8").replace("\r\n", "\n")
    return render_chat_template(template, row["messages"], enable_thinking=True)


def check_rendered_row(text: str) -> None:
    """Raise unless the rendered row has one model turn holding exactly one closed thought channel and ending on the
    turn token, with no ``<eos>`` inside it."""
    if text.count(MODEL_TURN_PREFIX) != 1:
        raise ValueError("rendered row needs exactly one model header")
    turn = text.split(MODEL_TURN_PREFIX, 1)[1]
    if not turn.startswith(THOUGHT_PREFIX):
        raise ValueError("model turn does not open with the thought channel")
    if turn.count(CHANNEL_START) != 1 or turn.count(CHANNEL_END) != 1:
        raise ValueError("model turn needs exactly one thought channel")
    if turn.rstrip("\n").count(TURN_END) != 1 or not turn.rstrip("\n").endswith(TURN_END):
        raise ValueError("model turn must end on exactly one turn token")
    if EOS in turn:
        raise ValueError("model turn holds <eos>")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=CHEAP_MODEL, choices=sorted(PRICES_USD_PER_MTOK))
    parser.add_argument("--allow-pro", action="store_true", help=f"required to use {PRO_MODEL}")
    parser.add_argument("--cap-usd", type=float, required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--concurrency", type=int, default=MAX_CONCURRENCY)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--launch", action="store_true", help="send requests (spends money)")
    args = parser.parse_args()
    if args.model == PRO_MODEL and not args.allow_pro:
        parser.error(f"{PRO_MODEL} needs --allow-pro")
    if args.cap_usd <= 0 or args.cap_usd > 1.00:
        parser.error("--cap-usd must be in (0, 1.00], the Wave G phase cap")
    ledger = run(read_items(args.items), out_dir=args.out_dir, model=args.model, cap_usd=args.cap_usd,
                 max_tokens=args.max_tokens, temperature=args.temperature, concurrency=args.concurrency,
                 timeout=args.timeout, launch=args.launch)
    print(json.dumps(ledger, indent=2))


if __name__ == "__main__":
    main()
