"""Generation backends for the local evaluations: one request type, three ways to answer it.

``ToyBackend``
    A deterministic stand-in that needs no model. It reads the gold answer carried with a request and writes a
    correct, well-formed completion for a fixed fraction of the requests and a flawed one for the rest. It exists
    so that the evaluation scripts can be run end to end on a CPU; its scores say nothing about any model.
``VLLMBackend``
    A vLLM server's ``/v1/completions`` route. The prompt is rendered locally with the model's chat template so the
    reply is the raw text, special tokens kept, which the format checks need.
``HFBackend``
    ``transformers`` generation in this process, optionally with the decoder linears fake-quantized to the W3 grid.

The second and third have not been run outside the Halo image.

A completion is ``{"id", "text", "num_tokens", "truncated"}``: text decoded with special tokens kept, the number of
generated tokens, and whether generation stopped at the token limit rather than at a stop token.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from evaluation.parsing import THOUGHT_END, THOUGHT_START
from evaluation.prompting import OPTION_LETTERS, render_gemma4_tool_call

END_OF_TURN = "<turn|>"
W3_TARGET_PREFIXES = ("model.language_model",)
W3_GROUP_SIZE = 64  # the active grid (amendment section 9); the library default is the pre-registered 128


@dataclass(frozen=True)
class GenerationSettings:
    """Decoding settings, identical for every request of a run. The sampling values are Gemma 4's own defaults."""

    max_new_tokens: int = 8192
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1 or self.temperature <= 0 or not 0 < self.top_p <= 1 or self.top_k < 1:
            raise ValueError(f"invalid generation settings: {self}")


@dataclass
class GenerationRequest:
    id: str
    messages: Sequence[Mapping[str, Any]]
    thinking: bool = True
    tools: Optional[Sequence[Mapping[str, Any]]] = None
    # What the toy backend answers from: ``{"kind": "math" | "mmlu" | "ifeval" | "bfcl", ...gold fields}``.
    meta: dict[str, Any] = field(default_factory=dict)


def _unit(*parts: Any) -> float:
    """A reproducible number in [0, 1) from the given parts."""
    digest = hashlib.sha256("\x1f".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _wrap(answer: str, thinking: bool, thought: str = "Working through it.") -> str:
    if not thinking:
        return f"{answer}{END_OF_TURN}"
    return f"{THOUGHT_START}{thought}{THOUGHT_END}{answer}{END_OF_TURN}"


class ToyBackend:
    """A mock backend. ``skill`` is the fraction of requests it answers correctly; lengths are pseudo-random."""

    name = "cpu-toy"

    def __init__(self, skill: float = 0.75, seed: int = 0, mean_tokens: int = 1500) -> None:
        if not 0.0 <= skill <= 1.0 or mean_tokens < 16:
            raise ValueError("skill must lie in [0, 1] and mean_tokens be at least 16")
        self.skill, self.seed, self.mean_tokens = skill, seed, mean_tokens

    def _answer(self, request: GenerationRequest, correct: bool) -> str:
        meta = request.meta
        kind = meta.get("kind")
        if kind == "math":
            boxed = meta["answer"] if correct else "no solution found"
            return f"The result is \\boxed{{{boxed}}}."
        if kind == "mmlu":
            gold = meta["answer"]
            wrong = OPTION_LETTERS[(OPTION_LETTERS.index(gold) + 1) % meta["num_options"]]
            return f"The answer is ({gold if correct else wrong})."
        if kind == "ifeval":
            # No constraint solver: the reply echoes the prompt in lower case without commas, whatever was asked.
            return str(request.messages[-1]["content"]).lower().replace(",", "")
        if kind == "bfcl":
            calls = meta["expected_calls"]
            if not calls:
                if correct:
                    return "None of the available tools applies to this request."
                return render_gemma4_tool_call("guess")
            if not correct:
                return "I would call a tool here."
            return "".join(render_gemma4_tool_call(call["name"], call["arguments"]) for call in calls)
        raise ValueError(f"the toy backend cannot answer a request of kind {kind!r}")

    def generate(self, requests: Sequence[GenerationRequest], settings: GenerationSettings) -> list[dict[str, Any]]:
        completions = []
        for request in requests:
            key = (self.seed, settings.seed, request.id)
            correct = _unit("correct", *key) < self.skill
            tokens = int(16 + 2 * (self.mean_tokens - 16) * _unit("length", *key))
            truncated = tokens >= settings.max_new_tokens
            text = self._answer(request, correct)
            if truncated:  # ran into the limit while still thinking: no answer, no end of turn
                text = f"{THOUGHT_START}Still working" if request.thinking else text[: len(text) // 2]
            else:
                text = _wrap(text, request.thinking)
            completions.append(
                {
                    "id": request.id,
                    "text": text,
                    "num_tokens": min(tokens, settings.max_new_tokens),
                    "truncated": truncated,
                }
            )
        return completions


def render_prompt(tokenizer: Any, request: GenerationRequest) -> str:
    """The prompt text of a request under the tokenizer's chat template, with thinking set explicitly."""
    return tokenizer.apply_chat_template(
        [dict(message) for message in request.messages],
        tools=list(request.tools) if request.tools else None,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=bool(request.thinking),
    )


class VLLMBackend:
    """Raw completions from a vLLM server. Not run outside the Halo image."""

    name = "vllm"

    def __init__(self, base_url: str, model: str, tokenizer: Any, *, concurrency: int = 16, timeout: float = 1800.0):
        import requests  # noqa: PLC0415

        self._session = requests.Session()
        self.base_url, self.model, self.tokenizer = base_url.rstrip("/"), model, tokenizer
        self.concurrency, self.timeout = concurrency, timeout

    def _one(self, request: GenerationRequest, settings: GenerationSettings, index: int) -> dict[str, Any]:
        body = {
            "model": self.model,
            "prompt": render_prompt(self.tokenizer, request),
            "max_tokens": settings.max_new_tokens,
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "top_k": settings.top_k,
            "seed": request_seed(settings, index),
            "skip_special_tokens": False,
            "add_special_tokens": False,
        }
        reply = self._session.post(f"{self.base_url}/v1/completions", json=body, timeout=self.timeout)
        reply.raise_for_status()
        payload = reply.json()
        choice = payload["choices"][0]
        return {
            "id": request.id,
            "text": choice["text"],
            "num_tokens": int(payload["usage"]["completion_tokens"]),
            "truncated": choice.get("finish_reason") == "length",
        }

    def generate(self, requests: Sequence[GenerationRequest], settings: GenerationSettings) -> list[dict[str, Any]]:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda pair: self._one(pair[1], settings, pair[0]), enumerate(requests)))


class HFBackend:
    """``transformers`` generation, one request at a time. Not run outside the Halo image.

    ``w3_grid`` wraps the decoder linears with the W3 fake quantizer before generating, which is how a master-shadow
    checkpoint or the BF16 base (W3 PTQ) is evaluated on the grid. A checkpoint that already stores snapped weights
    is loaded without it.
    """

    name = "transformers"

    def __init__(self, model: str, *, revision: Optional[str] = None, w3_grid: bool = False, device: str = "cuda:0"):
        import torch  # noqa: PLC0415
        import transformers  # noqa: PLC0415

        self._torch = torch
        version = tuple(int(part) for part in transformers.__version__.split(".")[:2])
        keyword = "dtype" if version >= (4, 56) else "torch_dtype"
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            model, revision=revision, **{keyword: torch.bfloat16}
        )
        self.model.to(device).eval()
        self.w3_manifest = None
        if w3_grid:
            from quantization import wrap_decoder_linears  # noqa: PLC0415

            self.w3_manifest = wrap_decoder_linears(
                self.model, group_size=W3_GROUP_SIZE, allowed_target_prefixes=W3_TARGET_PREFIXES
            )

    def generate(self, requests: Sequence[GenerationRequest], settings: GenerationSettings) -> list[dict[str, Any]]:
        torch = self._torch
        completions = []
        for index, request in enumerate(requests):
            prompt = render_prompt(self.tokenizer, request)
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            torch.manual_seed(settings.seed * 1_000_003 + index)
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=settings.temperature,
                    top_p=settings.top_p,
                    top_k=settings.top_k,
                    max_new_tokens=settings.max_new_tokens,
                )
            new_ids = output[0, inputs["input_ids"].shape[1] :].tolist()
            stops = set(self.model.generation_config.eos_token_id or [])
            completions.append(
                {
                    "id": request.id,
                    "text": self.tokenizer.decode(new_ids, skip_special_tokens=False),
                    "num_tokens": len(new_ids),
                    "truncated": len(new_ids) >= settings.max_new_tokens and new_ids[-1] not in stops,
                }
            )
        return completions


def encode_rendered(tokenizer: Any, text: str) -> list[int]:
    """Token ids of rendered text, which already carries its special tokens."""
    if hasattr(tokenizer, "encode") and not hasattr(tokenizer, "backend_tokenizer"):
        return list(tokenizer.encode(text))
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def request_seed(settings: GenerationSettings, index: int) -> int:
    """The sampling seed of the ``index``-th request of a run, the same in every backend."""
    return settings.seed * 1_000_003 + index


def request_row(
    tokenizer: Any, request: GenerationRequest, settings: GenerationSettings, index: int, id_prefix: str = ""
) -> dict[str, Any]:
    """One request as a line of a generation file: the rendered prompt, its token count, the limit and the seed.

    The file is answered elsewhere (``scripts/edgethink/modal_train_eval.py --job generate``) and the completions
    come back through :class:`StoredBackend`, so a GPU container renders nothing and grades nothing.
    """
    prompt = render_prompt(tokenizer, request)
    return {
        "id": f"{id_prefix}{request.id}",
        "prompt": prompt,
        "prompt_tokens": len(encode_rendered(tokenizer, prompt)),
        "max_tokens": settings.max_new_tokens,
        "seed": request_seed(settings, index),
        "thinking": bool(request.thinking),
    }


class StoredBackend:
    """Completions that were generated elsewhere, looked up by request id.

    ``path`` is a JSONL file of ``{"id", "text", "num_tokens", "truncated"}``; ``id_prefix`` is what the request
    file put in front of each id (the retention suites use ``<category>::``). A request without a stored
    completion, or with a failed one, is an error: a score over a silently smaller suite would mean nothing.
    """

    def __init__(self, path: Any, *, name: str = "vllm-offline", id_prefix: str = "") -> None:
        import json  # noqa: PLC0415

        self.name, self.id_prefix = name, id_prefix
        self._records: dict[str, dict[str, Any]] = {}
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    self._records[record["id"]] = record

    def with_prefix(self, id_prefix: str) -> "StoredBackend":
        view = object.__new__(StoredBackend)
        view.name, view.id_prefix, view._records = self.name, id_prefix, self._records
        return view

    def generate(self, requests: Sequence[GenerationRequest], settings: GenerationSettings) -> list[dict[str, Any]]:
        completions = []
        for request in requests:
            record = self._records.get(f"{self.id_prefix}{request.id}")
            if record is None or "error" in record:
                reason = "is missing" if record is None else f"failed: {record['error']}"
                raise KeyError(f"the stored completion for {self.id_prefix}{request.id} {reason}")
            completions.append(
                {
                    "id": request.id,
                    "text": record["text"],
                    "num_tokens": int(record["num_tokens"]),
                    "truncated": bool(record["truncated"]),
                }
            )
        return completions


def build_backend(
    *,
    cpu_toy: bool = False,
    model: Optional[str] = None,
    vllm_url: Optional[str] = None,
    revision: Optional[str] = None,
    w3_grid: bool = False,
    toy_skill: float = 0.75,
    toy_seed: int = 0,
    device: str = "cuda:0",
) -> Any:
    """Exactly one of the toy backend, a vLLM server, or a local model."""
    if cpu_toy:
        if vllm_url or w3_grid:
            raise ValueError("--cpu-toy excludes --vllm-url and --w3-grid")
        return ToyBackend(skill=toy_skill, seed=toy_seed)
    if not model:
        raise ValueError("give --model (with or without --vllm-url), or --cpu-toy")
    if vllm_url:
        if w3_grid:
            raise ValueError("--w3-grid applies to a model loaded here, not to a vLLM server")
        import transformers  # noqa: PLC0415

        tokenizer = transformers.AutoTokenizer.from_pretrained(model, revision=revision)
        return VLLMBackend(vllm_url, model, tokenizer)
    return HFBackend(model, revision=revision, w3_grid=w3_grid, device=device)
