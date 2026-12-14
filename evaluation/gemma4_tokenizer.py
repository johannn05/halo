"""Gemma 4's tokenizer and chat template on a machine whose ``transformers`` cannot load them.

``transformers`` before 5 raises on ``google/gemma-4-E4B-it``'s ``tokenizer_config.json``, so on a development
machine ``AutoTokenizer`` is not available for this model. :class:`LocalGemma4Tokenizer` reads the same two files a
real tokenizer is built from, ``tokenizer.json`` (through the ``tokenizers`` library) and ``chat_template.jinja``
(through ``jinja2``, set up as ``transformers`` sets it up), and offers the few calls this project makes:
``apply_chat_template``, ``__call__`` and ``decode``. Inside the Halo image the real tokenizer is used; this class
is for counting tokens, building the training mix and testing token-level parity on a CPU.

One rule holds everywhere a prompt is rendered, here and in training: **``enable_thinking`` is always passed
explicitly.** The hub template defaults it off and Halo's RL template
(``jinja-templates/gemma4/gemma4-reasoning-effort.jinja``) defaults it on. Passed explicitly, the two write the same
tokens for every prompt with thinking on and for every finished conversation; they differ only in the generation
prompt with thinking off, where Halo's adds an empty thought channel. This project renders with the hub template.
"""

from __future__ import annotations

import datetime
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

GEMMA4_MODEL_ID = "google/gemma-4-E4B-it"
GEMMA4_MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
_REPO_ROOT = Path(__file__).resolve().parents[1]
HALO_RL_TEMPLATE = _REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
# The template the training recipes pin: Halo's RL template with two changes (see `edgethink_train_template`).
EDGETHINK_TRAIN_TEMPLATE = _REPO_ROOT / "configs" / "edgethink" / "gemma4_edgethink_train.jinja"
# A training row whose first message is a system message with exactly this content is a thinking-off row. Halo's
# loaders pass no enable_thinking, so the row itself has to say it; the template removes the message.
NO_THINK_SENTINEL = "__EDGETHINK_NO_THINK__"
_THOUGHT_AS_RENDERED = r"{{- '<|channel>thought\n' + thinking_text + '\n<channel|>' -}}"
_THOUGHT_AS_SAMPLED = r"{{- '<|channel>thought\n' + thinking_text + '<channel|>' -}}"
_SETUP_AS_HALO = (
    "{%- set loop_messages = messages -%}\n"
    "{%- set thinking = enable_thinking is not defined or enable_thinking is not false -%}\n"
)
_SETUP_WITH_SWITCH = (
    "{%- set no_think_row = messages and messages[0]['role'] == 'system'"
    " and messages[0]['content'] == '" + NO_THINK_SENTINEL + "' -%}\n"
    "{%- if no_think_row -%}\n"
    "    {%- set messages = messages[1:] -%}\n"
    "{%- endif -%}\n"
    "{%- set loop_messages = messages -%}\n"
    "{%- set thinking = not no_think_row and (enable_thinking is not defined or enable_thinking is not false) -%}\n"
)
_GENERATION_AS_HALO = (
    "        {%- if not thinking -%}\n"
    "            {{- '<|channel>thought\\n<channel|>' -}}\n"
)
_GENERATION_WITH_SWITCH = (
    "        {%- if not thinking and not no_think_row -%}\n"
    "            {{- '<|channel>thought\\n<channel|>' -}}\n"
)
_TRAIN_TEMPLATE_HEADER = (
    "{#- Gemma EdgeThink training template: jinja-templates/gemma4/gemma4-reasoning-effort.jinja with two changes.\n"
    "    1. An assistant turn's reasoning is written back exactly as it was sampled, with no newline added before\n"
    "    the closing channel token: the model does not sample one, and a training row must be the tokens of its\n"
    "    rollout. 2. A row whose first message is the system message " + NO_THINK_SENTINEL + " is a\n"
    "    thinking-off row: that message is removed and the row is written as the hub template writes it with\n"
    "    enable_thinking false (no <|think|> system turn, no thought channel, also in the generation prompt).\n"
    "    Built by evaluation.gemma4_tokenizer.edgethink_train_template; do not edit by hand. -#}\n"
)

BOS, EOS = "<bos>", "<eos>"
TURN_START, TURN_END = "<|turn>", "<turn|>"
THINK_MARKER = "<|think|>"
CHANNEL_START, CHANNEL_END = "<|channel>", "<channel|>"
MODEL_TURN_PREFIX = f"{TURN_START}model\n"


@lru_cache(maxsize=8)
def compile_chat_template(template: str) -> Any:
    """A chat template compiled the way ``transformers`` compiles one (``chat_template_utils``)."""
    import jinja2  # noqa: PLC0415
    from jinja2.ext import loopcontrols  # noqa: PLC0415
    from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: PLC0415

    def raise_exception(message: str) -> None:
        raise jinja2.exceptions.TemplateError(message)

    def tojson(value: Any, ensure_ascii: bool = False, indent: Any = None, separators: Any = None,
               sort_keys: bool = False) -> str:
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    environment.filters["tojson"] = tojson
    environment.globals["raise_exception"] = raise_exception
    environment.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    return environment.from_string(template)


def edgethink_train_template(halo_template: str) -> str:
    """Halo's Gemma 4 RL template with the thought written back as sampled and a per-row thinking-off switch.

    Halo's template (and the hub's) renders ``reasoning_content`` as ``<|channel>thought\n`` + text +
    ``\n<channel|>``. Gemma 4 itself closes the channel straight after the last character of its thought, so a
    completion rendered back from its message would hold one newline token that was never sampled. Offline GRPO
    takes the log-probability of every completion token, and that token would be in every completion. The first
    change removes the added newline.

    Halo's training loaders pass no ``enable_thinking``, and the template then renders thinking on. The second
    change lets a row turn it off: a first message ``{"role": "system", "content": NO_THINK_SENTINEL}`` is
    removed, and the row is written as the hub template writes it with ``enable_thinking=False``: no
    ``<|think|>`` system turn, each model turn ``<|turn>model\n`` + content + ``<turn|>\n``, and a generation
    prompt that ends at ``<|turn>model\n``. (With ``enable_thinking=False`` and no sentinel the template still
    closes an empty thought channel in the generation prompt, as Halo's does.) Every row without the sentinel
    renders as before.
    """
    for expected, what in (
        (_THOUGHT_AS_RENDERED, "renders reasoning"),
        (_SETUP_AS_HALO, "sets up thinking"),
        (_GENERATION_AS_HALO, "writes the generation prompt"),
    ):
        if halo_template.count(expected) != 1:
            raise ValueError(f"Halo's Gemma 4 template no longer {what} as expected: the change does not fit")
    template = halo_template.replace(_THOUGHT_AS_RENDERED, _THOUGHT_AS_SAMPLED)
    template = template.replace(_SETUP_AS_HALO, _SETUP_WITH_SWITCH)
    return _TRAIN_TEMPLATE_HEADER + template.replace(_GENERATION_AS_HALO, _GENERATION_WITH_SWITCH)


def training_messages(messages: Sequence[Mapping[str, Any]], thinking: bool) -> list[dict[str, Any]]:
    """The conversation as a training row stores it: unchanged for a thinking-on row, with the sentinel system
    message in front for a thinking-off row. A conversation that already starts with the sentinel is refused."""
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system" and messages[0].get("content") == NO_THINK_SENTINEL:
        raise ValueError("the conversation already starts with the thinking-off sentinel")
    if thinking:
        return messages
    return [{"role": "system", "content": NO_THINK_SENTINEL}, *messages]


def split_training_messages(messages: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """The inverse of :func:`training_messages`: ``(conversation, thinking)``."""
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system" and messages[0].get("content") == NO_THINK_SENTINEL:
        return messages[1:], False
    return messages, True


def render_chat_template(
    template: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    add_generation_prompt: bool = False,
    **template_kwargs: Any,
) -> str:
    """``messages`` as text under ``template``. ``enable_thinking`` has no default on purpose."""
    return compile_chat_template(template).render(
        messages=[dict(message) for message in messages],
        tools=list(tools) if tools else None,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=bool(enable_thinking),
        bos_token=BOS,
        eos_token=EOS,
        **template_kwargs,
    )


class LocalGemma4Tokenizer:
    """``tokenizer.json`` plus a chat template, with the calls of a ``transformers`` tokenizer this project uses."""

    def __init__(self, tokenizer_file: str | Path, chat_template: str) -> None:
        from tokenizers import Tokenizer  # noqa: PLC0415

        self._tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.chat_template = chat_template
        self.bos_token, self.eos_token = BOS, EOS
        self.bos_token_id = self._tokenizer.token_to_id(BOS)
        self.pad_token_id = self._tokenizer.token_to_id("<pad>")

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = GEMMA4_MODEL_ID,
        revision: str = GEMMA4_MODEL_REVISION,
        *,
        local_files_only: bool = False,
        anonymous: bool = False,
    ) -> "LocalGemma4Tokenizer":
        """From the Hub's files at a pinned revision; ``local_files_only`` reads the cache and never downloads."""
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        fetch: dict[str, Any] = {"revision": revision, "local_files_only": local_files_only}
        if anonymous:
            fetch["token"] = False
        template = Path(hf_hub_download(model_id, "chat_template.jinja", **fetch)).read_text(encoding="utf-8")
        return cls(hf_hub_download(model_id, "tokenizer.json", **fetch), template)

    def apply_chat_template(
        self,
        conversation: Sequence[Mapping[str, Any]],
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        *,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        chat_template: Optional[str] = None,
        **template_kwargs: Any,
    ) -> Any:
        if "enable_thinking" not in template_kwargs:
            raise TypeError("enable_thinking must be passed explicitly: the templates in use disagree on its default")
        text = render_chat_template(
            chat_template or self.chat_template,
            conversation,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )
        return self.encode(text) if tokenize else text

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Token ids of text that already carries its special tokens (a rendered template writes ``<bos>``)."""
        return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def __call__(self, text: str, add_special_tokens: bool = True, **_: Any) -> dict[str, list[int]]:
        ids = list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def convert_tokens_to_ids(self, token: str) -> Optional[int]:
        return self._tokenizer.token_to_id(token)

    def __len__(self) -> int:
        return self._tokenizer.get_vocab_size(with_added_tokens=True)


def load_gemma4_tokenizer(model_id: str = GEMMA4_MODEL_ID, revision: str = GEMMA4_MODEL_REVISION) -> Any:
    """The real ``transformers`` tokenizer where it loads (the Halo image), otherwise the local stand-in."""
    try:
        import transformers  # noqa: PLC0415

        return transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    except Exception:  # transformers before 5 cannot build this tokenizer
        return LocalGemma4Tokenizer.from_pretrained(model_id, revision)


def prompt_text(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    thinking: bool,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
) -> str:
    """The generation prompt of a conversation: what evaluation sends and what a rollout was sampled from."""
    return tokenizer.apply_chat_template(
        [dict(message) for message in messages],
        tools=list(tools) if tools else None,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=bool(thinking),
    )


def completion_text(generated: str) -> str:
    """A sampled completion as it is stored for training: exactly the generated text, ended by the turn token."""
    return generated if generated.endswith(TURN_END) else generated + TURN_END


THOUGHT_PREFIX = f"{CHANNEL_START}thought\n"


def assistant_message_from_generated(generated: str) -> dict[str, str]:
    """The assistant message that the chat template renders back to a sampled completion.

    Training rows are chat messages. Under the training template (:data:`EDGETHINK_TRAIN_TEMPLATE`) an assistant
    turn is written as ``<|channel>thought\n`` + reasoning + ``<channel|>`` + content with its outer whitespace
    trimmed. So a completion ``<|channel>thought\n...<channel|>answer`` becomes ``reasoning_content``, kept
    verbatim, and ``content``. The rendering is token for token the sampled text unless the answer has outer
    whitespace or the thought is empty; :func:`generated_roundtrips` says whether it is for a given row.
    """
    body = generated[: -len(TURN_END)] if generated.endswith(TURN_END) else generated
    if body.startswith(THOUGHT_PREFIX) and CHANNEL_END in body:
        thought, content = body[len(THOUGHT_PREFIX) :].split(CHANNEL_END, 1)
        message = {"role": "assistant", "content": content}
        if thought:
            message["reasoning_content"] = thought
        return message
    return {"role": "assistant", "content": body}


def generated_roundtrips(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    generated: str,
    *,
    thinking: bool,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    sampled_ids: Optional[Sequence[int]] = None,
    train_template: Optional[str] = None,
) -> bool:
    """Whether the training row built from a completion is, token for token, the prompt followed by what was
    sampled. The prompt is rendered as evaluation renders it (the tokenizer's own template); the row is rendered
    under ``train_template``, by default the training template. ``sampled_ids`` are the engine's own token ids
    when it returned them; otherwise the generated text is tokenized again."""
    if train_template is None:
        train_template = EDGETHINK_TRAIN_TEMPLATE.read_text(encoding="utf-8")
    prompt = tokenizer.apply_chat_template(
        [dict(message) for message in messages], tools=list(tools) if tools else None,
        add_generation_prompt=True, tokenize=False, enable_thinking=bool(thinking),
    )
    row = tokenizer.apply_chat_template(
        [*(dict(message) for message in messages), assistant_message_from_generated(generated)],
        tools=list(tools) if tools else None, tokenize=False, enable_thinking=bool(thinking),
        chat_template=train_template,
    )
    encode = getattr(tokenizer, "encode", None)
    if encode is None:  # a transformers tokenizer: the rendered text already carries its special tokens
        encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]  # noqa: E731
    row_ids = list(encode(row.rstrip("\n")))  # the template ends a finished turn with a newline nothing samples
    if sampled_ids is not None:
        turn_end = encode(TURN_END)
        ended = list(sampled_ids[-len(turn_end) :]) == list(turn_end)
        return row_ids == [*encode(prompt), *sampled_ids, *([] if ended else turn_end)]
    return row_ids == list(encode(prompt + completion_text(generated)))
