"""Prompts for the local evaluations, and the Gemma 4 tool-call rendering they are scored against.

One place for the wording, so that the retention suites, the competition evaluation and the training mix put the
same question to a model in the same way. A prompt here is a list of chat messages plus whether thinking is on and
which tools are declared; turning it into tokens is the chat template's job.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

MATH_ANSWER_INSTRUCTION = "Put your final answer in \\boxed{}."
# The prompted-conciseness baseline: the same closing line with one sentence in front of it.
CONCISE_MATH_INSTRUCTION = f"Be concise and avoid unnecessary repetition. {MATH_ANSWER_INSTRUCTION}"
MMLU_ANSWER_INSTRUCTION = 'Finish your response with "The answer is (X)", where X is the letter of the correct option.'
OPTION_LETTERS = "ABCDEFGHIJ"

TOOL_CALL_START = "<|tool_call>"
TOOL_CALL_END = "<tool_call|>"
TOOL_RESPONSE_START = "<|tool_response>"
TOOL_RESPONSE_END = "<tool_response|>"
TOOL_STRING_DELIMITER = '<|"|>'


def user_message(content: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": content}]


def math_messages(problem: str, instruction: str = MATH_ANSWER_INSTRUCTION) -> list[dict[str, str]]:
    return user_message(f"{problem.strip()}\n\n{instruction}")


def mmlu_messages(item: Mapping[str, Any]) -> list[dict[str, str]]:
    options = item["options"]
    if not 2 <= len(options) <= len(OPTION_LETTERS):
        raise ValueError(f"MMLU-Pro item {item.get('id')!r} needs 2 to 10 options")
    lines = [f"{OPTION_LETTERS[index]}. {option}" for index, option in enumerate(options)]
    return user_message(f"{item['question'].strip()}\n\n" + "\n".join(lines) + f"\n\n{MMLU_ANSWER_INSTRUCTION}")


def render_gemma4_argument(value: Any) -> str:
    """One argument value as ``jinja-templates/gemma4/gemma4-reasoning-effort.jinja`` renders it.

    Strings sit in ``<|"|>`` delimiters, booleans are ``true`` / ``false``, ``None`` is ``null``, mappings have bare
    keys in sorted order, and sequences are bracketed.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f"{TOOL_STRING_DELIMITER}{value}{TOOL_STRING_DELIMITER}"
    if isinstance(value, Mapping):
        inner = ",".join(f"{key}:{render_gemma4_argument(value[key])}" for key in sorted(value))
        return "{" + inner + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(render_gemma4_argument(item) for item in value) + "]"
    return str(value)


def render_gemma4_tool_call(name: str, arguments: Optional[Mapping[str, Any]] = None) -> str:
    """``<|tool_call>call:name{key:value,...}<tool_call|>`` with the keys in sorted order."""
    body = ",".join(f"{key}:{render_gemma4_argument(value)}" for key, value in sorted((arguments or {}).items()))
    return f"{TOOL_CALL_START}call:{name}{{{body}}}{TOOL_CALL_END}"


def retention_prompt(category: str, item: Mapping[str, Any]) -> dict[str, Any]:
    """``{"messages", "thinking", "tools"}`` for one item of a retention suite."""
    if category == "ifeval":
        return {"messages": user_message(item["prompt"]), "thinking": bool(item["thinking"]), "tools": None}
    if category == "mmlu_pro_non_math":
        return {"messages": mmlu_messages(item), "thinking": bool(item.get("thinking", True)), "tools": None}
    if category == "dev_math":
        return {"messages": math_messages(item["problem"]), "thinking": True, "tools": None}
    if category == "bfcl_tool_use":
        messages: Sequence[Mapping[str, Any]] = item["question"]
        return {
            "messages": [dict(message) for message in messages],
            "thinking": bool(item.get("thinking", True)),
            "tools": list(item["tools"]),
        }
    raise ValueError(f"unknown retention category {category!r}")
