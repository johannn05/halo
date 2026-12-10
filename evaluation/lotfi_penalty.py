"""Training-free decode-time hesitation penalty and hesitation-mass diagnostics.

Baseline (1d) of ``docs/preregistration.md`` section 4.1: the overthinking
penalty of Lotfi et al., "Quantized Reasoning Models Think They Need to Think
Longer, but They Do Not" (arXiv:2606.00206). At every decoding step a fixed
penalty is subtracted from the logits of a curated token set,
``z'(v) = z(v) - lambda`` for ``v`` in the set, here applied to the W3 PTQ
model with the strength calibrated on ``dev_math``.

The paper's set is 50 single tokens of its models' tokenizers, each with a
leading space (its Table 8). Gemma 4 tokenizes differently, so the 50 words
are mapped through the real Gemma 4 tokenizer and the result is stored in
``data/gemma4_hesitation_tokens.json``: for every marker, the token ids of
the leading-space form (the paper's form), the plain form and both forms with
the case of the first letter flipped. A marker whose leading-space form is
several Gemma tokens cannot be penalized as one token; such markers are
listed separately and are not part of the default penalty set.

Two quantities are kept apart throughout:

* the single-token proxy mass, summed over penalized token ids, and
* the exact probability of a multi-token phrase, from the chain rule
  ``p(a, b | c) = p(a | c) p(b | c, a)``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch
from torch import Tensor

LOTFI_MARKER_COUNT = 50
LOTFI_LOGIT_BIAS_GRID = (-1.0, -2.0, -3.0, -5.0)
LOTFI_SELECT_ON = "dev_math_tokens_per_correct"
LOTFI_SOURCE = "arXiv:2606.00206v1, Appendix C, Table 8 (overthinking markers, 50 tokens)"

# The 50 overthinking markers of Lotfi et al., Table 8, verbatim and in the
# paper's order. The paper prints each with a leading "_" for the leading
# space that is part of the token; the words are stored here without it.
DEFAULT_HESITATION_MARKERS = (
    "perhaps",
    "maybe",
    "wait",
    "Wait",
    "actually",
    "hold",
    "Hmm",
    "hmm",
    "Alternatively",
    "alternatively",
    "However",
    "however",
    "instead",
    "Instead",
    "But",
    "but",
    "though",
    "although",
    "yet",
    "rather",
    "unless",
    "otherwise",
    "nonetheless",
    "nevertheless",
    "regardless",
    "still",
    "anyway",
    "Or",
    "or",
    "either",
    "whether",
    "uncertain",
    "unsure",
    "possibly",
    "might",
    "could",
    "another",
    "different",
    "reconsider",
    "rethink",
    "backtrack",
    "retry",
    "recheck",
    "revisit",
    "doubt",
    "confused",
    "wrong",
    "mistake",
    "error",
    "incorrect",
)
assert len(DEFAULT_HESITATION_MARKERS) == LOTFI_MARKER_COUNT
assert len(set(DEFAULT_HESITATION_MARKERS)) == LOTFI_MARKER_COUNT

GEMMA4_HESITATION_TOKENS_PATH = Path(__file__).resolve().parents[1] / "data" / "gemma4_hesitation_tokens.json"
HESITATION_TOKEN_MAP_VERSION = 1
HESITATION_VARIANTS = ("leading_space", "plain", "leading_space_case_flipped", "plain_case_flipped")
HESITATION_TOKEN_SETS = ("verbatim_leading_space", "all_variants")
DEFAULT_HESITATION_TOKEN_SET = "verbatim_leading_space"


# ---------------------------------------------------------------------------
# Marker variants and the Gemma 4 token map
# ---------------------------------------------------------------------------


def flip_first_letter_case(word: str) -> str:
    """``word`` with the case of its first character swapped."""
    return word[:1].swapcase() + word[1:]


def hesitation_marker_variants(marker: str) -> dict[str, str]:
    """Surface forms of one marker, keyed by variant name.

    ``leading_space`` is the form the paper penalizes. ``plain`` is the same
    word at the start of a line or after punctuation without a space. The two
    ``case_flipped`` forms swap the case of the first letter.
    """
    flipped = flip_first_letter_case(marker)
    return {
        "leading_space": " " + marker,
        "plain": marker,
        "leading_space_case_flipped": " " + flipped,
        "plain_case_flipped": flipped,
    }


def build_hesitation_token_map(
    encode_fn: Callable[[str], Sequence[int]],
    markers: Sequence[str] = DEFAULT_HESITATION_MARKERS,
    token_strings_fn: Optional[Callable[[Sequence[int]], Sequence[str]]] = None,
    tokenizer_info: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Map every marker variant through a tokenizer.

    ``encode_fn(text)`` returns the ids of ``text`` alone, without BOS or
    other special tokens. ``token_strings_fn(ids)`` optionally returns the
    vocabulary strings of those ids, stored for readability.

    The result lists, per marker and variant, the full id sequence and
    whether it is a single token, and derives the penalty token sets:

    ``verbatim_leading_space``
        Ids of the markers whose leading-space form is one token. This is the
        paper's intervention restricted to what this tokenizer can express.
    ``all_variants``
        Ids of every variant of every marker that is one token.

    Markers whose leading-space form needs several tokens are listed under
    ``multi_token_markers`` with their id sequence; their first token is
    recorded as a proxy but belongs to no penalty set, because it also begins
    unrelated words.
    """
    entries = []
    for marker in markers:
        variants = {}
        for name, text in hesitation_marker_variants(marker).items():
            ids = [int(token_id) for token_id in encode_fn(text)]
            if not ids:
                raise ValueError(f"marker variant {text!r} encodes to no tokens")
            variant: dict[str, Any] = {"text": text, "token_ids": ids, "single_token": len(ids) == 1}
            if token_strings_fn is not None:
                variant["tokens"] = list(token_strings_fn(ids))
            variants[name] = variant
        entries.append({"marker": "_" + marker, "word": marker, "variants": variants})
    token_map: dict[str, Any] = {
        "format_version": HESITATION_TOKEN_MAP_VERSION,
        "source": LOTFI_SOURCE,
        "marker_notation": "a leading '_' denotes the leading space that is part of the paper's token",
        "tokenizer": dict(tokenizer_info or {}),
        "num_markers": len(entries),
        "markers": entries,
    }
    token_map.update(_derive_token_sets(entries))
    return token_map


def _derive_token_sets(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    verbatim, every, multi = set(), set(), []
    for entry in entries:
        for name, variant in entry["variants"].items():
            if variant["single_token"]:
                every.add(variant["token_ids"][0])
                if name == "leading_space":
                    verbatim.add(variant["token_ids"][0])
        leading = entry["variants"]["leading_space"]
        if not leading["single_token"]:
            multi.append(
                {
                    "marker": entry["marker"],
                    "token_ids": list(leading["token_ids"]),
                    "first_token_id": leading["token_ids"][0],
                }
            )
    return {
        "penalty_token_ids": {"verbatim_leading_space": sorted(verbatim), "all_variants": sorted(every)},
        "multi_token_markers": multi,
        "num_single_token_markers": len(entries) - len(multi),
        "num_multi_token_markers": len(multi),
    }


def validate_hesitation_token_map(
    token_map: Mapping[str, Any],
    encode_fn: Optional[Callable[[str], Sequence[int]]] = None,
    markers: Sequence[str] = DEFAULT_HESITATION_MARKERS,
) -> None:
    """Check a token map against the marker list and, optionally, a tokenizer.

    Verifies the format version, that the markers are exactly ``markers`` in
    order, that every variant is present with consistent text and
    ``single_token`` flag, and that the stored penalty sets and multi-token
    list equal the ones derived from the per-marker entries. With
    ``encode_fn`` every variant is re-encoded and compared with the stored
    ids. Raises ``ValueError`` on the first inconsistency.
    """
    if token_map.get("format_version") != HESITATION_TOKEN_MAP_VERSION:
        raise ValueError(f"unsupported hesitation token map version: {token_map.get('format_version')!r}")
    entries = token_map.get("markers", [])
    if [entry.get("word") for entry in entries] != list(markers):
        raise ValueError("hesitation token map does not list the expected markers in order")
    if token_map.get("num_markers") != len(markers):
        raise ValueError("hesitation token map has the wrong marker count")
    for entry in entries:
        word = entry["word"]
        if entry.get("marker") != "_" + word:
            raise ValueError(f"marker label of {word!r} is inconsistent")
        expected = hesitation_marker_variants(word)
        if set(entry["variants"]) != set(expected):
            raise ValueError(f"marker {word!r} does not carry exactly the variants {HESITATION_VARIANTS}")
        for name, text in expected.items():
            variant = entry["variants"][name]
            ids = variant["token_ids"]
            if variant["text"] != text or not ids or variant["single_token"] != (len(ids) == 1):
                raise ValueError(f"variant {name!r} of marker {word!r} is inconsistent")
            if any(not isinstance(token_id, int) or token_id < 0 for token_id in ids):
                raise ValueError(f"variant {name!r} of marker {word!r} has invalid token ids")
            if encode_fn is not None and [int(t) for t in encode_fn(text)] != ids:
                raise ValueError(f"variant {name!r} of marker {word!r} does not match the tokenizer")
    for key, value in _derive_token_sets(entries).items():
        if token_map.get(key) != value:
            raise ValueError(f"hesitation token map field {key!r} does not match its marker entries")


def load_hesitation_token_map(
    path: Union[str, Path] = GEMMA4_HESITATION_TOKENS_PATH,
    encode_fn: Optional[Callable[[str], Sequence[int]]] = None,
) -> dict[str, Any]:
    """Load and validate a hesitation token map (default: the Gemma 4 map)."""
    token_map = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_hesitation_token_map(token_map, encode_fn)
    return token_map


def hesitation_penalty_token_ids(
    token_map: Mapping[str, Any], token_set: str = DEFAULT_HESITATION_TOKEN_SET
) -> list[int]:
    """Sorted token ids of one penalty set of a token map."""
    if token_set not in HESITATION_TOKEN_SETS:
        raise ValueError(f"token_set must be one of {HESITATION_TOKEN_SETS}, got {token_set!r}")
    return list(token_map["penalty_token_ids"][token_set])


def build_hesitation_logit_bias_from_token_map(
    token_map: Mapping[str, Any],
    bias: float,
    token_set: str = DEFAULT_HESITATION_TOKEN_SET,
) -> dict[int, float]:
    """Logit bias ``{token_id: bias}`` over one penalty set of a token map.

    ``bias`` is ``-lambda`` in the paper's notation and must be non-positive.
    """
    bias = float(bias)
    if not bias <= 0.0:
        raise ValueError(f"hesitation bias must be <= 0, got {bias!r}")
    return {token_id: bias for token_id in hesitation_penalty_token_ids(token_map, token_set)}


# ---------------------------------------------------------------------------
# Tokenizer-driven construction
# ---------------------------------------------------------------------------


def marker_first_token_ids(
    encode_fn: Callable[[str], Sequence[int]],
    markers: Sequence[str] = DEFAULT_HESITATION_MARKERS,
) -> list[int]:
    """Sorted unique first-token ids of ``markers``.

    ``encode_fn(text)`` must return the token ids of ``text`` alone, without
    BOS or other special tokens. Each marker is encoded exactly as given, so
    pass ``" " + marker`` strings for the leading-space form. A marker that
    spans several tokens contributes only its first token, and several
    markers can share one, so the result may be shorter than ``markers``. For
    the evaluated model prefer the stored token map, which keeps single-token
    and multi-token markers apart.
    """
    ids = set()
    for marker in markers:
        encoded = list(encode_fn(marker))
        if not encoded:
            raise ValueError(f"marker {marker!r} encodes to no tokens")
        ids.add(int(encoded[0]))
    return sorted(ids)


def build_hesitation_logit_bias(
    encode_fn: Callable[[str], Sequence[int]],
    bias: float,
    markers: Sequence[str] = DEFAULT_HESITATION_MARKERS,
) -> dict[int, float]:
    """Logit bias ``{first_token_id: bias}`` for the hesitation markers.

    ``bias`` must be non-positive: the penalty only ever lowers marker
    logits.
    """
    bias = float(bias)
    if not bias <= 0.0:
        raise ValueError(f"hesitation bias must be <= 0, got {bias!r}")
    return {token_id: bias for token_id in marker_first_token_ids(encode_fn, markers)}


def apply_logit_bias(logits: Tensor, logit_bias: Mapping[int, float]) -> Tensor:
    """Return ``logits`` with ``logit_bias[token_id]`` added along the last axis.

    The input tensor is not modified.
    """
    biased = logits.clone()
    if not logit_bias:
        return biased
    vocab = logits.shape[-1]
    token_ids = list(logit_bias)
    if min(token_ids) < 0 or max(token_ids) >= vocab:
        raise ValueError(f"logit bias token ids must lie in [0, {vocab})")
    index = torch.tensor(token_ids, dtype=torch.long, device=logits.device)
    values = torch.tensor([logit_bias[t] for t in token_ids], dtype=logits.dtype, device=logits.device)
    biased[..., index] += values
    return biased


def select_lotfi_bias_on_dev(dev_results_by_bias: Mapping[float, Mapping[str, Any]]) -> dict[str, Any]:
    """Pick the hesitation bias that minimizes ``tokens_per_correct`` on ``dev_math``.

    ``dev_results_by_bias`` maps each tried bias (a value of the calibration
    grid) to its dev result, a mapping with ``tokens_per_correct`` and
    optionally ``num_correct``. Entries with a non-finite cost or zero
    correct answers are rejected. Exact ties go to the smaller ``|bias|``,
    the weaker intervention. Raises ``ValueError`` for a bias outside the
    grid or when no entry is usable.
    """
    rejected: dict[float, str] = {}
    usable: list[tuple[float, float, float]] = []
    for bias, result in dev_results_by_bias.items():
        bias = float(bias)
        if bias not in LOTFI_LOGIT_BIAS_GRID:
            raise ValueError(f"bias {bias!r} is not in the calibration grid {LOTFI_LOGIT_BIAS_GRID}")
        cost = float(result["tokens_per_correct"])
        if result.get("num_correct", 1) == 0:
            rejected[bias] = "zero_correct"
        elif not math.isfinite(cost) or cost <= 0.0:
            rejected[bias] = "non_finite_or_non_positive_cost"
        else:
            usable.append((cost, abs(bias), bias))
    if not usable:
        raise ValueError("no usable dev result to calibrate the hesitation bias on")
    cost, _, selected = min(usable)
    return {
        "selected_bias": selected,
        "tokens_per_correct": cost,
        "select_on": LOTFI_SELECT_ON,
        "candidates": {bias: candidate_cost for candidate_cost, _, bias in usable},
        "rejected": rejected,
    }


def single_token_hesitation_mass(probs: Tensor, marker_first_token_ids: Sequence[int]) -> Tensor:
    """Single-token proxy: probability mass on the marker first tokens.

    Sums ``probs[..., token_id]`` over the unique ids. This is the
    probability that the next token *starts like* a marker, an upper bound on
    the probability that a marker phrase is actually produced.
    """
    unique = sorted({int(token_id) for token_id in marker_first_token_ids})
    index = torch.tensor(unique, dtype=torch.long, device=probs.device)
    return probs[..., index].sum(dim=-1)


def exact_phrase_probability(
    next_token_logprobs_fn: Callable[[Sequence[int]], Tensor],
    prefix_ids: Sequence[int],
    phrase_token_ids: Sequence[int],
) -> tuple[float, float]:
    """Exact probability that ``phrase_token_ids`` follows ``prefix_ids``.

    ``next_token_logprobs_fn(ids)`` returns the full-vocabulary next-token
    log-probabilities after the token sequence ``ids``. The phrase
    probability is the chain-rule product
    ``prod_j p(a_j | c, a_<j)``, accumulated in log space.

    Returns ``(prob, log_prob)``.
    """
    if len(phrase_token_ids) == 0:
        raise ValueError("phrase must contain at least one token")
    context = list(prefix_ids)
    log_prob = 0.0
    for token_id in phrase_token_ids:
        log_probs = next_token_logprobs_fn(context)
        log_prob += float(log_probs[int(token_id)])
        context.append(int(token_id))
    return math.exp(log_prob), log_prob
