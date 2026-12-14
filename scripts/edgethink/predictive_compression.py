"""EdgeThink Predictive Information Compression evaluation harness (Tracks A, B, and C).

Measures predictive coding efficiency across Gemma-4 quantization and QAT checkpoints via native
vLLM ``prompt_logprobs=1`` (``LLM.generate(..., SamplingParams(temperature=0.0, max_tokens=1,
prompt_logprobs=1))``):

- **Track A (Unconditional Raw-Text Compression):** Token-weighted NLL (nats/token), bits per token
  (bpt), and bits per UTF-8 byte (bpb) over independently held-out raw texts (scientific, technical,
  mathematical, and general prose), with explicit BOS prepending, sliding-window chunking that scores
  every document token exactly once, and fail-loud missing-logprob guards.
- **Track B (Conditional Worked-Solution Compression):** Bits per supervised target token with strict
  prompt and assistant-header masking matching Gemma-4's training template, prioritizing the causal
  progression ``H3-Affine-4 -> H3-QAT-4 -> G1`` (with explicit SFT style-alignment disclosure).
- **Track C (Two-Part Description Length & Break-Even Analysis):**
  ``L_total(M, D) = 8 * serialized_bytes(M) + corpus_bytes(D) * bpb(M)`` with exact pairwise
  break-even corpus-size solver, explicit separation from runtime VRAM/latency/compute, and
  structured curve export for local visualization.

Methodological boundary:
- Existing training loss curves are warm-start prequential-inspired diagnostics, NOT full prequential
  coding from random initialization.
- RHO-LOSS / Rho-1 excess-loss training selection is recorded as future work only (not implemented).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping, Optional, Sequence

LN2 = math.log(2.0)

# Verified actual serialized model.safetensors byte sizes from repo artifacts / RUN_LOG.md.
VERIFIED_MODEL_LINEUP: dict[str, dict[str, Any]] = {
    "stock_bf16": {
        "label": "Stock BF16 (google/gemma-4-E4B-it)",
        "serialized_bytes": 15_882_477_500,
        "decoder_bpw": 16.0,
        "ple_precision": "bf16",
    },
    "google_w4_qat": {
        "label": "Google Official W4 QAT (W4A16 Marlin)",
        "serialized_bytes": 11_513_861_828,
        "decoder_bpw": 4.0,
        "ple_precision": "bf16_plus_dup",
    },
    "h3_qat_8": {
        "label": "H3-QAT-8 (INT8 PLE)",
        "serialized_bytes": 7_323_755_252,
        "decoder_bpw": 3.8785,
        "ple_precision": "int8",
    },
    "w4_4": {
        "label": "W4-4 (Conventional W4 g=64 + INT4 PLE)",
        "serialized_bytes": 6_095_091_300,
        "decoder_bpw": 4.25,
        "ple_precision": "int4",
    },
    "h3_affine_4": {
        "label": "H3-Affine-4 (Pre-Wave-D PTQ Affine W3/W4 + INT4 PLE)",
        "serialized_bytes": 5_914_469_108,
        "decoder_bpw": 3.8785,
        "ple_precision": "int4",
    },
    "h3_qat_4": {
        "label": "H3-QAT-4 (Flagship Fallback, Fixed-Affine QAT + INT4 PLE)",
        "serialized_bytes": 5_914_469_108,
        "decoder_bpw": 3.8785,
        "ple_precision": "int4",
    },
    "arm_b_hybrid_int4": {
        "label": "Arm B Hybrid INT4 (3.68 bpw + INT4 PLE)",
        "serialized_bytes": 5_709_721_828,
        "decoder_bpw": 3.6840,
        "ple_precision": "int4",
    },
    "g1_curated_v3_conditional": {
        "label": "Conditional G1 v3 (Pending Training, Same Packed Format)",
        "serialized_bytes": 5_914_469_108,
        "decoder_bpw": 3.8785,
        "ple_precision": "int4",
        "conditional": True,
    },
}


@dataclasses.dataclass(frozen=True)
class ChunkWindow:
    """One sliding-window chunk of a tokenized document for vLLM ``prompt_logprobs=1`` scoring."""

    doc_id: str
    chunk_index: int
    prompt_token_ids: tuple[int, ...]
    score_start_pos: int  # first index inside prompt_token_ids whose logprob contributes to NLL
    doc_token_start: int  # offset in the original (non-BOS) document token list
    doc_token_end: int    # exclusive end offset in the original document token list


def build_raw_text_chunks(
    doc_id: str,
    doc_token_ids: Sequence[int],
    *,
    bos_token_id: int,
    max_chunk_tokens: int = 4096,
    stride_tokens: int = 2048,
) -> list[ChunkWindow]:
    """Split ``doc_token_ids`` into overlapping windows so EVERY document token is scored exactly once.

    Position 0 of each chunk is always ``bos_token_id`` (unscored by vLLM, ``prompt_logprobs[0] is None``).
    - Chunk 0 scores all tokens ``[1 .. len(chunk)-1]`` (covering ``doc_token_ids[0 .. first_len)``).
    - Subsequent chunks advance by ``stride_tokens``, include ``max_chunk_tokens - 1 - stride_tokens``
      context tokens from the left, and score ONLY the fresh tail tokens so no document token is
      double-counted or skipped.
    """
    if max_chunk_tokens < 4:
        raise ValueError("max_chunk_tokens must be >= 4")
    if stride_tokens < 1 or stride_tokens >= max_chunk_tokens - 1:
        raise ValueError("stride_tokens must be in [1, max_chunk_tokens - 2]")
    ids = [int(t) for t in doc_token_ids]
    n = len(ids)
    if n == 0:
        raise ValueError(f"document {doc_id!r} tokenized to 0 tokens")

    payload_cap = max_chunk_tokens - 1  # reserve position 0 for BOS
    windows: list[ChunkWindow] = []
    scored_until = 0
    chunk_idx = 0

    while scored_until < n:
        if chunk_idx == 0:
            doc_start = 0
            doc_end = min(n, payload_cap)
            score_start_pos = 1  # right after BOS
        else:
            doc_end = min(n, scored_until + stride_tokens)
            doc_start = max(0, doc_end - payload_cap)
            # Positions [1 .. 1 + (scored_until - doc_start) - 1] are already-scored left context
            score_start_pos = 1 + (scored_until - doc_start)

        chunk_ids = (int(bos_token_id), *ids[doc_start:doc_end])
        windows.append(
            ChunkWindow(
                doc_id=doc_id,
                chunk_index=chunk_idx,
                prompt_token_ids=chunk_ids,
                score_start_pos=score_start_pos,
                doc_token_start=scored_until,
                doc_token_end=doc_end,
            )
        )
        scored_until = doc_end
        chunk_idx += 1

    return windows


def _read_logprob_value(entry: Any, token_id: int) -> float:
    """Extract the natural-log probability for ``token_id`` from a vLLM prompt_logprobs slot."""
    if entry is None:
        raise ValueError(f"missing prompt_logprobs dict for expected token_id={token_id}")
    if token_id in entry:
        val = entry[token_id]
    elif str(token_id) in entry:
        val = entry[str(token_id)]
    else:
        raise KeyError(f"prompt token_id={token_id} absent from prompt_logprobs entry keys={list(entry.keys())[:5]}")
    lp = float(val.logprob) if hasattr(val, "logprob") else float(val)
    if not math.isfinite(lp):
        raise ValueError(f"non-finite logprob {lp!r} for token_id={token_id}")
    if lp > 1e-5:
        raise ValueError(f"positive logprob {lp!r} > 0 for token_id={token_id}")
    return min(0.0, lp)


def extract_scored_logprobs(
    prompt_token_ids: Sequence[int],
    prompt_logprobs: Sequence[Any],
    *,
    score_positions: Sequence[int],
) -> list[float]:
    """Validate strict alignment between ``prompt_token_ids`` and vLLM ``prompt_logprobs`` and return
    natural-log probabilities at ``score_positions`` (fail-loud on any missing or misaligned entry).
    """
    if len(prompt_token_ids) != len(prompt_logprobs):
        raise ValueError(
            f"length mismatch: {len(prompt_token_ids)} prompt_token_ids vs {len(prompt_logprobs)} prompt_logprobs"
        )
    if not prompt_token_ids:
        raise ValueError("empty prompt_token_ids")
    if prompt_logprobs[0] is not None:
        raise ValueError("vLLM prompt_logprobs[0] must be None (position 0 is unscored BOS/context start)")

    out: list[float] = []
    for pos in score_positions:
        if pos <= 0 or pos >= len(prompt_token_ids):
            raise ValueError(f"invalid score position {pos} for sequence length {len(prompt_token_ids)}")
        out.append(_read_logprob_value(prompt_logprobs[pos], int(prompt_token_ids[pos])))
    return out


# ---------------------------------------------------------------------------
# Track A: Unconditional raw-text compression
# ---------------------------------------------------------------------------


def score_track_a_documents(
    documents: Sequence[Mapping[str, Any]],
    chunk_logprobs_by_key: Mapping[tuple[str, int], Sequence[Any]],
    *,
    bos_token_id: int,
    max_chunk_tokens: int = 4096,
    stride_tokens: int = 2048,
) -> dict[str, Any]:
    """Aggregate Track A unconditional token-weighted NLL, bpt, and bpb across raw documents.

    Each document dict requires: ``doc_id``, ``domain``, ``text`` (UTF-8 string), and ``token_ids``.
    """
    if not documents:
        raise ValueError("documents must be non-empty")

    total_nll_nats = 0.0
    total_tokens = 0
    total_utf8_bytes = 0
    by_domain: dict[str, dict[str, float]] = {}
    per_doc: list[dict[str, Any]] = []

    for doc in documents:
        doc_id = str(doc["doc_id"])
        domain = str(doc.get("domain", "general"))
        text = str(doc["text"])
        utf8_bytes = len(text.encode("utf-8"))
        if utf8_bytes <= 0:
            raise ValueError(f"document {doc_id!r} has 0 UTF-8 bytes")
        token_ids = [int(t) for t in doc["token_ids"]]
        windows = build_raw_text_chunks(
            doc_id,
            token_ids,
            bos_token_id=bos_token_id,
            max_chunk_tokens=max_chunk_tokens,
            stride_tokens=stride_tokens,
        )

        doc_nll = 0.0
        doc_scored_tokens = 0
        for win in windows:
            key = (win.doc_id, win.chunk_index)
            if key not in chunk_logprobs_by_key:
                raise KeyError(f"missing prompt_logprobs for chunk {key}")
            positions = range(win.score_start_pos, len(win.prompt_token_ids))
            lps = extract_scored_logprobs(win.prompt_token_ids, chunk_logprobs_by_key[key], score_positions=positions)
            doc_nll += -sum(lps)
            doc_scored_tokens += len(lps)

        if doc_scored_tokens != len(token_ids):
            raise AssertionError(
                f"doc {doc_id}: scored {doc_scored_tokens} tokens != {len(token_ids)} original tokens"
            )

        doc_bits = doc_nll / LN2
        total_nll_nats += doc_nll
        total_tokens += doc_scored_tokens
        total_utf8_bytes += utf8_bytes

        dom = by_domain.setdefault(domain, {"nll_nats": 0.0, "tokens": 0.0, "utf8_bytes": 0.0, "docs": 0.0})
        dom["nll_nats"] += doc_nll
        dom["tokens"] += doc_scored_tokens
        dom["utf8_bytes"] += utf8_bytes
        dom["docs"] += 1

        per_doc.append({
            "doc_id": doc_id,
            "domain": domain,
            "chunks": len(windows),
            "tokens": doc_scored_tokens,
            "utf8_bytes": utf8_bytes,
            "nll_nats_per_token": round(doc_nll / doc_scored_tokens, 6),
            "bits_per_token": round(doc_bits / doc_scored_tokens, 6),
            "bits_per_utf8_byte": round(doc_bits / utf8_bytes, 6),
        })

    total_bits = total_nll_nats / LN2
    domain_summary = {
        dom: {
            "docs": int(vals["docs"]),
            "tokens": int(vals["tokens"]),
            "utf8_bytes": int(vals["utf8_bytes"]),
            "nll_nats_per_token": round(vals["nll_nats"] / vals["tokens"], 6),
            "bits_per_token": round((vals["nll_nats"] / LN2) / vals["tokens"], 6),
            "bits_per_utf8_byte": round((vals["nll_nats"] / LN2) / vals["utf8_bytes"], 6),
        }
        for dom, vals in sorted(by_domain.items())
    }

    return {
        "track": "track_a_unconditional_raw_text",
        "bos_prepended": True,
        "position_0_unscored": True,
        "docs": len(documents),
        "total_tokens": total_tokens,
        "total_utf8_bytes": total_utf8_bytes,
        "total_bits": round(total_bits, 4),
        "nll_nats_per_token": round(total_nll_nats / total_tokens, 6),
        "bits_per_token": round(total_bits / total_tokens, 6),
        "bits_per_utf8_byte": round(total_bits / total_utf8_bytes, 6),
        "by_domain": domain_summary,
        "per_document": per_doc,
    }


# ---------------------------------------------------------------------------
# Track B: Conditional worked-solution compression (strict target masking)
# ---------------------------------------------------------------------------


def score_track_b_worked_solutions(
    examples: Sequence[Mapping[str, Any]],
    logprobs_by_id: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    """Score conditional bits per supervised target token with strict prompt + header masking.

    Each example dict requires:
    - ``id``: unique row ID
    - ``prompt_token_ids``: full rendered sequence ``prompt + assistant_header + target`` (BOS at pos 0)
    - ``supervised_positions``: exact indices belonging ONLY to the supervised target span (excluding
      position 0, all user prompt tokens, and the 3-token Gemma-4 assistant header ``<|turn>model\\n``)
    - ``target_utf8_bytes`` (optional): UTF-8 byte length of target text for diagnostic conditional bpb
    """
    if not examples:
        raise ValueError("examples must be non-empty")

    total_nll_nats = 0.0
    total_sup_tokens = 0
    total_target_bytes = 0
    per_example: list[dict[str, Any]] = []

    for ex in examples:
        eid = str(ex["id"])
        token_ids = [int(t) for t in ex["prompt_token_ids"]]
        sup_pos = [int(p) for p in ex["supervised_positions"]]
        if not sup_pos:
            raise ValueError(f"example {eid!r} has no supervised_positions")
        if len(set(sup_pos)) != len(sup_pos) or sup_pos != sorted(sup_pos):
            raise ValueError(f"example {eid!r} supervised_positions must be strictly increasing unique indices")
        if eid not in logprobs_by_id:
            raise KeyError(f"missing prompt_logprobs for example {eid!r}")

        lps = extract_scored_logprobs(token_ids, logprobs_by_id[eid], score_positions=sup_pos)
        nll = -sum(lps)
        bits = nll / LN2
        total_nll_nats += nll
        total_sup_tokens += len(lps)
        t_bytes = int(ex.get("target_utf8_bytes") or 0)
        total_target_bytes += t_bytes

        per_example.append({
            "id": eid,
            "prompt_tokens": len(token_ids) - len(lps),
            "supervised_tokens": len(lps),
            "conditional_nll_nats": round(nll / len(lps), 6),
            "bits_per_supervised_token": round(bits / len(lps), 6),
            "conditional_bits_per_target_byte": round(bits / t_bytes, 6) if t_bytes > 0 else None,
        })

    total_bits = total_nll_nats / LN2
    return {
        "track": "track_b_conditional_worked_solutions",
        "caveat": (
            "Conditional worked-solution bits per supervised token reflect both domain reasoning quality "
            "and style/distribution alignment to the SFT target distribution. Always pair with Track A "
            "unconditional raw-text compression."
        ),
        "examples": len(examples),
        "total_supervised_tokens": total_sup_tokens,
        "total_supervised_bits": round(total_bits, 4),
        "conditional_nll_nats": round(total_nll_nats / total_sup_tokens, 6),
        "bits_per_supervised_token": round(total_bits / total_sup_tokens, 6),
        "conditional_bits_per_target_byte": (
            round(total_bits / total_target_bytes, 6) if total_target_bytes > 0 else None
        ),
        "per_example": per_example,
    }


# ---------------------------------------------------------------------------
# Track C: Two-part MDL description length & pairwise break-even analysis
# ---------------------------------------------------------------------------


def two_part_description_length_bits(
    serialized_bytes: int,
    bpb: float,
    corpus_bytes: float,
) -> float:
    """Exact two-part coding length in bits: ``8 * serialized_bytes + corpus_bytes * bpb``."""
    if serialized_bytes < 0 or bpb < 0 or corpus_bytes < 0:
        raise ValueError("serialized_bytes, bpb, and corpus_bytes must be non-negative")
    return 8.0 * float(serialized_bytes) + float(corpus_bytes) * float(bpb)


def pairwise_breakeven(
    model_a: str,
    bytes_a: int,
    bpb_a: float,
    model_b: str,
    bytes_b: int,
    bpb_b: float,
) -> dict[str, Any]:
    """Solve for the corpus byte size ``B*`` where two models have equal two-part description length.

    ``8 * bytes_a + B* * bpb_a = 8 * bytes_b + B* * bpb_b  =>  B* = 8 * (bytes_a - bytes_b) / (bpb_b - bpb_a)``.
    """
    if bytes_a == bytes_b:
        if math.isclose(bpb_a, bpb_b, rel_tol=1e-12, abs_tol=1e-12):
            return {
                "relation": "identical",
                "model_a": model_a,
                "model_b": model_b,
                "smaller_model": None,
                "larger_model": None,
                "breakeven_bytes": None,
            }
        better = model_a if bpb_a < bpb_b else model_b
        return {
            "relation": f"{better}_dominates_same_size",
            "model_a": model_a,
            "model_b": model_b,
            "smaller_model": None,
            "larger_model": None,
            "breakeven_bytes": 0.0,
            "dominant_model": better,
        }

    # Ensure small_m has strictly fewer serialized bytes than large_m
    if bytes_a < bytes_b:
        small_m, small_bytes, small_bpb = model_a, bytes_a, bpb_a
        large_m, large_bytes, large_bpb = model_b, bytes_b, bpb_b
    else:
        small_m, small_bytes, small_bpb = model_b, bytes_b, bpb_b
        large_m, large_bytes, large_bpb = model_a, bytes_a, bpb_a

    delta_bytes = large_bytes - small_bytes  # > 0
    delta_bpb = small_bpb - large_bpb        # > 0 iff large model compresses better per byte

    if delta_bpb <= 0:
        return {
            "relation": "smaller_model_dominates_all_corpora",
            "smaller_model": small_m,
            "larger_model": large_m,
            "byte_savings": delta_bytes,
            "bpb_gap_small_minus_large": round(delta_bpb, 6),
            "breakeven_bytes": None,
            "breakeven_gib": None,
            "interpretation": f"{small_m} is strictly smaller and has <= bpb than {large_m} at every corpus size.",
        }

    breakeven_bytes = 8.0 * float(delta_bytes) / float(delta_bpb)
    breakeven_gib = breakeven_bytes / (1024.0 ** 3)
    return {
        "relation": "crossover",
        "smaller_model": small_m,
        "larger_model": large_m,
        "byte_savings": delta_bytes,
        "bpb_gap_small_minus_large": round(delta_bpb, 6),
        "breakeven_bytes": round(breakeven_bytes, 2),
        "breakeven_gib": round(breakeven_gib, 4),
        "interpretation": (
            f"{small_m} has lower two-part coding length for corpora < {breakeven_gib:.3f} GiB; "
            f"{large_m} overtakes above {breakeven_gib:.3f} GiB (coding cost only; distinct from runtime VRAM/latency)."
        ),
    }


def build_two_part_curve_table(
    models_bpb: Mapping[str, float],
    *,
    corpus_gib_grid: Sequence[float] = (0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0),
    model_sizes: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Generate two-part coding length curves and pairwise break-even table for local visualization."""
    sizes = model_sizes or {k: int(v["serialized_bytes"]) for k, v in VERIFIED_MODEL_LINEUP.items()}
    names = [m for m in models_bpb if m in sizes]
    if not names:
        raise ValueError("no matching models found in model_sizes")

    curves: dict[str, list[dict[str, float]]] = {}
    for name in names:
        s_bytes = int(sizes[name])
        bpb = float(models_bpb[name])
        pts = []
        for gib in corpus_gib_grid:
            c_bytes = float(gib) * (1024.0 ** 3)
            tot_bits = two_part_description_length_bits(s_bytes, bpb, c_bytes)
            pts.append({
                "corpus_gib": float(gib),
                "corpus_bytes": c_bytes,
                "model_bits": 8.0 * s_bytes,
                "data_bits": c_bytes * bpb,
                "total_bits": tot_bits,
                "total_gib_equivalent": round(tot_bits / (8.0 * (1024.0 ** 3)), 4),
            })
        curves[name] = pts

    breakevens: list[dict[str, Any]] = []
    for i, m1 in enumerate(names):
        for m2 in names[i + 1:]:
            breakevens.append(
                pairwise_breakeven(m1, int(sizes[m1]), float(models_bpb[m1]), m2, int(sizes[m2]), float(models_bpb[m2]))
            )

    return {
        "track": "track_c_two_part_description_length",
        "formula": "L_total(M, D) = 8 * serialized_bytes(M) + corpus_bytes(D) * bpb(M)",
        "separation_disclosure": (
            "Two-part description length measures information-theoretic coding cost (model bytes + predictive "
            "data bits) only; it is strictly separate from runtime VRAM, KV-cache capacity, latency, and GPU compute."
        ),
        "curves": curves,
        "pairwise_breakevens": breakevens,
    }
