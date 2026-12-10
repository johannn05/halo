"""Prompt 20a, the local stages of the early-correct-answer (ECN) pilot over B1 step 600's 14,920 Round-1 rollouts:
deterministic screening into five strata, a 150-trace candidate draw with candidate cuts, a 30-trace review pack for
a human, and correct-vs-correct SMPO pairs that need no auditor.

    python scripts/edgethink/ecn_pilot.py run --logs logs/20a --out artifacts/sft_efficiency_20a

No auditor model runs here: Baseten is blocked on this workstation, so no cut below is a verified ECN. Inputs are
checked against their recorded SHA-256 and ``groups.jsonl`` is read a line at a time.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import finalize_training_mix as training_mix  # noqa: E402
import opd_traces  # noqa: E402
import sft_efficiency_data as data  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    assistant_message_from_generated,
    generated_roundtrips,
    load_gemma4_tokenizer,
)

SEED = data.SEED
PER_STRATUM = 30
REVIEW_PER_STRATUM = 6
LONG_TOKENS = 2500
CONCISE_TOKENS = 1500
HARD_MAX_USABLE = 2
MIN_PAIR_GAP = 512
GAP_THRESHOLDS = (256, 512, 1024, 2048)
PREFIX_HEAD, PREFIX_TAIL, TAIL_SHOWN = 500, 1500, 800
CUT_LABEL = "deterministic candidate cut, NOT a verified ECN"
BASETEN = {
    "status": "blocked",
    "reason": "no Baseten credentials, Model API credit, pricing or public-release terms available on the "
    "workstation; preflight could not run without human input",
    "spent_usd": 0,
}
STRATA = {
    "a_long_correct_early_or_hesitant": f"usable, over {LONG_TOKENS} tokens, with an early gold mention or a "
    "hesitation/recheck marker",
    "b_failed_early_mention_then_reconsidered": "failed or truncated, an early gold mention followed by a "
    "hesitation/recheck marker",
    "c_incorrect_numeric_gold_match": "not strict-correct, a numeric gold answer that the text names anyway "
    "(false-positive stress case)",
    "d_concise_correct": f"usable, under {CONCISE_TOKENS} tokens",
    "e_hard_problem_long_correct": f"usable, over {LONG_TOKENS} tokens, in a group with at most {HARD_MAX_USABLE} "
    "usable rollouts of 8",
}
_NUMERIC = re.compile(r"-?\d+(?:\.\d+)?")
_SENTENCE_END = re.compile(r"\n|[.!?](?=\s)")
# Auditor sizing, in tokens: the instructions it reads and the verdict it writes per trace.
AUDITOR_INSTRUCTIONS, AUDITOR_VERDICT = 400, 300


def strata_of(rollout: Mapping[str, Any], usable_in_group: int, gold: str) -> list[str]:
    """The strata a rollout carrying ``sft_efficiency_data.text_features`` falls in (possibly several)."""
    tokens, usable = rollout["num_tokens"], rollout["usable"]
    found = []
    if usable and tokens > LONG_TOKENS and (rollout["early_mention"] or rollout["markers"]):
        found.append("a_long_correct_early_or_hesitant")
    if not usable and rollout["early_mention"] and rollout["markers_after_mention"]:
        found.append("b_failed_early_mention_then_reconsidered")
    numeric = bool(_NUMERIC.fullmatch(data.normalize_answer(gold)))
    if not rollout["correct_strict"] and numeric and rollout["first_mention"] is not None:
        found.append("c_incorrect_numeric_gold_match")
    if usable and tokens < CONCISE_TOKENS:
        found.append("d_concise_correct")
    if usable and tokens > LONG_TOKENS and usable_in_group <= HARD_MAX_USABLE:
        found.append("e_hard_problem_long_correct")
    return found


def candidate_cut(text: str, mention_end: Optional[int]) -> Optional[int]:
    """The end of the sentence or line holding the first gold mention (just past its full stop, or at its
    newline); the text's end when none follows; ``None`` when there is no mention."""
    if mention_end is None:
        return None
    match = _SENTENCE_END.search(text, mention_end)
    if match is None:
        return len(text)
    return match.start() if match.group() == "\n" else match.end()


def draw_candidates(members: Mapping[str, Sequence[str]], per_stratum: int = PER_STRATUM, seed: int = SEED):
    """Up to ``per_stratum`` rollout ids per stratum, strata in order, each by
    ``random.Random(f"{seed}:{stratum}").sample`` of its sorted ids not drawn by an earlier stratum."""
    drawn: dict[str, list[str]] = {}
    taken: set[str] = set()
    for stratum in STRATA:
        pool = sorted(set(members.get(stratum, ())) - taken)
        drawn[stratum] = random.Random(f"{seed}:{stratum}").sample(pool, min(per_stratum, len(pool)))
        taken.update(drawn[stratum])
    return drawn


def _shown_prefix(prefix: str) -> str:
    if len(prefix) <= PREFIX_HEAD + PREFIX_TAIL:
        return prefix
    elided = len(prefix) - PREFIX_HEAD - PREFIX_TAIL
    return f"{prefix[:PREFIX_HEAD]}\n[... {elided:,} characters elided ...]\n{prefix[-PREFIX_TAIL:]}"


def review_pack(candidates: Sequence[Mapping[str, Any]], texts: Mapping[str, str]) -> str:
    """The markdown review pack of the first :data:`REVIEW_PER_STRATUM` candidates of each stratum."""
    lines = [
        "# Prompt 20a ECN manual audit pack (30 traces)", "",
        "No auditor model ran: Baseten is blocked on this workstation (no credentials, credit, pricing or release "
        "terms). Every cut below is a deterministic candidate for human review before any scaling, "
        f"labelled \"{CUT_LABEL}\". Gold mentions come from {data.SCREENING_LABEL}.", "",
        "Cut rule: the end of the first sentence or line holding the first gold mention (a `\\boxed{}` that "
        "normalizes to the gold answer, or the gold string standing alone). Prefixes over "
        f"{PREFIX_HEAD + PREFIX_TAIL:,} characters show their first {PREFIX_HEAD} and last {PREFIX_TAIL}; the "
        f"discarded tail shows its first {TAIL_SHOWN}.", "",
    ]  # fmt: skip
    for stratum, rule in STRATA.items():
        chosen = [c for c in candidates if c["stratum"] == stratum][:REVIEW_PER_STRATUM]
        lines += [f"## {stratum}", "", f"Rule: {rule}.", ""]
        for number, candidate in enumerate(chosen, 1):
            text, cut = texts[candidate["id"]], candidate["candidate_cut_char"]
            lines += [
                f"### {stratum[0]}{number}. `{candidate['id']}`", "",
                f"- gold: `{candidate['gold']}`; {candidate['num_tokens']:,} tokens, {len(text):,} characters; "
                f"usable: {candidate['usable']}; truncated: {candidate['truncated']}; teacher: {candidate['teacher']}",
                f"- first gold mention at character {candidate['first_mention_char']}; candidate cut at character "
                f"{cut} ({CUT_LABEL})", "",
            ]  # fmt: skip
            if cut is None:
                lines += ["No gold mention: no cut. Opening of the trace:", "", "~~~~", text[:PREFIX_HEAD], "~~~~", ""]
            else:
                lines += ["Prefix up to the cut:", "", "~~~~", _shown_prefix(text[:cut]), "~~~~", "",
                          "**--- cut boundary ---**", "", "Discarded tail:", "", "~~~~",
                          text[cut : cut + TAIL_SHOWN] or "(nothing after the cut)", "~~~~", ""]  # fmt: skip
            lines += ["Reviewer verdict: ___ (sufficient derivation / mention only / wrong)", ""]
    return "\n".join(lines)


def smpo_pairs(
    rollouts: Mapping[str, Sequence[Mapping[str, Any]]], min_gap: int = MIN_PAIR_GAP
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per problem, its shortest usable rollout (chosen) against its longest (rejected): both with an answer, the
    texts distinct. Returns the pairs with a gap of at least ``min_gap`` tokens and the gap distribution."""
    pairs, gaps = [], []
    for group, rows in sorted(rollouts.items()):
        answered = [r for r in rows if r["usable"] and not r["empty_content"]]
        if len({r["text_sha256"] for r in answered}) < 2:
            continue
        by_k = {r["k"]: r for r in answered}
        chosen, rejected = by_k[data.shortest_natural(answered)], by_k[data.longest_correct(answered)]
        gap = rejected["num_tokens"] - chosen["num_tokens"]
        gaps.append(gap)
        if gap >= min_gap:
            pairs.append({"group": group, "teacher": chosen["teacher"], "chosen_k": chosen["k"],
                          "rejected_k": rejected["k"], "chosen_tokens": chosen["num_tokens"],
                          "rejected_tokens": rejected["num_tokens"], "gap_tokens": gap})  # fmt: skip
    distribution = {
        "problems_with_two_distinct_answered_usable_rollouts": len(gaps),
        "gap_tokens": data.length_stats(gaps) if len(gaps) > 1 else None,
        "pairs_with_gap_at_least": {str(t): sum(g >= t for g in gaps) for t in GAP_THRESHOLDS},
    }
    return pairs, distribution


def pair_rows(
    pairs: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]], texts: Mapping[tuple[str, int], str],
    tokenizer: Any, template: str,
) -> tuple[list[dict[str, Any]], int]:  # fmt: skip
    """SMPO rows (``prompt``, ``chosen``, ``rejected`` message lists) of the pairs whose two replies render back to
    their own texts; also how many pairs failed that."""
    rows, failed = [], 0
    for pair in pairs:
        messages = meta[pair["group"]]["messages"]
        chosen, rejected = (texts[(pair["group"], pair[f"{side}_k"])] for side in ("chosen", "rejected"))
        if not all(generated_roundtrips(tokenizer, messages, text, thinking=True, train_template=template)
                   for text in (chosen, rejected)):  # fmt: skip
            failed += 1
            continue
        rows.append({
            "id": f"smpo20a/{pair['group']}", "prompt": messages,
            "chosen": [assistant_message_from_generated(chosen)],
            "rejected": [assistant_message_from_generated(rejected)],
            "chosen_id": f"{pair['group']}/g{pair['chosen_k']}",
            "rejected_id": f"{pair['group']}/g{pair['rejected_k']}",
            **{key: pair[key] for key in ("teacher", "chosen_tokens", "rejected_tokens", "gap_tokens")},
        })  # fmt: skip
    return rows, failed


def scaling_proposal(rollouts: Sequence[Mapping[str, Any]], members: Mapping[str, Sequence[str]]) -> dict:
    """Auditor token sizing for the full (a)+(b) candidate pool; no price is assumed."""
    by_id = {f"{r['group']}/g{r['k']}": r for r in rollouts}
    pool = sorted({row_id for stratum in list(STRATA)[:2] for row_id in members[stratum]})
    trace_tokens = [by_id[row_id]["num_tokens"] for row_id in pool]
    per_trace = (statistics.fmean(trace_tokens) if trace_tokens else 0.0) + AUDITOR_INSTRUCTIONS
    return {
        "pool": "every stratum (a) and (b) candidate, the two strata an ECN pruning or rescue would draw from",
        "traces": len(pool),
        "mean_trace_tokens": per_trace - AUDITOR_INSTRUCTIONS,
        "auditor_input_tokens_per_trace": per_trace,
        "auditor_output_tokens_per_trace": AUDITOR_VERDICT,
        "auditor_input_tokens_total": round(per_trace * len(pool)),
        "auditor_output_tokens_total": AUDITOR_VERDICT * len(pool),
        "plan": "a human reads the 30-trace pack first and the cut rule is fixed from it; then one auditor pass "
        "over the whole (a)+(b) pool with a spending cap, once credentials, credit, pricing and release terms are "
        "in hand. No second small pilot: the 150 candidates already sample every stratum. Cost is these token "
        "totals at the auditor's price, which is not known on this workstation.",
    }


def run(
    logs: Path, out: Path, *, groups_path: Path = data.ROLLOUTS / "groups.jsonl",
    grades_path: Path = data.ROLLOUTS / "grades.jsonl", tokenizer: Any = None, template: Optional[str] = None,
    check_sha: bool = True,
) -> dict[str, Any]:  # fmt: skip
    digests = {path.name: data.verify_input(path, data.INPUT_SHA256[path.name] if check_sha else None)
               for path in (groups_path, grades_path)}  # fmt: skip
    rollouts = data.load_rollouts(grades_path)
    meta = data.scan_texts(groups_path, rollouts)
    every = [r for rows in rollouts.values() for r in rows]
    members: dict[str, list[str]] = {stratum: [] for stratum in STRATA}
    for group, rows in rollouts.items():
        usable = sum(r["usable"] for r in rows)
        for r in rows:
            for stratum in strata_of(r, usable, meta[group]["answer"]):
                members[stratum].append(f"{group}/g{r['k']}")
    drawn = draw_candidates(members)
    wanted_ids = [row_id for ids in drawn.values() for row_id in ids]
    split = {row_id: (row_id.rsplit("/g", 1)[0], int(row_id.rsplit("/g", 1)[1])) for row_id in wanted_ids}
    pairs, gaps = smpo_pairs(rollouts)
    texts = data.read_texts(groups_path, set(split.values()) | {(p["group"], p[f"{s}_k"]) for p in pairs
                                                                 for s in ("chosen", "rejected")})  # fmt: skip
    candidates = []
    for stratum, ids in drawn.items():
        for row_id in ids:
            group, k = split[row_id]
            r, text = rollouts[group][k], texts[(group, k)]
            candidates.append({
                "id": row_id, "stratum": stratum, "gold": meta[group]["answer"], "num_tokens": r["num_tokens"],
                "teacher": r["teacher"], "usable": r["usable"], "truncated": r["truncated"],
                "first_mention_char": r["first_mention"], "early_mention": r["early_mention"],
                "candidate_cut_char": candidate_cut(text, r["first_mention_end"]), "cut_label": CUT_LABEL,
            })  # fmt: skip
    logs.mkdir(parents=True, exist_ok=True)
    candidates_sha = opd_traces.write_jsonl(logs / "ecn_candidates_150.jsonl", candidates)
    pack = review_pack(candidates, {c["id"]: texts[split[c["id"]]] for c in candidates})
    (logs / "ecn_manual_audit_30.md").write_text(pack + "\n", encoding="utf-8", newline="\n")
    tokenizer = tokenizer or load_gemma4_tokenizer()
    template = template or training_mix.train_template_text()
    rows, failed = pair_rows(pairs, meta, texts, tokenizer, template)
    pairs_sha = opd_traces.write_jsonl(out / "smpo_pairs.jsonl", rows)
    report = {
        "inputs_sha256": digests,
        "baseten": BASETEN,
        "stage1_screening": {
            "label": data.SCREENING_LABEL, "rollouts": len(every), "strata": STRATA,
            "counts": {stratum: len(ids) for stratum, ids in members.items()},
            "strata_overlap": "a rollout may fall in several strata; the draw takes it in the first only",
        },  # fmt: skip
        "candidates": {
            "file": "ecn_candidates_150.jsonl", "sha256": candidates_sha, "seed": SEED, "per_stratum": PER_STRATUM,
            "drawn": {stratum: len(ids) for stratum, ids in drawn.items()}, "cut_label": CUT_LABEL,
            "with_a_cut": sum(c["candidate_cut_char"] is not None for c in candidates),
        },  # fmt: skip
        "manual_audit_pack": {"file": "ecn_manual_audit_30.md", "traces": REVIEW_PER_STRATUM * len(STRATA),
                              "auditor_model_ran": False},  # fmt: skip
        "smpo_pairs": {
            "file": "smpo_pairs.jsonl", "sha256": pairs_sha,
            "rule": "per problem, shortest usable rollout (chosen) against the longest (rejected), both with a "
            f"non-empty answer and distinct texts, gap >= {MIN_PAIR_GAP} tokens, both rendering back to their text",
            **gaps, "pairs_over_the_gap": len(pairs), "dropped_not_rendering_back": failed, "pairs": len(rows),
        },  # fmt: skip
        "not_built": {
            name: "no ECN was verified (no auditor ran), so no prefix can be trusted as a sufficient derivation"
            for name in ("ecn_pruned_sft", "rescued_abandoned_correct")
        },
        "scaling_proposal": scaling_proposal(every, members),
    }
    (logs / "ecn_pilot_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("run")
    command.add_argument("--logs", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.logs, args.out), indent=2, default=str)[:8000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
