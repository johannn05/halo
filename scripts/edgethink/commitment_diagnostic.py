"""Prompt 20a, A4: do our models fail to find an answer, or find it and fail to commit? One fixed training cohort,
sampled naturally and with a logit bias against self-doubt triggers, scored for accuracy, length and stutter.

    python scripts/edgethink/commitment_diagnostic.py cohort
    python scripts/edgethink/commitment_diagnostic.py tokens
    python scripts/edgethink/commitment_diagnostic.py requests
    # ... each requests file answered by each model on a GPU (hf_jobs_vllm.py) ...
    python scripts/edgethink/commitment_diagnostic.py score --manifest artifacts/diagnostics_20a/completions.json

``cohort`` draws 64 training problems from ``grpo_signal_pilot.problem_pool`` (held-out problems and problems with
a ``dev_math`` item's text are left out there), with the teacher's verdicts at their pool shares and, inside each
verdict, Round-1 B1 step-600 pass-rate bins at their shares among that verdict's graded problems. Only problems
Round 1 graded are drawn, so every one carries a difficulty. No sealed benchmark is read here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import grpo_pilot  # noqa: E402
import grpo_signal_pilot  # noqa: E402
import offline_generation  # noqa: E402
import unboxed_answer_audit  # noqa: E402
from evaluation import extract_boxed_answer, parse_gemma4_thinking  # noqa: E402
from evaluation.gemma4_tokenizer import load_gemma4_tokenizer  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts" / "diagnostics_20a"
LOG_DIR = REPO_ROOT / "logs" / "20a"
ROUND1_GRADES = REPO_ROOT / "artifacts" / "grpo_round1_b1_step600_notrunc" / "grades.jsonl"
SEED = 20261220
COHORT_SIZE = 64
MAX_TOKENS = 8192
BUDGETS = (1024, 2048, 4096)
HESITATION_BIAS = -2.0
CONDITIONS = ("natural", "penalized")
VERDICTS = grpo_signal_pilot.VERDICTS
# Strict pass count of a problem's Round-1 group (k of n rollouts) -> difficulty bin.
DIFFICULTY_BINS = {"all_wrong": "k = 0", "hard": "0 < k < n/2", "medium": "n/2 <= k < n", "all_right": "k = n"}
# Self-doubt and restart triggers of Lotfi et al. (arXiv:2606.00206), in the forms Gemma 4 writes them.
TRIGGER_STRINGS = ("Wait", " Wait", "\nWait", "wait", " wait", "Alternatively", " Alternatively", "Hold", " Hold",
                   "Hmm", " Hmm")  # fmt: skip
# Connectives a solution needs: never penalized, whatever the paper's list holds.
EXCLUDED_WORDS = ("But", "However", "So", "If", "Then")
MIN_SPECIFIC_FIRST_PIECE = 4  # letters a multi-token string's first piece needs before it is specific enough to bias
TRIGGER_PATTERN = re.compile(r"\b(Wait|wait|Alternatively|Hold|Hmm)\b")
REVIEW_LABELS = ("discovery_failure", "commitment_failure", "termination_failure", "premature_stopping",
                 "redundant_successful", "productive_verification", "ordinary_error", "efficient_success",
                 "ambiguous")  # fmt: skip
AUDIT_PER_CELL = 6
HEAD_CHARACTERS, TAIL_CHARACTERS = 600, 1200


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _slim_mix_rows(path: Path) -> Iterator[dict[str, Any]]:
    """The id and teacher verdict of every mix row, streamed: the file is too large to hold whole."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                yield {"id": row["id"], "meta": {"teacher_correct": (row.get("meta") or {}).get("teacher_correct")}}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def load_pool() -> tuple[list[dict[str, Any]], dict[str, int]]:
    retention = read_jsonl(grpo_signal_pilot.RETENTION_REQUESTS)
    return grpo_signal_pilot.problem_pool(
        [read_jsonl(path) for path in grpo_signal_pilot.POOL_REQUESTS],
        list(_slim_mix_rows(grpo_signal_pilot.MIX_DIR / "mix_rows.jsonl")),
        [row["id"] for row in read_jsonl(grpo_signal_pilot.MIX_DIR / "heldout.jsonl")],
        [row for row in retention if row["id"].startswith("dev_math::")],
    )


def round1_pass_counts(grades: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, int]]:
    """(strictly correct, rollouts) of every Round-1 group."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for grade in grades:
        counts[str(grade["group"])][0] += bool(grade["correct_strict"])
        counts[str(grade["group"])][1] += 1
    return {group: (passed, total) for group, (passed, total) in counts.items()}


def difficulty_bin(passed: int, total: int) -> str:
    if passed == 0:
        return "all_wrong"
    if passed == total:
        return "all_right"
    return "hard" if 2 * passed < total else "medium"


def largest_remainder(sizes: Mapping[str, int], count: int) -> dict[str, int]:
    """``count`` split over the keys in proportion to ``sizes``; ties go to the key that sorts first."""
    total = sum(sizes.values())
    exact = {key: count * size / total for key, size in sizes.items()}
    quota = {key: int(share) for key, share in exact.items()}
    for key in sorted(exact, key=lambda k: (quota[k] - exact[k], k))[: count - sum(quota.values())]:
        quota[key] += 1
    return quota


def select_cohort(
    pool: Sequence[Mapping[str, Any]], pass_counts: Mapping[str, tuple[int, int]], count: int = COHORT_SIZE,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """``count`` problems: verdicts at their pool shares, then difficulty bins at their shares among the verdict's
    Round-1-graded problems, each bin drawn by ``random.Random(f"{seed}:{verdict}:{bin}").sample`` of the
    group-sorted problems. Raises when a verdict has fewer graded problems than its quota."""
    verdict_quota = largest_remainder(Counter(str(problem["teacher"]) for problem in pool), count)
    chosen = []
    for verdict, quota in sorted(verdict_quota.items()):
        by_bin: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for problem in sorted(pool, key=lambda p: p["group"]):
            if problem["teacher"] == verdict and problem["group"] in pass_counts:
                by_bin[difficulty_bin(*pass_counts[problem["group"]])].append(problem)
        graded = sum(len(rows) for rows in by_bin.values())
        if graded < quota:
            raise ValueError(f"verdict {verdict!r} needs {quota} problems and Round 1 graded only {graded}")
        if not quota:
            continue
        for name, share in largest_remainder({name: len(rows) for name, rows in by_bin.items()}, quota).items():
            for problem in random.Random(f"{seed}:{verdict}:{name}").sample(by_bin[name], share):
                passed, total = pass_counts[problem["group"]]
                chosen.append({**problem, "difficulty": name, "round1_pass": [passed, total]})
    return sorted(chosen, key=lambda p: p["group"])


def cohort_digest(cohort: Sequence[Mapping[str, Any]]) -> str:
    """sha256 of the cohort's ids, verdicts, problems and gold answers, in cohort order."""
    rows = [[p["group"], p["teacher"], p["problem"], p["answer"]] for p in cohort]
    return _sha256_bytes(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def cohort_record(
    cohort: Sequence[Mapping[str, Any]], pool: Sequence[Mapping[str, Any]], left_out: Mapping[str, int],
    graded: int, seed: int = SEED,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "size": len(cohort),
        "rule": "teacher verdicts at their pool shares (largest remainders); inside each verdict, Round-1 B1 "
        "step-600 strict pass-rate bins at their shares among the verdict's graded problems; each bin drawn by "
        "random.Random(f'{seed}:{verdict}:{bin}').sample of the group-sorted problems. Only problems Round 1 "
        "graded (artifacts/grpo_round1_b1_step600_notrunc/grades.jsonl) are drawn.",
        "difficulty_bins": DIFFICULTY_BINS,
        "pool": len(pool),
        "pool_graded_by_round1": graded,
        "left_out_of_pool": dict(left_out),
        "pool_verdicts": dict(Counter(p["teacher"] for p in pool)),
        "cohort_verdicts": dict(Counter(p["teacher"] for p in cohort)),
        "cohort_difficulty": dict(Counter(p["difficulty"] for p in cohort)),
        "cohort_verdict_by_difficulty": dict(Counter(f"{p['teacher']}/{p['difficulty']}" for p in cohort)),
        "inputs_sha256": {
            path.relative_to(REPO_ROOT).as_posix(): _sha256_file(path)
            for path in (*grpo_signal_pilot.POOL_REQUESTS, ROUND1_GRADES)
        },
        "cohort_sha256": cohort_digest(cohort),
        "problems": [
            {"group": p["group"], "teacher": p["teacher"], "difficulty": p["difficulty"],
             "round1_pass": p["round1_pass"]}
            for p in cohort
        ],  # fmt: skip
        "sealed_benchmarks": "not read: the pool was deduplicated against MATH-500 and AIME when it was built",
    }


def load_cohort(record: Mapping[str, Any], pool: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The cohort's problems from the pool, in the record's order; raises when one is missing or the digest moved."""
    by_group = {p["group"]: p for p in pool}
    missing = [row["group"] for row in record["problems"] if row["group"] not in by_group]
    if missing:
        raise ValueError(f"{len(missing)} cohort problems are not in the pool, e.g. {missing[:3]}")
    cohort = [{**by_group[row["group"]], **row} for row in record["problems"]]
    if cohort_digest(cohort) != record["cohort_sha256"]:
        raise ValueError("the cohort's problems differ from those cohort.json was written from: rebuild it")
    return cohort


def trigger_preflight(tokenizer: Any) -> dict[str, Any]:
    """Token ids of every trigger string, and the ``{token_id: bias}`` map: a single-token string's id, or a
    multi-token string's first id only when that piece is specific to the trigger word."""
    excluded = {}
    for word in EXCLUDED_WORDS:
        for form in (word, f" {word}"):
            excluded.update(dict.fromkeys(tokenizer.encode(form, add_special_tokens=False), form))
    entries, bias = [], {}
    for text in TRIGGER_STRINGS:
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        pieces = [tokenizer.decode([token]) for token in ids]
        entry: dict[str, Any] = {"text": text, "token_ids": ids, "pieces": pieces, "single_token": len(ids) == 1}
        first, word = pieces[0], text.strip()
        letters = first.strip()
        if ids[0] in excluded:
            entry["biased_id"], entry["skipped"] = None, f"token {ids[0]} also encodes {excluded[ids[0]]!r}"
        elif len(ids) == 1:
            entry["biased_id"] = ids[0]
        elif len(letters) >= MIN_SPECIFIC_FIRST_PIECE and word.startswith(letters):
            entry["biased_id"] = ids[0]
            entry["note"] = f"multi-token: first piece {first!r} is specific to {word!r}"
        else:
            covered = [token for token in ids[1:] if token in bias]
            entry["biased_id"] = None
            entry["skipped"] = (
                f"first piece {first!r} (id {ids[0]}) is not specific to {word!r}: biasing it would hit ordinary text"
                + (f"; the word's own token {covered} is already biased" if covered else "")
            )
        if entry["biased_id"] is not None:
            bias[entry["biased_id"]] = HESITATION_BIAS
        entries.append(entry)
    return {
        "source": "Lotfi et al., arXiv:2606.00206: self-doubt and restart triggers only",
        "rule": "a single-token string is biased; a multi-token string's first token only when its piece holds at "
        f"least {MIN_SPECIFIC_FIRST_PIECE} letters that start the trigger word; no id that also encodes an "
        "excluded connective",
        "excluded_connectives": list(EXCLUDED_WORDS),
        "bias": HESITATION_BIAS,
        "strings": entries,
        "logit_bias": {str(token): value for token, value in sorted(bias.items())},
    }


def cohort_requests(
    cohort: Sequence[Mapping[str, Any]], logit_bias: Optional[Mapping[str, float]] = None, seed: int = SEED
) -> list[dict[str, Any]]:
    """One request per problem in ``grpo_signal_pilot.rollout_requests``' format; ``logit_bias`` (string token id
    to bias, as ``/v1/completions`` takes it) is added to every request when given."""
    rows = grpo_signal_pilot.rollout_requests(cohort, rollouts=1, seed=seed, max_tokens=MAX_TOKENS)
    if logit_bias:
        bias = {str(token): float(value) for token, value in logit_bias.items()}
        rows = [{**row, "logit_bias": bias} for row in rows]
    return rows


def valid_boxed_format(text: str) -> bool:
    parsed = parse_gemma4_thinking(text)
    return bool(parsed.compliant and parsed.answer_text and extract_boxed_answer(parsed.answer_text) is not None)


def score_completion(request: Mapping[str, Any], completion: Mapping[str, Any]) -> dict[str, Any]:
    text, gold = str(completion.get("text", "")), str(request["answer"])
    truncated = bool(completion.get("truncated"))
    valid = valid_boxed_format(text)
    strict = offline_generation.teacher_is_correct(text, gold)
    relaxed = strict or (not valid and not truncated and unboxed_answer_audit.relaxed_match(text, gold) is not None)
    triggers = Counter(TRIGGER_PATTERN.findall(text))
    return {
        "id": request["id"], "group": request["group"], "teacher": request.get("teacher"),
        "tokens": int(completion["num_tokens"]), "truncated": truncated, "valid_format": valid,
        "strict": strict, "relaxed": relaxed, "stutter": grpo_pilot.opens_thought_twice(text),
        "collapsed": grpo_pilot.is_collapsed(text), "triggers": dict(triggers),
    }  # fmt: skip


def _mean(values: Sequence[float]) -> Optional[float]:
    return statistics.fmean(values) if values else None


def cell_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Accuracy, length, format, stutter and trigger rates of one model under one condition."""
    count = len(records)
    tokens = [r["tokens"] for r in records]
    correct = [r for r in records if r["strict"]]
    triggers: Counter = Counter()
    for record in records:
        triggers.update(record["triggers"])
    total_tokens = sum(tokens)
    return {
        "completions": count,
        "accuracy_strict": len(correct) / count,
        "accuracy_relaxed": sum(r["relaxed"] for r in records) / count,
        "accuracy_within_budget": {
            str(budget): sum(r["strict"] and r["tokens"] <= budget for r in records) / count for budget in BUDGETS
        },
        "mean_tokens": {"all": _mean(tokens), "correct": _mean([r["tokens"] for r in correct]),
                        "incorrect": _mean([r["tokens"] for r in records if not r["strict"]])},  # fmt: skip
        "tokens_per_correct": total_tokens / len(correct) if correct else None,
        "valid_format": sum(r["valid_format"] for r in records) / count,
        "truncation": sum(r["truncated"] for r in records) / count,
        "stutter": sum(r["stutter"] for r in records) / count,
        "collapsed": sum(r["collapsed"] for r in records) / count,
        "triggers_per_1k_tokens": 1000 * sum(triggers.values()) / total_tokens if total_tokens else None,
        "triggers_per_1k_tokens_by_word": {
            word: 1000 * value / total_tokens for word, value in sorted(triggers.items())
        } if total_tokens else {},
    }  # fmt: skip


def _paired(natural: Sequence[Mapping[str, Any]], penalized: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_group = {r["group"]: r for r in natural}
    pairs = [(by_group[r["group"]], r) for r in penalized if r["group"] in by_group]
    return {
        "problems": len(pairs),
        "wrong_to_right": sum(not a["strict"] and b["strict"] for a, b in pairs),
        "right_to_wrong": sum(a["strict"] and not b["strict"] for a, b in pairs),
        "mean_token_change": _mean([b["tokens"] - a["tokens"] for a, b in pairs]),
    }


def score(manifest: Mapping[str, Any], base: Path = REPO_ROOT) -> tuple[dict[str, Any], dict[str, list[dict]]]:
    """Every model x condition named in ``manifest`` scored; a missing file or failed request is recorded.

    ``manifest``: ``{"requests": {condition: path}, "models": {model: {condition: path}}}``, paths relative to
    ``base``. Returns the report and the scored records with their texts, by ``model/condition``."""
    requests = {
        condition: {row["id"]: row for row in read_jsonl(base / path)}
        for condition, path in manifest["requests"].items()
    }
    report: dict[str, Any] = {"cells": {}, "missing": [], "paired": {}}
    cells: dict[str, list[dict[str, Any]]] = {}
    for model, files in sorted(manifest["models"].items()):
        for condition in CONDITIONS:
            path = files.get(condition)
            if not path or not (base / path).exists():
                report["missing"].append({"model": model, "condition": condition, "path": path})
                continue
            completions = {row["id"]: row for row in read_jsonl(base / path)}
            records, failed = [], []
            for request_id, request in requests[condition].items():
                completion = completions.get(request_id)
                if completion is None or "error" in completion:
                    failed.append(request_id)
                    continue
                records.append({**score_completion(request, completion), "text": str(completion.get("text", "")),
                                "problem": request["problem"], "answer": request["answer"]})  # fmt: skip
            key = f"{model}/{condition}"
            cells[key] = records
            summary = cell_summary(records) if records else {"completions": 0}
            report["cells"][key] = {**summary, "requests_without_a_completion": failed}
        if f"{model}/natural" in cells and f"{model}/penalized" in cells:
            report["paired"][model] = _paired(cells[f"{model}/natural"], cells[f"{model}/penalized"])
    report["completions_scored"] = sum(len(records) for records in cells.values())
    report["definitions"] = {
        "accuracy_strict": "offline_generation.teacher_is_correct: thinking-compliant with a matching boxed answer",
        "accuracy_relaxed": "strict, or an unboxed completion that finished whose closing lines state the gold "
        "answer (unboxed_answer_audit.relaxed_match), as grpo_signal_pilot scores it",
        "accuracy_within_budget": "strictly correct with at most that many completion tokens, over all completions",
        "tokens_per_correct": "sum of all completion tokens / number strictly correct",
        "stutter": "grpo_pilot.opens_thought_twice", "collapsed": "grpo_pilot.is_collapsed",
        "triggers": f"matches of {TRIGGER_PATTERN.pattern} in the whole completion text",
    }  # fmt: skip
    return report, cells


def _trim(text: str) -> str:
    if len(text) <= HEAD_CHARACTERS + TAIL_CHARACTERS:
        return text
    skipped = len(text) - HEAD_CHARACTERS - TAIL_CHARACTERS
    return f"{text[:HEAD_CHARACTERS]}\n\n[... {skipped} characters left out ...]\n\n{text[-TAIL_CHARACTERS:]}"


def audit_sample(records: Sequence[Mapping[str, Any]], key: str, seed: int = SEED) -> list[Mapping[str, Any]]:
    """``AUDIT_PER_CELL`` records: up to two each of correct, wrong-and-finished and truncated, the shortfall filled
    from the rest; drawn by ``random.Random(f"{seed}:{key}")``."""
    rng = random.Random(f"{seed}:{key}")
    strata = {
        "correct": [r for r in records if r["strict"]],
        "incorrect": [r for r in records if not r["strict"] and not r["truncated"]],
        "truncated": [r for r in records if not r["strict"] and r["truncated"]],
    }
    per = AUDIT_PER_CELL // len(strata)
    chosen = [r for rows in strata.values() for r in rng.sample(rows, min(per, len(rows)))]
    rest = [r for r in records if r not in chosen]
    chosen += rng.sample(rest, min(AUDIT_PER_CELL - len(chosen), len(rest)))
    return sorted(chosen, key=lambda r: r["group"])


def audit_pack(cells: Mapping[str, Sequence[Mapping[str, Any]]], missing: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Prompt 20a diagnostic audit pack",
        "",
        "No auditor model ran: Baseten was blocked (no credentials). Every classification line below is blank and "
        "is for human review. No failure class is inferred from text patterns.",
        "",
        f"Labels (pick one): {', '.join(REVIEW_LABELS)}.",
        "",
        f"{AUDIT_PER_CELL} traces per model x condition, mixing correct, wrong-and-finished and truncated; each "
        f"completion shows its first {HEAD_CHARACTERS} and last {TAIL_CHARACTERS} characters.",
    ]
    for gap in missing:
        lines += ["", f"Missing: {gap['model']} / {gap['condition']} ({gap['path']})"]
    for key, records in sorted(cells.items()):
        lines += ["", f"## {key}"]
        for record in audit_sample(records, key):
            outcome = "correct" if record["strict"] else ("truncated" if record["truncated"] else "incorrect")
            lines += [
                "", f"### {key} :: {record['group']}", "",
                f"- outcome: {outcome}; tokens: {record['tokens']}; valid format: {record['valid_format']}; "
                f"teacher: {record['teacher']}",
                f"- gold answer: `{record['answer']}`", "", "Problem:", "", "```text", str(record["problem"]), "```",
                "", "Completion (trimmed):", "", "```text", _trim(record["text"]), "```", "",
                "Classification: ____________________", "Reviewer note: ____________________",
            ]  # fmt: skip
    return "\n".join(lines) + "\n"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cohort")
    commands.add_parser("tokens")
    commands.add_parser("requests")
    scoring = commands.add_parser("score")
    scoring.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "cohort":
        pool, left_out = load_pool()
        counts = round1_pass_counts(read_jsonl(ROUND1_GRADES))
        cohort = select_cohort(pool, counts)
        record = cohort_record(cohort, pool, left_out, sum(p["group"] in counts for p in pool))
        _write_json(OUT_DIR / "cohort.json", record)
        print(json.dumps({key: value for key, value in record.items() if key != "problems"}, indent=2))
    elif args.command == "tokens":
        preflight = trigger_preflight(load_gemma4_tokenizer())
        _write_json(LOG_DIR / "hesitation_token_preflight.json", preflight)
        print(json.dumps(preflight, indent=2, ensure_ascii=False))
    elif args.command == "requests":
        record = json.loads((OUT_DIR / "cohort.json").read_text(encoding="utf-8"))
        bias = json.loads((LOG_DIR / "hesitation_token_preflight.json").read_text(encoding="utf-8"))["logit_bias"]
        cohort = load_cohort(record, load_pool()[0])
        digests = {}
        for condition, rows in (("natural", cohort_requests(cohort)), ("penalized", cohort_requests(cohort, bias))):
            path = OUT_DIR / f"requests_{condition}.jsonl"
            offline_generation.write_jsonl(path, rows)
            digests[path.name] = {"rows": len(rows), "sha256": _sha256_file(path)}
        print(json.dumps({"logit_bias": bias, "files": digests}, indent=2))
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        report, cells = score(manifest)
        _write_json(LOG_DIR / "commitment_hesitation_diagnostic.json", report)
        pack = LOG_DIR / "diagnostic_audit_pack.md"
        pack.write_text(audit_pack(cells, report["missing"]), encoding="utf-8", newline="\n")
        print(json.dumps({"completions_scored": report["completions_scored"], "missing": report["missing"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
