"""Matched single-token forks on the quantized student's own trajectories: requests, selection and report.

    python scripts/edgethink/counterfactual_forks.py requests --out <dir>/requests.jsonl
    python scripts/edgethink/counterfactual_forks.py select --requests <dir>/requests.jsonl \
        --completions <dir>/baseline/completions.jsonl --positions <dir>/baseline/positions.pt --out-dir <dir>
    python scripts/edgethink/counterfactual_forks.py report --requests <dir>/requests.jsonl \
        --completions <dir>/baseline/completions.jsonl --forks <dir>/forks.json \
        --branches <dir>/branches/completions.jsonl --out <dir>/report.json

``requests`` samples training-domain math problems whose gold answer the frozen grader can parse. The student
answers each once and ``three_way_scorer.py`` scores every sampled token. ``select`` reads those scores and no
grade: a fork is a sampled position where the master weights and the student prefer different tokens
(:func:`eligible_forks`). Forks are binned by ``s = JS(pM, pQ)`` over all problems (:data:`HIGH_S_QUANTILE`,
:data:`LOWER_S_QUANTILE`); a problem gives one high-``s`` fork and the lower-``s`` fork nearest to it in
:data:`MATCH_FEATURES`. Each fork is continued twice from the same prefix by the same student with the same seed:
``orig_w3`` forces the token the student sampled, ``master_alt`` the master's most likely token.

``report`` grades the branches with the frozen scorer (and the relaxed reading, informational) and gives, per arm,
rescues, harms, the net change, tokens and truncation with intervals from resampling problems. A diagnostic: no
branch is training data, and nothing here decides a gate.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import gate3_baseline_report as baseline_report  # noqa: E402
import offline_generation as generation  # noqa: E402
import three_way_scorer as scorer  # noqa: E402
import unboxed_answer_audit as unboxed  # noqa: E402
from evaluation import (  # noqa: E402
    answers_match,
    extract_boxed_answer,
    parse_gemma4_thinking,
    require_locked_math_grader,
)
from evaluation.gemma4_tokenizer import LocalGemma4Tokenizer  # noqa: E402

POOL = REPO_ROOT / "artifacts" / "generation" / "train_math" / "requests.jsonl"
PROBLEMS = 60
SAMPLE_SEED = 20261205
REQUEST_SEED = 1205  # base of the seeds sent to the server, which stay below 2**31
MAX_TOKENS = 8192
SKIP_FIRST_TOKENS = 16  # a fork needs this many sampled tokens before it
SKIP_LAST_TOKENS = 32  # and this many after it
HIGH_S_QUANTILE = 0.75  # high-s: s at or above this quantile of all eligible forks
LOWER_S_QUANTILE = 0.50  # lower-s: s at or below this one
MATCH_FEATURES = ("entropy_master", "relative_position", "logp_master_alt", "logp_student_alt")
STOP_TOKEN_IDS = (1, 106, 50)  # <eos>, <turn|>, <|tool_response>: forced, one would end the answer at the fork
BOXED = "\\boxed{"
ARMS = ("high_s", "lower_s")
BRANCHES = ("orig_w3", "master_alt")
FORK_FIELDS = (
    "entropy_master", "entropy_student", "logp_master_alt", "logp_student_alt", "logp_master_token",
    "logp_student_token", "kl_teacher_master", "kl_teacher_student",
)  # fmt: skip
EXCLUSIONS = (
    "in_the_first_tokens", "in_the_last_tokens", "at_or_after_the_last_boxed_answer",
    "master_prefers_the_sampled_token", "master_prefers_a_stop_token",
)  # fmt: skip


def gold_is_verifiable(gold: str) -> bool:
    """True when the frozen grader's symbolic stage parses the answer: it equates it with itself in brackets."""
    return answers_match(f"({gold})", gold)


def sample_requests(
    pool: Sequence[Mapping[str, Any]], tokenizer: Any, *, count: int = PROBLEMS, seed: int = SAMPLE_SEED
) -> list[dict[str, Any]]:
    """``count`` requests of the pool, sampled with ``seed`` among those with a verifiable gold answer.

    Each is sent as the token ids of its rendered prompt, the prefix the scorer reads, with a seed of its own.
    Raises ``ValueError`` when the pool is too small or a prompt does not tokenize to its recorded length.
    """
    usable = sorted((row for row in pool if gold_is_verifiable(str(row["answer"]))), key=lambda row: row["id"])
    if len(usable) < count:
        raise ValueError(f"{len(usable)} problems of the pool have a verifiable gold answer, {count} are asked for")
    requests = []
    for index, row in enumerate(random.Random(seed).sample(usable, count)):
        prompt_ids = generation.encode(tokenizer, row["prompt"])
        if len(prompt_ids) != row["prompt_tokens"]:
            raise ValueError(f"{row['id']}: {len(prompt_ids)} prompt tokens, the pool recorded {row['prompt_tokens']}")
        requests.append(
            {
                "id": f"counterfactual/{row['group']}",
                "source_id": row["id"],
                "prompt": prompt_ids,
                "prompt_ids": prompt_ids,
                "prompt_text": row["prompt"],
                "prompt_tokens": len(prompt_ids),
                "max_tokens": MAX_TOKENS,
                "seed": generation.request_seed(REQUEST_SEED, index),
                "problem": row["problem"],
                "answer": str(row["answer"]),
            }
        )
    return requests


def boxed_token_index(tokenizer: Any, token_ids: Sequence[int]) -> Optional[int]:
    """The index of the token that opens the last ``\\boxed{`` of the decoded tokens, or ``None`` without one."""
    offset = tokenizer.decode(list(token_ids), skip_special_tokens=False).rfind(BOXED)
    if offset < 0:
        return None
    low, high = 1, len(token_ids)  # the shortest prefix whose text reaches past the offset
    while low < high:
        middle = (low + high) // 2
        if len(tokenizer.decode(list(token_ids[:middle]), skip_special_tokens=False)) > offset:
            high = middle
        else:
            low = middle + 1
    return low - 1


def eligible_forks(
    rows: Sequence[Mapping[str, Any]], fields: Mapping[str, Tensor], boxed: Sequence[Optional[int]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every eligible fork of the scored completions, and how many positions each rule removed.

    A position ``t`` of a completion of ``C`` sampled tokens is a candidate when the master's and the student's
    most likely tokens differ. It is eligible when also ``SKIP_FIRST_TOKENS <= t < C - SKIP_LAST_TOKENS``, ``t`` is
    before the token that opens the last boxed answer (``boxed[row]``), and the master's most likely token is
    neither the sampled one nor a stop token. The rules are counted in that order. Raises ``ValueError`` when the
    scorer's positions are not the rows' completions.
    """
    row_of = fields["row"].to(torch.int64)
    forks: list[dict[str, Any]] = []
    removed: Counter[str] = Counter()
    candidates = 0
    for index, row in enumerate(rows):
        start, end = row["spans"][0]
        picked = (row_of == index).nonzero().squeeze(-1)
        length = end - start
        if len(picked) != length or fields["token"][picked].tolist() != list(row["input_ids"][start:end]):
            raise ValueError(f"row {row['id']}: the scored positions are not its {length} sampled tokens")
        differ = fields["argmax_master"][picked] != fields["argmax_student"][picked]
        for t in differ.nonzero().squeeze(-1).tolist():
            candidates += 1
            position = int(picked[t])
            sampled, alt = int(fields["token"][position]), int(fields["argmax_master"][position])
            if t < SKIP_FIRST_TOKENS:
                removed["in_the_first_tokens"] += 1
            elif t >= length - SKIP_LAST_TOKENS:
                removed["in_the_last_tokens"] += 1
            elif boxed[index] is not None and t >= boxed[index]:
                removed["at_or_after_the_last_boxed_answer"] += 1
            elif alt == sampled:
                removed["master_prefers_the_sampled_token"] += 1
            elif alt in STOP_TOKEN_IDS:
                removed["master_prefers_a_stop_token"] += 1
            else:
                forks.append(
                    {
                        "problem": row["id"],
                        "t": t,
                        "completion_tokens": length,
                        "relative_position": t / length,
                        "s": float(fields["js_master_student"][position]),
                        "sampled_token": sampled,
                        "master_token": alt,
                        "student_token": int(fields["argmax_student"][position]),
                        **{key: float(fields[key][position]) for key in FORK_FIELDS},
                    }
                )
    counts = {
        "scored_positions": int(len(row_of)),
        "master_and_student_prefer_different_tokens": candidates,
        "removed": {name: removed[name] for name in EXCLUSIONS},
        "eligible": len(forks),
    }
    return forks, counts


def select_pairs(
    forks: Sequence[Mapping[str, Any]], problems: Sequence[str], *, seed: int = SAMPLE_SEED
) -> dict[str, Any]:
    """One high-``s`` fork and its matched lower-``s`` fork for every problem that has both.

    The cutoffs are quantiles of ``s`` over all eligible forks. A problem's high-``s`` fork is drawn with a seed
    of its own among its forks at or above the upper cutoff; its control is its fork at or below the lower cutoff
    (and below the upper one, so no fork is in both bins when the cutoffs meet) with the smallest Euclidean
    distance over :data:`MATCH_FEATURES`, each scaled by its standard deviation over all eligible forks (the
    earlier fork on a tie). A problem without both is listed under ``excluded``.
    """
    if not forks:
        return {"cutoffs": None, "pairs": [], "excluded": {problem: "no_eligible_fork" for problem in problems}}
    s = torch.tensor([fork["s"] for fork in forks], dtype=torch.float64)
    high_cut, low_cut = (float(torch.quantile(s, level)) for level in (HIGH_S_QUANTILE, LOWER_S_QUANTILE))
    features = torch.tensor([[fork[key] for key in MATCH_FEATURES] for fork in forks], dtype=torch.float64)
    spread = features.std(dim=0, unbiased=False) if len(forks) > 1 else torch.ones(len(MATCH_FEATURES))
    scale = torch.where(spread > 0, spread, torch.ones_like(spread)).tolist()

    def distance(first: Mapping[str, Any], second: Mapping[str, Any]) -> float:
        return sum(((first[key] - second[key]) / unit) ** 2 for key, unit in zip(MATCH_FEATURES, scale)) ** 0.5

    pairs, excluded = [], {}
    for problem in problems:
        own = sorted((fork for fork in forks if fork["problem"] == problem), key=lambda fork: fork["t"])
        high = [fork for fork in own if fork["s"] >= high_cut]
        lower = [fork for fork in own if fork["s"] <= low_cut and fork["s"] < high_cut]
        if not own or not high or not lower:
            excluded[problem] = "no_eligible_fork" if not own else "no_high_s_fork" if not high else "no_lower_s_fork"
            continue
        chosen = random.Random(f"{seed}:{problem}").choice(high)
        control = min(lower, key=lambda fork: (distance(chosen, fork), fork["t"]))
        pairs.append(
            {
                "problem": problem,
                "high_s": dict(chosen),
                "lower_s": dict(control),
                "eligible_forks": {"all": len(own), "high_s": len(high), "lower_s": len(lower)},
                "match": {
                    "distance": distance(chosen, control),
                    "high_minus_lower": {key: chosen[key] - control[key] for key in ("s", *MATCH_FEATURES)},
                },
            }
        )
    return {
        "cutoffs": {"high_s_at_or_above": high_cut, "lower_s_at_or_below": low_cut},
        "eligible_by_bin": {
            "high_s": int((s >= high_cut).sum()),
            "lower_s": int(((s <= low_cut) & (s < high_cut)).sum()),
            "between": int(((s > low_cut) & (s < high_cut)).sum()),
        },
        "feature_scale": dict(zip(MATCH_FEATURES, scale)),
        "pairs": pairs,
        "excluded": excluded,
    }


def match_quality(pairs: Sequence[Mapping[str, Any]], scale: Mapping[str, float]) -> dict[str, Any]:
    """Per feature: both arms' means, the mean difference in the feature's standard deviations, and the mean
    absolute difference; ``s`` is listed beside them unscaled."""
    quality: dict[str, Any] = {}
    for key in ("s", *MATCH_FEATURES):
        high = torch.tensor([pair["high_s"][key] for pair in pairs], dtype=torch.float64)
        lower = torch.tensor([pair["lower_s"][key] for pair in pairs], dtype=torch.float64)
        quality[key] = {
            "mean_high_s": float(high.mean()),
            "mean_lower_s": float(lower.mean()),
            "mean_absolute_difference": float((high - lower).abs().mean()),
            "standardized_mean_difference": float((high - lower).mean() / scale[key]) if key in scale else None,
        }
    quality["mean_distance"] = float(torch.tensor([pair["match"]["distance"] for pair in pairs]).mean())
    return quality


def branch_requests(
    requests: Sequence[Mapping[str, Any]], completions: Mapping[str, Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Two requests per fork: the prompt and the sampled tokens before the fork, then the branch's forced token.

    The prompt is token ids. Both branches of a fork share a seed and may sample what is left of
    :data:`MAX_TOKENS` after the forced token. No request carries the gold answer.
    """
    order = {request["id"]: index for index, request in enumerate(requests)}
    by_id = {request["id"]: request for request in requests}
    out = []
    for pair in pairs:
        problem = pair["problem"]
        sampled = completions[problem]["token_ids"]
        for arm_index, arm in enumerate(ARMS):
            fork = pair[arm]
            pair_seed = generation.request_seed(REQUEST_SEED + 1, order[problem], arm_index)
            for branch, forced in zip(BRANCHES, (fork["sampled_token"], fork["master_token"])):
                prompt = [*by_id[problem]["prompt_ids"], *sampled[: fork["t"]], forced]
                out.append(
                    {
                        "id": f"{problem}::{arm}::{branch}",
                        "problem": problem,
                        "arm": arm,
                        "branch": branch,
                        "fork_t": fork["t"],
                        "forced_token": forced,
                        "prompt": prompt,
                        "prompt_tokens": len(prompt),
                        "max_tokens": MAX_TOKENS - (fork["t"] + 1),
                        "seed": pair_seed,
                    }
                )
    return out


def completion_text(tokenizer: Any, token_ids: Sequence[int]) -> str:
    """The text the server returns for these sampled tokens: decoded without the stop token that ended them."""
    ids = list(token_ids)
    if ids and ids[-1] in STOP_TOKEN_IDS:
        ids = ids[:-1]
    return tokenizer.decode(ids, skip_special_tokens=False)


def grade(text: str, gold: str, truncated: bool) -> dict[str, bool]:
    """``strict``: the frozen dev_math reading. ``relaxed`` (informational) also accepts a finished, unboxed
    completion whose closing lines state the gold answer."""
    parsed = parse_gemma4_thinking(text)
    boxed = extract_boxed_answer(parsed.answer_text) if parsed.compliant and parsed.answer_text else None
    strict = generation.teacher_is_correct(text, gold)
    relaxed = strict or (boxed is None and not truncated and unboxed.relaxed_match(text, gold) is not None)
    return {"strict": strict, "relaxed": relaxed, "boxed": boxed is not None}


def arm_statistics(outcomes: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """The paired statistics of one arm over the last dimension of ``[..., pairs]`` tensors.

    ``outcomes`` holds ``correct_<branch>``, ``tokens_<branch>`` and ``truncated_<branch>`` for both branches. A
    rescue is ``orig_w3`` wrong and ``master_alt`` right, a harm the reverse; a share is over all pairs, a rate
    over the pairs that could be rescued or harmed (``nan`` when there is none).
    """
    a, b = outcomes["correct_orig_w3"], outcomes["correct_master_alt"]
    rescue, harm = (1 - a) * b, a * (1 - b)
    wrong, right = (1 - a).sum(-1), a.sum(-1)
    return {
        "accuracy_orig_w3": a.mean(-1),
        "accuracy_master_alt": b.mean(-1),
        "net_accuracy_change": (b - a).mean(-1),
        "rescue_share": rescue.mean(-1),
        "harm_share": harm.mean(-1),
        "rescue_rate_of_wrong": rescue.sum(-1) / wrong,
        "harm_rate_of_right": harm.sum(-1) / right,
        "mean_total_tokens_orig_w3": outcomes["tokens_orig_w3"].mean(-1),
        "mean_total_tokens_master_alt": outcomes["tokens_master_alt"].mean(-1),
        "total_tokens_change": (outcomes["tokens_master_alt"] - outcomes["tokens_orig_w3"]).mean(-1),
        "truncation_rate_orig_w3": outcomes["truncated_orig_w3"].mean(-1),
        "truncation_rate_master_alt": outcomes["truncated_master_alt"].mean(-1),
    }


def _interval(point: Tensor, draws: Tensor) -> dict[str, Any]:
    defined = draws[~torch.isnan(draws)]
    low, high = (
        torch.quantile(defined, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        if len(defined)
        else (None, None)
    )
    value = None if bool(torch.isnan(point)) else float(point)
    return {"value": value, "ci95": [low, high], "undefined_draws": int(len(draws) - len(defined))}


def clustered_bootstrap(
    arms: Mapping[str, Mapping[str, Tensor]], *, draws: int = baseline_report.BOOTSTRAP_DRAWS, seed: int = SAMPLE_SEED
) -> dict[str, Any]:
    """Each arm's statistics and the first arm's minus the second's, with percentile intervals.

    Every tensor is indexed by problem, and one draw resamples the problems with replacement for both arms at
    once, so an arm's interval and the interval of the difference are clustered on the problem.
    """
    names = list(arms)
    problems = len(next(iter(arms[names[0]].values())))
    picks = torch.randint(problems, (draws, problems), generator=torch.Generator().manual_seed(seed))
    point = {name: arm_statistics(arms[name]) for name in names}
    drawn = {name: arm_statistics({key: value[picks] for key, value in arms[name].items()}) for name in names}
    report: dict[str, Any] = {"problems": problems, "draws": draws, "seed": seed}
    for name in names:
        report[name] = {key: _interval(point[name][key], drawn[name][key]) for key in point[name]}
    first, second = names
    report[f"{first}_minus_{second}"] = {
        key: _interval(point[first][key] - point[second][key], drawn[first][key] - drawn[second][key])
        for key in point[first]
    }
    return report


def build_report(
    requests: Sequence[Mapping[str, Any]], completions: Mapping[str, Mapping[str, Any]],
    selection: Mapping[str, Any], branches: Mapping[str, Mapping[str, Any]], tokenizer: Any,
    *, draws: int = baseline_report.BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """The baseline trajectories' grades and the paired table of both arms, strict and relaxed.

    A branch's text is the sampled tokens before the fork, the forced token and its continuation, decoded
    together; its total tokens count all three. Raises ``ValueError`` on a branch that is missing or failed.
    """
    gold = {request["id"]: request["answer"] for request in requests}
    baseline = {}
    for request in requests:
        record = completions[request["id"]]
        text = completion_text(tokenizer, record["token_ids"])
        baseline[request["id"]] = {
            **grade(text, gold[request["id"]], bool(record["truncated"])),
            "tokens": len(record["token_ids"]),
            "truncated": bool(record["truncated"]),
            "text_is_the_servers": text == record["text"],
        }
    per_pair = []
    for pair in selection["pairs"]:
        problem = pair["problem"]
        entry: dict[str, Any] = {"problem": problem, "baseline": baseline[problem]}
        for arm in ARMS:
            fork = pair[arm]
            entry[arm] = {"t": fork["t"], "s": fork["s"]}
            for branch, forced in zip(BRANCHES, (fork["sampled_token"], fork["master_token"])):
                record = branches.get(f"{problem}::{arm}::{branch}")
                if record is None or "error" in record or record.get("token_ids") is None:
                    raise ValueError(f"{problem}::{arm}::{branch} has no usable continuation")
                ids = [*completions[problem]["token_ids"][: fork["t"]], forced, *record["token_ids"]]
                truncated = bool(record["truncated"])
                entry[arm][branch] = {
                    **grade(completion_text(tokenizer, ids), gold[problem], truncated),
                    "tokens": len(ids),
                    "truncated": truncated,
                }
        per_pair.append(entry)

    def table(reading: str) -> dict[str, Any]:
        arms = {
            arm: {
                f"{field}_{branch}": torch.tensor(
                    [float(entry[arm][branch][key]) for entry in per_pair], dtype=torch.float64
                )
                for branch in BRANCHES
                for field, key in (("correct", reading), ("tokens", "tokens"), ("truncated", "truncated"))
            }
            for arm in ARMS
        }
        return clustered_bootstrap(arms, draws=draws)

    graded = list(baseline.values())
    paired = [entry["baseline"] for entry in per_pair]
    return {
        "grader": require_locked_math_grader(),
        "problems": len(requests),
        "baseline": {
            "accuracy": sum(item["strict"] for item in graded) / len(graded),
            "relaxed_accuracy_informational": sum(item["relaxed"] for item in graded) / len(graded),
            "truncated": sum(item["truncated"] for item in graded),
            "mean_tokens": sum(item["tokens"] for item in graded) / len(graded),
            "accuracy_of_the_paired_problems": (
                sum(item["strict"] for item in paired) / len(paired) if paired else None
            ),
            "decoded_text_differs_from_the_servers": sum(not item["text_is_the_servers"] for item in graded),
        },
        "pairs": len(per_pair),
        "excluded": dict(Counter(selection["excluded"].values())),
        "orig_w3_grade_equals_the_baselines": {
            arm: sum(entry[arm]["orig_w3"]["strict"] == entry["baseline"]["strict"] for entry in per_pair)
            for arm in ARMS
        },
        "strict": table("strict") if per_pair else None,
        "relaxed_informational": table("relaxed") if per_pair else None,
        "per_pair": per_pair,
    }


def markdown(report: Mapping[str, Any]) -> str:
    """The paired table of the frozen scorer's reading as a Markdown table."""

    def cell(block: Mapping[str, Any], key: str, percent: bool) -> str:
        value, (low, high) = block[key]["value"], block[key]["ci95"]
        if value is None or low is None:
            return "n/a"
        if percent:
            return f"{value:+.1%} [{low:+.1%}, {high:+.1%}]" if "change" in key else (
                f"{value:.1%} [{low:.1%}, {high:.1%}]"
            )
        return f"{value:+,.0f} [{low:+,.0f}, {high:+,.0f}]" if "change" in key else f"{value:,.0f}"

    strict = report["strict"]
    columns = ("high_s", "lower_s", "high_s_minus_lower_s")
    lines = [f"| {report['pairs']} problems, one pair per arm | high-s | matched lower-s | high-s minus lower-s |",
             "|---|---:|---:|---:|"]  # fmt: skip
    for key, percent in (
        ("accuracy_orig_w3", True), ("accuracy_master_alt", True), ("net_accuracy_change", True),
        ("rescue_share", True), ("harm_share", True), ("rescue_rate_of_wrong", True), ("harm_rate_of_right", True),
        ("mean_total_tokens_orig_w3", False), ("mean_total_tokens_master_alt", False),
        ("total_tokens_change", False), ("truncation_rate_orig_w3", True), ("truncation_rate_master_alt", True),
    ):  # fmt: skip
        cells = " | ".join(cell(strict[column], key, percent) for column in columns)
        lines.append(f"| {key.replace('_', ' ')} | {cells} |")
    return "\n".join(lines) + "\n"


def _by_id(path: Path) -> dict[str, dict[str, Any]]:
    return {record["id"]: record for record in scorer.read_rows(path)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    asked = commands.add_parser("requests", help="sample the problems")
    asked.add_argument("--pool", type=Path, default=POOL)
    asked.add_argument("--out", type=Path, required=True)
    chosen = commands.add_parser("select", help="pick the forks and write the branch requests; reads no grade")
    chosen.add_argument("--requests", type=Path, required=True)
    chosen.add_argument("--completions", type=Path, required=True)
    chosen.add_argument("--positions", type=Path, required=True)
    chosen.add_argument("--out-dir", type=Path, required=True)
    written = commands.add_parser("report", help="grade the branches and write the paired table")
    written.add_argument("--requests", type=Path, required=True)
    written.add_argument("--completions", type=Path, required=True)
    written.add_argument("--forks", type=Path, required=True)
    written.add_argument("--branches", type=Path, required=True)
    written.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    tokenizer = LocalGemma4Tokenizer.from_pretrained(local_files_only=True)

    if args.command == "requests":
        generation.refuse_sealed(args.pool)
        require_locked_math_grader()
        requests = sample_requests(scorer.read_rows(args.pool), tokenizer)
        generation.write_jsonl(args.out, requests)
        print(f"wrote {len(requests)} requests to {args.out}")
        return 0

    requests = scorer.read_rows(args.requests)
    completions = _by_id(args.completions)
    if args.command == "select":
        rows = scorer.completion_rows(requests, list(completions.values()), set_name="counterfactual")
        fields = torch.load(args.positions, map_location="cpu", weights_only=True)
        boxed = [boxed_token_index(tokenizer, completions[row["id"]]["token_ids"]) for row in rows]
        forks, counts = eligible_forks(rows, fields, boxed)
        selection = select_pairs(forks, [request["id"] for request in requests])
        branches = branch_requests(requests, completions, selection["pairs"])
        args.out_dir.mkdir(parents=True, exist_ok=True)
        selection |= {
            "rules": {
                "skip_first_tokens": SKIP_FIRST_TOKENS, "skip_last_tokens": SKIP_LAST_TOKENS,
                "high_s_quantile": HIGH_S_QUANTILE, "lower_s_quantile": LOWER_S_QUANTILE,
                "match_features": list(MATCH_FEATURES), "stop_token_ids": list(STOP_TOKEN_IDS), "seed": SAMPLE_SEED,
            },
            "counts": counts,
            "completions_without_a_boxed_answer": sum(index is None for index in boxed),
            "truncated_completions": sum(bool(completions[row["id"]]["truncated"]) for row in rows),
            "excluded_by_reason": dict(Counter(selection["excluded"].values())),
            "match_quality": (
                match_quality(selection["pairs"], selection["feature_scale"]) if selection["pairs"] else None
            ),
            "branch_requests": len(branches),
        }  # fmt: skip
        (args.out_dir / "forks.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
        generation.write_jsonl(args.out_dir / "branch_requests.jsonl", branches)
        shown = {key: selection[key] for key in ("counts", "cutoffs", "eligible_by_bin", "excluded_by_reason")}
        print(json.dumps({**shown, "pairs": len(selection["pairs"]), "branch_requests": len(branches)}, indent=2))
        return 0

    selection = json.loads(args.forks.read_text(encoding="utf-8"))
    report = build_report(requests, completions, selection, _by_id(args.branches), tokenizer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["strict"]:
        args.out.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
        print(markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
