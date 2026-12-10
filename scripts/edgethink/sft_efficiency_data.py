"""Prompt 20a: the oracle frontier of B1 step 600's Round-1 rollouts and two matched-problem SFT mixes drawn from them
(one strict-correct rollout per problem at random against the shortest), with the mixes' provenance.

    python scripts/edgethink/sft_efficiency_data.py frontier --out logs/20a/oracle_frontier.json
    python scripts/edgethink/sft_efficiency_data.py mixes --out artifacts/sft_efficiency_20a
    python scripts/edgethink/sft_efficiency_data.py provenance --mixes artifacts/sft_efficiency_20a \
        --out logs/20a/dataset_provenance.json

A rollout is usable when ``grades.jsonl`` marks it strict-correct in valid format and it finished. ``groups.jsonl``
is read a line at a time and checked against its recorded SHA-256 first. Every oracle number picks rollouts with
the verifier: it bounds what selection could reach and is not a deployable pass@1.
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

import datasets

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import calibration_rows  # noqa: E402
import correct_math_mix  # noqa: E402
import finalize_training_mix as training_mix  # noqa: E402
import mix_design_audit as audit  # noqa: E402
import opd_traces  # noqa: E402
import token_balanced_mix as mixer  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    assistant_message_from_generated,
    generated_roundtrips,
    load_gemma4_tokenizer,
)

ARTIFACTS = REPO_ROOT / "artifacts"
ROLLOUTS = ARTIFACTS / "grpo_round1_b1_step600_notrunc"
INPUT_SHA256 = {
    "groups.jsonl": "6b8b6eaf33cfd377d4ca0f30fbf68c4548226a5b68016fa1e87ca0e17b861758",
    "grades.jsonl": "e1e7bb9b1ae18578b1571c0ac8cba33920ff86099b7fe51d63bb28b9e09f3da5",
}
SOURCE_MIX = opd_traces.SOURCE_MIX
PROMPT19_DIR = ARTIFACTS / "training_mix" / "opd_w3_g32"
PROMPT19_GENERAL_ROWS = 3193
SEED = 20261220
ROLLOUTS_PER_GROUP = 8
BUDGETS = (512, 1024, 2048, 4096)
SPREADS = (512, 1024)
MAX_LENGTHS = (8192, 9216)
BATCH, ACCUMULATION = 4, 2
STEP_BUDGETS = (500, 1000)
ARMS = {"random_correct_sft": "random_correct", "shortest_natural_sft": "shortest_natural"}
ROW_PREFIX = "sft20a"
MATH_SOURCE = "student:pilot_b1 step 600 (W4 attention/down + W3 gate/up), GRPO Round-1 rollouts, selection: {}"
ORACLE_LABEL = "verifier-selected oracle bound, not deployable pass@1"
SCREENING_LABEL = "unverified deterministic screening"
DIFFICULTY_RULE = "usable rollouts of 8: none 0, few 1-2, some 3-5, most 6-7, all 8"
_HESITATION = re.compile(
    r"\bWait\b|\b[Ll]et me (?:double[- ]check|verify|re-?check|re-?verify|reconsider)\b|\bAlternatively\b"
    r"|\b[Dd]ouble[- ]check(?:ing)?\b"
)
_BOXED = "\\boxed{"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_input(path: Path, expected: Optional[str]) -> str:
    """The file's SHA-256; raises ``ValueError`` when ``expected`` is given and differs."""
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError(f"{path}: SHA-256 {digest} differs from the recorded {expected}")
    return digest


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def is_usable(rollout: Mapping[str, Any]) -> bool:
    return bool(rollout["correct_strict"]) and bool(rollout["valid_format"]) and not rollout["truncated"]


def load_rollouts(grades: Path) -> dict[str, list[dict[str, Any]]]:
    """Each group's graded rollouts in index order; raises ``ValueError`` unless a group holds rollouts 0-7 once."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(grades):
        group, index = row["id"].rsplit("/g", 1)
        if group != row["group"]:
            raise ValueError(f"grade {row['id']} names group {row['group']}")
        groups[group].append({
            "group": group, "k": int(index), "teacher": row["teacher"], "num_tokens": int(row["num_tokens"]),
            "truncated": bool(row["truncated"]), "valid_format": bool(row["valid_format"]),
            "correct_strict": bool(row["correct_strict"]),
        })  # fmt: skip
    for group, rows in groups.items():
        rows.sort(key=lambda r: r["k"])
        if [r["k"] for r in rows] != list(range(ROLLOUTS_PER_GROUP)):
            raise ValueError(f"{group}: rollouts {[r['k'] for r in rows]}, expected 0-{ROLLOUTS_PER_GROUP - 1}")
        for r in rows:
            r["usable"] = is_usable(r)
    return dict(groups)


def random_correct(group: str, rollouts: Sequence[Mapping[str, Any]], seed: int = SEED) -> Optional[int]:
    usable = [r["k"] for r in rollouts if r["usable"]]
    return random.Random(f"{seed}:{group}").choice(usable) if usable else None


def shortest_natural(rollouts: Sequence[Mapping[str, Any]]) -> Optional[int]:
    usable = [r for r in rollouts if r["usable"]]
    return min(usable, key=lambda r: (r["num_tokens"], r["k"]))["k"] if usable else None


def longest_correct(rollouts: Sequence[Mapping[str, Any]]) -> Optional[int]:
    usable = [r for r in rollouts if r["usable"]]
    return min(usable, key=lambda r: (-r["num_tokens"], r["k"]))["k"] if usable else None


def difficulty(usable: int) -> str:
    if usable == 0:
        return "none"
    if usable <= 2:
        return "few"
    if usable <= 5:
        return "some"
    return "most" if usable < ROLLOUTS_PER_GROUP else "all"


def normalize_answer(text: str) -> str:
    text = text.strip().strip("$").strip()
    for old, new in (("\\left", ""), ("\\right", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\!", "")):
        text = text.replace(old, new)
    return "".join(text.split()).rstrip(".")


def boxed_spans(text: str) -> list[tuple[int, str]]:
    """``(offset, content)`` of every ``\\boxed{...}``, braces balanced; an unclosed one is skipped."""
    spans, start = [], text.find(_BOXED)
    while start != -1:
        depth, index = 1, start + len(_BOXED)
        while index < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            index += 1
        if depth == 0:
            spans.append((start, text[start + len(_BOXED) : index - 1]))
        start = text.find(_BOXED, start + 1)
    return spans


def gold_mentions(text: str, gold: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each place ``text`` names the gold answer, sorted: a ``\\boxed{}`` whose content
    normalizes to it, or the gold string standing alone (no letter, digit, dot-digit or backslash around it)."""
    target = normalize_answer(gold)
    if not target:
        return []
    found = [(start, start + len(_BOXED) + len(body) + 1) for start, body in boxed_spans(text)
             if normalize_answer(body) == target]  # fmt: skip
    bare = gold.strip().strip("$").strip()
    if bare:
        pattern = re.compile(r"(?<![\w\\.])" + re.escape(bare) + r"(?![\w])(?!\.\d)")
        found += [(match.start(), match.end()) for match in pattern.finditer(text)]
    return sorted(set(found))


def text_features(text: str, gold: str) -> dict[str, Any]:
    """What the screening reads from a rollout's text: its first gold mention and the hesitation markers."""
    mentions = gold_mentions(text, gold)
    first = mentions[0] if mentions else None
    markers = [match.start() for match in _HESITATION.finditer(text)]
    content = assistant_message_from_generated(text).get("content") or ""
    return {
        "chars": len(text),
        "gold_chars": len(normalize_answer(gold)),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "first_mention": first[0] if first else None,
        "first_mention_end": first[1] if first else None,
        "early_mention": bool(first) and first[0] < len(text) / 2,
        "markers": len(markers),
        "markers_after_mention": sum(offset >= first[1] for offset in markers) if first else 0,
        "empty_content": not content.strip(),
    }


def scan_texts(groups_path: Path, rollouts: Mapping[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Adds :func:`text_features` to every rollout in place, reading ``groups.jsonl`` a line at a time; returns
    each group's answer and prompt messages. Raises ``ValueError`` when the two files disagree on the groups."""
    meta: dict[str, dict[str, Any]] = {}
    for record in iter_jsonl(groups_path):
        group = record["id"]
        if group not in rollouts or len(record["completions"]) != ROLLOUTS_PER_GROUP:
            raise ValueError(f"{group}: not graded, or not {ROLLOUTS_PER_GROUP} completions")
        for rollout, completion in zip(rollouts[group], record["completions"]):
            if int(completion["num_tokens"]) != rollout["num_tokens"]:
                raise ValueError(f"{group}/g{rollout['k']}: groups and grades disagree on its length")
            rollout.update(text_features(str(completion["text"]), str(record["answer"])))
        meta[group] = {"answer": str(record["answer"]), "messages": record["messages"]}
    if set(meta) != set(rollouts):
        raise ValueError(f"{len(set(rollouts) - set(meta))} graded groups are not in {groups_path.name}")
    return meta


def read_texts(groups_path: Path, wanted: set[tuple[str, int]]) -> dict[tuple[str, int], str]:
    """The texts of the ``(group, k)`` rollouts asked for, and no others."""
    texts = {}
    for record in iter_jsonl(groups_path):
        for k, completion in enumerate(record["completions"]):
            if (record["id"], k) in wanted:
                texts[(record["id"], k)] = str(completion["text"])
    missing = wanted - set(texts)
    if missing:
        raise ValueError(f"{len(missing)} rollouts are not in {groups_path.name}, e.g. {sorted(missing)[:3]}")
    return texts


def length_stats(values: Sequence[int]) -> dict[str, Any]:
    if len(values) < 2:
        raise ValueError("length statistics need at least two values")
    cuts = statistics.quantiles(values, n=100, method="inclusive")
    return {
        "count": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
        "p10": cuts[9], "p25": cuts[24], "p75": cuts[74], "p90": cuts[89],
        "share_within": {f"<={budget}": sum(v <= budget for v in values) / len(values) for budget in BUDGETS},
    }  # fmt: skip


def _oracle(groups: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    count = len(groups)
    lengths = [[r["num_tokens"] for r in rows if r["usable"]] for rows in groups]
    within = {f"A@{budget}": sum(any(n <= budget for n in usable) for usable in lengths) / count for budget in BUDGETS}
    return {
        "problems": count,
        "sampled_pass_at_1": sum(r["usable"] for rows in groups for r in rows) / (count * ROLLOUTS_PER_GROUP),
        "oracle_pass_at_8": sum(bool(usable) for usable in lengths) / count,
        **{f"oracle_{key}": share for key, share in within.items()},
    }


def frontier(rollouts: Mapping[str, list[dict[str, Any]]], seed: int = SEED) -> dict[str, Any]:
    """The oracle frontier of rollouts already carrying :func:`text_features`."""
    every = [r for rows in rollouts.values() for r in rows]
    usable_groups = {group: [r for r in rows if r["usable"]] for group, rows in rollouts.items()}
    usable_groups = {group: rows for group, rows in usable_groups.items() if rows}
    picked = {name: [] for name in ("random_correct", "shortest_natural")}
    for group, rows in usable_groups.items():
        by_k = {r["k"]: r for r in rows}
        picked["random_correct"].append(by_k[random_correct(group, rollouts[group], seed)]["num_tokens"])
        picked["shortest_natural"].append(by_k[shortest_natural(rollouts[group])]["num_tokens"])
    spread = {group: max(r["num_tokens"] for r in rows) - min(r["num_tokens"] for r in rows)
              for group, rows in usable_groups.items()}  # fmt: skip
    strata: dict[str, dict[str, list]] = {"by_teacher": defaultdict(list), "by_difficulty": defaultdict(list)}
    for rows in rollouts.values():
        strata["by_teacher"][rows[0]["teacher"]].append(rows)
        strata["by_difficulty"][difficulty(sum(r["usable"] for r in rows))].append(rows)
    screened = [r for r in every if not r["usable"] or r["truncated"]]
    flagged = [r for r in screened if r["early_mention"]]
    return {
        "usable_rule": "correct_strict and valid_format and not truncated (grades.jsonl)",
        "groups": len(rollouts),
        "rollouts": len(every),
        "problems": {
            "with_a_usable_rollout": len(usable_groups),
            "with_two_distinct_usable_rollouts": sum(len({r["text_sha256"] for r in rows}) >= 2
                                                     for rows in usable_groups.values()),  # fmt: skip
            "usable_length_spread": {f">={gap}": sum(s >= gap for s in spread.values()) for gap in SPREADS},
        },
        "lengths_in_tokens": {
            "all_rollouts": length_stats([r["num_tokens"] for r in every]),
            "usable_rollouts": length_stats([r["num_tokens"] for r in every if r["usable"]]),
            "random_correct": length_stats(picked["random_correct"]),
            "shortest_natural": length_stats(picked["shortest_natural"]),
        },
        "selection_rules": {
            "random_correct": f"random.Random(f'{seed}:{{group}}').choice of the usable rollout indices",
            "shortest_natural": "fewest tokens among the usable rollouts, ties to the lower index",
        },
        "oracle": {
            "label": ORACLE_LABEL,
            "budget_rule": "a problem counts within budget B when some usable rollout has num_tokens <= B",
            "difficulty_rule": DIFFICULTY_RULE,
            "overall": _oracle(list(rollouts.values())),
            **{name: {key: _oracle(groups) for key, groups in sorted(cells.items())}
               for name, cells in strata.items()},
        },
        "screening": {
            "label": SCREENING_LABEL,
            "rule": "a failed or truncated rollout whose first gold mention (a \\boxed{} normalizing to the gold "
            "answer, or the gold string standing alone) starts in the first half of its characters",
            "failed_or_truncated_rollouts": len(screened),
            "with_an_early_gold_mention": len(flagged),
            "of_them_truncated": sum(r["truncated"] for r in flagged),
            "of_them_strict_correct_but_not_in_valid_format": sum(r["correct_strict"] and not r["valid_format"]
                                                                  for r in flagged),  # fmt: skip
            "of_them_gold_answer_of_two_characters_or_fewer": sum(r["gold_chars"] <= 2 for r in flagged),
            "of_them_with_a_hesitation_marker_after_the_mention": sum(r["markers_after_mention"] > 0 for r in flagged),
            "problems": len({r["group"] for r in flagged}),
        },
    }


def build_frontier(groups_path: Path, grades_path: Path, out: Path, *, check_sha: bool = True) -> dict[str, Any]:
    digests = {path.name: verify_input(path, INPUT_SHA256[path.name] if check_sha else None)
               for path in (groups_path, grades_path)}  # fmt: skip
    rollouts = load_rollouts(grades_path)
    scan_texts(groups_path, rollouts)
    report = {"inputs_sha256": digests, **frontier(rollouts)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _math_row(group: str, k: int, messages: Sequence[Mapping[str, Any]], text: str, selection: str) -> dict:
    conversation = [*(dict(message) for message in messages), assistant_message_from_generated(text)]
    return {"id": f"{ROW_PREFIX}/{group}/g{k}", "category": "math", "source": MATH_SOURCE.format(selection),
            "messages": json.dumps(conversation, ensure_ascii=False), "tools": None}  # fmt: skip


def row_rollout(row_id: str) -> tuple[str, int]:
    """``sft20a/train_math/19986/g3`` gives ``("train_math/19986", 3)``."""
    group, k = row_id.split("/", 1)[1].rsplit("/g", 1)
    return group, int(k)


def row_problem(row_id: str) -> str:
    return row_rollout(row_id)[0]


def math_cohort(
    groups_path: Path, rollouts: Mapping[str, list[dict[str, Any]]], tokenizer: Any, template: str, seed: int = SEED
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Each arm's math rows over the same problems: those with a usable rollout whose every picked rollout has an
    answer and renders back to its own text under ``template``. A problem failing either is dropped from both."""
    picks = {}
    for group, rows in rollouts.items():
        if any(r["usable"] for r in rows):
            picks[group] = {arm: (random_correct(group, rows, seed) if rule == "random_correct"
                                  else shortest_natural(rows)) for arm, rule in ARMS.items()}  # fmt: skip
    arms: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    dropped: Counter = Counter()
    for record in iter_jsonl(groups_path):
        group = record["id"]
        if group not in picks:
            continue
        built, reason = {}, None
        for k in sorted(set(picks[group].values())):
            text = str(record["completions"][k]["text"])
            message = assistant_message_from_generated(text)
            if not str(message.get("content") or "").strip():
                reason = "empty answer"
            elif not generated_roundtrips(tokenizer, record["messages"], text, thinking=True, train_template=template):
                reason = "does not render back to its text"
            if reason:
                break
            built[k] = text
        if reason:
            dropped[reason] += 1
            continue
        for arm, k in picks[group].items():
            arms[arm].append(_math_row(group, k, record["messages"], built[k], ARMS[arm]))
    problems = [{row_problem(row["id"]) for row in rows} for rows in arms.values()]
    if any(p != problems[0] for p in problems):
        raise ValueError("the arms hold different math problems")
    same = sum(picks[g]["random_correct_sft"] == picks[g]["shortest_natural_sft"] for g in problems[0])
    return arms, {
        "problems_with_a_usable_rollout": len(picks),
        "dropped_from_both_arms": dict(dropped),
        "problems": len(problems[0]),
        "problems_where_both_arms_pick_the_same_rollout": same,
    }


def prompt19_general_share(manifest: Path = PROMPT19_DIR / "mixes_manifest.json") -> float:
    return float(json.loads(manifest.read_text(encoding="utf-8"))["general_share_of_source"])


def general_rows(
    source: Path, share: float, prompt19: Optional[Path]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prompt 19's general block, redrawn: ``general_block`` at ``share`` and Prompt 19's seed. Raises
    ``ValueError`` when ``prompt19`` (its stored dataset) is given and the redraw is not its 3,193 general rows."""
    stats = {row["id"]: int(row["supervised_tokens"]) for row in iter_jsonl(source / "row_stats.jsonl")}
    rows = [row for row in iter_jsonl(source / "mix.jsonl") if row["category"] != "math"]
    general = opd_traces.general_block(rows, stats, share, opd_traces.SEED)
    check: dict[str, Any] = {"seed": opd_traces.SEED, "general_share_of_source": share, "rows": len(general)}
    if prompt19 is not None:
        stored = datasets.load_from_disk(str(prompt19))["train"]
        theirs = {row_id for row_id, category in zip(stored["id"], stored["category"]) if category != "math"}
        ours = {row["id"] for row in general}
        if ours != theirs or len(general) != PROMPT19_GENERAL_ROWS:
            raise ValueError(f"the redrawn block ({len(ours)} rows) is not Prompt 19's ({len(theirs)} rows)")
        check["identical_to_prompt19_ids"] = True
    return general, check


def overlap_checks(math_rows: Sequence[Mapping[str, Any]], test: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Raises ``ValueError`` when a math row's problem or prompt is held out or opens an evaluation prompt."""
    held = audit.held_out_keys(test)
    problems = {row_problem(row["id"]) for row in math_rows}
    prompts = {audit.prompt_key(training_mix.from_halo_row(row)) for row in math_rows}
    evaluation = [row["prompt"] for row in iter_jsonl(calibration_rows.RETENTION_REQUESTS)]
    overlaps = calibration_rows.count_evaluation_overlaps(math_rows, evaluation)
    found = {"held_out_problems": len(problems & held["problems"]), "held_out_prompts": len(prompts & held["prompts"]),
             "found_in_an_evaluation_prompt": overlaps["found_in_an_evaluation_prompt"]}  # fmt: skip
    if any(found.values()):
        raise ValueError(f"math rows overlap held-out or evaluation data: {found}")
    return {**found, "evaluation_prompts_checked": len(evaluation),
            "too_short_to_check": overlaps["too_short_to_check"]}


def build_mixes(
    out: Path, *, groups_path: Path, grades_path: Path, source: Path = SOURCE_MIX,
    prompt19: Optional[Path] = PROMPT19_DIR / "opd_w3_g32_mix" / "dataset", general_share: Optional[float] = None,
    tokenizer: Any = None, template: Optional[str] = None, check_sha: bool = True, seed: int = SEED,
) -> dict[str, Any]:  # fmt: skip
    """Both arms as ``save_to_disk`` datasets under ``out``, the source's held-out rows as test, and a manifest.
    ``general_share`` defaults to the share Prompt 19's manifest records."""
    digests = {path.name: verify_input(path, INPUT_SHA256[path.name] if check_sha else None)
               for path in (groups_path, grades_path)}  # fmt: skip
    tokenizer = tokenizer or load_gemma4_tokenizer()
    template = template or training_mix.train_template_text()
    rollouts = load_rollouts(grades_path)
    arms, cohort = math_cohort(groups_path, rollouts, tokenizer, template, seed)
    share = prompt19_general_share() if general_share is None else general_share
    general, general_check = general_rows(source, share, prompt19)
    test = list(iter_jsonl(source / "heldout.jsonl"))
    overlaps = overlap_checks([row for rows in arms.values() for row in rows], test)
    report: dict[str, Any] = {
        "inputs_sha256": digests, "seed": seed, "source_mix": source.name, "cohort": cohort,
        "general": general_check, "test_rows": len(test), "overlaps": overlaps, "arms": {},
    }  # fmt: skip
    for arm, math in arms.items():
        train = [*general, *math]
        random.Random(f"{seed}:{arm}").shuffle(train)
        report["arms"][arm] = {
            "selection": ARMS[arm], "math_rows": len(math), "general_rows": len(general), "train_rows": len(train),
            "math_completion_tokens": sum(
                rollouts[group][k]["num_tokens"] for group, k in (row_rollout(row["id"]) for row in math)
            ),
            "dataset": correct_math_mix.save_dataset(train, test, out / arm / "dataset"),
        }  # fmt: skip
    (out / "mixes_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _model_turns(ids: Sequence[int], tokens: mixer.Gemma4MaskTokens) -> int:
    role = list(tokens.model_role_ids)
    return sum(token == tokens.turn_start and list(ids[i + 1 : i + 1 + len(role)]) == role
               for i, token in enumerate(ids))  # fmt: skip


def row_provenance(stored: Mapping[str, Any], tokenizer: Any, template: str, tokens: mixer.Gemma4MaskTokens) -> dict:
    """A stored row rendered as Halo renders it: lengths, thinking mode and the structural problems found."""
    ids = training_mix.render_as_halo(tokenizer, stored, template)
    labels = mixer.build_gemma4_multiturn_assistant_mask(ids, tokens)
    supervised = [token for token in labels if token != mixer.IGNORE_INDEX]
    messages = json.loads(stored["messages"])
    assistants = [m for m in messages if m.get("role") == "assistant"]
    problems = []
    if not ids or ids[0] != tokenizer.convert_tokens_to_ids("<bos>"):
        problems.append("does not open with <bos>")
    if _model_turns(ids, tokens) != len(assistants):
        problems.append("model turns differ from assistant messages")
    ends_on_call = bool(assistants) and bool(assistants[-1].get("tool_calls"))
    if not supervised or supervised[-1] not in (tokens.turn_end, *([tokens.tool_response_start] * ends_on_call)):
        problems.append("supervision does not end on <turn|> (or on <|tool_response> after a closing tool call)")
    empty = sum(not (str(m.get("content") or "").strip() or m.get("reasoning_content") or m.get("tool_calls"))
                for m in assistants)  # fmt: skip
    return {
        "id": stored["id"], "category": stored["category"], "thinking": opd_traces._thinking(stored),
        "rendered": len(ids), "supervised": len(supervised), "problems": problems, "empty_turns": empty,
        "thoughts": sum(bool(m.get("reasoning_content")) for m in assistants),
    }  # fmt: skip


def _share(part: float, whole: float) -> float:
    return part / whole if whole else 0.0


def arm_provenance(rows: Sequence[Mapping[str, Any]], stats: Mapping[str, int]) -> dict[str, Any]:
    """Totals of an arm's :func:`row_provenance` records; ``stats`` are the source's hub-template counts."""
    math = [r for r in rows if r["category"] == "math"]
    total = sum(r["supervised"] for r in rows)
    over = {}
    for limit in MAX_LENGTHS:
        long = [r for r in rows if r["rendered"] > limit]
        over[str(limit)] = {"rows": len(long), "math_rows": sum(r["category"] == "math" for r in long),
                            "supervised_tokens": sum(r["supervised"] for r in long)}  # fmt: skip
    exposure = {}
    for steps in STEP_BUDGETS:
        draws = steps * BATCH * ACCUMULATION
        exposure[f"{steps}_steps"] = {
            "row_draws": draws, "epochs": draws / len(rows),
            "epochs_if_rows_over_8192_are_dropped": draws / (len(rows) - over["8192"]["rows"]),
            "expected_supervised_tokens": draws * total / len(rows),
        }  # fmt: skip
    general = [r for r in rows if r["category"] != "math"]
    return {
        "rows": len(rows), "math_rows": len(math), "general_rows": len(general),
        "unique_math_problems": len({row_problem(r["id"]) for r in math}),
        "rendered_tokens": sum(r["rendered"] for r in rows),
        "supervised_tokens": total,
        "math_supervised_tokens": sum(r["supervised"] for r in math),
        "math_token_share": _share(sum(r["supervised"] for r in math), total),
        "general_token_share": _share(sum(r["supervised"] for r in general), total),
        "thinking": {mode: {"rows": sum(r["thinking"] == mode for r in rows),
                            "token_share": _share(sum(r["supervised"] for r in rows if r["thinking"] == mode), total)}
                     for mode in ("on", "off")},  # fmt: skip
        "general_by_category": dict(Counter(r["category"] for r in general)),
        "math_supervised_tokens_quantiles": length_stats([r["supervised"] for r in math]) if len(math) > 1 else None,
        "structural_mismatches": sum(bool(r["problems"]) for r in rows),
        "structural_problems": dict(Counter(p for r in rows for p in r["problems"])),
        "empty_turns": sum(r["empty_turns"] for r in rows),
        "rows_over_max_length": over,
        "general_rows_whose_supervised_count_differs_from_row_stats": sum(
            r["supervised"] != stats[r["id"]] for r in general
        ),
        # row_stats counts under the hub template, which adds one newline token inside each thought
        "general_rows_off_row_stats_by_other_than_one_token_per_thought": sum(
            r["supervised"] != stats[r["id"]] - r["thoughts"] for r in general
        ),
        "exposure_at_8_rows_per_step": exposure,
    }  # fmt: skip


LOSS_NORMALIZATION = (
    "halo/trainers/sft.py compute_loss (outside context parallelism) hands transformers' Trainer.compute_loss the "
    "num_items_in_batch that Trainer.get_batch_samples counts over every micro-batch of one optimizer step (and "
    "across ranks when average_tokens_across_devices): the SFT loss is a per-token mean over the optimizer step's "
    "supervised tokens (8 rows at 4 x 2), so a long row weighs in proportion to its tokens. Under context "
    "parallelism it is each micro-batch's own token mean. Read in halo/ only; the run's own trainer settings "
    "(e.g. a train_qad.py distillation recipe) were not checked here."
)


def build_provenance(
    mixes: Path, out: Path, *, source: Path = SOURCE_MIX, tokenizer: Any = None, template: Optional[str] = None
) -> dict[str, Any]:
    tokenizer = tokenizer or load_gemma4_tokenizer()
    template = template or training_mix.train_template_text()
    tokens = mixer.Gemma4MaskTokens.from_tokenizer(tokenizer)
    stats = {row["id"]: int(row["supervised_tokens"]) for row in iter_jsonl(source / "row_stats.jsonl")}
    cache: dict[str, dict[str, Any]] = {}
    manifest = json.loads((mixes / "mixes_manifest.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "what": "every train row of each arm rendered under the pinned training template with the Gemma 4 tokenizer "
        "and masked as training masks it, on the workstation; Halo's own preprocessing in the Halo image is a "
        "separate check, run elsewhere on these rows",
        "assumed_batch": {"per_device_train_batch_size": BATCH, "gradient_accumulation_steps": ACCUMULATION,
                          "rows_per_optimizer_step": BATCH * ACCUMULATION},  # fmt: skip
        "loss_normalization": LOSS_NORMALIZATION,
        "math_rows_render_back_to_their_rollouts": "checked when the mixes were built (generated_roundtrips, "
        "re-tokenizing the text: no sampled ids are stored)",
        "arms": {},
    }  # fmt: skip
    ids_by_arm = {}
    for arm in manifest["arms"]:
        directory = mixes / arm / "dataset"
        loaded = datasets.load_from_disk(str(directory))
        rows = []
        for stored in loaded["train"]:
            if stored["id"] not in cache:
                cache[stored["id"]] = row_provenance(stored, tokenizer, template, tokens)
            rows.append(cache[stored["id"]])
            if stored["category"] == "math":
                cache.pop(stored["id"])  # math rows differ between arms; only the shared rows are kept
        ids_by_arm[arm] = {"general": {r["id"] for r in rows if r["category"] != "math"},
                           "problems": {row_problem(r["id"]) for r in rows if r["category"] == "math"},
                           "test": list(loaded["test"]["id"])}  # fmt: skip
        arrows = sorted(directory.rglob("*.arrow"))
        report["arms"][arm] = {
            **arm_provenance(rows, stats),
            "test_rows": len(loaded["test"]),
            "dataset_bytes": sum(path.stat().st_size for path in directory.rglob("*") if path.is_file()),
            "arrow_files": {path.relative_to(directory).as_posix(): {"bytes": path.stat().st_size,
                                                                     "sha256": sha256_file(path)}
                            for path in arrows},  # fmt: skip
        }
        del loaded
    first, *others = ids_by_arm.values()
    report["matched"] = {key: all(other[key] == first[key] for other in others) for key in first}
    if not all(report["matched"].values()):
        raise ValueError(f"the arms are not matched: {report['matched']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("frontier", "mixes"):
        command = sub.add_parser(name)
        command.add_argument("--groups", type=Path, default=ROLLOUTS / "groups.jsonl")
        command.add_argument("--grades", type=Path, default=ROLLOUTS / "grades.jsonl")
        command.add_argument("--out", type=Path, required=True)
    provenance = sub.add_parser("provenance")
    provenance.add_argument("--mixes", type=Path, required=True)
    provenance.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "frontier":
        result = build_frontier(args.groups, args.grades, args.out)
    elif args.command == "mixes":
        result = build_mixes(args.out, groups_path=args.groups, grades_path=args.grades)
    else:
        result = build_provenance(args.mixes, args.out)
    print(json.dumps(result, indent=2, default=str)[:8000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
