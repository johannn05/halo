"""Wave G Pilot 2 data: a ~140-item candidate pool of hard math (OpenR1-Math-220k) and quantitative STEM
(Nemotron-Science-v1) from the registered pilot buckets, a versioned validation_160_v2 from the same sources'
validation buckets, and an audit of the Phase 1 validation_160.

    python scripts/edgethink/wave_g2_pool.py fetch          # pinned column subsets and byte-range samples
    python scripts/edgethink/wave_g2_pool.py availability   # eligible rows per partition and cell, no decontamination
    python scripts/edgethink/wave_g2_pool.py build [--sealed-decisions FILE]
    python scripts/edgethink/wave_g2_pool.py audit-validation

Reuses ``wave_g_pool`` for the partition rule, gold checks, fail-closed decontamination (exact, normalized,
13-gram, shingle near duplicate, numbers-and-operators skeleton), reference loading and request rendering, and
``wave_f_pool`` for I/O and the multiple-choice form. Sealed copies are never read; ``wave_g_sealed_check.py`` runs
on ``artifacts/wave_g2/sealed_candidates.jsonl`` and its decisions are applied with ``--sealed-decisions``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_f_pool as wave_f  # noqa: E402
import wave_g_pool as wave_g  # noqa: E402
from data.dedup import DEDUP_NGRAM_SIZE, normalize_prompt_text  # noqa: E402

verify = wave_g.verify
CONFIG = REPO_ROOT / "configs" / "edgethink" / "wave_g2_pool.json"
OUT_DIR = REPO_ROOT / "artifacts" / "wave_g2"
SOURCES_DIR = OUT_DIR / "sources"
LOG_DIR = REPO_ROOT / "logs" / "wave_g2"
REPORT_FILE = LOG_DIR / "decontam_report.json"
AUDIT_FILE = LOG_DIR / "validation_160_audit.json"
V1_VALIDATION = REPO_ROOT / "artifacts" / "wave_g" / "validation_160.jsonl"
PARTITION_FILES = {
    "pilot2": ("pilot2_candidates.jsonl", "pilot2_requests.jsonl"),
    "validation_160_v2": ("validation_160_v2.jsonl", "validation_160_v2_requests.jsonl"),
}
ANSWER_TYPES = ("numeric", "integer", "symbolic", "mcq", "math")
SOURCE_NAMES = ("openr1_math", "nemotron_science_mcq", "nemotron_science_rqa")
SHA_HEX = re.compile(r"^[0-9a-f]{40}$")
OPTION_LINE = re.compile(r"^\s*\(?([A-J])[\)\.:]\s+(\S.*)$")
INSTRUCTION = re.compile(
    r"multiple[- ]?choice|mutliple|\bletters?\b|\\boxed|final answer|output format|\boptions?\b|Answer:|step by step|"
    r"quetion|select the best|necessary steps|help needed|return it|reason(?:ing)? step|pick the single|"
    r"choose exactly|respond with|last line|conclude by",
    re.I,
)
KEY_PATTERNS = (
    re.compile(r"Answer:\s*\**\s*\\boxed\{\s*(?:\\text\{)?\s*([A-J])\s*\}?\s*\}"),
    re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-J])\)?\s*\}?\s*\}"),
    re.compile(r"Answer:\s*\**\s*\(?([A-J])\)?(?![A-Za-z])"),
    re.compile(r"Best Answer is\s*\**\s*\(?([A-J])\)?(?![A-Za-z])"),
    re.compile(r"\(\(([A-J])\)\)"),
    re.compile(r"final answer is\s*\**\s*\(?([A-J])\)?(?![A-Za-z])", re.I),
)
MISSING_CONTEXT = re.compile(
    r"\b(?:described|aforementioned|mentioned (?:above|earlier)|the (?:study|paper|article|passage|text|report|"
    r"experiment|work|authors?) (?:above|described|discussed|reported)|in this study|this work|as reported|"
    r"(?:network|table|figure|scheme|diagram|data|graph|plot|spectrum|chart|model) (?:below|above)|"
    r"(?:data|values|descriptors|parameters|results|probabilities)(?: for [^.?]{0,60})? (?:are|is|were) given|"
    r"the given (?:conditional )?(?:probabilities|data|table))\b",
    re.I,
)
ESCAPED_NEWLINE = re.compile(r"\\n(?![a-zA-Z])|\\n\\n")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
NUMBERED_PARTS = re.compile(r"(?:^|[\s\n])\(?(?:1|I|i|a)\)\s[\s\S]*(?:^|[\s\n])\(?(?:2|II|ii|b)\)\s", re.M)
UNIT_WORDS_OK = {
    "moles", "mole", "atoms", "atom", "molecules", "molecule", "meters", "metres", "seconds", "degrees", "liters",
    "litres", "grams", "electrons", "photons", "cycles", "years", "hours", "minutes", "kelvin", "joules", "watts",
    "volts", "amperes", "newtons", "pascals", "ohms", "hertz", "water", "ions", "units", "turns", "times",
}  # fmt: skip
UNIT_WORDS_REFUSED = re.compile(r"\b(?:approx\w*|about|roughly|estimated?|ee|strong|weak|valence|per cent of|or|and)\b", re.I)


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_text(text: str) -> str:
    return wave_g.sha256_text(text)


def _local(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def _rel(path: Path, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def source_dir(spec: Mapping[str, Any], root: Path = REPO_ROOT) -> Path:
    return root / SOURCES_DIR.relative_to(REPO_ROOT) / _local(spec["repo_id"])


# ---------------------------------------------------------------------------
# Answers and parsing
# ---------------------------------------------------------------------------


def boxed_contents(text: str) -> list[str]:
    """Every ``\\boxed{...}`` argument of a text, braces balanced, in order."""
    found, start = [], 0
    while True:
        at = text.find("\\boxed{", start)
        if at < 0:
            return found
        index, depth = at + len("\\boxed{"), 1
        while index < len(text) and depth:
            depth += (text[index] == "{") - (text[index] == "}")
            index += 1
        if depth:
            return found
        found.append(text[at + len("\\boxed{") : index - 1].strip())
        start = index


def mcq_key(answer_text: str) -> Optional[str]:
    """The single answer letter a model response commits to, or ``None`` when it names none or several."""
    letters = {match.group(1) for pattern in KEY_PATTERNS for match in pattern.finditer(answer_text)}
    return letters.pop() if len(letters) == 1 else None


def parse_nemotron_mcq(user: str) -> Optional[dict[str, Any]]:
    """``{"question", "options", "raw_text"}`` of a Nemotron-Science MCQ prompt: the trailing consecutive lettered
    option run starting at ``A``, the stem before it with leading instruction paragraphs removed, and nothing after
    the options but an instruction. ``raw_text`` is the stem and the option lines as the source holds them."""
    lines = str(user).split("\n")
    marks = [(position, OPTION_LINE.match(line)) for position, line in enumerate(lines)]
    marks = [(position, match) for position, match in marks if match]
    starts = [k for k, (_, match) in enumerate(marks) if match.group(1) == "A"]
    if not starts:
        return None
    run = marks[starts[-1] :]
    letters = [match.group(1) for _, match in run]
    if len(run) < 2 or letters != [chr(ord("A") + k) for k in range(len(letters))]:
        return None
    first, last = run[0][0], run[-1][0]
    if any(lines[i].strip() and not OPTION_LINE.match(lines[i]) for i in range(first, last + 1)):
        return None
    tail = "\n".join(lines[last + 1 :]).strip()
    if tail and not INSTRUCTION.search(tail):
        return None
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(lines[:first])) if p.strip()]
    while len(paragraphs) > 1 and len(paragraphs[0]) < 400 and INSTRUCTION.search(paragraphs[0]):
        paragraphs = paragraphs[1:]
    stem = "\n\n".join(paragraphs).strip()
    if not stem or (INSTRUCTION.search(stem) and len(stem) < 200 and "?" not in stem):
        return None
    option_lines = [lines[position].strip() for position, _ in run]
    return {"question": stem, "options": [match.group(2).strip() for _, match in run],
            "raw_text": stem + "\n" + "\n".join(option_lines)}  # fmt: skip


def _plain(text: str) -> str:
    return str(text).replace("\u202f", " ").replace("\u2009", " ").replace("\u00a0", " ").strip()


def quantity_gold(answer: str, config: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The ``numeric`` gold of one quantity (``wave_g_pool.stem_gold``'s rule) whose unit is a unit, not a remark:
    no parentheses, no hedge word, every word short or a known unit word; ``None`` otherwise."""
    answer = verify.strip_assignment(verify._clean(_plain(answer)))
    answer = re.sub(r"^\s*(?:\\?[A-Za-z]+(?:_\{?[A-Za-z0-9]+\}?)?\s*)?(?:\\approx|≈|\\simeq|~|\\sim)\s*", "", answer)
    gold = wave_g.stem_gold(answer, "Float", config)
    if gold is None or gold.get("answer_type") != "numeric":
        return None
    unit = gold.get("gold_unit", "")
    if "(" in unit or ")" in unit or UNIT_WORDS_REFUSED.search(unit):
        return None
    words = re.findall(r"[A-Za-z]{6,}", unit)
    if any(word.lower() not in UNIT_WORDS_OK for word in words):
        return None
    return gold


def number_in_text(gold: str, text: str) -> bool:
    """Whether the leading number of a gold, as written, appears as a standalone number in a text."""
    found = re.match(r"\s*[-+]?(\d[\d,]*(?:\.\d+)?)", verify._clean(_plain(gold)))
    if not found:
        return False
    literal = found.group(1)
    return bool(re.search(rf"(?<![\d.]){re.escape(literal)}(?![\d])", _plain(text)))


def infer_domain(stem: str, rule: Mapping[str, Any]) -> tuple[Optional[str], str]:
    """``(domain, tag)`` by the registered lexicon count; ``(None, reason)`` on no hit, a tie or biology."""
    counts = {name: len(re.findall(pattern, stem, re.I)) for name, pattern in rule["lexicons"].items()}
    best = max(counts.values())
    if best == 0:
        return None, "domain_unclassified"
    winners = [name for name, count in counts.items() if count == best]
    if len(winners) > 1:
        return None, "domain_tie"
    if winners[0] in rule.get("out_of_scope", ("biology",)):
        return None, f"domain_out_of_scope:{winners[0]}"
    hits = ",".join(f"{name}={count}" for name, count in sorted(counts.items()) if count)
    return winners[0], f"lexicon:{hits}"


# ---------------------------------------------------------------------------
# Candidates per source
# ---------------------------------------------------------------------------


def openr1_candidate(row: Mapping[str, Any], spec: Mapping[str, Any], config: Mapping[str, Any]) -> tuple[Optional[dict], str]:
    """One OpenR1-Math default row as a math candidate, or ``(None, reason)``."""
    source = str(row["source"])
    if source not in spec["allowed_sources"]:
        return None, f"source:{source}"
    if row["question_type"] not in spec["question_types"]:
        return None, f"question_type:{row['question_type']}"
    problem, answer, solution = str(row["problem"]).strip(), str(row["answer"]).strip(), str(row["solution"] or "").strip()
    bounds = config["question_chars"]
    if not int(bounds["min"]) <= len(problem) <= int(bounds["max"]):
        return None, "question_length"
    if CJK.search(problem):
        return None, "non_english_text"
    if wave_f.FIGURE_WORDS.search(problem) or wave_f.ASY.search(problem) or wave_g.UNRENDERED_MARKUP.search(problem):
        return None, "references_figure_or_link"
    if wave_g.CHOICE_REMNANT.search(problem):
        return None, "multiple_choice_remnant"
    if NUMBERED_PARTS.search(problem):
        return None, "multi_part"
    if not wave_g.math_gold_checkable(answer, int(config["math_answer_max_chars"])):
        return None, "gold_not_checkable"
    if len(solution) < int(config["solution_min_chars"]):
        return None, "no_reference_solution"
    verified = [bool(x) for x in (row["correctness_math_verify"] if row["correctness_math_verify"] is not None else [])]
    complete = [bool(x) for x in (row["is_reasoning_complete"] if row["is_reasoning_complete"] is not None else [])]
    finish = [str(x) for x in (row["finish_reasons"] if row["finish_reasons"] is not None else [])]
    good = [i for i in range(len(verified)) if verified[i] and i < len(complete) and complete[i] and i < len(finish) and finish[i] == "stop"]
    if not good:
        return None, "no_complete_math_verify_generation"
    r1 = "all" if all(verified) else "split"
    cell = next((name for name, rule in spec["cells"].items()
                 if source in rule["sources"] and rule["r1"] in ("any", r1)), None)  # fmt: skip
    if cell is None:
        return None, "no_cell"
    row_id = str(row["uuid"])
    upstream = {
        "source": source, "problem_type": row["problem_type"], "question_type": row["question_type"], "uuid": row_id,
        "shard": int(row["shard"]), "row_in_shard": int(row["row_in_shard"]), "r1_generations": len(verified),
        "r1_math_verify": verified, "r1_llama_judge": [bool(x) for x in (row["correctness_llama"] if row["correctness_llama"] is not None else [])],
        "r1_finish_reasons": finish, "r1_reasoning_complete": complete, "r1_pass_fraction": sum(verified) / len(verified),
    }  # fmt: skip
    reference = {
        "text": solution, "origin": "upstream NuminaMath-1.5 solution as carried in OpenR1-Math-220k's 'solution' field "
        "(scraped or translated source solution; not generated by OpenR1)", "model_generated": False,
        "verified_model_traces": {"model": "DeepSeek-R1", "field": "generations", "indices": good,
                                  "verified_by": "Math-Verify against 'answer', finish_reason stop, reasoning complete",
                                  "text_copied": False},
    }  # fmt: skip
    return {
        "row_id": row_id, "problem": problem, "raw_text": problem, "gold": answer, "answer_type": "math", "stratum": "math",
        "domain": "math", "domain_rule": "dataset_stratum", "domain_label_origin": "native: math dataset", "cell": cell,
        "source": "openr1_math", "upstream": upstream, "reference_solution": reference,
        "row_identity": {"uuid": row_id, "file": spec["files"][int(row["shard"])], "row": int(row["row_in_shard"])},
    }, "ok"  # fmt: skip


def load_openr1(spec: Mapping[str, Any], config: Mapping[str, Any], root: Path) -> tuple[list[dict], Counter]:
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(source_dir(spec, root) / spec["local_file"])
    refused: Counter = Counter()
    rows, seen = [], set()
    for row in frame.to_dict(orient="records"):
        candidate, reason = openr1_candidate(row, spec, config)
        if candidate is None:
            refused[reason] += 1
            continue
        if candidate["row_id"] in seen:
            refused["duplicate_uuid"] += 1
            continue
        seen.add(candidate["row_id"])
        rows.append(candidate)
    return rows, refused


def _sample_rows(spec: Mapping[str, Any], root: Path) -> Iterable[dict[str, Any]]:
    path = source_dir(spec, root) / spec["local_file"]
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def nemotron_mcq_candidate(
    record: Mapping[str, Any], spec: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[Optional[dict], str]:
    """One sampled Nemotron-Science MCQ line as a quantitative STEM candidate (``mcq``, or ``numeric`` when the
    registered open-ended conversion applies), or ``(None, reason)``."""
    row = record["row"]
    messages = row.get("messages") or []
    if len(messages) != 2 or messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
        return None, "unexpected_turns"
    parsed = parse_nemotron_mcq(messages[0]["content"])
    if parsed is None:
        return None, "mcq_not_parsed"
    stem, options = _plain(parsed["question"]), [_plain(option) for option in parsed["options"]]
    bounds = config["question_chars"]
    if not int(bounds["min"]) <= len(stem) <= int(bounds["max"]):
        return None, "question_length"
    answer = str(messages[1].get("content") or "")
    key = mcq_key(answer)
    if key is None or ord(key) - ord("A") >= len(options):
        return None, "key_not_unique"
    item = wave_f.mc_item(stem, options, ord(key) - ord("A"))
    if item is None:
        return None, "mcq_not_posable"
    quantities = [verify.parse_quantity(option) for option in options]
    if any(quantity is None for quantity in quantities):
        return None, "not_quantitative"
    if MISSING_CONTEXT.search(stem):
        return None, "references_missing_context"
    keyed = options[ord(key) - ord("A")]
    reasoning = str(messages[1].get("reasoning_content") or "")
    if not number_in_text(keyed, answer + "\n" + reasoning):
        return None, "key_value_absent_from_solution"
    if (len(re.sub(r"\D", "", keyed)) >= 2 or "." in keyed) and number_in_text(keyed, stem):
        return None, "gold_stated_in_question"
    domain, tag = infer_domain(stem, config["domain_rule"])
    if domain is None:
        return None, tag
    row_id = str(row["uuid"])
    candidate = {
        "row_id": row_id, "raw_text": parsed["raw_text"], "stratum": "stem", "domain": domain, "domain_rule": tag,
        "domain_label_origin": "inferred: registered lexicon rule (no subject field in the source)",
        "cell": f"{domain}/mcq", "source": "nemotron_science_mcq",
        "upstream": {"uuid": row_id, "used_in": row.get("used_in"), "license": row.get("license"), "key": key,
                     "options": len(options)},
        "reference_solution": {"text": answer.strip(), "origin": "the dataset's assistant turn (final answer text; "
                               "reasoning_content not copied)", "model_generated": True, "model": "GPT-OSS-120B (dataset card)",
                               "gold_origin": "the same single response's answer letter; no independent gold"},
        "row_identity": {"uuid": row_id, "file": spec["file"], "byte_offset": int(record["byte_offset"]),
                         "line_sha256": record["line_sha256"]},
    }  # fmt: skip
    refuse = re.compile(config["mcq_open_conversion"]["refuse_pattern"], re.I)
    open_gold = None if refuse.search(stem) else quantity_gold(keyed, config)
    if open_gold is not None:
        candidate.update(answer_type="numeric", problem=stem, gold=open_gold["gold"], tolerance=open_gold["tolerance"],
                         gold_unit=open_gold["gold_unit"],
                         converted_from_mcq={"options": options, "key": key, "rule": "mcq_open_conversion"})  # fmt: skip
    else:
        candidate.update(answer_type="mcq", question=item["question"], options=item["options"], gold=item["answer"])
    return candidate, "ok"


def nemotron_rqa_candidate(
    record: Mapping[str, Any], spec: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[Optional[dict], str]:
    """One sampled Nemotron-Science RQA line as a chemistry candidate with a single numeric boxed answer, or
    ``(None, reason)``."""
    row = record["row"]
    messages = row.get("messages") or []
    if len(messages) != 2 or messages[0].get("role") != "user" or messages[1].get("role") != "assistant":
        return None, "unexpected_turns"
    user = str(messages[0]["content"])
    problem = re.sub(spec["prompt_prefix_pattern"], "", user, count=1).strip()
    if problem == user.strip():
        return None, "prefix_absent"
    problem = _plain(problem)
    bounds = config["question_chars"]
    if not int(bounds["min"]) <= len(problem) <= int(bounds["max"]):
        return None, "question_length"
    if ESCAPED_NEWLINE.search(problem):
        return None, "escaped_newline_artifact"
    if wave_f.FIGURE_WORDS.search(problem) or wave_g.UNRENDERED_MARKUP.search(problem):
        return None, "references_figure_or_link"
    answer = str(messages[1].get("content") or "")
    boxed = list(dict.fromkeys(boxed_contents(answer)))
    if len(boxed) != 1:
        return None, "not_one_boxed_answer"
    gold = quantity_gold(boxed[0], config)
    if gold is None:
        return None, "gold_not_one_quantity"
    if (len(re.sub(r"\D", "", gold["gold"])) >= 2 or "." in gold["gold"]) and number_in_text(gold["gold"], problem):
        return None, "gold_stated_in_question"
    row_id = str(row["uuid"])
    return {
        "row_id": row_id, "problem": problem, "raw_text": problem, "answer_type": "numeric", "gold": gold["gold"],
        "tolerance": gold["tolerance"], "gold_unit": gold["gold_unit"], "stratum": "stem", "domain": "chemistry",
        "domain_rule": "rqa_subset", "domain_label_origin": "native: the dataset card labels the RQA subset chemistry",
        "cell": "chemistry/rqa", "source": "nemotron_science_rqa",
        "upstream": {"uuid": row_id, "used_in": row.get("used_in"), "license": row.get("license"), "boxed": boxed[0]},
        "reference_solution": {"text": answer.strip(), "origin": "the dataset's assistant turn (final answer text; "
                               "reasoning_content not copied)", "model_generated": True, "model": "GPT-OSS-120B (dataset card)",
                               "gold_origin": "the same single response's boxed answer; no independent gold"},
        "row_identity": {"uuid": row_id, "file": spec["file"], "byte_offset": int(record["byte_offset"]),
                         "line_sha256": record["line_sha256"]},
    }, "ok"  # fmt: skip


def load_nemotron(
    name: str, spec: Mapping[str, Any], config: Mapping[str, Any], root: Path
) -> tuple[list[dict], Counter]:
    build_one = nemotron_mcq_candidate if name == "nemotron_science_mcq" else nemotron_rqa_candidate
    refused: Counter = Counter()
    rows, seen = [], set()
    for record in _sample_rows(spec, root):
        candidate, reason = build_one(record, spec, config)
        if candidate is None:
            refused[reason] += 1
            continue
        if candidate["row_id"] in seen:
            refused["duplicate_uuid"] += 1
            continue
        seen.add(candidate["row_id"])
        rows.append(candidate)
    return rows, refused


def default_loaders() -> dict[str, Callable[..., tuple[list[dict], Counter]]]:
    return {
        "openr1_math": load_openr1,
        "nemotron_science_mcq": lambda spec, config, root: load_nemotron("nemotron_science_mcq", spec, config, root),
        "nemotron_science_rqa": lambda spec, config, root: load_nemotron("nemotron_science_rqa", spec, config, root),
    }


def load_all(config: Mapping[str, Any], root: Path, loaders: Optional[Mapping[str, Callable]] = None) -> tuple[list[dict], dict]:
    loaders = {**default_loaders(), **dict(loaders or {})}
    rows: list[dict] = []
    refused: dict[str, Any] = {}
    for name in SOURCE_NAMES:
        found, counter = loaders[name](config["sources"][name], config, root)
        rows += found
        refused[name] = {"eligible": len(found), "refused": dict(sorted(counter.items()))}
    return rows, refused


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------


def _item_texts(row: Mapping[str, Any]) -> list[str]:
    """Texts of a Wave G pool item or ``sealed_candidates`` row, as ``wave_g_pool.candidate_texts`` reads them."""
    if isinstance(row.get("texts"), list):
        return [str(text) for text in row["texts"] if str(text).strip()]
    texts = [str(row["raw_text"])] if row.get("raw_text") else []
    if row.get("answer_type") == "mcq" and row.get("question"):
        texts += [row["question"], row["question"] + "\n" + "\n".join(str(o) for o in row.get("options") or [])]
    if row.get("problem"):
        texts.append(str(row["problem"]))
    return list(dict.fromkeys(text for text in texts if text.strip()))


def _extra_texts(spec: Mapping[str, Any], root: Path) -> list[str]:
    import pandas as pd  # noqa: PLC0415

    texts: list[str] = []
    for file in spec["files"]:
        path = source_dir(spec, root) / file
        if path.suffix == ".csv":
            records = pd.read_csv(path).to_dict(orient="records")
        elif path.suffix == ".parquet":
            records = pd.read_parquet(path).to_dict(orient="records")
        elif path.suffix == ".jsonl":
            records = wave_f.read_jsonl(path)
        else:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            records = loaded if isinstance(loaded, list) else list(loaded.values())
        for record in records:
            text = record.get(spec["text"])
            if isinstance(text, str) and text.strip():
                texts.append(text)
                options = record.get("options")
                if options is not None and len(options):
                    texts.append(text + "\n" + "\n".join(str(o) for o in options))
    if not texts:
        raise ValueError(f"reference {spec['repo_id']} holds no text")
    return texts


def load_references(config: Mapping[str, Any], root: Path = REPO_ROOT) -> tuple[dict, set, dict]:
    """``wave_g_pool.load_references`` (public benchmarks, frozen 710, the 144 screen, every prior training set) plus
    GPQA, SuperGPQA, TheoremQA, SciBench and the Wave G Phase 1 pilot, screened candidates and validation_160."""
    groups, used, facts = wave_g.load_references(wave_g.load_config(), root)
    for name, spec in config["extra_references"].items():
        groups["public_benchmark"][name] = _extra_texts(spec, root)
        facts[f"public_benchmark:{name}"] = {"repo_id": spec["repo_id"], "revision": spec["revision"],
                                             "files": spec["files"], "texts": len(groups["public_benchmark"][name])}  # fmt: skip
    for group, sets in config["prior_wave_g_references"].items():
        for name, relative in sets.items():
            path = root / relative
            texts = [text for row in wave_f.read_jsonl(path) for text in _item_texts(row)]
            if not texts:
                raise ValueError(f"{path} holds no text")
            groups[group][name] = texts
            facts[f"{group}:{name}"] = {"path": relative, "sha256": wave_f.file_sha256(path), "texts": len(texts)}
    return groups, used, facts


# ---------------------------------------------------------------------------
# Selection, items, validation
# ---------------------------------------------------------------------------


def _quotas(spec: Mapping[str, Any]) -> dict[str, int]:
    return {cell: int(quota) for cell, quota in {**spec["stem"], **spec["math"]}.items()}


def screened_cells(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> tuple[dict, dict[str, Counter]]:
    """Per ``(partition, cell)``: the eligible rows of the partition's registered bucket range in a seeded shuffle,
    cut to ``oversample`` times the quota; and the eligible rows per bucket range and cell (future_scaled too)."""
    by_range: dict[tuple[str, str], list[dict]] = defaultdict(list)
    available: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        bucket_range = wave_g.partition_of(row["raw_text"], config["partition"])
        available[bucket_range][row["cell"]] += 1
        by_range[(bucket_range, row["cell"])].append(dict(row))
    screened = {}
    for partition, spec in config["partitions"].items():
        for cell, quota in _quotas(spec).items():
            order = sorted(by_range.get((spec["range"], cell), []), key=lambda r: r["row_id"])
            random.Random(f"{config['seed']}:{partition}:{cell}").shuffle(order)
            screened[(partition, cell)] = [{**row, "partition": partition} for row in order[: quota * int(config["oversample"])]]
    return screened, available


def pool_item(candidate: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """The pool row of a selected candidate: text, answer, reference solution, provenance, eligibility, hashes."""
    spec = config["sources"][candidate["source"]]
    rule = config["partition"]
    item: dict[str, Any] = {
        "id": f"wave_g2/{candidate['source']}/{candidate['row_id']}", "partition": candidate["partition"],
        "partition_range": config["partitions"][candidate["partition"]]["range"],
        "partition_bucket": wave_g.partition_bucket(candidate["raw_text"], rule["salt"], rule["buckets"]),
        "stratum": candidate["stratum"], "domain": candidate["domain"], "domain_rule": candidate["domain_rule"],
        "domain_label_origin": candidate["domain_label_origin"], "source": candidate["source"], "cell": candidate["cell"],
        "answer_type": candidate["answer_type"], "gold": candidate["gold"],
        "max_tokens": int(config["max_tokens"][candidate["stratum"]]), "raw_text": candidate["raw_text"],
    }  # fmt: skip
    if candidate["answer_type"] == "mcq":
        lines = [f"{wave_f.OPTION_LETTERS[i]}. {option}" for i, option in enumerate(candidate["options"])]
        item.update(question=candidate["question"], options=list(candidate["options"]),
                    problem=candidate["question"].strip() + "\n\n" + "\n".join(lines))  # fmt: skip
    else:
        item["problem"] = candidate["problem"]
    for key in ("tolerance", "gold_unit", "converted_from_mcq"):
        if key in candidate:
            item[key] = candidate[key]
    item["reference_solution"] = candidate["reference_solution"]
    item["provenance"] = {
        "repo_id": spec["repo_id"], "revision": spec["revision"], "config": spec.get("config", "default"),
        "split": spec["split"], "row_id": candidate["row_id"], "row_identity": candidate["row_identity"],
        "licence": spec["licence"], "redistribution": spec["redistribution"], "attribution": spec["attribution"],
        "upstream_origin": spec["upstream"], "solution_origin": spec["solutions"], "training_use": spec["training_use"],
        "source_key": candidate["source"], "upstream": candidate.get("upstream", {}),
    }  # fmt: skip
    item["eligibility"] = {
        "train_split": True, "benchmark_source_excluded": True, "decontaminated": True,
        "sealed_check": candidate.get("sealed_check", "unresolved: owner must run wave_g_sealed_check.py"),
        "licence_permits_training": True, "third_party_rights_cleared": False, "redistribution_cleared": False,
        "gold_independently_verified": candidate["source"] == "openr1_math",
    }  # fmt: skip
    item["text_sha256"] = sha256_text(candidate["raw_text"])
    item["normalized_text_sha256"] = sha256_text(normalize_prompt_text(candidate["raw_text"]))
    content = {key: item[key] for key in ("problem", "question", "options", "gold", "answer_type", "tolerance") if key in item}
    item["item_sha256"] = sha256_text(json.dumps(content, sort_keys=True, ensure_ascii=False))
    return item


def validate_item(item: Mapping[str, Any], config: Mapping[str, Any]) -> list[str]:
    """Every schema problem of one pool item (empty when valid)."""
    problems = []
    required = ("id", "partition", "partition_bucket", "stratum", "domain", "source", "cell", "answer_type", "gold",
                "problem", "raw_text", "reference_solution", "provenance", "eligibility", "max_tokens", "text_sha256",
                "normalized_text_sha256", "item_sha256")  # fmt: skip
    missing = [key for key in required if key not in item or item[key] in (None, "")]
    if missing:
        return [f"missing {missing}"]
    if item["answer_type"] not in ANSWER_TYPES:
        problems.append(f"answer_type {item['answer_type']!r}")
    if item["stratum"] not in ("math", "stem") or item["max_tokens"] != int(config["max_tokens"][item["stratum"]]):
        problems.append("stratum or max_tokens")
    if not str(item["problem"]).strip():
        problems.append("empty problem")
    partition = config["partitions"].get(item["partition"])
    lo, hi = config["partition"]["ranges"][partition["range"]] if partition else (0, -1)
    if not lo <= int(item["partition_bucket"]) < hi:
        problems.append("bucket outside the partition's range")
    if wave_g.partition_bucket(item["raw_text"], config["partition"]["salt"], config["partition"]["buckets"]) != item["partition_bucket"]:
        problems.append("bucket does not match raw_text")
    if item["text_sha256"] != sha256_text(item["raw_text"]):
        problems.append("text_sha256")
    if item["answer_type"] == "mcq":
        options = item.get("options")
        if not str(item.get("question") or "").strip() or not isinstance(options, list) or not 2 <= len(options) <= 10:
            problems.append("mcq question/options")
        elif len({str(o).casefold() for o in options}) != len(options) or any(not str(o).strip() for o in options):
            problems.append("mcq options not distinct")
        elif not re.fullmatch(r"[A-J]", str(item["gold"])) or ord(item["gold"]) - 65 >= len(options):
            problems.append("mcq gold")
        elif not (str(item["problem"]).startswith(item["question"].strip()) and all(str(o) in item["problem"] for o in options)):
            problems.append("mcq problem is not the stem with its options")
    elif item["answer_type"] == "numeric":
        quantity = verify.parse_quantity(str(item["gold"]))
        tolerance = item.get("tolerance")
        if quantity is None or not isinstance(tolerance, float) or not 0 < tolerance <= float(config["numeric_tolerance"]["max_relative"]):
            problems.append("numeric gold or tolerance")
        if "gold_unit" not in item:
            problems.append("numeric gold_unit")
    elif item["answer_type"] == "math":
        if not wave_g.math_gold_checkable(str(item["gold"]), int(config["math_answer_max_chars"])):
            problems.append("math gold not checkable")
    reference = item["reference_solution"]
    if not str(reference.get("text") or "").strip() or not reference.get("origin"):
        problems.append("reference_solution")
    provenance = item["provenance"]
    if not SHA_HEX.match(str(provenance.get("revision"))) or not provenance.get("licence") or not provenance.get("row_identity"):
        problems.append("provenance")
    return problems


def validate_items(items: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` (nothing is written) when any item is malformed or two items share an id or text."""
    errors = {item.get("id", f"#{i}"): found for i, item in enumerate(items) for found in [validate_item(item, config)] if found}
    ids = Counter(item.get("id") for item in items)
    texts = Counter(item.get("normalized_text_sha256") for item in items)
    errors.update({identifier: ["duplicate id"] for identifier, count in ids.items() if count > 1})
    errors.update({f"text:{digest}": ["duplicate normalized text"] for digest, count in texts.items() if count > 1})
    if errors:
        raise ValueError(f"{len(errors)} invalid items, nothing written: {dict(list(errors.items())[:10])}")


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def availability(config: Mapping[str, Any], root: Path = REPO_ROOT, loaders: Optional[Mapping] = None) -> dict[str, Any]:
    rows, refused = load_all(config, root, loaders)
    _, available = screened_cells(rows, config)
    by_type: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        by_type[row["cell"]][row["answer_type"]] += 1
    return {"eligible_by_range_and_cell": {k: dict(sorted(v.items())) for k, v in sorted(available.items())},
            "answer_types_by_cell": {k: dict(v) for k, v in sorted(by_type.items())}, "refused": refused}  # fmt: skip


def build(
    root: Path = REPO_ROOT,
    *,
    config: Optional[Mapping[str, Any]] = None,
    loaders: Optional[Mapping[str, Callable[..., Any]]] = None,
    references: Optional[tuple[dict, set, dict]] = None,
    tokenizer: Any = None,
    sealed_decisions: Optional[Mapping[str, str]] = None,
    out_dir: Path = OUT_DIR,
    report_file: Path = REPORT_FILE,
) -> dict[str, Any]:
    """Build Pilot 2 and validation_160_v2 with their requests, reserve, ledger, registration, sealed-check input,
    manifest and decontamination report; return the manifest. Raises ``ValueError`` when a cell falls short of its
    quota after decontamination or any item fails validation (nothing is written then)."""
    config = dict(config or load_config())
    rows, refused = load_all(config, root, loaders)
    groups, used, facts = references if references is not None else load_references(config, root)
    screened, available = screened_cells(rows, config)
    order = [(partition, cell) for partition, spec in config["partitions"].items() for cell in _quotas(spec)]
    candidates = [{**row, "id": f"wave_g2/{row['source']}/{row['row_id']}"} for key in order for row in screened[key]]
    removed, report = wave_g.decontaminate(candidates, groups, used, config)
    decisions = dict(sealed_decisions or {})
    for position, candidate in enumerate(candidates):
        if removed[position] is None and decisions:
            if decisions.get(candidate["id"], "exclude") != "keep":
                removed[position] = {"check": "sealed", "level": "owner_check"}
            else:
                candidate["sealed_check"] = "passed (owner's wave_g_sealed_check.py)"
    survivors: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for candidate, entry in zip(candidates, removed):
        if entry is None:
            survivors[(candidate["partition"], candidate["cell"])].append(candidate)
    selected: dict[str, list[dict]] = {partition: [] for partition in config["partitions"]}
    status: dict[str, dict[str, Any]] = {}
    shortfall = {}
    for partition, cell in order:
        quota = _quotas(config["partitions"][partition])[cell]
        pool = survivors[(partition, cell)]
        if len(pool) < quota:
            shortfall[f"{partition}/{cell}"] = {"quota": quota, "survivors": len(pool), "screened": len(screened[(partition, cell)])}
        selected[partition] += pool[:quota]
        status.update({c["id"]: {"status": "selected"} for c in pool[:quota]})
        status.update({c["id"]: {"status": "reserve", "reason": "over quota after decontamination", "rank": rank}
                       for rank, c in enumerate(pool[quota:])})  # fmt: skip
    if shortfall:
        raise ValueError(f"cells short of their quota after decontamination: {shortfall}")
    for candidate, entry in zip(candidates, removed):
        if entry is not None:
            status[candidate["id"]] = {"status": "excluded", "excluded_by": entry}
    items_by_partition = {partition: [pool_item(c, config) for c in chosen] for partition, chosen in selected.items()}
    validate_items([item for items in items_by_partition.values() for item in items], config)
    if tokenizer is None:
        from evaluation.gemma4_tokenizer import load_gemma4_tokenizer  # noqa: PLC0415

        tokenizer = load_gemma4_tokenizer()
    requests_by_partition = {}
    for partition, items in items_by_partition.items():
        base = int(config["request_seed_base"][partition])
        requests_by_partition[partition] = [wave_g.item_request(item, tokenizer, base + i) for i, item in enumerate(items)]

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}
    registrations: dict[str, Any] = {}
    for partition, (pool_name, request_name) in PARTITION_FILES.items():
        items, requests = items_by_partition[partition], requests_by_partition[partition]
        pool_body = wave_f.write_jsonl(out_dir / pool_name, items)
        request_body = wave_f.write_jsonl(out_dir / request_name, requests)
        ids = [item["id"] for item in items]
        registrations[partition] = {
            "partition": partition, "bucket_range": config["partitions"][partition]["range"],
            "bucket_bounds": config["partition"]["ranges"][config["partitions"][partition]["range"]],
            "seed": config["seed"], "oversample": config["oversample"], "request_seed_base": config["request_seed_base"][partition],
            "partition_rule": config["partition"], "allocation": config["partitions"][partition],
            "composition": dict(sorted(Counter(item["cell"] for item in items).items())),
            "domains": dict(sorted(Counter(item["domain"] for item in items).items())),
            "sources": dict(sorted(Counter(item["source"] for item in items).items())),
            "answer_types": dict(sorted(Counter(item["answer_type"] for item in items).items())),
            "protocol": config["protocol"][partition], "ids": ids, "ids_sha256": sha256_text("\n".join(sorted(ids))),
            "items_sha256": {item["id"]: item["item_sha256"] for item in items},
            "text_sha256": {item["id"]: item["text_sha256"] for item in items},
        }  # fmt: skip
        outputs[partition] = {
            "pool": {"path": _rel(out_dir / pool_name, root), "sha256": hashlib.sha256(pool_body).hexdigest(), "rows": len(items)},
            "requests": {"path": _rel(out_dir / request_name, root), "sha256": hashlib.sha256(request_body).hexdigest(),
                         "rows": len(requests), "prompt_tokens": sum(r["prompt_tokens"] for r in requests),
                         "max_tokens": dict(Counter(str(r["max_tokens"]) for r in requests)),
                         "seeds": [requests[0]["seed"], requests[-1]["seed"]] if requests else []},
        }  # fmt: skip
    registration = registrations["validation_160_v2"]
    registration["preserves"] = {"path": _rel(V1_VALIDATION, root), "sha256": wave_f.file_sha256(V1_VALIDATION) if V1_VALIDATION.is_file() else None,
                                 "note": "validation_160 v1 is unchanged; v2 is a separate, versioned partition"}  # fmt: skip
    registration_body = (json.dumps(registration, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "validation_160_v2_registration.json").write_bytes(registration_body)
    ledger = [{"id": c["id"], "partition": c["partition"], "cell": c["cell"], "source": c["source"], **status[c["id"]]} for c in candidates]
    ledger_body = wave_f.write_jsonl(out_dir / "candidates_ledger.jsonl", ledger)
    reserve = [row for row in ledger if row["partition"] == "pilot2" and row["status"] != "selected"]
    reserve_body = wave_f.write_jsonl(out_dir / "pilot2_reserve.jsonl", reserve)
    sealed_rows = [{"id": c["id"], "texts": wave_g.candidate_texts(c)} for c in candidates if status[c["id"]]["status"] in ("selected", "reserve")]
    sealed_body = wave_f.write_jsonl(out_dir / "sealed_candidates.jsonl", sealed_rows)

    full_report = {
        "procedure": {
            "order": ["source_row_reused", *(f"{group}:<set>" for group in wave_g.GROUP_ORDER), "internal", "sealed (owner, optional)"],
            "levels": list(wave_g.LEVELS), "ngram_size": DEDUP_NGRAM_SIZE, "near_duplicate": config["near_duplicate"],
            "structural": config["structural"], "normalization": "data.dedup.normalize_prompt_text",
            "matched_texts": "the source text (raw_text), the rendered problem (or the stem, and the stem with its options)",
            "matching_code": "wave_g_pool.decontaminate (wave_f_pool.scan_references / GramIndex + structural skeleton)",
            "sealed_access": "none: no file under reference/ or artifacts/training_mix/eval_prompts is opened",
        },  # fmt: skip
        "eligible_and_refused_by_source": refused,
        "available_by_bucket_range": {k: dict(sorted(v.items())) for k, v in sorted(available.items())},
        "candidates_screened": len(candidates),
        "candidates_by_cell": {f"{p}/{c}": len(screened[(p, c)]) for p, c in order},
        "removed": report,
        "removed_by_check": dict(sorted(Counter(entry["check"] for entry in removed if entry).items())),
        "kept_screened": sum(entry is None for entry in removed),
        "selected": {partition: len(items) for partition, items in items_by_partition.items()},
        "reserve_pilot2": len([r for r in reserve if r["status"] == "reserve"]),
        "excluded_pilot2": len([r for r in reserve if r["status"] == "excluded"]),
        "reference_facts": facts,
        "sealed": "unresolved: owner must run wave_g_sealed_check.py on artifacts/wave_g2/sealed_candidates.jsonl"
        if not decisions else "applied from the owner's decisions",
        "unresolved": [
            "a paraphrase or translation of an evaluation item that keeps neither wording nor number skeleton is not detected",
            "Nemotron-Science MCQ is GPQA-style synthetic text; it was matched against GPQA extended (546), SuperGPQA (26,529) "
            "and MMLU-Pro, but a generated paraphrase of a GPQA item is not detectable by these checks",
            "the sealed reference set has not been checked by this code (by design)",
        ],
    }  # fmt: skip
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_bytes((json.dumps(full_report, indent=2) + "\n").encode("utf-8"))
    manifest = {
        "config": _rel(CONFIG, REPO_ROOT), "config_sha256": wave_f.file_sha256(CONFIG), **outputs,
        "validation_v2_registration": {"path": _rel(out_dir / "validation_160_v2_registration.json", root),
                                       "sha256": hashlib.sha256(registration_body).hexdigest(),
                                       "ids_sha256": registration["ids_sha256"]},
        "pilot2_registration": {key: registrations["pilot2"][key] for key in
                                ("composition", "domains", "sources", "answer_types", "ids_sha256", "seed", "request_seed_base", "protocol")},
        "validation_v2_summary": {key: registration[key] for key in ("composition", "domains", "answer_types")},
        "pilot2_reserve": {"path": _rel(out_dir / "pilot2_reserve.jsonl", root), "sha256": hashlib.sha256(reserve_body).hexdigest(), "rows": len(reserve)},
        "candidates_ledger": {"path": _rel(out_dir / "candidates_ledger.jsonl", root), "sha256": hashlib.sha256(ledger_body).hexdigest(), "rows": len(ledger)},
        "sealed_candidates": {"path": _rel(out_dir / "sealed_candidates.jsonl", root), "sha256": hashlib.sha256(sealed_body).hexdigest(), "rows": len(sealed_rows)},
        "decontam_report": {"path": _rel(report_file, root), "sha256": wave_f.file_sha256(report_file)},
        "sealed_status": full_report["sealed"],
        "source_files": source_hashes(config, root),
        "partition_rule": config["partition"],
        "text_sha256_definition": "wave_g_pool.sha256_text(raw_text): SHA-256 of the raw source text's UTF-8 bytes, as Wave G Phase 1 "
        "and wave_g_sealed_check.py define it; normalized_text_sha256 hashes data.dedup.normalize_prompt_text(raw_text), the text the "
        "partition bucket is computed from",
    }  # fmt: skip
    (out_dir / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def source_hashes(config: Mapping[str, Any], root: Path) -> dict[str, str]:
    hashes = {}
    for name in SOURCE_NAMES:
        path = source_dir(config["sources"][name], root) / config["sources"][name]["local_file"]
        if path.is_file():
            hashes[_rel(path, root)] = wave_f.file_sha256(path)
    fetched = root / SOURCES_DIR.relative_to(REPO_ROOT) / "fetch_manifest.json"
    if fetched.is_file():
        hashes[_rel(fetched, root)] = wave_f.file_sha256(fetched)
    return hashes


# ---------------------------------------------------------------------------
# Audit of the Phase 1 validation partition
# ---------------------------------------------------------------------------


def audit_validation(path: Path = V1_VALIDATION, pilot2_domains: Optional[Mapping[str, int]] = None) -> dict[str, Any]:
    """Text completeness, gold-risk flags, domain coverage and eligibility of the Phase 1 validation_160 file."""
    items = wave_f.read_jsonl(path)
    completeness: Counter = Counter()
    risks: dict[str, list[str]] = defaultdict(list)
    for item in items:
        identifier = item["id"]
        if item["answer_type"] == "mcq":
            completeness["mcq_with_question_and_options"] += bool(str(item.get("question") or "").strip() and item.get("options"))
            completeness["mcq_without_problem_field"] += "problem" not in item
            if len(item.get("options") or []) <= 3:
                risks["mcq_three_or_fewer_options"].append(identifier)
            if any(verify.parse_quantity(str(option)) is None for option in item.get("options") or []):
                risks["mcq_non_quantitative_options"].append(identifier)
        else:
            completeness["problem_present"] += bool(str(item.get("problem") or "").strip())
        if item["source"] == "webinstruct_verified":
            risks["gold_from_crawled_page_agreement_filtered"].append(identifier)
            if item["answer_type"] == "numeric":
                quantity = verify.parse_quantity(item["gold"])
                if quantity and quantity.get("sig_figs") is not None and quantity["sig_figs"] <= 2:
                    risks["numeric_gold_two_or_fewer_significant_figures"].append(identifier)
                if not item.get("gold_unit"):
                    risks["numeric_gold_without_unit"].append(identifier)
            if str(item.get("domain_rule", "")).startswith("engineering_lexicon"):
                risks["engineering_by_relabelling"].append(identifier)
        if item["source"] == "b1_600_all_wrong":
            risks["deepscaler_constituent_terms_aime_amc"].append(identifier)
        if item["source"] == "big_math":
            risks["big_math_mirror_original_gated_unverified"].append(identifier)
    domains = Counter(item["domain"] for item in items)
    sources = Counter(item["source"] for item in items)
    return {
        "path": _rel(path, REPO_ROOT), "sha256": wave_f.file_sha256(path), "items": len(items),
        "answer_types": dict(Counter(item["answer_type"] for item in items)), "sources": dict(sources), "domains": dict(domains),
        "completeness": dict(completeness),
        "risk_counts": {name: len(ids) for name, ids in sorted(risks.items())}, "risk_ids": dict(sorted(risks.items())),
        "eligibility": {"redistribution_cleared_false": sum(not item["eligibility"]["redistribution_cleared"] for item in items),
                        "sealed_unresolved": sum(str(item["eligibility"]["sealed_check"]).startswith("unresolved") for item in items)},
        "pilot2_domain_mix": dict(pilot2_domains or {}),
    }  # fmt: skip


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------


def _sample_jsonl(fs: Any, path: str, out: Path, chunks: int, chunk_bytes: int) -> dict[str, Any]:
    """The registered byte-range sample of a remote JSONL file: complete lines only, each with its byte offset."""
    size = int(fs.info(path)["size"])
    kept = 0
    with fs.open(path, "rb", block_size=chunk_bytes) as handle, open(out, "w", encoding="utf-8") as sink:
        for k in range(int(chunks)):
            offset = size * k // int(chunks)
            handle.seek(offset)
            parts = handle.read(int(chunk_bytes)).split(b"\n")
            position = offset if offset == 0 else offset + len(parts[0]) + 1
            for line in parts[: -1] if offset == 0 else parts[1:-1]:
                if line.strip():
                    row = json.loads(line)
                    sink.write(json.dumps({"byte_offset": position, "line_sha256": hashlib.sha256(line).hexdigest(), "row": row},
                                          ensure_ascii=False) + "\n")  # fmt: skip
                    kept += 1
                position += len(line) + 1
    return {"file_bytes": size, "chunks": chunks, "chunk_bytes": chunk_bytes, "lines": kept}


def fetch(config: Mapping[str, Any], root: Path = REPO_ROOT) -> dict[str, Any]:
    """Download the pinned column subset, byte-range samples and extra references not yet present; write and
    return the fetch manifest (paths, sizes, upstream LFS hashes, local SHA-256)."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download  # noqa: PLC0415

    fs, api = HfFileSystem(), HfApi()
    manifest: dict[str, Any] = {}
    spec = config["sources"]["openr1_math"]
    local = source_dir(spec, root) / spec["local_file"]
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.is_file():
        tables = []
        for shard, file in enumerate(spec["files"]):
            with fs.open(f"datasets/{spec['repo_id']}@{spec['revision']}/{file}", "rb") as handle:
                table = pq.ParquetFile(handle, pre_buffer=True).read(columns=spec["columns"])
            table = table.append_column("shard", pa.array([shard] * len(table), pa.int32()))
            tables.append(table.append_column("row_in_shard", pa.array(list(range(len(table))), pa.int32())))
        pq.write_table(pa.concat_tables(tables), local)
    infos = api.get_paths_info(spec["repo_id"], spec["files"], repo_type="dataset", revision=spec["revision"])
    manifest["openr1_math"] = {"local": _rel(local, root), "sha256": wave_f.file_sha256(local),
                               "upstream_lfs_sha256": {info.path: info.lfs.sha256 for info in infos if info.lfs}}  # fmt: skip
    for name in ("nemotron_science_mcq", "nemotron_science_rqa"):
        spec = config["sources"][name]
        local = source_dir(spec, root) / spec["local_file"]
        local.parent.mkdir(parents=True, exist_ok=True)
        remote = f"datasets/{spec['repo_id']}@{spec['revision']}/{spec['file']}"
        facts = {} if local.is_file() else _sample_jsonl(fs, remote, local, spec["sample"]["chunks"], spec["sample"]["chunk_bytes"])
        (info,) = api.get_paths_info(spec["repo_id"], [spec["file"]], repo_type="dataset", revision=spec["revision"])
        if info.size != int(spec["file_bytes"]):
            raise ValueError(f"{spec['file']} is {info.size} bytes, not the registered {spec['file_bytes']}")
        manifest[name] = {"local": _rel(local, root), "sha256": wave_f.file_sha256(local), **facts,
                          "upstream_lfs_sha256": info.lfs.sha256 if info.lfs else None}  # fmt: skip
    for name, spec in config["extra_references"].items():
        for file in spec["files"]:
            path = source_dir(spec, root) / file
            if not path.is_file():
                hf_hub_download(spec["repo_id"], file, repo_type="dataset", revision=spec["revision"], local_dir=str(source_dir(spec, root)))
            manifest[f"reference:{name}:{file}"] = {"local": _rel(path, root), "sha256": wave_f.file_sha256(path)}
    path = root / SOURCES_DIR.relative_to(REPO_ROOT) / "fetch_manifest.json"
    path.write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download the pinned column subset, samples and extra references")
    commands.add_parser("availability", help="eligible rows per bucket range and cell (no decontamination)")
    building = commands.add_parser("build", help="write Pilot 2, validation_160_v2, requests, reserve, manifest, report")
    building.add_argument("--sealed-decisions", help="the owner's wave_g_sealed_check.py output; unlisted ids are excluded")
    commands.add_parser("audit-validation", help="audit artifacts/wave_g/validation_160.jsonl")
    args = parser.parse_args(argv)
    config = load_config()
    if args.command == "fetch":
        print(json.dumps(fetch(config), indent=2))
        return 0
    if args.command == "availability":
        result = availability(config)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "availability.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "audit-validation":
        manifest_path = OUT_DIR / "manifest.json"
        mix = json.loads(manifest_path.read_text(encoding="utf-8"))["pilot2_registration"]["domains"] if manifest_path.is_file() else None
        result = audit_validation(V1_VALIDATION, mix)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        AUDIT_FILE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "risk_ids"}, indent=2))
        return 0
    decisions = None
    if args.sealed_decisions:
        decisions = json.loads(Path(args.sealed_decisions).read_text(encoding="utf-8"))["decisions"]
    manifest = build(sealed_decisions=decisions)
    print(json.dumps({key: manifest[key] for key in ("pilot2", "validation_160_v2", "pilot2_registration", "validation_v2_summary", "sealed_status")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
