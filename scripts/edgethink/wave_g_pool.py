"""Wave G Phase 1 data: a 180-item pilot pool and a disjoint 160-item validation partition of quantitative STEM
(WebInstruct-verified) and hard math (Big-Math, MATH Level 5 train, unused B1-600 all-wrong prompts).

    python scripts/edgethink/wave_g_pool.py fetch      # pinned public sources and references -> artifacts/wave_g/sources
    python scripts/edgethink/wave_g_pool.py build [--sealed-decisions FILE]
    python scripts/edgethink/wave_g_pool.py verify-bigmath-original --original <SynthLabs parquet>

Every row is assigned to a partition by a registered hash of its normalized text (``partition_of``), so the pilot,
validation and any later scaled pool never share an item. Candidates are decontaminated fail-closed against public
benchmarks, the frozen dev suite and screen, and all prior training data (exact, normalized, 13-gram, shingle near
duplicate and a numbers-and-operators skeleton), reusing ``data.dedup`` and the Wave F matcher. Sealed copies are
never read here: ``wave_g_sealed_check.py`` is the owner's isolated check, and ``--sealed-decisions`` applies it.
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
import wave_g_verify as verify  # noqa: E402
from data.dedup import DEDUP_NGRAM_SIZE, normalize_prompt_text  # noqa: E402
from evaluation.parsing import _parse_rational, _sympy_expression, extract_boxed_answer, normalize_math_answer  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "edgethink" / "wave_g_pool.json"
OUT_DIR = REPO_ROOT / "artifacts" / "wave_g"
SOURCES_DIR = OUT_DIR / "sources"
LOG_DIR = REPO_ROOT / "logs" / "wave_g"
REPORT_FILE = LOG_DIR / "decontam_report.json"
PARTITION_FILES = {
    "pilot_180": ("pilot_180.jsonl", "pilot_requests.jsonl"),
    "validation_160": ("validation_160.jsonl", "validation_requests.jsonl"),
}
LEVELS = (*wave_f.LEVELS, "structural")
GROUP_ORDER = ("public_benchmark", "dev", "train")
STEM_FIGURE = re.compile(
    r"\b(?:figures?|fig\.|diagrams?|pictures?|images?|graphs?|charts?|tables?|shown|attached|exhibit|screenshot|"
    r"illustrat\w*|see below|data below|following data|plotted|sketch)\b",
    re.I,
)
JUDGMENT = re.compile(
    r"\b(?:explain|describe|discuss|justify|why|prove|show that|derive|draw|compare|identify|interpret|comment|"
    r"what do you think|opinion|evaluate the statement|true or false)\b",
    re.I,
)
MULTIPART = re.compile(r"(?:^|\s)\(?(?:[a-dA-D]|i{1,3}|iv)\)\s|\bpart\s*\(?[a-dA-D1-4]\)?\b|\(\s*[a-d]\s*\)", re.M)
FORUM_NOISE = re.compile(
    r"\b(?:brainliest|hurry|asap|plz|pls|please help|help me|i got|my answer|correct answer|answer key|i believe|"
    r"i think|i don'?t understand|homework|chegg)\b",
    re.I,
)
UNRENDERED_MARKUP = re.compile(r"#[^#\n]{1,80}#|<img|\[asy\]|https?://", re.I)
# Options left in an open-ended math problem: its gold may be a value the options, not the text, define.
CHOICE_REMNANT = re.compile(r"\\textbf\{\s*\(?[A-E]\)|\(A\)[^\n]{0,200}\(B\)|(?:^|\n)\s*A[\.\)]\s[^\n]*\n\s*B[\.\)]\s")
# A direction or reference phrase in a numeric gold's unit: the number alone does not fix the answer.
DIRECTIONAL_UNIT = re.compile(r"\b(?:north|south|east|west|left|right|above|below|clockwise|counterclockwise|of|from)\b", re.I)
AMBIGUOUS_DIVISION = re.compile(r"/\s*(?:\d+(?:\.\d+)?\s*[A-Za-z\\(]|[A-Za-z]{2,}|[A-Za-z]\s*[\^(_])")
# A letter run followed by a digit outside a command (``v0``, ``a1``): the grader would read ``v0`` as ``v*0``.
LETTER_DIGIT = re.compile(r"(?<![\\A-Za-z])[A-Za-z]+\d")
OPTION_LINE = re.compile(r"^\s*\(?([A-Ja-j])\s*[\.\):]\s+(\S.*)$")
SKELETON_TOKEN = re.compile(r"\d+(?:\.\d+)?|\\frac|\\sqrt|[+\-*/^=<>]")


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Partition rule
# ---------------------------------------------------------------------------


def partition_bucket(text: str, salt: str, buckets: int) -> int:
    """The registered bucket of a source text: the whole ``sha256(salt:normalized text)`` digest, read as an
    integer, modulo ``buckets``."""
    digest = hashlib.sha256(f"{salt}:{normalize_prompt_text(text)}".encode("utf-8")).hexdigest()
    return int(digest, 16) % int(buckets)


def partition_of(text: str, rule: Mapping[str, Any]) -> str:
    """The partition (``pilot_180``, ``validation_160`` or ``future_scaled``) a source text belongs to. Raises
    ``ValueError`` when the registered ranges do not tile ``[0, buckets)`` exactly once."""
    buckets = int(rule["buckets"])
    spans = sorted((int(lo), int(hi), name) for name, (lo, hi) in rule["ranges"].items())
    if spans[0][0] != 0 or spans[-1][1] != buckets or any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError(f"partition ranges {rule['ranges']} do not tile [0, {buckets})")
    bucket = partition_bucket(text, rule["salt"], buckets)
    return next(name for lo, hi, name in spans if lo <= bucket < hi)


# ---------------------------------------------------------------------------
# Gold answers
# ---------------------------------------------------------------------------


def math_gold_checkable(answer: str, max_chars: int) -> bool:
    """A math gold the locked grader can read as a value: a rational number, or an expression in its SymPy grammar.
    Intervals, sets, tuples, equations and words are refused (string matching alone would grade them)."""
    answer = str(answer).strip()
    if not answer or len(answer) > max_chars:
        return False
    normalized = normalize_math_answer(answer)
    if _parse_rational(normalized) is not None:
        return True
    if AMBIGUOUS_DIVISION.search(normalized) or LETTER_DIGIT.search(normalized):
        return False
    try:
        _sympy_expression(normalized)
    except Exception:  # noqa: BLE001 - outside the grammar is the answer "no"
        return False
    return True


def stem_gold(answer: str, answer_type: str, config: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The checkable form of a WebInstruct gold, or ``None``: ``numeric`` (one number, unit stripped, tolerance by
    the registered rule), ``integer`` (plain digits, no unit: exact) or ``symbolic`` (locked-grader grammar)."""
    answer = str(answer).strip()
    if not answer or len(answer) > int(config["stem_answer_max_chars"]):
        return None
    tolerance_rule = config["numeric_tolerance"]
    if answer_type in ("Float", "Integer", "Percentage", "Fraction", "Expression"):
        quantity = verify.parse_quantity(answer)
        if quantity is not None and DIRECTIONAL_UNIT.search(quantity["unit"]):
            return None
        if quantity is not None and not (answer_type == "Expression" and quantity["unit"]):
            plain_integer = re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})*|[-+]?\d+", verify._clean(answer).strip())
            if answer_type == "Integer" and plain_integer and not quantity["unit"]:
                return {"answer_type": "integer", "gold": str(int(quantity["value"]))}
            tolerance = verify.numeric_tolerance(quantity, tolerance_rule["relative"])
            if tolerance > float(tolerance_rule["max_relative"]):
                return None
            return {"answer_type": "numeric", "gold": answer, "tolerance": round(tolerance, 6),
                    "gold_unit": quantity["unit"]}  # fmt: skip
    if answer_type in ("Expression", "Fraction"):
        expression = verify.strip_assignment(verify._clean(answer))
        if not re.search(r"[A-Za-z]", expression) or re.search(r"\d\.\d", expression):
            return None
        if not math_gold_checkable(expression, int(config["stem_answer_max_chars"])):
            return None
        return {"answer_type": "symbolic", "gold": expression}
    return None


def parse_mcq(question: str, answer: str) -> Optional[dict[str, Any]]:
    """Stem, options and key of a multiple-choice question whose options sit one per line at its end, lettered
    from ``a``/``A`` in order, with a single-letter key among them; ``None`` otherwise."""
    lines = [line for line in str(question).splitlines()]
    found: list[tuple[int, str, str]] = []
    for position, line in enumerate(lines):
        match = OPTION_LINE.match(line)
        if match:
            found.append((position, match.group(1), match.group(2).strip()))
    if len(found) < 3:
        return None
    letters = [letter.upper() for _, letter, _ in found]
    if letters != [chr(ord("A") + offset) for offset in range(len(letters))]:
        return None
    first, last = found[0][0], found[-1][0]
    if any(lines[i].strip() and not OPTION_LINE.match(lines[i]) for i in range(first, last + 1)):
        return None
    if any(line.strip() for line in lines[last + 1 :]):
        return None
    stem = "\n".join(lines[:first]).strip()
    key = re.fullmatch(r"\(?\s*([A-Ja-j])\s*[\.\)]?", str(answer).strip())
    if not stem or not key or key.group(1).upper() not in letters:
        return None
    return wave_f.mc_item(stem, [text for _, _, text in found], letters.index(key.group(1).upper()))


def clean_question(text: str) -> str:
    """Study.com ``{eq}...{/eq}`` math tags rewritten as ``$...$``; otherwise the source text, stripped."""
    text = re.sub(r"\s*\{/eq\}", "$", re.sub(r"\{eq\}\s*", "$", str(text)))
    return text.strip()


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def _provenance(name: str, spec: Mapping[str, Any], row_id: str, split: Optional[str] = None) -> dict[str, Any]:
    return {
        "repo_id": spec["repo_id"], "revision": spec["revision"], "split": split or spec["split"], "row_id": row_id,
        "licence": spec["licence"], "redistribution": spec["redistribution"], "source_key": name,
    }  # fmt: skip


def webinstruct_domain(category: str, question: str, spec: Mapping[str, Any]) -> tuple[Optional[str], str]:
    """``(domain, rule)``: WebInstruct's Engineering category, then the registered engineering lexicon (which moves
    Physics, Chemistry, Business and Finance rows that are engineering problems into ``engineering``), then the
    category map; ``(None, "")`` otherwise."""
    if category == "Engineering":
        return "engineering", "webinstruct_category"
    for name, lexicon in spec["engineering_lexicon"].items():
        if name == "why" or category not in lexicon["categories"]:
            continue
        found = re.search(lexicon["pattern"], question, re.I)
        if found:
            return "engineering", f"engineering_lexicon:{found.group(0).lower()}"
    domain = spec["categories"].get(category)
    return (domain, "webinstruct_category") if domain else (None, "")


def webinstruct_candidate(
    row: Mapping[str, Any], spec: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[Optional[dict[str, Any]], str]:
    """One WebInstruct-verified train row as a STEM candidate, or ``(None, reason)``."""
    domain, rule = webinstruct_domain(row["category"], str(row["question"]), spec)
    if domain is None:
        return None, "category"
    if row["answer_type"] not in spec["answer_types"]:
        return None, f"answer_type:{row['answer_type']}"
    if row["difficulty"] not in spec["difficulties"]:
        return None, "difficulty"
    question = str(row["question"])
    bounds = config["question_chars"]
    if not int(bounds["min"]) <= len(question) <= int(bounds["max"]):
        return None, "question_length"
    if STEM_FIGURE.search(question.replace("periodic table", "periodic-tbl")):
        return None, "references_figure_or_table"
    if FORUM_NOISE.search(question):
        return None, "forum_noise_or_disputed_answer"
    if UNRENDERED_MARKUP.search(question):
        return None, "unrendered_markup_or_link"
    base = {"row_id": str(row["id"]), "domain": domain, "domain_rule": rule, "raw_text": question, "stratum": "stem",
            "upstream": {"category": row["category"], "difficulty": row["difficulty"],
                         "answer_type": row["answer_type"]}}  # fmt: skip
    if row["answer_type"] == "Multiple Choice":
        item = parse_mcq(clean_question(question), row["answer"])
        if item is None:
            return None, "mcq_not_posable"
        return {**base, "answer_type": "mcq", "question": item["question"], "options": item["options"],
                "gold": item["answer"]}, "ok"  # fmt: skip
    if JUDGMENT.search(question):
        return None, "asks_for_judgment_or_proof"
    if MULTIPART.search(question) or question.count("?") >= 3:
        return None, "multi_part"
    gold = stem_gold(row["answer"], row["answer_type"], config)
    if gold is None:
        return None, "gold_not_checkable"
    return {**base, **gold, "problem": clean_question(question)}, "ok"


def load_webinstruct(spec: Mapping[str, Any], config: Mapping[str, Any], root: Path) -> tuple[list[dict], Counter]:
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(root / SOURCES_DIR.relative_to(REPO_ROOT) / _local(spec["repo_id"]) / spec["files"][0])
    refused: Counter = Counter()
    rows = []
    for row in frame.to_dict(orient="records"):
        candidate, reason = webinstruct_candidate(row, spec, config)
        if candidate is None:
            refused[reason] += 1
            continue
        rows.append({**candidate, "cell": candidate["domain"], "source": "webinstruct_verified"})
    return rows, refused


def load_big_math(spec: Mapping[str, Any], config: Mapping[str, Any], root: Path) -> tuple[list[dict], Counter, dict]:
    """Big-Math rows in the solve-rate band from the allowed sources, with a checkable gold. Also returns the
    verified facts of ``llama8b_solve_rate`` (scale, missing values). Raises ``ValueError`` when the field is not
    the 0..1 fraction the band assumes."""
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(root / SOURCES_DIR.relative_to(REPO_ROOT) / _local(spec["repo_id"]) / spec["files"][0])
    rates = frame["llama8b_solve_rate"]
    facts = {
        "rows": int(len(frame)), "missing": int(rates.isna().sum()), "min": float(rates.min()), "max": float(rates.max()),
        "not_multiples_of_1_64": int((((rates.dropna() * 64).round(9) % 1) != 0).sum()),
        "by_source": {str(k): int(v) for k, v in frame["source"].value_counts().items()},
    }  # fmt: skip
    if facts["min"] < 0 or facts["max"] > 1 or facts["not_multiples_of_1_64"] > 0.01 * facts["rows"]:
        raise ValueError(f"llama8b_solve_rate is not a 0..1 fraction of 64 rollouts: {facts}")
    band = spec["solve_rate"]
    refused: Counter = Counter()
    rows = []
    for index, row in enumerate(frame.to_dict(orient="records")):
        source = str(row["source"])
        if source not in spec["allowed_sources"]:
            refused[f"source:{source}"] += 1
            continue
        rate = row["llama8b_solve_rate"]
        if rate is None or rate != rate:
            refused["solve_rate_missing"] += 1
            continue
        if not float(band["min"]) <= float(rate) <= float(band["max"]):
            refused["solve_rate_outside_band"] += 1
            continue
        problem, answer = str(row["prompt"]).strip(), str(row["solution"]).strip()
        if wave_f.FIGURE_WORDS.search(problem) or wave_f.ASY.search(problem) or UNRENDERED_MARKUP.search(problem):
            refused["references_figure_or_link"] += 1
            continue
        if CHOICE_REMNANT.search(problem):
            refused["multiple_choice_remnant"] += 1
            continue
        if not math_gold_checkable(answer, int(config["math_answer_max_chars"])):
            refused["gold_not_checkable"] += 1
            continue
        rows.append({
            "row_id": str(index), "problem": problem, "raw_text": problem, "gold": answer, "answer_type": "math",
            "stratum": "math", "domain": "math", "cell": f"big_math/{source}", "source": "big_math",
            "upstream": {"source": source, "domain": [str(d) for d in row["domain"]],
                         "llama8b_solve_rate": float(rate), "problem_sha256": sha256_text(problem)},
        })  # fmt: skip
    return rows, refused, facts


def load_hendrycks(spec: Mapping[str, Any], config: Mapping[str, Any], root: Path) -> tuple[list[dict], Counter]:
    """MATH train rows of the configured levels (Wave F's loader), kept when the gold is checkable."""
    rows, refused = wave_f.load_candidates("hendrycks_math_train", spec, root)
    kept = []
    for row in rows:
        if CHOICE_REMNANT.search(row["problem"]):
            refused["multiple_choice_remnant"] += 1
            continue
        if not math_gold_checkable(row["answer"], int(config["math_answer_max_chars"])):
            refused["gold_not_checkable"] += 1
            continue
        kept.append({
            "row_id": row["row_id"], "problem": row["problem"], "raw_text": row["problem"], "gold": row["answer"],
            "answer_type": "math", "stratum": "math", "domain": "math", "cell": "hendrycks_math_l5_train",
            "source": "hendrycks_math_l5_train", "upstream": {"level": row["level"]},
        })  # fmt: skip
    return kept, refused


def load_b1_600(spec: Mapping[str, Any], config: Mapping[str, Any], root: Path) -> tuple[list[dict], Counter]:
    """Unused all-wrong problems of B1 step 600's Round-1 slice: problem text and gold only, never the rollouts.
    Raises ``ValueError`` when an archive is not the recorded file."""
    groups_path, grades_path = root / spec["groups"], root / spec["grades"]
    for path, digest in ((groups_path, spec["groups_sha256"]), (grades_path, spec["grades_sha256"])):
        if wave_f.file_sha256(path) != digest:
            raise ValueError(f"{path} is not the recorded B1-600 archive")
    used_ids = {json.loads(line)["id"] for line in open(root / spec["used_slice"], encoding="utf-8") if line.strip()}
    verdicts: dict[str, list[bool]] = defaultdict(list)
    teacher: dict[str, str] = {}
    for line in open(grades_path, encoding="utf-8"):
        if line.strip():
            grade = json.loads(line)
            verdicts[grade["group"]].append(bool(grade["correct_strict"]) or bool(grade["correct_relaxed"]))
            teacher[grade["group"]] = grade["teacher"]
    refused: Counter = Counter()
    rows = []
    for line in open(groups_path, encoding="utf-8"):
        if not line.strip():
            continue
        group = json.loads(line)
        identifier = str(group["id"])
        if not identifier.startswith(("train_math/", "train_math_v4/")):
            refused["not_training_split"] += 1
        elif identifier in used_ids:
            refused["in_grpo_pilot450"] += 1
        elif len(verdicts[identifier]) != 8 or any(verdicts[identifier]):
            refused["not_all_wrong"] += 1
        elif teacher.get(identifier) != "no_training_row":
            refused["teacher_row_in_a_training_mix"] += 1
        elif not math_gold_checkable(str(group["answer"]), int(config["math_answer_max_chars"])):
            refused["gold_not_checkable"] += 1
        elif CHOICE_REMNANT.search(str(group["prompt"])):
            refused["multiple_choice_remnant"] += 1
        elif wave_f.FIGURE_WORDS.search(str(group["prompt"])) or wave_f.ASY.search(str(group["prompt"])):
            refused["references_figure"] += 1
        else:
            problem = str(group["prompt"]).strip()
            rows.append({
                "row_id": identifier, "problem": problem, "raw_text": problem, "gold": str(group["answer"]).strip(),
                "answer_type": "math", "stratum": "math", "domain": "math", "cell": "b1_600_all_wrong",
                "source": "b1_600_all_wrong", "deepscaler_index": wave_f.deepscaler_index(identifier),
                "upstream": {"teacher": teacher[identifier], "rollouts_all_wrong": 8},
            })  # fmt: skip
        del group
    return rows, refused


def _local(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def candidate_texts(candidate: Mapping[str, Any]) -> list[str]:
    """Texts matched for a candidate: the source text, the rendered problem or stem, and stem with options."""
    texts = [str(candidate["raw_text"])]
    if candidate.get("answer_type") == "mcq":
        texts += [candidate["question"], candidate["question"] + "\n" + "\n".join(candidate["options"])]
    else:
        texts.append(candidate["problem"])
    return list(dict.fromkeys(text for text in texts if text.strip()))


# ---------------------------------------------------------------------------
# References (never the sealed copies)
# ---------------------------------------------------------------------------


def _row_texts(row: Mapping[str, Any]) -> list[str]:
    """User-side texts of a training or evaluation row in any of the repo's layouts."""
    texts = []
    for key in ("messages", "prompt"):
        value = row.get(key)
        if isinstance(value, str) and key == "messages":
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = None
        if isinstance(value, list):
            texts += [str(turn.get("content") or "") for turn in value if isinstance(turn, Mapping) and turn.get("role") == "user"]
        elif isinstance(value, str):
            texts.append(value)
    for key in ("problem", "question"):
        if isinstance(row.get(key), str):
            texts.append(row[key])
    return [text for text in texts if text.strip()]


def _public_texts(name: str, spec: Mapping[str, Any], root: Path) -> list[str]:
    import pandas as pd  # noqa: PLC0415

    texts: list[str] = []
    base = root / SOURCES_DIR.relative_to(REPO_ROOT) / _local(spec["repo_id"])
    for file in spec["files"]:
        path = base / file
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
        elif path.suffix == ".csv":
            frame = pd.read_csv(path)
        else:
            frame = pd.DataFrame(wave_f.read_jsonl(path))
        if spec["text"] == "mmlu":
            texts += [str(q) for q in frame["question"]]
            texts += [str(q) + "\n" + "\n".join(str(o) for o in options) for q, options in zip(frame["question"], frame["options"])]
        else:
            texts += [str(value) for value in frame[spec["text"]]]
    if not texts:
        raise ValueError(f"reference {name} holds no text")
    return texts


def load_references(config: Mapping[str, Any], root: Path = REPO_ROOT) -> tuple[dict[str, dict[str, list[str]]], set[int], dict[str, Any]]:
    """``(groups, used DeepScaleR rows, facts)`` over public benchmarks (pinned downloads), the frozen dev suite and
    screen, and every prior training set. Nothing under ``reference/`` or ``artifacts/training_mix/eval_prompts``
    is opened. Raises ``ValueError`` on a frozen request file that is not the frozen one."""
    import datasets  # noqa: PLC0415

    facts: dict[str, Any] = {}
    groups: dict[str, dict[str, list[str]]] = {group: {} for group in GROUP_ORDER}
    used: set[int] = set()

    def note(key: str, path: Path, count: int) -> None:
        entry = {"path": path.relative_to(root).as_posix(), "texts": count}
        if path.is_file():
            entry["sha256"] = wave_f.file_sha256(path)
        facts[key] = entry

    for name, spec in config["references"].items():
        groups["public_benchmark"][name] = _public_texts(name, spec, root)
        facts[f"public_benchmark:{name}"] = {"repo_id": spec["repo_id"], "revision": spec["revision"],
                                             "files": spec["files"], "texts": len(groups["public_benchmark"][name])}  # fmt: skip
    ifeval = root / wave_f.IFEVAL_FULL.relative_to(REPO_ROOT)
    groups["public_benchmark"]["IFEval-541"] = [str(row["prompt"]) for row in wave_f.read_jsonl(ifeval)]
    note("public_benchmark:IFEval-541", ifeval, len(groups["public_benchmark"]["IFEval-541"]))
    bfcl: list[str] = []
    for file in wave_f.BFCL_FILES:
        path = root / wave_f.BFCL_DIR.relative_to(REPO_ROOT) / file
        texts = wave_f._bfcl_texts(path)
        bfcl += texts
        note(f"public_benchmark:BFCL-v3/{file}", path, len(texts))
    groups["public_benchmark"]["BFCL-v3"] = bfcl

    suites = root / wave_f.SUITES_DIR.relative_to(REPO_ROOT)
    for name, (key, file) in {"dev_math": ("problem", "dev_math.jsonl"), "ifeval": ("prompt", "ifeval.jsonl")}.items():
        rows = wave_f.read_jsonl(suites / file)
        groups["dev"][f"frozen_710/{name}"] = [str(row[key]) for row in rows]
        note(f"dev:frozen_710/{name}", suites / file, len(rows))
        used |= {int(row["source_key"]) for row in rows if name == "dev_math" and "source_key" in row}
    mmlu = wave_f.read_jsonl(suites / "mmlu_pro_non_math.jsonl")
    groups["dev"]["frozen_mmlu_pro_240"] = [str(row["question"]) for row in mmlu] + [
        str(row["question"]) + "\n" + "\n".join(str(o) for o in row["options"]) for row in mmlu
    ]
    note("dev:frozen_mmlu_pro_240", suites / "mmlu_pro_non_math.jsonl", len(mmlu))
    bfcl_rows = wave_f.read_jsonl(suites / "bfcl_tool_use.jsonl")
    groups["dev"]["frozen_710/bfcl_tool_use"] = [
        " ".join(str(m.get("content") or "") for m in row["question"] if m.get("role") == "user") for row in bfcl_rows
    ]
    note("dev:frozen_710/bfcl_tool_use", suites / "bfcl_tool_use.jsonl", len(bfcl_rows))
    manifest = json.loads((root / "logs" / "22f" / "frozen_requests_710_manifest.json").read_text("utf-8"))
    for seed, seed_facts in manifest["seeds"].items():
        path = root / seed_facts["path"]
        if wave_f.file_sha256(path) != seed_facts["sha256"]:
            raise ValueError(f"{path} is not the frozen request file of seed {seed}")
        used |= {i for row in wave_f.read_jsonl(path) for i in [wave_f.deepscaler_index(str(row["id"]))] if i is not None}
    screen_path = root / wave_f.SCREEN_FILE.relative_to(REPO_ROOT)
    screen = wave_f.read_jsonl(screen_path)
    groups["dev"]["h3qat_screen_144"] = [str(item.get("problem") or item.get("question")) for item in screen] + [
        str(item["question"]) + "\n" + "\n".join(str(o) for o in item["options"]) for item in screen if item.get("options")
    ]
    used |= {int(item["key"][1]) for item in screen if item["key"][0] == "deepscaler"}
    note("dev:h3qat_screen_144", screen_path, len(screen))

    training: list[str] = []

    def take(rows: Iterable[Mapping[str, Any]]) -> int:
        count = 0
        for row in rows:
            training.extend(_row_texts(row))
            index = wave_f.deepscaler_index(str(row.get("id", "")))
            if index is not None:
                used.add(index)
            count += 1
        return count

    dataset_dirs = sorted(
        {path.parent for base in ("artifacts/sft_efficiency_20a", "artifacts/smpo_21d_arm_b") for path in (root / base).rglob("dataset_dict.json")}
        | {path.parent for mix in _training_mix_dirs(root) for path in mix.rglob("dataset_dict.json")}
    )
    for directory in dataset_dirs:
        splits = datasets.load_from_disk(str(directory))
        facts[f"train:{directory.relative_to(root).as_posix()}"] = {split: take(splits[split]) for split in splits}
    files = [root / "artifacts/sft_efficiency_20a/smpo_pairs.jsonl", root / "artifacts/wave_f/pilot_pool.jsonl",
             root / config["sources"]["b1_600_all_wrong"]["used_slice"]]  # fmt: skip
    for mix in _training_mix_dirs(root):
        files += sorted(path for path in mix.rglob("*.jsonl") if path.name in ("mix.jsonl", "heldout.jsonl", "heldout_v3.jsonl", "requests.jsonl", "mix_rows.jsonl"))
    for path in files:
        facts[f"train:{path.relative_to(root).as_posix()}"] = {"rows": _take_file(path, take), "sha256": wave_f.file_sha256(path)}
    for item in wave_f.read_jsonl(root / "artifacts/wave_f/pilot_pool.jsonl"):
        if item.get("source") == "deepscaler_unused":
            used.add(int(item["row_id"]))
    groups["train"]["prior_training_data"] = sorted({text for text in training if text.strip()})
    facts["train:distinct_user_texts"] = len(groups["train"]["prior_training_data"])
    facts["used_deepscaler_rows"] = len(used)
    return groups, used, facts


def _training_mix_dirs(root: Path) -> list[Path]:
    """Subdirectories of ``artifacts/training_mix`` except the sealed-copy folder, which is never entered."""
    base = root / wave_f.TRAINING_MIX_DIR.relative_to(REPO_ROOT)
    return sorted(path for path in base.iterdir() if path.is_dir() and path.name != "eval_prompts")


def _take_file(path: Path, take: Callable[[Iterable[Mapping[str, Any]]], int]) -> int:
    with open(path, encoding="utf-8") as handle:
        return take(json.loads(line) for line in handle if line.strip())


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def skeleton(text: str) -> tuple[str, ...]:
    """The numbers-and-operators skeleton of a normalized text: its numbers, ``\\frac``, ``\\sqrt`` and
    ``+ - * / ^ = < >`` in order."""
    return tuple(SKELETON_TOKEN.findall(normalize_prompt_text(text)))


def structural_matches(
    texts_by_candidate: Sequence[Sequence[str]], references: Sequence[str], *, min_tokens: int, min_numbers: int
) -> list[bool]:
    """Whether each candidate shares an identical skeleton of at least ``min_tokens`` tokens, ``min_numbers`` of
    them numbers, with some reference text (a reworded copy of the same problem)."""
    index: dict[tuple[str, ...], set[int]] = defaultdict(set)
    for owner, texts in enumerate(texts_by_candidate):
        for text in texts:
            key = skeleton(text)
            if len(key) >= min_tokens and sum(token[0].isdigit() for token in key) >= min_numbers:
                index[key].add(owner)
    hit = [False] * len(texts_by_candidate)
    for reference in references:
        for owner in index.get(skeleton(reference), ()):
            hit[owner] = True
    return hit


def decontaminate(
    candidates: Sequence[Mapping[str, Any]],
    groups: Mapping[str, Mapping[str, Sequence[str]]],
    used_deepscaler: set[int],
    config: Mapping[str, Any],
) -> tuple[list[Optional[dict[str, str]]], dict[str, Any]]:
    """Fail-closed decontamination. Returns, per candidate, ``None`` (kept) or the first check that removed it, and
    the report: per reference set, how many candidates match at each level (whether or not an earlier check had
    removed them) and how many it removed first. Order: a reused DeepScaleR row, then ``GROUP_ORDER``, then
    duplicates within the screened candidates (pilot before validation, in selection order)."""
    near, structural = config["near_duplicate"], config["structural"]
    texts = [candidate_texts(candidate) for candidate in candidates]
    removed: list[Optional[dict[str, str]]] = [None] * len(candidates)
    report: dict[str, Any] = {"source_row_reused": 0, "references": {}}
    for position, candidate in enumerate(candidates):
        index = candidate.get("deepscaler_index")
        if index is not None and int(index) in used_deepscaler:
            removed[position] = {"check": "source_row_reused"}
            report["source_row_reused"] += 1
    rank = {level: position for position, level in enumerate(LEVELS)}
    for group in GROUP_ORDER:
        for name, references in groups.get(group, {}).items():
            levels = wave_f.scan_references(texts, references, **near)
            shaped = structural_matches(texts, references, **structural)
            matched = dict.fromkeys(LEVELS, 0)
            first = dict.fromkeys(LEVELS, 0)
            for position, (level, shape) in enumerate(zip(levels, shaped)):
                level = level or ("structural" if shape else None)
                if level is None:
                    continue
                matched[level] += 1
                if removed[position] is None:
                    removed[position] = {"check": f"{group}:{name}", "level": level}
                    first[level] += 1
            report["references"][f"{group}:{name}"] = {
                "references": len(references), "matched_by_level": matched, "removed_first_by_level": first,
                "removed_first": sum(first.values()),
            }  # fmt: skip
    kept = wave_f.GramIndex(int(near["shingle_words"]))
    options = {key: near[key] for key in ("min_jaccard", "min_containment", "min_shingles_for_containment")}
    internal = dict.fromkeys(LEVELS, 0)
    seen_shapes: set[tuple[str, ...]] = set()
    for position in range(len(candidates)):
        if removed[position] is not None:
            continue
        levels = [level for text in texts[position] for level in kept.match(text, containment_of="smaller", **options).values()]
        shapes = {skeleton(text) for text in texts[position]}
        shapes = {s for s in shapes if len(s) >= structural["min_tokens"] and sum(t[0].isdigit() for t in s) >= structural["min_numbers"]}
        if levels or shapes & seen_shapes:
            level = min(levels, key=rank.__getitem__) if levels else "structural"
            removed[position] = {"check": "internal", "level": level}
            internal[level] += 1
            continue
        kept.add(position, texts[position])
        seen_shapes |= shapes
    report["internal"] = {**internal, "total": sum(internal.values())}
    report["removed_total"] = sum(entry is not None for entry in removed)
    return removed, report


# ---------------------------------------------------------------------------
# Selection, rows, requests
# ---------------------------------------------------------------------------


def screened_cells(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> tuple[dict[tuple[str, str], list[dict]], dict[str, Counter]]:
    """Per ``(partition, cell)`` of the registered allocation: the eligible rows of that partition in a seeded
    shuffle, cut to ``oversample`` times the quota (scarce cells keep every row). Also the eligible rows each
    partition holds per cell, future_scaled included."""
    by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
    available: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        partition = partition_of(row["raw_text"], config["partition"])
        available[partition][row["cell"]] += 1
        by_cell[(partition, row["cell"])].append({**row, "partition": partition})
    screened = {}
    for partition, strata in config["partitions"].items():
        for cell, quota in {**strata["stem"], **strata["math"]}.items():
            order = sorted(by_cell.get((partition, cell), []), key=lambda r: r["row_id"])
            random.Random(f"{config['seed']}:{partition}:{cell}").shuffle(order)
            screened[(partition, cell)] = order[: int(quota) * int(config["oversample"])]
    return screened, available


def pool_item(candidate: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """The pool row of a selected candidate: answer, provenance, eligibility flags and hashes."""
    name = candidate["source"]
    spec = config["sources"][name]
    stratum = candidate["stratum"]
    item: dict[str, Any] = {
        "id": f"wave_g/{name}/{candidate['row_id']}", "partition": candidate["partition"], "stratum": stratum,
        "domain": candidate["domain"], "source": name, "cell": candidate["cell"], "answer_type": candidate["answer_type"],
        "gold": candidate["gold"], "max_tokens": int(config["max_tokens"][stratum]),
        "provenance": {**_provenance(name, spec, candidate["row_id"]), "upstream": candidate.get("upstream", {})},
    }  # fmt: skip
    if candidate["answer_type"] == "mcq":
        item.update(question=candidate["question"], options=candidate["options"])
    else:
        item["problem"] = candidate["problem"]
    for key in ("tolerance", "gold_unit", "domain_rule"):
        if key in candidate:
            item[key] = candidate[key]
    if candidate.get("substituted_for"):
        item["substituted_for"] = candidate["substituted_for"]
    item["eligibility"] = {
        "train_split": True, "benchmark_source_excluded": True, "decontaminated": True,
        "sealed_check": candidate.get("sealed_check", "unresolved: owner must run wave_g_sealed_check.py"),
        "redistribution_cleared": False,
    }  # fmt: skip
    item["partition_bucket"] = partition_bucket(candidate["raw_text"], config["partition"]["salt"], config["partition"]["buckets"])
    item["text_sha256"] = sha256_text(candidate["raw_text"])
    content = {key: item[key] for key in ("problem", "question", "options", "gold", "answer_type", "tolerance") if key in item}
    item["item_sha256"] = sha256_text(json.dumps(content, sort_keys=True, ensure_ascii=False))
    return item


def item_request(item: Mapping[str, Any], tokenizer: Any, seed: int) -> dict[str, Any]:
    """The request row of an item in the Wave F layout, rendered by Wave F's code: ``problem`` with the boxed
    instruction as the frozen dev_math prompts, ``mcq`` as the frozen MMLU-Pro prompts; thinking on."""
    if item["answer_type"] == "mcq":
        shim = {"id": item["id"], "stratum": "knowledge", "question": item["question"], "options": item["options"]}
    else:
        shim = {"id": item["id"], "stratum": "math", "problem": item["problem"]}
    (row,) = wave_f.request_rows([shim], tokenizer, seed_base=int(seed), max_tokens=int(item["max_tokens"]))
    return row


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
    """Build both partitions, their request files, the reserve, the candidate ledger, the validation registration,
    the manifest and the decontamination report; return the manifest. Raises ``ValueError`` when a cell other than
    ``b1_600_all_wrong`` falls short of its quota (that cell is topped up from Big-Math's olympiads reserve)."""
    config = dict(config or load_config())
    loaders = dict(loaders or {})
    refused: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    stem, stem_refused = loaders.get("webinstruct_verified", load_webinstruct)(config["sources"]["webinstruct_verified"], config, root)
    big, big_refused, rate_facts = loaders.get("big_math", load_big_math)(config["sources"]["big_math"], config, root)
    hendrycks, hendrycks_refused = loaders.get("hendrycks_math_l5_train", load_hendrycks)(config["sources"]["hendrycks_math_l5_train"], config, root)
    b1, b1_refused = loaders.get("b1_600_all_wrong", load_b1_600)(config["sources"]["b1_600_all_wrong"], config, root)
    for name, found, counter in (("webinstruct_verified", stem, stem_refused), ("big_math", big, big_refused),
                                 ("hendrycks_math_l5_train", hendrycks, hendrycks_refused), ("b1_600_all_wrong", b1, b1_refused)):  # fmt: skip
        rows += found
        refused[name] = {"eligible": len(found), "refused": dict(counter)}
    groups, used, facts = references if references is not None else load_references(config, root)
    screened, available = screened_cells(rows, config)
    order = [(partition, cell) for partition in config["partitions"] for cell in
             {**config["partitions"][partition]["stem"], **config["partitions"][partition]["math"]}]  # fmt: skip
    candidates = [{**row, "id": f"wave_g/{row['source']}/{row['row_id']}"} for key in order for row in screened[key]]
    removed, report = decontaminate(candidates, groups, used, config)
    sealed_decisions = dict(sealed_decisions or {})
    for position, candidate in enumerate(candidates):
        if removed[position] is None and sealed_decisions:
            decision = sealed_decisions.get(candidate["id"], "exclude")
            if decision != "keep":
                removed[position] = {"check": "sealed", "level": "owner_check"}
            else:
                candidate["sealed_check"] = "passed (owner's wave_g_sealed_check.py)"
    survivors: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for candidate, entry in zip(candidates, removed):
        if entry is None:
            survivors[(candidate["partition"], candidate["cell"])].append(candidate)
    selected: dict[str, list[dict]] = {partition: [] for partition in config["partitions"]}
    reserve: list[dict[str, Any]] = []
    shortfall: dict[str, Any] = {}
    status: dict[str, str] = {}
    for partition, cell in order:
        quota = int({**config["partitions"][partition]["stem"], **config["partitions"][partition]["math"]}[cell])
        pool = survivors[(partition, cell)]
        chosen = pool[:quota]
        if len(chosen) < quota:
            shortfall[f"{partition}/{cell}"] = {"quota": quota, "survivors": len(pool)}
        selected[partition] += chosen
        status.update({candidate["id"]: "selected" for candidate in chosen})
        for rank, candidate in enumerate(pool[quota:]):
            reserve.append({"id": candidate["id"], "partition": partition, "cell": cell, "rank": rank})
            status[candidate["id"]] = "reserve"
    substitutions = []
    for key, gap in list(shortfall.items()):
        partition, cell = key.split("/", 1)
        if cell != "b1_600_all_wrong":
            continue
        donors = [entry for entry in reserve if entry["partition"] == partition and entry["cell"] == "big_math/olympiads"]
        needed = gap["quota"] - gap["survivors"]
        if len(donors) < needed:
            continue
        by_id = {candidate["id"]: candidate for candidate in candidates}
        for entry in donors[:needed]:
            reserve.remove(entry)
            donor = {**by_id[entry["id"]], "substituted_for": "b1_600_all_wrong"}
            selected[partition].append(donor)
            status[donor["id"]] = "selected"
            substitutions.append({"partition": partition, "id": donor["id"]})
        del shortfall[key]
    if shortfall:
        raise ValueError(f"cells short of their quota after decontamination: {shortfall}")
    if tokenizer is None:
        from evaluation.gemma4_tokenizer import load_gemma4_tokenizer  # noqa: PLC0415

        tokenizer = load_gemma4_tokenizer()
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}
    registrations: dict[str, Any] = {}
    for partition, (pool_name, request_name) in PARTITION_FILES.items():
        items = [pool_item(candidate, config) for candidate in selected[partition]]
        base = int(config["request_seed_base"][partition])
        requests = [item_request(item, tokenizer, base + index) for index, item in enumerate(items)]
        pool_body = wave_f.write_jsonl(out_dir / pool_name, items)
        request_body = wave_f.write_jsonl(out_dir / request_name, requests)
        ids = [item["id"] for item in items]
        registrations[partition] = {
            "partition": partition, "seed": config["seed"], "request_seed_base": base,
            "partition_rule": config["partition"], "allocation": config["partitions"][partition],
            "composition": dict(Counter(f"{item['stratum']}/{item['cell']}" for item in items)),
            "sources": dict(Counter(item["source"] for item in items)),
            "answer_types": dict(Counter(item["answer_type"] for item in items)),
            "protocol": config["protocol"][partition], "ids": ids,
            "ids_sha256": sha256_text("\n".join(sorted(ids))),
        }  # fmt: skip
        outputs[partition] = {
            "pool": {"path": _rel(out_dir / pool_name, root), "sha256": hashlib.sha256(pool_body).hexdigest(), "rows": len(items)},
            "requests": {"path": _rel(out_dir / request_name, root), "sha256": hashlib.sha256(request_body).hexdigest(),
                         "rows": len(requests), "prompt_tokens": sum(r["prompt_tokens"] for r in requests),
                         "max_tokens": dict(Counter(str(r["max_tokens"]) for r in requests))},
        }  # fmt: skip
    registration_body = json.dumps(registrations["validation_160"], indent=2, sort_keys=True) + "\n"
    (out_dir / "validation_160_registration.json").write_bytes(registration_body.encode("utf-8"))
    reserve_body = wave_f.write_jsonl(out_dir / "reserve.jsonl", reserve)
    ledger = [
        {"id": c["id"], "partition": c["partition"], "cell": c["cell"], "status": status.get(c["id"], "excluded"),
         **({"excluded_by": removed[i]} if removed[i] is not None else {})}
        for i, c in enumerate(candidates)
    ]  # fmt: skip
    ledger_body = wave_f.write_jsonl(out_dir / "candidates_ledger.jsonl", ledger)
    sealed_rows = [{"id": c["id"], "texts": candidate_texts(c)} for i, c in enumerate(candidates) if status.get(c["id"]) in ("selected", "reserve")]
    sealed_body = wave_f.write_jsonl(out_dir / "sealed_candidates.jsonl", sealed_rows)
    full_report = {
        "procedure": {
            "order": ["source_row_reused", *(f"{group}:<set>" for group in GROUP_ORDER), "internal", "sealed (owner, optional)"],
            "levels": list(LEVELS), "ngram_size": DEDUP_NGRAM_SIZE, "near_duplicate": config["near_duplicate"],
            "structural": config["structural"], "normalization": "data.dedup.normalize_prompt_text",
            "matched_texts": "the source text, the rendered problem (or the stem, and the stem with its options)",
            "matching_code": "wave_f_pool.scan_references / GramIndex (exact, normalized, 13-gram, shingle) + structural skeleton",
            "sealed_access": "none: no file under reference/ or artifacts/training_mix/eval_prompts is opened; public "
            "MATH-500 and AIME 2024-2026 are the Hub copies at pinned revisions",
        },  # fmt: skip
        "eligible_and_refused_by_source": refused,
        "big_math_solve_rate": rate_facts,
        "available_by_partition": {partition: dict(counter) for partition, counter in available.items()},
        "candidates_screened": len(candidates),
        "candidates_by_cell": {f"{p}/{c}": len(screened[(p, c)]) for p, c in order},
        "removed": report,
        "removed_by_check": dict(Counter(entry["check"] for entry in removed if entry)),
        "kept_screened": sum(entry is None for entry in removed),
        "selected": {partition: len(items) for partition, items in selected.items()},
        "reserve": len(reserve),
        "substitutions": substitutions,
        "existing_procedure_cross_check": wave_f.cross_check_existing_procedure(candidates, {"sealed": {}, **groups, "public_test": groups["public_benchmark"]}),
        "reference_facts": facts,
        "sealed": "unresolved: owner must run wave_g_sealed_check.py" if not sealed_decisions else "applied from the owner's decisions",
        "unresolved": [
            "a paraphrase or translation of an evaluation item that keeps neither wording nor number skeleton is not detected",
            "MMLU-Pro's upstream sources (MMLU, TheoremQA, SciBench, STEM websites) are compared only through its 12,032 test and 70 validation rows",
            "the sealed reference set has not been checked by this code (by design)",
        ],
    }  # fmt: skip
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_bytes((json.dumps(full_report, indent=2) + "\n").encode("utf-8"))
    manifest = {
        "config": _rel(CONFIG, REPO_ROOT), "config_sha256": wave_f.file_sha256(CONFIG), **outputs,
        "validation_registration": {"path": _rel(out_dir / "validation_160_registration.json", root),
                                    "sha256": sha256_text(registration_body),
                                    "ids_sha256": registrations["validation_160"]["ids_sha256"]},
        "pilot_registration": {key: registrations["pilot_180"][key] for key in ("composition", "answer_types", "ids_sha256", "seed", "request_seed_base", "protocol")},
        "validation_summary": {key: registrations["validation_160"][key] for key in ("composition", "answer_types")},
        "reserve": {"path": _rel(out_dir / "reserve.jsonl", root), "sha256": hashlib.sha256(reserve_body).hexdigest(), "rows": len(reserve)},
        "candidates_ledger": {"path": _rel(out_dir / "candidates_ledger.jsonl", root), "sha256": hashlib.sha256(ledger_body).hexdigest(), "rows": len(ledger)},
        "sealed_candidates": {"path": _rel(out_dir / "sealed_candidates.jsonl", root), "sha256": hashlib.sha256(sealed_body).hexdigest(), "rows": len(sealed_rows)},
        "decontam_report": _rel(report_file, root),
        "sealed_status": full_report["sealed"],
        "source_files": _source_hashes(config, root),
        "partition_rule": config["partition"],
    }  # fmt: skip
    (out_dir / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def _rel(path: Path, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _source_hashes(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    hashes = {}
    for name, spec in config["sources"].items():
        if "files" not in spec:
            continue
        base = root / spec["local_dir"] if "local_dir" in spec else root / SOURCES_DIR.relative_to(REPO_ROOT) / _local(spec["repo_id"])
        for file in spec["files"]:
            path = base / file
            if path.is_file():
                hashes[f"{name}:{file}"] = wave_f.file_sha256(path)
    return hashes


# ---------------------------------------------------------------------------
# Fetching and the original Big-Math cross-check
# ---------------------------------------------------------------------------


def fetch(config: Mapping[str, Any], root: Path = REPO_ROOT) -> dict[str, str]:
    """Download every pinned source and reference file not yet present; return ``{path: sha256}``."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    fetched = {}
    specs = [spec for spec in config["sources"].values() if "files" in spec and "local_dir" not in spec]
    specs += list(config["references"].values())
    for spec in specs:
        local = root / SOURCES_DIR.relative_to(REPO_ROOT) / _local(spec["repo_id"])
        for file in spec["files"]:
            path = local / file
            if not path.is_file():
                hf_hub_download(spec["repo_id"], file, repo_type="dataset", revision=spec["revision"], local_dir=str(local))
            fetched[_rel(path, root)] = wave_f.file_sha256(path)
    return fetched


def verify_bigmath_original(original: Path, pool_files: Sequence[Path]) -> dict[str, Any]:
    """For the owner after accepting the original's gate: each Big-Math item must appear in the SynthLabs original
    with the same answer, source and solve rate. Returns the mismatches (ids only)."""
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(original)
    index = {sha256_text(str(p).strip()): (str(a).strip(), str(s), float(r)) for p, a, s, r in
             zip(frame["problem"], frame["answer"], frame["source"], frame["llama8b_solve_rate"])}  # fmt: skip
    checked, mismatched = 0, []
    for path in pool_files:
        for item in wave_f.read_jsonl(path):
            if item["source"] != "big_math":
                continue
            checked += 1
            upstream = item["provenance"]["upstream"]
            found = index.get(upstream["problem_sha256"])
            expected = (item["gold"], upstream["source"], upstream["llama8b_solve_rate"])
            if found is None or found[0] != expected[0] or found[1] != expected[1] or abs(found[2] - expected[2]) > 1e-9:
                mismatched.append(item["id"])
    return {"checked": checked, "mismatched": mismatched, "original_sha256": wave_f.file_sha256(original)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download the pinned public sources and references")
    building = commands.add_parser("build", help="write both partitions, requests, reserve, ledger, manifest, report")
    building.add_argument("--sealed-decisions", help="the owner's wave_g_sealed_check.py output; unlisted ids are excluded")
    original = commands.add_parser("verify-bigmath-original", help="cross-check Big-Math items against the gated original")
    original.add_argument("--original", required=True)
    args = parser.parse_args(argv)
    config = load_config()
    if args.command == "fetch":
        print(json.dumps(fetch(config), indent=2))
        return 0
    if args.command == "verify-bigmath-original":
        files = [OUT_DIR / pool for pool, _ in PARTITION_FILES.values()]
        result = verify_bigmath_original(Path(args.original), files)
        print(json.dumps(result, indent=2))
        return 0 if not result["mismatched"] else 1
    decisions = None
    if args.sealed_decisions:
        decisions = json.loads(Path(args.sealed_decisions).read_text(encoding="utf-8"))["decisions"]
    manifest = build(sealed_decisions=decisions)
    print(json.dumps({key: manifest[key] for key in ("pilot_180", "validation_160", "pilot_registration", "validation_summary", "sealed_status")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
