"""Wave F pilot pool: math problems with verifiable answers and science multiple-choice questions with a key, from
public train splits, decontaminated against every evaluation, screen and training set the repo holds.

    python scripts/edgethink/wave_f_pool.py build      # writes the pool, its request file, manifest and report

The sources, quotas and seeds are in ``configs/edgethink/wave_f_pilot_pool.json``; the source files are the pinned
Hub revisions under ``artifacts/wave_f/sources/`` (and ``fresh_math_v4`` for DeepScaleR). A candidate is removed when
it shares a DeepScaleR row with a used row, or matches a reference set exactly, after normalization, on one
normalized word 13-gram (``data.dedup``), or as a near duplicate (word 5-gram shingles, Jaccard or containment).
The sealed MATH-500 and AIME sets are read only through ``artifacts/training_mix/eval_prompts`` by this code, as
every training mix was checked, and only counts are written; nothing is read under ``reference/``.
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

from data.dedup import (  # noqa: E402
    DEDUP_NGRAM_SIZE,
    deduplicate_against_sealed,
    normalize_prompt_text,
    word_ngrams,
)
from evaluation.parsing import answers_match, extract_boxed_answer  # noqa: E402
from evaluation.prompting import OPTION_LETTERS, math_messages, mmlu_messages  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "edgethink" / "wave_f_pilot_pool.json"
OUT_DIR = REPO_ROOT / "artifacts" / "wave_f"
POOL_FILE = OUT_DIR / "pilot_pool.jsonl"
REQUESTS_FILE = OUT_DIR / "pilot_requests.jsonl"
MANIFEST_FILE = OUT_DIR / "pilot_manifest.json"
REPORT_FILE = REPO_ROOT / "logs" / "wave_f" / "decontam_report.json"
EVAL_PROMPT_DIR = REPO_ROOT / "artifacts" / "training_mix" / "eval_prompts"
SEALED_FILES = {"MATH-500": "MATH-500.jsonl", "AIME-2024-2026": "AIME-2024-2026.jsonl"}
SUITES_DIR = REPO_ROOT / "artifacts" / "retention_suites"
MMLU_PRO_TEST = REPO_ROOT / "artifacts" / "retention_sources" / "MMLU-Pro" / "data" / "test-00000-of-00001.parquet"
IFEVAL_FULL = REPO_ROOT / "artifacts" / "retention_sources" / "IFEval" / "ifeval_input_data.jsonl"
BFCL_DIR = REPO_ROOT / "artifacts" / "retention_sources" / "Berkeley-Function-Calling-Leaderboard"
BFCL_FILES = ("BFCL_v3_simple.json", "BFCL_v3_multiple.json", "BFCL_v3_irrelevance.json")
SCREEN_FILE = REPO_ROOT / "artifacts" / "h3_qat_23" / "screen" / "screen.jsonl"
TRAINING_MIX_DIR = REPO_ROOT / "artifacts" / "training_mix"
SFT_DATASETS = ("artifacts/sft_efficiency_20a/shortest_natural_sft/dataset",
                "artifacts/sft_efficiency_20a/random_correct_sft/dataset")  # fmt: skip
# Reference groups in the order a removal is attributed to them.
GROUP_ORDER = ("sealed", "public_test", "dev", "train")
LEVELS = ("exact", "normalized", f"fuzzy_{DEDUP_NGRAM_SIZE}gram", "near_duplicate")
FIGURE_WORDS = re.compile(r"\b(?:diagram|figure|picture|graph below|table below|shown (?:below|above))\b", re.I)
ASY = re.compile(r"\[asy\]", re.I)
_DEEPSCALER_IDS = (
    re.compile(r"(?:^|[:/])dev_math-(\d+)$"),
    re.compile(r"(?:^|/)train_math(?:_v4)?/(\d+)(?:/|#|$)"),
    re.compile(r"^h3qat_screen/math/(\d+)$"),
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> bytes:
    body = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return body


def deepscaler_index(identifier: str) -> Optional[int]:
    """The DeepScaleR row a frozen, screen or training row id names, else ``None``."""
    for pattern in _DEEPSCALER_IDS:
        found = pattern.search(identifier)
        if found:
            return int(found.group(1))
    return None


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def math_gold_is_gradable(answer: str, max_chars: int) -> bool:
    """A gold answer the locked grader can confirm against itself, short enough to be a final answer."""
    answer = str(answer).strip()
    return bool(answer) and len(answer) <= max_chars and bool(answers_match(answer, answer))


def mc_item(question: str, options: Sequence[str], answer_index: int) -> Optional[dict[str, Any]]:
    """A multiple-choice item in the frozen MMLU-Pro form, or ``None`` when it cannot be posed unambiguously."""
    options = [str(option).strip() for option in options]
    question = str(question).strip()
    if not question or not 2 <= len(options) <= len(OPTION_LETTERS) or not 0 <= answer_index < len(options):
        return None
    if any(not option for option in options) or len({option.casefold() for option in options}) != len(options):
        return None
    if FIGURE_WORDS.search(question):
        return None
    return {"question": question, "options": options, "answer": OPTION_LETTERS[answer_index]}


def _choices(row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    choices = row["choices"]
    return [str(text) for text in choices["text"]], [str(label) for label in choices["label"]]


def load_candidates(name: str, spec: Mapping[str, Any], root: Path = REPO_ROOT) -> tuple[list[dict], Counter]:
    """Every usable row of one source as a candidate, and how many rows were refused and why."""
    import pandas as pd  # noqa: PLC0415

    refused: Counter = Counter()
    rows: list[dict[str, Any]] = []
    max_chars = int(json.loads(CONFIG.read_text(encoding="utf-8")).get("math_answer_max_chars", 60))
    if name == "deepscaler_unused":
        for record in read_jsonl(root / spec["local"]):
            if not math_gold_is_gradable(record["answer"], max_chars):
                refused["gold_not_gradable"] += 1
                continue
            rows.append({"row_id": str(int(record["source_index"])), "problem": str(record["prompt"]).strip(),
                         "answer": str(record["answer"]).strip(), "deepscaler_index": int(record["source_index"])})  # fmt: skip
        return rows, refused
    frames = [(file, pd.read_parquet(root / spec["local_dir"] / file)) for file in spec["files"]]
    if name == "hendrycks_math_train":
        for file, frame in frames:
            subject = file.split("/")[0]
            for index, row in enumerate(frame.to_dict(orient="records")):
                if row["level"] not in spec["levels"]:
                    refused["level"] += 1
                    continue
                if ASY.search(row["problem"]):
                    refused["asymptote_figure"] += 1
                    continue
                if str(row["solution"]).count("\\boxed") != 1:
                    refused["not_exactly_one_boxed_answer"] += 1
                    continue
                answer = extract_boxed_answer(row["solution"])
                if answer is None or not math_gold_is_gradable(answer, max_chars):
                    refused["gold_not_gradable"] += 1
                    continue
                rows.append({"row_id": f"{subject}/{index}", "problem": str(row["problem"]).strip(),
                             "answer": answer.strip(), "level": row["level"]})  # fmt: skip
        return rows, refused
    (_, frame), = frames
    for index, row in enumerate(frame.to_dict(orient="records")):
        if name == "sciq_train":
            options = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
            order = list(range(4))
            random.Random(f"sciq:{index}").shuffle(order)
            item = mc_item(row["question"], [options[i] for i in order], order.index(0))
            row_id = str(index)
        else:
            texts, labels = _choices(row)
            key = str(row["answerKey"]).strip()
            question = row["question_stem"] if name == "openbookqa_main_train" else row["question"]
            item = mc_item(question, texts, labels.index(key)) if key in labels else None
            row_id = str(row["id"])
        if item is None:
            refused["not_posable"] += 1
            continue
        rows.append({"row_id": row_id, **item})
    return rows, refused


def candidate_texts(candidate: Mapping[str, Any]) -> list[str]:
    """The texts a candidate is matched on: the problem, or the question stem and the stem with its options."""
    if "problem" in candidate:
        return [candidate["problem"]]
    return [candidate["question"], candidate["question"] + "\n" + "\n".join(candidate["options"])]


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------


def _user_text(messages: Any) -> str:
    turns = json.loads(messages) if isinstance(messages, str) else messages
    for turn in turns:
        if turn.get("role") == "user":
            return str(turn.get("content") or "")
    return ""


def _bfcl_texts(path: Path) -> list[str]:
    texts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        question = json.loads(line)["question"]
        turns = question[0] if question and isinstance(question[0], list) else question
        texts.append(" ".join(str(t.get("content") or "") for t in turns if t.get("role") == "user"))
    return texts


def load_references(root: Path = REPO_ROOT) -> tuple[dict[str, dict[str, list[str]]], set[int], dict[str, Any]]:
    """``(groups, used DeepScaleR rows, facts)``: each group maps a reference set's name to its texts. The sealed
    files are read for matching only; ``facts`` records their path, SHA-256 and size, never their text."""
    import datasets  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    facts: dict[str, Any] = {}
    groups: dict[str, dict[str, list[str]]] = {group: {} for group in GROUP_ORDER}
    used: set[int] = set()

    def note(name: str, path: Path, texts: Sequence[str]) -> None:
        facts[name] = {"path": path.relative_to(root).as_posix(), "sha256": file_sha256(path), "texts": len(texts)}

    for name, file in SEALED_FILES.items():
        path = root / EVAL_PROMPT_DIR.relative_to(REPO_ROOT) / file
        texts = [str(row["prompt"]) for row in read_jsonl(path)]
        groups["sealed"][name] = texts
        note(f"sealed:{name}", path, texts)

    mmlu = pd.read_parquet(root / MMLU_PRO_TEST.relative_to(REPO_ROOT))
    groups["public_test"]["MMLU-Pro-test-12032"] = [str(q) for q in mmlu["question"]] + [
        str(q) + "\n" + "\n".join(str(o) for o in options) for q, options in zip(mmlu["question"], mmlu["options"])
    ]
    note("public_test:MMLU-Pro-test-12032", root / MMLU_PRO_TEST.relative_to(REPO_ROOT), list(mmlu["question"]))
    ifeval_path = root / IFEVAL_FULL.relative_to(REPO_ROOT)
    groups["public_test"]["IFEval-541"] = [str(row["prompt"]) for row in read_jsonl(ifeval_path)]
    note("public_test:IFEval-541", ifeval_path, groups["public_test"]["IFEval-541"])
    bfcl = []
    for file in BFCL_FILES:
        path = root / BFCL_DIR.relative_to(REPO_ROOT) / file
        texts = _bfcl_texts(path)
        bfcl += texts
        note(f"public_test:BFCL-v3/{file}", path, texts)
    groups["public_test"]["BFCL-v3"] = bfcl

    suites = root / SUITES_DIR.relative_to(REPO_ROOT)
    dev_items = {
        "dev_math": ("problem", "dev_math.jsonl"), "mmlu_pro_non_math": ("question", "mmlu_pro_non_math.jsonl"),
        "ifeval": ("prompt", "ifeval.jsonl"),
    }  # fmt: skip
    for name, (key, file) in dev_items.items():
        rows = read_jsonl(suites / file)
        groups["dev"][f"frozen_710/{name}"] = [str(row[key]) for row in rows]
        note(f"dev:frozen_710/{name}", suites / file, groups["dev"][f"frozen_710/{name}"])
        used |= {int(row["source_key"]) for row in rows if name == "dev_math" and "source_key" in row}
    bfcl_rows = read_jsonl(suites / "bfcl_tool_use.jsonl")
    groups["dev"]["frozen_710/bfcl_tool_use"] = [
        " ".join(str(m.get("content") or "") for m in row["question"] if m.get("role") == "user") for row in bfcl_rows
    ]
    note("dev:frozen_710/bfcl_tool_use", suites / "bfcl_tool_use.jsonl", bfcl_rows)
    frozen_manifest = json.loads((root / "logs" / "22f" / "frozen_requests_710_manifest.json").read_text("utf-8"))
    for seed, seed_facts in frozen_manifest["seeds"].items():
        path = root / seed_facts["path"]
        if file_sha256(path) != seed_facts["sha256"]:
            raise ValueError(f"{path} is not the frozen request file of seed {seed}")
        used |= {index for row in read_jsonl(path) for index in [deepscaler_index(str(row["id"]))] if index is not None}
    screen_path = root / SCREEN_FILE.relative_to(REPO_ROOT)
    screen = read_jsonl(screen_path)
    groups["dev"]["h3qat_screen"] = [str(item.get("problem") or item.get("question")) for item in screen]
    used |= {int(item["key"][1]) for item in screen if item["key"][0] == "deepscaler"}
    note("dev:h3qat_screen", screen_path, screen)

    training: list[str] = []
    for relative in SFT_DATASETS:
        splits = datasets.load_from_disk(str(root / relative))
        for split in splits:
            for row in splits[split]:
                training.append(_user_text(row["messages"]))
                index = deepscaler_index(str(row["id"]))
                used |= {index} if index is not None else set()
        facts[f"train:{relative}"] = {"rows": {split: len(splits[split]) for split in splits}}
    for path in sorted((root / TRAINING_MIX_DIR.relative_to(REPO_ROOT)).glob("*/*.jsonl")):
        if path.name not in ("mix.jsonl", "heldout.jsonl", "requests.jsonl"):
            continue
        rows = read_jsonl(path)
        for row in rows:
            identifier = str(row.get("id", ""))
            index = deepscaler_index(identifier)
            used |= {index} if index is not None else set()
            if "messages" in row:
                training.append(_user_text(row["messages"]))
        facts[f"train:{path.relative_to(root).as_posix()}"] = {"rows": len(rows), "sha256": file_sha256(path)}
    groups["train"]["training_mixes_and_sft_sets"] = sorted({text for text in training if text.strip()})
    facts["train:distinct_user_texts"] = len(groups["train"]["training_mixes_and_sft_sets"])
    facts["used_deepscaler_rows"] = len(used)
    return groups, used, facts


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def shingles(text: str, size: int) -> set[tuple[str, ...]]:
    """Word ``size``-grams of the normalized text; a shorter text gives one gram of all its words."""
    return word_ngrams(text, size)


class GramIndex:
    """Exact, normalized, 13-gram and shingle lookup over a set of owned texts (an owner holds one or more)."""

    def __init__(self, shingle_words: int) -> None:
        self.shingle_words = shingle_words
        self.raw: dict[str, set[int]] = defaultdict(set)
        self.normalized: dict[str, set[int]] = defaultdict(set)
        self.grams: dict[tuple[str, ...], set[int]] = defaultdict(set)
        self.shingles: dict[tuple[str, ...], set[tuple[int, int]]] = defaultdict(set)
        self.sizes: dict[tuple[int, int], int] = {}

    def add(self, owner: int, texts: Sequence[str]) -> None:
        for variant, text in enumerate(texts):
            self.raw[text].add(owner)
            self.normalized[normalize_prompt_text(text)].add(owner)
            for gram in word_ngrams(text, DEDUP_NGRAM_SIZE):
                self.grams[gram].add(owner)
            own = shingles(text, self.shingle_words)
            self.sizes[(owner, variant)] = len(own)
            for gram in own:
                self.shingles[gram].add((owner, variant))

    def match(
        self,
        text: str,
        *,
        min_jaccard: float,
        min_containment: float,
        min_shingles_for_containment: int,
        containment_of: str = "indexed",
    ) -> dict[int, str]:
        """The strongest level at which ``text`` matches each owner it matches. Containment is the share of the
        indexed text's shingles found in ``text`` (``"indexed"``) or of the smaller of the two (``"smaller"``)."""
        found: dict[int, str] = {}
        rank = {level: position for position, level in enumerate(LEVELS)}

        def hit(owner: int, level: str) -> None:
            if owner not in found or rank[level] < rank[found[owner]]:
                found[owner] = level

        for owner in self.raw.get(text, ()):
            hit(owner, "exact")
        for owner in self.normalized.get(normalize_prompt_text(text), ()):
            hit(owner, "normalized")
        for gram in word_ngrams(text, DEDUP_NGRAM_SIZE):
            for owner in self.grams.get(gram, ()):
                hit(owner, LEVELS[2])
        theirs = shingles(text, self.shingle_words)
        overlap: Counter = Counter()
        for gram in theirs:
            for key in self.shingles.get(gram, ()):
                overlap[key] += 1
        for key, shared in overlap.items():
            mine = self.sizes[key]
            base = mine if containment_of == "indexed" else min(mine, len(theirs))
            jaccard = shared / (mine + len(theirs) - shared)
            contained = shared / base if base >= min_shingles_for_containment else 0.0
            if jaccard >= min_jaccard or contained >= min_containment:
                hit(key[0], "near_duplicate")
        return found


def scan_references(
    texts_by_candidate: Sequence[Sequence[str]],
    references: Sequence[str],
    *,
    shingle_words: int,
    min_jaccard: float,
    min_containment: float,
    min_shingles_for_containment: int,
) -> list[Optional[str]]:
    """The strongest match level (``LEVELS`` order) of each candidate against ``references``, or ``None``.

    Only the candidates are indexed, so a large reference set is scanned once in little memory. A near duplicate
    shares at least ``min_jaccard`` of the union of the two texts' word shingles, or the reference holds at least
    ``min_containment`` of the candidate's own shingles (only for candidates with ``min_shingles_for_containment``
    or more, so a few common words cannot match).
    """
    index = GramIndex(shingle_words)
    for owner, texts in enumerate(texts_by_candidate):
        index.add(owner, texts)
    rank = {level: position for position, level in enumerate(LEVELS)}
    best: list[Optional[str]] = [None] * len(texts_by_candidate)
    for reference in references:
        found = index.match(
            reference, min_jaccard=min_jaccard, min_containment=min_containment,
            min_shingles_for_containment=min_shingles_for_containment,
        )  # fmt: skip
        for owner, level in found.items():
            if best[owner] is None or rank[level] < rank[best[owner]]:
                best[owner] = level
    return best


def decontaminate(
    candidates: Sequence[Mapping[str, Any]],
    groups: Mapping[str, Mapping[str, Sequence[str]]],
    used_deepscaler: set[int],
    near: Mapping[str, Any],
) -> tuple[list[bool], dict[str, Any], list[dict[str, Any]]]:
    """Which candidates survive, the counts removed per check, and one entry per removal (ids only).

    Checks run in order: a used DeepScaleR row; then each reference group of ``GROUP_ORDER`` (first group and set
    matched wins, strongest level within it); then duplicates inside the pool, in candidate order.
    """
    texts = [candidate_texts(candidate) for candidate in candidates]
    keep = [True] * len(candidates)
    removed: list[dict[str, Any]] = []
    counts: dict[str, Any] = {"source_row_reused": 0}
    for position, candidate in enumerate(candidates):
        if candidate.get("deepscaler_index") is not None and int(candidate["deepscaler_index"]) in used_deepscaler:
            keep[position] = False
            counts["source_row_reused"] += 1
            removed.append({"id": candidate["id"], "check": "source_row_reused"})
    for group in GROUP_ORDER:
        for name, references in groups.get(group, {}).items():
            levels = scan_references(texts, references, **near)
            tally = dict.fromkeys(LEVELS, 0)
            for position, level in enumerate(levels):
                if level is not None and keep[position]:
                    keep[position] = False
                    tally[level] += 1
                    removed.append({"id": candidates[position]["id"], "check": f"{group}:{name}", "level": level})
            counts[f"{group}:{name}"] = {**tally, "total": sum(tally.values()), "references": len(references)}
    internal = dict.fromkeys(LEVELS, 0)
    rank = {level: position for position, level in enumerate(LEVELS)}
    kept = GramIndex(int(near["shingle_words"]))
    options = {key: near[key] for key in ("min_jaccard", "min_containment", "min_shingles_for_containment")}
    for position in range(len(candidates)):
        if not keep[position]:
            continue
        levels = [level for text in texts[position] for level in kept.match(text, containment_of="smaller", **options).values()]
        if levels:
            level = min(levels, key=rank.__getitem__)
            keep[position] = False
            internal[level] += 1
            removed.append({"id": candidates[position]["id"], "check": "internal", "level": level})
            continue
        kept.add(position, texts[position])
    counts["internal"] = {**internal, "total": sum(internal.values())}
    return keep, counts, removed


def cross_check_existing_procedure(
    candidates: Sequence[Mapping[str, Any]], groups: Mapping[str, Mapping[str, Sequence[str]]]
) -> dict[str, Any]:
    """``data.dedup.deduplicate_against_sealed`` over the sealed, public-test and dev sets (the procedure every
    training mix was checked with): counts per set, without the per-candidate list."""
    references = {
        f"{group}:{name}": list(texts) for group in ("sealed", "public_test", "dev") for name, texts in groups[group].items()
    }
    records = [{"prompt": text} for candidate in candidates for text in candidate_texts(candidate)]
    _, report = deduplicate_against_sealed(records, references)
    return {"records": len(records), "benchmarks": report["benchmarks"]}


# ---------------------------------------------------------------------------
# Selection, requests, build
# ---------------------------------------------------------------------------


def pool_row(name: str, spec: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    content = {key: candidate[key] for key in ("problem", "question", "options", "answer", "level") if key in candidate}
    item = {
        "id": f"wave_f/{name}/{candidate['row_id']}", "stratum": spec["stratum"], "source": name,
        "repo_id": spec["repo_id"], "revision": spec["revision"], "split": spec["split"], "row_id": candidate["row_id"],
        "licence": spec["licence"], "redistribution": spec["redistribution"],
        "f1_eligible_by_licence": not str(spec["licence"]).startswith(("cc-by-nc", "unknown")), **content,
    }  # fmt: skip
    item["text_sha256"] = sha256_text("\n".join(candidate_texts(candidate)))
    item["item_sha256"] = sha256_text(json.dumps(content, sort_keys=True, ensure_ascii=False))
    return item


def item_messages(item: Mapping[str, Any]) -> list[dict[str, str]]:
    """The user turn of an item, worded exactly as the frozen dev_math and MMLU-Pro prompts are."""
    return math_messages(item["problem"]) if item["stratum"] == "math" else mmlu_messages(item)


def request_rows(
    items: Sequence[Mapping[str, Any]], tokenizer: Any, *, seed_base: int, max_tokens: int
) -> list[dict[str, Any]]:
    """One request line per item, thinking on, rendered by the native Gemma 4 template as the frozen queue is."""
    from evaluation.generation import GenerationRequest, encode_rendered, render_prompt  # noqa: PLC0415

    rows = []
    for index, item in enumerate(items):
        prompt = render_prompt(tokenizer, GenerationRequest(id=item["id"], messages=item_messages(item), thinking=True))
        rows.append({
            "id": item["id"], "prompt": prompt, "prompt_tokens": len(encode_rendered(tokenizer, prompt)),
            "max_tokens": int(max_tokens), "seed": int(seed_base) + index, "thinking": True,
        })  # fmt: skip
    return rows


def select(
    pools: Mapping[str, Sequence[Mapping[str, Any]]], quotas: Mapping[str, int], seed: int, oversample: int
) -> dict[str, list[dict[str, Any]]]:
    """A seeded shuffle of each source's rows, cut to ``oversample`` times its quota: the rows decontaminated."""
    chosen = {}
    for name, rows in pools.items():
        order = list(rows)
        random.Random(f"{seed}:{name}").shuffle(order)
        chosen[name] = [dict(row) for row in order[: int(quotas[name]) * int(oversample)]]
    return chosen


def build(
    root: Path = REPO_ROOT,
    *,
    loader: Callable[..., tuple[list[dict], Counter]] = load_candidates,
    references: Optional[tuple[dict, set, dict]] = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Build the pool, its request file, manifest and decontamination report; return the manifest."""
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    sources = config["sources"]
    pools, refused = {}, {}
    for name, spec in sources.items():
        pools[name], refused[name] = loader(name, spec, root)
    groups, used, facts = references if references is not None else load_references(root)
    reused_before_sampling = {}
    for name, rows in pools.items():
        unused = [row for row in rows if row.get("deepscaler_index") is None or int(row["deepscaler_index"]) not in used]
        reused_before_sampling[name] = len(rows) - len(unused)
        pools[name] = unused
    supersets = select(pools, {name: spec["quota"] for name, spec in sources.items()}, config["seed"], config["oversample"])
    candidates = []
    for name, rows in supersets.items():
        candidates += [{**row, "id": f"wave_f/{name}/{row['row_id']}", "source": name} for row in rows]
    keep, counts, removed = decontaminate(candidates, groups, used, config["near_duplicate"])
    pool: list[dict[str, Any]] = []
    shortfall = {}
    for name, spec in sources.items():
        survivors = [c for c, ok in zip(candidates, keep) if ok and c["source"] == name]
        if len(survivors) < int(spec["quota"]):
            shortfall[name] = {"quota": spec["quota"], "survivors": len(survivors)}
        pool += [pool_row(name, spec, candidate) for candidate in survivors[: int(spec["quota"])]]
    if shortfall:
        raise ValueError(f"sources short of their quota after decontamination: {shortfall}")
    if tokenizer is None:
        from evaluation.gemma4_tokenizer import load_gemma4_tokenizer  # noqa: PLC0415

        tokenizer = load_gemma4_tokenizer()
    requests = request_rows(pool, tokenizer, seed_base=config["request_seed_base"], max_tokens=config["max_tokens"])
    pool_body = write_jsonl(root / POOL_FILE.relative_to(REPO_ROOT), pool)
    request_body = write_jsonl(root / REQUESTS_FILE.relative_to(REPO_ROOT), requests)
    report = {
        "procedure": {
            "order": ["source_row_reused", *(f"{group}:<set>" for group in GROUP_ORDER), "internal"],
            "levels": list(LEVELS), "ngram_size": DEDUP_NGRAM_SIZE, "near_duplicate": config["near_duplicate"],
            "normalization": "data.dedup.normalize_prompt_text",
            "matched_texts": "math: the problem; multiple choice: the stem, and the stem with its options",
            "sealed_access": "MATH-500 and AIME 2024-2026 read by code from artifacts/training_mix/eval_prompts "
            "(outside reference/), counts only; nothing under reference/ is read",
        },  # fmt: skip
        "candidates_screened": len(candidates),
        "candidates_by_source": {name: len(rows) for name, rows in supersets.items()},
        "rows_by_source_before_sampling": {name: len(rows) for name, rows in pools.items()},
        "refused_before_sampling": {name: dict(counter) for name, counter in refused.items()},
        "source_row_reused_before_sampling": reused_before_sampling,
        "removed": counts,
        "removed_total": len(removed),
        "kept_screened": sum(keep),
        "removed_by_source": dict(Counter(entry["id"].split("/")[1] for entry in removed)),
        "existing_procedure_cross_check": cross_check_existing_procedure(candidates, groups),
        "reference_facts": facts,
        "removed_ids": removed,
        "unresolved": [
            "paraphrase or translation of an evaluation item is not detected by any of these checks",
            "MMLU-Pro draws on MMLU test, STEM websites, TheoremQA and SciBench; only its 12,032 test rows were "
            "compared, not those upstream sources",
        ],
    }  # fmt: skip
    report_path = root / REPORT_FILE.relative_to(REPO_ROOT)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "config": CONFIG.relative_to(REPO_ROOT).as_posix(), "config_sha256": file_sha256(CONFIG),
        "pool": {"path": POOL_FILE.relative_to(REPO_ROOT).as_posix(), "sha256": hashlib.sha256(pool_body).hexdigest(),
                 "rows": len(pool)},
        "requests": {"path": REQUESTS_FILE.relative_to(REPO_ROOT).as_posix(),
                     "sha256": hashlib.sha256(request_body).hexdigest(), "rows": len(requests),
                     "prompt_tokens": sum(row["prompt_tokens"] for row in requests)},
        "composition": {f"{item['stratum']}/{item['source']}": 0 for item in pool},
        "decontam_report": REPORT_FILE.relative_to(REPO_ROOT).as_posix(),
        "removed_total": len(removed), "candidates_screened": len(candidates),
    }  # fmt: skip
    for item in pool:
        manifest["composition"][f"{item['stratum']}/{item['source']}"] += 1
    manifest_path = root / MANIFEST_FILE.relative_to(REPO_ROOT)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="write the pool, its requests, manifest and decontamination report")
    parser.parse_args(argv)
    print(json.dumps(build(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
