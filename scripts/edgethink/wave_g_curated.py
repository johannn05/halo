"""Wave G-Curated: a supervised G1 dataset of existing, verified worked solutions plus retention replay.

    python scripts/edgethink/wave_g_curated.py fetch-generations   # OpenR1 'generations' column, needed rows only
    python scripts/edgethink/wave_g_curated.py prepare             # candidates, checks, decontamination, verify items
    python scripts/edgethink/wave_g_teacher.py --items artifacts/wave_g_curated/work/verify_items.jsonl \
        --out-dir logs/wave_g_curated/verify --cap-usd 0.34 --max-tokens 3000 --launch
    python scripts/edgethink/wave_g_curated.py build [--steps N]   # grade, select, build-g1, audit, manifest

Math targets are DeepSeek-R1 traces of OpenR1-Math-220k (Math-Verify-checked upstream, complete, stop) whose own
conclusion this code extracts and verifies against the gold with the locked grader; STEM targets are
Nemotron-Science-v1 GPT-OSS-120B solutions whose single-model gold an independent Baseten solve confirms (gold never
sent) and which reach that gold themselves. Baseten text grades golds only and never enters a row. Every row is
rendered with the pinned training template and checked (one model header, one closed thought channel, round trip,
supervised tokens under the cap). Student trajectories are never read.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import wave_f_pool as wave_f  # noqa: E402
import wave_g2_pool as pool2  # noqa: E402
import wave_g_candidates as candidates_policy  # noqa: E402
import wave_g_pool as wave_g  # noqa: E402
import wave_g_verify as verify  # noqa: E402
from evaluation.gemma4_tokenizer import (  # noqa: E402
    BOS,
    CHANNEL_END,
    CHANNEL_START,
    EOS,
    MODEL_TURN_PREFIX,
    THOUGHT_PREFIX,
    TURN_END,
    TURN_START,
    compile_chat_template,
)
from evaluation.parsing import compute_degenerate_loop_rate, parse_gemma4_thinking  # noqa: E402
from evaluation.prompting import MATH_ANSWER_INSTRUCTION, math_messages  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "edgethink" / "wave_g_curated.json"
OUT = REPO_ROOT / "artifacts" / "wave_g_curated"
WORK = OUT / "work"
LOGS = REPO_ROOT / "logs" / "wave_g_curated"
GENERATIONS_FILE = OUT / "sources" / "openr1_r1_generations.jsonl.gz"
GENERATIONS_MANIFEST = OUT / "sources" / "openr1_r1_generations_manifest.json"
CANDIDATES_FILE = WORK / "candidates.jsonl"
VERIFY_ITEMS = WORK / "verify_items.jsonl"
VERIFY_DIR = LOGS / "verify"
VERIFY_DIRS = (VERIFY_DIR, LOGS / "verify_batch2")
PILOT2_SCREEN = REPO_ROOT / "logs" / "wave_g2" / "gold_screen_grades.json"
PILOT2_ITEMS = REPO_ROOT / "artifacts" / "wave_g2" / "pilot2_candidates.jsonl"
PILOT2_SCORE = REPO_ROOT / "logs" / "wave_g2" / "student_score.json"
VALIDATION_V2 = REPO_ROOT / "artifacts" / "wave_g2" / "validation_160_v2.jsonl"
REPLAY_SOURCE = REPO_ROOT / "artifacts" / "sft_efficiency_20a" / "shortest_natural_sft" / "dataset"
G0_GROUPS_FILE = REPO_ROOT / "artifacts" / "grpo_round1_b1_step600_notrunc" / "groups.jsonl"
G0_MATH_SUFFIX = f"\n\n{MATH_ANSWER_INSTRUCTION}"
G0_V4_DATASET_SHA256 = "269352d4e46387a52642424ec277e9c78859cff5ac8439a6ea1ce0a91b5f3143"
G0_V4_EXPECTED_SHA256 = {
    "training_rows": "ed685ff5fc03734549237c6a065e4bf0cea984e2ce21955dfe145db4045f1023",
    "id_text_map": "b0702dabc4d4f019e98649851196c1e14011290ed398038041178cffdbc13887",
    "dataset_rows": "9b10f166f292763a1e81a6034dff5fad9c0b3c10190d136740c883963ce95a1b",
    "groups": "6b8b6eaf33cfd377d4ca0f30fbf68c4548226a5b68016fa1e87ca0e17b861758",
}
ROW_PREFIX = "wave_g_curated"
CONTROL_MARKERS = (CHANNEL_START, CHANNEL_END, TURN_START, TURN_END, BOS, EOS, "<|think|>", "<|tool_call>",
                   "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|tool>", "<tool|>", '<|"|>')  # fmt: skip
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
ANSWER_LINE = re.compile(r"(?im)^[\s#>*_]*(?:final\s+)?answer[\s*_]*[:：.]?[\s*_]*(.+?)\s*$")
ANSWER_IS = re.compile(r"(?i)\bthe (?:final )?answer is[:\s]*(.+?)\s*(?:\.\s*)?$", re.M)
LEAK_SHINGLE_WORDS = 20
LEAK_QUESTION_CORE_WORDS = 12
LATEX_WORDS = frozenset("frac dfrac tfrac text mathrm mathbf mathit operatorname times cdot cdots ldots dots left right "
                        "sqrt boxed approx quad qquad begin end array aligned align displaystyle mbox textbf hline "
                        "rightarrow leftarrow longrightarrow implies equiv sum prod int lim log exp sin cos tan "
                        "alpha beta gamma delta epsilon varepsilon theta lambda sigma omega rho tau nu kappa "
                        "infty partial nabla circ prime overline underline hat bar vec tilde mathrm "
                        # function words: a restated question drops or keeps them freely
                        "the and for that with this are was were its from into than then has have had not but "
                        "which what each per all any one two our can will would should may must also".split())  # fmt: skip


class Reject(Exception):
    """A candidate fails a check; ``reason`` names it."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def salted(salt: str, key: str) -> str:
    return hashlib.sha256(f"{salt}{key}".encode("utf-8")).hexdigest()


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


# ---------------------------------------------------------------------------
# Targets: split, conclusion, checks
# ---------------------------------------------------------------------------


def split_r1_trace(text: str) -> tuple[str, str]:
    """``(thought, answer)`` of a DeepSeek-R1 generation: the text between its single ``<think>`` (at the start) and
    single ``</think>``, and the text after it, both stripped. Raises ``Reject``."""
    body = str(text).strip()
    if body.count("<think>") != 1 or body.count("</think>") != 1 or not body.startswith("<think>"):
        raise Reject("r1_not_one_think_block")
    thought, answer = body[len("<think>") :].split("</think>", 1)
    thought, answer = thought.strip(), answer.strip()
    if not thought:
        raise Reject("empty_thought")
    if not answer:
        raise Reject("empty_answer")
    return thought, answer


def _clean_conclusion(text: str) -> str:
    previous = None
    while text != previous:
        previous = text
        text = text.strip().strip("*").rstrip(".").strip()
        if len(text) > 1 and text.startswith("$") and text.endswith("$"):
            text = text[1:-1]
        text = re.sub(r"^\\\(|\\\)$", "", text)
    return text.strip()


def extract_conclusion(text: str, max_chars: int = 60) -> Optional[str]:
    """The explicit final conclusion a solution states: its last ``\\boxed{}``; else its last ``Answer: X`` line;
    else its last ``the answer is X``. ``None`` when none is found or it is longer than ``max_chars``."""
    boxed = pool2.boxed_contents(text)
    if boxed:
        found = boxed[-1]
    else:
        lines = ANSWER_LINE.findall(text)
        found = lines[-1] if lines else None
        if found is None:
            stated = ANSWER_IS.findall(text)
            found = stated[-1] if stated else None
    if found is None:
        return None
    found = _clean_conclusion(found)
    return found if found and len(found) <= max_chars else None


def with_boxed_answer(answer: str, conclusion: str) -> tuple[str, bool]:
    """``answer`` unchanged when it already boxes something; else with ``The final answer is $\\boxed{X}$.``
    appended, ``X`` the solution's own verified conclusion. Returns ``(answer, appended)``."""
    if pool2.boxed_contents(answer):
        return answer, False
    return f"{answer.rstrip()}\n\nThe final answer is $\\boxed{{{conclusion}}}$.", True


def completion_text(thought: str, answer: str) -> str:
    """The model turn's body as the training template writes it (before ``<turn|>``)."""
    return f"{THOUGHT_PREFIX}{thought}{CHANNEL_END}{answer}"


def surface_reasons(thought: str, answer: str) -> list[str]:
    """Text-level rejections shared by every source: control tokens, CJK, a degenerate loop."""
    reasons = []
    whole = thought + "\n" + answer
    if any(marker in whole for marker in CONTROL_MARKERS):
        reasons.append("control_token_in_text")
    if CJK.search(whole):
        reasons.append("non_english_text")
    if compute_degenerate_loop_rate([whole])["degenerate_loop_rate"] > 0:
        reasons.append("degenerate_loop")
    return reasons


def all_boxed_agree(item: Mapping[str, Any], text: str) -> bool:
    """Whether every distinct ``\\boxed{}`` value in ``text`` verifies against the item's gold (math: locked grader;
    numeric: verifier v2), so no boxed value contradicts the final answer. ``False`` when nothing is boxed."""
    values = list(dict.fromkeys(value for value in pool2.boxed_contents(text) if value.strip()))
    if not values:
        return False
    grade = verify.verify_answer_v1 if item["answer_type"] == "math" else verify.verify_answer_v2
    return all(grade(item, completion_text("x", "\\boxed{" + value + "}"))["correct"] for value in values)


def math_target(item: Mapping[str, Any], thought: str, answer: str, max_chars: int = 60) -> tuple[str, str, dict]:
    """The checked math target: ``(thought, answer, facts)``. The conclusion is read from the answer (then the whole
    solution), verified against the gold with the locked grader on the exact completion; contradictory boxed
    answers anywhere in the target are refused. Raises ``Reject``."""
    reasons = surface_reasons(thought, answer)
    if reasons:
        raise Reject(reasons[0])
    conclusion = extract_conclusion(answer, max_chars) or extract_conclusion(thought + "\n" + answer, max_chars)
    if conclusion is None:
        raise Reject("no_explicit_conclusion")
    answer, appended = with_boxed_answer(answer, conclusion)
    item = {**item, "answer_type": "math"}
    result = verify.verify_answer(item, completion_text(thought, answer))
    if not result["correct"]:
        raise Reject("conclusion_not_verified")
    if not all_boxed_agree(item, thought + "\n" + answer):
        raise Reject("contradictory_final_answers")
    return thought, answer, {"conclusion": conclusion, "boxed_appended": appended, "verified": result["reason"],
                             "extracted": result["extracted"]}  # fmt: skip


def stem_target(item: Mapping[str, Any], thought: str, answer: str) -> tuple[str, str, dict]:
    """The checked STEM target: the solution must give exactly one final answer equal to the gold under verifier v2,
    carry the gold's unit (numeric), and reach the gold's value in its own reasoning. Raises ``Reject``."""
    thought, answer = thought.strip(), answer.strip()
    if not thought:
        raise Reject("empty_thought")
    if not answer:
        raise Reject("empty_answer")
    reasons = surface_reasons(thought, answer)
    if reasons:
        raise Reject(reasons[0])
    appended = False
    if item["answer_type"] == "mcq":
        letters = {m.group(1) for pattern in pool2.KEY_PATTERNS for m in pattern.finditer(answer)}
        if len(letters) > 1:
            raise Reject("contradictory_final_answers")
        if not pool2.boxed_contents(answer):
            answer, appended = with_boxed_answer(answer, item["gold"])
        keyed = item["options"][ord(item["gold"]) - ord("A")]
        if not pool2.number_in_text(keyed, thought):
            raise Reject("answer_not_reached_in_reasoning")
    else:
        if not verify.verify_answer_v2(item, completion_text(thought, answer))["correct"]:
            raise Reject("solution_answer_not_gold")
        if not all_boxed_agree(item, thought + "\n" + answer):
            raise Reject("contradictory_final_answers")
        unit = str(item.get("gold_unit") or "")
        if unit and not unit.startswith("%") and not verify._unit_present_v2(item, answer):
            if verify._unit_key(unit) not in verify._unit_key(verify._clean(answer)):
                raise Reject("unit_inconsistent")
        if not pool2.number_in_text(str(item["gold"]), thought):
            raise Reject("answer_not_reached_in_reasoning")
    result = verify.verify_answer_v2(item, completion_text(thought, answer))
    if not result["correct"]:
        raise Reject("solution_answer_not_gold")
    return thought, answer, {"boxed_appended": appended, "verified": result["reason"], "extracted": result["extracted"]}


# ---------------------------------------------------------------------------
# Rows and the format check
# ---------------------------------------------------------------------------


def user_problem(item: Mapping[str, Any]) -> str:
    """The question as posed: the problem, or an MCQ stem with its options lettered ``A. ...`` (the pool form)."""
    if item["answer_type"] == "mcq":
        lines = [f"{wave_f.OPTION_LETTERS[i]}. {option}" for i, option in enumerate(item["options"])]
        return item["question"].strip() + "\n\n" + "\n".join(lines)
    return str(item["problem"]).strip()


def conversation_row(row_id: str, item: Mapping[str, Any], thought: str, answer: str, extra: Mapping[str, Any]) -> dict:
    """A thinking-on conversation row: the project's boxed-answer user turn, the solution's reasoning as
    ``reasoning_content`` (the thought channel) and its answer as ``content``."""
    messages = [*math_messages(user_problem(item)),
                {"role": "assistant", "content": answer, "reasoning_content": thought}]  # fmt: skip
    return {"id": row_id, "thinking": True, "messages": messages, "tools": None, **dict(extra)}


def stored_form(row: Mapping[str, Any]) -> dict[str, Any]:
    import finalize_training_mix as finalize  # noqa: PLC0415 - loads the tokenizer module

    return finalize.to_halo_row(row)


def format_reasons(stored: Mapping[str, Any], template: str) -> list[str]:
    """Structure of the stored row as the pinned template renders it: one model header, a model turn opening with
    the thought channel, one channel open and close, one ``<turn|>`` at its end, and the rendered thought and answer
    parsing back to exactly the row's ``reasoning_content`` and ``content``."""
    messages = json.loads(stored["messages"])
    text = compile_chat_template(template).render(messages=messages, tools=None, add_generation_prompt=False,
                                                  bos_token=BOS, eos_token=EOS)  # fmt: skip
    reasons = []
    if text.count(MODEL_TURN_PREFIX) != 1:
        return ["not_one_model_header"]
    turn = text.split(MODEL_TURN_PREFIX, 1)[1]
    if not turn.startswith(THOUGHT_PREFIX):
        reasons.append("model_turn_without_thought_channel")
    if turn.count(CHANNEL_START) != 1 or turn.count(CHANNEL_END) != 1:
        reasons.append("not_one_thought_channel")
    body = turn.rstrip("\n")
    if body.count(TURN_END) != 1 or not body.endswith(TURN_END):
        reasons.append("model_turn_not_ending_on_turn_token")
    if EOS in turn:
        reasons.append("eos_in_model_turn")
    parsed = parse_gemma4_thinking(body[: -len(TURN_END)] if body.endswith(TURN_END) else body)
    assistant = messages[-1]
    if not parsed.compliant or parsed.thought != assistant.get("reasoning_content") or parsed.answer_text != assistant["content"]:
        reasons.append("render_parse_round_trip_differs")
    return reasons


def rendered_model_turn(stored: Mapping[str, Any], template: str) -> str:
    messages = json.loads(stored["messages"])
    text = compile_chat_template(template).render(messages=messages, tools=None, add_generation_prompt=False,
                                                  bos_token=BOS, eos_token=EOS)  # fmt: skip
    return MODEL_TURN_PREFIX + text.split(MODEL_TURN_PREFIX, 1)[1]


def finish_row(row: dict[str, Any], measure: Callable, template: str, cap: int, max_rendered: int) -> dict[str, Any]:
    """Render, check and count one conversation row; returns it with ``tokens``. Raises ``Reject``."""
    stored = stored_form(row)
    reasons = format_reasons(stored, template)
    if reasons:
        raise Reject(reasons[0])
    rendered, supervised = measure(stored)
    if supervised > cap:
        raise Reject("over_token_cap")
    if rendered > max_rendered:
        raise Reject("over_max_length")
    return {**row, "tokens": {"rendered": rendered, "supervised": supervised}}


# ---------------------------------------------------------------------------
# Math candidates
# ---------------------------------------------------------------------------


def math_base_candidates(config: Mapping[str, Any], root: Path = REPO_ROOT) -> tuple[list[dict], Counter]:
    """OpenR1 rows passing Pilot 2's source filters, outside the validation buckets and not proof problems."""
    pool_config = pool2.load_config()
    rows, refused = pool2.load_openr1(pool_config["sources"]["openr1_math"], pool_config, root)
    refused = Counter({f"source_filter:{k}": v for k, v in refused.items()})
    proof = re.compile(config["math"]["proof_pattern"], re.I)
    kept = []
    for row in rows:
        part = wave_g.partition_of(row["raw_text"], pool_config["partition"])
        if part in config["partition_use"]["excluded_ranges"]:
            refused["validation_partition"] += 1
            continue
        if proof.search(row["problem"]):
            refused["proof_component"] += 1
            continue
        kept.append({**row, "partition_range": part})
    return kept, refused


def _row_groups(metadata: Any) -> list[tuple[int, int]]:
    spans, start = [], 0
    for index in range(metadata.num_row_groups):
        rows = metadata.row_group(index).num_rows
        spans.append((start, start + rows))
        start += rows
    return spans


def fetch_generations(config: Mapping[str, Any], root: Path = REPO_ROOT) -> dict[str, Any]:
    """Read only the ``uuid`` and ``generations`` columns, only of row groups holding an eligible candidate, from
    the pinned revision; keep only the verified-complete generations of eligible rows. Writes a gzip JSONL and a
    manifest (bytes read, upstream LFS hashes)."""
    import pyarrow.parquet as pq  # noqa: PLC0415
    from huggingface_hub import HfApi, HfFileSystem  # noqa: PLC0415

    spec = pool2.load_config()["sources"]["openr1_math"]
    candidates, _ = math_base_candidates(config, root)
    wanted: dict[int, dict[int, dict]] = defaultdict(dict)
    for row in candidates:
        wanted[int(row["upstream"]["shard"])][int(row["upstream"]["row_in_shard"])] = row
    fs, api = HfFileSystem(), HfApi()
    bytes_read, groups_read, kept = 0, 0, 0
    GENERATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(GENERATIONS_FILE, "wt", encoding="utf-8") as sink:
        for shard in sorted(wanted):
            remote = f"datasets/{spec['repo_id']}@{spec['revision']}/{spec['files'][shard]}"
            with fs.open(remote, "rb", block_size=16 * 2**20) as handle:
                parquet = pq.ParquetFile(handle)
                spans = _row_groups(parquet.metadata)
                names = [parquet.metadata.row_group(0).column(i).path_in_schema for i in range(parquet.metadata.row_group(0).num_columns)]
                for group, (lo, hi) in enumerate(spans):
                    rows_here = [r for r in wanted[shard] if lo <= r < hi]
                    if not rows_here:
                        continue
                    meta = parquet.metadata.row_group(group)
                    bytes_read += sum(meta.column(i).total_compressed_size for i, n in enumerate(names)
                                      if n.startswith("generations") or n == "uuid")  # fmt: skip
                    groups_read += 1
                    table = parquet.read_row_group(group, columns=["uuid", "generations"]).to_pylist()
                    for position in rows_here:
                        record = table[position - lo]
                        candidate = wanted[shard][position]
                        if record["uuid"] != candidate["row_id"]:
                            raise ValueError(f"shard {shard} row {position}: uuid {record['uuid']} != {candidate['row_id']}")
                        indices = candidate["reference_solution"]["verified_model_traces"]["indices"]
                        sink.write(json.dumps({"uuid": record["uuid"], "shard": shard, "row_in_shard": position,
                                               "generations": {str(i): record["generations"][i] for i in indices}},
                                              ensure_ascii=False) + "\n")  # fmt: skip
                        kept += 1
    infos = api.get_paths_info(spec["repo_id"], spec["files"], repo_type="dataset", revision=spec["revision"])
    manifest = {
        "repo_id": spec["repo_id"], "revision": spec["revision"], "columns": ["uuid", "generations"],
        "row_groups_read": groups_read, "compressed_column_bytes_read": bytes_read, "rows_kept": kept,
        "kept": "only generations whose index is Math-Verify-correct, reasoning-complete and finished with stop",
        "local": _rel(GENERATIONS_FILE), "local_sha256": wave_f.file_sha256(GENERATIONS_FILE),
        "upstream_lfs_sha256": {info.path: info.lfs.sha256 for info in infos if info.lfs},
    }  # fmt: skip
    GENERATIONS_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def read_generations(path: Path = GENERATIONS_FILE) -> dict[str, dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return {row["uuid"]: row["generations"] for row in map(json.loads, handle)}


def _math_item(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {"id": candidate["id"], "answer_type": "math", "gold": candidate["gold"], "problem": candidate["problem"],
            "stratum": "math"}  # fmt: skip


def _math_meta(candidate: Mapping[str, Any], spec: Mapping[str, Any], worked: Mapping[str, Any]) -> dict[str, Any]:
    upstream = candidate["upstream"]
    return {
        "component": "math", "domain": "math", "cell": candidate["cell"], "raw_text": candidate["raw_text"],
        "reference_answer": candidate["gold"],
        "source": f"worked:{worked['model']} via {spec['repo_id']}@{spec['revision'][:8]}; problem: AI-MO/NuminaMath-1.5 ({upstream['source']})",
        "provenance": {
            "repo_id": spec["repo_id"], "revision": spec["revision"], "config": spec["config"], "split": spec["split"],
            "row_identity": {**candidate["row_identity"], **worked.get("identity", {})},
            "upstream_origin": spec["upstream"], "problem_source": upstream["source"],
            "worked_solution": dict(worked), "licence": spec["licence"],
            "attribution": spec["attribution"], "api_generated_target": False,
            "r1_pass_fraction": upstream["r1_pass_fraction"],
        },
    }  # fmt: skip


def math_rows(
    candidates: Sequence[Mapping[str, Any]], generations: Mapping[str, Mapping[str, str]], config: Mapping[str, Any],
    measure: Callable, template: str,
) -> tuple[list[dict], list[dict], Counter, Counter]:  # fmt: skip
    """``(r1_rows, human_rows, r1_rejections, human_rejections)``: per problem the shortest valid R1 trace, and the
    quarantined human-solution row built the same way."""
    spec = pool2.load_config()["sources"]["openr1_math"]
    caps = config["caps"]
    cap, max_chars = int(caps["math_supervised_tokens"]), int(caps["conclusion_max_chars"])
    bound = cap * int(caps["prefilter_chars_per_token_bound"])
    r1_rows, human_rows, r1_refused, human_refused = [], [], Counter(), Counter()
    for candidate in candidates:
        candidate = {**candidate, "id": f"{ROW_PREFIX}/openr1_math/{candidate['row_id']}"}
        item = _math_item(candidate)
        best, reasons = None, []
        for index, text in sorted((generations.get(candidate["row_id"]) or {}).items(), key=lambda kv: len(kv[1])):
            try:
                if len(text) > bound:
                    raise Reject("over_token_cap")
                thought, answer = split_r1_trace(text)
                thought, answer, facts = math_target(item, thought, answer, max_chars)
                worked = {"model": "DeepSeek-R1", "field": "generations", "index": int(index),
                          "text_sha256": wave_g.sha256_text(text), "split": "thought = text inside <think>...</think>; "
                          "answer = text after </think>; both stripped", **facts,
                          "identity": {"generation_index": int(index)}}  # fmt: skip
                row = conversation_row(candidate["id"], item, thought, answer, _math_meta(candidate, spec, worked))
                row = finish_row(row, measure, template, cap, int(caps["max_rendered_tokens"]))
            except Reject as error:
                reasons.append(error.reason)
                continue
            best = row
            break  # generations are tried shortest first
        if best is None:
            r1_refused[reasons[0] if reasons else "no_verified_generation_downloaded"] += 1
        else:
            r1_rows.append(best)
        human = candidate["reference_solution"]["text"]
        try:
            if len(human) > bound:
                raise Reject("over_token_cap")
            reasons = surface_reasons(human, "")
            if reasons:
                raise Reject(reasons[0])
            conclusion = extract_conclusion(human, max_chars)
            if conclusion is None:
                raise Reject("no_explicit_conclusion")
            answer = f"The final answer is $\\boxed{{{conclusion}}}$."
            thought, answer, facts = math_target(item, human.strip(), answer, max_chars)
            worked = {"model": None, "field": "solution", "origin": "NuminaMath-1.5 human solution (scraped/translated)",
                      "text_sha256": wave_g.sha256_text(human), "split": "thought = the whole solution text, stripped; "
                      "answer = 'The final answer is $\\boxed{X}$.' with X the conclusion the solution states", **facts}  # fmt: skip
            meta = _math_meta(candidate, spec, worked)
            meta["source"] = f"worked:NuminaMath-1.5 human solution via {spec['repo_id']}@{spec['revision'][:8]}"
            row = conversation_row(f"{ROW_PREFIX}/openr1_math_human/{candidate['row_id']}", item, thought, answer, meta)
            human_rows.append(finish_row(row, measure, template, cap, int(caps["max_rendered_tokens"])))
        except Reject as error:
            human_refused[error.reason] += 1
    return r1_rows, human_rows, r1_refused, human_refused


# ---------------------------------------------------------------------------
# STEM candidates
# ---------------------------------------------------------------------------


def _stem_item(candidate: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The item a STEM candidate is posed and graded as: MCQ rows keep their options (the worked solution names
    them, so a converted open-ended form would not match it); RQA rows are numeric."""
    base = {"id": candidate["id"], "stratum": "stem", "domain": candidate["domain"], "max_tokens": 4096}
    if candidate["source"] == "nemotron_science_rqa":
        return {**base, "answer_type": "numeric", "problem": candidate["problem"], "gold": candidate["gold"],
                "tolerance": candidate["tolerance"], "gold_unit": candidate["gold_unit"]}  # fmt: skip
    if candidate["answer_type"] == "mcq":
        question, options, gold = candidate["question"], candidate["options"], candidate["gold"]
    else:
        converted = candidate["converted_from_mcq"]
        made = wave_f.mc_item(candidate["problem"], converted["options"], ord(converted["key"]) - ord("A"))
        if made is None:
            return None
        question, options, gold = made["question"], made["options"], made["answer"]
    return {**base, "answer_type": "mcq", "question": question, "options": list(options), "gold": gold}


def stem_rows(config: Mapping[str, Any], measure: Callable, template: str,
              root: Path = REPO_ROOT) -> tuple[list[dict], Counter]:  # fmt: skip
    """Every Nemotron-Science sample row passing Pilot 2's source filters, outside the validation buckets, in the
    mix's domains, with a checked GPT-OSS-120B target under the STEM cap. Golds are not yet confirmed here."""
    pool_config = pool2.load_config()
    caps = config["caps"]
    cap = int(caps["stem_supervised_tokens"])
    rows, refused = [], Counter()
    seen: set[str] = set()
    for name, build_one in (("nemotron_science_rqa", pool2.nemotron_rqa_candidate),
                            ("nemotron_science_mcq", pool2.nemotron_mcq_candidate)):  # fmt: skip
        spec = pool_config["sources"][name]
        for record in pool2._sample_rows(spec, root):
            candidate, reason = build_one(record, spec, pool_config)
            if candidate is None:
                refused[f"source_filter:{reason}"] += 1
                continue
            if candidate["row_id"] in seen:
                refused["source_filter:duplicate_uuid"] += 1
                continue
            seen.add(candidate["row_id"])
            part = wave_g.partition_of(candidate["raw_text"], pool_config["partition"])
            if part in config["partition_use"]["excluded_ranges"]:
                refused["validation_partition"] += 1
                continue
            if candidate["domain"] not in config["stem"]["domains_in_mix"]:
                refused[f"domain_not_in_mix:{candidate['domain']}"] += 1
                continue
            candidate = {**candidate, "id": f"{ROW_PREFIX}/{name}/{candidate['row_id']}", "partition_range": part}
            item = _stem_item(candidate)
            if item is None:
                refused["mcq_not_posable"] += 1
                continue
            message = record["row"]["messages"][1]
            try:
                thought, answer, facts = stem_target(item, str(message.get("reasoning_content") or ""),
                                                     str(message.get("content") or ""))  # fmt: skip
                worked = {"model": "GPT-OSS-120B (dataset card)", "field": "messages[1].reasoning_content + content",
                          "text_sha256": wave_g.sha256_text(json.dumps(message, ensure_ascii=False, sort_keys=True)),
                          "split": "thought = the assistant turn's reasoning_content, stripped; answer = its content, "
                          "stripped (a boxed line appended only where it had none)", **facts}  # fmt: skip
                meta = {
                    "component": candidate["domain"], "domain": candidate["domain"], "cell": candidate["cell"],
                    "raw_text": candidate["raw_text"], "reference_answer": item["gold"], "item": item,
                    "source": f"worked:GPT-OSS-120B via {spec['repo_id']}@{spec['revision'][:8]} ({spec['split']})",
                    "provenance": {
                        "repo_id": spec["repo_id"], "revision": spec["revision"], "split": spec["split"],
                        "row_identity": candidate["row_identity"], "upstream_origin": spec["upstream"],
                        "worked_solution": worked, "licence": spec["licence"], "attribution": spec["attribution"],
                        "modification_notice": "re-posed with the project's boxed-answer instruction; reasoning placed "
                        "in the Gemma-4 thought channel; a boxed line appended where the answer had none",
                        "api_generated_target": False, "gold_origin": "single GPT-OSS-120B sample",
                    },
                }  # fmt: skip
                row = conversation_row(candidate["id"], item, thought, answer, meta)
                rows.append(finish_row(row, measure, template, cap, int(caps["max_rendered_tokens"])))
            except Reject as error:
                refused[error.reason] += 1
    return rows, refused


# ---------------------------------------------------------------------------
# Decontamination
# ---------------------------------------------------------------------------


def decontam_texts(row: Mapping[str, Any]) -> dict[str, Any]:
    """The candidate shape ``wave_g_pool.candidate_texts`` reads: raw source text plus the posed problem (MCQ:
    stem, and stem with options)."""
    item = row.get("item") or {"answer_type": "math", "problem": row["raw_text"]}
    shaped = {"raw_text": row["raw_text"], "answer_type": item["answer_type"]}
    if item["answer_type"] == "mcq":
        shaped.update(question=item["question"], options=item["options"])
    else:
        shaped["problem"] = item["problem"]
    return shaped


def reference_groups(root: Path = REPO_ROOT) -> tuple[dict, set, dict]:
    """Pilot 2's references (public benchmarks incl. GPQA/SuperGPQA/TheoremQA/SciBench, frozen 710, 144 screen,
    every prior training set, Pilot 1 pool and validation_160 v1) plus validation_160_v2 as a dev set."""
    groups, used, facts = pool2.load_references(pool2.load_config(), root)
    texts = [text for row in wave_f.read_jsonl(VALIDATION_V2) for text in pool2._item_texts(row)]
    groups["dev"]["wave_g2/validation_160_v2"] = texts
    facts["dev:wave_g2/validation_160_v2"] = {"path": _rel(VALIDATION_V2), "sha256": wave_f.file_sha256(VALIDATION_V2),
                                              "texts": len(texts)}  # fmt: skip
    return groups, used, facts


def decontaminate_rows(
    rows: Sequence[Mapping[str, Any]], groups: Mapping[str, Mapping[str, Sequence[str]]], config: Mapping[str, Any],
    *, include_train: bool = True,
) -> tuple[list[Optional[dict]], dict[str, Any]]:  # fmt: skip
    """``wave_g_pool.decontaminate`` (fail closed: exact, normalized, 13-gram, shingle, skeleton; then internal
    duplicates in the given order). ``include_train`` false skips the prior-training group (replay)."""
    chosen = {group: sets for group, sets in groups.items() if include_train or group != "train"}
    return wave_g.decontaminate([decontam_texts(row) for row in rows], chosen, set(), config)


def overlap_counts(rows: Sequence[Mapping[str, Any]], references: Sequence[str], config: Mapping[str, Any]) -> dict:
    """Matches per level against one reference set, without removing anything (intentional reuse)."""
    texts = [wave_g.candidate_texts(decontam_texts(row)) for row in rows]
    near, structural = config["near_duplicate"], config["structural"]
    levels = wave_f.scan_references(texts, references, **near)
    shaped = wave_g.structural_matches(texts, references, **structural)
    found = Counter(level or ("structural" if shape else None) for level, shape in zip(levels, shaped))
    found.pop(None, None)
    return {"matched_by_level": dict(found), "matched": sum(found.values())}


def replay_rows(groups: Mapping[str, Any], config: Mapping[str, Any]) -> tuple[list[dict], dict[str, Any]]:
    """shortest_natural_sft train rows of the replay categories minus any matching an evaluation text."""
    import datasets  # noqa: PLC0415

    categories = set(config["g1_components"]["components"][-1]["categories"])
    rows = [dict(row) for row in datasets.load_from_disk(str(REPLAY_SOURCE))["train"] if row["category"] in categories]
    shaped = []
    for row in rows:
        user = next((m["content"] for m in json.loads(row["messages"]) if m.get("role") == "user"), "")
        shaped.append({"raw_text": user, "item": {"answer_type": "math", "problem": user}})
    removed, report = decontaminate_rows(shaped, {k: v for k, v in groups.items() if k != "train"},
                                         pool2.load_config(), include_train=False)  # fmt: skip
    internal = report.pop("internal")
    kept = [row for row, entry in zip(rows, removed) if entry is None or entry["check"] == "internal"]
    report["internal_duplicates_kept_as_in_source"] = internal
    report["removed_by_evaluation_overlap"] = sum(entry is not None and entry["check"] != "internal" for entry in removed)
    report["rows_in"] = len(rows)
    report["rows_kept"] = len(kept)
    return kept, report


# ---------------------------------------------------------------------------
# Independent verification (Baseten), grading
# ---------------------------------------------------------------------------


def interleave(groups: Sequence[Sequence[Any]]) -> list[Any]:
    """The groups' items merged by relative position (each group's k-th of n items at k/n), so a dollar cap that
    stops the run early cuts every group in proportion instead of dropping the last group."""
    keyed = [((k + 0.5) / len(group), g, item) for g, group in enumerate(groups) for k, item in enumerate(group)]
    return [item for _, _, item in sorted(keyed, key=lambda entry: (entry[0], entry[1]))]


def verification_item(row: Mapping[str, Any]) -> dict[str, str]:
    """What the independent solver is sent: the id and the posed question, nothing else (no gold, no solution)."""
    return {"id": row["id"], "question": user_problem(row["item"])}


def grade_responses(rows: Mapping[str, Mapping[str, Any]], responses: Iterable[Mapping[str, Any]]) -> dict[str, dict]:
    """Per id: ``agree`` when the independent completion verifies against the gold under v2; ``truncated`` /
    ``error`` / ``disagree`` otherwise."""
    grades = {}
    for record in responses:
        row = rows.get(record["id"])
        if row is None:
            continue
        if record.get("error") is not None:
            grades[record["id"]] = {"status": "error", "cost_usd": record.get("cost_usd", 0.0)}
            continue
        if record.get("finish_reason") not in (None, "stop"):
            grades[record["id"]] = {"status": "truncated", "cost_usd": record.get("cost_usd", 0.0)}
            continue
        text = completion_text(record.get("reasoning") or "", (record.get("answer") or "").strip())
        result = verify.verify_answer_v2(row["item"], text)
        if row["item"]["answer_type"] == "mcq" and result["reason"] == "no_option_letter":
            letter, why = solver_mcq_letter(row["item"], (record.get("answer") or "").strip())
            result = {"correct": letter == row["item"]["gold"], "extracted": letter,
                      "reason": why if letter is None else f"{why}:{'match' if letter == row['item']['gold'] else 'wrong_letter'}"}  # fmt: skip
        grades[record["id"]] = {"status": "agree" if result["correct"] else "disagree", "extracted": result["extracted"],
                                "reason": result["reason"], "cost_usd": record.get("cost_usd", 0.0)}  # fmt: skip
    return grades


BOXED_LETTER = re.compile(r"^\(?([A-J])\)?\s*(?:[.:)]|\s)\s*(.*)$", re.S)


def _option_matches(item: Mapping[str, Any], value: str) -> list[str]:
    """Letters of the options a boxed value equals under verifier v2's numeric reading."""
    found = []
    for index, option in enumerate(item["options"]):
        probe = {"id": item["id"], "answer_type": "numeric", "gold": option, "problem": item["question"]}
        try:
            if verify.grade_numeric_v2(probe, value)[0]:
                found.append(wave_f.OPTION_LETTERS[index])
        except ValueError:  # an option that is not one number
            continue
    return found


def solver_mcq_letter(item: Mapping[str, Any], answer: str) -> tuple[Optional[str], str]:
    """The option an independent solver's boxed MCQ answer commits to when v2's letter reading finds none: a leading
    letter (``\\boxed{C. 0.242 V}``), whose value, if any, must not equal a different option; else the one option
    the boxed value equals. ``(None, reason)`` when neither or both readings conflict."""
    boxed = pool2.boxed_contents(answer)
    if not boxed:
        return None, "no_boxed_answer"
    content = verify._clean_v2(boxed[-1])
    content = re.sub(r"\\(?:text|mathrm|textbf)\s*\{([^{}]*)\}", r"\1", content).replace("\\ ", " ").replace("\\;", " ")
    content = content.replace("\\,", " ").strip()
    letter_match = BOXED_LETTER.match(content)
    if letter_match and ord(letter_match.group(1)) - ord("A") < len(item["options"]):
        letter, rest = letter_match.group(1), letter_match.group(2).strip()
        others = [x for x in _option_matches(item, rest) if x != letter] if rest else []
        if rest and others and letter not in _option_matches(item, rest):
            return None, "letter_and_value_conflict"
        return letter, "boxed_letter_prefix"
    matches = _option_matches(item, content)
    if len(matches) == 1:
        return matches[0], "boxed_value_matches_one_option"
    return None, "no_option_letter" if not matches else "value_matches_several_options"


def shingles(text: str, words: int = LEAK_SHINGLE_WORDS) -> set[tuple[str, ...]]:
    """Windows of a text's prose words (letters only, three or more, LaTeX command names dropped), case folded:
    two solvers doing the same arithmetic write the same formulas, which says nothing about copied text."""
    tokens = [word for word in re.findall(r"[^\W\d_]{3,}", text.lower()) if word not in LATEX_WORDS]
    return {tuple(tokens[i : i + words]) for i in range(len(tokens) - words + 1)}


def api_text_leaks(rows: Sequence[Mapping[str, Any]], responses: Iterable[Mapping[str, Any]]) -> list[str]:
    """Ids of rows whose target shares a 20-word window with an independent-solver response, not counting windows
    that quote the row's own question (both texts restate it): a shared window is a leak only when none of its
    12-word sub-windows occurs in the question."""
    seen: set[tuple[str, ...]] = set()
    for record in responses:
        seen |= shingles(f"{record.get('reasoning') or ''}\n{record.get('answer') or ''}")
    core = LEAK_QUESTION_CORE_WORDS
    leaked = []
    for row in rows:
        target = row["messages"][-1]
        shared = shingles(f"{target.get('reasoning_content') or ''}\n{target.get('content') or ''}") & seen
        question = shingles(" ".join(m["content"] for m in row["messages"] if m.get("role") == "user"), core)
        if any(all(window[i : i + core] not in question for i in range(len(window) - core + 1)) for window in shared):
            leaked.append(row["id"])
    return leaked


# ---------------------------------------------------------------------------
# Selection, mixture, audit, reports
# ---------------------------------------------------------------------------


def order_math(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> list[dict]:
    """Math rows in priority order (Pilot 2's difficulty evidence), salted-hash order inside each tier: the
    uncapped tiers in turn, with each capped tier's rows (the hard tail) interleaved so that every prefix holds at
    most its ``max_share_of_math_rows``; capped rows beyond that never appear."""
    salt = config["seed_salts"]["order"]
    tiers = [(tier, sorted((r for r in rows if r["cell"] in tier["cells"]), key=lambda r: salted(salt, r["id"])))
             for tier in config["math"]["tiers"]]  # fmt: skip
    main = [row for tier, mine in tiers if tier["max_share_of_math_rows"] >= 1 for row in mine]
    capped = [(float(tier["max_share_of_math_rows"]), list(mine)) for tier, mine in tiers if tier["max_share_of_math_rows"] < 1]
    ordered: list[dict] = []
    counts = [0] * len(capped)
    for row in main:
        ordered.append(dict(row))
        for k, (share, mine) in enumerate(capped):
            while mine and counts[k] + 1 <= share * (len(ordered) + 1):
                ordered.append(dict(mine.pop(0)))
                counts[k] += 1
    return ordered


def take_by_tokens(rows: Sequence[Mapping[str, Any]], budget: float) -> list[dict]:
    taken, total = [], 0
    for row in rows:
        if total >= budget:
            break
        taken.append(dict(row))
        total += row["tokens"]["supervised"]
    return taken


def plan_shares(
    math_tokens: Sequence[int], replay_tokens: Sequence[int], stem: Mapping[str, Sequence[Mapping[str, Any]]],
    targets: Mapping[str, float], rows_wanted: int,
) -> dict[str, Any]:  # fmt: skip
    """Shares for one epoch of ``rows_wanted`` rows when the verification-limited STEM components cannot reach their
    targets: every verified STEM row is taken, and the remaining supervised tokens go to math and replay in their
    target proportion (math rows in priority order, replay in build-g1's order), the math budget set so the rows
    add up to ``rows_wanted``. Returns the shares and the expected row counts."""
    stem_tokens = {name: sum(r["tokens"]["supervised"] for r in rows) for name, rows in stem.items()}
    stem_rows = sum(len(rows) for rows in stem.values())
    weight = targets["math"] / (targets["math"] + targets["replay"])

    def count(prefix_tokens: Sequence[int], budget: float) -> int:
        total, taken = 0, 0
        for value in prefix_tokens:
            if total >= budget:
                break
            total += value
            taken += 1
        return taken

    low, high = 0.0, float(sum(math_tokens) + sum(replay_tokens))
    for _ in range(100):
        middle = (low + high) / 2
        rows = stem_rows + count(math_tokens, weight * middle) + count(replay_tokens, (1 - weight) * middle)
        low, high = (middle, high) if rows <= rows_wanted else (low, middle)
    rest = low
    total = sum(stem_tokens.values()) + rest
    shares = {**{name: value / total for name, value in stem_tokens.items()},
              "math": weight * rest / total, "replay": (1 - weight) * rest / total}  # fmt: skip
    return {"shares": shares, "math_rows": count(math_tokens, weight * rest),
            "replay_rows": count(replay_tokens, (1 - weight) * rest), "stem_rows": stem_rows,
            "supervised_tokens": total, "rule": plan_shares.__doc__.split("\n\n")[0].replace("\n    ", " ")}  # fmt: skip


def distribution(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(ordered), "min": ordered[0], "median": statistics.median(ordered),
            "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], "max": ordered[-1],
            "mean": round(sum(ordered) / len(ordered), 1)}  # fmt: skip


def realized_shares(rows: Sequence[Mapping[str, Any]], key: str = "wave_g") -> dict[str, Any]:
    total = sum(row[key]["supervised_tokens"] for row in rows)
    by: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by[row[key]["component"]].append(row)
    return {name: {"rows": len(mine), "supervised_tokens": sum(r[key]["supervised_tokens"] for r in mine),
                   "share_of_supervised_tokens": round(sum(r[key]["supervised_tokens"] for r in mine) / total, 5),
                   "supervised_tokens_distribution": distribution([r[key]["supervised_tokens"] for r in mine]),
                   "rendered_tokens_distribution": distribution([r[key]["rendered_tokens"] for r in mine])}
            for name, mine in sorted(by.items())}  # fmt: skip


def audit_sample(rows: Sequence[Mapping[str, Any]], n: int, salt: str, key: str = "wave_g") -> list[dict]:
    """``n`` new rows stratified by component in proportion to supervised tokens (largest remainder), each stratum
    in ``sha256(salt + id)`` order."""
    new = [row for row in rows if row[key]["kind"] != "replay"]
    tokens = Counter()
    for row in new:
        tokens[row[key]["component"]] += row[key]["supervised_tokens"]
    total = sum(tokens.values())
    quotas = {name: n * value / total for name, value in tokens.items()}
    counts = {name: int(q) for name, q in quotas.items()}
    for name in sorted(quotas, key=lambda k: (-(quotas[k] - counts[k]), k))[: n - sum(counts.values())]:
        counts[name] += 1
    picked = []
    for name in sorted(counts):
        mine = sorted((r for r in new if r[key]["component"] == name), key=lambda r: salted(salt, r["id"]))
        picked += mine[: counts[name]]
    return sorted(picked, key=lambda r: salted(salt, r["id"]))


def full_row(stored: Mapping[str, Any], meta: Mapping[str, Any], key: str = "wave_g") -> dict[str, Any]:
    """A final row in the messages-list schema the sealed check reads, with provenance fields."""
    row = {"id": stored["id"], "category": stored["category"], "source": stored["source"],
           "messages": json.loads(stored["messages"]), "tools": json.loads(stored["tools"]) if stored.get("tools") else None,
           key: stored[key]}  # fmt: skip
    for field in ("raw_text", "reference_answer", "cell", "domain", "provenance", "verification"):
        if field in meta:
            row[field] = meta[field]
    return row


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _measure_and_template() -> tuple[Callable, str]:
    import finalize_training_mix as finalize  # noqa: PLC0415
    import wave_g_train as train  # noqa: PLC0415

    return cached(train.halo_measure()), finalize.train_template_text()


def cached(measure: Callable) -> Callable:
    memo: dict[str, tuple[int, int]] = {}

    def wrapped(stored: Mapping[str, Any]) -> tuple[int, int]:
        key = hashlib.sha256(json.dumps([stored.get("messages"), stored.get("tools")], ensure_ascii=False).encode()).hexdigest()
        if key not in memo:
            memo[key] = measure(stored)
        return memo[key]

    return wrapped


def _pilot2_facts() -> dict[str, Any]:
    screen = json.loads(PILOT2_SCREEN.read_text(encoding="utf-8"))
    by_uuid = lambda ids: {i.rsplit("/", 1)[-1] for i in ids}  # noqa: E731
    score = json.loads(PILOT2_SCORE.read_text(encoding="utf-8"))["questions"]
    easy = {qid.rsplit("/", 1)[-1] for qid, q in score.items() if q.get("round1_correct") == 2}
    return {"agree": by_uuid(screen["agree"]), "disagree": by_uuid(screen["disagree"]), "easy": easy,
            "pool_uuids": {row["id"].rsplit("/", 1)[-1] for row in wave_f.read_jsonl(PILOT2_ITEMS)}}  # fmt: skip


def prepare(args: argparse.Namespace) -> int:
    config = load_config()
    measure, template = _measure_and_template()
    pilot2 = _pilot2_facts()
    report: dict[str, Any] = {"rejections": {}, "counts": {}}

    base, base_refused = math_base_candidates(config)
    report["counts"]["math_base_candidates"] = len(base)
    generations = read_generations()
    r1_rows, human_rows, r1_refused, human_refused = math_rows(base, generations, config, measure, template)
    report["rejections"]["math_source_and_scope"] = dict(base_refused)
    report["rejections"]["math_r1"] = dict(r1_refused)
    report["rejections"]["math_human_quarantine"] = dict(human_refused)
    easy_math = [r for r in r1_rows if r["provenance"]["row_identity"]["uuid"] in pilot2["easy"]]
    r1_rows = [r for r in r1_rows if r not in easy_math]
    report["rejections"]["math_r1"]["easy_by_pilot2_evidence"] = len(easy_math)

    stem, stem_refused = stem_rows(config, measure, template)
    report["rejections"]["stem"] = dict(stem_refused)
    kept_stem = []
    for row in stem:
        uuid = row["provenance"]["row_identity"]["uuid"]
        if uuid in pilot2["easy"]:
            report["rejections"]["stem"]["easy_by_pilot2_evidence"] = report["rejections"]["stem"].get("easy_by_pilot2_evidence", 0) + 1
            continue
        if uuid in pilot2["disagree"]:
            report["rejections"]["stem"]["pilot2_gold_screen_disagrees"] = report["rejections"]["stem"].get("pilot2_gold_screen_disagrees", 0) + 1
            continue
        row["verification"] = {"status": "pilot2_screen_agree"} if uuid in pilot2["agree"] else {"status": "pending"}
        kept_stem.append(row)

    groups, _, facts = reference_groups()
    salt = config["seed_salts"]["order"]
    chem = sorted((r for r in kept_stem if r["domain"] == "chemistry"),
                  key=lambda r: (r["provenance"]["split"] != "RQA", salted(salt, r["id"])))  # fmt: skip
    phys = sorted((r for r in kept_stem if r["domain"] == "physics"), key=lambda r: (-r["tokens"]["supervised"], r["id"]))
    ordered = [*chem, *phys, *order_math(r1_rows, config)]
    pool_config = pool2.load_config()
    removed, decontam = decontaminate_rows(ordered, groups, pool_config)
    survivors = [row for row, entry in zip(ordered, removed) if entry is None]
    pilot2_items = wave_f.read_jsonl(PILOT2_ITEMS)
    pilot2_texts = [t for item in pilot2_items for t in pool2._item_texts(item)]
    human_removed, human_decontam = decontaminate_rows(human_rows, groups, pool_config)
    human_kept = [row for row, entry in zip(human_rows, human_removed) if entry is None]
    replay, replay_report = replay_rows(groups, config)
    decontam_report = {
        "procedure": "wave_g_pool.decontaminate (fail closed): exact, normalized, 13-gram, word-shingle near duplicate, "
        "numbers-and-operators skeleton; reference groups public_benchmark, dev, train in that order, then internal "
        "duplicates in priority order. Sealed copies (reference/, artifacts/training_mix/eval_prompts) never opened.",
        "new_candidates": {"screened": len(ordered), "removed": decontam["removed_total"], "kept": len(survivors),
                           "by_component_screened": dict(Counter(r["component"] for r in ordered)),
                           "by_component_kept": dict(Counter(r["component"] for r in survivors)),
                           "removed_by_check": dict(Counter(e["check"] for e in removed if e)), "detail": decontam},
        "intentional_reuse": {
            "wave_g2/pilot2_pool": {**overlap_counts(survivors, pilot2_texts, pool_config),
                                    "note": "Pilot 2 questions may be reused with the dataset's own worked solution (no student trajectory); counted, not removed"},
        },
        "quarantined_math_human_solutions": {"screened": len(human_rows), "removed": human_decontam["removed_total"],
                                             "removed_by_check": dict(Counter(e["check"] for e in human_removed if e))},
        "replay": {**replay_report, "prior_training_data": "replay rows are prior training rows by construction (intentional replay); "
                   "they were checked against public benchmarks and dev/evaluation sets only"},
        "reference_facts": facts,
        "unresolved": ["paraphrases and translations of evaluation items that keep neither wording nor number skeleton are not detected",
                       "the sealed reference set is checked only by the owner's wave_g_sealed_check.py"],
    }  # fmt: skip
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "decontam_report_prepare.json").write_text(json.dumps(decontam_report, indent=2) + "\n", encoding="utf-8")

    pending_chem = [r for r in survivors if r["domain"] == "chemistry" and r["verification"]["status"] == "pending"]
    pending_phys = [r for r in survivors if r["domain"] == "physics" and r["verification"]["status"] == "pending"]
    baseten = config["stem"]["baseten"]
    chem_sent = pending_chem[: int(baseten["chemistry_items"])]
    send = interleave([[r for r in chem_sent if r["provenance"]["split"] == "RQA"],
                       [r for r in chem_sent if r["provenance"]["split"] != "RQA"],
                       pending_phys[: int(baseten["physics_items"])]])[: int(baseten["max_new_items"])]  # fmt: skip
    wave_f.write_jsonl(VERIFY_ITEMS, [verification_item(r) for r in send])
    WORK.mkdir(parents=True, exist_ok=True)
    wave_f.write_jsonl(CANDIDATES_FILE, survivors)
    (OUT / "quarantine").mkdir(parents=True, exist_ok=True)
    wave_f.write_jsonl(OUT / "quarantine" / "math_human_solutions.jsonl", human_kept)
    wave_f.write_jsonl(WORK / "replay_kept.jsonl", replay)
    report["counts"].update({
        "math_r1_rows": len(r1_rows), "math_human_rows_quarantined": len(human_kept), "stem_rows": len(kept_stem),
        "survivors_by_component": dict(Counter(r["component"] for r in survivors)),
        "survivor_tokens_by_component": {c: sum(r["tokens"]["supervised"] for r in survivors if r["component"] == c)
                                         for c in ("math", "chemistry", "physics")},
        "stem_verification": dict(Counter((r["domain"], r["verification"]["status"]) for r in survivors if r["component"] != "math").items()),
        "verify_items_written": len(send), "replay_rows": len(replay),
    })  # fmt: skip
    report["counts"]["stem_verification"] = {f"{k[0]}:{k[1]}": v for k, v in report["counts"]["stem_verification"].items()}
    (LOGS / "prepare_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"], indent=2))
    return 0


def build(args: argparse.Namespace) -> int:
    import wave_g_train as train  # noqa: PLC0415

    config = load_config()
    measure, template = _measure_and_template()
    survivors = wave_f.read_jsonl(CANDIDATES_FILE)
    exclusions: dict[str, str] = {}
    if args.exclude:
        exclusions = {e["id"]: e["reason"] for e in json.loads(Path(args.exclude).read_text(encoding="utf-8"))["exclusions"]}
        survivors = [row for row in survivors if row["id"] not in exclusions]
    responses =[r for folder in VERIFY_DIRS if (folder / "responses.jsonl").is_file() for r in wave_f.read_jsonl(folder / "responses.jsonl")]
    by_id = {row["id"]: row for row in survivors}
    grades = grade_responses(by_id, responses)
    spend = sum(float(r.get("cost_usd") or 0.0) for r in responses)
    verified, refused = [], Counter()
    for row in survivors:
        if row["component"] == "math":
            row["verification"] = {"status": "gold_confirmed_at_source",
                                   "detail": "conclusion verified against the gold by the locked grader; upstream Math-Verify on R1 traces"}  # fmt: skip
            verified.append(row)
            continue
        status = row["verification"]["status"]
        if status == "pilot2_screen_agree":
            row["verification"] = {"status": "independent_solve_agrees", "evidence": "Pilot 2 gold screen (logs/wave_g2/gold_screen_grades.json)"}
            verified.append(row)
            continue
        grade = grades.get(row["id"])
        if grade is None:
            refused["not_sent_budget_or_order"] += 1
            continue
        if grade["status"] != "agree":
            refused[f"independent_solve_{grade['status']}"] += 1
            continue
        row["verification"] = {"status": "independent_solve_agrees", "evidence": "logs/wave_g_curated/verify (DeepSeek-V4.1-Flash, gold not sent)",
                               "independent_extracted": grade["extracted"], "verifier": "v2 " + str(grade["reason"])}  # fmt: skip
        verified.append(row)
    leaks = api_text_leaks(verified, responses)
    # Targets come from the dataset files, never from a response; a row whose prose still shares a window with a
    # response is dropped all the same (fail closed) rather than argued about.
    refused["shares_prose_with_an_api_response"] = len(leaks)
    verified = [row for row in verified if row["id"] not in set(leaks)]

    components = {c["name"]: c for c in config["g1_components"]["components"]}
    ordered = {"math": order_math([r for r in verified if r["component"] == "math"], config),
               "chemistry": [r for r in verified if r["component"] == "chemistry"],
               "physics": [r for r in verified if r["component"] == "physics"]}  # fmt: skip
    available = {name: sum(r["tokens"]["supervised"] for r in rows) for name, rows in ordered.items()}
    targets = {name: float(c["target_share"]) for name, c in components.items()}
    replay = wave_f.read_jsonl(WORK / "replay_kept.jsonl")
    replay_tokens = [measure(row)[1] for row in sorted(replay, key=lambda r: train.salted_order(train.REPLAY_SALT, r["id"]))]
    steps = int(args.steps or config["g1_components"]["steps_default"])
    plan = plan_shares([r["tokens"]["supervised"] for r in ordered["math"]], replay_tokens,
                       {name: ordered[name] for name in ("chemistry", "physics")}, targets, 8 * steps)  # fmt: skip
    shares = plan["shares"]
    files = {"math": ordered["math"][: plan["math_rows"] + int(args.margin_rows)],
             "chemistry": ordered["chemistry"], "physics": ordered["physics"]}  # fmt: skip
    for name, chosen in files.items():
        wave_f.write_jsonl(OUT / "components" / f"{name}.jsonl", chosen)
    wave_f.write_jsonl(OUT / "components" / "replay.jsonl", replay)
    spec = {"components": [{**c, "target_share": round(shares[c["name"]], 6)} for c in config["g1_components"]["components"]]}
    excess = sum(spec_c["target_share"] for spec_c in spec["components"]) - 1.0
    spec["components"][-1]["target_share"] = round(spec["components"][-1]["target_share"] - excess, 6)
    rows, report = train.build_g1(spec, steps, measure)
    meta_by_id = {r["id"]: r for name in files for r in files[name]}
    final = [full_row(row, meta_by_id.get(row["id"], {})) for row in rows]
    ids = [row["id"] for row in final]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate ids in the final rows")
    for row in rows:
        if row["wave_g"]["kind"] != "replay":
            problems = format_reasons(row, template)
            if problems:
                raise RuntimeError(f"{row['id']}: {problems}")
    rows_path = OUT / "g1_training_rows.jsonl"
    wave_f.write_jsonl(rows_path, final)
    screened = candidates_policy.screen_rows(wave_f.read_jsonl(rows_path))
    screen = {"rows": len(screened), "clean": sum(s.valid for s in screened),
              "invalid_by_reason": dict(Counter(s.reason for s in screened if not s.valid)),
              "schemas": dict(Counter(s.schema for s in screened))}  # fmt: skip
    if screen["clean"] != len(screened):
        raise RuntimeError(f"rows fail the sealed-check text policy: {screen}")

    shares_realized = realized_shares(rows)
    report.update({"curated": True, "steps_chosen": steps, "share_plan": {k: v for k, v in plan.items() if k != "shares"},
                   "realized_shares": shares_realized, "baseten_spend_usd": round(spend, 6),
                   "gold_never_sent": True, "api_text_leaks": 0})  # fmt: skip
    manifest = train.write_dataset(OUT / "g1_dataset", rows, train.heldout_rows(), report)
    audit = audit_sample(rows, 20, args.audit_salt or config["seed_salts"]["audit"])
    audit_rows = []
    for row in audit:
        meta = meta_by_id[row["id"]]
        audit_rows.append({
            "id": row["id"], "component": row["wave_g"]["component"], "source": row["source"],
            "provenance": meta["provenance"], "question": next(m["content"] for m in json.loads(row["messages"]) if m["role"] == "user"),
            "reference_answer": meta["reference_answer"], "verification": meta["verification"],
            "tokens": {"supervised": row["wave_g"]["supervised_tokens"], "rendered": row["wave_g"]["rendered_tokens"]},
            "training_target_text": rendered_model_turn(row, template),
            "review": "HUMAN REVIEW REQUIRED: not assessed by the building agent",
        })  # fmt: skip
    wave_f.write_jsonl(OUT / "audit_20.jsonl", audit_rows)
    new_rows = [r for r in final if r["wave_g"]["kind"] != "replay"]
    top = {
        "dataset": _rel(OUT / "g1_dataset"), "dataset_sha256": manifest["dataset_sha256"],
        "g1_training_rows": {"path": _rel(rows_path), "sha256": wave_f.file_sha256(rows_path), "rows": len(final)},
        "steps": steps, "rows": len(final), "new_rows": len(new_rows),
        "new_rows_by_source": dict(Counter(r["source"].split(" via ")[0] for r in new_rows)),
        "new_rows_by_cell": dict(Counter(r.get("cell") for r in new_rows)),
        "realized_shares": shares_realized, "original_target_shares": targets, "adjusted_target_shares": shares,
        "share_plan": {k: v for k, v in plan.items() if k != "shares"},
        "supervised_tokens_total": report["supervised_tokens_train"], "supervised_tokens_per_step": report["supervised_tokens_per_step"],
        "available_verified_tokens": available, "verified_rows_by_component": {k: len(v) for k, v in ordered.items()},
        "component_files": {name: {"path": _rel(OUT / "components" / f"{name}.jsonl"), "rows": len(rows_),
                                   "sha256": wave_f.file_sha256(OUT / "components" / f"{name}.jsonl")}
                            for name, rows_ in [*files.items(), ("replay", replay)]},
        "stem_verification": {"sent": len(responses), "grades": dict(Counter(g["status"] for g in grades.values())),
                              "refused_in_build": dict(refused), "baseten_spend_usd": round(spend, 6)},
        "problems": report["problems"], "sealed_text_policy_check": screen,
        "audit": {"path": _rel(OUT / "audit_20.jsonl"), "rows": len(audit_rows),
                  "by_component": dict(Counter(r["component"] for r in audit_rows))},
        "owner_sealed_check_command": "python scripts/edgethink/wave_g_sealed_check.py --candidates "
        "artifacts/wave_g_curated/g1_training_rows.jsonl --reference-dir reference --out logs/wave_g_curated/sealed_g1_training_rows.json",
        "config": _rel(CONFIG), "config_sha256": wave_f.file_sha256(CONFIG),
        "version": args.version, "audit_salt": args.audit_salt or config["seed_salts"]["audit"],
        "exclusions": {"file": args.exclude, "count": len(exclusions), "by_reason": dict(Counter(r.split(":")[0] for r in exclusions.values())),
                       "in_previous_mix": None},
    }  # fmt: skip
    (OUT / "manifest.json").write_text(json.dumps(top, indent=2) + "\n", encoding="utf-8")
    prepare_decontam = json.loads((LOGS / "decontam_report_prepare.json").read_text(encoding="utf-8"))
    final_ids = {r["id"] for r in new_rows}
    prepare_decontam["final_new_rows"] = len(final_ids)
    prepare_decontam["final_replay_rows"] = len(final) - len(final_ids)
    (LOGS / "decontam_report.json").write_text(json.dumps(prepare_decontam, indent=2) + "\n", encoding="utf-8")
    (LOGS / "verify_grades.json").write_text(json.dumps({"grades": grades, "spend_usd": spend}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in top.items() if k not in ("realized_shares",)}, indent=2))
    print(json.dumps(shares_realized, indent=2))
    return 0 if not report["problems"] else 1


def finalize(args: argparse.Namespace) -> int:
    """The final dataset of a version: the previous version's rows minus the owner's sealed exclusions (and any
    explicit ``--drop-id`` audit exclusions), with each excluded slot filled by repeating a distinct already-cleared
    replay row (salted-hash order, distinct ``#repeatN`` id, max multiplicity 2) so the run keeps one epoch of
    ``8 * steps`` rows and no unchecked text enters; plus the id-to-text hash mapping."""
    import wave_g_train as train  # noqa: PLC0415

    src_ver = getattr(args, "source_version", None)
    ds_dir = OUT / (f"g1_dataset_{src_ver}" if src_ver else "g1_dataset")
    msg_file = OUT / (f"g1_training_rows_{src_ver}.jsonl" if src_ver else "g1_training_rows.jsonl")

    sealed = json.loads(Path(args.sealed).read_text(encoding="utf-8"))
    sealed_dropped = sorted(k for k, v in sealed["decisions"].items() if v != "keep")
    extra_drops = sorted(set(getattr(args, "drop_id", None) or []))
    stored = wave_f.read_jsonl(ds_dir / train.ROWS_FILE)
    messages = {row["id"]: row for row in wave_f.read_jsonl(msg_file)}
    if set(messages) != {row["id"] for row in stored} or set(sealed["decisions"]) != set(messages):
        raise RuntimeError("the sealed decisions, the messages file and the Halo rows do not hold the same ids")
    unknown_extra = [eid for eid in extra_drops if eid not in messages]
    if unknown_extra:
        raise RuntimeError(f"--drop-id not found in source dataset: {unknown_extra}")
    dropped = sorted(set(sealed_dropped) | set(extra_drops))
    kept = [row for row in stored if row["id"] not in set(dropped)]

    # Preserve existing deterministic repeats from source_version; fill new slots with distinct cleared base replay rows
    existing_repeats = [row for row in kept if row["wave_g"].get("repeat_of")]
    already_repeated_bases = {row["wave_g"]["repeat_of"] for row in existing_repeats}
    next_repeat_index = len(existing_repeats) + 1
    replay_candidates = sorted(
        (
            row for row in kept
            if row["wave_g"]["kind"] == "replay"
            and not row["wave_g"].get("repeat_of")
            and row["id"] not in already_repeated_bases
        ),
        key=lambda r: train.salted_order(train.REPLAY_SALT, r["id"]),
    )
    if len(replay_candidates) < len(dropped):
        raise RuntimeError("insufficient unique cleared replay rows to fill excluded slots without multiplicity > 2")
    fills = [
        {
            **row,
            "id": f"{row['id']}#repeat{next_repeat_index + k}",
            "wave_g": {**row["wave_g"], "repeat_of": row["id"]},
        }
        for k, row in enumerate(replay_candidates[: len(dropped)])
    ]
    final = kept + fills
    all_repeats = [r for r in final if r["wave_g"].get("repeat_of")]
    out = OUT / f"g1_dataset_{args.version}"
    report = {
        "version": args.version,
        "source_version": src_ver or "v2",
        "previous_dataset_sha256": train.dataset_sha256(
            [{k: r.get(k) for k in train.STORED_COLUMNS} for r in stored], train.heldout_rows()
        ),
        "sealed_exclusions": sealed_dropped,
        "audit_exclusions": extra_drops,
        "all_exclusions": dropped,
        "repeated_cleared_replay_rows": [r["wave_g"]["repeat_of"] for r in all_repeats],
        "repeated_cleared_replay_ids": [r["id"] for r in all_repeats],
        "rows": len(final),
        "new_rows": sum(r["wave_g"]["kind"] == "new" for r in final),
        "replay_rows": sum(r["wave_g"]["kind"] == "replay" for r in final),
        "supervised_tokens_train": sum(int(r["wave_g"]["supervised_tokens"]) for r in final),
        "realized_shares": realized_shares(final),
    }
    manifest = train.write_dataset(out, final, train.heldout_rows(), report)
    rows_path = OUT / f"g1_training_rows_{args.version}.jsonl"
    full = []
    for row in final:
        base_id = row["id"] if row["id"] in messages else row["wave_g"]["repeat_of"]
        base = messages[base_id]
        full.append({**base, "id": row["id"], "wave_g": row["wave_g"]})
    wave_f.write_jsonl(rows_path, full)
    mapping = []
    for row, msg in zip(final, full):
        user = next(m["content"] for m in json.loads(row["messages"]) if m["role"] == "user")
        if msg["messages"] != json.loads(row["messages"]):
            raise RuntimeError(f"{row['id']}: the messages file and the Halo row differ")
        mapping.append({
            "id": row["id"], "kind": row["wave_g"]["kind"], "repeat_of": row["wave_g"].get("repeat_of"),
            "question_sha256": hashlib.sha256(user.encode("utf-8")).hexdigest(),
            "raw_text_sha256": hashlib.sha256(msg["raw_text"].encode("utf-8")).hexdigest() if msg.get("raw_text") else None,
            "row_sha256": row["wave_g"].get("sha256"),
        })
    wave_f.write_jsonl(OUT / f"id_text_map_{args.version}.jsonl", mapping)
    summary = {
        "dataset": _rel(out),
        "dataset_sha256": manifest["dataset_sha256"],
        "g1_training_rows": {"path": _rel(rows_path), "sha256": wave_f.file_sha256(rows_path)},
        "id_text_map": {
            "path": _rel(OUT / f"id_text_map_{args.version}.jsonl"),
            "sha256": wave_f.file_sha256(OUT / f"id_text_map_{args.version}.jsonl"),
        },
        **{k: v for k, v in report.items() if k != "realized_shares"},
        "shares": {
            k: v["share_of_supervised_tokens"]
            for k, v in report["realized_shares"].items()
            if isinstance(v, dict) and "share_of_supervised_tokens" in v
        },
    }
    (OUT / f"manifest_{args.version}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _sha256_file_stream(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _g0_math_group_id(row_id: str) -> str:
    if row_id.startswith("sft20a/") and "/g" in row_id:
        return row_id.split("/", 1)[1].rsplit("/g", 1)[0]
    return row_id


def _load_group_prompts(groups_path: Path, wanted: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    with open(groups_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            gid = record.get("id")
            if gid in wanted:
                found[str(gid)] = str(record["prompt"])
    return found


def build_g0_source_texts(
    training_rows_path: Path,
    id_text_map_path: Path,
    out_path: Path,
    *,
    dataset_rows_path: Optional[Path] = None,
    groups_path: Optional[Path] = None,
    expected_sha256: Optional[Mapping[str, Optional[str]]] = None,
) -> dict[str, Any]:
    """Reconstruct a ``texts``-schema ``--source-texts`` JSONL for a frozen G0 messages file, verify every recorded
    ``text_sha256`` fingerprint and dataset parity, recover unwrapped raw math prompts from ``groups_path`` so short
    wrapped problems cannot evade exact/normalized matching, and verify 100% candidate coverage before writing.
    Raises ``ValueError`` on any hash, parity, provenance or schema mismatch."""
    training_rows_path = Path(training_rows_path)
    id_text_map_path = Path(id_text_map_path)
    out_path = Path(out_path)
    dataset_rows_path = Path(dataset_rows_path) if dataset_rows_path is not None else None
    groups_path = Path(groups_path) if groups_path is not None else None

    inputs = {"training_rows": training_rows_path, "id_text_map": id_text_map_path}
    if dataset_rows_path is not None:
        inputs["dataset_rows"] = dataset_rows_path
    if groups_path is not None:
        inputs["groups"] = groups_path
    if out_path.resolve() in {path.resolve() for path in inputs.values()}:
        raise ValueError("refusing to overwrite an input artifact; choose a distinct --out path")

    expected = dict(expected_sha256 or {})
    input_digests: dict[str, str] = {}
    for key, path in inputs.items():
        digest = _sha256_file_stream(path)
        input_digests[key] = digest
        pin = expected.get(key)
        if pin is not None and digest != pin:
            raise ValueError(f"{key} SHA-256 {digest} differs from expected {pin}")

    training_rows = wave_f.read_jsonl(training_rows_path)
    if not training_rows:
        raise ValueError("training_rows is empty")
    id_text_map = wave_f.read_jsonl(id_text_map_path)
    if len(id_text_map) != len(training_rows):
        raise ValueError(f"id_text_map holds {len(id_text_map)} rows, training_rows holds {len(training_rows)}")

    base_screen = candidates_policy.screen_rows(training_rows)
    invalid = [(entry.key, entry.reason) for entry in base_screen if not entry.valid or entry.schema != "messages"]
    if invalid:
        raise ValueError(f"training_rows fails candidate screening: {invalid[:5]}")

    if dataset_rows_path is not None:
        dataset_rows = wave_f.read_jsonl(dataset_rows_path)
        if len(dataset_rows) != len(training_rows):
            raise ValueError(f"dataset_rows holds {len(dataset_rows)} rows, training_rows holds {len(training_rows)}")
        for position, (row, ds_row) in enumerate(zip(training_rows, dataset_rows), start=1):
            ds_tools = json.loads(ds_row["tools"]) if ds_row.get("tools") else None
            if (
                ds_row.get("id") != row.get("id")
                or ds_row.get("category") != row.get("category")
                or ds_row.get("source") != row.get("source")
                or json.loads(ds_row["messages"]) != row["messages"]
                or ds_tools != row.get("tools")
            ):
                raise ValueError(f"dataset_rows differs from training_rows at row {position} ({row.get('id')})")

    math_rows = [row for row in training_rows if row.get("category") == "math"]
    raw_prompts: dict[str, str] = {}
    if math_rows:
        if groups_path is None:
            raise ValueError("math rows require groups_path to recover unwrapped raw problem texts")
        wanted = {_g0_math_group_id(str(row["id"])) for row in math_rows}
        raw_prompts = _load_group_prompts(groups_path, wanted)
        missing = sorted(wanted - set(raw_prompts))
        if missing:
            raise ValueError(f"{len(missing)} math group ids missing from groups_path, e.g. {missing[:5]}")

    source_rows: list[dict[str, Any]] = []
    math_raw_recovered = 0
    math_whitespace_variants = 0
    for position, (row, mapped, screened) in enumerate(zip(training_rows, id_text_map, base_screen), start=1):
        row_id = str(row["id"])
        if mapped.get("id") != row_id:
            raise ValueError(f"id_text_map row {position} id {mapped.get('id')!r} != {row_id!r}")
        if mapped.get("category") != row.get("category") or mapped.get("source") != row.get("source"):
            raise ValueError(f"id_text_map row {position} ({row_id}) category/source differs from training_rows")
        user_text = screened.texts[0]
        recorded_hash = mapped.get("text_sha256")
        computed_hash = wave_g.sha256_text(user_text)
        if recorded_hash != computed_hash:
            raise ValueError(f"fingerprint mismatch at row {position} ({row_id}): {recorded_hash} != {computed_hash}")
        texts = [user_text]
        if row.get("category") == "math":
            gid = _g0_math_group_id(row_id)
            raw_prompt = raw_prompts[gid]
            if raw_prompt.strip() + G0_MATH_SUFFIX != user_text:
                raise ValueError(f"math row {row_id} user text does not equal groups.jsonl prompt + boxed suffix")
            math_raw_recovered += 1
            if raw_prompt != raw_prompt.strip():
                math_whitespace_variants += 1
            texts = list(dict.fromkeys([user_text, raw_prompt, raw_prompt.strip()]))
        source_rows.append({
            "id": row_id,
            "category": row["category"],
            "source": row["source"],
            "text_sha256": recorded_hash,
            "texts": texts,
        })

    loaded = candidates_policy.load_source_texts(source_rows)
    if set(loaded) != {str(row["id"]) for row in training_rows}:
        raise ValueError("reconstructed source-texts ids do not match training_rows ids")
    checked = candidates_policy.screen_rows(training_rows, loaded)
    bad = [
        (entry.key, entry.reason, entry.hash_status)
        for entry in checked
        if not entry.valid or entry.hash_status not in ("absent_with_source", "verified", "verified_with_source")
    ]
    if bad:
        raise ValueError(f"reconstructed source-texts failed round-trip screening: {bad[:5]}")

    wave_f.write_jsonl(out_path, source_rows)
    reloaded = candidates_policy.load_source_texts(wave_f.read_jsonl(out_path))
    if reloaded != loaded:
        raise ValueError("written source-texts file did not round-trip identically")
    out_sha256 = _sha256_file_stream(out_path)
    return {
        "inputs": {key: {"path": _rel(path), "sha256": input_digests[key]} for key, path in inputs.items()},
        "output": {"path": _rel(out_path), "sha256": out_sha256, "bytes": out_path.stat().st_size},
        "candidates": len(training_rows),
        "source_rows": len(source_rows),
        "unique_ids": len(loaded),
        "fingerprints_verified": len(source_rows),
        "dataset_rows_verified": len(training_rows) if dataset_rows_path is not None else 0,
        "math_raw_prompts_recovered": math_raw_recovered,
        "math_whitespace_variants": math_whitespace_variants,
        "candidate_texts_indexed": sum(len(entry.texts) for entry in checked),
        "by_category": dict(sorted(Counter(row["category"] for row in source_rows).items())),
        "texts_per_row": dict(sorted(Counter(len(row["texts"]) for row in source_rows).items())),
        "screen_hash_status": dict(sorted(Counter(entry.hash_status for entry in checked).items())),
    }


def build_g0_source_texts_command(args: argparse.Namespace) -> int:
    expected: dict[str, Optional[str]] = {
        "training_rows": args.expected_training_rows_sha256,
        "id_text_map": args.expected_id_map_sha256,
        "dataset_rows": args.expected_dataset_rows_sha256,
        "groups": args.expected_groups_sha256,
    }
    if args.pin_v4:
        for key, value in G0_V4_EXPECTED_SHA256.items():
            expected[key] = expected[key] or value
    report = build_g0_source_texts(
        Path(args.training_rows),
        Path(args.id_text_map),
        Path(args.out),
        dataset_rows_path=Path(args.dataset_rows) if args.dataset_rows else None,
        groups_path=Path(args.groups) if args.groups else None,
        expected_sha256=expected,
    )
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def finalize_g0(
    *,
    source_dataset_dir: Path,
    source_training_rows: Path,
    source_id_map: Path,
    sealed_paths: Sequence[Path],
    version: str,
    out_root: Path = OUT,
    groups_path: Path = G0_GROUPS_FILE,
    source_report_path: Optional[Path] = None,
    pin_v4: bool = False,
    drop_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a minimal deterministic decontaminated G0 dataset revision from a frozen source version.

    Excludes the union of non-``keep`` IDs across ``sealed_paths`` (plus any explicit ``drop_ids``) and replaces
    each excluded slot IN-PLACE with the next distinct already-cleared base replay row in
    ``salted_order(REPLAY_SALT, id)`` order (``#repeatN``, max multiplicity 2). Zero new unchecked source text enters,
    all remaining row indices stay intact under ``seed=42``, and all source-version artifacts are preserved untouched.
    """
    import wave_g_train as train  # noqa: PLC0415

    source_dataset_dir = Path(source_dataset_dir)
    source_training_rows = Path(source_training_rows)
    source_id_map = Path(source_id_map)
    out_root = Path(out_root)
    groups_path = Path(groups_path)

    out_ds_dir = out_root / f"g0_dataset_{version}"
    out_rows_path = out_root / f"g0_training_rows_{version}.jsonl"
    out_map_path = out_root / f"g0_id_text_map_{version}.jsonl"
    out_src_path = out_root / f"g0_source_texts_{version}.jsonl"
    out_manifest_path = out_root / f"manifest_g0_{version}.json"

    src_paths = {
        source_dataset_dir.resolve(),
        (source_dataset_dir / train.ROWS_FILE).resolve(),
        source_training_rows.resolve(),
        source_id_map.resolve(),
    }
    dst_paths = {
        out_ds_dir.resolve(),
        out_rows_path.resolve(),
        out_map_path.resolve(),
        out_src_path.resolve(),
        out_manifest_path.resolve(),
    }
    if src_paths & dst_paths:
        raise ValueError("refusing to overwrite source G0 version; choose a distinct --version")

    src_ds_rows_path = source_dataset_dir / train.ROWS_FILE
    src_heldout_path = source_dataset_dir / train.HELDOUT_FILE
    src_manifest_path = source_dataset_dir / train.MANIFEST_FILE
    src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))

    if pin_v4:
        checks = {
            "training_rows": (source_training_rows, G0_V4_EXPECTED_SHA256["training_rows"]),
            "id_text_map": (source_id_map, G0_V4_EXPECTED_SHA256["id_text_map"]),
            "dataset_rows": (src_ds_rows_path, G0_V4_EXPECTED_SHA256["dataset_rows"]),
            "groups": (groups_path, G0_V4_EXPECTED_SHA256["groups"]),
        }
        for label, (path, expected_sha) in checks.items():
            actual = _sha256_file_stream(path)
            if actual != expected_sha:
                raise ValueError(f"frozen G0 v4 {label} SHA-256 mismatch: {actual} != {expected_sha}")
        if src_manifest.get("dataset_sha256") != G0_V4_DATASET_SHA256:
            raise ValueError(
                f"frozen G0 v4 dataset_sha256 mismatch: {src_manifest.get('dataset_sha256')} != {G0_V4_DATASET_SHA256}"
            )

    stored = wave_f.read_jsonl(src_ds_rows_path)
    heldout = train.read_jsonl(src_heldout_path)
    messages_list = wave_f.read_jsonl(source_training_rows)
    messages = {str(r["id"]): r for r in messages_list}
    stored_ids = [str(r["id"]) for r in stored]
    if len(set(stored_ids)) != len(stored_ids) or set(messages) != set(stored_ids):
        raise ValueError("source G0 rows.jsonl and training_rows.jsonl do not hold identical unique ids")

    if not sealed_paths:
        raise ValueError("at least one --sealed report is required")
    sealed_records = []
    sealed_dropped_set: set[str] = set()
    sealed_reasons: dict[str, dict[str, str]] = {}
    for sp in sealed_paths:
        sp = Path(sp)
        rep = json.loads(sp.read_text(encoding="utf-8"))
        decisions = rep.get("decisions") or {}
        if set(decisions) != set(stored_ids):
            raise ValueError(f"sealed report {sp} decisions ids do not match source G0 dataset ids")
        agg = rep.get("aggregate") or {}
        if agg.get("excluded_without_text", 0) or agg.get("excluded_hash", 0) or agg.get("excluded_id", 0):
            raise ValueError(f"sealed report {sp} contains invalid candidate exclusions: {agg}")
        dropped_here = sorted(k for k, v in decisions.items() if v != "keep")
        sealed_dropped_set.update(dropped_here)
        for eid in dropped_here:
            sealed_reasons.setdefault(eid, {})[_rel(sp)] = str((rep.get("reasons") or {}).get(eid, "exclude"))
        sealed_records.append({
            "path": _rel(sp),
            "sha256": _sha256_file_stream(sp),
            "kept": int(agg.get("kept", 0)),
            "excluded": int(agg.get("excluded", 0)),
            "excluded_overlap": int(agg.get("excluded_overlap", 0)),
            "reference_texts_scanned": int(agg.get("reference_texts_scanned", 0)),
            "dropped_ids": dropped_here,
        })

    extra_drops = sorted(set(drop_ids))
    unknown_extra = [eid for eid in extra_drops if eid not in messages]
    if unknown_extra:
        raise ValueError(f"--drop-id not found in source dataset: {unknown_extra}")
    dropped = sorted(sealed_dropped_set | set(extra_drops))
    if not dropped:
        raise ValueError("no exclusions found in sealed reports or --drop-id; nothing to decontaminate")

    dropped_set = set(dropped)
    existing_repeats = [r for r in stored if r["id"] not in dropped_set and r["wave_g"].get("repeat_of")]
    already_repeated_bases = {str(r["wave_g"]["repeat_of"]) for r in existing_repeats}
    next_repeat_index = len(existing_repeats) + 1
    replay_candidates = sorted(
        (
            r for r in stored
            if r["id"] not in dropped_set
            and r["wave_g"]["kind"] == "replay"
            and not r["wave_g"].get("repeat_of")
            and r["id"] not in already_repeated_bases
        ),
        key=lambda r: train.salted_order(train.REPLAY_SALT, str(r["id"])),
    )
    if len(replay_candidates) < len(dropped):
        raise ValueError("insufficient unique cleared base replay rows to fill excluded slots with multiplicity <= 2")

    fills: list[dict[str, Any]] = []
    replacements_by_dropped: dict[str, dict[str, Any]] = {}
    for k, (eid, base_row) in enumerate(zip(dropped, replay_candidates[: len(dropped)])):
        new_id = f"{base_row['id']}#repeat{next_repeat_index + k}"
        fill_row = {
            **base_row,
            "id": new_id,
            "wave_g": {**base_row["wave_g"], "repeat_of": base_row["id"]},
        }
        fills.append(fill_row)
        replacements_by_dropped[eid] = fill_row

    final: list[dict[str, Any]] = []
    replaced_slots: list[dict[str, Any]] = []
    for idx, row in enumerate(stored):
        rid = str(row["id"])
        if rid in replacements_by_dropped:
            rep_row = replacements_by_dropped[rid]
            final.append(rep_row)
            replaced_slots.append({
                "row_index": idx,
                "excluded_id": rid,
                "excluded_category": row["category"],
                "excluded_supervised_tokens": int(row["wave_g"]["supervised_tokens"]),
                "excluded_rendered_tokens": int(row["wave_g"]["rendered_tokens"]),
                "reasons": sealed_reasons.get(rid, {}),
                "replacement_id": rep_row["id"],
                "replacement_repeat_of": rep_row["wave_g"]["repeat_of"],
                "replacement_category": rep_row["category"],
                "replacement_supervised_tokens": int(rep_row["wave_g"]["supervised_tokens"]),
                "replacement_rendered_tokens": int(rep_row["wave_g"]["rendered_tokens"]),
            })
        else:
            final.append(row)

    final_ids = [str(r["id"]) for r in final]
    if len(final) != len(stored) or len(set(final_ids)) != len(final):
        raise RuntimeError("final G0 dataset row count or unique id invariant violated")
    if set(final_ids) & dropped_set:
        raise RuntimeError("excluded id survived into final G0 dataset")

    sup_total = sum(int(r["wave_g"]["supervised_tokens"]) for r in final)
    sup_replay = sum(int(r["wave_g"]["supervised_tokens"]) for r in final if r["wave_g"]["kind"] == "replay")
    sup_math = sum(int(r["wave_g"]["supervised_tokens"]) for r in final if r["wave_g"]["kind"] != "replay")
    g1_info = src_manifest.get("g1") or {}
    g1_tokens = int(g1_info.get("supervised_tokens", 0))
    rel_diff_vs_g1 = round((sup_total - g1_tokens) / g1_tokens, 5) if g1_tokens else None
    all_repeats = [r for r in final if r["wave_g"].get("repeat_of")]
    prev_ds_sha = train.dataset_sha256(
        [{k: r.get(k) for k in train.STORED_COLUMNS} for r in stored], heldout
    )

    ds_report = {
        "version": version,
        "source_dataset_dir": _rel(source_dataset_dir),
        "previous_dataset_sha256": prev_ds_sha,
        "previous_supervised_tokens_train": sum(int(r["wave_g"]["supervised_tokens"]) for r in stored),
        "rule": (
            "minimal in-place decontamination of frozen source G0: exclude owner-flagged overlap IDs and fill each "
            "slot at its exact original index with the next distinct already-cleared base replay row in "
            "sha256('wave_g|replay|' + id) order (max multiplicity 2, zero new unchecked text)"
        ),
        "tolerance": src_manifest.get("tolerance", train.EXPOSURE_TOLERANCE),
        "sealed_reports": sealed_records,
        "sealed_exclusions": sorted(sealed_dropped_set),
        "explicit_exclusions": extra_drops,
        "all_exclusions": dropped,
        "replaced_slots": replaced_slots,
        "repeated_cleared_replay_rows": [r["wave_g"]["repeat_of"] for r in all_repeats],
        "repeated_cleared_replay_ids": [r["id"] for r in all_repeats],
        "extra_cleared_replay_repeats_vs_g1": [r["id"] for r in fills],
        "max_replay_multiplicity": 2 if all_repeats else 1,
        "g1": g1_info,
        "g0": {
            "rows": len(final),
            "supervised_tokens": sup_total,
            "by_stratum": {"replay": sup_replay, "math": sup_math},
            "rows_by_kind": {
                "replay": sum(r["wave_g"]["kind"] == "replay" for r in final),
                "continuation_math": sum(r["wave_g"]["kind"] != "replay" for r in final),
            },
        },
        "relative_difference_vs_g1": rel_diff_vs_g1,
        "within_g1_tolerance": (
            abs(rel_diff_vs_g1) <= float(src_manifest.get("tolerance", train.EXPOSURE_TOLERANCE))
            if rel_diff_vs_g1 is not None
            else None
        ),
        "identical_update_count": True,
        "identical_replay_ids": False,
        "steps": int(src_manifest.get("steps", 150)),
        "supervised_tokens_train": sup_total,
        "realized_shares": realized_shares(final),
    }

    manifest = train.write_dataset(out_ds_dir, final, heldout, ds_report)
    train.verify_dataset_dir(out_ds_dir / train.DATASET_DIR, manifest["dataset_sha256"])

    # Write messages-format training_rows and id_text_map matching v4 schema exactly
    msg_out_rows: list[dict[str, Any]] = []
    map_out_rows: list[dict[str, Any]] = []
    for row in final:
        msgs = json.loads(row["messages"])
        tools = json.loads(row["tools"]) if row.get("tools") else None
        msg_rec: dict[str, Any] = {
            "id": row["id"],
            "category": row["category"],
            "source": row["source"],
            "messages": msgs,
        }
        if tools is not None:
            msg_rec["tools"] = tools
        msg_out_rows.append(msg_rec)
        user_text = next(m["content"] for m in msgs if m.get("role") == "user")
        map_out_rows.append({
            "id": row["id"],
            "category": row["category"],
            "source": row["source"],
            "text_sha256": wave_g.sha256_text(user_text),
        })
    wave_f.write_jsonl(out_rows_path, msg_out_rows)
    wave_f.write_jsonl(out_map_path, map_out_rows)

    src_report = build_g0_source_texts(
        out_rows_path,
        out_map_path,
        out_src_path,
        dataset_rows_path=out_ds_dir / train.ROWS_FILE,
        groups_path=groups_path,
    )
    if source_report_path is not None:
        source_report_path = Path(source_report_path)
        source_report_path.parent.mkdir(parents=True, exist_ok=True)
        source_report_path.write_text(json.dumps(src_report, indent=2) + "\n", encoding="utf-8")

    summary = {
        "version": version,
        "dataset": _rel(out_ds_dir),
        "dataset_sha256": manifest["dataset_sha256"],
        "previous_dataset_sha256": prev_ds_sha,
        "g0_dataset_rows": {"path": _rel(out_ds_dir / train.ROWS_FILE), "sha256": _sha256_file_stream(out_ds_dir / train.ROWS_FILE)},
        "g0_heldout": {"path": _rel(out_ds_dir / train.HELDOUT_FILE), "sha256": _sha256_file_stream(out_ds_dir / train.HELDOUT_FILE)},
        "g0_training_rows": {"path": _rel(out_rows_path), "sha256": _sha256_file_stream(out_rows_path)},
        "g0_id_text_map": {"path": _rel(out_map_path), "sha256": _sha256_file_stream(out_map_path)},
        "g0_source_texts": {"path": _rel(out_src_path), "sha256": _sha256_file_stream(out_src_path)},
        "candidate_texts_indexed": src_report["candidate_texts_indexed"],
        "math_raw_prompts_recovered": src_report["math_raw_prompts_recovered"],
        "math_whitespace_variants": src_report["math_whitespace_variants"],
        "by_category": src_report["by_category"],
        "screen_hash_status": src_report["screen_hash_status"],
        "all_exclusions": dropped,
        "replaced_slots": replaced_slots,
        "g0": ds_report["g0"],
        "g1": ds_report["g1"],
        "relative_difference_vs_g1": rel_diff_vs_g1,
        "within_g1_tolerance": ds_report["within_g1_tolerance"],
        "sealed_reports": sealed_records,
    }
    out_manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def finalize_g0_command(args: argparse.Namespace) -> int:
    summary = finalize_g0(
        source_dataset_dir=Path(args.source_dir),
        source_training_rows=Path(args.source_messages),
        source_id_map=Path(args.source_id_map),
        sealed_paths=[Path(p) for p in args.sealed],
        version=args.version,
        out_root=Path(args.out_root),
        groups_path=Path(args.groups),
        source_report_path=Path(args.source_report) if args.source_report else None,
        pin_v4=bool(args.pin_v4),
        drop_ids=list(args.drop_id or []),
    )
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch-generations", help="OpenR1 generations column for eligible rows only")
    commands.add_parser("prepare", help="candidates, checks, decontamination, Baseten verification items")
    building = commands.add_parser("build", help="grade, select, build-g1, audit, manifest")
    building.add_argument("--steps", type=int, default=None, choices=[150, 160, 170, 180, 190, 200])
    building.add_argument("--margin-rows", type=int, default=10, help="math rows past the planned count in its file")
    building.add_argument("--exclude", default=None, help="JSON {exclusions: [{id, reason}]} of candidates never selected")
    building.add_argument("--audit-salt", default=None, help="salt of the audit sample, for a fresh packet of a new version")
    building.add_argument("--version", default="v1", help="dataset version recorded in the manifest")
    finalizing = commands.add_parser("finalize", help="drop sealed and/or explicit audit exclusions from a version")
    finalizing.add_argument("--sealed", required=True)
    finalizing.add_argument("--version", required=True)
    finalizing.add_argument("--source-version", default=None, help="version suffix to read from (e.g. v3); default v2")
    finalizing.add_argument("--drop-id", action="append", default=[], help="explicit audit-flagged row ID to drop; repeatable")
    g0_fin = commands.add_parser("finalize-g0", help="minimal in-place decontamination of a frozen G0 version")
    g0_fin.add_argument("--source-dir", default=str(OUT / "g0_dataset_v4"))
    g0_fin.add_argument("--source-messages", default=str(OUT / "g0_training_rows_v4.jsonl"))
    g0_fin.add_argument("--source-id-map", default=str(OUT / "g0_id_text_map_v4.jsonl"))
    g0_fin.add_argument("--sealed", action="append", required=True, help="owner-operated sealed report JSON; repeatable")
    g0_fin.add_argument("--version", required=True, help="new version suffix (e.g. v5)")
    g0_fin.add_argument("--out-root", default=str(OUT))
    g0_fin.add_argument("--groups", default=str(G0_GROUPS_FILE))
    g0_fin.add_argument("--source-report", default=None, help="optional path for build-g0-source-texts report JSON")
    g0_fin.add_argument("--pin-v4", action="store_true", help="verify frozen G0 v4 input SHA-256 pins before writing")
    g0_fin.add_argument("--drop-id", action="append", default=[], help="optional extra row ID to exclude")
    g0_src = commands.add_parser("build-g0-source-texts", help="reconstruct verified texts-schema source-texts JSONL for G0")
    g0_src.add_argument("--training-rows", default=str(OUT / "g0_training_rows_v4.jsonl"))
    g0_src.add_argument("--id-text-map", default=str(OUT / "g0_id_text_map_v4.jsonl"))
    g0_src.add_argument("--dataset-rows", default=str(OUT / "g0_dataset_v4" / "rows.jsonl"))
    g0_src.add_argument("--groups", default=str(G0_GROUPS_FILE))
    g0_src.add_argument("--out", default=str(OUT / "g0_source_texts_v4.jsonl"))
    g0_src.add_argument("--report", default=None, help="optional path to write the JSON verification report")
    g0_src.add_argument("--pin-v4", action="store_true", help="enforce the frozen G0 v4 input SHA-256 digests")
    g0_src.add_argument("--expected-training-rows-sha256", default=None)
    g0_src.add_argument("--expected-id-map-sha256", default=None)
    g0_src.add_argument("--expected-dataset-rows-sha256", default=None)
    g0_src.add_argument("--expected-groups-sha256", default=None)
    args = parser.parse_args(argv)
    if args.command == "fetch-generations":
        print(json.dumps(fetch_generations(load_config()), indent=2))
        return 0
    return {
        "prepare": prepare,
        "build": build,
        "finalize": finalize,
        "finalize-g0": finalize_g0_command,
        "build-g0-source-texts": build_g0_source_texts_command,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
