"""Wave F Type-I mining: stock BF16 and H3-QAT-4 each answer the pilot pool once; a Type-I item is one stock BF16
answers correctly and H3-QAT-4 does not.

    python scripts/edgethink/wave_f_pool.py build                                  # the pool and its request file
    python scripts/edgethink/wave_f_mining.py plan                                 # dry run: job, inputs, cost
    python scripts/edgethink/wave_f_mining.py plan --launch [--wait]              # upload the inputs, submit
    python scripts/edgethink/wave_f_mining.py score --reference <stock completions> --candidate <h3 completions>

One Hugging Face job (``rtx-pro-6000``, Halo's vLLM image) under a hard ``$2.00`` cap. It runs Wave C's serving path
(``h3_affine_23``): the H3-QAT master (``c109dac1...bc34``) is checked against its training record and laid over the
stock snapshot, ``h3_qat_ple_int4`` is packed on the published affine W3 grid (``3049efa3...84bc``), required to
dequantize to the trained digest and probed for its kernels, then answers the pool; stock BF16, served from the same
snapshot, answers it after. One sample per prompt and model, the frozen evaluation's server and sampling, the prompts
rendered as the frozen queue renders them (thinking on). Outputs go to ``wave_f/pilot/`` in the bucket.

Type-I items show where the quantized file fails and stock does not. They do not show that quantization caused the
failure: the two files also differ by the H3-QAT training lineage.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import shutil
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402
import wave_f_pool as pool_builder  # noqa: E402
from evaluation.general_retention import extract_option_letter, split_thinking_response  # noqa: E402
from evaluation.parsing import (  # noqa: E402
    answers_match,
    compute_degenerate_loop_rate,
    extract_boxed_answer,
    parse_gemma4_thinking,
)

BUCKET = "johannn05/edgethink-runs"
REMOTE_ROOT = "wave_f/pilot"
CANDIDATE = "h3_qat_ple_int4"
REFERENCE = "stock_bf16"
REQUEST_LABEL = "wave_f_pilot"
REQUESTS_INPUT = f"requests_{REQUEST_LABEL}.jsonl"
QAT_TRAIN_REMOTE = "h3_qat_23/train"
MASTER_SHA256 = "c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34"
TRAINED_DECODER_SHA256 = "441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe"
AFFINE_PARAMS_SHA256 = "3049efa31c09ab22df4f730dbdecd90fe020cbcb9cd14d419d2aab4e4f7784bc"
FLAVOR = "rtx-pro-6000"
HF_CAP_DOLLARS = 2.00
WORK = "/tmp/wave_f"
MAX_REQUESTS = 160
# Minutes the job is given per part, over Wave C's measured times (setup ~5 min, pack 73 s, reference 23 s, probe
# 190 s, a 710-prompt evaluation 175 s server start + 223 s generation); one evaluation per model.
JOB_MINUTES = {"setup": 6, "pack": 3, "reference": 3, "probe": 5, "eval_per_model": 8, "slack": 3}
STAGED_BYTES = int(5e6)
# Mean generated tokens per prompt on the frozen seed-0 queue (dev_math, MMLU-Pro), measured from
# artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4 and artifacts/gate4_pilots/bf16_rtx_seed0.
MEAN_TOKENS = {CANDIDATE: {"math": 3647, "knowledge": 1817}, REFERENCE: {"math": 3231, "knowledge": 1603}}
MEASURED_SECONDS = {"setup": 300, "pack": 73, "reference": 23, "probe": 190, "server_ready": 175}
MEASURED_TOKENS_PER_SECOND = 5100  # 710 prompts at concurrency 96 on rtx-pro-6000 (H3-QAT-4, seed 0)
TAIL_SECONDS = 180  # assumed: the last 8,192-token completion of a small queue, not measured
# Reasoning-validity screen of a corrective target (stock BF16's own completion of a Type-I item).
TARGET_MAX_TOKENS = {"math": 6144, "knowledge": 3072}
TARGET_MAX_ANSWER_CHARS = 2000
CLASSES = ("type_i", "type_ii", "both_correct", "both_wrong", "type_i_relaxed_only", "type_ii_relaxed_only")


# ---------------------------------------------------------------------------
# Cap and plan
# ---------------------------------------------------------------------------


def timeout_minutes(requests: int) -> int:
    """The job's time limit for a pool of ``requests`` prompts. Raises ``ValueError`` outside 1 to
    ``MAX_REQUESTS``, where the per-model evaluation allowance was not sized."""
    if not 1 <= int(requests) <= MAX_REQUESTS:
        raise ValueError(f"the pilot job is sized for 1 to {MAX_REQUESTS} prompts, got {requests}")
    parts = ("setup", "pack", "reference", "probe", "slack")
    return sum(JOB_MINUTES[part] for part in parts) + 2 * JOB_MINUTES["eval_per_model"]


def worst_case_dollars(minutes: float, flavor: str = FLAVOR) -> float:
    return float(minutes) * vllm_jobs.DOLLARS_PER_HOUR[flavor] / 60.0


def require_hard_cap(minutes: float, spent_dollars: float = 0.0, cap: float = HF_CAP_DOLLARS) -> float:
    """The worst-case total once a job of ``minutes`` runs to its limit. Raises ``ValueError`` over ``cap``."""
    total = float(spent_dollars) + worst_case_dollars(minutes)
    if total > cap + 1e-9:
        raise ValueError(f"${spent_dollars:.2f} spent plus a ${worst_case_dollars(minutes):.2f} worst case is "
                         f"${total:.2f}, over the ${cap:.2f} cap of Wave F mining")  # fmt: skip
    return total


def expected_run(strata: Mapping[str, int]) -> dict[str, Any]:
    """Tokens, seconds and dollars the job is expected to take for a pool with ``strata`` prompts per stratum."""
    tokens = {model: sum(MEAN_TOKENS[model][s] * n for s, n in strata.items()) for model in MEAN_TOKENS}
    generation = {
        model: max(count / MEASURED_TOKENS_PER_SECOND, 0.0) + TAIL_SECONDS for model, count in tokens.items()
    }
    seconds = sum(MEASURED_SECONDS[part] for part in ("setup", "pack", "reference", "probe"))
    seconds += sum(MEASURED_SECONDS["server_ready"] + generation[model] for model in generation)
    return {
        "completion_tokens": tokens, "generation_seconds": {m: round(s) for m, s in generation.items()},
        "seconds": round(seconds), "dollars": round(worst_case_dollars(seconds / 60.0), 2),
        "basis": "means of the frozen seed-0 queue; the tail of a small queue is assumed",
    }  # fmt: skip


def run_name(run_tag: str) -> str:
    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} is not a plain name")
    return f"{REMOTE_ROOT}/mining_{run_tag}"


def job_bundle(requests_sha256: str, requests: int, run_tag: str = "seed0") -> bundles.Bundle:
    """The mining job. Raises ``ValueError`` on a pool the job is not sized for or over the hard cap."""
    import h3_affine_23 as wave_c  # noqa: PLC0415 - needs torch and the deployment stack

    minutes = timeout_minutes(requests)
    require_hard_cap(minutes)
    remote, mount = run_name(run_tag), jobs.OUTPUT_MOUNT
    shell = (
        f"python3 -u scripts/edgethink/wave_f_mining.py run-job --train-dir {mount}/{QAT_TRAIN_REMOTE} "
        f"--calibration-dir {mount}/{wave_c.CALIBRATION_REMOTE} --publish-dir {mount}/{remote} "
        f"--budget-seconds {minutes * 60 - 120} --requests-sha256 {requests_sha256}"
    )
    return bundles.Bundle(
        name=f"edgethink-wave-f-mining-{run_tag}".replace("_", "-"), flavor=FLAVOR, image=jobs.VLLM_IMAGE,
        timeout_minutes=minutes, remote=remote, cap_dollars=HF_CAP_DOLLARS, staged_bytes=STAGED_BYTES,
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}, shell=shell,
    )  # fmt: skip


def job_uploads(requests_file: Path) -> dict[str, Path]:
    """The frozen seed-0 queue (for the kernel probe's prompts), serving and sanity prompts, the stock BF16 parity
    record and the pilot's request file. Raises ``ValueError`` on a frozen file that is not the frozen one."""
    import conventional_w4_23 as control  # noqa: PLC0415
    import h3_affine_23 as wave_c  # noqa: PLC0415

    return {**control.deploy_uploads(), "stock_bf16_parity.json": wave_c.STOCK_PARITY, REQUESTS_INPUT: requests_file}


def result_files() -> tuple[str, ...]:
    return (
        "report.json", f"{CANDIDATE}_pack.json", f"{CANDIDATE}_reference.json",
        *(f"{model}_{REQUEST_LABEL}.{kind}" for model in (CANDIDATE, REFERENCE)
          for kind in ("completions.jsonl", "summary.json")),
    )  # fmt: skip


def requests_strata(requests: Sequence[Mapping[str, Any]], items: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Prompts per stratum. Raises ``ValueError`` when a request is not an item of the pool or a prompt repeats."""
    ids = [str(row["id"]) for row in requests]
    if len(set(ids)) != len(ids):
        raise ValueError("the request file repeats an id")
    missing = [identifier for identifier in ids if identifier not in items]
    if missing:
        raise ValueError(f"{len(missing)} requests are not items of the pool, e.g. {missing[:3]}")
    return dict(Counter(items[identifier]["stratum"] for identifier in ids))


def plan(args: argparse.Namespace) -> int:
    try:
        requests_file, pool_file = Path(args.requests), Path(args.pool)
        requests = pool_builder.read_jsonl(requests_file)
        items = {item["id"]: item for item in pool_builder.read_jsonl(pool_file)}
        strata = requests_strata(requests, items)
        digest = pool_builder.file_sha256(requests_file)
        bundle = job_bundle(digest, len(requests), args.run_tag)
        record = bundles.launch(
            bundle, args.bucket, job_uploads(requests_file), submit=args.launch, wait=args.wait,
            spent_dollars=args.spent_dollars, results=result_files(), out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )  # fmt: skip
    except (ValueError, RuntimeError, OSError) as error:
        print(f"stopped: {error}")
        return 2
    summary = {
        **record, "requests": len(requests), "requests_sha256": digest, "strata": strata,
        "models": [CANDIDATE, REFERENCE], "samples_per_prompt": 1, "hard_cap_dollars": HF_CAP_DOLLARS,
        "expected": expected_run(strata),
    }  # fmt: skip
    print(json.dumps(summary, indent=2, default=str))
    return 0


# ---------------------------------------------------------------------------
# Inside the job
# ---------------------------------------------------------------------------


def run_job(args: argparse.Namespace) -> int:
    """Inside the ``rtx-pro-6000`` job: verify and overlay the H3-QAT master, pack and gate ``h3_qat_ple_int4``,
    answer the pool with it and then with stock BF16, publishing ``report.json`` after each part."""
    import combined_deploy_21c3 as c3  # noqa: PLC0415
    import conventional_w4_23 as control  # noqa: PLC0415
    import deploy_bench_22f as bench  # noqa: PLC0415
    import h3_affine_23 as wave_c  # noqa: PLC0415
    import humming_int3_probe_21c1 as c1  # noqa: PLC0415

    started = time.monotonic()
    work, io_dir = Path(WORK), Path(bundles.IO_DIR)
    out, publish_dir = work / "out", Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"stage": "wave_f_mining", "models": [CANDIDATE, REFERENCE], "steps": [],
                              "budget_seconds": args.budget_seconds, "passed": False}  # fmt: skip

    def remaining() -> float:
        return float(args.budget_seconds) - (time.monotonic() - started)

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    try:
        requests = io_dir / REQUESTS_INPUT
        c1.verify_sha256(requests, args.requests_sha256, "the Wave F pilot request file")
        source, trained = control.overlay_source(Path(args.train_dir), work)
        if trained["decoder_master"]["sha256"] != MASTER_SHA256 or trained["final_snap_sha256"] != TRAINED_DECODER_SHA256:
            raise RuntimeError("the staged master is not the post-Wave-D H3-QAT master")
        report["master"] = {**trained["decoder_master"], "trained_snap_sha256": trained["final_snap_sha256"]}
        affine_params = work / wave_c.AFFINE_PARAMS_FILE
        shutil.copy2(Path(args.calibration_dir) / wave_c.AFFINE_PARAMS_FILE, affine_params)
        c1.verify_sha256(affine_params, AFFINE_PARAMS_SHA256, "the published affine W3 parameters")
        publish()
        plan_spec = {
            "affine_params": str(affine_params),
            "requests": {REQUEST_LABEL: str(requests), "seed0": str(io_dir / "requests_seed0.jsonl")},
            "sanity": json.loads((io_dir / "sanity.json").read_text(encoding="utf-8")),
            "concurrency": bench.EVAL_CONCURRENCY,
        }
        prompts_file = c3._prepare_prompts_bundle(io_dir / "requests_seed0.jsonl", out)
        sources = {bench.H3_QAT_MASTER: source, "stock": work / "stock"}
        parity = ((bench.TARGETS[CANDIDATE].parity_key, str(io_dir / "stock_bf16_parity.json")),)
        steps = (
            bench.Step(CANDIDATE, probe=True, evals=(REQUEST_LABEL,), parity_refs=parity),
            bench.Step(REFERENCE, evals=(REQUEST_LABEL,)),
        )
        for step in steps:
            record: dict[str, Any] = {"target": step.target}
            report["steps"].append(record)
            gate = functools.partial(
                wave_c.check_trained_digest, name=CANDIDATE, affine_params=affine_params,
                trained_snap_sha256=trained["final_snap_sha256"], out=out, record=record, remaining=remaining,
                publish=publish,
            )  # fmt: skip
            record["verdict"] = bench._run_step(
                dataclasses.asdict(step), plan_spec, record, work=work, out=out, sources=sources,
                prompts_file=prompts_file, remaining=remaining, publish=publish,
                after_pack=gate if step.target == CANDIDATE else None,
            )  # fmt: skip
            publish()
            if record["verdict"] != "COMPLETED":
                break  # without the candidate's answers no item can be classified
        report["passed"] = len(report["steps"]) == len(steps) and all(
            record["verdict"] == "COMPLETED" for record in report["steps"]
        )
    except Exception as error:  # noqa: BLE001 - the record must say why the job stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        for scratch in ("source", "stock"):
            shutil.rmtree(work / scratch, ignore_errors=True)
        publish()
    print(json.dumps({key: report.get(key) for key in ("stage", "passed", "error")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


# ---------------------------------------------------------------------------
# Scoring (local)
# ---------------------------------------------------------------------------


def grade(item: Mapping[str, Any], completion: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """One completion of one item, graded as the frozen evaluation grades its suite.

    Math: ``correct`` is the frozen dev_math reading (thinking-compliant, boxed, locked grader); ``correct_relaxed``
    also accepts a finished, unboxed completion whose closing lines state the gold answer. Multiple choice:
    ``correct`` (and ``correct_relaxed``) is the frozen MMLU-Pro reading, the extracted letter equal to the key.
    A missing or failed completion is ``missing`` and is never correct.
    """
    import unboxed_answer_audit as unboxed  # noqa: PLC0415

    if not completion or "error" in completion or not isinstance(completion.get("text"), str):
        return {"missing": True, "correct": False, "correct_relaxed": False, "valid_format": False,
                "truncated": None, "num_tokens": None, "mode_compliant": False}  # fmt: skip
    text, truncated = completion["text"], bool(completion.get("truncated"))
    base = {"missing": False, "truncated": truncated, "num_tokens": int(completion.get("num_tokens") or 0)}
    if item["stratum"] == "math":
        parsed = parse_gemma4_thinking(text)
        boxed = extract_boxed_answer(parsed.answer_text) if parsed.compliant and parsed.answer_text else None
        strict = boxed is not None and bool(answers_match(boxed, str(item["answer"])))
        relaxed = strict or (boxed is None and not truncated and unboxed.relaxed_match(text, str(item["answer"])) is not None)
        return {**base, "correct": strict, "correct_relaxed": relaxed, "valid_format": boxed is not None,
                "mode_compliant": parsed.compliant}  # fmt: skip
    mode = split_thinking_response(text, True)
    letter = extract_option_letter(mode.response, len(item["options"]))
    correct = letter is not None and letter == item["answer"]
    return {**base, "correct": correct, "correct_relaxed": correct, "valid_format": letter is not None,
            "mode_compliant": mode.mode_compliant}  # fmt: skip


def classify(reference_correct: bool, candidate_correct: bool) -> str:
    """``type_i``: the reference right and the candidate wrong; ``type_ii`` the reverse."""
    if reference_correct and not candidate_correct:
        return "type_i"
    if candidate_correct and not reference_correct:
        return "type_ii"
    return "both_correct" if reference_correct else "both_wrong"


def type_i_class(item: Mapping[str, Any], reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> str:
    """The primary reading. Multiple choice: :func:`classify` on the frozen reading. Math: ``type_i`` is stock
    strict-correct (a boxed answer a target can carry) and H3-QAT-4 wrong even by the relaxed reading (a real miss,
    not a formatting one), ``type_ii`` the reverse; ``both_correct`` / ``both_wrong`` by the relaxed reading; a
    side right only by the relaxed reading against a miss is ``type_i_relaxed_only`` / ``type_ii_relaxed_only``."""
    if item["stratum"] != "math":
        return classify(reference["correct"], candidate["correct"])
    if reference["correct"] and not candidate["correct_relaxed"]:
        return "type_i"
    if candidate["correct"] and not reference["correct_relaxed"]:
        return "type_ii"
    if reference["correct_relaxed"] and candidate["correct_relaxed"]:
        return "both_correct"
    if not reference["correct_relaxed"] and not candidate["correct_relaxed"]:
        return "both_wrong"
    return "type_i_relaxed_only" if reference["correct_relaxed"] else "type_ii_relaxed_only"


def target_screen(item: Mapping[str, Any], reference: Mapping[str, Any], completion: Mapping[str, Any]) -> dict[str, Any]:
    """Whether stock BF16's completion of an item may serve as a corrective target, and every reason it may not:
    strictly correct, one thought block, finished, within the stratum's token cap, a short final answer and no
    degenerate loop (an 8-gram five times or a 16-gram three times)."""
    reasons = []
    text = str(completion.get("text") or "") if completion else ""
    if reference["missing"] or not reference["correct"]:
        reasons.append("not_strictly_correct")
    if text.count("<|channel>") != 1 or text.count("<channel|>") != 1:
        reasons.append("not_exactly_one_thought_block")
    if reference.get("truncated"):
        reasons.append("truncated")
    if (reference.get("num_tokens") or 0) > TARGET_MAX_TOKENS[item["stratum"]]:
        reasons.append("over_token_cap")
    answer = text.split("<channel|>", 1)[1] if "<channel|>" in text else text
    if len(answer.strip()) > TARGET_MAX_ANSWER_CHARS:
        reasons.append("long_final_answer")
    if text and compute_degenerate_loop_rate([text])["degenerate_loop_rate"] > 0:
        reasons.append("degenerate_loop")
    return {"eligible": not reasons, "reasons": reasons}


def wilson(successes: int, total: int, z: float = 1.96) -> Optional[list[float]]:
    if total == 0:
        return None
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts of the four classes, the Type-I yield with its Wilson 95% interval, the yield of Type-I items whose
    stock completion passes the target screen, and each model's accuracy; over paired rows only."""
    paired = [row for row in rows if not row["reference"]["missing"] and not row["candidate"]["missing"]]
    counts = Counter(row["class"] for row in paired)
    eligible = sum(row["class"] == "type_i" and row["target"]["eligible"] for row in paired)
    n = len(paired)
    return {
        "prompts": len(rows), "paired": n, **{name: counts.get(name, 0) for name in CLASSES},
        "type_i_yield": round(counts.get("type_i", 0) / n, 4) if n else None,
        "type_i_yield_ci95": wilson(counts.get("type_i", 0), n),
        "eligible_type_i": eligible, "eligible_type_i_yield": round(eligible / n, 4) if n else None,
        "eligible_type_i_yield_ci95": wilson(eligible, n),
        "accuracy": {
            model: round(sum(row[model]["correct"] for row in paired) / n, 4) if n else None
            for model in ("reference", "candidate")
        },
        "accuracy_relaxed": {
            model: round(sum(row[model]["correct_relaxed"] for row in paired) / n, 4) if n else None
            for model in ("reference", "candidate")
        },
    }  # fmt: skip


def requests_for_target(target_examples: int, eligible_yield: float) -> int:
    """Paired prompts to mine for ``target_examples`` corrective targets at an eligible Type-I yield."""
    if not 0 < eligible_yield <= 1:
        raise ValueError(f"the eligible Type-I yield must be in (0, 1], got {eligible_yield}")
    return math.ceil(target_examples / eligible_yield)


def score_rows(
    items: Sequence[Mapping[str, Any]],
    reference: Mapping[str, Mapping[str, Any]],
    candidate: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        graded = {"reference": grade(item, reference.get(item["id"])), "candidate": grade(item, candidate.get(item["id"]))}
        row = {"id": item["id"], "stratum": item["stratum"], "source": item["source"], **graded}
        if graded["reference"]["missing"] or graded["candidate"]["missing"]:
            row["class"] = row["class_strict"] = row["class_relaxed"] = "unpaired"
        else:
            row["class"] = type_i_class(item, graded["reference"], graded["candidate"])
            row["class_strict"] = classify(graded["reference"]["correct"], graded["candidate"]["correct"])
            row["class_relaxed"] = classify(
                graded["reference"]["correct_relaxed"], graded["candidate"]["correct_relaxed"]
            )
        row["target"] = target_screen(item, graded["reference"], reference.get(item["id"]) or {})
        rows.append(row)
    return rows


def score(args: argparse.Namespace) -> int:
    from evaluation.parsing import require_locked_math_grader  # noqa: PLC0415

    require_locked_math_grader()
    items = pool_builder.read_jsonl(Path(args.pool))
    reference = {row["id"]: row for row in pool_builder.read_jsonl(Path(args.reference))}
    candidate = {row["id"]: row for row in pool_builder.read_jsonl(Path(args.candidate))}
    rows = score_rows(items, reference, candidate)
    by: dict[str, dict[str, list]] = {"stratum": defaultdict(list), "source": defaultdict(list)}
    for row in rows:
        by["stratum"][row["stratum"]].append(row)
        by["source"][row["source"]].append(row)
    result = {
        "reading": "type_i: stock BF16 right, H3-QAT-4 wrong. Math: stock strict-correct and H3-QAT-4 wrong even "
        "by the relaxed reading. One sample per model and prompt. Type-I items identify capability gaps; they do "
        "not establish quantization causality (the training lineages differ), and a single H3-QAT-4 sample will "
        "be right on resampling for some of them (regression to the mean).",
        "overall": summarize(rows),
        "by_stratum": {name: summarize(group) for name, group in sorted(by["stratum"].items())},
        "by_source": {name: summarize(group) for name, group in sorted(by["source"].items())},
        "strict_and_relaxed_variants": {
            variant: dict(Counter(row[variant] for row in rows)) for variant in ("class_strict", "class_relaxed")
        },
        "target_screen_reasons_on_type_i": dict(Counter(
            reason for row in rows if row["class"] == "type_i" for reason in row["target"]["reasons"]
        )),  # fmt: skip
        "type_i_ids": [row["id"] for row in rows if row["class"] == "type_i"],
        "items": rows,
    }  # fmt: skip
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("overall", "by_stratum")}, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan", help="print the job (dry run); --launch uploads its inputs and submits")
    planning.add_argument("--bucket", default=BUCKET)
    planning.add_argument("--requests", default=str(pool_builder.REQUESTS_FILE))
    planning.add_argument("--pool", default=str(pool_builder.POOL_FILE))
    planning.add_argument("--run-tag", default="seed0")
    planning.add_argument("--spent-dollars", type=float, default=0.0, help="HF dollars Wave F mining already spent")
    planning.add_argument("--launch", action="store_true", help="upload the inputs and submit the job")
    planning.add_argument("--wait", action="store_true", help="with --launch: watch the job and fetch its results")
    running = commands.add_parser("run-job", help="inside the rtx-pro-6000 job")
    running.add_argument("--train-dir", required=True)
    running.add_argument("--calibration-dir", required=True)
    running.add_argument("--publish-dir", required=True)
    running.add_argument("--budget-seconds", type=float, required=True)
    running.add_argument("--requests-sha256", required=True)
    scoring = commands.add_parser("score", help="Type-I yield by stratum and source, from the two completion files")
    scoring.add_argument("--pool", default=str(pool_builder.POOL_FILE))
    scoring.add_argument("--reference", required=True, help=f"{REFERENCE} completions")
    scoring.add_argument("--candidate", required=True, help=f"{CANDIDATE} completions")
    scoring.add_argument("--out", default=str(REPO_ROOT / "logs" / "wave_f" / "mining_score.json"))
    args = parser.parse_args(argv)
    return {"plan": plan, "run-job": run_job, "score": score}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
