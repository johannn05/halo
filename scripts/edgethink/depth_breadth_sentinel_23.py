"""Precision x depth-vs-breadth sentinel: one long sample against a plurality of 2 or 4 short ones, at one token
budget, on two deployed quantizations of one master, Arm B-350, both with the INT8 PLE and the same training history:
the uniform-W3 anchor (fixed affine W3, g32, Humming, packed checkpoint staged in the bucket) and Arm B's codes on the
W3-in-4-bit Marlin path (the mixed W3/W4 grid, g64, packed inside the job). The two differ in grid as well as in
kernel and word width, so "precision" here means the deployed quantization of one master, not word width alone.

    python scripts/edgethink/depth_breadth_sentinel_23.py budget                                      # the caps
    python scripts/edgethink/depth_breadth_sentinel_23.py submit --bucket <user>/<bucket>             # dry run
    python scripts/edgethink/depth_breadth_sentinel_23.py submit --bucket <user>/<bucket> --submit --wait
    python scripts/edgethink/depth_breadth_sentinel_23.py score --run-dir <fetched job dir> --out <json>

Every arm may spend at most ``AGGREGATE_TOKENS`` generated tokens on a problem: K=1 one sample of that length, K=2
two of half, K=4 four of a quarter. The K answers are reduced by a plurality vote that never sees the gold answer.
The job fetches and verifies the anchor, packs the Marlin target with #22F's packer, serves each with #22F's server and stores timed completions; grading
needs the locked math grader and runs on the workstation.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import combined_deploy_21c3 as c3  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import modal_train_eval as modal_eval  # noqa: E402

from evaluation.parsing import extract_boxed_answer, normalize_math_answer, parse_gemma4_thinking  # noqa: E402

AGGREGATE_TOKENS = 16000
ARMS = (1, 2, 4)
PRECISIONS = {"affine_w3": "arm_b_affine_w3_ple_int8", "marlin_w4": "arm_b_marlin_ple_int8"}
# A precision served from a checkpoint already packed and staged in the bucket: its directory and file SHA-256.
STAGED_PACKS = {"affine_w3": (bench.ARM_B_AFFINE_PACKED_BUCKET, bench.ARM_B_AFFINE_PACKED_SHA256)}
CONDITION_NOTE = (
    "Both precisions are deployed quantizations of the one Arm B-350 master with the INT8 PLE. affine_w3 is the "
    "uniform fixed-affine W3 g32 grid on Humming (decoder 785d7c7e...bbf6); marlin_w4 is the mixed W3/W4 g64 grid "
    "stored in 4-bit words on Marlin (decoder 8a09f230...bbdd). They differ in grid as well as kernel and word "
    "width: an interaction is one of the deployed quantization, not of word width alone."
)
SUITE = bench.SERVING_SUITE
SEED_OFFSET = 7_000_003
SATURATED_CONCURRENCY = bench.EVAL_CONCURRENCY
INTERACTIVE_PROMPTS = 12
BUDGET_CAPS = (2048, 3072, 4000, 4096, 6144, 8000, 16000)
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261207
REMOTE_ROOT = "sentinel_23"
WORK = "/tmp/sentinel_23"
HF_CAP_DOLLARS = 4.50
TIMEOUT_MINUTES = 80
JOB_RESERVE_SECONDS = 420
PRIOR_RUNS = tuple(REPO_ROOT / "artifacts" / "deploy_22f" / f"arm_b_mixed_w3w4_ple_int8_seed{s}" for s in (0, 1, 2))


def sample_cap(k: int) -> int:
    """The ``max_tokens`` of each of ``k`` samples: an equal share of ``AGGREGATE_TOKENS``."""
    if k not in ARMS:
        raise ValueError(f"K={k} is not an arm: {ARMS}")
    return AGGREGATE_TOKENS // k


def sample_slot(k: int, index: int) -> int:
    """A number unique to sample ``index`` of arm ``k`` over all arms, so no two samples share a seed."""
    if not 0 <= index < k:
        raise ValueError(f"K={k} has no sample {index}")
    return sum(arm for arm in ARMS if arm < k) + index


def sample_id(k: int, index: int, request_id: str) -> str:
    return f"k{k}s{index}.{request_id}"


def parse_sample_id(identifier: str) -> tuple[int, int, str]:
    """``(K, sample index, request id)`` of a sentinel request id."""
    head, _, request_id = identifier.partition(".")
    arm, _, index = head.removeprefix("k").partition("s")
    return int(arm), int(index), request_id


def sentinel_requests(rows: Sequence[Mapping[str, Any]], k: int) -> list[dict[str, Any]]:
    """The requests of arm ``k``: ``k`` samples of every ``dev_math`` row of the frozen queue, a problem's samples
    adjacent, each with its own seed and the arm's cap."""
    cap = sample_cap(k)
    requests = []
    for row in rows:
        if not str(row["id"]).startswith(f"{SUITE}::"):
            continue
        for index in range(k):
            requests.append({
                **row,
                "id": sample_id(k, index, str(row["id"])),
                "max_tokens": cap,
                "seed": int(row["seed"]) + SEED_OFFSET * (1 + sample_slot(k, index)),
            })  # fmt: skip
    return requests


def budget_report(items: Sequence[Mapping[str, Any]], caps: Sequence[int] = BUDGET_CAPS) -> dict[str, Any]:
    """How many earlier completions each per-sample cap would have cut: of all, and of the strictly correct.

    Each item is ``{"tokens", "strict"}`` of one completion generated under a looser cap. A completion longer
    than the cap counts as truncated by it.
    """
    correct = [item for item in items if item["strict"]]
    rows = {}
    for cap in caps:
        cut_all = sum(int(item["tokens"]) > cap for item in items)
        cut_correct = sum(int(item["tokens"]) > cap for item in correct)
        rows[str(cap)] = {
            "truncated_of_all": cut_all, "truncated_of_all_rate": cut_all / len(items) if items else None,
            "truncated_of_correct": cut_correct,
            "truncated_of_correct_rate": cut_correct / len(correct) if correct else None,
        }  # fmt: skip
    return {
        "completions": len(items), "strict_correct": len(correct), "aggregate_tokens": AGGREGATE_TOKENS,
        "per_sample_cap": {str(k): sample_cap(k) for k in ARMS}, "caps": rows,
    }  # fmt: skip


def vote_of(text: str, truncated: bool) -> Optional[str]:
    """The normalized boxed answer a sample votes for, read as the scorer reads it; ``None`` casts no vote.

    A truncated sample, one that broke the thinking format and one without a closed ``\\boxed{}`` after the
    thought do not vote.
    """
    if truncated:
        return None
    parsed = parse_gemma4_thinking(text)
    boxed = extract_boxed_answer(parsed.answer_text) if parsed.compliant and parsed.answer_text else None
    return normalize_math_answer(boxed) if boxed is not None and boxed.strip() else None


def plurality(votes: Sequence[Optional[str]]) -> dict[str, Any]:
    """The answer most samples voted for, without the gold answer.

    Ties go to the answer whose first vote has the lowest sample index, so the outcome is a function of the
    samples in seed order. ``winner_index`` is that first sample, ``None`` when no sample voted.
    """
    counts = Counter(vote for vote in votes if vote is not None)
    if not counts:
        return {"answer": None, "winner_index": None, "votes": 0, "valid_votes": 0, "tied": False}
    best = max(counts.values())
    leaders = [vote for vote in counts if counts[vote] == best]
    winner = min(leaders, key=votes.index)
    return {
        "answer": winner, "winner_index": votes.index(winner), "votes": best,
        "valid_votes": sum(counts.values()), "tied": len(leaders) > 1,
    }  # fmt: skip


def score_arm(
    records: Sequence[Mapping[str, Any]], graded: Mapping[str, Mapping[str, Any]], k: int
) -> dict[str, dict[str, Any]]:
    """Request id to the outcome of arm ``k`` on that problem.

    ``records`` are the arm's completion records, failed ones included; ``graded`` maps the id of every answered
    record to its strict verdict. The arm is correct when the sample the plurality chose is. Every sample's tokens
    count, whether or not it voted. Raises ``ValueError`` unless every problem holds exactly ``k`` samples.
    """
    by_problem: dict[str, dict[int, Mapping[str, Any]]] = {}
    for record in records:
        arm, index, request_id = parse_sample_id(str(record["id"]))
        if arm != k or index in by_problem.setdefault(request_id, {}):
            raise ValueError(f"{record['id']}: not one sample of K={k}")
        by_problem[request_id][index] = record
    outcomes = {}
    for request_id, samples in by_problem.items():
        if sorted(samples) != list(range(k)):
            raise ValueError(f"{request_id}: samples {sorted(samples)} of K={k}")
        rows = []
        for index in range(k):
            record = samples[index]
            failed = "error" in record
            truncated = bool(record.get("truncated"))
            vote = None if failed else vote_of(str(record["text"]), truncated)
            rows.append({
                "index": index, "failed": failed, "truncated": truncated, "vote": vote,
                "tokens": 0 if failed else int(record["num_tokens"]),
                "strict": False if failed else bool(graded[str(record["id"])]["strict"]),
            })  # fmt: skip
        chosen = plurality([row["vote"] for row in rows])
        outcomes[request_id] = {
            "k": k,
            "samples": rows,
            "plurality": chosen,
            "correct": chosen["winner_index"] is not None and rows[chosen["winner_index"]]["strict"],
            "any_sample_correct": any(row["strict"] for row in rows),
            "sample_accuracy": sum(row["strict"] for row in rows) / k,
            "tokens": sum(row["tokens"] for row in rows),
            "unsuccessful_samples": sum(row["vote"] is None for row in rows),
        }
    return outcomes


def cost_accounting(outcomes: Mapping[str, Mapping[str, Any]], trial: Mapping[str, Any]) -> dict[str, Any]:
    """What an arm spent and what it bought. Tokens and GPU-seconds cover every sample: the truncated, the
    invalid and the failed are paid for and are in the numerators."""
    problems = list(outcomes.values())
    samples = [sample for problem in problems for sample in problem["samples"]]
    correct = sum(bool(problem["correct"]) for problem in problems)
    tokens = sum(int(problem["tokens"]) for problem in problems)
    gpu_seconds = float(trial["gpu_seconds"])
    return {
        "problems": len(problems),
        "samples": len(samples),
        "correct": correct,
        "accuracy": correct / len(problems) if problems else None,
        "sample_accuracy": sum(problem["sample_accuracy"] for problem in problems) / len(problems) if problems else None,
        "any_sample_correct": sum(bool(problem["any_sample_correct"]) for problem in problems),
        "failed_samples": sum(sample["failed"] for sample in samples),
        "truncated_samples": sum(sample["truncated"] for sample in samples),
        "non_voting_samples": sum(sample["vote"] is None for sample in samples),
        "problems_without_a_vote": sum(problem["plurality"]["winner_index"] is None for problem in problems),
        "tied_votes": sum(bool(problem["plurality"]["tied"]) for problem in problems),
        "generated_tokens": tokens,
        "max_tokens_on_one_problem": max((int(problem["tokens"]) for problem in problems), default=0),
        "tokens_per_correct": tokens / correct if correct else None,
        "saturated_wall_seconds": float(trial["wall_seconds"]),
        "gpu_seconds": gpu_seconds,
        "gpu_seconds_per_correct": bench.gpu_seconds_per_correct(gpu_seconds, correct, 1),
    }


def _bootstrap(
    columns: Mapping[str, Sequence[float]], resamples: int, seed: int
) -> dict[str, dict[str, Any]]:
    """Mean, 95% percentile interval and two-sided bootstrap p-value against zero of each per-problem column, all
    on the same resampled problems."""
    names = list(columns)
    size = len(next(iter(columns.values())))
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(resamples):
        picks = [rng.randrange(size) for _ in range(size)]
        for name in names:
            column = columns[name]
            draws[name].append(sum(column[pick] for pick in picks) / size)
    report = {}
    for name in names:
        ordered = sorted(draws[name])
        below = sum(value <= 0 for value in ordered) / resamples
        above = sum(value >= 0 for value in ordered) / resamples
        report[name] = {
            "estimate": sum(columns[name]) / size,
            "ci95": [ordered[int(0.025 * resamples)], ordered[min(resamples - 1, int(0.975 * resamples))]],
            "p_two_sided": min(1.0, 2 * min(below, above)),
        }
    return report


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values of one family."""
    adjusted, running = {}, 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.get)):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def analyze(
    outcomes: Mapping[str, Mapping[int, Mapping[str, Mapping[str, Any]]]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Depth against breadth within each precision, and whether the trade differs between the two.

    ``outcomes`` is precision -> K -> request id -> :func:`score_arm` outcome. For K>1, ``net`` (plurality of K
    minus the one long sample) splits exactly into ``cap_effect`` (one short sample minus the long one: what the
    smaller cap costs) and ``vote_gain`` (plurality minus one short sample: what voting buys). ``interaction`` is
    the first precision's value minus the second's; its family of K values is Holm-corrected. Problems are
    resampled jointly, 95% percentile intervals. Raises ``ValueError`` unless every arm holds the same problems.
    """
    first, second = list(outcomes)
    ids = sorted(outcomes[first][ARMS[0]])
    for precision in (first, second):
        for k in ARMS:
            if sorted(outcomes[precision][k]) != ids:
                raise ValueError(f"{precision} K={k} does not hold the problems of {first} K={ARMS[0]}")
    columns: dict[str, list[float]] = {}
    for precision in (first, second):
        arms = outcomes[precision]
        long = [float(bool(arms[ARMS[0]][i]["correct"])) for i in ids]
        columns[f"{precision}.k{ARMS[0]}.accuracy"] = long
        for k in ARMS[1:]:
            voted = [float(bool(arms[k][i]["correct"])) for i in ids]
            single = [float(arms[k][i]["sample_accuracy"]) for i in ids]
            columns[f"{precision}.k{k}.accuracy"] = voted
            columns[f"{precision}.k{k}.net"] = [v - base for v, base in zip(voted, long, strict=True)]
            columns[f"{precision}.k{k}.cap_effect"] = [s - base for s, base in zip(single, long, strict=True)]
            columns[f"{precision}.k{k}.vote_gain"] = [v - s for v, s in zip(voted, single, strict=True)]
    for k in ARMS[1:]:
        for part in ("net", "cap_effect", "vote_gain"):
            left, right = columns[f"{first}.k{k}.{part}"], columns[f"{second}.k{k}.{part}"]
            columns[f"interaction.k{k}.{part}"] = [a - b for a, b in zip(left, right, strict=True)]
    estimates = _bootstrap(columns, resamples, seed)
    family = {f"k{k}": estimates[f"interaction.k{k}.net"]["p_two_sided"] for k in ARMS[1:]}
    adjusted = holm(family)
    detected = sorted(name for name, value in adjusted.items() if value < 0.05)
    return {
        "problems": len(ids),
        "precisions": [first, second],
        "interaction_is": f"{first} minus {second}",
        "resamples": resamples,
        "seed": seed,
        "estimates": estimates,
        "interaction_net_holm_p": adjusted,
        "verdict": (
            f"the depth-vs-breadth trade differs between the precisions at {', '.join(detected)}"
            if detected
            else "no precision x K interaction detected at this sample size; the intervals bound what it could be"
        ),
    }


def prior_lengths(run_dirs: Sequence[Path] = PRIOR_RUNS) -> list[dict[str, Any]]:
    """``{"tokens", "strict"}`` of every ``dev_math`` completion of the hybrid's three scored seeds."""
    import w3_asym_confirm_21b1 as confirm  # noqa: PLC0415 - needs the locked math grader

    items = []
    for run_dir in run_dirs:
        items.extend(confirm.score_single_seed_dir(run_dir)["per_item"][SUITE].values())
    return [{"tokens": int(item["tokens"]), "strict": bool(item["strict"])} for item in items]


def grade_by_sample(
    records: Sequence[Mapping[str, Any]], suite_items: Sequence[Mapping[str, Any]], grade: Any
) -> dict[str, dict[str, Any]]:
    """``grade`` (the locked dev_math grader) over the answered ``records``, one call per sample index: the grader
    refuses a batch that names a problem twice, and the K samples of a problem share its item id."""
    by_index: dict[int, list[Mapping[str, Any]]] = {}
    for record in records:
        if "error" not in record:
            by_index.setdefault(parse_sample_id(str(record["id"]))[1], []).append(record)
    graded: dict[str, dict[str, Any]] = {}
    for index in sorted(by_index):
        graded.update(grade(by_index[index], suite_items))
    return graded


def score_run(run_dir: Path, resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """Grade a fetched job directory and analyze it. Raises ``ValueError`` on a missing arm."""
    import score_bench_22f as scoring  # noqa: PLC0415 - needs the locked math grader

    scoring.require_locked_math_grader()
    suite_items = bench.read_jsonl(scoring.DEV_MATH_SUITE)
    summary = json.loads((run_dir / "sentinel_report.json").read_text(encoding="utf-8"))
    outcomes: dict[str, dict[int, dict[str, Any]]] = {}
    costs: dict[str, dict[str, Any]] = {}
    for precision in PRECISIONS:
        outcomes[precision], costs[precision] = {}, {}
        for k in ARMS:
            trial = summary["precisions"][precision]["arms"][str(k)]
            records = bench.read_jsonl(run_dir / trial["completions_file"])
            graded = grade_by_sample(records, suite_items, scoring.grade_dev_math_records)
            outcomes[precision][k] = score_arm(records, graded, k)
            costs[precision][str(k)] = {
                **cost_accounting(outcomes[precision][k], trial),
                "interactive": summary["precisions"][precision].get("interactive", {}).get(str(k)),
            }
    return {
        "aggregate_tokens": AGGREGATE_TOKENS,
        "per_sample_cap": {str(k): sample_cap(k) for k in ARMS},
        "conditions": CONDITION_NOTE,
        "served_decoders": {
            precision: summary["precisions"][precision].get("served_decoder_linear_sha256") for precision in PRECISIONS
        },
        "costs": costs,
        "analysis": analyze(outcomes, resamples=resamples),
    }


def interactive_latency(requests: Sequence[Mapping[str, Any]], k: int, deadline: float) -> dict[str, Any]:
    """Time problems one at a time, each problem's ``k`` samples streamed together: the answer is ready when the
    last one ends. Stops before a problem that would start past ``deadline``."""
    latencies, failed = [], 0
    for start in range(0, len(requests), k):
        if time.monotonic() > deadline:
            break
        records, wall = bench.run_trial(requests[start : start + k], k)
        failed += sum("error" in record for record in records)
        latencies.append(wall)
    return {"problems": len(latencies), "failed_requests": failed, "seconds_to_last_sample": bench.distribution(latencies)}


def obtain_model(precision: str, target: str, work: Path, out: Path, source: Path) -> dict[str, Any]:
    """Put ``precision``'s served checkpoint in ``work / target`` and return its record: a staged pack is copied from
    the bucket and checked for its file SHA-256 and decoder codes, any other is packed from ``source``. Raises
    ``RuntimeError`` when the checkpoint is not the expected one."""
    model_dir = work / target
    if precision in STAGED_PACKS:
        bucket_dir, file_sha256 = STAGED_PACKS[precision]
        fetched = bench._fetch_packed(
            {"target": target, "packed": f"{jobs.OUTPUT_MOUNT}/{bucket_dir}"},
            {"packed_sha256": file_sha256},
            model_dir,
            out,
        )
        if not fetched["passed"]:
            raise RuntimeError(f"{target}: the staged pack failed its checks: {json.dumps(fetched)[:600]}")
        return {**fetched, "served_decoder_linear_sha256": fetched["verify"]["served_decoder_linear_sha256"]}
    pack_json = out / f"{target}.pack.json"
    packed = subprocess.run(
        [sys.executable, "-u", str(SCRIPTS / "deploy_bench_22f.py"), "pack", "--config", target,
         "--source", str(source), "--out-dir", str(model_dir), "--out", str(pack_json)],
        check=False,
    )  # fmt: skip
    if packed.returncode != 0 or not pack_json.exists():
        raise RuntimeError(f"{target}: the pack exited with {packed.returncode}")
    record = json.loads(pack_json.read_text(encoding="utf-8"))
    return {"packed_in_job": True, "served_decoder_linear_sha256": record["served_decoder_linear_sha256"]}


def run_job(args: argparse.Namespace) -> int:
    """Inside the job: obtain each precision's checkpoint, serve it and answer every arm; publish after each step."""
    started = time.monotonic()
    work, out, publish, io_dir = Path(WORK), Path(WORK) / "out", Path(args.publish_dir), Path(bundles.IO_DIR)
    out.mkdir(parents=True, exist_ok=True)
    rows = bench.read_jsonl(io_dir / "requests_seed0.jsonl")
    sanity = json.loads((io_dir / "sanity.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "stage": "depth_breadth_sentinel", "aggregate_tokens": AGGREGATE_TOKENS,
        "per_sample_cap": {str(k): sample_cap(k) for k in ARMS}, "conditions": CONDITION_NOTE, "precisions": {},
        "passed": False,
    }  # fmt: skip

    def save() -> None:
        report["seconds"] = round(time.monotonic() - started, 1)
        (out / "sentinel_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish)

    try:
        source = work / "arm_b_export"
        if any(precision not in STAGED_PACKS for precision in PRECISIONS):
            shutil.copytree(Path(jobs.OUTPUT_MOUNT) / c3.ARM_B_SNAPPED_BUCKET, source)
        end = started + args.budget_seconds
        for position, (precision, target) in enumerate(PRECISIONS.items()):
            entry: dict[str, Any] = {"target": target, "arms": {}, "interactive": {}}
            report["precisions"][precision] = entry
            model_dir = work / target
            entry["checkpoint"] = obtain_model(precision, target, work, out, source)
            entry["served_decoder_linear_sha256"] = entry["checkpoint"]["served_decoder_linear_sha256"]
            expected = bench.DECODERS[bench.TARGETS[target].decoder].expected_sha256
            if entry["served_decoder_linear_sha256"] != expected:
                raise RuntimeError(f"{target}: serves decoder {entry['served_decoder_linear_sha256']}, not {expected}")
            save()
            # Each precision gets an equal share of what is left, so the second is not starved by the first.
            share_end = time.monotonic() + (end - time.monotonic()) / (len(PRECISIONS) - position)
            with bench.vllm_server(model_dir, out / f"{target}.server.log") as ready_seconds:
                entry["server_ready_seconds"] = ready_seconds
                problems = modal_eval.sanity_problems([modal_eval.answer(dict(r)) for r in sanity], list(sanity))
                if problems:
                    raise RuntimeError("; ".join(problems))
                bench.run_trial(
                    [{**row, "max_tokens": c3.WARMUP_MAX_TOKENS} for row in sentinel_requests(rows, 1)],
                    SATURATED_CONCURRENCY,
                )
                for k in ARMS:
                    requests = sentinel_requests(rows, k)
                    records, wall = bench.run_trial(requests, SATURATED_CONCURRENCY)
                    name = f"{target}.k{k}.completions.jsonl"
                    bench.write_jsonl(out / name, records)
                    entry["arms"][str(k)] = {
                        "completions_file": name,
                        **bench.summarize_trial(records, wall, SATURATED_CONCURRENCY),
                    }
                    save()
                for k in ARMS:
                    subset = sentinel_requests(rows, k)[: INTERACTIVE_PROMPTS * k]
                    entry["interactive"][str(k)] = interactive_latency(subset, k, share_end)
                save()
            shutil.rmtree(model_dir, ignore_errors=True)
        report["passed"] = all(
            arm["failed_requests"] == 0 for entry in report["precisions"].values() for arm in entry["arms"].values()
        )
    except Exception as error:  # noqa: BLE001 - the record must say why the job stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
    finally:
        save()
    print(json.dumps({key: report.get(key) for key in ("stage", "passed", "error", "seconds")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def sentinel_bundle() -> bundles.Bundle:
    return bundles.Bundle(
        name="edgethink-sentinel-23", flavor=c3.FLAVOR, image=jobs.VLLM_IMAGE, timeout_minutes=TIMEOUT_MINUTES,
        remote=REMOTE_ROOT, cap_dollars=HF_CAP_DOLLARS, env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        shell=(
            f"python3 -u scripts/edgethink/depth_breadth_sentinel_23.py run-job "
            f"--publish-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT} "
            f"--budget-seconds {TIMEOUT_MINUTES * 60 - JOB_RESERVE_SECONDS}"
        ),
    )  # fmt: skip


def frozen_uploads() -> dict[str, Path]:
    """The frozen seed-0 queue and the sanity prompts. Raises ``ValueError`` when the queue is not the frozen one."""
    facts = json.loads((bench.LOG_DIR / bench.REQUESTS_MANIFEST).read_text(encoding="utf-8"))["seeds"]["0"]
    path = REPO_ROOT / facts["path"]
    if bench.c1.file_sha256(path) != facts["sha256"]:
        raise ValueError(f"{path} is not the frozen seed-0 queue ({facts['sha256']})")
    return {"requests_seed0.jsonl": path, "sanity.json": bench.SANITY_REQUESTS}


def result_files() -> tuple[str, ...]:
    files = ["sentinel_report.json"]
    for precision, target in PRECISIONS.items():
        checked = f"{target}_verify.json" if precision in STAGED_PACKS else f"{target}.pack.json"
        files += [checked, *(f"{target}.k{k}.completions.jsonl" for k in ARMS)]
    return tuple(files)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("budget", help="truncation of the hybrid's earlier dev_math completions at each cap")
    submitting = commands.add_parser("submit", help="print the job (dry run) or upload its inputs and submit it")
    submitting.add_argument("--bucket", required=True)
    submitting.add_argument("--submit", action="store_true")
    submitting.add_argument("--wait", action="store_true")
    submitting.add_argument("--spent-dollars", type=float, default=0.0)
    running = commands.add_parser("run-job", help="inside the job")
    running.add_argument("--publish-dir", required=True)
    running.add_argument("--budget-seconds", type=float, required=True)
    scoring = commands.add_parser("score", help="grade and analyze a fetched job directory")
    scoring.add_argument("--run-dir", type=Path, required=True)
    scoring.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "budget":
        print(json.dumps(budget_report(prior_lengths()), indent=2))
        return 0
    if args.command == "run-job":
        return run_job(args)
    if args.command == "score":
        result = score_run(args.run_dir)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"conditions": CONDITION_NOTE, "costs": result["costs"],
                          "verdict": result["analysis"]["verdict"]}, indent=2))  # fmt: skip
        return 0
    try:
        record = bundles.launch(
            sentinel_bundle(), args.bucket, frozen_uploads(), submit=args.submit, wait=args.wait,
            spent_dollars=args.spent_dollars, results=result_files(),
            out_dir=REPO_ROOT / "artifacts" / REMOTE_ROOT,
        )  # fmt: skip
    except (ValueError, RuntimeError) as error:
        print(f"stopped: {error}")
        return 2
    print(json.dumps(record, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
