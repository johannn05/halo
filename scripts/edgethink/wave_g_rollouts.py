"""Wave G Phase 1: adaptive student rollouts of H3-QAT-4 on the 180-question pilot, and its private fallback copy.

    python scripts/edgethink/wave_g_rollouts.py plan [--launch] [--wait] --spent-dollars <this line's HF spend>
    python scripts/edgethink/wave_g_rollouts.py run-job ...        (inside the job)

One Hugging Face job (``rtx-pro-6000``, Halo's vLLM image) under a hard ``$1.80`` cap. It packs ``h3_qat_ple_int4``
from the post-Wave-D master and requires the file and decoder every earlier deployment served; uploads that packed
directory to a private model repository while generation runs; then serves it once and generates:

- round 1: two attempts per question;
- round 2: two more attempts for a question with one correct attempt, and for a question with none whose attempts
  leave room (one was cut off or had no final answer, or the two final answers differ); a question with two correct
  attempts, or none with two complete attempts agreeing on one wrong answer, is not expanded (the latter goes to a
  teacher);
- an optional diagnostic: four more attempts for at most 20 math questions with no correct attempt in four, the first
  by id, only when the job's remaining time still holds its worst case.

Answers are graded in the job only to route; the scores of record are recomputed locally. The frozen evaluation's
sampling (temperature 1.0, top-p 0.95, top-k 64) and server settings are used; per-row token limits are 4,096 (STEM)
and 6,144 (math). Every bound is registered before launch in :data:`LIMITS`.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import hf_jobs_vllm as vllm_jobs  # noqa: E402

BUCKET = "johannn05/edgethink-runs"
FALLBACK_REPO = "johannn05/edgethink-h3-qat-4-fallback"
FLAVOR = "rtx-pro-6000"
WORK = "/tmp/wave_g"
ITEMS_INPUT = "pilot_items.jsonl"
REQUESTS_INPUT = "pilot_requests.jsonl"
MAX_TOKENS = {"stem": 4096, "math": 6144}
SEED_STRIDE = 1_000_003  # attempt k of a question samples with its base seed + k * stride


@dataclasses.dataclass(frozen=True)
class Profile:
    """One pilot's registered bounds: the most the job may request and generate, how long it may run, its cap."""

    remote_root: str
    cap_dollars: float
    limits: Mapping[str, int]
    upload_fallback: bool
    sandbox_smoke: bool


PROFILES = {
    "pilot1": Profile("wave_g_23/phase1", 1.80, {
        "questions": 180, "round1_attempts": 2, "round2_attempts": 2, "diagnostic_questions": 20,
        "diagnostic_attempts": 4, "timeout_minutes": 35, "shutdown_buffer_seconds": 120,
    }, upload_fallback=True, sandbox_smoke=False),
    "pilot2": Profile("wave_g_23/phase1b", 1.00, {
        "questions": 150, "round1_attempts": 2, "round2_attempts": 2, "diagnostic_questions": 20,
        "diagnostic_attempts": 4, "timeout_minutes": 21, "shutdown_buffer_seconds": 90,
    }, upload_fallback=False, sandbox_smoke=True),
}  # fmt: skip
LIMITS = PROFILES["pilot1"].limits
HF_CAP_DOLLARS = PROFILES["pilot1"].cap_dollars
CONCURRENCY = 96
SANDBOX_SMOKE_SECONDS = 120
SANDBOX_SMOKE_PAIRS = 12
# A fixed, trusted program: it reads number pairs as data on stdin and never evaluates them.
SANDBOX_VERIFIER = (
    "import json, math, sys\n"
    "pairs = json.loads(sys.stdin.read())\n"
    "out = []\n"
    "for a, g, tol in pairs:\n"
    "    a, g, tol = float(a), float(g), float(tol)\n"
    "    out.append(abs(a - g) <= tol * max(abs(g), 1e-12))\n"
    "print(json.dumps(out))\n"
)
# Measured on this card: 5,100 tok/s at concurrency 96 (H3-QAT-4, frozen seed-0 queue); a round's tail assumed 240 s.
TOKENS_PER_SECOND = 5100
TAIL_SECONDS = 240
UPLOAD_JOIN_SECONDS = 600


def max_generated_tokens(strata: Mapping[str, int], limits: Mapping[str, int] = LIMITS) -> dict[str, int]:
    """The most tokens each round may generate for a pool with ``strata`` questions per stratum."""
    round1 = sum(n * limits["round1_attempts"] * MAX_TOKENS[s] for s, n in strata.items())
    round2 = sum(n * limits["round2_attempts"] * MAX_TOKENS[s] for s, n in strata.items())
    diagnostic = limits["diagnostic_questions"] * limits["diagnostic_attempts"] * MAX_TOKENS["math"]
    return {"round1": round1, "round2": round2, "diagnostic": diagnostic, "total": round1 + round2 + diagnostic}


def worst_case_round_seconds(tokens: int) -> float:
    return tokens / TOKENS_PER_SECOND + TAIL_SECONDS


def require_hard_cap(minutes: float, spent_dollars: float = 0.0, cap: float = HF_CAP_DOLLARS) -> float:
    """The worst-case total of a job of ``minutes`` on top of ``spent_dollars``. Raises ``ValueError`` over the cap."""
    total = float(spent_dollars) + float(minutes) * vllm_jobs.DOLLARS_PER_HOUR[FLAVOR] / 60.0
    if total > cap + 1e-9:
        raise ValueError(f"${total:.2f} worst case is over the ${cap:.2f} HF cap of this pilot")
    return total


# ---------------------------------------------------------------------------
# Requests and routing
# ---------------------------------------------------------------------------


def attempt_rows(base: Mapping[str, Any], attempts: Sequence[int]) -> list[dict[str, Any]]:
    """One request row per attempt of a question: its own id suffix and seed, the stratum's token limit."""
    return [
        {**base, "id": f"{base['id']}#a{k}", "question_id": base["id"], "attempt": k,
         "seed": int(base.get("seed", 0)) + k * SEED_STRIDE}
        for k in attempts
    ]  # fmt: skip


def require_pool(
    items: Sequence[Mapping[str, Any]], requests: Sequence[Mapping[str, Any]], limits: Mapping[str, int] = LIMITS
) -> dict[str, int]:
    """Questions per stratum. Raises ``ValueError`` when requests and items differ, an id repeats, the pool is over
    its registered size or a request's token limit is not its stratum's."""
    by_id = {str(item["id"]): item for item in items}
    ids = [str(row["id"]) for row in requests]
    if len(set(ids)) != len(ids) or set(ids) != set(by_id) or len(by_id) != len(items):
        raise ValueError("the request file and the item file do not hold the same questions once each")
    if len(ids) > limits["questions"]:
        raise ValueError(f"{len(ids)} questions, over the registered {limits['questions']}")
    for row in requests:
        stratum = by_id[str(row["id"])]["stratum"]
        if int(row["max_tokens"]) != MAX_TOKENS[stratum]:
            raise ValueError(f"{row['id']}: max_tokens {row['max_tokens']}, the {stratum} limit is {MAX_TOKENS[stratum]}")
    return dict(Counter(by_id[i]["stratum"] for i in ids))


def route(graded: Sequence[Mapping[str, Any]]) -> str:
    """The round-2 decision for one question from its round-1 attempts (``correct``, ``complete``, ``extracted``).

    ``done``: two correct. ``expand``: one correct, or none with room left (an attempt incomplete or the final
    answers differing). ``teacher``: none correct, both complete and agreeing on one wrong answer.
    """
    correct = sum(bool(g["correct"]) for g in graded)
    if correct >= 2:
        return "done"
    if correct == 1:
        return "expand"
    incomplete = any(not g["complete"] or g.get("extracted") is None for g in graded)
    differing = len({g.get("extracted") for g in graded}) > 1
    return "expand" if incomplete or differing else "teacher"


def diagnostic_questions(
    items: Mapping[str, Mapping[str, Any]],
    graded: Mapping[str, Sequence[Mapping[str, Any]]],
    limits: Mapping[str, int] = LIMITS,
) -> list[str]:
    """Math questions with four attempts and none correct, the first ``diagnostic_questions`` by id."""
    chosen = [
        qid for qid in sorted(graded)
        if items[qid]["stratum"] == "math" and len(graded[qid]) >= 4 and not any(g["correct"] for g in graded[qid])
    ]  # fmt: skip
    return chosen[: limits["diagnostic_questions"]]


def grade_attempt(item: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """Routing grade of one completion with the Wave G verifier; a failed request is incomplete and wrong."""
    import wave_g_verify as verify  # noqa: PLC0415 - the verifier's grader stack

    if "error" in record or not isinstance(record.get("text"), str):
        return {"correct": False, "complete": False, "extracted": None, "reason": "request failed"}
    try:
        answer = verify.verify_answer(item, record["text"])
        trace = verify.trace_checks(item, record)
    except Exception as error:  # noqa: BLE001 - an ungradable attempt routes to expansion, never stops the job
        return {"correct": False, "complete": not bool(record.get("truncated")), "extracted": None,
                "reason": f"grader error: {type(error).__name__}: {error}"[:300]}  # fmt: skip
    return {"correct": bool(answer["correct"]), "complete": not bool(record.get("truncated")),
            "extracted": answer.get("extracted"), "trace_ok": bool(trace["ok"]), "reason": answer.get("reason")}  # fmt: skip


# ---------------------------------------------------------------------------
# Fallback copy
# ---------------------------------------------------------------------------


def sha256sums(folder: Path) -> dict[str, str]:
    sums = {}
    for path in sorted(p for p in folder.iterdir() if p.is_file()):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        sums[path.name] = digest.hexdigest()
    return sums


def upload_fallback(model_dir: Path, record: dict[str, Any]) -> None:
    """Copy the packed directory and its SHA256SUMS to the private fallback repository. Refuses a repository that
    is not private; never makes one public."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    started = time.monotonic()
    try:
        sums = sha256sums(model_dir)
        (model_dir / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()), encoding="utf-8")
        api = HfApi()
        api.create_repo(FALLBACK_REPO, repo_type="model", private=True, exist_ok=True)
        if not api.repo_info(FALLBACK_REPO, repo_type="model").private:
            raise RuntimeError(f"{FALLBACK_REPO} is not private: nothing uploaded")
        api.upload_folder(repo_id=FALLBACK_REPO, repo_type="model", folder_path=str(model_dir),
                          commit_message="H3-QAT-4 packed checkpoint (fallback copy)")  # fmt: skip
        record.update({"uploaded": True, "sha256sums": sums})
    except Exception as error:  # noqa: BLE001 - the copy must not stop the rollouts
        record.update({"uploaded": False, "error": f"{type(error).__name__}: {error}"[:1000]})
    record["seconds"] = round(time.monotonic() - started, 1)


def sandbox_pairs(items: Mapping[str, Mapping[str, Any]], graded: Mapping[str, Sequence[Mapping[str, Any]]]) -> list:
    """Up to ``SANDBOX_SMOKE_PAIRS`` (answer, gold, tolerance) number triples from numeric items, as plain data."""
    import wave_g_verify as verify  # noqa: PLC0415

    pairs = []
    for qid in sorted(graded):
        item = items[qid]
        if item.get("answer_type") not in ("numeric", "integer"):
            continue
        for attempt in graded[qid]:
            answer, gold = verify.parse_quantity(attempt.get("extracted")), verify.parse_quantity(str(item["gold"]))
            if answer and gold and answer.get("value") is not None and gold.get("value") is not None:
                pairs.append([float(answer["value"]), float(gold["value"]), 0.01])
                break
        if len(pairs) >= SANDBOX_SMOKE_PAIRS:
            break
    return pairs


def sandbox_smoke(items: Mapping[str, Mapping[str, Any]], graded: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Halo's native ``BasetenSandbox`` on this Linux job: the fixed ``SANDBOX_VERIFIER`` program over number pairs
    from this run, compared with the same rule computed here; import status, latency and cleanup recorded."""
    started = time.monotonic()
    record: dict[str, Any] = {"backend": "halo.environments.sandbox.baseten.BasetenSandbox"}
    try:
        from halo.environments.sandbox.baseten import BasetenSandbox  # noqa: PLC0415 - optional, Linux job only

        record["import_ok"] = True
    except Exception as error:  # noqa: BLE001
        return {**record, "import_ok": False, "error": f"{type(error).__name__}: {error}"[:500]}
    executor = None
    try:
        pairs = sandbox_pairs(items, graded)
        expected = [abs(a - g) <= t * max(abs(g), 1e-12) for a, g, t in pairs]
        executor = BasetenSandbox(cpu=1, idle_ttl="2m", max_concurrency=1, create_timeout=90.0)
        result = executor.run(SANDBOX_VERIFIER, stdin=json.dumps(pairs), timeout=30.0)
        stdout = str(getattr(result, "stdout", "") or "")[:4000]
        returned = json.loads(stdout) if stdout.strip().startswith("[") else None
        record.update(pairs=len(pairs), agrees_with_local=returned == expected,
                      status=str(getattr(result, "status", getattr(result, "outcome", "")))[:200])  # fmt: skip
    except Exception as error:  # noqa: BLE001 - the smoke never stops the job
        record["error"] = f"{type(error).__name__}: {error}"[:500]
    finally:
        if executor is not None:
            executor.close()
            record["closed"] = True
        record["seconds"] = round(time.monotonic() - started, 1)
    return record


# ---------------------------------------------------------------------------
# Inside the job
# ---------------------------------------------------------------------------


def generate(rows: Sequence[Mapping[str, Any]], out: Path, tag: str) -> dict[str, Any]:
    """Answer ``rows`` on the running server at the registered concurrency, writing ``<tag>.completions.jsonl``."""
    import modal_train_eval as modal_eval  # noqa: PLC0415

    started, tokens = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool, open(
        out / f"{tag}.completions.jsonl", "w", encoding="utf-8", newline="\n"
    ) as handle:
        for record in pool.map(modal_eval.answer, [dict(r) for r in rows]):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            tokens += int(record.get("num_tokens") or 0)
    seconds = time.monotonic() - started
    records = [json.loads(line) for line in (out / f"{tag}.completions.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"requests": len(rows), "completion_tokens": tokens, "seconds": round(seconds, 1),
            "tokens_per_second": round(tokens / max(seconds, 1e-3), 1),
            "failed": sum("error" in r for r in records), "records": records}  # fmt: skip


def run_job(args: argparse.Namespace) -> int:
    import combined_deploy_21c3 as c3  # noqa: PLC0415
    import humming_int3_probe_21c1 as c1  # noqa: PLC0415
    import memory_demo_23f as demo  # noqa: PLC0415
    import modal_train_eval as modal_eval  # noqa: PLC0415

    started = time.monotonic()
    profile = PROFILES[args.profile]
    limits = profile.limits
    work, io_dir = Path(WORK), Path(bundles.IO_DIR)
    out, publish_dir = work / "out", Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"stage": f"wave_g_{args.profile}_rollouts", "limits": limits, "rounds": {}, "passed": False,
                              "budget_seconds": args.budget_seconds}  # fmt: skip

    def remaining() -> float:
        return float(args.budget_seconds) - (time.monotonic() - started)

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    server: Optional[subprocess.Popen] = None
    uploader: Optional[threading.Thread] = None
    try:
        c1.verify_sha256(io_dir / REQUESTS_INPUT, args.requests_sha256, "the Wave G pilot request file")
        c1.verify_sha256(io_dir / ITEMS_INPUT, args.items_sha256, "the Wave G pilot item file")
        items = {row["id"]: row for row in map(json.loads, (io_dir / ITEMS_INPUT).read_text(encoding="utf-8").splitlines())}
        requests = [json.loads(line) for line in (io_dir / REQUESTS_INPUT).read_text(encoding="utf-8").splitlines()]
        report["strata"] = require_pool(list(items.values()), requests, limits)
        model_dir, report["pack"] = demo.pack_target(Path(args.train_dir), Path(args.calibration_dir), work, out)
        publish()
        if profile.upload_fallback:
            report["fallback"] = {"repo": FALLBACK_REPO}
            uploader = threading.Thread(target=upload_fallback, args=(model_dir, report["fallback"]), daemon=True)
            uploader.start()
        log = open(out / "server.log", "w", encoding="utf-8")
        server = subprocess.Popen(modal_eval.vllm_serve_command(str(model_dir)), stdout=log, stderr=subprocess.STDOUT)
        while not modal_eval._healthy():
            if server.poll() is not None or time.monotonic() - started > args.budget_seconds / 2:
                raise RuntimeError("vllm serve did not become ready")
            time.sleep(5)
        report["server_ready_seconds"] = round(time.monotonic() - started, 1)
        report["server"] = {"command": modal_eval.vllm_serve_command(str(model_dir)), **c1.log_facts(
            (out / "server.log").read_text(encoding="utf-8", errors="replace"))}  # fmt: skip
        publish()
        graded: dict[str, list[dict[str, Any]]] = {qid: [] for qid in items}

        def run_round(name: str, rows: list[dict[str, Any]]) -> None:
            result = generate(rows, out, name)
            for record in result.pop("records"):
                qid = record["id"].rsplit("#a", 1)[0]
                graded[qid].append({"attempt": int(record["id"].rsplit("#a", 1)[1]), **grade_attempt(items[qid], record)})
            report["rounds"][name] = result
            publish()

        round1 = [row for request in requests for row in attempt_rows(request, range(limits["round1_attempts"]))]
        run_round("round1", round1)
        decisions = {qid: route(graded[qid]) for qid in items}
        report["routing"] = dict(Counter(decisions.values()))
        by_id = {str(r["id"]): r for r in requests}
        expand = [qid for qid, decision in decisions.items() if decision == "expand"]
        second = range(limits["round1_attempts"], limits["round1_attempts"] + limits["round2_attempts"])
        round2 = [row for qid in expand for row in attempt_rows(by_id[qid], second)]
        need = worst_case_round_seconds(sum(int(r["max_tokens"]) for r in round2)) + limits["shutdown_buffer_seconds"]
        if round2 and remaining() > need:
            run_round("round2", round2)
        elif round2:
            report["rounds"]["round2"] = {"skipped": "budget", "needed_seconds": round(need)}
        diagnostic = diagnostic_questions(items, graded, limits)
        start = limits["round1_attempts"] + limits["round2_attempts"]
        round3 = [row for qid in diagnostic
                  for row in attempt_rows(by_id[qid], range(start, start + limits["diagnostic_attempts"]))]  # fmt: skip
        need = worst_case_round_seconds(sum(int(r["max_tokens"]) for r in round3)) + limits["shutdown_buffer_seconds"]
        if round3 and remaining() > need:
            run_round("diagnostic", round3)
        else:
            report["rounds"]["diagnostic"] = {"skipped": "budget" if round3 else "no question", "questions": diagnostic}
        report["routing_grades"] = graded
        if profile.sandbox_smoke and remaining() > SANDBOX_SMOKE_SECONDS + limits["shutdown_buffer_seconds"]:
            report["sandbox_smoke"] = sandbox_smoke(items, graded)
            publish()
        report["passed"] = True
    except Exception as error:  # noqa: BLE001 - the record must say why the job stopped
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
            report["server"] = {**report.get("server", {}), **c1.log_facts(
                (out / "server.log").read_text(encoding="utf-8", errors="replace"))}  # fmt: skip
        if uploader is not None:
            uploader.join(timeout=max(0.0, min(UPLOAD_JOIN_SECONDS, remaining())))
            report.setdefault("fallback", {})["finished"] = not uploader.is_alive()
        shutil.rmtree(work / "source", ignore_errors=True)
        publish()
    print(json.dumps({key: report.get(key) for key in ("passed", "error", "routing")}), flush=True)
    return 0 if report["passed"] else 1


# ---------------------------------------------------------------------------
# Workstation
# ---------------------------------------------------------------------------


def job_bundle(requests_sha256: str, items_sha256: str, run_tag: str, profile_name: str = "pilot1") -> bundles.Bundle:
    import h3_affine_23 as wave_c  # noqa: PLC0415

    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} is not a plain name")
    profile = PROFILES[profile_name]
    limits = profile.limits
    require_hard_cap(limits["timeout_minutes"], cap=profile.cap_dollars)
    mount, remote = jobs.OUTPUT_MOUNT, f"{profile.remote_root}/{run_tag}"
    budget = limits["timeout_minutes"] * 60 - limits["shutdown_buffer_seconds"]
    shell = (
        f"python3 -u scripts/edgethink/wave_g_rollouts.py run-job --train-dir {mount}/{wave_c.QAT_REMOTE_ROOT}/train "
        f"--calibration-dir {mount}/{wave_c.CALIBRATION_REMOTE} --publish-dir {mount}/{remote} "
        f"--budget-seconds {budget} --requests-sha256 {requests_sha256} --items-sha256 {items_sha256} --profile {profile_name}"
    )
    return bundles.Bundle(
        name=f"edgethink-wave-g-rollouts-{run_tag}".replace("_", "-"), flavor=FLAVOR, image=jobs.VLLM_IMAGE,
        timeout_minutes=limits["timeout_minutes"], remote=remote, cap_dollars=profile.cap_dollars, staged_bytes=int(2e7),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}, shell=shell,
        secrets=("HF_TOKEN", "BASETEN_API_KEY") if profile.sandbox_smoke else ("HF_TOKEN",),
    )  # fmt: skip


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(args: argparse.Namespace) -> int:
    try:
        items_file, requests_file = Path(args.items), Path(args.requests)
        items = [json.loads(line) for line in items_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        requests = [json.loads(line) for line in requests_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        limits = PROFILES[args.profile].limits
        strata = require_pool(items, requests, limits)
        bundle = job_bundle(_sha256(requests_file), _sha256(items_file), args.run_tag, args.profile)
        record = bundles.launch(
            bundle, args.bucket, {REQUESTS_INPUT: requests_file, ITEMS_INPUT: items_file}, submit=args.launch,
            wait=args.wait, spent_dollars=args.spent_dollars, results=("report.json",),
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )  # fmt: skip
    except (ValueError, RuntimeError, OSError) as error:
        print(f"stopped: {error}")
        return 2
    print(json.dumps({**record, "strata": strata, "max_generated_tokens": max_generated_tokens(strata, limits),
                      "limits": limits, "profile": args.profile}, indent=2, default=str))  # fmt: skip
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan")
    planning.add_argument("--items", default=str(REPO_ROOT / "artifacts" / "wave_g" / "pilot_180.jsonl"))
    planning.add_argument("--requests", default=str(REPO_ROOT / "artifacts" / "wave_g" / "pilot_requests.jsonl"))
    planning.add_argument("--bucket", default=BUCKET)
    planning.add_argument("--run-tag", default="pilot1")
    planning.add_argument("--profile", choices=sorted(PROFILES), default="pilot1")
    planning.add_argument("--spent-dollars", type=float, required=True)
    planning.add_argument("--launch", action="store_true")
    planning.add_argument("--wait", action="store_true")
    running = commands.add_parser("run-job")
    for flag in ("--train-dir", "--calibration-dir", "--publish-dir", "--requests-sha256", "--items-sha256"):
        running.add_argument(flag, required=True)
    running.add_argument("--budget-seconds", type=float, required=True)
    running.add_argument("--profile", choices=sorted(PROFILES), default="pilot1")
    args = parser.parse_args(argv)
    commands_map: dict[str, Callable[[argparse.Namespace], int]] = {"plan": plan, "run-job": run_job}
    return commands_map[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
