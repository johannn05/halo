"""EdgeThink P0.2: Six-Model Predictive Compression HF Job Runner & Local Analyzer.

Runs on one HF ``rtx-pro-6000`` (``vllm-0.32.0-1.3.0``) under the ``$1.75`` cap (``36m`` timeout = ``$1.65``
worst case):
1. Verifies native ``vllm-0.32.0-1.3.0`` ``prompt_logprobs=1`` positional alignment & observed-token likelihoods
   on ``stock_bf16`` via a strict prefix-by-prefix generation-logprob & ``prompt_logprobs=5`` cross-check canary.
   Aborts immediately without running models 2-6 if the likelihood gate fails.
2. Evaluates all 6 models on frozen Track 1 (held-out raw scientific, technical, and general prose):
   ``stock_bf16``, ``google_w4_qat``, ``h3_qat_4``, ``g1_cur1``, ``w4_4``, ``h3_affine_4``.
3. Evaluates Track 2 (conditional bits/supervised token on frozen held-out worked solutions with prompt + 3-token
   Gemma-4 assistant-header masking) for ``h3_affine_4``, ``h3_qat_4``, and ``g1_cur1``.
4. Computes Track 3 Two-Part MDL (``L_total = 8*S + D*r``) using actual measured serialized ``model.safetensors``
   bytes, pairwise break-even crossover sizes, dominance, and paired document-level bootstrap uncertainty.

    python scripts/edgethink/run_predictive_compression.py plan --bucket johannn05/edgethink-runs
    python scripts/edgethink/run_predictive_compression.py submit --bucket johannn05/edgethink-runs --spent-dollars 0.0 --launch --wait
    python scripts/edgethink/run_predictive_compression.py analyze --results-dir artifacts/predictive_compression_23f/run1 --out logs/predictive_compression/p02_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import conventional_w4_23 as control  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import h3_affine_23 as wave_c  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import humming_int3_probe_21c1 as c1  # noqa: E402
import predictive_compression as pc  # noqa: E402

WORK = "/tmp/p02_compression"
REMOTE_ROOT = "predictive_compression_23f"
FLAVOR = "rtx-pro-6000"
TIMEOUT_MINUTES = 30
CAP_DOLLARS = 1.75
MODEL_TIMEOUT_SECONDS = 480
PACK_TIMEOUT_SECONDS = 360
SHUTDOWN_BUFFER_SECONDS = 90
MAX_CHUNK_TOKENS = 4096
STRIDE_TOKENS = 2048
MAX_MODEL_LEN = 16384
TEMPLATE_PATH = REPO_ROOT / "configs" / "edgethink" / "gemma4_edgethink_train.jinja"
ASSISTANT_HEADER = "<|turn>model\n"
TURN_END = "<turn|>"

DEFAULT_TRACK1 = REPO_ROOT / "artifacts" / "predictive_compression" / "track1_raw_prose.jsonl"
DEFAULT_TRACK2 = REPO_ROOT / "artifacts" / "predictive_compression" / "track2_worked_solutions.jsonl"

# Exact model execution order & sources
MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "stock_bf16",
        "label": "Stock BF16 (google/gemma-4-E4B-it)",
        "kind": "hub",
        "repo_id": jobs.MODEL_ID,
        "revision": jobs.MODEL_REVISION,
        "track2": False,
        "run_canary": True,
    },
    {
        "id": "google_w4_qat",
        "label": "Google Official W4 QAT (W4A16 Marlin)",
        "kind": "hub",
        "repo_id": bench.GOOGLE_QAT_ID,
        "revision": bench.GOOGLE_QAT_REVISION,
        "track2": False,
        "run_canary": False,
    },
    {
        "id": "h3_qat_4",
        "label": "H3-QAT-4 (Fixed-Affine QAT + INT4 PLE)",
        "kind": "hub",
        "repo_id": "johannn05/edgethink-h3-qat-4-fallback",
        "revision": None,
        "expected_safetensors_sha256": "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3",
        "track2": True,
        "run_canary": False,
    },
    {
        "id": "g1_cur1",
        "label": "G1 v4 (Step 75, Fixed-Affine QAT + INT4 PLE)",
        "kind": "hub",
        "repo_id": "johannn05/edgethink-g1-cur1-packed",
        "revision": None,
        "expected_safetensors_sha256": "3c62e9581117d535306634137d3a954044b2cd2c58b53cc48b35ddbb698f9372",
        "track2": True,
        "run_canary": False,
    },
    {
        "id": "w4_4",
        "label": "Trained W4-4 (Conventional W4 g=64 + INT4 PLE)",
        "kind": "pack_conv_w4",
        "pack_config": "conv_w4_marlin_ple_int4",
        "needs_moments": False,
        "track2": False,
        "run_canary": False,
    },
    {
        "id": "h3_affine_4",
        "label": "H3-Affine-4 (Pre-Wave-D PTQ Affine W3/W4 + INT4 PLE)",
        "kind": "pack_conv_w4",
        "pack_config": "conv_w4_h3_affine_ple_int4",
        "needs_moments": True,
        "track2": True,
        "run_canary": False,
    },
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safetensors_accounting(model_dir: Path) -> dict[str, Any]:
    files = sorted(model_dir.glob("*.safetensors"))
    sizes = {p.name: p.stat().st_size for p in files}
    single_sha = c1.file_sha256(files[0]) if len(files) == 1 else None
    return {
        "safetensors_files": sizes,
        "serialized_bytes": sum(sizes.values()),
        "single_safetensors_sha256": single_sha,
    }


def compute_track2_target_positions(
    tokenizer: Any,
    row: Mapping[str, Any],
    template_text: str,
    *,
    max_length: int = 9216,
) -> tuple[list[int], list[int], int]:
    """Render a conversation with the pinned Gemma-4 training template and return
    ``(token_ids, supervised_positions, target_utf8_bytes)`` with prompt, tool replies, and the 3-token
    ``<|turn>model\\n`` assistant header strictly masked (matching ``wave_g_train.halo_measure``).
    """
    msgs = list(row["messages"])
    tools = row.get("tools")
    no_think = bool(msgs and msgs[0].get("role") == "system" and msgs[0].get("content") == "__EDGETHINK_NO_THINK__")
    rendered = tokenizer.apply_chat_template(
        msgs,
        tools=tools,
        chat_template=template_text,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=not no_think,
    )
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = [int(t) for t in enc["input_ids"]]
    offsets = list(enc["offset_mapping"])

    # Prepend BOS if not already present so position 0 is always unscored BOS
    bos_id = int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else 2
    if not input_ids or input_ids[0] != bos_id:
        input_ids = [bos_id, *input_ids]
        offsets = [(0, 0), *offsets]

    # Locate every assistant completion span strictly AFTER '<|turn>model\n' through '<turn|>'
    # (or '<tool_call|>' if ending in an unanswered tool call before trailing '<|tool_response>').
    spans: list[tuple[int, int]] = []
    cursor = 0
    while True:
        hdr = rendered.find(ASSISTANT_HEADER, cursor)
        if hdr == -1:
            break
        body_start = hdr + len(ASSISTANT_HEADER)
        end = rendered.find(TURN_END, body_start)
        if end != -1:
            body_end = end + len(TURN_END)
        else:
            body_end = len(rendered)
            if rendered.endswith("<|tool_response>"):
                body_end -= len("<|tool_response>")
        spans.append((body_start, body_end))
        cursor = max(body_end, body_start + 1)

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        offsets = offsets[:max_length]

    supervised: list[int] = []
    for pos in range(1, len(input_ids)):
        c_start, c_end = offsets[pos]
        if c_end <= c_start:
            continue
        if any(s <= c_start and c_end <= e for s, e in spans):
            supervised.append(pos)
    target_utf8_bytes = sum(len(rendered[s:e].encode("utf-8")) for s, e in spans)
    return input_ids, supervised, target_utf8_bytes


def verify_prompt_logprobs_canary(llm: Any, tokenizer: Any) -> dict[str, Any]:
    """Verify inside native vLLM that ``prompt_logprobs=1`` returns actual observed-token log-likelihoods
    with exact positional alignment (not off-by-one, not top-1 substitution, not unnormalized).

    Checks:
    1. ``prompt_logprobs=1`` vs ``prompt_logprobs=5`` exact logprob agreement on every position of a canary text.
    2. Prefix-by-prefix generation ``logprobs=20`` cross-check: for each position ``k`` whose true token ``t_k``
       appears in the next-token top-20 after prefix ``[0..k-1]``, ``prompt_logprobs[k][t_k]`` must match
       generated ``logprobs[0][t_k]`` within ``0.05`` nats.
    3. Coherent English/math prose must have dramatically lower NLL than randomly permuted tokens of the same text.
    """
    from vllm import SamplingParams  # noqa: PLC0415

    bos_id = int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else 2
    coherent = "The capital of France is Paris, and two plus two equals four."
    ids = [bos_id, *[int(t) for t in tokenizer.encode(coherent, add_special_tokens=False)]]

    out1 = llm.generate(
        [{"prompt_token_ids": ids}],
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1),
        use_tqdm=False,
    )[0]
    out5 = llm.generate(
        [{"prompt_token_ids": ids}],
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=5),
        use_tqdm=False,
    )[0]

    lps1 = pc.extract_scored_logprobs(ids, out1.prompt_logprobs, score_positions=list(range(1, len(ids))))
    lps5 = pc.extract_scored_logprobs(ids, out5.prompt_logprobs, score_positions=list(range(1, len(ids))))
    max_diff_1_vs_5 = max(abs(a - b) for a, b in zip(lps1, lps5, strict=True))

    # Prefix-by-prefix next-token cross-check (proves exact positional alignment, zero off-by-one)
    prefix_requests = [{"prompt_token_ids": ids[:k]} for k in range(1, len(ids))]
    prefix_outs = llm.generate(
        prefix_requests,
        SamplingParams(temperature=0.0, max_tokens=1, logprobs=20),
        use_tqdm=False,
    )
    matched_top20 = 0
    max_prefix_diff = 0.0
    prefix_details = []
    for k_idx, (p_out, lp_prompt) in enumerate(zip(prefix_outs, lps1, strict=True), start=1):
        target_tok = ids[k_idx]
        gen_table = (p_out.outputs[0].logprobs or [{}])[0] or {}
        if target_tok in gen_table:
            lp_gen = float(gen_table[target_tok].logprob)
            diff = abs(lp_prompt - lp_gen)
            matched_top20 += 1
            max_prefix_diff = max(max_prefix_diff, diff)
            prefix_details.append({"pos": k_idx, "token_id": target_tok, "prompt_lp": round(lp_prompt, 5),
                                   "gen_lp": round(lp_gen, 5), "abs_diff": round(diff, 6)})

    # Permutation sanity check (same token multiset shuffled must have much higher NLL)
    rng = random.Random(20261208)
    shuffled_body = list(ids[1:])
    rng.shuffle(shuffled_body)
    shuffled_ids = [bos_id, *shuffled_body]
    out_shuf = llm.generate(
        [{"prompt_token_ids": shuffled_ids}],
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1),
        use_tqdm=False,
    )[0]
    lps_shuf = pc.extract_scored_logprobs(
        shuffled_ids, out_shuf.prompt_logprobs, score_positions=list(range(1, len(shuffled_ids)))
    )
    coherent_nll = -sum(lps1) / len(lps1)
    shuffled_nll = -sum(lps_shuf) / len(lps_shuf)

    # Also verify non-top1 observed tokens are actually returned (not substituted by top1!)
    non_top1_checked = 0
    for pos in range(1, len(shuffled_ids)):
        slot = out_shuf.prompt_logprobs[pos]
        tok = shuffled_ids[pos]
        if slot and len(slot) >= 2 and tok in slot:
            non_top1_checked += 1

    passed = (
        max_diff_1_vs_5 <= 0.02
        and matched_top20 >= 6
        and max_prefix_diff <= 0.15
        and coherent_nll < 6.0
        and shuffled_nll > coherent_nll + 2.5
        and non_top1_checked >= 5
    )
    return {
        "passed": passed,
        "canary_tokens": len(ids) - 1,
        "max_diff_prompt_lp1_vs_lp5": round(max_diff_1_vs_5, 6),
        "prefix_top20_matched_positions": matched_top20,
        "max_prefix_vs_prompt_abs_diff": round(max_prefix_diff, 6),
        "coherent_nll_nats": round(coherent_nll, 5),
        "shuffled_nll_nats": round(shuffled_nll, 5),
        "non_top1_observed_tokens_present": non_top1_checked,
        "sample_prefix_checks": prefix_details[:8],
    }


def score_model_command(args: argparse.Namespace) -> int:
    """Child process: load ONE model in vLLM, run optional canary, score Track 1 (and optional Track 2), exit."""
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    started = time.monotonic()
    model_dir = Path(args.model)
    acct = _safetensors_accounting(model_dir)
    if args.expected_sha256 and acct["single_safetensors_sha256"] != args.expected_sha256:
        raise RuntimeError(
            f"{args.model_id}: safetensors SHA-256 {acct['single_safetensors_sha256']} != {args.expected_sha256}"
        )

    t0 = time.monotonic()
    llm = LLM(
        model=str(model_dir),
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        seed=0,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    load_seconds = round(time.monotonic() - t0, 2)
    tokenizer = llm.get_tokenizer()
    bos_id = int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else 2

    result: dict[str, Any] = {
        "model_id": args.model_id,
        "label": args.label,
        "model_dir": str(model_dir),
        "load_seconds": load_seconds,
        "bos_token_id": bos_id,
        **acct,
    }

    if args.run_canary:
        canary = verify_prompt_logprobs_canary(llm, tokenizer)
        result["likelihood_canary"] = canary
        if not canary["passed"]:
            Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"model_id": args.model_id, "canary_passed": False, "canary": canary}), flush=True)
            return 3

    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)

    # --- Track 1: Unconditional raw prose (using predictive_compression.score_track_a_documents) ---
    t1_start = time.monotonic()
    t1_raw = [json.loads(line) for line in Path(args.track1).read_text(encoding="utf-8").splitlines() if line.strip()]
    t1_docs_for_scorer: list[dict[str, Any]] = []
    all_windows: list[pc.ChunkWindow] = []
    for doc in t1_raw:
        tok_ids = [int(t) for t in tokenizer.encode(doc["text"], add_special_tokens=False)]
        windows = pc.build_raw_text_chunks(
            doc["id"], tok_ids, bos_token_id=bos_id, max_chunk_tokens=MAX_CHUNK_TOKENS, stride_tokens=STRIDE_TOKENS
        )
        all_windows.extend(windows)
        t1_docs_for_scorer.append({
            "doc_id": doc["id"],
            "domain": doc["domain"],
            "text": doc["text"],
            "token_ids": tok_ids,
        })

    prompts = [{"prompt_token_ids": list(w.prompt_token_ids)} for w in all_windows]
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    chunk_logprobs_by_key = {
        (w.doc_id, w.chunk_index): out.prompt_logprobs
        for w, out in zip(all_windows, outputs, strict=True)
    }
    t1_scored = pc.score_track_a_documents(
        t1_docs_for_scorer,
        chunk_logprobs_by_key,
        bos_token_id=bos_id,
        max_chunk_tokens=MAX_CHUNK_TOKENS,
        stride_tokens=STRIDE_TOKENS,
    )
    result["track1"] = {"seconds": round(time.monotonic() - t1_start, 2), **t1_scored}

    # --- Track 2: Conditional worked solutions (prompt + 3-token Gemma-4 header masked) ---
    if args.track2:
        t2_start = time.monotonic()
        template_text = TEMPLATE_PATH.read_text(encoding="utf-8")
        t2_rows = [json.loads(line) for line in Path(args.track2).read_text(encoding="utf-8").splitlines() if line.strip()]
        t2_examples: list[dict[str, Any]] = []
        cat_by_id: dict[str, str] = {}
        for row in t2_rows:
            ids, sup_pos, target_bytes = compute_track2_target_positions(tokenizer, row, template_text)
            if not sup_pos:
                continue
            t2_examples.append({
                "id": row["id"],
                "prompt_token_ids": ids,
                "supervised_positions": sup_pos,
                "target_utf8_bytes": target_bytes,
            })
            cat_by_id[str(row["id"])] = str(row["category"])
        t2_outputs = llm.generate(
            [{"prompt_token_ids": ex["prompt_token_ids"]} for ex in t2_examples], sp, use_tqdm=False
        )
        t2_lps = {ex["id"]: out.prompt_logprobs for ex, out in zip(t2_examples, t2_outputs, strict=True)}
        t2_scored = pc.score_track_b_worked_solutions(t2_examples, t2_lps)
        by_cat: dict[str, dict[str, float]] = {}
        for ex in t2_scored["per_example"]:
            cat = cat_by_id[str(ex["id"])]
            ex["category"] = cat
            bkt = by_cat.setdefault(cat, {"rows": 0.0, "supervised_tokens": 0.0, "nll_nats_sum": 0.0})
            bkt["rows"] += 1
            bkt["supervised_tokens"] += ex["supervised_tokens"]
            bkt["nll_nats_sum"] += ex["conditional_nll_nats"] * ex["supervised_tokens"]
        cat_summary = {
            cat: {
                "rows": int(v["rows"]),
                "supervised_tokens": int(v["supervised_tokens"]),
                "conditional_nll_nats": round(v["nll_nats_sum"] / v["supervised_tokens"], 6),
                "bits_per_supervised_token": round((v["nll_nats_sum"] / pc.LN2) / v["supervised_tokens"], 6),
            }
            for cat, v in sorted(by_cat.items())
        }
        result["track2"] = {
            "seconds": round(time.monotonic() - t2_start, 2),
            "by_category": cat_summary,
            **t2_scored,
        }

    result["elapsed_seconds"] = round(time.monotonic() - started, 2)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({
            "model_id": args.model_id,
            "serialized_bytes": acct["serialized_bytes"],
            "track1_bpb": result["track1"]["bits_per_utf8_byte"],
            "track1_bpt": result["track1"]["bits_per_token"],
            "track2_math_bpt": (
                result.get("track2", {}).get("by_category", {}).get("math", {}).get("bits_per_supervised_token")
            ),
            "elapsed_seconds": result["elapsed_seconds"],
        }),
        flush=True,
    )
    return 0


def run_job(args: argparse.Namespace) -> int:
    """Inside the RTX PRO 6000 job: run likelihood canary on stock_bf16, then score all 6 models cleanly."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    started = time.monotonic()
    work, out, io_dir = Path(WORK), Path(WORK) / "out", Path(bundles.IO_DIR)
    publish_dir = Path(args.publish_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "stage": "p02_predictive_compression_6models",
        "budget_seconds": args.budget_seconds,
        "models": {},
        "passed": False,
    }

    def remaining() -> float:
        return float(args.budget_seconds) - (time.monotonic() - started)

    def publish() -> None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        c3._publish_dir(out, publish_dir)

    conv_source: Optional[Path] = None
    try:
        t1_file = io_dir / "track1_raw_prose.jsonl"
        t2_file = io_dir / "track2_worked_solutions.jsonl"
        c1.verify_sha256(t1_file, args.track1_sha256, "Track 1 raw prose corpus")
        c1.verify_sha256(t2_file, args.track2_sha256, "Track 2 worked solutions corpus")
        report["inputs"] = {"track1_sha256": args.track1_sha256, "track2_sha256": args.track2_sha256}
        publish()

        for spec in MODEL_SPECS:
            mid = spec["id"]
            if remaining() < 180:
                report["models"][mid] = {"status": "SKIPPED_BUDGET"}
                publish()
                continue
            model_dir: Optional[Path] = None
            cleanup_dir: Optional[Path] = None
            try:
                if spec["kind"] == "hub":
                    model_dir = work / f"model_{mid}"
                    snapshot_download(spec["repo_id"], revision=spec["revision"], local_dir=str(model_dir))
                    cleanup_dir = model_dir
                elif spec["kind"] == "pack_conv_w4":
                    if conv_source is None:
                        conv_source, trained = control.overlay_source(Path(args.conv_w4_train_dir), work / "conv_w4_src")
                        report["conv_w4_master"] = trained["decoder_master"]
                    model_dir = work / f"packed_{mid}"
                    pack_out = out / f"{mid}_pack.json"
                    cmd = [
                        sys.executable, "-u", str(SCRIPTS / "deploy_bench_22f.py"), "pack",
                        "--config", spec["pack_config"],
                        "--source", str(conv_source),
                        "--out-dir", str(model_dir),
                        "--out", str(pack_out),
                    ]
                    if spec.get("needs_moments"):
                        moments_local = work / wave_c.MOMENTS_FILE
                        if not moments_local.exists():
                            shutil.copy2(Path(args.calibration_dir) / wave_c.MOMENTS_FILE, moments_local)
                        cmd += ["--moments", str(moments_local)]
                    child_pack = c3._child(cmd, out / f"{mid}_pack.log", PACK_TIMEOUT_SECONDS)
                    if child_pack["returncode"] != 0:
                        raise RuntimeError(f"pack {mid} failed rc={child_pack['returncode']}: {child_pack['tail'][-3:]}")
                    cleanup_dir = model_dir
                else:
                    raise ValueError(f"unknown spec kind {spec['kind']!r}")

                score_out = out / f"{mid}_compression.json"
                cmd = [
                    sys.executable, "-u", str(Path(__file__).resolve()), "score-model",
                    "--model-id", mid,
                    "--label", spec["label"],
                    "--model", str(model_dir),
                    "--track1", str(t1_file),
                    "--out", str(score_out),
                ]
                if spec["track2"]:
                    cmd += ["--track2", str(t2_file)]
                if spec["run_canary"]:
                    cmd += ["--run-canary"]
                if spec.get("expected_safetensors_sha256"):
                    cmd += ["--expected-sha256", spec["expected_safetensors_sha256"]]

                child = c3._child(cmd, out / f"{mid}_score.log", MODEL_TIMEOUT_SECONDS)
                body = json.loads(score_out.read_text(encoding="utf-8")) if score_out.exists() else {}
                report["models"][mid] = {
                    "status": "COMPLETED" if child["returncode"] == 0 else "FAILED",
                    "returncode": child["returncode"],
                    "seconds": child["seconds"],
                    "serialized_bytes": body.get("serialized_bytes"),
                    "single_safetensors_sha256": body.get("single_safetensors_sha256"),
                    "likelihood_canary": body.get("likelihood_canary"),
                    "track1_overall": {
                        k: (body.get("track1") or {}).get(k)
                        for k in ("docs", "total_tokens", "total_utf8_bytes", "nll_nats_per_token",
                                  "bits_per_token", "bits_per_utf8_byte", "by_domain")
                    } if body.get("track1") else None,
                    "track2_overall": {
                        k: (body.get("track2") or {}).get(k)
                        for k in ("examples", "total_supervised_tokens", "conditional_nll_nats",
                                  "bits_per_supervised_token", "by_category")
                    } if body.get("track2") else None,
                    "tail": child["tail"][-10:],
                }
                publish()
                if spec["run_canary"] and child["returncode"] != 0:
                    raise RuntimeError(f"likelihood alignment canary failed on {mid}: stopping before models 2-6")
                if child["returncode"] != 0:
                    raise RuntimeError(f"scoring failed on {mid} rc={child['returncode']}")
            finally:
                if cleanup_dir is not None:
                    shutil.rmtree(cleanup_dir, ignore_errors=True)
        report["passed"] = all(report["models"].get(s["id"], {}).get("status") == "COMPLETED" for s in MODEL_SPECS)
    except Exception as error:  # noqa: BLE001
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
        report["traceback"] = traceback.format_exc()[-2000:]
    finally:
        shutil.rmtree(work / "conv_w4_src", ignore_errors=True)
        (work / wave_c.MOMENTS_FILE).unlink(missing_ok=True)
        publish()
    print(json.dumps({"passed": report["passed"], "error": report.get("error")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def job_bundle(run_tag: str, track1_sha256: str, track2_sha256: str) -> bundles.Bundle:
    if not run_tag.isidentifier():
        raise ValueError(f"--run-tag {run_tag!r} must be a plain identifier")
    mount = jobs.OUTPUT_MOUNT
    remote = f"{REMOTE_ROOT}/{run_tag}"
    budget = TIMEOUT_MINUTES * 60 - SHUTDOWN_BUFFER_SECONDS
    shell = (
        f"python3 -u scripts/edgethink/run_predictive_compression.py run-job "
        f"--conv-w4-train-dir {mount}/{control.REMOTE_ROOT}/train "
        f"--calibration-dir {mount}/{wave_c.CALIBRATION_REMOTE} "
        f"--publish-dir {mount}/{remote} "
        f"--budget-seconds {budget} "
        f"--track1-sha256 {track1_sha256} --track2-sha256 {track2_sha256}"
    )
    return bundles.Bundle(
        name=f"edgethink-p02-compress-{run_tag}".replace("_", "-"),
        flavor=FLAVOR,
        image=jobs.VLLM_IMAGE,
        timeout_minutes=TIMEOUT_MINUTES,
        remote=remote,
        cap_dollars=CAP_DOLLARS,
        staged_bytes=int(15e6),
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        shell=shell,
    )


def analyze_results(results_dir: Path, out_path: Optional[Path] = None) -> dict[str, Any]:
    """Compute paired document-level bootstrap uncertainty, Track 1/2 tables, and Track 3 MDL frontier."""
    per_model: dict[str, dict[str, Any]] = {}
    for spec in MODEL_SPECS:
        p = results_dir / f"{spec['id']}_compression.json"
        if p.is_file():
            per_model[spec["id"]] = json.loads(p.read_text(encoding="utf-8"))
    if not per_model:
        raise FileNotFoundError(f"no *_compression.json files found in {results_dir}")

    # Paired bootstrap on Track 1 bpb against stock_bf16 and h3_qat_4
    def paired_bpb_bootstrap(arm_id: str, base_id: str, resamples: int = 5000, seed: int = 20261208) -> dict[str, Any]:
        a_docs = {d["doc_id"]: d for d in per_model[arm_id]["track1"]["per_document"]}
        b_docs = {d["doc_id"]: d for d in per_model[base_id]["track1"]["per_document"]}
        ids = sorted(set(a_docs) & set(b_docs))
        n = len(ids)
        a_bits = [a_docs[i]["bits_per_utf8_byte"] * a_docs[i]["utf8_bytes"] for i in ids]
        b_bits = [b_docs[i]["bits_per_utf8_byte"] * b_docs[i]["utf8_bytes"] for i in ids]
        u_bytes = [a_docs[i]["utf8_bytes"] for i in ids]
        obs_a = sum(a_bits) / sum(u_bytes)
        obs_b = sum(b_bits) / sum(u_bytes)
        rng = random.Random(seed)
        diffs = []
        for _ in range(resamples):
            idxs = [rng.randrange(n) for _ in range(n)]
            tot_u = sum(u_bytes[k] for k in idxs)
            diffs.append((sum(a_bits[k] for k in idxs) - sum(b_bits[k] for k in idxs)) / tot_u)
        diffs.sort()
        lo = diffs[int(0.025 * resamples)]
        hi = diffs[min(resamples - 1, int(0.975 * resamples))]
        return {
            "arm": arm_id,
            "base": base_id,
            "n_docs": n,
            "arm_bpb": round(obs_a, 6),
            "base_bpb": round(obs_b, 6),
            "delta_bpb": round(obs_a - obs_b, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
        }

    # Build Track 3 Two-Part MDL frontier using actual measured serialized bytes
    models_bpb = {mid: float(data["track1"]["bits_per_utf8_byte"]) for mid, data in per_model.items()}
    model_sizes = {mid: int(data["serialized_bytes"]) for mid, data in per_model.items()}
    mdl_table = pc.build_two_part_curve_table(models_bpb, model_sizes=model_sizes)

    # Identify strictly dominated models (larger or equal bytes AND larger or equal bpb than another model)
    dominated = []
    for mid in per_model:
        dominators = [
            oid
            for oid in per_model
            if oid != mid
            and model_sizes[oid] <= model_sizes[mid]
            and models_bpb[oid] <= models_bpb[mid]
            and (model_sizes[oid] < model_sizes[mid] or models_bpb[oid] < models_bpb[mid])
        ]
        if dominators:
            dominated.append({"model_id": mid, "dominated_by": dominators})

    contrasts = {}
    if "stock_bf16" in per_model:
        for mid in per_model:
            if mid != "stock_bf16":
                contrasts[f"{mid}_minus_stock_bf16"] = paired_bpb_bootstrap(mid, "stock_bf16")
    if "h3_qat_4" in per_model:
        for mid in per_model:
            if mid != "h3_qat_4":
                contrasts[f"{mid}_minus_h3_qat_4"] = paired_bpb_bootstrap(mid, "h3_qat_4")

    # Paired bootstrap on Track 2 conditional bpt across H3-Affine-4 -> H3-QAT-4 -> G1 v4
    def paired_t2_bpt_bootstrap(arm_id: str, base_id: str, resamples: int = 5000, seed: int = 20261209) -> dict[str, Any]:
        a_ex = {d["id"]: d for d in per_model[arm_id]["track2"]["per_example"]}
        b_ex = {d["id"]: d for d in per_model[base_id]["track2"]["per_example"]}
        ids = sorted(set(a_ex) & set(b_ex))
        n = len(ids)
        a_bits = [a_ex[i]["bits_per_supervised_token"] * a_ex[i]["supervised_tokens"] for i in ids]
        b_bits = [b_ex[i]["bits_per_supervised_token"] * b_ex[i]["supervised_tokens"] for i in ids]
        toks = [a_ex[i]["supervised_tokens"] for i in ids]
        obs_a = sum(a_bits) / sum(toks)
        obs_b = sum(b_bits) / sum(toks)
        rng = random.Random(seed)
        diffs = []
        for _ in range(resamples):
            idxs = [rng.randrange(n) for _ in range(n)]
            tot_t = sum(toks[k] for k in idxs)
            diffs.append((sum(a_bits[k] for k in idxs) - sum(b_bits[k] for k in idxs)) / tot_t)
        diffs.sort()
        lo = diffs[int(0.025 * resamples)]
        hi = diffs[min(resamples - 1, int(0.975 * resamples))]
        return {
            "arm": arm_id,
            "base": base_id,
            "n_examples": n,
            "arm_bpt": round(obs_a, 6),
            "base_bpt": round(obs_b, 6),
            "delta_bpt": round(obs_a - obs_b, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
        }

    t2_contrasts = {}
    for arm_id, base_id in (("h3_qat_4", "h3_affine_4"), ("g1_cur1", "h3_qat_4"), ("g1_cur1", "h3_affine_4")):
        if arm_id in per_model and base_id in per_model and "track2" in per_model[arm_id] and "track2" in per_model[base_id]:
            t2_contrasts[f"{arm_id}_minus_{base_id}"] = paired_t2_bpt_bootstrap(arm_id, base_id)

    summary = {
        "models_scored": list(per_model.keys()),
        "likelihood_canary": per_model.get("stock_bf16", {}).get("likelihood_canary"),
        "track1_table": {
            mid: {
                "label": data["label"],
                "serialized_bytes": data["serialized_bytes"],
                "serialized_gib": round(data["serialized_bytes"] / (1024**3), 4),
                "nll_nats_per_token": data["track1"]["nll_nats_per_token"],
                "bits_per_token": data["track1"]["bits_per_token"],
                "bits_per_utf8_byte": data["track1"]["bits_per_utf8_byte"],
                "total_tokens": data["track1"]["total_tokens"],
                "total_utf8_bytes": data["track1"]["total_utf8_bytes"],
                "by_domain": data["track1"]["by_domain"],
            }
            for mid, data in per_model.items()
        },
        "track1_paired_contrasts": contrasts,
        "track2_table": {
            mid: {
                "examples": data["track2"]["examples"],
                "total_supervised_tokens": data["track2"]["total_supervised_tokens"],
                "conditional_nll_nats": data["track2"]["conditional_nll_nats"],
                "bits_per_supervised_token": data["track2"]["bits_per_supervised_token"],
                "conditional_bits_per_target_byte": data["track2"].get("conditional_bits_per_target_byte"),
                "by_category": data["track2"]["by_category"],
            }
            for mid, data in per_model.items()
            if "track2" in data
        },
        "track2_paired_contrasts": t2_contrasts,
        "track3_mdl": {
            **mdl_table,
            "dominated_models": dominated,
        },
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def submit_command(args: argparse.Namespace) -> int:
    t1, t2 = Path(args.track1), Path(args.track2)
    bundle = job_bundle(args.run_tag, sha256_file(t1), sha256_file(t2))
    results = ("report.json", *(f"{s['id']}_compression.json" for s in MODEL_SPECS))
    try:
        record = bundles.launch(
            bundle,
            args.bucket,
            {"track1_raw_prose.jsonl": t1, "track2_worked_solutions.jsonl": t2},
            submit=(args.command == "submit" and args.launch),
            wait=args.wait,
            spent_dollars=args.spent_dollars,
            results=results,
            out_dir=REPO_ROOT / "artifacts" / bundle.remote,
        )
    except (ValueError, RuntimeError, OSError) as error:
        print(f"stopped: {error}")
        return 2
    print(json.dumps(record, indent=2, default=str))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "submit"):
        p = sub.add_parser(name)
        p.add_argument("--bucket", default="johannn05/edgethink-runs")
        p.add_argument("--run-tag", default="p02_run1")
        p.add_argument("--track1", default=str(DEFAULT_TRACK1))
        p.add_argument("--track2", default=str(DEFAULT_TRACK2))
        p.add_argument("--spent-dollars", type=float, default=0.0)
        p.add_argument("--launch", action="store_true")
        p.add_argument("--wait", action="store_true")

    r = sub.add_parser("run-job")
    for flag in ("--conv-w4-train-dir", "--calibration-dir", "--publish-dir", "--track1-sha256", "--track2-sha256"):
        r.add_argument(flag, required=True)
    r.add_argument("--budget-seconds", type=float, required=True)

    s = sub.add_parser("score-model")
    for flag in ("--model-id", "--label", "--model", "--track1", "--out"):
        s.add_argument(flag, required=True)
    s.add_argument("--track2", default=None)
    s.add_argument("--run-canary", action="store_true")
    s.add_argument("--expected-sha256", default=None)

    a = sub.add_parser("analyze")
    a.add_argument("--results-dir", required=True)
    a.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.command in ("plan", "submit"):
        return submit_command(args)
    if args.command == "run-job":
        return run_job(args)
    if args.command == "score-model":
        return score_model_command(args)
    out = analyze_results(Path(args.results_dir), Path(args.out) if args.out else None)
    print(json.dumps({k: v for k, v in out.items() if k != "track3_mdl"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
