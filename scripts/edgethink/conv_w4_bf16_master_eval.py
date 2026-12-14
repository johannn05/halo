"""Option C Continuous-Master Intelligence Diagnostic (Frozen-710 Seed-0, unquantized BF16).

Evaluates the existing Stage-1 ``conv_w4_23`` continuous BF16 decoder master
(``conv_w4_23/train/decoder_master.safetensors``, SHA-256 ``acb4226f...``) overlaid onto
pinned stock ``google/gemma-4-E4B-it@4ecc2ba6`` with ZERO deployment quantization, under
the exact Frozen-710 Seed-0 serving contract (``logs/22f/frozen_requests_710_manifest.json``).

Scientific note:
- ``conv_w4_23`` was trained under live symmetric W4 g=64 STE fake-quantization (not pure
  unquantized BF16 SFT). Evaluating its continuous BF16 master tests whether general-intelligence
  loss is already present in the continuous master weights versus emerging/intensifying under
  deployment quantization (W4-8, W4-4, H3-Affine-4, H3-QAT-4).
- Ephemeral overlay stays strictly on ``/tmp`` inside the HF job and is deleted in ``finally:``;
  ZERO model weight files are uploaded to HF.

Usage:
    python scripts/edgethink/conv_w4_bf16_master_eval.py submit --bucket johannn05/edgethink-runs
    python scripts/edgethink/conv_w4_bf16_master_eval.py submit --bucket johannn05/edgethink-runs --submit --wait
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import conventional_w4_23 as conv_w4  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402

EXPECTED_MASTER_SHA256 = "acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55"
EXPECTED_MASTER_BYTES = 7_780_467_752
EXPECTED_DECODER_TENSORS = 258
EXPECTED_STOCK_NON_DECODER_TENSORS = 1_872  # 2,130 stock safetensors - 258 decoder linears (train ckpt omits 54 buffers)
MIN_NON_DECODER_TENSORS = 1_818
EXPECTED_STOCK_MODEL_ID = jobs.MODEL_ID
EXPECTED_STOCK_REVISION = jobs.MODEL_REVISION

REMOTE_ROOT = "conv_w4_23/bf16_master_diag"
TRAIN_REMOTE_ROOT = f"{conv_w4.REMOTE_ROOT}/train"
WORK_DIR = "/tmp/conv_w4_bf16_master"
EVAL_TAG = "conv_w4_bf16_master_seed0"
EVAL_CONCURRENCY = 96

# Hard HF cap: $0.83 total including all execution overhead (including $0.0321 prior 36s abort).
# On rtx-pro-6000 ($2.75/h), 17 minutes = $0.7792 -> cumulative worst case $0.8113 <= $0.83.
HF_CAP_DOLLARS = 0.83
TIMEOUT_MINUTES = 17
COMPACT_STAGED_BYTES = 20_000_000  # <= 20 MB compact reports/completions only; ZERO weights uploaded

PACKED_KEY_SUFFIXES = (".weight_packed", ".weight_scale", ".weight_shape", ".weight_zero_point")
QUANT_LOG_PATTERNS = (
    "compressed-tensors",
    "MarlinLinearKernel",
    "HummingLinearKernel",
    "quantization=compressed",
    "quantization='compressed",
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _decoder_bf16_digest(tensors: Mapping[str, Any], keys: Sequence[str]) -> str:
    """Deterministic SHA-256 over sorted decoder key names, shapes, dtypes, and raw BF16 bytes."""
    import torch  # noqa: PLC0415

    h = hashlib.sha256()
    for key in sorted(keys):
        t = tensors[key].detach().cpu().contiguous()
        if t.dtype != torch.bfloat16:
            raise ValueError(f"Decoder tensor {key!r} has dtype {t.dtype}, expected torch.bfloat16")
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(b"\x00")
        h.update(t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()


def audit_vllm_bf16_log(log_text: str) -> dict[str, Any]:
    """Verify from vLLM server startup log that the served model loaded as unquantized BF16."""
    quant_hits = [pat for pat in QUANT_LOG_PATTERNS if pat.lower() in log_text.lower()]
    m_gib = re.search(r"Model loading took\s+([0-9]+(?:\.[0-9]+)?)\s*GiB", log_text)
    loaded_gib = float(m_gib.group(1)) if m_gib else None
    m_quant_cfg = re.search(r"quantization\s*=\s*([^\s,\)]+)", log_text)
    quant_field = m_quant_cfg.group(1).strip("'\"") if m_quant_cfg else None
    quant_none = quant_field in (None, "None", "none")
    return {
        "unquantized_bf16_confirmed": (not quant_hits) and quant_none,
        "quantization_log_hits": quant_hits,
        "vllm_quantization_field": quant_field,
        "loaded_model_weights_gib": loaded_gib,
        "bfloat16_mentioned": ("bfloat16" in log_text.lower()),
    }


def build_and_verify_bf16_master_checkpoint(
    *,
    stock_dir: Path,
    master_path: Path,
    train_report_path: Optional[Path],
    out_dir: Path,
    decoder_keys: Sequence[str],
    expected_master_sha256: Optional[str] = EXPECTED_MASTER_SHA256,
    expected_master_bytes: Optional[int] = EXPECTED_MASTER_BYTES,
    expected_non_decoder_count: Optional[int] = EXPECTED_STOCK_NON_DECODER_TENSORS,
) -> dict[str, Any]:
    """Overlay continuous BF16 decoder master onto stock BF16 and verify every tensor & config invariant."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    if not master_path.is_file():
        raise FileNotFoundError(f"Missing continuous master file: {master_path}")
    actual_bytes = master_path.stat().st_size
    actual_sha256 = _file_sha256(master_path)

    if expected_master_bytes is not None and actual_bytes != expected_master_bytes:
        raise ValueError(f"Master byte size mismatch: got {actual_bytes}, expected {expected_master_bytes}")
    if expected_master_sha256 is not None and actual_sha256 != expected_master_sha256:
        raise ValueError(f"Master SHA-256 mismatch: got {actual_sha256}, expected {expected_master_sha256}")

    if train_report_path is not None:
        tr = json.loads(train_report_path.read_text(encoding="utf-8"))
        if not tr.get("passed"):
            raise RuntimeError("conv_w4_23 train_report.json does not report passed=true")
        rec_sha = (tr.get("decoder_master") or {}).get("sha256")
        if rec_sha != actual_sha256:
            raise ValueError(f"train_report.json SHA-256 {rec_sha!r} != staged file {actual_sha256!r}")

    cfg_path = stock_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Stock config.json missing in {stock_dir}")
    stock_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "quantization_config" in stock_cfg and stock_cfg["quantization_config"] is not None:
        raise ValueError("Stock config.json unexpectedly contains quantization_config")

    stock_tensors: dict[str, torch.Tensor] = {}
    for sf in sorted(stock_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt") as handle:
            for k in handle.keys():  # noqa: SIM118
                stock_tensors[k] = handle.get_tensor(k)

    master_tensors = load_file(str(master_path))
    wanted = list(decoder_keys)
    wanted_set = set(wanted)
    if sorted(master_tensors.keys()) != sorted(wanted):
        raise ValueError(
            f"Master tensor keys ({len(master_tensors)}) do not match expected {len(wanted)} decoder keys"
        )

    packed_keys = [k for k in (*stock_tensors.keys(), *master_tensors.keys()) if k.endswith(PACKED_KEY_SUFFIXES)]
    if packed_keys:
        raise ValueError(f"Found quantized/packed keys in BF16 overlay inputs: {packed_keys[:5]}")

    non_decoder_keys = sorted(k for k in stock_tensors if k not in wanted_set)
    if expected_non_decoder_count is not None and len(non_decoder_keys) != expected_non_decoder_count:
        raise ValueError(
            f"Non-decoder tensor count mismatch: got {len(non_decoder_keys)}, expected {expected_non_decoder_count}"
        )

    changed_decoder = 0
    for k in wanted:
        if k not in stock_tensors:
            raise ValueError(f"Decoder key {k!r} absent from stock snapshot")
        s_t, m_t = stock_tensors[k], master_tensors[k]
        if m_t.dtype != torch.bfloat16:
            raise ValueError(f"Master decoder tensor {k!r} has dtype {m_t.dtype}, expected torch.bfloat16")
        if s_t.shape != m_t.shape or s_t.dtype != m_t.dtype:
            raise ValueError(f"Shape/dtype mismatch on {k!r}: stock {(s_t.shape, s_t.dtype)} vs master {(m_t.shape, m_t.dtype)}")
        if not bool(torch.equal(s_t, m_t)):
            changed_decoder += 1

    if changed_decoder == 0:
        raise ValueError("Overlay produced 0 changed decoder tensors vs stock — master weights were not applied")

    stock_dec_sha = _decoder_bf16_digest(stock_tensors, wanted)
    master_dec_sha = _decoder_bf16_digest(master_tensors, wanted)
    if stock_dec_sha == master_dec_sha:
        raise ValueError("Merged decoder digest equals stock decoder digest")

    merged = {**stock_tensors, **{k: master_tensors[k] for k in wanted}}

    # Verify post-overlay invariants on the exact merged dictionary before writing
    if len(merged) != len(stock_tensors):
        raise ValueError(f"Merged tensor count {len(merged)} != stock count {len(stock_tensors)}")
    for k in wanted:
        if not bool(torch.equal(merged[k], master_tensors[k])):
            raise ValueError(f"Post-overlay decoder mismatch on {k!r}")
    unchanged_non_decoder = 0
    for k in non_decoder_keys:
        if not bool(torch.equal(merged[k], stock_tensors[k])):
            raise ValueError(f"Non-decoder tensor {k!r} mutated during overlay")
        unchanged_non_decoder += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    merged_sf = out_dir / "model.safetensors"
    save_file(merged, str(merged_sf), metadata={"format": "pt"})
    copied_aux: list[str] = []
    for extra in sorted(stock_dir.iterdir()):
        if not extra.is_file():
            continue
        if extra.suffix == ".safetensors" or extra.name.endswith(".index.json") or extra.name.startswith(".git"):
            continue
        shutil.copy2(extra, out_dir / extra.name)
        copied_aux.append(extra.name)

    # Re-verify written config.json has zero quantization_config
    out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    if "quantization_config" in out_cfg and out_cfg["quantization_config"] is not None:
        raise ValueError("Output config.json unexpectedly contains quantization_config")

    return {
        "master_file": str(master_path.name),
        "master_bytes": actual_bytes,
        "master_sha256": actual_sha256,
        "decoder_tensors_verified_bf16": len(wanted),
        "decoder_tensors_changed_vs_stock": changed_decoder,
        "non_decoder_tensors_verified_unchanged": unchanged_non_decoder,
        "total_merged_tensors": len(merged),
        "merged_safetensors_bytes": merged_sf.stat().st_size,
        "stock_decoder_bf16_sha256": stock_dec_sha,
        "merged_decoder_bf16_sha256": master_dec_sha,
        "config_has_quantization_config": False,
        "packed_quantized_keys_count": 0,
        "copied_aux_files": copied_aux,
        "deployment_quantization_absent": True,
    }


def eval_uploads() -> dict[str, Path]:
    """Pinned Frozen-710 Seed-0 request queue + sanity prompts, hash-verified before upload."""
    manifest = json.loads((conv_w4.LOG_DIR_22F / "frozen_requests_710_manifest.json").read_text(encoding="utf-8"))
    seed0 = manifest["seeds"]["0"]
    req_path = Path(seed0["path"]) if Path(seed0["path"]).is_absolute() else REPO_ROOT / seed0["path"]
    if _file_sha256(req_path) != seed0["sha256"]:
        raise ValueError(f"{req_path} SHA-256 does not match frozen manifest ({seed0['sha256']})")
    sanity_path = conv_w4.GENERATION_DIR / "sanity.json"
    if _file_sha256(sanity_path) != manifest["sanity"]["sha256"]:
        raise ValueError(f"{sanity_path} SHA-256 does not match frozen manifest")
    return {"requests_seed0.jsonl": req_path, "sanity.json": sanity_path}


def eval_bundle() -> bundles.Bundle:
    """Single rtx-pro-6000 HF Job enforcing $0.8250 worst case <= $0.83 hard cap."""
    return bundles.Bundle(
        name="edgethink-conv-w4-bf16-master-diag",
        flavor="rtx-pro-6000",
        image=jobs.VLLM_IMAGE,
        timeout_minutes=TIMEOUT_MINUTES,
        remote=REMOTE_ROOT,
        cap_dollars=HF_CAP_DOLLARS,
        staged_bytes=COMPACT_STAGED_BYTES,
        env={"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"},
        shell=(
            f"python3 -u scripts/edgethink/conv_w4_bf16_master_eval.py eval-job "
            f"--train-dir {jobs.OUTPUT_MOUNT}/{TRAIN_REMOTE_ROOT} "
            f"--publish-dir {jobs.OUTPUT_MOUNT}/{REMOTE_ROOT}"
        ),
    )


def eval_job(args: argparse.Namespace) -> int:
    """Inside rtx-pro-6000 vLLM job: verify overlay on /tmp, serve unquantized BF16, run Frozen-710 Seed 0."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    import combined_deploy_21c3 as c3  # noqa: PLC0415

    started = time.monotonic()
    work = Path(WORK_DIR)
    out = work / "out"
    source = work / "source"
    publish = Path(args.publish_dir)
    io_dir = Path(bundles.IO_DIR)
    train_dir = Path(args.train_dir)
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": "edgethink.conv_w4_bf16_master_diag.v1",
        "diagnostic_distinction": (
            "Evaluates the continuous BF16 master weights of Stage-1 conv_w4_23 (trained under live symmetric "
            "W4 g=64 STE fake-quantization, NOT pure unquantized BF16 SFT) overlaid onto stock BF16 without "
            "deployment quantization. Continuous-master inference is explicitly distinct from the fake-quantized "
            "training policy and from W4-8 / W4-4 / H3-QAT-4 deployment quantization."
        ),
        "stock_model_id": EXPECTED_STOCK_MODEL_ID,
        "stock_revision": EXPECTED_STOCK_REVISION,
        "eval_tag": EVAL_TAG,
        "eval_queue": "frozen_710_seed0",
        "concurrency": EVAL_CONCURRENCY,
        "no_full_model_uploaded": True,
        "passed": False,
    }

    def _save() -> None:
        report["seconds"] = round(time.monotonic() - started, 1)
        (out / "bf16_master_eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        # Publish ONLY compact report/completions/logs; never any safetensors weights
        publish.mkdir(parents=True, exist_ok=True)
        for item in out.iterdir():
            if item.is_file() and item.suffix != ".safetensors":
                shutil.copy2(item, publish / item.name)

    try:
        t_dl = time.monotonic()
        stock_dir = Path(
            snapshot_download(EXPECTED_STOCK_MODEL_ID, revision=EXPECTED_STOCK_REVISION, local_dir=str(work / "stock"))
        )
        report["stock_download_seconds"] = round(time.monotonic() - t_dl, 1)

        t_ov = time.monotonic()
        verification = build_and_verify_bf16_master_checkpoint(
            stock_dir=stock_dir,
            master_path=train_dir / conv_w4.DECODER_MASTER,
            train_report_path=train_dir / "train_report.json",
            out_dir=source,
            decoder_keys=conv_w4.decoder_weight_keys(),
        )
        verification["overlay_and_verify_seconds"] = round(time.monotonic() - t_ov, 1)
        report["verification"] = verification
        # Free raw stock copy immediately after byte-for-byte overlay verification
        shutil.rmtree(work / "stock", ignore_errors=True)
        _save()

        sanity = json.loads((io_dir / "sanity.json").read_text(encoding="utf-8"))
        eval_res = c3.run_vllm_eval(
            source,
            io_dir / "requests_seed0.jsonl",
            sanity,
            out,
            EVAL_TAG,
            concurrency=EVAL_CONCURRENCY,
        )
        report["eval"] = eval_res

        server_log = out / f"{EVAL_TAG}.server.log"
        if server_log.is_file():
            log_audit = audit_vllm_bf16_log(server_log.read_text(encoding="utf-8", errors="replace"))
            report["vllm_bf16_audit"] = log_audit
            if not log_audit["unquantized_bf16_confirmed"]:
                raise RuntimeError(f"vLLM startup log failed unquantized BF16 check: {log_audit}")

        if not eval_res.get("passed"):
            raise RuntimeError(f"Frozen-710 Seed-0 evaluation failed: {eval_res.get('error')}")

        report["passed"] = True
    except Exception as error:  # noqa: BLE001
        report["error"] = f"{type(error).__name__}: {error}"[:2000]
    finally:
        shutil.rmtree(source, ignore_errors=True)
        shutil.rmtree(work / "stock", ignore_errors=True)
        _save()

    print(
        json.dumps(
            {
                k: report.get(k)
                for k in ("passed", "error", "seconds", "verification", "vllm_bf16_audit", "eval")
            },
            indent=2,
            default=str,
        ),
        flush=True,
    )
    return 0 if report["passed"] else 1


def submit(args: argparse.Namespace) -> int:
    bundle = eval_bundle()
    uploads = eval_uploads()
    results = (
        "bf16_master_eval_report.json",
        f"{EVAL_TAG}.summary.json",
        f"{EVAL_TAG}.completions.jsonl",
        f"{EVAL_TAG}.server.log",
    )
    try:
        record = bundles.launch(
            bundle,
            args.bucket,
            uploads,
            submit=args.submit,
            wait=args.wait,
            spent_dollars=args.spent_dollars,
            results=results,
            out_dir=REPO_ROOT / "artifacts" / "conv_w4_23" / "bf16_master_diag",
        )
    except (ValueError, RuntimeError) as error:
        print(f"stopped: {error}", flush=True)
        return 2
    print(json.dumps(record, indent=2, default=str), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_sub = sub.add_parser("submit", help="Dry-run (default) or submit Option C HF Job under $0.83 cap.")
    p_sub.add_argument("--bucket", required=True)
    p_sub.add_argument("--submit", action="store_true")
    p_sub.add_argument("--wait", action="store_true")
    p_sub.add_argument("--spent-dollars", type=float, default=0.0)

    p_eval = sub.add_parser("eval-job", help="Run inside rtx-pro-6000 vLLM HF Job.")
    p_eval.add_argument("--train-dir", required=True)
    p_eval.add_argument("--publish-dir", required=True)

    args = parser.parse_args(argv)
    if args.command == "submit":
        return submit(args)
    return eval_job(args)


if __name__ == "__main__":
    raise SystemExit(main())
