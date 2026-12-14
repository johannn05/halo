"""Wave E verification: durable copies and digests of the confirmation artifacts, Holm-corrected three-seed contrasts.

    python scripts/edgethink/wave_e_verify.py hashes --bucket-listing <hf buckets ls -R --json output> \
        [--volume-listing <dir>=<modal volume ls --json output>]... [--remote-file <bucket|volume>:<path>=<local copy>]... \
        --out logs/23e/wave_e_verify_hashes.json
    python scripts/edgethink/wave_e_verify.py contrasts --out logs/23e/wave_e_verify_contrasts.json

Neither command contacts a remote service: listings and small remote records are fetched beforehand and passed in.
The contrasts reuse the pooled scorer of #22F (``score_bench_22f``) and its paired bootstrap; the p-values come from
a replay of that bootstrap's own resamples, checked against the interval the helper reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import combined_deploy_21c3 as c3  # noqa: E402
import hf_jobs_probe_sync as jobs  # noqa: E402
import score_bench_22f as pool  # noqa: E402
import smpo_21d_data as seeds_21d  # noqa: E402
import w3_asym_confirm_21b1 as confirm  # noqa: E402

BUCKET = "johannn05/edgethink-runs"
VOLUME = "edgethink-runs"
BUCKET_GUARD_BYTES = 82_500_000_000
GIB = 1 << 30
ALPHA = 0.05
SEEDS = (0, 1, 2)
DEPLOY_DIR = REPO_ROOT / "artifacts" / "deploy_22f"
EXISTING_POOL = REPO_ROOT / "logs" / "23e" / "three_seed_contrasts.json"

LEAD = "h3qat_int4"
ARM_TARGETS = {
    "h3qat_int4": "h3_qat_ple_int4",
    "w4_int4": "conv_w4_marlin_ple_int4",
    "hybrid_int4": "arm_b_mixed_w3w4_ple_int4",
    "h3qat_int8": "h3_qat_ple_int8",
    "stock_bf16": "stock_bf16",
}
BASES = ("w4_int4", "hybrid_int4", "h3qat_int8", "stock_bf16")

# (metric, where paired_contrast_21d keeps it, the seed offset its bootstrap draws with, unit, kind).
# The offsets are those of ``w3_asym_confirm_21b1.paired_contrast`` and ``smpo_21d_data.paired_contrast_21d``;
# ``truncated`` is not in either and takes the next unused one. A replay whose interval differs from the
# helper's raises, so a drifted offset cannot pass silently.
METRICS = (
    ("dev_math_strict", ("dev_math", "strict"), 0, "points", "rate"),
    ("ifeval", ("ifeval",), 8, "points", "rate"),
    ("mmlu_pro_non_math", ("mmlu_pro_non_math",), 9, "points", "rate"),
    ("bfcl_tool_use", ("bfcl_tool_use",), 10, "points", "rate"),
    ("dev_math_relaxed", ("dev_math", "relaxed"), 1, "points", "rate"),
    ("dev_math_boxed_valid", ("dev_math", "boxed_valid"), 2, "points", "rate"),
    ("dev_math_truncated", ("dev_math", "truncated"), 11, "points", "rate"),
    ("A1024", ("dev_math", "A1024"), 3, "points", "rate"),
    ("A2048", ("dev_math", "A2048"), 4, "points", "rate"),
    ("A4096", ("dev_math", "A4096"), 5, "points", "rate"),
    ("dev_math_mean_tokens", ("dev_math", "mean_tokens"), 6, "tokens", "rate"),
    ("tokens_per_correct_strict", ("dev_math", "tokens_per_correct"), 7, "tokens", "ratio"),
    ("tokens_per_correct_relaxed", ("dev_math", "tokens_per_correct_relaxed"), 107, "tokens", "ratio"),
)
PRIMARY = ("dev_math_strict", "ifeval", "mmlu_pro_non_math", "bfcl_tool_use")
# The per-item field each dev_math metric reads from a scored seed record.
MATH_FIELDS = {
    "dev_math_strict": "strict", "dev_math_relaxed": "relaxed", "dev_math_boxed_valid": "valid_format",
    "dev_math_truncated": "truncated", "A1024": "a1024", "A2048": "a2048", "A4096": "a4096",
    "dev_math_mean_tokens": "tokens", "tokens_per_correct_strict": "strict", "tokens_per_correct_relaxed": "relaxed",
}  # fmt: skip

# The confirmation artifacts, where their digests are recorded locally and where durable copies are expected.
ARTIFACTS = (
    {
        "name": "conv_w4_master",
        "what": "pre-Wave-D conventional W4 decoder master (258 BF16 tensors)",
        "file": "decoder_master.safetensors",
        "sha256": "acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55",
        "bytes": 7_780_467_752,
        "local_file": None,
        "records": (
            "artifacts/conv_w4_23/train/checksums.json",
            "artifacts/conv_w4_23/train/train_report.json",
            "logs/23_w4/master_volume_copy.json",
            "artifacts/h3_qat_23/train/train_report.json",
        ),
        "bucket": ("conv_w4_23/train/decoder_master.safetensors",),
        "volume": ("masters/conv_w4_23/decoder_master.safetensors",),
        "remote_checksums": ("bucket:conv_w4_23/train/checksums.json", "volume:masters/conv_w4_23/checksums.json"),
    },
    {
        "name": "h3_affine_grid",
        "what": "fixed affine INT3 g=32 scales and zero points of the 84 gate/up layers",
        "file": "affine_params_conv_w4_h3_affine.safetensors",
        "sha256": "3049efa31c09ab22df4f730dbdecd90fe020cbcb9cd14d419d2aab4e4f7784bc",
        "bytes": 206_461_424,
        "local_file": "artifacts/conv_w4_23/wave_c/calibration/affine_params_conv_w4_h3_affine.safetensors",
        "records": (
            "artifacts/h3_qat_23/train/train_report.json",
            "artifacts/h3_qat_23/deploy/eval_confirm_h3_qat/report.json",
            "logs/23e/modal_b200_pack_h3qat4_pack1.json",
        ),
        "bucket": ("conv_w4_23/wave_c/calibration/affine_params_conv_w4_h3_affine.safetensors",),
        "volume": ("b200_smoke_23/inputs_h3_qat_23/affine_params_conv_w4_h3_affine.safetensors",),
        "remote_checksums": ("volume:checkpoints/packed_23e_h3_qat_ple_int4/verify_report.json",),
    },
    {
        "name": "h3_qat_master",
        "what": "post-Wave-D H3-QAT decoder master (258 BF16 tensors)",
        "file": "decoder_master.safetensors",
        "sha256": "c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34",
        "bytes": 7_780_467_752,
        "local_file": None,
        "records": (
            "artifacts/h3_qat_23/train/train_report.json",
            "artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4/report.json",
            "artifacts/h3_qat_23/deploy/eval_confirm_h3_qat/report.json",
            "logs/23e/modal_b200_pack_h3qat4_pack1.json",
        ),
        "bucket": ("h3_qat_23/train/decoder_master.safetensors",),
        "volume": ("masters/h3_qat_23/decoder_master.safetensors",),
        "remote_checksums": ("bucket:h3_qat_23/train/checksums.json", "volume:masters/h3_qat_23/checksums.json"),
    },
    {
        "name": "h3_qat_ple_int4",
        "what": "packed H3-QAT-4 deployment, model.safetensors (compressed-tensors, INT4 PLE)",
        "file": "model.safetensors",
        "sha256": "83f8829ee1717ec91813cb78ab9bf2711674aaf1e0fb0cae8e340af487f1d0a3",
        "bytes": 5_914_469_108,
        "local_file": None,
        "records": (
            "artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4/report.json",
            "artifacts/h3_qat_23/deploy/eval_confirm_h3_qat/report.json",
            "logs/23e/modal_b200_pack_h3qat4_pack1.json",
            "artifacts/b200_smoke_23/h3qat4_smoke1/report.json",
        ),
        "bucket": (),
        "volume": ("checkpoints/packed_23e_h3_qat_ple_int4/model.safetensors",),
        "remote_checksums": (
            "volume:checkpoints/packed_23e_h3_qat_ple_int4/SHA256SUMS",
            "volume:checkpoints/packed_23e_h3_qat_ple_int4/verify_report.json",
        ),
    },
    {
        "name": "h3_qat_ple_int8",
        "what": "packed H3-QAT-8 deployment, model.safetensors (compressed-tensors, INT8 PLE)",
        "file": "model.safetensors",
        "sha256": "05527eaebebadebc6dca9a28317fc0720ecff0cba383f54582cac0e839c34c1f",
        "bytes": 7_323_755_252,
        "local_file": None,
        "records": (
            "artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int8/report.json",
            "artifacts/h3_qat_23/deploy/eval_confirm_h3_qat/report.json",
        ),
        "bucket": (),
        "volume": (),
        "remote_checksums": (),
    },
)
# Independent packs of one target, each recording the packed file's digest: the evidence that a repack from the
# master and the affine grid reproduces the file byte for byte.
PACK_RECORDS = {
    "h3_qat_ple_int4": (
        ("Wave D, RTX PRO 6000 job 6b16e63cee3e16bc21afb51f", "artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4/report.json",
         ("evidence", "h3_qat_ple_int4", "model_safetensors_sha256")),
        ("Wave E, RTX PRO 6000 job 6b16f36bd4e4160c761b66b3", "artifacts/h3_qat_23/deploy/eval_confirm_h3_qat/report.json",
         ("evidence", "h3_qat_ple_int4", "model_safetensors_sha256")),
        ("Modal CPU pack h3qat4_pack1 onto the Volume", "logs/23e/modal_b200_pack_h3qat4_pack1.json",
         ("reports", "h3_qat_ple_int4.verify_report.json", "model_safetensors_sha256")),
    ),
    "h3_qat_ple_int8": (
        ("Wave D, RTX PRO 6000 job 6b16eb9ed4e4160c761b2f32", "artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int8/report.json",
         ("evidence", "h3_qat_ple_int8", "model_safetensors_sha256")),
        ("Wave E, RTX PRO 6000 job 6b16f36bd4e4160c761b66b3", "artifacts/h3_qat_23/deploy/eval_confirm_h3_qat/report.json",
         ("evidence", "h3_qat_ple_int8", "model_safetensors_sha256")),
    ),
}  # fmt: skip
SERVED_DECODER_DIGEST = {
    "sha256": "441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe",
    "kind": "decoder digest, not a file hash",
    "definition": (
        "named_digest_sha256 over the 258 decoder linears: for each key '<path>.weight' in sorted order, "
        "SHA-256 of key UTF-8 bytes followed by the 32-byte SHA-256 of that layer's fake-quantized (training) or "
        "dequantized (served) BF16 weight in row order"
    ),
    "code": (
        "named_digest_sha256 (quantization package); quantization/fixed_clip.py::bf16_bytes_sha256; "
        "training side quantization/hybrid_affine.py::hybrid_snap_sha256 (train_report final_snap_sha256); "
        "served side deploy_bench_22f.py verify-packed / verify-reference (served_decoder_linear_sha256)"
    ),
    "records": (
        "artifacts/h3_qat_23/train/train_report.json",
        "artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4/report.json",
        "artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int8/report.json",
        "artifacts/h3_qat_23/deploy/eval_confirm_h3_qat/report.json",
        "logs/23e/modal_b200_pack_h3qat4_pack1.json",
    ),
}
# Prefixes proposed for runs after Wave E, checked against every listed bucket path and Volume entry.
PROPOSED_NAMESPACES = (
    ("bucket", "wave_f_23/"),
    ("bucket", "cpdi_wave_f/"),
    ("volume", "masters/wave_f_23"),
    ("volume", "checkpoints/packed_wave_f_23_"),
    ("volume", "runs/wave_f_23_"),
    ("volume", "masters/cpdi_wave_f"),
    ("volume", "runs/cpdi_wave_f_"),
)
SERVING = {
    "h3qat_int4": (
        "logs/23d/scores/h3_qat_ple_int4_plain.serving_scored.json",
        "artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4/h3_qat_ple_int4_plain.serving.server.log",
    ),
    "w4_int4": (
        "logs/23_w4/scores/conv_w4_marlin_ple_int4_plain.serving_scored.json",
        "artifacts/conv_w4_23/wave_c/eval_w4_int4/conv_w4_marlin_ple_int4_plain.serving.server.log",
    ),
    "hybrid_int4": (
        "logs/22f/scores/arm_b_mixed_w3w4_ple_int4_plain.serving_scored.json",
        "artifacts/deploy_22f/int4_confirm_bench/arm_b_mixed_w3w4_ple_int4_plain.serving.server.log",
    ),
    "h3qat_int8": (None, None),
    "stock_bf16": (
        "logs/22f/scores/stock_bf16_plain.serving_scored.json",
        "logs/22f/bench/bf16_anchors/stock_bf16_plain.serving.server.log",
    ),
}
PROBE_REPORTS = (
    ("RTX PRO 6000, Wave D deploy job", "artifacts/h3_qat_23/deploy/eval__h3_qat_ple_int4/report.json"),
    ("B200 smoke h3qat4_smoke1 (Modal)", "artifacts/b200_smoke_23/h3qat4_smoke1/report.json"),
)
NOTE_NOT_EQUIVALENCE = (
    "A difference whose interval includes zero is not detected; it is not shown to be absent. Non-significance "
    "is not equivalence: the 95% interval lists the differences the data still allow, and effects beyond its "
    "ends are the only ones it argues against. No equivalence margin was pre-registered, so no equivalence claim "
    "is made."
)


# --- Hashes ---------------------------------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_mentions(record: Any, value: str, path: str = "") -> list[str]:
    """The JSON paths of ``record`` whose string value is ``value``."""
    if isinstance(record, Mapping):
        return [hit for key, item in record.items() for hit in find_mentions(item, value, f"{path}.{key}")]
    if isinstance(record, list):
        return [hit for index, item in enumerate(record) for hit in find_mentions(item, value, f"{path}[{index}]")]
    return [path or "."] if record == value else []


def read_record(path: Path) -> Any:
    """A JSON record, or a ``sha256sum`` listing as ``{file: digest}``."""
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        rows = (line.split(maxsplit=1) for line in text.splitlines() if line.strip())
        return {name.strip().lstrip("*"): digest for digest, name in rows}


def bucket_files(listing: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Path to size of every file in an ``hf buckets ls -R --json`` listing."""
    return {str(row["path"]): int(row["size"]) for row in listing if row.get("type") == "file"}


def parse_human_size(text: str) -> float:
    """Bytes of a size as ``modal volume ls`` prints it (``7.2 GiB``, ``838 B``)."""
    match = re.fullmatch(r"\s*([0-9.]+)\s*(B|KiB|MiB|GiB|TiB)\s*", text)
    if match is None:
        raise ValueError(f"unreadable size {text!r}")
    return float(match.group(1)) * {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": GIB, "TiB": 1 << 40}[match.group(2)]


def volume_entries(listings: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Path to ``{"type", "size"}`` of every entry of the given ``modal volume ls --json`` listings."""
    return {
        str(row["Filename"]): {"type": row["Type"], "size": row["Size"]}
        for rows in listings.values()
        for row in rows
    }


def size_matches_human(expected_bytes: int, human: str) -> bool:
    """Whether a rounded human size (one decimal) is the one ``expected_bytes`` prints as."""
    shown = parse_human_size(human)
    unit = re.search(r"(B|KiB|MiB|GiB|TiB)", human).group(1)
    scale = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": GIB, "TiB": 1 << 40}[unit]
    return abs(expected_bytes / scale - shown / scale) <= 0.05 + 1e-9


def remote_checksum_verdict(artifact: Mapping[str, Any], record: Any) -> dict[str, Any]:
    """Whether a fetched remote record names the artifact's digest, and, where it gives one, its size."""
    mentions = find_mentions(record, artifact["sha256"])
    sizes = []
    if isinstance(record, Mapping) and isinstance(record.get(artifact["file"]), Mapping):
        sizes.append(record[artifact["file"]].get("bytes"))
    if isinstance(record, Mapping) and "model_safetensors_bytes" in record and artifact["file"] == "model.safetensors":
        sizes.append(record["model_safetensors_bytes"])
    return {
        "names_sha256": bool(mentions),
        "at": mentions,
        "bytes_recorded": sizes,
        "bytes_match": all(size == artifact["bytes"] for size in sizes) if sizes else None,
    }


def verify_artifact(
    artifact: Mapping[str, Any],
    bucket: Mapping[str, int],
    volume: Mapping[str, Mapping[str, Any]],
    remote_files: Mapping[str, Path],
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """The local and remote evidence for one artifact. Raises ``ValueError`` when a local record listed for it does
    not name its digest or a local copy hashes differently: the record set would not support the digest."""
    records = {}
    for relative in artifact["records"]:
        mentions = find_mentions(read_record(root / relative), artifact["sha256"])
        if not mentions:
            raise ValueError(f"{relative} does not name {artifact['name']}'s sha256 {artifact['sha256']}")
        records[relative] = mentions
    local = None
    if artifact["local_file"]:
        path = root / artifact["local_file"]
        local = {"path": artifact["local_file"], "present": path.is_file()}
        if path.is_file():
            local |= {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
            if local["sha256"] != artifact["sha256"] or local["bytes"] != artifact["bytes"]:
                raise ValueError(f"{artifact['local_file']} is {local['sha256']} ({local['bytes']} bytes)")
    in_bucket = {
        path: {"present": path in bucket, "bytes": bucket.get(path), "size_matches": bucket.get(path) == artifact["bytes"]}
        for path in artifact["bucket"]
    }
    same_size_elsewhere = sorted(p for p, size in bucket.items() if size == artifact["bytes"] and p not in in_bucket)
    on_volume = {}
    for path in artifact["volume"]:
        entry = volume.get(path)
        on_volume[path] = {
            "listed": entry is not None,
            "size_shown": None if entry is None else entry["size"],
            "size_matches_rounded": None if entry is None else size_matches_human(artifact["bytes"], entry["size"]),
        }
    checks = {}
    for key in artifact["remote_checksums"]:
        checks[key] = (
            remote_checksum_verdict(artifact, read_record(remote_files[key])) if key in remote_files
            else {"fetched": False}
        )  # fmt: skip
    durable = [f"bucket:{p}" for p, v in in_bucket.items() if v["present"] and v["size_matches"]] + [
        f"volume:{p}" for p, v in on_volume.items() if v["listed"] and v["size_matches_rounded"]
    ]
    return {
        "name": artifact["name"],
        "what": artifact["what"],
        "file": artifact["file"],
        "sha256": artifact["sha256"],
        "bytes": artifact["bytes"],
        "local_records": records,
        "local_copy": local,
        "bucket": in_bucket,
        "bucket_files_of_the_same_size_elsewhere": same_size_elsewhere,
        "volume": on_volume,
        "remote_checksum_records": checks,
        "durable_copies_confirmed_by_listing": durable,
        "remote_sha256_confirmed": any(v.get("names_sha256") and v.get("bytes_match") is not False for v in checks.values()),
    }  # fmt: skip


def pack_determinism(root: Path = REPO_ROOT) -> dict[str, Any]:
    """For each packed target, the ``model.safetensors`` digest each independent pack recorded, and whether all
    are the artifact's. A record without the digest at its key path raises ``KeyError``."""
    result = {}
    for target, packs in PACK_RECORDS.items():
        expected = next(a["sha256"] for a in ARTIFACTS if a["name"] == target)
        seen = []
        for label, relative, keys in packs:
            value: Any = read_record(root / relative)
            for key in keys:
                value = value[key]
            seen.append({"pack": label, "record": relative, "model_safetensors_sha256": value})
        distinct = sorted({row["model_safetensors_sha256"] for row in seen})
        result[target] = {
            "packs": seen,
            "distinct_digests": distinct,
            "byte_identical_across_packs": distinct == [expected],
        }
    return result


def _walk(record: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(record, Mapping):
        for key, item in record.items():
            yield from _walk(item, f"{path}.{key}")
    elif isinstance(record, list):
        for index, item in enumerate(record):
            yield from _walk(item, f"{path}[{index}]")
    else:
        yield path, record


def namespace_collisions(bucket: Mapping[str, int], volume: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each proposed prefix with the existing bucket paths or Volume entries that start with it."""
    rows = []
    for where, prefix in PROPOSED_NAMESPACES:
        existing = sorted(p for p in (bucket if where == "bucket" else volume) if p.startswith(prefix))
        rows.append({"where": where, "prefix": prefix, "collides_with": existing, "free": not existing})
    return rows


def build_hashes(
    bucket_listing: Sequence[Mapping[str, Any]],
    volume_listings: Mapping[str, Sequence[Mapping[str, Any]]],
    remote_files: Mapping[str, Path],
    provenance: Mapping[str, Any],
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    bucket = bucket_files(bucket_listing)
    volume = volume_entries(volume_listings)
    total = sum(bucket.values())
    digest_records = {
        relative: find_mentions(read_record(root / relative), SERVED_DECODER_DIGEST["sha256"])
        for relative in SERVED_DECODER_DIGEST["records"]
    }
    if not all(digest_records.values()):
        raise ValueError(f"a record does not name the served decoder digest: {digest_records}")
    return {
        "provenance": dict(provenance),
        "artifacts": [verify_artifact(a, bucket, volume, remote_files, root) for a in ARTIFACTS],
        "served_decoder_digest": {**SERVED_DECODER_DIGEST, "records": digest_records},
        "repack_determinism": pack_determinism(root),
        "bucket_occupancy": {
            "bucket": BUCKET,
            "files": len(bucket),
            "bytes": total,
            "decimal_gb": round(total / 1e9, 3),
            "guard_bytes": BUCKET_GUARD_BYTES,
            "under_guard": total < BUCKET_GUARD_BYTES,
            "headroom_decimal_gb": round((BUCKET_GUARD_BYTES - total) / 1e9, 3),
            "method": "sum of file sizes in a recursive listing, not 'hf buckets info'",
        },
        "proposed_namespaces": namespace_collisions(bucket, volume),
        "volume_dirs_listed": sorted(volume_listings),
    }


# --- Contrasts ------------------------------------------------------------------------------------------------


def resampled_indices(n: int, draws: int, seed: int) -> Iterator[list[int]]:
    """The problem indices of each resample, in the order ``random.Random(seed)`` draws them in
    ``w3_asym_confirm_21b1.paired_bootstrap_rate`` and the tokens-per-correct helpers."""
    rng = random.Random(seed)
    for _ in range(draws):
        yield [rng.randrange(n) for _ in range(n)]


def seed_means(seed_maps: Sequence[Mapping[str, Any]], ids: Sequence[str], field: Optional[str] = None) -> list[float]:
    """Per-problem mean over seeds, summed in seed order as the bootstrap helpers do."""
    pick = (lambda s, i: s[i]) if field is None else (lambda s, i: s[i][field])
    return [sum(float(pick(s, i)) for s in seed_maps) / len(seed_maps) for i in ids]


def rate_draws(
    arm: Sequence[Mapping[str, Any]], base: Sequence[Mapping[str, Any]], *, draws: int, seed: int
) -> list[float]:
    """The resampled mean paired differences of ``confirm.paired_bootstrap_rate`` (same items, seeds, order)."""
    ids = sorted(arm[0].keys())
    deltas = [a - b for a, b in zip(seed_means(arm, ids), seed_means(base, ids))]
    n = len(ids)
    return [sum(deltas[j] for j in idxs) / n for idxs in resampled_indices(n, draws, seed)]


def ratio_draws(
    arm: Sequence[Mapping[str, Mapping[str, Any]]],
    base: Sequence[Mapping[str, Mapping[str, Any]]],
    field: str,
    *,
    draws: int,
    seed: int,
) -> list[float]:
    """The resampled tokens-per-correct differences of ``seeds_21d.paired_bootstrap_tokens_per_correct_field``."""
    ids = sorted(arm[0].keys())
    at, ao = seed_means(arm, ids, "tokens"), seed_means(arm, ids, field)
    bt, bo = seed_means(base, ids, "tokens"), seed_means(base, ids, field)
    out = []
    for idxs in resampled_indices(len(ids), draws, seed):
        a_tok, a_ok = sum(at[j] for j in idxs), sum(ao[j] for j in idxs)
        b_tok, b_ok = sum(bt[j] for j in idxs), sum(bo[j] for j in idxs)
        if a_ok > 0 and b_ok > 0:
            out.append(a_tok / a_ok - b_tok / b_ok)
    return out


def percentile_ci(samples: Sequence[float]) -> list[float]:
    ordered = sorted(samples)
    m = len(ordered)
    return [ordered[int(0.025 * m)], ordered[min(m - 1, int(0.975 * m))]]


def bootstrap_p_two_sided(samples: Sequence[float]) -> float:
    """``min(1, 2 * min(P(d <= 0), P(d >= 0)))`` over the resampled differences, each tail ``(k + 1) / (B + 1)``."""
    b = len(samples)
    low = (sum(d <= 0 for d in samples) + 1) / (b + 1)
    high = (sum(d >= 0 for d in samples) + 1) / (b + 1)
    return min(1.0, 2.0 * min(low, high))


def holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values of one family; ties keep their order by name."""
    order = sorted(pvalues, key=lambda key: (pvalues[key], key))
    m, running, adjusted = len(order), 0.0, {}
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def truncation_contrast(
    arm_records: Sequence[Mapping[str, Any]],
    base_records: Sequence[Mapping[str, Any]],
    *,
    draws: int = confirm.BOOTSTRAP_DRAWS,
    seed: int = confirm.BOOTSTRAP_SEED + 11,
) -> dict[str, Any]:
    """The paired math truncation-rate contrast: per-item truncated flags averaged over seeds, problems resampled
    by ``confirm.paired_bootstrap_rate``."""
    flags = lambda records: [  # noqa: E731
        {k: float(v["truncated"]) for k, v in r["per_item"]["dev_math"].items()} for r in records
    ]
    return confirm.paired_bootstrap_rate(flags(arm_records), flags(base_records), draws=draws, seed=seed)


def _metric_inputs(metric: str, records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if metric in MATH_FIELDS:
        if metric.startswith("tokens_per_correct"):
            return [r["per_item"]["dev_math"] for r in records]
        return [{k: float(v[MATH_FIELDS[metric]]) for k, v in r["per_item"]["dev_math"].items()} for r in records]
    return [r["per_item"][metric] for r in records]


def contrast_rows(
    arm_records: Sequence[Mapping[str, Any]],
    base_records: Sequence[Mapping[str, Any]],
    *,
    draws: int = confirm.BOOTSTRAP_DRAWS,
    seed: int = confirm.BOOTSTRAP_SEED,
) -> dict[str, dict[str, Any]]:
    """Every metric's paired contrast from the existing helpers, with the two-sided bootstrap p of a replay of
    their resamples. Raises ``RuntimeError`` when a replay's interval or difference differs from the helper's."""
    helper = seeds_21d.paired_contrast_21d(arm_records, base_records, draws=draws, seed=seed)
    helper["dev_math"]["truncated"] = truncation_contrast(arm_records, base_records, draws=draws, seed=seed + 11)
    rows = {}
    for metric, where, offset, unit, kind in METRICS:
        result = helper
        for key in where:
            result = result[key]
        arm_in, base_in = _metric_inputs(metric, arm_records), _metric_inputs(metric, base_records)
        if kind == "ratio":
            samples = ratio_draws(arm_in, base_in, MATH_FIELDS[metric], draws=draws, seed=seed + offset)
        else:
            samples = rate_draws(arm_in, base_in, draws=draws, seed=seed + offset)
        if percentile_ci(samples) != list(result["ci95"]):
            raise RuntimeError(f"{metric}: replayed interval {percentile_ci(samples)} is not the helper's {result['ci95']}")
        scale = 100.0 if unit == "points" else 1.0
        rows[metric] = {
            "unit": unit,
            "arm": result.get("arm_mean", result.get("arm_pooled")) * scale,
            "base": result.get("base_mean", result.get("base_pooled")) * scale,
            "difference": result["difference"] * scale,
            "ci95": [result["ci95"][0] * scale, result["ci95"][1] * scale],
            "ci_excludes_zero": result["ci95"][0] > 0 or result["ci95"][1] < 0,
            "p_two_sided": bootstrap_p_two_sided(samples),
            "bootstrap": {"draws": draws, "valid_draws": len(samples), "seed": seed + offset},
            "items": result["n"],
            "seeds": result["seeds"],
        }
    return rows


def apply_holm(contrasts: Mapping[str, Mapping[str, dict[str, Any]]]) -> list[str]:
    """Add ``p_holm`` and a verdict to each primary row, across every contrast at once (one family); label the
    other rows uncorrected. Returns the family's members."""
    family = {f"{name}/{metric}": rows[metric]["p_two_sided"] for name, rows in contrasts.items() for metric in PRIMARY}
    adjusted = holm_adjust(family)
    for name, rows in contrasts.items():
        for metric, row in rows.items():
            if metric in PRIMARY:
                row["family"] = "primary (Holm)"
                row["p_holm"] = adjusted[f"{name}/{metric}"]
                row["detected_after_holm"] = row["p_holm"] < ALPHA
            else:
                row["family"] = "secondary (uncorrected)"
                row["p_holm"] = None
    return sorted(family)


def check_against_pool(contrasts: Mapping[str, Mapping[str, dict[str, Any]]], existing: Mapping[str, Any]) -> dict:
    """Whether the primary differences and intervals equal the ones ``score_bench_22f pool`` wrote for the same
    contrast; a contrast the pool holds only reversed is compared by its difference with the sign flipped."""
    where = {"dev_math_strict": ("dev_math", "strict"), "ifeval": ("ifeval",), "mmlu_pro_non_math": ("mmlu_pro_non_math",),
             "bfcl_tool_use": ("bfcl_tool_use",)}  # fmt: skip
    verdicts = {}
    for name, rows in contrasts.items():
        arm, base = name.split("_minus_")
        same, flipped = existing.get(f"{arm}_minus_{base}"), existing.get(f"{base}_minus_{arm}")
        for metric in PRIMARY:
            if same is not None:
                old = same
                for key in where[metric]:
                    old = old[key]
                match = (
                    abs(old["difference"] * 100 - rows[metric]["difference"]) < 1e-9
                    and [v * 100 for v in old["ci95"]] == rows[metric]["ci95"]
                )
                verdicts[f"{name}/{metric}"] = {"compared": "difference and ci95", "match": match}
            elif flipped is not None:
                old = flipped
                for key in where[metric]:
                    old = old[key]
                match = abs(-old["difference"] * 100 - rows[metric]["difference"]) < 1e-9
                verdicts[f"{name}/{metric}"] = {"compared": "difference (pool holds the reverse)", "match": match}
    return verdicts


def serving_table(root: Path = REPO_ROOT) -> dict[str, Any]:
    """The stored serving measurements of each arm, with the GPU memory and vLLM version its server logged."""
    table = {}
    for arm, (scored, server_log) in SERVING.items():
        if scored is None:
            table[arm] = {"measured": False, "why": "no serving benchmark was run for this file (Wave D/E ran it --no-bench)"}
            continue
        record = json.loads((root / scored).read_text(encoding="utf-8"))
        log = (root / server_log).read_text(encoding="utf-8", errors="replace")
        memory = re.search(r"Free memory on device \(([0-9.]+)/([0-9.]+) GiB\)", log)
        version = re.search(r"version (\d+\.\d+\.\d+)", log)
        entry = {
            "measured": True,
            "scored": scored,
            "requests_sha256": record["requests_sha256"],
            "prompts": record["prompts"],
            "repeats": record["repeats"],
            "device_total_gib_from_server_log": float(memory.group(2)) if memory else None,
            "vllm_version_from_server_log": version.group(1) if version else None,
            "job_flavor": c3.FLAVOR,
            "image": jobs.VLLM_IMAGE,
            "jobs": "one serving job per file; three repeats per concurrency inside it",
        }
        for concurrency, aggregate in record["aggregate"].items():
            entry[f"c{concurrency}"] = {
                key: {"mean": aggregate[key]["mean"], "sd": aggregate[key]["sd"]}
                for key in ("tokens_per_second", "decode_ms_per_token", "ttft_seconds", "e2e_seconds",
                            "gpu_seconds_per_correct_strict", "gpu_seconds_per_correct_relaxed")
                if aggregate.get(key)
            }  # fmt: skip
        table[arm] = entry
    probes = {}
    for label, relative in PROBE_REPORTS:
        record = json.loads((root / relative).read_text(encoding="utf-8"))
        found = {p.rsplit(".", 1)[-1]: v for p, v in _walk(record) if ".served.throughput." in p}
        ms = [v for p, v in _walk(record) if p.endswith(".ms_per_token")]
        probes[label] = {
            "record": relative,
            "throughput_32_prompts_max_1024": found or None,
            "single_stream_ms_per_token": ms,
            "single_stream_ms_per_token_mean": sum(ms) / len(ms) if ms else None,
        }
    return {
        "note": "the frozen 64-prompt serving benchmark (#22F) at c=1 and c=32, one job per file on rtx-pro-6000",
        "arms": table,
        "h3qat_int4_probe_not_the_benchmark": probes,
    }


def build_contrasts(
    arms: Mapping[str, Sequence[Mapping[str, Any]]], *, draws: int = confirm.BOOTSTRAP_DRAWS
) -> dict[str, Any]:
    contrasts = {f"{LEAD}_minus_{base}": contrast_rows(arms[LEAD], arms[base], draws=draws) for base in BASES}
    family = apply_holm(contrasts)
    return {
        "orientation": "H3-QAT-4 minus base; rates in points (percent of items), token metrics in tokens",
        "arms": {name: {"target": ARM_TARGETS[name], "dirs": [r["dir"] for r in records]} for name, records in arms.items()},
        "method": (
            "Each problem's value is the mean over the three inference seeds of each file; the paired difference is "
            "taken per problem and problems are resampled with replacement (10,000 draws, fixed seeds per metric). "
            "Seeds are never resampled apart from their problem, so within-prompt seed dependence is kept, and the "
            "interval covers prompt and sampling variation, not training variation. p is two-sided from the same "
            "resamples: min(1, 2 min(P(d<=0), P(d>=0))) with (k+1)/(B+1) tails."
        ),
        "holm_family": {
            "members": family,
            "size": len(family),
            "definition": "4 contrasts x {strict math, IFEval, MMLU-Pro, BFCL}",
            "alpha": ALPHA,
        },
        "secondary_metrics": [m for m, *_ in METRICS if m not in PRIMARY],
        "secondary_note": "secondary rows carry raw p-values, uncorrected for multiplicity",
        "not_equivalence": NOTE_NOT_EQUIVALENCE,
        "contrasts": contrasts,
    }


def load_arms(root: Path = DEPLOY_DIR) -> dict[str, list[dict[str, Any]]]:
    """Scored seed records of each arm. Raises ``FileNotFoundError`` for a seed directory with no report: grading
    is not part of this check."""
    arms = {}
    for name, target in ARM_TARGETS.items():
        dirs = [root / f"{target}_seed{seed}" for seed in SEEDS]
        missing = [str(d) for d in dirs if not (d / "reports.json").is_file()]
        if missing:
            raise FileNotFoundError(f"unscored seed directories: {missing}")
        arms[name] = pool.score_seed_dirs(dirs, name)
    return arms


def _named(values: Sequence[str]) -> dict[str, Path]:
    return {key: Path(path) for key, _, path in (value.rpartition("=") for value in values)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    hashes = commands.add_parser("hashes", help="digests, durable copies, bucket occupancy, proposed namespaces")
    hashes.add_argument("--bucket-listing", type=Path, required=True)
    hashes.add_argument("--volume-listing", action="append", default=[], metavar="DIR=JSON")
    hashes.add_argument("--remote-file", action="append", default=[], metavar="bucket|volume:PATH=LOCAL")
    contrasts = commands.add_parser("contrasts", help="three-seed paired contrasts of H3-QAT-4, Holm-corrected")
    contrasts.add_argument("--draws", type=int, default=confirm.BOOTSTRAP_DRAWS)
    for command in (hashes, contrasts):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "hashes":
        volume_paths = _named(args.volume_listing)
        remote = _named(args.remote_file)
        provenance = {
            "bucket_listing": {"command": f"hf buckets ls {BUCKET} -R --json", "sha256": file_sha256(args.bucket_listing)},
            "volume_listings": {
                d: {"command": f"python -m modal volume ls {VOLUME} {d} --json", "sha256": file_sha256(p)}
                for d, p in volume_paths.items()
            },
            "remote_files": {key: {"sha256": file_sha256(p)} for key, p in remote.items()},
        }  # fmt: skip
        result = build_hashes(
            json.loads(args.bucket_listing.read_text(encoding="utf-8")),
            {d: json.loads(p.read_text(encoding="utf-8")) for d, p in volume_paths.items()},
            remote,
            provenance,
        )
    else:
        result = build_contrasts(load_arms(), draws=args.draws)
        if EXISTING_POOL.is_file():
            existing = json.loads(EXISTING_POOL.read_text(encoding="utf-8"))["contrasts"]
            result["agreement_with_three_seed_contrasts_json"] = check_against_pool(result["contrasts"], existing)
        result["serving"] = serving_table()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
