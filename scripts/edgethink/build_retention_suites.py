"""Build the four local general-retention suites and their checksum manifest.

    python scripts/edgethink/build_retention_suites.py --download      # fetch pinned public files, build, freeze
    python scripts/edgethink/build_retention_suites.py --dry-run       # select and hash, write nothing
    python scripts/edgethink/build_retention_suites.py --verify        # rebuild and compare with the manifest

Sources, all public and read without a token at a pinned revision (``SOURCES``):

* ``google/IFEval`` for instruction following. Rows whose every instruction has a deterministic checker
  (``evaluation.map_official_ifeval_row``) are eligible; the selection is split evenly between thinking on and off.
* ``TIGER-Lab/MMLU-Pro`` (test split) without the ``math`` category.
* ``gorilla-llm/Berkeley-Function-Calling-Leaderboard``: ``simple`` and ``multiple`` for call items,
  ``irrelevance`` for no-call items.
* the project's frozen ``dev_math`` split, checked against ``manifests/dataset_splits_sha256.json``.

Selection is stratified and seeded: within each stratum the rows are shuffled by a generator seeded from the seed,
the suite and the stratum name, and the first rows up to the stratum's quota are taken. The same sources and seed
give the same suites on any machine.

The suites are written as JSONL under ``artifacts/retention_suites/`` (not tracked). The tracked output is
``manifests/retention_suites_sha256.json``: source revisions and file checksums, the selected row keys, and the
checksum of every suite file. No benchmark text is committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation import (  # noqa: E402
    MMLU_PRO_MATH_CATEGORIES,
    RETENTION_SUITE_SIZES,
    ToolCall,
    assert_non_math_mmlu_pro,
    map_official_ifeval_row,
    official_ifeval_row_supported,
    tool_call_matches,
    validate_ifeval_items,
)

FORMAT_VERSION = 1
DEFAULT_SEED = 20261202
SUITE_FILES = {
    "ifeval": "ifeval.jsonl",
    "mmlu_pro_non_math": "mmlu_pro_non_math.jsonl",
    "dev_math": "dev_math.jsonl",
    "bfcl_tool_use": "bfcl_tool_use.jsonl",
}
IFEVAL_PER_MODE = 80
MMLU_ITEMS = 240
DEV_MATH_ITEMS = 150
BFCL_CALL_QUOTAS = {"simple": 80, "multiple": 40}
BFCL_IRRELEVANCE_ITEMS = 40
RECORD_FORMAT = "JSON lines, sorted keys, UTF-8, LF"

# name -> (Hub dataset id, revision, license, files)
SOURCES: dict[str, dict[str, Any]] = {
    "ifeval": {
        "repo_id": "google/IFEval",
        "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "license": "apache-2.0",
        "files": {"rows": "ifeval_input_data.jsonl"},
    },
    "mmlu_pro": {
        "repo_id": "TIGER-Lab/MMLU-Pro",
        "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "license": "mit",
        "files": {"rows": "data/test-00000-of-00001.parquet"},
    },
    "bfcl": {
        "repo_id": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "license": "apache-2.0",
        "files": {
            "simple": "BFCL_v3_simple.json",
            "multiple": "BFCL_v3_multiple.json",
            "irrelevance": "BFCL_v3_irrelevance.json",
            "simple_answers": "possible_answer/BFCL_v3_simple.json",
            "multiple_answers": "possible_answer/BFCL_v3_multiple.json",
        },
    },
}
DEFAULT_SOURCES_DIR = REPO_ROOT / "artifacts" / "retention_sources"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "retention_suites"
DEFAULT_MANIFEST = REPO_ROOT / "manifests" / "retention_suites_sha256.json"
DEFAULT_DEV_MATH = REPO_ROOT / "reference" / "datasets" / "splits" / "dev_math.jsonl"
SPLITS_MANIFEST = REPO_ROOT / "manifests" / "dataset_splits_sha256.json"

_SCHEMA_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string", "String": "string"}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_jsonl(records: Sequence[Mapping[str, Any]]) -> bytes:
    lines = [json.dumps(record, sort_keys=True, ensure_ascii=False) for record in records]
    return ("\n".join(lines) + "\n").encode("utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_rows(path: Path) -> list[dict[str, Any]]:
    """JSON lines, or a parquet file (MMLU-Pro on the Hub)."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as parquet  # noqa: PLC0415 - only the Hub copy of MMLU-Pro needs it

        return parquet.read_table(path).to_pylist()
    return read_jsonl(path)


def source_path(sources_dir: Path, name: str, role: str) -> Path:
    spec = SOURCES[name]
    return sources_dir / spec["repo_id"].split("/")[1] / spec["files"][role]


def download_sources(sources_dir: Path) -> None:
    """Fetch every pinned source file anonymously. Nothing is sent but the public file requests."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    for spec in SOURCES.values():
        for filename in spec["files"].values():
            hf_hub_download(
                spec["repo_id"],
                filename,
                repo_type="dataset",
                revision=spec["revision"],
                token=False,
                local_dir=sources_dir / spec["repo_id"].split("/")[1],
            )


def load_sources(sources_dir: Path) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """``({source: {role: rows}}, provenance)`` from files laid out as the Hub repositories are."""
    loaded: dict[str, dict[str, list[dict[str, Any]]]] = {}
    provenance: dict[str, Any] = {}
    for name, spec in SOURCES.items():
        loaded[name] = {}
        files = {}
        for role, filename in spec["files"].items():
            path = source_path(sources_dir, name, role)
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; run with --download, or point --sources-dir at the files")
            loaded[name][role] = read_rows(path)
            files[filename] = {"sha256": sha256_bytes(path.read_bytes()), "num_rows": len(loaded[name][role])}
        provenance[name] = {
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "license": spec["license"],
            "files": files,
        }
    return loaded, provenance


def load_dev_math(path: Path, expected_sha256: Optional[str]) -> list[dict[str, Any]]:
    """The frozen ``dev_math`` split. Its checksum must equal the one frozen in the split manifest."""
    payload = path.read_bytes()
    actual = sha256_bytes(payload)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"{path} has sha256 {actual}, but the frozen dev_math split is {expected_sha256}")
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def allocate_quotas(sizes: Mapping[str, int], total: int, *, equal: bool = False) -> dict[str, int]:
    """Split ``total`` over strata: proportionally to their sizes, or equally, never beyond a stratum's size.

    Remainders go to the strata with the largest fractional share, ties broken by name, so the result depends on the
    sizes alone.
    """
    names = sorted(name for name, size in sizes.items() if size > 0)
    if total > sum(sizes[name] for name in names):
        raise ValueError(f"cannot select {total} rows from {sum(sizes.values())} eligible rows")
    quotas = {name: 0 for name in names}
    remaining = total
    while remaining > 0:
        open_names = [name for name in names if quotas[name] < sizes[name]]
        weights = {name: 1.0 if equal else float(sizes[name]) for name in open_names}
        scale = sum(weights.values())
        shares = {name: remaining * weights[name] / scale for name in open_names}
        granted = 0
        for name in open_names:
            take = min(int(shares[name]), sizes[name] - quotas[name])
            quotas[name] += take
            granted += take
        if granted == 0:  # only fractions are left: one row each, largest share first
            for name in sorted(open_names, key=lambda n: (-(shares[n] - int(shares[n])), n))[:remaining]:
                quotas[name] += 1
                granted += 1
        remaining -= granted
    return quotas


def stratified_sample(
    rows: Sequence[Mapping[str, Any]],
    stratum_of: Callable[[Mapping[str, Any]], str],
    total: int,
    seed: int,
    suite: str,
    *,
    equal: bool = False,
) -> tuple[list[tuple[int, Mapping[str, Any]]], dict[str, int]]:
    """``(selected (source index, row) pairs in source order, quota per stratum)``."""
    strata: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        strata.setdefault(stratum_of(row), []).append(index)
    quotas = allocate_quotas({name: len(indices) for name, indices in strata.items()}, total, equal=equal)
    chosen: list[int] = []
    for name in sorted(quotas):
        indices = list(strata[name])
        random.Random(f"{seed}:{suite}:{name}").shuffle(indices)
        chosen += indices[: quotas[name]]
    return [(index, rows[index]) for index in sorted(chosen)], quotas


def build_ifeval(rows: Sequence[Mapping[str, Any]], seed: int, per_mode: int = IFEVAL_PER_MODE):
    eligible = [row for row in rows if official_ifeval_row_supported(row)]
    selected, quotas = stratified_sample(
        eligible, lambda row: row["instruction_id_list"][0].split(":")[0], 2 * per_mode, seed, "ifeval"
    )
    order = list(range(len(selected)))
    random.Random(f"{seed}:ifeval:thinking").shuffle(order)
    thinking_on = set(order[:per_mode])
    items = [
        {
            "id": f"ifeval-{row['key']}",
            "source_key": row["key"],
            "prompt": row["prompt"],
            "thinking": position in thinking_on,
            "instruction_id_list": list(row["instruction_id_list"]),
            "instructions": map_official_ifeval_row(row),
        }
        for position, (_, row) in enumerate(selected)
    ]
    validate_ifeval_items(items, enforce_size=False)
    selection = {
        "eligible_rows": len(eligible),
        "ineligible_rows": len(rows) - len(eligible),
        "stratum": "group of the first instruction id",
        "quotas": quotas,
        "source_keys": [item["source_key"] for item in items],
        "thinking_on_keys": [item["source_key"] for item in items if item["thinking"]],
    }
    return items, selection


def build_mmlu_pro(rows: Sequence[Mapping[str, Any]], seed: int, total: int = MMLU_ITEMS):
    eligible = [
        row
        for row in rows
        if str(row["category"]).strip().casefold() not in MMLU_PRO_MATH_CATEGORIES and 2 <= len(row["options"]) <= 10
    ]
    selected, quotas = stratified_sample(
        eligible, lambda row: str(row["category"]).strip().casefold(), total, seed, "mmlu_pro_non_math", equal=True
    )
    items = [
        {
            "id": f"mmlu-{row['question_id']}",
            "source_key": row["question_id"],
            "category": str(row["category"]).strip().casefold(),
            "question": row["question"],
            "options": list(row["options"]),
            "answer": row["answer"],
        }
        for _, row in selected
    ]
    assert_non_math_mmlu_pro(items)
    selection = {
        "eligible_rows": len(eligible),
        "excluded_math_rows": sum(str(r["category"]).strip().casefold() in MMLU_PRO_MATH_CATEGORIES for r in rows),
        "stratum": "category, equal allocation",
        "quotas": quotas,
        "source_keys": [item["source_key"] for item in items],
    }
    return items, selection


def normalize_schema(schema: Any) -> Any:
    """BFCL writes Python type names (``dict``, ``float``, ``tuple``); tool schemas use JSON Schema's."""
    if isinstance(schema, dict):
        out = {key: normalize_schema(value) for key, value in schema.items()}
        if isinstance(out.get("type"), str):
            out["type"] = _SCHEMA_TYPES.get(out["type"], out["type"])
        return out
    if isinstance(schema, list):
        return [normalize_schema(value) for value in schema]
    return schema


def expected_call(ground_truth: Mapping[str, Mapping[str, Sequence[Any]]]) -> dict[str, Any]:
    """One BFCL ground-truth entry ``{name: {argument: [accepted values]}}`` as an expected call.

    The first accepted value is the canonical one and the others are alternatives. An empty string among the
    accepted values marks the argument as optional.
    """
    ((name, accepted),) = ground_truth.items()
    arguments, alternatives, optional = {}, {}, []
    for argument, values in accepted.items():
        concrete = [value for value in values if value != ""]
        if len(concrete) != len(values):
            optional.append(argument)
        if not concrete:
            continue  # only "" is accepted: the argument is to be left out
        arguments[argument] = concrete[0]
        if len(concrete) > 1:
            alternatives[argument] = concrete[1:]
    optional = [argument for argument in optional if argument in arguments]
    call: dict[str, Any] = {"name": name, "arguments": arguments}
    if alternatives:
        call["alternatives"] = alternatives
    if optional:
        call["optional"] = optional
    return call


def _bfcl_item(row: Mapping[str, Any], category: str, answers: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    turns = row["question"]
    if len(turns) != 1:
        raise ValueError(f"BFCL row {row['id']} has {len(turns)} turns; single-turn rows only")
    expected = [expected_call(entry) for entry in answers[row["id"]]] if answers is not None else []
    for call in expected:  # the canonical arguments must satisfy their own expectation
        if not tool_call_matches(ToolCall(call["name"], dict(call["arguments"])), call):
            raise ValueError(f"BFCL row {row['id']}: expected call is not self-consistent")
    tools = [{"type": "function", "function": normalize_schema(function)} for function in row["function"]]
    return {
        "id": f"bfcl-{row['id']}",
        "source_key": row["id"],
        "bfcl_category": category,
        "question": [dict(message) for message in turns[0]],
        "tools": tools,
        "expected_calls": expected,
    }


def build_bfcl(
    sources: Mapping[str, Sequence[Mapping[str, Any]]],
    seed: int,
    call_quotas: Mapping[str, int] = BFCL_CALL_QUOTAS,
    irrelevance: int = BFCL_IRRELEVANCE_ITEMS,
):
    items: list[dict[str, Any]] = []
    quotas: dict[str, int] = {}
    for category in sorted(call_quotas):
        answers = {row["id"]: row["ground_truth"] for row in sources[f"{category}_answers"]}
        rows = [row for row in sources[category] if row["id"] in answers and len(row["question"]) == 1]
        selected, _ = stratified_sample(rows, lambda row: "all", call_quotas[category], seed, f"bfcl:{category}")
        items += [_bfcl_item(row, category, answers) for _, row in selected]
        quotas[category] = len(selected)
    rows = [row for row in sources["irrelevance"] if len(row["question"]) == 1]
    selected, _ = stratified_sample(rows, lambda row: "all", irrelevance, seed, "bfcl:irrelevance")
    items += [_bfcl_item(row, "irrelevance", None) for _, row in selected]
    quotas["irrelevance"] = len(selected)
    selection = {
        "stratum": "BFCL file",
        "quotas": quotas,
        "source_keys": [item["source_key"] for item in items],
    }
    return items, selection


def build_dev_math(rows: Sequence[Mapping[str, Any]], total: int = DEV_MATH_ITEMS):
    if len(rows) != total:
        raise ValueError(f"dev_math holds {len(rows)} rows, expected the frozen {total}")
    items = [
        {
            "id": f"dev_math-{row['source_index']}",
            "source_key": row["source_index"],
            "problem": row["prompt"],
            "answer": row["answer"],
        }
        for row in rows
    ]
    return items, {"stratum": "none: the whole frozen split", "source_keys": [item["source_key"] for item in items]}


def build_suites(
    sources: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    dev_math_rows: Sequence[Mapping[str, Any]],
    seed: int = DEFAULT_SEED,
    *,
    sizes: Optional[Mapping[str, Any]] = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """All four suites and their selection records. ``sizes`` overrides the frozen sizes (tests on small splits)."""
    sizes = dict(sizes or {})
    ifeval, ifeval_selection = build_ifeval(
        sources["ifeval"]["rows"], seed, sizes.get("ifeval_per_mode", IFEVAL_PER_MODE)
    )
    mmlu, mmlu_selection = build_mmlu_pro(sources["mmlu_pro"]["rows"], seed, sizes.get("mmlu", MMLU_ITEMS))
    dev_math, dev_selection = build_dev_math(dev_math_rows, sizes.get("dev_math", DEV_MATH_ITEMS))
    bfcl, bfcl_selection = build_bfcl(
        sources["bfcl"],
        seed,
        sizes.get("bfcl_call_quotas", BFCL_CALL_QUOTAS),
        sizes.get("bfcl_irrelevance", BFCL_IRRELEVANCE_ITEMS),
    )
    suites = {"ifeval": ifeval, "mmlu_pro_non_math": mmlu, "dev_math": dev_math, "bfcl_tool_use": bfcl}
    selections = {
        "ifeval": ifeval_selection,
        "mmlu_pro_non_math": mmlu_selection,
        "dev_math": dev_selection,
        "bfcl_tool_use": bfcl_selection,
    }
    for name, items in suites.items():
        ids = [item["id"] for item in items]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name}: item ids are not unique")
    return suites, selections


def check_frozen_sizes(suites: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    for name, items in suites.items():
        low, high = RETENTION_SUITE_SIZES[name]
        if not low <= len(items) <= high:
            raise ValueError(f"{name}: {len(items)} items, outside the harness range {low}-{high}")
    validate_ifeval_items(suites["ifeval"])


def build_manifest(
    suites: Mapping[str, Sequence[Mapping[str, Any]]],
    selections: Mapping[str, Any],
    provenance: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    entries = {}
    for name, items in suites.items():
        payload = canonical_jsonl(items)
        entry = {
            "file": SUITE_FILES[name],
            "num_items": len(items),
            "jsonl_sha256": sha256_bytes(payload),
            "jsonl_bytes": len(payload),
            "selection": selections[name],
        }
        if name == "ifeval":
            entry["num_thinking_on"] = sum(item["thinking"] for item in items)
            entry["num_thinking_off"] = sum(not item["thinking"] for item in items)
        if name == "bfcl_tool_use":
            entry["num_call_items"] = sum(bool(item["expected_calls"]) for item in items)
            entry["num_irrelevance_items"] = sum(not item["expected_calls"] for item in items)
        entries[name] = entry
    return {
        "format_version": FORMAT_VERSION,
        "builder": "scripts/edgethink/build_retention_suites.py",
        "record_format": RECORD_FORMAT,
        "disclosure": "row keys and checksums only; no benchmark text is stored in this file",
        "seed": seed,
        "sources": dict(provenance),
        "suites": entries,
    }


def write_suites(suites: Mapping[str, Sequence[Mapping[str, Any]]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in suites.items():
        (out_dir / SUITE_FILES[name]).write_bytes(canonical_jsonl(items))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    parser.add_argument("--download", action="store_true", help="fetch the pinned public files first (no token)")
    parser.add_argument("--dev-math-jsonl", type=Path, default=DEFAULT_DEV_MATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true", help="select and hash, write nothing")
    parser.add_argument("--verify", action="store_true", help="rebuild and compare with the manifest; write nothing")
    args = parser.parse_args(argv)

    if args.download:
        download_sources(args.sources_dir)
    sources, provenance = load_sources(args.sources_dir)
    frozen = json.loads(SPLITS_MANIFEST.read_text(encoding="utf-8"))["splits"]["dev_math"]
    dev_math_rows = load_dev_math(args.dev_math_jsonl, frozen["jsonl_sha256"])
    provenance["dev_math"] = {
        "source": "manifests/dataset_splits_sha256.json",
        "jsonl_sha256": frozen["jsonl_sha256"],
        "num_rows": len(dev_math_rows),
    }
    suites, selections = build_suites(sources, dev_math_rows, args.seed)
    check_frozen_sizes(suites)
    manifest = build_manifest(suites, selections, provenance, args.seed)
    for name, entry in manifest["suites"].items():
        print(f"{name}: {entry['num_items']} items, sha256 {entry['jsonl_sha256']}, {entry['jsonl_bytes']} bytes")

    if args.verify:
        frozen_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        same = frozen_manifest == json.loads(json.dumps(manifest))
        print("manifest matches" if same else "MANIFEST DIFFERS from the frozen one")
        return 0 if same else 1
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    write_suites(suites, args.out_dir)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(suites)} suites to {args.out_dir} and the manifest to {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
