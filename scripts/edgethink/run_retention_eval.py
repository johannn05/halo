"""Score one checkpoint on the four general-retention suites with one command.

    python scripts/edgethink/run_retention_eval.py --model google/gemma-4-E4B-it --label bf16 --out runs/bf16
    python scripts/edgethink/run_retention_eval.py --model <checkpoint> --w3-grid --label qad \
        --baseline-report runs/bf16/summary.json --out runs/qad
    python scripts/edgethink/run_retention_eval.py --model google/gemma-4-E4B-it --vllm-url http://host:8000 --out ...
    python scripts/edgethink/run_retention_eval.py --cpu-toy --out /tmp/toy        # mock backend, no model

Every category is decoded with the same settings. Thinking is switched per item through the chat template
(instruction-following items are half on, half off), and tool-use items declare their tools. The four categories
are scored separately (``evaluation.score_retention_suite``); with ``--baseline-report`` each is compared with the
BF16 baseline on its own (``evaluation.evaluate_general_retention``), and a category below the floor is flagged
whatever the others do.

``--out`` receives ``completions_<category>.jsonl`` (one completion per item), ``reports.json`` (per-item scores)
and ``summary.json``. The suites come from ``scripts/edgethink/build_retention_suites.py``.

The toy backend is a mock: its scores describe no model. The vLLM and local-model backends need the Halo image and
have not been run here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation import (  # noqa: E402
    RETENTION_BASELINE,
    RETENTION_CATEGORIES,
    active_math_grader_backend,
    evaluate_general_retention,
    require_locked_math_grader,
    score_retention_suite,
)
from evaluation.generation import (  # noqa: E402
    GenerationRequest,
    GenerationSettings,
    StoredBackend,
    build_backend,
    request_row,
)
from evaluation.prompting import retention_prompt  # noqa: E402

SUITE_FILES = {category: f"{category}.jsonl" for category in RETENTION_CATEGORIES}
DEFAULT_SUITES_DIR = REPO_ROOT / "artifacts" / "retention_suites"


def load_suites(suites_dir: Path) -> dict[str, list[dict[str, Any]]]:
    suites = {}
    for category, filename in SUITE_FILES.items():
        path = suites_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; build the suites with build_retention_suites.py")
        with open(path, encoding="utf-8") as handle:
            suites[category] = [json.loads(line) for line in handle if line.strip()]
    return suites


def _toy_meta(category: str, item: Mapping[str, Any]) -> dict[str, Any]:
    if category == "dev_math":
        return {"kind": "math", "answer": item["answer"]}
    if category == "mmlu_pro_non_math":
        return {"kind": "mmlu", "answer": item["answer"], "num_options": len(item["options"])}
    if category == "bfcl_tool_use":
        return {"kind": "bfcl", "expected_calls": item["expected_calls"]}
    return {"kind": "ifeval"}


def build_requests(category: str, items: Sequence[Mapping[str, Any]]) -> list[GenerationRequest]:
    requests = []
    for item in items:
        prompt = retention_prompt(category, item)
        requests.append(
            GenerationRequest(
                id=item["id"],
                messages=prompt["messages"],
                thinking=prompt["thinking"],
                tools=prompt["tools"],
                meta=_toy_meta(category, item),
            )
        )
    return requests


def scoring_items(category: str, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Items as the scorers read them: the thinking mode each prompt was rendered with is stated explicitly."""
    return [{**item, "thinking": retention_prompt(category, item)["thinking"]} for item in items]


def strip_items(reports: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {category: {k: v for k, v in report.items() if k != "items"} for category, report in reports.items()}


def run_retention_eval(
    backend: Any,
    suites: Mapping[str, Sequence[Mapping[str, Any]]],
    settings: GenerationSettings,
    out_dir: Path,
    *,
    label: str,
    baseline_reports: Optional[Mapping[str, Any]] = None,
    enforce_size: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    completions: dict[str, list[dict[str, Any]]] = {}
    for category in RETENTION_CATEGORIES:
        requests = build_requests(category, suites[category])
        source = backend.with_prefix(f"{category}::") if hasattr(backend, "with_prefix") else backend
        generated = source.generate(requests, settings)
        if [c["id"] for c in generated] != [r.id for r in requests]:
            raise RuntimeError(f"{category}: the backend returned completions out of order or incomplete")
        completions[category] = generated
        with open(out_dir / f"completions_{category}.jsonl", "w", encoding="utf-8", newline="\n") as handle:
            for request, completion in zip(requests, generated):
                handle.write(json.dumps({**completion, "thinking": request.thinking}, ensure_ascii=False) + "\n")

    items = {category: scoring_items(category, suites[category]) for category in RETENTION_CATEGORIES}
    reports = score_retention_suite(items, completions, enforce_size=enforce_size)
    (out_dir / "reports.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "label": label,
        "backend": getattr(backend, "name", type(backend).__name__),
        "is_mock_backend": getattr(backend, "name", "") == "cpu-toy",
        "settings": asdict(settings),
        "math_grader_backend": active_math_grader_backend(),
        "num_items": {category: len(suites[category]) for category in RETENTION_CATEGORIES},
        "truncation_rate": {
            category: sum(c["truncated"] for c in completions[category]) / len(completions[category])
            for category in RETENTION_CATEGORIES
        },
        "reports": strip_items(reports),
        "retention": None,
        "seconds": round(time.monotonic() - started, 2),
    }
    if baseline_reports is not None:
        if label == RETENTION_BASELINE:
            raise ValueError(f"a run labelled {RETENTION_BASELINE!r} is the baseline; give it no --baseline-report")
        summary["retention"] = evaluate_general_retention({RETENTION_BASELINE: baseline_reports, label: reports})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def dump_requests(
    suites: Mapping[str, Sequence[Mapping[str, Any]]], settings: GenerationSettings, tokenizer: Any, path: Path
) -> dict[str, int]:
    """Write every prompt of the four suites as one generation file, ids prefixed with ``<category>::``."""
    counts = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for category in RETENTION_CATEGORIES:
            requests = build_requests(category, suites[category])
            for index, request in enumerate(requests):
                row = request_row(tokenizer, request, settings, index, id_prefix=f"{category}::")
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[category] = len(requests)
    return counts


def print_summary(summary: Mapping[str, Any]) -> None:
    mock = " (MOCK BACKEND: these numbers describe no model)" if summary["is_mock_backend"] else ""
    print(f"retention eval '{summary['label']}' on {summary['backend']}{mock}")
    for category, report in summary["reports"].items():
        key = "ifeval_overall" if category == "ifeval" else "accuracy"
        extra = ""
        if category == "ifeval":
            extra = f" (thinking on {report['ifeval_thinking_on']:.3f}, off {report['ifeval_thinking_off']:.3f})"
        if category == "dev_math":
            extra = (
                f" (valid format {report['valid_format_rate']:.3f}, "
                f"tokens/correct {report['tokens_per_correct']:.1f})"
            )
        if category == "bfcl_tool_use":
            extra = f" (structural format {report['structural_format_rate']:.3f})"
        print(f"  {category}: {report[key]:.3f} over {report['n']} items{extra}")
    retention = summary["retention"]
    if retention is not None:
        arm = retention["arms"][summary["label"]]
        for category, entry in arm["categories"].items():
            flag = "  <-- BELOW THE FLOOR" if entry["flagged"] else ""
            print(f"  retention {category}: {entry['relative_retention']:.3f}{flag}")
        print(f"  passes every category: {arm['passes']} (floor {retention['min_relative_retention']})")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="Hub id or local checkpoint")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--vllm-url", default=None, help="score through a vLLM server serving --model")
    parser.add_argument("--w3-grid", action="store_true", help="fake-quantize the decoder linears to W3 first")
    parser.add_argument("--cpu-toy", action="store_true", help="mock backend, no model")
    parser.add_argument("--dump-requests", type=Path, default=None, help="write the prompts as a generation file")
    parser.add_argument("--completions-from", type=Path, default=None, help="score completions generated elsewhere")
    parser.add_argument("--toy-skill", type=float, default=0.75)
    parser.add_argument("--suites-dir", type=Path, default=DEFAULT_SUITES_DIR)
    parser.add_argument("--baseline-report", type=Path, default=None, help="summary.json of the BF16 run")
    parser.add_argument("--label", default=None, help="name of this checkpoint (default: bf16 without a baseline)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=GenerationSettings.max_new_tokens)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-small-suites", action="store_true", help="skip the suite-size check (tests)")
    parser.add_argument("--fail-on-flag", action="store_true", help="exit 2 when a category is below the floor")
    args = parser.parse_args(argv)

    label = args.label or (RETENTION_BASELINE if args.baseline_report is None else "arm")
    baseline = None
    if args.baseline_report is not None:
        baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))["reports"]
    settings = GenerationSettings(max_new_tokens=args.max_new_tokens, seed=args.seed)
    if args.dump_requests is not None:
        from evaluation.gemma4_tokenizer import load_gemma4_tokenizer  # noqa: PLC0415

        counts = dump_requests(load_suites(args.suites_dir), settings, load_gemma4_tokenizer(), args.dump_requests)
        print(f"wrote {sum(counts.values())} requests {counts} to {args.dump_requests}")
        return 0
    if args.out is None:
        parser.error("--out is required unless --dump-requests is given")
    if not args.cpu_toy:
        require_locked_math_grader()
    if args.completions_from is not None:
        backend = StoredBackend(args.completions_from)
    else:
        backend = build_backend(
            cpu_toy=args.cpu_toy,
            model=args.model,
            vllm_url=args.vllm_url,
            revision=args.revision,
            w3_grid=args.w3_grid,
            toy_skill=args.toy_skill,
            toy_seed=args.seed,
        )
    summary = run_retention_eval(
        backend,
        load_suites(args.suites_dir),
        settings,
        args.out,
        label=label,
        baseline_reports=baseline,
        enforce_size=not args.allow_small_suites,
    )
    print_summary(summary)
    print(f"wrote {args.out}")
    flagged = summary["retention"] is not None and not summary["retention"]["arms"][label]["passes"]
    return 2 if args.fail_on_flag and flagged else 0


if __name__ == "__main__":
    sys.exit(main())
