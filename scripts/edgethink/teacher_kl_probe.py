"""Mean KL from the BF16 teacher to snapped checkpoints on the same token rows, exact over the whole vocabulary.

    python3 scripts/edgethink/teacher_kl_probe.py --teacher <stock> --rows probe_rows.jsonl --out /tmp/probe \
        --student stock_w3_mse_g32=/tmp/snapped/stock_w3_mse_g32 stock_w3_act_g32=/tmp/snapped/stock_w3_act_g32

Each row of ``--rows`` holds ``input_ids`` and the spans of it that are scored, as ``three_way_scorer.py`` reads
them. The teacher reads the rows once; every student is then loaded alone and scored against it with that
scorer's arithmetic (each model's own LM head, the soft cap, a float32 ``log_softmax`` over the vocabulary; no
top-k cut). Writes ``probe_kl.json``: per student the mean ``KL(pT || pQ)`` in nats over all scored tokens, over
rows and per category. A diagnostic: nothing here trains or decides a gate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import Tensor

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import three_way_scorer as scorer  # noqa: E402

QUANTILES = (0.50, 0.90, 0.99)
SELF_KL_TOLERANCE = 1e-6  # nats; the teacher scored against itself is the check that the two passes line up


def parse_students(pairs: Sequence[str]) -> dict[str, str]:
    """``["name=/dir", ...]`` as an ordered mapping. Raises ``ValueError`` on anything else and on a name twice."""
    students: dict[str, str] = {}
    for pair in pairs:
        name, separator, path = pair.partition("=")
        if not name or not separator or not path:
            raise ValueError(f"--student takes <name>=<directory>, got {pair!r}")
        if name in students:
            raise ValueError(f"the student {name} is given twice")
        students[name] = path
    return students


def summarize_student(fields: Mapping[str, Tensor], groups: Sequence[str]) -> dict[str, Any]:
    """What one student's scored positions say: ``KL(pT || pQ)`` pooled, per row and per group of rows.

    ``fields`` are those of ``three_way_scorer.score_traces`` with the teacher standing in for the master;
    ``groups[row]`` names the group of a row. Raises ``ValueError`` when the teacher is not at zero divergence
    from itself.
    """
    drift = float(fields["kl_teacher_master"].max())
    if drift > SELF_KL_TOLERANCE:
        raise ValueError(f"the teacher is {drift} nats from itself: the two passes do not line up")
    divergence, rows = fields["kl_teacher_student"].to(torch.float64), fields["row"].to(torch.int64)
    counts = torch.bincount(rows, minlength=len(groups)).to(torch.float64)
    row_means = torch.zeros(len(groups), dtype=torch.float64).index_add_(0, rows, divergence) / counts
    agreement = (fields["argmax_student"] == fields["argmax_teacher"]).to(torch.float64)

    def block(mask: Tensor) -> dict[str, Any]:
        chosen = divergence[mask]
        members = torch.tensor([bool(mask[rows == row].any()) for row in range(len(groups))])
        return {
            "rows": int(members.sum()),
            "tokens": int(mask.sum()),
            "mean_kl": float(chosen.mean()),
            "mean_of_row_means": float(row_means[members].mean()),
            "kl_quantiles": {f"p{round(100 * q)}": float(torch.quantile(chosen, q)) for q in QUANTILES},
            "same_top_token_as_the_teacher": float(agreement[mask].mean()),
            "mean_js": float(fields["js_teacher_student"][mask].to(torch.float64).mean()),
            "student_nll_of_the_row_token": float(-fields["logp_student_token"][mask].to(torch.float64).mean()),
        }

    names = sorted(set(groups))
    of_group = torch.tensor([names.index(groups[int(row)]) for row in rows.tolist()])
    return {
        "all": block(torch.ones_like(rows, dtype=torch.bool)),
        "by_group": {name: block(of_group == index) for index, name in enumerate(names)},
        "row_means": [float(value) for value in row_means],
        "teacher_against_itself_max_kl": drift,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher", required=True, help="directory of the BF16 teacher")
    parser.add_argument("--student", nargs="+", required=True, metavar="NAME=DIR", help="snapped checkpoints")
    parser.add_argument("--rows", type=Path, required=True, help="JSONL of id, input_ids and spans")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=scorer.CHUNK_POSITIONS)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    args = parser.parse_args(argv)
    students = parse_students(args.student)
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = scorer.read_rows(args.rows)
    positions = [scorer.validate_row(row) for row in rows]
    tokens = [torch.tensor(row["input_ids"], dtype=torch.int64)[spans] for row, spans in zip(rows, positions)]
    groups = [str(row.get("group", "all")) for row in rows]
    teacher = scorer.trace_model("teacher", args.teacher, rows, positions, device)
    stand_in = scorer.ModelTrace("master", teacher.hidden, teacher.head, teacher.softcap)
    report: dict[str, Any] = {
        "what": "KL(pT || pQ) in nats at every scored token, pT the BF16 teacher, exact over the vocabulary",
        "rows": len(rows),
        "row_ids": [row["id"] for row in rows],
        "scored_tokens": int(sum(len(spans) for spans in positions)),
        "teacher": teacher.notes,
        "students": {},
    }
    print(json.dumps({"teacher": teacher.notes}, indent=2, default=str), flush=True)
    for name, path in students.items():
        student = scorer.trace_model("student", path, rows, positions, device)
        fields = scorer.score_traces([teacher, stand_in, student], tokens, chunk=args.chunk)
        report["students"][name] = {"path": path, **summarize_student(fields, groups), "notes": student.notes}
        print(json.dumps({name: report["students"][name]["all"]}, indent=2), flush=True)
        del student
        if device != "cpu":
            torch.cuda.empty_cache()
    report["seconds"] = round(time.monotonic() - started, 1)
    report["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated()) if device != "cpu" else None
    (args.out / "probe_kl.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"scored {report['scored_tokens']:,} tokens of {len(rows)} rows for {len(students)} students", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
