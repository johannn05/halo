"""Wave G Pilot 2 acceptance: student successes, existing worked solutions and the gold quarantine, before and after
the easy cap, over the registered candidate count.

    python scripts/edgethink/wave_g2_yield.py --score logs/wave_g2/student_score.json \
        --gold-screen logs/wave_g2/gold_screen_grades.json --out logs/wave_g2/pilot2_yield.json

A gold is *confirmed* when it is independently verified at the source (OpenR1 math: Math-Verify-checked R1 traces
agree with it) or, for a single-model STEM label, when the gold screen's independent solve agrees with it; every
other STEM gold is quarantined, and nothing on a quarantined gold is accepted. A question is accepted as a student
success when one attempt verified and passed every trace check on a confirmed gold; a question without one is
accepted through its existing worked solution when that solution's own final answer verifies against the confirmed
gold. Teacher outputs graded the golds only: training on them is not yet permitted, so none is accepted here.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[1]
for _entry in (str(REPO_ROOT), str(SCRIPTS)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import wave_g_score as score  # noqa: E402
import wave_g_verify as verify  # noqa: E402


def gold_confirmed(item: Mapping[str, Any], screen_agree: set[str]) -> bool:
    if item["stratum"] == "math":
        return bool((item.get("eligibility") or {}).get("gold_independently_verified", True))
    return item["id"] in screen_agree


def existing_solution_verifies(item: Mapping[str, Any]) -> bool:
    """The item's worked solution, laid after an empty thought, gives a final answer equal to the gold."""
    solution = (item.get("reference_solution") or {}).get("text")
    if not isinstance(solution, str) or not solution.strip():
        return False
    return bool(verify.verify_answer(item, f"<|channel>thought\n<channel|>{solution}")["correct"])


def accept(items: Mapping[str, Mapping[str, Any]], questions: Mapping[str, Mapping[str, Any]],
           screen_agree: set[str]) -> dict[str, Any]:  # fmt: skip
    rows = {}
    for qid, item in items.items():
        q = questions[qid]
        confirmed = gold_confirmed(item, screen_agree)
        if not confirmed:
            origin = "quarantined_gold"
        elif q["student_success"]:
            origin = "student_easy" if q["round1_correct"] == 2 else "student"
        elif existing_solution_verifies(item):
            origin = "existing_solution_" + ("model" if item["reference_solution"].get("model_generated") else "human")
        else:
            origin = "rejected"
        rows[qid] = {"origin": origin, "stratum": item["stratum"], "domain": item["domain"]}
    return rows


def capped(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The easy cap of Pilot 1 (``wave_g_score.EASY_SHARE_CAP``, salted-hash order) on the accepted rows."""
    easy = [q for q, r in rows.items() if r["origin"] == "student_easy"]
    others = [q for q, r in rows.items() if r["origin"] in ("student", "existing_solution_model", "existing_solution_human")]
    room = int(score.EASY_SHARE_CAP * len(others) / (1 - score.EASY_SHARE_CAP))
    kept = score.salted_order(easy, score.EASY_SALT)[:room]
    return {"easy_kept": sorted(kept), "easy_dropped": sorted(set(easy) - set(kept)), "others": sorted(others),
            "total": len(kept) + len(others)}  # fmt: skip


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default=str(REPO_ROOT / "artifacts" / "wave_g2" / "pilot2_candidates.jsonl"))
    parser.add_argument("--score", required=True)
    parser.add_argument("--gold-screen", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    items = {row["id"]: row for row in score.read_jsonl(Path(args.items))}
    questions = json.loads(Path(args.score).read_text(encoding="utf-8"))["questions"]
    screen_agree = set(json.loads(Path(args.gold_screen).read_text(encoding="utf-8"))["agree"])
    rows = accept(items, questions, screen_agree)
    cap = capped(rows)
    n = len(items)
    origins = Counter(r["origin"] for r in rows.values())
    accepted_before = sum(origins[o] for o in ("student", "student_easy", "existing_solution_model", "existing_solution_human"))
    by = lambda key: {v: dict(Counter(r["origin"] for r in rows.values() if r[key] == v))  # noqa: E731
                      for v in sorted({r[key] for r in rows.values()})}  # fmt: skip
    valid = n - origins["quarantined_gold"]
    body = {
        "note": __doc__.split("\n\n")[-1].strip(),
        "registered_candidates": n, "quarantined_gold": origins["quarantined_gold"], "valid_candidates": valid,
        "origins": dict(origins), "by_stratum": by("stratum"), "by_domain": by("domain"),
        "student_success_yield_confirmed": score.rate(origins["student"] + origins["student_easy"], n),
        "existing_solution_acceptance_of_unsolved": score.rate(
            origins["existing_solution_model"] + origins["existing_solution_human"],
            origins["existing_solution_model"] + origins["existing_solution_human"] + origins["rejected"]),
        "accepted_before_cap": score.rate(accepted_before, n),
        "accepted_after_cap": score.rate(cap["total"], n),
        "accepted_after_cap_conditional_on_valid": score.rate(cap["total"], valid),
        "easy_fraction_before_cap": score.rate(origins["student_easy"], accepted_before),
        "easy_fraction_after_cap": score.rate(len(cap["easy_kept"]), cap["total"]),
        "teacher_targets_accepted": 0,
        "selection": cap, "rows": rows,
    }  # fmt: skip
    Path(args.out).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in body.items() if k not in ("selection", "rows", "note")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
