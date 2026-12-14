"""Owner-side aggregate verifier reliability diagnostics (ZERO gold answers or prompts printed!).

Reads owner Final-300 gold locally alongside blind B3 records to diagnose:
- Exact family, tool, and residual/tolerance structure of all false final confirmations & false falsifications.
- Escalation-conditional recovery rates by routing trigger (valid-format incorrect vs. format/truncation vs. long)
  to directly test the mechanistic hypothesis for asymmetric Core gains.
- Writes aggregate-only JSON strictly outside git; NEVER prints gold answers, prompts, or raw texts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edgethink_eval_suite as eval_suite  # noqa: E402
import reproduce_eval as repro  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_owner_diagnostics(campaign_dir: Path, final_gold_path: Path, out_json: Path) -> dict[str, Any]:
    repro.validate_out_dir(final_gold_path)
    repro.validate_out_dir(out_json)
    gold_items = _load_jsonl(final_gold_path)
    gold_by_id = {str(g["id"]): g for g in gold_items}

    verifier_diag: dict[str, Any] = {}
    trigger_recovery: dict[str, Any] = {}

    for arm in ("h3_qat_4", "google_w4_qat", "stock_bf16"):
        b3_dir = campaign_dir / "b3" / arm
        if not b3_dir.is_dir():
            continue

        # 1. Verifier false-confirmation & false-falsification breakdown by (family, tool)
        for mode in ("fast_verified", "balanced_verified", "deep_verified"):
            p = b3_dir / f"records_{mode}.jsonl"
            if not p.is_file():
                continue
            rows = _load_jsonl(p)
            fc_by_fam_tool = Counter()
            fc_unique_items = set()
            fc_blocked_escalation = 0
            ff_by_fam_tool = Counter()
            ff_unique_items = set()
            for r in rows:
                g = gold_by_id[str(r["id"])]
                fam = str(r["family"])
                cands = r.get("candidates") or []
                for idx, c in enumerate(cands):
                    st = c.get("verifier_status")
                    sc = c.get("verifier_scope")
                    tool = str((c.get("verifier_details") or {}).get("tool") or "unknown")
                    if st == "confirmed" and sc == "final_answer_sufficient":
                        ok = bool(eval_suite.grade_suite_item(g, str(c.get("text") or ""))["strict_correct"])
                        if not ok:
                            fc_by_fam_tool[(fam, tool)] += 1
                            fc_unique_items.add(str(r["id"]))
                            if idx == 0 and len(cands) == 1:
                                fc_blocked_escalation += 1
                    elif st == "falsified":
                        ok = bool(eval_suite.grade_suite_item(g, str(c.get("text") or ""))["strict_correct"])
                        if ok:
                            ff_by_fam_tool[(fam, tool)] += 1
                            ff_unique_items.add(str(r["id"]))
            verifier_diag[f"{arm}::{mode}"] = {
                "false_final_confirmations_total_candidates": sum(fc_by_fam_tool.values()),
                "false_final_confirmations_unique_items": len(fc_unique_items),
                "false_final_confirmations_stopping_at_k1": fc_blocked_escalation,
                "false_final_confirmations_by_family_tool": {f"{f}::{t}": n for (f, t), n in fc_by_fam_tool.most_common()},
                "false_falsifications_total_candidates": sum(ff_by_fam_tool.values()),
                "false_falsifications_unique_items": len(ff_unique_items),
                "false_falsifications_by_family_tool": {f"{f}::{t}": n for (f, t), n in ff_by_fam_tool.most_common()},
            }

        # 2. Mechanistic trigger-conditional accuracy & recovery rates (Balanced Core vs Balanced Verified)
        bc_rows = _load_jsonl(b3_dir / "records_balanced_core.jsonl")
        bv_by_id = {str(r["id"]): r for r in _load_jsonl(b3_dir / "records_balanced_verified.jsonl")}
        buckets: dict[str, dict[str, int]] = defaultdict(
            lambda: {"n": 0, "c0_correct": 0, "c0_wrong": 0, "bc_correct": 0, "bv_correct": 0, "bc_rescued": 0, "bv_rescued": 0}
        )
        for r in bc_rows:
            iid = str(r["id"])
            g = gold_by_id[iid]
            dom = str(r["domain"])
            c0 = r["candidates"][0]
            if dom in ("math", "stem"):
                if c0["truncated"]:
                    bname = f"{dom}:truncated"
                elif not c0["valid_format"]:
                    bname = f"{dom}:invalid_fmt_not_trunc"
                elif int(c0["completion_tokens"]) >= 3532:
                    bname = f"{dom}:long_ge_3532_valid"
                else:
                    bname = f"{dom}:clean_short_valid_no_core_esc"
            else:
                bname = f"{dom}:retry={bool(r.get('structural_retry_triggered'))}"

            c0_ok = bool(eval_suite.grade_suite_item(g, str(c0["text"]))["strict_correct"])
            bc_ok = bool(eval_suite.grade_suite_item(g, str(r["chosen_text"]))["strict_correct"])
            bv_ok = bool(eval_suite.grade_suite_item(g, str(bv_by_id[iid]["chosen_text"]))["strict_correct"])
            b = buckets[bname]
            b["n"] += 1
            b["c0_correct"] += int(c0_ok)
            b["c0_wrong"] += int(not c0_ok)
            b["bc_correct"] += int(bc_ok)
            b["bv_correct"] += int(bv_ok)
            b["bc_rescued"] += int(bc_ok and not c0_ok)
            b["bv_rescued"] += int(bv_ok and not c0_ok)

        trigger_recovery[arm] = {k: dict(v) for k, v in sorted(buckets.items())}

    out = {
        "schema": "edgethink.plan_b_owner_verifier_and_trigger_diagnostics.v1",
        "gold_or_prompts_exposed": False,
        "verifier_error_concentration": verifier_diag,
        "trigger_conditional_recovery": trigger_recovery,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", type=Path, required=True)
    ap.add_argument("--final-gold", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    res = run_owner_diagnostics(args.campaign_dir, args.final_gold, args.out_json)
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
