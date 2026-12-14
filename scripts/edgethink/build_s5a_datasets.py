"""Deterministic builder for S5a Unseen Official IFEval (up to 350, floor 250) + BFCL v3 (up to 300, floor 200).

Uses pinned `google/IFEval@966cd895` and `gorilla-llm/Berkeley-Function-Calling-Leaderboard@61fc0608`,
excludes Frozen 710 and all accessible project training/development corpora, and separates blind inference
and owner-gold directories strictly outside git without printing gold answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_retention_suites as brs  # noqa: E402
import edgethink_eval_suite as eval_suite  # noqa: E402
from evaluation import (  # noqa: E402
    map_official_ifeval_row,
    official_ifeval_row_supported,
    validate_ifeval_items,
)

PREREGISTERED_SEED = 20261211550
IFEVAL_TARGET = 350
IFEVAL_FLOOR = 250
BFCL_TARGET = 300
BFCL_FLOOR = 200
BFCL_TARGET_QUOTAS = {"simple": 120, "multiple": 100, "irrelevance": 80}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _grams13(norm: str) -> set[str]:
    toks = norm.split()
    return {" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)} if len(toks) >= 13 else set()


def _assert_outside_repo(path: Path) -> Path:
    res = path.resolve()
    rr = REPO_ROOT.resolve()
    if res == rr or rr in res.parents:
        raise ValueError(f"REFUSED: output directory must stay outside git repo: {res}")
    return res


def _load_project_exclusions() -> tuple[set[Any], set[Any], set[str], set[str], int]:
    frozen_if_keys: set[Any] = set()
    frozen_bfcl_keys: set[Any] = set()
    texts: list[str] = []

    p_if = REPO_ROOT / "artifacts" / "retention_suites" / "ifeval.jsonl"
    if p_if.is_file():
        for ln in p_if.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                frozen_if_keys.add(r["source_key"])
                texts.append(str(r.get("prompt") or ""))

    p_bf = REPO_ROOT / "artifacts" / "retention_suites" / "bfcl_tool_use.jsonl"
    if p_bf.is_file():
        for ln in p_bf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                frozen_bfcl_keys.add(r["source_key"])
                q = r.get("question") or []
                if isinstance(q, list):
                    texts.append(" ".join(str(m.get("content") or "") for m in q if isinstance(m, dict)))

    non_sealed = eval_suite.load_local_non_sealed_corpora()
    if isinstance(non_sealed, dict):
        for lst in non_sealed.values():
            for txt in lst:
                if isinstance(txt, str) and txt.strip():
                    texts.append(txt)
    for extra_train in (
        REPO_ROOT / "artifacts" / "historical_audit" / "h3_sft_train_source_texts.jsonl",
        REPO_ROOT / "artifacts" / "edgethink_eval" / "cal72_dev.jsonl",
    ):
        if extra_train.is_file():
            for ln in extra_train.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    row = json.loads(ln)
                    if isinstance(row.get("texts"), list):
                        for t_item in row["texts"]:
                            if isinstance(t_item, str) and t_item.strip():
                                texts.append(t_item)
                    for k in ("text", "prompt", "problem", "question"):
                        if isinstance(row.get(k), str) and row[k].strip():
                            texts.append(row[k])

    norm_set: set[str] = set()
    gram_set: set[str] = set()
    for t in texts:
        nt = _norm(t)
        if nt:
            norm_set.add(nt)
            gram_set |= _grams13(nt)
    return frozen_if_keys, frozen_bfcl_keys, norm_set, gram_set, len(texts)


def build_s5a(
    *,
    sources_dir: Path = brs.DEFAULT_SOURCES_DIR,
    blind_dir: Path,
    owner_dir: Path,
    seed: int = PREREGISTERED_SEED,
) -> dict[str, Any]:
    b_dir = _assert_outside_repo(blind_dir)
    o_dir = _assert_outside_repo(owner_dir)
    if b_dir == o_dir or b_dir in o_dir.parents or o_dir in b_dir.parents:
        raise ValueError("blind_dir and owner_dir must be strictly distinct")

    loaded, prov = brs.load_sources(sources_dir)
    frozen_if, frozen_bfcl, norm_set, gram_set, n_scanned = _load_project_exclusions()

    # 1. Official google/IFEval unseen eligible rows
    if_drops = Counter()
    if_elig: list[dict[str, Any]] = []
    for row in loaded["ifeval"]["rows"]:
        if not official_ifeval_row_supported(row):
            if_drops["unsupported_checker"] += 1
            continue
        if row["key"] in frozen_if:
            if_drops["frozen710_key"] += 1
            continue
        nt = _norm(str(row["prompt"]))
        if nt in norm_set:
            if_drops["train_dev_normalized_overlap"] += 1
            continue
        if _grams13(nt) & gram_set:
            if_drops["train_dev_13gram_overlap"] += 1
            continue
        if_elig.append(row)

    if len(if_elig) < IFEVAL_FLOOR:
        raise RuntimeError(f"IFEval unseen eligible count {len(if_elig)} fell below preauthorized floor {IFEVAL_FLOOR}")
    if_take = min(IFEVAL_TARGET, len(if_elig))
    if_sel, if_quotas = brs.stratified_sample(
        if_elig, lambda r: r["instruction_id_list"][0].split(":")[0], if_take, seed, "s5a_ifeval"
    )
    if_order = list(range(len(if_sel)))
    random.Random(f"{seed}:s5a_ifeval:thinking").shuffle(if_order)
    if_think_on = set(if_order[: len(if_sel) // 2])

    ifeval_owner: list[dict[str, Any]] = []
    ifeval_blind: list[dict[str, Any]] = []
    for pos, (_, row) in enumerate(if_sel):
        iid = f"s5a-ifeval-{row['key']}"
        think = pos in if_think_on
        mapped = map_official_ifeval_row(row)
        ifeval_owner.append(
            {
                "id": iid,
                "domain": "ifeval",
                "source_key": row["key"],
                "prompt": row["prompt"],
                "thinking": think,
                "instruction_id_list": list(row["instruction_id_list"]),
                "instructions": mapped,
            }
        )
        # Note: IFEval constraints are explicitly stated in the user prompt itself (prompt-visible, zero hidden gold).
        ifeval_blind.append(
            {
                "id": iid,
                "split": "s5a_ifeval_unseen",
                "domain": "ifeval",
                "thinking": think,
                "prompt": row["prompt"],
                "messages": [{"role": "user", "content": row["prompt"]}],
                "tools": None,
                "public_if_constraints": mapped,
            }
        )
    validate_ifeval_items(ifeval_owner, enforce_size=False)

    # 2. Official BFCL v3 single-turn unseen eligible rows (simple, multiple, irrelevance)
    bfcl_drops = Counter()
    bfcl_pools: dict[str, list[dict[str, Any]]] = {}
    bfcl_answers_map: dict[str, dict[str, Any]] = {}
    for cat in ("simple", "multiple", "irrelevance"):
        ans = (
            {r["id"]: r["ground_truth"] for r in loaded["bfcl"][f"{cat}_answers"]}
            if cat != "irrelevance"
            else None
        )
        if ans is not None:
            bfcl_answers_map[cat] = ans
        pool = []
        for row in loaded["bfcl"][cat]:
            if len(row["question"]) != 1:
                bfcl_drops[f"{cat}_multiturn_excluded"] += 1
                continue
            if ans is not None and row["id"] not in ans:
                bfcl_drops[f"{cat}_missing_answer"] += 1
                continue
            if row["id"] in frozen_bfcl:
                bfcl_drops[f"{cat}_frozen710_key"] += 1
                continue
            qtxt = " ".join(str(m.get("content") or "") for m in row["question"][0] if isinstance(m, dict))
            nt = _norm(qtxt)
            if nt in norm_set:
                bfcl_drops[f"{cat}_train_dev_normalized_overlap"] += 1
                continue
            if _grams13(nt) & gram_set:
                bfcl_drops[f"{cat}_train_dev_13gram_overlap"] += 1
                continue
            pool.append(row)
        bfcl_pools[cat] = pool

    bfcl_avail_total = sum(len(v) for v in bfcl_pools.values())
    if bfcl_avail_total < BFCL_FLOOR:
        raise RuntimeError(f"BFCL unseen eligible count {bfcl_avail_total} fell below preauthorized floor {BFCL_FLOOR}")

    bfcl_owner: list[dict[str, Any]] = []
    bfcl_blind: list[dict[str, Any]] = []
    bfcl_selected_quotas: dict[str, int] = {}
    for cat in ("simple", "multiple", "irrelevance"):
        take = min(BFCL_TARGET_QUOTAS[cat], len(bfcl_pools[cat]))
        sel, _ = brs.stratified_sample(bfcl_pools[cat], lambda r: "all", take, seed, f"s5a_bfcl:{cat}")
        bfcl_selected_quotas[cat] = len(sel)
        ans = bfcl_answers_map.get(cat)
        for _, row in sel:
            full = brs._bfcl_item(row, cat, ans)
            iid = f"s5a-bfcl-{row['id']}"
            bfcl_owner.append(
                {
                    "id": iid,
                    "domain": "bfcl",
                    "source_key": full["source_key"],
                    "bfcl_category": cat,
                    "thinking": True,
                    "question": full["question"],
                    "tools": full["tools"],
                    "expected_calls": full["expected_calls"],
                }
            )
            bfcl_blind.append(
                {
                    "id": iid,
                    "split": "s5a_bfcl_v3_single_turn_unseen",
                    "domain": "bfcl",
                    "bfcl_category": cat,
                    "thinking": True,
                    "prompt": str(full["question"][-1]["content"]),
                    "messages": full["question"],
                    "tools": full["tools"],
                    "public_if_constraints": None,
                }
            )

    all_blind = ifeval_blind + bfcl_blind
    all_owner = ifeval_owner + bfcl_owner
    # Strict blindness verification on all blind items
    forbidden = {"expected_calls", "ground_truth", "answer", "gold", "instructions"}
    for rec in all_blind:
        leaked = set(rec.keys()) & forbidden
        assert not leaked, f"S5a blindness leak on {rec['id']}: {leaked}"

    b_dir.mkdir(parents=True, exist_ok=True)
    o_dir.mkdir(parents=True, exist_ok=True)
    blind_file = b_dir / "s5a_inference_blind.jsonl"
    owner_file = o_dir / "s5a_owner_gold.jsonl"
    b_bytes = ("\n".join(json.dumps(x, ensure_ascii=False) for x in all_blind) + "\n").encode("utf-8")
    o_bytes = ("\n".join(json.dumps(x, ensure_ascii=False) for x in all_owner) + "\n").encode("utf-8")
    blind_file.write_bytes(b_bytes)
    owner_file.write_bytes(o_bytes)
    b_sha = hashlib.sha256(b_bytes).hexdigest()
    o_sha = hashlib.sha256(o_bytes).hexdigest()

    manifest = {
        "schema": "edgethink.s5a_if_bfcl_manifest.v1",
        "preregistered_seed": seed,
        "sources": {"ifeval": prov["ifeval"], "bfcl": prov["bfcl"]},
        "scanned_project_train_and_dev_texts": n_scanned,
        "ifeval": {
            "target": IFEVAL_TARGET,
            "floor": IFEVAL_FLOOR,
            "unseen_eligible": len(if_elig),
            "selected": len(ifeval_blind),
            "thinking_on": sum(1 for x in ifeval_blind if x["thinking"]),
            "thinking_off": sum(1 for x in ifeval_blind if not x["thinking"]),
            "quotas": if_quotas,
            "exclusions": dict(sorted(if_drops.items())),
        },
        "bfcl": {
            "target": BFCL_TARGET,
            "floor": BFCL_FLOOR,
            "scope_disclosure": (
                "Single-turn official BFCL v3 categories ONLY (simple, multiple, irrelevance); "
                "multi-turn agentic BFCL categories are excluded and NOT generalized to from this subset."
            ),
            "unseen_eligible_by_category": {k: len(v) for k, v in bfcl_pools.items()},
            "selected_by_category": bfcl_selected_quotas,
            "selected_total": len(bfcl_blind),
            "exclusions": dict(sorted(bfcl_drops.items())),
        },
        "total_items": len(all_blind),
        "inference_blind_file": blind_file.name,
        "inference_blind_sha256": b_sha,
        "owner_gold_sha256_only_no_answers": o_sha,
        "isolation_disclosure": (
            "Procedural outside-git separation on local host; remote HF inference containers strictly receive "
            "ONLY s5a_inference_blind.jsonl verified via sha256sum -c."
        ),
    }
    (b_dir / "s5a_blind_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (o_dir / "s5a_owner_manifest.json").write_text(
        json.dumps({"owner_gold_file": owner_file.name, "owner_gold_sha256": o_sha, "n_items": len(all_owner)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind-dir", type=Path, default=REPO_ROOT.parent / "edgethink_s5a_blind")
    ap.add_argument("--owner-dir", type=Path, default=REPO_ROOT.parent / "edgethink_s5a_owner")
    ap.add_argument("--seed", type=int, default=PREREGISTERED_SEED)
    args = ap.parse_args()
    m = build_s5a(blind_dir=args.blind_dir, owner_dir=args.owner_dir, seed=args.seed)
    print(json.dumps(m, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
