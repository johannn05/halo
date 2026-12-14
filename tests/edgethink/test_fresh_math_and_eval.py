"""CPU tests for the programmatic math generator and the three-seed competition evaluation.

The generator's answers are re-derived here a third way, from each problem's recorded parameters, with code that
shares nothing with the module's solvers or verifiers. The evaluation runs end to end on the mock backend.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import pytest

import evaluation.fresh_math_generator as fresh
from evaluation import FRESH_MATH_FAMILIES, FreshMathVerificationError, answers_match, generate_fresh_problems
from evaluation.fresh_math_generator import dedup_against_reference, generate_problem, linear_form
from evaluation.stats import BUDGET_FRONTIER_DISCLOSURE

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "eval_competition_under_test", REPO_ROOT / "scripts" / "edgethink" / "eval_competition.py"
)
competition = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = competition
_spec.loader.exec_module(competition)

PROBLEMS = generate_fresh_problems(720, seed=20261203)   # 120 per family


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


def test_six_families_with_verified_answers():
    assert FRESH_MATH_FAMILIES == (
        "crt_congruence",
        "constrained_combinatorics",
        "exact_finite_series",
        "bounded_diophantine",
        "analytic_geometry",
        "modular_recurrence",
    )
    by_family = {family: [p for p in PROBLEMS if p["family"] == family] for family in FRESH_MATH_FAMILIES}
    assert {family: len(items) for family, items in by_family.items()} == dict.fromkeys(FRESH_MATH_FAMILIES, 120)
    for problem in PROBLEMS:
        meta = problem["verification_proof_meta"]
        assert set(problem) == {"id", "family", "prompt", "answer", "verification_proof_meta", "seed", "split"}
        assert meta["verified"] is True and meta["solver"] != meta["verifier"]
        assert meta["solver_answer"] == meta["verifier_answer"] == problem["answer"]     # 100% agreement
        assert re.fullmatch(r"-?\d+(/\d+)?", problem["answer"]), problem["answer"]
        assert answers_match(problem["answer"], problem["answer"])
        assert problem["seed"] == 20261203 and problem["split"] == "seen"
        json.dumps(problem)
    fractions = [Fraction(p["answer"]) for p in PROBLEMS if "/" in p["answer"]]
    answers = {p["answer"] for p in PROBLEMS}
    assert fractions and all(f"{f.numerator}/{f.denominator}" in answers for f in fractions[:20])   # reduced
    assert len({p["prompt"] for p in PROBLEMS}) == len(PROBLEMS) == len({p["id"] for p in PROBLEMS})
    # Every variant of every family occurs, and the answers are not degenerate.
    variants = {(p["family"], p["verification_proof_meta"]["parameters"].get("variant")) for p in PROBLEMS}
    assert len(variants) == 11
    for family, items in by_family.items():
        assert len({item["answer"] for item in items}) >= 20, family


def _third_check(problem) -> Fraction | None:
    """An answer computed from the recorded parameters by code written for this test only."""
    family, p = problem["family"], problem["verification_proof_meta"]["parameters"]
    if family == "crt_congruence":
        hits = lambda n: all(n % m == r for r, m in zip(p["residues"], p["moduli"]))  # noqa: E731
        if p["variant"] == "smallest":
            n = 1
            while not hits(n):
                n += 1
            return Fraction(n)
        if p["variant"] == "largest_below":
            n = p["bound"] - 1
            while not hits(n):
                n -= 1
            return Fraction(n)
        return Fraction(len([n for n in range(1, p["bound"] + 1) if hits(n)]))
    if family == "constrained_combinatorics" and p["variant"] == "lattice_paths":
        blocked = {tuple(point) for point in p["forbidden"]}

        @lru_cache(maxsize=None)
        def walks(x: int, y: int) -> int:
            if (x, y) in blocked or x > p["width"] or y > p["height"]:
                return 0
            return 1 if (x, y) == (p["width"], p["height"]) else walks(x + 1, y) + walks(x, y + 1)

        return Fraction(walks(0, 0))
    if family == "constrained_combinatorics":
        a, b, c = p["caps"]
        triples = ((x, y, z) for x in range(a + 1) for y in range(b + 1) for z in range(c + 1))
        return Fraction(sum(1 for triple in triples if sum(triple) == p["total"]))
    if family == "exact_finite_series" and p["variant"] == "telescoping":
        total = Fraction(0)
        for k in range(1, p["n"] + 1):
            total += Fraction(1, (p["a"] * k + p["b"]) * (p["a"] * k + p["a"] + p["b"]))
        return total
    if family == "exact_finite_series":
        return Fraction(sum(k * p["r"] ** k for k in range(1, p["n"] + 1)))
    if family == "bounded_diophantine":
        return Fraction(sum(
            1 for x in range(p["x_max"] + 1) for y in range(p["y_max"] + 1) if p["a"] * x + p["b"] * y == p["c"]
        ))
    if family == "analytic_geometry" and p["variant"] == "disc_half_plane":
        r = p["radius"]
        points = [(x, y) for x in range(-r, r + 1) for y in range(-r, r + 1) if x * x + y * y <= r * r]
        return Fraction(sum(1 for x, y in points if p["a"] * x + p["b"] * y >= p["c"]))
    if family == "analytic_geometry":
        # Split the quadrilateral into four triangles around the origin, which lies inside it.
        v = [tuple(point) for point in p["vertices"]]
        return sum(Fraction(abs(a[0] * b[1] - a[1] * b[0]), 2) for a, b in zip(v, v[1:] + v[:1]))
    if family == "modular_recurrence" and p["n"] <= 300_000:
        previous, current = p["a0"] % p["modulus"], p["a1"] % p["modulus"]
        for _ in range(p["n"] - 1):
            previous, current = current, (p["p"] * current + p["q"] * previous) % p["modulus"]
        return Fraction(current)
    return None


def test_answers_agree_with_a_third_independent_computation():
    checked = {family: 0 for family in FRESH_MATH_FAMILIES}
    for problem in PROBLEMS:
        expected = _third_check(problem)
        if expected is not None:
            assert Fraction(problem["answer"]) == expected, problem["id"]
            checked[problem["family"]] += 1
    # Five families are re-derived for every problem; recurrence indices are mostly too large to iterate.
    assert all(checked[family] == 120 for family in FRESH_MATH_FAMILIES if family != "modular_recurrence")
    small = [generate_problem("modular_recurrence", 1, i) for i in range(40)]
    for problem in small:   # the same solver on indices small enough to iterate
        parameters = problem["verification_proof_meta"]["parameters"]
        p = dict(parameters, n=1000 + parameters["n"] % 5000)
        direct = _third_check({"family": "modular_recurrence", "verification_proof_meta": {"parameters": p}})
        assert Fraction(fresh.linear_recurrence_term(p["a0"], p["a1"], p["p"], p["q"], p["n"], p["modulus"])) == direct


def test_solver_building_blocks():
    assert fresh.solve_crt([2, 3, 2], [3, 5, 7]) == (23, 105)                  # Sunzi's classic
    assert fresh.count_paths_avoiding(2, 2, []) == 6 and fresh.count_paths_avoiding(2, 2, [(1, 1)]) == 2
    assert fresh.count_capped_compositions(5, [5, 5, 5]) == 21 and fresh.count_capped_compositions(5, [1, 1, 1]) == 0
    assert fresh.count_bounded_linear_solutions(2, 4, 7, 10, 10) == 0          # gcd does not divide
    assert fresh.count_bounded_linear_solutions(1, 1, 5, 10, 10) == 6
    rectangle = [(0, 0), (4, 0), (4, 3), (0, 3)]
    assert fresh.shoelace_area(rectangle) == 12 == fresh.area_by_pick(rectangle)
    assert fresh.shoelace_area([(0, 0), (1, 0), (0, 1)]) == Fraction(1, 2)
    assert fresh.count_disc_half_plane_points(1, 0, 1, -5) == 5 and fresh.count_disc_half_plane_points(1, 1, 0, 1) == 1
    assert [fresh.linear_recurrence_term(0, 1, 1, 1, n, 1000) for n in range(10)] == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
    assert fresh.format_answer(Fraction(6, 4)) == "3/2" and fresh.format_answer(Fraction(8, 4)) == "2"
    assert [linear_form(a, b) for a, b in ((3, 0), (0, -1), (1, -2), (-1, 1))] == ["3x", "-y", "x - 2y", "-x + y"]
    with pytest.raises(ValueError):
        linear_form(0, 0)


def test_a_disagreeing_solver_is_refused(monkeypatch):
    monkeypatch.setattr(fresh, "solve_crt", lambda residues, moduli: (1, 2))
    with pytest.raises(FreshMathVerificationError, match="crt_congruence"):
        generate_fresh_problems(6, seed=1, families=["crt_congruence"])
    monkeypatch.undo()
    monkeypatch.setattr(fresh, "shoelace_area", lambda vertices: Fraction(1))
    with pytest.raises(FreshMathVerificationError, match="picks_theorem"):
        generate_fresh_problems(40, seed=1, families=["analytic_geometry"])


def test_generation_is_deterministic_and_splits_by_family():
    assert generate_fresh_problems(720, seed=20261203) == PROBLEMS
    other = generate_fresh_problems(60, seed=20261204)
    assert not {p["prompt"] for p in other} & {p["prompt"] for p in PROBLEMS[:60]}
    assert generate_fresh_problems(12, seed=20261203) == PROBLEMS[:12]         # a longer run extends a shorter one
    assert generate_problem("crt_congruence", 20261203, 0)["prompt"] == PROBLEMS[0]["prompt"]

    held = ("crt_congruence", "modular_recurrence")
    split = generate_fresh_problems(60, seed=3, held_out_families=held)
    assert {p["family"] for p in split if p["split"] == "held_out"} == set(held)
    assert sum(p["split"] == "held_out" for p in split) == 20
    only = generate_fresh_problems(10, seed=3, families=["exact_finite_series", "analytic_geometry"])
    assert [p["family"] for p in only].count("exact_finite_series") == 5 and len(only) == 10
    assert [len(generate_fresh_problems(n, seed=3)) for n in (0, 1, 7)] == [0, 1, 7]
    for bad in ({"families": ["algebra"]}, {"families": []}, {"held_out_families": ["nope"]},
                {"families": ["crt_congruence", "crt_congruence"]}):
        with pytest.raises(ValueError):
            generate_fresh_problems(6, seed=1, **bad)
    with pytest.raises(ValueError):
        generate_fresh_problems(-1, seed=1)
    with pytest.raises(ValueError):
        generate_problem("algebra", 1, 0)


def test_no_overlap_with_fixtures_and_dedup_removes_a_planted_leak(tmp_path):
    fixtures = {
        "train_math": [
            "Find the remainder when 2^100 is divided by 7.",
            "How many lattice paths from (0,0) to (3,3) avoid the diagonal?",
        ],
        "dev_math": ["Compute the sum of the first 20 positive odd integers."],
    }
    local = REPO_ROOT / "reference" / "datasets" / "splits"
    for name in ("train_math", "dev_math"):
        if (local / f"{name}.jsonl").exists():      # the frozen splits, when this machine holds them
            fixtures[name] = fixtures[name] + fresh._read_prompts(local / f"{name}.jsonl")
    kept, report = dedup_against_reference(PROBLEMS, fixtures)
    assert report["num_removed"] == 0 and len(kept) == len(PROBLEMS)            # templates sharing words are not leaks
    assert report["procedure"]["ngram_size"] == 13

    planted = dict(fixtures, dev_math=fixtures["dev_math"] + [PROBLEMS[5]["prompt"], PROBLEMS[9]["prompt"].upper()])
    kept, report = dedup_against_reference(PROBLEMS, planted)
    # The two planted problems go, and with them only problems of the same two families that share a
    # 13-word run with a planted prompt (the same template and the same parameter in that run).
    planted_ids = {PROBLEMS[5]["id"], PROBLEMS[9]["id"]}
    assert planted_ids <= set(report["removed_ids"]) and 2 <= report["num_removed"] < 40
    by_id = {p["id"]: p for p in PROBLEMS}
    assert {by_id[i]["family"] for i in report["removed_ids"]} == {PROBLEMS[5]["family"], PROBLEMS[9]["family"]}
    assert report["matched"] == {"train_math": 0, "dev_math": report["num_removed"]}
    assert len(kept) == len(PROBLEMS) - report["num_removed"] and not planted_ids & {p["id"] for p in kept}

    reference = tmp_path / "dev.jsonl"
    leak = generate_fresh_problems(6, seed=4)[2]["prompt"]
    reference.write_text(json.dumps({"prompt": leak}) + "\n", encoding="utf-8")
    out = tmp_path / "fresh.jsonl"
    arguments = ["--seed", "4", "--count", "12", "--held-out-families", "bounded_diophantine", "--out", str(out)]
    assert fresh.main(arguments + ["--dev-math", str(reference)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 11 and leak not in {row["prompt"] for row in rows}
    assert {row["split"] for row in rows} == {"seen", "held_out"}
    assert fresh.main(arguments + ["--only", "held-out"]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and {row["family"] for row in rows} == {"bounded_diophantine"}


# ---------------------------------------------------------------------------
# Competition evaluation
# ---------------------------------------------------------------------------


def _run(tmp_path, name, *extra, capsys=None):
    out = tmp_path / name
    arguments = ["--cpu-toy", "--fresh-count", "60", "--fresh-seed", "11", "--label", name, "--out", str(out), *extra]
    assert competition.main(arguments) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (out / "completions.jsonl").read_text(encoding="utf-8").splitlines()]
    printed = capsys.readouterr().out if capsys is not None else ""
    return summary, rows, printed


def test_eval_competition_three_seeds_end_to_end(tmp_path, capsys):
    manifest_before = (REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8")
    summary, rows, printed = _run(tmp_path, "base", capsys=capsys)
    assert summary["seeds"] == [0, 1, 2] and summary["num_problems"] == 60 and summary["num_completions"] == 180
    assert len(rows) == 180 and {row["seed"] for row in rows} == {0, 1, 2}
    assert summary["is_mock_backend"] is True and summary["families"] == sorted(FRESH_MATH_FAMILIES)
    assert len(summary["pass_at_1_per_seed"]) == 3
    assert summary["pass_at_1"] == pytest.approx(sum(summary["pass_at_1_per_seed"]) / 3)
    assert summary["pass_at_1"] == pytest.approx(sum(row["correct"] for row in rows) / 180)
    assert len({tuple(r["correct"] for r in rows if r["seed"] == seed) for seed in (0, 1, 2)}) == 3   # seeds differ

    # Tokens per correct counts every generated token, failures included.
    correct = sum(row["correct"] for row in rows)
    assert summary["tokens_per_correct"] == pytest.approx(sum(row["num_tokens"] for row in rows) / correct)
    assert summary["tokens_per_correct"] > sum(r["num_tokens"] for r in rows if r["correct"]) / correct
    assert "failures included" in summary["tokens_per_correct_definition"]
    assert summary["valid_format_rate"] == 1.0 and summary["truncation_rate"] == 0.0

    # The budget frontier carries its label and its disclosure wherever it goes.
    frontier = summary["budget_frontier"]
    assert frontier["metric_label"] == "correct_completion_within_token_budget"
    assert frontier["disclosure"] == BUDGET_FRONTIER_DISCLOSURE == (
        "derived from archived natural completions; not budget-prompted generation"
    )
    assert [entry["budget_tokens"] for entry in frontier["frontier"]] == [512, 1024, 2048, 4096, 8192]
    rates = [entry["within_budget_correct_rate"] for entry in frontier["frontier"]]
    assert rates == sorted(rates) and rates[-1] == pytest.approx(summary["pass_at_1"]) and rates[0] < rates[-1]
    for budget, rate in zip((512, 1024), rates):
        assert rate == pytest.approx(sum(r["correct"] and r["num_tokens"] <= budget for r in rows) / 180)
    assert summary["pass_at_1_vs_baseline"] is None

    assert "MOCK BACKEND" in printed
    assert "correct_completion_within_token_budget (derived from archived natural completions" in printed
    assert "result:" in printed and "  repeats: 3" in printed and "  baseline: null" in printed
    assert printed.count("(archived natural completions)") == 5
    assert "nothing was written to the manifest" in printed
    manifest_after = (REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8")
    assert manifest_after == manifest_before                                  # the manifest itself is untouched

    # Deterministic: the same command gives the same completions.
    again, rows_again, _ = _run(tmp_path, "again")
    assert rows_again == rows and again["pass_at_1"] == summary["pass_at_1"]


def test_eval_competition_baseline_intervals_and_edge_cases(tmp_path, capsys):
    base, base_rows, _ = _run(tmp_path, "base")
    baseline = ["--baseline-completions", str(tmp_path / "base" / "completions.jsonl")]
    arm, _, printed = _run(tmp_path, "arm", "--toy-skill", "0.95", *baseline, capsys=capsys)
    assert arm["pass_at_1"] > base["pass_at_1"]
    for entry in arm["budget_frontier"]["frontier"]:
        assert entry["baseline_within_budget_correct_rate"] <= entry["within_budget_correct_rate"]
        low, high = entry["delta_within_budget_ci_low"], entry["delta_within_budget_ci_high"]
        assert low <= entry["delta_within_budget"] <= high
    top = arm["pass_at_1_vs_baseline"]["frontier"][0]
    assert top["delta_within_budget"] == pytest.approx(arm["pass_at_1"] - base["pass_at_1"])
    assert top["delta_within_budget_ci_low"] > 0                               # the improvement is resolved
    assert f"  baseline: {base['pass_at_1']:.4f}" in printed and f"  value: {arm['pass_at_1']:.4f}" in printed

    # Nothing correct: the cost per correct answer is null, not a number.
    none, _, printed = _run(tmp_path, "none", "--toy-skill", "0", capsys=capsys)
    assert none["pass_at_1"] == 0.0 and none["tokens_per_correct"] is None and "tokens/correct null" in printed

    # A tight token limit truncates, and a truncated completion is neither valid nor correct.
    short, rows, _ = _run(tmp_path, "short", "--toy-skill", "1", "--max-new-tokens", "512")
    cut = [row for row in rows if row["truncated"]]
    assert 0 < len(cut) < len(rows) and short["truncation_rate"] == pytest.approx(len(cut) / len(rows))
    assert not any(row["correct"] or row["valid_format"] for row in cut)
    assert short["valid_format_rate"] == pytest.approx(1 - short["truncation_rate"])

    one, rows, _ = _run(tmp_path, "one", "--seeds", "7")
    assert one["seeds"] == [7] and len(rows) == 60 and one["pass_at_1_seed_std"] == 0.0
    with pytest.raises(ValueError, match="completions are missing"):
        competition.summarize(rows[:-1], [row["id"] for row in rows])


def test_eval_competition_refusals(tmp_path):
    with pytest.raises(SystemExit, match="sealed benchmark"):
        competition.main(["--cpu-toy", "--benchmark", "math500", "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="sealed benchmark"):
        competition.main(["--cpu-toy", "--benchmark", "both", "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="inside the repository"):
        competition.main(["--cpu-toy", "--out", str(REPO_ROOT / "artifacts" / "eval")])
    with pytest.raises(SystemExit, match="distinct integers"):
        competition.main(["--cpu-toy", "--seeds", "1,1", "--out", str(tmp_path / "x")])
    with pytest.raises(ValueError, match="--model"):
        competition.main(["--fresh-count", "6", "--out", str(tmp_path / "x")])
    assert REPO_ROOT not in competition.default_out_dir("label").resolve().parents

    # The MATH-500 loader checks the row count; the file here is a stand-in, not the benchmark.
    stand_in = tmp_path / "stand_in.jsonl"
    lines = [json.dumps({"problem": f"p{i}", "answer": str(i), "unique_id": f"u{i}"}) for i in range(499)]
    stand_in.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit, match="expected the 500"):
        competition.load_math500(stand_in, download=False)
    with pytest.raises(SystemExit, match="--download-math500"):
        competition.load_math500(None, download=False)
    with open(stand_in, "a") as handle:
        handle.write(json.dumps({"problem": "p499", "answer": "499", "unique_id": "u499"}) + "\n")
    loaded = competition.load_math500(stand_in, download=False)
    assert len(loaded) == 500 and loaded[3] == {"id": "math500-u3", "problem": "p3", "answer": "3"}
    assert competition.MATH500["revision"] == "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
