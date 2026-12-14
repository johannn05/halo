"""Wave G-Curated: token caps, conclusion extraction and verification, the gold never sent to the API, no API text
in targets, the render/parse round trip, decontamination exclusion, mixture shares and the audit sample; and, when
built, the shipped rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

pytest.importorskip("sympy")

import wave_g2_pool as pool2  # noqa: E402
import wave_g_candidates as candidates_policy  # noqa: E402
import wave_g_curated as curated  # noqa: E402
import wave_g_sealed_check as sealed  # noqa: E402
import wave_g_teacher as teacher  # noqa: E402
import wave_g_train as train  # noqa: E402

CONFIG = curated.load_config()
TEMPLATE = curated.compile_chat_template  # imported for the round trip below
WORDS = [f"w{chr(97 + i % 26)}{chr(97 + (i // 26) % 26)}{i}" for i in range(400)]


def template_text() -> str:
    import finalize_training_mix as finalize

    return finalize.train_template_text()


def math_item(gold: str = "4") -> dict:
    return {"id": "t/1", "answer_type": "math", "gold": gold, "problem": "Find a.", "stratum": "math"}


def numeric_item() -> dict:
    return {"id": "t/2", "answer_type": "numeric", "gold": "2.5 m", "tolerance": 0.01, "gold_unit": "m",
            "problem": "How far does it go?", "stratum": "stem", "domain": "physics", "max_tokens": 4096}


def mcq_item() -> dict:
    return {"id": "t/3", "answer_type": "mcq", "question": "What is the ratio?", "options": ["0.5", "2.0", "3.0"],
            "gold": "B", "stratum": "stem", "domain": "physics", "max_tokens": 4096}


# ---------------------------------------------------------------------------
# Conclusion extraction and verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("so we get \\boxed{3} first, then \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
    ("Solution. ... hence the claim.\n\nAnswer: $12$.", "12"),
    ("**Answer:** 7", "7"),
    ("Thus the answer is $x=5$.", "x=5"),
    ("We conclude nothing explicit here.", None),
    ("Answer: " + "1" * 80, None),
])
def test_extract_conclusion(text, expected):
    assert curated.extract_conclusion(text) == expected


def test_split_r1_trace_and_refusals():
    assert curated.split_r1_trace("<think>\nwork\n</think>\n\nso \\boxed{4}") == ("work", "so \\boxed{4}")
    for bad in ("no think at all \\boxed{4}", "<think>a</think><think>b</think>x", "<think>\n\n</think>x", "<think>a</think>  "):
        with pytest.raises(curated.Reject):
            curated.split_r1_trace(bad)


def test_math_target_verifies_conclusion_against_gold():
    thought, answer, facts = curated.math_target(math_item("4"), "a(a-4)=0 so a = 4", "Hence $a = \\boxed{4}$.")
    assert facts["conclusion"] == "4" and not facts["boxed_appended"]
    with pytest.raises(curated.Reject, match="conclusion_not_verified"):
        curated.math_target(math_item("5"), "a = 4", "\\boxed{4}")
    with pytest.raises(curated.Reject, match="contradictory_final_answers"):
        curated.math_target(math_item("4"), "first try \\boxed{6}, wrong; a = 4", "\\boxed{4}")
    with pytest.raises(curated.Reject, match="no_explicit_conclusion"):
        curated.math_target(math_item("4"), "a = 4", "So it is four-ish.")


def test_math_target_adds_boxed_from_the_solution_own_conclusion():
    _, answer, facts = curated.math_target(math_item("4"), "a = 4", "We find a = 4.\n\nAnswer: 4")
    assert facts["boxed_appended"] and answer.endswith("The final answer is $\\boxed{4}$.")
    # equivalent forms of the gold all agree, so they are not contradictions
    curated.math_target(math_item("\\frac{1}{2}"), "it is \\boxed{0.5}", "\\boxed{\\frac{1}{2}}")


def test_stem_target_numeric_and_mcq_checks():
    item = numeric_item()
    _, answer, _ = curated.stem_target(item, "v^2/2g gives 2.5 m", "\\boxed{2.5\\ \\text{m}}")
    assert "2.5" in answer
    with pytest.raises(curated.Reject, match="answer_not_reached_in_reasoning"):
        curated.stem_target(item, "some other derivation", "\\boxed{2.5\\ \\text{m}}")
    with pytest.raises(curated.Reject, match="solution_answer_not_gold"):
        curated.stem_target({**item, "gold": "3.0 m"}, "we get 3.0 m and 2.5 m", "\\boxed{2.5\\ \\text{m}}")
    with pytest.raises(curated.Reject, match="contradictory_final_answers"):
        curated.stem_target(item, "first \\boxed{4\\ \\text{m}}, then 2.5 m", "\\boxed{2.5\\ \\text{m}}")
    with pytest.raises(curated.Reject, match="solution_answer_not_gold"):
        curated.stem_target(item, "2.5 m", "\\boxed{2.5\\ \\text{m}} or \\boxed{4\\ \\text{m}}")
    mcq = mcq_item()
    _, answer, facts = curated.stem_target(mcq, "500/250 = 2.0", "Answer: B")
    assert facts["boxed_appended"] and "\\boxed{B}" in answer
    with pytest.raises(curated.Reject, match="contradictory_final_answers"):
        curated.stem_target(mcq, "500/250 = 2.0", "Answer: B. Final answer is A")


def test_surface_reasons_refuse_control_tokens_loops_and_cjk():
    assert "control_token_in_text" in curated.surface_reasons("a <turn|> b", "x")
    assert "non_english_text" in curated.surface_reasons("数学", "x")
    loop = " ".join(["the same eight word phrase again and again"] * 8)
    assert "degenerate_loop" in curated.surface_reasons(loop, "x")
    assert curated.surface_reasons("a clean derivation of x", "\\boxed{1}") == []


# ---------------------------------------------------------------------------
# Rows: format, round trip, token caps
# ---------------------------------------------------------------------------


def conversation(thought="a = 4 because a(a-4)=0", answer="So $\\boxed{4}$."):
    return curated.conversation_row("wave_g_curated/test/1", math_item(), thought, answer, {"component": "math"})


def test_round_trip_and_structure():
    template = template_text()
    stored = curated.stored_form(conversation())
    assert curated.format_reasons(stored, template) == []
    turn = curated.rendered_model_turn(stored, template)
    assert turn.startswith(curated.MODEL_TURN_PREFIX + curated.THOUGHT_PREFIX) and turn.rstrip("\n").endswith(curated.TURN_END)
    user = json.loads(stored["messages"])[0]["content"]
    assert user.startswith("Find a.") and user.endswith("Put your final answer in \\boxed{}.")
    # an answer with outer whitespace does not render back to itself
    padded = curated.stored_form(conversation(answer="  So $\\boxed{4}$.  "))
    assert "render_parse_round_trip_differs" in curated.format_reasons(padded, template)


def test_token_caps_are_enforced():
    template = template_text()
    row = conversation()
    ok = curated.finish_row(row, lambda stored: (100, 3500), template, cap=3500, max_rendered=9216)
    assert ok["tokens"] == {"rendered": 100, "supervised": 3500}
    with pytest.raises(curated.Reject, match="over_token_cap"):
        curated.finish_row(row, lambda stored: (100, 3501), template, cap=3500, max_rendered=9216)
    with pytest.raises(curated.Reject, match="over_token_cap"):
        curated.finish_row(row, lambda stored: (100, 2501), template, cap=2500, max_rendered=9216)
    with pytest.raises(curated.Reject, match="over_max_length"):
        curated.finish_row(row, lambda stored: (9217, 10), template, cap=3500, max_rendered=9216)
    assert CONFIG["caps"]["math_supervised_tokens"] == 3500 and CONFIG["caps"]["stem_supervised_tokens"] == 2500


def test_real_counter_matches_halo_measure_when_tokenizer_present():
    try:
        measure = train.halo_measure()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {error}")
    stored = curated.stored_form(conversation())
    rendered, supervised = measure(stored)
    assert 0 < supervised < rendered <= 9216


# ---------------------------------------------------------------------------
# The API: gold never sent, no API text in targets
# ---------------------------------------------------------------------------


def stem_row(item):
    return {"id": item["id"], "item": item, "messages": [], "component": item["domain"]}


def test_gold_is_never_sent():
    for item in (numeric_item(), mcq_item()):
        sent = curated.verification_item(stem_row(item))
        assert set(sent) == {"id", "question"}
        payload = json.dumps(teacher.build_payload(teacher.CHEAP_MODEL, sent, 3000, 0.6))
        assert item["gold"] not in payload or item["answer_type"] == "mcq"
        assert "gold" not in payload
    mcq_payload = teacher.build_payload(teacher.CHEAP_MODEL, curated.verification_item(stem_row(mcq_item())), 3000, 0.6)
    assert "B. 2.0" in mcq_payload["messages"][0]["content"]  # the options are posed, the key is not marked


def test_written_verify_items_hold_no_gold():
    if not curated.VERIFY_ITEMS.is_file():
        pytest.skip("prepare not run")
    for line in curated.VERIFY_ITEMS.read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)) == {"id", "question"}


def test_api_text_leak_detector():
    response = {"reasoning": " ".join(WORDS[:60]), "answer": "x"}
    clean = conversation(thought=" ".join(WORDS[100:160]))
    leaked = conversation(thought="prefix " + " ".join(WORDS[10:40]) + " suffix")
    leaked["id"] = "leaked"
    assert curated.api_text_leaks([clean, leaked], [response]) == ["leaked"]
    # both texts quoting the row's own question is not a leak; solution text beyond it is
    question = " ".join(WORDS[200:240])
    quoting = curated.conversation_row("quoting", {**math_item(), "problem": question},
                                       f'The question: "{question}" so we compute', "\\boxed{4}", {})  # fmt: skip
    solver = {"reasoning": f'We read "{question}" and then go on differently', "answer": ""}
    assert curated.api_text_leaks([quoting], [solver]) == []
    copied = {"reasoning": f'"{question}" so we compute ' + " ".join(WORDS[300:330]), "answer": ""}
    quoting["messages"][-1]["reasoning_content"] += " " + " ".join(WORDS[300:330])
    assert curated.api_text_leaks([quoting], [copied]) == ["quoting"]


@pytest.mark.parametrize("answer, letter", [
    ("\\boxed{\\text{B. }2.0}", "B"),
    ("so \\boxed{B.\\ 2.0}", "B"),
    ("\\boxed{2.0}", "B"),
    ("\\boxed{A. 2.0}", None),  # the letter names one option, the value another
    ("\\boxed{7}", None),
    ("no box at all", None),
])
def test_solver_mcq_letter_reading(answer, letter):
    assert curated.solver_mcq_letter(mcq_item(), answer)[0] == letter


def test_grading_of_independent_solves():
    rows = {"t/2": stem_row(numeric_item())}
    grades = curated.grade_responses(rows, [
        {"id": "t/2", "error": None, "finish_reason": "stop", "reasoning": "...", "answer": "\\boxed{250\\ \\text{cm}}"},
    ])
    assert grades["t/2"]["status"] == "agree"
    grades = curated.grade_responses(rows, [{"id": "t/2", "error": None, "finish_reason": "length", "reasoning": "", "answer": ""}])
    assert grades["t/2"]["status"] == "truncated"
    grades = curated.grade_responses(rows, [{"id": "t/2", "error": None, "finish_reason": "stop", "reasoning": "", "answer": "\\boxed{3 m}"}])
    assert grades["t/2"]["status"] == "disagree"
    mcq_rows = {"t/3": stem_row(mcq_item())}
    agree = curated.grade_responses(mcq_rows, [{"id": "t/3", "error": None, "finish_reason": "stop", "reasoning": "",
                                                "answer": "\\boxed{\\text{B. }2.0}"}])  # fmt: skip
    wrong = curated.grade_responses(mcq_rows, [{"id": "t/3", "error": None, "finish_reason": "stop", "reasoning": "",
                                                "answer": "\\boxed{C. 3.0}"}])  # fmt: skip
    assert agree["t/3"]["status"] == "agree" and wrong["t/3"]["status"] == "disagree"


# ---------------------------------------------------------------------------
# Decontamination, mixture, audit
# ---------------------------------------------------------------------------


def test_decontamination_excludes_copies():
    config = pool2.load_config()
    evaluation = " ".join(WORDS[:40]) + " compute 12 + 7 * 3 = 33 and 45 / 9"
    rows = [
        {"raw_text": evaluation, "item": {"answer_type": "math", "problem": evaluation}},
        {"raw_text": "Prefix. " + evaluation, "item": {"answer_type": "math", "problem": "Prefix. " + evaluation}},
        {"raw_text": " ".join(WORDS[200:260]), "item": {"answer_type": "math", "problem": " ".join(WORDS[200:260])}},
    ]
    groups = {"public_benchmark": {"bench": [evaluation]}, "dev": {}, "train": {"prior": [" ".join(WORDS[200:260])]}}
    removed, report = curated.decontaminate_rows(rows, groups, config)
    assert removed[0]["check"] == "public_benchmark:bench" and removed[1] is not None
    assert removed[2]["check"] == "train:prior"
    removed, _ = curated.decontaminate_rows(rows, groups, config, include_train=False)
    assert removed[2] is None


def test_plan_shares_and_build_g1_realize_them():
    stem = {"chemistry": [{"tokens": {"supervised": 800}}] * 40, "physics": [{"tokens": {"supervised": 600}}] * 10}
    math_tokens, replay_tokens = [2000] * 400, [500] * 900
    targets = {"math": 0.40, "chemistry": 0.22, "physics": 0.08, "replay": 0.30}
    plan = curated.plan_shares(math_tokens, replay_tokens, stem, targets, 400)
    assert abs(sum(plan["shares"].values()) - 1) < 1e-9
    assert plan["stem_rows"] + plan["math_rows"] + plan["replay_rows"] <= 400
    assert abs(plan["shares"]["math"] / plan["shares"]["replay"] - 0.40 / 0.30) < 1e-9
    # build-g1 on matching synthetic components realizes the planned shares within its tolerance
    def rows(prefix, n, tokens, category):
        return [{"id": f"{prefix}/{i}", "category": category, "source": "s", "tools": None,
                 "messages": json.dumps([{"role": "user", "content": f"{prefix} {i}"},
                                         {"role": "assistant", "content": "x" * tokens}])} for i in range(n)]
    files = {"math": rows("m", 400, 2000, "math"), "chemistry": rows("c", 40, 800, "math"),
             "physics": rows("p", 10, 600, "math"), "replay": rows("r", 900, 500, "general_qa")}
    spec = {"components": [
        {"name": "math", "kind": "new", "path": "math", "target_share": plan["shares"]["math"], "g0_stratum": "math"},
        {"name": "chemistry", "kind": "new", "path": "chemistry", "target_share": plan["shares"]["chemistry"], "g0_stratum": "math"},
        {"name": "physics", "kind": "new", "path": "physics", "target_share": plan["shares"]["physics"], "g0_stratum": "math"},
        {"name": "replay", "kind": "replay", "path": "replay", "target_share": plan["shares"]["replay"]},
    ]}
    measure = lambda stored: (10, len(json.loads(stored["messages"])[-1]["content"]))  # noqa: E731
    selected, report = train.build_g1(spec, 50, measure, load=lambda path: files[Path(path).name])
    realized = curated.realized_shares(selected)
    for name, share in plan["shares"].items():
        assert abs(realized[name]["share_of_supervised_tokens"] - share) <= train.SHARE_TOLERANCE
    assert len(selected) == 400


def test_math_order_prioritizes_tiers_and_caps_the_hard_tail():
    rows = ([{"id": f"cn/{i}", "cell": "openr1/cn_contest"} for i in range(5)]
            + [{"id": f"all/{i}", "cell": "openr1/olympiads_r1_all"} for i in range(100)]
            + [{"id": f"split/{i}", "cell": "openr1/olympiads_r1_split"} for i in range(100)])
    ordered = curated.order_math(rows, CONFIG)
    assert {r["cell"] for r in ordered[:4]} <= {"openr1/cn_contest", "openr1/olympiads_r1_split"}
    assert all(r["cell"] != "openr1/olympiads_r1_all" for r in ordered[:5])
    for n in range(1, len(ordered) + 1):
        assert sum(r["cell"] == "openr1/olympiads_r1_split" for r in ordered[:n]) <= 0.15 * n + 1e-9
    assert len(ordered) < len(rows)  # tail rows beyond the cap never appear


def test_audit_sample_is_stratified_by_token_share_and_deterministic():
    rows = [{"id": f"{name}/{i}", "wave_g": {"kind": "new", "component": name, "supervised_tokens": tokens}}
            for name, count, tokens in (("math", 300, 2000), ("chemistry", 150, 800), ("physics", 60, 600)) for i in range(count)]
    rows += [{"id": f"r/{i}", "wave_g": {"kind": "replay", "component": "replay", "supervised_tokens": 500}} for i in range(500)]
    first = curated.audit_sample(rows, 20, "salt|")
    assert first == curated.audit_sample(list(reversed(rows)), 20, "salt|")
    counts = {name: sum(r["wave_g"]["component"] == name for r in first) for name in ("math", "chemistry", "physics")}
    assert sum(counts.values()) == 20 and counts == {"math": 16, "chemistry": 3, "physics": 1}
    assert all(r["wave_g"]["kind"] != "replay" for r in first)


# ---------------------------------------------------------------------------
# Shipped rows (when built)
# ---------------------------------------------------------------------------

ROWS = curated.OUT / "g1_training_rows.jsonl"


@pytest.mark.skipif(not ROWS.is_file(), reason="build not run")
def test_shipped_rows_are_unique_extractable_and_capped():
    rows = [json.loads(line) for line in ROWS.read_text(encoding="utf-8").splitlines()]
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))
    screened = candidates_policy.screen_rows(rows)
    assert all(entry.valid for entry in screened)
    caps = {"math": 3500, "chemistry": 2500, "physics": 2500}
    for row in rows:
        meta = row["wave_g"]
        assert meta["rendered_tokens"] <= 9216
        if meta["kind"] != "replay":
            assert meta["supervised_tokens"] <= caps[meta["component"]]
            assert row["provenance"]["api_generated_target"] is False
            assert row["verification"]["status"] in ("gold_confirmed_at_source", "independent_solve_agrees")
    manifest = json.loads((curated.OUT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["g1_training_rows"]["sha256"] == curated.wave_f.file_sha256(ROWS)
    records = [json.loads(line) for folder in curated.VERIFY_DIRS if (folder / "responses.jsonl").is_file()
               for line in (folder / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert curated.api_text_leaks([r for r in rows if r["wave_g"]["kind"] != "replay"], records) == []
    assert sum(float(r.get("cost_usd") or 0) for r in records) <= CONFIG["stem"]["baseten"]["hard_cap_usd"]


def test_v2_exclusion_file_names_every_row_with_a_reason_and_covers_the_sealed_and_audit_decisions():
    import json as _json

    path = Path(__file__).resolve().parents[2] / "configs" / "edgethink" / "wave_g_curated_v2_exclusions.json"
    body = _json.loads(path.read_text(encoding="utf-8"))
    reasons = {e["id"]: e["reason"] for e in body["exclusions"]}
    assert len(reasons) == len(body["exclusions"]) == 37
    assert sum(r.startswith("sealed_check:") for r in reasons.values()) == 6
    assert sum(r.startswith("owner_audit_flag:") for r in reasons.values()) == 5
    assert "wave_g_curated/openr1_math/cdc560cc-c036-5fd1-a109-e1abe39cce82" in reasons
    assert not set(body["kept_false_positives"]) & set(reasons)


def test_build_accepts_the_exclusion_audit_salt_and_version_options(monkeypatch):
    seen = {}
    monkeypatch.setattr(curated, "build", lambda args: seen.update(vars(args)) or 0)
    assert curated.main(["build", "--steps", "150", "--exclude", "x.json", "--audit-salt", "s", "--version", "v2"]) == 0
    assert seen["exclude"] == "x.json" and seen["audit_salt"] == "s" and seen["version"] == "v2"


def test_finalize_drops_sealed_exclusions_fills_with_a_cleared_replay_repeat_and_maps_ids(tmp_path, monkeypatch):
    import json as _json

    import wave_g_train as train

    out = tmp_path / "curated"
    (out / "g1_dataset").mkdir(parents=True)

    def stored(i, kind):
        return {"id": f"r{i}", "category": "c", "source": "s", "tools": None,
                "messages": _json.dumps([{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}]),
                "wave_g": {"kind": kind, "supervised_tokens": 10, "component": "math" if kind == "new" else "replay",
                           "sha256": f"h{i}"}}

    rows = [stored(i, "new" if i < 2 else "replay") for i in range(4)]
    train.write_jsonl(out / "g1_dataset" / train.ROWS_FILE, rows)
    msgs = [{"id": r["id"], "messages": _json.loads(r["messages"]), "raw_text": f"q{i}"} for i, r in enumerate(rows)]
    train.write_jsonl(out / "g1_training_rows.jsonl", msgs)
    sealed = tmp_path / "sealed.json"
    sealed.write_text(_json.dumps({"decisions": {"r0": "exclude", "r1": "keep", "r2": "keep", "r3": "keep"}}))
    monkeypatch.setattr(curated, "OUT", out)
    monkeypatch.setattr(train, "heldout_rows", lambda *a, **k: [])
    monkeypatch.setattr(curated, "realized_shares", lambda rows: {})
    monkeypatch.setattr(train, "write_dataset", lambda o, t, h, r: (o.mkdir(parents=True, exist_ok=True), {**r, "dataset_sha256": "x"})[1])
    assert curated.main(["finalize", "--sealed", str(sealed), "--version", "vt"]) == 0
    final = [_json.loads(l) for l in (out / "g1_training_rows_vt.jsonl").read_text().splitlines()]
    ids = [r["id"] for r in final]
    assert "r0" not in ids and len(ids) == 4 and len(set(ids)) == 4
    repeat = [r for r in final if "#repeat" in r["id"]]
    assert len(repeat) == 1 and repeat[0]["wave_g"]["repeat_of"] in {"r2", "r3"}
    mapping = [_json.loads(l) for l in (out / "id_text_map_vt.jsonl").read_text().splitlines()]
    assert [m["id"] for m in mapping] == ids and all(len(m["question_sha256"]) == 64 for m in mapping)


def test_finalize_source_version_and_drop_id_preserves_distinct_single_repeats(tmp_path, monkeypatch):
    import json as _json

    import wave_g_train as train

    out = tmp_path / "curated"
    (out / "g1_dataset_v3").mkdir(parents=True)

    def stored(rid, kind, **extra_wg):
        return {
            "id": rid, "category": "c", "source": "s", "tools": None,
            "messages": _json.dumps([{"role": "user", "content": f"q-{rid}"}, {"role": "assistant", "content": "a"}]),
            "wave_g": {"kind": kind, "supervised_tokens": 10, "component": "math" if kind == "new" else "replay",
                       "sha256": f"h-{rid}", **extra_wg},
        }

    rows = [
        stored("n0", "new"),
        stored("n1", "new"),
        stored("n2", "new"),
        stored("rp0", "replay"),
        stored("rp1", "replay"),
        stored("rp2", "replay"),
        stored("rp0#repeat1", "replay", repeat_of="rp0"),
    ]
    train.write_jsonl(out / "g1_dataset_v3" / train.ROWS_FILE, rows)
    msgs = [{"id": r["id"], "messages": _json.loads(r["messages"]), "raw_text": f"q-{r['id']}"} for r in rows]
    train.write_jsonl(out / "g1_training_rows_v3.jsonl", msgs)
    sealed = tmp_path / "sealed_v3.json"
    sealed.write_text(_json.dumps({"decisions": {r["id"]: "keep" for r in rows}}))
    monkeypatch.setattr(curated, "OUT", out)
    monkeypatch.setattr(train, "heldout_rows", lambda *a, **k: [])
    monkeypatch.setattr(curated, "realized_shares", lambda rows: {})
    monkeypatch.setattr(train, "write_dataset", lambda o, t, h, r: (o.mkdir(parents=True, exist_ok=True), {**r, "dataset_sha256": "v4sha"})[1])
    assert curated.main([
        "finalize", "--sealed", str(sealed), "--source-version", "v3",
        "--drop-id", "n0", "--drop-id", "n1", "--version", "v4",
    ]) == 0
    final = [_json.loads(l) for l in (out / "g1_training_rows_v4.jsonl").read_text().splitlines()]
    ids = [r["id"] for r in final]
    assert len(ids) == 7 and len(set(ids)) == 7
    assert "n0" not in ids and "n1" not in ids and "n2" in ids
    # Original rp0#repeat1 stays, and the 2 new repeats must come from rp1 and rp2 (max multiplicity 2)
    repeats = [r for r in final if "#repeat" in r["id"]]
    assert len(repeats) == 3
    repeat_bases = [r["wave_g"]["repeat_of"] for r in repeats]
    assert set(repeat_bases) == {"rp0", "rp1", "rp2"}
    assert len(repeat_bases) == len(set(repeat_bases))


def test_g1_v4_and_g0_v4_config_plan_parity_and_v3_preservation():
    import yaml

    plan = json.loads((REPO_ROOT / "configs" / "edgethink" / "wave_g_training_plan.json").read_text(encoding="utf-8"))
    g1_cfg = yaml.safe_load((REPO_ROOT / "configs" / "edgethink" / "wave_g_g1_curated.yaml").read_text(encoding="utf-8"))
    g0_cfg = yaml.safe_load((REPO_ROOT / "configs" / "edgethink" / "wave_g_g0_curated.yaml").read_text(encoding="utf-8"))

    # Preserved v3 sealed clearance remains recorded
    v3 = plan["curated_v3"]
    gate_v3 = v3["contamination_gate"]
    assert gate_v3["status"] == "PASSED"
    assert gate_v3["candidates"] == gate_v3["decided_ids"] == gate_v3["retained"] == 1200
    assert gate_v3["exclusions"] == 0 and gate_v3["overlaps_any_method"] == 0

    # Active v4 dataset pins match config and passed owner-operated v4 sealed check
    v4 = plan["curated_v4"]
    gate_v4 = v4["contamination_gate"]
    assert g1_cfg["wave_g"]["dataset_dir"] == v4["dataset_dir"] == "artifacts/wave_g_curated/g1_dataset_v4"
    assert g1_cfg["wave_g"]["dataset_sha256"] == v4["dataset_sha256"]
    assert gate_v4["status"] == "PASSED"
    assert gate_v4["candidates"] == gate_v4["decided_ids"] == gate_v4["retained"] == 1200
    assert gate_v4["exclusions"] == 0 and gate_v4["overlaps_any_method"] == 0
    assert gate_v4["bound_messages_sha256"] == v4["messages_sha256"]
    assert v4["rows"] == 1200 and v4["new_rows"] == 543 and v4["replay_rows"] == 657 and v4["max_replay_multiplicity"] == 2
    assert len(v4["audit_exclusions_applied"]) == 2
    assert len(v4["repeated_cleared_replay_rows"]) == 3

    # Active G0 config pins owner-cleared g0_dataset_v5 while historical g0_v4_restoration_prep remains preserved
    assert g0_cfg["wave_g"]["dataset_dir"] == "artifacts/wave_g_curated/g0_dataset_v5"
    assert g0_cfg["wave_g"]["dataset_sha256"] == "9736b24615c6326d8d8d7c9a9ed4708f847548a1cff35bbad193689039b5b57e"
    assert plan["g0_v4_restoration_prep"]["config_pinned_sha256"] is None
    assert plan["g0_v4_restoration_prep"]["owner_scoped_check_required"] is True
    assert plan["g0_v4_restoration_prep"]["matched_within_2pct"] is True
    assert plan["g0_v4_restoration_prep"]["identical_update_count"] is True
    assert plan["g0_v4_restoration_prep"]["identical_replay_ids"] is True

    # Every Halo training/model/schedule/quantizer key must match identically between G1 and G0
    g1_halo = {k: v for k, v in g1_cfg.items() if k != "wave_g"}
    g0_halo = {k: v for k, v in g0_cfg.items() if k != "wave_g"}
    assert g0_halo == g1_halo
    for key in ("start_master_sha256", "grid_calibration_sha256", "step0_fake_quant_sha256",
                "affine_params_sha256", "pause_step", "held_out_loss_steps", "deploy_target"):
        assert g0_cfg["wave_g"][key] == g1_cfg["wave_g"][key]

    gate_file = REPO_ROOT / "logs" / "wave_g_curated" / "g1_v3_contamination_gate.json"
    if gate_file.is_file():
        body = json.loads(gate_file.read_text(encoding="utf-8"))
        assert body["status"] == "PASSED"
        assert body["bound_artifacts"]["halo_dataset_dir"]["dataset_sha256"] == v3["dataset_sha256"]
        assert body["bound_artifacts"]["sealed_report"]["sha256"] == gate_v3["report_sha256"]


def test_build_g0_source_texts_reconstructs_verifies_and_fails_loud(tmp_path):
    raw_math_1 = "Compute $\\dbinom{17}{5}$."
    raw_math_2 = "  Find the integer $n$ with $2n + 3 = 19$. "
    replay_1 = "Summarize three ways synthetic widgets stay calibrated in dry air."
    replay_2 = "Explain how to pack a waterproof canvas tent in five steps."
    wrapped_1 = raw_math_1 + curated.G0_MATH_SUFFIX
    wrapped_2 = raw_math_2.strip() + curated.G0_MATH_SUFFIX

    training_rows = [
        {"id": "sft20a/train_math_v4/101/g0", "category": "math", "source": "s_math",
         "messages": [{"role": "user", "content": wrapped_1}, {"role": "assistant", "content": "6188"}]},
        {"id": "sft20a/train_math/202/g3", "category": "math", "source": "s_math",
         "messages": [{"role": "user", "content": wrapped_2}, {"role": "assistant", "content": "8"}]},
        {"id": "general_qa/abc/on", "category": "general_qa", "source": "s_gen",
         "messages": [{"role": "user", "content": replay_1}, {"role": "assistant", "content": "ok"}]},
        {"id": "instruction_following/xyz/off#repeat1", "category": "instruction_following", "source": "s_if",
         "messages": [{"role": "system", "content": "__EDGETHINK_NO_THINK__"}, {"role": "user", "content": replay_2}, {"role": "assistant", "content": "ok"}]},
    ]
    id_map = [
        {"id": r["id"], "category": r["category"], "source": r["source"],
         "text_sha256": curated.wave_g.sha256_text(next(m["content"] for m in r["messages"] if m["role"] == "user"))}
        for r in training_rows
    ]
    ds_rows = [
        {"id": r["id"], "category": r["category"], "source": r["source"],
         "messages": json.dumps(r["messages"], ensure_ascii=False), "tools": None,
         "wave_g": {"kind": "new" if r["category"] == "math" else "replay"}}
        for r in training_rows
    ]
    groups = [
        {"id": "train_math_v4/101", "prompt": raw_math_1, "answer": "6188", "completions": []},
        {"id": "train_math/202", "prompt": raw_math_2, "answer": "8", "completions": []},
    ]

    p_train = tmp_path / "g0_training_rows.jsonl"
    p_map = tmp_path / "g0_id_text_map.jsonl"
    p_ds = tmp_path / "g0_dataset_rows.jsonl"
    p_groups = tmp_path / "groups.jsonl"
    p_out = tmp_path / "g0_source_texts.jsonl"
    p_report = tmp_path / "report.json"
    curated.wave_f.write_jsonl(p_train, training_rows)
    curated.wave_f.write_jsonl(p_map, id_map)
    curated.wave_f.write_jsonl(p_ds, ds_rows)
    curated.wave_f.write_jsonl(p_groups, groups)

    before_hashes = {p: curated._sha256_file_stream(p) for p in (p_train, p_map, p_ds, p_groups)}
    code = curated.main([
        "build-g0-source-texts",
        "--training-rows", str(p_train),
        "--id-text-map", str(p_map),
        "--dataset-rows", str(p_ds),
        "--groups", str(p_groups),
        "--out", str(p_out),
        "--report", str(p_report),
        "--expected-training-rows-sha256", before_hashes[p_train],
        "--expected-id-map-sha256", before_hashes[p_map],
        "--expected-dataset-rows-sha256", before_hashes[p_ds],
        "--expected-groups-sha256", before_hashes[p_groups],
    ])
    assert code == 0
    # Frozen inputs remain untouched byte for byte.
    assert {p: curated._sha256_file_stream(p) for p in before_hashes} == before_hashes

    report = json.loads(p_report.read_text(encoding="utf-8"))
    assert report["candidates"] == report["source_rows"] == report["unique_ids"] == report["fingerprints_verified"] == 4
    assert report["dataset_rows_verified"] == 4
    assert report["math_raw_prompts_recovered"] == 2 and report["math_whitespace_variants"] == 1
    assert report["candidate_texts_indexed"] == 7
    assert report["screen_hash_status"] == {"absent_with_source": 4}

    built = curated.wave_f.read_jsonl(p_out)
    assert [r["id"] for r in built] == [r["id"] for r in training_rows]
    assert built[0]["texts"] == [wrapped_1, raw_math_1]
    assert built[1]["texts"] == [wrapped_2, raw_math_2, raw_math_2.strip()]
    assert built[2]["texts"] == [replay_1]
    assert built[3]["texts"] == [replay_2]

    # End-to-end synthetic sealed check: clean reference passes, exact raw math reference is caught.
    clean_refs = tmp_path / "refs_clean"
    clean_refs.mkdir()
    (clean_refs / "bench.jsonl").write_text(json.dumps({"problem": "Unrelated dummy pelican counting puzzle"}) + "\n", encoding="utf-8")
    out_clean = tmp_path / "decisions_clean.json"
    assert sealed.main(["--candidates", str(p_train), "--source-texts", str(p_out), "--reference-dir", str(clean_refs), "--out", str(out_clean)]) == 0
    clean_res = json.loads(out_clean.read_text(encoding="utf-8"))
    assert clean_res["aggregate"]["kept"] == 4 and clean_res["aggregate"]["excluded"] == 0
    assert clean_res["aggregate"]["candidate_texts_indexed"] == 7
    assert clean_res["aggregate"]["text_hash"] == {"absent_with_source": 4}

    hit_refs = tmp_path / "refs_hit"
    hit_refs.mkdir()
    (hit_refs / "bench.jsonl").write_text(json.dumps({"problem": raw_math_1}) + "\n", encoding="utf-8")
    out_hit = tmp_path / "decisions_hit.json"
    assert sealed.main(["--candidates", str(p_train), "--source-texts", str(p_out), "--reference-dir", str(hit_refs), "--out", str(out_hit)]) == 0
    hit_res = json.loads(out_hit.read_text(encoding="utf-8"))
    assert hit_res["decisions"]["sft20a/train_math_v4/101/g0"] == "exclude"
    assert hit_res["reasons"]["sft20a/train_math_v4/101/g0"] == "overlap:exact"

    # Fail-loud guards: refuse overwrite, bad hash pin, bad fingerprint, missing group, dataset drift.
    with pytest.raises(ValueError, match="overwrite"):
        curated.build_g0_source_texts(p_train, p_map, p_map, dataset_rows_path=p_ds, groups_path=p_groups)
    with pytest.raises(ValueError, match="SHA-256"):
        curated.build_g0_source_texts(p_train, p_map, p_out, expected_sha256={"id_text_map": "0" * 64})
    bad_map = tmp_path / "bad_map.jsonl"
    curated.wave_f.write_jsonl(bad_map, [{**id_map[0], "text_sha256": "0" * 64}, *id_map[1:]])
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        curated.build_g0_source_texts(p_train, bad_map, p_out, dataset_rows_path=p_ds, groups_path=p_groups)
    bad_groups = tmp_path / "bad_groups.jsonl"
    curated.wave_f.write_jsonl(bad_groups, groups[:1])
    with pytest.raises(ValueError, match="missing from groups_path"):
        curated.build_g0_source_texts(p_train, p_map, p_out, dataset_rows_path=p_ds, groups_path=bad_groups)
    bad_ds = tmp_path / "bad_ds.jsonl"
    curated.wave_f.write_jsonl(bad_ds, [{**ds_rows[0], "messages": json.dumps([{"role": "user", "content": "tampered"}])}, *ds_rows[1:]])
    with pytest.raises(ValueError, match="dataset_rows differs"):
        curated.build_g0_source_texts(p_train, p_map, p_out, dataset_rows_path=bad_ds, groups_path=p_groups)


def test_finalize_g0_replaces_in_place_with_cleared_replay_and_rebuilds_source_texts(tmp_path):
    import wave_g_sealed_check as sealed

    raw_keep = "Find the value of $3^4 + 2$."
    raw_drop = 'How many distinct arrangements of the letters in the word "monkey" are there?'
    w_keep = raw_keep + curated.G0_MATH_SUFFIX
    w_drop = raw_drop + curated.G0_MATH_SUFFIX
    rep_a = "Draft a three-line haiku about autumn acorns."
    rep_b = "List two safety checks before cycling at night."
    rep_c = "Summarize why copper conducts electricity well."

    src_dir = tmp_path / "g0_dataset_v4"
    rows = [
        {"id": "general_qa/rA", "category": "general_qa", "source": "s_r", "tools": None,
         "messages": json.dumps([{"role": "user", "content": rep_a}, {"role": "assistant", "content": "ok"}]),
         "wave_g": {"component": "replay", "kind": "replay", "rendered_tokens": 80, "supervised_tokens": 30, "sha256": "a" * 64}},
        {"id": "general_qa/rA#repeat1", "category": "general_qa", "source": "s_r", "tools": None,
         "messages": json.dumps([{"role": "user", "content": rep_a}, {"role": "assistant", "content": "ok"}]),
         "wave_g": {"component": "replay", "kind": "replay", "rendered_tokens": 80, "supervised_tokens": 30, "sha256": "a" * 64, "repeat_of": "general_qa/rA"}},
        {"id": "instruction_following/rB", "category": "instruction_following", "source": "s_r", "tools": None,
         "messages": json.dumps([{"role": "user", "content": rep_b}, {"role": "assistant", "content": "ok"}]),
         "wave_g": {"component": "replay", "kind": "replay", "rendered_tokens": 90, "supervised_tokens": 40, "sha256": "b" * 64}},
        {"id": "tool_calling/rC", "category": "tool_calling", "source": "s_r",
         "tools": json.dumps([{"type": "function", "function": {"name": "ping"}}]),
         "messages": json.dumps([{"role": "user", "content": rep_c}, {"role": "assistant", "content": "ok"}]),
         "wave_g": {"component": "replay", "kind": "replay", "rendered_tokens": 100, "supervised_tokens": 50, "sha256": "c" * 64}},
        {"id": "sft20a/train_math_v4/10/g0", "category": "math", "source": "s_m", "tools": None,
         "messages": json.dumps([{"role": "user", "content": w_keep}, {"role": "assistant", "content": "83"}]),
         "wave_g": {"component": "g0_continuation", "kind": "new", "stratum": "math", "rendered_tokens": 200, "supervised_tokens": 150, "sha256": "d" * 64}},
        {"id": "sft20a/train_math_v4/20/g1", "category": "math", "source": "s_m", "tools": None,
         "messages": json.dumps([{"role": "user", "content": w_drop}, {"role": "assistant", "content": "720"}]),
         "wave_g": {"component": "g0_continuation", "kind": "new", "stratum": "math", "rendered_tokens": 220, "supervised_tokens": 170, "sha256": "e" * 64}},
    ]
    heldout = [rows[0]]
    train.write_dataset(src_dir, rows, heldout, {
        "steps": 150, "tolerance": 0.02, "g1": {"rows": 6, "supervised_tokens": 470, "by_stratum": {"math": 320, "replay": 150}},
    })
    p_msgs = tmp_path / "g0_training_rows_v4.jsonl"
    p_map = tmp_path / "g0_id_text_map_v4.jsonl"
    p_groups = tmp_path / "groups.jsonl"
    curated.wave_f.write_jsonl(p_msgs, [
        {**{"id": r["id"], "category": r["category"], "source": r["source"], "messages": json.loads(r["messages"])},
         **({"tools": json.loads(r["tools"])} if r["tools"] else {})}
        for r in rows
    ])
    curated.wave_f.write_jsonl(p_map, [
        {"id": r["id"], "category": r["category"], "source": r["source"],
         "text_sha256": curated.wave_g.sha256_text(json.loads(r["messages"])[0]["content"])}
        for r in rows
    ])
    curated.wave_f.write_jsonl(p_groups, [
        {"id": "train_math_v4/10", "prompt": raw_keep},
        {"id": "train_math_v4/20", "prompt": raw_drop},
    ])

    # Synthesize sealed reports: pass report + failing dev_math report flagging index 5.
    rep_ok = tmp_path / "sealed_ok.json"
    rep_fail = tmp_path / "sealed_dev_math.json"
    rep_ok.write_text(json.dumps({
        "decisions": {r["id"]: "keep" for r in rows},
        "reasons": {r["id"]: "keep" for r in rows},
        "aggregate": {"kept": 6, "excluded": 0, "excluded_overlap": 0, "excluded_without_text": 0, "excluded_hash": 0, "excluded_id": 0, "reference_texts_scanned": 5},
    }), encoding="utf-8")
    rep_fail.write_text(json.dumps({
        "decisions": {r["id"]: ("exclude" if r["id"] == "sft20a/train_math_v4/20/g1" else "keep") for r in rows},
        "reasons": {r["id"]: ("overlap:near_duplicate" if r["id"] == "sft20a/train_math_v4/20/g1" else "keep") for r in rows},
        "aggregate": {"kept": 5, "excluded": 1, "excluded_overlap": 1, "excluded_without_text": 0, "excluded_hash": 0, "excluded_id": 0, "reference_texts_scanned": 5},
    }), encoding="utf-8")

    before_v4 = {p: curated._sha256_file_stream(p) for p in (p_msgs, p_map, src_dir / "rows.jsonl", src_dir / "heldout.jsonl")}
    summary = curated.finalize_g0(
        source_dataset_dir=src_dir,
        source_training_rows=p_msgs,
        source_id_map=p_map,
        sealed_paths=[rep_ok, rep_fail],
        version="v5",
        out_root=tmp_path,
        groups_path=p_groups,
    )
    # Original v4 artifacts remain completely untouched.
    assert {p: curated._sha256_file_stream(p) for p in before_v4} == before_v4

    v5_rows = curated.wave_f.read_jsonl(tmp_path / "g0_dataset_v5" / "rows.jsonl")
    assert len(v5_rows) == 6
    # First 5 rows stay at their exact original indices; only index 5 was replaced in-place with #repeat2.
    assert [r["id"] for r in v5_rows[:5]] == [r["id"] for r in rows[:5]]
    assert v5_rows[5]["id"].endswith("#repeat2")
    assert v5_rows[5]["wave_g"]["repeat_of"] in {"instruction_following/rB", "tool_calling/rC"}
    assert "sft20a/train_math_v4/20/g1" not in {r["id"] for r in v5_rows}
    assert summary["math_raw_prompts_recovered"] == 1
    assert summary["candidate_texts_indexed"] == 7  # 6 user turns + 1 unwrapped math prompt

    # End-to-end sealed check on v5 against the near-duplicate trigger now passes 6/6 with 0 overlaps.
    refs = tmp_path / "refs_near"
    refs.mkdir()
    (refs / "dev.jsonl").write_text(
        json.dumps({"problem": 'How many distinct arrangements of the letters in the word "donkey" are there?'}) + "\n",
        encoding="utf-8",
    )
    out_v5 = tmp_path / "sealed_v5.json"
    assert sealed.main([
        "--candidates", str(tmp_path / "g0_training_rows_v5.jsonl"),
        "--source-texts", str(tmp_path / "g0_source_texts_v5.jsonl"),
        "--reference-dir", str(refs),
        "--out", str(out_v5),
    ]) == 0
    res = json.loads(out_v5.read_text(encoding="utf-8"))
    assert res["aggregate"]["kept"] == 6 and res["aggregate"]["excluded"] == 0
    assert res["aggregate"]["candidate_texts_indexed"] == 7

    # Refuse overwriting source version.
    with pytest.raises(ValueError, match="overwrite"):
        curated.finalize_g0(
            source_dataset_dir=src_dir, source_training_rows=p_msgs, source_id_map=p_map,
            sealed_paths=[rep_fail], version="v4", out_root=tmp_path, groups_path=p_groups,
        )


