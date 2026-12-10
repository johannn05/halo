"""Prompt 20a A4 and A5: the commitment cohort, the hesitation bias, the scorer and audit pack, and the deployment
inventory and feasibility parser."""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import commitment_diagnostic as diag  # noqa: E402
import deployment_audit as audit  # noqa: E402
import offline_generation  # noqa: E402

pytestmark = pytest.mark.cpu


def _problem(index, teacher):
    group = f"train_math/{index}"
    return {"group": group, "prompt": f"<bos>p{index}", "prompt_tokens": 5, "messages": [{"role": "user"}],
            "problem": f"q{index}", "answer": str(index), "teacher": teacher}  # fmt: skip


def _pool():
    """60 correct, 30 incorrect, 10 without a training row; Round 1 graded every even problem."""
    teachers = ["correct"] * 60 + ["incorrect"] * 30 + ["no_training_row"] * 10
    pool = [_problem(index, teacher) for index, teacher in enumerate(teachers)]
    counts = {p["group"]: (index % 9, 8) for index, p in enumerate(pool) if index % 2 == 0}
    return pool, counts


def test_largest_remainder_splits_exactly_and_in_proportion():
    assert diag.largest_remainder({"a": 60, "b": 30, "c": 10}, 10) == {"a": 6, "b": 3, "c": 1}
    quota = diag.largest_remainder({"a": 1, "b": 1, "c": 1}, 2)
    assert sum(quota.values()) == 2 and quota == {"a": 1, "b": 1, "c": 0}


@pytest.mark.parametrize("passed,expected", [(0, "all_wrong"), (1, "hard"), (3, "hard"), (4, "medium"),
                                             (7, "medium"), (8, "all_right")])  # fmt: skip
def test_difficulty_bins_split_at_none_half_and_all(passed, expected):
    assert diag.difficulty_bin(passed, 8) == expected


def test_the_cohort_keeps_pool_verdict_shares_draws_only_graded_problems_and_is_deterministic():
    pool, counts = _pool()
    cohort = diag.select_cohort(pool, counts, count=20, seed=7)
    assert len(cohort) == 20 and len({p["group"] for p in cohort}) == 20
    verdicts = [p["teacher"] for p in cohort]
    assert (verdicts.count("correct"), verdicts.count("incorrect"), verdicts.count("no_training_row")) == (12, 6, 2)
    assert all(p["group"] in counts for p in cohort)
    assert all(p["difficulty"] == diag.difficulty_bin(*counts[p["group"]]) for p in cohort)
    assert cohort == diag.select_cohort(pool, counts, count=20, seed=7)
    assert cohort != diag.select_cohort(pool, counts, count=20, seed=8)
    assert [p["group"] for p in cohort] == sorted(p["group"] for p in cohort)


def test_the_cohort_spreads_a_verdict_over_its_difficulty_bins():
    pool = [_problem(index, "correct") for index in range(40)]
    counts = {p["group"]: ((0, 8) if index < 30 else (8, 8)) for index, p in enumerate(pool)}
    cohort = diag.select_cohort(pool, counts, count=8, seed=1)
    assert [p["difficulty"] for p in cohort].count("all_wrong") == 6
    assert [p["difficulty"] for p in cohort].count("all_right") == 2


def test_the_cohort_fails_loud_when_round_one_graded_too_few_of_a_verdict():
    pool, counts = _pool()
    counts = {group: value for group, value in counts.items() if int(group.split("/")[1]) < 90}
    with pytest.raises(ValueError, match="no_training_row"):
        diag.select_cohort(pool, counts, count=40, seed=1)


def test_a_cohort_record_reloads_from_the_pool_and_refuses_a_changed_problem():
    pool, counts = _pool()
    cohort = diag.select_cohort(pool, counts, count=10, seed=3)
    record = {"problems": [{k: p[k] for k in ("group", "teacher", "difficulty", "round1_pass")} for p in cohort],
              "cohort_sha256": diag.cohort_digest(cohort)}  # fmt: skip
    assert [p["group"] for p in diag.load_cohort(record, pool)] == [p["group"] for p in cohort]
    changed = [dict(p, answer="999") if p["group"] == cohort[0]["group"] else p for p in pool]
    with pytest.raises(ValueError, match="differ"):
        diag.load_cohort(record, changed)


class _Tokenizer:
    """Whole strings to ids: a leading newline is its own token, other strings one token each."""

    VOCAB = {"Wait": 10, " Wait": 11, "wait": 12, " wait": 13, "Alternatively": 14, " Alternatively": 15, "Hold": 16,
             " Hold": 17, "Hmm": 18, "\n": 1, "But": 30, " But": 31, "However": 32, " However": 33, "So": 34,
             " So": 35, "If": 36, " If": 37, "Then": 38, " Then": 39, " H": 40, "mm": 41}  # fmt: skip

    def encode(self, text, add_special_tokens=False):
        if text.startswith("\n"):
            return [self.VOCAB["\n"]] + self.encode(text[1:])
        if text == " Hmm":
            return [self.VOCAB[" H"], self.VOCAB["mm"]]
        return [self.VOCAB[text]]

    def decode(self, ids):
        names = {value: key for key, value in self.VOCAB.items()}
        return "".join(names[token] for token in ids)


def test_the_bias_map_takes_single_tokens_and_skips_unspecific_first_pieces():
    preflight = diag.trigger_preflight(_Tokenizer())
    entries = {entry["text"]: entry for entry in preflight["strings"]}
    assert entries["Wait"]["single_token"] and entries["Wait"]["biased_id"] == 10
    assert entries["\nWait"]["token_ids"] == [1, 10] and entries["\nWait"]["biased_id"] is None
    assert "already biased" in entries["\nWait"]["skipped"]
    assert entries[" Hmm"]["biased_id"] is None                     # " H" begins many words
    assert preflight["logit_bias"] == {str(token): -2.0 for token in range(10, 19)}
    assert not {"1", "40", *map(str, range(30, 40))} & set(preflight["logit_bias"])


def test_an_id_that_also_encodes_a_connective_is_never_biased():
    class Shared(_Tokenizer):
        VOCAB = {**_Tokenizer.VOCAB, " Hold": 31}                    # " Hold" and " But" share an id

    preflight = diag.trigger_preflight(Shared())
    assert "31" not in preflight["logit_bias"]
    assert "' But'" in {e["text"]: e for e in preflight["strings"]}[" Hold"]["skipped"]


def test_requests_match_the_pilot_format_and_only_the_penalized_ones_carry_the_bias():
    cohort = [_problem(index, "correct") for index in range(3)]
    natural = diag.cohort_requests(cohort, seed=5)
    penalized = diag.cohort_requests(cohort, {20470: -2.0, "4491": -2}, seed=5)
    assert [r["seed"] for r in natural] == [offline_generation.request_seed(5, index, 0) for index in range(3)]
    assert all(r["max_tokens"] == 8192 and r["thinking"] is True for r in natural)
    assert all("logit_bias" not in r for r in natural)
    assert all(r["logit_bias"] == {"20470": -2.0, "4491": -2.0} for r in penalized)
    assert [{k: v for k, v in r.items() if k != "logit_bias"} for r in penalized] == natural


def _text(answer, boxed=True, thought="Work."):
    final = f"The answer is \\boxed{{{answer}}}." if boxed else f"The answer is {answer}."
    return f"<|channel>thought\n{thought}<channel|>{final}"


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _requests(path):
    rows = [{"id": f"train_math/{i}/g0", "group": f"train_math/{i}", "problem": f"q{i}", "answer": str(i),
             "teacher": "correct"} for i in range(1, 5)]  # fmt: skip
    _write_jsonl(path, rows)
    return rows


def test_the_scorer_counts_accuracy_budgets_length_format_stutter_and_triggers(tmp_path):
    requests = _requests(tmp_path / "requests.jsonl")
    completions = [
        {"id": requests[0]["id"], "text": _text(1, thought="Wait, check. Hmm. Waiting."), "num_tokens": 1000},
        {"id": requests[1]["id"], "text": _text(2), "num_tokens": 3000},
        {"id": requests[2]["id"], "text": _text(3, boxed=False), "num_tokens": 500},          # relaxed only
        {"id": requests[3]["id"], "text": diag.grpo_pilot.THOUGHT_OPEN + _text(9, thought="wait"),
         "num_tokens": 8192, "truncated": True},
    ]  # fmt: skip
    _write_jsonl(tmp_path / "a.jsonl", completions)
    manifest = {"requests": {"natural": "requests.jsonl", "penalized": "requests.jsonl"},
                "models": {"m": {"natural": "a.jsonl", "penalized": "missing.jsonl"}}}  # fmt: skip
    report, cells = diag.score(manifest, base=tmp_path)
    cell = report["cells"]["m/natural"]
    assert report["missing"] == [{"model": "m", "condition": "penalized", "path": "missing.jsonl"}]
    assert report["completions_scored"] == 4 and set(cells) == {"m/natural"}
    assert (cell["accuracy_strict"], cell["accuracy_relaxed"]) == (0.5, 0.75)
    assert cell["accuracy_within_budget"] == {"1024": 0.25, "2048": 0.25, "4096": 0.5}
    assert cell["mean_tokens"] == {"all": 12692 / 4, "correct": 2000, "incorrect": 8692 / 2}
    assert cell["tokens_per_correct"] == 12692 / 2
    assert (cell["valid_format"], cell["truncation"], cell["stutter"]) == (0.5, 0.25, 0.25)  # doubled opening
    assert cell["triggers_per_1k_tokens"] == pytest.approx(3000 / 12692)       # "Waiting" is not a trigger
    assert cell["triggers_per_1k_tokens_by_word"]["Hmm"] == pytest.approx(1000 / 12692)


def test_failed_requests_are_recorded_and_the_pair_counts_flips(tmp_path):
    requests = _requests(tmp_path / "requests.jsonl")
    natural = [{"id": r["id"], "text": _text(r["answer"]), "num_tokens": 100} for r in requests]
    penalized = [{"id": r["id"], "text": _text(0), "num_tokens": 50} for r in requests[:3]]
    penalized.append({"id": requests[3]["id"], "error": "timeout"})
    _write_jsonl(tmp_path / "n.jsonl", natural)
    _write_jsonl(tmp_path / "p.jsonl", penalized)
    manifest = {"requests": {"natural": "requests.jsonl", "penalized": "requests.jsonl"},
                "models": {"m": {"natural": "n.jsonl", "penalized": "p.jsonl"}}}  # fmt: skip
    report, _ = diag.score(manifest, base=tmp_path)
    assert report["cells"]["m/penalized"]["requests_without_a_completion"] == [requests[3]["id"]]
    assert report["paired"]["m"] == {"problems": 3, "wrong_to_right": 0, "right_to_wrong": 3,
                                     "mean_token_change": -50}  # fmt: skip


def test_the_audit_pack_mixes_outcomes_trims_texts_and_leaves_every_classification_blank():
    records = []
    for index in range(12):
        strict, truncated = index % 3 == 0, index % 3 == 2
        records.append({"group": f"train_math/{index}", "strict": strict, "truncated": truncated, "tokens": 10,
                        "valid_format": strict, "teacher": "correct", "answer": "1", "problem": "q",
                        "text": "A" * 600 + "B" * 5000 + "C" * 1200})  # fmt: skip
    chosen = diag.audit_sample(records, "m/natural")
    assert len(chosen) == 6
    assert sum(r["strict"] for r in chosen) == 2 and sum(r["truncated"] for r in chosen) == 2
    pack = diag.audit_pack({"m/natural": records}, [{"model": "x", "condition": "penalized", "path": None}])
    assert "No auditor model ran" in pack and "Baseten" in pack
    assert all(label in pack for label in diag.REVIEW_LABELS)
    assert pack.count("Classification: ____________________") == 6
    assert "B" * 100 not in pack and "A" * 600 in pack and "C" * 1200 in pack
    assert "Missing: x / penalized" in pack


def _manifest():
    return {"architecture": {"kv_shared_layer_indices": [1]}, "summary": {"total_params": 0}, "modules": []}


def test_tensor_groups_cover_the_text_model_the_ple_path_and_the_towers():
    cases = {
        "model.language_model.layers.0.self_attn.q_proj.weight": "attention_projections",
        "model.language_model.layers.3.mlp.down_proj.weight": "mlp_projections",
        "model.language_model.embed_tokens.weight": "embed_tokens",
        "model.language_model.embed_tokens_per_layer.weight": "per_layer_embeddings",
        "model.language_model.per_layer_model_projection.weight": "per_layer_projections",
        "model.language_model.layers.2.per_layer_input_gate.weight": "per_layer_projections",
        "model.language_model.per_layer_projection_norm.weight": "norms",
        "model.language_model.layers.2.self_attn.q_norm.weight": "norms",
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight": "vision_tower",
        "model.embed_audio.embedding_projection.weight": "audio_tower",
        "model.language_model.layers.0.layer_scalar": "other",
    }
    assert {name: audit.tensor_group(name) for name in cases} == cases


def test_the_inventory_counts_groups_dedups_the_tied_head_and_drops_kv_shared_projections():
    tensors = {
        "model.language_model.embed_tokens.weight": {"dtype": "BF16", "shape": [10, 4], "bytes": 80},
        "model.language_model.embed_tokens_per_layer.weight": {"dtype": "BF16", "shape": [10, 8], "bytes": 160},
        "model.language_model.layers.0.self_attn.k_proj.weight": {"dtype": "BF16", "shape": [2, 4], "bytes": 16},
        "model.language_model.layers.1.self_attn.k_proj.weight": {"dtype": "BF16", "shape": [2, 4], "bytes": 16},
        "model.audio_tower.conv.weight": {"dtype": "F32", "shape": [3], "bytes": 12},
    }
    report = audit.inventory(tensors, _manifest())
    assert report["lm_head"].startswith("tied")
    assert report["groups"]["per_layer_embeddings"]["params"] == 80
    assert report["groups"]["attention_projections"] == {"tensors": 2, "params": 16, "bytes": 32,
                                                         "dtypes": {"BF16": 16}}  # fmt: skip
    assert report["totals"] == {"tensors": 5, "params": 139, "bytes": 284, "gib": 284 / 2**30}
    assert report["kv_shared_layers"]["bytes"] == 16
    assert report["resident_gpu_estimate_bf16"]["total_bytes"] == 284 - 16
    assert report["packed_size_estimates_bytes"]["w4_g64"]["per_layer_embeddings"] == round(80 * 4.25 / 8)
    with pytest.raises(ValueError, match="bytes on disk"):
        audit.inventory({"x.weight": {"dtype": "BF16", "shape": [3], "bytes": 4}}, _manifest())


def test_the_feasibility_parser_reads_facts_and_derives_the_three_bit_verdicts():
    log = "\n".join([
        "noise", "FACT version.vllm = 0.32.0", "FACT humming.found = /x/humming.py:10",
        "FACT can_implement.HummingLinearKernel.uint3b4.g32.in2560 = (True, None)",
        "FACT can_implement.HummingLinearKernel.uint3b4.g64.in2560 = (False, 'group')",
        "FACT ct.pack_shape.bits3.in2560 = (4, 240)", "FACT pack_factor_formula_shape.bits3.in2560 = (4, 256)",
        "FACT ct.pack_shape.bits4.in2560 = (4, 320)", "FACT pack_factor_formula_shape.bits4.in2560 = (4, 320)",
        "FACT embedding.mentions_in.model_executor/compressed_tensors.py = 0", "FACT inspection.complete = True",
    ])  # fmt: skip
    facts = audit.parse_inspection(log)
    humming = audit.humming_block(facts)
    assert humming["versions"] == {"vllm": "0.32.0"}
    assert (humming["humming_accepts_w3_g32"], humming["humming_accepts_w3_g64"]) == (True, False)
    assert humming["packed_shapes"]["bits3.in2560"]["agree"] is False
    assert humming["packed_shapes"]["bits4.in2560"]["agree"] is True
    assert humming["packed_shapes"]["bits3.in10240"]["agree"] is None
    assert audit.embedding_block(facts)["compressed_tensors_may_quantize_embeddings"] is False


def test_every_fact_the_parser_reads_is_printed_by_the_inspection_script():
    script = audit.INSPECT_SCRIPT
    for key in ("humming.found", "kernels.possible", "scalar_types.with_3_bits", "wna16.supported_bits",
                "load_merged_column_weight.found", "embedding.file", "inspection.complete"):
        assert f'fact("{key}"' in script, key
    for prefix in ("can_implement.", "ct.pack_shape.bits", "pack_factor_formula_shape.bits", "embedding.mentions_in.",
                   "version."):
        assert f'f"{prefix}' in script, prefix
    assert "head -c 400000" in script and script.startswith("#!/usr/bin/env bash")


def test_feasibility_without_a_log_is_pending_and_keeps_the_compliance_block(tmp_path):
    report = audit.feasibility(tmp_path / "absent.log")
    assert report["humming_int3"]["status"] == report["embedding_quantization"]["status"] == "pending inspection"
    assert report["compliance"]["base_commit"] == "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
    assert set(report["compliance"]["rules"]) >= {"runtime_installs", "setup_time", "builds_on", "licensing"}
