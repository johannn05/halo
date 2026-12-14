"""Consistency tests for the frozen manifests.

The manifests are produced by the scripts in ``scripts/`` from the real
Gemma 4 configuration and tokenizer, the Lotfi et al. marker list and the
pinned datasets. These tests check the committed files against each other
and against the constants in the code. Where the untracked source files are
present locally (``reference/``), they are re-read and compared as well.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest
import torch
import yaml

from data import (
    DEDUP_DISCLOSURE,
    DEDUP_NGRAM_SIZE,
    DEV_MATH_SIZE,
    SEALED_PRIMARY,
    SEALED_SECONDARY,
    TRAIN_MATH_SIZE,
)
from evaluation import (
    DEFAULT_HESITATION_MARKERS,
    DEFAULT_TRAILING_SPECIAL_TOKENS,
    GEMMA4_HESITATION_TOKENS_PATH,
    HESITATION_VARIANTS,
    LOTFI_MARKER_COUNT,
    THOUGHT_END,
    THOUGHT_START,
    apply_logit_bias,
    build_hesitation_logit_bias_from_token_map,
    build_hesitation_token_map,
    hesitation_marker_variants,
    hesitation_penalty_token_ids,
    load_hesitation_token_map,
    parse_gemma4_thinking,
    validate_hesitation_token_map,
)
from objectives import FINAL_LOGIT_SOFTCAPPING, build_completion_mask
from quantization import compute_effective_bpw
from quantization.ste import TARGET_MODULES

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = REPO_ROOT / "manifests"
REFERENCE = REPO_ROOT / "reference"

with open(REPO_ROOT / "configs" / "edgethink" / "pilot.yaml", encoding="utf-8") as _handle:
    PILOT = yaml.safe_load(_handle)


def _load(name: str) -> dict:
    return json.loads((MANIFESTS / name).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


MODULE_MANIFEST = _load("gemma4_module_manifest.json")
TOKENIZER_CONTRACT = _load("gemma4_tokenizer_contract.json")
DEDUP_REPORT = _load("dedup_report.json")
SPLITS = _load("dataset_splits_sha256.json")
PREFIX = "model.language_model"


# ---------------------------------------------------------------------------
# Gemma 4 module manifest
# ---------------------------------------------------------------------------


def test_gemma4_module_manifest_matches_protocol_architecture():
    manifest = MODULE_MANIFEST
    summary, wrap, architecture = manifest["summary"], manifest["wrap"], manifest["architecture"]
    modules = manifest["modules"]

    assert manifest["model"]["model_id"] == "google/gemma-4-E4B-it"
    assert manifest["model"]["device"] == "meta"
    assert manifest["model"]["model_class"] == "Gemma4ForConditionalGeneration"
    assert len(manifest["model"]["revision"]) == 40

    # Every recorded check passed, with the values fixed in the protocol.
    verification = manifest["verification"]
    assert verification and all(entry["passed"] for entry in verification.values())
    observed = {name: entry["observed"] for name, entry in verification.items()}
    assert observed["num_hidden_layers"] == 42 == observed["num_decoder_layer_modules"]
    assert observed["hidden_size"] == 2560 and observed["vocab_size"] == 262144
    assert observed["embedding_shape"] == [262144, 2560]
    assert observed["final_logit_softcapping"] == 30.0 == FINAL_LOGIT_SOFTCAPPING
    assert observed["attention_k_eq_v"] is False
    assert observed["num_kv_shared_layers"] == 18
    assert observed["num_violations"] == 0 == observed["num_fused_projections"]
    assert observed["lm_head_tied_to_embedding"] is True
    for name in ("lm_head", "embed_tokens", "per_layer_embeddings", "vision_tower", "audio_tower", "decoder_norms"):
        assert observed[f"frozen_{name}"] is True

    # Scope and quantizer settings.
    assert manifest["group_size"] == 128 and (wrap["bits"], wrap["group_size"]) == (3, 128)
    assert manifest["allowed_target_prefixes"] == [PREFIX] == [architecture["text_decoder_prefix"]]
    assert manifest["target_modules"] == list(TARGET_MODULES)
    assert summary["violations"] == [] and summary["fused_projections"] == []
    assert summary["tied_groups"] == [["lm_head.weight", f"{PREFIX}.embed_tokens.weight"]]

    # Wrapped modules: 42 layers, of which the last 18 share keys and values.
    quantized = [entry for entry in modules if entry["quantized"]]
    assert len(quantized) == summary["num_quantized_modules"] == wrap["num_wrapped_modules"] == 258
    assert sorted(entry["path"] for entry in quantized) == sorted(wrap["wrapped_paths"])
    by_name = Counter(entry["path"].rsplit(".", 1)[-1] for entry in quantized)
    assert dict(by_name) == architecture["wrapped_modules_by_name"]
    assert by_name == {
        "q_proj": 42, "o_proj": 42, "gate_proj": 42, "up_proj": 42, "down_proj": 42, "k_proj": 24, "v_proj": 24,
    }
    assert architecture["kv_shared_layer_indices"] == list(range(24, 42))
    layers_with_kv = {int(e["path"].split(".")[3]) for e in quantized if e["path"].endswith(("k_proj", "v_proj"))}
    assert layers_with_kv == set(range(24))
    for entry in quantized:
        assert entry["path"].startswith(f"{PREFIX}.layers.")
        assert entry["class_name"] == "Linear" and entry["component"] == "decoder_linear"
        assert entry["group_divisible"] and entry["weight_shape"][1] % 128 == 0
        assert not entry["has_bias"] and entry["tied_with"] == [] and not entry["fused_projection"]
        assert entry["param_count"] == entry["weight_shape"][0] * entry["weight_shape"][1]
    assert architecture["wrapped_weight_shapes_layer_0"] == {
        "q_proj": [2048, 2560], "k_proj": [512, 2560], "v_proj": [512, 2560], "o_proj": [2560, 2048],
        "gate_proj": [10240, 2560], "up_proj": [10240, 2560], "down_proj": [2560, 10240],
    }

    # Nothing outside the text decoder is a target, including same-named encoder projections.
    by_path = {entry["path"]: entry for entry in modules}
    for entry in modules:
        assert entry["trainable"] == entry["quantized"]
        if entry["path"].startswith(("model.vision_tower", "model.audio_tower")):
            assert not entry["quantized"] and entry["component"] == "multimodal_frozen"
    assert by_path["lm_head"]["frozen_reason"] == "frozen_component:lm_head"
    assert by_path[f"{PREFIX}.embed_tokens"]["frozen_reason"] == "frozen_component:embed_tokens"
    assert by_path[f"{PREFIX}.embed_tokens_per_layer"]["quantized"] is False
    assert by_path[f"{PREFIX}.norm"]["frozen_reason"] == "frozen_component:norms"
    assert by_path[f"{PREFIX}.layers.0.per_layer_projection"]["quantized"] is False

    # Parameter totals.
    decoder_params = sum(entry["param_count"] for entry in quantized)
    assert decoder_params == summary["decoder_linear_params"] == wrap["num_trainable_params"] == 3_890_216_960
    assert summary["total_params"] == manifest["model"]["total_params"] == 7_941_100_832
    assert summary["total_params"] == (
        summary["decoder_linear_params"] + summary["text_frozen_params"] + summary["multimodal_frozen_params"]
    )
    report = compute_effective_bpw(
        summary["decoder_linear_params"], summary["text_frozen_params"], summary["multimodal_frozen_params"]
    )
    assert report["decoder_linear"]["bpw"] == 3.125
    assert report["decoder_linear"]["bpw"] < report["text_only"]["bpw"] < report["multimodal"]["bpw"] < 16


# ---------------------------------------------------------------------------
# Tokenizer contract
# ---------------------------------------------------------------------------


def test_gemma4_tokenizer_contract_matches_code_constants():
    contract = TOKENIZER_CONTRACT
    assert contract["model"] == {k: MODULE_MANIFEST["model"][k] for k in ("model_id", "revision", "files_sha256")}
    assert all(entry["passed"] for entry in contract["verification"].values())
    assert contract["vocab_size"] == 262144

    ids = {name: entry["id"] for name, entry in contract["special_tokens"].items()}
    tokens = {name: entry["token"] for name, entry in contract["special_tokens"].items()}
    assert (ids["pad_token"], ids["eos_token"], ids["bos_token"]) == (0, 1, 2)
    assert (tokens["eot_token"], ids["eot_token"]) == ("<turn|>", 106)
    assert (tokens["soc_token"], ids["soc_token"]) == ("<|channel>", 100)
    assert (tokens["eoc_token"], ids["eoc_token"]) == ("<channel|>", 101)
    assert (tokens["think_token"], ids["think_token"]) == ("<|think|>", 98)
    assert contract["pad_token_id"] == ids["pad_token"] and contract["bos_token_id"] == ids["bos_token"]

    # Stop tokens: the generation config adds the tool-response opener to the model config's list.
    assert contract["eos_token_ids"] == {"config.json": [1, 106], "generation_config.json": [1, 106, 50]}
    assert contract["stop_tokens"] == [
        {"id": 1, "token": "<eos>"}, {"id": 106, "token": "<turn|>"}, {"id": 50, "token": "<|tool_response>"},
    ]
    stop_ids = [entry["id"] for entry in contract["stop_tokens"]]
    assert contract["pad_token_id"] not in stop_ids

    # Thinking format used by the parser.
    thinking = contract["thinking"]
    assert thinking["thought_start"] == {"text": THOUGHT_START, "token_ids": [100, 45518, 107]}
    assert thinking["thought_end"] == {"text": THOUGHT_END, "token_ids": [101]}
    assert thinking["thought_start"]["token_ids"][0] == ids["soc_token"]
    assert thinking["thought_end"]["token_ids"] == [ids["eoc_token"]]

    # Trailing tokens stripped by the parser are real tokens of this tokenizer.
    trailing = [entry["token"] for entry in contract["trailing_special_tokens"]]
    assert sorted(trailing) == sorted(DEFAULT_TRAILING_SPECIAL_TOKENS)
    assert all(isinstance(entry["id"], int) for entry in contract["trailing_special_tokens"])
    assert {entry["token"] for entry in contract["stop_tokens"]} <= set(trailing)
    assert "<end_of_turn>" in contract["absent_tokens"]
    assert "<end_of_turn>" not in DEFAULT_TRAILING_SPECIAL_TOKENS
    for stop in contract["stop_tokens"]:
        parsed = parse_gemma4_thinking(f"{THOUGHT_START}work{THOUGHT_END}\\boxed{{7}}{stop['token']}")
        assert parsed.compliant and parsed.answer_text == "\\boxed{7}"

    # Standard evaluation sampling defaults of section 3.1.
    assert contract["generation_defaults"] == {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}

    # The real stop-token list drives the completion mask.
    input_ids = torch.tensor(
        [
            [2, 9, 9, 500, 501, 106, 1, 0],
            [2, 9, 9, 500, 50, 501, 1, 0],
            [2, 9, 9, 500, 501, 502, 1, 0],
        ]
    )
    mask = build_completion_mask(input_ids, torch.tensor([3, 3, 3]), stop_ids, contract["pad_token_id"])
    assert mask.sum(dim=1).tolist() == [3, 2, 4]


# ---------------------------------------------------------------------------
# Hesitation token map
# ---------------------------------------------------------------------------


def test_gemma4_hesitation_token_map_is_consistent():
    token_map = load_hesitation_token_map()
    assert GEMMA4_HESITATION_TOKENS_PATH == REPO_ROOT / "data" / "gemma4_hesitation_tokens.json"
    assert "2606.00206" in token_map["source"] and "Table 8" in token_map["source"]

    # Same tokenizer as the contract.
    info = token_map["tokenizer"]
    assert info["model_id"] == TOKENIZER_CONTRACT["model"]["model_id"]
    assert info["revision"] == TOKENIZER_CONTRACT["model"]["revision"]
    assert info["tokenizer_json_sha256"] == TOKENIZER_CONTRACT["model"]["files_sha256"]["tokenizer.json"]
    vocab = info["vocab_size"]
    assert vocab == TOKENIZER_CONTRACT["vocab_size"]

    # The 50 markers, verbatim and in order.
    entries = token_map["markers"]
    assert [entry["word"] for entry in entries] == list(DEFAULT_HESITATION_MARKERS)
    assert len(entries) == LOTFI_MARKER_COUNT == PILOT["lotfi_penalty_calibration"]["marker_count"] == 50
    assert entries[0]["marker"] == "_perhaps" and entries[3]["marker"] == "_Wait" and entries[-1]["marker"] == "_incorrect"
    for entry in entries:
        assert tuple(entry["variants"]) == HESITATION_VARIANTS
        assert entry["variants"]["leading_space"]["text"] == " " + entry["word"]
        for variant in entry["variants"].values():
            assert len(variant["tokens"]) == len(variant["token_ids"])
            assert all(0 <= token_id < vocab for token_id in variant["token_ids"])
        if entry["variants"]["leading_space"]["single_token"]:
            # A leading space is carried by the token itself.
            assert entry["variants"]["leading_space"]["tokens"] == ["▁" + entry["word"]]

    # Single-token proxies and multi-token phrases are kept apart.
    assert token_map["num_single_token_markers"] == 49 and token_map["num_multi_token_markers"] == 1
    assert [entry["marker"] for entry in token_map["multi_token_markers"]] == ["_recheck"]
    multi = token_map["multi_token_markers"][0]
    assert len(multi["token_ids"]) == 2 and multi["first_token_id"] == multi["token_ids"][0]

    verbatim = hesitation_penalty_token_ids(token_map)
    everything = hesitation_penalty_token_ids(token_map, "all_variants")
    assert len(verbatim) == 49 == len(set(verbatim)) and verbatim == sorted(verbatim)
    assert set(verbatim) < set(everything) and len(everything) == 141
    assert multi["first_token_id"] not in verbatim
    special_ids = {entry["id"] for entry in TOKENIZER_CONTRACT["special_tokens"].values()}
    special_ids |= set(TOKENIZER_CONTRACT["thinking"]["thought_start"]["token_ids"])
    assert not special_ids & set(everything)
    with pytest.raises(ValueError):
        hesitation_penalty_token_ids(token_map, "first_tokens")

    # Penalty: z'(v) = z(v) - lambda on the set, untouched elsewhere.
    bias = build_hesitation_logit_bias_from_token_map(token_map, -3.0)
    assert sorted(bias) == verbatim and set(bias.values()) == {-3.0}
    logits = torch.zeros(vocab)
    biased = apply_logit_bias(logits, bias)
    assert biased.sum().item() == -3.0 * 49 and biased[verbatim].eq(-3.0).all()
    with pytest.raises(ValueError):
        build_hesitation_logit_bias_from_token_map(token_map, 1.0)

    # Validation catches edits to any part of the file.
    def tampered(edit):
        broken = copy.deepcopy(token_map)
        edit(broken)
        return broken

    edits = (
        lambda m: m["markers"].pop(),
        lambda m: m["markers"][0].update(word="Perhaps"),
        lambda m: m["markers"][0]["variants"]["plain"].update(text=" perhaps"),
        lambda m: m["markers"][0]["variants"]["leading_space"]["token_ids"].append(5),
        lambda m: m["markers"][0]["variants"].pop("plain"),
        lambda m: m["penalty_token_ids"]["verbatim_leading_space"].pop(),
        lambda m: m["multi_token_markers"].clear(),
        lambda m: m.update(format_version=2),
    )
    for edit in edits:
        with pytest.raises(ValueError):
            validate_hesitation_token_map(tampered(edit))

    # The map is what build_hesitation_token_map returns for the stored encodings.
    stored = {
        variant["text"]: variant["token_ids"] for entry in entries for variant in entry["variants"].values()
    }
    rebuilt = build_hesitation_token_map(stored.__getitem__)
    for key in ("penalty_token_ids", "multi_token_markers", "num_single_token_markers", "num_multi_token_markers"):
        assert rebuilt[key] == token_map[key]
    assert hesitation_marker_variants("Wait") == {
        "leading_space": " Wait", "plain": "Wait", "leading_space_case_flipped": " wait", "plain_case_flipped": "wait",
    }
    with pytest.raises(ValueError):
        validate_hesitation_token_map(token_map, lambda text: [0])  # a different tokenizer

    # With the real tokenizer available locally, re-encode every variant.
    tokenizer_path = REFERENCE / "gemma4" / "tokenizer.json"
    if tokenizer_path.exists() and importlib.util.find_spec("tokenizers") is not None:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        assert _sha256(tokenizer_path) == info["tokenizer_json_sha256"]
        validate_hesitation_token_map(token_map, lambda text: tokenizer.encode(text, add_special_tokens=False).ids)
        thinking = TOKENIZER_CONTRACT["thinking"]
        assert tokenizer.encode(THOUGHT_START, add_special_tokens=False).ids == thinking["thought_start"]["token_ids"]
        for entry in TOKENIZER_CONTRACT["stop_tokens"]:
            assert tokenizer.token_to_id(entry["token"]) == entry["id"]


# ---------------------------------------------------------------------------
# Deduplication report and frozen splits
# ---------------------------------------------------------------------------


def test_dedup_report_and_split_manifest_are_consistent():
    report, splits = DEDUP_REPORT, SPLITS
    sealed_names = [SEALED_PRIMARY, SEALED_SECONDARY]
    assert DEV_MATH_SIZE == 150 and TRAIN_MATH_SIZE == 2500

    # Procedure and disclosure.
    assert report["disclosure"] == DEDUP_DISCLOSURE == splits["disclosure"]
    assert report["procedure"]["order"] == ["exact", "normalized", "fuzzy_13gram"]
    assert report["procedure"]["ngram_size"] == DEDUP_NGRAM_SIZE == splits["dedup_ngram_size"] == 13
    assert report["procedure"]["max_keep"] == DEV_MATH_SIZE + TRAIN_MATH_SIZE == report["num_kept"]
    assert splits["dedup_report"] == "manifests/dedup_report.json"

    # Sealed benchmarks.
    assert list(report["benchmarks"]) == sealed_names == list(splits["sealed_benchmarks"])
    assert report["benchmarks"][SEALED_PRIMARY]["num_prompts"] == 500
    assert report["benchmarks"][SEALED_SECONDARY]["num_prompts"] == 90
    assert splits["sealed_benchmarks"][SEALED_PRIMARY]["num_prompts"] == 500
    assert splits["sealed_benchmarks"][SEALED_SECONDARY]["sources"] == ["aime_2024", "aime_2025", "aime_2026"]
    assert report["sealed_sources"] == {name: splits["sealed_benchmarks"][name]["sources"] for name in sealed_names}

    # Removal counts agree between the list, the per-benchmark tables and the split manifest.
    removed = report["removed"]
    assert len(removed) == report["num_removed"] > 0
    counts = Counter((entry["matched"], entry["match_type"]) for entry in removed)
    for name in sealed_names:
        table = report["benchmarks"][name]
        assert table["total"] == sum(table[level] for level in report["procedure"]["order"]) > 0
        for level in report["procedure"]["order"]:
            assert counts[(name, level)] == table[level]
        assert splits["dedup_hit_counts"][name] == table
    internal = report["internal_duplicates"]
    assert internal == splits["dedup_hit_counts"]["internal_duplicates"]
    assert sum(counts[("internal", level)] for level in report["procedure"]["order"]) == internal["total"]
    considered = report["num_candidates"] - report["num_not_considered_after_max_keep"]
    assert considered == report["num_kept"] + report["num_removed"] == splits["dedup_hit_counts"]["num_candidates_considered"]

    # Candidate pool and pinned sources.
    pool = report["candidate_pool"]
    source = splits["sources"][splits["candidate_source"]]
    assert pool["source"] == splits["candidate_source"] and pool["num_rows"] == source["num_rows"]
    assert pool["num_rows"] - pool["num_dropped_empty"] == report["num_candidates"]
    assert pool["shuffle_seed"] == splits["shuffle_seed"]
    for entry in splits["sources"].values():
        assert len(entry["revision"]) == 40 and len(entry["sha256"]) == 64 and entry["num_rows"] > 0
    assert sum(splits["sources"][name]["num_rows"] for name in ("aime_2024", "aime_2025", "aime_2026")) == 90
    assert splits["sources"]["math500"]["num_rows"] == 500

    # Splits: sizes, disjointness, and no removed candidate inside a split.
    dev, train = splits["splits"]["dev_math"], splits["splits"]["train_math"]
    assert dev["num_prompts"] == len(dev["source_indices"]) == DEV_MATH_SIZE
    assert train["num_prompts"] == len(train["source_indices"]) == TRAIN_MATH_SIZE
    dev_ids, train_ids = set(dev["source_indices"]), set(train["source_indices"])
    assert len(dev_ids) == DEV_MATH_SIZE and len(train_ids) == TRAIN_MATH_SIZE and not dev_ids & train_ids
    assert all(0 <= index < source["num_rows"] for index in dev_ids | train_ids)
    assert not {entry["source_index"] for entry in removed} & (dev_ids | train_ids)
    for entry in (dev, train):
        assert len(entry["jsonl_sha256"]) == 64 and len(entry["prompt_set_sha256"]) == 64
    assert dev["jsonl_sha256"] != train["jsonl_sha256"]

    # Independent re-checks of the frozen splits found nothing.
    dev_check = report["split_checks"]["dev_math_vs_sealed"]
    train_check = report["split_checks"]["train_math_vs_sealed_and_dev_math"]
    assert dev_check["num_candidates"] == dev_check["num_kept"] == DEV_MATH_SIZE and dev_check["num_removed"] == 0
    assert train_check["num_candidates"] == train_check["num_kept"] == TRAIN_MATH_SIZE and train_check["num_removed"] == 0
    assert list(train_check["benchmarks"]) == [*sealed_names, "dev_math"]
    assert train_check["benchmarks"]["dev_math"] == {
        "num_prompts": DEV_MATH_SIZE, "exact": 0, "normalized": 0, "fuzzy_13gram": 0, "total": 0,
    }

    # With the split files available locally, their checksums match the manifest.
    split_dir = REFERENCE / "datasets" / "splits"
    if split_dir.exists():
        for name, entry in (("dev_math", dev), ("train_math", train)):
            path = split_dir / f"{name}.jsonl"
            assert _sha256(path) == entry["jsonl_sha256"] and path.stat().st_size == entry["jsonl_bytes"]
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert [record["source_index"] for record in records] == entry["source_indices"]
            assert all(set(record) == {"answer", "prompt", "source_index"} for record in records)
