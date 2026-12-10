"""CPU tests of the size audit: a packed checkpoint read from tensor headers written by hand, and this project's
grids from the module manifest. Nothing is fetched."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import precision_audit as audit  # noqa: E402

MANIFEST = json.loads((REPO_ROOT / "manifests" / "gemma4_module_manifest.json").read_text(encoding="utf-8"))
SWEEP = json.loads((REPO_ROOT / "configs" / "edgethink" / "snap_sweep.json").read_text(encoding="utf-8"))
DOWN, GATE = "model.language_model.layers.0.mlp.down_proj", "model.language_model.layers.0.per_layer_input_gate"


def _plain(shape, dtype="BF16"):
    elements = 1
    for size in shape:
        elements *= size
    return {"dtype": dtype, "shape": list(shape), "bytes": elements * audit.DTYPE_BITS[dtype] // 8}


def _packed(path, rows, columns, group_size=32, scale_dtype="BF16"):
    """The three tensors of a 4-bit packed linear ``[rows, columns]``: eight codes per int32 word."""
    return {
        f"{path}.weight_packed": _plain((rows, columns // 8), "I32"),
        f"{path}.weight_scale": _plain((rows, columns // group_size), scale_dtype),
        f"{path}.weight_shape": _plain((2,), "I64"),
    }


def _scheme(group_size=32, **weights):
    grid = {"num_bits": 4, "group_size": group_size, "symmetric": True, "type": "int", "strategy": "group"}
    return {
        "quant_method": "compressed-tensors", "format": "pack-quantized", "quantization_status": "compressed",
        "version": "0", "ignore": ["a", "b"],
        "config_groups": {"group_0": {"targets": ["Linear"], "weights": {**grid, **weights}}},
    }  # fmt: skip


def _toy_metadata():
    stock = {
        f"{DOWN}.weight": _plain((4, 64)),
        f"{GATE}.weight": _plain((2, 32)),
        "model.language_model.embed_tokens.weight": _plain((10, 4)),
        "model.language_model.layers.0.self_attn.k_norm.weight": _plain((6,)),
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight": _plain((3, 3)),
    }
    google = {
        **_packed(DOWN, 4, 64),
        **_packed(GATE, 2, 32),
        "model.language_model.embed_tokens.weight": _plain((10, 4)),
        "lm_head.weight": _plain((10, 4)),
        "model.language_model.layers.0.layer_scalar": _plain((1,)),
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight": _plain((3, 3)),
    }
    return {
        "google_w4": {
            "repo": "g/w4", "sha": "abc", "tensors": google, "config": {"quantization_config": _scheme()},
            "files": {"model.safetensors": sum(tensor["bytes"] for tensor in google.values()) + 100},
        },
        "stock": {
            "repo": "g/stock", "sha": "def", "tensors": stock, "config": {},
            "files": {"model.safetensors": sum(tensor["bytes"] for tensor in stock.values()) + 100},
        },
    }  # fmt: skip


def test_a_packed_linear_is_counted_as_the_weights_it_encodes_and_a_tied_head_once():
    google = _toy_metadata()["google_w4"]["tensors"]
    census = audit.checkpoint_census(google, group_size=32)
    down = census["packed_modules"][DOWN]
    assert down["shape"] == [4, 64] and down["params"] == 256 and down["code_bits"] == 4
    assert down["bits"] == 256 * 4 + 8 * 16 and down["bits"] / down["params"] == 4.5
    assert down["serialized_bytes"] == 128 + 16 + 16                         # words, scales, the stored shape
    assert census["plain"]["text"] == {"params": 41, "bits": 41 * 16}        # the embedding once, and a scalar
    assert census["plain"]["multimodal"] == {"params": 9, "bits": 144}
    assert census["tied_output_embedding_stored_twice_bytes"] == 80
    alone = {name: tensor for name, tensor in google.items() if "embed_tokens" not in name}
    assert audit.checkpoint_census(alone, group_size=32)["plain"]["text"]["params"] == 41   # the head's only copy
    with pytest.raises(ValueError, match="their group size is needed"):
        audit.checkpoint_census(google)
    ragged = {**google, f"{DOWN}.weight_packed": _plain((4, 7), "I32")}     # three bits and a remainder per weight
    with pytest.raises(ValueError, match="do not encode 256 weights"):
        audit.checkpoint_census(ragged, group_size=32)
    stock = audit.checkpoint_census(_toy_metadata()["stock"]["tensors"])
    assert stock["packed_modules"] == {} and stock["plain"]["text"]["params"] == 256 + 64 + 40 + 6


def test_the_audit_puts_the_packed_checkpoint_and_the_project_s_grids_on_one_denominator():
    manifest = {
        "modules": [
            {"path": DOWN, "param_count": 256, "quantized": True},
            {"path": GATE, "param_count": 64, "quantized": False},
        ],
        "summary": {"decoder_linear_params": 256, "text_frozen_params": 64 + 40, "multimodal_frozen_params": 9},
    }
    report = audit.build_audit(_toy_metadata(), manifest)
    assert list(report["rows"]) == ["BF16", audit.GOOGLE_W4_LABEL, *audit.PROJECT_GRIDS]
    google, active, bf16 = (report["rows"][label] for label in (audit.GOOGLE_W4_LABEL, audit.ACTIVE_GRID, "BF16"))
    assert google["quantized_modules"] == 2 and google["quantized_params"] == 320
    assert google["quantized_beyond_the_decoder_linears"] == {
        "modules": 1, "params": 64, "kinds": {"per_layer_input_gate": 1},
    }  # fmt: skip
    assert google["code_bits"] == [4] and google["scale_dtypes"] == ["BF16"]
    # The first scope is the project's decoder linears only, for both.
    assert google["decoder_linear"] == {"params": 256, "bpw": 4.5, "bytes": 144}
    assert active["decoder_linear"] == {"params": 256, "bpw": 3.25, "bytes": 104}
    assert google["decoder_linear_bytes_against_the_active_grid"] == 40 and bf16["decoder_linear"]["bpw"] == 16.0
    # The text model: the checkpoint packs the gate too, the project keeps it in BF16.
    assert google["text_only"]["bytes"] == (320 * 4 + 10 * 16 + 41 * 16) // 8
    assert active["text_only"]["bytes"] == 104 + (64 + 40) * 2
    assert google["multimodal"]["params"] == 320 + 41 + 9 and active["multimodal"]["params"] == 256 + 104 + 9
    assert report["google_w4_elements_beyond_the_manifest"] == {"decoder_linear": 0, "text_only": 1, "multimodal": 1}
    described = report["google_w4"]
    assert described["packed_shapes_are_the_stock_shapes"] and described["decoder_linears_all_packed"] == 1
    assert described["zero_points_stored"] is False and described["ignored_modules"] == 2
    assert described["stock_tensors_absent"] == {"n": 1, "kinds": {"k_norm": 1}}
    stored = report["serialized"]["google_w4"]
    assert stored["tied_output_embedding_stored_twice_bytes"] == 80
    assert stored["packed_linears_bytes"] == (128 + 16 + 16) + (32 + 4 + 16)
    table = audit.markdown(report).splitlines()
    assert table[3].startswith("| Google W4 QAT | 2 | 320 | 4.500 | 0.0 | +0.0 |") and len(table) == 2 + 9

    absent = {"path": "a.q_proj", "param_count": 64, "quantized": True}
    missing = {**manifest, "modules": [*manifest["modules"], absent]}
    with pytest.raises(ValueError, match="1 decoder linears are not packed"):
        audit.build_audit(_toy_metadata(), missing)


def test_the_project_s_rows_are_the_manifest_s_sizes_and_the_sweep_s_assignments():
    rows = audit.project_rows(MANIFEST["modules"], MANIFEST["summary"])
    bpw = {label: round(row["decoder_linear"]["bpw"], 3) for label, row in rows.items()}
    assert bpw == {
        "BF16": 16.0, "W3 g=128": 3.125, "W3 g=64": 3.25, "W3 g=32": 3.5, "w4_o_down": 3.599, "w4_attn_down": 3.684,
        "w4_mlp": 4.099, "W4 g=64": 4.25,
    }  # fmt: skip
    assert all(row["quantized_modules"] == 258 for label, row in rows.items() if label != "BF16")
    assert rows["BF16"]["multimodal"]["bytes"] == 2 * MANIFEST["summary"]["total_params"]
    assert rows["W3 g=64"]["multimodal"]["bytes"] < rows["W3 g=32"]["multimodal"]["bytes"] < rows["w4_o_down"][
        "multimodal"
    ]["bytes"]
    for label, variant in (("w4_o_down", "stock_w4_o_down"), ("w4_attn_down", "stock_w4_attn_down"),
                           ("w4_mlp", "stock_w4_mlp"), ("W4 g=64", "stock_w4_ptq_g64")):
        assert audit.PROJECT_GRIDS[label] == (SWEEP["variants"][variant]["bits"], 64), label


K_NORM = "model.language_model.layers.0.self_attn.k_norm.weight"
TOY_MANIFEST = {
    "modules": [
        {"path": DOWN, "param_count": 256, "quantized": True},
        {"path": GATE, "param_count": 64, "quantized": False},
    ],
    "summary": {"decoder_linear_params": 256, "text_frozen_params": 64 + 40, "multimodal_frozen_params": 9},
}


def _toy_group_64_checkpoint():
    """A checkpoint in three weight files that packs the decoder linear alone, at group size 64 with F16 scales."""
    shards = {
        "model-00001-of-00003.safetensors": {
            **_packed(DOWN, 4, 64, group_size=64, scale_dtype="F16"),
            f"{GATE}.weight": _plain((2, 32)),
        },
        "model-00002-of-00003.safetensors": {"model.language_model.embed_tokens.weight": _plain((10, 4))},
        "model-00003-of-00003.safetensors": {
            K_NORM: _plain((6,)),
            "model.language_model.layers.0.layer_scalar": _plain((1,)),
            "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight": _plain((3, 3)),
        },
    }
    files = {name: sum(tensor["bytes"] for tensor in tensors.values()) + 50 for name, tensors in shards.items()}
    return {
        "repo": "q/w4", "sha": "123", "tensors": audit.merge_shard_headers(shards),
        "files": {**files, "config.json": 7, "model.safetensors.index.json": 9},
        "card": {"license": "apache-2.0"}, "config": {"quantization_config": _scheme(64)},
    }  # fmt: skip


def test_weight_files_merge_into_one_table_and_a_tensor_held_twice_is_refused():
    first = {"a.weight": _plain((2, 2)), "b.weight": _plain((3,))}
    second = {"c.weight_packed": _plain((1, 4), "I32")}
    merged = audit.merge_shard_headers({"model-00002.safetensors": second, "model-00001.safetensors": first})
    assert list(merged) == ["a.weight", "b.weight", "c.weight_packed"] and merged["b.weight"]["bytes"] == 6
    with pytest.raises(ValueError, match="a.weight is in model-00001.safetensors and in model-00003.safetensors"):
        audit.merge_shard_headers({"model-00001.safetensors": first, "model-00003.safetensors": first})
    assert audit.weight_file_bytes({"x.safetensors": 5, "y.safetensors": 6, "config.json": 100}) == {
        "weight_files": 2, "model_safetensors_bytes": 11,
    }  # fmt: skip
    with pytest.raises(ValueError, match="holds no .safetensors file"):
        audit.weight_file_bytes({"config.json": 100})


def test_a_group_64_checkpoint_in_three_files_sits_beside_the_group_32_one_on_every_denominator():
    metadata = {**_toy_metadata(), "quasar_w4": _toy_group_64_checkpoint()}
    report = audit.build_audit(metadata, TOY_MANIFEST)
    assert list(report["rows"]) == ["BF16", audit.GOOGLE_W4_LABEL, audit.QUASAR_W4_LABEL, *audit.PROJECT_GRIDS]
    google, quasar, ours = (
        report["rows"][label] for label in (audit.GOOGLE_W4_LABEL, audit.QUASAR_W4_LABEL, "W4 g=64")
    )
    assert quasar["quantized_modules"] == 1 and quasar["quantized_params"] == 256
    assert quasar["code_bits"] == [4] and quasar["scale_dtypes"] == ["F16"]
    assert quasar["quantized_beyond_the_decoder_linears"] == {"modules": 0, "params": 0, "kinds": {}}
    # 258-linear scope: one 16-bit scale per 64 weights against one per 32, and this project's own W4 g=64.
    assert quasar["decoder_linear"] == {"params": 256, "bpw": 4.25, "bytes": 136}
    assert quasar["decoder_linear"] == ours["decoder_linear"] and google["decoder_linear"]["bpw"] == 4.5
    # Text scope: the gate stays in BF16 here and is packed in the group-32 checkpoint; the k_norm is kept here.
    assert quasar["text_only"]["params"] == 256 + 64 + 40 + 6 + 1
    assert quasar["text_only"]["bytes"] == 136 + (64 + 40 + 6 + 1) * 2
    assert google["text_only"]["params"] == 320 + 41
    assert quasar["multimodal"]["bytes"] == quasar["text_only"]["bytes"] + 18
    assert report["quasar_w4_elements_beyond_the_manifest"] == {"decoder_linear": 0, "text_only": 7, "multimodal": 7}
    described = report["quasar_w4"]
    assert described["weights"]["group_size"] == 64 and described["card"] == {"license": "apache-2.0"}
    assert described["packed_shapes_are_the_stock_shapes"] and described["decoder_linears_all_packed"] == 1
    assert described["stock_tensors_absent"] == {"n": 0, "kinds": {}}
    assert described["tensors_the_stock_file_lacks"] == {"n": 1, "kinds": {"layer_scalar": 1}}
    stored = report["serialized"]["quasar_w4"]
    tensor_bytes = (128 + 8 + 16) + 128 + 80 + 12 + 2 + 18
    assert stored["weight_files"] == 3 and stored["model_safetensors_bytes"] == tensor_bytes + 150
    assert stored["tensor_bytes"] == tensor_bytes and stored["headers_and_padding_bytes"] == 150
    assert stored["tied_output_embedding_stored_twice_bytes"] == 0 and stored["packed_linears_bytes"] == 152
    assert quasar["serialized_weight_file_bytes"] == tensor_bytes + 150
    assert "serialized_weight_file_bytes" not in ours
    table = audit.markdown(report).splitlines()
    assert table[4].startswith("| QUASAR W4 QAT g=64 | 1 | 256 | 4.250 | 0.0 | +0.0 |") and len(table) == 2 + 10
    assert table[4].endswith("| 0.0 |") and table[-1].endswith("|  |")   # a grid of ours has no file on the Hub


def test_the_group_size_of_the_configuration_is_checked_against_the_headers():
    wrong = _toy_group_64_checkpoint()
    wrong["config"] = {"quantization_config": _scheme(32)}          # the headers hold one scale per 64 weights
    with pytest.raises(ValueError, match=r"at group size 32 the headers hold \[8\] bits per code"):
        audit.build_audit({**_toy_metadata(), "quasar_w4": wrong}, TOY_MANIFEST)
    with pytest.raises(ValueError, match="holds none of"):
        audit.build_audit({"stock": _toy_metadata()["stock"]}, TOY_MANIFEST)


def test_a_scheme_the_audit_cannot_count_is_refused():
    assert audit.resolve_weight_scheme(_scheme(64))["group_size"] == 64
    twice = _scheme(64)
    twice["config_groups"]["group_1"] = dict(twice["config_groups"]["group_0"])
    assert audit.resolve_weight_scheme(twice)["num_bits"] == 4       # two groups on one grid are one scheme
    mixed = _scheme(64)
    mixed["config_groups"]["group_1"] = _scheme(32)["config_groups"]["group_0"]
    refused = [
        (mixed, "different grids"),
        (_scheme(symmetric=False), "weights must be"),
        (_scheme(strategy="channel"), "weights must be"),
        (_scheme(type="float"), "weights must be"),
        (_scheme(dynamic=True), "weights must be"),
        (_scheme(group_size=None), "are not counts"),
        ({**_scheme(), "format": "int-quantized"}, "pack-quantized checkpoints"),
        ({**_scheme(), "quant_method": "gptq"}, "pack-quantized checkpoints"),
        ({**_scheme(), "kv_cache_scheme": {"num_bits": 8}}, "KV cache"),
        ({**_scheme(), "config_groups": {}}, "no config group"),
    ]
    activations = _scheme()
    activations["config_groups"]["group_0"]["input_activations"] = {"num_bits": 8}
    for scheme, message in [*refused, (activations, "quantizes activations")]:
        with pytest.raises(ValueError, match=message):
            audit.resolve_weight_scheme(scheme)
    stored = {**_toy_metadata()["google_w4"]["tensors"], f"{DOWN}.weight_zero_point": _plain((4, 2), "I8")}
    with pytest.raises(ValueError, match="1 zero points are stored"):
        audit.checkpoint_census(stored, group_size=32)


def test_the_hub_checkpoints_are_pinned_to_full_commits():
    assert list(audit.HUB_CHECKPOINTS) == ["google_w4", "quasar_w4"]
    labels = [label for label, _, _ in audit.HUB_CHECKPOINTS.values()]
    assert labels == [audit.GOOGLE_W4_LABEL, audit.QUASAR_W4_LABEL] and not set(labels) & set(audit.PROJECT_GRIDS)
    for _, repo, revision in audit.HUB_CHECKPOINTS.values():
        assert repo.count("/") == 1 and len(revision) == 40 and set(revision) <= set("0123456789abcdef")
