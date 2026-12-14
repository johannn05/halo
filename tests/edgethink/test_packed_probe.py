"""The packed-inference probe's CPU side: what it leaves unquantized, its config groups, its prompts, the parity it
reports, what it reads from vLLM's log, and the packing of a toy pilot with a packer of compressed-tensors' layout."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import packed_probe as probe  # noqa: E402
from quantization import fixed_clip, mixed_precision  # noqa: E402

pytestmark = pytest.mark.cpu
MANIFEST = json.loads((REPO_ROOT / "manifests" / "gemma4_module_manifest.json").read_text(encoding="utf-8"))
PILOT_B1 = REPO_ROOT / "configs" / "edgethink" / "exploratory" / "pilot_b1_w4_attn_down_act.json"
DECODER = [module["path"] for module in MANIFEST["modules"] if module["quantized"]]


def test_the_ignore_list_names_every_other_linear_and_no_decoder_linear():
    ignore = probe.ignore_list(MANIFEST["modules"])
    assert len(ignore) == 762 and len(set(ignore)) == 762
    for path in DECODER:
        bare = path.removeprefix("model.")
        variants = {path, bare, "language_model.model." + bare.removeprefix("language_model.")}
        assert not variants & set(ignore), path
    assert {"lm_head", "model.lm_head", "language_model.lm_head"} <= set(ignore)
    assert {"model.language_model.embed_tokens", "language_model.model.embed_tokens_per_layer"} <= set(ignore)
    assert "audio_tower.layers.0.self_attn.q_proj.linear" in ignore      # a tower's q_proj is not a decoder layer


def _matching(config, path):
    groups = []
    for name, group in config["config_groups"].items():
        for target in group["targets"]:
            if target == "Linear" or (target.startswith("re:") and probe.re.match(target[3:], path)):
                groups.append(name)
    return groups


@pytest.mark.parametrize("representation", probe.REPRESENTATIONS)
def test_each_decoder_linear_falls_in_one_config_group_of_the_width_it_is_packed_in(representation):
    spec = fixed_clip.load_exploratory_quantizer(PILOT_B1)
    config = probe.quantization_config(representation, spec, DECODER, ["lm_head"])
    assert config["format"] == "pack-quantized" and config["ignore"] == ["lm_head"]
    widths = {}
    for path in DECODER:
        (group,) = _matching(config, path)
        widths[mixed_precision.module_kind(path)] = config["config_groups"][group]["weights"]["num_bits"]
        assert config["config_groups"][group]["weights"]["group_size"] == 64
        assert config["config_groups"][group]["weights"]["symmetric"] is True
    if representation == "w3_in_w4":
        assert len(config["config_groups"]) == 1 and set(widths.values()) == {4}
    else:
        assert len(config["config_groups"]) == 2
        assert widths == {"q_proj": 4, "k_proj": 4, "v_proj": 4, "o_proj": 4, "down_proj": 4,
                          "gate_proj": 3, "up_proj": 3}
    with pytest.raises(ValueError, match="unknown representation"):
        probe.layer_bits("w2", spec, DECODER[0])


def test_the_prompts_are_the_first_of_each_suite_in_the_frozen_order():
    requests = [json.loads(line) for line in
                (REPO_ROOT / "artifacts" / "generation" / "retention" / "requests.jsonl").read_text(encoding="utf-8")
                .splitlines()] if (REPO_ROOT / "artifacts" / "generation" / "retention").exists() else [
        {"id": f"{suite}::{i}", "prompt": "p", "seed": i} for suite in probe.SUITES for i in range(10)
    ]  # fmt: skip
    chosen = probe.probe_prompts(requests)
    assert len(chosen["parity"]) == 8 and len(chosen["throughput"]) == 32
    for suite in probe.SUITES:
        rows = [row["id"] for row in requests if row["id"].startswith(f"{suite}::")]
        assert [row["id"] for row in chosen["parity"] if row["id"].startswith(f"{suite}::")] == rows[:2]
        assert [row["id"] for row in chosen["throughput"] if row["id"].startswith(f"{suite}::")] == rows[:8]


def _record(row_id, shift=0.0, flip=False, greedy=(5, 6)):
    first = {"1": -0.1 - shift, "2": -2.0}
    if flip:
        first = {"1": -2.0, "2": -0.1}
    return {"id": row_id, "prompt_logprobs": [first, {"3": -0.5, "4": -1.5 + shift}],
            "greedy_token_ids": list(greedy), "greedy_logprobs": [{"5": -0.2}, {"6": -0.3 - shift}]}


def test_parity_counts_agreeing_top_tokens_and_the_difference_on_shared_tokens():
    same = probe.compare_logprobs([_record("a")], [_record("a")])
    assert same["top1_agreement"] == 1.0 and same["logprob_abs_difference"]["max"] == 0.0
    assert same["positions"] == 4 and same["same_greedy_continuation"] == 1
    moved = probe.compare_logprobs([_record("a"), _record("b")], [_record("a", shift=0.25), _record("b", flip=True)])
    assert moved["top1_agreement"] == pytest.approx(7 / 8)
    assert moved["logprob_abs_difference"]["max"] == pytest.approx(1.9)
    other = probe.compare_logprobs([_record("a")], [_record("a", greedy=(5, 7))])
    assert other["positions"] == 2 and other["same_greedy_continuation"] == 0  # a diverged continuation stops
    with pytest.raises(ValueError, match="not in the same order"):
        probe.compare_logprobs([_record("a")], [_record("b")])


def test_the_log_gives_the_kernel_the_memory_and_the_refusal():
    text = "\n".join([
        "INFO Using MarlinLinearKernel for CompressedTensorsWNA16",
        "INFO Model loading took 9.87 GiB memory and 41.2 seconds",
        "INFO Available KV cache memory: 61.50 GiB",
        "INFO GPU KV cache size: 1,234,567 tokens",
        "ValueError: Unsupported num_bits = 3. Supported num_bits = [4, 8]",
    ])  # fmt: skip
    facts = probe.log_facts(text)
    assert facts["kernels_named"] == ["MarlinLinearKernel"]
    assert (facts["weights_gib"], facts["kv_cache_gib"], facts["kv_cache_tokens"]) == (9.87, 61.5, 1234567)
    assert facts["error_lines"] == ["ValueError: Unsupported num_bits = 3. Supported num_bits = [4, 8]"]
    assert probe.log_facts("nothing")["weights_gib"] is None


def _pack(value, num_bits):
    """compressed-tensors' layout: codes offset to unsigned, ``32 // num_bits`` of them per word, low bits first."""
    factor = 32 // num_bits
    unsigned = value.to(torch.int64) + (1 << (num_bits - 1))
    unsigned = F.pad(unsigned, (0, (-value.shape[1]) % factor)).view(value.shape[0], -1, factor)
    words = (unsigned << (torch.arange(factor) * num_bits)).sum(dim=2)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def _unpack(words, num_bits, shape):
    factor, mask = 32 // num_bits, (1 << num_bits) - 1
    unsigned = (words.to(torch.int64).unsqueeze(-1) >> (torch.arange(factor) * num_bits)) & mask
    return (unsigned.view(shape[0], -1)[:, : shape[1]] - (1 << (num_bits - 1))).to(torch.int8)


def _toy_pilot(tmp_path, monkeypatch, refuse_three_bits=False):
    spec = importlib.util.spec_from_file_location("fixed_clip_cases", Path(__file__).with_name("test_fixed_clip.py"))
    cases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)
    reference = cases._calibrate(tmp_path, "w4_attn_down_act")
    manifest = tmp_path / "manifest.json"
    modules = [{"path": path, "quantized": True, "class_name": "Linear"} for path in reference["paths"]]
    modules.append({"path": "lm_head", "quantized": False, "class_name": "Linear"})
    manifest.write_text(json.dumps({"modules": modules}), encoding="utf-8")
    monkeypatch.setattr(probe, "MODULE_MANIFEST", manifest)

    def packer():
        def pack(value, num_bits):
            if refuse_three_bits and num_bits == 3:
                raise ValueError("Unsupported num_bits = 3")
            return _pack(value, num_bits)

        return pack, _unpack, "toy"

    monkeypatch.setattr(probe, "_packer", packer)
    (reference["snapped"] / "config.json").write_text(json.dumps({"model_type": "toy"}), encoding="utf-8")
    (reference["snapped"] / "tokenizer.json").write_text("{}", encoding="utf-8")
    return reference


def _pack_args(reference, tmp_path):
    return probe.argparse.Namespace(
        master=tmp_path / "w4_attn_down_act_stock", snapped=reference["snapped"],
        clip_factors=Path(reference["config"]["clip_factors"]["file"]), exploratory_quantizer=reference["config_path"],
        work=tmp_path / "work", out=tmp_path / "pack.json",
    )  # fmt: skip


def test_packing_a_toy_pilot_reproduces_its_snap_in_both_containers(tmp_path, monkeypatch):
    reference = _toy_pilot(tmp_path, monkeypatch)
    args = _pack_args(reference, tmp_path)
    assert probe.pack(args) == 0
    report = json.loads(args.out.read_text(encoding="utf-8"))
    layers = len(reference["paths"])
    assert report["checks"]["snap_equals_export"] == layers == 14
    assert report["share_of_weights_on_three_bit_levels"] == pytest.approx(131072 / 327680)  # gate, up: 2 blocks
    for name in probe.REPRESENTATIONS:
        entry = report["representations"][name]
        assert entry["refused_at_packing"] is None
        assert entry["unpacks_to_codes"] == entry["dequantizes_to_export"] == layers
        written = load_file(str(Path(entry["dir"]) / "model.safetensors"))
        assert not any(key.endswith(".weight") for key in written)
        assert written["layers.0.mlp.up_proj.weight_shape"].tolist() == [256, 128]
        config = json.loads((Path(entry["dir"]) / "config.json").read_text(encoding="utf-8"))
        assert config["model_type"] == "toy"
        assert config["quantization_config"]["ignore"] == ["language_model.lm_head", "lm_head", "model.lm_head"]
        assert (Path(entry["dir"]) / "tokenizer.json").exists()
    assert report["representations"]["w3_in_w4"]["storage_bits_per_weight"] == pytest.approx(4.25)
    three_bit_words = 2 * 2 * 256 * 13 * 32 / 327680     # 128 codes in 13 words of ten 3-bit codes
    four_bit_words = (327680 - 131072) * 4 / 327680
    assert report["representations"]["native_w3_w4"]["storage_bits_per_weight"] == pytest.approx(
        three_bit_words + four_bit_words + 0.25
    )
    assert report["numerical_bits_per_weight"] == pytest.approx(
        3 * report["share_of_weights_on_three_bit_levels"] + 4 * (1 - report["share_of_weights_on_three_bit_levels"])
        + 0.25
    )


def test_a_refused_width_is_recorded_and_an_export_off_the_snap_fails(tmp_path, monkeypatch):
    reference = _toy_pilot(tmp_path, monkeypatch, refuse_three_bits=True)
    args = _pack_args(reference, tmp_path)
    assert probe.pack(args) == 0
    report = json.loads(args.out.read_text(encoding="utf-8"))
    assert report["representations"]["native_w3_w4"] == {"refused_at_packing": "ValueError: Unsupported num_bits = 3"}
    assert report["representations"]["w3_in_w4"]["dequantizes_to_export"] == 14
    (export,) = sorted(reference["snapped"].glob("*.safetensors"))
    tensors = load_file(str(export))
    key = "layers.1.self_attn.v_proj.weight"
    tensors[key] = tensors[key].clone()
    tensors[key][0, 0] += 1.0
    save_file(tensors, str(export))
    args.work, args.out = tmp_path / "work2", tmp_path / "pack2.json"
    assert probe.pack(args) == 1
    report = json.loads(args.out.read_text(encoding="utf-8"))
    assert report["checks"]["snap_equals_export"] == 13
    assert report["representations"]["w3_in_w4"]["dequantizes_to_export"] == 13


def test_the_job_mounts_only_the_bucket_and_refuses_a_long_timeout():
    command = probe.job_command(bucket="u/b", run="b1_step600", flavor="rtx-pro-6000", timeout="40m", submit=False)
    assert "--namespace" not in command and command.count("-v") == 1
    assert command[command.index("-v") + 1] == "hf://buckets/u/b:/outputs"
    assert "packed_probe.py run --job /outputs/packed_probe/b1_step600/job.json" in command[-1]
    with pytest.raises(ValueError, match="two-hour limit"):
        probe.job_command(bucket="u/b", run="r", flavor="rtx-pro-6000", timeout="3h", submit=False)
