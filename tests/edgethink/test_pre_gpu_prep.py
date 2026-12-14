"""CPU tests for the pieces needed before the first GPU session.

Covers the ``meta``-device module manifest and decoder wrapping, the
per-device rounding generators of ``AdamWBF16``, completion masks with
several stop tokens, the sharded QAD teacher cache, and the evaluation
helpers for repetition rate, automatic abandonment labels and symbolic
answer matching.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from data import (
    CACHE_DTYPES,
    CACHE_MANIFEST_NAME,
    CACHE_STORAGE_FORMAT,
    TeacherCacheReader,
    TeacherCacheWriter,
    safetensors_available,
)
from evaluation import (
    AUTO_ABANDONMENT_LABEL_SOURCE,
    MATH_GRADER_BACKENDS,
    active_math_grader_backend,
    answers_match,
    compute_repetition_8gram_rate,
    detect_auto_abandonment_v1,
    detect_ngram_repetition,
    evaluate_warm_start_gate,
)
from objectives import build_completion_mask, check_qad_cache_coverage_gate
from quantization import (
    AdamWBF16,
    STEQuantizedLinear,
    build_module_manifest,
    derive_device_seed,
    ste_quantize,
    wrap_decoder_linears,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
with open(REPO_ROOT / "configs" / "edgethink" / "protocol.yaml", encoding="utf-8") as _handle:
    PROTOCOL = yaml.safe_load(_handle)

HIDDEN = 128
VOCAB = 50
TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


# ---------------------------------------------------------------------------
# Toy multimodal + decoder model
# ---------------------------------------------------------------------------


class _Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)


class _MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.up_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.down_proj = nn.Linear(2 * dim, dim, bias=True)


class _Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.self_attn = _Attention(dim)
        self.mlp = _MLP(dim)
        self.input_layernorm = nn.LayerNorm(dim)
        self.post_attention_norm = nn.LayerNorm(dim)


class _Encoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.patch_embedding = nn.Linear(dim, dim)
        self.layers = nn.ModuleList([_Block(dim)])


class _Resampler(nn.Module):
    """Connector that reuses a target name outside the text decoder."""

    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)


class _LanguageModel(nn.Module):
    def __init__(self, dim, vocab):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.per_layer_embeddings = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([_Block(dim), _Block(dim)])
        self.norm = nn.LayerNorm(dim)


class _ToyMultimodal(nn.Module):
    def __init__(self, dim=HIDDEN, vocab=VOCAB):
        super().__init__()
        self.vision_tower = _Encoder(dim)
        self.audio_tower = _Encoder(dim)
        self.resampler = _Resampler(dim)
        self.language_model = _LanguageModel(dim, vocab)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.lm_head.weight = self.language_model.embed_tokens.weight


class _Fused(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = nn.Linear(128, 384, bias=False)
        self.gate_up_proj = nn.Linear(128, 512, bias=False)
        self.q_proj = nn.Linear(100, 128, bias=False)


def _meta_model() -> _ToyMultimodal:
    with torch.device("meta"):
        return _ToyMultimodal()


# ---------------------------------------------------------------------------
# 1. meta-device manifest and wrapping
# ---------------------------------------------------------------------------


def test_meta_device_manifest_and_decoder_wrapping(tmp_path):
    model = _meta_model()
    assert all(p.device.type == "meta" for p in model.parameters())
    # Every meta parameter reports the same null data pointer.
    assert {p.untyped_storage().data_ptr() for p in model.parameters()} == {0}

    manifest = build_module_manifest(model, group_size=128, allowed_target_prefixes=("language_model",))
    by_path = {entry["path"]: entry for entry in manifest["modules"]}
    summary = manifest["summary"]

    # Only the genuinely tied pair is reported; unrelated parameters do not collide.
    assert summary["tied_groups"] == [["language_model.embed_tokens.weight", "lm_head.weight"]]
    assert by_path["lm_head"]["tied_with"] == ["language_model.embed_tokens.weight"]
    assert by_path["language_model.embed_tokens"]["tied_with"] == ["lm_head.weight"]
    for path, entry in by_path.items():
        if path not in ("lm_head", "language_model.embed_tokens"):
            assert entry["tied_with"] == []
    assert summary["violations"] == []

    # The meta manifest equals the manifest of the same model with real weights.
    real_manifest = build_module_manifest(
        _ToyMultimodal(), group_size=128, allowed_target_prefixes=("language_model",)
    )
    assert real_manifest == manifest
    assert summary["total_params"] == sum(p.numel() for p in model.parameters())

    # Prefix restriction: the connector's q_proj is a target by name only.
    quantized = {path for path, entry in by_path.items() if entry["quantized"]}
    assert len(quantized) == 14 == summary["num_quantized_modules"]
    assert all(path.startswith("language_model.layers.") for path in quantized)
    assert by_path["resampler.q_proj"]["frozen_reason"] == "outside_allowed_target_prefixes"
    assert manifest["allowed_target_prefixes"] == ["language_model"]
    unrestricted = build_module_manifest(model, group_size=128)
    assert unrestricted["summary"]["num_quantized_modules"] == 15
    assert unrestricted["allowed_target_prefixes"] is None
    with pytest.raises(TypeError):
        build_module_manifest(model, allowed_target_prefixes="language_model")
    with pytest.raises(ValueError):
        build_module_manifest(model, allowed_target_prefixes=())

    # --- wrapping on meta ---
    masters_before = {path: model.get_submodule(path).weight for path in quantized}
    manifest_path = tmp_path / "manifests" / "module_manifest.json"
    wrapped_manifest = wrap_decoder_linears(
        model,
        bits=3,
        group_size=128,
        allowed_target_prefixes=("language_model", "model.language_model"),
        manifest_path=manifest_path,
    )
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == wrapped_manifest
    assert wrapped_manifest["wrap"]["num_wrapped_modules"] == 14
    assert set(wrapped_manifest["wrap"]["wrapped_paths"]) == quantized
    assert wrapped_manifest["wrap"]["num_trainable_params"] == summary["decoder_linear_params"]

    wrapped = {path: module for path, module in model.named_modules() if isinstance(module, STEQuantizedLinear)}
    assert set(wrapped) == quantized
    assert {path.rsplit(".", 1)[-1] for path in wrapped} == TARGETS
    for path, layer in wrapped.items():
        assert layer.weight is masters_before[path]  # adopted, not copied
        assert layer.weight.device.type == "meta"
        assert (layer.bits, layer.group_size) == (3, 128)
        assert layer.weight.requires_grad
        assert layer.bias is None or not layer.bias.requires_grad

    # Everything that is not a decoder master weight is frozen.
    master_ids = {id(layer.weight) for layer in wrapped.values()}
    for name, param in model.named_parameters():
        assert param.requires_grad == (id(param) in master_ids), name
    frozen_prefixes = (
        "vision_tower", "audio_tower", "resampler", "lm_head",
        "language_model.embed_tokens", "language_model.per_layer_embeddings", "language_model.norm",
    )
    frozen = [name for name, p in model.named_parameters() if name.startswith(frozen_prefixes)]
    assert frozen and all(not model.get_parameter(name).requires_grad for name in frozen)
    for block in model.language_model.layers:
        assert not block.input_layernorm.weight.requires_grad
        assert not block.post_attention_norm.bias.requires_grad
    assert isinstance(model.vision_tower.layers[0].self_attn.q_proj, nn.Linear)
    assert isinstance(model.resampler.q_proj, nn.Linear)
    assert model.lm_head.weight is model.language_model.embed_tokens.weight
    assert not model.lm_head.weight.requires_grad

    # A second pass finds nothing left to wrap.
    with pytest.raises(ValueError, match="no quantization target"):
        wrap_decoder_linears(model, allowed_target_prefixes=("language_model",))
    # A prefix must match whole path components.
    with pytest.raises(ValueError, match="no quantization target"):
        wrap_decoder_linears(_meta_model(), allowed_target_prefixes=("language",))

    # --- wrapping with real weights: the forward runs through the quantizer ---
    torch.manual_seed(0)
    real = _ToyMultimodal()
    reference = real.language_model.layers[0].mlp.down_proj
    weight, bias = reference.weight, reference.bias
    wrap_decoder_linears(real, allowed_target_prefixes=("language_model",), freeze_non_targets=False)
    layer = real.language_model.layers[0].mlp.down_proj
    x = torch.randn(3, 2 * HIDDEN)
    assert torch.equal(layer(x), F.linear(x, ste_quantize(weight, 3, 128), bias))
    assert all(p.requires_grad for p in real.parameters())  # freeze_non_targets=False

    # --- violations: nothing is wrapped ---
    for device in ("cpu", "meta"):
        with torch.device(device):
            fused = _Fused()
        with pytest.raises(ValueError) as error:
            wrap_decoder_linears(fused)
        message = str(error.value)
        assert "3 violation(s)" in message
        assert "qkv_proj" in message and "gate_up_proj" in message and "in_features=100" in message
        assert all(type(module) is nn.Linear for module in fused.children())
        assert all(p.requires_grad for p in fused.parameters())

    with torch.device("meta"):
        tied = _Attention(HIDDEN)
        tied.k_proj.weight = tied.q_proj.weight
    with pytest.raises(ValueError, match="shares storage"):
        wrap_decoder_linears(tied)
    with pytest.raises(ValueError):
        wrap_decoder_linears(_meta_model(), bits=5)


# ---------------------------------------------------------------------------
# 2. Per-device rounding generators
# ---------------------------------------------------------------------------


def _run_steps(param, optimizer, grads):
    for grad in grads:
        param.grad = grad.clone()
        optimizer.step()


def test_adamw_bf16_per_device_generator_state_and_resume(tmp_path):
    # Seeds: the CPU stream keeps the base seed, other devices get their own.
    assert derive_device_seed(42, "cpu") == 42 == derive_device_seed(42, torch.device("cpu"))
    cuda_seeds = {derive_device_seed(42, f"cuda:{i}") for i in range(8)}
    assert len(cuda_seeds) == 8 and 42 not in cuda_seeds
    assert derive_device_seed(42, "cuda:0") == derive_device_seed(42, "cuda:0")
    assert derive_device_seed(42, "cuda:0") != derive_device_seed(43, "cuda:0")
    assert all(0 <= seed < 2**63 for seed in cuda_seeds)

    torch.manual_seed(0)
    start = torch.randn(64, 128).to(torch.bfloat16)
    grads = [torch.randn(64, 128).to(torch.bfloat16) for _ in range(6)]

    param = nn.Parameter(start.clone())
    optimizer = AdamWBF16([param], lr=1e-4, seed=42)
    assert optimizer.rounding_generator is optimizer.rounding_generator_for("cpu")
    assert optimizer.rounding_generator is optimizer.rounding_generator_for(param.device)
    assert list(optimizer.rounding_generators) == ["cpu"]
    assert optimizer.rounding_generator.initial_seed() == 42

    _run_steps(param, optimizer, grads[:3])
    state = optimizer.state_dict()
    assert "rounding_generator_state" not in state
    assert state["rounding_seed"] == 42
    assert list(state["rounding_generator_states"]) == ["cpu"]
    cpu_state = state["rounding_generator_states"]["cpu"]
    assert cpu_state.dtype == torch.uint8 and cpu_state.device.type == "cpu"
    assert torch.equal(cpu_state, optimizer.rounding_generator.get_state())

    # Serialize without pickle-only types and continue the reference run.
    path = tmp_path / "optimizer.ckpt"
    torch.save({"optimizer": state, "param": param.detach().clone()}, path)
    _run_steps(param, optimizer, grads[3:])

    saved = torch.load(path, map_location="cpu", weights_only=True)
    resumed_param = nn.Parameter(saved["param"].clone())
    resumed = AdamWBF16([resumed_param], lr=1e-4, seed=7)
    resumed.load_state_dict(saved["optimizer"])
    assert resumed.state_dict()["rounding_seed"] == 42
    assert resumed.state[resumed_param]["exp_avg"].dtype == torch.float32
    _run_steps(resumed_param, resumed, grads[3:])
    assert torch.equal(resumed_param, param) and resumed_param.dtype == torch.bfloat16
    assert torch.equal(resumed.rounding_generator.get_state(), optimizer.rounding_generator.get_state())
    assert torch.equal(resumed.state[resumed_param]["exp_avg_sq"], optimizer.state[param]["exp_avg_sq"])

    # Without the generator state the continuation differs.
    other_param = nn.Parameter(saved["param"].clone())
    other = AdamWBF16([other_param], lr=1e-4, seed=7)
    broken = {k: v for k, v in saved["optimizer"].items()}
    broken["rounding_generator_states"] = {"cpu": torch.Generator().manual_seed(7).get_state()}
    other.load_state_dict(broken)
    _run_steps(other_param, other, grads[3:])
    assert not torch.equal(other_param, param)

    # A state written with the single CPU generator still loads.
    legacy = {k: v for k, v in saved["optimizer"].items() if not k.startswith("rounding_")}
    legacy["rounding_generator_state"] = cpu_state.clone()
    legacy_param = nn.Parameter(saved["param"].clone())
    legacy_optimizer = AdamWBF16([legacy_param], lr=1e-4, seed=42)
    legacy_optimizer.load_state_dict(legacy)
    _run_steps(legacy_param, legacy_optimizer, grads[3:])
    assert torch.equal(legacy_param, param)

    # Missing or empty generator state is refused.
    for bad in ({}, {"rounding_generator_states": {}}):
        stripped = {k: v for k, v in saved["optimizer"].items() if not k.startswith("rounding_")}
        with pytest.raises(ValueError):
            AdamWBF16([nn.Parameter(start.clone())]).load_state_dict({**stripped, **bad})

    # A user-supplied generator is the primary one and fixes the base seed.
    own = torch.Generator().manual_seed(123)
    custom = AdamWBF16([nn.Parameter(start.clone())], generator=own)
    assert custom.rounding_generator is own and custom.state_dict()["rounding_seed"] == 123

    if torch.cuda.is_available():
        gpu_param = nn.Parameter(start.clone().cuda())
        gpu_optimizer = AdamWBF16([gpu_param], lr=1e-4, seed=42)
        _run_steps(gpu_param, gpu_optimizer, [g.cuda() for g in grads[:3]])
        key = str(gpu_param.device)
        gpu_state = gpu_optimizer.state_dict()
        assert set(gpu_state["rounding_generator_states"]) == {"cpu", key}
        assert gpu_optimizer.rounding_generator_for(key).device.type == "cuda"
        _run_steps(gpu_param, gpu_optimizer, [g.cuda() for g in grads[3:]])
        again = nn.Parameter(start.clone().cuda())
        again_optimizer = AdamWBF16([again], lr=1e-4, seed=42)
        _run_steps(again, again_optimizer, [g.cuda() for g in grads[:3]])
        again_optimizer.load_state_dict(gpu_state)
        _run_steps(again, again_optimizer, [g.cuda() for g in grads[3:]])
        assert torch.equal(again, gpu_param)
    else:
        # A state naming a device this machine lacks fails before anything is restored.
        foreign = {k: v for k, v in saved["optimizer"].items()}
        foreign["rounding_generator_states"] = {"cpu": cpu_state, "cuda:0": cpu_state}
        victim_param = nn.Parameter(start.clone())
        victim = AdamWBF16([victim_param], lr=1e-4, seed=9)
        before = victim.rounding_generator.get_state()
        with pytest.raises(RuntimeError, match="cuda:0"):
            victim.load_state_dict(foreign)
        assert torch.equal(victim.rounding_generator.get_state(), before)
        assert victim.state_dict()["rounding_seed"] == 9 and len(victim.state) == 0


# ---------------------------------------------------------------------------
# 3. Completion mask with several stop tokens
# ---------------------------------------------------------------------------


def _reference_mask(input_ids, prompt_lengths, eos_ids, pad_id):
    batch, seq = input_ids.shape
    mask = torch.zeros(batch, seq - 1, dtype=torch.bool)
    for row in range(batch):
        for index in range(int(prompt_lengths[row]), seq):
            token = int(input_ids[row, index])
            if pad_id is not None and token == pad_id:
                break
            mask[row, index - 1] = True
            if token in eos_ids:
                break
    return mask


def test_build_completion_mask_with_multiple_stop_tokens():
    eos, end_of_turn, pad = 1, 106, 0
    input_ids = torch.tensor(
        [
            [2, 9, 9, 5, 6, 106, 7, 1, 0, 0],  # ends at end-of-turn; later <eos> ignored
            [2, 9, 9, 5, 6, 7, 1, 106, 0, 0],  # ends at <eos>
            [2, 106, 1, 5, 6, 7, 8, 9, 0, 0],  # stop tokens in the prompt, truncated completion
            [2, 9, 9, 106, 5, 6, 7, 8, 9, 3],  # completion starts with a stop token
            [2, 9, 9, 5, 6, 7, 8, 9, 3, 4],  # no stop token, no padding
        ]
    )
    prompt_lengths = torch.tensor([3, 3, 3, 3, 3])
    mask = build_completion_mask(input_ids, prompt_lengths, [eos, end_of_turn], pad)
    assert mask.dtype == torch.bool and mask.shape == (5, 9)
    assert torch.equal(mask, _reference_mask(input_ids, prompt_lengths, {eos, end_of_turn}, pad))
    assert mask.sum(dim=1).tolist() == [3, 4, 5, 1, 7]
    # The stop token itself is active; everything after it is not.
    assert mask[0, 4] and not mask[0, 5:].any()
    assert torch.equal(mask, build_completion_mask(input_ids, prompt_lengths, (end_of_turn, eos), pad))

    # A single id, alone or in a list, reproduces the single-stop-token mask.
    single = build_completion_mask(input_ids, prompt_lengths, eos, pad)
    assert torch.equal(single, build_completion_mask(input_ids, prompt_lengths, [eos], pad))
    assert torch.equal(single, _reference_mask(input_ids, prompt_lengths, {eos}, pad))
    assert single.sum(dim=1).tolist() == [5, 4, 5, 7, 7]
    assert not torch.equal(single, mask)

    # Random sequences against the reference loop.
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 8, (64, 24), generator=gen)
    ids[:, 0] = 7
    lengths = torch.randint(1, 25, (64,), generator=gen)
    for stops in ([1], [1, 2], [1, 2, 3]):
        got = build_completion_mask(ids, lengths, stops, pad)
        assert torch.equal(got, _reference_mask(ids, lengths, set(stops), pad))

    with pytest.raises(ValueError, match="pad_token_id"):
        build_completion_mask(input_ids, prompt_lengths, [eos, pad], pad)
    with pytest.raises(ValueError, match="pad_token_id"):
        build_completion_mask(input_ids, prompt_lengths, pad, pad)
    with pytest.raises(ValueError, match="at least one"):
        build_completion_mask(input_ids, prompt_lengths, [], pad)
    for bad in ("106", None, 1.0, True):
        with pytest.raises(TypeError):
            build_completion_mask(input_ids, prompt_lengths, bad, pad)


# ---------------------------------------------------------------------------
# 4. Sharded teacher cache
# ---------------------------------------------------------------------------

CACHE_VOCAB = 300
CACHE_EOS = 1


def _teacher_trace(seq_len, prompt_len, sharpness, gen, top_k=64):
    token_ids = torch.randint(2, CACHE_VOCAB, (seq_len,), generator=gen)
    token_ids[-1] = CACHE_EOS
    mask = build_completion_mask(token_ids.unsqueeze(0), torch.tensor([prompt_len]), CACHE_EOS)[0]
    log_probs = F.log_softmax(sharpness * torch.randn(seq_len - 1, CACHE_VOCAB, generator=gen), dim=-1)
    probs = log_probs.exp()
    topk = log_probs.topk(top_k, dim=-1)
    return {
        "token_ids": token_ids,
        "prompt_len": prompt_len,
        "completion_mask": mask,
        "teacher_entropy": -(probs * log_probs).sum(dim=-1),
        "topk_logprobs": topk.values,
        "topk_indices": topk.indices,
    }


def _build_cache(cache_dir, storage, sharpness, num_traces=7, traces_per_shard=3, **kwargs):
    gen = torch.Generator().manual_seed(0)
    traces = [_teacher_trace(12 + 5 * i, 3 + i, sharpness, gen) for i in range(num_traces)]
    with TeacherCacheWriter(cache_dir, traces_per_shard=traces_per_shard, storage=storage, **kwargs) as writer:
        for index, trace in enumerate(traces):
            assert writer.add_trace(**trace) == index
    return traces


_STORAGES = [
    pytest.param(
        "safetensors",
        marks=pytest.mark.skipif(not safetensors_available(), reason="safetensors is not installed"),
    ),
    "npy",
]


@pytest.mark.parametrize("storage", _STORAGES)
def test_teacher_cache_round_trip_checksums_and_coverage_gate(tmp_path, storage, record_metric):
    qad = PROTOCOL["qad_cache"]
    assert CACHE_STORAGE_FORMAT == qad["storage_format"]
    assert {name: str(dtype) for name, dtype in CACHE_DTYPES.items()} == {
        "token_ids": "torch.int32",
        "completion_mask": "torch.uint8",
        "teacher_entropy": "torch.float32",
        "topk_logprobs": "torch.float16",
        "topk_indices": "torch.int32",
        "topk_mass": "torch.float32",
    }

    cache_dir = tmp_path / "peaked"
    traces = _build_cache(cache_dir, storage, sharpness=6.0, metadata={"teacher": "toy", "split": "dev_math"})
    reader = TeacherCacheReader(cache_dir)
    manifest = json.loads((cache_dir / CACHE_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest == reader.manifest

    # --- manifest ---
    total_tokens = sum(t["token_ids"].numel() for t in traces)
    total_active = sum(int(t["completion_mask"].sum()) for t in traces)
    assert manifest["top_k"] == qad["default_top_k"] == reader.top_k == 64
    assert manifest["storage"] == storage == reader.storage
    assert manifest["total_traces"] == len(reader) == 7
    assert manifest["total_tokens"] == total_tokens
    assert manifest["total_prediction_positions"] == total_tokens - 7
    assert manifest["total_active_tokens"] == total_active == reader.total_active_tokens
    assert manifest["metadata"] == {"teacher": "toy", "split": "dev_math"}
    assert [s["num_traces"] for s in manifest["shards"]] == [3, 3, 1]
    assert [t["shard_idx"] for t in manifest["traces"]] == [0, 0, 0, 1, 1, 1, 2]
    for entry, trace in zip(manifest["traces"], traces):
        assert set(entry) == {"shard_idx", "start_pos", "pred_start", "seq_len", "prompt_len"}
        assert entry["seq_len"] == trace["token_ids"].numel() and entry["prompt_len"] == trace["prompt_len"]
    assert manifest["traces"][1]["start_pos"] == 12 and manifest["traces"][1]["pred_start"] == 11
    assert manifest["traces"][3]["start_pos"] == 0

    # --- files: binary arrays plus one JSON manifest, nothing pickled ---
    files = [p for p in cache_dir.rglob("*") if p.is_file()]
    suffix = ".safetensors" if storage == "safetensors" else ".npy"
    assert {p.suffix for p in files} == {suffix, ".json"}
    assert len(files) == 1 + (3 if storage == "safetensors" else 3 * 6)
    listed = [name for shard in manifest["shards"] for name in shard["files"]]
    assert sorted(listed) == sorted(p.relative_to(cache_dir).as_posix() for p in files if p.suffix == suffix)
    for shard in manifest["shards"]:
        assert all(len(digest) == 64 for digest in shard["files"].values())
    if storage == "npy":
        for path in files:
            if path.suffix == ".npy":
                np.load(path, allow_pickle=False)

    # --- random access, exact dtypes and values ---
    for index in (6, 0, 4, 2, 5, 1, 3):
        got, want = reader.get_trace(index), traces[index]
        for name, dtype in CACHE_DTYPES.items():
            assert got[name].dtype == dtype, name
        seq_len = want["token_ids"].numel()
        assert got["seq_len"] == seq_len and got["prompt_len"] == want["prompt_len"]
        assert got["token_ids"].shape == (seq_len,)
        assert got["completion_mask"].shape == got["teacher_entropy"].shape == got["topk_mass"].shape == (seq_len - 1,)
        assert got["topk_logprobs"].shape == got["topk_indices"].shape == (seq_len - 1, 64)
        assert torch.equal(got["token_ids"], want["token_ids"].to(torch.int32))
        assert torch.equal(got["completion_mask"], want["completion_mask"].to(torch.uint8))
        assert torch.equal(got["teacher_entropy"], want["teacher_entropy"])
        assert torch.equal(got["topk_indices"], want["topk_indices"].to(torch.int32))
        assert torch.equal(got["topk_logprobs"], want["topk_logprobs"].to(torch.float16))
        # Mass is taken from the float32 log-probabilities, before the float16 cast.
        assert torch.equal(got["topk_mass"], want["topk_logprobs"].exp().sum(dim=-1))
    assert torch.equal(reader.get_trace(-1)["token_ids"], reader.get_trace(6)["token_ids"])
    with pytest.raises(IndexError):
        reader.get_trace(7)
    fp16_error = max(
        (reader.get_trace(i)["topk_logprobs"].float() - traces[i]["topk_logprobs"]).abs().max().item()
        for i in range(7)
    )
    assert fp16_error < 2e-2
    record_metric(f"teacher cache [{storage}] max |fp16 - fp32| top-64 log-prob", fp16_error)

    # --- coverage gate: passes on peaked teachers ---
    assert reader.verify_checksums() == {"ok": True, "num_files": len(listed), "mismatched": [], "missing": []}
    gate = reader.run_coverage_gate()
    pooled_mask = torch.cat([t["completion_mask"] for t in traces])
    direct = check_qad_cache_coverage_gate(
        torch.cat([t["teacher_entropy"] for t in traces]),
        torch.cat([t["topk_logprobs"].exp().sum(dim=-1) for t in traces]),
        pooled_mask,
    )
    assert {key: gate[key] for key in direct} == direct
    assert gate["passed"] and gate["p10_topk_mass"] >= qad["coverage_gate_p10_min_mass"] == gate["min_p10_mass"]
    assert gate["top_k"] == 64 and gate["num_traces"] == 7 and gate["num_active_tokens"] == total_active
    assert gate["fallback_top_k"] is None
    subset = reader.run_coverage_gate([0, 1])
    assert subset["num_traces"] == 2 and subset["num_active_tokens"] < total_active
    record_metric(f"teacher cache [{storage}] coverage gate p10 mass (peaked teacher)", gate["p10_topk_mass"])

    # --- coverage gate: fails on flat teachers and points to the fallback ---
    flat_dir = tmp_path / "flat"
    _build_cache(flat_dir, storage, sharpness=0.5)
    flat_gate = TeacherCacheReader(flat_dir).run_coverage_gate()
    assert not flat_gate["passed"] and flat_gate["fallback_required"]
    assert flat_gate["p10_topk_mass"] < 0.95 and flat_gate["fallback_top_k"] == qad["fallback_top_k"] == 128
    record_metric(f"teacher cache [{storage}] coverage gate p10 mass (flat teacher)", flat_gate["p10_topk_mass"])

    # --- tampering and missing files ---
    victim = cache_dir / listed[-1]
    payload = bytearray(victim.read_bytes())
    payload[-1] ^= 0x01
    victim.write_bytes(bytes(payload))
    with pytest.raises(ValueError, match="checksum"):
        reader.verify_checksums()
    report = reader.verify_checksums(strict=False)
    assert not report["ok"] and report["mismatched"] == [listed[-1]] and report["missing"] == []
    victim.unlink()
    report = reader.verify_checksums(strict=False)
    assert report["missing"] == [listed[-1]] and report["mismatched"] == []
    with pytest.raises(ValueError, match="missing"):
        TeacherCacheReader(cache_dir).verify_checksums()


def test_teacher_cache_writer_validation(tmp_path):
    gen = torch.Generator().manual_seed(1)
    trace = _teacher_trace(10, 3, 6.0, gen)

    with pytest.raises(ValueError, match="top_k"):
        TeacherCacheWriter(tmp_path / "bad_k", top_k=16)
    with pytest.raises(ValueError, match="storage"):
        TeacherCacheWriter(tmp_path / "bad_storage", storage="jsonl")

    writer = TeacherCacheWriter(tmp_path / "cache", storage="npy")
    for field, value in (
        ("prompt_len", 0),
        ("prompt_len", 11),
        ("completion_mask", trace["completion_mask"][:-1]),
        ("completion_mask", trace["completion_mask"].long() * 2),
        ("teacher_entropy", torch.full((9,), float("nan"))),
        ("topk_logprobs", trace["topk_logprobs"][:, :16]),
        ("topk_logprobs", -trace["topk_logprobs"] + 1.0),
        ("topk_logprobs", torch.full((9, 64), -1e6)),  # overflows float16
        ("topk_indices", trace["topk_indices"] - CACHE_VOCAB),
        ("token_ids", trace["token_ids"].float()),
        ("token_ids", trace["token_ids"][:1]),
    ):
        with pytest.raises((ValueError, TypeError)):
            writer.add_trace(**{**trace, field: value})
    assert len(writer) == 0
    with pytest.raises(ValueError, match="empty"):
        writer.finalize()

    # An unfinished cache has no manifest and cannot be opened.
    writer.add_trace(**trace)
    with pytest.raises(FileNotFoundError):
        TeacherCacheReader(tmp_path / "cache")
    manifest = writer.finalize()
    assert manifest["total_traces"] == 1 and manifest["total_active_tokens"] == int(trace["completion_mask"].sum())
    with pytest.raises(RuntimeError):
        writer.add_trace(**trace)
    with pytest.raises(RuntimeError):
        writer.finalize()

    # An existing cache is not overwritten by accident.
    with pytest.raises(FileExistsError):
        TeacherCacheWriter(tmp_path / "cache", storage="npy")
    with pytest.raises(RuntimeError):
        with TeacherCacheWriter(tmp_path / "cache", storage="npy", overwrite=True) as replacement:
            replacement.add_trace(**trace)
            raise RuntimeError("scoring failed")
    with pytest.raises(FileNotFoundError):  # the failed rewrite left no manifest behind
        TeacherCacheReader(tmp_path / "cache")

    # The top-128 fallback uses the same layout.
    wide = _teacher_trace(10, 3, 6.0, gen, top_k=128)
    with TeacherCacheWriter(tmp_path / "wide", top_k=128, storage="npy") as fallback:
        fallback.add_trace(**wide)
    reader = TeacherCacheReader(tmp_path / "wide")
    assert reader.top_k == 128 and reader.get_trace(0)["topk_logprobs"].shape == (9, 128)
    with pytest.raises(ValueError):
        with TeacherCacheWriter(tmp_path / "mixed", storage="npy") as mixed:
            mixed.add_trace(**wide)  # top-128 rows into a top-64 cache

    # A manifest with other dtypes or another version is refused.
    path = tmp_path / "wide" / CACHE_MANIFEST_NAME
    original = json.loads(path.read_text(encoding="utf-8"))
    for key, value in (("format_version", 99), ("dtypes", {**original["dtypes"], "topk_logprobs": "float32"})):
        path.write_text(json.dumps({**original, key: value}), encoding="utf-8")
        with pytest.raises(ValueError):
            TeacherCacheReader(tmp_path / "wide")


# ---------------------------------------------------------------------------
# 5. Repetition rate, automatic abandonment labels, symbolic grading
# ---------------------------------------------------------------------------


def test_repetition_8gram_rate_definition():
    unique = list(range(40))
    looping = list(range(20)) + list(range(10)) * 3
    short = [5, 5, 5]
    stats = compute_repetition_8gram_rate([unique, looping, short, looping])
    assert stats["num_completions"] == 4 and stats["num_looping_completions"] == 2
    assert stats["repetition_8gram_rate"] == 0.5
    ratios = [detect_ngram_repetition(c).repeated_ngram_ratio for c in (unique, looping, short, looping)]
    assert stats["mean_repeated_ngram_ratio"] == pytest.approx(sum(ratios) / 4)
    assert 0.0 < stats["mean_repeated_ngram_ratio"] < stats["repetition_8gram_rate"]
    assert set(stats) == {
        "repetition_8gram_rate", "mean_repeated_ngram_ratio", "num_completions", "num_looping_completions",
    }

    # Strings are split on whitespace.
    text = compute_repetition_8gram_rate(["a b c d e f g h i j", "a b c d e f g h a b c d e f g h"])
    assert text["repetition_8gram_rate"] == 0.5

    # The rate is the quantity the warm-start gate compares against 0.40 (strict).
    def gate(rate):
        return evaluate_warm_start_gate(
            thinking_compliance=0.95, answer_extraction_rate=0.9, repetition_8gram_rate=rate,
            dev_accuracy=0.6, w3_ptq_dev_acc=0.2, bf16_dev_acc=0.8, budget_pct=5.0,
        )

    two_of_five = compute_repetition_8gram_rate([looping, looping, unique, unique, unique])
    assert two_of_five["repetition_8gram_rate"] == 0.4
    assert gate(two_of_five["repetition_8gram_rate"])["failed_criteria"] == ["repetition_8gram_rate"]
    one_of_five = compute_repetition_8gram_rate([looping, unique, unique, unique, unique])
    assert gate(one_of_five["repetition_8gram_rate"])["passed"]

    with pytest.raises(ValueError):
        compute_repetition_8gram_rate([])
    with pytest.raises(TypeError):
        compute_repetition_8gram_rate("a b c d e f g h")


def _completion(thought, answer="", closed=True):
    text = "<|channel>thought\n" + thought
    if closed:
        text += "<channel|>" + answer + "<turn|>"
    return text


def test_auto_abandonment_v1_labels():
    keys = {
        "label_source", "correct_intermediate_found", "answer_abandoned",
        "intermediate_candidates", "first_correct_char_idx", "final_answer_correct",
    }

    # Abandoned: the correct value is concluded in the thought, then given up.
    abandoned_text = _completion(
        "Adding the cases gives 12 + 30 = 42. So the answer is 42.\n"
        "Wait, maybe I double counted. Recounting, I get 40 instead.",
        "The answer is \\boxed{40}.",
    )
    abandoned = detect_auto_abandonment_v1(abandoned_text, "42")
    assert set(abandoned) == keys
    assert abandoned["label_source"] == AUTO_ABANDONMENT_LABEL_SOURCE == "auto_abandonment_v1"
    assert abandoned["correct_intermediate_found"] and abandoned["answer_abandoned"]
    assert not abandoned["final_answer_correct"]
    assert abandoned["intermediate_candidates"] == ["42"]
    index = abandoned["first_correct_char_idx"]
    assert abandoned_text[index : index + 2] == "42" and abandoned_text[:index].endswith("the answer is ")

    # Retained: the same conclusion is kept as the final answer.
    retained = detect_auto_abandonment_v1(
        _completion("Adding the cases gives 42. Thus the final answer is 42.", "\\boxed{42}"), "42"
    )
    assert retained["correct_intermediate_found"] and retained["final_answer_correct"]
    assert not retained["answer_abandoned"]

    # Productive correction: a wrong candidate is replaced by the correct one.
    corrected = detect_auto_abandonment_v1(
        _completion(
            "Therefore x = 6. Let me check: 6 does not satisfy the equation.\n"
            "Redoing the algebra, the result is $\\frac{1}{2}$.",
            "\\boxed{0.5}",
        ),
        "\\frac{1}{2}",
    )
    assert corrected["intermediate_candidates"] == ["6", "\\frac{1}{2}"]
    assert corrected["correct_intermediate_found"] and corrected["final_answer_correct"]
    assert not corrected["answer_abandoned"]

    # Never correct: wrong throughout is a plain failure, not an abandonment.
    wrong = detect_auto_abandonment_v1(_completion("Hence the total is 7.", "\\boxed{7}"), "42")
    assert wrong["intermediate_candidates"] == ["7"]
    assert not wrong["correct_intermediate_found"] and not wrong["answer_abandoned"]
    assert wrong["first_correct_char_idx"] is None and not wrong["final_answer_correct"]

    # Boxed candidates in the thought, a missing final answer, an unclosed thought.
    boxed = detect_auto_abandonment_v1(
        _completion("First try \\boxed{\\frac{3}{4}}. Hmm, or is it \\boxed{1}?", "I am not sure."), "0.75"
    )
    assert boxed["intermediate_candidates"] == ["\\frac{3}{4}", "1"]
    assert boxed["answer_abandoned"] and not boxed["final_answer_correct"]
    unclosed_text = _completion("So the answer is 42. But then again, and again, and again", closed=False)
    unclosed = detect_auto_abandonment_v1(unclosed_text, "42")
    assert unclosed["correct_intermediate_found"] and unclosed["answer_abandoned"]

    # Several clauses: each assignment is a candidate, in order of appearance.
    clauses = detect_auto_abandonment_v1(
        _completion("Thus, since a = 2, we get x = 0.5, which is small.", "\\boxed{2}"), "1/2"
    )
    assert clauses["intermediate_candidates"] == ["2", "0.5", "small"]
    assert clauses["correct_intermediate_found"] and clauses["answer_abandoned"]

    # Only the thought channel is scanned; the answer text is not a source of candidates.
    no_thought = detect_auto_abandonment_v1("So the answer is 42. \\boxed{41}", "42")
    assert no_thought["intermediate_candidates"] == [] and not no_thought["answer_abandoned"]
    answer_only = detect_auto_abandonment_v1(
        _completion("Let me compute.", "So the answer is 42, or rather \\boxed{41}"), "42"
    )
    assert answer_only["intermediate_candidates"] == [] and not answer_only["answer_abandoned"]
    assert not detect_auto_abandonment_v1(abandoned_text, None)["correct_intermediate_found"]


def test_answers_match_symbolic_equivalence():
    backend = active_math_grader_backend()
    assert backend in MATH_GRADER_BACKENDS

    # Decided by string and rational normalization under every backend.
    assert answers_match("\\frac{2}{4}", "0.5") and answers_match("\\dfrac{1}{2}", "1/2")
    assert answers_match("1,000", "1000") and answers_match("$-\\frac{3}{6}$", "-0.5")
    assert answers_match("x+1", "x + 1") and answers_match("(1, 2)", "(1,2)")
    assert not answers_match("3", "5") and not answers_match("1/2", "1/3")
    assert not answers_match(None, "1") and not answers_match("1", None)

    # The symbolic stage can be switched off.
    assert not answers_match("x+1", "1+x", symbolic=False)
    assert not answers_match("\\sqrt{8}", "2\\sqrt{2}", symbolic=False)

    if backend == "none":
        assert not answers_match("x+1", "1+x")
        return

    equivalent = [
        ("x+1", "1+x"),
        ("\\sqrt{8}", "2\\sqrt{2}"),
        ("\\frac{1}{\\sqrt{2}}", "\\frac{\\sqrt{2}}{2}"),
        ("\\frac{\\sqrt3}{2}", "\\frac{\\sqrt{3}}{2}"),
        ("2^{10}", "1024"),
        ("x^2-1", "(x-1)(x+1)"),
        ("0.5x", "\\frac{x}{2}"),
        ("2\\pi r", "2r\\pi"),
        ("\\sqrt[3]{8}", "2"),
        ("3\\cdot 4", "12"),
    ]
    different = [
        ("x+1", "x+2"),
        ("2\\pi", "6.28"),
        ("\\sqrt{8}", "3"),
        ("-x", "x"),
        ("1/x", "2/x"),
    ]
    for pred, gold in equivalent:
        assert answers_match(pred, gold), (pred, gold)
        assert answers_match(gold, pred), (gold, pred)
    for pred, gold in different:
        assert not answers_match(pred, gold), (pred, gold)

    if backend != "sympy":
        return

    # The SymPy grader fails closed on anything outside its grammar.
    fail_closed = [
        ("east", "seat"),  # words are not products of letters
        ("\\text{east}", "\\text{seat}"),
        ("1\\frac{1}{2}", "\\frac{1}{2}"),  # mixed number, not a product
        ("1\\frac{1}{2}", "\\frac{3}{2}"),
        ("(1,2)", "(2,1)"),
        ("x=5", "5"),
        ("9^{9^{9}}", "1"),
        ("9^{99999}", "1"),
        ("x^2^3", "x^8"),
        ("__import__('os').getcwd()", "1"),
        ("x" * 300, "x" * 300 + "+0"),
        ("1/0", "2/0"),
        ("\\theta", "\\alpha"),
    ]
    for pred, gold in fail_closed:
        assert not answers_match(pred, gold), (pred, gold)
    assert answers_match("\\sin(\\pi/2)", "1") and answers_match("e^{i\\pi}", "-1")
