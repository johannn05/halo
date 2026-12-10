"""CPU tests of the three-way scorer: the divergences against hand arithmetic, ties, chunking, the alignment of
scored positions with the hidden states that predict them, and the check of the snapped student's files."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from safetensors.torch import load_file, save_file  # noqa: E402
from torch import nn  # noqa: E402

from objectives.chunked_lm import apply_logit_softcapping  # noqa: E402
from quantization.mixed_precision import snap_checkpoint_by_kind  # noqa: E402
from quantization.ste import STEQuantizedLinear, snap_weight  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import launcher_common as common  # noqa: E402
import three_way_scorer as scorer  # noqa: E402

VOCAB, WIDTH = 64, 16
GRID = {"bits": common.QUANTIZER["bits"], "group_size": common.QUANTIZER["group_size"]}
TARGETS = ("model.language_model.layers.0.self_attn.q_proj", "model.language_model.layers.0.mlp.down_proj")


def _kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0)


def _js(p, q):
    mixture = [(a + b) / 2 for a, b in zip(p, q)]
    return 0.5 * _kl(p, mixture) + 0.5 * _kl(q, mixture)


def _padded(head: list[float]) -> list[float]:
    """A distribution over ``VOCAB`` tokens: ``head`` on the first ids, the rest of the mass spread evenly."""
    rest = (1.0 - sum(head)) / (VOCAB - len(head))
    return head + [rest] * (VOCAB - len(head))


def test_argmax_and_top_k_break_ties_towards_the_lowest_index():
    values = torch.tensor([[1.0, 3.0, 3.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0, 0.0], [5.0, 1.0, 1.0, 1.0, 5.0]])
    assert scorer.lowest_index_argmax(values).tolist() == [1, 0, 0]
    assert scorer.top_k_mask(values, 2).tolist() == [
        [False, True, True, False, False], [True, True, False, False, False], [True, False, False, False, True],
    ]  # fmt: skip
    assert scorer.top_k_mask(values, 3)[2].tolist() == [True, True, False, False, True]
    with pytest.raises(ValueError, match="k must lie"):
        scorer.top_k_mask(values, 6)
    with pytest.raises(ValueError, match="k must lie"):
        scorer.top_k_mask(values, 0)


def test_top_k_mask_is_a_stable_descending_sort_on_heavily_tied_values():
    generator = torch.Generator().manual_seed(3)
    values = torch.randint(0, 6, (40, 97), generator=generator).to(torch.float32)  # six levels: ties everywhere
    order = values.sort(dim=-1, descending=True, stable=True).indices
    for k in (1, 16, 32, 97):
        expected = torch.zeros_like(values, dtype=torch.bool).scatter_(1, order[:, :k], True)
        mask = scorer.top_k_mask(values, k)
        assert torch.equal(mask, expected)
        assert mask.sum(dim=-1).tolist() == [k] * 40
    assert torch.equal(scorer.lowest_index_argmax(values), order[:, 0])


def test_position_statistics_match_hand_arithmetic_in_nats():
    teacher = _padded([0.50, 0.20, 0.10])
    master = _padded([0.30, 0.40, 0.10])
    student = _padded([0.05, 0.60, 0.20])
    logits = [torch.tensor([p], dtype=torch.float64).log().to(torch.float32) for p in (teacher, master, student)]
    out = scorer.position_statistics(*logits, torch.tensor([2]))
    expected = {
        "kl_teacher_master": _kl(teacher, master),
        "js_master_student": _js(master, student),
        "kl_teacher_student": _kl(teacher, student),
        "js_teacher_student": _js(teacher, student),
        "entropy_teacher": -sum(p * math.log(p) for p in teacher),
        "entropy_master": -sum(p * math.log(p) for p in master),
        "entropy_student": -sum(p * math.log(p) for p in student),
        "logp_teacher_token": math.log(0.10),
        "logp_master_token": math.log(0.10),
        "logp_student_token": math.log(0.20),
        "logp_master_alt": math.log(0.40),  # the master's most likely token is id 1
        "logp_student_alt": math.log(0.60),
    }
    for key, value in expected.items():
        assert out[key].dtype == torch.float32
        assert float(out[key]) == pytest.approx(value, abs=2e-6), key
    assert [int(out[f"argmax_{name}"]) for name in scorer.MODELS] == [0, 1, 1]
    assert int(out["rank_teacher_token"]) == 2 and int(out["rank_student_token"]) == 1
    assert set(out) == set(scorer.FLOAT_FIELDS) | set(scorer.INT_FIELDS)


def test_divergences_are_zero_for_equal_models_and_js_is_capped_at_ln_two():
    generator = torch.Generator().manual_seed(0)
    same = torch.randn(5, VOCAB, generator=generator)
    out = scorer.position_statistics(same, same, same, torch.zeros(5, dtype=torch.int64))
    for key in ("kl_teacher_master", "js_master_student", "kl_teacher_student", "js_teacher_student"):
        assert float(out[key].abs().max()) == 0.0
    apart = torch.full((1, VOCAB), -200.0)
    first, second = apart.clone(), apart.clone()
    first[0, 0], second[0, 1] = 200.0, 200.0
    out = scorer.position_statistics(first, first, second, torch.tensor([0]))
    assert float(out["js_master_student"]) == pytest.approx(math.log(2.0), abs=1e-6)
    assert float(out["js_teacher_student"]) == pytest.approx(math.log(2.0), abs=1e-6)
    with pytest.raises(ValueError, match="not finite"):
        scorer.position_statistics(same, same.clone().index_fill_(1, torch.tensor([3]), float("nan")), same,
                                   torch.zeros(5, dtype=torch.int64))


def test_support_mass_is_the_true_probability_on_the_students_top_k_with_ties_to_the_lowest_ids():
    student = torch.zeros(1, VOCAB)
    student[0, 8:24] = 5.0  # the student's 16 most likely tokens; every other token ties
    teacher = torch.zeros(1, VOCAB)  # uniform: 1 / 64 on each token
    master = torch.zeros(1, VOCAB)
    master[0, 0] = 50.0  # all of its mass on token 0, outside the top 16 and inside the top 32 (lowest tied id)
    out = scorer.position_statistics(teacher, master, student, torch.tensor([0]))
    assert float(out["teacher_mass_top16"]) == pytest.approx(16 / VOCAB, abs=1e-6)
    assert float(out["teacher_mass_top32"]) == pytest.approx(32 / VOCAB, abs=1e-6)  # ids 8..23, then 0..7, 24..31
    assert float(out["master_mass_top16"]) == pytest.approx(0.0, abs=1e-6)
    assert float(out["master_mass_top32"]) == pytest.approx(1.0, abs=1e-6)
    share = 16 * math.exp(5.0) / (16 * math.exp(5.0) + 48)
    assert float(out["student_mass_top16"]) == pytest.approx(share, abs=1e-6)
    assert float(out["student_mass_top16"]) < float(out["student_mass_top32"]) < 1.0


class _Backbone(nn.Module):
    """Causal: the state at a position is its token's embedding plus the mean embedding of the prefix up to it."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(VOCAB, WIDTH, generator=torch.Generator().manual_seed(seed)))
        self.seen: list[int] = []

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        assert attention_mask is not None and bool(attention_mask.all()) and use_cache is False
        self.seen.append(int(input_ids.shape[1]))
        states = self.embed(input_ids)
        prefix_mean = states.cumsum(dim=1) / torch.arange(1, input_ids.shape[1] + 1).view(1, -1, 1)
        return SimpleNamespace(last_hidden_state=states + 0.5 * prefix_mean)


class _ToyLM(nn.Module):
    def __init__(self, seed: int, *, softcap=30.0, own_logits: str = "soft_capped", head_scale: float = 0.3) -> None:
        super().__init__()
        self.model = _Backbone(seed)
        self.lm_head = nn.Linear(WIDTH, VOCAB, bias=False)
        with torch.no_grad():
            head = torch.randn(VOCAB, WIDTH, generator=torch.Generator().manual_seed(seed + 100))
            self.lm_head.weight.copy_(head_scale * head)
        self.softcap, self.own_logits = softcap, own_logits
        self.config = SimpleNamespace(text_config=SimpleNamespace(final_logit_softcapping=softcap))

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.own_logits == "other_hidden":
            hidden = 2.0 * hidden
        logits = self.lm_head(hidden)
        capped = self.own_logits != "uncapped"
        return SimpleNamespace(logits=apply_logit_softcapping(logits, self.softcap) if capped else logits)


def _rows(count: int = 4, seed: int = 0) -> list[dict]:
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for index in range(count):
        length = 20 + 9 * index
        ids = torch.randint(0, VOCAB, (length,), generator=generator).tolist()
        spans = [[5, 9], [12, length]] if index % 2 else [[6, length - 3]]
        rows.append({"id": f"row-{index}", "input_ids": ids, "spans": spans})
    return rows


def _trace(name: str, model: _ToyLM, rows, positions) -> scorer.ModelTrace:
    with torch.inference_mode():
        hidden = [
            scorer.scored_hidden(model.model, row["input_ids"], spans, "cpu") for row, spans in zip(rows, positions)
        ]
    return scorer.ModelTrace(name, hidden, model.lm_head, model.softcap)


def _traces(rows):
    positions = [scorer.validate_row(row) for row in rows]
    tokens = [torch.tensor(row["input_ids"])[spans] for row, spans in zip(rows, positions)]
    models = [_ToyLM(seed) for seed in (1, 2, 3)]
    traces = [_trace(name, model, rows, positions) for name, model in zip(scorer.MODELS, models)]
    return models, positions, tokens, traces


def test_validate_row_lists_the_scored_positions_and_refuses_bad_spans():
    row = {"id": "r", "input_ids": list(range(10)), "spans": [[2, 4], [6, 10]]}
    assert scorer.validate_row(row).tolist() == [2, 3, 6, 7, 8, 9]
    for spans in ([[0, 3]], [[3, 3]], [[2, 11]], [[4, 6], [5, 8]], []):
        with pytest.raises(ValueError):
            scorer.validate_row({**row, "spans": spans})


def test_a_scored_position_reads_the_hidden_state_of_the_token_before_it():
    rows = _rows()
    models, positions, tokens, traces = _traces(rows)
    for row, spans, row_tokens, hidden in zip(rows, positions, tokens, traces[0].hidden):
        ids = torch.tensor([row["input_ids"]])
        full = models[0].model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0]
        assert torch.allclose(hidden, full[spans - 1], atol=1e-6)  # the state before the token, on the whole row
        assert row_tokens.tolist() == [row["input_ids"][position] for position in spans.tolist()]
    # Each row was read without the tokens after its last scored position.
    assert models[0].model.seen[: len(rows)] == [int(spans[-1]) for spans in positions]


def test_chunked_full_vocabulary_statistics_equal_the_unchunked_ones_on_the_same_logits():
    generator = torch.Generator().manual_seed(11)
    vocab, count = 4096, 23
    logits = [(2.0 * torch.randn(count, vocab, generator=generator)).to(torch.bfloat16) for _ in scorer.MODELS]
    tokens = torch.randint(0, vocab, (count,), generator=generator)
    whole = scorer.position_statistics(*logits, tokens)
    blocks = [
        scorer.position_statistics(*[tensor[start : start + 5] for tensor in logits], tokens[start : start + 5])
        for start in range(0, count, 5)
    ]
    for key in scorer.FLOAT_FIELDS:
        assert float((torch.cat([block[key] for block in blocks]) - whole[key]).abs().max()) <= 1e-6, key
    for key in scorer.INT_FIELDS:
        assert torch.equal(torch.cat([block[key] for block in blocks]), whole[key]), key
    # BF16 logits tie often: the argmax and the top-k supports above were decided by the lowest index.
    assert all(row.to(torch.float32).unique().numel() < vocab for row in logits[2])


def test_score_traces_equals_the_unchunked_float32_reference():
    rows = _rows()
    models, positions, tokens, traces = _traces(rows)
    chunked = scorer.score_traces(traces, tokens, chunk=7)
    whole = scorer.score_traces(traces, tokens, chunk=10_000)
    reference = []
    for row, spans in zip(rows, positions):
        ids = torch.tensor([row["input_ids"]])
        logits = [
            model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, spans - 1].detach() for model in models
        ]
        reference.append(scorer.position_statistics(*logits, torch.tensor(row["input_ids"])[spans]))
    total = sum(len(spans) for spans in positions)
    for key in scorer.FLOAT_FIELDS:
        direct = torch.cat([part[key] for part in reference])
        assert chunked[key].shape == (total,)
        # The head's float32 product rounds by block size; on the same logits the statistics are exact (above).
        assert float((chunked[key] - whole[key]).abs().max()) <= 1e-5, key
        assert float((chunked[key] - direct).abs().max()) <= 1e-5, key
    for key in scorer.INT_FIELDS:
        assert torch.equal(chunked[key], whole[key])
        assert torch.equal(chunked[key], torch.cat([part[key] for part in reference]))
    assert chunked["row"].tolist() == [index for index, spans in enumerate(positions) for _ in spans]
    assert chunked["position"].tolist() == [index for spans in positions for index in range(len(spans))]
    assert chunked["token"].tolist() == [int(token) for row_tokens in tokens for token in row_tokens]
    assert float(chunked["js_master_student"].min()) > 0.0 and float(chunked["js_master_student"].max()) <= math.log(2)


def test_score_traces_refuses_traces_out_of_order_or_short():
    rows = _rows(2)
    _, _, tokens, traces = _traces(rows)
    with pytest.raises(ValueError, match="in this order"):
        scorer.score_traces([traces[1], traces[0], traces[2]], tokens)
    traces[2].hidden.pop()
    with pytest.raises(ValueError, match="one hidden tensor per row"):
        scorer.score_traces(traces, tokens)


def test_forward_check_accepts_the_scored_path_only():
    ids = torch.randint(0, VOCAB, (1, 30), generator=torch.Generator().manual_seed(1))
    capped = _ToyLM(4, own_logits="soft_capped", head_scale=3.0)  # logits large enough for the cap to matter
    check = scorer.forward_check(capped, capped.model, capped.lm_head, capped.softcap, ids)
    assert check["the_models_own_logits_are"] == "soft_capped"
    differences = check["mean_absolute_difference_from_the_models_own_logits"]
    assert differences["soft_capped"] <= 1e-6 and differences["uncapped"] > scorer.FORWARD_CHECK_MAX_MEAN_DIFFERENCE
    # A model whose own logits carry no cap is scored without one, and says so.
    plain = _ToyLM(4, own_logits="uncapped", head_scale=3.0)
    assert scorer.forward_check(plain, plain.model, plain.lm_head, None, ids)["the_models_own_logits_are"] == (
        "uncapped"
    )
    # The same model scored with a cap would describe a distribution it does not sample from.
    with pytest.raises(RuntimeError, match="the soft_capped head output .* is not the model's own logits"):
        scorer.forward_check(plain, plain.model, plain.lm_head, plain.softcap, ids)
    with pytest.raises(RuntimeError, match="the uncapped head output"):
        scorer.forward_check(capped, capped.model, capped.lm_head, None, ids)


def test_forward_check_raises_when_the_head_does_not_read_these_hidden_states():
    model = _ToyLM(4, own_logits="other_hidden")
    ids = torch.randint(0, VOCAB, (1, 30), generator=torch.Generator().manual_seed(1))
    with pytest.raises(RuntimeError, match="is not the model's own logits"):
        scorer.forward_check(model, model.model, model.lm_head, model.softcap, ids)


def _bf16(shape, seed: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def _checkpoints(tmp_path: Path, seed: int = 0) -> tuple[Path, Path, list[str]]:
    """A toy master directory and its snap by ``snap_checkpoint_by_kind`` on the active grid."""
    master, student = tmp_path / f"master{seed}", tmp_path / f"student{seed}"
    master.mkdir()
    tensors = {f"{path}.weight": _bf16((8, 128), seed + index) for index, path in enumerate(TARGETS)}
    tensors["model.language_model.embed_tokens.weight"] = _bf16((VOCAB, 8), seed + 50)
    tensors["model.language_model.norm.weight"] = _bf16((8,), seed + 51)
    save_file(tensors, str(master / "model.safetensors"))
    (master / "config.json").write_text("{}", encoding="utf-8")
    snap_checkpoint_by_kind(master, student, TARGETS, {}, default_bits=GRID["bits"], group_size=GRID["group_size"])
    return master, student, [f"{path}.weight" for path in TARGETS]


def test_verify_snapped_files_accepts_the_snap_by_kind_checkpoint_and_the_export_operation(tmp_path):
    master, student, keys = _checkpoints(tmp_path)
    report = scorer.verify_snapped_files(master, student, keys, **GRID, teacher=master)
    assert report["decoder_linears_equal_to_snap_weight_of_the_master"] == 2
    assert report["other_tensors_identical_to_the_master"] == 2
    assert report["other_master_tensors_identical_to_the_teacher"] == 2
    assert report["master_decoder_linears_identical_to_the_teacher"] == 2  # the "teacher" here is the master itself
    # What export_w3_ptq.py writes for a layer is STEQuantizedLinear.snap_to_grid(): the same bytes.
    weights, snapped = load_file(str(master / "model.safetensors")), load_file(str(student / "model.safetensors"))
    layer = STEQuantizedLinear(weights[keys[0]].clone(), **GRID)
    assert torch.equal(layer.snap_to_grid().snapped_weight, snapped[keys[0]])
    assert not torch.equal(weights[keys[0]], snapped[keys[0]])
    other_master, other_student, _ = _checkpoints(tmp_path, seed=7)
    other = scorer.verify_snapped_files(other_master, other_student, keys, **GRID)
    assert other["student_decoder_linear_sha256"] != report["student_decoder_linear_sha256"]
    assert scorer.verify_snapped_files(master, student, keys, **GRID)["student_decoder_linear_sha256"] == (
        report["student_decoder_linear_sha256"]
    )


def test_verify_snapped_files_refuses_a_student_that_is_not_the_snap(tmp_path):
    master, student, keys = _checkpoints(tmp_path)
    good = load_file(str(student / "model.safetensors"))

    def rewrite(change) -> None:
        tensors = {key: value.clone() for key, value in good.items()}
        change(tensors)
        save_file(tensors, str(student / "model.safetensors"))

    rewrite(lambda tensors: tensors[keys[1]].__setitem__((0, 0), tensors[keys[1]][0, 0] + 1))
    with pytest.raises(ValueError, match="not what the snap"):
        scorer.verify_snapped_files(master, student, keys, **GRID)
    rewrite(lambda tensors: tensors["model.language_model.norm.weight"].mul_(2))
    with pytest.raises(ValueError, match="not what the snap"):
        scorer.verify_snapped_files(master, student, keys, **GRID)
    four_bit = snap_weight(load_file(str(master / "model.safetensors"))[keys[0]], 4, GRID["group_size"])
    rewrite(lambda tensors: tensors.__setitem__(keys[0], four_bit.snapped_weight))
    with pytest.raises(ValueError, match="not what the snap"):
        scorer.verify_snapped_files(master, student, keys, **GRID)
    rewrite(lambda tensors: None)
    with pytest.raises(ValueError, match="in no weight file"):
        scorer.verify_snapped_files(master, student, [*keys, "model.language_model.layers.9.mlp.up_proj.weight"],
                                    **GRID)
    (student / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="has no model.safetensors"):
        scorer.verify_snapped_files(master, student, keys, **GRID)


def test_the_cli_scores_three_checkpoints_and_writes_positions_and_a_report(tmp_path, monkeypatch):
    master, student, _ = _checkpoints(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"modules": [{"path": path, "quantized": True} for path in TARGETS]}), "utf-8")
    rows = _rows(3)
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    seeds = {str(master): 2, str(student): 3, "teacher-dir": 1}
    loaded = []

    def from_pretrained(path, attn_implementation=None, dtype=None):
        loaded.append((path, attn_implementation, dtype))
        return _ToyLM(seeds[path])

    monkeypatch.setattr(scorer.transformers.AutoConfig, "from_pretrained", lambda path: _ToyLM(0).config)
    monkeypatch.setattr(scorer.transformers.AutoModelForCausalLM, "from_pretrained", from_pretrained)
    checked = lambda *args, **kwargs: {"checked": [str(path) for path in args[:2]]}  # noqa: E731
    monkeypatch.setattr(scorer, "verify_snapped_files", checked)
    out = tmp_path / "out"
    code = scorer.main([
        "--teacher", "teacher-dir", "--master", str(master), "--student", str(student), "--rows", str(rows_file),
        "--out", str(out), "--chunk", "5", "--module-manifest", str(manifest), "--device", "cpu",
    ])  # fmt: skip
    assert code == 0
    paths = ("teacher-dir", str(master), str(student))
    assert loaded == [(path, scorer.TEXT_ATTENTION, torch.bfloat16) for path in paths]
    fields = torch.load(out / "positions.pt", weights_only=True)
    report = json.loads((out / "scorer_report.json").read_text(encoding="utf-8"))
    total = sum(end - start for row in rows for start, end in row["spans"])
    assert report["scored_positions"] == total == len(fields["row"])
    assert report["row_ids"] == [row["id"] for row in rows] and report["units"] == "nats"
    assert report["snap_check"] == {"checked": [str(master), str(student)]}
    assert set(report["models"]) == set(scorer.MODELS)
    assert report["models"]["student"]["forward_check"]["the_models_own_logits_are"] == "soft_capped"
    # The file equals a direct scoring of the same three toy models.
    _, positions, tokens, traces = _traces(rows)
    direct = scorer.score_traces(traces, tokens, chunk=5)
    for key in (*scorer.FLOAT_FIELDS, *scorer.INT_FIELDS, "row", "position", "token"):
        assert torch.equal(fields[key], direct[key]), key


def test_completion_rows_score_every_sampled_token_after_the_requests_prompt():
    requests = [{"id": "a", "prompt_ids": [2, 5, 6]}, {"id": "b", "prompt_ids": [2, 7]}]
    completions = [
        {"id": "b", "token_ids": [11, 12, 13, 1], "prompt_tokens": 2},
        {"id": "a", "token_ids": [8, 9], "prompt_tokens": 3},
    ]
    rows = scorer.completion_rows(requests, completions, set_name="counterfactual")
    assert rows == [
        {"id": "a", "set": "counterfactual", "group": "completion", "input_ids": [2, 5, 6, 8, 9], "spans": [[3, 5]]},
        {"id": "b", "set": "counterfactual", "group": "completion", "input_ids": [2, 7, 11, 12, 13, 1],
         "spans": [[2, 6]]},
    ]  # fmt: skip
    assert [scorer.validate_row(row).tolist() for row in rows] == [[3, 4], [2, 3, 4, 5]]
    with pytest.raises(ValueError, match="request a: the server read 4 prompt tokens, not 3"):
        scorer.completion_rows(requests, [completions[0], {**completions[1], "prompt_tokens": 4}], set_name="x")
    for broken in ({"id": "a", "error": "timeout"}, {"id": "a", "token_ids": [], "prompt_tokens": 3},
                   {"id": "c", "token_ids": [8], "prompt_tokens": 3}):  # fmt: skip
        with pytest.raises(ValueError, match="request a has no usable completion"):
            scorer.completion_rows(requests, [completions[0], broken], set_name="x")


def test_the_cli_scores_completions_as_it_scores_their_rows(tmp_path, monkeypatch):
    master, student, _ = _checkpoints(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"modules": [{"path": path, "quantized": True} for path in TARGETS]}), "utf-8")
    generator = torch.Generator().manual_seed(4)
    requests, completions = [], []
    for index in range(3):
        ids = torch.randint(0, VOCAB, (20 + index,), generator=generator).tolist()
        requests.append({"id": f"r{index}", "prompt_ids": ids[:6]})
        completions.append({"id": f"r{index}", "token_ids": ids[6:], "prompt_tokens": 6})
    rows = scorer.completion_rows(requests, completions, set_name="completions")

    def write(name: str, records: list[dict]) -> str:
        (tmp_path / name).write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return str(tmp_path / name)

    seeds = {str(master): 2, str(student): 3, "teacher-dir": 1}
    monkeypatch.setattr(scorer.transformers.AutoConfig, "from_pretrained", lambda path: _ToyLM(0).config)
    monkeypatch.setattr(
        scorer.transformers.AutoModelForCausalLM, "from_pretrained", lambda path, **_: _ToyLM(seeds[path])
    )
    monkeypatch.setattr(scorer, "verify_snapped_files", lambda *args, **kwargs: {})
    base = ["--teacher", "teacher-dir", "--master", str(master), "--student", str(student), "--chunk", "5",
            "--module-manifest", str(manifest), "--device", "cpu"]  # fmt: skip
    asked = ["--requests", write("requests.jsonl", requests), "--completions", write("completions.jsonl", completions)]
    assert scorer.main([*base, *asked, "--out", str(tmp_path / "from_completions")]) == 0
    assert scorer.main([*base, "--rows", write("rows.jsonl", rows), "--out", str(tmp_path / "from_rows")]) == 0
    first = torch.load(tmp_path / "from_completions" / "positions.pt", weights_only=True)
    second = torch.load(tmp_path / "from_rows" / "positions.pt", weights_only=True)
    assert set(first) == set(second) and all(torch.equal(first[key], second[key]) for key in first)
    assert first["token"].tolist() == [token for completion in completions for token in completion["token_ids"]]
    for wrong in (asked[:2], [*asked, "--rows", str(tmp_path / "rows.jsonl")], []):
        with pytest.raises(SystemExit):
            scorer.main([*base, *wrong, "--out", str(tmp_path / "refused")])
