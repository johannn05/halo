"""CPU tests of the activation-weighted calibration's inputs and probe: the input moments of the decoder linears,
the seeded draw of calibration and probe rows, and the summary of the teacher KL.

No checkpoint is loaded: the model is a toy decoder with modules at the manifest's paths, and the scorer's passes
are stand-ins.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from torch import nn  # noqa: E402

from quantization.mixed_precision import MOMENT_SUFFIX, load_channel_weights  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import activation_moments as moments  # noqa: E402
import calibration_rows as rows_module  # noqa: E402
import teacher_kl_probe as probe  # noqa: E402

VOCAB, WIDTH = 50, 8
LAYERS = "model.language_model.layers"
TARGETS = [f"{LAYERS}.{layer}.{kind}" for layer in (0, 1) for kind in ("self_attn.q_proj", "mlp.down_proj")]


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn, self.mlp = nn.Module(), nn.Module()
        self.self_attn.q_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.mlp.down_proj = nn.Linear(2 * WIDTH, WIDTH, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.self_attn.q_proj(hidden)
        return hidden + self.mlp.down_proj(torch.cat([hidden, hidden.square()], dim=-1))


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([_Layer(), _Layer()])
        self.grad_seen: list[bool] = []

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        self.grad_seen.append(torch.is_grad_enabled())
        hidden = self.embed(input_ids)
        for layer in self.language_model.layers:
            hidden = layer(hidden)
        return hidden


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(5)
        self.model = _Backbone()


def _expected_moments(toy: _Toy, id_rows) -> dict[str, torch.Tensor]:
    """The mean squared input of each target over all positions, from the toy's arithmetic written out."""
    inputs: dict[str, list[torch.Tensor]] = {path: [] for path in TARGETS}
    with torch.no_grad():
        for ids in id_rows:
            hidden = toy.model.embed.weight[torch.tensor(ids)]
            for index, layer in enumerate(toy.model.language_model.layers):
                inputs[f"{LAYERS}.{index}.self_attn.q_proj"].append(hidden)
                hidden = hidden + hidden @ layer.self_attn.q_proj.weight.T
                wide = torch.cat([hidden, hidden.square()], dim=-1)
                inputs[f"{LAYERS}.{index}.mlp.down_proj"].append(wide)
                hidden = hidden + wide @ layer.mlp.down_proj.weight.T
    return {path: torch.cat(parts).to(torch.float64).square().mean(dim=0) for path, parts in inputs.items()}


def _hooks(toy: _Toy) -> int:
    return sum(len(toy.get_submodule(path)._forward_pre_hooks) for path in TARGETS)


ID_ROWS = [[3, 1, 4], [1, 5, 9, 2, 6, 5, 3, 5, 8]]


def test_the_moments_are_the_mean_squared_input_over_every_position_of_every_row():
    toy = _Toy()

    def forward(ids):
        toy.model(input_ids=torch.tensor([ids]))

    collected, positions = moments.collect_second_moments(toy, TARGETS, ID_ROWS, forward)
    expected = _expected_moments(toy, ID_ROWS)
    assert positions == 12 and list(collected) == TARGETS
    for path in TARGETS:
        assert collected[path].dtype == torch.float64 and collected[path].shape == expected[path].shape
        assert torch.allclose(collected[path], expected[path], rtol=1e-6, atol=0.0), path
    # A position weighs the same in a short row as in a long one: this is not the mean of the rows' means.
    by_row = [_expected_moments(toy, [ids]) for ids in ID_ROWS]
    of_row_means = (by_row[0][TARGETS[0]] + by_row[1][TARGETS[0]]) / 2
    assert not torch.allclose(collected[TARGETS[0]], of_row_means, rtol=1e-3)
    assert toy.model.grad_seen == [False, False] and _hooks(toy) == 0


def test_a_bf16_input_is_squared_in_float32_and_a_batch_of_rows_counts_each_position():
    linear = nn.Module()
    linear.proj = nn.Linear(4, 2, bias=False).to(torch.bfloat16)
    batch = torch.tensor([[[0.1, -2.0, 0.0, 3.0], [1.5, 0.3, 0.0, -0.7]]] * 3, dtype=torch.bfloat16)  # 3 rows of 2
    collected, positions = moments.collect_second_moments(linear, ["proj"], [batch, batch[:1]], linear.proj)
    expected = batch[0].to(torch.float32).square().to(torch.float64).mean(dim=0)
    assert positions == 8 and torch.allclose(collected["proj"], expected, rtol=1e-12, atol=0.0)
    assert float(collected["proj"][2]) == 0.0  # a channel that never fires has a moment of exactly zero


def test_the_hooks_come_off_when_a_forward_raises_and_uneven_or_missing_positions_are_refused():
    toy = _Toy()

    def broken(ids):
        toy.model(input_ids=torch.tensor([ids]))
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        moments.collect_second_moments(toy, TARGETS, ID_ROWS, broken)
    assert _hooks(toy) == 0

    def twice(ids):
        hidden = toy.model(input_ids=torch.tensor([ids]))
        toy.get_submodule(TARGETS[0])(hidden)

    with pytest.raises(ValueError, match="3 modules saw fewer than the 24 positions of the others"):
        moments.collect_second_moments(toy, TARGETS, ID_ROWS, twice)
    with pytest.raises(ValueError, match="no module saw a position"):
        moments.collect_second_moments(toy, TARGETS, [], twice)
    with pytest.raises(ValueError, match="the model has no module model.language_model.layers.7.mlp.down_proj"):
        moments.collect_second_moments(toy, [*TARGETS, f"{LAYERS}.7.mlp.down_proj"], ID_ROWS, twice)
    assert _hooks(toy) == 0


def test_participation_is_one_for_even_groups_and_one_over_the_group_size_for_a_single_channel():
    even = torch.full((64,), 0.25)
    single = torch.zeros(64)
    single[[0, 32]] = 7.0
    assert moments.participation(even, 32) == 1.0
    assert moments.participation(single, 32) == pytest.approx(1 / 32)
    assert moments.participation(single, 64) == pytest.approx(2 / 64)
    assert moments.participation(torch.zeros(64), 32) == 1.0  # nothing to weigh: the search is unweighted there
    mixed = torch.cat([torch.full((32,), 2.0), single[:32]])
    assert moments.participation(mixed, 32) == pytest.approx((1 + 1 / 32) / 2)
    two_levels = torch.tensor([1.0, 3.0] * 16)
    assert moments.participation(two_levels, 32) == pytest.approx(64**2 / (32 * 160))


def test_the_description_counts_silent_channels_and_reports_only_group_sizes_that_divide():
    quiet = torch.ones(64)
    quiet[:3] = 0.0
    described = moments.describe_moments({
        f"{LAYERS}.0.self_attn.q_proj": torch.ones(64), f"{LAYERS}.1.self_attn.q_proj": quiet,
        f"{LAYERS}.0.mlp.down_proj": torch.tensor([1.0, 1.0, 4.0] * 32),
    })  # fmt: skip
    assert list(described) == ["q_proj", "down_proj"]
    q_proj, down_proj = described["q_proj"], described["down_proj"]
    assert (q_proj["layers"], q_proj["channels_per_layer"], q_proj["channels_never_active"]) == (2, [64], 3)
    assert set(q_proj["mean_participation_by_group_size"]) == {"32", "64"}
    assert q_proj["mean_participation_by_group_size"]["64"] == pytest.approx((1 + 61 / 64) / 2)
    assert (down_proj["layers"], down_proj["channels_per_layer"], down_proj["channels_never_active"]) == (1, [96], 0)
    assert set(down_proj["mean_participation_by_group_size"]) == {"32"}  # 96 channels are no whole groups of 64
    assert down_proj["mean_of_layer_medians"] == 1.0 and down_proj["mean_of_layer_max_over_median"] == 4.0


def test_saved_moments_are_what_the_snap_loads_and_a_bad_moment_is_refused(tmp_path):
    values = {path: torch.rand(8, dtype=torch.float64) for path in TARGETS}
    saved = moments.save_moments(values, tmp_path, {"rows": 2, "positions": 12})
    file = tmp_path / "activation_moments.safetensors"
    assert saved == {
        "file": file.name, "bytes": file.stat().st_size, "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
    }  # fmt: skip
    loaded = load_channel_weights(file, TARGETS)
    assert list(loaded) == TARGETS
    for path in TARGETS:
        assert loaded[path].dtype == torch.float32 and torch.equal(loaded[path], values[path].to(torch.float32))
    with pytest.raises(ValueError, match="holds no input moments of 1 decoder linears"):
        load_channel_weights(file, [*TARGETS, f"{LAYERS}.2.mlp.down_proj"])
    again = moments.save_moments(values, tmp_path / "again", {"positions": 12, "rows": 2})
    assert again["sha256"] == saved["sha256"]  # the same moments and description give the same bytes
    for bad in (float("nan"), float("inf"), -1e-3):
        broken = {**values, TARGETS[1]: torch.tensor([0.5, bad] + [0.0] * 6, dtype=torch.float64)}
        with pytest.raises(ValueError, match="negative or not finite"):
            moments.save_moments(broken, tmp_path / "bad", {})


def test_collect_reads_each_row_alone_through_the_backbone_and_reports_what_it_wrote(tmp_path, monkeypatch):
    toy, asked = _Toy(), {}
    rows_path, manifest = tmp_path / "rows.jsonl", tmp_path / "manifest.json"
    rows_path.write_text("".join(json.dumps({"id": f"r{i}", "input_ids": ids}) + "\n" for i, ids in
                                 enumerate(ID_ROWS)), encoding="utf-8")  # fmt: skip
    modules = [{"path": path, "quantized": True} for path in TARGETS] + [{"path": "model.embed", "quantized": False}]
    manifest.write_text(json.dumps({"modules": modules}), encoding="utf-8")

    def load(path, **options):
        asked.update(path=path, **options)
        return toy

    monkeypatch.setattr(moments.transformers.AutoConfig, "from_pretrained", lambda path: SimpleNamespace(path=path))
    monkeypatch.setattr(moments.transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(moments, "gemma4_attn_implementation", lambda config, text: {"text_config": text})
    assert moments.main([
        "--model", "stock", "--rows", str(rows_path), "--out", str(tmp_path / "out"), "--module-manifest",
        str(manifest), "--device", "cpu",
    ]) == 0  # fmt: skip
    assert asked == {"path": "stock", "attn_implementation": {"text_config": "sdpa"}, "dtype": torch.bfloat16}
    assert toy.model.grad_seen == [False, False] and not toy.training and _hooks(toy) == 0
    report = json.loads((tmp_path / "out" / "moments_report.json").read_text(encoding="utf-8"))
    file = tmp_path / "out" / "activation_moments.safetensors"
    assert (report["rows"], report["positions"], report["layers"]) == (2, 12, 4)
    assert report["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert report["rows_sha256"] == hashlib.sha256(rows_path.read_bytes()).hexdigest()
    assert report["peak_gpu_bytes"] is None and list(report["by_kind"]) == ["q_proj", "down_proj"]
    expected = _expected_moments(toy, ID_ROWS)
    loaded = load_channel_weights(file, TARGETS)
    for path in TARGETS:
        assert torch.allclose(loaded[path], expected[path].to(torch.float32), rtol=1e-5, atol=0.0), path
    assert sorted(key.removesuffix(MOMENT_SUFFIX) for key in loaded) == sorted(TARGETS)  # the embedding is no target


def test_whole_numbers_by_largest_remainder_sum_to_the_total_and_ties_go_to_the_earlier_key():
    assert rows_module.largest_remainder(rows_module.CALIBRATION_SHARES, 32) == {
        "math": 18, "general_qa": 7, "instruction_following": 4, "tool_calling": 3,
    }  # fmt: skip
    assert rows_module.largest_remainder({"a": 0.5, "b": 0.5}, 3) == {"a": 2, "b": 1}
    assert rows_module.largest_remainder({"a": 0.25, "b": 0.75}, 4) == {"a": 1, "b": 3}
    for total in range(1, 60):
        assert sum(rows_module.largest_remainder(rows_module.CALIBRATION_SHARES, total).values()) == total
    assert sum(rows_module.CALIBRATION_SHARES.values()) == pytest.approx(1.0)
    assert rows_module.CALIBRATION_SHARES == {
        "math": 0.55, "general_qa": 0.22, "instruction_following": 0.13, "tool_calling": 0.10,
    }  # fmt: skip


def _statistics(per_category: int = 60) -> list[dict]:
    lengths = {"math": 900, "general_qa": 400, "instruction_following": 250, "tool_calling": 150}
    statistics = []
    for category, length in lengths.items():
        for index in range(per_category):
            statistics.append({"id": f"{category}/{index:03d}", "category": category,
                               "rendered_tokens": length + 7 * (index % 11)})  # fmt: skip
    return statistics


def test_the_calibration_draw_is_seeded_stays_under_each_share_and_skips_copies_and_over_long_rows():
    statistics = _statistics()
    statistics += [
        {"id": "tool_calling/000#2", "category": "tool_calling", "rendered_tokens": 150},
        {"id": "math/long", "category": "math", "rendered_tokens": rows_module.TRAINER_MAX_LENGTH + 1},
    ]
    tokens = {row["id"]: row["rendered_tokens"] for row in statistics}
    shares, total = rows_module.CALIBRATION_SHARES, 20_000
    drawn = rows_module.draw_by_tokens(statistics, shares, total)
    assert drawn == rows_module.draw_by_tokens(list(reversed(statistics)), shares, total)  # the order read is no input
    assert drawn != rows_module.draw_by_tokens(statistics, shares, total, seed=1)
    assert list(drawn) == list(shares)
    for category, ids in drawn.items():
        taken = sum(tokens[row_id] for row_id in ids)
        assert 0.9 * shares[category] * total <= taken <= shares[category] * total, category
        assert ids == sorted(set(ids)) and all(row_id.startswith(f"{category}/") for row_id in ids)
        assert not any("#" in row_id or row_id.endswith("long") for row_id in ids)
    with pytest.raises(ValueError, match="math holds .* eligible rendered tokens toward a target of 550000"):
        rows_module.draw_by_tokens(statistics, shares, 1_000_000)


def test_the_probe_draw_takes_whole_rows_per_category_from_rows_the_trainer_can_read():
    categories = {row["id"]: row["category"] for row in _statistics(20)}
    tokens = {row["id"]: row["rendered_tokens"] for row in _statistics(20)}
    tokens["math/000"] = rows_module.TRAINER_MAX_LENGTH + 1
    drawn = rows_module.draw_probe_ids(tokens, categories)
    assert {category: len(ids) for category, ids in drawn.items()} == {
        "math": 18, "general_qa": 7, "instruction_following": 4, "tool_calling": 3,
    }  # fmt: skip
    assert sum(len(ids) for ids in drawn.values()) == rows_module.PROBE_ROWS == 32
    assert "math/000" not in drawn["math"] and drawn == rows_module.draw_probe_ids(tokens, categories)
    assert drawn != rows_module.draw_probe_ids(tokens, categories, seed=1)
    tokens["math/001"] = tokens["math/002"] = rows_module.TRAINER_MAX_LENGTH + 1
    with pytest.raises(ValueError, match="holds 17 usable math rows, 18 are wanted"):
        rows_module.draw_probe_ids(tokens, categories)


def _stored(row_id: str, category: str, question: str) -> dict:
    messages = [{"role": "user", "content": question}, {"role": "assistant", "content": "an answer"}]
    return {"id": row_id, "category": category, "messages": json.dumps(messages)}


def test_a_row_that_opens_with_an_evaluation_prompt_is_found_whatever_its_whitespace():
    long_question = "Find the number of ordered pairs (a, b) of integers such that a^2 + b^2 = 2025."
    stored = [
        _stored("a", "math", long_question.replace(" such", "\n   such")),
        _stored("b", "math", "Compute the remainder when 7^2026 is divided by 100, and explain each step."),
        _stored("c", "general_qa", "What is 2 + 2?"),
    ]
    prompts = [f"<start_of_turn>user\n{long_question}<end_of_turn>\n<start_of_turn>model\n", "What is 2 + 2?"]
    assert rows_module.count_evaluation_overlaps(stored, prompts) == {
        "rows": 3, "found_in_an_evaluation_prompt": 1, "too_short_to_check": 1,
    }  # fmt: skip
    assert rows_module.count_evaluation_overlaps(stored[1:], prompts)["found_in_an_evaluation_prompt"] == 0


def test_written_rows_carry_a_manifest_of_tokens_supervised_tokens_and_the_files_digest(tmp_path):
    rows = [
        {"id": "m", "category": "math", "input_ids": list(range(10)), "spans": [[4, 10]]},
        {"id": "q", "category": "general_qa", "input_ids": list(range(6)), "spans": [[2, 3], [4, 6]]},
        {"id": "n", "category": "math", "input_ids": list(range(4)), "spans": [[1, 4]]},
    ]
    out = tmp_path / "rows" / "calibration_rows.jsonl"
    manifest = rows_module.write_rows(rows, out, {"from": "mix.jsonl"})
    assert [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] == rows
    assert b"\r" not in out.read_bytes()
    assert manifest == json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest == {
        "rows": 3, "tokens": 20, "supervised_tokens": 12, "longest_row_tokens": 10,
        "categories": {
            "math": {"rows": 2, "tokens": 14, "supervised_tokens": 9, "share_of_tokens": 0.7},
            "general_qa": {"rows": 1, "tokens": 6, "supervised_tokens": 3, "share_of_tokens": 0.3},
        },
        "seed": rows_module.SAMPLE_SEED, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "from": "mix.jsonl",
    }  # fmt: skip


TOY_TOKENS = 20_000


def _drawn_id() -> str:
    return rows_module.draw_by_tokens(_statistics(20), rows_module.CALIBRATION_SHARES, TOY_TOKENS)["math"][0]


def _mix_dir(tmp_path: Path, *, held_out: str = "", evaluated: str = "") -> tuple[Path, Path]:
    """A toy mix directory and requests file, every question long enough to be looked for. ``held_out`` names a
    training row that is also put in the held-out split, ``evaluated`` one whose question an evaluation asks."""
    mix = tmp_path / "mix_toy"
    mix.mkdir()

    def question(row_id: str) -> str:
        return f"Question {row_id}: please work through this problem carefully and state the result."

    statistics = _statistics(20)
    stored = [_stored(row["id"], row["category"], question(row["id"])) for row in statistics]
    held = [_stored(f"held/{row['id']}", row["category"], question(f"held {row['id']}")) for row in statistics]
    held += [row for row in stored if row["id"] == held_out]
    lines = {"row_stats.jsonl": statistics, "mix.jsonl": stored, "heldout.jsonl": held}
    for name, content in lines.items():
        (mix / name).write_text("".join(json.dumps(row) + "\n" for row in content), encoding="utf-8")
    prompts = [{"id": "dev_math::1", "prompt": "An unrelated evaluation prompt about triangles and their areas."}]
    if evaluated:
        prompts.append({"id": "dev_math::2", "prompt": f"<bos>{question(evaluated)}<eot>"})
    requests = tmp_path / "requests.jsonl"
    requests.write_text("".join(json.dumps(row) + "\n" for row in prompts), encoding="utf-8")
    return mix, requests


def _stand_in_rendering(monkeypatch) -> None:
    """Render a stored row as ten ids per character of its id, the second half of them the assistant's."""

    def render(tokenizer, stored, template):
        return list(range(10 * len(stored["id"])))

    def mask(input_ids, tokens):
        half = len(input_ids) // 2
        return [rows_module.mixer.IGNORE_INDEX] * half + list(input_ids[half:])

    monkeypatch.setattr(rows_module.training_mix, "train_template_text", lambda: "template")
    monkeypatch.setattr(rows_module.training_mix, "render_as_halo", render)
    monkeypatch.setattr(rows_module.mixer.Gemma4MaskTokens, "from_tokenizer", classmethod(lambda cls, tokenizer: None))
    monkeypatch.setattr(rows_module.mixer, "build_gemma4_multiturn_assistant_mask", mask)
    monkeypatch.setattr(rows_module, "CALIBRATION_TOKENS", TOY_TOKENS)


def test_the_two_row_sets_share_nothing_and_are_rendered_and_masked_as_the_trainer_reads_them(tmp_path, monkeypatch):
    mix, requests = _mix_dir(tmp_path)
    _stand_in_rendering(monkeypatch)
    manifests = rows_module.build_row_sets(mix, requests, tmp_path / "out", tokenizer=None)
    calibration = [json.loads(line) for line in (tmp_path / "out" / "calibration_rows.jsonl").open(encoding="utf-8")]
    probe = [json.loads(line) for line in (tmp_path / "out" / "probe_rows.jsonl").open(encoding="utf-8")]
    statistics = {row["id"]: row for row in _statistics(20)}
    assert {row["id"] for row in calibration} <= set(statistics) and len(probe) == 32
    assert all(row["id"].startswith("held/") for row in probe)
    assert not {row["id"] for row in calibration} & {row["id"] for row in probe}
    for row in (*calibration, *probe):
        length = 10 * len(row["id"])
        assert row["input_ids"] == list(range(length)) and row["spans"] == [[length // 2, length]]
        assert row["group"] == row["category"] and row["set"] in ("calibration", "probe")
    drawn = rows_module.draw_by_tokens(list(statistics.values()), rows_module.CALIBRATION_SHARES, TOY_TOKENS)
    assert sorted(row["id"] for row in calibration) == sorted(row_id for ids in drawn.values() for row_id in ids)
    assert manifests["calibration"]["rows"] == len(calibration) and manifests["probe"]["rows"] == 32
    assert manifests["calibration"]["evaluation_prompts_checked"] == {
        "file": "requests.jsonl", "prompts": 1, "rows": len(calibration), "found_in_an_evaluation_prompt": 0,
        "too_short_to_check": 0,
    }  # fmt: skip
    assert {name: entry["rows"] for name, entry in manifests["probe"]["categories"].items()} == {
        "math": 18, "general_qa": 7, "instruction_following": 4, "tool_calling": 3,
    }  # fmt: skip


def test_a_calibration_row_that_is_held_out_or_opens_with_an_evaluation_prompt_stops_the_draw(tmp_path, monkeypatch):
    _stand_in_rendering(monkeypatch)
    (tmp_path / "a").mkdir()
    mix, requests = _mix_dir(tmp_path / "a", evaluated=_drawn_id())
    with pytest.raises(ValueError, match="0 are held out, 1 open with an evaluation prompt"):
        rows_module.build_row_sets(mix, requests, tmp_path / "out_a", tokenizer=None)
    (tmp_path / "b").mkdir()
    mix, requests = _mix_dir(tmp_path / "b", held_out=_drawn_id())
    with pytest.raises(ValueError, match="1 are held out, 0 open with an evaluation prompt"):
        rows_module.build_row_sets(mix, requests, tmp_path / "out_b", tokenizer=None)
    assert not (tmp_path / "out_a").exists() and not (tmp_path / "out_b").exists()


def test_students_are_named_once_each_as_name_equals_directory():
    assert probe.parse_students(["a=/tmp/a", "b=C:/snapped/b=1"]) == {"a": "/tmp/a", "b": "C:/snapped/b=1"}
    assert list(probe.parse_students(["z=1", "a=2"])) == ["z", "a"]
    for bad in ("a", "=/tmp/a", "a="):
        with pytest.raises(ValueError, match="--student takes <name>=<directory>"):
            probe.parse_students([bad])
    with pytest.raises(ValueError, match="the student a is given twice"):
        probe.parse_students(["a=/x", "a=/y"])


def _fields() -> dict[str, torch.Tensor]:
    return {
        "row": torch.tensor([0, 0, 0, 0, 1, 2, 2], dtype=torch.int32),
        "kl_teacher_student": torch.tensor([0.1, 0.2, 0.3, 0.4, 2.0, 1.0, 3.0]),
        "kl_teacher_master": torch.zeros(7),
        "js_teacher_student": torch.tensor([0.01, 0.02, 0.03, 0.04, 0.2, 0.1, 0.3]),
        "argmax_teacher": torch.tensor([5, 5, 5, 5, 9, 2, 2]),
        "argmax_student": torch.tensor([5, 5, 5, 1, 1, 2, 3]),
        "logp_student_token": -torch.tensor([1.0, 1.0, 1.0, 1.0, 4.0, 2.0, 6.0]),
    }


def test_the_summary_pools_tokens_and_also_means_rows_overall_and_per_group():
    summary = probe.summarize_student(_fields(), ["math", "general_qa", "math"])
    assert summary["row_means"] == pytest.approx([0.25, 2.0, 2.0])
    everything = summary["all"]
    assert (everything["rows"], everything["tokens"]) == (3, 7)
    assert everything["mean_kl"] == pytest.approx(7.0 / 7)  # every token weighs the same
    assert everything["mean_of_row_means"] == pytest.approx(4.25 / 3)  # every row weighs the same
    assert everything["same_top_token_as_the_teacher"] == pytest.approx(4 / 7)
    assert everything["mean_js"] == pytest.approx(0.1) and everything["student_nll_of_the_row_token"] == pytest.approx(
        16 / 7
    )
    assert everything["kl_quantiles"]["p50"] == pytest.approx(0.4)
    assert list(summary["by_group"]) == ["general_qa", "math"]
    math, qa = summary["by_group"]["math"], summary["by_group"]["general_qa"]
    assert (math["rows"], math["tokens"], qa["rows"], qa["tokens"]) == (2, 6, 1, 1)
    assert math["mean_kl"] == pytest.approx(5.0 / 6) and math["mean_of_row_means"] == pytest.approx(1.125)
    assert qa["mean_kl"] == pytest.approx(2.0) and qa["same_top_token_as_the_teacher"] == 0.0
    assert summary["teacher_against_itself_max_kl"] == 0.0


def test_a_teacher_that_is_not_at_zero_from_itself_is_refused():
    fields = _fields()
    fields["kl_teacher_master"] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 2e-6, 0.0])
    with pytest.raises(ValueError, match="nats from itself: the two passes do not line up"):
        probe.summarize_student(fields, ["math", "general_qa", "math"])
    fields["kl_teacher_master"] = torch.full((7,), 5e-7)
    assert probe.summarize_student(fields, ["a", "a", "b"])["teacher_against_itself_max_kl"] == pytest.approx(5e-7)


def test_the_probe_reads_the_teacher_once_and_scores_every_student_against_it(tmp_path, monkeypatch):
    rows = [
        {"id": "r0", "group": "math", "input_ids": [1, 2, 3, 4, 5], "spans": [[1, 5]]},
        {"id": "r1", "group": "general_qa", "input_ids": [6, 7, 8], "spans": [[2, 3]]},
        {"id": "r2", "group": "math", "input_ids": [9, 8, 7, 6], "spans": [[1, 3]]},
    ]
    rows_path = tmp_path / "probe_rows.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    traced, scored = [], []

    def trace_model(name, path, read_rows, positions, device):
        traced.append((name, path, [len(spans) for spans in positions], device))
        hidden = [torch.full((len(spans), 2), float(len(traced))) for spans in positions]
        return probe.scorer.ModelTrace(name, hidden, nn.Identity(), None, {"path": path})

    def score_traces(traces, tokens, chunk):
        teacher, master, student = traces
        scored.append(([trace.name for trace in traces], master.hidden is teacher.hidden, chunk,
                       [row.tolist() for row in tokens]))  # fmt: skip
        fields = _fields()
        fields["kl_teacher_student"] = fields["kl_teacher_student"] * float(student.hidden[0][0, 0])
        return fields

    monkeypatch.setattr(probe.scorer, "trace_model", trace_model)
    monkeypatch.setattr(probe.scorer, "score_traces", score_traces)
    assert probe.main([
        "--teacher", "/stock", "--rows", str(rows_path), "--out", str(tmp_path / "out"), "--device", "cpu",
        "--chunk", "64", "--student", "mse=/snapped/mse", "act=/snapped/act",
    ]) == 0  # fmt: skip
    assert traced == [
        ("teacher", "/stock", [4, 1, 2], "cpu"), ("student", "/snapped/mse", [4, 1, 2], "cpu"),
        ("student", "/snapped/act", [4, 1, 2], "cpu"),
    ]  # fmt: skip
    # The teacher stands in for the master, so its divergence from itself checks the two passes; the tokens are
    # the row's own at the scored positions.
    assert scored == [(["teacher", "master", "student"], True, 64, [[2, 3, 4, 5], [8], [8, 7]])] * 2
    report = json.loads((tmp_path / "out" / "probe_kl.json").read_text(encoding="utf-8"))
    assert (report["rows"], report["scored_tokens"], report["row_ids"]) == (3, 7, ["r0", "r1", "r2"])
    assert list(report["students"]) == ["mse", "act"] and report["peak_gpu_bytes"] is None
    assert report["students"]["mse"]["all"]["mean_kl"] == pytest.approx(2.0)
    assert report["students"]["act"]["all"]["mean_kl"] == pytest.approx(3.0)
    assert report["students"]["act"]["path"] == "/snapped/act"
    assert list(report["students"]["mse"]["by_group"]) == ["general_qa", "math"]
