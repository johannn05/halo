"""CPU tests for the Wave G driver: the arm files against Wave D's recipe and the protocol, the refusals of the plan,
which digest each start check reads, the G1 mix by supervised-token share (oversize rows, quarantined API targets),
the G0 exposure match, W3/W4 code mobility, the bucket guard, the job's orchestration and the deploy job."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import conventional_w4_23 as control  # noqa: E402
import h3_qat_23 as qat  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import launcher_common as common  # noqa: E402
import wave_g_protocol as protocol  # noqa: E402
import wave_g_train as g  # noqa: E402

from quantization import hybrid_affine  # noqa: E402
from tests.edgethink import test_h3_qat_23 as tiny  # noqa: E402

G1 = REPO_ROOT / "configs" / "edgethink" / "wave_g_g1.yaml"
G0 = REPO_ROOT / "configs" / "edgethink" / "wave_g_g0.yaml"
PLAN = REPO_ROOT / "configs" / "edgethink" / "wave_g_training_plan.json"
C109 = "c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34"
STEP0 = "441ddfb22139c50df4ba68a8edb5a35d91888688cd81ac4c1d8848a4cbe27dfe"
GRID = "1aa88e9575c47ebdd778115b381e4c9f38a57161d37adb0ee8a28359cd108adb"


def with_run(arm: g.Arm, **changes) -> g.Arm:
    return dataclasses.replace(arm, run=dataclasses.replace(arm.run, **changes))


# ---------------------------------------------------------------------------
# The arm files
# ---------------------------------------------------------------------------


def test_arm_files_are_wave_ds_recipe_with_wave_gs_values_only():
    base, edge = common.load_recipe(REPO_ROOT / qat.RECIPE)
    for path in (G1, G0):
        arm = g.load_arm(path)
        assert set(arm.halo) == set(base) and len(arm.halo) == 38
        assert dict(arm.edge) == edge
        changed = {key for key in base if arm.halo[key] != base[key]}
        assert changed == set(g.CHANGED_KEYS)
        assert (arm.halo["learning_rate"], arm.halo["max_steps"], arm.halo["max_length"]) == (2.0e-6, 200, 9216)
        rule = protocol.schedule(200)
        assert {k: arm.halo[k] for k in ("warmup_steps", "save_steps", "eval_steps")} == {
            "warmup_steps": 15, "save_steps": 100, "eval_steps": 40}
        assert arm.run.pause_step == rule["pause_step"] == 100
        assert arm.run.held_out_loss_steps == (0, 40, 80, 100, 120, 160, 200)
        assert arm.halo["max_length"] == g.MAX_RENDERED_TOKENS


def test_g0_differs_from_g1_only_in_arm_tag_dataset_and_output():
    one, zero = g.load_arm(G1), g.load_arm(G0)
    assert dict(one.halo) == dict(zero.halo) and dict(one.edge) == dict(zero.edge)
    differing = {f.name for f in dataclasses.fields(g.RunSpec) if getattr(one.run, f.name) != getattr(zero.run, f.name)}
    assert differing == {"arm", "tag", "dataset_dir", "output_remote"}


def test_committed_arms_only_wait_for_their_dataset():
    for path in (G1, G0):
        problems = g.check_arm(g.load_arm(path))
        assert problems and all("dataset_sha256 is missing" in problem for problem in problems), problems


def test_the_start_master_registry_is_the_wave_d_record():
    start = g.START_MASTERS["h3_qat_23/train/decoder_master.safetensors"]
    assert (start.sha256, start.step0_fake_quant_sha256, start.bytes) == (C109, STEP0, 7_780_467_752)
    assert g.GRID_CALIBRATION_SHA256 == GRID == qat.STEP0_FAKE_QUANT_SHA256
    record = REPO_ROOT / start.record
    if not record.exists():
        pytest.skip("the Wave D training record is a local artifact")
    trained = json.loads(record.read_text(encoding="utf-8"))
    assert trained["decoder_master"]["sha256"] == start.sha256 and trained["decoder_master"]["bytes"] == start.bytes
    assert trained["final_snap_sha256"] == start.step0_fake_quant_sha256
    assert trained["start"]["affine_params"]["reference_snapped_decoder_linear_sha256"] == GRID
    assert trained["start"]["affine_params"]["sha256"] == qat.AFFINE_PARAMS_SHA256


# ---------------------------------------------------------------------------
# The plan refuses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"start_master_sha256": "acb4226fb2416cbc4b5748367d495876765b3a37fb28c3cda50af6d7b18c9b55"}, "wrong master hash"),
        ({"start_master_remote": "conv_w4_23/train/decoder_master.safetensors"}, "not a recorded start master"),
        ({"step0_fake_quant_sha256": GRID}, "not what the start master fake-quantizes to"),
        ({"grid_calibration_sha256": STEP0}, "the grid file's binding"),
        ({"output_remote": "h3_qat_23/train"}, "inside an earlier lineage"),
        ({"output_remote": "h3_qat_23"}, "write over the start master's folder"),
        ({"output_remote": "wave_g_23/other"}, "wave_g_23/<tag>"),
        ({"dataset_sha256": None}, "dataset_sha256 is missing"),
        ({"dataset_sha256": "not-a-sha"}, "dataset_sha256 is missing"),
        ({"timeout_minutes": 60}, "over the $4.00 cap"),
        ({"pause_step": 125}, "pause_step"),
    ],
)
def test_plan_refuses(changes, message):
    problems = g.check_arm(with_run(g.load_arm(G1), **changes))
    assert any(message in problem for problem in problems), problems


def test_plan_refuses_a_recipe_value_that_is_not_wave_ds_or_the_protocols():
    arm = g.load_arm(G1)
    for key, value, message in (("seed", 7, "seed is 7"), ("learning_rate", 2.5e-6, "learning_rate"),
                                ("warmup_steps", 18, "warmup_steps"), ("max_steps", 205, "multiples of 10")):
        broken = dataclasses.replace(arm, halo={**arm.halo, key: value})
        assert any(message in problem for problem in g.check_arm(broken))


def test_plan_command_is_a_dry_run_that_never_submits(monkeypatch, capsys):
    monkeypatch.setattr(bundles, "launch", lambda *a, **k: (_ for _ in ()).throw(AssertionError("launched")))
    monkeypatch.setattr(g, "bucket_files", lambda *a, **k: (_ for _ in ()).throw(AssertionError("listed")))
    assert g.main(["submit", "--recipe", "configs/edgethink/wave_g_g1.yaml"]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["submitted"] is False and not record["launchable"]
    assert "--dry-run" in record["job"]["command"] and "train-job --recipe configs/edgethink/wave_g_g1.yaml" in (
        record["job"]["command"])
    assert g.main(["submit", "--recipe", "configs/edgethink/wave_g_g1.yaml", "--launch"]) == 2
    assert "refusing to launch" in capsys.readouterr().out


def test_launch_lists_the_bucket_and_submits_only_with_the_flag_and_no_problem(tmp_path, monkeypatch, capsys):
    arm = g.load_arm(G1)
    folder = tmp_path / "data"
    (folder / g.DATASET_DIR).mkdir(parents=True)
    (folder / g.MANIFEST_FILE).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(g, "check_arm", lambda arm, repo=g.REPO_ROOT: [])
    monkeypatch.setattr(g, "train_uploads", lambda arm, repo=g.REPO_ROOT: {"dataset": folder / g.DATASET_DIR})
    files = {"h3_qat_23/train/decoder_master.safetensors": 7_780_467_752, "x": int(55e9)}
    monkeypatch.setattr(g, "bucket_files", lambda bucket: files)
    launched = {}
    monkeypatch.setattr(bundles, "launch", lambda bundle, bucket, uploads, **k: launched.update(k) or {"job_id": "j"})
    assert g.main(["submit", "--recipe", "configs/edgethink/wave_g_g1.yaml", "--bucket", "u/b", "--launch"]) == 0
    assert launched["submit"] is True
    record = json.loads(capsys.readouterr().out)
    assert record["bucket"]["peak_bytes"] == int(55e9) + 7_780_467_752 + control.DECODER_MASTER_BYTES
    assert record["bucket"]["private_peak_bytes"] == record["bucket"]["peak_bytes"] + g.FALLBACK_REPO_BYTES
    assert record["launch"] == {"job_id": "j"} and arm.run.output_remote == "wave_g_23/g1_v1"


# ---------------------------------------------------------------------------
# The two digests
# ---------------------------------------------------------------------------


def trained_start(tmp_path: Path):
    """A start master one step past the grid's calibration decoder, so the two digests differ as they do for c109."""
    source = tiny.wrap_w4(tiny.Tiny(0))
    scales, zero_points, calibration = tiny.published_grid(source)
    from quantization import affine_ste

    hybrid_affine.apply_fixed_affine(source, scales, zero_points)
    tiny.train_one_step(source)
    step0 = hybrid_affine.hybrid_snap_sha256(source)
    master, params = tmp_path / "master.safetensors", tmp_path / "params.safetensors"
    save_file(tiny.masters(source), str(master))
    saved = affine_ste.save_affine_params(
        params, scales, zero_points, metadata={"reference_snapped_decoder_linear_sha256": calibration}
    )
    run = dataclasses.replace(
        g.load_arm(G1).run, start_master_sha256=control._file_sha256(master), affine_params_sha256=saved["sha256"],
        grid_calibration_sha256=calibration, step0_fake_quant_sha256=step0,
    )  # fmt: skip
    return run, master, params, calibration, step0


def test_the_grid_binding_and_the_step0_digest_are_read_by_their_own_checks(tmp_path):
    run, master, params, calibration, step0 = trained_start(tmp_path)
    assert calibration != step0
    start = g.load_arm_start(run, master, params, shapes=tiny.tiny_shapes())
    facts = g.arm_start_model(run)(tiny.wrap_w4(tiny.Tiny(seed=9)), start)
    assert facts["step0_fake_quant_sha256"] == step0
    # Swapped: load_start refuses the step-0 digest as a calibration binding ...
    with pytest.raises(ValueError, match="calibrated with another snap"):
        g.load_arm_start(dataclasses.replace(run, grid_calibration_sha256=step0), master, params,
                         shapes=tiny.tiny_shapes())  # fmt: skip
    # ... and Wave D's one constant for both refuses the trained master at step 0.
    with pytest.raises(ValueError, match="the served hybrid decoder is"):
        g.arm_start_model(dataclasses.replace(run, step0_fake_quant_sha256=calibration))(
            tiny.wrap_w4(tiny.Tiny(seed=9)), start
        )
    with pytest.raises(ValueError, match="not the decoder master"):
        g.load_arm_start(dataclasses.replace(run, start_master_sha256=C109), master, params, shapes=tiny.tiny_shapes())


def test_a_resume_still_checks_the_checkpoints_own_digest(tmp_path):
    run, master, params, _, step0 = trained_start(tmp_path)
    start = g.load_arm_start(run, master, params, shapes=tiny.tiny_shapes())

    def holding_the_masters():
        model = tiny.wrap_w4(tiny.Tiny(seed=9))
        with torch.no_grad():
            for path in tiny.PATHS:
                model.get_submodule(path).weight.copy_(start.master[f"{path}.weight"])
        return model

    with pytest.raises(ValueError, match="the checkpoint is"):
        g.arm_start_model(run)(holding_the_masters(), start, overlay=False, reference_sha256="0" * 64)
    facts = g.arm_start_model(run)(holding_the_masters(), start, overlay=False, reference_sha256=step0)
    assert facts["resumed_fake_quant_sha256"] == step0


def test_the_stage_runs_wave_ds_training_with_the_arms_pins(tmp_path, monkeypatch):
    seen = {}

    def load_start(master, params, **pins):
        seen["pins"] = pins
        return qat.HybridStart({}, {}, {}, {})

    monkeypatch.setattr(g.wave_d, "load_start", load_start)

    def run_training(halo, plan, spec, start, **options):
        seen["halo"], seen["start_model"] = halo, options["start_model"]
        raise RuntimeError("stop here")

    monkeypatch.setattr(g.wave_d, "run_training", run_training)
    args = argparse.Namespace(recipe="configs/edgethink/wave_g_g1.yaml", resume=None, stock="/s", dataset="/d",
                              output_dir="/o", master="m", affine_params="p", metrics=str(tmp_path / "m.json"),
                              stop_at_step=100, out=str(tmp_path / "stage.json"))  # fmt: skip
    assert g.stage_job(args) == 1
    assert seen["pins"] == {"master_sha256": C109, "params_sha256": qat.AFFINE_PARAMS_SHA256,
                            "reference_sha256": GRID, "shapes": None}  # fmt: skip
    assert seen["start_model"].keywords == {"reference_sha256": STEP0}
    assert seen["halo"]["learning_rate"] == 2.0e-6 and seen["halo"]["dataset"] == ["/d"]
    assert "wave_g" not in seen["halo"]


# ---------------------------------------------------------------------------
# G1 and G0 data
# ---------------------------------------------------------------------------


def words_measure(row):
    """A stand-in for the tokenizer: one supervised token per assistant word, ten rendered tokens of scaffolding."""
    messages = json.loads(row["messages"])
    supervised = sum(len(str(m.get("content", "")).split()) for m in messages if m["role"] == "assistant")
    return supervised + 10, supervised


def make_row(row_id: str, words: int, category: str = "math", **extra) -> dict:
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": " ".join(["w"] * words)}]
    return {"id": row_id, "category": category, "source": "test", "messages": json.dumps(messages), "tools": None,
            **extra}  # fmt: skip


def write_rows(path: Path, rows) -> Path:
    g.write_jsonl(path, rows)
    return path


def mix_spec(tmp_path: Path, *, sizes=None, api=False) -> dict:
    sizes = sizes or {}
    science = [make_row(f"sci/{i}", 300 + (i * 37) % 400, "stem",
                        provenance={"api_generated_target": api and i % 2 == 0}) for i in range(700)]  # fmt: skip
    math_rows = [make_row(f"math/{i}", 250 + (i * 53) % 500) for i in range(700)]
    worked = [make_row(f"worked/{i}", 400 + (i * 11) % 300) for i in range(300)]
    replay = [make_row(f"general_qa/{i}", 100 + (i * 29) % 300, "general_qa") for i in range(900)]
    replay += [make_row(f"math_pool/{i}", 200, "math") for i in range(50)]
    for name, rows in (("sci", science), ("math", math_rows), ("worked", worked), ("replay", replay)):
        write_rows(tmp_path / f"{name}.jsonl", rows)
    return {"components": [
        {"name": "hard_science", "kind": "new", "path": str(tmp_path / "sci.jsonl"), "target_share": 0.35,
         "g0_stratum": "math"},
        {"name": "student_math", "kind": "new", "path": str(tmp_path / "math.jsonl"), "target_share": 0.30,
         "g0_stratum": "math"},
        {"name": "worked_solutions", "kind": "new", "path": str(tmp_path / "worked.jsonl"), "target_share": 0.10,
         "g0_stratum": "math"},
        {"name": "replay", "kind": "replay", "path": str(tmp_path / "replay.jsonl"), "target_share": 0.25,
         "categories": ["general_qa", "instruction_following", "tool_calling"]},
    ]}  # fmt: skip


def test_g1_is_one_epoch_at_the_token_shares_with_counts_shares_and_row_hashes(tmp_path):
    rows, report = g.build_g1(mix_spec(tmp_path), 150, words_measure)
    assert len(rows) == report["rows"] == 1200 and report["problems"] == []
    for name, target in (("hard_science", 0.35), ("student_math", 0.30), ("worked_solutions", 0.10), ("replay", 0.25)):
        component = report["components"][name]
        assert abs(component["share_of_supervised_tokens"] - target) <= g.SHARE_TOLERANCE
        assert component["rows"] > 0 and 0 < component["share_of_rows"] < 1
    assert report["components"]["replay"]["excluded"]["category_filtered"] == 50
    assert report["supervised_tokens_train"] == sum(words_measure(r)[1] for r in rows)
    assert report["eligible_new_rows"] == 1700 and report["new_rows"] < report["eligible_new_rows"]
    assert report["row_sha256"] == [g.row_sha256(row) for row in rows] and len(set(report["row_sha256"])) == 1200
    again, _ = g.build_g1(mix_spec(tmp_path), 150, words_measure)
    assert [row["id"] for row in again] == [row["id"] for row in rows]


def test_rows_over_the_training_length_are_rejected_and_counted(tmp_path):
    spec = mix_spec(tmp_path)
    long_rows = [make_row(f"math/long{i}", g.MAX_RENDERED_TOKENS) for i in range(5)]
    write_rows(tmp_path / "math.jsonl", [*g.read_jsonl(tmp_path / "math.jsonl"), *long_rows])
    rows, report = g.build_g1(spec, 150, words_measure)
    assert report["components"]["student_math"]["excluded"]["over_max_length"] == 5
    assert all(words_measure(row)[0] <= g.MAX_RENDERED_TOKENS for row in rows)
    assert not any("long" in row["id"] for row in rows)


def test_api_generated_targets_are_quarantined_unless_allowed(tmp_path):
    rows, report = g.build_g1(mix_spec(tmp_path, api=True), 150, words_measure)
    science = report["components"]["hard_science"]
    assert science["excluded"]["quarantined_api_targets"] == 350 and science["api_generated_targets"] == 0
    assert not any(row[g.RUN_KEY]["api_generated_target"] for row in rows)
    allowed, report = g.build_g1(mix_spec(tmp_path, api=True), 150, words_measure, allow_api_targets=True)
    assert report["components"]["hard_science"]["excluded"]["quarantined_api_targets"] == 0
    assert report["components"]["hard_science"]["api_generated_targets"] > 0
    spec = mix_spec(tmp_path)
    spec["components"][2]["api_generated_targets"] = True
    _, report = g.build_g1(spec, 150, words_measure)
    assert report["components"]["worked_solutions"]["rows"] == 0
    assert any("worked_solutions" in problem for problem in report["problems"])


def test_a_short_component_is_reported_not_padded_and_the_data_gate_holds(tmp_path):
    spec = mix_spec(tmp_path)
    write_rows(tmp_path / "worked.jsonl", g.read_jsonl(tmp_path / "worked.jsonl")[:5])
    rows, report = g.build_g1(spec, 150, words_measure)
    assert report["components"]["worked_solutions"]["rows"] == 5 and report["components"]["worked_solutions"]["short"]
    assert len({row["id"] for row in rows}) == len(rows) == 1200
    assert any("nothing is padded" in problem for problem in report["problems"])
    write_rows(tmp_path / "sci.jsonl", [])
    write_rows(tmp_path / "math.jsonl", g.read_jsonl(tmp_path / "math.jsonl")[:100])
    _, report = g.build_g1(spec, 150, words_measure)
    assert any("data gate" in problem for problem in report["problems"])


def g1_and_pool(tmp_path: Path, *, pool_words=None):
    rows, _ = g.build_g1(mix_spec(tmp_path), 150, words_measure)
    pool = [make_row(f"general_qa/{i}", 100 + (i * 29) % 300, "general_qa") for i in range(900)]
    pool += [make_row(f"pool_math/{i}", (pool_words or (lambda i: 200 + (i * 41) % 650))(i)) for i in range(2500)]
    return rows, pool


def test_g0_keeps_the_replay_rows_and_matches_supervised_tokens_within_two_percent(tmp_path):
    g1_rows, pool = g1_and_pool(tmp_path)
    g0_rows, report = g.match_g0(g1_rows, pool, words_measure)
    assert report["matched"] and g0_rows is not None
    assert len(g0_rows) == len(g1_rows) and report["identical_update_count"] and report["identical_replay_ids"]
    replay = [row for row in g1_rows if row[g.RUN_KEY]["kind"] == "replay"]
    assert [row for row in g0_rows if row[g.RUN_KEY]["kind"] == "replay"] == replay
    g1_tokens = sum(words_measure(r)[1] for r in g1_rows)
    g0_tokens = sum(words_measure(r)[1] for r in g0_rows)
    assert abs(g0_tokens - g1_tokens) / g1_tokens <= 0.02
    assert report["g0"]["supervised_tokens"] == g0_tokens and report["g1"]["supervised_tokens"] == g1_tokens
    new = [row for row in g0_rows if row[g.RUN_KEY]["kind"] != "replay"]
    assert all(row["id"].startswith("pool_math/") for row in new) and len({r["id"] for r in g0_rows}) == len(g0_rows)
    again, _ = g.match_g0(g1_rows, list(reversed(pool)), words_measure)
    assert [row["id"] for row in again] == [row["id"] for row in g0_rows]


def test_g0_is_not_built_when_the_pool_cannot_reach_the_tokens(tmp_path):
    g1_rows, pool = g1_and_pool(tmp_path, pool_words=lambda i: 50 + i % 20)
    g0_rows, report = g.match_g0(g1_rows, pool, words_measure)
    assert g0_rows is None and not report["matched"] and "do not run" in report["deviation"]
    assert [attempt["bins"] for attempt in report["attempts"]] == list(g.G0_BINS)


def test_the_dataset_hash_is_the_same_for_the_jsonl_files_and_the_arrow_folder(tmp_path):
    rows, report = g.build_g1(mix_spec(tmp_path), 150, words_measure)
    heldout = [make_row(f"held/{i}", 20, "math") for i in range(3)]
    manifest = g.write_dataset(tmp_path / "out", rows, heldout, report)
    assert g.verify_dataset_dir(tmp_path / "out" / g.DATASET_DIR, manifest["dataset_sha256"])["rows_train"] == 1200
    with pytest.raises(RuntimeError, match="the arm pins"):
        g.verify_dataset_dir(tmp_path / "out" / g.DATASET_DIR, "0" * 64)
    arm = with_run(g.load_arm(G1), dataset_dir=str(tmp_path / "out"), dataset_sha256=manifest["dataset_sha256"])
    arm = dataclasses.replace(arm, halo={**arm.halo, "max_steps": 150, "warmup_steps": 11, "save_steps": 75,
                                         "eval_steps": 30})  # fmt: skip
    arm = with_run(arm, pause_step=75, held_out_loss_steps=(0, 30, 60, 75, 90, 120, 150))
    assert g.dataset_problems(arm) == []
    assert any("over 90%" in p for p in g.dataset_problems(with_run(arm, timeout_minutes=10)))
    rows[0] = {**rows[0], "messages": rows[0]["messages"].replace("w", "x", 1)}
    g.write_jsonl(tmp_path / "out" / g.ROWS_FILE, rows)
    assert any("the arm pins" in p for p in g.dataset_problems(arm))


# ---------------------------------------------------------------------------
# Mobility, the bucket guard, the job and the deploy
# ---------------------------------------------------------------------------


def test_w3_and_w4_mobility_are_counted_apart():
    model, scales, zero_points, _ = tiny.hybrid_model()
    before = tiny.masters(model)
    still = g.code_mobility(before, before, scales, zero_points, bits=4, group_size=64)
    assert still["w3_fixed_affine"]["codes_changed"] == 0 and still["w4_live"]["groups_changed"] == 0
    assert (still["w3_fixed_affine"]["layers"], still["w4_live"]["layers"]) == (2, 5)
    tiny.train_one_step(model, lr=0.5)
    moved = g.code_mobility(before, tiny.masters(model), scales, zero_points, bits=4, group_size=64)
    assert moved["w3_fixed_affine"]["codes_changed"] > 0 and moved["w4_live"]["codes_changed"] > 0
    assert 0 < moved["w4_live"]["fraction_groups_changed"] <= 1
    assert moved["w3_fixed_affine"]["codes"] == 2 * tiny.SHAPE[0] * tiny.SHAPE[1]
    groups = qat.count_changed_scale_groups(
        hybrid_affine.snap_hybrid_masters(before, scales, zero_points, **tiny.GRID)[1],
        hybrid_affine.snap_hybrid_masters(tiny.masters(model), scales, zero_points, **tiny.GRID)[1],
    )
    assert groups["groups_changed"] == moved["w4_live"]["groups_changed"]
    with pytest.raises(ValueError, match="not the same layers"):
        g.code_mobility(before, {}, scales, zero_points, bits=4, group_size=64)


START_FILE = {"h3_qat_23/train/decoder_master.safetensors": 7_780_467_752}


def test_bucket_guard_holds_one_wave_g_master_and_the_80_gb_line():
    run = g.load_arm(G1).run
    room = g.require_bucket_room(run, {**START_FILE, "other": int(55e9)})
    assert room["peak_bytes"] < g.BUCKET_GUARD_BYTES
    with pytest.raises(ValueError, match="already holds a Wave G master"):
        g.require_bucket_room(run, {**START_FILE, "wave_g_23/g1_v1/train/decoder_master.safetensors": 7_780_467_752})
    with pytest.raises(ValueError, match="80.0 GB guard"):
        g.require_bucket_room(run, {**START_FILE, "other": int(64.5e9)})
    with pytest.raises(ValueError, match="the start is missing"):
        g.require_bucket_room(run, {"other": 1})


def test_bucket_listing_reads_every_file_with_its_path():
    out = ("  7780467752 2026-12-07 17:40:01 u/b/h3_qat_23/train/decoder_master.safetensors\n"
           "        1024 2026-12-07 17:40:01 u/b/wave_g_23/g1_v1/train/train_report.json\n")  # fmt: skip
    run = lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=out, stderr="")  # noqa: E731
    assert g.bucket_files("u/b", run) == {**START_FILE, "wave_g_23/g1_v1/train/train_report.json": 1024}


def test_train_bundle_writes_under_the_arm_folder_and_reads_the_start_from_its_own():
    arm = g.load_arm(G1)
    bundle = g.train_bundle(arm, bucket="u/b")
    assert bundle.remote == "wave_g_23/g1_v1/train" and bundle.flavor == "h200" and bundle.cap_dollars == 4.00
    assert "--master /outputs/h3_qat_23/train/decoder_master.safetensors" in bundle.shell
    assert "--publish-dir /outputs/wave_g_23/g1_v1/train" in bundle.shell
    assert bundles.worst_case_dollars(bundle) <= bundle.cap_dollars
    smoke = g.train_bundle(arm, stop_at_step=5)
    assert smoke.remote == "wave_g_23/g1_v1/smoke" and "--stop-at-step 5" in smoke.shell
    with pytest.raises(ValueError, match="no 2 steps"):
        g.train_bundle(arm, stop_at_step=199)


def job(tmp_path, monkeypatch, *, recipe="configs/edgethink/wave_g_g1.yaml"):
    import huggingface_hub

    arm = g.load_arm(REPO_ROOT / recipe)
    pause, total = arm.run.pause_step, int(arm.halo["max_steps"])
    calls = []
    monkeypatch.setattr(g, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(bundles, "IO_DIR", str(tmp_path / "io"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, local_dir, **k: local_dir)
    monkeypatch.setattr(g, "verify_dataset_dir", lambda folder, sha: {"dataset_sha256": sha})
    monkeypatch.setattr(g, "load_arm", lambda path: with_run(arm, dataset_sha256="d" * 64))
    monkeypatch.setattr(g, "load_arm_start", lambda run, master, params: qat.HybridStart({}, {}, {}, {"m": 1}))
    monkeypatch.setattr(g, "checkpoint_mobility", lambda checkpoint, start, device: {"w3_fixed_affine": {}})
    monkeypatch.setattr(g, "code_mobility", lambda *a, **k: {"w4_live": {}})
    monkeypatch.setattr(g, "_grid", lambda: {})
    monkeypatch.setattr(g, "_device", lambda: None)
    import safetensors.torch

    monkeypatch.setattr(safetensors.torch, "load_file", lambda path: {})
    for name in ("master.safetensors", "params.safetensors"):
        (tmp_path / name).write_bytes(b"x")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"dataset_sha256": "d" * 64, "supervised_tokens_train": 1000}), encoding="utf-8")

    def child(command, arguments, out):
        calls.append((command, list(arguments)))
        if command == "screen-job":
            body = {**tiny.SCREENED, "math_accuracy": 0.52 if "--checkpoint" in arguments else 0.5}
        elif "--resume" in arguments:
            body = {"final_step": total, "final_checkpoint": str(tmp_path / f"checkpoint-{total}"),
                    "eval_losses": [{"step": pause, "eval_loss": 0.78}, {"step": total, "eval_loss": 0.7}],
                    "gradients": [{"step": pause + 1}], "peak_reserved_bytes": 9, "fake_quant_sha256": "c" * 64,
                    "grad_norms": {"101": 1.5}, "unmasked_tokens_seen": 498,
                    "resumed": {"step": pause, "fake_quant_sha256": "b" * 64}}  # fmt: skip
        else:
            checkpoint = tmp_path / f"checkpoint-{pause}"
            checkpoint.mkdir()
            body = {"final_step": pause, "final_checkpoint": str(checkpoint), "grad_norms": {"1": 2.0},
                    "eval_losses": [{"step": 0, "eval_loss": 0.8}, {"step": pause, "eval_loss": 0.78}],
                    "gradients": [{"step": 1}], "peak_reserved_bytes": 7, "fake_quant_sha256": "b" * 64,
                    "unmasked_tokens_seen": 500}  # fmt: skip
        out.write_text(json.dumps(body), encoding="utf-8")
        return body

    def stage(checkpoint, last, start, stock, work, publish):
        calls.append(("stage_master", [str(checkpoint), str(publish)]))
        return {"final_snap_sha256": last["fake_quant_sha256"], "decoder_master": {"sha256": "s" * 64}}

    monkeypatch.setattr(g, "run_child", child)
    monkeypatch.setattr(g.wave_d, "stage_master", stage)
    args = argparse.Namespace(
        recipe=recipe, dataset="/io/dataset", dataset_manifest=str(manifest), master=str(tmp_path / "master.safetensors"),
        affine_params=str(tmp_path / "params.safetensors"), publish_dir=str(tmp_path / "published"),
        stop_at_step=None, bucket=None, remote=None,
    )  # fmt: skip
    code = g.train_job(args)
    report = json.loads((tmp_path / "published" / "train_report.json").read_text(encoding="utf-8"))
    return code, report, calls


def test_job_pauses_on_the_arms_step_resumes_and_records_exposure_mobility_and_health(tmp_path, monkeypatch):
    code, report, calls = job(tmp_path, monkeypatch)
    assert code == 0 and report["passed"], report.get("error")
    commands = [name for name, _ in calls]
    assert commands == ["screen-job", "stage-job", "screen-job", "stage-job", "stage_master"]
    first = calls[1][1]
    assert first[first.index("--stop-at-step") + 1] == "100"
    assert all(arguments[arguments.index("--recipe") + 1] == "configs/edgethink/wave_g_g1.yaml"
               for name, arguments in calls if name != "stage_master")  # fmt: skip
    assert "--resume" in calls[3][1] and report["gate"]["decision"] == "continue"
    assert report["schedule"]["pause_step"] == 100 and report["schedule"]["total_steps"] == 200
    assert report["digests"]["start_hybrid.reference_sha256 (step-0 fake-quantized decoder of the start master)"] == STEP0
    assert report["exposure"]["in_run"] == 998 and report["exposure"]["within_tolerance"] is True
    assert report["grad_norms"]["max"] == 2.0 and report["grad_norms"]["non_finite"] == 0
    assert report["mobility_at_pause"] == {"w3_fixed_affine": {}} and report["mobility_final"] == {"w4_live": {}}
    assert report["health"]["held_out_loss_end_not_above_step0"] is True
    assert report["matched"] == g.MATCHED["g1"]


def test_job_refuses_to_publish_into_the_start_masters_folder(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(g, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    (tmp_path / "train").mkdir()
    args = argparse.Namespace(
        recipe="configs/edgethink/wave_g_g1.yaml", dataset="/io/dataset", dataset_manifest="m",
        master=str(tmp_path / "train" / "decoder_master.safetensors"), affine_params="p",
        publish_dir=str(tmp_path / "train"), stop_at_step=None, bucket=None, remote=None,
    )  # fmt: skip
    assert g.train_job(args) == 1
    report = json.loads((tmp_path / "train" / "train_report.json").read_text(encoding="utf-8"))
    assert "would overwrite its start" in report["error"]


def test_deploy_is_wave_cs_eval_on_this_arms_master_into_its_own_folder():
    wave_c = pytest.importorskip("h3_affine_23")
    bundle = g.deploy_bundle(g.load_arm(G1))
    assert "--train-dir /outputs/wave_g_23/g1_v1/train " in bundle.shell
    assert "h3_qat_23/train" not in bundle.shell and "--target h3_qat_ple_int4" in bundle.shell
    assert "--persist-private-repo" not in bundle.shell
    assert bundle.remote == "wave_g_23/g1_v1/deploy/eval_g1_v1"
    assert f"--publish-dir /outputs/{bundle.remote} " in bundle.shell
    assert bundles.worst_case_dollars(bundle) <= bundle.cap_dollars == g.DEPLOY_CAP_DOLLARS

    persisted = g.deploy_bundle(g.load_arm(G1), persist_private_repo="johannn05/edgethink-g1-cur1-packed")
    assert "--persist-private-repo johannn05/edgethink-g1-cur1-packed" in persisted.shell
    assert persisted.staged_bytes == 0
    with pytest.raises(ValueError, match="owner>/<repo"):
        wave_c.validate_private_repo("bad repo name")


def test_persist_private_checkpoint_enforces_private_repo_and_writes_sha256sums(tmp_path, monkeypatch):
    wave_c = pytest.importorskip("h3_affine_23")
    import huggingface_hub

    model_dir = tmp_path / "packed"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"packed-weights")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    uploaded_calls = []

    class FakeApi:
        def __init__(self, is_private: bool):
            self.is_private = is_private

        def create_repo(self, repo_id, *, repo_type, private, exist_ok):
            assert repo_type == "model" and private is True and exist_ok is True

        def repo_info(self, repo_id, *, repo_type):
            return types.SimpleNamespace(private=self.is_private)

        def upload_folder(self, *, repo_id, repo_type, folder_path, commit_message):
            uploaded_calls.append((repo_id, Path(folder_path).joinpath("SHA256SUMS").read_text(encoding="utf-8")))

    # Non-private repo must be refused without uploading
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: FakeApi(is_private=False))
    rec_pub = {}
    wave_c.persist_private_checkpoint(model_dir, "johannn05/public-oops", rec_pub)
    assert rec_pub["uploaded"] is False and "not private" in rec_pub["error"]
    assert uploaded_calls == []

    # Private repo writes SHA256SUMS and uploads
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: FakeApi(is_private=True))
    rec_priv = {}
    wave_c.persist_private_checkpoint(model_dir, "johannn05/edgethink-g1-cur1-packed", rec_priv)
    assert rec_priv["uploaded"] is True and rec_priv["private"] is True
    assert set(rec_priv["sha256sums"]) == {"config.json", "model.safetensors"}
    assert len(uploaded_calls) == 1 and "model.safetensors" in uploaded_calls[0][1]


# ---------------------------------------------------------------------------
# The training plan
# ---------------------------------------------------------------------------


def test_training_plan_costs_add_up_and_thresholds_are_the_baseline_counts():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for name, item in plan["costs"]["items"].items():
        if "seconds" in item and item.get("provider", "").startswith("HF h200"):
            assert abs(item["dollars"] - round(item["seconds"] * 5.00 / 3600, 2)) <= 0.011, name
    assert plan["costs"]["g1_train_plus_initial_eval"]["dollars"] <= 4.00
    baseline = plan["screening_seed0"]["baseline_counts"]
    assert baseline == {"strict_math": 85, "relaxed_math": 86, "ifeval": 131, "mmlu_pro_non_math": 150, "bfcl": 142,
                        "boxed_valid": 136, "truncated": 12, "n": {"math": 150, "ifeval": 160,
                                                                   "mmlu_pro_non_math": 240, "bfcl": 160}}  # fmt: skip
    scores = REPO_ROOT / "logs" / "23d" / "scores" / "h3_qat_ple_int4_seed0.json"
    if scores.exists():
        seed = json.loads(scores.read_text(encoding="utf-8"))["candidate"]["seeds"][0]
        assert round(seed["dev_math"] * 150) == 85 and round(seed["dev_math_relaxed"] * 150) == 86
        assert round(seed["ifeval"] * 160) == 131 and round(seed["mmlu"] * 240) == 150 and round(seed["bfcl"] * 160) == 142
    positive = plan["screening_seed0"]["positive_if_any"]
    assert positive["relaxed_math"]["at_least_correct"] == 89 and positive["mmlu_pro"]["at_least_correct"] == 155
    assert positive["efficiency"]["relaxed_tokens_per_correct_at_most"] == 5852
    retention = plan["screening_seed0"]["retention_all_required"]
    assert retention["ifeval"]["at_least_correct"] == 127 and retention["bfcl"]["at_least_correct"] == 138


def test_the_components_spec_in_the_plan_is_a_valid_build_g1_spec():
    spec = json.loads(PLAN.read_text(encoding="utf-8"))["g1_components"]
    assert abs(sum(c["target_share"] for c in spec["components"]) - 1) < 1e-9
    assert [c["kind"] for c in spec["components"]].count("replay") == 1
    shares = {c["name"]: c["target_share"] for c in spec["components"]}
    assert shares == {"hard_science_quant": 0.35, "student_math": 0.30, "worked_solutions": 0.10, "replay": 0.25}
    replay = next(c for c in spec["components"] if c["kind"] == "replay")
    assert copy.deepcopy(replay["categories"]) == ["instruction_following", "general_qa", "tool_calling"]


def test_bucket_guard_counts_the_bucket_alone_and_private_storage_separately():
    run = g.load_arm(g.REPO_ROOT / "configs" / "edgethink" / "wave_g_g1.yaml").run
    # 68.38 GB bucket today: the bucket line passes without the fallback repository counted in it.
    room = g.require_bucket_room(run, {**START_FILE, "other": int(68.38e9) - 7_780_467_752})
    assert room["peak_bytes"] < g.BUCKET_GUARD_BYTES < room["private_peak_bytes"] < g.PRIVATE_STORAGE_GUARD_BYTES
    with pytest.raises(ValueError, match="private storage"):
        g.require_bucket_room(run, {**START_FILE, "other": int(55e9)}, other_private_bytes=int(30e9))


def test_stop_at_pause_bundle_g0_disabled_and_skips_stage2(tmp_path, monkeypatch):
    g0_cur = g.load_arm(g.REPO_ROOT / "configs" / "edgethink" / "wave_g_g0_curated.yaml")
    # G0 curated is now pinned to the owner-cleared G0 v5 dataset SHA-256, and an unpinned copy is still refused
    assert g0_cur.run.dataset_sha256 == "9736b24615c6326d8d8d7c9a9ed4708f847548a1cff35bbad193689039b5b57e"
    unpinned = dataclasses.replace(g0_cur, run=dataclasses.replace(g0_cur.run, dataset_sha256=None))
    assert any("dataset_sha256 is missing" in p for p in g.check_arm(unpinned))

    # --stop-at-pause keeps full train remote, caps timeout to 30m ($2.50), passes --stop-at-pause, and rejects --stop-at-step
    b_pause = g.train_bundle(g0_cur, bucket="johannn05/edgethink-runs", stop_at_pause=True)
    assert b_pause.remote == "wave_g_23/g0_cur1/train"
    assert b_pause.timeout_minutes == g.PAUSE_ONLY_TIMEOUT_MINUTES == 30
    assert bundles.worst_case_dollars(b_pause) <= 2.50
    assert "--stop-at-pause" in b_pause.shell and "--stop-at-step" not in b_pause.shell
    with pytest.raises(ValueError, match="mutually exclusive"):
        g.train_bundle(g0_cur, stop_at_step=5, stop_at_pause=True)

    # Mock train_job orchestration: full screens run, stage 2 is skipped even when gate says continue, pause master staged
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    (ds_dir / "rows.jsonl").write_text("{}\n", encoding="utf-8")
    ds_sha = g.verify_dataset_dir(ds_dir, None)["sha256"] if False else None
    del ds_sha
    rec_path = tmp_path / "g0_test.yaml"
    rec_text = (g.REPO_ROOT / "configs" / "edgethink" / "wave_g_g0_curated.yaml").read_text(encoding="utf-8")
    monkeypatch.setattr(g, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(bundles, "IO_DIR", str(tmp_path / "io"))
    (tmp_path / "io").mkdir()
    (tmp_path / "io" / "screen.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "start_master.safetensors").write_bytes(b"m")
    (tmp_path / "affine.safetensors").write_bytes(b"a")
    (tmp_path / "stock").mkdir()
    (tmp_path / "ds_manifest.json").write_text(json.dumps({"dataset_sha256": "a" * 64, "supervised_tokens_train": 1000}), encoding="utf-8")
    rec_path.write_text(rec_text.replace("dataset_sha256: null", f"dataset_sha256: {'a' * 64}"), encoding="utf-8")

    monkeypatch.setattr(g, "load_arm", lambda _p: dataclasses.replace(g0_cur, run=dataclasses.replace(g0_cur.run, dataset_sha256="a" * 64)))
    monkeypatch.setattr(g, "verify_dataset_dir", lambda _p, _s: {"sha256": _s, "rows": 1200})
    monkeypatch.setattr(g, "load_arm_start", lambda _r, _m, _p: types.SimpleNamespace(binding={"ok": True}, master={}, scales={}, zero_points={}))
    monkeypatch.setattr(g, "checkpoint_mobility", lambda *_a, **_k: {"changed_fraction": 0.01})
    monkeypatch.setattr(g, "code_mobility", lambda *_a, **_k: {"changed_fraction": 0.01})
    monkeypatch.setattr(g.screen, "baseline_problems", lambda _b: [])
    monkeypatch.setattr(g.screen, "evaluate_gate", lambda _b, _p: {"decision": "continue"})
    monkeypatch.setattr(g.wave_d, "stage_master", lambda *_a, **_k: {"decoder_master": {"sha256": "f" * 64}})
    monkeypatch.setattr("safetensors.torch.load_file", lambda _p: {})

    calls: list[tuple[str, list[str]]] = []

    def fake_child(cmd, argv, out):
        calls.append((cmd, list(argv)))
        if cmd == "screen-job":
            return {"passed": True, "fake_quant_sha256": "e" * 64, "math": {"correct": 10, "n": 20}, "mcq": {"correct": 10, "n": 20}}
        if cmd == "stage-job":
            return {
                "passed": True,
                "final_step": 75,
                "final_checkpoint": str(tmp_path / "ckpt75"),
                "eval_losses": [{"step": 0, "eval_loss": 0.5}, {"step": 75, "eval_loss": 0.45}],
                "gradients": {},
                "grad_norms": {"75": 0.2},
                "peak_reserved_bytes": 1024,
                "unmasked_tokens_seen": 500,
            }
        raise AssertionError(cmd)

    monkeypatch.setattr(g, "run_child", fake_child)
    pub = tmp_path / "publish"
    rc = g.train_job(argparse.Namespace(
        recipe=str(rec_path),
        dataset=str(ds_dir),
        dataset_manifest=str(tmp_path / "ds_manifest.json"),
        master=str(tmp_path / "start_master.safetensors"),
        affine_params=str(tmp_path / "affine.safetensors"),
        publish_dir=str(pub),
        stop_at_step=None,
        stop_at_pause=True,
        bucket=None,
        remote=None,
        stock=str(tmp_path / "stock"),
    ))
    assert rc == 0
    rep = json.loads((pub / "train_report.json").read_text(encoding="utf-8"))
    assert rep["passed"] is True
    assert rep["smoke"] is False
    assert rep["stop_at_pause"] is True
    assert rep["stopped_at_pause"] is True
    assert rep["stopped_by_gate"] is False
    assert rep["final_step"] == 75
    assert [c[0] for c in calls] == ["screen-job", "stage-job", "screen-job"]
    # Confirm full screens ran (NO --limit-math smoke flag!)
    assert "--limit-math" not in calls[0][1] and "--limit-math" not in calls[2][1]
