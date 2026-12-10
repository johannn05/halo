"""CPU tests for the Wave G Modal launcher: the Volume layout, the start master against its checksums.json, the
budget arithmetic of the fixed timeouts, the refusals of the plan (namespace, cap, balance, G0 not fixed), the
container commands, the in-container input check and seal, and a messages-schema G1 through build-g1 and match-g0.
Nothing here starts a Modal function or reads the Volume."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import wave_g_protocol as protocol  # noqa: E402
import wave_g_train as g  # noqa: E402
import wave_g_train_modal as gm  # noqa: E402

pytestmark = pytest.mark.cpu

G1 = REPO_ROOT / "configs" / "edgethink" / "wave_g_g1.yaml"
G0 = REPO_ROOT / "configs" / "edgethink" / "wave_g_g0.yaml"
C109 = "c109dac12f1c4f587287b9bad03594c80b38696b317ac5ca134e9e79e139bc34"
START_REMOTE = "h3_qat_23/train/decoder_master.safetensors"
SCHEDULE_150 = {"max_steps": 150, "warmup_steps": 11, "save_steps": 75, "eval_steps": 30}


def with_run(arm: g.Arm, **changes) -> g.Arm:
    return dataclasses.replace(arm, run=dataclasses.replace(arm.run, **changes))


def at_150_steps(arm: g.Arm, **changes) -> g.Arm:
    arm = dataclasses.replace(arm, halo={**arm.halo, **SCHEDULE_150})
    return with_run(arm, pause_step=75, held_out_loss_steps=(0, 30, 60, 75, 90, 120, 150), **changes)


def words_measure(row):
    messages = json.loads(row["messages"])
    supervised = sum(len(str(m.get("content", "")).split()) for m in messages if m["role"] == "assistant")
    return supervised + 10, supervised


def flat_row(row_id: str, words: int, category: str) -> dict:
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": " ".join(["w"] * words)}]
    return {"id": row_id, "category": category, "source": "test", "messages": json.dumps(messages), "tools": None}


def conversation_row(row_id: str, words: int) -> dict:
    """A curated row in the messages schema: the conversation as a list, with its thinking flag."""
    return {"id": row_id, "source": "curated", "thinking": True,
            "messages": [{"role": "user", "content": "solve"},
                         {"role": "assistant", "content": " ".join(["s"] * words)}]}  # fmt: skip


def curated_spec(tmp_path: Path, *, conversation: bool = True) -> dict:
    new = [conversation_row(f"curated/{i}", 600 + (i * 37) % 900) if conversation
           else flat_row(f"curated/{i}", 600 + (i * 37) % 900, "math") for i in range(700)]  # fmt: skip
    replay = [flat_row(f"general_qa/{i}", 100 + (i * 29) % 300, "general_qa") for i in range(1200)]
    g.write_jsonl(tmp_path / "curated.jsonl", new)
    g.write_jsonl(tmp_path / "replay.jsonl", replay)
    return {"components": [
        {"name": "curated", "kind": "new", "path": str(tmp_path / "curated.jsonl"), "target_share": 0.70,
         "g0_stratum": "math"},
        {"name": "replay", "kind": "replay", "path": str(tmp_path / "replay.jsonl"), "target_share": 0.30,
         "categories": ["general_qa", "instruction_following", "tool_calling"]},
    ]}  # fmt: skip


def pool_rows() -> list[dict]:
    rows = [flat_row(f"general_qa/{i}", 100 + (i * 29) % 300, "general_qa") for i in range(900)]
    return rows + [flat_row(f"pool_math/{i}", 400 + (i * 41) % 1300, "math") for i in range(3000)]


@pytest.fixture
def arms(tmp_path, monkeypatch):
    """A locked G1 and the G0 match-g0 built for it, at 150 steps, with the screen in a temporary file."""
    screen = tmp_path / "screen.jsonl"
    screen.write_text('{"id": "s"}\n', encoding="utf-8")
    monkeypatch.setattr(g.screen, "SCREEN_FILE", screen)
    heldout = [flat_row(f"held/{i}", 20, "math") for i in range(3)]
    g1_rows, report = g.build_g1(curated_spec(tmp_path, conversation=False), 150, words_measure)
    g1_manifest = g.write_dataset(tmp_path / "g1", g1_rows, heldout, report)
    g0_rows, g0_report = g.match_g0(g1_rows, pool_rows(), words_measure)
    assert g0_rows is not None, g0_report
    g0_report["supervised_tokens_train"] = g0_report["g0"]["supervised_tokens"]
    g0_manifest = g.write_dataset(tmp_path / "g0", g0_rows, heldout, g0_report)
    g1 = at_150_steps(g.load_arm(G1), dataset_dir=str(tmp_path / "g1"), dataset_sha256=g1_manifest["dataset_sha256"])
    g0 = at_150_steps(g.load_arm(G0), dataset_dir=str(tmp_path / "g0"), dataset_sha256=g0_manifest["dataset_sha256"])
    return g1, g0


# ---------------------------------------------------------------------------
# Layout and the start master
# ---------------------------------------------------------------------------


def test_layout_reads_the_volume_copies_and_writes_only_under_its_own_namespace():
    paths = gm.layout(g.load_arm(G1).run)
    assert paths.namespace == "runs/wave_g_g1_v1"
    assert (paths.inputs, paths.train, paths.smoke) == tuple(f"runs/wave_g_g1_v1/{name}" for name in
                                                             ("inputs", "train", "smoke"))  # fmt: skip
    assert paths.master == "masters/h3_qat_23/decoder_master.safetensors"
    assert paths.checksums == "masters/h3_qat_23/checksums.json"
    assert paths.affine_params == "b200_smoke_23/inputs_h3_qat_23/affine_params_conv_w4_h3_affine.safetensors"
    assert gm.layout(g.load_arm(G0).run).namespace == "runs/wave_g_g0_v1"


def test_the_grid_is_the_one_the_b200_pack_staged():
    smoke = pytest.importorskip("modal_b200_smoke_23")
    assert gm.mounted(gm.layout(g.load_arm(G1).run).affine_params) == smoke.AFFINE_PARAMS
    assert smoke.MASTER_DIR == gm.mounted(gm.VOLUME_MASTERS[START_REMOTE])


def test_layout_refuses_a_start_or_grid_without_a_volume_copy_and_a_tag_that_is_not_a_name():
    run = g.load_arm(G1).run
    with pytest.raises(ValueError, match="no Volume copy"):
        gm.layout(dataclasses.replace(run, start_master_remote="conv_w4_23/train/decoder_master.safetensors"))
    with pytest.raises(ValueError, match="no Volume copy"):
        gm.layout(dataclasses.replace(run, affine_params_remote="elsewhere/grid.safetensors"))
    with pytest.raises(ValueError, match="plain name"):
        gm.layout(dataclasses.replace(run, tag="../h3_qat_23"))


@pytest.fixture
def small_start(tmp_path, monkeypatch):
    """The recorded start master shrunk to 16 bytes so a real file can stand in for it."""
    master = tmp_path / "decoder_master.safetensors"
    master.write_bytes(b"0123456789abcdef")
    sha = hashlib.sha256(master.read_bytes()).hexdigest()
    monkeypatch.setitem(g.START_MASTERS, START_REMOTE, dataclasses.replace(g.START_MASTERS[START_REMOTE], sha256=sha,
                                                                           bytes=16))  # fmt: skip
    checksums = tmp_path / "checksums.json"
    checksums.write_text(json.dumps({"decoder_master.safetensors": {"sha256": sha, "bytes": 16}}), encoding="utf-8")
    run = dataclasses.replace(g.load_arm(G1).run, start_master_sha256=sha)
    return master, checksums, run, sha


def test_the_start_master_must_match_its_checksums_json_the_arm_pin_and_its_size(small_start):
    master, checksums, run, sha = small_start
    found = gm.require_start_master(master, checksums, run)
    assert found["sha256"] == sha and found["bytes"] == 16 and found["matches_checksums_json"]
    checksums.write_text(json.dumps({"decoder_master.safetensors": {"sha256": "0" * 64, "bytes": 16}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="digests disagree"):
        gm.require_start_master(master, checksums, run)
    checksums.write_text(json.dumps({"decoder_master.safetensors": {"sha256": sha, "bytes": 16}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="digests disagree"):
        gm.require_start_master(master, checksums, dataclasses.replace(run, start_master_sha256=C109))
    with pytest.raises(RuntimeError, match="hashes to"):
        gm.require_start_master(master, checksums, run, sha256=lambda path: "f" * 64)
    master.write_bytes(b"short")
    with pytest.raises(RuntimeError, match="bytes"):
        gm.require_start_master(master, checksums, run)
    checksums.unlink()
    with pytest.raises(RuntimeError, match="never verified"):
        gm.require_start_master(master, checksums, run)


def test_the_real_start_record_is_wave_ds_master():
    recorded = g.START_MASTERS[START_REMOTE]
    assert (recorded.sha256, recorded.bytes) == (C109, 7_780_467_752)
    assert g.load_arm(G1).run.start_master_sha256 == recorded.sha256


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------


def test_list_price_and_the_timeouts_hold_the_caps():
    per_second = gm.usd_per_second()
    assert per_second == pytest.approx(0.001386 + 4 * 0.0000131 + 64 * 0.00000222)
    assert per_second * 3600 == pytest.approx(5.69, abs=0.005)
    gate, problems = gm.budget(200, None, 4.00)
    assert problems == [] and gate["timeout_minutes"] == gm.TRAIN_TIMEOUT_MINUTES == 42
    assert gate["worst_case_dollars"] == pytest.approx(42 * 60 * per_second, abs=1e-4) and gate["worst_case_dollars"] <= 4.00
    assert gate["expected_seconds"] == pytest.approx(g.expected_training_seconds(200) + gm.CONTAINER_START_SECONDS)
    # The HF arm's 48 minutes cost more than its cap at Modal's rate.
    _, problems = gm.budget(200, None, 4.00, timeout_minutes=48)
    assert any("over the $4.00 cap" in problem for problem in problems)
    smoke, problems = gm.budget(200, None, 4.00, smoke=True)
    assert problems == [] and smoke["timeout_minutes"] == 20 and smoke["cap_dollars"] == gm.SMOKE_CAP_DOLLARS
    assert smoke["worst_case_dollars"] <= 2.00 and smoke["expected_seconds"] == gm.SMOKE_JOB_SECONDS + 90


def test_expected_time_past_ninety_percent_of_the_timeout_is_refused():
    per_step = g.WAVE_D_SUPERVISED_TOKENS_PER_STEP
    _, problems = gm.budget(200, int(1.15 * per_step * 200), 4.00)
    assert problems == []
    _, problems = gm.budget(200, int(1.5 * per_step * 200), 4.00)
    assert any("over 90% of the 42-minute timeout" in problem for problem in problems)


def test_the_balance_holds_the_worst_case_on_top_of_what_was_spent():
    _, problems = gm.budget(200, None, 4.00, spent_dollars=4.80)
    assert problems == []
    _, problems = gm.budget(200, None, 4.00, spent_dollars=4.85)
    assert any("Modal balance" in problem for problem in problems)
    _, problems = gm.budget(200, None, 4.00, spent_dollars=-1.0)
    assert any("not negative" in problem for problem in problems)


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


def test_a_locked_g1_with_its_g0_plans_clean_and_runs_wave_g_trains_job_on_the_volume(arms):
    g1, g0 = arms
    record = gm.plan_record(g1, g0_arm=g0)
    assert record["problems"] == [] and record["launchable"], record["problems"]
    copy, job, sealing = record["train_commands"]
    assert copy[-1].endswith("cp /mnt/halo/runs/wave_g_g1_v1/inputs/screen.jsonl /tmp/bundle_io/screen.jsonl")
    assert job[2].endswith("/scripts/edgethink/wave_g_train.py") and job[3] == "train-job"
    flags = dict(zip(job[4::2], job[5::2]))
    assert flags["--master"] == "/mnt/halo/masters/h3_qat_23/decoder_master.safetensors"
    assert flags["--publish-dir"] == "/mnt/halo/runs/wave_g_g1_v1/train"
    assert flags["--stock"] == gm.base.STOCK_SNAPSHOT and flags["--dataset"].startswith("/mnt/halo/runs/wave_g_g1_v1/")
    assert "--bucket" not in job and "--stop-at-step" not in job
    assert sealing[3:] == ["seal", "--publish-dir", "/mnt/halo/runs/wave_g_g1_v1/train"]
    check = record["check_commands"][0]
    checks = dict(zip(check[4::2], check[5::2]))
    assert checks["--checksums"] == "/mnt/halo/masters/h3_qat_23/checksums.json"
    assert checks["--publish-dir"] == "/mnt/halo/runs/wave_g_g1_v1/train"
    assert checks["--screen-sha256"] == hashlib.sha256(g.screen.SCREEN_FILE.read_bytes()).hexdigest()
    # The arm keeps the HF job's 48 minutes; that limit is not the Modal function's and is not reported.
    assert not any("h200 job" in problem for problem in record["problems"])


def test_a_smoke_writes_to_its_own_folder_and_checks_that_one_empty(arms):
    g1, _ = arms
    record = gm.plan_record(g1, smoke_step=5)
    assert record["stage"] == "smoke" and record["problems"] == []
    job = record["train_commands"][1]
    assert job[job.index("--stop-at-step") + 1] == "5"
    assert job[job.index("--publish-dir") + 1] == "/mnt/halo/runs/wave_g_g1_v1/smoke"
    check = record["check_commands"][0]
    assert check[check.index("--publish-dir") + 1] == "/mnt/halo/runs/wave_g_g1_v1/smoke"
    assert any("no 2 steps" in p for p in gm.plan_record(g1, smoke_step=149)["problems"])


def test_an_existing_output_folder_is_refused_but_a_smoke_beside_it_is_not(arms):
    g1, g0 = arms
    existing = ["runs/wave_g_g1_v1/inputs/dataset_manifest.json", "runs/wave_g_g1_v1/smoke/train_report.json"]
    assert gm.plan_record(g1, g0_arm=g0, existing=existing)["problems"] == []
    record = gm.plan_record(g1, g0_arm=g0, existing=[*existing, "runs/wave_g_g1_v1/train/train_report.json"])
    assert any("already exists on the Volume" in problem for problem in record["problems"])
    assert any("already exists" in p for p in gm.plan_record(g1, smoke_step=5, existing=existing)["problems"])


def test_g1_is_refused_until_its_g0_is_locked_and_matched_to_these_rows(arms, tmp_path):
    g1, g0 = arms
    assert "no G0 arm was given" in " ".join(gm.plan_record(g1)["problems"])
    unlocked = gm.plan_record(g1, g0_arm=with_run(g0, dataset_sha256=None))["problems"]
    assert any(problem.startswith("G0 is not locked") for problem in unlocked)
    other_schedule = dataclasses.replace(g0, halo={**g0.halo, "learning_rate": 2.5e-6})
    assert any("optimizer, schedule and seed" in p for p in gm.g0_prespecification_problems(g1, other_schedule))
    assert any("pause_step" in p for p in gm.g0_prespecification_problems(g1, with_run(g0, pause_step=50)))
    # A G0 matched to other G1 rows: rewrite G1's manifest as if G1 had been rebuilt.
    manifest = json.loads((Path(g1.run.dataset_dir) / g.MANIFEST_FILE).read_text(encoding="utf-8"))
    (Path(g1.run.dataset_dir) / g.MANIFEST_FILE).write_text(
        json.dumps({**manifest, "supervised_tokens_train": manifest["supervised_tokens_train"] + 1}), encoding="utf-8"
    )
    assert any("matched to other G1 rows" in p for p in gm.g0_prespecification_problems(g1, g0))


def test_the_g0_replay_rows_must_be_g1s(arms):
    g1, g0 = arms
    rows = g.read_jsonl(Path(g0.run.dataset_dir) / g.ROWS_FILE)
    first = next(index for index, row in enumerate(rows) if row[g.RUN_KEY]["kind"] == "replay")
    rows[first] = {**rows[first], "id": "general_qa/other"}
    g.write_jsonl(Path(g0.run.dataset_dir) / g.ROWS_FILE, rows)
    problems = gm.g0_prespecification_problems(g1, g0)
    assert "G0's replay rows are not G1's" in problems
    assert any(problem.startswith("G0: ") and "the arm pins" in problem for problem in problems)


def test_a_g0_deviation_needs_match_g0s_unmatched_report(arms):
    g1, g0 = arms
    unlocked = with_run(g0, dataset_sha256=None)
    refused = gm.plan_record(g1, g0_arm=unlocked, no_g0_deviation="DEVIATIONS #7")["problems"]
    assert any("--no-g0-deviation needs" in problem for problem in refused)
    (Path(g0.run.dataset_dir) / gm.G0_UNMATCHED_REPORT).write_text(json.dumps({"matched": False}), encoding="utf-8")
    record = gm.plan_record(g1, g0_arm=unlocked, no_g0_deviation="DEVIATIONS #7")
    assert record["problems"] == [] and record["g0_deviation"] == "DEVIATIONS #7"
    locked = gm.plan_record(g1, g0_arm=g0, no_g0_deviation="DEVIATIONS #7")["problems"]
    assert any("--no-g0-deviation needs" in problem for problem in locked)


def test_the_plan_keeps_every_arm_refusal_of_wave_g_train(arms):
    g1, g0 = arms
    record = gm.plan_record(with_run(g1, start_master_sha256="0" * 64), g0_arm=g0)
    assert any("wrong master hash" in problem for problem in record["problems"])
    record = gm.plan_record(with_run(g1, output_remote="h3_qat_23/train"), g0_arm=g0)
    assert any("earlier lineage" in problem for problem in record["problems"])
    assert not gm.plan_record(g.load_arm(G1))["launchable"]  # the committed arm pins no dataset yet


def test_spent_dollars_past_the_balance_refuse_the_launch(arms):
    g1, g0 = arms
    record = gm.plan_record(g1, g0_arm=g0, spent_dollars=6.0)
    assert any("Modal balance" in problem for problem in record["problems"]) and not record["launchable"]


# ---------------------------------------------------------------------------
# Inside the containers
# ---------------------------------------------------------------------------


def write_recipe(tmp_path: Path, arm: g.Arm) -> Path:
    import yaml

    body = yaml.safe_load(Path(G1).read_text(encoding="utf-8"))
    body["wave_g"] = {**body["wave_g"], **{key: (list(value) if isinstance(value, tuple) else value)
                                           for key, value in dataclasses.asdict(arm.run).items()}}  # fmt: skip
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def test_the_input_check_passes_on_pinned_inputs_and_stops_on_the_first_mismatch(arms, small_start, tmp_path):
    g1, _ = arms
    master, checksums, run, sha = small_start
    inputs = tmp_path / "volume_inputs"
    inputs.mkdir()
    import shutil

    shutil.copytree(Path(g1.run.dataset_dir) / g.DATASET_DIR, inputs / g.DATASET_DIR)
    shutil.copy2(Path(g1.run.dataset_dir) / g.MANIFEST_FILE, inputs / "dataset_manifest.json")
    shutil.copy2(g.screen.SCREEN_FILE, inputs / gm.SCREEN_NAME)
    grid = tmp_path / "grid.safetensors"
    grid.write_bytes(b"grid")
    arm = with_run(g1, start_master_sha256=sha, affine_params_sha256=hashlib.sha256(b"grid").hexdigest())
    recipe = write_recipe(tmp_path, arm)
    screen_sha = hashlib.sha256(g.screen.SCREEN_FILE.read_bytes()).hexdigest()

    def args(**changes):
        values = dict(recipe=str(recipe), master=str(master), checksums=str(checksums), affine_params=str(grid),
                      inputs=str(inputs), screen_sha256=screen_sha, publish_dir=str(tmp_path / "train"),
                      out=str(tmp_path / "check.json"))  # fmt: skip
        return argparse.Namespace(**{**values, **changes})

    assert gm.verify_inputs(args()) == 0
    record = json.loads((tmp_path / "check.json").read_text(encoding="utf-8"))
    assert record["passed"] and record["start_master"]["sha256"] == sha and record["dataset"]["rows_train"] == 1200
    assert gm.verify_inputs(args(screen_sha256="0" * 64)) == 1
    assert "screen" in json.loads((tmp_path / "check.json").read_text(encoding="utf-8"))["error"]
    grid.write_bytes(b"other")
    assert gm.verify_inputs(args()) == 1
    assert "affine grid" in json.loads((tmp_path / "check.json").read_text(encoding="utf-8"))["error"]
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "train_report.json").write_text("{}", encoding="utf-8")
    assert gm.verify_inputs(args()) == 1
    assert "not empty" in json.loads((tmp_path / "check.json").read_text(encoding="utf-8"))["error"]


def test_seal_writes_checksums_only_for_a_passed_job_and_the_file_it_hashed(small_start, tmp_path):
    master, _, _, sha = small_start
    publish = tmp_path / "published"
    publish.mkdir()
    (publish / "decoder_master.safetensors").write_bytes(master.read_bytes())
    report = {"passed": True, "decoder_master": {"sha256": sha}, "final_snap_sha256": "f" * 64}
    (publish / "train_report.json").write_text(json.dumps(report), encoding="utf-8")
    assert gm.seal(argparse.Namespace(publish_dir=str(publish))) == 0
    sums = json.loads((publish / gm.CHECKSUMS_FILE).read_text(encoding="utf-8"))
    assert sums["decoder_master.safetensors"] == {"sha256": sha, "bytes": 16} and "train_report.json" in sums
    (publish / gm.CHECKSUMS_FILE).unlink()
    (publish / "train_report.json").write_text(json.dumps({**report, "decoder_master": {"sha256": "0" * 64}}),
                                               encoding="utf-8")  # fmt: skip
    assert gm.seal(argparse.Namespace(publish_dir=str(publish))) == 1 and not (publish / gm.CHECKSUMS_FILE).exists()
    (publish / "train_report.json").write_text(json.dumps({**report, "passed": False}), encoding="utf-8")
    assert gm.seal(argparse.Namespace(publish_dir=str(publish))) == 1 and not (publish / gm.CHECKSUMS_FILE).exists()


def test_train_job_reads_the_given_stock_snapshot_and_never_downloads(tmp_path, monkeypatch):
    import huggingface_hub

    arm = with_run(g.load_arm(G1), dataset_sha256="d" * 64)
    monkeypatch.setattr(g, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(g, "verify_dataset_dir", lambda folder, sha: {"dataset_sha256": sha})
    monkeypatch.setattr(g, "load_arm", lambda path: arm)
    monkeypatch.setattr(g, "load_arm_start", lambda run, master, params: g.wave_d.HybridStart({}, {}, {}, {}))
    seen = []

    def child(command, arguments, out):
        seen.append(list(arguments))
        raise RuntimeError("stopped after the first child")

    monkeypatch.setattr(g, "run_child", child)
    for name in ("master.safetensors", "params.safetensors"):
        (tmp_path / name).write_bytes(b"x")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"dataset_sha256": "d" * 64}), encoding="utf-8")
    args = argparse.Namespace(
        recipe="configs/edgethink/wave_g_g1.yaml", dataset="/io/dataset", dataset_manifest=str(manifest),
        master=str(tmp_path / "master.safetensors"), affine_params=str(tmp_path / "params.safetensors"),
        publish_dir=str(tmp_path / "published"), stop_at_step=None, bucket=None, remote=None,
        stock=str(tmp_path / "volume_stock"),
    )  # fmt: skip
    assert g.train_job(args) == 1
    report = json.loads((tmp_path / "published" / "train_report.json").read_text(encoding="utf-8"))
    assert report["error"] == "RuntimeError: stopped after the first child"
    assert seen[0][seen[0].index("--stock") + 1] == str(tmp_path / "volume_stock")


# ---------------------------------------------------------------------------
# A messages-schema G1 through build-g1 and match-g0
# ---------------------------------------------------------------------------


def test_a_messages_schema_g1_builds_and_its_g0_matches(tmp_path):
    pytest.importorskip("finalize_training_mix")
    rows, report = g.build_g1(curated_spec(tmp_path), 150, words_measure)
    assert len(rows) == protocol.EFFECTIVE_BATCH * 150 and report["problems"] == []
    curated = [row for row in rows if row[g.RUN_KEY]["kind"] == "new"]
    assert curated and all(isinstance(row["messages"], str) and row["category"] == "curated" for row in curated)
    assert abs(report["components"]["replay"]["share_of_supervised_tokens"] - 0.30) <= g.SHARE_TOLERANCE
    g.write_jsonl(tmp_path / "rows.jsonl", rows)
    g0_rows, g0_report = g.match_g0(g.read_jsonl(tmp_path / "rows.jsonl"), pool_rows(), words_measure)
    assert g0_rows is not None and g0_report["identical_update_count"] and g0_report["identical_replay_ids"]
    assert abs(g0_report["g0"]["supervised_tokens"] / g0_report["g1"]["supervised_tokens"] - 1) <= 0.02


def test_a_messages_schema_row_needs_its_thinking_flag(tmp_path):
    pytest.importorskip("finalize_training_mix")
    spec = curated_spec(tmp_path)
    rows = g.read_jsonl(tmp_path / "curated.jsonl")
    rows[0].pop("thinking")
    g.write_jsonl(tmp_path / "curated.jsonl", rows)
    with pytest.raises(KeyError, match="thinking"):
        g.build_g1(spec, 150, words_measure)


def test_match_g0_refuses_a_raw_messages_file_and_names_build_g1(tmp_path):
    raw = [conversation_row(f"curated/{i}", 50) for i in range(8)]
    with pytest.raises(ValueError, match="run build-g1"):
        g.match_g0(raw, pool_rows(), words_measure)


# ---------------------------------------------------------------------------
# The plan file
# ---------------------------------------------------------------------------


def test_the_g1_gate_adds_the_relaxed_floor_and_keeps_the_registered_thresholds():
    plan = json.loads((REPO_ROOT / "configs" / "edgethink" / "wave_g_training_plan.json").read_text(encoding="utf-8"))
    screen = plan["screening_seed0"]
    retention = screen["retention_all_required"]
    assert retention["relaxed_math"]["at_least_correct"] == 84 <= screen["baseline_counts"]["relaxed_math"] - 2
    assert (retention["ifeval"]["at_least_correct"], retention["bfcl"]["at_least_correct"],
            retention["strict_math"]["at_least_correct"], retention["mmlu_pro_non_math"]["at_least_correct"]) == (
        127, 138, 82, 144)  # fmt: skip
    efficiency = screen["positive_if_any"]["efficiency"]
    assert efficiency["without_correctness_loss"] == {"relaxed_math_at_least": 86, "strict_math_at_least": 85}
    gate = " ".join(plan["g1_first_gate"]["qualifies_when_all"])
    for text in ("relaxed math >= 84/150", ">= +3 of 160", "5,914,469,108 bytes", "+-0.05 GiB", "final_snap_sha256"):
        assert text in gate
    modal_costs = plan["costs"]["modal_vs_hf"]["items"]
    assert modal_costs["g1_training"]["modal_worst"] == round(42 * 60 * gm.usd_per_second(), 2)
    assert modal_costs["g1_training"]["hf_light"] == round(g.expected_training_seconds(200) * 5.0 / 3600, 2)
    assert plan["deferred_future_research"]["status"].startswith("deferred until after the freeze")
