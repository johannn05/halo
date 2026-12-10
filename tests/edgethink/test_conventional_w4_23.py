"""CPU tests for the conventional W4 control: its grid, its recipe, the loader route, staging and the two jobs."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import conventional_w4_23 as control  # noqa: E402
import deploy_bench_22f as bench  # noqa: E402
import hf_jobs_bundle as bundles  # noqa: E402
import launcher_common as common  # noqa: E402
import train_sft  # noqa: E402

from quantization.fixed_clip import load_exploratory_quantizer  # noqa: E402

pytestmark = pytest.mark.cpu
SPEC = load_exploratory_quantizer(REPO_ROOT / control.QUANTIZER_FILE)
RECIPES = REPO_ROOT / "configs" / "edgethink" / "recipes"
PACK_22F = bench.LOG_DIR / "bench" / "stock_controls" / f"{control.DEPLOY_TARGET}_pack.json"
needs_local_22f = pytest.mark.skipif(
    not PACK_22F.exists() or not (control.GENERATION_DIR / "retention" / "requests.jsonl").exists(),
    reason="the #22F logs and frozen request files are local, not tracked",
)


def same(left: torch.Tensor, right: torch.Tensor) -> bool:
    return bool(torch.equal(left, right))


# ---------------------------------------------------------------------------
# Grid and recipe
# ---------------------------------------------------------------------------


def test_grid_is_plain_symmetric_w4_g64_on_every_kind():
    assert SPEC["group_size"] == 64 and set(SPEC["bits_by_kind"].values()) == {4}
    assert set(SPEC["scale_policy_by_kind"].values()) == {"dynamic_absmax"}
    assert SPEC["fixed_clip_kinds"] == [] and SPEC["clip_factors"] is None
    decoder = bench.DECODERS[bench.TARGETS[control.DEPLOY_TARGET].decoder]
    assert (decoder.source, decoder.group_size, decoder.affine) == ("stock", 64, False)
    assert {bench.grid_bits("stock_w4", path, bench.load_b1_spec()) for path in control.decoder_weight_keys()} == {4}


@needs_local_22f
def test_reference_digest_is_the_decoder_22f_served_from_stock():
    pack = json.loads(PACK_22F.read_text("utf-8"))
    assert SPEC["reference_snapped_decoder_linear_sha256"] == pack["served_decoder_linear_sha256"]


@pytest.mark.parametrize("other", ["sft_b1_21a_shortest_natural", "affine_sft_23_orig", "affine_sft_23_cpdi"])
def test_recipe_trains_as_the_w3_arms_do(other):
    path = RECIPES / f"{other}.yaml"
    if not path.exists():
        pytest.skip(f"{path.name} is not in this checkout")
    halo, edge = common.load_recipe(REPO_ROOT / control.RECIPE)
    other_halo, _ = common.load_recipe(path)
    plan = train_sft.validate_sft_recipe(halo, edge)
    assert plan["mask_assistant_header"] is True and plan["halo_script"] == "scripts/training/sft.py"
    assert not set(common.START_KEYS) & set(edge)
    moved = {"model_name_or_path", "dataset", "output_dir", "run_name", "save_steps"}
    differing = {key for key in set(halo) | set(other_halo) if halo.get(key) != other_halo.get(key)}
    assert differing <= moved, differing


def test_decoder_keys_are_the_258_quantized_linears():
    keys = control.decoder_weight_keys()
    assert len(keys) == len(set(keys)) == 258
    assert all(key.startswith("model.language_model.layers.") and key.endswith(".weight") for key in keys)


# ---------------------------------------------------------------------------
# The loader route
# ---------------------------------------------------------------------------


def fake_run(tmp_path, monkeypatch, *, call_collator=True, digest=None):
    calls: dict = {"order": []}
    model = object()
    monkeypatch.setattr(common, "wrap_student", lambda loaded, quantizer: calls.setdefault("wrapped", quantizer) and {})
    monkeypatch.setattr(common, "staged_runner", lambda state, stop: lambda original: original)
    monkeypatch.setattr(
        train_sft, "header_masking_sft_collator",
        lambda original, holder: lambda *a, **k: holder.setdefault("collator", types.SimpleNamespace(stats={"rows": 3})),
    )  # fmt: skip
    module = types.SimpleNamespace(
        load_policy_model=lambda: (model, "tokenizer"),
        run_trainer=lambda: calls["order"].append("train"),
        _flat_text_collator=lambda: None,
    )

    def main():
        module.load_policy_model()
        calls["order"].append("loaded")
        if call_collator:
            module._flat_text_collator()
        module.run_trainer()

    module.main = main

    def apply(loaded, spec):
        assert loaded is model
        calls["order"].append("apply")
        return {"exploratory": spec["name"], "group_size": spec["group_size"]}

    def verify(loaded, spec, device):
        calls["order"].append("verify")
        if digest is None:
            raise ValueError("the wrapped stock weights do not snap to the reference")
        return digest

    halo = {"output_dir": str(tmp_path / "run")}
    plan = {"halo_script": "scripts/training/sft.py", "output_dir": halo["output_dir"], "stage": "sft",
            "quantizer": common.QUANTIZER}  # fmt: skip
    state = control.run_training(halo, plan, SPEC, module=module, enable_attn=lambda: None, apply=apply,
                                 verify_snap=verify)  # fmt: skip
    return state, calls


def test_training_applies_the_w4_grid_and_checks_the_stock_snap_before_any_step(tmp_path, monkeypatch):
    state, calls = fake_run(tmp_path, monkeypatch, digest="d" * 64)
    assert calls["order"] == ["apply", "verify", "loaded", "train"]
    assert state["step0_snap_sha256"] == "d" * 64 and state["header_masking_stats"] == {"rows": 3}
    sidecar = json.loads((tmp_path / "run" / common.QUANTIZER_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar["exploratory"] == "conventional_w4_g64" and sidecar[common.STEP0_SNAP_KEY] == "d" * 64
    assert sidecar["quantizer"]["group_size"] == 64


def test_training_never_starts_on_a_wrong_stock_snap(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="do not snap to the reference"):
        fake_run(tmp_path, monkeypatch, digest=None)
    assert not (tmp_path / "run" / common.QUANTIZER_SIDECAR).exists()


def test_training_refuses_a_run_whose_header_was_not_masked(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="was not masked"):
        fake_run(tmp_path, monkeypatch, call_collator=False, digest="d" * 64)


# ---------------------------------------------------------------------------
# Staging the decoder alone
# ---------------------------------------------------------------------------

KEYS = ["dec.a.weight", "dec.b.weight"]


def stock_tensors() -> dict[str, torch.Tensor]:
    return {"dec.a.weight": torch.zeros(2, 2), "dec.b.weight": torch.ones(2, 2), "embed": torch.arange(4.0),
            "vision": torch.full((2,), 3.0)}  # fmt: skip


def test_decoder_masters_and_overlay_rebuild_the_trained_model():
    stock = stock_tensors()
    trained = {**stock, "dec.a.weight": torch.full((2, 2), 5.0), "dec.b.weight": torch.full((2, 2), 6.0)}
    del trained["vision"]  # a checkpoint may leave out a tensor the stock snapshot holds
    assert control.require_frozen_rest(trained, stock, KEYS, same) == 1
    decoder = control.decoder_masters(trained, KEYS)
    assert list(decoder) == KEYS
    merged = control.overlay_tensors(stock, decoder, KEYS)
    assert all(same(merged[key], trained[key]) for key in trained) and same(merged["vision"], stock["vision"])
    assert same(stock["dec.a.weight"], torch.zeros(2, 2))


def test_a_changed_tensor_outside_the_decoder_is_refused():
    stock = stock_tensors()
    with pytest.raises(ValueError, match="1 tensors outside the decoder linears"):
        control.require_frozen_rest({**stock, "embed": stock["embed"] + 1}, stock, KEYS, same)
    with pytest.raises(ValueError, match="new_head"):
        control.require_frozen_rest({**stock, "new_head": torch.zeros(1)}, stock, KEYS, same)


def test_missing_decoder_weight_is_refused():
    with pytest.raises(ValueError, match="1 decoder weights are not in the checkpoint"):
        control.decoder_masters({"dec.a.weight": torch.zeros(1)}, KEYS)


def test_overlay_refuses_other_keys_and_shapes():
    stock = stock_tensors()
    with pytest.raises(ValueError, match="expected the 2 decoder weights"):
        control.overlay_tensors(stock, {"dec.a.weight": torch.zeros(2, 2)}, KEYS)
    with pytest.raises(ValueError, match="same shape and dtype"):
        control.overlay_tensors(stock, {"dec.a.weight": torch.zeros(3, 2), "dec.b.weight": torch.ones(2, 2)}, KEYS)
    with pytest.raises(ValueError, match="same shape and dtype"):
        control.overlay_tensors(
            stock, {"dec.a.weight": torch.zeros(2, 2, dtype=torch.bfloat16), "dec.b.weight": torch.ones(2, 2)}, KEYS
        )


# ---------------------------------------------------------------------------
# The two jobs
# ---------------------------------------------------------------------------


def test_both_jobs_fit_the_cap_together():
    train, deploy = control.train_bundle(), control.deploy_bundle()
    assert (train.flavor, train.image) == ("h200", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    assert (deploy.flavor, deploy.image) == ("rtx-pro-6000", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    worst = bundles.worst_case_dollars(train) + bundles.worst_case_dollars(deploy)
    assert worst == pytest.approx(55 * 5.0 / 60 + 45 * 2.75 / 60) and worst <= control.HF_CAP_DOLLARS
    assert bundles.require_within_cap(deploy, bundles.worst_case_dollars(train)) == pytest.approx(worst)


def test_staged_decoder_stays_under_the_bucket_guard():
    assert control.DECODER_MASTER_BYTES >= 2 * 3_890_216_960
    assert bundles.require_staging_headroom(66_976_867_090, control.train_bundle().staged_bytes) < 82.5e9


def test_train_job_command_carries_overrides_and_never_touches_train_sft_options():
    bundle = control.train_bundle(["learning_rate=1e-6"], stop_at_step=4)
    assert '--set "learning_rate=1e-6"' in bundle.shell and "--stop-at-step 4" in bundle.shell
    command = bundles.job_command(bundle, "user/bucket")
    assert "--dry-run" in command and "conventional_w4_23.py train-job" in command[-1]


@needs_local_22f
def test_deploy_uploads_are_the_frozen_files():
    uploads = control.deploy_uploads()
    assert sorted(uploads) == ["requests_seed0.jsonl", "sanity.json", "serving_requests.jsonl"]
    assert len(bench.read_jsonl(uploads["requests_seed0.jsonl"])) == 710
    assert len(bench.read_jsonl(uploads["serving_requests.jsonl"])) == 64


@needs_local_22f
def test_deploy_uploads_refuse_a_changed_queue(tmp_path, monkeypatch):
    for name in ("frozen_requests_710_manifest.json", "frozen_serving_manifest.json"):
        (tmp_path / name).write_text((control.LOG_DIR_22F / name).read_text("utf-8"), encoding="utf-8")
    manifest = json.loads((tmp_path / "frozen_requests_710_manifest.json").read_text("utf-8"))
    manifest["seeds"]["0"]["sha256"] = "0" * 64
    (tmp_path / "frozen_requests_710_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(control, "LOG_DIR_22F", tmp_path)
    with pytest.raises(ValueError, match="not the frozen file"):
        control.deploy_uploads()


@pytest.mark.skipif(not control.DATASET.exists(), reason="the training rows are local, not tracked")
def test_submit_defaults_to_a_dry_run(capsys, monkeypatch):
    monkeypatch.setattr(bundles.jobs, "run_cli", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    assert control.main(["submit", "--stage", "train", "--bucket", "user/bucket"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["submitted"] is False and printed["worst_case_dollars"] == 4.58
    assert any("start" in line for line in printed["matched"]["not_matched"])
