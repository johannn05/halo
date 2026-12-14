"""Wave E verification: Holm adjustment, bootstrap p-values, the truncation contrast, seed-averaged pairing and the
digest and listing checks of the durable copies."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "scripts" / "edgethink")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import w3_asym_confirm_21b1 as confirm  # noqa: E402
import wave_e_verify as verify  # noqa: E402

pytestmark = pytest.mark.cpu

SHA = "ab" * 32


def _math_item(strict: bool, tokens: int, truncated: bool = False) -> dict:
    return {
        "strict": strict, "relaxed": strict, "valid_format": not truncated, "tokens": tokens, "truncated": truncated,
        "a1024": strict and tokens <= 1024, "a2048": strict and tokens <= 2048, "a4096": strict and tokens <= 4096,
    }  # fmt: skip


def _record(math: dict, suites: dict) -> dict:
    return {"dir": "synthetic", "per_item": {"dev_math": math, **suites}}


def _records(n: int, flip: int) -> list[dict]:
    """Two seeds of ``n`` problems; ``flip`` shifts which items are right so that seeds differ."""
    out = []
    for seed in range(2):
        math = {f"m{i}": _math_item((i + seed + flip) % 3 != 0, 500 + 300 * i, truncated=(i + flip) % 4 == 0)
                for i in range(n)}  # fmt: skip
        suites = {
            suite: {f"{suite}{i}": (i * (k + 2) + seed * (i % 5) + flip) % 3 != 0 for i in range(n)}
            for k, suite in enumerate(("ifeval", "mmlu_pro_non_math", "bfcl_tool_use"))
        }
        out.append(_record(math, suites))
    return out


def test_holm_adjust_known_values():
    adjusted = verify.holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adjusted == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})


def test_holm_adjust_caps_at_one_and_is_monotone():
    adjusted = verify.holm_adjust({"x": 0.4, "y": 0.5, "z": 0.001})
    assert adjusted["z"] == pytest.approx(0.003)
    assert adjusted["x"] == pytest.approx(0.8)
    assert adjusted["y"] == pytest.approx(0.8)
    assert verify.holm_adjust({"only": 0.7}) == {"only": 0.7}


def test_bootstrap_p_two_sided_tails():
    assert verify.bootstrap_p_two_sided([0.1] * 99) == pytest.approx(2 / 100)
    assert verify.bootstrap_p_two_sided([-0.1, 0.1] * 50) == 1.0
    # 10 of 100 resamples at or below zero: 2 * 11 / 101.
    assert verify.bootstrap_p_two_sided([-0.1] * 10 + [0.2] * 90) == pytest.approx(22 / 101)


def test_rate_replay_reproduces_the_helper_interval():
    arm = [{f"i{k}": float((k * 7 + s) % 3 == 0) for k in range(40)} for s in range(3)]
    base = [{f"i{k}": float((k * 5 + s) % 4 == 0) for k in range(40)} for s in range(3)]
    helper = confirm.paired_bootstrap_rate(arm, base, draws=500, seed=17)
    samples = verify.rate_draws(arm, base, draws=500, seed=17)
    assert verify.percentile_ci(samples) == helper["ci95"]
    assert verify.percentile_ci(verify.rate_draws(arm, base, draws=500, seed=18)) != helper["ci95"]


def test_seed_averaged_pairing_keeps_a_problems_seeds_together():
    # Every problem's seed-averaged difference is exactly 0.5 although no single seed difference is: resampling
    # problems with their seeds attached gives zero width; resampling seeds apart from problems would not.
    arm = [{f"i{k}": float(k % 2 == s) for k in range(30)} for s in range(2)]
    base = [{f"i{k}": 0.0 for k in range(30)} for _ in range(2)]
    helper = confirm.paired_bootstrap_rate(arm, base, draws=300, seed=5)
    assert helper["difference"] == pytest.approx(0.5)
    assert helper["ci95"] == [pytest.approx(0.5), pytest.approx(0.5)]
    assert all(d == pytest.approx(0.5) for d in verify.rate_draws(arm, base, draws=300, seed=5))


def test_truncation_contrast_on_a_tiny_record():
    math_arm = [{"p1": _math_item(True, 100, truncated=True), "p2": _math_item(False, 8192, truncated=True)},
                {"p1": _math_item(True, 100), "p2": _math_item(False, 8192, truncated=True)}]  # fmt: skip
    math_base = [{"p1": _math_item(True, 100), "p2": _math_item(False, 100)} for _ in range(2)]
    arm = [_record(m, {}) for m in math_arm]
    base = [_record(m, {}) for m in math_base]
    result = verify.truncation_contrast(arm, base, draws=200, seed=3)
    # Seed-averaged truncation: arm (0.5, 1.0), base (0, 0); mean paired difference 0.75.
    assert result["arm_mean"] == pytest.approx(0.75)
    assert result["base_mean"] == 0.0
    assert result["difference"] == pytest.approx(0.75)
    assert result["ci95"][0] >= 0.5 and result["ci95"][1] <= 1.0
    assert result["arm_gt_base"] == 2


def test_contrast_rows_cover_every_metric_with_checked_replays_and_holm_on_primary_only():
    arm, base = _records(24, 0), _records(24, 1)
    rows = verify.contrast_rows(arm, base, draws=300)
    assert set(rows) == {metric for metric, *_ in verify.METRICS}
    truncation = rows["dev_math_truncated"]
    expected = 100 * verify.truncation_contrast(arm, base, draws=300, seed=confirm.BOOTSTRAP_SEED + 11)["difference"]
    assert truncation["difference"] == pytest.approx(expected)
    assert truncation["unit"] == "points"
    assert rows["tokens_per_correct_strict"]["unit"] == "tokens"
    for row in rows.values():
        assert 0.0 < row["p_two_sided"] <= 1.0
        assert row["bootstrap"]["draws"] == 300
    contrasts = {"x_minus_a": rows, "x_minus_b": verify.contrast_rows(arm, _records(24, 2), draws=300)}
    family = verify.apply_holm(contrasts)
    assert len(family) == 2 * len(verify.PRIMARY)
    for name, metric_rows in contrasts.items():
        for metric, row in metric_rows.items():
            if metric in verify.PRIMARY:
                assert row["p_holm"] >= row["p_two_sided"]
                assert row["family"] == "primary (Holm)"
            else:
                assert row["p_holm"] is None
                assert row["family"] == "secondary (uncorrected)"


def test_contrast_rows_refuse_a_replay_that_drifts(monkeypatch):
    arm, base = _records(12, 0), _records(12, 1)
    drifted = tuple(
        (metric, where, offset + 1 if metric == "ifeval" else offset, unit, kind)
        for metric, where, offset, unit, kind in verify.METRICS
    )
    monkeypatch.setattr(verify, "METRICS", drifted)
    with pytest.raises(RuntimeError, match="ifeval"):
        verify.contrast_rows(arm, base, draws=200)


def test_read_record_parses_sha256sums_and_find_mentions(tmp_path):
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{SHA}  model.safetensors\n{'cd' * 32}  config.json\n", encoding="utf-8")
    record = verify.read_record(sums)
    assert record == {"model.safetensors": SHA, "config.json": "cd" * 32}
    assert verify.find_mentions({"a": [{"b": SHA}], "c": "x"}, SHA) == [".a[0].b"]


def test_size_matches_human():
    assert verify.size_matches_human(7_780_467_752, "7.2 GiB")
    assert not verify.size_matches_human(7_780_467_752, "7.4 GiB")
    assert verify.size_matches_human(838, "838 B")


def _artifact(**overrides) -> dict:
    base = {
        "name": "toy", "what": "toy", "file": "decoder_master.safetensors", "sha256": SHA, "bytes": 1000,
        "local_file": None, "records": ("rec.json",), "bucket": ("t/decoder_master.safetensors",),
        "volume": ("masters/t/decoder_master.safetensors",), "remote_checksums": ("bucket:t/checksums.json",),
    }  # fmt: skip
    return base | overrides


def test_verify_artifact_confirms_copies_and_remote_checksums(tmp_path):
    (tmp_path / "rec.json").write_text(json.dumps({"master": {"sha256": SHA}}), encoding="utf-8")
    remote = tmp_path / "checksums.json"
    remote.write_text(json.dumps({"decoder_master.safetensors": {"sha256": SHA, "bytes": 1000}}), encoding="utf-8")
    volume = {"masters/t/decoder_master.safetensors": {"type": "file", "size": "1000 B"}}
    result = verify.verify_artifact(
        _artifact(), {"t/decoder_master.safetensors": 1000}, volume, {"bucket:t/checksums.json": remote}, tmp_path
    )
    assert result["durable_copies_confirmed_by_listing"] == [
        "bucket:t/decoder_master.safetensors", "volume:masters/t/decoder_master.safetensors"
    ]
    assert result["remote_sha256_confirmed"] is True

    wrong_size = verify.verify_artifact(_artifact(), {"t/decoder_master.safetensors": 999}, {}, {}, tmp_path)
    assert wrong_size["durable_copies_confirmed_by_listing"] == []
    assert wrong_size["remote_sha256_confirmed"] is False


def test_verify_artifact_refuses_a_record_without_the_digest(tmp_path):
    (tmp_path / "rec.json").write_text(json.dumps({"master": {"sha256": "ef" * 32}}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not name"):
        verify.verify_artifact(_artifact(), {}, {}, {}, tmp_path)


def test_namespace_collisions_flag_existing_prefixes():
    bucket = {"wave_f_23/x.json": 1, "conv_w4_23/train/a": 2}
    volume = {"runs/cpdi_wave_f_arm": {"type": "dir", "size": "0 B"}}
    rows = {row["prefix"]: row for row in verify.namespace_collisions(bucket, volume)}
    assert rows["wave_f_23/"]["collides_with"] == ["wave_f_23/x.json"]
    assert rows["runs/cpdi_wave_f_"]["free"] is False
    assert rows["cpdi_wave_f/"]["free"] is True
