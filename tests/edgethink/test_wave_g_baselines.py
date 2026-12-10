"""Three-seed baseline confirmation: arms, contrasts and the missing-seed refusal."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "edgethink"))

import wave_g_baselines as baselines  # noqa: E402


def test_arms_and_contrasts_cover_the_direct_wave_d_and_google_comparisons():
    assert baselines.ARMS["h3affine_int4"] == "conv_w4_h3_affine_ple_int4"
    assert baselines.ARMS["google_qat"] == "google_qat_w4a16"
    assert ("h3qat_int4", "h3affine_int4") in baselines.CONTRASTS
    assert ("h3qat_int4", "google_qat") in baselines.CONTRASTS


def test_a_missing_seed_directory_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(baselines.wave_e, "DEPLOY_DIR", tmp_path)
    (tmp_path / "x_seed0").mkdir()
    with pytest.raises(SystemExit, match="missing scored seed directories"):
        baselines.seed_dirs("x")
