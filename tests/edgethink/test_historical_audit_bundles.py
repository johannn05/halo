"""CPU unit tests for scripts/edgethink/build_historical_audit_bundles.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import datasets

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
for entry in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import build_historical_audit_bundles as audit_bundles  # noqa: E402
import wave_f_pool as wave_f  # noqa: E402
import wave_g_pool as wave_g  # noqa: E402
import wave_g_sealed_check as sealed  # noqa: E402


def test_h3_sft_train_bundle_catches_short_raw_math_overlap(tmp_path: Path) -> None:
    raw_short = "Find $2^5 + 3$."
    wrapped_short = raw_short + audit_bundles.MATH_SUFFIX
    replay_prompt = "List three tips for storing watercolor brushes cleanly."
    rows = [
        {
            "id": "sft20a/train_math/10/g0",
            "category": "math",
            "source": "s_math",
            "messages": json.dumps([{"role": "user", "content": wrapped_short}, {"role": "assistant", "content": "35"}]),
            "tools": None,
        },
        {
            "id": "general_qa/1",
            "category": "general_qa",
            "source": "s_qa",
            "messages": json.dumps([{"role": "user", "content": replay_prompt}, {"role": "assistant", "content": "ok"}]),
            "tools": None,
        },
    ]
    ds_dir = tmp_path / "ds"
    datasets.DatasetDict({"train": datasets.Dataset.from_list(rows), "test": datasets.Dataset.from_list(rows[:1])}).save_to_disk(str(ds_dir))
    groups_p = tmp_path / "groups.jsonl"
    wave_f.write_jsonl(groups_p, [{"id": "train_math/10", "prompt": raw_short, "answer": "35"}])

    out_dir = tmp_path / "out"
    res = audit_bundles.build_h3_sft_train_bundle(out_dir, sft_dir=ds_dir, groups_path=groups_p, pin=False)
    assert res["candidates"] == 2
    assert res["math_raw_prompts_recovered"] == 1
    assert res["candidate_texts_indexed"] == 3
    assert res["screen_hash_status"] == {"absent_with_source": 2}

    # Verify repaired sealed checker catches the short raw reference via reconstructed --source-texts
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    (ref_dir / "bench.jsonl").write_text(json.dumps({"problem": raw_short}) + "\n", encoding="utf-8")
    dec_out = tmp_path / "dec.json"
    assert sealed.main([
        "--candidates", str(out_dir / "h3_sft_train_candidates.jsonl"),
        "--source-texts", str(out_dir / "h3_sft_train_source_texts.jsonl"),
        "--reference-dir", str(ref_dir),
        "--out", str(dec_out),
    ]) == 0
    dec = json.loads(dec_out.read_text(encoding="utf-8"))
    assert dec["decisions"]["sft20a/train_math/10/g0"] == "exclude"
    assert dec["reasons"]["sft20a/train_math/10/g0"] == "overlap:exact"
    assert dec["aggregate"]["candidate_texts_indexed"] == 3


def test_g1_v4_source_texts_catches_short_raw_math_and_verifies_hashes(tmp_path: Path) -> None:
    raw_short = "Compute $7! / 5!$."
    wrapped_short = raw_short + audit_bundles.MATH_SUFFIX
    replay_prompt = "Explain why salt melts ice on winter sidewalks."
    g1_rows = [
        {"id": "wave_g_curated/openr1_math/1", "category": "math", "source": "openr1",
         "messages": [{"role": "user", "content": wrapped_short}, {"role": "assistant", "content": "42"}]},
        {"id": "general_qa/r1", "category": "general_qa", "source": "ultrachat",
         "messages": [{"role": "user", "content": replay_prompt}, {"role": "assistant", "content": "ok"}]},
    ]
    id_map = [
        {"id": "wave_g_curated/openr1_math/1", "kind": "new",
         "question_sha256": wave_g.sha256_text(wrapped_short),
         "raw_text_sha256": wave_g.sha256_text(raw_short), "repeat_of": None, "row_sha256": "a" * 64},
        {"id": "general_qa/r1", "kind": "replay",
         "question_sha256": wave_g.sha256_text(replay_prompt),
         "raw_text_sha256": None, "repeat_of": None, "row_sha256": "b" * 64},
    ]
    comp_dir = tmp_path / "components"
    comp_dir.mkdir()
    wave_f.write_jsonl(comp_dir / "math.jsonl", [{"id": "wave_g_curated/openr1_math/1", "raw_text": raw_short}])

    p_rows = tmp_path / "g1_rows.jsonl"
    p_map = tmp_path / "id_map.jsonl"
    p_out = tmp_path / "g1_src.jsonl"
    wave_f.write_jsonl(p_rows, g1_rows)
    wave_f.write_jsonl(p_map, id_map)

    res = audit_bundles.build_g1_v4_source_texts(p_out, g1_rows_path=p_rows, g1_map_path=p_map, components_dir=comp_dir, pin=False)
    assert res["candidates"] == 2
    assert res["new_raw_texts_recovered"] == 1
    assert res["candidate_texts_indexed"] == 3
    assert res["screen_hash_status"] == {"absent_with_source": 2}
