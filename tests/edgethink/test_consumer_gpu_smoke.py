"""CPU unit tests for self-contained scripts/edgethink/consumer_gpu_smoke.py."""

from __future__ import annotations

import ast
import json
import sys
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "edgethink"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import consumer_gpu_smoke as cgs  # noqa: E402


def test_consumer_gpu_smoke_is_strictly_self_contained() -> None:
    """Verify zero repo imports at module top level so the single file runs standalone on rental hosts."""
    src_path = SCRIPTS_DIR / "consumer_gpu_smoke.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    stdlib = set(sys.stdlib_module_names)
    forbidden_prefixes = ("halo", "evaluation", "quantization", "scripts", "edgethink")
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in stdlib, f"non-stdlib top-level import: {alias.name}"
                assert not root.startswith(forbidden_prefixes)
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            assert mod in stdlib, f"non-stdlib top-level from-import: {node.module}"
            assert not mod.startswith(forbidden_prefixes)


def test_pinned_public_models_have_verified_hashes_and_no_private_repos() -> None:
    assert set(cgs.PINNED_PUBLIC_MODELS) == {"h3_qat_4", "google_w4_qat", "stock_bf16"}
    for arm, spec in cgs.PINNED_PUBLIC_MODELS.items():
        assert "fallback" not in spec["repo_id"].lower(), f"private fallback repo leaked in {arm}"
        assert len(spec["revision"]) == 40
        assert len(spec["expected_sha256"]) == 64
        assert int(spec["expected_bytes"]) > 5_000_000_000


def test_environment_hygiene_blocks_private_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cgs.check_environment_hygiene({}) == []
    assert cgs.check_environment_hygiene({"HF_TOKEN": "hf_dummy", "BASETEN_API_KEY": "bk_dummy"}) == [
        "HF_TOKEN",
        "BASETEN_API_KEY",
    ]
    monkeypatch.setenv("HF_TOKEN", "hf_should_block")
    args = cgs.build_arg_parser().parse_args(
        ["run", "--dry-run", "--work-dir", str(tmp_path / "w"), "--out-dir", str(tmp_path / "o")]
    )
    with pytest.raises(RuntimeError, match="private credential env vars"):
        cgs.run_suite(args)


def test_classify_physical_gpu_and_driver_parsing() -> None:
    assert cgs.parse_driver_major("615.71.09") == 615
    assert cgs.parse_driver_major("580.196.07") == 580
    assert cgs.parse_driver_major(None) is None

    r5070 = cgs.classify_physical_gpu("NVIDIA GeForce RTX 5070", 12227, (12, 0))
    assert r5070["tier"] == "physical_rtx_5070_12gb"
    assert r5070["hardware_mode"] == "physical_consumer_gpu"
    assert r5070["is_sm120"] is True

    r5060 = cgs.classify_physical_gpu("NVIDIA GeForce RTX 5060", 8151, (12, 0))
    assert r5060["tier"] == "physical_rtx_5060_8gb"
    assert r5060["hardware_mode"] == "physical_consumer_gpu"

    r5070ti = cgs.classify_physical_gpu("NVIDIA GeForce RTX 5070 Ti", 16303, (12, 0))
    assert r5070ti["tier"] != "physical_rtx_5070_12gb"

    pro6000 = cgs.classify_physical_gpu("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 97887, (12, 0))
    assert pro6000["hardware_mode"] == "non_consumer_gpu"


def test_log_parsing_kernel_and_zero_offload_verification() -> None:
    h3_log = (
        "Initializing a V1 LLM engine (v0.32.0)\n"
        "Using HummingLinearKernel for CompressedTensorsWNA16\n"
        "Using MarlinLinearKernel for CompressedTensorsWNA16\n"
        "Model loading took 5.73 GiB\n"
        "Available KV cache memory: 4.12 GiB\n"
        "GPU KV cache size: 112,640 tokens\n"
        "Maximum concurrency for 4,096 tokens per request: 27.50x\n"
    )
    facts = cgs.parse_vllm_log_facts(h3_log)
    assert facts["kernels_named"] == ["HummingLinearKernel", "MarlinLinearKernel"]
    assert facts["model_loading_gib"] == 5.73
    assert facts["available_kv_gib"] == 4.12
    assert facts["kv_cache_tokens"] == 112640
    assert facts["max_concurrency"] == {"tokens_per_request": 4096, "requests": 27.5}
    assert facts["oom_detected"] is False

    good_inspect = {
        "linear_kernel_histogram": {
            "CompressedTensorsLinearMethod:HummingLinearKernel": 42,
            "CompressedTensorsLinearMethod:MarlinLinearKernel": 126,
            "UnquantizedLinearMethod:none": 334,
        },
        "ple_module": {"quant_method": "CompressedTensorsEmbeddingWNA16Int"},
        "cpu_param_count": 0,
        "meta_param_count": 0,
    }
    res_ok = cgs.verify_expected_kernels("h3_qat_4", facts, good_inspect)
    assert res_ok["expected_kernels_verified"] is True
    assert res_ok["zero_cpu_offload_runtime_verified"] is True

    # Must fail loud if Humming kernel silently drops or CPU offloading occurs.
    bad_inspect = {**good_inspect, "linear_kernel_histogram": {"CompressedTensorsLinearMethod:MarlinLinearKernel": 168}, "cpu_param_count": 4}
    res_bad = cgs.verify_expected_kernels("h3_qat_4", facts, bad_inspect)
    assert res_bad["expected_kernels_verified"] is False
    assert res_bad["zero_cpu_offload_runtime_verified"] is False

    # Google W4 QAT has >= 168 Marlin layers (253 including per-layer projections) and unquantized PLE.
    w4_facts = cgs.parse_vllm_log_facts("Using MarlinLinearKernel for CompressedTensorsWNA16\n")
    w4_inspect = {
        "linear_kernel_histogram": {"CompressedTensorsLinearMethod:MarlinLinearKernel": 253},
        "ple_module": {"quant_method": "UnquantizedEmbeddingMethod"},
        "cpu_param_count": 0,
        "meta_param_count": 0,
    }
    assert cgs.verify_expected_kernels("google_w4_qat", w4_facts, w4_inspect)["expected_kernels_verified"] is True

    # OOM log detection
    oom_log = "ERROR ValueError: No available memory for the cache blocks.\ntorch.OutOfMemoryError: CUDA out of memory."
    oom_facts = cgs.parse_vllm_log_facts(oom_log)
    assert oom_facts["oom_detected"] is True
    assert len(oom_facts["oom_lines"]) == 2


def test_phase_plan_and_dry_run_match_8step_priority_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for secret_key in cgs.FORBIDDEN_SECRET_ENV_VARS:
        monkeypatch.delenv(secret_key, raising=False)
    h3_plan = cgs.build_phase_plan("rtx5070", "h3_qat_4")
    w4_plan = cgs.build_phase_plan("rtx5070", "google_w4_qat")
    bf16_plan = cgs.build_phase_plan("rtx5070", "stock_bf16")

    # Stages 2-5 (H3 core): ctx2048 c=1 with immediate 32-request reliability + archived parity + text-only + 2.5 GiB KV
    p0_h3 = h3_plan["primary_phases"][0]
    p0_w4 = w4_plan["primary_phases"][0]
    p0_bf = bf16_plan["primary_phases"][0]
    assert (p0_h3.max_model_len, p0_h3.concurrency, p0_h3.reliability_requests) == (2048, 1, 32)
    assert p0_h3.text_only_mm_limits is True
    assert p0_h3.kv_cache_memory_bytes == cgs.RTX5070_CORE_KV_CACHE_BYTES
    # Matched symmetric startup & workload restrictions across ALL 3 arms at ctx2048 c=1
    for field in (
        "max_model_len",
        "concurrency",
        "max_num_seqs",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "enforce_eager",
        "text_only_mm_limits",
        "kv_cache_memory_bytes",
    ):
        assert getattr(p0_h3, field) == getattr(p0_w4, field) == getattr(p0_bf, field)

    # Conditional RTX 5060 stretch profile matches Section 3: text-only, eager, c=1, 0.5 GiB KV, 1024-2048 ctx
    p5060 = cgs.build_phase_plan("rtx5060_stretch", "h3_qat_4")
    p5060_main = p5060["primary_phases"][0]
    assert p5060_main.text_only_mm_limits is True
    assert p5060_main.enforce_eager is True
    assert p5060_main.concurrency == 1
    assert p5060_main.kv_cache_memory_bytes == cgs.RTX5060_STRETCH_KV_CACHE_BYTES
    assert p5060_main.max_model_len == 2048
    assert p5060["minimal_viable_attempt"].max_model_len == 1024

    # Stage 7 (H3 expansion): ctx4096 c=1 then ctx8192 c=4 ONLY after Stage 6 baselines
    assert [(p.max_model_len, p.concurrency) for p in h3_plan["expansion_phases"]] == [(4096, 1), (8192, 4)]
    assert w4_plan["minimal_viable_attempt"].is_minimal_viable_attempt is True
    assert w4_plan["minimal_viable_attempt"].enforce_eager is True

    # Verify dry-run emits exact priority schedule: H3 core -> google_w4 -> stock_bf16 -> H3 expansion
    ref_path = REPO_ROOT / "configs" / "edgethink" / "h3_qat_4_sm120_sm100_parity_reference.json"
    args = cgs.build_arg_parser().parse_args(
        [
            "run",
            "--dry-run",
            "--profile", "rtx5070",
            "--archived-parity-ref", str(ref_path),
            "--work-dir", str(tmp_path / "w"),
            "--out-dir", str(tmp_path / "o"),
        ]
    )
    assert cgs.run_suite(args) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["schema"] == cgs.SCHEMA_VERSION
    assert dry["archived_parity_ref_present"] is True
    stages = [s["stage"] for s in dry["ordered_schedule"]]
    assert stages == [
        "stages_2_to_5_h3_core_ctx2048_c1_parity_rel32",
        "stage_6_matched_baseline_google_w4_qat",
        "stage_6_matched_baseline_stock_bf16",
        "stage_7_h3_larger_context_and_concurrency",
    ]


def test_archived_sm120_sm100_parity_reference_fixture_and_comparator() -> None:
    ref_path = REPO_ROOT / "configs" / "edgethink" / "h3_qat_4_sm120_sm100_parity_reference.json"
    ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
    assert ref_doc["schema"] == "edgethink.h3_qat_4_parity_reference.v1"
    assert ref_doc["non_sealed_public_dev_prompts_only"] is True
    assert ref_doc["gold_or_sealed_included"] is False
    assert ref_doc["expected_safetensors_sha256"] == cgs.PINNED_PUBLIC_MODELS["h3_qat_4"]["expected_sha256"]
    prompts = ref_doc["prompts"]
    assert len(prompts) == 8
    assert all(p["expected_prompt_tokens"] < 2048 for p in prompts)
    assert all(len(p["reference_greedy_token_ids"]) == 16 for p in prompts)

    # Exact match against RTX PRO 6000 reference
    obs_exact = [
        {
            "id": p["id"],
            "prompt_tokens": p["expected_prompt_tokens"],
            "greedy_token_ids": list(p["reference_greedy_token_ids"]),
            "chosen_token_logprobs": list(p["rtx_pro_6000_sm120_chosen_logprobs"]),
            "has_non_finite_logprob": False,
        }
        for p in prompts
    ]
    res_exact = cgs.compare_archived_reference_parity(ref_doc, obs_exact)
    assert res_exact["is_genuine_archived_reference"] is True
    assert res_exact["exact_prompt_matches"] == 8
    assert res_exact["token_positions_matched"] == 128
    assert res_exact["vs_rtx_pro_6000_sm120"]["max_abs_chosen_logprob_diff"] == 0.0
    assert res_exact["vs_modal_b200_sm100"]["max_abs_chosen_logprob_diff"] < 0.05

    # Perturbed token mismatch is caught accurately
    obs_bad = [dict(x) for x in obs_exact]
    obs_bad[0] = {**obs_bad[0], "greedy_token_ids": [999] + obs_bad[0]["greedy_token_ids"][1:]}
    res_bad = cgs.compare_archived_reference_parity(ref_doc, obs_bad)
    assert res_bad["exact_prompt_matches"] == 7
    assert res_bad["token_positions_matched"] == 127


def test_greedy_parity_comparison_and_compact_export(tmp_path: Path) -> None:
    ref = [
        {"id": "p1", "greedy_token_ids": [10, 20, 30], "greedy_logprobs": [{"10": -0.1, "11": -2.5}, {"20": -0.2}, {"30": -0.3}]},
        {"id": "p2", "greedy_token_ids": [5, 6], "greedy_logprobs": [{"5": -0.5}, {"6": -0.4}]},
    ]
    same = cgs.compare_greedy_parity(ref, ref)
    assert same["exact_continuation_matches"] == 2
    assert same["top1_agreement"] == 1.0
    assert same["mean_abs_logprob_diff"] == 0.0
    assert same["has_non_finite_logprob"] is False

    shifted = [
        {"id": "p1", "greedy_token_ids": [10, 20, 31], "greedy_logprobs": [{"10": -0.15, "11": -2.5}, {"20": -0.2}, {"31": -0.1, "30": -0.4}]},
        {"id": "p2", "greedy_token_ids": [5, 6], "greedy_logprobs": [{"5": float("nan")}, {"6": -0.4}]},
    ]
    diff = cgs.compare_greedy_parity(ref, shifted)
    assert diff["exact_continuation_matches"] == 1
    assert diff["has_non_finite_logprob"] is True
    assert diff["max_abs_logprob_diff"] == pytest.approx(0.1, abs=1e-5)

    # Compact log preserves verbatim OOM line in middle of long log
    long_log = "\n".join([f"INFO line {i}" for i in range(400)]) + "\nERROR: CUDA out of memory at step 0\n" + "\n".join(
        [f"INFO tail {i}" for i in range(200)]
    )
    compacted = cgs.compact_log_text(long_log)
    assert "CUDA out of memory at step 0" in compacted
    assert "lines omitted for compact export" in compacted

    # Export bundle creates valid tarball
    out_dir = tmp_path / "out"
    (out_dir / "logs").mkdir(parents=True)
    (out_dir / "logs" / "google_w4_qat__ctx2048_c1.log").write_text(long_log, encoding="utf-8")
    report = {"schema": cgs.SCHEMA_VERSION, "profile": "rtx5070", "elapsed_seconds": 12.3, "environment": {}, "arms": {}}
    tar_path = cgs.export_compact_bundle(out_dir, report)
    assert tar_path.is_file()
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
    assert any(n.endswith("aggregate_report.json") for n in names)
    assert any(n.endswith("summary.md") for n in names)
    assert any(n.endswith("google_w4_qat__ctx2048_c1.log") for n in names)


def test_demo_prompts_are_non_sealed_and_unique() -> None:
    ids = [p["id"] for p in cgs.DEMO_PROMPTS]
    assert len(ids) == 8 and len(set(ids)) == 8
    blob = json.dumps(cgs.DEMO_PROMPTS).lower()
    for banned in ("math-500", "aime", "final-300", "reference/", "owner_gold"):
        assert banned not in blob
