"""Local Draft: EdgeThink Interactive Hugging Face Space Report & Mode Demo (DO NOT PUBLISH YET).

Renders a self-contained static/Gradio-compatible Hugging Face Space presenting:
1. Executive Summary & Interactive Accuracy-vs-Resource Pareto Explorer (strictly separating
   standalone ft-gemma results from adaptive Core/Verified replay & live conditional results).
2. Architecture Map ("Where the Bits Go": 84 INT3 Humming + 174 INT4 Marlin + INT4 PLE)
   & Honest Negative Results archive.
3. Illustrative Non-Hidden Mode Walkthrough Demo (Fast Standalone -> Fast Core -> Balanced Core
   -> Balanced Verified -> Deep Verified) using original public examples strictly disjoint from
   sealed MATH-500/AIME, Final-300, and GI-2 holdouts.
4. Full Reproducibility, Pinned Artifact Digests, and Platforms Used (Modal + Baseten).

Status: Local working draft (`final_review: false`, zero public publishing).
"""

from __future__ import annotations

import json
from typing import Any

ILLUSTRATIVE_DEMO_BANNER = (
    "Illustrative public examples for interactive demonstration only — NOT drawn from sealed "
    "MATH-500/AIME, Final-300, or GI-2 holdouts. Independent quantitative benchmarks are reported "
    "separately in the Benchmark Tables tab."
)

VERIFIED_SEALED_590_TABLE: list[dict[str, Any]] = [
    {
        "model": "Stock Gemma-4-E4B BF16",
        "size_gb": 15.993,
        "rtx5070_physical_12gb": "OOM on both ctx2048_c1 and mvc_ctx1024_eager_c1 (11,760 MiB)",
        "overall_strict_pct": 61.13,
        "overall_relaxed_pct": 68.31,
        "math500_strict_pct": 66.53,
        "math500_relaxed_pct": 73.60,
        "aime_strict_pct": 31.11,
        "aime_relaxed_pct": 38.89,
        "gpu_s_per_strict_correct": 1.1183,
    },
    {
        "model": "Google Official W4 QAT",
        "size_gb": 11.514,
        "rtx5070_physical_12gb": "OOM on matched ctx2048_c1 (11,526 MiB); MVC eager 1K fallback 24.80 tok/s (11,386 MiB steady)",
        "overall_strict_pct": 46.67,
        "overall_relaxed_pct": 69.83,
        "math500_strict_pct": 52.60,
        "math500_relaxed_pct": 76.07,
        "aime_strict_pct": 13.70,
        "aime_relaxed_pct": 35.19,
        "gpu_s_per_strict_correct": 1.4576,
    },
    {
        "model": "Untrained Stock W4-4 (Post-Hoc Control)",
        "size_gb": 6.095,
        "rtx5070_physical_12gb": "Not run on RTX 5070 (RTX PRO 6000 multimodal loaded 6.18 GiB)",
        "overall_strict_pct": 52.15,
        "overall_relaxed_pct": 67.74,
        "math500_strict_pct": 57.27,
        "math500_relaxed_pct": 74.73,
        "aime_strict_pct": 23.70,
        "aime_relaxed_pct": 28.89,
        "gpu_s_per_strict_correct": 1.2293,
    },
    {
        "model": "Trained W4-4 (Strongest Internal Control)",
        "size_gb": 6.095,
        "rtx5070_physical_12gb": "Not run on RTX 5070 (~0.18-0.19 GB larger than H3)",
        "overall_strict_pct": 71.13,
        "overall_relaxed_pct": 73.45,
        "math500_strict_pct": 79.00,
        "math500_relaxed_pct": 81.40,
        "aime_strict_pct": 27.41,
        "aime_relaxed_pct": 29.26,
        "gpu_s_per_strict_correct": 0.9237,
    },
    {
        "model": "H3-QAT-4 (Frozen Flagship)",
        "size_gb": 5.914,
        "rtx5070_physical_12gb": "PASS 2K/4K/8K (4.73 GiB loaded, 131.64 tok/s c=1, 436.54 tok/s c=4, 32/32 rel, 128/128 parity, 0 CPU offload)",
        "overall_strict_pct": 70.45,
        "overall_relaxed_pct": 72.15,
        "math500_strict_pct": 78.27,
        "math500_relaxed_pct": 80.27,
        "aime_strict_pct": 27.04,
        "aime_relaxed_pct": 27.04,
        "gpu_s_per_strict_correct": 0.8589,
    },
]

VERIFIED_FINAL300_TABLE: list[dict[str, Any]] = [
    {
        "model": "H3-QAT-4 (Flagship)",
        "standalone_k1_pct": 88.00,
        "b2_batch_wall_s": 165.2,
        "balanced_core_pct": 89.33,
        "balanced_verified_pct": 93.00,
        "uniform_k3_pct": 89.67,
        "deep_verified_pct": 95.33,
        "frozen_deployment_gate": "recommended_for_deployment: false",
    },
    {
        "model": "Trained W4-4 (Control)",
        "standalone_k1_pct": 88.33,
        "b2_batch_wall_s": 169.3,
        "balanced_core_pct": None,
        "balanced_verified_pct": None,
        "uniform_k3_pct": None,
        "deep_verified_pct": None,
        "frozen_deployment_gate": "N/A (B2 standalone only)",
    },
    {
        "model": "Google Official W4 QAT",
        "standalone_k1_pct": 77.00,
        "b2_batch_wall_s": 193.6,
        "balanced_core_pct": 91.33,
        "balanced_verified_pct": 96.00,
        "uniform_k3_pct": 93.33,
        "deep_verified_pct": 98.00,
        "frozen_deployment_gate": "recommended_for_deployment: false",
    },
    {
        "model": "Stock Gemma-4-E4B BF16",
        "standalone_k1_pct": 85.33,
        "b2_batch_wall_s": 235.6,
        "balanced_core_pct": 96.67,
        "balanced_verified_pct": 97.33,
        "uniform_k3_pct": 96.67,
        "deep_verified_pct": 99.00,
        "frozen_deployment_gate": "recommended_for_deployment: false",
    },
]

VERIFIED_SUPPLEMENTARY_TABLE: list[dict[str, Any]] = [
    {
        "benchmark": "S1 Live Conditional (240 Final-300 roots, operational replication)",
        "h3_qat_4": "BV 95.42% (229/240, 335.4 s wall, -52.2% tok vs K3)",
        "google_w4_qat": "BV 94.17% (226/240, 388.0 s wall)",
        "stock_bf16": "BV 97.92% (235/240, 483.3 s wall)",
        "caveat": "Operational replication; S1-R paired H3 BV 94.17% vs MRV 90.83% (+3.33 pp, McNemar p=0.0574, +8.7% tok / +17.7% wall)",
    },
    {
        "benchmark": "S2 MMLU-Pro 700 (14 balanced disciplines + Paired Trained W4-8 K=1)",
        "h3_qat_4": "Standalone 61.71% (432/700) -> K3 conf 64.71% (ECE=Brier=0.3581); vs Trained W4-8 61.14% (428/700, -0.57 pp [-3.86, +2.71], McNemar p=0.797102)",
        "google_w4_qat": "Standalone 65.43% -> K3 conf 68.29%",
        "stock_bf16": "Standalone 68.29% -> K3 conf 69.57%",
        "caveat": "Honest -6.58 pp H3 standalone GI deficit vs BF16; W4-8 did not recover deficit (neither equivalence nor non-inferiority established); post-CoT saturation (p_opt_chosen AUROC 0.5041)",
    },
    {
        "benchmark": "S4 AdvMath 200 (120 Omni-MATH + 50 pre-24 AIME + 30 TheoremQA)",
        "h3_qat_4": "29.50% -> 36.50% strict (30.50% -> 37.00% relaxed, +6.50 pp, p_holm=0.006); safe-numeric AST addendum +1.50 pp uniformly",
        "google_w4_qat": "22.50% -> 38.00% strict (35.50% -> 41.50% relaxed); safe-numeric +1.50 pp",
        "stock_bf16": "32.50% -> 44.00% strict (39.00% -> 44.50% relaxed); safe-numeric +1.50 pp",
        "caveat": "Higher BF16/W4 ceilings preserved; safe-numeric addendum is point-estimate only (frozen p_holm=0.006 not reused for corrected scores)",
    },
    {
        "benchmark": "S5a Official IFEval (327) + BFCL v3 Single-Turn (300)",
        "h3_qat_4": "IFEval 79.51% -> 87.46% (+26/-0); BFCL 90.00% (100% native syntax)",
        "google_w4_qat": "IFEval 79.82% -> 88.99%; BFCL 85.67% -> 89.33%",
        "stock_bf16": "IFEval 78.90% -> 87.46%; BFCL 84.00% -> 90.33%",
        "caveat": "Single-turn BFCL only; multi-turn/agentic capability not claimed",
    },
    {
        "benchmark": "V3-A Fresh Verifier Validation (120 items, targeted pH + series + controls)",
        "h3_qat_4": "False conf 14/227 -> 0/291 (95% UB <=3.39%), cov 69.6% -> 95.1%, tok -6.4%",
        "google_w4_qat": "N/A",
        "stock_bf16": "False conf 9/225 -> 0/291, acc 94.17% -> 96.67% (+3/-0), tok -8.2%",
        "caveat": "5/5 gates passed for targeted families only; historical Final-300 gates preserved untouched",
    },
]

ILLUSTRATIVE_EXAMPLES: dict[str, dict[str, str]] = {
    "Fast Standalone vs. Fast Core (Instruction Format Repair)": {
        "prompt": (
            "Write a 2-sentence explanation of why RC low-pass filters attenuate high frequencies. "
            "Do not use the letter 'z' anywhere, and end with the exact phrase: End of note."
        ),
        "fast_standalone": "c0 violates the exact closing phrase ('End of note!'). Returned as-is under Fast Standalone.",
        "adaptive_action": (
            "Fast Core runs prompt-visible deterministic IF check -> flags closing-phrase violation -> "
            "issues 1 own-model repair retry (seed=777, max_tokens=2048) -> returns compliant 2-sentence output."
        ),
        "verifier_scope": "N/A (deterministic prompt-visible structural check, $0 Sandbox cost)",
    },
    "Balanced Core (Own-Model Adaptive Escalation)": {
        "prompt": (
            "A closed rectangular tank with a square base of side x meters has volume 32 m^3. "
            "Find the value of x that minimizes total surface area. Put your final answer in \\boxed{}."
        ),
        "fast_standalone": "c0 drifts into a long 4,100-token algebraic detour and drops a factor of 2.",
        "adaptive_action": (
            "Balanced Core detects c0 length >= 3,532 tokens -> escalates online to fresh c1 (seed=1009, 680 tokens, \\boxed{4}) "
            "-> disagreement triggers c2 (seed=2018, 720 tokens, \\boxed{4}) -> frozen majority selects \\boxed{4}."
        ),
        "verifier_scope": "EdgeThink Core (zero external LLM, zero Sandbox tools)",
    },
    "Balanced Verified (Bounded 9-Tool BasetenSandbox STEM Verification)": {
        "prompt": (
            "An ideal Carnot heat engine operates between a hot reservoir at 600 K and a cold reservoir at 300 K, "
            "absorbing 450 J of heat per cycle. Find the net work output per cycle in joules. Put your answer in \\boxed{}."
        ),
        "fast_standalone": "c0 computes eta = 1 - 300/600 = 0.50, then slips on arithmetic: 0.50 * 450 = \\boxed{215}.",
        "adaptive_action": (
            "Balanced Verified dispatches fixed allowlisted tool `arithmetic` inside BasetenSandbox "
            "(zero arbitrary model code) -> falsifies 215 (residual 10.0 > tol) -> escalates to c1 -> "
            "c1 outputs \\boxed{225} -> `final_answer_sufficient` confirmation stops immediately at K=2."
        ),
        "verifier_scope": "final_answer_sufficient (early-stops ONLY on final confirmation; NEVER on partial_check_only)",
    },
}


def build_gradio_app() -> Any:
    """Build Gradio Blocks app when gradio is installed in an HF Space container."""
    import gradio as gr  # noqa: PLC0415

    with gr.Blocks(title="EdgeThink — H3-QAT-4 & Bounded Adaptive Verification") as demo:
        gr.Markdown(
            "# EdgeThink: Where the Bits Go\n"
            "**Team lead:** `@johannn05` | **Track:** `ft-gemma` (+ `modal`, `baseten`)\n\n"
            "*Hybrid INT3 Humming + INT4 Marlin + INT4 PLE Gemma-4-E4B-it (`5.91 GB` / `5.97 GiB`) "
            "on unmodified Halo 1.3.0 & vLLM 0.32.0.*"
        )
        with gr.Tab("1. Sealed 590 Standalone & Supplementary Benchmarks"):
            gr.Markdown(
                "### Standalone Flagship (`ft-gemma`, 5 arms × 590 prompts × 3 decoding seeds = 8,850 completions, K=1)\n"
                "*Strict separation preserved: standalone checkpoint metrics (`ft-gemma`) are listed separately from "
                "companion adaptive `EdgeThink Core` / `Verified` benchmarks (`Final-300`, `S1`/`S1-R`, `S2`, `S4`, `S5a`, `V3-A`). "
                "Physical RTX 5070 12 GB deployment is verified natively on unmodified Halo/vLLM 0.32.0 (acknowledging GGUF/mobile ecosystems outside scope).*"
            )
            gr.JSON(value=VERIFIED_SEALED_590_TABLE, label="Verified Sealed MATH-500 + AIME 24-26 Summary (Standalone)")
            gr.JSON(value=VERIFIED_FINAL300_TABLE, label="Independent Final-300 (B2 Standalone + B3 Companion Adaptive)")
            gr.JSON(value=VERIFIED_SUPPLEMENTARY_TABLE, label="Verified Supplementary Holdouts, Live Conditional & V3-A")
        with gr.Tab("2. Illustrative Mode Walkthrough"):
            gr.Markdown(f"> **Disclosure:** {ILLUSTRATIVE_DEMO_BANNER}")
            selector = gr.Dropdown(
                choices=list(ILLUSTRATIVE_EXAMPLES.keys()),
                value=next(iter(ILLUSTRATIVE_EXAMPLES.keys())),
                label="Select Illustrative Scenario",
            )
            out_box = gr.JSON(value=next(iter(ILLUSTRATIVE_EXAMPLES.values())), label="Mode Behavior")
            selector.change(fn=lambda k: ILLUSTRATIVE_EXAMPLES[k], inputs=selector, outputs=out_box)
        with gr.Tab("3. Platforms Used & Reproduction"):
            gr.Markdown(
                "- **Modal (`modal` track):** Halo 1.3.0 H200 QAD/QAT training + B200 (`sm_100`) native kernel parity (`99.01%` top-1).\n"
                "- **Baseten (`baseten` track):** Fixed 9-tool pure-stdlib `BasetenSandbox` verification + offline ZDR behavioral auditing.\n"
                "- **Anonymous B0 Reproduction:** `60/60` strict on `eval/style_controlled_math_60.jsonl` with all tokens unset (`1.70×` faster latency)."
            )
    return demo


def main() -> int:
    print(
        json.dumps(
            {
                "banner": ILLUSTRATIVE_DEMO_BANNER,
                "n_sealed_rows": len(VERIFIED_SEALED_590_TABLE),
                "n_final300_rows": len(VERIFIED_FINAL300_TABLE),
                "n_supplementary_rows": len(VERIFIED_SUPPLEMENTARY_TABLE),
                "n_demo_scenarios": len(ILLUSTRATIVE_EXAMPLES),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
