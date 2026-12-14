"""CPU unit tests for S5a unseen official IFEval + BFCL v3 runner & exact unique-token accounting."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "edgethink"
REPO_ROOT = SCRIPTS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

import edgethink_live_runner as runner  # noqa: E402
import s5a_if_bfcl_runner as s5a  # noqa: E402


def test_s5a_structural_repair_and_exact_unique_token_accounting(tmp_path: Path) -> None:
    blind = [
        {
            "id": "s5a-ifeval-1",
            "domain": "ifeval",
            "thinking": False,
            "prompt": "Say hello without using commas.",
            "messages": [{"role": "user", "content": "Say hello without using commas."}],
            "tools": None,
            "public_if_constraints": [{"kind": "no_commas"}],
        },
        {
            "id": "s5a-bfcl-1",
            "domain": "bfcl",
            "bfcl_category": "simple",
            "thinking": True,
            "prompt": "Get weather for Boston.",
            "messages": [{"role": "user", "content": "Get weather for Boston."}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}}],
            "public_if_constraints": None,
        },
    ]
    owner_gold = [
        {
            "id": "s5a-ifeval-1",
            "domain": "ifeval",
            "thinking": False,
            "instructions": [{"kind": "no_commas"}],
        },
        {
            "id": "s5a-bfcl-1",
            "domain": "bfcl",
            "bfcl_category": "simple",
            "thinking": True,
            "expected_calls": [{"name": "get_weather", "arguments": {"city": "Boston"}}],
        },
    ]

    def _mock(prompt: str, max_tokens: int, seed: int) -> runner.CompletionReply:
        if "commas" in prompt:
            # seed 0 fails no_commas -> Fast Core repairs on seed 777!
            txt = "hello, world" if seed == 0 else "hello friend"
            toks = 10 if seed == 0 else 12
        else:
            txt = '<|channel>thought\ncall weather<channel|><|tool_call>call:get_weather{city:<|"|>Boston<|"|>}<tool_call|>'
            toks = 15
        return runner.CompletionReply(
            text=txt, prompt_tokens=20, completion_tokens=toks, finish_reason="stop", mean_logprob=-0.1, wall_seconds=0.01, gpu_seconds=0.01
        )

    backend = runner.MockCompletionBackend(_mock)
    summ = s5a.run_s5a_suite(arm_id="h3_qat_4", blind_items=blind, backend=backend, concurrency=2, out_dir=tmp_path)
    # Exact unique tokens: standalone = 10+15 = 25; fast_core = 10+12+15 = 37 (ZERO retry double-counting!)
    assert summ["modes"]["standalone"]["unique_generated_tokens"] == 25
    assert summ["modes"]["fast_core"]["unique_generated_tokens"] == 37
    assert summ["modes"]["fast_core"]["repair_triggered_count"] == 1
    assert summ["modes"]["uniform_k3"]["unique_generated_tokens"] == (10 + 12 + 12) + (15 * 3)

    mrecs = {}
    import json
    for m in ("standalone", "fast_core", "uniform_k3"):
        mrecs[m] = [json.loads(ln) for ln in (tmp_path / f"s5a_h3_qat_4_{m}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    scored = s5a.score_s5a_outputs(owner_gold=owner_gold, mode_records=mrecs)
    assert scored["modes"]["standalone"]["ifeval"]["prompt_strict_accuracy"] == 0.0
    assert scored["modes"]["fast_core"]["ifeval"]["prompt_strict_accuracy"] == 1.0
    assert scored["modes"]["fast_core"]["ifeval"]["rescued_vs_standalone"] == 1
    assert scored["modes"]["standalone"]["bfcl_single_turn"]["overall_accuracy"] == 1.0
